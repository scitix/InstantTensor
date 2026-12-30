"""Python events and rank-local export. Imported only for traced opens."""
import json
import os
from pathlib import Path
import socket
import time
import uuid
import warnings

from instanttensor._C import TENSOR_ALIGNMENT


class TraceSession:
    def __init__(self, directory, transport):
        self.directory = Path(directory).absolute()
        self.session = transport.session_id if transport else uuid.uuid4().hex
        self.users = []
        self.pending_user = None
        self.start = time.monotonic_ns()
        self.wall = time.time_ns()

    def deliver(self, index):
        self.pending_user = (index, time.monotonic_ns())

    def finish_user(self, resumed=None):
        # A consumer can exit the context without advancing the iterator.
        if self.pending_user is not None:
            self.users.append((*self.pending_user, resumed, time.monotonic_ns()))
            self.pending_user = None

    def write(self, loader):
        # All pipeline and transport threads have joined. File-system errors
        # here must not change the outcome of a successful distributed load.
        closed = time.monotonic_ns()
        try:
            directory = self.directory / self.session
            target = directory / f'rank_{loader.rank}.json'
            # Native events use dense IO task IDs. Members are delivered in
            # file order, so each task has one continuous consumption interval.
            tasks, members, task_by_tensor = [], {}, []
            for task_id, task in enumerate(loader.io_tasks):
                name = loader.ordered_tensor_metadatas[task.first_tensor_id][0]
                if task.tensor_count > 1:
                    name += f' (fused ×{task.tensor_count})'
                    # All ranks share the same plan. Store its member list once.
                    if loader.rank == 0:
                        members[task_id] = [
                            [i, loader.ordered_tensor_metadatas[i][0], loader.tensor_ranges[i][2]]
                            for i in task.members()]
                tasks.append([name, task.size])
                task_by_tensor.extend([task_id] * task.tensor_count)
            users = []
            for tensor_id, start, resumed, released in self.users:
                task_id = task_by_tensor[tensor_id]
                if users and users[-1][0] == task_id:
                    users[-1][2:] = [resumed, released]
                else:
                    users.append([task_id, start, resumed, released])
            record = {
                'version': 2, 'session': self.session, 'rank': loader.rank,
                'world_size': loader.world_size, 'host': socket.gethostname(),
                'clock': [self.start, self.wall], 'closed': closed,
                'config': {
                    'device': loader.device_idx, 'backend': loader.backend.name,
                    'transfer_backend': loader.transfer_backend.name,
                    'transfer_policy': loader.transfer_policy.name,
                    'io_depth': loader.io_depth, 'chunk_size': loader.chunk_size,
                    'page_size': os.sysconf('SC_PAGE_SIZE'), 'tensor_alignment': TENSOR_ALIGNMENT,
                    'staging_buffer_size': loader.staging_buffer_size,
                    'device_buffer_size': loader.device_buffer_size, 'copy': loader.copy,
                },
                'filenames': [Path(path).name for path in loader.filename],
                'tensor_files': [task.file_index for task in loader.io_tasks],
                'tensors': tasks,
                'members': members,
                'users': users,
                **loader.loader_handle.take_trace(),
            }
            directory.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix('.tmp')
            with temporary.open('w', encoding='utf-8') as out:
                # Use the C encoder without building a second full-session string.
                out.write('{')
                for i, (key, value) in enumerate(record.items()):
                    if i:
                        out.write(',')
                    out.write(json.dumps(key) + ':')
                    # The native recorder has already encoded the control arrays.
                    if key in ('sent', 'received'):
                        out.write(value)
                    else:
                        out.write(json.dumps(value, separators=(',', ':')))
                out.write('}')
            os.replace(temporary, target)
        except (OSError, ValueError, TypeError, RuntimeError) as exc:
            warnings.warn(f"Could not save InstantTensor trace for rank {loader.rank}: {exc}", RuntimeWarning)
        finally:
            self.users.clear()
