"""Python-owned communication contexts and the native control-queue bridge.

Use PyTorch's Gloo API rather than depending on its private C++ object layout.
No tensor scheduling or memory ownership lives in these transport workers.
"""
import threading
import time
import uuid
from collections import deque

import torch
import torch.distributed as dist


FAILED = 8
SHUTDOWN = 9


class Transport:
    def __init__(self, parent, device):
        self.parent = parent
        self.rank = dist.get_rank(parent)
        self.world_size = dist.get_world_size(parent)
        self.device = device
        self.queue_depth = 4
        # Close every peer's stream and match all preposted receives, even in small groups.
        self.shutdown_count = max(self.world_size - 1, self.queue_depth)
        # Give the new Gloo context a fresh rendezvous namespace on every open.
        # Prefixing the parent's store also supports non-global subgroups.
        session = torch.zeros(16, dtype=torch.uint8, device=device)
        if self.rank == 0:
            session.copy_(torch.tensor(list(uuid.uuid4().bytes), dtype=torch.uint8, device=device))
        dist.all_reduce(session, op=dist.ReduceOp.MAX, group=parent)
        self.session_id = bytes(session.tolist()).hex()
        self.trace = None
        prefix = "instanttensor/" + self.session_id
        store = dist.distributed_c10d._get_process_group_store(parent)
        self.control_backend = dist.ProcessGroupGloo(
            dist.PrefixStore(prefix + "/control", store), self.rank, self.world_size)
        # The session collective initializes the parent's communicator on this
        # device. Borrow it exclusively until the native pipeline has drained.
        self.backend = parent._get_backend(device)
        torch.cuda.current_stream(device).synchronize()
        self.communicator = self.backend._comm_ptr()
        self.threads = []
        self.native = None
        self.abort_lock = threading.Lock()
        self.aborted = False

    def abort(self):
        with self.abort_lock:
            if not self.aborted:
                self.aborted = True
                # Stop outstanding native transfers. This also invalidates the
                # caller's group; it must not be reused after a runtime failure.
                self.backend.abort()

    def start(self, native):
        self.native = native
        for function in (self.send, self.receive):
            def guarded(function=function):
                try:
                    function()
                except BaseException as error:
                    native.fail(f"Gloo control transport failed: {error}")
                    self.abort()
            thread = threading.Thread(target=guarded, daemon=True)
            thread.start()
            self.threads.append(thread)

    def send(self):
        pending = deque()

        def submit(peer, packet, message):
            if len(pending) == self.queue_depth:
                oldest, _ = pending.popleft()
                oldest.wait()
            if self.trace is not None:
                started = time.monotonic_ns()
            work = self.control_backend.send([packet], peer, 0)
            if self.trace is not None and message is not None:
                self.trace.sent.append((message, peer, started, time.monotonic_ns()))
            pending.append((work, packet))

        while (item := self.native.take_control()) is not None:
            peer, message = item
            if message[0] == FAILED:
                self.abort()
            submit(peer, torch.tensor(message, dtype=torch.int64), message)

        # Walk peers in rank-relative order so every rank receives the same
        # number of shutdowns, including any extra rounds for small groups.
        packet = torch.tensor([SHUTDOWN, 0, self.rank] + [0] * 6, dtype=torch.int64)
        for i in range(self.shutdown_count):
            peer = (self.rank + 1 + i % (self.world_size - 1)) % self.world_size
            submit(peer, packet, None)
        for work, packet in pending:
            work.wait()

    def receive(self):
        pending = deque()
        for _ in range(self.queue_depth):
            packet = torch.empty(9, dtype=torch.int64)
            pending.append((self.control_backend.recv_anysource([packet], 0), packet))

        remaining_shutdowns = self.shutdown_count
        while pending:
            work, packet = pending.popleft()
            work.wait()
            if self.trace is not None:
                received = time.monotonic_ns()
            message = packet.tolist()
            if message[0] == SHUTDOWN:
                remaining_shutdowns -= 1
            else:
                if self.trace is not None:
                    self.trace.received.append((message, received))
                self.native.receive_control(message)
                if message[0] == FAILED:
                    self.abort()
            # Each remaining shutdown guarantees one more matching send.
            if len(pending) < remaining_shutdowns:
                pending.append((self.control_backend.recv_anysource([packet], 0), packet))

    def close(self):
        for thread in self.threads:
            thread.join()
        # The caller retains ownership of the borrowed NCCL backend.
        self.control_backend.shutdown()
