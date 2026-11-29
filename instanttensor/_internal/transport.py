"""Python-owned communication contexts and the native control-queue bridge.

Use PyTorch's Gloo API rather than depending on its private C++ object layout.
No tensor scheduling or memory ownership lives in these transport workers.
"""
import threading
import uuid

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
        # Give the new Gloo context a fresh rendezvous namespace on every open.
        # Prefixing the parent's store also supports non-global subgroups.
        session = torch.zeros(16, dtype=torch.uint8, device=device)
        if self.rank == 0:
            session.copy_(torch.tensor(list(uuid.uuid4().bytes), dtype=torch.uint8, device=device))
        dist.all_reduce(session, op=dist.ReduceOp.MAX, group=parent)
        prefix = "instanttensor/" + bytes(session.tolist()).hex()
        store = dist.distributed_c10d._get_process_group_store(parent)
        self.control_backend = dist.ProcessGroupGloo(
            dist.PrefixStore(prefix + "/control", store), self.rank, self.world_size)
        # The session collective initializes the parent's communicator on this
        # device. Borrow it exclusively until the native pipeline has drained.
        self.backend = parent._get_backend(device)
        with torch.cuda.device(device):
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
        while (item := self.native.take_control()) is not None:
            peer, message = item
            if message[0] == FAILED:
                self.abort()
            packet = torch.tensor(message, dtype=torch.int64)
            self.control_backend.send([packet], peer, 0).wait()
        # Every sender closes its own stream of records. A receiver stays alive
        # until all senders finish, including when failures race with queued
        # messages; exiting on the first shutdown could strand another send.
        packet = torch.tensor([SHUTDOWN, 0, self.rank] + [0] * 6, dtype=torch.int64)
        for peer in range(self.world_size):
            if peer != self.rank:
                self.control_backend.send([packet], peer, 0).wait()

    def receive(self):
        finished = set()
        while len(finished) < self.world_size - 1:
            packet = torch.empty(9, dtype=torch.int64)
            self.control_backend.recv_anysource([packet], 0).wait()
            message = packet.tolist()
            if message[0] == SHUTDOWN:
                finished.add(message[2])
                continue
            self.native.receive_control(message)
            if message[0] == FAILED:
                self.abort()

    def close(self):
        for thread in self.threads:
            thread.join()
        # The caller retains ownership of the borrowed NCCL backend.
        self.control_backend.shutdown()
