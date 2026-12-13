from unittest.mock import Mock

import pytest
import torch

from instanttensor._internal import transport


@pytest.fixture
def borrowed_transport(monkeypatch):
    parent = Mock()
    backend = parent._get_backend.return_value
    backend._comm_ptr.return_value = 123
    control = Mock()
    monkeypatch.setattr(transport.dist, 'get_rank', Mock(return_value=0))
    monkeypatch.setattr(transport.dist, 'get_world_size', Mock(return_value=2))
    reduce = Mock()
    monkeypatch.setattr(transport.dist, 'all_reduce', reduce)
    monkeypatch.setattr(transport.dist.distributed_c10d, '_get_process_group_store', Mock())
    monkeypatch.setattr(transport.dist, 'PrefixStore', Mock())
    monkeypatch.setattr(transport.dist, 'ProcessGroupGloo', Mock(return_value=control))
    monkeypatch.setattr(transport.dist, 'ProcessGroupNCCL',
                        Mock(side_effect=AssertionError('must borrow the existing NCCL backend')))
    monkeypatch.setattr(torch.cuda, 'current_stream', Mock())
    instance = transport.Transport(parent, torch.device('cpu'))
    assert instance.parent is parent
    assert instance.backend is backend
    assert instance.communicator == 123
    parent._get_backend.assert_called_once_with(torch.device('cpu'))
    assert reduce.call_count == 1
    assert reduce.call_args.kwargs['group'] is parent
    backend.allreduce.assert_not_called()
    return instance, backend, control


def test_normal_close_preserves_borrowed_backend(borrowed_transport):
    instance, backend, control = borrowed_transport
    instance.close()
    control.shutdown.assert_called_once()
    backend.shutdown.assert_not_called()
    backend.abort.assert_not_called()


def test_runtime_abort_invalidates_borrowed_backend_once(borrowed_transport):
    instance, backend, control = borrowed_transport
    instance.abort()
    instance.abort()
    instance.close()
    backend.abort.assert_called_once()
    backend.shutdown.assert_not_called()
    control.shutdown.assert_called_once()


def test_control_queues_pipeline_and_drain(borrowed_transport):
    instance, _, control = borrowed_transport
    messages = [[3, i, 0, 1, 0, 0, 0, 0, 0] for i in range(12)]
    instance.native = Mock()
    instance.native.take_control.side_effect = [(1, msg) for msg in messages] + [None]
    packets = []
    pending = []
    depths = []
    assert instance.queue_depth == 4

    def track(packet):
        assert all(packet is not other for other in pending)
        pending.append(packet)
        depths.append(len(pending))

        def wait():
            assert pending.pop(0) is packet

        return Mock(wait=wait)

    def send(tensors, peer, tag):
        assert peer == 1 and tag == 0
        packets.append(tensors[0].clone())
        return track(packets[-1])

    control.send.side_effect = send
    instance.send()
    assert not pending and max(depths) == instance.queue_depth
    assert len(packets) == len(messages) + instance.queue_depth
    depths.clear()

    # Replay this two-rank stream, including all shutdowns, as the peer.
    def receive(tensors, tag):
        packet = tensors[0]
        packet.copy_(packets.pop(0))
        return track(packet)

    control.recv_anysource.side_effect = receive
    instance.receive()
    assert not pending and not packets and max(depths) == instance.queue_depth
    assert [call.args[0] for call in instance.native.receive_control.call_args_list] == messages
