from contextlib import nullcontext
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
    monkeypatch.setattr(torch.cuda, 'device', lambda _: nullcontext())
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
