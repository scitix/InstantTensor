import unittest
from unittest import mock

import torch

import instanttensor._internal.loader as impl
from instanttensor._internal import constants


class ChunkLimitTest(unittest.TestCase):
    def test_chunk_size_is_limited_after_page_alignment(self):
        loader = impl.safe_open.__new__(impl.safe_open)
        loader.filename = ["model.safetensors"]
        loader.world_size = 1
        loader.process_group = None
        loader.device = torch.device("cuda:0")

        config = impl.resolve_open_config(
            chunk_size=constants.MAX_CHUNK_SIZE + 1,
            io_depth=1,
            max_free_mem_usage=1.0,
            backend=impl.Backend.URING,
            buffer_size=None, staging_buffer_size=None, device_buffer_size=None,
        )

        with mock.patch.object(impl, "file_in_memory", return_value=False), \
             mock.patch.object(impl, "negotiate_backend", return_value=impl.Backend.URING):
            with self.assertRaisesRegex(ValueError, "after page alignment"):
                loader._determine_io_params(config)


if __name__ == "__main__":
    unittest.main()
