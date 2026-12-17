import json
import os
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from instanttensor import Backend, BackendPolicy, safe_open


def write_shard(path, header, payload):
    header = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header + payload)
    return str(path)


@unittest.skipUnless(sys.platform == "win32", "requires the native Win32 reader")
class WindowsWheelTest(unittest.TestCase):
    def test_selected_tensors_across_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            first = write_shard(Path(tmp, "a-\u03bb.safetensors"), {
                "__metadata__": {"format": "pt"},
                "skip": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
                "keep.a": {"dtype": "I32", "shape": [2], "data_offsets": [1, 9]},
            }, b"x" + struct.pack("<ii", -3, 42))
            second = write_shard(Path(tmp, "b.safetensors"), {
                "keep.b": {"dtype": "F32", "shape": [], "data_offsets": [0, 4]},
                "keep.empty": {"dtype": "I8", "shape": [0], "data_offsets": [4, 4]},
            }, struct.pack("<f", 0.5))
            with safe_open([second, first], "pt", "cpu", backend=BackendPolicy.BUFFERED,
                           tensor_filter=["keep.*"], load_now=False, chunk_size=3) as loader:
                self.assertEqual(loader.backend, Backend.WIN32)
                self.assertEqual(loader.keys(), ["keep.a", "keep.b", "keep.empty"])
                self.assertEqual(loader.metadata(), {"format": "pt"})
                tensors = dict(loader.tensors())
        self.assertEqual(tensors["keep.a"].tolist(), [-3, 42])
        self.assertEqual(tensors["keep.b"].item(), 0.5)
        self.assertEqual(tensors["keep.empty"].shape, (0,))

    def test_bad_tensor_extent_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_shard(Path(tmp, "invalid"), {
                "bad": {"dtype": "I32", "shape": [2], "data_offsets": [0, 4]},
            }, bytes(4))
            with safe_open(path, "pt", "cpu") as loader:
                self.assertIsNone(loader.metadata())
                with self.assertRaisesRegex(ValueError, "shape or byte range"):
                    list(loader.tensors())

    def test_win32_chunk_size_must_fit_a_positive_dword(self):
        for size in (0, -1, 1 << 32):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, "chunk_size"):
                safe_open([], "pt", "cpu", chunk_size=size)

    def test_overlapped_chunks_preserve_order_and_tail(self):
        payload = bytes(range(251)) * 313
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"INSTANTTENSOR_IO_DEPTH": "3"}):
            path = write_shard(Path(tmp, "weights"), {
                "w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
            }, payload)
            for depth in (None, 1, 8):
                with self.subTest(depth=depth), safe_open(path, "pt", "cpu", chunk_size=4096,
                                                         io_depth=depth) as loader:
                    self.assertEqual(loader.io_depth, 3 if depth is None else depth)
                    self.assertEqual(bytes(dict(loader.tensors())["w"].tolist()), payload)

    def test_invalid_io_depth_is_rejected(self):
        for depth in (0, -1, 1025, 1.5):
            with self.subTest(depth=depth), self.assertRaisesRegex(ValueError, "io_depth"):
                safe_open([], "pt", "cpu", io_depth=depth)

    def test_backend_names_and_buffered_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_shard(Path(tmp, "weights"), {
                "w": {"dtype": "I32", "shape": [1], "data_offsets": [0, 4]},
            }, struct.pack("<i", 42))
            for name in ("IOCP", "IOCP_BUFFERED", "WIN32", "BUFFERED"):
                with self.subTest(name=name), patch.dict(os.environ, {"INSTANTTENSOR_BACKEND": name}):
                    with safe_open(path, "pt", "cpu") as loader:
                        self.assertEqual(loader.backend, Backend.IOCP if name == "IOCP" else Backend.IOCP_BUFFERED)
                        self.assertEqual(dict(loader.tensors())["w"].item(), 42)

    def test_direct_io_unaligned_filtered_shards_and_ring_wrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths, expected = [], {}
            for shard in range(2):
                payload = bytearray()
                header = {}
                for i in range(24):
                    name = f"keep.{shard}.{i}" if i % 3 else f"skip.{shard}.{i}"
                    size = (1, 4095, 8193)[i % 3]
                    start = len(payload)
                    payload.extend(bytes([shard * 24 + i]) * size)
                    header[name] = {"dtype": "U8", "shape": [size], "data_offsets": [start, len(payload)]}
                    if i % 3:
                        expected[name] = payload[start:]
                paths.append(write_shard(Path(tmp, str(shard)), header, payload))
            with safe_open(paths, "pt", "cpu", backend=Backend.IOCP, tensor_filter=["keep.*"],
                           chunk_size=4097, io_depth=2) as loader:
                self.assertLess(loader.buffer_size, loader.total_tensor_size)
                result = dict(loader.tensors())
            self.assertEqual(result.keys(), expected.keys())
            for name, tensor in result.items():
                self.assertEqual(bytes(tensor.tolist()), expected[name])

    def test_read_error_drains_pending_chunks_before_close(self):
        import msvcrt

        with tempfile.TemporaryDirectory() as tmp:
            payload = bytes(range(251)) * 256
            path = write_shard(Path(tmp, "weights"), {
                "w": {"dtype": "U8", "shape": [len(payload)], "data_offsets": [0, len(payload)]},
            }, payload)
            for backend in (Backend.IOCP_BUFFERED, Backend.IOCP):
                with self.subTest(backend=backend):
                    loader = safe_open(path, "pt", "cpu", chunk_size=4096, io_depth=4,
                                       backend=backend, load_now=False)
                    with open(path, "rb") as locked:
                        locked.seek(os.path.getsize(path) - len(payload) + 4096)
                        msvcrt.locking(locked.fileno(), msvcrt.LK_NBLCK, 4096)
                        with loader, self.assertRaises(OSError) as error:
                            next(loader.tensors())
                        self.assertEqual(error.exception.winerror, 33)  # ERROR_LOCK_VIOLATION
                    with safe_open(path, "pt", "cpu", chunk_size=4096, io_depth=4, backend=backend) as loader:
                        self.assertEqual(bytes(dict(loader.tensors())["w"].tolist()), payload)

    def test_owning_tensors_survive_ring_reuse_and_close(self):
        with tempfile.TemporaryDirectory() as tmp:
            header = {str(i): {"dtype": "U8", "shape": [4096], "data_offsets": [4096 * i, 4096 * (i + 1)]}
                      for i in range(12)}
            payload = b"".join(bytes([i]) * 4096 for i in range(12))
            path = write_shard(Path(tmp, "weights"), header, payload)
            with safe_open(path, "pt", "cpu", chunk_size=1024, io_depth=2, copy=False) as loader:
                self.assertLess(loader.buffer_size, loader.total_tensor_size)
                tensors = dict(loader.tensors())
            self.assertEqual(tensors.keys(), header.keys())
            for name, tensor in tensors.items():
                self.assertTrue(torch.all(tensor == int(name)))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cpu_and_cuda_loaders_keep_separate_dlpack_devices(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_shard(Path(tmp, "weights"), {
                "w": {"dtype": "I32", "shape": [2], "data_offsets": [0, 8]},
            }, struct.pack("<ii", -3, 42))
            with safe_open(path, "pt", "cpu") as cpu, safe_open(path, "pt", "cuda", chunk_size=3,
                                                               backend=Backend.IOCP) as gpu:
                host = dict(cpu.tensors())["w"]
                device = dict(gpu.tensors())["w"]
            self.assertEqual(host.device.type, "cpu")
            self.assertEqual(device.device.type, "cuda")
            self.assertEqual(host.tolist(), [-3, 42])
            self.assertTrue(torch.equal(host, device.cpu()))

    def test_linux_options_and_process_groups_are_rejected(self):
        for option in ("buffer_size", "concurrency", "max_free_mem_usage"):
            with self.subTest(option=option), self.assertRaisesRegex(ValueError, option):
                safe_open([], "pt", "cpu", **{option: 1})
        with self.assertRaisesRegex(ValueError, "distributed"):
            safe_open([], "pt", "cpu", process_group=object())

    def test_deferred_open_reports_missing_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_shard(Path(tmp, "weights"), {
                "one": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            }, b"x")
            loader = safe_open(path, "pt", "cpu", load_now=False)
            with self.assertRaisesRegex(RuntimeError, "requires an open"):
                next(loader.tensors())
            Path(path).unlink()
            with self.assertRaises(FileNotFoundError) as error, loader:
                self.fail("Win32 open unexpectedly succeeded")
            self.assertEqual(error.exception.filename, path)

    def test_native_reads_above_four_gib(self):
        import ctypes
        import msvcrt
        from ctypes import wintypes

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bytes")
            offset = (1 << 32) + 1
            header = json.dumps({
                "skip": {"dtype": "U8", "shape": [offset], "data_offsets": [0, offset]},
                "tail": {"dtype": "U8", "shape": [3], "data_offsets": [offset, offset + 3]},
            }).encode("utf-8")
            with path.open("wb") as file:
                # FSCTL_SET_SPARSE keeps the >4 GiB test file a few clusters on NTFS.
                handle = wintypes.HANDLE(msvcrt.get_osfhandle(file.fileno()))
                returned = wintypes.DWORD()
                if not ctypes.windll.kernel32.DeviceIoControl(
                        handle, 0x900C4, None, 0, None, 0, ctypes.byref(returned), None):
                    raise ctypes.WinError()
                file.write(struct.pack("<Q", len(header)) + header)
                file.seek(8 + len(header) + offset)
                file.write(b"xyz")
            for backend in (Backend.IOCP_BUFFERED, Backend.IOCP):
                with self.subTest(backend=backend), safe_open(str(path), "pt", "cpu", backend=backend,
                                                            tensor_filter=["tail"], chunk_size=2) as loader:
                    self.assertEqual(bytes(dict(loader.tensors())["tail"].tolist()), b"xyz")

    def test_deferred_open_rechecks_file_size(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_shard(Path(tmp, "weights"), {
                "one": {"dtype": "U8", "shape": [1], "data_offsets": [0, 1]},
            }, b"x")
            loader = safe_open(path, "pt", "cpu", load_now=False)
            Path(path).write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "outside the file"), loader:
                self.fail("Truncated shard unexpectedly opened")


if __name__ == "__main__":
    unittest.main()
