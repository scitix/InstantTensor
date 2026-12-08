import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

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

    def test_native_reads_above_four_gib(self):
        import ctypes
        import msvcrt
        from ctypes import wintypes
        from instanttensor import _C

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "bytes")
            offset = (1 << 32) + 1
            with path.open("wb") as file:
                # FSCTL_SET_SPARSE keeps the >4 GiB test file a few clusters on NTFS.
                handle = wintypes.HANDLE(msvcrt.get_osfhandle(file.fileno()))
                returned = wintypes.DWORD()
                if not ctypes.windll.kernel32.DeviceIoControl(
                        handle, 0x900C4, None, 0, None, 0, ctypes.byref(returned), None):
                    raise ctypes.WinError()
                file.write(b"abcd")
                file.seek(offset)
                file.write(b"xyz")
            handle = _C.open_file(str(path))
            with self.assertRaisesRegex(ValueError, "outside the file"):
                _C.read_at(handle, offset, 4, 2)
            self.assertEqual(_C.read_at(handle, offset, 3, 2), b"xyz")
            del handle


if __name__ == "__main__":
    unittest.main()
