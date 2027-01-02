from contextlib import ExitStack, contextmanager
import math
import unittest
from unittest import mock

import torch

import instanttensor._internal.loader as impl
from instanttensor._internal.resources import ResourceBudget


class LoaderTimingTest(unittest.TestCase):
    @contextmanager
    def timed_loader(self, load_now):
        self.now = 1000.0

        def timed(seconds, result=None):
            def call(*args, **kwargs):
                self.now += seconds
                return result
            return call

        metadata = {
            "first": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "second": {"dtype": "F32", "shape": [1], "data_offsets": [4, 8]},
        }
        with ExitStack() as stack:
            stack.enter_context(mock.patch.object(impl.time, "perf_counter", side_effect=lambda: self.now))
            stack.enter_context(mock.patch.object(impl, "env_debug", return_value=True))
            stack.enter_context(mock.patch.object(torch.cuda, "device"))
            log = stack.enter_context(mock.patch.object(impl, "debug_log"))
            stack.enter_context(mock.patch.object(impl, "file_in_memory", return_value=False))
            stack.enter_context(mock.patch.object(impl, "negotiate_resources",
                side_effect=timed(2, ResourceBudget(8, 1 << 30, 1 << 30, 1))))
            stack.enter_context(mock.patch.object(impl, "negotiate_backend",
                side_effect=timed(3, impl.Backend.URING)))
            stack.enter_context(mock.patch.object(impl.safe_open, "_read_metadata",
                side_effect=timed(5, [(None, metadata, 8)])))
            check = stack.enter_context(mock.patch.object(impl.safe_open, "_check_open_params",
                side_effect=timed(4)))
            native = mock.Mock(num_comm=0)
            native.close.side_effect = timed(11)
            native.next.side_effect = [(i, torch.zeros(4, dtype=torch.uint8)) for i in range(2)]
            stack.enter_context(mock.patch.object(impl._C, "Loader", side_effect=timed(7, native)))
            stream = mock.Mock()
            stream.synchronize.side_effect = timed(13)
            stack.enter_context(mock.patch.object(impl.torch.cuda, "current_stream", return_value=stream))
            loader = impl.safe_open("unused.safetensors", "pt", "cuda:0",
                backend=impl.Backend.URING, load_now=load_now, chunk_size=4096,
                io_depth=1, buffer_size=4096)
            self.assertEqual(check.call_count, int(load_now))
            yield loader, log
            self.assertEqual(check.call_count, 1)

    def logged_values(self, log, prefix):
        return next(call.args[1:] for call in log.call_args_list if call.args[0].startswith(prefix))

    def test_config_logged_once_on_open(self):
        for load_now in (True, False):
            with self.subTest(load_now=load_now), self.timed_loader(load_now) as (loader, log):
                def configs():
                    return [call.args[0] % call.args[1:] for call in log.call_args_list
                            if call.args[0].startswith("Config:")]

                self.assertEqual(len(configs()), int(load_now))
                with loader:
                    pass
                config, = configs()
                self.assertIn("rank=0/1, device=0, backend=URING", config)
                self.assertIn("io_depth=1, chunk_size=4096 bytes", config)
                self.assertIn(f"staging_buffer_size={loader.staging_buffer_size} bytes", config)
                self.assertIn(f"device_buffer_size={loader.device_buffer_size} bytes", config)
                self.assertIn(f"copy={loader.copy}", config)
                self.assertIn("transfer_backend=None", config)
                self.assertIn("num_comm=0", config)

    def test_delayed_entry_and_exception_keep_stage_boundaries(self):
        for load_now in (True, False):
            for fail in (False, True):
                with self.subTest(load_now=load_now, fail=fail), self.timed_loader(load_now) as (loader, log):
                    self.now += 100  # Time spent by the caller before entering with.
                    try:
                        with loader:
                            self.now += 17
                            if fail:
                                raise ValueError("consumer failed")
                    except ValueError as error:
                        self.assertTrue(fail)
                        self.assertEqual(str(error), "consumer failed")
                    total, prepare, outside, opened, load, closed = self.logged_values(log, "Time:")
                    self.assertEqual((prepare, outside, opened, load, closed), (10, 100, 11, 30, 11))
                    self.assertEqual(total, prepare + outside + opened + load + closed)
                    self.assertEqual(self.logged_values(log, "Prepare time:"), (2, 3, 5, 0))

    def test_close_without_enter_reports_available_timings(self):
        with self.timed_loader(True) as (loader, log):
            self.now += 100
            loader._close()
            total, prepare, outside, opened, load, closed = self.logged_values(log, "Time:")
            self.assertEqual((total, prepare, opened, closed), (145, 10, 11, 11))
            self.assertTrue(math.isnan(outside))
            self.assertTrue(math.isnan(load))
            throughput, load_throughput, yielded = self.logged_values(log, "Throughput:")
            self.assertEqual((throughput, yielded), (0, 0))
            self.assertTrue(math.isnan(load_throughput))

    def test_throughput_counts_only_yielded_tensors(self):
        for count in (0, 1, 2):
            with self.subTest(count=count), self.timed_loader(True) as (loader, log):
                with loader:
                    tensors = loader.tensors()
                    for _ in range(count):
                        next(tensors)
                total_seconds = self.logged_values(log, "Time:")[0]
                load_seconds = self.logged_values(log, "Time:")[4]
                throughput, load_throughput, yielded_bytes = self.logged_values(log, "Throughput:")
                self.assertEqual(yielded_bytes, count * 4)
                self.assertEqual(throughput, count * 4e-9 / total_seconds)
                self.assertEqual(load_throughput, count * 4e-9 / load_seconds)


if __name__ == "__main__":
    unittest.main()
