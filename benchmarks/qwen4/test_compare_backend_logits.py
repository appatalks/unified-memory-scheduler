import unittest
from pathlib import Path
import tempfile

import numpy as np

from compare_backend_logits import compare, read_capture, verify_activation


class CompareBackendLogitsTests(unittest.TestCase):
    def test_partial_cache_coverage_is_not_a_matched_gpu_control(self):
        complete = ("load_tensors: offloaded 41/41 layers to GPU\n"
                    "load_tensors: CUDA0 model buffer size = 2581.46 MiB\n"
                    "impl: CUDA0 MoE cache size = 971.78 MiB\n")
        verify_activation(complete, 41, 1024)
        with self.assertRaisesRegex(RuntimeError, "incomplete layer coverage"):
            verify_activation(complete + "impl: MoE cache budget is too small for 1 layers, they are not cached\n",
                              41, 1024)

    def test_long_capture_retains_all_positions_and_rejects_truncation(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "capture.bin"
            with path.open("wb") as stream:
                np.array([256, 2], dtype="<i4").tofile(stream)
                np.arange(256, dtype="<i4").tofile(stream)
                np.ones((256, 2), dtype="<f4").tofile(stream)
            tokens, rows = read_capture(path)
            self.assertEqual(len(tokens), 256)
            self.assertEqual(rows.shape, (256, 2))
            with path.open("r+b") as stream:
                stream.truncate(path.stat().st_size - 4)
            with self.assertRaises(ValueError):
                read_capture(path)

    def test_equal_and_changed_logits_obey_the_numerical_gate(self):
        tokens = np.array([3], dtype=np.int32)
        reference = np.array([[1.0, -2.0]], dtype=np.float32)
        self.assertTrue(compare((tokens, reference), (tokens, reference))[0]["passes"])
        changed = np.array([[1.02, -2.0]], dtype=np.float32)
        self.assertFalse(compare((tokens, reference), (tokens, changed))[0]["passes"])

    def test_different_tokenization_is_not_compared(self):
        logits = np.array([[1.0, 0.0]], dtype=np.float32)
        with self.assertRaises(ValueError):
            compare((np.array([3]), logits), (np.array([4]), logits))


if __name__ == "__main__":
    unittest.main()
