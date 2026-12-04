import unittest

import numpy as np

from compare_backend_logits import compare


class CompareBackendLogitsTests(unittest.TestCase):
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
