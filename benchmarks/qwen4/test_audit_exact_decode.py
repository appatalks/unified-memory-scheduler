import unittest

import numpy as np

from audit_exact_decode import decode_blocks, require_equal, reorder_v


class ExactDecodeAuditTests(unittest.TestCase):
    def test_v_head_reordering_preserves_values_on_rows_and_columns(self):
        source = np.arange(8, dtype=np.float32).reshape(4, 2)
        np.testing.assert_array_equal(reorder_v(source, 0, 2, 4, 1), source[[0, 2, 1, 3]])
        np.testing.assert_array_equal(reorder_v(source.T, 1, 2, 4, 1), source[[0, 2, 1, 3]].T)

    def test_independent_block_decode_checks_orientation_and_every_value(self):
        weight = np.arange(16, dtype=np.float32).reshape(4, 4)
        scale = np.array([[1, 2], [4, 8]], dtype=np.float32)
        expected = weight * np.array([[1, 1, 2, 2], [1, 1, 2, 2],
                                      [4, 4, 8, 8], [4, 4, 8, 8]], dtype=np.float32)
        actual = decode_blocks(weight, scale, (2, 2))
        require_equal(expected, actual, "fixture")
        actual[3, 3] += 1
        with self.assertRaises(ValueError):
            require_equal(expected, actual, "changed coefficient")


if __name__ == "__main__":
    unittest.main()
