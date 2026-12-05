import unittest

from exact_fp8 import verify_products


class ExactFP8Tests(unittest.TestCase):
    def test_exact_widening_accepts_representable_products(self):
        self.assertEqual(verify_products([0.5, 0.000400543212890625], [0, -448, 1.125]), 6)

    def test_rounding_or_nonfinite_input_cannot_be_claimed_exact(self):
        with self.assertRaisesRegex(ValueError, "cannot be represented exactly"):
            verify_products([1 + 2**-23], [1.125])
        with self.assertRaises(ValueError):
            verify_products([float("nan")], [1])


if __name__ == "__main__":
    unittest.main()
