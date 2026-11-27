"""Tests for multiple-hypothesis correction."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.multiple_testing import holm_adjust


class HolmAdjustmentTests(unittest.TestCase):
    def test_adjusted_p_values_are_bounded_and_not_smaller(self):
        p_values = [0.001, 0.02, 0.04, 0.20]

        adjusted = holm_adjust(p_values)

        self.assertEqual(len(adjusted), len(p_values))
        self.assertTrue(all(0 <= p <= 1 for p in adjusted))
        self.assertTrue(
            all(adjusted_p >= raw_p
                for adjusted_p, raw_p in zip(adjusted, p_values))
        )

    def test_adjustment_preserves_original_order(self):
        p_values = [0.04, 0.001, 0.20, 0.02]

        adjusted = holm_adjust(p_values)

        expected = [0.08, 0.004, 0.20, 0.06]
        for actual, target in zip(adjusted, expected):
            self.assertAlmostEqual(actual, target)

    def test_empty_input_returns_empty_list(self):
        self.assertEqual(holm_adjust([]), [])

    def test_invalid_p_values_are_rejected(self):
        for p_values in ([-0.1, 0.2], [0.2, 1.1], [0.2, float("nan")]):
            with self.subTest(p_values=p_values):
                with self.assertRaises(ValueError):
                    holm_adjust(p_values)


if __name__ == "__main__":
    unittest.main()
