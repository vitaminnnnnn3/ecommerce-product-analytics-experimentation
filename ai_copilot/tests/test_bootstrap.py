"""Offline tests for bootstrap revenue analysis."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.bootstrap import bootstrap_mean_diff


class BootstrapMeanDiffTests(unittest.TestCase):
    def setUp(self):
        self.treatment = np.array([0.0, 0.0, 10.0, 20.0])
        self.control = np.array([0.0, 0.0, 0.0, 8.0])

    def test_valid_input_returns_expected_fields(self):
        result = bootstrap_mean_diff(
            self.treatment,
            self.control,
            n_bootstrap=500,
            random_state=42,
        )

        self.assertEqual(
            set(result),
            {"mean_diff", "ci_lower", "ci_upper"},
        )
        self.assertTrue(all(np.isfinite(list(result.values()))))
        self.assertLessEqual(result["ci_lower"], result["ci_upper"])

    def test_same_seed_produces_same_result(self):
        first = bootstrap_mean_diff(
            self.treatment,
            self.control,
            n_bootstrap=500,
            random_state=42,
        )
        second = bootstrap_mean_diff(
            self.treatment,
            self.control,
            n_bootstrap=500,
            random_state=42,
        )

        self.assertEqual(first, second)

    def test_empty_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            bootstrap_mean_diff([], self.control, n_bootstrap=100)

        with self.assertRaisesRegex(ValueError, "must not be empty"):
            bootstrap_mean_diff(self.treatment, [], n_bootstrap=100)

    def test_non_finite_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Treatment values must all be finite"):
            bootstrap_mean_diff(
                [1.0, np.nan],
                self.control,
                n_bootstrap=100,
            )

        with self.assertRaisesRegex(ValueError, "Control values must all be finite"):
            bootstrap_mean_diff(
                self.treatment,
                [1.0, np.inf],
                n_bootstrap=100,
            )

    def test_non_positive_or_non_integer_bootstrap_count_is_rejected(self):
        for count in (0, -1, 1.5, True):
            with self.subTest(count=count):
                with self.assertRaisesRegex(ValueError, "positive integer"):
                    bootstrap_mean_diff(
                        self.treatment,
                        self.control,
                        n_bootstrap=count,
                    )

    def test_multidimensional_input_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            bootstrap_mean_diff(
                [[1.0, 2.0]],
                self.control,
                n_bootstrap=100,
            )


if __name__ == "__main__":
    unittest.main()
