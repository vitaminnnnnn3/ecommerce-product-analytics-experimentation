"""Bootstrap utilities for experiment revenue analysis."""

import numpy as np


def bootstrap_mean_diff(
    treatment_values,
    control_values,
    n_bootstrap=5000,
    random_state=42,
):
    """Estimate the difference in mean revenue and its percentile CI."""

    treatment_values = np.asarray(treatment_values, dtype=float)
    control_values = np.asarray(control_values, dtype=float)

    if treatment_values.ndim != 1 or control_values.ndim != 1:
        raise ValueError("Treatment and control inputs must be one-dimensional.")

    if treatment_values.size == 0 or control_values.size == 0:
        raise ValueError("Treatment and control inputs must not be empty.")

    if not np.isfinite(treatment_values).all():
        raise ValueError("Treatment values must all be finite.")

    if not np.isfinite(control_values).all():
        raise ValueError("Control values must all be finite.")

    if (
        isinstance(n_bootstrap, (bool, np.bool_))
        or not isinstance(n_bootstrap, (int, np.integer))
        or n_bootstrap <= 0
    ):
        raise ValueError("n_bootstrap must be a positive integer.")

    rng = np.random.default_rng(random_state)
    boot_diffs = np.empty(n_bootstrap, dtype=float)

    for i in range(n_bootstrap):
        treatment_sample = rng.choice(
            treatment_values,
            size=len(treatment_values),
            replace=True,
        )
        control_sample = rng.choice(
            control_values,
            size=len(control_values),
            replace=True,
        )
        boot_diffs[i] = treatment_sample.mean() - control_sample.mean()

    lower, upper = np.percentile(boot_diffs, [2.5, 97.5])

    return {
        "mean_diff": float(np.mean(boot_diffs)),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
    }
