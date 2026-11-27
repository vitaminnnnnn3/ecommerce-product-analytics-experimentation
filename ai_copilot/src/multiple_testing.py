"""Utilities for multiple-hypothesis testing."""


import math


def holm_adjust(p_values):
    """Return Holm-adjusted p-values in the same order as the input."""

    values = list(p_values)

    if not values:
        return []

    for p_value in values:
        if (
            isinstance(p_value, bool)
            or not isinstance(p_value, (int, float))
            or not math.isfinite(p_value)
            or not 0 <= p_value <= 1
        ):
            raise ValueError("P-values must be finite numbers between 0 and 1.")

    count = len(values)
    ordered = sorted(enumerate(values), key=lambda item: item[1])

    adjusted = [0.0] * count
    running_max = 0.0

    for rank, (original_index, p_value) in enumerate(ordered):
        multiplier = count - rank
        candidate = min(1.0, multiplier * p_value)
        running_max = max(running_max, candidate)
        adjusted[original_index] = running_max

    return adjusted
