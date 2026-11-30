"""Normalized LMS using instantaneous reference energy."""

import numpy as np
from src.baseline import inputs


def nlms(measured, reference, taps, step, epsilon=0.01):
    """Return the cleaned residual (N,) and final coefficients (taps,)."""
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("Expected positive finite epsilon")
    measured, windows = inputs(measured, reference, taps, step)
    weights = np.zeros(taps)
    cleaned = np.empty_like(measured)
    for n, x in enumerate(windows):
        error = measured[n] - weights @ x
        cleaned[n] = error
        weights += (step * error / (epsilon + x @ x)) * x
    return cleaned, weights
