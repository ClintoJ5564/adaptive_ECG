"""Causal fixed-step least-mean-squares cancellation."""

import numpy as np


def inputs(measured, reference, taps, step):
    """Validate two equal-length vectors and arrange zero-padded causal windows."""
    measured, reference = (np.asarray(signal, dtype=float)
                           for signal in (measured, reference))
    if measured.ndim != 1 or measured.shape != reference.shape or not measured.size:
        raise ValueError("Expected two nonempty vectors of equal length")
    if not np.isfinite(measured).all() or not np.isfinite(reference).all():
        raise ValueError("Expected finite samples")
    if not isinstance(taps, int) or taps < 1 or not np.isfinite(step) or step <= 0:
        raise ValueError("Expected positive tap count and step")
    padded = np.pad(reference, (taps - 1, 0))
    windows = np.lib.stride_tricks.sliding_window_view(padded, taps)[:, ::-1]
    return measured, windows


def lms(measured, reference, taps, step):
    """Return the cleaned residual (N,) and final coefficients (taps,)."""
    measured, windows = inputs(measured, reference, taps, step)
    weights = np.zeros(taps)
    cleaned = np.empty_like(measured)
    for n, x in enumerate(windows):
        error = measured[n] - weights @ x
        cleaned[n] = error
        weights += (step * error) * x
    return cleaned, weights
