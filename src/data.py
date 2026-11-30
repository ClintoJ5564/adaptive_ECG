"""Generate synthetic ECG-like traces with known clean ground truth."""
import numpy as np


def generate(seed, fs, seconds, gain, leakage):
    """Return time (s), clean and measured signals (mV), and reference (arb.)."""
    rng = np.random.default_rng(seed)
    time = np.arange(fs * seconds) / fs
    clean = np.zeros_like(time)
    beat = 0.45
    while beat < seconds + 0.25:
        amplitude = rng.uniform(0.85, 1.15)
        for offset, height, width in (
            (-0.18, 0.12, 0.037), (-0.035, -0.16, 0.011),
            (0, 1, 0.012), (0.035, -0.23, 0.013), (0.25, 0.26, 0.062)
        ):
            clean += amplitude * height * np.exp(-0.5 * ((time - beat - offset) / width) ** 2)
        beat += rng.uniform(0.72, 0.98)
    clean -= clean.mean()
    phase = rng.uniform(0, 2 * np.pi)
    source = np.sin(2 * np.pi * 50 * time + phase) + 0.45 * rng.standard_normal(time.size)
    source[time >= seconds / 2] *= gain
    interference = np.convolve(source, [0.5, -0.25, 0.18])[:time.size]
    measured = clean + interference + 0.035 * rng.standard_normal(time.size)
    return time, clean, measured, source + leakage * clean
