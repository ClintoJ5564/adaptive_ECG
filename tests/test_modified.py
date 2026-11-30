import unittest
import numpy as np
from src.modified import nlms


class NormalizedChecks(unittest.TestCase):
    def test_hand_example(self):
        cleaned, weights = nlms([2, 4], [1, 2], 2, 0.5, 1)
        np.testing.assert_allclose(cleaned, [2, 3])
        np.testing.assert_allclose(weights, [1, 0.25])

    def test_zero_reference(self):
        cleaned, weights = nlms([1, -2], [0, 0], 4, 0.1)
        np.testing.assert_array_equal(cleaned, [1, -2])
        np.testing.assert_array_equal(weights, np.zeros(4))

    def test_reference_gain_invariance_away_from_floor(self):
        rng = np.random.default_rng(15)
        reference = rng.normal(size=300)
        measured = 0.4 * reference + 0.1
        original = measured.copy(), reference.copy()
        first, weights = nlms(measured, reference, 3, 0.2, 1e-12)
        second, scaled_weights = nlms(measured, 10 * reference, 3, 0.2, 1e-12)
        np.testing.assert_allclose(first, second, atol=1e-10)
        np.testing.assert_allclose(weights, 10 * scaled_weights, atol=1e-10)
        np.testing.assert_array_equal(measured, original[0])
        np.testing.assert_array_equal(reference, original[1])
