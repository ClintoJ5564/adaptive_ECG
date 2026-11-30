import unittest
import numpy as np
from src.baseline import lms


class BaselineChecks(unittest.TestCase):
    def test_hand_example(self):
        cleaned, weights = lms([2, 4], [1, 2], 2, 0.25)
        np.testing.assert_allclose(cleaned, [2, 3])
        np.testing.assert_allclose(weights, [2, 0.75])

    def test_zero_reference(self):
        measured = np.array([1., -2., 3.])
        cleaned, weights = lms(measured, np.zeros(3), 4, 0.1)
        np.testing.assert_array_equal(cleaned, measured)
        np.testing.assert_array_equal(weights, np.zeros(4))

    def test_identify_known_fir(self):
        rng = np.random.default_rng(42)
        reference = rng.normal(size=2000)
        truth = np.array([0.7, -0.2, 0.3])
        measured = np.convolve(reference, truth)[:reference.size]
        samples = measured.copy(), reference.copy()
        cleaned, weights = lms(measured, reference, 3, 0.02)
        np.testing.assert_allclose(weights, truth, atol=1e-9)
        np.testing.assert_allclose(cleaned[-100:], 0, atol=1e-9)
        np.testing.assert_array_equal(measured, samples[0])
        np.testing.assert_array_equal(reference, samples[1])
