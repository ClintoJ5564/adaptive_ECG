import json
import unittest
from pathlib import Path

import numpy as np

from src.data import generate
from run_experiments import scores


class DevelopmentChecks(unittest.TestCase):
    def test_gain_step_and_leakage(self):
        cfg = json.loads(Path("configs/final.json").read_text())
        base = cfg["development_seed"], cfg["fs"], cfg["seconds"]
        time, clean, measured, reference = generate(*base, 1, 0)
        _, clean_gain, _, high_gain_reference = generate(*base, 4, 0)
        _, _, leaked_measured, leaked_reference = generate(*base, 1, 2)
        self.assertEqual(time.size, cfg["fs"] * cfg["seconds"])
        for signal in (time, clean, measured, reference):
            self.assertEqual(signal.shape, time.shape)
            self.assertTrue(np.isfinite(signal).all())
        np.testing.assert_array_equal(clean_gain, clean)
        np.testing.assert_array_equal(leaked_measured, measured)
        np.testing.assert_allclose(leaked_reference - reference, 2 * clean)
        np.testing.assert_allclose(high_gain_reference, reference * np.where(time >= 6, 4, 1))
        self.assertAlmostEqual(scores(clean, measured, measured)[2], 0)
