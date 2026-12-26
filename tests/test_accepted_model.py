"""Regression tests for the published condition-level model and budgets."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
import accepted_model as model
from _paths import load_json


class AcceptedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = model.rows()
        plus = np.array([r["c1"] for r in cls.rows])
        minus = np.array([r["c2"] for r in cls.rows])
        cls.amps = model.components(plus, minus)
        cls.letters = np.array([r["block"] for r in cls.rows])
        cls.ys = np.array([r["p"] for r in cls.rows])

    def test_condition_aggregates(self):
        self.assertEqual(len(self.rows), 61)
        self.assertEqual(sum(r["n_trials"] for r in self.rows), 4818)
        self.assertEqual(sum(r["n_detected"] for r in self.rows), 2735)
        self.assertEqual(len({r["id"] for r in self.rows}), 61)
        for r in self.rows:
            self.assertEqual(r["p"], r["n_detected"] / r["n_trials"])

    def test_calibrated_components_and_model_predictions(self):
        np.testing.assert_allclose(self.amps, [r["a_hat"] for r in self.rows],
                                   atol=1e-10, rtol=0)
        for system, letter in enumerate("ABC"):
            selected = self.letters == letter
            rates = model.probability(self.amps[selected], system=system)
            expected = [r["prediction"] for r in self.rows if r["block"] == letter]
            np.testing.assert_allclose(rates, expected, atol=1e-9, rtol=0)

    def test_transfer_predictions(self):
        selected = self.letters == "A"
        probabilities = model.probability(self.amps[selected], model.THETA_A, 0)
        expected = [r["transfer_prediction"] for r in self.rows if r["block"] == "A"]
        np.testing.assert_allclose(probabilities, expected, atol=1e-9, rtol=0)
        self.assertAlmostEqual(np.corrcoef(probabilities, self.ys[selected])[0, 1],
                               .889, places=3)

    def test_published_weights_and_thresholds(self):
        wr, ws, k = np.exp(model.THETA[6:9])
        self.assertAlmostEqual(k, 7.06, places=2)
        self.assertAlmostEqual(1 / wr, 1.23, places=2)
        self.assertAlmostEqual(1 / ws, 15.93, places=2)
        for axis, label in enumerate(("Lum", "RG")):
            estimate, interval = model.MODEL["threshold_profiles"][label]
            amplitudes = np.zeros(3)
            amplitudes[axis] = estimate
            self.assertAlmostEqual(float(model.probability(amplitudes, system=2)),
                                   .5, places=7)
            self.assertLess(interval[0], estimate)
            self.assertGreater(interval[1], estimate)
        self.assertAlmostEqual(np.exp(model.THETA_DKL[8]), 2.54, places=2)

    def test_probability_budget_rows(self):
        paths = load_json("accepted_budgets.json")["chromatic_paths"]
        for path in paths:
            previous_distance = -1.
            for budget in sorted(path["budgets"], key=lambda x: x["target_probability"]):
                rgb = np.asarray(budget["linear_RGB_endpoints"])
                self.assertTrue(np.all((rgb >= -1e-9) & (rgb <= 1 + 1e-9)))
                distance = np.linalg.norm(rgb[0] - rgb[1])
                self.assertAlmostEqual(distance, budget["linear_RGB_distance"], places=9)
                self.assertGreaterEqual(distance + 1e-9, previous_distance)
                previous_distance = distance
                predicted = float(model.probability(model.components(*rgb), system=2))
                self.assertLessEqual(predicted, budget["target_probability"] + 1e-7)
                if budget["status"] == "probability_limited":
                    self.assertAlmostEqual(predicted, budget["target_probability"], places=7)


if __name__ == "__main__":
    unittest.main()
