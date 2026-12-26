"""Regression tests for the stimulus design, without trial-level data."""
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "figures"))
import fine_loci

C = fine_loci.cfvi_c


class StimulusDesignTests(unittest.TestCase):
    def test_normalized_gray_contrasts(self):
        self.assertTrue(np.allclose(C.amplitudes([.5] * 3, [.3] * 3), [.5, 0, 0]))
        self.assertTrue(np.allclose(C.decompose([.5] * 3, [.3] * 3)[:3], [.5, 0, 0]))
        with self.assertRaises(ValueError):
            C.decompose([0, 0, 0], [0, 0, 0])

    def test_synthesis_inverts_decomposition(self):
        rng = np.random.default_rng(22)
        for center, desired in zip(rng.uniform(.3, .7, (100, 3)),
                                   rng.uniform(-.15, .15, (100, 3))):
            a, b = C.synth(*desired, center=center)
            np.testing.assert_allclose((a + b) / 2, center, atol=1e-12)
            np.testing.assert_allclose(C.decompose(a, b)[:3], desired, atol=1e-12)
            np.testing.assert_allclose(C.amplitudes(a, b), np.abs(desired), atol=1e-12)

    def test_framebuffer_rounding(self):
        # The negative red endpoint at System C (Lum=0, RG=.13) is a
        # regression case for the four-decimal stimulus-table rounding.
        a, b = C.synth(0, .13, 0)
        self.assertEqual(C.srgb_codes(b)[0], 104)
        self.assertEqual(C.framebuffer_codes(b)[0], 103)
        with self.assertRaises(ValueError):
            C.framebuffer_codes([1.01, .1, .4])

    def test_every_recorded_pair(self):
        rows = fine_loci.conditions()
        self.assertEqual(len(rows), 61)
        count = 0
        for row in rows:
            with self.subTest(system=row["block"], radius=row.get("radius"),
                              ellipse=row.get("ellipse"), rg=row["nom_RG"]):
                if row["block"] == "A":
                    a, b, *_ = fine_loci.solve_pair(row["ellipse"], row["radius"])
                    self.assertLess(abs(C.decompose(a, b)[0]), 1e-6)
                else:
                    a, b = C.synth(row["nom_Lum"], row["nom_RG"], row["nom_S"])
                count += fine_loci.validate_condition(row, [a, b])
        self.assertEqual(count, 366)

    def test_luminance_regression_is_detected(self):
        row = next(r for r in fine_loci.conditions("A")
                   if (r["ellipse"], r["radius"]) == (13, 50))
        a, b, *_ = fine_loci.solve_pair(row["ellipse"], row["radius"])
        wrong_a, wrong_b, *_ = fine_loci.pair(row["ellipse"], row["radius"], 0)
        self.assertTrue(np.allclose(fine_loci.rgb_to_xy(a), fine_loci.rgb_to_xy(wrong_a)))
        self.assertTrue(np.allclose(fine_loci.rgb_to_xy(b), fine_loci.rgb_to_xy(wrong_b)))
        with self.assertRaises(ValueError):
            fine_loci.validate_condition(row, [wrong_a, wrong_b])
        with self.assertRaises(ValueError):
            fine_loci.solve_pair(14, 30)

    def test_solver_rejects_unconverged_results(self):
        u0, v0, a, b, angle = fine_loci.mn.transform_ellipse(
            *fine_loci.mn.ELLIPSE_XY[12]
        )
        ellipse = (a, b, angle)
        gradient = fine_loci.hk.compute_jacobian_JHK(u0, v0)
        with self.assertRaises(fine_loci.hk.SolverConvergenceError):
            fine_loci.hk.nested_newton(u0, v0, ellipse, 50, 0, gradient, max_iter=0)

    def test_default_solver_is_independent_of_batch_order(self):
        u0, v0, a, b, angle = fine_loci.mn.transform_ellipse(
            *fine_loci.mn.ELLIPSE_XY[12]
        )
        ellipse = (a, b, angle)
        gradient = fine_loci.hk.compute_jacobian_JHK(u0, v0)
        alone = fine_loci.hk.solve_twostage(u0, v0, ellipse, gradient, [50])[0]
        batch = fine_loci.hk.solve_twostage(u0, v0, ellipse, gradient, [10, 50])[-1]
        self.assertEqual(alone["theta"], batch["theta"])
        self.assertEqual(alone["dY"], batch["dY"])


if __name__ == "__main__":
    unittest.main()
