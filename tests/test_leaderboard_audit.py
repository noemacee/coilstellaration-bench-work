"""Pure-NumPy unit tests for leaderboard ONNX audit helpers (zero ORT/JAX dependency)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

try:
    import numpy as np
except ImportError:
    np = None  # type: ignore[assignment]

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))


@unittest.skipIf(np is None, "numpy not installed in bare system python3")
class TestLeaderboardAuditHelpers(unittest.TestCase):
    def test_center_crop_or_pad_5x9_preserves_central_modes(self) -> None:
        from scripts.audit_leaderboard_onnx import center_crop_or_pad_5x9

        rng = np.random.default_rng(7)
        r_big = rng.standard_normal((8, 17))
        z_big = rng.standard_normal((8, 17))
        rc5, zs5 = center_crop_or_pad_5x9(r_big, z_big)
        self.assertEqual(rc5.shape, (5, 9))
        self.assertEqual(zs5.shape, (5, 9))
        np.testing.assert_allclose(rc5, r_big[:5, 4:13].astype(np.float32))
        np.testing.assert_allclose(zs5, z_big[:5, 4:13].astype(np.float32))

        r_sm = rng.standard_normal((3, 5))
        z_sm = rng.standard_normal((3, 5))
        rc_pad, zs_pad = center_crop_or_pad_5x9(r_sm, z_sm)
        self.assertEqual(rc_pad.shape, (5, 9))
        np.testing.assert_allclose(rc_pad[:3, 2:7], r_sm.astype(np.float32))
        np.testing.assert_allclose(zs_pad[:3, 2:7], z_sm.astype(np.float32))
        self.assertEqual(float(np.abs(rc_pad[3:, :]).max()), 0.0)
        self.assertEqual(float(np.abs(rc_pad[:, :2]).max()), 0.0)
        self.assertEqual(float(np.abs(rc_pad[:, 7:]).max()), 0.0)

    def test_pad_coil_fourier_order_preserves_exact_3d_curve(self) -> None:
        from eval import research_bench as rb
        from scripts.audit_leaderboard_onnx import pad_coil_fourier_order

        rng = np.random.default_rng(42)
        cx4 = rng.standard_normal((4, 9))
        cy4 = rng.standard_normal((4, 9))
        cz4 = rng.standard_normal((4, 9))
        cx7 = pad_coil_fourier_order(cx4, 7)
        cy7 = pad_coil_fourier_order(cy4, 7)
        cz7 = pad_coil_fourier_order(cz4, 7)
        self.assertEqual(cx7.shape, (4, 15))

        pts4, d1_4, _, _ = rb.eval_fourier_coils(cx4, cy4, cz4, n_pts=64)
        pts7, d1_7, _, _ = rb.eval_fourier_coils(cx7, cy7, cz7, n_pts=64)
        np.testing.assert_allclose(pts7, pts4, atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(d1_7, d1_4, atol=1e-13, rtol=1e-13)

        cx9 = rng.standard_normal((3, 19))
        cx9_out = pad_coil_fourier_order(cx9, 7)
        self.assertEqual(cx9_out.shape, (3, 19))
        np.testing.assert_allclose(cx9_out, cx9)

    def test_gauge_normalize_currents_for_eval(self) -> None:
        from scripts.audit_leaderboard_onnx import gauge_normalize_currents_for_eval

        u = np.array([1.0, 0.8, 1.2, -0.6], dtype=np.float64)
        u_sc, rescaled, raw_m = gauge_normalize_currents_for_eval(u)
        self.assertTrue(rescaled)
        self.assertAlmostEqual(raw_m, float(np.mean(np.abs(u))), places=12)
        self.assertAlmostEqual(float(np.mean(np.abs(u_sc))), 1e5, places=6)
        np.testing.assert_allclose(u_sc / u_sc[0], u / u[0], atol=1e-12)

        phys = np.array([1.2e6, 0.9e6, 1.1e6], dtype=np.float64)
        phys_sc, rescaled2, _ = gauge_normalize_currents_for_eval(phys)
        self.assertFalse(rescaled2)
        np.testing.assert_allclose(phys_sc, phys)


if __name__ == "__main__":
    unittest.main()
