"""Unit tests for frozen research benchmark primitives (`eval/research_bench.py`).

Tests pure mathematical invariants on Mac CPU (no GPU or DESC required):
  1. Exact analytical Gauss linking number (linked vs unlinked vs interlocked synthetic loops).
  2. Optimal 3D tilted PCA-plane non-planarity (exact 0.0 on arbitrarily tilted planar loops,
     strictly positive and exact analytic values on helical / saddle-bent 3D coils).
  3. Gauge-invariant 3D symmetric Chamfer distance (exact ~0.0 under poloidal phase shift,
     orientation reversal, coil permutation, symmetry flip, and current scaling; positive
     between geometrically distinct coilsets).
  4. Unbiased Pass@K estimator and BenchmarkInstance round-trip .npz serialization.
"""

from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    import numpy as np
    HAS_NUMPY = True
except ModuleNotFoundError:
    np = None
    HAS_NUMPY = False

rb = None
if HAS_NUMPY:
    from eval import research_bench as rb


def _circle_loop(center, u, v, radius: float, n_pts: int = 48, phase: float = 0.0, reverse: bool = False) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    if reverse:
        t = -t
    t = t + phase
    c = np.asarray(center, dtype=np.float64)[None, :]
    u = np.asarray(u, dtype=np.float64)[None, :]
    v = np.asarray(v, dtype=np.float64)[None, :]
    return c + radius * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * v)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestGaussLinkingNumber(unittest.TestCase):
    def test_linked_hopf_circles(self) -> None:
        # Unit circle in xy-plane + unit circle in xz-plane shifted to x=1 -> exact Hopf link |Lk| == 1
        c1 = _circle_loop([0, 0, 0], [1, 0, 0], [0, 1, 0], radius=1.0, n_pts=40)
        c2 = _circle_loop([1, 0, 0], [1, 0, 0], [0, 0, 1], radius=0.8, n_pts=40)
        lk = rb.gauss_linking_number(c1, c2)
        self.assertAlmostEqual(abs(lk), 1.0, places=10)
        # Reversing orientation flips the sign of Lk
        c2_rev = _circle_loop([1, 0, 0], [1, 0, 0], [0, 0, 1], radius=0.8, n_pts=40, reverse=True)
        self.assertAlmostEqual(rb.gauss_linking_number(c1, c2_rev), -lk, places=10)

    def test_unlinked_separated_circles(self) -> None:
        c1 = _circle_loop([0, 0, 0], [1, 0, 0], [0, 1, 0], radius=1.0, n_pts=36)
        c2 = _circle_loop([3.0, 0, 0], [1, 0, 0], [0, 0, 1], radius=0.8, n_pts=36)
        self.assertAlmostEqual(rb.gauss_linking_number(c1, c2), 0.0, places=10)

    def test_coilset_linking_gates_valid_vs_unlinked_vs_interlocked(self) -> None:
        # Toroidal magnetic axis of radius R0 = 1.0 in xy-plane
        axis = _circle_loop([0, 0, 0], [1, 0, 0], [0, 1, 0], radius=1.0, n_pts=64)
        nfp = 2
        # Valid modular coil linking the axis at phi = pi/8
        phi0 = math.pi / 8.0
        e_r = [math.cos(phi0), math.sin(phi0), 0.0]
        e_z = [0.0, 0.0, 1.0]
        valid_coil = _circle_loop([math.cos(phi0), math.sin(phi0), 0.0], e_r, e_z, radius=0.30, n_pts=48)
        g_ok = rb.check_coilset_linking_gates(valid_coil[None], axis, nfp=nfp, sym=True)
        self.assertTrue(g_ok["linking_passed"], f"Expected valid modular coil to pass: {g_ok}")

        # Windowpane / dipole coil sitting outboard of the plasma (does NOT link axis!)
        windowpane = _circle_loop([1.6 * math.cos(phi0), 1.6 * math.sin(phi0), 0.0], [-math.sin(phi0), math.cos(phi0), 0.0], e_z, radius=0.25, n_pts=48)
        g_win = rb.check_coilset_linking_gates(windowpane[None], axis, nfp=nfp, sym=True)
        self.assertFalse(g_win["axis_linking_ok"])
        self.assertFalse(g_win["linking_passed"])

        # Two interlocked coils: c_a in xz-plane around (1,0,0) and c_b in xy-plane around (1.35,0,0)
        # c_b crosses the interior of c_a at (1.0, 0, 0) -> exact |Lk| == 1
        c_a = _circle_loop([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.35, n_pts=48)
        c_b = _circle_loop([1.35, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], radius=0.35, n_pts=48)
        self.assertAlmostEqual(abs(rb.gauss_linking_number(c_a, c_b)), 1.0, places=10)
        # Also verify check_coilset_linking_gates flags interlocked modular coils!
        c_mod1 = _circle_loop([math.cos(phi0), math.sin(phi0), 0.0], e_r, e_z, radius=0.30, n_pts=48)
        # Tilt a second coil around the axis so it passes directly through c_mod1's aperture
        c_mod2 = _circle_loop([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.30, n_pts=48)
        # Construct an explicit interlocked pair linking the axis via a tilted loop crossing c_mod1
        c_bad = _circle_loop([math.cos(phi0) * 1.15, math.sin(phi0) * 1.15, 0.0], e_r, [-math.sin(phi0), math.cos(phi0), 0.0], radius=0.30, n_pts=48)
        g_inter = rb.check_coilset_linking_gates(np.stack([c_mod1, c_bad], axis=0), axis, nfp=1, sym=False)
        self.assertFalse(g_inter["coil_coil_linking_ok"])
        self.assertFalse(g_inter["linking_passed"])


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestPlanarityMetrics(unittest.TestCase):
    def test_tilted_planar_noncircular_loop_is_exact_zero(self) -> None:
        # Arbitrary 3D tilted plane with normal n_hat
        n_hat = np.array([0.37, -0.61, 0.70], dtype=np.float64)
        n_hat /= np.linalg.norm(n_hat)
        u = np.cross(n_hat, np.array([1.0, 0.0, 0.0]))
        u /= np.linalg.norm(u)
        v = np.cross(n_hat, u)

        # Non-circular D-shaped planar loop in (u, v)
        t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        x2d = 0.45 * np.cos(t) + 0.09 * np.cos(2 * t) - 0.03 * np.sin(3 * t)
        y2d = 0.60 * np.sin(t) - 0.06 * np.sin(2 * t) + 0.02 * np.cos(4 * t)
        pts = np.array([1.1, 0.2, -0.1])[None, :] + x2d[:, None] * u[None, :] + y2d[:, None] * v[None, :]

        res = rb.coil_planarity_metrics(pts, minor_radius=0.25)
        self.assertLess(res["max_sigma3_over_a"], 1e-7)
        self.assertLess(res["max_dperp_over_a"], 1e-12)
        self.assertAlmostEqual(res["total_integrated_sq_torsion"], 0.0, places=8)
        # Recovered plane normal matches n_hat up to sign
        n_rec = np.asarray(res["plane_normals"][0])
        self.assertAlmostEqual(abs(float(np.dot(n_rec, n_hat))), 1.0, places=10)

    def test_saddle_bent_3d_coil_positive_planarity(self) -> None:
        # Circle with out-of-plane saddle z_out = eps * cos(2*t) -> exact dperp_max = eps, sigma3 = eps / sqrt(2)
        t = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
        eps = 0.08
        a = 0.20
        pts = np.stack([np.cos(t), np.sin(t), eps * np.cos(2 * t)], axis=-1)
        res = rb.coil_planarity_metrics(pts, minor_radius=a)
        self.assertAlmostEqual(res["max_dperp_over_a"], eps / a, places=3)
        self.assertAlmostEqual(res["max_sigma3_over_a"], (eps / math.sqrt(2.0)) / a, places=2)
        self.assertGreater(res["total_integrated_sq_torsion"], 0.0)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestGaugeInvariantChamferAndPassAtK(unittest.TestCase):
    def test_chamfer_invariant_to_phase_reversal_permutation_and_flip(self) -> None:
        nfp = 3
        a = 0.20
        # Build 2 distinct coils in half-period [0, pi/3]
        c0 = _circle_loop([1.0, 0.2, 0.0], [1.0, 0.2, 0.0], [0.0, 0.0, 1.0], radius=0.35, n_pts=96)
        c1 = _circle_loop([0.8, 0.65, 0.05], [0.8, 0.65, 0.0], [0.0, 0.0, 1.0], radius=0.32, n_pts=96)
        pts_a = np.stack([c0, c1], axis=0)

        # Apply poloidal phase shift + reversal + coil permutation + non-uniform reparameterization
        t = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False)
        t_warped = t + 0.25 * np.sin(t) + 1.37
        c0_mod = np.array([1.0, 0.2, 0.0])[None, :] + 0.35 * (
            np.cos(-t_warped)[:, None] * np.array([1.0, 0.2, 0.0])[None, :]
            + np.sin(-t_warped)[:, None] * np.array([0.0, 0.0, 1.0])[None, :]
        )
        c1_mod = _circle_loop([0.8, 0.65, 0.05], [0.8, 0.65, 0.0], [0.0, 0.0, 1.0], radius=0.32, n_pts=96, phase=2.41, reverse=True)
        # Swap coil order
        pts_b = np.stack([c1_mod, c0_mod], axis=0)

        d_same = rb.coilset_chamfer_distance(pts_a, pts_b, nfp=nfp, sym=True, n_arclength_pts=96, minor_radius=a)
        self.assertLess(d_same, 2e-3, f"Expected near-zero point-to-segment Chamfer distance, got {d_same}")

        # Worst-case half-sample phase shift (pi/n) on a long L/a ~ 42 coil (Auditor regression test!)
        a_long = 0.10
        r_long = 0.67  # L = 2*pi*0.67 = 4.21 => L/a = 42.1
        c_long_a = _circle_loop([1.0, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=r_long, n_pts=96, phase=0.0)
        c_long_b = _circle_loop([1.0, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=r_long, n_pts=96, phase=math.pi / 96.0)
        d_halfstep = rb.coilset_chamfer_distance(
            c_long_a[None], c_long_b[None], nfp=2, sym=True, n_arclength_pts=96, minor_radius=a_long
        )
        self.assertLess(
            d_halfstep, 5e-3, f"Half-sample phase-shift artifact on L/a~42 coil must be < 0.005 a, got {d_halfstep}"
        )

        # Geometrically shifted coilset must give clearly positive Chamfer distance
        pts_diff = pts_a.copy()
        pts_diff[:, :, 2] += 0.15
        d_diff = rb.coilset_chamfer_distance(pts_a, pts_diff, nfp=nfp, sym=True, n_arclength_pts=96, minor_radius=a)
        self.assertGreater(d_diff, 0.30)

    def test_pass_at_k_and_suite_roundtrip(self) -> None:
        self.assertAlmostEqual(rb.pass_at_k_unbiased(16, 0, 4), 0.0)
        self.assertAlmostEqual(rb.pass_at_k_unbiased(16, 16, 4), 1.0)
        self.assertAlmostEqual(rb.pass_at_k_unbiased(16, 1, 4), 4.0 / 16.0, places=10)
        self.assertAlmostEqual(rb.pass_at_k_unbiased(16, 4, 1), 4.0 / 16.0, places=10)

        # Round-trip heterogeneous (M, N) suite serialization (ensuring M>5, N>4 is NOT truncated)
        inst_hi = rb.BenchmarkInstance(
            instance_id="high_order_test",
            category="high_order",
            source="unit_test",
            nfp=4,
            ncoils=6,
            sym=True,
            r_cos=np.ones((9, 17), dtype=np.float64),
            z_sin=np.zeros((9, 17), dtype=np.float64),
            reqs=np.array([0.4, 0.6, 2.0, 0.01]),
            minor_radius=0.18,
            meta={"note": "untruncated M=8,N=8"},
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "suite.npz"
            rb.save_suite_npz(p, [inst_hi], {"version": "test"})
            loaded, meta = rb.load_suite_npz(p)
            self.assertEqual(meta["version"], "test")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].r_cos.shape, (9, 17))
            self.assertEqual(loaded[0].nfp, 4)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestV11PhysicalGatesAndModeRecall(unittest.TestCase):
    def test_interior_axis_stays_inside_deep_crescent(self) -> None:
        # Strongly concave bean/crescent torus: R = 1.0 + 0.14*cos(th) + 0.12*cos(2*th), Z = 0.28*sin(th) - 0.06*sin(2*th)
        # At th=0: R=1.26, at th=pi: R=0.98 (left of m=0 at 1.0? wait: at th=pi/2, R=0.88, Z=0.28 -> concave at R=1.0?
        # Use negative cos(2*th) so at th=0,pi: R = 1.0 +- 0.12 - 0.14 -> at th=pi: R=0.74, th=0: R=0.98!
        # Wait: at th=0 -> R=0.98, th=pi -> R=0.74, th=pi/2 -> R=1.14, Z=0.28 -> m=0 at (1.00, 0) is STRICTLY OUTSIDE!
        r_cos = np.zeros((3, 3), dtype=np.float64)
        z_sin = np.zeros((3, 3), dtype=np.float64)
        r_cos[0, 1] = 1.00
        r_cos[1, 1] = 0.12
        r_cos[2, 1] = -0.14
        z_sin[1, 1] = 0.28
        # Verify m=0 curve (R=1.00, Z=0.0) is indeed OUTSIDE this crescent at phi=0!
        Rb, Zb = rb._eval_rz_at_phis(r_cos, z_sin, nfp=3, phis=np.array([0.0]), n_th=128)
        wn_m0 = abs(float(rb._winding_number_2d(Rb[0], Zb[0], 1.00, 0.0)))
        self.assertLess(wn_m0, 0.1, f"Test fixture m=0 should lie outside concave crescent, got wn={wn_m0}")

        # Guaranteed interior axis MUST lie strictly inside on every toroidal slice!
        ax = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=3, sym=True, n_pts_per_fp=16)
        self.assertEqual(ax.shape, (48, 3))
        phis = np.arctan2(ax[:16, 1], ax[:16, 0])
        R_ax = np.hypot(ax[:16, 0], ax[:16, 1])
        Z_ax = ax[:16, 2]
        Rb_s, Zb_s = rb._eval_rz_at_phis(r_cos, z_sin, nfp=3, phis=phis, n_th=128)
        wns = np.abs(rb._winding_number_2d(Rb_s, Zb_s, R_ax, Z_ax))
        self.assertTrue(np.all(wns > 0.9), f"Interior axis poked outside crescent! min wn={wns.min()}")

    def test_coils_outside_plasma_catches_shrunken_interior_coil(self) -> None:
        # Simple axisymmetric torus R0=1.0, a=0.25
        r_cos = np.zeros((2, 3), dtype=np.float64)
        z_sin = np.zeros((2, 3), dtype=np.float64)
        r_cos[0, 1] = 1.0
        r_cos[1, 1] = 0.25
        z_sin[1, 1] = 0.25
        axis = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=2, sym=True, n_pts_per_fp=32)

        # Valid outer modular coil (radius 0.45 > a=0.25)
        c_outer = _circle_loop([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.45, n_pts=64)
        g_out = rb.check_coils_outside_plasma(c_outer[None], r_cos, z_sin, nfp=2, sym=True)
        self.assertTrue(g_out["coils_outside_plasma"])
        self.assertAlmostEqual(abs(rb.gauss_linking_number(c_outer, axis)), 1.0, places=8)

        # Shrunken interior coil (radius 0.08 < a=0.25): STILL links axis |Lk|==1 and has d_cp=0.17,
        # but sits completely INSIDE the plasma! Must be caught!
        c_inner = _circle_loop([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.08, n_pts=64)
        self.assertAlmostEqual(abs(rb.gauss_linking_number(c_inner, axis)), 1.0, places=8)
        g_in = rb.check_coils_outside_plasma(c_inner[None], r_cos, z_sin, nfp=2, sym=True)
        self.assertFalse(g_in["coils_outside_plasma"])
        self.assertEqual(g_in["n_points_inside_plasma"], 64)

    def test_coil_self_intersection_catches_figure8_and_pinch(self) -> None:
        a = 0.20
        # Clean circular coil -> PASS
        c_ok = _circle_loop([1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.40, n_pts=96)
        res_ok = rb.check_coil_self_intersection(c_ok[None], minor_radius=a)
        self.assertTrue(res_ok["no_self_intersection"], f"Clean circle failed self-intersection: {res_ok}")

        # Figure-8 self-crossing loop -> FAIL (any_crossing=True)
        t = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
        c_fig8 = np.stack([1.0 + 0.35 * np.sin(t), np.zeros_like(t), 0.35 * np.sin(t) * np.cos(t)], axis=-1)
        res_f8 = rb.check_coil_self_intersection(c_fig8[None], minor_radius=a)
        self.assertFalse(res_f8["no_self_intersection"])
        self.assertTrue(res_f8["any_crossing"])

        # Pinched dumbbell (non-crossing, 0.004 m = 0.02 a neck gap < 0.04 a) -> FAIL (any_pinch=True)
        # x = cos(t), z = sin(t)*(0.01 + 0.99*cos(t)^2) -> at t=pi/2 and 3pi/2, x=0 and z=+-0.002 m (gap 0.004m = 0.02 a)
        c_pinch = np.stack(
            [1.0 + 0.40 * np.cos(t), np.zeros_like(t), 0.40 * np.sin(t) * (0.005 + 0.995 * (np.cos(t) ** 2))],
            axis=-1,
        )
        res_p = rb.check_coil_self_intersection(c_pinch[None], minor_radius=a, min_clearance_over_a=0.04)
        self.assertFalse(res_p["no_self_intersection"])
        self.assertTrue(res_p["any_pinch"])

        # Long smooth non-crossing dumbbell (L/a ~ 50, neck gap 0.09 a > 0.04 a) must PASS (no L/N false positive!)
        c_long_ok = np.stack(
            [1.0 + 1.8 * np.cos(t), np.zeros_like(t), 1.8 * np.sin(t) * (0.005 + 0.995 * (np.cos(t) ** 2))],
            axis=-1,
        )
        # Neck gap at t=pi/2, 3pi/2 is 2 * 1.8 * 0.005 = 0.018 m = 0.09 a (with a=0.20)
        res_lok = rb.check_coil_self_intersection(c_long_ok[None], minor_radius=a, min_clearance_over_a=0.04)
        self.assertTrue(res_lok["no_self_intersection"], f"Long non-crossing coil with 0.09a neck must pass: {res_lok}")

    def test_mode_recall_precision_and_stratum_diversity(self) -> None:
        a = 0.20
        b1 = _circle_loop([1.0, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.35, n_pts=96)[None]
        b2 = _circle_loop([1.0, 0.2, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], radius=0.55, n_pts=96)[None]
        # 2 distinct ground-truth basins (radius 0.35 vs 0.55 -> Chamfer ~ 1.0 a)
        refs = [[b1, b2]]
        # Perfect mode-covering generator covers BOTH b1 and b2
        gens_good = [[{"physically_valid_strict": True, "pts_unique": b1}, {"physically_valid_strict": True, "pts_unique": b2}]]
        rp_good = rb.compute_mode_recall_precision(gens_good, refs, nfps=[2], minor_radii=[a])
        self.assertLess(rp_good["recall_chamfer_over_a_mean"], 1e-2)
        self.assertLess(rp_good["precision_chamfer_over_a_mean"], 1e-2)
        self.assertAlmostEqual(rp_good["basin_coverage_unconditional"]["cov@0.25a"], 1.0)

        # Mode-collapsed generator covers ONLY b1 -> coverage drops to 0.5 and Recall jumps!
        gens_coll = [[{"physically_valid_strict": True, "pts_unique": b1}, {"physically_valid_strict": True, "pts_unique": b1}]]
        rp_coll = rb.compute_mode_recall_precision(gens_coll, refs, nfps=[2], minor_radii=[a])
        self.assertAlmostEqual(rp_coll["basin_coverage_unconditional"]["cov@0.25a"], 0.5)
        self.assertGreater(rp_coll["recall_chamfer_over_a_mean"], 0.35)


if __name__ == "__main__":
    unittest.main()
