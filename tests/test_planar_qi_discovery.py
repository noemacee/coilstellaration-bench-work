"""Unit tests for Track D1 Planar & Ultra-Quasi-Planar QI Discovery Anti-Cheating Gates."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    HAS_NUMPY = False

if HAS_NUMPY:
    from eval import research_bench as rb
    from lib import planar_qi_codesign as pq


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestPlanarQIAntiCheatingGates(unittest.TestCase):
    def _make_simple_torus_and_modular_coils(self):
        # Clean axisymmetric torus R0=1.0, a=0.10, nfp=4, nc=3
        r_cos = np.zeros((3, 3), dtype=np.float64)
        z_sin = np.zeros((3, 3), dtype=np.float64)
        r_cos[0, 1] = 1.0
        r_cos[1, 1] = 0.10
        z_sin[1, 1] = 0.10
        nfp, nc = 4, 3
        a = 0.10
        ax_xyz = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=nfp, sym=True, n_pts_per_fp=24)
        cx, cy, cz, cur = rb.circular_offset_init(r_cos, z_sin, nfp=nfp, ncoils=nc, req_cp=0.70, minor_radius=a, coil_order=6)
        return r_cos, z_sin, nfp, nc, a, ax_xyz, cx, cy, cz, cur

    def test_strictly_planar_and_capped_parameterization_bounds(self):
        r_cos, z_sin, nfp, nc, a, ax_xyz, cx, cy, cz, cur = self._make_simple_torus_and_modular_coils()
        # Add large out-of-plane wobble to coil 0
        cz_wob = cz.copy()
        cz_wob[0, 6 + 2] += 0.20  # 2.0 * a wobble!
        cz_wob[0, 6 - 3] -= 0.15

        # 1. Strictly planar projection (cap == 0) must achieve d_perp/a <= 1e-6!
        ctrs, n_hat, c2d, cw0 = pq.project_3d_coils_to_plane_frame(cx, cy, cz_wob, order_2d=6, keep_w=False, dperp_cap_m=0.0)
        cx_p, cy_p, cz_p = pq.plane_frame_to_fourier_xyz_np(ctrs, n_hat, c2d, cw=cw0, dperp_cap_m=0.0)
        pts_p, d1_p, d2_p, _ = rb.eval_fourier_coils(cx_p, cy_p, cz_p, n_pts=96)
        plan_p = rb.coil_planarity_metrics(pts_p, minor_radius=a, d1=d1_p, d2=d2_p)
        self.assertLessEqual(plan_p["max_dperp_over_a"], 1e-6)

        # 2. Capped quasi-planar projection (cap == 0.40 a) must stay strictly <= 0.40 a!
        cap = 0.40
        ctrs_c, n_hat_c, c2d_c, cw_c = pq.project_3d_coils_to_plane_frame(cx, cy, cz_wob, order_2d=6, keep_w=True, dperp_cap_m=cap * a)
        cx_c, cy_c, cz_c = pq.plane_frame_to_fourier_xyz_np(ctrs_c, n_hat_c, c2d_c, cw=cw_c, dperp_cap_m=cap * a)
        pts_c, d1_c, d2_c, _ = rb.eval_fourier_coils(cx_c, cy_c, cz_c, n_pts=96)
        plan_c = rb.coil_planarity_metrics(pts_c, minor_radius=a, d1=d1_c, d2=d2_c)
        self.assertLessEqual(plan_c["max_dperp_over_a"], cap * 1.02)

    def test_global_planar_pf_passes_all_gates_and_local_dipole_rejected(self):
        r_cos, z_sin, nfp, nc, a, ax_xyz, cx, cy, cz, cur = self._make_simple_torus_and_modular_coils()
        mod_pts, mod_d1, mod_d2, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)

        # 1. Valid global horizontal PF pair well outside modular coils (R=1.1, Z=+-0.45)
        pf_good = pq.make_horizontal_pf_spec(np.array([1.10]), np.array([0.45]), np.array([1e5]))
        chk_good = pq.check_pf_and_all_coil_clearances(mod_pts, mod_d1, mod_d2, cur, pf_good, r_cos, z_sin, ax_xyz, nfp=nfp, minor_radius=a)
        self.assertTrue(chk_good["pf_all_gates_passed"])
        self.assertTrue(chk_good["pf_encircles_torus_ok"])
        self.assertTrue(chk_good["pf_no_axis_link_ok"])
        self.assertTrue(chk_good["pf_no_mod_interlock_ok"])
        self.assertLessEqual(chk_good["pf_max_dperp_over_a"], 1e-6)
        self.assertGreater(chk_good["cc_mod_pf"], 0.25)

        # 2. Helios-style localized dipole / windowpane loop centered at (X=1.4, Y=0, Z=0.4) -> MUST BE REJECTED!
        pf_dipole = {
            "mode": "illegal_dipole",
            "rings": [
                {"cx": [0.0, 1.40, 0.12], "cy": [0.12, 0.0, 0.0], "cz": [0.0, 0.45, 0.0], "current": 1e5},
            ],
        }
        chk_dip = pq.check_pf_and_all_coil_clearances(mod_pts, mod_d1, mod_d2, cur, pf_dipole, r_cos, z_sin, ax_xyz, nfp=nfp, minor_radius=a)
        self.assertFalse(chk_dip["pf_encircles_torus_ok"])
        self.assertFalse(chk_dip["pf_all_gates_passed"])

        # 3. Interlocked global PF ring threading right THROUGH the modular coil cage (R=1.0, Z=0.14 -> inside mod radius 0.18!) -> MUST BE REJECTED!
        pf_interlock = pq.make_horizontal_pf_spec(np.array([1.00]), np.array([0.14]), np.array([1e5]))
        chk_int = pq.check_pf_and_all_coil_clearances(mod_pts, mod_d1, mod_d2, cur, pf_interlock, r_cos, z_sin, ax_xyz, nfp=nfp, minor_radius=a)
        self.assertFalse(chk_int["pf_no_mod_interlock_ok"])
        self.assertFalse(chk_int["pf_all_gates_passed"])

        # 4. PF ring colliding with modular coils (cc_mod_pf < 0.25 a) -> cc_mod_pf accurately catches violation!
        # Modular coils have radius ~0.185 around R=1.0, Z=0 -> placing PF at R=1.0, Z=0.20 gives gap ~0.015m = 0.15a < 0.25a!
        pf_close = pq.make_horizontal_pf_spec(np.array([1.00]), np.array([0.20]), np.array([1e5]))
        chk_close = pq.check_pf_and_all_coil_clearances(mod_pts, mod_d1, mod_d2, cur, pf_close, r_cos, z_sin, ax_xyz, nfp=nfp, minor_radius=a)
        self.assertLess(chk_close["cc_mod_pf"], 0.25)

    def test_tilted_nfp3_and_elliptical_nfp2_pf_strictly_planar_and_encircling(self):
        pf_el = pq.make_horizontal_pf_spec(np.array([1.2]), np.array([0.5]), np.array([1e5]), Rx_ratio=np.array([1.25]))
        pts_el, d1_el, d2_el, _, _ = pq.build_pf_rings_from_spec(pf_el, n_pts=96)
        self.assertEqual(pts_el.shape[0], 2)
        self.assertLessEqual(rb.coil_planarity_metrics(pts_el, minor_radius=0.1)["max_dperp_over_a"], 1e-6)
        self.assertAlmostEqual(abs(pq.winding_number_around_z_axis(pts_el[0])), 1.0, places=3)

        pf_t3 = pq.make_tilted_nfp3_pf_spec(np.array([1.4]), np.array([0.55]), np.array([0.18]), np.array([1e5]), nfp=3)
        pts_t3, _, _, _, _ = pq.build_pf_rings_from_spec(pf_t3, n_pts=96)
        self.assertEqual(pts_t3.shape[0], 6)
        self.assertLessEqual(rb.coil_planarity_metrics(pts_t3, minor_radius=0.1)["max_dperp_over_a"], 1e-6)
        for k in range(6):
            self.assertAlmostEqual(abs(pq.winding_number_around_z_axis(pts_t3[k])), 1.0, places=3)
        # Verify exact stellarator symmetry (x, y, z) -> (x, -y, -z) of ring pairs (0, 1) at phi=0:
        r0_ref = pts_t3[0] * np.array([1.0, -1.0, -1.0])[None, :]
        d_sym = np.min(np.linalg.norm(r0_ref[:, None, :] - pts_t3[1][None, :, :], axis=-1), axis=-1)
        self.assertLess(float(np.max(d_sym)), 1e-10)

    def test_qi_fitness_converged_always_beats_failed_vmec(self):
        vm_ok = {
            "vmec_converged": True,
            "qi": 0.08,
            "iota_edge": 0.35,
            "aspect_ratio": 10.5,
            "max_elongation": 4.2,
            "mirror_edge": 0.15,
        }
        vm_fail = {"vmec_converged": False, "qi": None}
        vm_noqi = {"vmec_converged": True, "qi": None}
        f_ok = pq._compute_qi_fitness(vm_ok, fe_val=0.08, fe_target=0.012)
        f_fail = pq._compute_qi_fitness(vm_fail, fe_val=0.01, fe_target=0.012)
        f_noqi = pq._compute_qi_fitness(vm_noqi, fe_val=0.01, fe_target=0.012)
        self.assertLess(f_ok, f_fail)
        self.assertLess(f_ok, f_noqi)
        vm_better_qi = {**vm_ok, "qi": 0.008}
        self.assertLess(
            pq._compute_qi_fitness(vm_better_qi, fe_val=0.015, fe_target=0.012),
            pq._compute_qi_fitness(vm_ok, fe_val=0.015, fe_target=0.012),
        )


if __name__ == "__main__":
    unittest.main()
