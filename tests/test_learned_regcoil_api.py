"""Unit tests for the hardened drop-in LearnedRegcoil engineer API & topological guard."""

from __future__ import annotations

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


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestLearnedRegcoilAPI(unittest.TestCase):
    def test_validate_inputs_rejects_unsupported_contracts(self):
        from lib import learned_regcoil as lrc

        rc = np.zeros((5, 9), dtype=np.float64)
        zs = np.zeros((5, 9), dtype=np.float64)
        rc[0, 4] = 1.0
        rc[1, 4] = 0.15
        zs[1, 4] = 0.15
        reqs = np.array([0.35, 0.70, 3.5, 0.01], dtype=np.float64)

        # Valid call passes
        rc_o, zs_o, rq_o = lrc.validate_inputs(rc, zs, reqs, nfp=3, ncoils=5, sym=True)
        self.assertEqual(rc_o.shape, (5, 9))
        self.assertEqual(rq_o.shape, (4,))

        # Non-stellarator-symmetric rejected clearly
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, reqs, nfp=3, ncoils=5, sym=False)

        # Out-of-range ncoils / nfp rejected clearly
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, reqs, nfp=3, ncoils=1, sym=True)
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, reqs, nfp=3, ncoils=13, sym=True)
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, reqs, nfp=0, ncoils=5, sym=True)

        # NaN / non-positive reqs rejected clearly
        bad_reqs = np.array([0.35, -0.1, 3.5, 0.01], dtype=np.float64)
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, bad_reqs, nfp=3, ncoils=5, sym=True)

        # Extended AGLA contract accepts up to nfp=12, nc=16
        rc_a, _, _ = lrc.validate_inputs(rc, zs, reqs, nfp=10, ncoils=16, sym=True, max_nfp=12, max_ncoils=16)
        self.assertEqual(rc_a.shape, (5, 9))
        with self.assertRaises(ValueError):
            lrc.validate_inputs(rc, zs, reqs, nfp=13, ncoils=5, sym=True, max_nfp=12, max_ncoils=16)

    def test_topological_guard_never_picks_unlinked_over_linked(self):
        from lib import learned_regcoil as lrc

        dummy_c = [(np.zeros((2, 15)), np.zeros((2, 15)), np.zeros((2, 15)), np.ones(2)) for _ in range(4)]
        scores = np.array([0.05, 0.10, 0.35, 0.22], dtype=np.float64)
        # Candidate 0 & 1 have lower physics potential, but FAILED linking / self-intersection!
        reports = [
            {"topo_ok": False, "linking_passed": False},
            {"topo_ok": False, "no_self_intersection": False},
            {"topo_ok": True, "linking_passed": True},
            {"topo_ok": True, "linking_passed": True},
        ]
        best_i, n_ok = lrc.select_best_topologically_valid(dummy_c, scores, reports)
        self.assertEqual(n_ok, 2)
        self.assertEqual(best_i, 3)  # Lowest score among topo_ok candidates (0.22 < 0.35), NOT 0!

        # All failed -> returns (None, 0) so caller triggers circular_offset fallback
        all_bad = [{"topo_ok": False} for _ in range(4)]
        best_none, n_zero = lrc.select_best_topologically_valid(dummy_c, scores, all_bad)
        self.assertIsNone(best_none)
        self.assertEqual(n_zero, 0)

    def test_check_candidate_topology_accepts_clean_and_rejects_unlinked(self):
        from eval import research_bench as rb
        from lib import learned_regcoil as lrc

        # Simple circular-cross-section torus R0=1.0, a=0.15, nfp=3, nc=4
        rc = np.zeros((3, 5), dtype=np.float64)
        zs = np.zeros((3, 5), dtype=np.float64)
        rc[0, 2] = 1.0
        rc[1, 2] = 0.15
        zs[1, 2] = 0.15
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=3, sym=True, n_pts_per_fp=32, n_th=64)

        cx, cy, cz, cur = rb.circular_offset_init(rc, zs, nfp=3, ncoils=4, req_cp=0.6, minor_radius=0.15)
        rep_ok = lrc.check_candidate_topology(cx, cy, cz, cur, rc, zs, ax_xyz, nfp=3, minor_radius=0.15)
        self.assertTrue(rep_ok["topo_ok"])
        self.assertTrue(rep_ok["linking_passed"])
        self.assertTrue(rep_ok["coils_outside_plasma"])
        self.assertTrue(rep_ok["no_self_intersection"])

        # Shift coil 0 radially outward so it no longer links the magnetic axis (windowpane loop)
        cx_bad = cx.copy()
        cx_bad[0, 7] += 1.0
        rep_bad = lrc.check_candidate_topology(cx_bad, cy, cz, cur, rc, zs, ax_xyz, nfp=3, minor_radius=0.15)
        self.assertFalse(rep_bad["linking_passed"])
        self.assertFalse(rep_bad["topo_ok"])

    def test_port_full_torus_and_coupled_bmax_helpers(self):
        from eval import research_bench as rb
        from lib import ca_agla as ca

        rc = np.zeros((3, 5), dtype=np.float64)
        zs = np.zeros((3, 5), dtype=np.float64)
        rc[0, 2] = 1.0
        rc[1, 2] = 0.15
        zs[1, 2] = 0.15
        cx, cy, cz, cur = rb.circular_offset_init(rc, zs, nfp=3, ncoils=4, req_cp=0.7, minor_radius=0.15)

        # Place port strictly in the phi < 0 mirror half-period (-phi_coil0):
        # full-torus clearance MUST detect the mirror coil even when unique half-period coils are far away!
        phi_mirror = -0.5 * np.pi / (3 * 4)
        port_res = ca.measure_port_clearance_np(cx, cy, cz, port_r0=1.15, port_z0=0.0, port_phi=phi_mirror, minor_radius=0.15, nfp=3, sym=True)
        self.assertLess(port_res["min_full_torus_a"], port_res["min_unique_a"])
        self.assertLess(port_res["min_full_torus_a"], 0.35)

        # Coupled B_max proxy strictly exceeds self-field alone due to positive mutual field superposition!
        bm = ca.compute_coupled_bmax_np(cx, cy, cz, cur, minor_radius=0.15)
        self.assertGreater(bm["b_mut_max"], 0.0)
        self.assertGreater(bm["b_tot_max"], bm["b_self_max"])
        self.assertAlmostEqual(bm["max_cur_ratio"], 1.0, places=5)

    def test_v35_constraint_mode_self_contained_metadata_contract(self):
        """Verify LearnedRegcoil supports self-contained v3.5 checkpoints without requiring gen2_ckpt_path."""
        import inspect
        from lib import learned_regcoil as lrc

        src = inspect.getsource(lrc.LearnedRegcoil._get_ca_predictor)
        self.assertIn("self_contained_stage1", src)
        sig = inspect.signature(lrc.LearnedRegcoil.init_coils)
        self.assertIn("cood_spec", sig.parameters)
        self.assertIn("extra_con_fn", sig.parameters)
        self.assertIn("bn_target_fn", sig.parameters)


if __name__ == "__main__":
    unittest.main()
