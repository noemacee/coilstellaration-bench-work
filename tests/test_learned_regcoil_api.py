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
        """Verify LearnedRegcoil supports self-contained v3.5 checkpoints, safe .npz, DESC & SIMSOPT APIs."""
        import inspect
        from lib import learned_regcoil as lrc

        src = inspect.getsource(lrc.LearnedRegcoil._get_ca_predictor)
        self.assertIn("self_contained_stage1", src)
        self.assertNotIn("from scripts", inspect.getsource(lrc))
        sig_init = inspect.signature(lrc.LearnedRegcoil.__init__)
        self.assertEqual(sig_init.parameters["mode"].default, "auto")
        sig = inspect.signature(lrc.LearnedRegcoil.init_coils)
        for k in ("cood_spec", "extra_con_fn", "bn_target_fn", "con_params"):
            self.assertIn(k, sig.parameters)
        sig_d = inspect.signature(lrc.LearnedRegcoil.init_from_desc)
        for k in ("scale_currents_to_eq", "finite_beta", "con_params"):
            self.assertIn(k, sig_d.parameters)
        sig_s = inspect.signature(lrc.LearnedRegcoil.init_from_simsopt)
        for k in ("quadpoints", "fix_first_current", "con_params"):
            self.assertIn(k, sig_s.parameters)
        self.assertTrue(hasattr(lrc.LearnedRegcoil, "from_pretrained"))

    def test_import_has_no_omp_side_effect(self):
        """Importing lib.learned_regcoil / lib.agla_infer must NEVER mutate OMP_NUM_THREADS."""
        import os
        import subprocess

        env = {k: v for k, v in os.environ.items() if k not in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}
        env["OMP_NUM_THREADS"] = "16"
        out = subprocess.check_output(
            [
                sys.executable,
                "-c",
                f"import os, sys; sys.path.insert(0, {str(REPO_DIR)!r}); "
                "import lib.agla_infer, lib.learned_regcoil; "
                "print(os.environ.get('OMP_NUM_THREADS'))",
            ],
            env=env,
            text=True,
        ).strip()
        self.assertEqual(out, "16")

    def test_safe_npz_checkpoint_roundtrip_and_mode_detection(self):
        """Verify pickle-free .npz (allow_pickle=False) 0.0 bit-exact roundtrip and mode auto-detection."""
        import tempfile
        from lib import agla_infer as ai

        rng = np.random.default_rng(123)
        payload = {
            "stage1_type": "agla_v25",
            "cfg": {"p_bs": 64, "flag": True, "nested": [1, 2.5, None], "pair": (3, "ok")},
            "params_ca": {"w": rng.normal(size=(4, 5)).astype(np.float32), "b": np.zeros((5,), dtype=np.float32)},
            "params_gen2": {"params_late": {"k": rng.normal(size=(2, 3)).astype(np.float32)}},
            "mode_mean": np.zeros((46,), dtype=np.float32),
            "mode_std": np.ones((46,), dtype=np.float32),
        }
        with tempfile.TemporaryDirectory() as td:
            p_npz = Path(td) / "ckpt.npz"
            info = ai.save_safe_checkpoint(payload, p_npz)
            self.assertEqual(info["n_arrays"], 5)
            self.assertEqual(len(info["sha256"]), 64)
            # Confirm strict allow_pickle=False compatibility
            with np.load(p_npz, allow_pickle=False) as z:
                self.assertIn("__meta_json__", z.files)
            loaded = ai.load_checkpoint(p_npz)
            self.assertEqual(loaded["stage1_type"], "agla_v25")
            self.assertEqual(loaded["cfg"]["pair"], (3, "ok"))
            self.assertIsNone(loaded["cfg"]["nested"][2])
            self.assertEqual(float(np.max(np.abs(loaded["params_ca"]["w"] - payload["params_ca"]["w"]))), 0.0)
            self.assertEqual(ai.detect_checkpoint_mode(loaded), "constraint")
            self.assertEqual(ai.detect_checkpoint_mode({"params_v4": {"w": np.zeros(1)}}), "constraint")
            self.assertEqual(ai.detect_checkpoint_mode({"params_fb": {}, "params_late": {}}), "agla")
            self.assertEqual(ai.detect_checkpoint_mode({"params_ema": {}}), "steered")

    def test_desc_double_fourier_to_rz_exact_identity(self):
        """Pure-NumPy desc_surface_to_rz_arrays must match DESC DoubleFourierSeries to < 1e-13 on (th, phi)."""
        from types import SimpleNamespace
        from lib import learned_regcoil as lrc

        rng = np.random.default_rng(7)
        nfp = 4
        # Build all valid stellarator-symmetric R (cos*cos, sin*sin) and Z (sin*cos, cos*sin) modes for M=3, N=3
        r_modes, z_modes = [], []
        for m in range(-3, 4):
            for n in range(-3, 4):
                if (m >= 0 and n >= 0) or (m < 0 and n < 0):
                    r_modes.append([0, m, n])
                elif (m <= 0 and n >= 0 and not (m == 0 and n == 0)) or (m >= 0 and n < 0):
                    z_modes.append([0, m, n])
        r_modes_a = np.array(r_modes, dtype=np.int64)
        z_modes_a = np.array(z_modes, dtype=np.int64)
        r_lmn = rng.normal(0.0, 0.05, size=(len(r_modes),))
        r_lmn[r_modes.index([0, 0, 0])] = 5.5
        z_lmn = rng.normal(0.0, 0.05, size=(len(z_modes),))

        mock_surf = SimpleNamespace(
            sym=True,
            NFP=nfp,
            R_basis=SimpleNamespace(modes=r_modes_a),
            R_lmn=r_lmn,
            Z_basis=SimpleNamespace(modes=z_modes_a),
            Z_lmn=z_lmn,
        )
        r_cos, z_sin = lrc.desc_surface_to_rz_arrays(mock_surf)

        # Evaluate both representations on an arbitrary 2D (theta, phi) grid
        th = np.linspace(0.13, 5.9, 17)[:, None]
        phi = np.linspace(0.07, 1.4, 13)[None, :]
        R_desc = np.zeros((17, 13), dtype=np.float64)
        for (_, m, n), c in zip(r_modes_a, r_lmn):
            f_th = np.cos(m * th) if m >= 0 else np.sin((-m) * th)
            f_ph = np.cos(n * nfp * phi) if n >= 0 else np.sin((-n) * nfp * phi)
            R_desc += c * f_th * f_ph
        Z_desc = np.zeros((17, 13), dtype=np.float64)
        for (_, m, n), c in zip(z_modes_a, z_lmn):
            f_th = np.cos(m * th) if m >= 0 else np.sin((-m) * th)
            f_ph = np.cos(n * nfp * phi) if n >= 0 else np.sin((-n) * nfp * phi)
            Z_desc += c * f_th * f_ph

        N_max = (r_cos.shape[1] - 1) // 2
        R_rz = np.zeros_like(R_desc)
        Z_rz = np.zeros_like(Z_desc)
        for m in range(r_cos.shape[0]):
            for n in range(-N_max, N_max + 1):
                ang = m * th - n * nfp * phi
                R_rz += r_cos[m, n + N_max] * np.cos(ang)
                Z_rz += z_sin[m, n + N_max] * np.sin(ang)

        self.assertLess(float(np.max(np.abs(R_desc - R_rz))), 1e-13)
        self.assertLess(float(np.max(np.abs(Z_desc - Z_rz))), 1e-13)

    def test_simsopt_surface_and_coil_dofs_roundtrip(self):
        """Verify pure-NumPy SIMSOPT SurfaceRZFourier & CurveXYZFourier DOF adapters are bit-exact."""
        from lib import learned_regcoil as lrc

        rng = np.random.default_rng(99)
        rc_gt = rng.normal(0.0, 0.1, size=(4, 7))
        zs_gt = rng.normal(0.0, 0.1, size=(4, 7))
        rc_gt[0, :3] = 0.0
        zs_gt[0, :4] = 0.0

        class _MockSimsoptSurface:
            nfp = 3
            stellsym = True
            mpol = 3
            ntor = 3

            def get_rc(self, m, n):
                return float(rc_gt[m, n + 3])

            def get_zs(self, m, n):
                return float(zs_gt[m, n + 3])

        rc_o, zs_o, nfp_o, sym_o = lrc.simsopt_surface_to_rz_arrays(_MockSimsoptSurface())
        self.assertEqual((nfp_o, sym_o), (3, True))
        self.assertEqual(float(np.max(np.abs(rc_o - rc_gt))), 0.0)
        self.assertEqual(float(np.max(np.abs(zs_o - zs_gt))), 0.0)

        cx = rng.normal(size=(5, 15))
        cy = rng.normal(size=(5, 15))
        cz = rng.normal(size=(5, 15))
        dofs = lrc.desc_coils_to_simsopt_dofs(cx, cy, cz)
        self.assertEqual(len(dofs), 5)
        self.assertEqual(dofs[0].shape, (45,))
        cx2, cy2, cz2 = lrc.simsopt_dofs_to_desc_coils(dofs, order=7)
        self.assertEqual(float(np.max(np.abs(cx2 - cx))), 0.0)
        self.assertEqual(float(np.max(np.abs(cy2 - cy))), 0.0)
        self.assertEqual(float(np.max(np.abs(cz2 - cz))), 0.0)

    def test_physical_constraint_decorator_and_strict_mode_errors(self):
        """Verify @physical_constraint flag and that non-constraint modes reject cood_spec/con_params loudly."""
        from lib import learned_regcoil as lrc

        @lrc.physical_constraint
        def _my_con(ctx, params):
            return ctx["pts_u_m"][:1, 0, 0] - params["r_min"], np.ones((1,))

        self.assertTrue(getattr(_my_con, "_uses_physical_ctx", False))

        # Construct lightweight dummy instances without loading a real checkpoint to test strict rejection
        dummy = object.__new__(lrc.LearnedRegcoil)
        rc = np.zeros((3, 5))
        zs = np.zeros((3, 5))
        reqs = np.array([0.35, 0.70, 3.5, 0.01])
        for m in ("agla", "fast", "steered"):
            dummy.mode = m
            with self.assertRaises(ValueError):
                dummy._raw_sample_k(rc, zs, reqs, nfp=3, ncoils=4, K=1, seed=0, cood_spec={"active_mask": np.zeros(6)})
            with self.assertRaises(ValueError):
                dummy._raw_sample_k(rc, zs, reqs, nfp=3, ncoils=4, K=1, seed=0, con_params={"r_port": 0.4})


if __name__ == "__main__":
    unittest.main()
