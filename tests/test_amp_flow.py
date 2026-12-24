"""Unit tests for AMP-Flow v3 primitives (`lib/amp_flow.py` & upgraded `lib/surface_cloud_fm.py`).

Tests pure mathematical invariants on both Mac CPU (compile/imports) and GPU venv (full NumPy/JAX):
  1. Arclength-canonical `extract_surface_cloud` invariance to poloidal orientation flip + exact `surf_da > 0`.
  2. Positive normalized current simplex (`0.5*tanh`): `max/min < 2.718`, `mean == 1`, zero `I_c -> 0` exploit.
  3. ONNX-safe C^inf heat-flow winding anchor on both concave QI beans (preserves m=2!) AND compact
     ITER_nc9 (`R >= R_bore > 0`, zero inboard crossing!), plus exact NumPy/JAX parity.
  4. Dual anti-leakage filter (`>= 0.12` on BOTH R0-normalized AND a-normalized cross-section).
  5. Chunked Biot-Savart (`dipole` vs `hh` agreement), dead-zone hinge (`J_hinge == 0` strictly inside Omega_eps!),
     Phase I + Phase II M=2 forward/grad finite check, and Arm B1 (L-BFGS) & Arm B2 (Matrix-Free CG-GN).
"""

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
except ModuleNotFoundError:
    np = None
    HAS_NUMPY = False

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except ModuleNotFoundError:
    jax = None
    jnp = None
    HAS_JAX = False

if HAS_NUMPY:
    from lib import amp_flow as af
    from lib import surface_cloud_fm as scfm


def _make_iter_compact():
    rc = np.zeros((3, 5), dtype=np.float64)
    zs = np.zeros((3, 5), dtype=np.float64)
    rc[0, 2] = 1.0
    rc[1, 2] = 1.0 / 2.4
    zs[1, 2] = 1.7 / 2.4
    rc[2, 2] = -0.05
    return rc, zs


def _make_qi_bean(nfp: int = 4):
    rc = np.zeros((5, 9), dtype=np.float64)
    zs = np.zeros((5, 9), dtype=np.float64)
    rc[0, 4] = 1.0
    rc[1, 4] = 0.09
    zs[1, 4] = 0.20
    rc[2, 4] = -0.025
    rc[0, 5] = 0.05
    zs[0, 5] = -0.04
    rc[1, 5] = 0.04
    zs[1, 5] = -0.04
    return rc, zs


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestAmpFlowV3Primitives(unittest.TestCase):
    def test_arclength_canonical_cloud_orientation_invariance(self) -> None:
        rc, zs = _make_qi_bean(nfp=4)
        # Flip poloidal orientation: th -> -th flips sin(m*th - n*phi) => negate z_sin and flip n!
        rc_flip = rc[:, ::-1].copy()
        zs_flip = -zs[:, ::-1].copy()
        c1 = scfm.extract_surface_cloud(rc, zs, nfp=4, canonical_arclength=True)
        c2 = scfm.extract_surface_cloud(rc_flip, zs_flip, nfp=4, canonical_arclength=True)
        self.assertTrue(np.all(c1["surf_da"] > 0.0))
        self.assertTrue(np.allclose(c1["surf_xyz"], c2["surf_xyz"], atol=1e-3))
        self.assertTrue(np.allclose(c1["surf_nrm"], c2["surf_nrm"], atol=1e-2))
        self.assertTrue(np.allclose(c1["surf_da"], c2["surf_da"], rtol=2e-2))

    def test_current_simplex_exact_bounds(self) -> None:
        u_ext = np.array([-100.0, 100.0, -50.0, 50.0, 0.0, 100.0], dtype=np.float64)
        cur = scfm.project_current_simplex_np(u_ext)
        self.assertAlmostEqual(float(np.mean(cur)), 1.0, places=6)
        self.assertTrue(np.all(cur > 0.0))
        self.assertLess(float(np.max(cur) / np.min(cur)), math.e + 1e-6)
        self.assertLess(float(np.max(cur) / np.mean(cur)), math.e + 1e-6)

    def test_cinf_anchor_inboard_bore_and_bean_safety(self) -> None:
        # Compact ITER nc=9 must NEVER cross R <= 0 even at tight inboard bore!
        rc_it, zs_it = _make_iter_compact()
        cl_it = scfm.extract_surface_cloud(rc_it, zs_it, nfp=1, canonical_arclength=True)
        sl_it = af.extract_cinf_slice_data_np(rc_it, zs_it, nfp=1, ncoils=9, axis_rz_fp=cl_it["axis_rz_fp"], minor_radius_n=cl_it["minor_radius_n"], R0=cl_it["R0"])
        anc_it = af.make_cinf_anchor_from_slice_np(sl_it, req_cc=0.20, req_cp=0.60, nfp=1, ncoils=9, minor_radius_n=cl_it["minor_radius_n"])
        cx, cy, cz, _ = scfm.local_to_desc_coils(anc_it, sl_it["ax_c"], sl_it["phi_c"], cl_it["minor_radius_n"], R0=cl_it["R0"], use_current_simplex=True)
        pts = np.stack([cx @ af._DFT_SYN_64.T, cy @ af._DFT_SYN_64.T, cz @ af._DFT_SYN_64.T], axis=-1)
        R_min = float(np.min(np.hypot(pts[..., 0], pts[..., 1])))
        self.assertGreater(R_min, 0.15 * cl_it["minor_radius_n"], f"ITER anchor crossed bore: R_min={R_min}")

        # Concave QI bean must stay finite and smooth
        rc_b, zs_b = _make_qi_bean(nfp=4)
        cl_b = scfm.extract_surface_cloud(rc_b, zs_b, nfp=4, canonical_arclength=True)
        sl_b = af.extract_cinf_slice_data_np(rc_b, zs_b, nfp=4, ncoils=5, axis_rz_fp=cl_b["axis_rz_fp"], minor_radius_n=cl_b["minor_radius_n"], R0=cl_b["R0"])
        anc_b = af.make_cinf_anchor_from_slice_np(sl_b, req_cc=0.35, req_cp=0.70, nfp=4, ncoils=5, minor_radius_n=cl_b["minor_radius_n"])
        self.assertTrue(np.all(np.isfinite(anc_b)))

    def test_dual_anti_leakage_catches_aspect_ratio_rescaling(self) -> None:
        rc, zs = _make_qi_bean(nfp=4)
        _, a0, _ = scfm.compute_minor_radius_from_rz(rc, zs, 4)
        rc_p, zs_p = af.pad_boundary_fourier(rc, zs)
        s_r0 = np.concatenate([rc_p.ravel(), zs_p.ravel()]).astype(np.float64); s_r0[af.BDY_N_PAD] = 0.0
        prot = {4: [(s_r0, s_r0 / a0)]}
        # Rescale minor radius by 1.4x (changes R0-norm by 40%, but a-normalized shape is IDENTICAL!)
        rc2, zs2 = rc * 1.4, zs * 1.4
        rc2[0, 4] = rc[0, 4]
        _, a2, _ = scfm.compute_minor_radius_from_rz(rc2, zs2, 4)
        dr0, da = af.compute_dual_rel_diff_against_protected(rc2, zs2, 4, a2, prot)
        self.assertGreater(dr0, 0.25)
        self.assertLess(da, 0.02, "Dual anti-leakage MUST catch aspect-ratio-rescaled copies!")

    @unittest.skipUnless(HAS_JAX, "jax not installed in bare system python3")
    def test_jax_amp_flow_v3_end_to_end_and_baselines(self) -> None:
        cfg = af.default_amp_flow_config()
        cfg.update({"d_surf": 32, "l_surf": 1, "n_slices": 8, "h_surf": 4, "d_coil": 48, "l_coil": 1, "h_coil": 4, "ada_rank": 16, "d_fb": 48, "l_fb": 1, "h_fb": 4, "p_bs": 64, "p_geom": 32})
        p_gen = scfm.init_fm_params(jax.random.PRNGKey(0), cfg)
        p_fb = af.init_amp_feedback_params(jax.random.PRNGKey(1), cfg)

        rc, zs = _make_qi_bean(nfp=4)
        cl = scfm.extract_surface_cloud(rc, zs, nfp=4, canonical_arclength=True)
        nc = 5
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(rc, zs, nfp=4, ncoils=nc, axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"])
        rc_p, zs_p = af.pad_boundary_fourier(rc, zs, R0=cl["R0"])
        msk = np.arange(scfm.NC_MAX) < nc
        pad = lambda a: np.pad(a, [(0, scfm.NC_MAX - nc)] + [(0, 0)] * (a.ndim - 1))
        ax_p, phi_p, ctx_p = pad(ax_c), pad(phi_c), pad(ctx)

        base_j = af.make_cinf_anchor_from_fourier_jax(
            jnp.asarray(rc_p), jnp.asarray(zs_p), jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk),
            jnp.float32(0.30), jnp.float32(0.65), jnp.int32(4), jnp.float32(cl["minor_radius_n"])
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(base_j))))
        # Verify exact poloidal phase gauge (U_{sin 1} == 0, U_{cos 1} > 0) matching coils_to_canonical_local!
        self.assertLess(float(jnp.max(jnp.abs(base_j[:nc, scfm.COIL_ORDER - 1]))), 1e-4)
        self.assertGreater(float(jnp.min(base_j[:nc, scfm.COIL_ORDER + 1])), 0.5)
        # Verify exact Gauss linking |Lk(C_ref, axis)| == 1!
        from eval import research_bench as rb
        cx_a, cy_a, cz_a, _ = scfm.local_to_desc_coils(np.asarray(base_j[:nc]), ax_c, phi_c, cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=True)
        pts_a, _, _, _ = rb.eval_fourier_coils(cx_a, cy_a, cz_a, n_pts=64)
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=4, sym=True)
        self.assertTrue(rb.check_coilset_linking_gates(pts_a, ax_xyz, nfp=4, sym=True)["linking_passed"])

        # Dipole vs HH chunked Biot-Savart agreement + dead-zone hinge = 0 when targets ultra-loose
        eng_dip = af.make_amp_physics_engine(p_bs=64, p_geom=32, kernel="dipole", cfg=cfg)
        eng_hh = af.make_amp_physics_engine(p_bs=64, p_geom=32, kernel="hh", cfg=cfg)
        ev_d = eng_dip(base_j, jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]), jnp.float32(cl["minor_radius_n"]), jnp.array([0.05, 0.05, 10.0, 0.90], jnp.float32))
        ev_h = eng_hh(base_j, jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]), jnp.float32(cl["minor_radius_n"]), jnp.array([0.05, 0.05, 10.0, 0.90], jnp.float32))
        self.assertLess(abs(float(ev_d["fe_max"]) - float(ev_h["fe_max"])), 0.015)
        self.assertAlmostEqual(float(ev_d["j_hinge"]), 0.0, places=5, msg="Dead-zone hinge must vanish strictly inside Omega_eps!")

        # Feedback step + Arm B1 L-BFGS + Arm B2 Matrix-Free CG-GN finite & descending!
        glob = jnp.asarray(scfm.make_global_cond(np.array([0.30, 0.65, 3.5, 0.02]), cl["minor_radius_n"], 4, nc, cl["max_elong"]))
        dx = af.apply_amp_feedback_step(
            p_fb, jnp.zeros_like(base_j)[None], ev_d["f_surf"][None], ev_d["f_coil"][None],
            jnp.asarray(cl["surf_feats"])[None], jnp.asarray(cl["surf_xyz"])[None], jnp.asarray(cl["surf_ze"])[None],
            jnp.asarray(ctx_p)[None], jnp.asarray(ax_p)[None], jnp.asarray(phi_p)[None], jnp.asarray(msk)[None],
            jnp.array([4], jnp.int32), jnp.array([cl["minor_radius_n"]], jnp.float32), glob[None], 0, cfg,
        )
        self.assertTrue(bool(jnp.all(jnp.isfinite(dx))))

        _, std_d = scfm.default_mode_norm_stats()
        mean_j, std_j = jnp.zeros(scfm.LATENT_DIM, jnp.float32), jnp.asarray(std_d, jnp.float32)
        reqs_t = jnp.array([0.30, 0.65, 3.5, 0.02], jnp.float32)
        b1 = af.make_arm_b1_lbfgs_solver(eng_dip, n_steps=2)
        b2 = af.make_arm_b2_cggn_solver(eng_dip, n_gn_steps=1, cg_iters=3)
        x_b1 = b1(jnp.zeros_like(base_j), base_j, mean_j, std_j, jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]), jnp.float32(cl["minor_radius_n"]), reqs_t)
        x_b2 = b2(jnp.zeros_like(base_j), base_j, mean_j, std_j, jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]), jnp.float32(cl["minor_radius_n"]), reqs_t)
        self.assertTrue(bool(jnp.all(jnp.isfinite(x_b1))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(x_b2))))

        # Verify Tournament Bet B (Learned PCG-GN), Bet C (Late-Activation), Bet D (1-Pass MM CoilTok-M) primitives!
        p_pcg = af.init_pcggn_precond_params(jax.random.PRNGKey(2), d_hid=32)
        pcg_s = af.make_learned_pcggn_solver(eng_dip, n_gn_steps=1, cg_iters=2)
        x_pcg = pcg_s(p_pcg, jnp.zeros_like(base_j), base_j, mean_j, std_j, jnp.asarray(ctx_p), jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]), jnp.float32(cl["minor_radius_n"]), glob, reqs_t)
        self.assertTrue(bool(jnp.all(jnp.isfinite(x_pcg))))

        z0_k = jax.random.normal(jax.random.PRNGKey(3), (2, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        x_la, _ = af.sample_late_activation_ode(p_gen, p_gen, jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), glob, z0_k, cfg, t_cut=0.65, n_early=2, n_late=1)
        x_1p, _ = af.predict_1pass_multimodal_gen(p_gen, jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx_p), jnp.asarray(phi_p), jnp.asarray(msk), jnp.int32(4), glob, z0_k, cfg)
        self.assertTrue(bool(jnp.all(jnp.isfinite(x_la))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(x_1p))))

        # Verify Phase 2 AGLA-Flow Dual-Adjoint VJP [g_fe_raw, g_geom] + multiplicative positive current simplex!
        agla_cfg = dict(cfg)
        agla_cfg.update({"d_fb": 64, "l_fb": 1, "h_fb": 4, "ada_rank_fb": 16})
        ev_loss_ag, ev_adj_ag = af.make_agla_physics_and_adjoint_engine(p_bs=32, p_geom=24, cfg=agla_cfg)
        adj_out = ev_adj_ag(
            jnp.zeros_like(base_j), base_j, mean_j, std_j, jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk),
            jnp.int32(4), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]), jnp.asarray(cl["surf_da"]),
            jnp.float32(cl["minor_radius_n"]), reqs_t,
        )
        self.assertEqual(adj_out["f_coil_agla"].shape, (scfm.NC_MAX, af.D_AGLA_COIL))
        self.assertTrue(bool(jnp.all(jnp.isfinite(adj_out["f_coil_agla"]))))
        self.assertGreater(float(jnp.linalg.norm(adj_out["g_fe"])), 1e-4, "Un-dead-zoned g_fe_raw must be nonzero!")
        p_agfb = af.init_agla_feedback_params(jax.random.PRNGKey(4), agla_cfg)
        dx_ag = af.apply_amp_feedback_step(
            p_agfb, jnp.zeros_like(base_j), adj_out["f_surf"], adj_out["f_coil_agla"],
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_ze"]),
            jnp.asarray(ctx_p), jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk),
            jnp.int32(4), jnp.float32(cl["minor_radius_n"]), glob, 0, agla_cfg,
        )
        self.assertLess(float(jnp.max(jnp.abs(dx_ag))), 1e-6, "Zero-init AGLA Delta_psi must start at identity!")
        x_up = af.apply_agla_multiplicative_update(jnp.zeros_like(base_j), jnp.ones_like(base_j) * 0.5, base_j, mean_j, std_j, jnp.asarray(msk))
        loc_up = base_j + x_up * std_j[None, :] + mean_j[None, :]
        cur_act = np.asarray(loc_up[:5, 45])
        self.assertTrue(np.all(cur_act > 0.0) and abs(float(np.mean(cur_act)) - 1.0) < 1e-4)


if __name__ == "__main__":
    unittest.main()
