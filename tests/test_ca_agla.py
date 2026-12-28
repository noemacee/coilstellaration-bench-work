"""Unit tests for CA-AGLA (AGLA-Flow v3): bore dead-zone, finite-beta sign, max-norm L8, zero-leakage invariance."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

try:
    import numpy as np
    HAS_NUMPY = True
except Exception:
    np = None  # type: ignore
    HAS_NUMPY = False

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

if HAS_NUMPY:
    from lib import ca_agla as ca
    from lib import surface_cloud_fm as scfm


def _has_jax() -> bool:
    if not HAS_NUMPY:
        return False
    try:
        import jax  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestCaAglaPrimitives(unittest.TestCase):
    def test_bore_projection_deadzone_and_rescue(self) -> None:
        """Pi_bore MUST be bit-exact 0.0 on normal shapes AND strictly rescue W7-X/ITER bore violations."""
        nc = 5
        nfp = 5
        a_n = 0.095  # W7-X-like A ~ 10.5
        ax_c = np.tile(np.array([[1.0, 0.0]], dtype=np.float32), (nc, 1))
        mask_c = np.ones((nc,), dtype=bool)
        mode_mean, mode_std = scfm.default_mode_norm_stats()

        # Synthetic coil_ctx with plasma radius r_loc in [-1.4, 1.4]
        th16 = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        ctx = np.zeros((nc, scfm.D_COIL_CTX), dtype=np.float32)
        ctx[:, 0:16] = 1.2 * np.cos(th16)[None, :]
        ctx[:, 16:32] = 1.4 * np.sin(th16)[None, :]
        ctx[:, -3] = 1.4

        # Case 1: Normal req_cp = 0.7a, req_cc = 0.3a -> well above R_bore (~0.25) -> BIT-EXACT DEAD ZONE!
        ctx[:, -2] = 1.4 + 0.7
        base_ok = scfm.make_base_local_from_ctx_np(ctx)
        x_ok = np.zeros((nc, scfm.LATENT_DIM), dtype=np.float32)
        x_proj_ok = ca.project_inboard_bore_np(x_ok, base_ok, mode_mean, mode_std, ctx, ax_c, mask_c, nfp, a_n, 0.30, 0.70)
        self.assertEqual(float(np.max(np.abs(x_proj_ok - x_ok))), 0.0)

        # Case 2: Extreme compact low-A (A=2.5 -> a_n=0.40) + thick blanket cp=1.8a -> breaches R_bore!
        a_low = 0.40
        ctx_low = ctx.copy()
        ctx_low[:, -2] = 1.4 + 1.8
        base_low = scfm.make_base_local_from_ctx_np(ctx_low)
        x_low = np.zeros((nc, scfm.LATENT_DIM), dtype=np.float32)
        x_proj_low = ca.project_inboard_bore_np(x_low, base_low, mode_mean, mode_std, ctx_low, ax_c, mask_c, 2, a_low, 0.30, 1.80)
        loc_new = base_low + x_proj_low * mode_std[None, :] + mode_mean[None, :]
        # Check orientation preserved (L_U_cos1 > 0) and exact inboard floor met!
        self.assertTrue(np.all(loc_new[:, scfm.COIL_ORDER + 1] > 0.0))
        U_c = loc_new[:, 0:15] * a_low
        U_c[:, scfm.COIL_ORDER] += ax_c[:, 0]
        U_pts = U_c @ ca._B_G48_NP.T
        r_bore = max(0.28 * a_low, 1.05 * 0.30 * a_low / (2.0 * math.sin(math.pi / (2.0 * 2 * nc))))
        self.assertGreaterEqual(float(np.min(U_pts)), r_bore + 0.05 * a_low - 1e-4)

    def test_max_normalized_l8_numerical_stability(self) -> None:
        """Max-normalized L8 must stay finite and accurate across 18 orders of magnitude."""
        w = np.ones((256,), dtype=np.float64) / 256.0
        for scale in (1e-10, 1e-3, 1.0, 1e2, 1e6):
            r = np.linspace(-1.0, 1.0, 256) * scale
            l_val, r_l8, h_hot = ca.max_normalized_l8_np(r, w)
            self.assertTrue(math.isfinite(l_val) and math.isfinite(r_l8))
            self.assertTrue(np.all(np.isfinite(h_hot)))
            if scale >= 1e-6:
                self.assertGreater(r_l8, 0.5 * scale)
                self.assertLessEqual(r_l8, 1.01 * scale)
            else:
                self.assertLess(r_l8, 1e-9)

    def test_synthetic_bn_odd_symmetry_and_zero_mean(self) -> None:
        """Odd stellarator-symmetric b_n^target must have exact zero area mean and odd flip symmetry."""
        rng = np.random.default_rng(42)
        tbl = rng.normal(size=(ca.BN_M_MAX, 2 * ca.BN_N_HALF + 1)).astype(np.float32) * 0.02
        th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ze = (np.arange(36) + 0.5) * (math.pi / (3.0 * 36.0))
        da = np.ones((36 * 24,), dtype=np.float64) * (1.0 + 0.1 * np.cos(np.tile(th, 36)))
        bn = ca.eval_bn_sin_mn_np(tbl, th, ze, nfp=3, surf_da=da)
        w = da / np.sum(da)
        self.assertLess(abs(float(np.sum(w * bn))), 1e-6)
        # Check odd symmetry at (-th, -ze) == -bn(th, ze) for uniform da (zero integral of sin)
        da_u = np.ones((16 * 16,), dtype=np.float64)
        th16 = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        ze16 = np.linspace(0.0, math.pi / 3.0, 16, endpoint=False)
        bn_p = ca.eval_bn_sin_mn_np(tbl, th16, ze16, nfp=3, surf_da=da_u)
        bn_m = ca.eval_bn_sin_mn_np(tbl, -th16, -ze16, nfp=3, surf_da=da_u)
        self.assertLess(float(np.max(np.abs(bn_p + bn_m))), 1e-5)

    def test_finite_beta_sign_convention(self) -> None:
        """Sign-safe virtual casing helper must auto-flip s_tor when B_eq is anti-aligned with B_coil(x0)."""
        N = 64
        B_c0 = np.tile(np.array([[0.0, -1.0, 0.0]]), (N, 1))
        B_pl = np.tile(np.array([[0.05, 0.0, 0.0]]), (N, 1))
        nrm = np.tile(np.array([[1.0, 0.0, 0.0]]), (N, 1))
        da = np.ones((N,))

        # Aligned B_eq (same sign as B_c0) -> s_tor = +1 -> bn_target = -0.05 / 1.0 = -0.05
        bn_pos, s_pos, bbar_pos = ca.compute_finite_beta_bn_target_np(B_c0, B_c0 + B_pl, B_pl, nrm, da)
        self.assertEqual(s_pos, 1.0)
        self.assertAlmostEqual(float(np.mean(bn_pos)), -0.05, places=5)

        # Anti-aligned B_eq (opposite toroidal direction) -> s_tor = -1 -> bn_target = +0.05
        bn_neg, s_neg, _ = ca.compute_finite_beta_bn_target_np(B_c0, -B_c0 + B_pl, B_pl, nrm, da)
        self.assertEqual(s_neg, -1.0)
        self.assertAlmostEqual(float(np.mean(bn_neg)), +0.05, places=5)

    def test_repulsive_boltzmann_selection_diversity(self) -> None:
        """Repulsive Boltzmann selector must pick diverse distinct basins rather than duplicates."""
        rng = np.random.default_rng(7)
        # 2 distinct clusters of 8 near-identical coils each + energies slightly favoring cluster 0
        c0 = np.zeros((8, 4, scfm.LATENT_DIM), dtype=np.float32) + rng.normal(0, 0.01, (8, 4, scfm.LATENT_DIM)).astype(np.float32)
        c1 = np.ones((8, 4, scfm.LATENT_DIM), dtype=np.float32) * 0.8 + rng.normal(0, 0.01, (8, 4, scfm.LATENT_DIM)).astype(np.float32)
        locs = np.concatenate([c0, c1], axis=0)
        en = np.concatenate([np.linspace(0.0, 0.05, 8), np.linspace(0.10, 0.15, 8)])
        sel = ca.select_repulsive_boltzmann_np(locs, en, k_keep=4, beta_div=2.0)
        self.assertEqual(len(sel), 4)
        self.assertEqual(len(set(sel.tolist())), 4)
        # Must select from BOTH clusters (not all 4 from cluster 0!)
        self.assertTrue(np.any(sel < 8) and np.any(sel >= 8))

    @unittest.skipUnless(_has_jax(), "jax not installed in local python")
    def test_ca_agla_constraint_invariance_and_end_to_end(self) -> None:
        """Mandatory Zero-Leakage Invariance Test (Blocker 6) + full JAX forward/backward, r_psi_perp, Arm N-0 & unseen oracles."""
        import jax
        import jax.numpy as jnp

        cfg = ca.default_ca_agla_config()
        cfg["d_fb"] = 64
        cfg["l_fb"] = 1
        cfg["h_fb"] = 4
        params = ca.init_ca_agla_params(jax.random.PRNGKey(0), cfg)
        params_n0 = ca.init_ca_agla_params(jax.random.PRNGKey(1), {**cfg, "analytic_only": True})

        nc = 4
        n_fb = 64
        key = jax.random.PRNGKey(123)
        k1, k2, k3, k4, k5 = jax.random.split(key, 5)
        x_std = jax.random.normal(k1, (nc, scfm.LATENT_DIM)) * 0.2
        ctx_geom = jax.random.normal(k2, (nc, ca.D_CA_CTX_GEOM)) * 0.2
        sf_fb = jax.random.normal(k3, (n_fb, scfm.D_SURF)) * 0.2
        sxyz_fb = jax.random.normal(k4, (n_fb, 3))
        sze_fb = jnp.linspace(0.0, 1.0, n_fb)
        ax_c = jnp.tile(jnp.array([[1.0, 0.0]]), (nc, 1))
        phi_c = jnp.linspace(0.1, 0.9, nc)
        mask_c = jnp.ones((nc,), dtype=bool)
        h0 = jnp.zeros((nc, cfg["d_fb"]))

        # 1. Bit-exact invariance across distinct reqs[0..2] when base constraints dropped (verifies Nit #1: zero req_cc leak!)
        eng = ca.make_ca_physics_engine(p_bs=32, p_geom=24, cfg=cfg, dtype_str="float32")
        base_loc = jnp.zeros((nc, scfm.LATENT_DIM), jnp.float32)
        base_loc = base_loc.at[:, scfm.COIL_ORDER + 1].set(2.0).at[:, 30 + scfm.COIL_ORDER - 1].set(2.0).at[:, 45].set(1.0)
        mm, ms = scfm.default_mode_norm_stats()
        mm_j, ms_j = jnp.asarray(mm, jnp.float32), jnp.asarray(ms, jnp.float32)
        s_xyz = jnp.stack([jnp.cos(sze_fb), jnp.sin(sze_fb), 0.1 * jnp.sin(2.0 * sze_fb)], axis=-1)
        s_nrm = s_xyz / jnp.sqrt(jnp.sum(s_xyz * s_xyz, axis=-1, keepdims=True) + 1e-8)
        s_da = jnp.ones((n_fb,), jnp.float32) / float(n_fb)
        bn_t = jnp.zeros((n_fb,), jnp.float32)
        lam = jnp.zeros((12,), jnp.float32)

        cs_a = ca.make_default_con_spec_jax([0.10, 0.30, 1.5, 0.015], n_coils_pad=nc)
        cs_b = ca.make_default_con_spec_jax([0.90, 2.50, 9.0, 0.015], n_coils_pad=nc)
        for cs_x in (cs_a, cs_b):
            cs_x["m_cc"] = jnp.float32(0.0)
            cs_x["m_cp"] = jnp.float32(0.0)
            cs_x["m_cv"] = jnp.float32(0.0)

        ora_a = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_a, lam, 1.0)
        ora_b = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_b, lam, 1.0)
        self.assertEqual(float(jnp.max(jnp.abs(ora_a["g_con"] - ora_b["g_con"]))), 0.0)

        # Verify strip_req_cp_from_ctx_jax is bit-exact invariant to req_cp slot (-2)
        ctx_full_a = jnp.zeros((nc, scfm.D_COIL_CTX), jnp.float32).at[:, -2].set(0.5)
        ctx_full_b = jnp.zeros((nc, scfm.D_COIL_CTX), jnp.float32).at[:, -2].set(3.5)
        self.assertEqual(float(jnp.max(jnp.abs(ca.strip_req_cp_from_ctx_jax(ctx_full_a) - ca.strip_req_cp_from_ctx_jax(ctx_full_b)))), 0.0)

        dx_p = jnp.zeros_like(x_std)
        gp_p = jnp.zeros_like(x_std)
        p1_qn = jnp.zeros_like(x_std)
        fs_A, cs_A, fc_A, dirs_A = ca.build_ca_step_features(
            x_std, ora_a, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8
        )
        fs_B, cs_B, fc_B, dirs_B = ca.build_ca_step_features(
            x_std, ora_b, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8
        )
        dx_A, h_A = ca.apply_ca_agla_step(params, h0, fs_A, cs_A, fc_A, dirs_A, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg)
        dx_B, h_B = ca.apply_ca_agla_step(params, h0, fs_B, cs_B, fc_B, dirs_B, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg)
        self.assertEqual(float(jnp.max(jnp.abs(dx_A - dx_B))), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dx_A)) and jnp.all(jnp.isfinite(h_A))))

        # v3.5 4-band preconditioned p_con MUST preserve bit-exact 0.0 invariance to reqs[0..2]!
        cfg_v35 = {**cfg, "p_con_v35": True}
        fs_A35, cs_A35, fc_A35, dirs_A35 = ca.build_ca_step_features(
            x_std, ora_a, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8, p_con_v35=True
        )
        fs_B35, cs_B35, fc_B35, dirs_B35 = ca.build_ca_step_features(
            x_std, ora_b, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8, p_con_v35=True
        )
        dx_A35, h_A35 = ca.apply_ca_agla_step(params, h0, fs_A35, cs_A35, fc_A35, dirs_A35, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg_v35)
        dx_B35, _ = ca.apply_ca_agla_step(params, h0, fs_B35, cs_B35, fc_B35, dirs_B35, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg_v35)
        self.assertEqual(float(jnp.max(jnp.abs(dx_A35 - dx_B35))), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dx_A35)) and jnp.all(jnp.isfinite(h_A35))))

        # v3.5-R2 per-DOF diagonal constraint preconditioner + Exact-L1 MUST also preserve bit-exact 0.0 invariance!
        cfg_v35d = {**cfg, "p_con_v35_diag": True, "exact_l1_con": 0.45}
        eng_l1 = ca.make_ca_physics_engine(p_bs=16, p_geom=24, cfg=cfg_v35d, dtype_str="float32")
        sup_l1_a = eng_l1["eval_supervision"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_a)
        sup_l1_b = eng_l1["eval_supervision"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_b)
        self.assertEqual(float(jnp.abs(sup_l1_a["j_con_cap"] - sup_l1_b["j_con_cap"])), 0.0)
        self.assertEqual(float(jnp.abs(sup_l1_a["j_sup"] - sup_l1_b["j_sup"])), 0.0)
        vc1 = jnp.ones_like(x_std)
        fs_Ad, cs_Ad, fc_Ad, dirs_Ad = ca.build_ca_step_features(
            x_std, ora_a, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8, v_con_ema=vc1, p_con_v35_diag=True
        )
        fs_Bd, cs_Bd, fc_Bd, dirs_Bd = ca.build_ca_step_features(
            x_std, ora_b, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 1.0, lam, 0, 8, v_con_ema=vc1, p_con_v35_diag=True
        )
        dx_Ad, h_Ad = ca.apply_ca_agla_step(params, h0, fs_Ad, cs_Ad, fc_Ad, dirs_Ad, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg_v35d)
        dx_Bd, _ = ca.apply_ca_agla_step(params, h0, fs_Bd, cs_Bd, fc_Bd, dirs_Bd, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg_v35d)
        self.assertEqual(float(jnp.max(jnp.abs(dx_Ad - dx_Bd))), 0.0)
        self.assertTrue(bool(jnp.all(jnp.isfinite(dx_Ad)) and jnp.all(jnp.isfinite(h_Ad))))

        # 2. Check finite W=2 BPTT gradient through make_ca_agla_step_fn + eval_supervision (including Exact-L1 + p_con_v35_diag)
        step_fn = ca.make_ca_agla_step_fn(eng_l1, cfg_v35d)
        cs_on = ca.make_default_con_spec_jax([0.25, 0.60, 4.0, 0.02], n_coils_pad=nc)

        def _loss_w2(p_in):
            carry = ca.init_ca_carry(x_std, cfg_v35d)
            carry, _ = step_fn(p_in, carry, 0, 6, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ctx_geom, ax_c, phi_c, mask_c, 3, 0.2, 2.0, 0.02, cs_on)
            carry, _ = step_fn(p_in, carry, 1, 6, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ctx_geom, ax_c, phi_c, mask_c, 3, 0.2, 2.0, 0.02, cs_on)
            return eng_l1["eval_supervision"](carry[0], base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.02, cs_on)["j_sup"]

        l_val, g_p = jax.value_and_grad(_loss_w2)(params)
        self.assertTrue(bool(jnp.isfinite(l_val)))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(leaf))) for leaf in jax.tree_util.tree_leaves(g_p)))

        # 3. Structural non-sabotage check (v3.1 Fix #1): even with large adversarial r_psi along +g_con,
        # dx_raw MUST have non-positive inner product with g_con whenever c_gate > 0.1!
        cs_viol = ca.make_default_con_spec_jax([1.50, 1.50, 1.5, 0.015], n_coils_pad=nc)
        ora_v = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_viol, lam, 8.0)
        fs_v, cs_v, fc_v, dirs_v = ca.build_ca_step_features(
            x_std, ora_v, bn_t, ctx_geom, dx_p, gp_p, p1_qn, mask_c, 3, 0.2, 2.0, 0.015, 8.0, lam, 0, 20, n_inner_al=4
        )
        # Inject adversarial r_psi bias aligned with +g_con
        p_adv = jax.tree_util.tree_map(lambda z: z, params)
        p_adv["out_head"] = dict(params["out_head"])
        p_adv["out_head"]["b_res"] = jnp.mean(ora_v["g_con"], axis=0) * 5.0
        dx_adv, _ = ca.apply_ca_agla_step(p_adv, h0, fs_v, cs_v, fc_v, dirs_v, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg)
        dot_adv = float(jnp.sum(dx_adv * ora_v["g_con"]))
        self.assertLessEqual(dot_adv, 1e-3, f"Structural non-sabotage failed: dot(dx, g_con)={dot_adv}")

        # 4. Arm N-0 analytic-only check + unseen Planarity / Port / Bmax oracles + @physical_constraint con_ctx/con_params
        dx_n0, _ = ca.apply_ca_agla_step(params_n0, h0, fs_A, cs_A, fc_A, dirs_A, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, {**cfg, "analytic_only": True})
        self.assertTrue(bool(jnp.all(jnp.isfinite(dx_n0))))
        for fn in (
            ca.make_unseen_planarity_con_fn(1.0, p_geom=24),
            ca.make_unseen_port_cylinder_con_fn(1.2, 0.0, 0.3, 0.4, p_geom=24),
            ca.make_unseen_bmax_lorentz_con_fn(2.5, p_geom=24),
        ):
            ora_e = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.02, cs_on, lam, 1.0, extra_con_fn=fn)
            self.assertTrue(bool(jnp.all(jnp.isfinite(ora_e["g_con"]))))

        from lib.agla_infer import physical_constraint

        @physical_constraint
        def _phys_r_cap(ctx, cp):
            # Physical-meter outer radius cap using JAX-traced con_params + bool mask_sym & mask_c!
            valid = (ctx["mask_sym"][:, None] & ctx["mask_c"][None, :])[:, :, None]
            r_cyl_m = jnp.sqrt(ctx["pts_all_m"][..., 0] ** 2 + ctx["pts_all_m"][..., 1] ** 2 + 1e-8)
            r_cyl_m = jnp.where(valid, r_cyl_m, 0.0)
            c_rad = jnp.max(r_cyl_m) / jnp.maximum(cp["r_max_m"], 1e-3) - 1.0
            c_many = jnp.broadcast_to(c_rad[None], (24,))
            w_many = jnp.ones((24,), dtype=c_many.dtype)
            return c_many, w_many

        cs_phys = dict(cs_on)
        cs_phys["R0_m"] = jnp.float32(5.5)
        cs_phys["con_params"] = {"r_max_m": jnp.float32(7.0)}
        lam_32 = jnp.zeros((32,), jnp.float32)
        ora_p = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.02, cs_phys, lam_32, 1.0, extra_con_fn=_phys_r_cap)
        self.assertTrue(bool(jnp.all(jnp.isfinite(ora_p["g_con"]))))
        self.assertGreater(int(ora_p["co"]["c_vec"].shape[0]), 20)


if __name__ == "__main__":
    unittest.main()
