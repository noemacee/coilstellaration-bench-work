"""Unit tests for minimal 3-equation CA-AGLA v4 (zero-leakage invariance, non-sabotage, BPTT, .npz)."""

from __future__ import annotations

import sys
import tempfile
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


def _has_jax() -> bool:
    if not HAS_NUMPY:
        return False
    try:
        import jax  # noqa: F401
        return True
    except Exception:
        return False


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestCaAglaV4(unittest.TestCase):
    def test_v4_config_and_code_simplicity_contract(self) -> None:
        from lib import ca_agla_v4 as v4

        cfg_ema = v4.default_ca_agla_v4_config(use_gru=False)
        cfg_gru = v4.default_ca_agla_v4_config(use_gru=True)
        self.assertEqual(cfg_ema["model_version"], "ca_agla_v4")
        self.assertFalse(cfg_ema["use_gru"])
        self.assertTrue(cfg_gru["use_gru"])
        self.assertEqual(v4.D_V4_COIL, 188)
        self.assertEqual(v4.D_V4_STEP, 12)
        self.assertEqual(v4.D_V4_SURF, 3)

    def test_port_homotopy_barrier_detector_distinguishes_opposite_vs_same_side(self) -> None:
        from scripts.ablate_stage1_flow_v4 import check_port_homotopy_pair_np

        # Port cylinder centered at (2.0, 0.0, 0.0) along +x with radius 0.4 m
        orig = np.array([2.0, 0.0, 0.0], dtype=np.float64)
        pdir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        rad = 0.40
        th = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
        # Coil A passes strictly on +y side (y = +0.60), Coil B on -y side (y = -0.60)
        pts_a = np.stack([2.2 + 0.1 * np.cos(th), np.full_like(th, 0.60), 0.1 * np.sin(th)], axis=-1)[None]
        pts_b = np.stack([2.2 + 0.1 * np.cos(th), np.full_like(th, -0.60), 0.1 * np.sin(th)], axis=-1)[None]
        # Shift B's poloidal phase by 17 indices + reverse orientation to test gauge-invariant alignment!
        pts_b_perm = np.roll(pts_b[:, ::-1, :], 17, axis=1)
        res_opp = check_port_homotopy_pair_np(pts_a, pts_b_perm, orig, pdir, rad, nfp=1, sym=False)
        self.assertTrue(res_opp["both_clear"])
        self.assertTrue(res_opp["barrier_crossed"])
        self.assertLess(res_opp["d_mid_m"], 0.05)

        # Coil C also on +y side (y = +0.75) -> same homotopy basin, midpoint clears port!
        pts_c = np.stack([2.2 + 0.1 * np.cos(th), np.full_like(th, 0.75), 0.1 * np.sin(th)], axis=-1)[None]
        res_same = check_port_homotopy_pair_np(pts_a, pts_c, orig, pdir, rad, nfp=1, sym=False)
        self.assertTrue(res_same["both_clear"])
        self.assertFalse(res_same["barrier_crossed"])
        self.assertGreater(res_same["d_mid_m"], 0.60)

        # Non-tautological alignment test: a coil encircling the port axis at r=0.60 m compared against
        # a 180-deg phase-shifted + reversed copy. Without exact alignment, midpoint collapses onto (2.2,0,0)
        # (d_mid=0 -> false barrier_crossed=True); with exact alignment, d_mid == 0.60 -> barrier_crossed=False!
        pts_enc = np.stack([np.full_like(th, 2.2), 0.60 * np.cos(th), 0.60 * np.sin(th)], axis=-1)[None]
        pts_enc_perm = np.roll(pts_enc[:, ::-1, :], 32, axis=1)
        # Confirm unaligned midpoint actually collapses to zero before testing alignment recovery
        self.assertLess(float(np.min(np.linalg.norm(0.5 * (pts_enc + pts_enc_perm)[0, :, 1:], axis=-1))), 0.05)
        res_enc = check_port_homotopy_pair_np(pts_enc, pts_enc_perm, orig, pdir, rad, nfp=1, sym=False)
        self.assertTrue(res_enc["both_clear"])
        self.assertFalse(res_enc["barrier_crossed"])
        self.assertGreater(res_enc["d_mid_m"], 0.58)
        self.assertGreater(res_enc["d_min_seg_m"], 0.58)

    @unittest.skipUnless(_has_jax(), "jax not installed in local python")
    def test_v4_zero_leakage_invariance_non_sabotage_and_bptt(self) -> None:
        import jax
        import jax.numpy as jnp

        from lib import agla_infer as ai
        from lib import ca_agla as ca
        from lib import ca_agla_v4 as v4
        from lib import surface_cloud_fm as scfm

        nc, n_fb = 4, 64
        key = jax.random.PRNGKey(7)
        k1, k2, k3 = jax.random.split(key, 3)
        x_std = jax.random.normal(k1, (nc, scfm.LATENT_DIM)) * 0.2
        sf_fb = jax.random.normal(k2, (n_fb, scfm.D_SURF)) * 0.2
        sze_fb = jnp.linspace(0.0, 1.0, n_fb)
        s_xyz = jnp.stack([jnp.cos(sze_fb), jnp.sin(sze_fb), 0.1 * jnp.sin(2.0 * sze_fb)], axis=-1)
        s_nrm = s_xyz / jnp.sqrt(jnp.sum(s_xyz * s_xyz, axis=-1, keepdims=True) + 1e-8)
        s_da = jnp.ones((n_fb,), jnp.float32) / float(n_fb)
        bn_t = jnp.zeros((n_fb,), jnp.float32)
        ax_c = jnp.tile(jnp.array([[1.0, 0.0]], jnp.float32), (nc, 1))
        phi_c = jnp.linspace(0.1, 0.9, nc)
        mask_c = jnp.ones((nc,), dtype=bool)
        base_loc = jnp.zeros((nc, scfm.LATENT_DIM), jnp.float32).at[:, scfm.COIL_ORDER + 1].set(2.0).at[:, 30 + scfm.COIL_ORDER - 1].set(2.0).at[:, 45].set(1.0)
        mm, ms = scfm.default_mode_norm_stats()
        mm_j, ms_j = jnp.asarray(mm, jnp.float32), jnp.asarray(ms, jnp.float32)

        for use_gru in (False, True):
            cfg = v4.default_ca_agla_v4_config(use_gru=use_gru)
            params = v4.init_ca_agla_v4_params(jax.random.PRNGKey(11 if use_gru else 10), cfg)
            n_params = scfm.count_params(params)
            # Must stay strictly compact (< 2.0M Stage-2 params vs 4.3M in v3.5!)
            self.assertLess(n_params, 2_000_000)

            eng = ca.make_ca_physics_engine(p_bs=16, p_geom=24, cfg=cfg, dtype_str="float32")
            step_fn = v4.make_ca_agla_v4_step_fn(eng, cfg)

            # 1. Bit-exact 0.0 invariance across distinct reqs[0..2] when base masks dropped
            cs_a = ca.make_default_con_spec_jax([0.10, 0.30, 1.5, 0.015], n_coils_pad=nc)
            cs_b = ca.make_default_con_spec_jax([0.90, 2.50, 9.0, 0.015], n_coils_pad=nc)
            for cs_x in (cs_a, cs_b):
                cs_x["m_cc"] = jnp.float32(0.0)
                cs_x["m_cp"] = jnp.float32(0.0)
                cs_x["m_cv"] = jnp.float32(0.0)
            c0 = v4.init_ca_v4_carry(x_std, cfg, n_con_slots=32)
            ca_out, _ = step_fn(params, c0, 0, 24, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ax_c, phi_c, mask_c, 3, 0.2, 0.015, cs_a)
            cb_out, _ = step_fn(params, c0, 0, 24, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ax_c, phi_c, mask_c, 3, 0.2, 0.015, cs_b)
            self.assertEqual(float(jnp.max(jnp.abs(ca_out[0] - cb_out[0]))), 0.0)

            # 2. Structural non-sabotage check under adversarial +g_con residual bias
            cs_viol = ca.make_default_con_spec_jax([1.50, 1.50, 1.5, 0.015], n_coils_pad=nc)
            lam32 = jnp.zeros((32,), jnp.float32)
            ora_v = eng["eval_dual_oracle"](x_std, base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.015, cs_viol, lam32, 8.0)
            fs_v, cs_v, fc_v, dirs_v = v4.build_v4_step_inputs(
                x_std, ora_v, bn_t, jnp.zeros_like(x_std), jnp.ones_like(x_std), jnp.ones_like(x_std), mask_c, 3, 0.2, 0.015, 8.0, 0, 24
            )
            p_adv = jax.tree_util.tree_map(lambda z: z, params)
            p_adv["out_head"] = dict(params["out_head"])
            p_adv["out_head"]["b_res"] = jnp.mean(ora_v["g_con"], axis=0) * 5.0
            dx_adv, _ = v4.apply_ca_agla_v4_step(p_adv, c0[-1], fs_v, cs_v, fc_v, dirs_v, sf_fb, s_xyz, sze_fb, ax_c, phi_c, mask_c, 3, 0.2, cfg)
            self.assertLessEqual(float(jnp.sum(dx_adv * ora_v["g_con"])), 1e-3)

            # 3. Finite W=2 BPTT gradients + safe .npz roundtrip
            cs_on = ca.make_default_con_spec_jax([0.25, 0.60, 4.0, 0.02], n_coils_pad=nc)

            def _loss_w2(p_in):
                c = v4.init_ca_v4_carry(x_std, cfg, n_con_slots=32)
                c, _ = step_fn(p_in, c, 0, 24, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ax_c, phi_c, mask_c, 3, 0.2, 0.02, cs_on)
                c, _ = step_fn(p_in, c, 1, 24, base_loc, mm_j, ms_j, sf_fb, s_xyz, s_nrm, s_da, sze_fb, bn_t, ax_c, phi_c, mask_c, 3, 0.2, 0.02, cs_on)
                return eng["eval_supervision"](c[0], base_loc, mm_j, ms_j, ax_c, phi_c, mask_c, 3, s_xyz, s_nrm, s_da, bn_t, 0.2, 0.02, cs_on)["j_sup"]

            lv, gp = jax.value_and_grad(_loss_w2)(params)
            self.assertTrue(bool(jnp.isfinite(lv)))
            self.assertTrue(all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree_util.tree_leaves(gp)))

            with tempfile.TemporaryDirectory() as td:
                p_npz = Path(td) / f"v4_gru{int(use_gru)}.npz"
                ai.save_safe_checkpoint({"cfg": cfg, "params_v4": params}, p_npz)
                ld = ai.load_checkpoint(p_npz)
                self.assertEqual(float(np.max(np.abs(ld["params_v4"]["out_head"]["b_alpha"] - np.asarray(params["out_head"]["b_alpha"])))), 0.0)


if __name__ == "__main__":
    unittest.main()
