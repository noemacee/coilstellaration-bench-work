"""Unit tests for Constraint-OOD-Bench v1.0 (physics accuracy, SIMSOPT parity, zero-recompile JAX AD)."""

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
except Exception:
    HAS_NUMPY = False

try:
    import jax
    import jax.numpy as jnp
    HAS_JAX = True
except Exception:
    HAS_JAX = False


def _simple_torus(nfp: int = 3, R0: float = 1.0, a: float = 0.15):
    rc = np.zeros((3, 5), dtype=np.float64)
    zs = np.zeros((3, 5), dtype=np.float64)
    rc[0, 2] = R0
    rc[1, 2] = a
    zs[1, 2] = a
    return rc, zs


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestConstraintOODBenchPhysics(unittest.TestCase):
    def test_rebco_centroid_strain_exact_vs_finite_difference_and_zero_on_planar(self):
        from eval import constraint_ood_bench as cood
        from eval import research_bench as rb

        # 1. Tilted planar elliptical loop -> EXACT 0.0 hard-way bend & centroid-frame twist!
        cx = np.zeros((1, 15), dtype=np.float64)
        cy = np.zeros((1, 15), dtype=np.float64)
        cz = np.zeros((1, 15), dtype=np.float64)
        cx[0, 7] = 1.0
        # Circle/ellipse tilted by 35 deg around X
        th_tilt = 0.61
        cx[0, 8] = 0.28  # cos(1*t)
        cy[0, 6] = 0.22 * math.cos(th_tilt)  # sin(1*t)
        cz[0, 6] = 0.22 * math.sin(th_tilt)
        pts_p, d1_p, d2_p, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=128)
        st_p = cood.eval_rebco_centroid_strain_np(pts_p, d1_p, d2_p, minor_radius=0.15)
        self.assertLess(st_p["max_strain"], 1e-12)
        self.assertLess(st_p["max_kappa_hard_a"], 1e-12)
        self.assertLess(st_p["max_omega_t_a"], 1e-12)

        # 2. Saddle-bent 3D modular coil -> verify analytical omega_t == (du_hat/ds) . v_hat via central FD!
        cy[0, 9] = 0.07   # cos(2*t) out-of-plane saddle bend
        cz[0, 5] = 0.04   # sin(2*t)
        cx[0, 10] = 0.02  # cos(3*t)
        n_fd = 4096
        pts, d1, d2, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_fd)
        st = cood.eval_rebco_centroid_strain_np(pts, d1, d2, minor_radius=0.15)
        self.assertGreater(st["max_omega_t_a"], 0.05)
        self.assertGreater(st["max_kappa_hard_a"], 0.10)

        # Central finite-difference verification of du_hat/ds . v_hat
        spd = np.linalg.norm(d1[0], axis=-1)
        t_hat = d1[0] / spd[:, None]
        w_s = spd / np.sum(spd)
        r_bar = np.sum(w_s[:, None] * pts[0], axis=0, keepdims=True)
        d_vec = pts[0] - r_bar
        u_perp = d_vec - np.sum(d_vec * t_hat, axis=-1, keepdims=True) * t_hat
        u_hat = u_perp / np.linalg.norm(u_perp, axis=-1, keepdims=True)
        v_hat = np.cross(t_hat, u_hat)
        dt = 2.0 * math.pi / float(n_fd)
        du_dt = (np.roll(u_hat, -1, axis=0) - np.roll(u_hat, 1, axis=0)) / (2.0 * dt)
        omega_fd_a = np.sum((du_dt / spd[:, None]) * v_hat, axis=-1) * 0.15
        self.assertAlmostEqual(float(np.max(np.abs(omega_fd_a))), st["max_omega_t_a"], places=4)

    def test_lha2023_em_exact_scale_invariance_and_simsopt_parity(self):
        from eval import constraint_ood_bench as cood
        from eval import research_bench as rb
        from lib import surface_cloud_fm as scfm

        rc, zs = _simple_torus(nfp=3, R0=1.0, a=0.15)
        cx, cy, cz, cur = rb.circular_offset_init(rc, zs, nfp=3, ncoils=4, req_cp=0.7, minor_radius=0.15)
        cl = scfm.extract_surface_cloud(rc, zs, nfp=3, sym=True, n_th=16, n_ze=20, minor_radius=0.15, canonical_arclength=False)

        m0 = cood.eval_lha2023_hts_em_np(cx, cy, cz, cur, cl["surf_xyz"], cl["surf_da"], nfp=3, minor_radius=0.15, r_wp_over_a=0.08, n_pts=96)
        # Scale current by 7.3x AND geometry by 3.7x -> B_surf/B_0 and f_L MUST be bit-exact invariant!
        m1 = cood.eval_lha2023_hts_em_np(
            3.7 * cx, 3.7 * cy, 3.7 * cz, 7.3 * cur,
            3.7 * cl["surf_xyz"], cl["surf_da"] * (3.7 ** 2),
            nfp=3, minor_radius=3.7 * 0.15, r_wp_over_a=0.08, n_pts=96,
        )
        self.assertGreater(m0["b_surf_max"], 1.0)
        self.assertGreater(m0["f_lorentz_max"], 0.1)
        self.assertAlmostEqual(m0["b_surf_max"], m1["b_surf_max"], places=6)
        self.assertAlmostEqual(m0["f_lorentz_max"], m1["f_lorentz_max"], places=6)

        # Verify circular loop self-force matches analytical Landreman-Hurwitz-Antonsen / SIMSOPT formula!
        # For a single circular loop of radius R=1.0, minor cross-section a_wp=0.05, current I=1:
        # Radial hoop force per unit length in mu0/(4*pi)=1 units is f_r = (I^2 / R) * (ln(8*R/a_wp) - 1 + 1/4)
        # (since delta = exp(-1/4)*a_wp -> ln(8*R/delta) - 1 = ln(8*R/a_wp) - 0.75!)
        R_loop, a_wp = 1.0, 0.05
        cx1 = np.zeros((1, 15), dtype=np.float64); cx1[0, 8] = R_loop
        cy1 = np.zeros((1, 15), dtype=np.float64); cy1[0, 6] = R_loop
        cz1 = np.zeros((1, 15), dtype=np.float64)
        pts1, d1_1, _, _ = rb.eval_fourier_coils(cx1, cy1, cz1, n_pts=256)
        dt1 = 2.0 * math.pi / 256.0
        dl1 = d1_1[0] * dt1
        q0 = pts1[0, 0]
        diff = q0[None, :] - pts1[0]
        r2 = np.sum(diff * diff, axis=-1) + cood.LHA_CIRC_EXP_NEG_HALF * (a_wp ** 2)
        B_reg0 = np.sum(np.cross(dl1, diff) / ((r2 * np.sqrt(r2))[:, None]), axis=0)
        t0 = d1_1[0, 0] / np.linalg.norm(d1_1[0, 0])
        f_num = float(np.linalg.norm(np.cross(t0, B_reg0)))
        f_exact = (1.0 / R_loop) * (math.log(8.0 * R_loop / a_wp) - 0.75)
        self.assertLess(abs(f_num - f_exact) / f_exact, 2e-3)

    def test_full_torus_cad_keepout_and_npz_roundtrip(self):
        from eval import constraint_ood_bench as cood
        from eval import research_bench as rb

        rc, zs = _simple_torus(nfp=3, R0=1.0, a=0.15)
        cx, cy, cz, cur = rb.circular_offset_init(rc, zs, nfp=3, ncoils=4, req_cp=0.7, minor_radius=0.15)
        pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
        pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=3, sym=True)

        # Port placed strictly in phi < 0 mirror half-period MUST be caught by full-torus check!
        phi_mir = -0.5 * math.pi / 12.0
        g_mir = cood.build_port_geom_vec(1.15, 0.0, phi_mir, radius_a=0.40, direction="radial")
        d_u = cood.eval_cad_keepout_np(pts_u, g_mir, R0=1.0, minor_radius=0.15)
        d_ft = cood.eval_cad_keepout_np(pts_all, g_mir, R0=1.0, minor_radius=0.15)
        self.assertLess(d_ft, d_u)
        self.assertLess(d_ft, 0.35)

        # Roundtrip save/load of ConstraintOODInstance
        spec = cood.make_empty_constraint_spec_np()
        spec["active_mask"][0] = 1.0
        spec["port_geom"] = g_mir
        inst = cood.ConstraintOODInstance(
            instance_id="test_001", axis="cad_keepout", subfamily="port_equatorial",
            geom_split="G-OOD", source="synthetic", nfp=3, ncoils=4, sym=True,
            minor_radius=0.15, R0=1.0, r_cos=rc, z_sin=zs, reqs=np.array([0.3, 0.7, 3.5, 0.02]),
            spec=spec, ref_cx=cx, ref_cy=cy, ref_cz=cz, ref_cur=cur,
            cert_cx=cx, cert_cy=cy, cert_cz=cz, cert_cur=cur, cert_meta={"ok": True},
        )
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "test_cood.npz"
            cood.save_constraint_ood_suite_npz(p, [inst], {"version": "1.0"})
            loaded, meta = cood.load_constraint_ood_suite_npz(p)
            self.assertEqual(meta["version"], "1.0")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0].instance_id, "test_001")
            self.assertTrue(np.allclose(loaded[0].spec["port_geom"], g_mir))

    @unittest.skipUnless(HAS_JAX, "jax not installed in bare system python3")
    def test_zero_recompile_jax_oracle_grad_and_jvp_on_perfect_circle(self):
        from eval import constraint_ood_bench as cood
        from eval import research_bench as rb
        from lib import amp_flow as af
        from lib import surface_cloud_fm as scfm

        rc, zs = _simple_torus(nfp=3, R0=1.0, a=0.15)
        cx, cy, cz, cur = rb.circular_offset_init(rc, zs, nfp=3, ncoils=4, req_cp=0.7, minor_radius=0.15)
        cl = scfm.extract_surface_cloud(rc, zs, nfp=3, sym=True, n_th=16, n_ze=16, minor_radius=0.15, canonical_arclength=False)
        C0 = jnp.asarray(np.stack([cx, cy, cz], axis=1), jnp.float32)  # perfect circles!
        cur0 = jnp.asarray(cur, jnp.float32)
        mask0 = jnp.ones((4,), dtype=bool)
        B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(48, scfm.COIL_ORDER)
        R_sym = jnp.asarray(af._R_TAB_NP[3, :6], jnp.float32)
        s_sym = jnp.asarray(af._S_TAB_NP[3, :6], jnp.float32)
        m_sym = jnp.asarray(af._M_TAB_NP[3, :6], jnp.float32)
        sxyz = jnp.asarray(cl["surf_xyz"], jnp.float32)
        sda = jnp.asarray(cl["surf_da"], jnp.float32)

        compile_count = [0]

        @jax.jit
        def _eval_and_grad(C_in, cur_in, spec_in):
            compile_count[0] += 1

            def _loss(C_v, cur_v):
                cv, wv = cood.eval_constraint_spec_jax(
                    C_v, cur_v, mask0, jnp.int32(3), jnp.float32(0.15), sxyz, sda, spec_in,
                    jnp.asarray(B_g, jnp.float32), jnp.asarray(dB_g, jnp.float32), jnp.asarray(d2B_g, jnp.float32),
                    R_sym, s_sym, m_sym,
                )
                return jnp.sum(wv * cv * cv), cv

            (lv, cv), (gC, gI) = jax.value_and_grad(_loss, argnums=(0, 1), has_aux=True)(C_in, cur_in)
            # Also verify forward-mode JVP (used by Arm C2-Fast CG-GN) is 100% finite!
            _, jv = jax.jvp(lambda x: _loss(x, cur_in)[1], (C_in,), (jnp.ones_like(C_in) * 1e-3,))
            return lv, cv, gC, gI, jv

        # Call with 3 completely different active constraint specs -> MUST trigger ONLY ONE XLA compile!
        for mask_bits in ([1, 0, 0, 0, 1, 1], [0, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1]):
            sp = cood.make_empty_constraint_spec_np()
            sp["active_mask"] = np.array(mask_bits, dtype=np.float32)
            sp["em_caps"] = np.array([0.08, 1.5, 0.5, 0.40], dtype=np.float32)
            sp["mech_caps"] = np.array([0.2, 0.1, 10.0, 0.0], dtype=np.float32)
            lv, cv, gC, gI, jv = _eval_and_grad(C0, cur0, cood.constraint_spec_to_jax(sp, jnp.float32))
            self.assertTrue(bool(jnp.isfinite(lv)))
            self.assertTrue(bool(jnp.all(jnp.isfinite(gC))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(gI))))
            self.assertTrue(bool(jnp.all(jnp.isfinite(jv))))
        self.assertEqual(compile_count[0], 1)


if __name__ == "__main__":
    unittest.main()
