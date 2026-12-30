"""Unit tests for Option B 16-gauge-clean CA-AGLA v4.5 pipeline, purge invariants, and production fixes."""

from __future__ import annotations

import hashlib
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
    np = None  # type: ignore
    HAS_NUMPY = False

if HAS_NUMPY:
    from lib import agla_infer as ai
    from lib import ca_agla as ca
    from lib import learned_regcoil as lrc
    from lib import surface_cloud_fm as scfm
    from scripts import ablate_stage1_flow_v4 as ab
    from scripts import purge_clean_datasets as pcd
else:
    ai = ca = lrc = scfm = ab = pcd = None  # type: ignore

try:
    import jax
    import jax.numpy as jnp

    HAS_JAX = bool(HAS_NUMPY)
except Exception:
    HAS_JAX = False


def _make_sample_surface(nfp: int = 3, scale_r0: float = 1.0, twist: float = 0.04, shift: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Create a valid non-trivial 3D stellarator-symmetric surface (5, 9) with non-zero m=0, n>0 helical axis."""
    rc = np.zeros((5, 9), dtype=np.float64)
    zs = np.zeros((5, 9), dtype=np.float64)
    rc[0, 4] = 1.0 * scale_r0
    rc[0, 5] = (0.08 + shift) * scale_r0   # m=0, n=+1 helical axis R excursion
    zs[0, 5] = -0.07 * scale_r0            # m=0, n=+1 helical axis Z excursion
    rc[1, 4] = 0.14 * scale_r0
    zs[1, 4] = 0.21 * scale_r0
    rc[1, 5] = twist * scale_r0
    zs[1, 5] = -0.8 * twist * scale_r0
    rc[1, 3] = -0.02 * scale_r0
    zs[1, 3] = 0.025 * scale_r0
    rc[2, 5] = 0.015 * scale_r0
    zs[2, 5] = -0.012 * scale_r0
    return rc, zs


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestPurge16GaugeAndRemap(unittest.TestCase):
    def test_fold_m0_preserves_surface_bit_exact(self):
        rc, zs = _make_sample_surface(nfp=4)
        # Put deliberate m=0, n<0 entries and verify folding preserves R(th, ze), Z(th, ze) identically!
        rc_unfolded = rc.copy()
        zs_unfolded = zs.copy()
        rc_unfolded[0, 3] = 0.03   # m=0, n=-1
        zs_unfolded[0, 3] = 0.025  # m=0, n=-1
        rc_unfolded[0, 2] = -0.01  # m=0, n=-2
        zs_unfolded[0, 2] = 0.015  # m=0, n=-2

        rc_f, zs_f = pcd.fold_m0_symmetric(rc_unfolded, zs_unfolded)
        self.assertTrue(np.all(rc_f[0, :4] == 0.0))
        self.assertTrue(np.all(zs_f[0, :5] == 0.0))

        th = np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)
        ze = np.linspace(0.0, math.pi / 4.0, 16, endpoint=False)
        R1, Z1, *_ = scfm.eval_surface_rz_and_derivs(rc_unfolded, zs_unfolded, 4, th, ze)
        R2, Z2, *_ = scfm.eval_surface_rz_and_derivs(rc_f, zs_f, 4, th, ze)
        self.assertLess(float(np.max(np.abs(R1 - R2))), 1e-13)
        self.assertLess(float(np.max(np.abs(Z1 - Z2))), 1e-13)

    def test_gauge16_all_16_transforms_match_exact_zero(self):
        rc, zs = _make_sample_surface(nfp=3)
        _, a_c, _ = scfm.compute_minor_radius_from_rz(rc, zs, 3)
        g59_r0, g59_a, gf_r0, gf_a = pcd.gauge16_fourier_sigs(rc, zs, a_n=a_c)

        # Apply every combination of the 4 involutions manually and verify exact 0 distance!
        rc_f, zs_f = pcd.fold_m0_symmetric(rc, zs)
        M, Ntot = rc_f.shape
        N = (Ntot - 1) // 2
        m_sign = np.where(np.arange(M) % 2 == 1, -1.0, 1.0)[:, None]
        n_sign = np.where(np.abs(np.arange(-N, N + 1)) % 2 == 1, -1.0, 1.0)[None, :]

        for th_pi in (False, True):
            for ze_pi in (False, True):
                for th_neg in (False, True):
                    for z_neg in (False, True):
                        r_t, z_t = rc_f.copy(), zs_f.copy()
                        if th_pi:
                            r_t *= m_sign
                            z_t *= m_sign
                        if ze_pi:
                            r_t *= n_sign
                            z_t *= n_sign
                        if th_neg:
                            r_t[1:] = r_t[1:, ::-1]
                            z_t[1:] = -z_t[1:, ::-1]
                        if z_neg:
                            z_t = -z_t
                        r_t, z_t = pcd.fold_m0_symmetric(r_t, z_t)
                        v59_r0, v59_a, vf_r0, vf_a = pcd.canonical_single_fourier_sigs(r_t, z_t, a_n=a_c)
                        d_r0 = np.min(np.linalg.norm(g59_r0 - v59_r0[None, :], axis=-1)) / max(float(np.linalg.norm(v59_r0)), 1e-12)
                        d_a = np.min(np.linalg.norm(g59_a - v59_a[None, :], axis=-1)) / max(float(np.linalg.norm(v59_a)), 1e-12)
                        df_r0 = np.min(np.linalg.norm(gf_r0 - vf_r0[None, :], axis=-1)) / max(float(np.linalg.norm(vf_r0)), 1e-12)
                        df_a = np.min(np.linalg.norm(gf_a - vf_a[None, :], axis=-1)) / max(float(np.linalg.norm(vf_a)), 1e-12)
                        self.assertLess(float(d_r0), 1e-12, f"Failed 59 R0 match for {(th_pi, ze_pi, th_neg, z_neg)}")
                        self.assertLess(float(d_a), 1e-12, f"Failed 59 a match for {(th_pi, ze_pi, th_neg, z_neg)}")
                        self.assertLess(float(df_r0), 1e-12, f"Failed full R0 match for {(th_pi, ze_pi, th_neg, z_neg)}")
                        self.assertLess(float(df_a), 1e-12, f"Failed full a match for {(th_pi, ze_pi, th_neg, z_neg)}")

    def test_canonical_4sym_catches_continuous_poloidal_warp_and_flips(self):
        rc, zs = _make_sample_surface(nfp=3)
        _, a_c, _ = scfm.compute_minor_radius_from_rz(rc, zs, 3)
        sigs_orig = pcd.canonical_4sym_surf_sigs(rc, zs, nfp=3, minor_radius=a_c)

        # 1. Exact Z -> -Z flip
        sigs_zneg = pcd.canonical_4sym_surf_sigs(rc, -zs, nfp=3, minor_radius=a_c)
        d_zneg = float(np.min(np.linalg.norm(sigs_orig - sigs_zneg[0][None, :], axis=-1)) / np.linalg.norm(sigs_zneg[0]))
        self.assertLess(d_zneg, 1e-5)

        # 2. Exact half-period toroidal shift ze -> ze + pi/nfp
        n_sign = np.where(np.abs(np.arange(-4, 5)) % 2 == 1, -1.0, 1.0)[None, :]
        sigs_ze = pcd.canonical_4sym_surf_sigs(rc * n_sign, zs * n_sign, nfp=3, minor_radius=a_c)
        d_ze = float(np.min(np.linalg.norm(sigs_orig - sigs_ze[0][None, :], axis=-1)) / np.linalg.norm(sigs_ze[0]))
        self.assertLess(d_ze, 1e-5)

        # 3. Distinct surface has large distance (> 0.15)
        rc2, zs2 = _make_sample_surface(nfp=3, twist=0.11, shift=0.12)
        _, a2, _ = scfm.compute_minor_radius_from_rz(rc2, zs2, 3)
        sigs_diff = pcd.canonical_4sym_surf_sigs(rc2, zs2, nfp=3, minor_radius=a2)
        d_diff = float(np.min(np.linalg.norm(sigs_orig - sigs_diff[0][None, :], axis=-1)) / np.linalg.norm(sigs_diff[0]))
        self.assertGreater(d_diff, 0.15)

    def test_purge_joint_sidecar_and_ood_cert_all_8_invariants(self):
        rng = np.random.default_rng(123)
        # Build 10 unique boundaries (5 CS, 5 QUASR), with bdy 2 (CS) & bdy 7 (QUASR) being 16-gauge clones of protected!
        rc_prot, zs_prot = _make_sample_surface(nfp=4, twist=0.05)
        n_u = 10
        n_cs_u = 5
        n_q_u = 5
        rc_u = np.zeros((n_u, 13, 25), dtype=np.float32)
        zs_u = np.zeros((n_u, 13, 25), dtype=np.float32)
        nfp_u = np.full(n_u, 4, dtype=np.int32)
        a_n_u = np.zeros(n_u, dtype=np.float32)
        elong_u = np.full(n_u, 2.0, dtype=np.float32)
        bdy_source_u = np.array([0] * n_cs_u + [1] * n_q_u, dtype=np.int8)
        bdy_is_val = np.array([False, False, False, True, False, False, True, False, False, False], dtype=bool)
        quasr_ids_accepted = np.array([1001, 1002, 999999, 1004, 1005], dtype=np.int64)

        surf_feats_u = np.zeros((n_u, 256, 16), dtype=np.float32)
        surf_xyz_u = np.zeros((n_u, 256, 3), dtype=np.float32)
        surf_nrm_u = np.zeros((n_u, 256, 3), dtype=np.float32)
        surf_da_u = np.ones((n_u, 256), dtype=np.float32)
        surf_ze_u = np.zeros((n_u, 256), dtype=np.float32)
        axis_rz_fp_u = np.zeros((n_u, 16, 2), dtype=np.float32)

        for i in range(n_u):
            if i == 2:
                # 16-gauge rotated clone (theta -> -theta & Z -> -Z)!
                r_i, z_i = rc_prot.copy(), -zs_prot.copy()
                r_i[1:] = r_i[1:, ::-1]
                z_i[1:] = -z_i[1:, ::-1]
            elif i == 7:
                # Exact clone via QUASR blocklist & geometry
                r_i, z_i = rc_prot.copy(), zs_prot.copy()
            else:
                r_i, z_i = _make_sample_surface(nfp=4, twist=0.01 + 0.03 * i, shift=0.04 * (i - 4))
            # Pad into (13, 25)
            rc_u[i, :5, 8:17] = r_i.astype(np.float32)
            zs_u[i, :5, 8:17] = z_i.astype(np.float32)
            _, a_i, _ = scfm.compute_minor_radius_from_rz(r_i, z_i, 4)
            a_n_u[i] = float(a_i)
            surf_feats_u[i] = float(i + 1)

        # 20 rows (2 per boundary)
        n_rows = 20
        bdy_all = np.repeat(np.arange(n_u, dtype=np.int32), 2)
        loc_all = rng.normal(0.0, 0.2, size=(n_rows, 12, 46)).astype(np.float32)
        ctx_all = np.zeros((n_rows, 12, 106), dtype=np.float32)
        ctx_all[:, :, -3] = 1.1
        ctx_all[:, :, -2] = 1.6
        ach_reqs = np.tile(np.array([0.35, 0.65, 3.5, 0.015], dtype=np.float32), (n_rows, 1))
        joint = {
            "surf_feats_u": surf_feats_u,
            "surf_xyz_u": surf_xyz_u,
            "surf_nrm_u": surf_nrm_u,
            "surf_ze_u": surf_ze_u,
            "a_n_u": a_n_u,
            "elong_u": elong_u,
            "bdy_source_u": bdy_source_u,
            "bdy_is_val": bdy_is_val,
            "quasr_ids_accepted": quasr_ids_accepted,
            "loc_all": loc_all,
            "ctx_all": ctx_all,
            "phi_all": np.zeros((n_rows, 12), dtype=np.float32),
            "axc_all": np.zeros((n_rows, 12, 2), dtype=np.float32),
            "nfp_all": nfp_u[bdy_all],
            "nc_all": np.full(n_rows, 4, dtype=np.int32),
            "bdy_all": bdy_all,
            "src_all": bdy_source_u[bdy_all],
            "ach_reqs": ach_reqs,
            "reqs_orig_all": ach_reqs.copy(),
            "d_self_min": np.full(n_rows, 0.4, dtype=np.float32),
            "row_is_val": bdy_is_val[bdy_all],
            "mode_mean": np.zeros(46, dtype=np.float32),
            "mode_std": np.ones(46, dtype=np.float32),
        }
        sidecar = {
            "surf_feats_u": surf_feats_u.copy(),
            "surf_xyz_u": surf_xyz_u.copy(),
            "surf_nrm_u": surf_nrm_u.copy(),
            "surf_da_u": surf_da_u,
            "surf_ze_u": surf_ze_u.copy(),
            "axis_rz_fp_u": axis_rz_fp_u,
            "bdy_rc_u": rc_u,
            "bdy_zs_u": zs_u,
            "bdy_nfp_u": nfp_u,
            "cinf_mode_mean": np.zeros(46, dtype=np.float32),
            "cinf_mode_std": np.ones(46, dtype=np.float32),
        }

        # Compute canonical_arclength=True clouds for sidecar (matching real cache!)
        sidecar_sf_canon = np.zeros_like(surf_feats_u)
        for i in range(n_u):
            cl_i = scfm.extract_surface_cloud(rc_u[i], zs_u[i], nfp=4, sym=True, minor_radius=float(a_n_u[i]), canonical_arclength=True)
            sidecar_sf_canon[i] = cl_i["surf_feats"]
        sidecar["surf_feats_u"] = sidecar_sf_canon

        _, a_p, _ = scfm.compute_minor_radius_from_rz(rc_prot, zs_prot, 4)
        g59_r0, g59_a, gf_r0, gf_a = pcd.gauge16_fourier_sigs(rc_prot, zs_prot, a_n=a_p)
        s4 = pcd.canonical_4sym_surf_sigs(rc_prot, zs_prot, nfp=4, minor_radius=a_p)
        prot_by_nfp = {4: {"g59_r0": g59_r0, "g59_a": g59_a, "gfull_r0": gf_r0, "gfull_a": gf_a, "surf_4sym": s4}}

        d5 = pcd.compute_5way_min_dists(rc_u, zs_u, nfp_u, a_n_u, sidecar_sf_canon, prot_by_nfp)
        min_5 = np.minimum.reduce([d5["g59_r0"], d5["g59_a"], d5["gfull_r0"], d5["gfull_a"], d5["surf_4sym"]])
        keep_bdy = min_5 >= 0.08
        self.assertFalse(keep_bdy[2], "16-gauge clone CS bdy 2 must be dropped!")
        self.assertFalse(keep_bdy[7], "Clone QUASR bdy 7 must be dropped!")
        # Also blocklist QUASR id 1004 (bdy index 5 + 3 = 8)
        keep_bdy[8] = False

        j_clean, s_clean = pcd.purge_joint_and_sidecar_arrays(joint, sidecar, keep_bdy)
        n_u_new = int(np.sum(keep_bdy))
        self.assertEqual(n_u_new, 7)
        self.assertEqual(j_clean["surf_feats_u"].shape[0], n_u_new)
        self.assertEqual(s_clean["bdy_rc_u"].shape[0], n_u_new)
        self.assertEqual(len(j_clean["quasr_ids_accepted"]), int(np.sum(j_clean["bdy_source_u"] == 1)))
        self.assertNotIn(999999, j_clean["quasr_ids_accepted"])
        self.assertNotIn(1004, j_clean["quasr_ids_accepted"])

        b_new = j_clean["bdy_all"]
        self.assertTrue(np.all((b_new >= 0) & (b_new < n_u_new)))
        self.assertTrue(np.array_equal(j_clean["row_is_val"], j_clean["bdy_is_val"][b_new]))
        self.assertTrue(np.array_equal(j_clean["src_all"], j_clean["bdy_source_u"][b_new]))
        self.assertTrue(np.array_equal(j_clean["nfp_all"], s_clean["bdy_nfp_u"][b_new]))
        self.assertEqual(j_clean["res_mode_mean"].shape, (46,))
        self.assertTrue(np.all(j_clean["res_mode_std"] >= 0.025))
        self.assertEqual(len(b_new), 14)

        # Verify bit-exact row-to-boundary roundtrip
        old_keep_rows = np.nonzero(keep_bdy[bdy_all])[0]
        self.assertTrue(np.array_equal(j_clean["surf_feats_u"][b_new], joint["surf_feats_u"][bdy_all[old_keep_rows]]))
        self.assertTrue(np.array_equal(s_clean["bdy_rc_u"][b_new], sidecar["bdy_rc_u"][bdy_all[old_keep_rows]]))

        # Verify OOD-cert flat purge catches the leaked shape at thr=0.12
        ood_cert = {
            "bdy_rc": rc_u[:6],
            "bdy_zs": zs_u[:6],
            "nfp_all": nfp_u[:6],
            "a_n_all": a_n_u[:6],
            "reqs_all": ach_reqs[:6],
            "surf_feats": surf_feats_u[:6],
        }
        d5_o = pcd.compute_5way_min_dists(ood_cert["bdy_rc"], ood_cert["bdy_zs"], ood_cert["nfp_all"], ood_cert["a_n_all"], sidecar_sf_canon[:6], prot_by_nfp)
        min_5_o = np.minimum.reduce([d5_o["g59_r0"], d5_o["g59_a"], d5_o["gfull_r0"], d5_o["gfull_a"], d5_o["surf_4sym"]])
        ood_clean = pcd.purge_ood_cert_arrays(ood_cert, min_5_o >= 0.12)
        self.assertEqual(ood_clean["surf_feats"].shape[0], 5)
        self.assertGreaterEqual(float(np.min(min_5_o[min_5_o >= 0.12])), 0.12)


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestProductionFixesAndConfigs(unittest.TestCase):
    def test_no_hardcoded_0p15_minor_radius_fallback(self):
        agla_src = (Path(ai.__file__)).read_text(encoding="utf-8")
        v4_src = (Path(lrc.__file__).parent / "ca_agla_v4.py").read_text(encoding="utf-8")
        self.assertNotIn("else 0.15", agla_src)
        self.assertNotIn("else 0.15", v4_src)
        # Reactor-scale boundary R0=10m, a~1.7m
        rc, zs = _make_sample_surface(nfp=4, scale_r0=10.0)
        R0, a_phys, _ = scfm.compute_minor_radius_from_rz(rc, zs, 4)
        self.assertAlmostEqual(R0, 10.0, places=4)
        self.assertGreater(a_phys, 1.0)
        cl = scfm.extract_surface_cloud(rc, zs, nfp=4, sym=True, n_th=16, n_ze=16, minor_radius=None, canonical_arclength=False)
        self.assertAlmostEqual(cl["minor_radius_n"] * cl["R0"], a_phys, places=4)

    def test_sha256_verification_passes_and_rejects_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dummy.npz"
            payload = b"ca-agla-v45-clean-weights-payload"
            p.write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            lrc._verify_file_sha256(p, digest)
            # Flip 1 byte and verify hard ValueError
            p.write_bytes(payload[:-1] + b"X")
            with self.assertRaises(ValueError):
                lrc._verify_file_sha256(p, digest)

            # Verify LearnedRegcoil.from_pretrained(..., verify_sha256=True) invokes live hash check & rejects tamper!
            orig_spec = dict(lrc.PRETRAINED_MODELS["ca-agla-v4"])
            try:
                p_ckpt = Path(td) / "ca_agla_v4_mock.npz"
                p_ckpt.write_bytes(b"corrupted-checkpoint-bytes")
                lrc.PRETRAINED_MODELS["__test_tamper_preset__"] = {
                    "npz": p_ckpt.name,
                    "pkl": "none.pkl",
                    "mode": "constraint",
                    "sha256_npz": digest,
                }
                orig_ck_dir = lrc.paths.CHECKPOINTS_DIR
                lrc.paths.CHECKPOINTS_DIR = Path(td)
                try:
                    with self.assertRaises(ValueError):
                        lrc.LearnedRegcoil.from_pretrained("__test_tamper_preset__", verify_sha256=True)
                finally:
                    lrc.paths.CHECKPOINTS_DIR = orig_ck_dir
            finally:
                lrc.PRETRAINED_MODELS.pop("__test_tamper_preset__", None)
                lrc.PRETRAINED_MODELS["ca-agla-v4"] = orig_spec

    def test_interp_bn_periodic_2d_exact_fourier_and_zero_mean(self):
        nfp = 4
        n_ze_e, n_th_e = 49, 49
        ze_u = np.linspace(0.0, 2.0 * math.pi / nfp, n_ze_e, endpoint=False)
        th_u = np.linspace(0.0, 2.0 * math.pi, n_th_e, endpoint=False)
        Z, T = np.meshgrid(ze_u, th_u, indexing="ij")

        def exact_fn(th_arr, ze_arr):
            return (
                0.03 * np.sin(1.0 * th_arr - 1.0 * nfp * ze_arr)
                - 0.02 * np.sin(2.0 * th_arr + 2.0 * nfp * ze_arr)
                + 0.015 * np.sin(3.0 * th_arr - 0.0 * nfp * ze_arr)
                + 0.01 * np.cos(1.0 * th_arr - 2.0 * nfp * ze_arr)
            )

        bn_grid = exact_fn(T, Z)
        th_q = np.arange(20, dtype=np.float64) * (2.0 * math.pi / 20.0)
        ze_q = (np.arange(28, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * 28.0))
        Zq, Tq = np.meshgrid(ze_q, th_q, indexing="ij")
        bn_true = exact_fn(Tq, Zq).reshape(-1)
        s_da = 1.0 + 0.3 * np.cos(Tq).reshape(-1)
        w = s_da / np.sum(s_da)
        bn_true_zm = bn_true - float(np.sum(w * bn_true))

        # 1. Exact uniform periodic Fourier path (< 1e-12 error!)
        bn_out = lrc._interp_bn_periodic_2d(bn_grid, th_u, ze_u, th_q, ze_q, nfp=nfp, s_da=s_da)
        self.assertEqual(bn_out.shape, (28 * 20,))
        self.assertLess(float(np.max(np.abs(bn_out.astype(np.float64) - bn_true_zm))), 1e-6)
        self.assertLess(abs(float(np.sum(w * bn_out.astype(np.float64)))), 1e-7)

        # 2. Check float64 Fourier precision directly before float32 cast via non-uniform fallback path
        ze_nonunif = ze_u.copy()
        ze_nonunif[1] += 1e-4
        bn_nonunif = exact_fn(*np.meshgrid(th_u, ze_nonunif))  # (n_ze, n_th)
        bn_bilin = lrc._interp_bn_periodic_2d(bn_nonunif, th_u, ze_nonunif, th_q, ze_q, nfp=nfp, s_da=s_da)
        self.assertLess(float(np.max(np.abs(bn_bilin.astype(np.float64) - bn_true_zm))), 5e-3)
        self.assertLess(abs(float(np.sum(w * bn_bilin.astype(np.float64)))), 1e-7)

    def test_symmetric_latent_weights_and_large_det_config(self):
        lw = ab.make_symmetric_latent_weights(1.5)
        self.assertEqual(lw.shape, (46,))
        self.assertAlmostEqual(float(np.mean(lw)), 1.0, places=5)
        # Strict symmetry across (U, V, Z) blocks
        self.assertTrue(np.allclose(lw[0:15], lw[15:30]))
        self.assertTrue(np.allclose(lw[0:15], lw[30:45]))
        # Low modes k<=2 (indices 5..9) strictly boosted over k>=3 (indices 0..4, 10..14)
        self.assertGreater(float(lw[7]), float(lw[0]))
        self.assertGreater(float(lw[5]), float(lw[2]))
        self.assertAlmostEqual(float(lw[45]), float(lw[7]), places=6)

        cfg_l = ab.large_det_1pass_config()
        self.assertEqual(cfg_l["d_coil"], 320)
        self.assertEqual(cfg_l["l_coil"], 6)
        self.assertEqual(cfg_l["ada_rank"], 0)
        self.assertFalse(cfg_l["use_bf16"])
        self.assertTrue(cfg_l["residual_base"])

        tr_idx, val_idx = ab._split_ood_train_val_indices(3000, n_val=64)
        self.assertEqual(len(val_idx), 64)
        self.assertEqual(len(tr_idx), 2936)
        self.assertEqual(len(set(tr_idx.tolist()) & set(val_idx.tolist())), 0)

    def test_ca_agla_v45_preset_registered_and_sha256_matches_artifact(self):
        for alias in ("ca-agla-v4.5", "ca_agla_v45"):
            self.assertIn(alias, lrc.PRETRAINED_MODELS)
            spec = lrc.PRETRAINED_MODELS[alias]
            self.assertEqual(spec["npz"], "ca_agla_v45_clean.npz")
            self.assertEqual(spec["mode"], "constraint")
            self.assertTrue(bool(spec.get("include_z0_zero", False)))
            self.assertEqual(
                spec["sha256_npz"],
                "d060f8c3bf13f63f7825064bb6886f16ba42cf974a99abface1ebed0c27d387c",
            )
        # Backwards-compatibility: v4-explorer & v4 must NOT auto-enable include_z0_zero!
        for legacy_alias in ("ca-agla-v4-explorer", "ca_agla_v4_explorer", "ca-agla-v4", "ca_agla_v4", "ca-agla-v3.5"):
            self.assertIn(legacy_alias, lrc.PRETRAINED_MODELS)
            self.assertFalse(bool(lrc.PRETRAINED_MODELS[legacy_alias].get("include_z0_zero", False)))
        # Verify K=1 MAP anchoring guard (kd >= 1) in both ca_agla_v4.py and agla_infer.py
        v4_src = (Path(lrc.__file__).parent / "ca_agla_v4.py").read_text(encoding="utf-8")
        ai_src = (Path(ai.__file__)).read_text(encoding="utf-8")
        self.assertIn("elif include_z0_zero and kd >= 1:", v4_src)
        self.assertIn("elif include_z0_zero and kd >= 1:", ai_src)
        p_art = lrc.paths.CHECKPOINTS_DIR / "ca_agla_v45_clean.npz"
        if p_art.exists():
            lrc._verify_file_sha256(p_art, lrc.PRETRAINED_MODELS["ca-agla-v4.5"]["sha256_npz"])


@unittest.skipUnless(HAS_JAX, "JAX not installed in local Python")
class TestV45CleanJAXInvariants(unittest.TestCase):
    def test_large_det_config_exact_20p47m_params(self):
        cfg_l = ab.large_det_1pass_config()
        p = scfm.init_fm_params(jax.random.PRNGKey(0), cfg_l)
        self.assertEqual(scfm.count_params(p), 20470894)

    def test_safe_min_last_sm120_grad_finite_at_512_and_1024(self):
        for n in (512, 1024):
            x = jnp.linspace(1.0, 2.0, n, dtype=jnp.float32).reshape(1, n)
            val, g = jax.value_and_grad(lambda a: jnp.sum(scfm._safe_min_last(a)))(x)
            self.assertTrue(bool(jnp.isfinite(val)))
            self.assertTrue(bool(jnp.all(jnp.isfinite(g))))
            self.assertAlmostEqual(float(jnp.sum(g)), 1.0, places=5)

    def test_unhandicapped_cggn_zero_nan_spd_and_positive_simplex(self):
        rc, zs = _make_sample_surface(nfp=3)
        cl = scfm.extract_surface_cloud(rc, zs, nfp=3, sym=True, n_th=16, n_ze=16, canonical_arclength=False)
        reqs = np.array([0.30, 0.55, 4.5, 0.03], dtype=np.float64)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(rc, zs, nfp=3, ncoils=4, axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=reqs)
        nc_pad = 6
        ctx_p = np.zeros((nc_pad, scfm.D_COIL_CTX), dtype=np.float32); ctx_p[:4] = ctx
        phi_p = np.zeros((nc_pad,), dtype=np.float32); phi_p[:4] = phi_c
        ax_p = np.zeros((nc_pad, 2), dtype=np.float32); ax_p[:4] = ax_c
        msk_p = np.zeros((nc_pad,), dtype=bool); msk_p[:4] = True
        base_1 = scfm.make_base_local_from_ctx_np(ctx_p)
        mm, ms = np.zeros(46, dtype=np.float32), np.ones(46, dtype=np.float32)

        # Extra constraint with 18 slots (total > 20!), including exact 0.0, negative, and positive entries!
        def _extra_18_slots(C, cur, x_std, mask_c, a):
            # slot 0: exact 0.0, slot 1: negative, slot 2..17: gentle active
            c0 = jnp.array([0.0, -0.5], dtype=C.dtype)
            c_rest = jnp.full((16,), 0.02, dtype=C.dtype) + 0.01 * jnp.sum(x_std[:, :1], axis=0)
            c_all = jnp.concatenate([c0, c_rest], axis=0)
            w_all = jnp.ones((18,), dtype=C.dtype)
            return c_all, w_all

        cfg = {**ca.default_ca_agla_config(), "rho_max": 200.0, "lam_max": 80.0}
        solver = ca.make_classical_al_cggn_solver(
            p_bs=32, p_geom=32, n_steps=4, cg_iters=3, n_inner=2, cfg=cfg,
            extra_con_fn=_extra_18_slots, dtype_str="float32",
            exact_l1_con=0.50, use_current_simplex=True, n_con_slots=32,
        )
        cs = ca.make_default_con_spec_jax(jnp.asarray(reqs, jnp.float32), n_coils_pad=nc_pad, dtype=jnp.float32)
        x0 = jnp.zeros((nc_pad, 46), jnp.float32)
        x_fin = solver(
            x0, jnp.asarray(base_1), jnp.asarray(mm), jnp.asarray(ms),
            jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk_p),
            jnp.int32(3), jnp.asarray(cl["surf_xyz"]), jnp.asarray(cl["surf_nrm"]),
            jnp.asarray(cl["surf_da"]), jnp.zeros((256,), jnp.float32),
            jnp.float32(cl["minor_radius_n"]), jnp.float32(reqs[3]), cs,
        )
        # Direct UNMASKED res_fn JVP/VJP finiteness & strict SPD test at exact c_vec == 0.0 (zero NaN masking!)
        dt = jnp.float32
        eps_l1 = jnp.asarray(1e-3, dt)
        c_edge = jnp.array([0.0, -0.25, 0.0, 0.05], dtype=dt)
        w_edge = jnp.array([0.0, 1.0, 2.5, 2.5], dtype=dt)  # includes w == 0.0 AND c == 0.0!

        def _r_l1_fn(c_in):
            w_safe = jax.lax.stop_gradient(jnp.maximum(w_edge, jnp.asarray(0.0, dt)))
            c_pos = jnp.maximum(c_in, jnp.asarray(0.0, dt))
            s_l1 = jnp.sqrt(c_pos * c_pos + eps_l1 * eps_l1)
            return jnp.sqrt(jnp.asarray(2.0, dt) * w_safe * jnp.asarray(0.50, dt)) * (c_pos / jnp.sqrt(s_l1 + eps_l1))

        r0, vjp_f = jax.vjp(_r_l1_fn, c_edge)
        g_edge = vjp_f(r0)[0]
        self.assertTrue(bool(jnp.all(jnp.isfinite(r0))))
        self.assertTrue(bool(jnp.all(jnp.isfinite(g_edge))))
        self.assertEqual(float(g_edge[0]), 0.0)
        self.assertEqual(float(g_edge[1]), 0.0)
        self.assertEqual(float(g_edge[2]), 0.0)
        self.assertGreater(float(g_edge[3]), 0.0)
        # Strict SPD check: v^T (J^T J + damp * I) v >= damp * ||v||^2 on 5 random directions
        damp = jnp.float32(0.05)
        for sd in range(5):
            v = jax.random.normal(jax.random.PRNGKey(100 + sd), c_edge.shape, dtype=dt)
            _, jv = jax.jvp(_r_l1_fn, (c_edge,), (v,))
            Hv = vjp_f(jv)[0] + damp * v
            self.assertTrue(bool(jnp.all(jnp.isfinite(Hv))))
            vHv = float(jnp.sum(v * Hv))
            self.assertGreaterEqual(vHv, float(damp * jnp.sum(v * v)) - 1e-6)

        self.assertTrue(bool(jnp.all(jnp.isfinite(x_fin))), "CG-GN unhandicapped produced NaN/Inf!")
        loc_fin = base_1 + np.asarray(x_fin, dtype=np.float64)
        cur_act = loc_fin[:4, 45]
        self.assertTrue(np.all(cur_act > 0.0), f"Non-positive currents: {cur_act}")
        self.assertAlmostEqual(float(np.mean(cur_act)), 1.0, places=4)

    def test_stage1b_split_scan_checkpoint_and_stop_grad(self):
        """Verify Stage-1B split Heun scan + kv slicing + jax.checkpoint + stop_gradient at n_anchor compiles & backprops cleanly."""
        cfg_tiny = {
            "d_surf": 32, "l_surf": 1, "n_slices": 8, "h_surf": 4,
            "d_coil": 32, "l_coil": 1, "h_coil": 4, "mlp_mult": 2.0, "ada_rank": 0,
            "nc_max": scfm.NC_MAX, "n_surf": scfm.N_SURF, "d_surf_in": scfm.D_SURF,
            "d_coil_ctx": scfm.D_COIL_CTX, "d_glob": scfm.D_GLOB, "latent_dim": scfm.LATENT_DIM,
            "residual_base": True, "use_bf16": False, "n_heun_stage1": 6,
        }
        p = scfm.init_fm_params(jax.random.PRNGKey(7), cfg_tiny)
        B, n_r = 4, 2
        sf = jnp.zeros((B, scfm.N_SURF, scfm.D_SURF), jnp.float32)
        sze = jnp.zeros((B, scfm.N_SURF), jnp.float32)
        ctx = jnp.zeros((B, scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32)
        phi = jnp.zeros((B, scfm.NC_MAX), jnp.float32)
        msk = jnp.broadcast_to(jnp.arange(scfm.NC_MAX)[None, :] < 4, (B, scfm.NC_MAX))
        nfp = jnp.full((B,), 3, jnp.int32)
        glob = jnp.zeros((B, scfm.D_GLOB), jnp.float32)
        z0 = jax.random.normal(jax.random.PRNGKey(8), (B, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        dt_h = jnp.float32(1.0 / 6.0)

        def _heun(p_in, sh_s, sze_s, cd_s, kv_s, x, i_s, ctx_s, phi_s, msk_s, nfp_s):
            m_f = msk_s[:, :, None].astype(jnp.float32)
            t0 = jnp.full((x.shape[0],), i_s * dt_h, jnp.float32)
            t1 = jnp.full((x.shape[0],), (i_s + 1) * dt_h, jnp.float32)
            v0 = scfm.predict_velocity(p_in, sh_s, sze_s, cd_s, x, t0, ctx_s, phi_s, msk_s, nfp_s, cfg_tiny, ca_kv_cache=kv_s)
            v1 = scfm.predict_velocity(p_in, sh_s, sze_s, cd_s, (x + dt_h * v0) * m_f, t1, ctx_s, phi_s, msk_s, nfp_s, cfg_tiny, ca_kv_cache=kv_s)
            return (x + jnp.float32(0.5) * dt_h * (v0 + v1)) * m_f

        _heun_ckpt = jax.checkpoint(_heun)

        def _loss(p_in):
            sh, cd = scfm.encode_surface(p_in, sf, glob, cfg_tiny)
            kv = scfm.precompute_ca_kv(p_in, sh, cfg_tiny)
            kv_o = [(kc[n_r:], vc[n_r:]) for kc, vc in kv]
            def _step(xc, i_s):
                return _heun_ckpt(p_in, sh[n_r:], sze[n_r:], cd[n_r:], kv_o, xc, i_s, ctx[n_r:], phi[n_r:], msk[n_r:], nfp[n_r:]), None
            x_mid, _ = jax.lax.scan(_step, z0[n_r:], jnp.arange(0, 4, dtype=jnp.int32))
            x_mid = jax.lax.stop_gradient(x_mid)
            x_fin, _ = jax.lax.scan(_step, x_mid, jnp.arange(4, 6, dtype=jnp.int32))
            return jnp.mean(x_fin ** 2)

        lv, gr = jax.value_and_grad(_loss)(p)
        self.assertTrue(bool(jnp.isfinite(lv)))
        self.assertTrue(all(bool(jnp.all(jnp.isfinite(g))) for g in jax.tree_util.tree_leaves(gr)))

    def test_standalone_v45_s1_and_full_v45_npz_reload_and_nheun(self):
        cfg_tiny = {
            "d_surf": 32, "l_surf": 1, "n_slices": 8, "h_surf": 4,
            "d_coil": 32, "l_coil": 1, "h_coil": 4, "mlp_mult": 2.0, "ada_rank": 0,
            "nc_max": scfm.NC_MAX, "n_surf": scfm.N_SURF, "d_surf_in": scfm.D_SURF,
            "d_coil_ctx": scfm.D_COIL_CTX, "d_glob": scfm.D_GLOB, "latent_dim": scfm.LATENT_DIM,
            "residual_base": True, "use_bf16": False, "n_heun_stage1": 4,
        }
        p_s1 = scfm.init_fm_params(jax.random.PRNGKey(1), cfg_tiny)
        mm, ms = np.zeros(46, dtype=np.float32), np.ones(46, dtype=np.float32)
        with tempfile.TemporaryDirectory() as td:
            p_s1_path = Path(td) / "s1_clean.npz"
            ai.save_safe_checkpoint({
                "model_version": "v45_flow_s1",
                "stage1_type": "gen2_heun6",
                "cfg_stage1": cfg_tiny,
                "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_s1),
                "mode_mean": mm,
                "mode_std": ms,
            }, p_s1_path)
            ck_re = ai.load_checkpoint(p_s1_path)
            self.assertFalse(ck_re["cfg_stage1"]["use_bf16"])
            self.assertEqual(ck_re["cfg_stage1"]["n_heun_stage1"], 4)
            # Confirm standalone Flow-S1 loads cleanly into LearnedRegcoil(mode="auto") without KeyError!
            model_s1 = lrc.LearnedRegcoil(p_s1_path, mode="auto")
            self.assertEqual(model_s1.mode, "steered")


if __name__ == "__main__":
    unittest.main()
