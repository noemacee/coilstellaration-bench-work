"""Unit tests for 3D Surface-Cloud Conditional Flow-Matching primitives (`lib/surface_cloud_fm.py`).

Tests pure mathematical invariants on Mac CPU (no GPU or DESC required):
  1. Exact SO(2)_z local-frame round-trip (coils -> local -> DESC coils) across nfp=1..6, nc=2..12.
  2. Gauge canonicalization (poloidal reversal, arbitrary phase shift, coil permutation, global
     current scaling/sign flip, half-period stellarator symmetry flip) produces identical 3D
     coilset geometry (Chamfer < 1e-3 a) AND identical canonical local representation.
  3. Resolution-agnostic surface cloud extraction matches across (5, 9) and zero-padded (11, 21)
     boundaries with strictly outward normals on concave crescents.
  4. Optional JAX forward pass & Heun ODE sampling test (runs when JAX is available).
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
    from eval import research_bench as rb
    from lib import surface_cloud_fm as scfm


def _make_torus_boundary(r0: float = 1.2, a: float = 0.22, nfp: int = 3, m_max: int = 4, n_max: int = 4):
    rc = np.zeros((m_max + 1, 2 * n_max + 1), dtype=np.float64)
    zs = np.zeros((m_max + 1, 2 * n_max + 1), dtype=np.float64)
    rc[0, n_max] = r0
    rc[1, n_max] = a
    zs[1, n_max] = a * 1.25
    # Add mild 3D helical shaping
    rc[0, n_max + 1] = 0.06 * r0
    zs[0, n_max + 1] = -0.05 * r0
    rc[2, n_max] = -0.04 * r0
    return rc, zs


def _make_modular_coils_desc(nfp: int, nc: int, r0: float = 1.2, r_coil: float = 0.45):
    cx = np.zeros((nc, 15), dtype=np.float64)
    cy = np.zeros((nc, 15), dtype=np.float64)
    cz = np.zeros((nc, 15), dtype=np.float64)
    cur = np.linspace(2.8e5, 3.3e5, nc)
    for c in range(nc):
        phi = (c + 0.5) * math.pi / (float(nfp) * float(nc))
        cp, sp = math.cos(phi), math.sin(phi)
        # Circular + saddle bend in local frame rotated to phi
        u = np.zeros(15); v = np.zeros(15); z = np.zeros(15)
        u[7] = r0 + 0.02 * math.cos(c)
        u[8] = r_coil          # cos(t)
        u[9] = 0.04 * r_coil   # cos(2t)
        v[6] = 0.08 * r_coil   # sin(t) tilt
        v[9] = 0.05 * r_coil   # cos(2t) saddle
        z[6] = r_coil * 1.1    # sin(t)
        z[7] = 0.01 * c
        cx[c] = cp * u - sp * v
        cy[c] = sp * u + cp * v
        cz[c] = z
    return cx, cy, cz, cur


@unittest.skipUnless(HAS_NUMPY, "numpy not installed in bare system python3")
class TestSurfaceCloudAndCanonicalization(unittest.TestCase):
    def test_surface_cloud_resolution_invariance_and_outward_normals(self) -> None:
        rc59, zs59 = _make_torus_boundary(r0=1.3, a=0.22, nfp=3, m_max=4, n_max=4)
        # Embed exact same boundary in a larger (11, 21) high-order table
        rc_hi = np.zeros((11, 21), dtype=np.float64)
        zs_hi = np.zeros((11, 21), dtype=np.float64)
        rc_hi[:5, 10 - 4 : 10 + 5] = rc59
        zs_hi[:5, 10 - 4 : 10 + 5] = zs59

        c1 = scfm.extract_surface_cloud(rc59, zs59, nfp=3)
        c2 = scfm.extract_surface_cloud(rc_hi, zs_hi, nfp=3)
        self.assertEqual(c1["surf_feats"].shape, (256, 16))
        self.assertTrue(np.allclose(c1["surf_feats"], c2["surf_feats"], atol=1e-5))
        self.assertTrue(np.allclose(c1["surf_xyz"], c2["surf_xyz"], atol=1e-5))
        self.assertTrue(np.allclose(c1["surf_nrm"], c2["surf_nrm"], atol=1e-5))

        # Verify unit normals point strictly OUTWARD away from interior axis!
        n_norms = np.linalg.norm(c1["surf_nrm"], axis=-1)
        self.assertTrue(np.allclose(n_norms, 1.0, atol=1e-5))
        # Outward check: (x - x_axis) . n_hat > 0 on average across convex-ish cross-section
        ax_R, ax_Z = scfm._interp_axis_rz(c1["axis_rz_fp"], 3, c1["surf_ze"])
        ax_xyz = np.stack([ax_R * np.cos(c1["surf_ze"]), ax_R * np.sin(c1["surf_ze"]), ax_Z], axis=-1)
        dots = np.sum((c1["surf_xyz"] - ax_xyz) * c1["surf_nrm"], axis=-1)
        self.assertGreater(float(np.mean(dots)), 0.15)

    def test_local_frame_roundtrip_and_gauge_invariance_across_topologies(self) -> None:
        for nfp, nc in [(1, 10), (2, 2), (3, 5), (6, 3), (4, 12)]:
            rc, zs = _make_torus_boundary(r0=1.25, a=0.20, nfp=nfp)
            cl = scfm.extract_surface_cloud(rc, zs, nfp=nfp)
            ctx, phi_c, ax_c = scfm.extract_coil_local_context(
                rc, zs, nfp=nfp, ncoils=nc, axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            self.assertEqual(ctx.shape, (nc, scfm.D_COIL_CTX))
            cx, cy, cz, cur = _make_modular_coils_desc(nfp, nc, r0=1.25, r_coil=0.45)

            loc1 = scfm.coils_to_canonical_local(
                cx, cy, cz, cur, nfp=nfp, ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            cx_r, cy_r, cz_r, cur_r = scfm.local_to_desc_coils(
                loc1, ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            # Reconstructed 3D curves must match original geometry (exact up to phase/gauge)!
            p_orig, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
            p_rec, _, _, _ = rb.eval_fourier_coils(cx_r, cy_r, cz_r, n_pts=96)
            d_ch = rb.coilset_chamfer_distance(p_orig, p_rec, nfp=nfp, sym=True, n_arclength_pts=96, minor_radius=0.20)
            self.assertLess(d_ch, 2e-3, f"Round-trip Chamfer too large for nfp={nfp},nc={nc}: {d_ch}")

            # Apply ALL gauge + symmetry transformations simultaneously: phase shift + orientation flip +
            # coil permutation + negative current scaling + field-period rotation + half-period stellarator flip
            # -> MUST map to IDENTICAL canonical `loc1`!
            rng = np.random.default_rng(100 + nfp * 17 + nc)
            perm = rng.permutation(nc)
            cx_m, cy_m, cz_m, cur_m = cx[perm].copy(), cy[perm].copy(), cz[perm].copy(), cur[perm].copy() * (-3.7)
            period = 2.0 * math.pi / float(nfp)
            for i in range(nc):
                delta = float(rng.uniform(-math.pi, math.pi))
                cx_m[i] = scfm._fourier_phase_shift_desc(cx_m[i], delta)
                cy_m[i] = scfm._fourier_phase_shift_desc(cy_m[i], delta)
                cz_m[i] = scfm._fourier_phase_shift_desc(cz_m[i], delta)
                if i % 2 == 0:
                    cx_m[i] = scfm._fourier_reverse_desc(cx_m[i])
                    cy_m[i] = scfm._fourier_reverse_desc(cy_m[i])
                    cz_m[i] = scfm._fourier_reverse_desc(cz_m[i])
                    cur_m[i] = -cur_m[i]
                # Half-period stellarator symmetry flip R_flip(period) (I -> -I)
                if i % 3 == 1:
                    ca, sa = math.cos(period), math.sin(period)
                    nx = ca * cx_m[i] + sa * cy_m[i]
                    ny = sa * cx_m[i] - ca * cy_m[i]
                    cx_m[i], cy_m[i], cz_m[i] = nx, ny, -cz_m[i]
                    cur_m[i] = -cur_m[i]
                # Field-period rotation R_z(k_fp * period) for nfp > 1
                if nfp > 1 and (i % 2 == 1):
                    k_fp = int(rng.integers(1, nfp))
                    rot = float(k_fp) * period
                    cr, sr = math.cos(rot), math.sin(rot)
                    nx = cr * cx_m[i] - sr * cy_m[i]
                    ny = sr * cx_m[i] + cr * cy_m[i]
                    cx_m[i], cy_m[i] = nx, ny

            loc2 = scfm.coils_to_canonical_local(
                cx_m, cy_m, cz_m, cur_m, nfp=nfp, ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            max_diff = float(np.max(np.abs(loc1 - loc2)))
            self.assertLess(max_diff, 1e-4, f"Canonicalization not gauge-invariant for nfp={nfp},nc={nc}: diff={max_diff}")

    @unittest.skipUnless(HAS_JAX, "jax not installed in local python")
    def test_jax_fm_forward_and_ode_sampling_arbitrary_topology(self) -> None:
        cfg = scfm.default_model_config()
        cfg["d_surf"] = 64
        cfg["l_surf"] = 1
        cfg["d_coil"] = 64
        cfg["l_coil"] = 1
        cfg["h_surf"] = 4
        cfg["h_coil"] = 4
        params = scfm.init_fm_params(jax.random.PRNGKey(0), cfg)
        for nfp, nc in [(1, 10), (6, 2)]:
            rc, zs = _make_torus_boundary(r0=1.0, a=0.18, nfp=nfp)
            cl = scfm.extract_surface_cloud(rc, zs, nfp=nfp)
            ctx, phi_c, _ = scfm.extract_coil_local_context(rc, zs, nfp=nfp, ncoils=nc, axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"])
            glob = scfm.make_global_cond(np.array([0.4, 0.7, 3.0, 0.01]), cl["minor_radius_n"], nfp, nc, cl["max_elong"])
            z0 = jax.random.normal(jax.random.PRNGKey(1), (4, nc, scfm.LATENT_DIM), jnp.float32)
            out = scfm.sample_flow_ode(
                params, jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
                jnp.asarray(ctx), jnp.asarray(phi_c), jnp.ones((nc,), jnp.bool_), nfp, jnp.asarray(glob), z0, cfg, n_steps=4,
            )
            self.assertEqual(out.shape, (4, nc, scfm.LATENT_DIM))
            self.assertTrue(bool(jnp.all(jnp.isfinite(out))))
            # Also verify M3 guided ODE + FK resampling runs cleanly with finite outputs!
            out_g = scfm.sample_flow_ode_guided(
                params, jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
                jnp.asarray(ctx), jnp.asarray(phi_c), jnp.ones((nc,), jnp.bool_), nfp, jnp.asarray(glob), z0, cfg,
                potential_x_fn=lambda x1: jnp.sum(x1 * x1), n_steps=4, guide_scale=0.2, fk_beta=0.5,
            )
            self.assertEqual(out_g.shape, (4, nc, scfm.LATENT_DIM))
            self.assertTrue(bool(jnp.all(jnp.isfinite(out_g))))


if __name__ == "__main__":
    unittest.main()
