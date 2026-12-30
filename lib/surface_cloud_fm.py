"""Resolution-Agnostic 3D Surface-Cloud Conditional Flow-Matching ("Learned REGCOIL").

Core scientific design:
  1. Resolution-agnostic 3D half-period surface point cloud (256 pts, outward normals,
     helical shaping slopes, geometric poloidal angle) — handles ANY (M, N) boundary
     without truncating to (5, 9).
  2. Exact SO(2)_z toroidal-frame coil parameterization: each coil c at phi_c = (c+0.5)*pi/(nfp*nc)
     is represented in its local frame rotated by R_z(-phi_c), centered on the guaranteed
     strictly-interior plasma axis (R_ax(phi_c), 0, Z_ax(phi_c)), and divided by minor radius `a`.
     Gives exact rotational equivariance across arbitrary nfp >= 1 (including nfp=1, 6) and
     aspect-ratio invariance across A in [3, 20].
  3. Exact gauge canonicalization (half-period symmetry orbit mapping, toroidal sorting,
     counter-clockwise (U, Z) orientation with matching I*dl sign preservation, exact Fourier
     poloidal phase alignment to outboard midplane, normalized current gauge) that aligns
     CoilStellaration (QI) and QUASR (QA/QH) into one unified manifold while preserving 100%
     of genuine multi-basin geometric diversity.
  4. Transolver / Physics-Attention surface encoder (runs ONCE per boundary) + AdaLN-Zero
     DiT variable-length coil velocity network with continuous relative toroidal-angle bias
     for coil-coil self-attention and coil-surface cross-attention (supports arbitrary nc >= 2).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eval import research_bench as rb

# Canonical architecture dimensions (canonical single source of truth)
COIL_ORDER = 7
N_MODES = 2 * COIL_ORDER + 1  # 15
LATENT_DIM = 3 * N_MODES + 1  # 46: [U(15), V(15), Z(15), I_rel(1)]
NC_MAX = 12
N_TH_SURF = 16
N_ZE_SURF = 16
N_SURF = N_TH_SURF * N_ZE_SURF  # 256
D_SURF = 16
N_TH_COIL = 16
# Local cross-section (16*2) + toroidal slopes (16*2) + prev/next coarse (8*2*2=32? use 8*2=16 each -> 32)
# -> 16*2 + 16*2 + 8*2 + 8*2 + 10 scalar coil geom = 106
D_COIL_CTX = 106
D_GLOB = 16


# =============================================================================
# 1. Pure-NumPy Geometry, Surface Cloud, Local Coil Context & Gauge Canonicalization
# =============================================================================


def eval_surface_rz_and_derivs(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    th: np.ndarray,
    phis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact trig-factored evaluation of (R, Z, dR_th, dR_ze, dZ_th, dZ_ze) for arbitrary (M, N).

    Returns 6 arrays each of shape (len(phis), len(th)) in float64.
    """
    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)
    th = np.asarray(th, dtype=np.float64).reshape(-1)
    phis = np.asarray(phis, dtype=np.float64).reshape(-1)
    M_max, N_tot = r_cos.shape
    N_max = (N_tot - 1) // 2
    n_vals = np.arange(-N_max, N_max + 1, dtype=np.float64)
    m_vals = np.arange(M_max, dtype=np.float64)

    nf = float(nfp)
    n_phi = (nf * phis)[:, None] * n_vals[None, :]  # (K, 2N+1)
    c_n = np.cos(n_phi)
    s_n = np.sin(n_phi)
    nf_n = nf * n_vals[None, :]

    # cos(m*th - n*nfp*phi) = c_n*cos(m*th) + s_n*sin(m*th)
    # sin(m*th - n*nfp*phi) = c_n*sin(m*th) - s_n*cos(m*th)
    A = c_n @ r_cos.T
    B = s_n @ r_cos.T
    C = c_n @ z_sin.T
    D = s_n @ z_sin.T

    # d/dphi: c_n' = -(n*nfp)*s_n, s_n' = +(n*nfp)*c_n
    A_ze = (-nf_n * s_n) @ r_cos.T
    B_ze = (nf_n * c_n) @ r_cos.T
    C_ze = (-nf_n * s_n) @ z_sin.T
    D_ze = (nf_n * c_n) @ z_sin.T

    m_th = m_vals[:, None] * th[None, :]  # (M, n_th)
    c_m = np.cos(m_th)
    s_m = np.sin(m_th)
    mc_m = m_vals[:, None] * c_m
    ms_m = m_vals[:, None] * s_m

    R = A @ c_m + B @ s_m
    Z = C @ s_m - D @ c_m
    dR_th = -A @ ms_m + B @ mc_m
    dZ_th = C @ mc_m + D @ ms_m
    dR_ze = A_ze @ c_m + B_ze @ s_m
    dZ_ze = C_ze @ s_m - D_ze @ c_m
    return R, Z, dR_th, dR_ze, dZ_th, dZ_ze


def compute_minor_radius_from_rz(r_cos: np.ndarray, z_sin: np.ndarray, nfp: int) -> tuple[float, float, float]:
    """Compute exact (R0, minor_radius_a, max_elongation) from arbitrary (M, N) Fourier surface.

    Uses cross-sectional area a = sqrt(mean_zeta(Area(zeta)) / pi), matching DESC `a` to <0.2%.
    """
    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)
    ntor = (r_cos.shape[1] - 1) // 2
    R0 = float(abs(r_cos[0, ntor]))
    if R0 <= 1e-8:
        R0 = 1.0
    phis = (np.arange(24, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * 24.0))
    R, Z = rb._eval_rz_at_phis(r_cos, z_sin, int(nfp), phis, n_th=96)
    R1, Z1 = np.roll(R, -1, axis=1), np.roll(Z, -1, axis=1)
    areas = 0.5 * np.abs(np.sum(R * Z1 - R1 * Z, axis=1))
    a = float(math.sqrt(max(float(np.mean(areas)), 1e-12) / math.pi))

    # Effective elongation proxy via 2D covariance eigenvalue ratio per cross-section
    elongs = []
    for k in range(R.shape[0]):
        rc = R[k] - np.mean(R[k])
        zc = Z[k] - np.mean(Z[k])
        cov = np.array([[np.mean(rc * rc), np.mean(rc * zc)], [np.mean(rc * zc), np.mean(zc * zc)]])
        ev = np.linalg.eigvalsh(cov)
        elongs.append(math.sqrt(max(float(ev[1]), 1e-12) / max(float(ev[0]), 1e-12)))
    max_elong = float(np.clip(max(elongs), 1.0, 20.0))
    return R0, a, max_elong


def _interp_axis_rz(axis_rz_fp: np.ndarray, nfp: int, phis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodic linear interpolation of interior axis (R_ax, Z_ax) at arbitrary toroidal angles `phis`."""
    n_fp = axis_rz_fp.shape[0]
    period = 2.0 * math.pi / float(nfp)
    u = (np.asarray(phis, dtype=np.float64) % period) / period * float(n_fp)
    i0 = np.floor(u).astype(np.int64) % n_fp
    i1 = (i0 + 1) % n_fp
    frac = u - np.floor(u)
    R_ax = (1.0 - frac) * axis_rz_fp[i0, 0] + frac * axis_rz_fp[i1, 0]
    Z_ax = (1.0 - frac) * axis_rz_fp[i0, 1] + frac * axis_rz_fp[i1, 1]
    return R_ax, Z_ax


def _resample_cross_section_ccw_outboard(
    R_slice: np.ndarray,
    Z_slice: np.ndarray,
    dR_ze_slice: np.ndarray,
    dZ_ze_slice: np.ndarray,
    R_ax: float,
    Z_ax: float,
    n_out: int,
    return_ds: bool = False,
):
    """Resample a poloidal cross-section by uniform arclength starting at max-R outboard, CCW.

    Makes per-coil local plasma slice & surface cloud features 100% invariant to boundary poloidal
    angle parameterization differences (fixing the 17% reversed orientations and DESC/QUASR bunching!).
    """
    R = np.asarray(R_slice, dtype=np.float64)
    Z = np.asarray(Z_slice, dtype=np.float64)
    dR = np.asarray(dR_ze_slice, dtype=np.float64)
    dZ = np.asarray(dZ_ze_slice, dtype=np.float64)

    # Ensure counter-clockwise orientation in (R, Z)
    signed_area = 0.5 * float(np.sum((R - R_ax) * np.roll(Z - Z_ax, -1) - (Z - Z_ax) * np.roll(R - R_ax, -1)))
    if signed_area < 0.0:
        R = R[::-1]
        Z = Z[::-1]
        dR = dR[::-1]
        dZ = dZ[::-1]

    # Start at outboard-most point near Z = Z_ax (breaks poloidal shift gauge)
    ang = np.arctan2(Z - Z_ax, R - R_ax)
    start_idx = int(np.argmin(np.abs(ang)))
    R = np.roll(R, -start_idx)
    Z = np.roll(Z, -start_idx)
    dR = np.roll(dR, -start_idx)
    dZ = np.roll(dZ, -start_idx)

    # Close loop and resample uniformly by arclength
    Rc = np.concatenate([R, R[:1]])
    Zc = np.concatenate([Z, Z[:1]])
    dRc = np.concatenate([dR, dR[:1]])
    dZc = np.concatenate([dZ, dZ[:1]])
    seg = np.hypot(np.diff(Rc), np.diff(Zc))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    tot = float(s[-1])
    if tot <= 1e-12:
        r_out = np.full(n_out, R[0])
        z_out = np.full(n_out, Z[0])
        dr_out = np.zeros(n_out)
        dz_out = np.zeros(n_out)
        if return_ds:
            return r_out, z_out, dr_out, dz_out, 0.0
        return r_out, z_out, dr_out, dz_out
    s_tgt = np.linspace(0.0, tot, n_out, endpoint=False)
    r_out = np.interp(s_tgt, s, Rc)
    z_out = np.interp(s_tgt, s, Zc)
    dr_out = np.interp(s_tgt, s, dRc)
    dz_out = np.interp(s_tgt, s, dZc)
    if return_ds:
        return r_out, z_out, dr_out, dz_out, tot / float(n_out)
    return r_out, z_out, dr_out, dz_out


def extract_surface_cloud(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    sym: bool = True,
    n_th: int = N_TH_SURF,
    n_ze: int = N_ZE_SURF,
    minor_radius: float | None = None,
    canonical_arclength: bool = True,
) -> dict[str, Any]:
    """Extract resolution-agnostic 3D half-period surface cloud (n_ze*n_th, 16) + exact area weights dA.

    When `canonical_arclength=True` (default, AMP-Flow v3 bug-fix), each toroidal slice is resampled
    by uniform poloidal arclength, strictly CCW in (R, Z), starting at the outboard midplane, so
    `surf_feats`, `surf_nrm`, and `surf_da` are 100% invariant to poloidal orientation flips and
    DESC-vs-QUASR angle bunching!
    """
    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)
    R0, a_calc, max_elong = compute_minor_radius_from_rz(r_cos, z_sin, int(nfp))
    rc_n = r_cos / R0
    zs_n = z_sin / R0
    a_n = (float(minor_radius) / R0) if (minor_radius is not None and minor_radius > 1e-8) else (a_calc / R0)
    a_n = max(a_n, 1e-4)

    # Guaranteed strictly-interior axis across 1 full field period (32 slices)
    ax_xyz = rb.extract_interior_axis_xyz(rc_n, zs_n, nfp=int(nfp), sym=bool(sym), n_pts_per_fp=32, n_th=96)
    ax_fp = ax_xyz[:32]
    axis_rz_fp = np.stack([np.hypot(ax_fp[:, 0], ax_fp[:, 1]), ax_fp[:, 2]], axis=-1)  # (32, 2)

    # Half-period midpoint toroidal angles
    d_ze = math.pi / (float(nfp) * float(n_ze))
    ze_1d = (np.arange(n_ze, dtype=np.float64) + 0.5) * d_ze
    R_ax, Z_ax = _interp_axis_rz(axis_rz_fp, int(nfp), ze_1d)  # (n_ze,)

    if canonical_arclength:
        # Evaluate dense 96-pt slice, then resample CCW uniform-arclength from outboard midplane!
        th_dense = np.linspace(0.0, 2.0 * math.pi, max(96, 4 * n_th), endpoint=False, dtype=np.float64)
        R_d, Z_d, _, dR_ze_d, _, dZ_ze_d = eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th_dense, ze_1d)
        R = np.zeros((n_ze, n_th), dtype=np.float64)
        Z = np.zeros((n_ze, n_th), dtype=np.float64)
        dR_ze = np.zeros((n_ze, n_th), dtype=np.float64)
        dZ_ze = np.zeros((n_ze, n_th), dtype=np.float64)
        ds_arr = np.zeros((n_ze, 1), dtype=np.float64)
        for m in range(n_ze):
            rm, zm, drm, dzm, dsm = _resample_cross_section_ccw_outboard(
                R_d[m], Z_d[m], dR_ze_d[m], dZ_ze_d[m], float(R_ax[m]), float(Z_ax[m]), n_th, return_ds=True
            )
            R[m], Z[m], dR_ze[m], dZ_ze[m] = rm, zm, drm, dzm
            ds_arr[m, 0] = max(dsm, 1e-8)
        # Periodic spectral derivative w.r.t. arclength s (exact for smooth closed CCW cross-section!)
        # r_s = (dR_s, 0, dZ_s) has |r_s| ~ 1; centered 4th-order periodic FD avoids Gibbs on corners
        dR_s = (-np.roll(R, -2, axis=1) + 8.0 * np.roll(R, -1, axis=1) - 8.0 * np.roll(R, 1, axis=1) + np.roll(R, 2, axis=1)) / (12.0 * ds_arr)
        dZ_s = (-np.roll(Z, -2, axis=1) + 8.0 * np.roll(Z, -1, axis=1) - 8.0 * np.roll(Z, 1, axis=1) + np.roll(Z, 2, axis=1)) / (12.0 * ds_arr)
        # CCW in (R, Z): outward normal is -(r_s x r_ze) = (+R*dZ_s, dR_s*dZ_ze - dZ_s*dR_ze, -R*dR_s)
        nR_raw = R * dZ_s
        nphi_raw = dR_s * dZ_ze - dZ_s * dR_ze
        nZ_raw = -R * dR_s
        # Area element dA = |r_s x r_ze| * ds * d_ze; normalize jac_area by a_n for parameterization-invariant log-jac!
        jac_s = np.sqrt(nR_raw**2 + nphi_raw**2 + nZ_raw**2 + 1e-16)
        nR = nR_raw / jac_s
        nphi = nphi_raw / jac_s
        nZ = nZ_raw / jac_s
        da = (jac_s * ds_arr * d_ze).reshape(-1)
        # Scale-invariant surface metric feature: log(|r_s x r_ze| * perimeter / (2*pi*a_n))
        jac_feat = jac_s * (ds_arr * float(n_th) / (2.0 * math.pi))
    else:
        th_1d = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False, dtype=np.float64)
        d_th = 2.0 * math.pi / float(n_th)
        R, Z, dR_th, dR_ze, dZ_th, dZ_ze = eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th_1d, ze_1d)
        signed_area = 0.5 * float(np.mean(np.sum((R - R_ax[:, None]) * np.roll(Z - Z_ax[:, None], -1, axis=1)
                                                 - (Z - Z_ax[:, None]) * np.roll(R - R_ax[:, None], -1, axis=1), axis=1)))
        out_sign = -1.0 if signed_area >= 0.0 else 1.0
        nR_raw = out_sign * (-R * dZ_th)
        nphi_raw = out_sign * (dZ_th * dR_ze - dR_th * dZ_ze)
        nZ_raw = out_sign * (R * dR_th)
        jac_feat = np.sqrt(nR_raw**2 + nphi_raw**2 + nZ_raw**2 + 1e-16)
        nR = nR_raw / jac_feat
        nphi = nphi_raw / jac_feat
        nZ = nZ_raw / jac_feat
        da = (jac_feat * d_th * d_ze).reshape(-1)

    cze = np.cos(ze_1d)[:, None]
    sze = np.sin(ze_1d)[:, None]
    xyz = np.stack([R * cze, R * sze, Z], axis=-1).reshape(-1, 3)  # (N_surf, 3)
    nrm_xyz = np.stack([nR * cze - nphi * sze, nR * sze + nphi * cze, nZ], axis=-1).reshape(-1, 3)
    ze_flat = np.broadcast_to(ze_1d[:, None], (n_ze, n_th)).reshape(-1)

    dR_loc = (R - R_ax[:, None]) / a_n
    dZ_loc = (Z - Z_ax[:, None]) / a_n
    th_geom = np.arctan2(dZ_loc, dR_loc)
    nf_f = float(nfp)
    ze_grid = np.broadcast_to(ze_1d[:, None], (n_ze, n_th))

    feats = np.stack(
        [
            dR_loc,
            dZ_loc,
            (R - 1.0) / a_n,
            Z / a_n,
            np.cos(nf_f * ze_grid),
            np.sin(nf_f * ze_grid),
            np.cos(ze_grid),
            np.sin(ze_grid),
            nR,
            nphi,
            nZ,
            np.clip(dR_ze / (a_n * nf_f), -8.0, 8.0),
            np.clip(dZ_ze / (a_n * nf_f), -8.0, 8.0),
            np.clip(np.log(jac_feat / max(a_n, 1e-4) + 1e-4), -5.0, 5.0),
            np.cos(th_geom),
            np.sin(th_geom),
        ],
        axis=-1,
    ).reshape(-1, D_SURF)

    return {
        "surf_feats": feats.astype(np.float32),
        "surf_xyz": xyz.astype(np.float32),
        "surf_nrm": nrm_xyz.astype(np.float32),
        "surf_da": da.astype(np.float32),
        "surf_ze": ze_flat.astype(np.float32),
        "axis_rz_fp": axis_rz_fp.astype(np.float32),
        "minor_radius_n": float(a_n),
        "R0": float(R0),
        "max_elong": float(max_elong),
    }


def extract_coil_local_context(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    ncoils: int,
    axis_rz_fp: np.ndarray,
    minor_radius_n: float,
    R0: float = 1.0,
    reqs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build arclength-canonicalized per-coil local plasma slice context (nc, D_COIL_CTX).

    Works identically for ANY (M, N) boundary, ANY nfp >= 1, and ANY nc >= 2!
    Returns (coil_ctx (nc, 106), phi_c (nc,), ax_c (nc, 2)) at R0 = 1 scale.
    """
    rc_n = np.asarray(r_cos, dtype=np.float64) / max(float(R0), 1e-8)
    zs_n = np.asarray(z_sin, dtype=np.float64) / max(float(R0), 1e-8)
    a_n = max(float(minor_radius_n), 1e-4)
    nc = int(ncoils)
    nf = float(nfp)
    dphi = math.pi / (nf * float(nc))
    phi_c = (np.arange(nc, dtype=np.float64) + 0.5) * dphi  # (nc,)
    # Exact toroidal neighbors (stellarator symmetry handles negative / > pi/nfp seamlessly!)
    phi_prev = phi_c - dphi
    phi_next = phi_c + dphi

    ax_R, ax_Z = _interp_axis_rz(axis_rz_fp, int(nfp), phi_c)
    ax_Rp, ax_Zp = _interp_axis_rz(axis_rz_fp, int(nfp), phi_prev)
    ax_Rn, ax_Zn = _interp_axis_rz(axis_rz_fp, int(nfp), phi_next)
    ax_c = np.stack([ax_R, ax_Z], axis=-1)  # (nc, 2)

    th_dense = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    Rc, Zc, _, dRc_ze, _, dZc_ze = eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th_dense, phi_c)
    Rp, Zp, _, dRp_ze, _, dZp_ze = eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th_dense, phi_prev)
    Rn, Zn, _, dRn_ze, _, dZn_ze = eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th_dense, phi_next)

    req_cp = float(reqs[1]) if reqs is not None else 0.7
    ctx = np.zeros((nc, D_COIL_CTX), dtype=np.float32)
    for c in range(nc):
        r16, z16, dr16, dz16 = _resample_cross_section_ccw_outboard(
            Rc[c], Zc[c], dRc_ze[c], dZc_ze[c], ax_R[c], ax_Z[c], N_TH_COIL
        )
        rp8, zp8, _, _ = _resample_cross_section_ccw_outboard(
            Rp[c], Zp[c], dRp_ze[c], dZp_ze[c], ax_Rp[c], ax_Zp[c], 8
        )
        rn8, zn8, _, _ = _resample_cross_section_ccw_outboard(
            Rn[c], Zn[c], dRn_ze[c], dZn_ze[c], ax_Rn[c], ax_Zn[c], 8
        )
        r_loc = (r16 - ax_R[c]) / a_n
        z_loc = (z16 - ax_Z[c]) / a_n
        dr_loc = np.clip(dr16 / (a_n * nf), -8.0, 8.0)
        dz_loc = np.clip(dz16 / (a_n * nf), -8.0, 8.0)
        rp_loc = (rp8 - ax_R[c]) / a_n
        zp_loc = (zp8 - ax_Z[c]) / a_n
        rn_loc = (rn8 - ax_R[c]) / a_n
        zn_loc = (zn8 - ax_Z[c]) / a_n

        r_max_a = float(np.max(np.hypot(r_loc, z_loc)))
        u_slot = (c + 0.5) / float(nc)
        # Neighbor toroidal chord spacing at axis in units of a
        chord_a = 2.0 * ax_R[c] * math.sin(0.5 * dphi) / a_n
        scalars = np.array(
            [
                u_slot,
                math.sin(math.pi * u_slot),
                math.cos(math.pi * u_slot),
                math.sin(2.0 * math.pi * u_slot),
                math.cos(2.0 * math.pi * u_slot),
                (ax_R[c] - 1.0) / a_n,
                ax_Z[c] / a_n,
                r_max_a,
                r_max_a + req_cp,
                min(chord_a, 15.0) / 5.0,
            ],
            dtype=np.float64,
        )
        ctx[c] = np.concatenate([r_loc, z_loc, dr_loc, dz_loc, rp_loc, zp_loc, rn_loc, zn_loc, scalars]).astype(
            np.float32
        )
    return ctx, phi_c.astype(np.float32), ax_c.astype(np.float32)


def make_global_cond(
    reqs: np.ndarray,
    minor_radius_n: float,
    nfp: int,
    ncoils: int,
    max_elong: float = 3.0,
) -> np.ndarray:
    """Build scale-normalized global conditioning vector (D_GLOB = 16)."""
    rq = np.asarray(reqs, dtype=np.float64)
    rq_c = np.array(
        [
            np.clip(rq[0], 0.02, 5.0),
            np.clip(rq[1], 0.02, 5.0),
            np.clip(rq[2], 0.20, 20.0),
            np.clip(rq[3], 1e-4, 1.0),
        ],
        dtype=np.float64,
    )
    a_n = max(float(minor_radius_n), 1e-4)
    A = 1.0 / a_n
    nf = float(nfp)
    nc = float(ncoils)
    return np.array(
        [
            rq_c[0],
            rq_c[1],
            rq_c[2] / 5.0,
            rq_c[3] * 10.0,
            math.log(rq_c[0]),
            math.log(rq_c[1]),
            math.log(rq_c[2]),
            math.log(rq_c[3]),
            a_n * 5.0,
            math.log(A),
            1.0 / nf,
            math.log(nf),
            1.0 / nc,
            math.log(nc),
            math.pi / (nf * nc),
            min(float(max_elong), 15.0) / 5.0,
        ],
        dtype=np.float32,
    )


def _pad_or_trunc_coil_order(arr: np.ndarray, target_order: int = COIL_ORDER) -> np.ndarray:
    """Convert DESC Fourier coil array (nc, 2N+1) to target_order (nc, 15)."""
    arr = np.asarray(arr, dtype=np.float64)
    src_ord = (arr.shape[-1] - 1) // 2
    if src_ord == target_order:
        return arr.copy()
    nc = arr.shape[0]
    out = np.zeros((nc, 2 * target_order + 1), dtype=np.float64)
    out[:, target_order] = arr[:, src_ord]
    kmax = min(src_ord, target_order)
    for k in range(1, kmax + 1):
        out[:, target_order - k] = arr[:, src_ord - k]
        out[:, target_order + k] = arr[:, src_ord + k]
    return out


def _fourier_phase_shift_desc(c_1d: np.ndarray, delta: float) -> np.ndarray:
    """Exact poloidal phase shift t -> t + delta on DESC layout [sin(N)..sin(1), c0, cos(1)..cos(N)]."""
    order = (c_1d.shape[-1] - 1) // 2
    out = c_1d.copy()
    for k in range(1, order + 1):
        ak = c_1d[order + k]  # cos(k*t)
        bk = c_1d[order - k]  # sin(k*t)
        ck = math.cos(k * delta)
        sk = math.sin(k * delta)
        out[order + k] = ak * ck + bk * sk
        out[order - k] = -ak * sk + bk * ck
    return out


def _fourier_reverse_desc(c_1d: np.ndarray) -> np.ndarray:
    """Exact poloidal reversal t -> -t on DESC layout (negates sin terms)."""
    order = (c_1d.shape[-1] - 1) // 2
    out = c_1d.copy()
    out[:order] = -out[:order]
    return out


def coils_to_canonical_local(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    nfp: int,
    ax_c: np.ndarray,
    phi_c: np.ndarray,
    minor_radius_n: float,
    R0: float = 1.0,
    sym: bool = True,
) -> np.ndarray:
    """Map arbitrary DESC coils (nc, 2N+1) -> exact gauge-canonical local-frame (nc, 46).

    100% physically invariant (exact Biot-Savart I*dl & full-torus symmetry orbit preserved!):
      1. Normalize by R0, map each unique coil into its half-period [0, pi/nfp] symmetry orbit.
      2. Sort coils in ascending centroid toroidal angle phi in [0, pi/nfp].
      3. Rotate coil c by R_z(-phi_c) -> (U_c, V_c, Z_c).
      4. Enforce CCW poloidal orientation in (U_c, Z_c) (reversing t -> -t & flipping I_c if needed).
      5. Normalize global current sign (sum I > 0) and scale (mean |I| == 1).
      6. Exact Fourier poloidal phase shift t -> t + delta_c so U_{sin 1} == 0, U_{cos 1} > 0.
      7. Center DC on (R_ax(phi_c), 0, Z_ax(phi_c)) and divide Fourier modes by minor_radius_n.
    """
    R0_safe = max(float(R0), 1e-8)
    a_n = max(float(minor_radius_n), 1e-4)
    cx7 = _pad_or_trunc_coil_order(cx, COIL_ORDER) / R0_safe
    cy7 = _pad_or_trunc_coil_order(cy, COIL_ORDER) / R0_safe
    cz7 = _pad_or_trunc_coil_order(cz, COIL_ORDER) / R0_safe
    cur = np.asarray(currents, dtype=np.float64).copy()
    nc = cx7.shape[0]
    period = 2.0 * math.pi / float(nfp)
    half_p = math.pi / float(nfp)

    # 1. Map each unique coil into field period 0 [0, 2*pi/nfp), then canonical half-period [0, pi/nfp] via exact stellarator symmetry!
    phi_ctr = np.zeros(nc, dtype=np.float64)
    for i in range(nc):
        x0, y0 = float(cx7[i, COIL_ORDER]), float(cy7[i, COIL_ORDER])
        ang_full = math.atan2(y0, x0) % (2.0 * math.pi)
        k_fp = int(math.floor(ang_full / period))
        if k_fp != 0:
            rot = -float(k_fp) * period
            cr, sr = math.cos(rot), math.sin(rot)
            nx = cr * cx7[i] - sr * cy7[i]
            ny = sr * cx7[i] + cr * cy7[i]
            cx7[i], cy7[i] = nx, ny
            x0, y0 = float(nx[COIL_ORDER]), float(ny[COIL_ORDER])
        ang = math.atan2(y0, x0) % period
        if sym and ang > half_p:
            # Map angle in (pi/nfp, 2*pi/nfp) -> (2*pi/nfp - ang) in (0, pi/nfp) via R_flip(2*pi/nfp)
            # R_flip(alpha) = [[cos(alpha), sin(alpha), 0], [sin(alpha), -cos(alpha), 0], [0, 0, -1]]
            # Under stellarator symmetry, flip also reverses current sign: I -> -I!
            ca, sa = math.cos(period), math.sin(period)
            nx = ca * cx7[i] + sa * cy7[i]
            ny = sa * cx7[i] - ca * cy7[i]
            nz = -cz7[i]
            cx7[i], cy7[i], cz7[i] = nx, ny, nz
            cur[i] = -cur[i]
            ang = math.atan2(float(ny[COIL_ORDER]), float(nx[COIL_ORDER])) % period
        phi_ctr[i] = ang

    # 2. Sort coils in ascending toroidal angle inside [0, pi/nfp]
    order_idx = np.argsort(phi_ctr)
    cx7 = cx7[order_idx]
    cy7 = cy7[order_idx]
    cz7 = cz7[order_idx]
    cur = cur[order_idx]

    # 3 & 4. Rotate into local frame at phi_c and enforce CCW (U, Z) orientation
    B_chk, _, _, _ = rb.desc_fourier_basis(48, COIL_ORDER)
    U = np.zeros_like(cx7)
    V = np.zeros_like(cy7)
    Z = cz7.copy()
    for c in range(nc):
        pc = float(phi_c[c])
        cp, sp = math.cos(pc), math.sin(pc)
        U[c] = cp * cx7[c] + sp * cy7[c]
        V[c] = -sp * cx7[c] + cp * cy7[c]

        # Check CCW orientation in (U, Z) plane around (R_ax(phi_c), Z_ax(phi_c))
        u_pts = U[c] @ B_chk.T - float(ax_c[c, 0])
        z_pts = Z[c] @ B_chk.T - float(ax_c[c, 1])
        area_uz = 0.5 * float(np.sum(u_pts * np.roll(z_pts, -1) - z_pts * np.roll(u_pts, -1)))
        if area_uz < 0.0:
            U[c] = _fourier_reverse_desc(U[c])
            V[c] = _fourier_reverse_desc(V[c])
            Z[c] = _fourier_reverse_desc(Z[c])
            cur[c] = -cur[c]

    # 5. Global current sign & scale gauge (mean|I| == 1, sum(I) >= 0)
    mean_abs_i = float(np.mean(np.abs(cur)))
    if mean_abs_i > 1e-12:
        cur = cur / mean_abs_i
    else:
        cur = np.ones(nc, dtype=np.float64)
    if float(np.sum(cur)) < 0.0:
        cur = -cur

    # 6 & 7. Poloidal phase alignment (U_{sin 1} == 0, U_{cos 1} > 0) + axis centering / a_n
    out = np.zeros((nc, LATENT_DIM), dtype=np.float32)
    for c in range(nc):
        a1 = float(U[c, COIL_ORDER + 1])
        b1 = float(U[c, COIL_ORDER - 1])
        if math.hypot(a1, b1) > 1e-10:
            delta = math.atan2(b1, a1)
            uc = _fourier_phase_shift_desc(U[c], delta)
            vc = _fourier_phase_shift_desc(V[c], delta)
            zc = _fourier_phase_shift_desc(Z[c], delta)
        else:
            uc, vc, zc = U[c].copy(), V[c].copy(), Z[c].copy()

        uc[COIL_ORDER] -= float(ax_c[c, 0])
        zc[COIL_ORDER] -= float(ax_c[c, 1])
        out[c, 0:15] = (uc / a_n).astype(np.float32)
        out[c, 15:30] = (vc / a_n).astype(np.float32)
        out[c, 30:45] = (zc / a_n).astype(np.float32)
        out[c, 45] = float(cur[c])
    return out


def project_current_simplex_np(u_raw: np.ndarray, mask_c: np.ndarray | None = None) -> np.ndarray:
    """Locked positive normalized current simplex: u = 0.5*tanh(u_raw), I_c = Nc*exp(u)/sum exp(u).

    Guarantees I_c > 0, mean(I) == 1, max(I)/min(I) < e^1 = 2.718, max(I)/mean(I) < 2.718,
    and net_eff == 1.0 (eliminates zero-current collapse & canceling-dipole exploits).
    """
    u = 0.5 * np.tanh(np.asarray(u_raw, dtype=np.float64))
    if mask_c is None:
        w = np.exp(u)
        return (w * float(len(u)) / np.maximum(np.sum(w), 1e-12)).astype(np.float64)
    m = np.asarray(mask_c, dtype=np.float64)
    n_act = np.maximum(np.sum(m, axis=-1, keepdims=True), 1.0)
    w = np.exp(u) * m
    return (w * n_act / np.maximum(np.sum(w, axis=-1, keepdims=True), 1e-12)).astype(np.float64)


def project_current_simplex_jax(u_raw, mask_c):
    """JAX counterpart of `project_current_simplex_np` (exact `<= 2.718` positive gauge)."""
    import jax.numpy as jnp

    m = mask_c.astype(jnp.float32)
    n_act = jnp.maximum(jnp.sum(m, axis=-1, keepdims=True), 1.0)
    u = 0.5 * jnp.tanh(jnp.asarray(u_raw, jnp.float32))
    w = jnp.exp(u) * m
    return w * n_act / jnp.maximum(jnp.sum(w, axis=-1, keepdims=True), 1e-8)


def local_to_desc_coils(
    local_arr: np.ndarray,
    ax_c: np.ndarray,
    phi_c: np.ndarray,
    minor_radius_n: float,
    R0: float = 1.0,
    cur_scale: float = 3e5,
    use_current_simplex: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact inverse of `coils_to_canonical_local`: (nc, 46) -> DESC (cx, cy, cz, currents)."""
    arr = np.asarray(local_arr, dtype=np.float64)
    nc = arr.shape[0]
    a_n = max(float(minor_radius_n), 1e-4)
    R0_f = max(float(R0), 1e-8)

    U = arr[:, 0:15] * a_n
    V = arr[:, 15:30] * a_n
    Z = arr[:, 30:45] * a_n
    U[:, COIL_ORDER] += np.asarray(ax_c[:, 0], dtype=np.float64)
    Z[:, COIL_ORDER] += np.asarray(ax_c[:, 1], dtype=np.float64)

    cp = np.cos(np.asarray(phi_c, dtype=np.float64))[:, None]
    sp = np.sin(np.asarray(phi_c, dtype=np.float64))[:, None]
    cx = (cp * U - sp * V) * R0_f
    cy = (sp * U + cp * V) * R0_f
    cz = Z * R0_f
    cur_rel = project_current_simplex_np(arr[:, 45] - 1.0) if use_current_simplex else arr[:, 45]
    cur = cur_rel * float(cur_scale) * R0_f
    return cx, cy, cz, cur


def default_mode_norm_stats() -> tuple[np.ndarray, np.ndarray]:
    """Analytic fallback mean/std for local-frame (46,) latent standardization."""
    mean = np.zeros(LATENT_DIM, dtype=np.float32)
    mean[COIL_ORDER + 1] = 2.0          # U cos(1) ~ +2.0 a
    mean[30 + COIL_ORDER - 1] = 2.0     # Z sin(1) ~ +2.0 a
    mean[45] = 1.0                      # I_rel ~ +1.0
    std = np.zeros(LATENT_DIM, dtype=np.float32)
    ks = np.array([abs(i - COIL_ORDER) for i in range(N_MODES)], dtype=np.float32)
    s_k = np.maximum(1.2 / (1.0 + 0.65 * (ks**1.6)), 0.03)
    std[0:15] = s_k
    std[15:30] = s_k * 0.8
    std[30:45] = s_k
    std[45] = 0.25
    return mean, std


# =============================================================================
# 2. Pure-JAX Surface-Cloud Transolver + Topology-Agnostic Coil Flow Transformer
# =============================================================================


def make_base_local_from_ctx_np(ctx: np.ndarray) -> np.ndarray:
    """Deterministic analytic circular-offset baseline in local frame (..., 46) for residual Flow Matching.

    Places a CCW circle of radius r_max_a + 1.12 * req_cp around the local interior axis with I_rel = 1.0,
    so residual Flow targets remain O(1) across arbitrary req_cp in [0.05 a, 3.5 a] (exact OOD extrapolation!).
    """
    r_max = np.asarray(ctx[..., -3], dtype=np.float32)
    req_cp = np.clip(np.asarray(ctx[..., -2], dtype=np.float32) - r_max, 0.05, 4.0)
    r_base = r_max + 1.12 * req_cp
    base = np.zeros(ctx.shape[:-1] + (LATENT_DIM,), dtype=np.float32)
    base[..., COIL_ORDER + 1] = r_base
    base[..., 30 + COIL_ORDER - 1] = r_base
    base[..., 45] = 1.0
    return base


def make_base_local_from_ctx_jax(ctx):
    """JAX counterpart of `make_base_local_from_ctx_np`."""
    import jax.numpy as jnp

    r_max = ctx[..., -3]
    req_cp = jnp.clip(ctx[..., -2] - r_max, 0.05, 4.0)
    r_base = r_max + 1.12 * req_cp
    base = jnp.zeros(ctx.shape[:-1] + (LATENT_DIM,), dtype=jnp.float32)
    base = base.at[..., COIL_ORDER + 1].set(r_base)
    base = base.at[..., 30 + COIL_ORDER - 1].set(r_base)
    base = base.at[..., 45].set(1.0)
    return base


def default_model_config() -> dict[str, Any]:
    return {
        "d_surf": 256,
        "l_surf": 4,
        "n_slices": 32,
        "h_surf": 8,
        "d_coil": 384,
        "l_coil": 6,
        "h_coil": 8,
        "mlp_mult": 2.5,
        "ada_rank": 0,  # 0 = legacy dense AdaLN; >0 (e.g. 48) = low-rank AdaLN (AMP-Flow v3)
        "nc_max": NC_MAX,
        "n_surf": N_SURF,
        "d_surf_in": D_SURF,
        "d_coil_ctx": D_COIL_CTX,
        "d_glob": D_GLOB,
        "latent_dim": LATENT_DIM,
        "residual_base": False,
        "anchor_mode": "circ",  # "circ" (legacy) or "cinf" (AMP-Flow v3 C^inf heat-flow anchor)
        "use_current_simplex": False,
        "use_bf16": False,
    }


def _init_ada_proj(k, d_in: int, d_out: int, rank: int):
    import jax
    import jax.numpy as jnp

    if rank > 0:
        # Low-rank AdaLN-Zero: c -> W1 (d_in, r) -> SiLU -> W2 (r, d_out) [zero-init!]
        return {
            "ada_w1": _glorot(k, (d_in, rank)),
            "ada_w2": jnp.zeros((rank, d_out), dtype=jnp.float32),
            "ada_b": jnp.zeros(d_out, dtype=jnp.float32),
        }
    return {
        "ada_w": jnp.zeros((d_in, d_out), dtype=jnp.float32),
        "ada_b": jnp.zeros(d_out, dtype=jnp.float32),
    }


def _apply_ada_proj(cond, blk: dict[str, Any], bf16: bool):
    import jax

    h = jax.nn.silu(cond)
    if "ada_w1" in blk:
        return _mm(jax.nn.silu(_mm(h, blk["ada_w1"], bf16)), blk["ada_w2"], bf16) + blk["ada_b"]
    return _mm(h, blk["ada_w"], bf16) + blk["ada_b"]


def _glorot(key, shape, scale: float = 1.0):
    import jax
    import jax.numpy as jnp

    fan_in, fan_out = shape[0], shape[-1]
    std = scale * math.sqrt(2.0 / float(fan_in + fan_out))
    return jax.random.normal(key, shape, dtype=jnp.float32) * std


def init_fm_params(key, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Initialize all weights for the Transolver Surface Encoder + Coil DiT Velocity Network."""
    import jax
    import jax.numpy as jnp

    cfg = default_model_config() if cfg is None else dict(cfg)
    ds = int(cfg["d_surf"])
    ls = int(cfg["l_surf"])
    ns = int(cfg["n_slices"])
    dc = int(cfg["d_coil"])
    lc = int(cfg["l_coil"])
    hc = int(cfg["h_coil"])
    dm_s = int(ds * float(cfg["mlp_mult"]))
    dm_c = int(dc * float(cfg["mlp_mult"]))
    ada_r = int(cfg.get("ada_rank", 0))

    def next_k(k):
        k, sub = jax.random.split(k)
        return k, sub

    k = key
    # Global conditioning embedder -> d_surf (for encoder) and d_coil (for decoder)
    k, s1 = next_k(k); k, s2 = next_k(k)
    glob_enc = {"w1": _glorot(s1, (D_GLOB, ds)), "b1": jnp.zeros(ds), "w2": _glorot(s2, (ds, ds)), "b2": jnp.zeros(ds)}
    k, s1 = next_k(k); k, s2 = next_k(k)
    glob_dec = {"w1": _glorot(s1, (D_GLOB, dc)), "b1": jnp.zeros(dc), "w2": _glorot(s2, (dc, dc)), "b2": jnp.zeros(dc)}
    # Sinusoidal time embedding MLP -> d_coil
    k, s1 = next_k(k); k, s2 = next_k(k)
    time_mlp = {"w1": _glorot(s1, (64, dc)), "b1": jnp.zeros(dc), "w2": _glorot(s2, (dc, dc)), "b2": jnp.zeros(dc)}

    # Surface input projection
    k, s1 = next_k(k)
    surf_in = {"w": _glorot(s1, (D_SURF, ds)), "b": jnp.zeros(ds)}

    # Transolver / Physics-Attention Surface Encoder blocks
    surf_blocks = []
    for _ in range(ls):
        ks = jax.random.split(k, 12)
        k = ks[0]
        sb = {
            "norm1": jnp.ones(ds),
            "slice_w": _glorot(ks[1], (ds, ns)),
            "slice_b": jnp.zeros(ns),
            "wq": _glorot(ks[2], (ds, ds)),
            "wk": _glorot(ks[3], (ds, ds)),
            "wv": _glorot(ks[4], (ds, ds)),
            "wo": _glorot(ks[5], (ds, ds), scale=0.3),
            "norm2": jnp.ones(ds),
            "w_gate": _glorot(ks[6], (ds, dm_s)),
            "w_up": _glorot(ks[7], (ds, dm_s)),
            "w_down": _glorot(ks[8], (dm_s, ds), scale=0.3),
        }
        sb.update(_init_ada_proj(ks[9], ds, 6 * ds, min(ada_r, ds) if ada_r > 0 else 0))
        surf_blocks.append(sb)
    k, s1 = next_k(k)
    surf_to_coil = {"norm": jnp.ones(ds), "w": _glorot(s1, (ds, dc)), "b": jnp.zeros(dc)}

    # Coil input projection: [x_t (46), coil_ctx (106)] -> dc
    k, s1 = next_k(k); k, s2 = next_k(k)
    coil_in = {
        "w1": _glorot(s1, (LATENT_DIM + D_COIL_CTX, dc)),
        "b1": jnp.zeros(dc),
        "w2": _glorot(s2, (dc, dc)),
        "b2": jnp.zeros(dc),
    }

    # Coil DiT Velocity Network blocks (Self-Attn w/ rel angle + Cross-Attn to surface pts w/ cached K/V + SwiGLU)
    coil_blocks = []
    for _ in range(lc):
        ks = jax.random.split(k, 18)
        k = ks[0]
        cb = {
            "norm_sa": jnp.ones(dc),
            "sa_wq": _glorot(ks[1], (dc, dc)),
            "sa_wk": _glorot(ks[2], (dc, dc)),
            "sa_wv": _glorot(ks[3], (dc, dc)),
            "sa_wo": _glorot(ks[4], (dc, dc), scale=0.3),
            "sa_rel_w1": _glorot(ks[5], (6, 32)),
            "sa_rel_b1": jnp.zeros(32),
            "sa_rel_w2": _glorot(ks[6], (32, hc), scale=0.2),
            "norm_ca": jnp.ones(dc),
            "ca_wq": _glorot(ks[7], (dc, dc)),
            "ca_wk": _glorot(ks[8], (dc, dc)),
            "ca_wv": _glorot(ks[9], (dc, dc)),
            "ca_wo": _glorot(ks[10], (dc, dc), scale=0.3),
            "ca_rel_w1": _glorot(ks[11], (5, 32)),
            "ca_rel_b1": jnp.zeros(32),
            "ca_rel_w2": _glorot(ks[12], (32, hc), scale=0.2),
            "norm_ff": jnp.ones(dc),
            "w_gate": _glorot(ks[13], (dc, dm_c)),
            "w_up": _glorot(ks[14], (dc, dm_c)),
            "w_down": _glorot(ks[15], (dm_c, dc), scale=0.3),
        }
        cb.update(_init_ada_proj(ks[16], dc, 9 * dc, ada_r))
        coil_blocks.append(cb)

    # Final output head (AdaLN-Zero -> linear velocity prediction)
    k, s_oh = next_k(k)
    out_head = {
        "norm": jnp.ones(dc),
        "w": jnp.zeros((dc, LATENT_DIM)),  # DiT zero-init final projection!
        "b": jnp.zeros(LATENT_DIM),
    }
    out_head.update(_init_ada_proj(s_oh, dc, 2 * dc, ada_r))

    return {
        "glob_enc": glob_enc,
        "glob_dec": glob_dec,
        "time_mlp": time_mlp,
        "surf_in": surf_in,
        "surf_blocks": surf_blocks,
        "surf_to_coil": surf_to_coil,
        "coil_in": coil_in,
        "coil_blocks": coil_blocks,
        "out_head": out_head,
    }


def _rms_norm(x, weight, eps: float = 1e-6):
    import jax.numpy as jnp

    rms = jnp.sqrt(jnp.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def _timestep_sinusoidal_emb(t, dim: int = 64):
    import jax.numpy as jnp

    half = dim // 2
    freqs = jnp.exp(-math.log(10000.0) * jnp.arange(half, dtype=jnp.float32) / float(half))
    args = jnp.asarray(t, jnp.float32)[..., None] * freqs * 100.0
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], axis=-1)


def _mm(a, b, use_bf16: bool):
    import jax.numpy as jnp

    if use_bf16:
        return jnp.matmul(a.astype(jnp.bfloat16), b.astype(jnp.bfloat16)).astype(jnp.float32)
    return jnp.matmul(a, b)


def _dropout(x, rate: float, key):
    import jax
    import jax.numpy as jnp

    if rate <= 0.0 or key is None:
        return x
    keep = 1.0 - rate
    mask = jax.random.bernoulli(key, p=keep, shape=x.shape)
    return jnp.where(mask, x / keep, 0.0)


def encode_surface(
    params: dict[str, Any],
    surf_feats,
    glob_cond,
    cfg: dict[str, Any],
    drop_rate: float = 0.0,
    drop_key=None,
):
    """Run Transolver / Physics-Attention Surface Encoder ONCE per plasma boundary.

    Args:
      surf_feats: (..., N_SURF, D_SURF)
      glob_cond:  (..., D_GLOB)
    Returns:
      surf_h:     (..., N_SURF, d_coil) ready for coil cross-attention
      c_glob_dec: (..., d_coil) global decoder conditioning embedding
    """
    import jax
    import jax.numpy as jnp

    ds = int(cfg["d_surf"])
    hs = int(cfg["h_surf"])
    hd_s = ds // hs
    bf16 = bool(cfg.get("use_bf16", False))

    ge = params["glob_enc"]
    c_enc = _mm(jax.nn.silu(_mm(glob_cond, ge["w1"], bf16) + ge["b1"]), ge["w2"], bf16) + ge["b2"]
    gd = params["glob_dec"]
    c_dec = _mm(jax.nn.silu(_mm(glob_cond, gd["w1"], bf16) + gd["b1"]), gd["w2"], bf16) + gd["b2"]

    h = _mm(surf_feats, params["surf_in"]["w"], bf16) + params["surf_in"]["b"]
    dk = drop_key
    for blk in params["surf_blocks"]:
        ada = _apply_ada_proj(c_enc, blk, bf16)
        sh1, sc1, g1, sh2, sc2, g2 = jnp.split(ada, 6, axis=-1)

        # 1. Physics-Slice Attention (Transolver)
        h_n = _rms_norm(h, blk["norm1"]) * (1.0 + sc1[..., None, :]) + sh1[..., None, :]
        w_slice = jax.nn.softmax(_mm(h_n, blk["slice_w"], bf16) + blk["slice_b"], axis=-1)
        slice_mass = jnp.sum(w_slice, axis=-2, keepdims=True) + 1e-5
        s_tok = jnp.einsum("...ng,...nd->...gd", w_slice, h_n) / jnp.swapaxes(slice_mass, -1, -2)

        q = _mm(s_tok, blk["wq"], bf16).reshape(*s_tok.shape[:-1], hs, hd_s)
        k = _mm(s_tok, blk["wk"], bf16).reshape(*s_tok.shape[:-1], hs, hd_s)
        v = _mm(s_tok, blk["wv"], bf16).reshape(*s_tok.shape[:-1], hs, hd_s)
        logits = jnp.einsum("...ghd,...jhd->...hgj", q, k) / math.sqrt(float(hd_s))
        att = jax.nn.softmax(logits, axis=-1)
        s_out = _mm(jnp.einsum("...hgj,...jhd->...ghd", att, v).reshape(*s_tok.shape[:-1], ds), blk["wo"], bf16)
        h_att = jnp.einsum("...ng,...gd->...nd", w_slice, s_out)
        if dk is not None and drop_rate > 0.0:
            dk, k1, k2 = jax.random.split(dk, 3)
        else:
            k1 = k2 = None
        h = h + _dropout(g1[..., None, :] * h_att, drop_rate, k1)

        # 2. SwiGLU FFN
        h_f = _rms_norm(h, blk["norm2"]) * (1.0 + sc2[..., None, :]) + sh2[..., None, :]
        ff = _mm(jax.nn.silu(_mm(h_f, blk["w_gate"], bf16)) * _mm(h_f, blk["w_up"], bf16), blk["w_down"], bf16)
        h = h + _dropout(g2[..., None, :] * ff, drop_rate, k2)

    stc = params["surf_to_coil"]
    surf_h = _mm(_rms_norm(h, stc["norm"]), stc["w"], bf16) + stc["b"]
    return surf_h, c_dec


def precompute_ca_kv(params: dict[str, Any], surf_h, cfg: dict[str, Any]):
    """Precompute static coil-surface cross-attention K/V projections ONCE before ODE integration!"""
    dc = int(cfg["d_coil"])
    hc = int(cfg["h_coil"])
    hd_c = dc // hc
    bf16 = bool(cfg.get("use_bf16", False))
    kv_list = []
    for blk in params["coil_blocks"]:
        kc = _mm(surf_h, blk["ca_wk"], bf16).reshape(*surf_h.shape[:-1], hc, hd_c)
        vc = _mm(surf_h, blk["ca_wv"], bf16).reshape(*surf_h.shape[:-1], hc, hd_c)
        kv_list.append((kc, vc))
    return kv_list


def predict_velocity(
    params: dict[str, Any],
    surf_h,
    surf_ze,
    c_glob_dec,
    x_t,
    t,
    coil_ctx,
    phi_c,
    mask_c,
    nfp,
    cfg: dict[str, Any],
    drop_rate: float = 0.0,
    drop_key=None,
    ca_kv_cache=None,
):
    """Predict local-frame velocity v_hat (..., nc_pad, 46) given pre-encoded surface & noisy state x_t.

    Supports arbitrary leading batch/sample dimensions (e.g. (B,) or (K,) or scalar) and arbitrary nc!
    When `ca_kv_cache` is provided (from `precompute_ca_kv`), skips recomputing static K/V on every NFE!
    """
    import jax
    import jax.numpy as jnp

    dc = int(cfg["d_coil"])
    hc = int(cfg["h_coil"])
    hd_c = dc // hc
    bf16 = bool(cfg.get("use_bf16", False))

    tm = params["time_mlp"]
    t_emb = _timestep_sinusoidal_emb(t, 64)
    c_t = _mm(jax.nn.silu(_mm(t_emb, tm["w1"], bf16) + tm["b1"]), tm["w2"], bf16) + tm["b2"]
    cond = c_glob_dec + c_t

    ci = params["coil_in"]
    inp = jnp.concatenate([x_t, coil_ctx], axis=-1)
    h = _mm(jax.nn.silu(_mm(inp, ci["w1"], bf16) + ci["b1"]), ci["w2"], bf16) + ci["b2"]

    nf_f = jnp.asarray(nfp, jnp.float32)[..., None, None]
    nc_f = jnp.maximum(jnp.sum(mask_c.astype(jnp.float32), axis=-1), 1.0)[..., None, None]
    dphi_step = math.pi / (nf_f * nc_f)

    dphi_cc = phi_c[..., :, None] - phi_c[..., None, :]
    rel_cc = jnp.stack(
        [
            jnp.sin(dphi_cc),
            jnp.cos(dphi_cc),
            jnp.sin(nf_f * dphi_cc),
            jnp.cos(nf_f * dphi_cc),
            jnp.clip(dphi_cc / (dphi_step + 1e-5), -6.0, 6.0) / 3.0,
            jnp.abs(dphi_cc) / (math.pi / nf_f + 1e-5),
        ],
        axis=-1,
    )

    dphi_cs = surf_ze[..., None, :] - phi_c[..., :, None]
    rel_cs = jnp.stack(
        [
            jnp.sin(dphi_cs),
            jnp.cos(dphi_cs),
            jnp.sin(nf_f * dphi_cs),
            jnp.cos(nf_f * dphi_cs),
            jnp.abs(dphi_cs) / (math.pi / nf_f + 1e-5),
        ],
        axis=-1,
    )

    mask_k = mask_c[..., None, None, :]
    dk = drop_key

    for bi_idx, blk in enumerate(params["coil_blocks"]):
        ada = _apply_ada_proj(cond, blk, bf16)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = jnp.split(ada, 9, axis=-1)
        if dk is not None and drop_rate > 0.0:
            dk, k1, k2, k3 = jax.random.split(dk, 4)
        else:
            k1 = k2 = k3 = None

        # 1. Masked Coil-Coil Self-Attention with continuous relative toroidal bias
        h_n = _rms_norm(h, blk["norm_sa"]) * (1.0 + sc1[..., None, :]) + sh1[..., None, :]
        q = _mm(h_n, blk["sa_wq"], bf16).reshape(*h_n.shape[:-1], hc, hd_c)
        k = _mm(h_n, blk["sa_wk"], bf16).reshape(*h_n.shape[:-1], hc, hd_c)
        v = _mm(h_n, blk["sa_wv"], bf16).reshape(*h_n.shape[:-1], hc, hd_c)
        bias_cc = _mm(jax.nn.silu(_mm(rel_cc, blk["sa_rel_w1"], bf16) + blk["sa_rel_b1"]), blk["sa_rel_w2"], bf16)
        bias_cc = jnp.moveaxis(bias_cc, -1, -3)
        logits_sa = jnp.einsum("...ihd,...jhd->...hij", q, k) / math.sqrt(float(hd_c)) + bias_cc
        logits_sa = jnp.where(mask_k, logits_sa, -1e9)
        att_sa = jax.nn.softmax(logits_sa, axis=-1)
        out_sa = _mm(jnp.einsum("...hij,...jhd->...ihd", att_sa, v).reshape(*h_n.shape[:-1], dc), blk["sa_wo"], bf16)
        h = h + _dropout(g1[..., None, :] * out_sa, drop_rate, k1)

        # 2. Coil-Surface Cross-Attention (uses cached K/V when available!)
        h_c = _rms_norm(h, blk["norm_ca"]) * (1.0 + sc2[..., None, :]) + sh2[..., None, :]
        qc = _mm(h_c, blk["ca_wq"], bf16).reshape(*h_c.shape[:-1], hc, hd_c)
        if ca_kv_cache is not None:
            kc, vc = ca_kv_cache[bi_idx]
        else:
            kc = _mm(surf_h, blk["ca_wk"], bf16).reshape(*surf_h.shape[:-1], hc, hd_c)
            vc = _mm(surf_h, blk["ca_wv"], bf16).reshape(*surf_h.shape[:-1], hc, hd_c)
        bias_cs = _mm(jax.nn.silu(_mm(rel_cs, blk["ca_rel_w1"], bf16) + blk["ca_rel_b1"]), blk["ca_rel_w2"], bf16)
        bias_cs = jnp.moveaxis(bias_cs, -1, -3)
        logits_ca = jnp.einsum("...ihd,...jhd->...hij", qc, kc) / math.sqrt(float(hd_c)) + bias_cs
        att_ca = jax.nn.softmax(logits_ca, axis=-1)
        out_ca = _mm(jnp.einsum("...hij,...jhd->...ihd", att_ca, vc).reshape(*h_c.shape[:-1], dc), blk["ca_wo"], bf16)
        h = h + _dropout(g2[..., None, :] * out_ca, drop_rate, k2)

        # 3. SwiGLU FFN
        h_f = _rms_norm(h, blk["norm_ff"]) * (1.0 + sc3[..., None, :]) + sh3[..., None, :]
        ff = _mm(jax.nn.silu(_mm(h_f, blk["w_gate"], bf16)) * _mm(h_f, blk["w_up"], bf16), blk["w_down"], bf16)
        h = h + _dropout(g3[..., None, :] * ff, drop_rate, k3)

    oh = params["out_head"]
    ada_o = _apply_ada_proj(cond, oh, bf16)
    sho, sco = jnp.split(ada_o, 2, axis=-1)
    h_o = _rms_norm(h, oh["norm"]) * (1.0 + sco[..., None, :]) + sho[..., None, :]
    v_hat = h_o @ oh["w"] + oh["b"]
    return jnp.where(mask_c[..., None], v_hat, 0.0)


def sample_flow_ode(
    params: dict[str, Any],
    surf_feats,
    surf_ze,
    coil_ctx,
    phi_c,
    mask_c,
    nfp,
    glob_cond,
    z0,
    cfg: dict[str, Any],
    n_steps: int = 12,
    method: str = "heun",
    cfg_scale: float = 1.0,
    glob_uncond=None,
):
    """Integrate Conditional Rectified Flow ODE from t=0 (noise z0) to t=1 (clean standardized latent).

    Runs Transolver surface encoding ONCE and reuses across all ODE steps and all K particles!
    z0 has shape (K, nc, 46); surf_feats has shape (N_SURF, 16) (single boundary, K samples!).
    """
    import jax
    import jax.numpy as jnp

    K = z0.shape[0]
    surf_h_1, c_dec_1 = encode_surface(params, surf_feats, glob_cond, cfg)
    ca_kv_1 = precompute_ca_kv(params, surf_h_1, cfg)
    ca_kv = [(jnp.broadcast_to(kc[None], (K,) + kc.shape), jnp.broadcast_to(vc[None], (K,) + vc.shape)) for kc, vc in ca_kv_1]
    surf_h = jnp.broadcast_to(surf_h_1[None], (K,) + surf_h_1.shape)
    c_dec = jnp.broadcast_to(c_dec_1[None], (K,) + c_dec_1.shape)
    sze_k = jnp.broadcast_to(surf_ze[None], (K,) + surf_ze.shape)
    ctx_k = jnp.broadcast_to(coil_ctx[None], (K,) + coil_ctx.shape)
    phi_k = jnp.broadcast_to(phi_c[None], (K,) + phi_c.shape)
    msk_k = jnp.broadcast_to(mask_c[None], (K,) + mask_c.shape)
    nfp_k = jnp.full((K,), nfp, dtype=jnp.int32)

    use_cfg = (cfg_scale != 1.0) and (glob_uncond is not None)
    if use_cfg:
        surf_hu_1, c_decu_1 = encode_surface(params, surf_feats, glob_uncond, cfg)
        ca_kvu_1 = precompute_ca_kv(params, surf_hu_1, cfg)
        ca_kvu = [(jnp.broadcast_to(kc[None], (K,) + kc.shape), jnp.broadcast_to(vc[None], (K,) + vc.shape)) for kc, vc in ca_kvu_1]
        surf_hu = jnp.broadcast_to(surf_hu_1[None], (K,) + surf_hu_1.shape)
        c_decu = jnp.broadcast_to(c_decu_1[None], (K,) + c_decu_1.shape)

    def vel_fn(x, t_scalar):
        t_k = jnp.full((K,), t_scalar, dtype=jnp.float32)
        v_c = predict_velocity(params, surf_h, sze_k, c_dec, x, t_k, ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=ca_kv)
        if use_cfg:
            v_u = predict_velocity(params, surf_hu, sze_k, c_decu, x, t_k, ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=ca_kvu)
            return v_u + cfg_scale * (v_c - v_u)
        return v_c

    dt = jnp.float32(1.0 / float(n_steps))

    def step_euler(x, i):
        t0 = jnp.float32(i) * dt
        return x + dt * vel_fn(x, t0), None

    def step_heun(x, i):
        t0 = jnp.float32(i) * dt
        v0 = vel_fn(x, t0)
        x_pred = x + dt * v0
        v1 = vel_fn(x_pred, jnp.minimum(t0 + dt, 1.0))
        return x + 0.5 * dt * (v0 + v1), None

    body = step_heun if method == "heun" else step_euler
    x_fin, _ = jax.lax.scan(body, z0 * msk_k[..., None], jnp.arange(n_steps))
    return x_fin * msk_k[..., None]


def sample_flow_ode_guided(
    params: dict[str, Any],
    surf_feats,
    surf_ze,
    coil_ctx,
    phi_c,
    mask_c,
    nfp,
    glob_cond,
    z0,
    cfg: dict[str, Any],
    potential_x_fn=None,
    n_steps: int = 12,
    method: str = "heun",
    cfg_scale: float = 1.0,
    glob_uncond=None,
    guide_scale: float = 0.0,
    guide_t_min: float = 0.40,
    fk_beta: float = 0.0,
    fk_churn: float = 0.08,
    rng_key=None,
):
    """M3 Physics-Guided Rectified Flow ODE + Tempered Feynman-Kac SMC Particle Resampling.

    All guidance operates in standardized latent `x_std` space (48x better conditioned than raw
    local Fourier coefficients, preserving spectral smoothness!) using Tweedie clean endpoints
    `x1_hat = x_t + (1 - t) * v_theta(x_t, t)`.
    """
    import jax
    import jax.numpy as jnp

    if (guide_scale <= 0.0 and fk_beta <= 0.0) or (potential_x_fn is None):
        return sample_flow_ode(
            params, surf_feats, surf_ze, coil_ctx, phi_c, mask_c, nfp, glob_cond, z0,
            cfg=cfg, n_steps=n_steps, method=method, cfg_scale=cfg_scale, glob_uncond=glob_uncond,
        )

    K = z0.shape[0]
    surf_h_1, c_dec_1 = encode_surface(params, surf_feats, glob_cond, cfg)
    surf_h = jnp.broadcast_to(surf_h_1[None], (K,) + surf_h_1.shape)
    c_dec = jnp.broadcast_to(c_dec_1[None], (K,) + c_dec_1.shape)
    sze_k = jnp.broadcast_to(surf_ze[None], (K,) + surf_ze.shape)
    ctx_k = jnp.broadcast_to(coil_ctx[None], (K,) + coil_ctx.shape)
    phi_k = jnp.broadcast_to(phi_c[None], (K,) + phi_c.shape)
    msk_k = jnp.broadcast_to(mask_c[None], (K,) + mask_c.shape)
    nfp_k = jnp.full((K,), nfp, dtype=jnp.int32)

    use_cfg = (cfg_scale != 1.0) and (glob_uncond is not None)
    if use_cfg:
        surf_hu_1, c_decu_1 = encode_surface(params, surf_feats, glob_uncond, cfg)
        surf_hu = jnp.broadcast_to(surf_hu_1[None], (K,) + surf_hu_1.shape)
        c_decu = jnp.broadcast_to(c_decu_1[None], (K,) + c_decu_1.shape)

    vg_pot = jax.vmap(jax.value_and_grad(potential_x_fn))
    val_pot = jax.vmap(potential_x_fn)

    def base_vel(x, t_scalar):
        t_k = jnp.full((K,), t_scalar, dtype=jnp.float32)
        v_c = predict_velocity(params, surf_h, sze_k, c_dec, x, t_k, ctx_k, phi_k, msk_k, nfp_k, cfg)
        if use_cfg:
            v_u = predict_velocity(params, surf_hu, sze_k, c_decu, x, t_k, ctx_k, phi_k, msk_k, nfp_k, cfg)
            return v_u + cfg_scale * (v_c - v_u)
        return v_c

    def guided_vel(x, t_scalar):
        v = base_vel(x, t_scalar)
        if guide_scale > 0.0:
            x1_hat = x + (1.0 - t_scalar) * v
            _, g = vg_pot(x1_hat)
            g = jnp.where(jnp.isfinite(g), g, 0.0) * msk_k[..., None]
            gn = jnp.sqrt(jnp.sum(g * g, axis=(1, 2), keepdims=True) + 1e-8)
            g_clip = g * jnp.minimum(1.0, 4.0 / gn)
            # Ramp guidance smoothly from guide_t_min -> 1.0 (avoid steering pure noise at t~0!)
            w_t = jnp.where(
                t_scalar >= guide_t_min,
                ((t_scalar - guide_t_min) / (1.0 - guide_t_min + 1e-4)),
                0.0,
            )
            v = v - jnp.float32(guide_scale) * w_t * g_clip
        return v * msk_k[..., None]

    dt = jnp.float32(1.0 / float(n_steps))
    rs_step1 = max(1, int(round(0.60 * n_steps)) - 1)
    rs_step2 = max(rs_step1 + 1, int(round(0.82 * n_steps)) - 1)
    key0 = jax.random.PRNGKey(0) if rng_key is None else rng_key

    def _maybe_fk_resample(x, t_next, step_i, k_rng):
        if fk_beta <= 0.0 or K <= 1:
            return x
        do_rs = (step_i == rs_step1) | (step_i == rs_step2)

        def _do(x_in):
            v_now = base_vel(x_in, t_next)
            x1_hat = x_in + (1.0 - t_next) * v_now
            pot = val_pot(x1_hat)
            pot = jnp.where(jnp.isfinite(pot), pot, 1e6)
            # Low-variance systematic resampling weighted by tempered Boltzmann factor exp(-beta * U)
            logits = -jnp.float32(fk_beta) * (pot - jnp.min(pot))
            probs = jax.nn.softmax(logits)
            cdf = jnp.cumsum(probs)
            k1, k2 = jax.random.split(k_rng)
            u0 = jax.random.uniform(k1, (), minval=0.0, maxval=1.0 / float(K))
            u = u0 + jnp.arange(K, dtype=jnp.float32) / float(K)
            idx = jnp.clip(jnp.searchsorted(cdf, u), 0, K - 1)
            x_rs = x_in[idx]
            if fk_churn > 0.0:
                eps = jax.random.normal(k2, x_rs.shape, dtype=jnp.float32)
                x_rs = x_rs + jnp.float32(fk_churn) * jnp.sqrt(jnp.maximum(1.0 - t_next, 0.02)) * eps
            return x_rs * msk_k[..., None]

        return jax.lax.cond(do_rs, _do, lambda z: z, x)

    def body(carry, i):
        x, k_cur = carry
        t0 = jnp.float32(i) * dt
        t1 = jnp.minimum(t0 + dt, 1.0)
        if method == "heun":
            v0 = guided_vel(x, t0)
            x_pred = x + dt * v0
            v1 = guided_vel(x_pred, t1)
            x_next = x + 0.5 * dt * (v0 + v1)
        else:
            x_next = x + dt * guided_vel(x, t0)
        k_cur, k_rs = jax.random.split(k_cur)
        x_next = _maybe_fk_resample(x_next * msk_k[..., None], t1, i, k_rs)
        return (x_next * msk_k[..., None], k_cur), None

    (x_fin, _), _ = jax.lax.scan(body, (z0 * msk_k[..., None], key0), jnp.arange(n_steps))
    return x_fin * msk_k[..., None]


def count_params(params: dict[str, Any]) -> int:
    import jax

    return int(sum(x.size for x in jax.tree_util.tree_leaves(params)))


# =============================================================================
# 3. Differentiable GPU Physics & Self-Clearance Evaluator (for Training & M3 Steering)
# =============================================================================


def _safe_min_last(arr):
    """Blackwell sm_120-safe min along last axis (`grad(jnp.min)` yields NaN when N % 512 == 0)."""
    import jax
    import jax.numpy as jnp

    idx_m = jax.lax.stop_gradient(jnp.argmin(arr, axis=-1, keepdims=True))
    return jnp.squeeze(jnp.take_along_axis(arr, idx_m, axis=-1), axis=-1)


def make_differentiable_physics_loss_fn(p_bs: int = 32, p_geom: int = 48):
    """Build pure-JAX differentiable physics + intra-coil self-clearance evaluator for variable (nfp, nc).

    Operates directly on local-frame (NC_MAX, 46) coils + pre-extracted (256, 3) surface cloud,
    supporting exact stellarator symmetry up to nfp <= 8 (S_MAX = 16) via masked symmetry mats!
    """
    import jax
    import jax.numpy as jnp

    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(p_bs, COIL_ORDER)
    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(p_geom, COIL_ORDER)
    B_bs_j = jnp.asarray(B_bs, jnp.float32)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / p_bs), jnp.float32)
    B_g_j = jnp.asarray(B_g, jnp.float32)
    dB_g_j = jnp.asarray(dB_g, jnp.float32)
    d2B_g_j = jnp.asarray(d2B_g, jnp.float32)

    # Precompute gap mask for intra-coil non-local self-clearance (gap >= 3 on 48-pt loop ~ 6.25% arc)
    ix = np.arange(p_geom)
    gap = np.minimum(np.abs(ix[:, None] - ix[None, :]), p_geom - np.abs(ix[:, None] - ix[None, :]))
    self_far_mask = jnp.asarray(gap >= 3)

    # Precompute symmetry matrix table for nfp = 1..12 (shape (13, 24, 3, 3) and signs (13, 24))
    NFP_MAX = 12
    S_MAX = 2 * NFP_MAX  # 24
    R_tab = np.zeros((NFP_MAX + 1, S_MAX, 3, 3), dtype=np.float32)
    s_tab = np.zeros((NFP_MAX + 1, S_MAX), dtype=np.float32)
    m_tab = np.zeros((NFP_MAX + 1, S_MAX), dtype=np.float32)
    for nf in range(1, NFP_MAX + 1):
        for k in range(nf):
            ang = 2.0 * math.pi * k / float(nf)
            ca, sa = math.cos(ang), math.sin(ang)
            R_tab[nf, 2 * k] = [[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]]
            s_tab[nf, 2 * k] = 1.0
            m_tab[nf, 2 * k] = 1.0
            R_tab[nf, 2 * k + 1] = [[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]]
            s_tab[nf, 2 * k + 1] = -1.0
            m_tab[nf, 2 * k + 1] = 1.0
    R_tab_j = jnp.asarray(R_tab)
    s_tab_j = jnp.asarray(s_tab)
    m_tab_j = jnp.asarray(m_tab)

    def eval_single(local_46, ax_c, phi_c, mask_c, nfp, surf_xyz, surf_nrm, minor_radius_n, reqs, surf_da=None, use_current_simplex=False):
        """Evaluate exact physics metrics & differentiable losses for ONE coilset (R0=1 scale)."""
        a = jnp.maximum(jnp.asarray(minor_radius_n, jnp.float32), 1e-4)
        U = local_46[:, 0:15] * a
        V = local_46[:, 15:30] * a
        Z = local_46[:, 30:45] * a
        U = U.at[:, COIL_ORDER].add(ax_c[:, 0])
        Z = Z.at[:, COIL_ORDER].add(ax_c[:, 1])
        cp = jnp.cos(phi_c)[:, None]
        sp = jnp.sin(phi_c)[:, None]
        cx = cp * U - sp * V
        cy = sp * U + cp * V
        cz = Z
        C = jnp.stack([cx, cy, cz], axis=1)  # (NC_MAX, 3, 15)
        if use_current_simplex:
            cur = project_current_simplex_jax(local_46[:, 45] - 1.0, mask_c)
        else:
            # Always scale-normalize mean|I|==1 to prevent zero-current collapse exploit!
            raw_cur = local_46[:, 45] * mask_c.astype(jnp.float32)
            n_act = jnp.maximum(jnp.sum(mask_c.astype(jnp.float32)), 1.0)
            mean_abs = jnp.sum(jnp.abs(raw_cur)) / n_act
            cur = raw_cur / jnp.maximum(mean_abs, 1e-3)

        nf_i = jnp.clip(jnp.asarray(nfp, jnp.int32), 1, NFP_MAX)
        R_sym = R_tab_j[nf_i]  # (24, 3, 3)
        s_sym = s_tab_j[nf_i]  # (24,)
        m_sym = m_tab_j[nf_i]  # (24,)

        # 1. Exact Biot-Savart on all half-period surface points
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)          # (NC, P_bs, 3)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)     # (NC, P_bs, 3)
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs)     # (24, NC, P_bs, 3)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        w_sc = (m_sym[:, None] * mask_c.astype(jnp.float32)[None, :])  # (24, NC)
        I_all = (s_sym[:, None] * cur[None, :] * w_sc)[:, :, None, None]
        r_flat = r_all.reshape(-1, 3)
        Idl_flat = (dl_all * I_all).reshape(-1, 3)

        # Chunk over surface points to keep VRAM tiny even for batch=256!
        def _B_chunk(xs_c):
            diff = xs_c[:, None, :] - r_flat[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
            return jnp.sum(jnp.cross(Idl_flat[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B = jax.lax.map(_B_chunk, surf_xyz.reshape(8, -1, 3)).reshape(-1, 3)
        B_mag = jnp.sqrt(jnp.sum(B * B, axis=-1) + 1e-10)
        bn = jnp.abs(jnp.sum(B * surf_nrm, axis=-1)) / B_mag
        fe_max = jnp.max(bn)
        if surf_da is not None:
            da_w = jnp.maximum(surf_da, 1e-12)
            da_w = da_w / jnp.sum(da_w)
            bn_rms = jnp.sqrt(jnp.sum(da_w * bn * bn) + 1e-12)
        else:
            da_w = None
            bn_rms = jnp.sqrt(jnp.mean(bn * bn) + 1e-12)

        # 2. Curve geometry (curvature, speed ratio, intra-coil self-clearance!)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)     # (NC, P_g, 3)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (1e-4 * a) ** 2)
        spd_safe = jnp.maximum(spd, 0.08 * a)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (1e-5 * a * a) ** 2) / (spd_safe**3) * a
        cv_max = jnp.max(jnp.where(mask_c[:, None], kappa_a, 0.0))

        # Intra-coil non-local self-clearance (directly kills MSE-averaged ribbon-twist / figure-8 pinches!)
        # Pairwise point distances within each coil: (NC, P_g, P_g)
        d_self2 = jnp.sum((p_g[:, :, None, :] - p_g[:, None, :, :]) ** 2, axis=-1)
        d_self = jnp.sqrt(jnp.where(self_far_mask[None, :, :], d_self2, 1e6) + (1e-4 * a) ** 2) / a
        d_self_min_per_coil = _safe_min_last(d_self.reshape(NC_MAX, -1))
        d_self_min = _safe_min_last(jnp.where(mask_c, d_self_min_per_coil, 1e3))

        # 3. Coil-to-plasma distance against contiguous 3-half-period band + opposite-torus guard (for compact A<5 / nfp<=2!)
        s_band_0 = surf_xyz
        s_band_1 = surf_xyz @ R_sym[1].T
        s_band_3 = jnp.where(m_sym[3] > 0.5, surf_xyz @ R_sym[3].T, surf_xyz @ R_sym[1].T)
        # Include opposite-side symmetry image (idx = 2*(nfp//2)) so compact low-A coils cannot clip across torus!
        opp_idx = jnp.clip(2 * (nf_i // 2), 0, S_MAX - 1)
        s_band_opp = jnp.where(m_sym[opp_idx] > 0.5, surf_xyz @ R_sym[opp_idx].T, s_band_1)
        surf_band = jnp.concatenate([s_band_0, s_band_1, s_band_3, s_band_opp], axis=0)
        d_cp2 = jnp.sum((p_g[:, :, None, :] - surf_band[None, None, :, :]) ** 2, axis=-1)
        d_cp_pts = jnp.sqrt(_safe_min_last(d_cp2) + (1e-4 * a) ** 2) / a  # (NC, P_g)
        cp_min = _safe_min_last(jnp.where(mask_c[:, None], d_cp_pts, 1e3).reshape(-1))

        # Inboard torus-hole guard: R_coil >= R_bore (prevents crossing Z-axis on compact low-A tokamaks!)
        R_pts = jnp.sqrt(p_g[:, :, 0] ** 2 + p_g[:, :, 1] ** 2 + 1e-10)
        nc_act = jnp.maximum(jnp.sum(mask_c.astype(jnp.float32)), 1.0)
        r_bore = jnp.maximum(
            0.25 * a,
            1.05 * reqs[0] * a / (2.0 * jnp.sin(math.pi / (2.0 * nf_i.astype(jnp.float32) * nc_act)) + 1e-6),
        )
        r_bore_min = _safe_min_last(jnp.where(mask_c[:, None], R_pts / a, 1e3).reshape(-1))

        # 4. Coil-to-coil distance against ALL active other coils (including symmetry images!) via BLAS-SGEMM
        p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g)  # (S_MAX, NC, P_g, 3)
        act_sc = (w_sc > 0.5).reshape(-1)
        idx_u = jnp.arange(NC_MAX)
        idx_all = jnp.arange(S_MAX * NC_MAX)
        p_all_pts = p_all.reshape(-1, 3)
        p_all_n2 = jnp.sum(p_all_pts * p_all_pts, axis=-1)
        slot_of_pt = jnp.repeat(idx_all, p_geom)
        act_pt = jnp.repeat(act_sc, p_geom)

        def _min_cc_coil(ci):
            qi = p_g[ci]  # (P_g, 3)
            q_n2 = jnp.sum(qi * qi, axis=-1, keepdims=True)
            d2 = jnp.maximum(q_n2 + p_all_n2[None, :] - 2.0 * (qi @ p_all_pts.T), 0.0)
            ok = act_pt & (slot_of_pt != ci)
            d2_m = jnp.where(ok[None, :], d2, 1e6)
            return jnp.sqrt(_safe_min_last(d2_m) + (1e-4 * a) ** 2) / a  # (P_g,)

        d_cc_pts = jax.vmap(_min_cc_coil)(idx_u)  # (NC, P_g)
        cc_min = _safe_min_last(jnp.where(mask_c[:, None], d_cc_pts, 1e3).reshape(-1))

        # 5. Smooth physics losses: area-weighted Biot-Savart + C1-smooth cc/cp/cv/self/cusp/bore
        req_cc, req_cp, req_cv, req_fe = reqs[0], reqs[1], reqs[2], reqs[3]
        fe_scale = jnp.maximum(req_fe, 0.005)
        bn_mse = jnp.sum(da_w * (bn / fe_scale) ** 2) if da_w is not None else jnp.mean((bn / fe_scale) ** 2)
        l_fe = bn_mse + jnp.log1p((fe_max / fe_scale) ** 2)
        m_pts = mask_c.astype(jnp.float32)[:, None]
        n_act_coils = jnp.maximum(jnp.sum(m_pts), 1.0)
        l_cp = (
            jnp.sum(m_pts * (jnp.maximum(1.08 * req_cp - d_cp_pts, 0.0) / jnp.maximum(req_cp, 0.1)) ** 2) / n_act_coils
            + 0.30 * jnp.sum(m_pts * jnp.maximum(0.24 / jnp.maximum(d_cp_pts, 0.04) - 1.0, 0.0) ** 2) / n_act_coils
        )
        l_cc = (
            jnp.sum(m_pts * (jnp.maximum(1.10 * req_cc - d_cc_pts, 0.0) / jnp.maximum(req_cc, 0.1)) ** 2) / n_act_coils
            + 0.45 * jnp.sum(m_pts * jnp.maximum(0.28 / jnp.maximum(d_cc_pts, 0.04) - 1.0, 0.0) ** 2) / n_act_coils
        )
        l_cv = jnp.sum(m_pts * (jnp.maximum(kappa_a - 0.92 * req_cv, 0.0) / jnp.maximum(req_cv, 0.5)) ** 2) / n_act_coils
        l_self = jnp.sum(
            mask_c.astype(jnp.float32)[:, None, None]
            * jnp.maximum(0.18 - d_self, 0.0) ** 2
        ) / (n_act_coils * p_geom)
        l_bore = jnp.sum(m_pts * (jnp.maximum(r_bore - R_pts, 0.0) / a) ** 2) / n_act_coils

        spd_mean = jnp.mean(spd, axis=-1, keepdims=True)
        spd_rat = spd / (spd_mean + 1e-6)
        l_cusp = jnp.sum(m_pts * jnp.maximum(0.40 - spd_rat, 0.0) ** 2) / n_act_coils

        p_ctr = p_g - jnp.mean(p_g, axis=1, keepdims=True)
        cov = jnp.einsum("cpi,cpj->cij", p_ctr, p_ctr) / float(p_geom)
        diag_eps = jnp.diag(jnp.array([1e-10, 2e-10, 3e-10], dtype=jnp.float32))[None, :, :]
        evals = jnp.linalg.eigvalsh(cov + diag_eps)
        sigma3_a = jnp.sqrt(jnp.maximum(evals[:, 0], 0.0) + 1e-10) / a
        l_planar = jnp.sum(mask_c.astype(jnp.float32) * (sigma3_a**2)) / n_act_coils

        return {
            "fe_max": fe_max,
            "bn_rms": bn_rms,
            "cc_min": cc_min,
            "cp_min": cp_min,
            "cv_max": cv_max,
            "d_self_min": d_self_min,
            "r_bore_min": r_bore_min,
            "sigma3_a_max": jnp.max(jnp.where(mask_c, sigma3_a, 0.0)),
            "loss_fe": l_fe,
            "loss_cp": l_cp,
            "loss_cc": l_cc,
            "loss_cv": l_cv,
            "loss_self": l_self,
            "loss_cusp": l_cusp,
            "loss_bore": l_bore,
            "loss_planar": l_planar,
        }

    return eval_single
