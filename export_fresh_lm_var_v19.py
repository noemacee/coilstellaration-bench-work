import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx

import paths
paths.ensure_lib_on_path()

from train_coil_equiv_var import N_MAX, forward_var
from test_fresh_lm_var import coil_basis, smooth_offset_init_var

# ---- Active-row compression & Shamanskii-Geodesic LM parameters ----
K_FE = int(os.environ.get("PROXIMA_VAR_K_FE", "240"))
K_CC1 = int(os.environ.get("PROXIMA_VAR_K_CC1", "64"))
K_CC2 = int(os.environ.get("PROXIMA_VAR_K_CC2", "48"))
K_CP = int(os.environ.get("PROXIMA_VAR_K_CP", "64"))
K_CV = int(os.environ.get("PROXIMA_VAR_K_CV", "32"))
P_ARC = 48  # Divides stage P_cv in {96, 144, 336} cleanly (3.2x Nyquist for Fourier order 7)
M_CHORD = int(os.environ.get("PROXIMA_VAR_M_CHORD", "2"))
CHORD_CONTRACT = float(os.environ.get("PROXIMA_VAR_CHORD_CONTRACT", "0.55"))
USE_GA = os.environ.get("PROXIMA_VAR_USE_GA", "1") != "0"
S16_MAX_STEPS = int(os.environ.get("PROXIMA_VAR_S16_MAX", "5"))
S24_MAX_STEPS = int(os.environ.get("PROXIMA_VAR_S24_MAX", "4"))
S16_OFF_STEPS = int(os.environ.get("PROXIMA_VAR_S16_OFF", "7"))
S24_OFF_STEPS = int(os.environ.get("PROXIMA_VAR_S24_OFF", "5"))
MAX_P_CC = 160
MAX_S = 900


def _pad1d(a, target_len):
    n = a.shape[0]
    if n == target_len:
        return a
    return jnp.concatenate([a, jnp.zeros((target_len - n,), a.dtype)], axis=0)


def surf_basis_half_compact(n_th, n_ze, stagger=False):
    """Stellarator-symmetric half-period [0, pi] surface basis using only (cos, sin) matrices."""
    if stagger:
        u_s = (np.arange(n_th, dtype=np.float32) + 0.5) * (2.0 * np.pi / n_th)
        v_s = (np.arange(n_ze, dtype=np.float32) + 0.5) * (np.pi / n_ze)
    else:
        u_s = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False, dtype=np.float32)
        v_s = np.linspace(0.0, np.pi, n_ze, endpoint=True, dtype=np.float32)
    US, VS = np.meshgrid(u_s, v_s, indexing="ij")
    ms_s = np.arange(5, dtype=np.float32)[:, None]
    ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
    ang = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
    cos_s = jnp.asarray(np.cos(ang).reshape(n_th * n_ze, 45), jnp.float32)
    sin_s = jnp.asarray(np.sin(ang).reshape(n_th * n_ze, 45), jnp.float32)
    ms_f = jnp.asarray(np.broadcast_to(ms_s, (5, 9)).reshape(45), jnp.float32)
    ns_f = jnp.asarray(np.broadcast_to(ns_s, (5, 9)).reshape(45), jnp.float32)
    return cos_s, sin_s, ms_f, ns_f, jnp.asarray(VS.reshape(n_th * n_ze), jnp.float32)


def make_surf_geom(n_th, n_ze, stagger=False):
    """Precompute half-period surface points, unit normals, SGEMM keys, and dual tangent-cell basis."""
    cos_s, sin_s, ms_f, ns_f, nze_f = surf_basis_half_compact(n_th, n_ze, stagger=stagger)
    dth_max = jnp.float32(np.pi / n_th)
    dze_num = jnp.float32(0.5 * np.pi / max(n_ze - 1, 1))

    def eval_surf(rc_n, zs_n, nfp):
        nfp_f = jnp.asarray(nfp, jnp.float32)
        ze_s = nze_f / nfp_f
        R_s = cos_s @ rc_n
        Z_s = sin_s @ zs_n
        dR_th = sin_s @ ((-ms_f) * rc_n)
        dR_ze = (sin_s @ (ns_f * rc_n)) * nfp_f
        dZ_th = cos_s @ (ms_f * zs_n)
        dZ_ze = (cos_s @ ((-ns_f) * zs_n)) * nfp_f
        cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
        sx1, sy1, sz1 = R_s * cze, R_s * sze, Z_s
        sx, sy, sz = sx1[:, None], sy1[:, None], sz1[:, None]
        ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
        ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
        nx, ny, nz = nvx * inv_nv, nvy * inv_nv, nvz * inv_nv
        neg_S_pts = jnp.concatenate([-sx, -sy, -sz], axis=1)
        gtt = ethx * ethx + ethy * ethy + ethz * ethz
        gzz = ezex * ezex + ezey * ezey + ezez * ezez
        gtz = ethx * ezex + ethy * ezey + ethz * ezez
        inv_det = jnp.float32(1.0) / jnp.maximum(gtt * gzz - gtz * gtz, jnp.float32(1e-12))
        dtx = (gzz * ethx - gtz * ezex) * inv_det
        dty = (gzz * ethy - gtz * ezey) * inv_det
        dtz = (gzz * ethz - gtz * ezez) * inv_det
        dzx = (gtt * ezex - gtz * ethx) * inv_det
        dzy = (gtt * ezey - gtz * ethy) * inv_det
        dzz = (gtt * ezez - gtz * ethz) * inv_det
        dze_max = dze_num / nfp_f
        return (
            sx, sy, sz, sx1, sy1, sz1, nx, ny, nz, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        )
    return eval_surf


def _surf_cell_proj(sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez, dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, px, py, pz):
    """Local 2x2 non-orthogonal tangent-cell projection for continuous coil-to-plasma distance."""
    dx, dy, dz = px - sx1, py - sy1, pz - sz1
    dth = jnp.clip(dx * dtx + dy * dty + dz * dtz, -dth_max, dth_max)
    dze = jnp.clip(dx * dzx + dy * dzy + dz * dzz, -dze_max, dze_max)
    return sx1 + dth * ethx + dze * ezex, sy1 + dth * ethy + dze * ezey, sz1 + dth * ethz + dze * ezez


def _seg_proj_bidir_1d(qx, qy, qz, apx_1, apy_1, apz_1, base_idx, p_j, P_cc):
    """Exact bidirectional point-to-polyline projection using 1D gathers on flattened coil points."""
    p_f = (p_j + 1) % P_cc
    p_b = (p_j + (P_cc - 1)) % P_cc
    idx_j = base_idx + p_j
    idx_f = base_idx + p_f
    idx_b = base_idx + p_b
    ax, ay, az = apx_1[idx_j], apy_1[idx_j], apz_1[idx_j]

    abfx, abfy, abfz = apx_1[idx_f] - ax, apy_1[idx_f] - ay, apz_1[idx_f] - az
    t_f = jnp.clip(((qx - ax) * abfx + (qy - ay) * abfy + (qz - az) * abfz) / (abfx * abfx + abfy * abfy + abfz * abfz + 1e-10), 0.0, 1.0)
    dfx, dfy, dfz = qx - (ax + t_f * abfx), qy - (ay + t_f * abfy), qz - (az + t_f * abfz)
    d2_f = dfx * dfx + dfy * dfy + dfz * dfz

    abbx, abby, abbz = apx_1[idx_b] - ax, apy_1[idx_b] - ay, apz_1[idx_b] - az
    t_b = jnp.clip(((qx - ax) * abbx + (qy - ay) * abby + (qz - az) * abbz) / (abbx * abbx + abby * abby + abbz * abbz + 1e-10), 0.0, 1.0)
    dbx, dby, dbz = qx - (ax + t_b * abbx), qy - (ay + t_b * abby), qz - (az + t_b * abbz)
    d2_b = dbx * dbx + dby * dby + dbz * dbz

    use_b = d2_b < d2_f
    return (
        jnp.where(use_b, dbx, dfx),
        jnp.where(use_b, dby, dfy),
        jnp.where(use_b, dbz, dfz),
        jnp.where(use_b, t_b, t_f),
        jnp.where(use_b, p_b, p_f),
    )


def sym_mats_b(nfp, s_b):
    nfp_f = jnp.asarray(nfp, jnp.float32)
    s_idx = jnp.arange(s_b, dtype=jnp.int32)
    mask_s = s_idx < (2 * nfp)
    ang = jnp.where(s_idx % 2 == 0, s_idx // 2, (s_idx + 1) // 2) * (2.0 * jnp.pi / nfp_f)
    ca, sa = jnp.cos(ang), jnp.sin(ang)
    is_refl = (s_idx % 2 == 1)
    R = jnp.zeros((s_b, 3, 3), jnp.float32)
    R = R.at[:, 0, 0].set(ca).at[:, 0, 1].set(jnp.where(is_refl, sa, -sa))
    R = R.at[:, 1, 0].set(sa).at[:, 1, 1].set(jnp.where(is_refl, -ca, ca))
    R = R.at[:, 2, 2].set(jnp.where(is_refl, -1.0, 1.0))
    return R, jnp.where(is_refl, -1.0, 1.0), mask_s


def chol_factor_inv(M):
    """Exact recursive BLAS-3 Cholesky inverse L^{-1} (zero ONNX Loop/ScatterND)."""
    n = M.shape[0]
    if n == 1:
        return jnp.float32(1.0) / jnp.sqrt(jnp.maximum(M, jnp.float32(1e-8)))
    if n == 2:
        l00 = jnp.sqrt(jnp.maximum(M[0, 0], jnp.float32(1e-8)))
        i00 = jnp.float32(1.0) / l00
        l10 = M[1, 0] * i00
        l11 = jnp.sqrt(jnp.maximum(M[1, 1] - l10 * l10, jnp.float32(1e-8)))
        i11 = jnp.float32(1.0) / l11
        z = jnp.zeros_like(l00)
        return jnp.stack([jnp.stack([i00, z]), jnp.stack([-l10 * i00 * i11, i11])])
    m = n // 2
    I11 = chol_factor_inv(M[:m, :m])
    L21 = M[m:, :m] @ I11.T
    S = M[m:, m:] - L21 @ L21.T
    I22 = chol_factor_inv(S)
    B = -(I22 @ L21) @ I11
    z_top = jnp.zeros((m, n - m), M.dtype)
    return jnp.concatenate([
        jnp.concatenate([I11, z_top], axis=1),
        jnp.concatenate([B, I22], axis=1),
    ], axis=0)


def chol_factor_inv_eq(A):
    """Symmetrically Jacobi-equilibrated Cholesky inverse factor (scale-invariant conditioning)."""
    inv_d = jax.lax.rsqrt(jnp.maximum(jnp.diag(A), jnp.float32(1e-8)))
    A_eq = (inv_d[:, None] * A) * inv_d[None, :]
    Linv_eq = chol_factor_inv(A_eq)
    return Linv_eq, inv_d


def chol_solve_eq(Linv_eq, inv_d, b):
    return inv_d * (Linv_eq.T @ (Linv_eq @ (inv_d * b)))


def _effective_geom_reqs(reqs):
    """Smooth absolute clearance floor for ultra-small req_cp/req_cc (< 0.28).

    M=9,N=10 DESC equilibrium surfaces can bulge up to ~0.14-0.16*a beyond the (5,9) input boundary.
    Strictly 0.0 when req >= 0.28 (zero perturbation on medium/tight strata).
    """
    cp_bulge = jnp.float32(0.22) * jnp.clip((jnp.float32(0.28) - reqs[1]) / jnp.float32(0.23), 0.0, 1.0)
    cc_bulge = jnp.float32(0.05) * jnp.clip((jnp.float32(0.28) - reqs[0]) / jnp.float32(0.23), 0.0, 1.0)
    cc_eff = jnp.maximum(reqs[0], jnp.float32(1e-3)) + cc_bulge
    cp_eff = jnp.maximum(reqs[1], jnp.float32(1e-3)) + cp_bulge
    return cc_eff, cp_eff


def _biotsavart_prep_var(cm, ci, B_bs, dB_bs_dt, sym_ctx, s_b, n_b, P_bs):
    """Shared Biot-Savart coil source prep for SGEMM forward and SO(3) Jacobian."""
    R_sym, s_sign, _, _, valid_sc = sym_ctx
    M_bs = s_b * n_b * P_bs
    c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
    dc0x, dc0y, dc0z = cm[:, 0, :] @ dB_bs_dt, cm[:, 1, :] @ dB_bs_dt, cm[:, 2, :] @ dB_bs_dt
    px = R_sym[:, 0, 0, None, None] * c0x + R_sym[:, 0, 1, None, None] * c0y
    py = R_sym[:, 1, 0, None, None] * c0x + R_sym[:, 1, 1, None, None] * c0y
    pz = R_sym[:, 2, 2, None, None] * c0z
    dlx = R_sym[:, 0, 0, None, None] * dc0x + R_sym[:, 0, 1, None, None] * dc0y
    dly = R_sym[:, 1, 0, None, None] * dc0x + R_sym[:, 1, 1, None, None] * dc0y
    dlz = R_sym[:, 2, 2, None, None] * dc0z
    I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

    pxf, pyf, pzf = px.reshape(M_bs), py.reshape(M_bs), pz.reshape(M_bs)
    dlxf, dlyf, dlzf = dlx.reshape(M_bs), dly.reshape(M_bs), dlz.reshape(M_bs)
    all_I = jnp.broadcast_to(I_sc, (s_b, n_b, P_bs)).reshape(1, M_bs)
    P_mat = jnp.stack([pxf, pyf, pzf], axis=0)  # (3, M_bs)
    p2 = (pxf * pxf + pyf * pyf + pzf * pzf)[None, :]
    Q = jnp.stack([
        dlxf, dlyf, dlzf,
        dlyf * pzf - dlzf * pyf,
        dlzf * pxf - dlxf * pzf,
        dlxf * pyf - dlyf * pxf,
    ], axis=1)  # (M_bs, 6)
    return c0x, c0y, c0z, dc0x, dc0y, dc0z, all_I, P_mat, p2, Q


def _biotsavart_eval_surf(P_mat, p2, all_I, Q, surf_geom):
    """Exact BLAS-3 SGEMM Biot-Savart evaluation on a surface grid."""
    sx1, sy1, sz1, nx, ny, nz, neg_S_pts = surf_geom[3], surf_geom[4], surf_geom[5], surf_geom[6], surf_geom[7], surf_geom[8], surf_geom[9]
    neg2_S = jnp.float32(2.0) * neg_S_pts
    s2 = (sx1 * sx1 + sy1 * sy1 + sz1 * sz1)[:, None]
    d2 = jnp.maximum(s2 + p2 + neg2_S @ P_mat, jnp.float32(1e-8))
    r_inv = jax.lax.rsqrt(d2)
    ww = all_I * (r_inv * r_inv * r_inv)
    UV = ww @ Q
    Bx = sz1 * UV[:, 1] - sy1 * UV[:, 2] - UV[:, 3]
    By = sx1 * UV[:, 2] - sz1 * UV[:, 0] - UV[:, 4]
    Bz = sy1 * UV[:, 0] - sx1 * UV[:, 1] - UV[:, 5]
    B2 = Bx * Bx + By * By + Bz * Bz + jnp.float32(1e-12)
    inv_B = jax.lax.rsqrt(B2)
    Bn = Bx * nx + By * ny + Bz * nz
    fe = Bn * inv_B
    return fe, Bx, By, Bz, B2, inv_B, Bn


def _so3_fe_jac_rows_var(
    sx_r, sy_r, sz_r, nx_r, ny_r, nz_r,
    Bx_r, By_r, Bz_r, B2_r, inv_B_r, Bn_r,
    P_mat, p2, all_I, Q, c0xf, c0yf, c0zf, dc0xf, dc0yf, dc0zf,
    B_bs_T, dB_bs_dt_T, sym_ctx, s_b, n_b, P_bs, dr_scale,
):
    """Exact SO(3)-equivariant weighted Biot-Savart Jacobian J_fe_w (R, n_b*46) on R selected rows.

    Every stellarator-symmetry transform R_sym[s] (rotation or 180-deg flip) has det(R_sym[s]) = +1,
    so R_sym[s] in SO(3) and cross-product contraction holds identically for all nfp.
    Recomputes r_inv only on the R selected rows (~0.2ms) to avoid giant (S, M_bs) gathers.
    """
    R_sym, s_sign, _, mask_c, valid_sc = sym_ctx
    R = sx_r.shape[0]
    K_bs = n_b * P_bs

    neg2_S_r = jnp.float32(-2.0) * jnp.concatenate([sx_r, sy_r, sz_r], axis=1)  # (R, 3)
    s2_r = sx_r * sx_r + sy_r * sy_r + sz_r * sz_r  # (R, 1)
    d2_r = jnp.maximum(s2_r + p2 + neg2_S_r @ P_mat, jnp.float32(1e-8))
    r_inv_r = jax.lax.rsqrt(d2_r)
    r2_inv_r = r_inv_r * r_inv_r
    inv_r3_r = r_inv_r * r2_inv_r
    ww_r = all_I * inv_r3_r  # strictly 0 where valid_sc == False

    c_b = Bn_r * inv_B_r / B2_r
    ux = (nx_r * inv_B_r - c_b * Bx_r) * dr_scale
    uy = (ny_r * inv_B_r - c_b * By_r) * dr_scale
    uz = (nz_r * inv_B_r - c_b * Bz_r) * dr_scale
    su_x, su_y, su_z = sy_r * uz - sz_r * uy, sz_r * ux - sx_r * uz, sx_r * uy - sy_r * ux
    U_mat = jnp.concatenate([su_x, su_y, su_z, -ux, -uy, -uz], axis=1)  # (R, 6)
    ucr = U_mat @ Q.T  # (R, M_bs)
    J_ci = jnp.sum(
        (ucr * inv_r3_r).reshape(R, s_b, n_b, P_bs)
        * (s_sign[None, :, None, None] * valid_sc[None, :, :, :].astype(jnp.float32)),
        axis=(1, 3),
    ) * jnp.float32(1e5)

    R00, R10, R01, R11, R22 = R_sym[:, 0, 0], R_sym[:, 1, 0], R_sym[:, 0, 1], R_sym[:, 1, 1], R_sym[:, 2, 2]
    R_MAT5 = jnp.stack([R00, R10, R01, R11, R22], axis=0)  # (5, s_b)
    R_MAT6 = jnp.stack([jnp.ones(s_b, jnp.float32), R00, R10, R01, R11, R22], axis=0)  # (6, s_b)

    cw = (jnp.float32(3.0) * ucr * r2_inv_r) * ww_r
    W5 = jnp.matmul(R_MAT5[None, :, :], ww_r.reshape(R, s_b, K_bs))
    C6 = jnp.matmul(R_MAT6[None, :, :], cw.reshape(R, s_b, K_bs))
    W00, W10, W01, W11, W22 = W5[:, 0], W5[:, 1], W5[:, 2], W5[:, 3], W5[:, 4]
    Csum, C00, C10, C01, C11, C22 = C6[:, 0], C6[:, 1], C6[:, 2], C6[:, 3], C6[:, 4], C6[:, 5]

    qx, qy, qz = ux * W00 + uy * W10, ux * W01 + uy * W11, uz * W22
    fp_x = (sx_r * C00 + sy_r * C10 - c0xf * Csum - (qy * dc0zf - qz * dc0yf)).reshape(R, n_b, P_bs)
    fp_y = (sx_r * C01 + sy_r * C11 - c0yf * Csum - (qz * dc0xf - qx * dc0zf)).reshape(R, n_b, P_bs)
    fp_z = (sz_r * C22 - c0zf * Csum - (qx * dc0yf - qy * dc0xf)).reshape(R, n_b, P_bs)

    fl_x = (su_x * W00 + su_y * W10 + (qy * c0zf - qz * c0yf)).reshape(R, n_b, P_bs)
    fl_y = (su_x * W01 + su_y * W11 + (qz * c0xf - qx * c0zf)).reshape(R, n_b, P_bs)
    fl_z = (su_z * W22 + (qx * c0yf - qy * c0xf)).reshape(R, n_b, P_bs)

    fp_2d = jnp.stack([fp_x, fp_y, fp_z], axis=2).reshape(R * n_b * 3, P_bs)
    fl_2d = jnp.stack([fl_x, fl_y, fl_z], axis=2).reshape(R * n_b * 3, P_bs)
    J_cm = (fp_2d @ B_bs_T + fl_2d @ dB_bs_dt_T).reshape(R, n_b, 3, 15) * mask_c[None, :, None, None].astype(jnp.float32)
    return jnp.concatenate([J_cm.reshape(R, n_b * 45), J_ci], axis=-1)


def closest_cp_cc_top1(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, same_c0, c_i_idx, half_s2=None):
    """Exact full-resolution BLAS-SGEMM nearest-coil-point search for cp (optionally bidir) and Top-1 cc."""
    N_C0 = n_b * P_cc
    M_cc = s_b * N_C0
    apx_1, apy_1, apz_1 = apx.reshape(M_cc), apy.reshape(M_cc), apz.reshape(M_cc)
    v_cc_1 = jnp.broadcast_to(valid_sc, (s_b, n_b, P_cc)).reshape(M_cc)
    ax_v = jnp.where(v_cc_1, apx_1, jnp.float32(0.0))
    ay_v = jnp.where(v_cc_1, apy_1, jnp.float32(0.0))
    az_v = jnp.where(v_cc_1, apz_1, jnp.float32(0.0))
    A_pts_T = jnp.stack([ax_v, ay_v, az_v], axis=0)
    half_a2 = jnp.where(v_cc_1, jnp.float32(0.5) * (ax_v * ax_v + ay_v * ay_v + az_v * az_v), jnp.float32(1e9))

    S_dot_A = neg_S_pts @ A_pts_T
    idx_cp = jnp.argmin(S_dot_A + half_a2[None, :], axis=1)
    idx_s_for_c = jnp.argmin(S_dot_A[:, :N_C0] + half_s2[:, None], axis=0) if half_s2 is not None else None

    c0x_1, c0y_1, c0z_1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0_pts = jnp.stack([-c0x_1, -c0y_1, -c0z_1], axis=1)

    s0_scores = neg_C0_pts @ A_pts_T[:, :N_C0] + half_a2[None, :N_C0]
    s0_masked = jnp.where(same_c0, jnp.float32(1e9), s0_scores.reshape(n_b, P_cc, n_b, P_cc)).reshape(N_C0, N_C0)
    idx_0 = jnp.argmin(s0_masked, axis=1)
    val_0 = jnp.where(
        (idx_0 // P_cc) == c_i_idx,
        jnp.float32(1e9),
        half_a2[idx_0] - (c0x_1 * ax_v[idx_0] + c0y_1 * ay_v[idx_0] + c0z_1 * az_v[idx_0]),
    )

    sr_scores = neg_C0_pts @ A_pts_T[:, N_C0:] + half_a2[None, N_C0:]
    idx_r = jnp.argmin(sr_scores, axis=1)
    idx_r_full = idx_r + jnp.int32(N_C0)
    val_r = half_a2[idx_r_full] - (c0x_1 * ax_v[idx_r_full] + c0y_1 * ay_v[idx_r_full] + c0z_1 * az_v[idx_r_full])

    idx_j = jnp.where(val_0 < val_r, idx_0, idx_r_full)
    if half_s2 is not None:
        return idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1, idx_s_for_c
    return idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1


def closest_cp_cc_top2(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off):
    """Exact BLAS-SGEMM nearest-coil search for cp and Top-2 distinct non-self coils for cc."""
    N_C0 = n_b * P_cc
    S_C = s_b * n_b
    M_cc = S_C * P_cc
    apx_1, apy_1, apz_1 = apx.reshape(M_cc), apy.reshape(M_cc), apz.reshape(M_cc)
    v_sc_1 = valid_sc.reshape(S_C)
    v_cc_1 = jnp.broadcast_to(valid_sc, (s_b, n_b, P_cc)).reshape(M_cc)
    ax_v = jnp.where(v_cc_1, apx_1, jnp.float32(0.0))
    ay_v = jnp.where(v_cc_1, apy_1, jnp.float32(0.0))
    az_v = jnp.where(v_cc_1, apz_1, jnp.float32(0.0))
    A_pts_T = jnp.stack([ax_v, ay_v, az_v], axis=0)
    half_a2 = jnp.where(v_cc_1, jnp.float32(0.5) * (ax_v * ax_v + ay_v * ay_v + az_v * az_v), jnp.float32(1e9))

    idx_cp = jnp.argmin(neg_S_pts @ A_pts_T + half_a2[None, :], axis=1)

    c0x_1, c0y_1, c0z_1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0_pts = jnp.stack([-c0x_1, -c0y_1, -c0z_1], axis=1)

    scores_3d = (neg_C0_pts @ A_pts_T + half_a2[None, :]).reshape(N_C0, S_C, P_cc)
    p_pc_1d = jnp.argmin(scores_3d, axis=2).reshape(N_C0 * S_C)
    s_pc = jnp.min(scores_3d, axis=2)

    valid_sc_pair = v_sc_1[None, :] & (sc_ids != c_i_idx[:, None])
    s_pc_v = jnp.where(valid_sc_pair, s_pc, jnp.float32(1e9))
    sc1 = jnp.argmin(s_pc_v, axis=1)
    s_pc2 = jnp.where(sc_ids == sc1[:, None], jnp.float32(1e9), s_pc_v)
    sc2 = jnp.argmin(s_pc2, axis=1)

    valid_sc_pair_1d = valid_sc_pair.reshape(N_C0 * S_C)
    ok1 = valid_sc_pair_1d[row_sc_off + sc1]
    ok2 = valid_sc_pair_1d[row_sc_off + sc2] & (sc2 != sc1)
    p1 = p_pc_1d[row_sc_off + sc1]
    p2 = p_pc_1d[row_sc_off + sc2]
    return idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1


def closest_cp_cc_top2_c2f(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off, stride=4):
    """2-stage Top-2-coil coarse-to-fine nearest-neighbor search for cp & Top-2 distinct coils cc."""
    if stride <= 1:
        return closest_cp_cc_top2(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off)
    P_c = P_cc // stride
    N_C0 = n_b * P_cc
    S_C = s_b * n_b
    M_cc = S_C * P_cc
    M_c = S_C * P_c
    S = neg_S_pts.shape[0]

    apx_sc, apy_sc, apz_sc = apx.reshape(S_C, P_cc), apy.reshape(S_C, P_cc), apz.reshape(S_C, P_cc)
    apx_1, apy_1, apz_1 = apx_sc.reshape(M_cc), apy_sc.reshape(M_cc), apz_sc.reshape(M_cc)
    v_sc_1 = valid_sc.reshape(S_C)
    v_c_1 = jnp.broadcast_to(v_sc_1[:, None], (S_C, P_c)).reshape(M_c)

    apx_c = jnp.where(v_c_1, apx_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    apy_c = jnp.where(v_c_1, apy_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    apz_c = jnp.where(v_c_1, apz_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    Ac_T = jnp.stack([apx_c, apy_c, apz_c], axis=0)  # (3, M_c)
    ha2_c = jnp.where(v_c_1, jnp.float32(0.5) * (apx_c * apx_c + apy_c * apy_c + apz_c * apz_c), jnp.float32(1e9))

    half_w = stride - 1
    offs = jnp.arange(-half_w, half_w + 1, dtype=jnp.int32)  # (W,)
    W = offs.shape[0]

    # cp: coarse (S, S_C, P_c) -> Top-2 valid coils x W fine points
    sc_cp = (neg_S_pts @ Ac_T + ha2_c[None, :]).reshape(S, S_C, P_c)
    q_cp_pc = jnp.argmin(sc_cp, axis=-1)  # (S, S_C)
    d_cp_pc = jnp.where(v_sc_1[None, :], jnp.min(sc_cp, axis=-1), jnp.float32(1e9))
    _, c_cp_top2 = jax.lax.top_k(-d_cp_pc, 2)  # (S, 2)
    q_cp_top2 = jnp.take_along_axis(q_cp_pc, c_cp_top2, axis=-1)  # (S, 2)
    cp_coils = jnp.repeat(c_cp_top2, W, axis=1)  # (S, 2*W)
    cp_qs = (((q_cp_top2 * stride)[:, :, None] + offs[None, None, :]) % P_cc).reshape(S, 2 * W)
    cx_f, cy_f, cz_f = apx_sc[cp_coils, cp_qs], apy_sc[cp_coils, cp_qs], apz_sc[cp_coils, cp_qs]
    d2_cp = (cx_f + neg_S_pts[:, 0:1]) ** 2 + (cy_f + neg_S_pts[:, 1:2]) ** 2 + (cz_f + neg_S_pts[:, 2:3]) ** 2
    d2_cp = jnp.where(v_sc_1[cp_coils], d2_cp, jnp.float32(1e9))
    best_cp = jnp.argmin(d2_cp, axis=1)
    best_c_cp = jnp.take_along_axis(cp_coils, best_cp[:, None], axis=1)[:, 0]
    best_q_cp = jnp.take_along_axis(cp_qs, best_cp[:, None], axis=1)[:, 0]
    idx_cp = best_c_cp * P_cc + best_q_cp

    # cc: coarse (N_C0, S_C, P_c) -> Top-2 distinct valid non-self coils + local W fine refinement per coil
    c0x_1, c0y_1, c0z_1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0 = jnp.stack([-c0x_1, -c0y_1, -c0z_1], axis=1)
    sc_cc = (neg_C0 @ Ac_T + ha2_c[None, :]).reshape(N_C0, S_C, P_c)
    q_cc_pc = jnp.argmin(sc_cc, axis=-1)  # (N_C0, S_C)
    s_pc = jnp.min(sc_cc, axis=-1)  # (N_C0, S_C)

    valid_sc_pair = v_sc_1[None, :] & (sc_ids != c_i_idx[:, None])
    s_pc_v = jnp.where(valid_sc_pair, s_pc, jnp.float32(1e9))
    sc1 = jnp.argmin(s_pc_v, axis=1)
    s_pc2 = jnp.where(sc_ids == sc1[:, None], jnp.float32(1e9), s_pc_v)
    sc2 = jnp.argmin(s_pc2, axis=1)

    valid_sc_pair_1d = valid_sc_pair.reshape(N_C0 * S_C)
    ok1 = valid_sc_pair_1d[row_sc_off + sc1]
    ok2 = valid_sc_pair_1d[row_sc_off + sc2] & (sc2 != sc1)
    q_cc_1d = q_cc_pc.reshape(N_C0 * S_C)
    q1_c = q_cc_1d[row_sc_off + sc1]
    q2_c = q_cc_1d[row_sc_off + sc2]

    def _refine_coil(sc_j, q_c):
        qs = (q_c[:, None] * stride + offs[None, :]) % P_cc  # (N_C0, W)
        ax_f = apx_sc[sc_j[:, None], qs]
        ay_f = apy_sc[sc_j[:, None], qs]
        az_f = apz_sc[sc_j[:, None], qs]
        d2 = (ax_f - c0x_1[:, None]) ** 2 + (ay_f - c0y_1[:, None]) ** 2 + (az_f - c0z_1[:, None]) ** 2
        best = jnp.argmin(d2, axis=1)
        return jnp.take_along_axis(qs, best[:, None], axis=1)[:, 0]

    p1 = _refine_coil(sc1, q1_c)
    p2 = _refine_coil(sc2, q2_c)
    return idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1


def metrics_to_viol4_var(min_cc, min_cp, max_cv, max_fe, min_spd_rat, reqs):
    cc_eff, cp_eff = _effective_geom_reqs(reqs)
    cusp_viol = jax.nn.relu(jnp.float32(0.18) - min_spd_rat) * jnp.float32(5.0)
    v_cv = jnp.maximum(jnp.maximum(0.0, max_cv - reqs[2] * 0.90) / reqs[2], cusp_viol)
    return jnp.array([
        jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3],
        jnp.maximum(0.0, cc_eff * 1.08 - min_cc) / cc_eff,
        jnp.maximum(0.0, cp_eff * 1.09 - min_cp) / cp_eff,
        v_cv,
    ])


def metrics_ok_x0_var(min_cc, min_cp, max_cv, max_fe, min_spd_rat, reqs):
    cc_eff, cp_eff = _effective_geom_reqs(reqs)
    return (
        (min_cc >= cc_eff * 1.02)
        & (min_cp >= cp_eff * 1.02)
        & (max_cv <= reqs[2] * 0.97)
        & (max_fe <= reqs[3] * 0.91)
        & (min_spd_rat >= jnp.float32(0.20))
    )


def closest_cp_cc_top1_c2f(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off, half_s2, stride=4):
    """Fast 2-stage Top-2-coil c2f nearest-neighbor search for high-res eval_cc_cp (bidir cp + Top-1 cc)."""
    if stride <= 1:
        same_c0 = jnp.arange(n_b)[:, None, None, None] == jnp.arange(n_b)[None, None, :, None]
        return closest_cp_cc_top1(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, same_c0, c_i_idx, half_s2=half_s2)
    P_c = P_cc // stride
    N_C0 = n_b * P_cc
    S_C = s_b * n_b
    M_cc = S_C * P_cc
    M_c = S_C * P_c
    S = neg_S_pts.shape[0]

    apx_sc, apy_sc, apz_sc = apx.reshape(S_C, P_cc), apy.reshape(S_C, P_cc), apz.reshape(S_C, P_cc)
    apx_1, apy_1, apz_1 = apx_sc.reshape(M_cc), apy_sc.reshape(M_cc), apz_sc.reshape(M_cc)
    v_sc_1 = valid_sc.reshape(S_C)
    v_c_1 = jnp.broadcast_to(v_sc_1[:, None], (S_C, P_c)).reshape(M_c)

    apx_c = jnp.where(v_c_1, apx_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    apy_c = jnp.where(v_c_1, apy_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    apz_c = jnp.where(v_c_1, apz_sc[:, ::stride].reshape(M_c), jnp.float32(0.0))
    Ac_T = jnp.stack([apx_c, apy_c, apz_c], axis=0)
    ha2_c = jnp.where(v_c_1, jnp.float32(0.5) * (apx_c * apx_c + apy_c * apy_c + apz_c * apz_c), jnp.float32(1e9))

    half_w = stride - 1
    offs = jnp.arange(-half_w, half_w + 1, dtype=jnp.int32)
    W = offs.shape[0]

    # cp s->c: Top-2 valid coils x W fine points
    sc_cp = (neg_S_pts @ Ac_T + ha2_c[None, :]).reshape(S, S_C, P_c)
    q_cp_pc = jnp.argmin(sc_cp, axis=-1)
    d_cp_pc = jnp.where(v_sc_1[None, :], jnp.min(sc_cp, axis=-1), jnp.float32(1e9))
    _, c_cp_top2 = jax.lax.top_k(-d_cp_pc, 2)
    q_cp_top2 = jnp.take_along_axis(q_cp_pc, c_cp_top2, axis=-1)
    cp_coils = jnp.repeat(c_cp_top2, W, axis=1)
    cp_qs = (((q_cp_top2 * stride)[:, :, None] + offs[None, None, :]) % P_cc).reshape(S, 2 * W)
    cx_f, cy_f, cz_f = apx_sc[cp_coils, cp_qs], apy_sc[cp_coils, cp_qs], apz_sc[cp_coils, cp_qs]
    d2_cp = (cx_f + neg_S_pts[:, 0:1]) ** 2 + (cy_f + neg_S_pts[:, 1:2]) ** 2 + (cz_f + neg_S_pts[:, 2:3]) ** 2
    d2_cp = jnp.where(v_sc_1[cp_coils], d2_cp, jnp.float32(1e9))
    best_cp = jnp.argmin(d2_cp, axis=1)
    idx_cp = jnp.take_along_axis(cp_coils, best_cp[:, None], axis=1)[:, 0] * P_cc + jnp.take_along_axis(cp_qs, best_cp[:, None], axis=1)[:, 0]

    # cp c->s: exact primary coil points to surface (~0.2ms)
    c0x_1, c0y_1, c0z_1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    C0_T = jnp.stack([c0x_1, c0y_1, c0z_1], axis=0)
    idx_s_for_c = jnp.argmin(neg_S_pts @ C0_T + half_s2[:, None], axis=0)

    # cc: Top-2 distinct valid non-self coils x W fine points -> exact nearest vertex idx_j
    neg_C0 = jnp.stack([-c0x_1, -c0y_1, -c0z_1], axis=1)
    sc_cc = (neg_C0 @ Ac_T + ha2_c[None, :]).reshape(N_C0, S_C, P_c)
    q_cc_pc = jnp.argmin(sc_cc, axis=-1)
    valid_sc_pair = v_sc_1[None, :] & (sc_ids != c_i_idx[:, None])
    d_cc_pc = jnp.where(valid_sc_pair, jnp.min(sc_cc, axis=-1), jnp.float32(1e9))
    _, c_cc_top2 = jax.lax.top_k(-d_cc_pc, 2)  # (N_C0, 2)
    q_cc_top2 = jnp.take_along_axis(q_cc_pc, c_cc_top2, axis=-1)
    cc_coils = jnp.repeat(c_cc_top2, W, axis=1)
    cc_qs = (((q_cc_top2 * stride)[:, :, None] + offs[None, None, :]) % P_cc).reshape(N_C0, 2 * W)
    ax_f, ay_f, az_f = apx_sc[cc_coils, cc_qs], apy_sc[cc_coils, cc_qs], apz_sc[cc_coils, cc_qs]
    d2_cc = (ax_f - c0x_1[:, None]) ** 2 + (ay_f - c0y_1[:, None]) ** 2 + (az_f - c0z_1[:, None]) ** 2
    valid_cand = v_sc_1[cc_coils] & (cc_coils != c_i_idx[:, None])
    d2_cc = jnp.where(valid_cand, d2_cc, jnp.float32(1e9))
    best_cc = jnp.argmin(d2_cc, axis=1)
    idx_j = jnp.take_along_axis(cc_coils, best_cc[:, None], axis=1)[:, 0] * P_cc + jnp.take_along_axis(cc_qs, best_cc[:, None], axis=1)[:, 0]
    return idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1, idx_s_for_c


def make_metrics_checker_b(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv, c2f_stride=1):
    """Exact full-resolution metrics evaluator (primal+dual SGEMM BS, bidir cp, midpoint bidir cc, dense cv + cusp)."""
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    dB_bs_dt = dB_bs * dt_bs
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    S_C = s_b * n_b
    N_C0 = n_b * P_cc
    c_i_idx = jnp.repeat(jnp.arange(n_b, dtype=jnp.int32), P_cc)
    sc_ids = jnp.arange(S_C, dtype=jnp.int32)[None, :]
    row_sc_off = jnp.arange(N_C0, dtype=jnp.int32) * S_C
    nxt_p = (jnp.arange(P_cc, dtype=jnp.int32) + 1) % P_cc

    def eval_cc_cp(x, mr_unit, surf_geom, sym_ctx):
        cm = x[:n_b * 45].reshape(n_b, 3, 15)
        (
            _, _, _, sx1, sy1, sz1, _, _, _, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = surf_geom
        R_sym, _, _, mask_c, valid_sc = sym_ctx
        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        half_s2 = jnp.float32(0.5) * (sx1 * sx1 + sy1 * sy1 + sz1 * sz1)
        idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1, idx_sc = closest_cp_cc_top1_c2f(
            cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off, half_s2, stride=c2f_stride
        )
        cpx_v, cpy_v, cpz_v = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx_v, spy_v, spz_v = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_v, cpy_v, cpz_v
        )
        d2_cp_s2c = jnp.min((spx_v - cpx_v) ** 2 + (spy_v - cpy_v) ** 2 + (spz_v - cpz_v) ** 2)
        spx_c, spy_c, spz_c = _surf_cell_proj(
            sx1[idx_sc], sy1[idx_sc], sz1[idx_sc],
            ethx[idx_sc], ethy[idx_sc], ethz[idx_sc],
            ezex[idx_sc], ezey[idx_sc], ezez[idx_sc],
            dtx[idx_sc], dty[idx_sc], dtz[idx_sc],
            dzx[idx_sc], dzy[idx_sc], dzz[idx_sc],
            dth_max, dze_max, c0x_1, c0y_1, c0z_1,
        )
        mask_c_rep = jnp.repeat(mask_c, P_cc)
        d2_cp_c2s = jnp.min(jnp.where(mask_c_rep, (spx_c - c0x_1) ** 2 + (spy_c - c0y_1) ** 2 + (spz_c - c0z_1) ** 2, jnp.float32(1e6)))
        min_cp = jnp.sqrt(jnp.minimum(d2_cp_s2c, d2_cp_c2s) + 1e-8) / mr_unit

        # Vertex + edge-midpoint bidirectional segment projection (effective resolution 2*P_cc = 448 > DESC 401!)
        p_j = idx_j % P_cc
        base_j = idx_j - p_j
        dx_cc, dy_cc, dz_cc, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, base_j, p_j, P_cc)
        d2_vert = dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc

        mid_x = (jnp.float32(0.5) * (cc0x + cc0x[:, nxt_p])).reshape(N_C0)
        mid_y = (jnp.float32(0.5) * (cc0y + cc0y[:, nxt_p])).reshape(N_C0)
        mid_z = (jnp.float32(0.5) * (cc0z + cc0z[:, nxt_p])).reshape(N_C0)
        dx_m1, dy_m1, dz_m1, _, _ = _seg_proj_bidir_1d(mid_x, mid_y, mid_z, apx_1, apy_1, apz_1, base_j, p_j, P_cc)
        d2_m1 = dx_m1 * dx_m1 + dy_m1 * dy_m1 + dz_m1 * dz_m1
        idx_j_n = idx_j.reshape(n_b, P_cc)[:, nxt_p].reshape(N_C0)
        p_jn = idx_j_n % P_cc
        base_jn = idx_j_n - p_jn
        dx_m2, dy_m2, dz_m2, _, _ = _seg_proj_bidir_1d(mid_x, mid_y, mid_z, apx_1, apy_1, apz_1, base_jn, p_jn, P_cc)
        d2_m2 = dx_m2 * dx_m2 + dy_m2 * dy_m2 + dz_m2 * dz_m2
        d2_cc_all = jnp.minimum(d2_vert, jnp.minimum(d2_m1, d2_m2))
        min_cc = jnp.sqrt(jnp.min(jnp.where(mask_c_rep, d2_cc_all, jnp.float32(1e6))) + 1e-8) / mr_unit
        return min_cc, min_cp

    def eval_metrics(x, mr_unit, surf_geom, sym_ctx, surf_dual=None):
        cm = x[:n_b * 45].reshape(n_b, 3, 15)
        ci = x[n_b * 45:] * jnp.float32(1e5)
        mask_c = sym_ctx[3]
        min_cc, min_cp = eval_cc_cp(x, mr_unit, surf_geom, sym_ctx)

        _, _, _, _, _, _, all_I, P_mat, p2, Q = _biotsavart_prep_var(cm, ci, B_bs, dB_bs_dt, sym_ctx, s_b, n_b, P_bs)
        fe_p, *_ = _biotsavart_eval_surf(P_mat, p2, all_I, Q, surf_geom)
        max_fe = jnp.max(jnp.abs(fe_p))
        if surf_dual is not None:
            fe_d, *_ = _biotsavart_eval_surf(P_mat, p2, all_I, Q, surf_dual)
            max_fe = jnp.maximum(max_fe, jnp.max(jnp.abs(fe_d)))

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        ddcx, ddcy, ddcz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cx_n, cy_n, cz_n = dcy * ddcz - dcz * ddcy, dcz * ddcx - dcx * ddcz, dcx * ddcy - dcy * ddcx
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-12
        spd = jnp.sqrt(spd2)
        curv = jnp.where(mask_c[:, None], jnp.sqrt(cx_n * cx_n + cy_n * cy_n + cz_n * cz_n + 1e-12) / (spd2 * spd), 0.0) * mr_unit
        max_cv = jnp.max(curv)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + jnp.float32(1e-6)
        min_spd_rat = jnp.min(jnp.where(mask_c[:, None], spd / mean_spd, jnp.float32(1.0)))
        return min_cc, min_cp, max_cv, max_fe, min_spd_rat

    return eval_metrics, eval_cc_cp


def make_viol4_b(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv):
    """Backwards-compatible viol4 wrapper for teacher/distillation scripts."""
    eval_m, _ = make_metrics_checker_b(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv)

    def viol4(x, reqs, mr_unit, surf_geom, sym_ctx, surf_dual=None):
        min_cc, min_cp, max_cv, max_fe, min_spd_rat = eval_m(x, mr_unit, surf_geom, sym_ctx, surf_dual=surf_dual)
        return metrics_to_viol4_var(min_cc, min_cp, max_cv, max_fe, min_spd_rat, reqs)

    return viol4


def smooth_circ_init_var(b_rcos, b_zsin, reqs, mr_unit, nfp, ncoils, d_mult=1.25):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    nfp_f = jnp.asarray(nfp, jnp.float32); nc_f = jnp.asarray(ncoils, jnp.float32)
    th = jnp.linspace(0.0, 2.0 * np.pi, 32, endpoint=False, dtype=jnp.float32)
    ze = (jnp.arange(N_MAX, dtype=jnp.float32) + 0.5) * jnp.pi / (nfp_f * nc_f)
    nze = ze * nfp_f
    ms = jnp.arange(5, dtype=jnp.float32)[:, None]; ns = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
    ang = ms[:, :, None, None] * th[None, None, None, :] - ns[:, :, None, None] * nze[None, None, :, None]
    R_p = jnp.sum(rc_n.reshape(5, 9, 1, 1) * jnp.cos(ang), axis=(0, 1))
    Z_p = jnp.sum(zs_n.reshape(5, 9, 1, 1) * jnp.sin(ang), axis=(0, 1))
    Rc = jnp.mean(R_p, axis=1, keepdims=True); Zc = jnp.mean(Z_p, axis=1, keepdims=True)
    r_max = jnp.max(jnp.sqrt((R_p - Rc)**2 + (Z_p - Zc)**2 + 1e-8), axis=1, keepdims=True)
    _, cp_eff = _effective_geom_reqs(reqs)
    r_coil = r_max + jnp.float32(d_mult) * cp_eff * mr_unit
    Ro = Rc + r_coil * jnp.cos(th[None, :]); Zo = Zc + r_coil * jnp.sin(th[None, :])
    Xo, Yo = Ro * jnp.cos(ze[:, None]), Ro * jnp.sin(ze[:, None])
    B32, _, _, _ = coil_basis(32)
    w_proj = jnp.concatenate([jnp.full(7, 2.0 / 32.0, jnp.float32), jnp.array([1.0 / 32.0], jnp.float32), jnp.full(7, 2.0 / 32.0, jnp.float32)])
    cm = jnp.stack([(Xo @ B32.T) * w_proj[None, :], (Yo @ B32.T) * w_proj[None, :], (Zo @ B32.T) * w_proj[None, :]], axis=1)
    cu = jnp.full((N_MAX,), 3.0, jnp.float32)
    return jnp.concatenate([cm.reshape(N_MAX * 45), cu]).astype(jnp.float32)


def smooth_conformal_init_var(b_rcos, b_zsin, reqs, mr_unit, nfp, ncoils, d_mult=1.28):
    """Low-mode conformal outward-normal offset coil init maximizing inboard coil-to-coil room."""
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    nfp_f = jnp.asarray(nfp, jnp.float32); nc_f = jnp.asarray(ncoils, jnp.float32)
    th = jnp.linspace(0.0, 2.0 * np.pi, 32, endpoint=False, dtype=jnp.float32)
    ze = (jnp.arange(N_MAX, dtype=jnp.float32) + 0.5) * jnp.pi / (nfp_f * nc_f)
    nze = ze * nfp_f
    ms = jnp.arange(5, dtype=jnp.float32)[:, None]; ns = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
    ang = ms[:, :, None, None] * th[None, None, None, :] - ns[:, :, None, None] * nze[None, None, :, None]
    R_p = jnp.sum(rc_n.reshape(5, 9, 1, 1) * jnp.cos(ang), axis=(0, 1))
    Z_p = jnp.sum(zs_n.reshape(5, 9, 1, 1) * jnp.sin(ang), axis=(0, 1))
    dR_th = jnp.sum((-ms[:, :, None, None] * rc_n.reshape(5, 9, 1, 1)) * jnp.sin(ang), axis=(0, 1))
    dZ_th = jnp.sum((ms[:, :, None, None] * zs_n.reshape(5, 9, 1, 1)) * jnp.cos(ang), axis=(0, 1))
    Rc = jnp.mean(R_p, axis=1, keepdims=True); Zc = jnp.mean(Z_p, axis=1, keepdims=True)
    signed_area = jnp.mean((R_p - Rc) * dZ_th - (Z_p - Zc) * dR_th, axis=1, keepdims=True)
    orient = jnp.where(signed_area >= 0.0, jnp.float32(1.0), jnp.float32(-1.0))
    n_len = jnp.sqrt(dR_th * dR_th + dZ_th * dZ_th + 1e-8)
    _, cp_eff = _effective_geom_reqs(reqs)
    off = jnp.float32(d_mult) * cp_eff * mr_unit
    Ro = R_p + off * (orient * dZ_th / n_len)
    Zo = Z_p + off * (-orient * dR_th / n_len)
    Xo, Yo = Ro * jnp.cos(ze[:, None]), Ro * jnp.sin(ze[:, None])
    B32, _, _, _ = coil_basis(32)
    w_proj = jnp.concatenate([jnp.full(7, 2.0 / 32.0, jnp.float32), jnp.array([1.0 / 32.0], jnp.float32), jnp.full(7, 2.0 / 32.0, jnp.float32)])
    mode_filt = jnp.array([0.0, 0.0, 0.0, 0.0, 0.35, 0.75, 1.0, 1.0, 1.0, 0.75, 0.35, 0.0, 0.0, 0.0, 0.0], jnp.float32)
    wp = w_proj * mode_filt
    cm = jnp.stack([(Xo @ B32.T) * wp[None, :], (Yo @ B32.T) * wp[None, :], (Zo @ B32.T) * wp[None, :]], axis=1)
    cu = jnp.full((N_MAX,), 3.0, jnp.float32)
    return jnp.concatenate([cm.reshape(N_MAX * 45), cu]).astype(jnp.float32)


def make_stage_components_var(
    s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv,
    spec_al=0.005, ok_margins=(0.91, 0.94, 1.045, 1.05),
    c2f_stride=4, use_dual_fe=False, fe_homotopy_al=1.0,
):
    """Build active-row compressed Jacobian assembler and lightweight trial evaluator for a variable-shape stage."""
    assert P_cv % P_ARC == 0, f"P_cv={P_cv} must be divisible by P_ARC={P_ARC}"
    arc_stride = P_cv // P_ARC
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    dB_bs_dt = dB_bs * dt_bs
    B_bs_T = B_bs.T
    dB_bs_dt_T = dB_bs_dt.T
    B_cc, _, _, _ = coil_basis(P_cc)
    B_cc_T = B_cc.T
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    dB_cv_T = dB_cv.T
    d2B_cv_T = d2B_cv.T
    dB_arc_T = dB_cv[:, ::arc_stride].T  # (P_ARC, 15)

    N_S = n_th * n_ze
    N_V = n_b * 46
    N_CM = n_b * 45
    N_C0 = n_b * P_cc
    MAX_N_C0 = n_b * MAX_P_CC
    S_C = s_b * n_b
    K_bs = n_b * P_bs
    eye_n = jnp.eye(n_b, dtype=jnp.float32)
    c_i_idx = jnp.repeat(jnp.arange(n_b, dtype=jnp.int32), P_cc)
    p_i_idx = jnp.tile(jnp.arange(P_cc, dtype=jnp.int32), n_b)
    sc_ids = jnp.arange(S_C, dtype=jnp.int32)[None, :]
    row_sc_off = jnp.arange(N_C0, dtype=jnp.int32) * S_C
    m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)

    # Discretization-normalized weights so all stages share balanced objective scale
    s_fe_dual = jnp.float32(1.0 / np.sqrt(2.0)) if use_dual_fe else jnp.float32(1.0)
    s_fe_al = jnp.float32((N_S / 256.0) ** (-0.50))
    s_cp_al = jnp.float32((N_S / 256.0) ** (-0.45))
    s_cc_al = jnp.float32((P_cc / 64.0) ** (-0.50))
    cv_norm = jnp.float32(np.sqrt(160.0 / P_cv)) if P_cv > 160 else jnp.float32(1.0)
    arc_scale = jnp.float32(np.sqrt(min(float(P_cv), 160.0) / float(P_ARC)))
    fe_m, cv_m, cc_m, cp_m = [jnp.float32(m) for m in ok_margins]
    fe_hom_f = jnp.float32(fe_homotopy_al)

    def _stage_params(w, mu, reqs, mr_unit, use_al, thr_base, use_hom):
        al_b = use_al > jnp.float32(0.5)
        hom_b = use_hom > jnp.float32(0.5)
        cc_eff, cp_eff = _effective_geom_reqs(reqs)
        req_cc = cc_eff * mr_unit
        req_cp = cp_eff * mr_unit
        req_cv = jnp.maximum(reqs[2], jnp.float32(1e-3)) / mr_unit
        req_fe_raw = jnp.maximum(reqs[3], jnp.float32(1e-3))
        req_fe = req_fe_raw * jnp.where(hom_b, fe_hom_f, jnp.float32(1.0))

        s_fe = jnp.where(al_b, s_fe_al, jnp.float32(1.0)) * s_fe_dual
        s_cp = jnp.where(al_b, s_cp_al, jnp.float32(1.0))
        s_cc = jnp.where(al_b, s_cc_al, jnp.float32(1.0))
        sc2_w = jnp.where(al_b, jnp.float32(1.0), jnp.float32(0.5))

        fe_thr = jnp.where(al_b, thr_base[0] - mu[0], jnp.float32(0.50))
        cc_thr = jnp.where(al_b, thr_base[1] + mu[1], jnp.float32(1.13))
        cp_thr = jnp.where(al_b, thr_base[2] + mu[2], jnp.float32(1.12))
        cv_thr = jnp.where(al_b, thr_base[3] - mu[3], jnp.float32(0.88))
        return al_b, req_cc, req_cp, req_cv, req_fe, s_fe, s_cp, s_cc, sc2_w, fe_thr, cc_thr, cp_thr, cv_thr

    def assemble(x0, w, mu, reqs, mr_unit, surf_geom, surf_dual, sym_ctx, use_al, thr_base, use_hom):
        (
            sx, sy, sz, sx1, sy1, sz1, nx, ny, nz, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = surf_geom
        R_sym, s_sign, _, mask_c, valid_sc = sym_ctx
        mask_c_f = mask_c.astype(jnp.float32)
        al_b, req_cc, req_cp, req_cv, req_fe, s_fe, s_cp, s_cc, sc2_w, fe_thr, cc_thr, cp_thr, cv_thr = _stage_params(
            w, mu, reqs, mr_unit, use_al, thr_base, use_hom
        )

        cm = x0[:N_CM].reshape(n_b, 3, 15)
        ci = x0[N_CM:] * jnp.float32(1e5)

        # ---- 1. Exact BLAS-3 SGEMM Biot-Savart forward + Top-K_FE SO(3) J_fe_w ----
        c0x, c0y, c0z, dc0x, dc0y, dc0z, all_I, P_mat, p2, Q = _biotsavart_prep_var(
            cm, ci, B_bs, dB_bs_dt, sym_ctx, s_b, n_b, P_bs
        )
        fe_p, Bx_p, By_p, Bz_p, B2_p, invB_p, Bn_p = _biotsavart_eval_surf(P_mat, p2, all_I, Q, surf_geom)
        if use_dual_fe:
            fe_d, Bx_d, By_d, Bz_d, B2_d, invB_d, Bn_d = _biotsavart_eval_surf(P_mat, p2, all_I, Q, surf_dual)
            fe = jnp.concatenate([fe_p, fe_d], axis=0)
            Bx = jnp.concatenate([Bx_p, Bx_d], axis=0)
            By = jnp.concatenate([By_p, By_d], axis=0)
            Bz = jnp.concatenate([Bz_p, Bz_d], axis=0)
            B2 = jnp.concatenate([B2_p, B2_d], axis=0)
            invB = jnp.concatenate([invB_p, invB_d], axis=0)
            Bn = jnp.concatenate([Bn_p, Bn_d], axis=0)
            sx_fe = jnp.concatenate([sx1, surf_dual[3]], axis=0)
            sy_fe = jnp.concatenate([sy1, surf_dual[4]], axis=0)
            sz_fe = jnp.concatenate([sz1, surf_dual[5]], axis=0)
            nx_fe = jnp.concatenate([nx, surf_dual[6]], axis=0)
            ny_fe = jnp.concatenate([ny, surf_dual[7]], axis=0)
            nz_fe = jnp.concatenate([nz, surf_dual[8]], axis=0)
        else:
            fe, Bx, By, Bz, B2, invB, Bn = fe_p, Bx_p, By_p, Bz_p, B2_p, invB_p, Bn_p
            sx_fe, sy_fe, sz_fe, nx_fe, ny_fe, nz_fe = sx1, sy1, sz1, nx, ny, nz

        abs_fe = jnp.abs(fe)
        w_fe = w[0] * s_fe
        fe_base = jnp.float32(0.02) * s_fe
        r_fe = fe_base * (fe / req_fe) + w_fe * jnp.sign(fe) * jax.nn.relu((abs_fe - req_fe * fe_thr) / req_fe)
        dr_dfe = (fe_base + jnp.where(abs_fe > req_fe * fe_thr, w_fe, jnp.float32(0.0))) / req_fe

        _, sel_fe = jax.lax.top_k(abs_fe, K_FE)
        c0xf, c0yf, c0zf = c0x.reshape(1, K_bs), c0y.reshape(1, K_bs), c0z.reshape(1, K_bs)
        dc0xf, dc0yf, dc0zf = dc0x.reshape(1, K_bs), dc0y.reshape(1, K_bs), dc0z.reshape(1, K_bs)
        J_fe_w = _so3_fe_jac_rows_var(
            sx_fe[sel_fe, None], sy_fe[sel_fe, None], sz_fe[sel_fe, None],
            nx_fe[sel_fe, None], ny_fe[sel_fe, None], nz_fe[sel_fe, None],
            Bx[sel_fe, None], By[sel_fe, None], Bz[sel_fe, None],
            B2[sel_fe, None], invB[sel_fe, None], Bn[sel_fe, None],
            P_mat, p2, all_I, Q, c0xf, c0yf, c0zf, dc0xf, dc0yf, dc0zf,
            B_bs_T, dB_bs_dt_T, sym_ctx, s_b, n_b, P_bs, dr_scale=dr_dfe[sel_fe, None],
        )
        JTJ_fe = J_fe_w.T @ J_fe_w
        g_fe = J_fe_w.T @ r_fe[sel_fe]

        # ---- 2. Curvature (exact packed K_CV per coil) + Nyquist P_ARC arclength + universal anti-cusp ----
        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + jnp.float32(1e-8)
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + jnp.float32(1e-10))
        curv = cr_norm / (spd * spd2)
        w_cv_s = w[3] * cv_norm
        r_cv = w_cv_s * jax.nn.relu((curv - req_cv * cv_thr) / req_cv) * mask_c_f[:, None]

        dcx_a, dcy_a, dcz_a = dcx[:, ::arc_stride], dcy[:, ::arc_stride], dcz[:, ::arc_stride]
        spd_a = spd[:, ::arc_stride]
        mean_spd_a = jnp.mean(spd_a, axis=-1, keepdims=True) + jnp.float32(1e-6)
        spd_ratio_a = spd_a / mean_spd_a
        arc_base = jnp.where(al_b, jnp.float32(0.35), jnp.float32(0.30))
        cusp_pen_a = jax.nn.relu(jnp.float32(0.18) - spd_ratio_a)
        r_arc = (
            (arc_base * arc_scale) * (spd_ratio_a - jnp.float32(1.0))
            - (jnp.float32(2.0) * arc_scale) * cusp_pen_a
        ) * mask_c_f[:, None]
        arc_slope = (arc_base + jnp.where(spd_ratio_a < jnp.float32(0.18), jnp.float32(2.0), jnp.float32(0.0))) * arc_scale
        arc_c = (arc_slope / (mean_spd_a * spd_a)) * mask_c_f[:, None]
        J_arc_n = jnp.stack([
            (arc_c * dcx_a)[:, :, None] * dB_arc_T[None],
            (arc_c * dcy_a)[:, :, None] * dB_arc_T[None],
            (arc_c * dcz_a)[:, :, None] * dB_arc_T[None],
        ], axis=2).reshape(n_b, P_ARC, 45)
        JTJ_arc_blocks = jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
        g_arc_cm = jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None]).reshape(N_CM)

        act_cv = (curv > req_cv * cv_thr) & mask_c[:, None]
        max_act_cv = jnp.max(jnp.sum(act_cv.astype(jnp.int32), axis=-1))

        def _cv_zero(_):
            return (
                jnp.zeros((n_b, 45, 45), jnp.float32),
                jnp.zeros((N_CM,), jnp.float32),
                jnp.zeros((n_b, K_CV, 45), jnp.float32),
                jnp.zeros((n_b, K_CV), jnp.int32),
                jnp.float32(1.0),
            )

        def _cv_packed(_):
            _, sel = jax.lax.top_k(curv - req_cv * cv_thr, K_CV)
            curv_s = jnp.take_along_axis(curv, sel, axis=-1)
            valid = ((curv_s > req_cv * cv_thr) & mask_c[:, None]).astype(jnp.float32)
            crn_s = jnp.take_along_axis(cr_norm, sel, axis=-1)
            spd_s = jnp.take_along_axis(spd, sel, axis=-1)
            spd2_s = jnp.take_along_axis(spd2, sel, axis=-1)
            dcx_s = jnp.take_along_axis(dcx, sel, axis=-1)
            dcy_s = jnp.take_along_axis(dcy, sel, axis=-1)
            dcz_s = jnp.take_along_axis(dcz, sel, axis=-1)
            d2x_s = jnp.take_along_axis(d2cx, sel, axis=-1)
            d2y_s = jnp.take_along_axis(d2cy, sel, axis=-1)
            d2z_s = jnp.take_along_axis(d2cz, sel, axis=-1)
            crx_s = jnp.take_along_axis(crx_cv, sel, axis=-1)
            cry_s = jnp.take_along_axis(cry_cv, sel, axis=-1)
            crz_s = jnp.take_along_axis(crz_cv, sel, axis=-1)
            r_s = jnp.take_along_axis(r_cv, sel, axis=-1)

            w_cv_act = (w_cv_s / req_cv) * valid
            inv_s3 = w_cv_act / (crn_s * spd_s * spd2_s)
            vx, vy, vz = crx_s * inv_s3, cry_s * inv_s3, crz_s * inv_s3
            gd2x, gd2y, gd2z = vy * dcz_s - vz * dcy_s, vz * dcx_s - vx * dcz_s, vx * dcy_s - vy * dcx_s
            coef_cv = jnp.float32(3.0) * w_cv_act * curv_s / spd2_s
            gdx_cv = (d2y_s * vz - d2z_s * vy) - coef_cv * dcx_s
            gdy_cv = (d2z_s * vx - d2x_s * vz) - coef_cv * dcy_s
            gdz_cv = (d2x_s * vy - d2y_s * vx) - coef_cv * dcz_s
            dB_s = dB_cv_T[sel]
            d2B_s = d2B_cv_T[sel]
            J_buf = jnp.stack([
                gdx_cv[:, :, None] * dB_s + gd2x[:, :, None] * d2B_s,
                gdy_cv[:, :, None] * dB_s + gd2y[:, :, None] * d2B_s,
                gdz_cv[:, :, None] * dB_s + gd2z[:, :, None] * d2B_s,
            ], axis=2).reshape(n_b, K_CV, 45)
            JTJ_cv = jnp.matmul(J_buf.transpose(0, 2, 1), J_buf)
            g_cv = jnp.matmul(J_buf.transpose(0, 2, 1), r_s[:, :, None]).reshape(N_CM)
            return JTJ_cv, g_cv, J_buf, sel, jnp.float32(1.0)

        def _cv_full(_):
            w_cv_act = jnp.where(act_cv, w_cv_s / req_cv, jnp.float32(0.0))
            inv_s3 = w_cv_act / (cr_norm * spd * spd2)
            vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
            gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
            coef_cv = jnp.float32(3.0) * w_cv_act * curv / spd2
            gdx_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx
            gdy_cv = (d2cz * vx - d2cx * vz) - coef_cv * dcy
            gdz_cv = (d2cx * vy - d2cy * vx) - coef_cv * dcz
            J_cv_n = jnp.stack([
                gdx_cv[:, :, None] * dB_cv_T[None] + gd2x[:, :, None] * d2B_cv_T[None],
                gdy_cv[:, :, None] * dB_cv_T[None] + gd2y[:, :, None] * d2B_cv_T[None],
                gdz_cv[:, :, None] * dB_cv_T[None] + gd2z[:, :, None] * d2B_cv_T[None],
            ], axis=2).reshape(n_b, P_cv, 45)
            return (
                jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n),
                jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]).reshape(N_CM),
                jnp.zeros((n_b, K_CV, 45), jnp.float32),
                jnp.zeros((n_b, K_CV), jnp.int32),
                jnp.float32(0.0),
            )

        JTJ_cv_only, g_cv_only, J_cv_buf, sel_cv, can_cv = jax.lax.cond(
            max_act_cv == 0,
            _cv_zero,
            lambda _: jax.lax.cond(max_act_cv <= K_CV, _cv_packed, _cv_full, None),
            None,
        )

        # ---- 3. Top-2 c2f nearest-neighbor search + packed K_CP continuous _surf_cell_proj ----
        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1 = closest_cp_cc_top2_c2f(
            cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off, stride=c2f_stride
        )
        cpx_n, cpy_n, cpz_n = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx, spy, spz = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_n, cpy_n, cpz_n
        )
        dpx, dpy, dpz = spx - cpx_n, spy - cpy_n, spz - cpz_n
        d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + jnp.float32(1e-8))
        w_cp = w[2] * s_cp
        r_cp = w_cp * jax.nn.relu((req_cp * cp_thr - d_cp) / req_cp)
        act_cp = d_cp < req_cp * cp_thr
        n_act_cp = jnp.sum(act_cp.astype(jnp.int32))

        def _cp_zero(_):
            return (
                jnp.zeros((n_b, 45, 45), jnp.float32),
                jnp.zeros((N_CM,), jnp.float32),
                jnp.zeros((K_CP, 45), jnp.float32),
                jnp.zeros((n_b, K_CP), jnp.float32),
                jnp.zeros((K_CP,), jnp.int32),
                jnp.float32(1.0),
            )

        def _cp_packed(_):
            _, sel = jax.lax.top_k(req_cp * cp_thr - d_cp, K_CP)
            idx_s = idx_cp[sel]
            d_s = d_cp[sel]
            valid = (d_s < req_cp * cp_thr).astype(jnp.float32)
            cp_k = idx_s // N_C0
            cp_j = (idx_s // P_cc) % n_b
            cp_q = idx_s % P_cc
            gcp_s = (w_cp / req_cp / d_s) * valid
            gcpx, gcpy, gcpz = gcp_s * dpx[sel], gcp_s * dpy[sel], gcp_s * dpz[sel]
            Rk = R_sym[cp_k]
            g_cp_prim = jnp.stack([
                Rk[:, 0, 0] * gcpx + Rk[:, 1, 0] * gcpy,
                Rk[:, 0, 1] * gcpx + Rk[:, 1, 1] * gcpy,
                Rk[:, 2, 2] * gcpz,
            ], axis=-1)
            J_45 = (g_cp_prim[:, :, None] * B_cc_T[cp_q][:, None, :]).reshape(K_CP, 45)
            m_cp = eye_n[cp_j].T
            J_blk = m_cp[:, :, None] * J_45[None, :, :]
            JTJ_blk = jnp.matmul(J_blk.transpose(0, 2, 1), J_blk)
            g_cp = ((m_cp * r_cp[sel][None, :]) @ J_45).reshape(N_CM)
            return JTJ_blk, g_cp, J_45, m_cp, sel, jnp.float32(1.0)

        def _cp_full(_):
            cp_k = idx_cp // N_C0
            cp_j = (idx_cp // P_cc) % n_b
            cp_q = idx_cp % P_cc
            gcp_s = jnp.where(act_cp, w_cp / req_cp / d_cp, jnp.float32(0.0))
            gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
            Rk = R_sym[cp_k]
            g_cp_prim = jnp.stack([
                Rk[:, 0, 0] * gcpx + Rk[:, 1, 0] * gcpy,
                Rk[:, 0, 1] * gcpx + Rk[:, 1, 1] * gcpy,
                Rk[:, 2, 2] * gcpz,
            ], axis=-1)
            J_45 = (g_cp_prim[:, :, None] * B_cc_T[cp_q][:, None, :]).reshape(N_S, 45)
            m_cp = eye_n[cp_j].T
            J_blk = m_cp[:, :, None] * J_45[None, :, :]
            JTJ_blk = jnp.matmul(J_blk.transpose(0, 2, 1), J_blk)
            g_cp = ((m_cp * r_cp[None, :]) @ J_45).reshape(N_CM)
            return (
                JTJ_blk,
                g_cp,
                jnp.zeros((K_CP, 45), jnp.float32),
                jnp.zeros((n_b, K_CP), jnp.float32),
                jnp.zeros((K_CP,), jnp.int32),
                jnp.float32(0.0),
            )

        JTJ_cp_blocks, g_cp_cm, J_cp_45, m_cp, sel_cp, can_cp = jax.lax.cond(
            n_act_cp == 0,
            _cp_zero,
            lambda _: jax.lax.cond(n_act_cp <= K_CP, _cp_packed, _cp_full, None),
            None,
        )

        # ---- 4. Top-2 distinct-coil bidirectional cc (exact packed K_CC1 / K_CC2 with cond-gating) ----
        v_i_flat = jnp.repeat(mask_c, P_cc)
        m_ci = eye_n[c_i_idx][:, :, None]

        def _cc_packed_term(sc_j, p_j, ok_j, wt_scale, K_lim):
            dx_cc, dy_cc, dz_cc, t_seg, p_o = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc_j * P_cc, p_j, P_cc)
            d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + jnp.float32(1e-10))
            act_cc = v_i_flat & ok_j & (d_cc < req_cc * cc_thr)
            sc_cc = (w[1] * s_cc * wt_scale) / req_cc
            r_cc_v = jnp.where(act_cc, sc_cc * (req_cc * cc_thr - d_cc), jnp.float32(0.0))
            n_act = jnp.sum(act_cc.astype(jnp.int32))

            def _z(_):
                return (
                    jnp.zeros((N_CM, N_CM), jnp.float32),
                    jnp.zeros((N_CM,), jnp.float32),
                    jnp.zeros((K_lim, N_CM), jnp.float32),
                    jnp.zeros((K_lim,), jnp.int32),
                    jnp.float32(1.0),
                )

            def _pk(_):
                score = jnp.where(v_i_flat & ok_j, req_cc * cc_thr - d_cc, jnp.float32(-1e6))
                _, sel = jax.lax.top_k(score, K_lim)
                d_s = d_cc[sel]
                valid = (v_i_flat[sel] & ok_j[sel] & (d_s < req_cc * cc_thr)).astype(jnp.float32)
                inv_d = (-sc_cc / d_s) * valid
                gx, gy, gz = dx_cc[sel] * inv_d, dy_cc[sel] * inv_d, dz_cc[sel] * inv_d
                sc_s = sc_j[sel]
                s_s = sc_s // n_b
                c_s = sc_s % n_b
                Rj = R_sym[s_s]
                g_loc_j = jnp.stack([
                    -(Rj[:, 0, 0] * gx + Rj[:, 1, 0] * gy),
                    -(Rj[:, 0, 1] * gx + Rj[:, 1, 1] * gy),
                    -(Rj[:, 2, 2] * gz),
                ], axis=-1)
                row_i = (jnp.stack([gx, gy, gz], axis=-1)[:, :, None] * B_cc_T[p_i_idx[sel]][:, None, :]).reshape(K_lim, 45)
                ts_s = t_seg[sel]
                B_q_seg = (jnp.float32(1.0) - ts_s)[:, None] * B_cc_T[p_j[sel]] + ts_s[:, None] * B_cc_T[p_o[sel]]
                row_j = (g_loc_j[:, :, None] * B_q_seg[:, None, :]).reshape(K_lim, 45)
                J_buf = (
                    eye_n[c_i_idx[sel]][:, :, None] * row_i[:, None, :]
                    + eye_n[c_s][:, :, None] * row_j[:, None, :]
                ).reshape(K_lim, N_CM)
                return J_buf.T @ J_buf, J_buf.T @ r_cc_v[sel], J_buf, sel, jnp.float32(1.0)

            def _fl(_):
                s_j = sc_j // n_b
                c_j = sc_j % n_b
                inv_dcc = -sc_cc / d_cc
                gx = jnp.where(act_cc, dx_cc * inv_dcc, jnp.float32(0.0))
                gy = jnp.where(act_cc, dy_cc * inv_dcc, jnp.float32(0.0))
                gz = jnp.where(act_cc, dz_cc * inv_dcc, jnp.float32(0.0))
                Rj = R_sym[s_j]
                g_loc_j = jnp.stack([
                    -(Rj[:, 0, 0] * gx + Rj[:, 1, 0] * gy),
                    -(Rj[:, 0, 1] * gx + Rj[:, 1, 1] * gy),
                    -(Rj[:, 2, 2] * gz),
                ], axis=-1)
                row_i = (jnp.stack([gx, gy, gz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(N_C0, 45)
                B_q_seg = (jnp.float32(1.0) - t_seg)[:, None] * B_cc_T[p_j] + t_seg[:, None] * B_cc_T[p_o]
                row_j = (g_loc_j[:, :, None] * B_q_seg[:, None, :]).reshape(N_C0, 45)
                J_cc_cm = (m_ci * row_i[:, None, :] + eye_n[c_j][:, :, None] * row_j[:, None, :]).reshape(N_C0, N_CM)
                return (
                    J_cc_cm.T @ J_cc_cm,
                    J_cc_cm.T @ r_cc_v,
                    jnp.zeros((K_lim, N_CM), jnp.float32),
                    jnp.zeros((K_lim,), jnp.int32),
                    jnp.float32(0.0),
                )

            A_cc, g_cc, J_buf, sel, can_c = jax.lax.cond(
                n_act == 0,
                _z,
                lambda _: jax.lax.cond(n_act <= K_lim, _pk, _fl, None),
                None,
            )
            return A_cc, g_cc, r_cc_v, J_buf, sel, can_c

        A_cc1, g_cc1, r_cc1, J_cc1_buf, sel_cc1, can_cc1 = _cc_packed_term(sc1, p1, ok1, jnp.float32(1.0), K_CC1)
        A_cc2, g_cc2, r_cc2, J_cc2_buf, sel_cc2, can_cc2 = _cc_packed_term(sc2, p2, ok2, sc2_w, K_CC2)

        # ---- 5. Assemble normal equations & uniform cache/context ----
        spec_r = jnp.where(al_b, jnp.float32(spec_al), jnp.float32(0.005)) * m_wt
        spec_v = jnp.broadcast_to(spec_r[None, None, :], (n_b, 3, 15)).reshape(N_CM) * jnp.repeat(mask_c_f, 45)
        spec2 = spec_v * spec_v
        ci_reg = jnp.where(mask_c, jnp.float32(0.04), jnp.float32(0.0))

        JTJ_blk = JTJ_cv_only + JTJ_arc_blocks + JTJ_cp_blocks
        JTJ_cm = A_cc1 + A_cc2 + jax.scipy.linalg.block_diag(*[JTJ_blk[i] for i in range(n_b)]) + jnp.diag(spec2)
        JTJ = JTJ_fe.at[:N_CM, :N_CM].add(JTJ_cm)
        JTJ = JTJ.at[N_CM:, N_CM:].add(jnp.diag(ci_reg))

        g_cm = g_cv_only + g_arc_cm + g_cp_cm + g_cc1 + g_cc2 + spec2 * x0[:N_CM]
        g_0 = g_fe.at[:N_CM].add(g_cm)

        c0_val = jnp.float32(0.5) * (
            jnp.sum(r_fe * r_fe)
            + jnp.sum(r_cc1 * r_cc1)
            + jnp.sum(r_cc2 * r_cc2)
            + jnp.sum(r_cp * r_cp)
            + jnp.sum(r_cv * r_cv)
            + jnp.sum(r_arc * r_arc)
            + jnp.sum((spec_v * x0[:N_CM]) ** 2)
        )
        can_chord_f = can_cc1 * can_cc2 * can_cp * can_cv

        J_cache = (
            J_fe_w,
            J_cc1_buf,
            J_cc2_buf,
            J_cp_45,
            m_cp,
            J_cv_buf,
            J_arc_n,
            JTJ_arc_blocks,
            g_arc_cm,
            spec2,
            can_chord_f,
        )
        stage_ctx = (
            _pad1d(idx_cp, MAX_S),
            _pad1d(sc1, MAX_N_C0),
            _pad1d(p1, MAX_N_C0),
            _pad1d(ok1.astype(jnp.float32), MAX_N_C0),
            _pad1d(sc2, MAX_N_C0),
            _pad1d(p2, MAX_N_C0),
            _pad1d(ok2.astype(jnp.float32), MAX_N_C0),
            sel_fe,
            sel_cc1,
            sel_cc2,
            sel_cp,
            sel_cv,
        )
        return JTJ, g_0, c0_val, J_cache, stage_ctx

    def eval_trial(x_try, w, mu, reqs, mr_unit, surf_geom, surf_dual, sym_ctx, use_al, thr_base, use_hom, stage_ctx):
        (
            _, _, _, sx1, sy1, sz1, _, _, _, _,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = surf_geom
        R_sym, _, _, mask_c, _ = sym_ctx
        mask_c_f = mask_c.astype(jnp.float32)
        al_b, req_cc, req_cp, req_cv, req_fe, s_fe, s_cp, s_cc, sc2_w, fe_thr, cc_thr, cp_thr, cv_thr = _stage_params(
            w, mu, reqs, mr_unit, use_al, thr_base, use_hom
        )

        idx_cp_p, sc1_p, p1_p, ok1_p, sc2_p, p2_p, ok2_p, sel_fe, sel_cc1, sel_cc2, sel_cp, sel_cv = stage_ctx
        idx_cp = idx_cp_p[:N_S]
        sc1, p1, ok1_f = sc1_p[:N_C0], p1_p[:N_C0], ok1_p[:N_C0]
        sc2, p2, ok2_f = sc2_p[:N_C0], p2_p[:N_C0], ok2_p[:N_C0]

        cm_t = x_try[:N_CM].reshape(n_b, 3, 15)
        ci_t = x_try[N_CM:] * jnp.float32(1e5)

        # 1. Exact SGEMM Biot-Savart on primal (+ dual in s30)
        _, _, _, _, _, _, all_I, P_mat, p2_bs, Q = _biotsavart_prep_var(
            cm_t, ci_t, B_bs, dB_bs_dt, sym_ctx, s_b, n_b, P_bs
        )
        fe_p, *_ = _biotsavart_eval_surf(P_mat, p2_bs, all_I, Q, surf_geom)
        if use_dual_fe:
            fe_d, *_ = _biotsavart_eval_surf(P_mat, p2_bs, all_I, Q, surf_dual)
            fe_t = jnp.concatenate([fe_p, fe_d], axis=0)
        else:
            fe_t = fe_p
        abs_fe_t = jnp.abs(fe_t)
        w_fe = w[0] * s_fe
        fe_base = jnp.float32(0.02) * s_fe
        r_fe_t = fe_base * (fe_t / req_fe) + w_fe * jnp.sign(fe_t) * jax.nn.relu((abs_fe_t - req_fe * fe_thr) / req_fe)

        # 2. Frozen-index cp (_surf_cell_proj) & Top-2 bidir cc
        cc0x, cc0y, cc0z = cm_t[:, 0, :] @ B_cc, cm_t[:, 1, :] @ B_cc, cm_t[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        M_cc = s_b * N_C0
        apx_1, apy_1, apz_1 = apx.reshape(M_cc), apy.reshape(M_cc), apz.reshape(M_cc)
        c0x_1, c0y_1, c0z_1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)

        cpx_t, cpy_t, cpz_t = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx_t, spy_t, spz_t = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_t, cpy_t, cpz_t
        )
        d_cp_t = jnp.sqrt((spx_t - cpx_t) ** 2 + (spy_t - cpy_t) ** 2 + (spz_t - cpz_t) ** 2 + jnp.float32(1e-8))
        r_cp_t = (w[2] * s_cp) * jax.nn.relu((req_cp * cp_thr - d_cp_t) / req_cp)

        v_i_f = jnp.repeat(mask_c_f, P_cc)
        dx1, dy1, dz1, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc1 * P_cc, p1, P_cc)
        d_cc1_t = jnp.sqrt(dx1 * dx1 + dy1 * dy1 + dz1 * dz1 + jnp.float32(1e-10))
        m1_f = v_i_f * ok1_f
        r_cc1_t = (w[1] * s_cc) * jax.nn.relu((req_cc * cc_thr - d_cc1_t) / req_cc) * m1_f

        dx2, dy2, dz2, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc2 * P_cc, p2, P_cc)
        d_cc2_t = jnp.sqrt(dx2 * dx2 + dy2 * dy2 + dz2 * dz2 + jnp.float32(1e-10))
        m2_f = v_i_f * ok2_f
        r_cc2_t = (w[1] * s_cc * sc2_w) * jax.nn.relu((req_cc * cc_thr - d_cc2_t) / req_cc) * m2_f

        # 3. Curvature & Nyquist arclength + cusp speed ratio
        dcx_t, dcy_t, dcz_t = cm_t[:, 0, :] @ dB_cv, cm_t[:, 1, :] @ dB_cv, cm_t[:, 2, :] @ dB_cv
        d2x_t, d2y_t, d2z_t = cm_t[:, 0, :] @ d2B_cv, cm_t[:, 1, :] @ d2B_cv, cm_t[:, 2, :] @ d2B_cv
        spd2_t = dcx_t * dcx_t + dcy_t * dcy_t + dcz_t * dcz_t + jnp.float32(1e-8)
        spd_t = jnp.sqrt(spd2_t)
        crx_t, cry_t, crz_t = dcy_t * d2z_t - dcz_t * d2y_t, dcz_t * d2x_t - dcx_t * d2z_t, dcx_t * d2y_t - dcy_t * d2x_t
        curv_t = jnp.sqrt(crx_t * crx_t + cry_t * cry_t + crz_t * crz_t + jnp.float32(1e-10)) / (spd_t * spd2_t)
        r_cv_t = (w[3] * cv_norm) * jax.nn.relu((curv_t - req_cv * cv_thr) / req_cv) * mask_c_f[:, None]

        spd_a_t = spd_t[:, ::arc_stride]
        mean_spd_a = jnp.mean(spd_a_t, axis=-1, keepdims=True) + jnp.float32(1e-6)
        spd_rat_a = spd_a_t / mean_spd_a
        arc_base = jnp.where(al_b, jnp.float32(0.35), jnp.float32(0.30))
        r_arc_t = (
            (arc_base * arc_scale) * (spd_rat_a - jnp.float32(1.0))
            - (jnp.float32(2.0) * arc_scale) * jax.nn.relu(jnp.float32(0.18) - spd_rat_a)
        ) * mask_c_f[:, None]

        spec_r = jnp.where(al_b, jnp.float32(spec_al), jnp.float32(0.005)) * m_wt
        spec_v = jnp.broadcast_to(spec_r[None, None, :], (n_b, 3, 15)).reshape(N_CM) * jnp.repeat(mask_c_f, 45)
        c_try = jnp.float32(0.5) * (
            jnp.sum(r_fe_t * r_fe_t)
            + jnp.sum(r_cc1_t * r_cc1_t)
            + jnp.sum(r_cc2_t * r_cc2_t)
            + jnp.sum(r_cp_t * r_cp_t)
            + jnp.sum(r_cv_t * r_cv_t)
            + jnp.sum(r_arc_t * r_arc_t)
            + jnp.sum((spec_v * x_try[:N_CM]) ** 2)
        )

        # Stage metrics (in s30, max_fe_t, max_cv_t, min_spd_rat_t are bit-exact with v4_30!)
        max_fe_t = jnp.max(abs_fe_t)
        max_cv_t = jnp.max(jnp.where(mask_c[:, None], curv_t, jnp.float32(0.0))) * mr_unit
        mean_spd_full = jnp.mean(spd_t, axis=-1, keepdims=True) + jnp.float32(1e-6)
        min_spd_rat_t = jnp.min(jnp.where(mask_c[:, None], spd_t / mean_spd_full, jnp.float32(1.0)))
        min_cc_t = jnp.min(jnp.where(m1_f > jnp.float32(0.5), d_cc1_t, jnp.float32(1e6))) / mr_unit
        min_cp_t = jnp.min(d_cp_t) / mr_unit

        cc_eff, cp_eff = _effective_geom_reqs(reqs)
        stage_ok = (
            (max_fe_t <= reqs[3] * fe_m)
            & (max_cv_t <= reqs[2] * cv_m)
            & (min_cc_t >= cc_eff * cc_m)
            & (min_cp_t >= cp_eff * cp_m)
            & (min_spd_rat_t >= jnp.float32(0.18))
        )
        trial_res = (
            r_fe_t[sel_fe],
            r_cc1_t[sel_cc1],
            r_cc2_t[sel_cc2],
            r_cp_t[sel_cp],
            jnp.take_along_axis(r_cv_t, sel_cv, axis=-1),
            r_arc_t,
        )
        return c_try, trial_res, stage_ok, max_fe_t, max_cv_t, min_cc_t, min_cp_t, min_spd_rat_t

    return assemble, eval_trial


def _cached_grad_phys_var(J_cache, r_fe_sel, r_cc1_sel, r_cc2_sel, r_cp_sel, r_cv_sel, n_b):
    N_CM = n_b * 45
    J_fe_w, J_cc1_buf, J_cc2_buf, J_cp_45, m_cp, J_cv_buf, _, _, _, _, _ = J_cache
    g_fe = J_fe_w.T @ r_fe_sel
    g_cc = J_cc1_buf.T @ r_cc1_sel + J_cc2_buf.T @ r_cc2_sel
    g_cp = ((m_cp * r_cp_sel[None, :]) @ J_cp_45).reshape(N_CM)
    g_cv = jnp.matmul(J_cv_buf.transpose(0, 2, 1), r_cv_sel[:, :, None]).reshape(N_CM)
    return g_fe.at[:N_CM].add(g_cc + g_cp + g_cv)


def _cached_grad_chord_var(J_cache, trial_res, x_cur, n_b, var_mask):
    N_CM = n_b * 45
    r_fe_sel, r_cc1_sel, r_cc2_sel, r_cp_sel, r_cv_sel, r_arc_t = trial_res
    J_arc_n = J_cache[6]
    spec2 = J_cache[9]
    g_phys = _cached_grad_phys_var(J_cache, r_fe_sel, r_cc1_sel, r_cc2_sel, r_cp_sel, r_cv_sel, n_b)
    g_arc = jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc_t[:, :, None]).reshape(N_CM)
    return g_phys.at[:N_CM].add(g_arc + spec2 * x_cur[:N_CM]) * var_mask


def _geodesic_acc_rhs_var(J_cache, JTJ, g_0, x0, v, trial_res_1, n_b, ci_reg):
    """Exact clip-safe J_phys(x0)^T @ (r_phys(x0 + v) - r_phys(x0) - J_phys(x0) v)."""
    N_CM = n_b * 45
    r_fe_sel, r_cc1_sel, r_cc2_sel, r_cp_sel, r_cv_sel, _ = trial_res_1
    JTJ_arc_blocks = J_cache[7]
    g_arc_0 = J_cache[8]
    spec2 = J_cache[9]
    g_1_frozen = _cached_grad_phys_var(J_cache, r_fe_sel, r_cc1_sel, r_cc2_sel, r_cp_sel, r_cv_sel, n_b)
    g_0_phys = g_0.at[:N_CM].add(-(g_arc_0 + spec2 * x0[:N_CM]))
    jtj_arc_v = jnp.matmul(JTJ_arc_blocks, v[:N_CM].reshape(n_b, 45, 1)).reshape(N_CM)
    jtj_phys_v = (
        (JTJ @ v)
        .at[:N_CM]
        .add(-(jtj_arc_v + spec2 * v[:N_CM]))
        .at[N_CM:]
        .add(-ci_reg * v[N_CM:])
    )
    return g_1_frozen - g_0_phys - jtj_phys_v


def _clip_step_var(dx, al_b, tr_al_cur, n_b):
    N_CM = n_b * 45
    dx_cm = dx[:N_CM]
    dx_ci = dx[N_CM:]
    s_nom = jnp.minimum(jnp.float32(1.0), jnp.float32(1.0) / jnp.sqrt(jnp.sum(dx * dx) + jnp.float32(1e-12)))
    s_cm = jnp.minimum(jnp.float32(1.0), tr_al_cur / jnp.sqrt(jnp.sum(dx_cm * dx_cm) + jnp.float32(1e-12)))
    s_ci = jnp.minimum(jnp.float32(1.0), jnp.float32(1.5) / jnp.sqrt(jnp.sum(dx_ci * dx_ci) + jnp.float32(1e-12)))
    return dx * jnp.where(al_b, jnp.minimum(s_cm, s_ci), s_nom)


def _load_warm_start_params():
    env_ckpt = os.environ.get("VAR_WARM_CKPT", "").strip()
    candidates = []
    if env_ckpt:
        candidates.append(Path(env_ckpt).expanduser())
    candidates.extend([
        paths.CHECKPOINTS_DIR / "overnight_r04_var.pkl",
        paths.checkpoint("coil_equiv_var_v9_distill_best.pkl"),
    ])
    for ckpt_path in candidates:
        if ckpt_path.exists():
            print(f"Loading variable_shape warm-start checkpoint: {ckpt_path}", flush=True)
            with open(ckpt_path, "rb") as f:
                return jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(f)["params"])
    raise FileNotFoundError(f"No warm-start checkpoint found in {candidates}")


v8_p = _load_warm_start_params()
wt_nom = jnp.array([16.0, 24.0, 26.0, 16.0], jnp.float32)
wt_al = jnp.array([16.0, 28.0, 32.0, 20.0], jnp.float32)
w_floor = jnp.array([4.0, 6.0, 6.0, 6.0], jnp.float32)
w_decay = jnp.array([0.80, 0.80, 0.85, 0.85], jnp.float32)
w_cap = jnp.array([800.0, 800.0, 800.0, 800.0], jnp.float32)
mu_max = jnp.array([0.16, 0.10, 0.10, 0.10], jnp.float32)
# Feasibility-centered AL-LM thresholds for tail rescue attempts (att 3..4); att 0..2 keep aggressive [0.50, 1.13, 1.12, 0.88]
thr_al = jnp.array([0.74, 1.065, 1.065, 0.925], jnp.float32)
thr_wp1 = jnp.array([0.80, 1.050, 1.050, 0.940], jnp.float32)
# Margins strictly inside feasibility on exact 1800-pt primal+dual 30x30 + bidir cp + P_cc=224 midpoint + P_cv=336 + cusp guard:
esc_margin = jnp.array([0.145, 0.070, 0.080, 0.090], jnp.float32)
al_target = jnp.array([0.115, 0.055, 0.060, 0.065], jnp.float32)  # fe<=0.955, cc>=1.025, cp>=1.030, cv<=0.965
att_stop = jnp.array([0.095, 0.045, 0.050, 0.050], jnp.float32)
in_stop_nom = jnp.array([0.080, 0.035, 0.040, 0.040], jnp.float32)
in_stop_al = jnp.array([0.115, 0.055, 0.060, 0.065], jnp.float32)
_ns_mode = jnp.arange(-7, 8, dtype=jnp.float32)


def make_bucket_solver(s_b, n_b):
    N_V = n_b * 46
    N_CM = n_b * 45
    diag_reg = jnp.concatenate([
        jnp.broadcast_to((jnp.float32(1.0) + jnp.float32(0.05) * _ns_mode ** 2)[None, None, :], (n_b, 3, 15)).reshape(N_CM),
        jnp.ones(n_b, dtype=jnp.float32),
    ])

    eval_metrics_16, _ = make_metrics_checker_b(s_b, n_b, 16, 16, 24, 112, 96, c2f_stride=2)
    eval_metrics_30, eval_cc_cp_30 = make_metrics_checker_b(s_b, n_b, 30, 30, 48, 224, 336, c2f_stride=4)

    # s30 optimizes jointly on all 1,800 primal+dual points (zero oscillation, kills 30x30 FE aliasing!)
    s16_asm, s16_eval = make_stage_components_var(
        s_b, n_b, 16, 16, 20, 64, 96, spec_al=0.04, ok_margins=(0.86, 0.86, 1.06, 1.06),
        c2f_stride=1, use_dual_fe=False, fe_homotopy_al=2.2,
    )
    s24_asm, s24_eval = make_stage_components_var(
        s_b, n_b, 24, 24, 28, 80, 144, spec_al=0.015, ok_margins=(0.88, 0.90, 1.055, 1.055),
        c2f_stride=2, use_dual_fe=False, fe_homotopy_al=1.35,
    )
    s30_asm, s30_eval = make_stage_components_var(
        s_b, n_b, 30, 30, 48, 160, 336, spec_al=0.005, ok_margins=(0.91, 0.94, 1.045, 1.05),
        c2f_stride=4, use_dual_fe=True, fe_homotopy_al=1.0,
    )

    def run_bucket(x0_full, b_rcos, b_zsin, req, mr_u, nfp, ncoils, rc_n, zs_n, surf16):
        mask_c = jnp.arange(n_b, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats_b(nfp, s_b)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
        sym_ctx = (R_sym, s_sign, mask_s, mask_c, valid_sc)
        var_mask = jnp.concatenate([jnp.repeat(mask_c, 45), mask_c]).astype(jnp.float32)
        ci_reg = jnp.where(mask_c, jnp.float32(0.04), jnp.float32(0.0))
        contract2 = jnp.float32(CHORD_CONTRACT * CHORD_CONTRACT)

        cm0 = x0_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b]
        cu0 = x0_full[N_MAX * 45:][:n_b]
        x0 = jnp.concatenate([cm0.reshape(N_CM), cu0]).astype(jnp.float32)

        # ---- Two-tier ultra-fast Stage-0 exit (Tier-0A 16x16 ~2ms -> Tier-0B 30x30+dual only if maybe_ok0) ----
        c16, p16, v16, f16, sr16 = eval_metrics_16(x0, mr_u, surf16, sym_ctx)
        cc_eff, cp_eff = _effective_geom_reqs(req)
        ok0_fast = (
            (req[0] >= jnp.float32(0.20))
            & (req[1] >= jnp.float32(0.20))
            & (c16 >= cc_eff * jnp.float32(1.10))
            & (p16 >= cp_eff * jnp.float32(1.08))
            & (v16 <= req[2] * jnp.float32(0.86))
            & (f16 <= req[3] * jnp.float32(0.78))
            & (sr16 >= jnp.float32(0.22))
        )
        maybe_ok0 = (
            (c16 >= cc_eff * jnp.float32(0.94))
            & (p16 >= cp_eff * jnp.float32(0.94))
            & (v16 <= req[2] * jnp.float32(1.05))
            & (f16 <= req[3] * jnp.float32(1.08))
            & (sr16 >= jnp.float32(0.18))
        )

        def check_tier0b_or_fb(_):
            surf30 = eval_surf_30(rc_n, zs_n, nfp)
            surf30_dual = eval_surf_30_dual(rc_n, zs_n, nfp)

            def _ev_x0(__):
                mc, mp, mv, mf, msr = eval_metrics_30(x0, mr_u, surf30, sym_ctx, surf_dual=surf30_dual)
                return mc, mp, mv, mf, msr, metrics_to_viol4_var(mc, mp, mv, mf, msr, req)

            def _skip_x0(__):
                z = jnp.float32(0.0)
                return z, z, z, z, z, metrics_to_viol4_var(c16, p16, v16, f16, sr16, req)

            mc0, mp0, mv0, mf0, msr0, v4_x0 = jax.lax.cond(maybe_ok0, _ev_x0, _skip_x0, None)
            ok0_exact = maybe_ok0 & metrics_ok_x0_var(mc0, mp0, mv0, mf0, msr0, req)

            def run_fallback(__):
                surf24 = eval_surf_24(rc_n, zs_n, nfp)

                def _dispatch_eval(stage, x_try, w, mu, use_al, thr_b, use_hom, stage_ctx):
                    return jax.lax.cond(
                        stage == 0,
                        lambda ___: s16_eval(x_try, w, mu, req, mr_u, surf16, surf30_dual, sym_ctx, use_al, thr_b, use_hom, stage_ctx),
                        lambda ___: jax.lax.cond(
                            stage == 1,
                            lambda ____: s24_eval(x_try, w, mu, req, mr_u, surf24, surf30_dual, sym_ctx, use_al, thr_b, use_hom, stage_ctx),
                            lambda ____: s30_eval(x_try, w, mu, req, mr_u, surf30, surf30_dual, sym_ctx, use_al, thr_b, use_hom, stage_ctx),
                            None,
                        ),
                        None,
                    )

                def run_lm(x_init, v4_init, mode, start_stage, lam0, init_exact_f):
                    # mode: 0=fast nominal LM (att 0..2), 1=tail AL warm-polish (att 3), 2=tail AL conformal+homotopy (att 4)
                    bv0_raw = jnp.max(v4_init).astype(jnp.float32)
                    bv0 = jnp.where(init_exact_f > jnp.float32(0.5), bv0_raw, jnp.maximum(bv0_raw, jnp.float32(1e3)))
                    bv4_0 = jnp.where(init_exact_f > jnp.float32(0.5), v4_init, jnp.maximum(v4_init, jnp.float32(1e3)))
                    al_b = mode > jnp.int32(0)
                    use_al = jnp.where(al_b, jnp.float32(1.0), jnp.float32(0.0))
                    use_hom = jnp.where(mode == jnp.int32(2), jnp.float32(1.0), jnp.float32(0.0))
                    max_steps = jnp.where(mode == jnp.int32(0), jnp.int32(34), jnp.where(mode == jnp.int32(1), jnp.int32(44), jnp.int32(52)))
                    thr_b = jnp.where(mode == jnp.int32(1), thr_wp1, thr_al)
                    w_init_wp = jnp.where(v4_init > al_target, wt_al * jnp.float32(2.0), w_floor)
                    w_init = jnp.where(mode == jnp.int32(1), w_init_wp, jnp.where(al_b, wt_al, wt_nom))
                    is_far = bv0_raw > jnp.float32(5.0)
                    s16_cap = jnp.where(is_far | (mode == jnp.int32(2)), jnp.int32(S16_OFF_STEPS - 1), jnp.int32(S16_MAX_STEPS - 1))
                    s24_cap = jnp.where(is_far | (mode == jnp.int32(2)), jnp.int32(S24_OFF_STEPS - 1), jnp.int32(S24_MAX_STEPS - 1))

                    def cond(carry):
                        k_c, st_c, bv_c, bv4_c = carry[4], carry[5], carry[8], carry[10]
                        al_done = al_b & (st_c == jnp.int32(2)) & (k_c >= jnp.int32(2)) & (jnp.max(bv4_c - in_stop_al) <= jnp.float32(0.0))
                        nom_done = (~al_b) & (jnp.max(bv4_c - in_stop_nom) <= jnp.float32(0.0))
                        return (k_c < max_steps) & (bv_c > jnp.float32(0.0)) & (~al_done) & (~nom_done)

                    def body(carry):
                        x, w, mu, l, k, stage, k_stage, bx, bv, v4, bv4 = carry
                        tr_al_cur = jnp.where(stage == 0, jnp.float32(0.14), jnp.where(stage == 1, jnp.float32(0.24), jnp.float32(0.38)))

                        # 1. Stage-specific active-row Jacobian assembly
                        JTJ, g_0, c0_val, J_cache, stage_ctx = jax.lax.cond(
                            stage == 0,
                            lambda _: s16_asm(x, w, mu, req, mr_u, surf16, surf30_dual, sym_ctx, use_al, thr_b, use_hom),
                            lambda _: jax.lax.cond(
                                stage == 1,
                                lambda __: s24_asm(x, w, mu, req, mr_u, surf24, surf30_dual, sym_ctx, use_al, thr_b, use_hom),
                                lambda __: s30_asm(x, w, mu, req, mr_u, surf30, surf30_dual, sym_ctx, use_al, thr_b, use_hom),
                                None,
                            ),
                            None,
                        )
                        can_chord = J_cache[10] > jnp.float32(0.5)

                        # 2. ONE hoisted equilibrated recursive BLAS-3 Cholesky + clip-safe Geodesic Acceleration
                        d_scale = jnp.maximum(jnp.diag(JTJ), jnp.float32(1e-2)) * diag_reg
                        A = JTJ + jnp.diag(jnp.where(var_mask > jnp.float32(0.5), l * d_scale + jnp.float32(1e-4), jnp.float32(1.0)))
                        Linv_eq, inv_d = chol_factor_inv_eq(A)
                        v = _clip_step_var(-chol_solve_eq(Linv_eq, inv_d, g_0) * var_mask, al_b, tr_al_cur, n_b)
                        n2_v = jnp.sum(v * v)
                        x_1 = x + v
                        c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, sr_1 = _dispatch_eval(
                            stage, x_1, w, mu, use_al, thr_b, use_hom, stage_ctx
                        )
                        acc_1 = c_1 < c0_val

                        if USE_GA:
                            def _try_ga(_):
                                g_acc = _geodesic_acc_rhs_var(J_cache, JTJ, g_0, x, v, tres_1, n_b, ci_reg)
                                half_a = -chol_solve_eq(Linv_eq, inv_d, g_acc) * var_mask
                                n2_ha = jnp.sum(half_a * half_a)
                                ga_ok = (n2_ha <= jnp.float32(0.375 * 0.375) * n2_v) & (n2_ha > jnp.float32(1e-14))

                                def _eval_ga(__):
                                    v_ga = _clip_step_var(v + half_a, al_b, tr_al_cur * jnp.float32(1.25), n_b)
                                    x_ga = x + v_ga
                                    c_ga, tres_ga, sok_ga, fe_ga, cv_ga, cc_ga, cp_ga, sr_ga = _dispatch_eval(
                                        stage, x_ga, w, mu, use_al, thr_b, use_hom, stage_ctx
                                    )
                                    acc_ga = c_ga < c0_val
                                    return acc_ga, x_ga, c_ga, tres_ga, sok_ga, fe_ga, cv_ga, cc_ga, cp_ga, sr_ga, jnp.sum(v_ga * v_ga)

                                def _skip_ga(__):
                                    return jnp.bool_(False), x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, sr_1, n2_v

                                return jax.lax.cond(ga_ok, _eval_ga, _skip_ga, None)

                            def _no_ga(_):
                                return acc_1, x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, sr_1, n2_v

                            acc, x_s, c_s, tres_cur, sok_s, fe_cur, cv_cur, cc_cur, cp_cur, sr_cur, n2_cur = jax.lax.cond(
                                (~acc_1) & can_chord, _try_ga, _no_ga, None
                            )
                        else:
                            acc, x_s, c_s, tres_cur, sok_s, fe_cur, cv_cur, cc_cur, cp_cur, sr_cur, n2_cur = (
                                acc_1, x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, sr_1, n2_v
                            )

                        l_try = jnp.where(acc, jnp.maximum(l * jnp.float32(0.45), jnp.float32(1e-3)), jnp.minimum(l * jnp.float32(3.5), jnp.float32(20.0)))
                        x_cur = jnp.where(acc, x_s, x)
                        c_cur = jnp.where(acc, c_s, c0_val)
                        sok_cur = acc & sok_s

                        # 3. Kantorovich contraction-gated Shamanskii Chord-LM substeps
                        if M_CHORD > 0:
                            def chord_cond(cc):
                                return (cc[0] < M_CHORD) & cc[1]

                            def chord_body(cc):
                                m_idx, _, xc, cost_c, tres_c, sok_c, fe_c, cv_c, cc_c, cp_c, sr_c, n2_prev = cc
                                g_j = _cached_grad_chord_var(J_cache, tres_c, xc, n_b, var_mask)
                                dx_j = _clip_step_var(-chol_solve_eq(Linv_eq, inv_d, g_j) * var_mask, al_b, tr_al_cur, n_b)
                                n2_j = jnp.sum(dx_j * dx_j)
                                try_ch = (n2_j <= contract2 * n2_prev) & (n2_j > jnp.float32(1e-12))

                                def _eval_ch(_):
                                    x_n = xc + dx_j
                                    c_n, tres_n, sok_n, fe_n, cv_n, cc_n, cp_n, sr_n = _dispatch_eval(
                                        stage, x_n, w, mu, use_al, thr_b, use_hom, stage_ctx
                                    )
                                    acc_n = c_n < cost_c
                                    x_o = jnp.where(acc_n, x_n, xc)
                                    c_o = jnp.where(acc_n, c_n, cost_c)
                                    tr_o = jax.tree_util.tree_map(lambda a, b: jnp.where(acc_n, a, b), tres_n, tres_c)
                                    sok_o = (acc_n & sok_n) | ((~acc_n) & sok_c)
                                    fe_o = jnp.where(acc_n, fe_n, fe_c)
                                    cv_o = jnp.where(acc_n, cv_n, cv_c)
                                    cc_o = jnp.where(acc_n, cc_n, cc_c)
                                    cp_o = jnp.where(acc_n, cp_n, cp_c)
                                    sr_o = jnp.where(acc_n, sr_n, sr_c)
                                    cont_n = acc_n & (c_n < jnp.float32(0.85) * cost_c) & (~sok_n)
                                    return cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, sr_o, n2_j

                                def _skip_ch(_):
                                    return jnp.bool_(False), xc, cost_c, tres_c, sok_c, fe_c, cv_c, cc_c, cp_c, sr_c, n2_prev

                                cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, sr_o, n2_o = jax.lax.cond(
                                    try_ch, _eval_ch, _skip_ch, None
                                )
                                return m_idx + jnp.int32(1), cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, sr_o, n2_o

                            start_chord = acc & (~sok_cur) & can_chord & (c_cur < jnp.float32(0.90) * c0_val)
                            cc_init = (jnp.int32(0), start_chord, x_cur, c_cur, tres_cur, sok_cur, fe_cur, cv_cur, cc_cur, cp_cur, sr_cur, n2_cur)
                            cc_out = jax.lax.while_loop(chord_cond, chord_body, cc_init)
                            _, _, x_try, _, _, stage_ok, fe_t, cv_t, cc_t, cp_t, sr_t, _ = cc_out
                        else:
                            x_try, stage_ok, fe_t, cv_t, cc_t, cp_t, sr_t = x_cur, sok_cur, fe_cur, cv_cur, cc_cur, cp_cur, sr_cur

                        # 4. Adaptive stage promotion & zero-waste certified exit checking
                        stalled = (~acc) & (l_try >= jnp.float32(10.0))
                        end_s16 = (stage == 0) & (stage_ok | (k_stage >= s16_cap) | stalled)
                        end_s24 = (stage == 1) & (stage_ok | (k_stage >= s24_cap) | stalled)
                        promote = end_s16 | end_s24

                        need_exact_chk = jax.lax.cond(
                            stage == 0,
                            lambda _: stage_ok,
                            lambda _: jax.lax.cond(
                                stage == 1,
                                lambda __: stage_ok,
                                lambda __: stage_ok | ((k_stage % 4) == 3) | ((~acc) & (l >= jnp.float32(19.99))) | (k == max_steps - 1),
                                None,
                            ),
                            None,
                        )
                        need_w_only = (promote & (~need_exact_chk)) | ((stage == 2) & (~need_exact_chk))

                        def do_exact_check(z):
                            xt, lt = z

                            def _eval_s30_fast(___):
                                m_cc, m_cp = eval_cc_cp_30(xt, mr_u, surf30, sym_ctx)
                                return metrics_to_viol4_var(m_cc, m_cp, cv_t, fe_t, sr_t, req)

                            def _eval_full(___):
                                m_cc, m_cp, m_cv, m_fe, m_sr = eval_metrics_30(xt, mr_u, surf30, sym_ctx, surf_dual=surf30_dual)
                                return metrics_to_viol4_var(m_cc, m_cp, m_cv, m_fe, m_sr, req)

                            v4_t = jax.lax.cond((stage == 2) & acc, _eval_s30_fast, _eval_full, None)
                            vt = jnp.max(v4_t)
                            vr_t = jnp.max(v4_t - esc_margin)
                            vr_b = jnp.max(bv4 - esc_margin)
                            feas_t = vr_t <= jnp.float32(0.0)
                            feas_b = vr_b <= jnp.float32(0.0)
                            better = (feas_t & (~feas_b)) | (
                                (feas_t == feas_b) & ((vr_t < vr_b) | ((vr_t == vr_b) & (vt < bv)))
                            )
                            ok_nom = (vr_t < vr_b + jnp.float32(0.05)) | (vt < bv + jnp.float32(0.05))
                            ok_al = (vr_t < vr_b * jnp.float32(1.02) + jnp.float32(0.05)) | (
                                jnp.sum(jnp.maximum(jnp.float32(0.0), v4_t - al_target) ** 2)
                                < jnp.sum(jnp.maximum(jnp.float32(0.0), v4 - al_target) ** 2) * jnp.float32(0.98)
                            )
                            ok_step = (al_b & ok_al) | ((~al_b) & ok_nom)
                            nbx = jnp.where(better, xt, bx)
                            nbv = jnp.where(better, vt, bv)
                            nbv4 = jnp.where(better, v4_t, bv4)
                            nx = jnp.where(ok_step, xt, bx)
                            nl_chk = jnp.where(ok_step, lt, jnp.minimum(l * jnp.float32(4.0), jnp.float32(20.0)))
                            nv4 = jnp.where(ok_step, v4_t, jnp.where(al_b, bv4, v4))

                            vr_al = jnp.maximum(jnp.float32(0.0), nv4 - al_target)
                            nmu_al = jnp.clip(
                                mu + jnp.float32(0.15) * jnp.minimum(vr_al, jnp.float32(0.25))
                                - jnp.where(vr_al <= 0.0, jnp.float32(0.025), jnp.float32(0.0)),
                                jnp.float32(0.0),
                                mu_max,
                            )
                            nmu = jnp.where(al_b, nmu_al, mu)
                            nw_nom = jnp.where(nv4 > 0.0, jnp.minimum(w * jnp.float32(1.4), jnp.float32(800.0)), w)
                            nw_al = jnp.where(
                                vr_al > 0.0,
                                jnp.minimum(w * jnp.float32(1.35), w_cap),
                                jnp.maximum(w * w_decay, w_floor),
                            )
                            nw = jnp.where(al_b, nw_al, nw_nom)

                            nstage = jnp.where(promote, stage + jnp.int32(1), stage)
                            nk_stage = jnp.where(promote, jnp.int32(0), k_stage + jnp.int32(1))
                            nl = jnp.where(promote, jnp.float32(0.03), nl_chk)

                            fixed_pt = (
                                (stage == 2)
                                & (k_stage >= 1)
                                & ((~acc) | (~ok_step))
                                & (l >= jnp.float32(19.99))
                                & (jnp.max(jnp.abs(nw - w)) <= jnp.float32(0.0))
                                & (jnp.max(jnp.abs(nmu - mu)) <= jnp.float32(0.0))
                                & (jnp.max(jnp.abs(nx - x)) <= jnp.float32(0.0))
                            )
                            nk = jnp.where(fixed_pt, max_steps, k + jnp.int32(1))
                            return nx, nw, nmu, nl, nk, nstage, nk_stage, nbx, nbv, nv4, nbv4

                        def skip_or_w_update(z):
                            xt, lt = z
                            v4_est = jnp.where(acc, metrics_to_viol4_var(cc_t, cp_t, cv_t, fe_t, sr_t, req), v4)
                            vr_est = jnp.maximum(jnp.float32(0.0), v4_est - al_target)
                            nw_nom = jnp.where(need_w_only & (v4_est > 0.0), jnp.minimum(w * jnp.float32(1.4), jnp.float32(800.0)), w)
                            nw_al = jnp.where(
                                need_w_only,
                                jnp.where(vr_est > 0.0, jnp.minimum(w * jnp.float32(1.35), w_cap), jnp.maximum(w * w_decay, w_floor)),
                                w,
                            )
                            nw = jnp.where(al_b, nw_al, nw_nom)
                            nmu_est = jnp.clip(
                                mu + jnp.float32(0.12) * jnp.minimum(vr_est, jnp.float32(0.25))
                                - jnp.where(vr_est <= 0.0, jnp.float32(0.025), jnp.float32(0.0)),
                                jnp.float32(0.0),
                                mu_max,
                            )
                            nmu = jnp.where(al_b & need_w_only, nmu_est, mu)
                            nstage = jnp.where(promote, stage + jnp.int32(1), stage)
                            nk_stage = jnp.where(promote, jnp.int32(0), k_stage + jnp.int32(1))
                            nl = jnp.where(promote, jnp.float32(0.03), lt)
                            return xt, nw, nmu, nl, k + jnp.int32(1), nstage, nk_stage, bx, bv, v4, bv4

                        return jax.lax.cond(need_exact_chk, do_exact_check, skip_or_w_update, (x_try, l_try))

                    init = (x_init, w_init, jnp.zeros(4, jnp.float32), lam0, jnp.int32(0), start_stage, jnp.int32(0), x_init, bv0, v4_init, bv4_0)
                    out = jax.lax.while_loop(cond, body, init)
                    return out[7], out[8], out[10]

                req_init = req.at[1].set(cp_eff)

                def mk_so(dm):
                    xs_full = smooth_circ_init_var(b_rcos, b_zsin, req, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b].reshape(N_CM), xs_full[N_MAX * 45:][:n_b]]).astype(jnp.float32)

                def mk_sh(dm):
                    xs_full = smooth_offset_init_var(b_rcos, b_zsin, req_init, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b].reshape(N_CM), xs_full[N_MAX * 45:][:n_b]]).astype(jnp.float32)

                def att_cond(c):
                    return (c[2] < 5) & ((c[2] == 0) | ((c[2] < 3) & (c[4] > jnp.float32(0.0))) | ((c[2] >= 3) & (c[3] > jnp.float32(0.0))))

                def att_body(c):
                    xb, bvb, att, bvr, bvs, bv4_b = c
                    xs = jax.lax.cond(
                        att == 0,
                        lambda ___: x0,
                        lambda ___: jax.lax.cond(
                            att == 1,
                            lambda ____: mk_so(1.25),
                            lambda ____: jax.lax.cond(
                                att == 2,
                                lambda _____: mk_sh(1.25),
                                lambda _____: jax.lax.cond(att == 3, lambda ______: xb, lambda ______: mk_so(1.25), None),
                                None,
                            ),
                            None,
                        ),
                        None,
                    )
                    # Skip expensive v4_30(xs) on geometric seeds (init_exact_f=0.0, dummy v4=[50,0,0,0])
                    v4_s = jax.lax.cond(
                        att == 0,
                        lambda ___: v4_x0,
                        lambda ___: jax.lax.cond(
                            att == 3,
                            lambda ____: bv4_b,
                            lambda ____: jnp.array([50.0, 0.0, 0.0, 0.0], jnp.float32),
                            None,
                        ),
                        None,
                    )
                    init_exact_f = jnp.where((att == 3) | ((att == 0) & maybe_ok0), jnp.float32(1.0), jnp.float32(0.0))
                    mode = jnp.where(att < 3, jnp.int32(0), jnp.where(att == 3, jnp.int32(1), jnp.int32(2)))
                    start_stage = jnp.where(att == 3, jnp.int32(2), jnp.int32(0))
                    lam0 = jnp.where(att == 4, jnp.float32(0.25), jnp.where((att == 1) | (att == 2), jnp.float32(0.25), jnp.float32(0.05)))
                    xt, bvt, bv4_t = run_lm(xs, v4_s, mode, start_stage, lam0, init_exact_f)
                    vrt = jnp.max(bv4_t - esc_margin).astype(jnp.float32)
                    vst = jnp.max(bv4_t - att_stop).astype(jnp.float32)
                    feas_t = vrt <= jnp.float32(0.0)
                    feas_b = bvr <= jnp.float32(0.0)
                    better = (feas_t & (~feas_b)) | (
                        (feas_t == feas_b) & ((vrt < bvr) | ((vrt == bvr) & (bvt < bvb)))
                    )
                    return (
                        jnp.where(better, xt, xb),
                        jnp.where(better, bvt, bvb),
                        att + jnp.int32(1),
                        jnp.where(better, vrt, bvr),
                        jnp.where(better, vst, bvs),
                        jnp.where(better, bv4_t, bv4_b),
                    )

                out = jax.lax.while_loop(
                    att_cond,
                    att_body,
                    (x0, jnp.float32(1e9), jnp.int32(0), jnp.float32(1e9), jnp.float32(1e9), v4_x0),
                )
                return out[0]

            return jax.lax.cond(ok0_exact, lambda __: x0, run_fallback, None)

        xf = jax.lax.cond(ok0_fast, lambda _: x0, check_tier0b_or_fb, None)
        cm_pad = jnp.pad(xf[:N_CM].reshape(n_b, 3, 15), ((0, N_MAX - n_b), (0, 0), (0, 0))) if n_b < N_MAX else xf[:N_CM].reshape(n_b, 3, 15)
        cu_pad = jnp.pad(xf[N_CM:], ((0, N_MAX - n_b),)) if n_b < N_MAX else xf[N_CM:]
        return cm_pad, cu_pad
    return run_bucket


eval_surf_16 = make_surf_geom(16, 16)
eval_surf_24 = make_surf_geom(24, 24)
eval_surf_30 = make_surf_geom(30, 30)
eval_surf_30_dual = make_surf_geom(30, 30, stagger=True)

solve_c4 = make_bucket_solver(10, 4)
solve_c5_lo = make_bucket_solver(6, 5)
solve_c5_hi = make_bucket_solver(10, 5)
solve_large = make_bucket_solver(10, 8)


def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    # Clamp OOD requirements strictly for the warm-start MLP (e.g. req_cv=126..840 on loose shapes),
    # while keeping exact unmodified reqs[:4] for all LM physics and certification gates!
    reqs_nn = jnp.array([
        jnp.clip(reqs[0], jnp.float32(0.05), jnp.float32(2.0)),
        jnp.clip(reqs[1], jnp.float32(0.05), jnp.float32(2.5)),
        jnp.clip(reqs[2], jnp.float32(0.5), jnp.float32(12.0)),
        jnp.clip(reqs[3], jnp.float32(0.002), jnp.float32(1.0)),
    ], jnp.float32)
    cx, cy, cz, cur, _, mr_u, _ = forward_var(v8_p, b_rcos, b_zsin, reqs_nn, nfp, ncoils)
    x0_full = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
    # Compute ONLY surf16 upfront so Stage-0A exits pay ~2ms instead of computing 24/30/dual grids!
    surf16 = eval_surf_16(rc_n, zs_n, nfp)
    cm_f, cu_f = jax.lax.cond(
        ncoils <= 4,
        lambda _: solve_c4(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, rc_n, zs_n, surf16),
        lambda _: jax.lax.cond(
            ncoils <= 5,
            lambda __: jax.lax.cond(
                nfp <= 3,
                lambda ___: solve_c5_lo(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, rc_n, zs_n, surf16),
                lambda ___: solve_c5_hi(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, rc_n, zs_n, surf16),
                None,
            ),
            lambda __: solve_large(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, rc_n, zs_n, surf16),
            None,
        ),
        None,
    )
    cm_f = cm_f * R0; cu_f = cu_f * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cu_f


if __name__ == "__main__":
    print(
        f"Tracing fresh_lm_var_v13 (K_FE={K_FE}, K_CC1={K_CC1}, K_CC2={K_CC2}, K_CP={K_CP}, "
        f"K_CV={K_CV}, P_ARC={P_ARC}, M_CHORD={M_CHORD}, GA={USE_GA})...",
        flush=True,
    )
    m = to_onnx(solve_full, [
        jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32),
    ], model_name="fresh_lm_var_v13", opset=17)

    def rename_var_rec(g, old, new):
        for node in g.node:
            for i, x in enumerate(node.input):
                if x == old: node.input[i] = new
            for i, x in enumerate(node.output):
                if x == old: node.output[i] = new
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH: rename_var_rec(attr.g, old, new)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs: rename_var_rec(sg, old, new)

    for inp, nm in zip(m.graph.input, ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "nfp_i32", "ncoils_i32"]):
        old = inp.name; inp.name = nm; rename_var_rec(m.graph, old, nm)
    m.graph.input[3].name = "n_field_periods"; m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.input[4].name = "n_coils_per_half_period"; m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.node.insert(0, helper.make_node("Cast", ["n_coils_per_half_period"], ["ncoils_i32"], to=TensorProto.INT32, name="cast_nc"))
    m.graph.node.insert(0, helper.make_node("Cast", ["n_field_periods"], ["nfp_i32"], to=TensorProto.INT32, name="cast_nfp"))

    def fix_reduces(g, inits):
        for n in g.node:
            if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
                axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
                if isinstance(axes, int): axes = [axes]
                n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
                del n.input[1]
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    sub = dict(inits); sub.update({i.name: i for i in attr.g.initializer})
                    fix_reduces(attr.g, sub)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        sub = dict(inits); sub.update({i.name: i for i in sg.initializer})
                        fix_reduces(sg, sub)
    fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

    # Hardened lexical-scoped unused-initializer pruning (tracks nested sg.output)
    def prune_unused_inits(g):
        used = set(o.name for o in g.output)
        def collect_used(sg):
            used.update(o.name for o in sg.output)
            for n in sg.node:
                used.update(n.input)
                for attr in n.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH: collect_used(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for ssg in attr.graphs: collect_used(ssg)
        collect_used(g)
        for idx in range(len(g.initializer) - 1, -1, -1):
            if g.initializer[idx].name not in used:
                del g.initializer[idx]
        for n in g.node:
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH: prune_unused_inits(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs: prune_unused_inits(sg)
    prune_unused_inits(m.graph)

    raw_outs = [o.name for o in m.graph.output]
    m.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name="sl_start"))
    m.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name="sl_axis"))
    m.graph.node.append(helper.make_node("Unsqueeze", ["n_coils_per_half_period", "sl_axis"], ["sl_end"], name="sl_unsq"))
    for raw, fin in zip(raw_outs, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
        m.graph.node.append(helper.make_node("Slice", [raw, "sl_start", "sl_end", "sl_axis"], [fin], name=f"sl_{fin}"))
    del m.graph.output[:]
    m.graph.output.extend([
        helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, ["n_coils", 15]),
        helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, ["n_coils", 15]),
        helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, ["n_coils", 15]),
        helper.make_tensor_value_info("currents", TensorProto.FLOAT, ["n_coils"]),
    ])

    # Scope-safe topological SSA & node name compaction (zero semantic change, reclaims ~15-20 MiB)
    def compact_onnx_names(model):
        tid = [0]
        nid = [0]
        keep = {x.name for x in model.graph.input} | {x.name for x in model.graph.output} | {""}

        def new_t():
            tid[0] += 1
            return f"t{tid[0]}"

        def new_n():
            nid[0] += 1
            return f"n{nid[0]}"

        def rewrite(g, parent_map, is_root=False):
            lmap = dict(parent_map)
            if is_root:
                for inp in g.input:
                    lmap[inp.name] = inp.name
                for out in g.output:
                    lmap[out.name] = out.name
            else:
                for inp in g.input:
                    if inp.name:
                        lmap[inp.name] = new_t()
                        inp.name = lmap[inp.name]
            for init in g.initializer:
                if init.name:
                    lmap[init.name] = init.name if (is_root and init.name in keep) else new_t()
                    init.name = lmap[init.name]
            for node in g.node:
                node.name = new_n()
                for i, inp_name in enumerate(node.input):
                    if inp_name in lmap:
                        node.input[i] = lmap[inp_name]
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        rewrite(attr.g, lmap, is_root=False)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sg in attr.graphs:
                            rewrite(sg, lmap, is_root=False)
                for i, out_name in enumerate(node.output):
                    if out_name:
                        if is_root and out_name in keep:
                            lmap[out_name] = out_name
                        else:
                            lmap[out_name] = new_t()
                        node.output[i] = lmap[out_name]
            for out in g.output:
                if out.name in lmap:
                    out.name = lmap[out.name]
            for vi in g.value_info:
                if vi.name in lmap:
                    vi.name = lmap[vi.name]
            if not is_root:
                g.name = new_n()

        rewrite(model.graph, {}, is_root=True)

    compact_onnx_names(m)

    # Keep pure FP32 when <= 46 MiB (avoids FP16 Cast latency!)
    raw_bytes = len(m.SerializeToString())
    if raw_bytes > 46 * 1024 * 1024:
        def compress_fp16_rec(g):
            for idx in range(len(g.initializer) - 1, -1, -1):
                init = g.initializer[idx]; arr = numpy_helper.to_array(init)
                if arr.dtype == np.float32 and arr.nbytes >= 400_000:
                    wname = init.name; del g.initializer[idx]; hname = wname + "_f16"
                    g.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
                    g.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))
            for node in g.node:
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH: compress_fp16_rec(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sg in attr.graphs: compress_fp16_rec(sg)
        compress_fp16_rec(m.graph)

    m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape,variable_shape"))
    import argparse
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--out", type=str, default="")
    _a, _ = _ap.parse_known_args()
    out = _a.out or os.environ.get("HQ_ONNX_OUT") or str(Path(os.environ.get("HQ_ARTIFACTS_DIR", Path.home() / "coilstellaration-work")) / "onnx" / "fresh_lm_var_candidate.onnx")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out)
    print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB (raw={raw_bytes/1e6:.2f} MB)", flush=True)
