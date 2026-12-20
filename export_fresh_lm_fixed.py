import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

_REPO_DIR = Path(__file__).resolve().parent
for _p in (str(_REPO_DIR), str(_REPO_DIR / "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np
import jax
import jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx

from paths import checkpoint as resolve_checkpoint
from train_coil_equiv_v9 import forward_v9
from smooth_eqI_mod import smooth_offset_init
import train_step4_v3_nedo as base

# ---- Fixed-shape (nfp=3, ncoils=5) symmetry constants ----
_R_list, _s_list = [], []
for _k in range(3):
    _a = 2.0 * np.pi * _k / 3.0
    _ca, _sa = np.cos(_a), np.sin(_a)
    _R_list.append(np.array([[_ca, -_sa, 0.0], [_sa, _ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    _s_list.append(1.0)
    _R_list.append(np.array([[_ca, _sa, 0.0], [_sa, -_ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    _s_list.append(-1.0)

R_sym = jnp.asarray(np.stack(_R_list, 0), jnp.float32)  # (6, 3, 3)
s_sym = jnp.asarray(np.array(_s_list, np.float32), jnp.float32)  # (6,)
R00 = R_sym[:, 0, 0]
R01 = R_sym[:, 0, 1]
R10 = R_sym[:, 1, 0]
R11 = R_sym[:, 1, 1]
R22 = R_sym[:, 2, 2]
R_MAT5 = jnp.stack([R00, R10, R01, R11, R22], axis=0)  # (5, 6)
R_MAT6 = jnp.stack([jnp.ones(6, jnp.float32), R00, R10, R01, R11, R22], axis=0)  # (6, 6)
eye5 = jnp.eye(5, dtype=jnp.float32)
SAME_C0 = jnp.arange(5)[:, None, None, None] == jnp.arange(5)[None, None, :, None]
SELF_COIL_30 = jnp.arange(5)[:, None, None] == jnp.arange(30)[None, None, :]

_ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * _ns ** 2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([
    jnp.broadcast_to((1.0 + 0.05 * _ns ** 2)[None, None, :], (5, 3, 15)).reshape(-1),
    jnp.ones(5, dtype=jnp.float32),
])

# ---- Active-row compression & Shamanskii-Geodesic LM parameters ----
K_FE = int(os.environ.get("PROXIMA_K_FE", "160"))
K_CC = 64
K_CP = 64
K_CV = 32
P_ARC = int(os.environ.get("PROXIMA_P_ARC", "48"))
M_CHORD = int(os.environ.get("PROXIMA_M_CHORD", "2"))
CHORD_CONTRACT = float(os.environ.get("PROXIMA_CHORD_CONTRACT", "0.55"))
USE_GA = os.environ.get("PROXIMA_USE_GA", "1") != "0"
MAX_RETRIES = int(os.environ.get("PROXIMA_MAX_RETRIES", "0"))
S16_MAX_STEPS = int(os.environ.get("PROXIMA_S16_MAX", "4"))
S24_MAX_STEPS = int(os.environ.get("PROXIMA_S24_MAX", "3"))
S16_OFF_STEPS = int(os.environ.get("PROXIMA_S16_OFF", "6"))
S24_OFF_STEPS = int(os.environ.get("PROXIMA_S24_OFF", "4"))
MAX_P_CC = 112
MAX_S = 900

_dB_arc_base = jnp.asarray(
    base.precompute_bases(5, 9, n_modes=15, n_pts=P_ARC, n_th=4, n_ze=4, nfp=3)[1],
    jnp.float32,
)


def _pad1d(a, target_len):
    n = a.shape[0]
    if n == target_len:
        return a
    return jnp.concatenate([a, jnp.zeros((target_len - n,), a.dtype)], axis=0)


def _pad2d_last(a, target_len):
    n = a.shape[1]
    if n == target_len:
        return a
    return jnp.concatenate([a, jnp.zeros((a.shape[0], target_len - n), a.dtype)], axis=1)


def precompute_halfperiod_surf(n_pol, n_tor, n_th, n_ze, nfp=3, stagger=False):
    N_tor = (n_tor - 1) // 2
    if stagger:
        th = (np.arange(n_th, dtype=np.float64) + 0.5) * (2.0 * np.pi / n_th)
        ze = (np.arange(n_ze, dtype=np.float64) + 0.5) * (np.pi / (nfp * n_ze))
    else:
        th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
        ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return [jnp.asarray(x, jnp.float32) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]


def make_surf_geom(n_th, n_ze, stagger=False):
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(
        5, 9, n_th, n_ze, 3, stagger=stagger
    )

    def eval_surf(rc_n, zs_n):
        R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
        dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
        sx_1, sy_1, sz_1 = R_s * cos_ze, R_s * sin_ze, Z_s
        sx, sy, sz = sx_1[:, None], sy_1[:, None], sz_1[:, None]
        ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
        ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
        nvx = ethy * ezez - ethz * ezey
        nvy = ethz * ezex - ethx * ezez
        nvz = ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
        nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
        mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
        neg_S = jnp.stack([-sx_1, -sy_1, -sz_1], axis=1)
        neg2_S = jnp.float32(-2.0) * jnp.stack([sx_1, sy_1, sz_1], axis=1)
        s2 = (sx_1 * sx_1 + sy_1 * sy_1 + sz_1 * sz_1)[:, None]
        return sx, sy, sz, nx, ny, nz, neg_S, neg2_S, s2, mr_unit

    return eval_surf


def chol_factor_inv(M):
    """Exact recursive BLAS-3 Cholesky inverse L^{-1} (zero ONNX Loop/ScatterND, ~1.5ms on 1-core ORT)."""
    n = M.shape[0]
    if n == 1:
        return 1.0 / jnp.sqrt(jnp.maximum(M, 1e-8))
    if n == 2:
        l00 = jnp.sqrt(jnp.maximum(M[0, 0], 1e-8))
        i00 = 1.0 / l00
        l10 = M[1, 0] * i00
        l11 = jnp.sqrt(jnp.maximum(M[1, 1] - l10 * l10, 1e-8))
        i11 = 1.0 / l11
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


def _sym_coords(cx5, cy5, cz5):
    apx = R00[:, None, None] * cx5 + R01[:, None, None] * cy5
    apy = R10[:, None, None] * cx5 + R11[:, None, None] * cy5
    apz = R22[:, None, None] * cz5
    return apx, apy, apz


def _biotsavart_fe_sgemm(cm, ci, B_bs, dB_bs_dt, surf):
    """Exact BLAS-3 SGEMM Biot-Savart normal field error (~1.5ms on 30x30, ~1e-6 FP32 error)."""
    sx, sy, sz, nx, ny, nz, _, neg2_S, s2, _ = surf
    P = B_bs.shape[1]
    M_bs = 30 * P
    c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
    dc0x, dc0y, dc0z = cm[:, 0, :] @ dB_bs_dt, cm[:, 1, :] @ dB_bs_dt, cm[:, 2, :] @ dB_bs_dt
    px, py, pz = _sym_coords(c0x, c0y, c0z)
    dlx, dly, dlz = _sym_coords(dc0x, dc0y, dc0z)
    pxf, pyf, pzf = px.reshape(M_bs), py.reshape(M_bs), pz.reshape(M_bs)
    dlxf, dlyf, dlzf = dlx.reshape(M_bs), dly.reshape(M_bs), dlz.reshape(M_bs)
    I_rep = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(30), P)[None, :]
    P_mat = jnp.stack([pxf, pyf, pzf], axis=0)  # (3, M_bs)
    p2 = (pxf * pxf + pyf * pyf + pzf * pzf)[None, :]
    d2 = jnp.maximum(s2 + p2 + neg2_S @ P_mat, 1e-8)
    r_inv = jax.lax.rsqrt(d2)
    ww = I_rep * (r_inv * r_inv * r_inv)
    Q = jnp.stack([
        dlxf, dlyf, dlzf,
        dlyf * pzf - dlzf * pyf,
        dlzf * pxf - dlxf * pzf,
        dlxf * pyf - dlyf * pxf,
    ], axis=1)  # (M_bs, 6)
    UV = ww @ Q  # (S, 6)
    Bx = sz[:, 0] * UV[:, 1] - sy[:, 0] * UV[:, 2] - UV[:, 3]
    By = sx[:, 0] * UV[:, 2] - sz[:, 0] * UV[:, 0] - UV[:, 4]
    Bz = sy[:, 0] * UV[:, 0] - sx[:, 0] * UV[:, 1] - UV[:, 5]
    fe = (Bx * nx[:, 0] + By * ny[:, 0] + Bz * nz[:, 0]) * jax.lax.rsqrt(Bx * Bx + By * By + Bz * Bz + 1e-12)
    return fe


def _closest_cp_cc_sgemm(cc0x, cc0y, cc0z, neg_S, P_cc):
    """Exact full-resolution nearest-neighbor search (used inside eval_metrics_30 / eval_cc_cp_30)."""
    N_C0 = 5 * P_cc
    M_cc = 30 * P_cc
    apx, apy, apz = _sym_coords(cc0x, cc0y, cc0z)
    apx30, apy30, apz30 = apx.reshape(30, P_cc), apy.reshape(30, P_cc), apz.reshape(30, P_cc)
    apx1, apy1, apz1 = apx30.reshape(M_cc), apy30.reshape(M_cc), apz30.reshape(M_cc)
    A_T = jnp.stack([apx1, apy1, apz1], axis=0)  # (3, M_cc)
    ha2 = jnp.float32(0.5) * (apx1 * apx1 + apy1 * apy1 + apz1 * apz1)

    idx_cp = jnp.argmin(neg_S @ A_T + ha2[None, :], axis=1)

    c0x1, c0y1, c0z1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0 = jnp.stack([-c0x1, -c0y1, -c0z1], axis=1)

    s0 = neg_C0 @ A_T[:, :N_C0] + ha2[None, :N_C0]
    s0_m = jnp.where(SAME_C0, jnp.float32(1e9), s0.reshape(5, P_cc, 5, P_cc)).reshape(N_C0, N_C0)
    idx_0 = jnp.argmin(s0_m, axis=1)
    val_0 = ha2[idx_0] - (c0x1 * apx1[idx_0] + c0y1 * apy1[idx_0] + c0z1 * apz1[idx_0])

    sr = neg_C0 @ A_T[:, N_C0:] + ha2[None, N_C0:]
    idx_r = jnp.argmin(sr, axis=1) + jnp.int32(N_C0)
    val_r = ha2[idx_r] - (c0x1 * apx1[idx_r] + c0y1 * apy1[idx_r] + c0z1 * apz1[idx_r])
    idx_cc = jnp.where(val_0 < val_r, idx_0, idx_r).reshape(5, P_cc)
    return idx_cp, idx_cc, apx30, apy30, apz30, apx1, apy1, apz1


def _closest_cp_cc_c2f(cc0x, cc0y, cc0z, neg_S, P_cc, stride=4):
    """2-stage Top-2-coil coarse-to-fine nearest-neighbor search (2.5x faster in s30_asm, exact across coil boundaries)."""
    if stride <= 1:
        return _closest_cp_cc_sgemm(cc0x, cc0y, cc0z, neg_S, P_cc)
    P_c = P_cc // stride
    N_C0 = 5 * P_cc
    M_cc = 30 * P_cc
    M_c = 30 * P_c
    apx, apy, apz = _sym_coords(cc0x, cc0y, cc0z)
    apx30, apy30, apz30 = apx.reshape(30, P_cc), apy.reshape(30, P_cc), apz.reshape(30, P_cc)
    apx1, apy1, apz1 = apx30.reshape(M_cc), apy30.reshape(M_cc), apz30.reshape(M_cc)

    apx_c = apx30[:, ::stride].reshape(M_c)
    apy_c = apy30[:, ::stride].reshape(M_c)
    apz_c = apz30[:, ::stride].reshape(M_c)
    Ac_T = jnp.stack([apx_c, apy_c, apz_c], axis=0)  # (3, M_c)
    ha2_c = jnp.float32(0.5) * (apx_c * apx_c + apy_c * apy_c + apz_c * apz_c)
    half_w = stride - 1
    offs = jnp.arange(-half_w, half_w + 1, dtype=jnp.int32)  # (W,)
    W = offs.shape[0]
    S = neg_S.shape[0]

    # cp: coarse (S, 30, P_c) -> Top-2 coils x W local fine points = 2*W exact candidates
    sc_cp = (neg_S @ Ac_T + ha2_c[None, :]).reshape(S, 30, P_c)
    q_cp_per_coil = jnp.argmin(sc_cp, axis=-1)  # (S, 30)
    d_cp_per_coil = jnp.min(sc_cp, axis=-1)     # (S, 30)
    _, c_cp_top2 = jax.lax.top_k(-d_cp_per_coil, 2)  # (S, 2)
    q_cp_top2 = jnp.take_along_axis(q_cp_per_coil, c_cp_top2, axis=-1)  # (S, 2)
    cp_coils_cand = jnp.repeat(c_cp_top2, W, axis=1)  # (S, 2*W)
    cp_q_cand = (((q_cp_top2 * stride)[:, :, None] + offs[None, None, :]) % P_cc).reshape(S, 2 * W)
    cx_f = apx30[cp_coils_cand, cp_q_cand]
    cy_f = apy30[cp_coils_cand, cp_q_cand]
    cz_f = apz30[cp_coils_cand, cp_q_cand]
    d2_cp = (cx_f + neg_S[:, 0:1]) ** 2 + (cy_f + neg_S[:, 1:2]) ** 2 + (cz_f + neg_S[:, 2:3]) ** 2
    best_cp = jnp.argmin(d2_cp, axis=1)
    best_coil_cp = jnp.take_along_axis(cp_coils_cand, best_cp[:, None], axis=1)[:, 0]
    best_q_cp = jnp.take_along_axis(cp_q_cand, best_cp[:, None], axis=1)[:, 0]
    idx_cp = best_coil_cp * P_cc + best_q_cp

    # cc: coarse (5, P_cc, 30, P_c) -> Top-2 distinct non-self coils x W local fine points
    c0x1, c0y1, c0z1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0 = jnp.stack([-c0x1, -c0y1, -c0z1], axis=1)
    sc_cc = (neg_C0 @ Ac_T + ha2_c[None, :]).reshape(5, P_cc, 30, P_c)
    q_cc_per_coil = jnp.argmin(sc_cc, axis=-1).reshape(N_C0, 30)
    d_cc_per_coil = jnp.where(SELF_COIL_30, jnp.float32(1e9), jnp.min(sc_cc, axis=-1)).reshape(N_C0, 30)
    _, c_cc_top2 = jax.lax.top_k(-d_cc_per_coil, 2)  # (N_C0, 2)
    q_cc_top2 = jnp.take_along_axis(q_cc_per_coil, c_cc_top2, axis=-1)  # (N_C0, 2)
    cc_coils_cand = jnp.repeat(c_cc_top2, W, axis=1)  # (N_C0, 2*W)
    cc_q_cand = (((q_cc_top2 * stride)[:, :, None] + offs[None, None, :]) % P_cc).reshape(N_C0, 2 * W)
    ax_f = apx30[cc_coils_cand, cc_q_cand]
    ay_f = apy30[cc_coils_cand, cc_q_cand]
    az_f = apz30[cc_coils_cand, cc_q_cand]
    d2_cc = (ax_f - c0x1[:, None]) ** 2 + (ay_f - c0y1[:, None]) ** 2 + (az_f - c0z1[:, None]) ** 2
    best_cc = jnp.argmin(d2_cc, axis=1)
    best_coil_cc = jnp.take_along_axis(cc_coils_cand, best_cc[:, None], axis=1)[:, 0]
    best_q_cc = jnp.take_along_axis(cc_q_cand, best_cc[:, None], axis=1)[:, 0]
    idx_cc = (best_coil_cc * P_cc + best_q_cc).reshape(5, P_cc)
    return idx_cp, idx_cc, apx30, apy30, apz30, apx1, apy1, apz1


def _bidir_seg_proj(cx5, cy5, cz5, apx30, apy30, apz30, idx_cc, P_cc):
    cj, nq = idx_cc // P_cc, idx_cc % P_cc
    nq_f = (nq + 1) % P_cc
    nq_b = (nq - 1) % P_cc
    ax, ay, az = apx30[cj, nq], apy30[cj, nq], apz30[cj, nq]

    abx_f, aby_f, abz_f = apx30[cj, nq_f] - ax, apy30[cj, nq_f] - ay, apz30[cj, nq_f] - az
    tf = jnp.clip(
        ((cx5 - ax) * abx_f + (cy5 - ay) * aby_f + (cz5 - az) * abz_f)
        / (abx_f * abx_f + aby_f * aby_f + abz_f * abz_f + 1e-10),
        0.0,
        1.0,
    )
    dxf, dyf, dzf = cx5 - (ax + tf * abx_f), cy5 - (ay + tf * aby_f), cz5 - (az + tf * abz_f)
    d2_f = dxf * dxf + dyf * dyf + dzf * dzf

    abx_b, aby_b, abz_b = apx30[cj, nq_b] - ax, apy30[cj, nq_b] - ay, apz30[cj, nq_b] - az
    tb = jnp.clip(
        ((cx5 - ax) * abx_b + (cy5 - ay) * aby_b + (cz5 - az) * abz_b)
        / (abx_b * abx_b + aby_b * aby_b + abz_b * abz_b + 1e-10),
        0.0,
        1.0,
    )
    dxb, dyb, dzb = cx5 - (ax + tb * abx_b), cy5 - (ay + tb * aby_b), cz5 - (az + tb * abz_b)
    d2_b = dxb * dxb + dyb * dyb + dzb * dzb

    use_f = d2_f <= d2_b
    dx = jnp.where(use_f, dxf, dxb)
    dy = jnp.where(use_f, dyf, dyb)
    dz = jnp.where(use_f, dzf, dzb)
    t_seg = jnp.where(use_f, tf, tb)
    nq_end = jnp.where(use_f, nq_f, nq_b)
    d_cc = jnp.sqrt(jnp.minimum(d2_f, d2_b) + 1e-10)
    return d_cc, dx, dy, dz, cj, nq, nq_end, t_seg


def make_metrics_checker(n_th, n_ze, P_bs, P_cc, P_cv):
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_bs, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=P_cc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=P_cv, n_th=4, n_ze=4, nfp=3)
    B_bs = jnp.asarray(bases_bs[0], jnp.float32)
    dB_bs_dt = jnp.asarray(bases_bs[1], jnp.float32) * jnp.float32(2.0 * np.pi / P_bs)
    B_cc = jnp.asarray(bases_cc[0], jnp.float32)
    dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)

    def eval_cc_cp(xv, surf):
        sx, sy, sz, _, _, _, neg_S, _, _, mr_unit = surf
        cm = xv[:225].reshape(5, 3, 15)
        ccx, ccy, ccz = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        idx_cp, idx_cc, apx30, apy30, apz30, apx1, apy1, apz1 = _closest_cp_cc_sgemm(
            ccx, ccy, ccz, neg_S, P_cc
        )
        d_cc, _, _, _, _, _, _, _ = _bidir_seg_proj(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc, P_cc)
        min_cc = jnp.min(d_cc) / mr_unit
        min_cp = (
            jnp.sqrt(
                jnp.min((sx[:, 0] - apx1[idx_cp]) ** 2 + (sy[:, 0] - apy1[idx_cp]) ** 2 + (sz[:, 0] - apz1[idx_cp]) ** 2)
                + 1e-8
            )
            / mr_unit
        )
        return min_cc, min_cp

    def eval_metrics(xv, surf):
        _, _, _, _, _, _, _, _, _, mr_unit = surf
        cm = xv[:225].reshape(5, 3, 15)
        ci = xv[225:] * 1e5
        min_cc, min_cp = eval_cc_cp(xv, surf)

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        max_cv = jnp.max(jnp.sqrt(cxx * cxx + cxy * cxy + cxz * cxz + 1e-10) / (spd2 * jnp.sqrt(spd2))) * mr_unit

        fe = _biotsavart_fe_sgemm(cm, ci, B_bs, dB_bs_dt, surf)
        max_fe = jnp.max(jnp.abs(fe))
        return min_cc, min_cp, max_cv, max_fe

    return eval_metrics, eval_cc_cp


def metrics_to_viol4(min_cc, min_cp, max_cv, max_fe, reqs):
    v_cc = jnp.maximum(0.0, reqs[0] * 1.04 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.04 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.90) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.array([v_fe, v_cc, v_cp, v_cv])


def metrics_ok_x0(min_cc, min_cp, max_cv, max_fe, reqs):
    return (
        (min_cc >= reqs[0] * 1.015)
        & (min_cp >= reqs[1] * 1.015)
        & (max_cv <= reqs[2] * 0.975)
        & (max_fe <= reqs[3] * 0.91)
    )


def _so3_fe_jac_rows(
    sx_r, sy_r, sz_r, nx_r, ny_r, nz_r,
    Bx_r, By_r, Bz_r, B2_r, inv_B_r, Bn_r,
    r_inv_r, all_I, Q, c0xf, c0yf, c0zf, dc0xf, dc0yf, dc0zf,
    B_bs_T, dB_bs_dt_T, P_bs, dr_scale,
):
    """SO(3)-equivariant weighted Biot-Savart Jacobian J_fe_w (R, 230) on R selected rows."""
    R = sx_r.shape[0]
    K_bs = 5 * P_bs
    r2_inv_r = r_inv_r * r_inv_r
    inv_r3_r = r_inv_r * r2_inv_r
    ww_r = all_I * inv_r3_r

    c_b = Bn_r * inv_B_r / B2_r
    ux = (nx_r * inv_B_r - c_b * Bx_r) * dr_scale
    uy = (ny_r * inv_B_r - c_b * By_r) * dr_scale
    uz = (nz_r * inv_B_r - c_b * Bz_r) * dr_scale
    su_x, su_y, su_z = sy_r * uz - sz_r * uy, sz_r * ux - sx_r * uz, sx_r * uy - sy_r * ux
    U_mat = jnp.concatenate([su_x, su_y, su_z, -ux, -uy, -uz], axis=1)  # (R, 6)
    ucr = U_mat @ Q.T  # (R, M_bs)
    J_ci = jnp.sum((ucr * inv_r3_r).reshape(R, 6, 5, P_bs) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5

    cw = (3.0 * ucr * r2_inv_r) * ww_r
    W5 = jnp.matmul(R_MAT5[None, :, :], ww_r.reshape(R, 6, K_bs))
    C6 = jnp.matmul(R_MAT6[None, :, :], cw.reshape(R, 6, K_bs))
    W00, W10, W01, W11, W22 = W5[:, 0], W5[:, 1], W5[:, 2], W5[:, 3], W5[:, 4]
    Csum, C00, C10, C01, C11, C22 = C6[:, 0], C6[:, 1], C6[:, 2], C6[:, 3], C6[:, 4], C6[:, 5]

    qx, qy, qz = ux * W00 + uy * W10, ux * W01 + uy * W11, uz * W22
    fp_x = (sx_r * C00 + sy_r * C10 - c0xf * Csum - (qy * dc0zf - qz * dc0yf)).reshape(R, 5, P_bs)
    fp_y = (sx_r * C01 + sy_r * C11 - c0yf * Csum - (qz * dc0xf - qx * dc0zf)).reshape(R, 5, P_bs)
    fp_z = (sz_r * C22 - c0zf * Csum - (qx * dc0yf - qy * dc0xf)).reshape(R, 5, P_bs)

    fl_x = (su_x * W00 + su_y * W10 + (qy * c0zf - qz * c0yf)).reshape(R, 5, P_bs)
    fl_y = (su_x * W01 + su_y * W11 + (qz * c0xf - qx * c0zf)).reshape(R, 5, P_bs)
    fl_z = (su_z * W22 + (qx * c0yf - qy * c0xf)).reshape(R, 5, P_bs)

    fp_2d = jnp.stack([fp_x, fp_y, fp_z], axis=2).reshape(R * 15, P_bs)
    fl_2d = jnp.stack([fl_x, fl_y, fl_z], axis=2).reshape(R * 15, P_bs)
    J_cm = (fp_2d @ B_bs_T + fl_2d @ dB_bs_dt_T).reshape(R, 225)
    return jnp.concatenate([J_cm, J_ci], axis=-1)


def make_stage_components(
    n_th, n_ze, P_bs, P_cc, P_cv,
    spec_mult=1.0, cv_margin=0.88, ok_margins=(0.86, 0.84, 1.05, 1.05),
    c2f_stride=4, pad_ctx=True,
):
    """Build active-row compressed Jacobian assembler and lightweight trial evaluator for a stage."""
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_bs, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=P_cc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=P_cv, n_th=4, n_ze=4, nfp=3)
    B_bs = jnp.asarray(bases_bs[0], jnp.float32)
    dB_bs = jnp.asarray(bases_bs[1], jnp.float32)
    dt_bs = jnp.float32(2.0 * np.pi / P_bs)
    dB_bs_dt = dB_bs * dt_bs
    B_bs_T = B_bs.T
    dB_bs_dt_T = dB_bs_dt.T
    B_cc = jnp.asarray(bases_cc[0], jnp.float32)
    dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
    dB_cv_T, d2B_cv_T = dB_cv.T, d2B_cv.T

    S = n_th * n_ze
    N_cc = 5 * P_cc
    K_bs = 5 * P_bs
    M_bs = 30 * P_bs
    sr = spec_r * jnp.float32(spec_mult)
    sr2 = sr * sr
    fe_m, cv_m, cc_m, cp_m = [jnp.float32(m) for m in ok_margins]

    use_stride_arc = (P_cv % P_ARC) == 0
    arc_stride = P_cv // P_ARC if use_stride_arc else 0
    dB_arc_T = dB_cv[:, ::arc_stride].T if use_stride_arc else _dB_arc_base.T
    arc_w = jnp.float32(np.sqrt(float(P_cv) / float(P_ARC)))
    r_arc_coef = jnp.float32(0.3) * arc_w
    j_arc_coef = jnp.float32(1.5) * arc_w

    def assemble(x0, w0, surf, reqs):
        sx, sy, sz, nx, ny, nz, neg_S, neg2_S, s2, mr_unit = surf
        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        cm = x0[:225].reshape(5, 3, 15)
        ci = x0[225:] * 1e5

        ccx, ccy, ccz = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        idx_cp, idx_cc1, apx30, apy30, apz30, apx1, apy1, apz1 = _closest_cp_cc_c2f(
            ccx, ccy, ccz, neg_S, P_cc, stride=c2f_stride
        )

        # ---- 1. Exact full-grid Biot-Savart forward + Top-K_FE active-row SO(3) J_fe_w ----
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = cm[:, 0, :] @ dB_bs_dt, cm[:, 1, :] @ dB_bs_dt, cm[:, 2, :] @ dB_bs_dt
        px, py, pz = _sym_coords(c0x, c0y, c0z)
        dlx, dly, dlz = _sym_coords(dc0x, dc0y, dc0z)
        pxf, pyf, pzf = px.reshape(M_bs), py.reshape(M_bs), pz.reshape(M_bs)
        dlxf, dlyf, dlzf = dlx.reshape(M_bs), dly.reshape(M_bs), dlz.reshape(M_bs)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(30), P_bs)[None, :]

        P_mat = jnp.stack([pxf, pyf, pzf], axis=0)
        p2 = (pxf * pxf + pyf * pyf + pzf * pzf)[None, :]
        d2 = jnp.maximum(s2 + p2 + neg2_S @ P_mat, 1e-8)
        r_inv = jax.lax.rsqrt(d2)
        ww = all_I * (r_inv * r_inv * r_inv)

        Q = jnp.stack([
            dlxf, dlyf, dlzf,
            dlyf * pzf - dlzf * pyf,
            dlzf * pxf - dlxf * pzf,
            dlxf * pyf - dlyf * pxf,
        ], axis=1)
        UV = ww @ Q
        Bx = (sz[:, 0] * UV[:, 1] - sy[:, 0] * UV[:, 2] - UV[:, 3])[:, None]
        By = (sx[:, 0] * UV[:, 2] - sz[:, 0] * UV[:, 0] - UV[:, 4])[:, None]
        Bz = (sy[:, 0] * UV[:, 0] - sx[:, 0] * UV[:, 1] - UV[:, 5])[:, None]
        B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
        inv_B = jax.lax.rsqrt(B2)
        Bn = Bx * nx + By * ny + Bz * nz
        fe = (Bn * inv_B)[:, 0]

        abs_fe = jnp.abs(fe)
        r_fe = 0.02 * (fe / req_fe) + w0[0] * jnp.sign(fe) * jax.nn.relu((abs_fe - req_fe * 0.65) / req_fe)
        dr_dfe = 0.02 / req_fe + w0[0] * jnp.where(abs_fe > req_fe * 0.65, 1.0 / req_fe, 0.0)
        c0xf, c0yf, c0zf = c0x.reshape(1, K_bs), c0y.reshape(1, K_bs), c0z.reshape(1, K_bs)
        dc0xf, dc0yf, dc0zf = dc0x.reshape(1, K_bs), dc0y.reshape(1, K_bs), dc0z.reshape(1, K_bs)

        if S == K_FE:
            # Exact fit (s16 with S=256 == K_FE): 100% of rows directly without TopK or gather
            J_fe_w = _so3_fe_jac_rows(
                sx, sy, sz, nx, ny, nz, Bx, By, Bz, B2, inv_B, Bn,
                r_inv, all_I, Q, c0xf, c0yf, c0zf, dc0xf, dc0yf, dc0zf,
                B_bs_T, dB_bs_dt_T, P_bs, dr_scale=dr_dfe[:, None],
            )
            JTJ_fe = J_fe_w.T @ J_fe_w
            g_fe = J_fe_w.T @ r_fe
            sel_fe = jnp.arange(K_FE, dtype=jnp.int32)
        else:
            # Top-K_FE working-set active-row Jacobian: exact whenever n_act_fe <= K_FE,
            # and focuses 100% of curvature on the K_FE worst field-error peaks otherwise!
            _, sel_fe = jax.lax.top_k(abs_fe, K_FE)
            J_fe_w = _so3_fe_jac_rows(
                sx[sel_fe], sy[sel_fe], sz[sel_fe], nx[sel_fe], ny[sel_fe], nz[sel_fe],
                Bx[sel_fe], By[sel_fe], Bz[sel_fe], B2[sel_fe], inv_B[sel_fe], Bn[sel_fe],
                r_inv[sel_fe], all_I, Q, c0xf, c0yf, c0zf, dc0xf, dc0yf, dc0zf,
                B_bs_T, dB_bs_dt_T, P_bs, dr_scale=dr_dfe[sel_fe][:, None],
            )
            JTJ_fe = J_fe_w.T @ J_fe_w
            g_fe = J_fe_w.T @ r_fe[sel_fe]

        # ---- 2. Curvature (exact packed K_CV per coil) + Nyquist P_ARC arclength ----
        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
        curv = cr_norm / (spd * spd2)
        r_cv = w0[3] * jax.nn.relu((curv - req_cv * cv_margin) / req_cv)

        if use_stride_arc:
            dcx_a, dcy_a, dcz_a = dcx[:, ::arc_stride], dcy[:, ::arc_stride], dcz[:, ::arc_stride]
            spd_a = spd[:, ::arc_stride]
        else:
            dcx_a, dcy_a, dcz_a = cm[:, 0, :] @ _dB_arc_base, cm[:, 1, :] @ _dB_arc_base, cm[:, 2, :] @ _dB_arc_base
            spd_a = jnp.sqrt(dcx_a * dcx_a + dcy_a * dcy_a + dcz_a * dcz_a + 1e-8)
        mean_spd_a = jnp.mean(spd_a, axis=-1, keepdims=True) + 1e-6
        r_arc = r_arc_coef * (spd_a - mean_spd_a) / mean_spd_a
        arc_c = j_arc_coef / (mean_spd_a * spd_a)
        J_arc_n = jnp.stack([
            (arc_c * dcx_a)[:, :, None] * dB_arc_T[None],
            (arc_c * dcy_a)[:, :, None] * dB_arc_T[None],
            (arc_c * dcz_a)[:, :, None] * dB_arc_T[None],
        ], axis=2).reshape(5, P_ARC, 45)
        JTJ_arc_blocks = jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
        g_arc_cm = jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None]).reshape(225)

        act_cv = curv > req_cv * cv_margin
        max_act_cv = jnp.max(jnp.sum(act_cv.astype(jnp.int32), axis=-1))

        def _cv_zero(_):
            return (
                jnp.zeros((5, 45, 45), jnp.float32),
                jnp.zeros((225,), jnp.float32),
                jnp.zeros((5, K_CV, 45), jnp.float32),
                jnp.zeros((5, K_CV), jnp.int32),
                jnp.bool_(True),
            )

        def _cv_packed(_):
            _, sel = jax.lax.top_k(curv - req_cv * cv_margin, K_CV)
            curv_s = jnp.take_along_axis(curv, sel, axis=-1)
            valid = (curv_s > req_cv * cv_margin).astype(jnp.float32)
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

            w_cv_act = (w0[3] / req_cv) * valid
            inv_s3 = w_cv_act / (crn_s * spd_s * spd2_s)
            vx, vy, vz = crx_s * inv_s3, cry_s * inv_s3, crz_s * inv_s3
            gd2x, gd2y, gd2z = vy * dcz_s - vz * dcy_s, vz * dcx_s - vx * dcz_s, vx * dcy_s - vy * dcx_s
            coef_cv = 3.0 * w_cv_act * curv_s / spd2_s
            gdx_cv = (d2y_s * vz - d2z_s * vy) - coef_cv * dcx_s
            gdy_cv = (d2z_s * vx - d2x_s * vz) - coef_cv * dcy_s
            gdz_cv = (d2x_s * vy - d2y_s * vx) - coef_cv * dcz_s
            dB_s = dB_cv_T[sel]
            d2B_s = d2B_cv_T[sel]
            J_buf = jnp.stack([
                gdx_cv[:, :, None] * dB_s + gd2x[:, :, None] * d2B_s,
                gdy_cv[:, :, None] * dB_s + gd2y[:, :, None] * d2B_s,
                gdz_cv[:, :, None] * dB_s + gd2z[:, :, None] * d2B_s,
            ], axis=2).reshape(5, K_CV, 45)
            JTJ_cv = jnp.matmul(J_buf.transpose(0, 2, 1), J_buf)
            g_cv = jnp.matmul(J_buf.transpose(0, 2, 1), r_s[:, :, None]).reshape(225)
            return JTJ_cv, g_cv, J_buf, sel, jnp.bool_(True)

        def _cv_full(_):
            w_cv_act = jnp.where(act_cv, w0[3] / req_cv, 0.0)
            inv_s3 = w_cv_act / (cr_norm * spd * spd2)
            vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
            gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
            coef_cv = 3.0 * w_cv_act * curv / spd2
            gdx_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx
            gdy_cv = (d2cz * vx - d2cx * vz) - coef_cv * dcy
            gdz_cv = (d2cx * vy - d2cy * vx) - coef_cv * dcz
            J_cv_n = jnp.stack([
                gdx_cv[:, :, None] * dB_cv_T[None] + gd2x[:, :, None] * d2B_cv_T[None],
                gdy_cv[:, :, None] * dB_cv_T[None] + gd2y[:, :, None] * d2B_cv_T[None],
                gdz_cv[:, :, None] * dB_cv_T[None] + gd2z[:, :, None] * d2B_cv_T[None],
            ], axis=2).reshape(5, P_cv, 45)
            return (
                jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n),
                jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]).reshape(225),
                jnp.zeros((5, K_CV, 45), jnp.float32),
                jnp.zeros((5, K_CV), jnp.int32),
                jnp.bool_(False),
            )

        JTJ_cv_only, g_cv_only, J_cv_buf, sel_cv, can_chord_cv = jax.lax.cond(
            max_act_cv == 0,
            _cv_zero,
            lambda _: jax.lax.cond(max_act_cv <= K_CV, _cv_packed, _cv_full, None),
            None,
        )

        # ---- 3. Coil-to-plasma (exact packed K_CP rows) ----
        dpx, dpy, dpz = sx[:, 0] - apx1[idx_cp], sy[:, 0] - apy1[idx_cp], sz[:, 0] - apz1[idx_cp]
        d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
        r_cp = w0[2] * jax.nn.relu((req_cp * 1.09 - d_cp) / req_cp)
        act_cp = d_cp < req_cp * 1.09
        n_act_cp = jnp.sum(act_cp.astype(jnp.int32))

        def _cp_zero(_):
            return (
                jnp.zeros((5, 45, 45), jnp.float32),
                jnp.zeros((225,), jnp.float32),
                jnp.zeros((K_CP, 45), jnp.float32),
                jnp.zeros((5, K_CP), jnp.float32),
                jnp.zeros((K_CP,), jnp.int32),
                jnp.bool_(True),
            )

        def _cp_packed(_):
            _, sel = jax.lax.top_k(req_cp * 1.09 - d_cp, K_CP)
            idx_s = idx_cp[sel]
            d_s = d_cp[sel]
            valid = (d_s < req_cp * 1.09).astype(jnp.float32)
            cp_k, cp_j, cp_q = idx_s // (5 * P_cc), (idx_s // P_cc) % 5, idx_s % P_cc
            gcp_s = (w0[2] / req_cp / d_s) * valid
            gcpx, gcpy, gcpz = gcp_s * dpx[sel], gcp_s * dpy[sel], gcp_s * dpz[sel]
            g_cp_prim = jnp.stack([
                R00[cp_k] * gcpx + R10[cp_k] * gcpy,
                R01[cp_k] * gcpx + R11[cp_k] * gcpy,
                R22[cp_k] * gcpz,
            ], axis=-1)
            J_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(K_CP, 45)
            m_cp = eye5[cp_j].T
            J_blk = m_cp[:, :, None] * J_45[None, :, :]
            JTJ_blk = jnp.matmul(J_blk.transpose(0, 2, 1), J_blk)
            g_cp = ((m_cp * r_cp[sel][None, :]) @ J_45).reshape(225)
            return JTJ_blk, g_cp, J_45, m_cp, sel, jnp.bool_(True)

        def _cp_full(_):
            cp_k, cp_j, cp_q = idx_cp // (5 * P_cc), (idx_cp // P_cc) % 5, idx_cp % P_cc
            gcp_s = jnp.where(act_cp, w0[2] / req_cp / d_cp, 0.0)
            gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
            g_cp_prim = jnp.stack([
                R00[cp_k] * gcpx + R10[cp_k] * gcpy,
                R01[cp_k] * gcpx + R11[cp_k] * gcpy,
                R22[cp_k] * gcpz,
            ], axis=-1)
            J_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(S, 45)
            m_cp = eye5[cp_j].T
            J_blk = m_cp[:, :, None] * J_45[None, :, :]
            JTJ_blk = jnp.matmul(J_blk.transpose(0, 2, 1), J_blk)
            g_cp = ((m_cp * r_cp[None, :]) @ J_45).reshape(225)
            return (
                JTJ_blk,
                g_cp,
                jnp.zeros((K_CP, 45), jnp.float32),
                jnp.zeros((5, K_CP), jnp.float32),
                jnp.zeros((K_CP,), jnp.int32),
                jnp.bool_(False),
            )

        JTJ_cp_blocks, g_cp_cm, J_cp_45, m_cp, sel_cp, can_chord_cp = jax.lax.cond(
            n_act_cp == 0,
            _cp_zero,
            lambda _: jax.lax.cond(n_act_cp <= K_CP, _cp_packed, _cp_full, None),
            None,
        )

        # ---- 4. Coil-to-coil (exact packed K_CC rows + exact R_sym^T transpose) ----
        d_cc1, dx_cc1, dy_cc1, dz_cc1, cj1, nq1, nq_end1, t_seg1 = _bidir_seg_proj(
            ccx, ccy, ccz, apx30, apy30, apz30, idx_cc1, P_cc
        )
        d_cc_f = d_cc1.reshape(N_cc)
        r_cc1 = (w0[1] * jax.nn.relu((req_cc * 1.10 - d_cc1) / req_cc)).reshape(N_cc)
        act_cc = d_cc_f < req_cc * 1.10
        n_act_cc = jnp.sum(act_cc.astype(jnp.int32))

        def _cc_zero(_):
            return (
                jnp.zeros((225, 225), jnp.float32),
                jnp.zeros((225,), jnp.float32),
                jnp.zeros((K_CC, 225), jnp.float32),
                jnp.zeros((K_CC,), jnp.int32),
                jnp.bool_(True),
            )

        def _cc_packed(_):
            _, sel = jax.lax.top_k(req_cc * 1.10 - d_cc_f, K_CC)
            d_s = d_cc_f[sel]
            valid = (d_s < req_cc * 1.10).astype(jnp.float32)
            coil_i = sel // P_cc
            pt_p = sel % P_cc
            dx_s = dx_cc1.reshape(N_cc)[sel]
            dy_s = dy_cc1.reshape(N_cc)[sel]
            dz_s = dz_cc1.reshape(N_cc)[sel]
            cj_s = cj1.reshape(N_cc)[sel]
            nq_s = nq1.reshape(N_cc)[sel]
            nqe_s = nq_end1.reshape(N_cc)[sel]
            ts_s = t_seg1.reshape(N_cc)[sel]
            sym_k, prim_j = cj_s // 5, cj_s % 5

            gcc_s = (-w0[1] / req_cc / d_s) * valid
            gx, gy, gz = gcc_s * dx_s, gcc_s * dy_s, gcc_s * dz_s
            g_pt = jnp.stack([gx, gy, gz], axis=-1)
            J_i_45 = (g_pt[:, :, None] * B_cc[:, pt_p].T[:, None, :]).reshape(K_CC, 45)
            # Exact R_sym[sym_k]^T @ (-g_pt)
            g_prim = jnp.stack([
                -(R00[sym_k] * gx + R10[sym_k] * gy),
                -(R01[sym_k] * gx + R11[sym_k] * gy),
                -(R22[sym_k] * gz),
            ], axis=-1)
            B_q_seg = (1.0 - ts_s)[:, None] * B_cc[:, nq_s].T + ts_s[:, None] * B_cc[:, nqe_s].T
            J_j_45 = (g_prim[:, :, None] * B_q_seg[:, None, :]).reshape(K_CC, 45)
            J_buf = (
                eye5[coil_i][:, :, None] * J_i_45[:, None, :]
                + eye5[prim_j][:, :, None] * J_j_45[:, None, :]
            ).reshape(K_CC, 225)
            return J_buf.T @ J_buf, J_buf.T @ r_cc1[sel], J_buf, sel, jnp.bool_(True)

        def _cc_full(_):
            sym_k, prim_j = cj1 // 5, cj1 % 5
            gcc_s = jnp.where(d_cc1 < req_cc * 1.10, -w0[1] / req_cc / d_cc1, 0.0)
            gx, gy, gz = gcc_s * dx_cc1, gcc_s * dy_cc1, gcc_s * dz_cc1
            g_cc_pt = jnp.stack([gx, gy, gz], axis=-1)
            J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
            g_cc_prim = jnp.stack([
                -(R00[sym_k] * gx + R10[sym_k] * gy),
                -(R01[sym_k] * gx + R11[sym_k] * gy),
                -(R22[sym_k] * gz),
            ], axis=-1)
            B_q_seg = (
                (1.0 - t_seg1)[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0)
                + t_seg1[:, :, None] * B_cc[:, nq_end1].transpose(1, 2, 0)
            )
            J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
            J_cc1 = (J_cc_i + J_cc_j).reshape(N_cc, 225)
            return (
                J_cc1.T @ J_cc1,
                J_cc1.T @ r_cc1,
                jnp.zeros((K_CC, 225), jnp.float32),
                jnp.zeros((K_CC,), jnp.int32),
                jnp.bool_(False),
            )

        JTJ_cc, g_cc_cm, J_cc_buf, sel_cc, can_chord_cc = jax.lax.cond(
            n_act_cc == 0,
            _cc_zero,
            lambda _: jax.lax.cond(n_act_cc <= K_CC, _cc_packed, _cc_full, None),
            None,
        )

        # ---- 5. Assemble normal equations & uniform cache/context ----
        JTJ_blk = JTJ_cv_only + JTJ_arc_blocks + JTJ_cp_blocks
        JTJ_cm = JTJ_cc + jax.scipy.linalg.block_diag(*[JTJ_blk[i] for i in range(5)]) + jnp.diag(sr2)
        JTJ = JTJ_fe.at[:225, :225].add(JTJ_cm)
        JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))

        g_cm = g_cp_cm + g_cc_cm + g_cv_only + g_arc_cm + sr2 * x0[:225]
        g_0 = g_fe.at[:225].add(g_cm)

        c0_val = 0.5 * (
            jnp.sum(r_fe ** 2)
            + jnp.sum(r_cc1 ** 2)
            + jnp.sum(r_cp ** 2)
            + jnp.sum(r_cv ** 2)
            + jnp.sum(r_arc ** 2)
            + jnp.sum((sr * x0[:225]) ** 2)
        )
        can_chord = can_chord_cc & can_chord_cp & can_chord_cv

        J_cache = (
            J_fe_w,
            J_cc_buf,
            J_cp_45,
            m_cp,
            J_cv_buf,
            J_arc_n,
            JTJ_arc_blocks,
            g_arc_cm,
            sr2,
            can_chord,
        )
        if pad_ctx:
            stage_ctx = (
                _pad2d_last(idx_cc1, MAX_P_CC),
                _pad1d(idx_cp, MAX_S),
                sel_fe,
                sel_cc,
                sel_cp,
                sel_cv,
            )
        else:
            stage_ctx = (idx_cc1, idx_cp, sel_fe, sel_cc, sel_cp, sel_cv)
        return JTJ, g_0, c0_val, J_cache, stage_ctx

    def eval_trial(x_try, w0, surf, reqs, stage_ctx):
        sx, sy, sz, _, _, _, _, _, _, mr_unit = surf
        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        idx_cc1_p, idx_cp_p, sel_fe, sel_cc, sel_cp, sel_cv = stage_ctx
        idx_cc1 = idx_cc1_p[:, :P_cc] if pad_ctx else idx_cc1_p
        idx_cp = idx_cp_p[:S] if pad_ctx else idx_cp_p

        cm_t = x_try[:225].reshape(5, 3, 15)
        ci_t = x_try[225:] * 1e5
        ccx_t, ccy_t, ccz_t = cm_t[:, 0, :] @ B_cc, cm_t[:, 1, :] @ B_cc, cm_t[:, 2, :] @ B_cc
        apx_t, apy_t, apz_t = _sym_coords(ccx_t, ccy_t, ccz_t)
        apx30_t, apy30_t, apz30_t = apx_t.reshape(30, P_cc), apy_t.reshape(30, P_cc), apz_t.reshape(30, P_cc)
        apx1_t, apy1_t, apz1_t = apx30_t.reshape(30 * P_cc), apy30_t.reshape(30 * P_cc), apz30_t.reshape(30 * P_cc)

        d_cc1_t, _, _, _, _, _, _, _ = _bidir_seg_proj(ccx_t, ccy_t, ccz_t, apx30_t, apy30_t, apz30_t, idx_cc1, P_cc)
        r_cc_t = (w0[1] * jax.nn.relu((req_cc * 1.10 - d_cc1_t) / req_cc)).reshape(N_cc)

        d_cp_t = jnp.sqrt(
            (sx[:, 0] - apx1_t[idx_cp]) ** 2
            + (sy[:, 0] - apy1_t[idx_cp]) ** 2
            + (sz[:, 0] - apz1_t[idx_cp]) ** 2
            + 1e-8
        )
        r_cp_t = w0[2] * jax.nn.relu((req_cp * 1.09 - d_cp_t) / req_cp)

        fe_t = _biotsavart_fe_sgemm(cm_t, ci_t, B_bs, dB_bs_dt, surf)
        abs_fe_t = jnp.abs(fe_t)
        r_fe_t = 0.02 * (fe_t / req_fe) + w0[0] * jnp.sign(fe_t) * jax.nn.relu((abs_fe_t - req_fe * 0.65) / req_fe)

        dcx_t, dcy_t, dcz_t = cm_t[:, 0, :] @ dB_cv, cm_t[:, 1, :] @ dB_cv, cm_t[:, 2, :] @ dB_cv
        d2x_t, d2y_t, d2z_t = cm_t[:, 0, :] @ d2B_cv, cm_t[:, 1, :] @ d2B_cv, cm_t[:, 2, :] @ d2B_cv
        spd2_t = dcx_t * dcx_t + dcy_t * dcy_t + dcz_t * dcz_t + 1e-8
        spd_t = jnp.sqrt(spd2_t)
        crx_t, cry_t, crz_t = dcy_t * d2z_t - dcz_t * d2y_t, dcz_t * d2x_t - dcx_t * d2z_t, dcx_t * d2y_t - dcy_t * d2x_t
        curv_t = jnp.sqrt(crx_t * crx_t + cry_t * cry_t + crz_t * crz_t + 1e-10) / (spd_t * spd2_t)
        r_cv_t = w0[3] * jax.nn.relu((curv_t - req_cv * cv_margin) / req_cv)

        if use_stride_arc:
            spd_a_t = spd_t[:, ::arc_stride]
        else:
            dcx_a = cm_t[:, 0, :] @ _dB_arc_base
            dcy_a = cm_t[:, 1, :] @ _dB_arc_base
            dcz_a = cm_t[:, 2, :] @ _dB_arc_base
            spd_a_t = jnp.sqrt(dcx_a * dcx_a + dcy_a * dcy_a + dcz_a * dcz_a + 1e-8)
        mean_spd_t = jnp.mean(spd_a_t, axis=-1, keepdims=True) + 1e-6
        r_arc_t = r_arc_coef * (spd_a_t - mean_spd_t) / mean_spd_t

        c_try = 0.5 * (
            jnp.sum(r_fe_t ** 2)
            + jnp.sum(r_cc_t ** 2)
            + jnp.sum(r_cp_t ** 2)
            + jnp.sum(r_cv_t ** 2)
            + jnp.sum(r_arc_t ** 2)
            + jnp.sum((sr * x_try[:225]) ** 2)
        )

        max_fe_t = jnp.max(abs_fe_t)
        max_cv_t = jnp.max(curv_t) * mr_unit
        min_cc_t = jnp.min(d_cc1_t) / mr_unit
        min_cp_t = jnp.min(d_cp_t) / mr_unit
        stage_ok = (
            (max_fe_t <= reqs[3] * fe_m)
            & (max_cv_t <= reqs[2] * cv_m)
            & (min_cc_t >= reqs[0] * cc_m)
            & (min_cp_t >= reqs[1] * cp_m)
        )

        trial_res = (
            r_fe_t[sel_fe],
            r_cc_t[sel_cc],
            r_cp_t[sel_cp],
            jnp.take_along_axis(r_cv_t, sel_cv, axis=-1),
            r_arc_t,
        )
        return c_try, trial_res, stage_ok, max_fe_t, max_cv_t, min_cc_t, min_cp_t

    return assemble, eval_trial


def _cached_grad_phys(J_cache, r_fe_sel, r_cc_sel, r_cp_sel, r_cv_sel):
    """Exact J_phys(x0)^T @ r_phys(x_t) with weights consistent with JTJ_0 / Linv_eq."""
    J_fe_w, J_cc_buf, J_cp_45, m_cp, J_cv_buf, _, _, _, _, _ = J_cache
    g_fe = J_fe_w.T @ r_fe_sel
    g_cc = J_cc_buf.T @ r_cc_sel
    g_cp = ((m_cp * r_cp_sel[None, :]) @ J_cp_45).reshape(225)
    g_cv = jnp.matmul(J_cv_buf.transpose(0, 2, 1), r_cv_sel[:, :, None]).reshape(225)
    return g_fe.at[:225].add(g_cc + g_cp + g_cv)


def _cached_grad_chord(J_cache, trial_res, x_cur):
    r_fe_sel, r_cc_sel, r_cp_sel, r_cv_sel, r_arc_t = trial_res
    J_arc_n = J_cache[5]
    sr2 = J_cache[8]
    g_phys = _cached_grad_phys(J_cache, r_fe_sel, r_cc_sel, r_cp_sel, r_cv_sel)
    g_arc = jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc_t[:, :, None]).reshape(225)
    return g_phys.at[:225].add(g_arc + sr2 * x_cur[:225])


def _geodesic_acc_rhs(J_cache, JTJ, g_0, x0, v, trial_res_1):
    """Exact clip-safe J_phys(x0)^T @ (r_phys(x0 + v) - r_phys(x0) - J_phys(x0) v)."""
    r_fe_sel, r_cc_sel, r_cp_sel, r_cv_sel, _ = trial_res_1
    JTJ_arc_blocks = J_cache[6]
    g_arc_0 = J_cache[7]
    sr2 = J_cache[8]
    g_1_frozen = _cached_grad_phys(J_cache, r_fe_sel, r_cc_sel, r_cp_sel, r_cv_sel)
    g_0_phys = g_0.at[:225].add(-(g_arc_0 + sr2 * x0[:225]))
    jtj_arc_v = jnp.matmul(JTJ_arc_blocks, v[:225].reshape(5, 45, 1)).reshape(225)
    jtj_phys_v = (
        (JTJ @ v)
        .at[:225]
        .add(-(jtj_arc_v + sr2 * v[:225]))
        .at[225:]
        .add(jnp.float32(-0.04) * v[225:])
    )
    return g_1_frozen - g_0_phys - jtj_phys_v


def _clip_step(dx, max_norm=1.0):
    return dx * jnp.minimum(jnp.float32(1.0), jnp.float32(max_norm) / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))


eval_surf_16 = make_surf_geom(16, 16)
eval_surf_24 = make_surf_geom(24, 24)
eval_surf_30 = make_surf_geom(30, 30)
eval_surf_30_dual = make_surf_geom(30, 30, stagger=True)
eval_surf_36 = make_surf_geom(36, 36)

eval_metrics_16, _ = make_metrics_checker(16, 16, 24, 64, 120)
eval_metrics_30, eval_cc_cp_30 = make_metrics_checker(30, 30, 40, 112, 192)

# Exact square stage grids with active-row compressed Jacobians + Top-2 c2f cc/cp + hoisted Cholesky
s16_asm, s16_eval = make_stage_components(
    16, 16, 20, 64, 96, spec_mult=1.0, cv_margin=0.88, ok_margins=(0.86, 0.84, 1.05, 1.05), c2f_stride=1, pad_ctx=True
)
s24_asm, s24_eval = make_stage_components(
    24, 24, 28, 80, 120, spec_mult=1.0, cv_margin=0.88, ok_margins=(0.85, 0.88, 1.045, 1.045), c2f_stride=2, pad_ctx=True
)
s30_asm, s30_eval = make_stage_components(
    30, 30, 40, 112, 192, spec_mult=0.3, cv_margin=0.86, ok_margins=(0.84, 0.90, 1.04, 1.04), c2f_stride=4, pad_ctx=True
)
s36_asm, s36_eval = make_stage_components(
    36, 36, 40, 112, 192, spec_mult=0.3, cv_margin=0.86, ok_margins=(0.84, 0.90, 1.04, 1.04), c2f_stride=4, pad_ctx=False
)


def _s36_step_fn(x0, w0, lam0, surf36, reqs):
    """Single equilibrated direct-Cholesky step for optional 36x36 anti-aliasing polish."""
    JTJ, g_0, c0_val, _, stage_ctx = s36_asm(x0, w0, surf36, reqs)
    A = JTJ + lam0 * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg) + 1e-4 * jnp.eye(230, dtype=jnp.float32)
    Linv_eq, inv_d = chol_factor_inv_eq(A)
    dx = _clip_step(-chol_solve_eq(Linv_eq, inv_d, g_0))
    x_try = x0 + dx
    c_try, _, stage_ok, _, _, _, _ = s36_eval(x_try, w0, surf36, reqs, stage_ctx)
    acc = c_try < c0_val
    xv = jnp.where(acc, x_try, x0)
    lam_v = jnp.where(acc, jnp.maximum(lam0 * 0.4, 1e-3), jnp.minimum(lam0 * 3.5, 20.0))
    w_out = jnp.where(acc, jnp.minimum(w0 * 2.2, 600.0), w0)
    return xv, w_out, lam_v, acc & stage_ok


def _load_warmstart_params():
    env_ckpt = os.environ.get("PROXIMA_FIXED_CKPT", "")
    candidates = []
    if env_ckpt:
        candidates.append(Path(env_ckpt).expanduser())
    candidates.append(resolve_checkpoint("coil_equiv_v20_best.pkl"))
    art_dir = Path(os.environ.get("HQ_ARTIFACTS_DIR", Path(__file__).resolve().parent.parent / "artifacts")).expanduser()
    candidates.append(art_dir / "checkpoints" / "overnight_r03_fix.pkl")
    for p in candidates:
        if p.exists():
            with p.open("rb") as f:
                data = pickle.load(f)
            return jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), data["params"]), str(p)
    raise FileNotFoundError(f"No warm-start checkpoint found in {candidates}")


v20_p, _loaded_ckpt = _load_warmstart_params()
wt = jnp.array([12.0, 16.0, 16.0, 16.0], jnp.float32)


def _dummy_trial_res():
    return (
        jnp.zeros((K_FE,), jnp.float32),
        jnp.zeros((K_CC,), jnp.float32),
        jnp.zeros((K_CP,), jnp.float32),
        jnp.zeros((5, K_CV), jnp.float32),
        jnp.zeros((5, P_ARC), jnp.float32),
    )


def run_lm_loop(x0, v4_0, surf16, surf24, surf30, req, max_steps=38, init_exact=False):
    bv0_raw = jnp.max(v4_0)
    bv0 = bv0_raw if init_exact else jnp.maximum(bv0_raw, jnp.float32(1e3))
    # Stronger initial trust-region damping & extra coarse unfolding steps for far-from-basin offset seeds
    is_far_seed = bv0_raw > jnp.float32(5.0)
    lam_init = jnp.where(is_far_seed, jnp.float32(0.30), jnp.float32(0.05))
    s16_cap = jnp.where(is_far_seed, jnp.int32(S16_OFF_STEPS - 1), jnp.int32(S16_MAX_STEPS - 1))
    s24_cap = jnp.where(is_far_seed, jnp.int32(S24_OFF_STEPS - 1), jnp.int32(S24_MAX_STEPS - 1))
    contract2 = jnp.float32(CHORD_CONTRACT * CHORD_CONTRACT)

    def _dispatch_eval_trial(stage, x_try, w, stage_ctx):
        return jax.lax.cond(
            stage == 0,
            lambda _: s16_eval(x_try, w, surf16, req, stage_ctx),
            lambda _: jax.lax.cond(
                stage == 1,
                lambda __: s24_eval(x_try, w, surf24, req, stage_ctx),
                lambda __: s30_eval(x_try, w, surf30, req, stage_ctx),
                None,
            ),
            None,
        )

    def cond(carry):
        _, _, _, k, _, _, _, bv, _ = carry
        return (k < max_steps) & (bv > 0.0)

    def body(carry):
        x, w, l, k, stage, k_stage, bx, bv, v4 = carry

        # 1. Stage-specific Jacobian assembly (uniform outputs across s16 / s24 / s30)
        JTJ, g_0, c0_val, J_cache, stage_ctx = jax.lax.cond(
            stage == 0,
            lambda _: s16_asm(x, w, surf16, req),
            lambda _: jax.lax.cond(
                stage == 1,
                lambda __: s24_asm(x, w, surf24, req),
                lambda __: s30_asm(x, w, surf30, req),
                None,
            ),
            None,
        )
        can_chord = J_cache[9]
        d_scale = jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg
        eye230_reg = 1e-4 * jnp.eye(230, dtype=jnp.float32)

        # 2. ONE hoisted equilibrated Cholesky + Geodesic Acceleration (+ optional cached-JTJ lam-retry)
        def _solve_once(lam_cur, r_idx):
            A = JTJ + lam_cur * jnp.diag(d_scale) + eye230_reg
            Linv_eq, inv_d = chol_factor_inv_eq(A)
            v = _clip_step(-chol_solve_eq(Linv_eq, inv_d, g_0))
            n2_v = jnp.sum(v * v)
            x_1 = x + v
            c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1 = _dispatch_eval_trial(stage, x_1, w, stage_ctx)
            acc_1 = c_1 < c0_val

            if USE_GA:
                def _try_geodesic(_):
                    g_acc = _geodesic_acc_rhs(J_cache, JTJ, g_0, x, v, tres_1)
                    half_a = -chol_solve_eq(Linv_eq, inv_d, g_acc)
                    n2_ha = jnp.sum(half_a * half_a)
                    ga_ok = (n2_ha <= jnp.float32(0.375 * 0.375) * n2_v) & (n2_ha > jnp.float32(1e-14))

                    def _eval_ga(__):
                        v_ga = _clip_step(v + half_a, max_norm=1.25)
                        x_ga = x + v_ga
                        c_ga, tres_ga, sok_ga, fe_ga, cv_ga, cc_ga, cp_ga = _dispatch_eval_trial(
                            stage, x_ga, w, stage_ctx
                        )
                        acc_ga = c_ga < c0_val
                        return acc_ga, x_ga, c_ga, tres_ga, sok_ga, fe_ga, cv_ga, cc_ga, cp_ga, jnp.sum(v_ga * v_ga)

                    def _skip_ga(__):
                        return jnp.bool_(False), x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, n2_v

                    return jax.lax.cond(ga_ok, _eval_ga, _skip_ga, None)

                def _no_geodesic(_):
                    return acc_1, x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, n2_v

                do_ga = (~acc_1) & (r_idx == 0) & can_chord
                acc_step, x_s, c_s, tres_s, sok_s, fe_s, cv_s, cc_s, cp_s, n2_s = jax.lax.cond(
                    do_ga, _try_geodesic, _no_geodesic, None
                )
            else:
                acc_step, x_s, c_s, tres_s, sok_s, fe_s, cv_s, cc_s, cp_s, n2_s = (
                    acc_1, x_1, c_1, tres_1, sok_1, fe_1, cv_1, cc_1, cp_1, n2_v
                )
            return acc_step, x_s, c_s, Linv_eq, inv_d, tres_s, sok_s, fe_s, cv_s, cc_s, cp_s, n2_s

        if MAX_RETRIES == 0:
            acc, x_s, c_s, Linv_eq, inv_d, tres_cur, sok_s, fe_cur, cv_cur, cc_cur, cp_cur, n2_cur = _solve_once(
                l, jnp.int32(0)
            )
            l_try = jnp.where(acc, jnp.maximum(l * 0.4, 1e-3), jnp.minimum(l * 3.5, 20.0))
            x_cur = jnp.where(acc, x_s, x)
            c_cur = jnp.where(acc, c_s, c0_val)
            sok_cur = acc & sok_s
        else:
            def retry_cond(rc):
                r_idx, acc_r, done = rc[0], rc[1], rc[2]
                return (r_idx <= MAX_RETRIES) & (~acc_r) & (~done)

            def retry_body(rc):
                r_idx, _, _, lam_cur = rc[0], rc[1], rc[2], rc[3]
                acc_step, x_s, c_s, Linv_eq, inv_d, tres_s, sok_s, fe_s, cv_s, cc_s, cp_s, n2_s = _solve_once(
                    lam_cur, r_idx
                )
                lam_sat = lam_cur >= jnp.float32(19.99)
                lam_next = jnp.where(
                    acc_step,
                    jnp.where(r_idx == 0, jnp.maximum(lam_cur * 0.4, 1e-3), jnp.maximum(lam_cur * 0.5, 1e-3)),
                    jnp.minimum(lam_cur * jnp.float32(4.0), 20.0),
                )
                done_next = (~acc_step) & lam_sat
                return (
                    r_idx + jnp.int32(1),
                    acc_step,
                    done_next,
                    lam_next,
                    jnp.where(acc_step, x_s, x),
                    jnp.where(acc_step, c_s, c0_val),
                    Linv_eq,
                    inv_d,
                    tres_s,
                    acc_step & sok_s,
                    fe_s,
                    cv_s,
                    cc_s,
                    cp_s,
                    n2_s,
                )

            rc_init = (
                jnp.int32(0),
                jnp.bool_(False),
                jnp.bool_(False),
                l,
                x,
                c0_val,
                jnp.zeros((230, 230), jnp.float32),
                jnp.ones((230,), jnp.float32),
                _dummy_trial_res(),
                jnp.bool_(False),
                jnp.float32(1e9),
                jnp.float32(1e9),
                jnp.float32(0.0),
                jnp.float32(0.0),
                jnp.float32(0.0),
            )
            rc_out = jax.lax.while_loop(retry_cond, retry_body, rc_init)
            _, acc, _, l_try, x_cur, c_cur, Linv_eq, inv_d, tres_cur, sok_cur, fe_cur, cv_cur, cc_cur, cp_cur, n2_cur = rc_out

        # 3. Contraction-gated Shamanskii Chord-LM substeps (dr0-consistent, 0.08ms gate skips non-contractive steps!)
        if M_CHORD > 0:
            def chord_cond(cc):
                m_idx, cont = cc[0], cc[1]
                return (m_idx < M_CHORD) & cont

            def chord_body(cc):
                m_idx, _, xc, cost_c, tres_c, sok_c, fe_c, cv_c, cc_c, cp_c, n2_prev = cc
                g_j = _cached_grad_chord(J_cache, tres_c, xc)
                dx_j = _clip_step(-chol_solve_eq(Linv_eq, inv_d, g_j))
                n2_j = jnp.sum(dx_j * dx_j)
                # Kantorovich contraction check (0.08ms!) — skip 1.6ms eval_trial when step is non-contractive!
                try_ch = (n2_j <= contract2 * n2_prev) & (n2_j > jnp.float32(1e-12))

                def _eval_ch(_):
                    x_n = xc + dx_j
                    c_n, tres_n, sok_n, fe_n, cv_n, cc_n, cp_n = _dispatch_eval_trial(stage, x_n, w, stage_ctx)
                    acc_n = c_n < cost_c
                    x_o = jnp.where(acc_n, x_n, xc)
                    c_o = jnp.where(acc_n, c_n, cost_c)
                    tr_o = jax.tree_util.tree_map(lambda a, b: jnp.where(acc_n, a, b), tres_n, tres_c)
                    sok_o = (acc_n & sok_n) | ((~acc_n) & sok_c)
                    fe_o = jnp.where(acc_n, fe_n, fe_c)
                    cv_o = jnp.where(acc_n, cv_n, cv_c)
                    cc_o = jnp.where(acc_n, cc_n, cc_c)
                    cp_o = jnp.where(acc_n, cp_n, cp_c)
                    cont_n = acc_n & (c_n < jnp.float32(0.85) * cost_c) & (~sok_n)
                    return cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, n2_j

                def _skip_ch(_):
                    return jnp.bool_(False), xc, cost_c, tres_c, sok_c, fe_c, cv_c, cc_c, cp_c, n2_prev

                cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, n2_o = jax.lax.cond(
                    try_ch, _eval_ch, _skip_ch, None
                )
                return m_idx + jnp.int32(1), cont_n, x_o, c_o, tr_o, sok_o, fe_o, cv_o, cc_o, cp_o, n2_o

            start_chord = acc & (~sok_cur) & can_chord & (c_cur < jnp.float32(0.90) * c0_val)
            cc_init = (jnp.int32(0), start_chord, x_cur, c_cur, tres_cur, sok_cur, fe_cur, cv_cur, cc_cur, cp_cur, n2_cur)
            cc_out = jax.lax.while_loop(chord_cond, chord_body, cc_init)
            _, _, x_try, _, _, stage_ok, fe_t, cv_t, cc_t, cp_t, _ = cc_out
        else:
            x_try, stage_ok, fe_t, cv_t, cc_t, cp_t = x_cur, sok_cur, fe_cur, cv_cur, cc_cur, cp_cur

        # 4. Adaptive stage promotion & zero-waste certified exit checking
        stalled = (~acc) & (l_try >= jnp.float32(10.0))
        end_s16 = (stage == 0) & (stage_ok | (k_stage >= s16_cap) | stalled)
        end_s24 = (stage == 1) & (stage_ok | (k_stage >= s24_cap) | stalled)
        promote = end_s16 | end_s24

        # Exact eval_metrics_30 / eval_cc_cp_30 runs ONLY when needed for certified exit or periodic s30 sync:
        # In s16/s24, if promoting WITHOUT stage_ok, skip 6ms eval_metrics_30 and update w from free stage metrics!
        need_exact_chk = jax.lax.cond(
            stage == 0,
            lambda _: stage_ok,
            lambda _: jax.lax.cond(
                stage == 1,
                lambda __: stage_ok,
                lambda __: stage_ok | ((k_stage % 4) == 3) | (k == max_steps - 1),
                None,
            ),
            None,
        )
        need_w_only = (promote & (~need_exact_chk)) | ((stage == 2) & (~need_exact_chk) & ((k_stage % 2) == 1))

        def do_exact_check(z):
            xt, lt = z

            def _eval_s30_fast(__):
                m_cc, m_cp = eval_cc_cp_30(xt, surf30)
                return metrics_to_viol4(m_cc, m_cp, cv_t, fe_t, req)

            def _eval_full(__):
                m_cc, m_cp, m_cv, m_fe = eval_metrics_30(xt, surf30)
                return metrics_to_viol4(m_cc, m_cp, m_cv, m_fe, req)

            v4_t = jax.lax.cond((stage == 2) & acc, _eval_s30_fast, _eval_full, None)
            vt = jnp.max(v4_t)
            better = vt < bv
            ok_step = vt < bv + 0.05
            nbx = jnp.where(better, xt, bx)
            nbv = jnp.where(better, vt, bv)
            nx = jnp.where(ok_step, xt, bx)
            nl_chk = jnp.where(ok_step, lt, jnp.minimum(l * 4.0, 20.0))
            nv4 = jnp.where(ok_step, v4_t, v4)
            nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)

            nstage = jnp.where(promote, stage + jnp.int32(1), stage)
            nk_stage = jnp.where(promote, jnp.int32(0), k_stage + jnp.int32(1))
            nl = jnp.where(promote, jnp.float32(0.03), nl_chk)

            fixed_pt = (
                (stage == 2)
                & (k_stage >= 1)
                & ((~acc) | (vt >= bv + 0.05))
                & (l >= jnp.float32(19.99))
                & (jnp.max(jnp.abs(nw - w)) <= jnp.float32(0.0))
                & (jnp.max(jnp.abs(nx - x)) <= jnp.float32(0.0))
            )
            nk = jnp.where(fixed_pt, jnp.int32(max_steps), k + jnp.int32(1))
            return nx, nw, nl, nk, nstage, nk_stage, nbx, nbv, nv4

        def skip_or_w_update(z):
            xt, lt = z
            # Free 0ms weight escalation on intermediate s30 steps or non-ready stage promotions (never modifies bx/bv!)
            v4_est = jnp.where(acc, metrics_to_viol4(cc_t, cp_t, cv_t, fe_t, req), v4)
            nw = jnp.where(need_w_only & (v4_est > 0.0), jnp.minimum(w * 1.4, 800.0), w)
            nstage = jnp.where(promote, stage + jnp.int32(1), stage)
            nk_stage = jnp.where(promote, jnp.int32(0), k_stage + jnp.int32(1))
            nl = jnp.where(promote, jnp.float32(0.03), lt)
            return xt, nw, nl, k + jnp.int32(1), nstage, nk_stage, bx, bv, v4

        return jax.lax.cond(need_exact_chk, do_exact_check, skip_or_w_update, (x_try, l_try))

    init = (x0, wt, lam_init, jnp.int32(0), jnp.int32(0), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[6], out[7]


_bases_bs40 = base.precompute_bases(5, 9, n_modes=15, n_pts=40, n_th=4, n_ze=4, nfp=3)
_B_BS40 = jnp.asarray(_bases_bs40[0], jnp.float32)
_DB_BS40_DT = jnp.asarray(_bases_bs40[1], jnp.float32) * jnp.float32(2.0 * np.pi / 40)


def _eval_fe_only(xv, surf):
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    return jnp.max(jnp.abs(_biotsavart_fe_sgemm(cm, ci, _B_BS40, _DB_BS40_DT, surf)))


def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, reqs)
    x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])

    # Two-tier ultra-fast Stage-0 exit (100% preserved):
    surf16 = eval_surf_16(rc_n, zs_n)
    c16, p16, v16, f16 = eval_metrics_16(x0, surf16)
    ok0_fast = (
        (c16 >= reqs[0] * 1.06)
        & (p16 >= reqs[1] * 1.06)
        & (v16 <= reqs[2] * 0.86)
        & (f16 <= reqs[3] * 0.80)
    )
    maybe_ok0 = (
        (c16 >= reqs[0] * 0.96)
        & (p16 >= reqs[1] * 0.96)
        & (v16 <= reqs[2] * 1.04)
        & (f16 <= reqs[3] * 1.04)
    )

    def check_tier0b_or_fb(_):
        surf30 = eval_surf_30(rc_n, zs_n)
        severe_cc0 = ((reqs[0] * 1.04 - c16) / reqs[0]) > jnp.float32(0.20)

        def _ev_x0(__):
            mc, mp, mv, mf = eval_metrics_30(x0, surf30)
            return mc, mp, mv, mf, metrics_to_viol4(mc, mp, mv, mf, reqs)

        def _skip_x0(__):
            z = jnp.float32(0.0)
            return z, z, z, z, metrics_to_viol4(c16, p16, v16, f16, reqs)

        # Only spend 6ms eval_metrics_30(x0) when Tier-0B (maybe_ok0) can actually exit!
        m_cc0, m_cp0, m_cv0, m_fe0, v4_x0 = jax.lax.cond(maybe_ok0, _ev_x0, _skip_x0, None)
        ok0_exact = maybe_ok0 & metrics_ok_x0(m_cc0, m_cp0, m_cv0, m_fe0, reqs)

        def run_fallback(__):
            surf24 = eval_surf_24(rc_n, zs_n)

            def get_seed_and_v4(att):
                def s_x0(___):
                    return x0, v4_x0

                def s125(___):
                    cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.25)
                    xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
                    return xs, jnp.array([50.0, 0.0, 0.0, 0.0], jnp.float32)

                def s145(___):
                    cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.45)
                    xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
                    return xs, jnp.array([50.0, 0.0, 0.0, 0.0], jnp.float32)

                first_is_125 = (att == 0) & severe_cc0
                second_is_x0 = (att == 1) & severe_cc0
                use_x0 = ((att == 0) & (~severe_cc0)) | second_is_x0
                use_125 = first_is_125 | ((att == 1) & (~severe_cc0))
                return jax.lax.cond(use_x0, s_x0, lambda ___: jax.lax.cond(use_125, s125, s145, None), None)

            def att_cond(c):
                xb, bvb, att = c
                return (att < 3) & ((att == 0) | (bvb > 0.015))

            def att_body(c):
                xb, bvb, att = c
                xs, v4_s = get_seed_and_v4(att)
                xt, bvt = run_lm_loop(xs, v4_s, surf16, surf24, surf30, reqs, max_steps=38)
                better = bvt < bvb
                return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)

            out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
            x_cand = out[0]

            # Post-exit staggered dual-grid anti-aliasing guard + 36x36 polish (100% preserved)
            surf30_dual = eval_surf_30_dual(rc_n, zs_n)
            fe_dual = _eval_fe_only(x_cand, surf30_dual)

            def _polish_36(___):
                surf36 = eval_surf_36(rc_n, zs_n)

                def _pcond(c):
                    return (c[3] < 3) & (~c[4])

                def _pbody(c):
                    xp, wp, lp, i, _ = c
                    xn, wn, ln, sok = _s36_step_fn(xp, wp, lp, surf36, reqs)
                    return xn, wn, ln, i + jnp.int32(1), sok

                x_pol = jax.lax.while_loop(_pcond, _pbody, (x_cand, wt, jnp.float32(0.03), jnp.int32(0), jnp.bool_(False)))[0]
                m_cc_p, m_cp_p, m_cv_p, m_fe_p = eval_metrics_30(x_pol, surf30)
                fe_d2 = _eval_fe_only(x_pol, surf30_dual)
                geom_ok = (m_cc_p >= reqs[0] * 1.02) & (m_cp_p >= reqs[1] * 1.02) & (m_cv_p <= reqs[2] * 0.94)
                fe_better = jnp.maximum(m_fe_p, fe_d2) < fe_dual
                return jnp.where(geom_ok & fe_better, x_pol, x_cand)

            return jax.lax.cond(fe_dual > reqs[3] * 0.90, _polish_36, lambda ___: x_cand, None)

        return jax.lax.cond(ok0_exact, lambda __: x0, run_fallback, None)

    xf = jax.lax.cond(ok0_fast, lambda _: x0, check_tier0b_or_fb, None)
    cm_f = xf[:225].reshape(5, 3, 15) * R0
    cur_f = xf[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f


def export_onnx(out_path: str) -> str:
    print(
        f"Tracing to_onnx (ckpt={_loaded_ckpt}, K_FE={K_FE}, P_ARC={P_ARC}, "
        f"M_CHORD={M_CHORD}, GA={USE_GA}, RET={MAX_RETRIES})...",
        flush=True,
    )
    m = to_onnx(
        solve_full,
        [
            jax.ShapeDtypeStruct((5, 9), jnp.float32),
            jax.ShapeDtypeStruct((5, 9), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        ],
        model_name="fresh_lm_fixed",
        opset=17,
    )

    in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "nfp_i32", "ncoils_i32"]

    def rename_var_rec(g, old, new):
        for node in g.node:
            for i, x in enumerate(node.input):
                if x == old:
                    node.input[i] = new
            for i, x in enumerate(node.output):
                if x == old:
                    node.output[i] = new
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    rename_var_rec(attr.g, old, new)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        rename_var_rec(sg, old, new)

    for inp, nm in zip(m.graph.input, in_names):
        old = inp.name
        inp.name = nm
        rename_var_rec(m.graph, old, nm)
    m.graph.input[3].name = "n_field_periods"
    m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.input[4].name = "n_coils_per_half_period"
    m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.node.insert(0, helper.make_node("Cast", ["n_coils_per_half_period"], ["ncoils_i32"], to=TensorProto.INT32, name="cast_nc"))
    m.graph.node.insert(0, helper.make_node("Cast", ["n_field_periods"], ["nfp_i32"], to=TensorProto.INT32, name="cast_nfp"))

    for out_t, nm in zip(m.graph.output, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
        old = out_t.name
        out_t.name = nm
        for node in m.graph.node:
            for i, x in enumerate(node.output):
                if x == old:
                    node.output[i] = nm

    def fix_reduces(g, inits):
        for n in g.node:
            if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
                axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
                if isinstance(axes, int):
                    axes = [axes]
                n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
                del n.input[1]
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    sub = dict(inits)
                    sub.update({i.name: i for i in attr.g.initializer})
                    fix_reduces(attr.g, sub)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        sub = dict(inits)
                        sub.update({i.name: i for i in sg.initializer})
                        fix_reduces(sg, sub)

    fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

    # Lexical-scoped unused-initializer pruning (eliminates ORT warnings & protobuf bloat)
    def prune_unused_inits(g):
        used = set(o.name for o in g.output)

        def collect_used(sg):
            for n in sg.node:
                used.update(n.input)
                for attr in n.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        collect_used(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for ssg in attr.graphs:
                            collect_used(ssg)

        collect_used(g)
        for idx in range(len(g.initializer) - 1, -1, -1):
            if g.initializer[idx].name not in used:
                del g.initializer[idx]
        for n in g.node:
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    prune_unused_inits(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        prune_unused_inits(sg)

    prune_unused_inits(m.graph)

    # Compact long hierarchical SSA/node names inside nested If/Loop subgraphs (0% semantic change, ~20 MB smaller)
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
                for out_name in node.output:
                    if out_name:
                        if is_root and out_name in keep:
                            lmap[out_name] = out_name
                        elif out_name not in lmap:
                            lmap[out_name] = new_t()
            for node in g.node:
                node.name = new_n()
                for i, inp_name in enumerate(node.input):
                    if inp_name in lmap:
                        node.input[i] = lmap[inp_name]
                for i, out_name in enumerate(node.output):
                    if out_name in lmap:
                        node.output[i] = lmap[out_name]
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        rewrite(attr.g, lmap, is_root=False)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sg in attr.graphs:
                            rewrite(sg, lmap, is_root=False)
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
                init = g.initializer[idx]
                arr = numpy_helper.to_array(init)
                if arr.dtype == np.float32 and arr.nbytes >= 200_000:
                    wname = init.name
                    del g.initializer[idx]
                    hname = wname + "_f16"
                    g.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
                    g.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname + "_c32"))
            for node in g.node:
                for attr in node.attribute:
                    if attr.type == onnx.AttributeProto.GRAPH:
                        compress_fp16_rec(attr.g)
                    elif attr.type == onnx.AttributeProto.GRAPHS:
                        for sg in attr.graphs:
                            compress_fp16_rec(sg)

        compress_fp16_rec(m.graph)

    m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out_path)
    print(f"Saved {out_path}: {os.path.getsize(out_path)/1e6:.2f} MB (raw={raw_bytes/1e6:.2f} MB)", flush=True)
    return out_path


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--out", type=str, default="")
    _a, _ = _ap.parse_known_args()
    out = (
        _a.out
        or os.environ.get("HQ_ONNX_OUT")
        or str(
            Path(os.environ.get("HQ_ARTIFACTS_DIR", Path.home() / "coilstellaration-work"))
            / "onnx"
            / "fresh_lm_fixed_candidate.onnx"
        )
    )
    export_onnx(out)
