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
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3, stagger=stagger)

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


def chol_direct_solve(A, b):
    """Exact recursive BLAS-3 Cholesky solve (zero ONNX Loop / ScatterND ops, ~1.5ms on 1-core ORT)."""
    def rec(M):
        n = M.shape[0]
        if n == 1:
            return 1.0 / jnp.sqrt(jnp.maximum(M, 1e-8))
        if n == 2:
            l00 = jnp.sqrt(jnp.maximum(M[0, 0], 1e-8))
            l10 = M[1, 0] / l00
            l11 = jnp.sqrt(jnp.maximum(M[1, 1] - l10 * l10, 1e-8))
            ia = 1.0 / l00
            ib = 1.0 / l11
            z = jnp.zeros_like(l00)
            return jnp.stack([jnp.stack([ia, z]), jnp.stack([-l10 * ia * ib, ib])])
        m = n // 2
        I11 = rec(M[:m, :m])
        L21 = M[m:, :m] @ I11.T
        S = M[m:, m:] - L21 @ L21.T
        I22 = rec(S)
        B = -(I22 @ L21) @ I11
        z_top = jnp.zeros((m, n - m), M.dtype)
        return jnp.concatenate([
            jnp.concatenate([I11, z_top], axis=1),
            jnp.concatenate([B, I22], axis=1),
        ], axis=0)

    Linv = rec(A)
    return Linv.T @ (Linv @ b)


def pcg_solve(A, b, n_iters=28):
    d_inv = 1.0 / (jnp.diag(A) + 1e-6)
    x = jnp.zeros_like(b)
    r = b
    z = d_inv * r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(n_iters):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = d_inv * r
        rz_new = jnp.dot(r, z)
        p = z + (rz_new / (rz + 1e-12)) * p
        rz = rz_new
    return x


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


def _closest_cp_cc_sgemm(cc0x, cc0y, cc0z, neg_S, P_cc, top2=False):
    N_C0 = 5 * P_cc
    M_cc = 30 * P_cc
    apx, apy, apz = _sym_coords(cc0x, cc0y, cc0z)
    apx30, apy30, apz30 = apx.reshape(30, P_cc), apy.reshape(30, P_cc), apz.reshape(30, P_cc)
    apx1, apy1, apz1 = apx30.reshape(M_cc), apy30.reshape(M_cc), apz30.reshape(M_cc)
    A_T = jnp.stack([apx1, apy1, apz1], axis=0)  # (3, M_cc)
    ha2 = jnp.float32(0.5) * (apx1 * apx1 + apy1 * apy1 + apz1 * apz1)

    idx_cp = jnp.argmin(neg_S @ A_T + ha2[None, :], axis=1)

    c0x1, c0y1, c0z1 = cc0x.reshape(N_C0), cc0y.reshape(N_C0), cc0z.reshape(N_C0)
    neg_C0 = jnp.stack([-c0x1, -c0y1, -c0z1], axis=1)  # (N_C0, 3)

    if not top2:
        s0 = neg_C0 @ A_T[:, :N_C0] + ha2[None, :N_C0]
        s0_m = jnp.where(SAME_C0, jnp.float32(1e9), s0.reshape(5, P_cc, 5, P_cc)).reshape(N_C0, N_C0)
        idx_0 = jnp.argmin(s0_m, axis=1)
        val_0 = ha2[idx_0] - (c0x1 * apx1[idx_0] + c0y1 * apy1[idx_0] + c0z1 * apz1[idx_0])

        sr = neg_C0 @ A_T[:, N_C0:] + ha2[None, N_C0:]
        idx_r = jnp.argmin(sr, axis=1) + jnp.int32(N_C0)
        val_r = ha2[idx_r] - (c0x1 * apx1[idx_r] + c0y1 * apy1[idx_r] + c0z1 * apz1[idx_r])
        idx_cc = jnp.where(val_0 < val_r, idx_0, idx_r).reshape(5, P_cc)
        return idx_cp, idx_cc, None, apx30, apy30, apz30, apx1, apy1, apz1

    # Distinct-coil Top-2 nearest neighbors via coil-grouped reduction (zero giant mask!)
    scores = (neg_C0 @ A_T + ha2[None, :]).reshape(5, P_cc, 30, P_cc)
    q_min_per_coil = jnp.argmin(scores, axis=-1)  # (5, P_cc, 30)
    d_per_coil = jnp.min(scores, axis=-1)  # (5, P_cc, 30)
    d_masked = jnp.where(SELF_COIL_30, jnp.float32(1e9), d_per_coil)
    c1 = jnp.argmin(d_masked, axis=-1)  # (5, P_cc)
    q1 = jnp.take_along_axis(q_min_per_coil, c1[:, :, None], axis=-1)[:, :, 0]
    idx_cc1 = c1 * P_cc + q1

    is_c1 = c1[:, :, None] == jnp.arange(30)[None, None, :]
    d_masked2 = jnp.where(SELF_COIL_30 | is_c1, jnp.float32(1e9), d_per_coil)
    c2 = jnp.argmin(d_masked2, axis=-1)
    q2 = jnp.take_along_axis(q_min_per_coil, c2[:, :, None], axis=-1)[:, :, 0]
    idx_cc2 = c2 * P_cc + q2
    return idx_cp, idx_cc1, idx_cc2, apx30, apy30, apz30, apx1, apy1, apz1


def _bidir_seg_proj(cx5, cy5, cz5, apx30, apy30, apz30, idx_cc, P_cc):
    cj, nq = idx_cc // P_cc, idx_cc % P_cc
    nq_f = (nq + 1) % P_cc
    nq_b = (nq - 1) % P_cc
    ax, ay, az = apx30[cj, nq], apy30[cj, nq], apz30[cj, nq]

    abx_f, aby_f, abz_f = apx30[cj, nq_f] - ax, apy30[cj, nq_f] - ay, apz30[cj, nq_f] - az
    tf = jnp.clip(((cx5 - ax) * abx_f + (cy5 - ay) * aby_f + (cz5 - az) * abz_f) / (abx_f * abx_f + aby_f * aby_f + abz_f * abz_f + 1e-10), 0.0, 1.0)
    dxf, dyf, dzf = cx5 - (ax + tf * abx_f), cy5 - (ay + tf * aby_f), cz5 - (az + tf * abz_f)
    d2_f = dxf * dxf + dyf * dyf + dzf * dzf

    abx_b, aby_b, abz_b = apx30[cj, nq_b] - ax, apy30[cj, nq_b] - ay, apz30[cj, nq_b] - az
    tb = jnp.clip(((cx5 - ax) * abx_b + (cy5 - ay) * aby_b + (cz5 - az) * abz_b) / (abx_b * abx_b + aby_b * aby_b + abz_b * abz_b + 1e-10), 0.0, 1.0)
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
        idx_cp, idx_cc, _, apx30, apy30, apz30, apx1, apy1, apz1 = _closest_cp_cc_sgemm(ccx, ccy, ccz, neg_S, P_cc, top2=False)
        d_cc, _, _, _, _, _, _, _ = _bidir_seg_proj(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc, P_cc)
        min_cc = jnp.min(d_cc) / mr_unit
        min_cp = jnp.sqrt(jnp.min((sx[:, 0] - apx1[idx_cp]) ** 2 + (sy[:, 0] - apy1[idx_cp]) ** 2 + (sz[:, 0] - apz1[idx_cp]) ** 2) + 1e-8) / mr_unit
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


def make_stage_sgemm(n_th, n_ze, P_bs, P_cc, P_cv, solve_fn, spec_mult=1.0, top2_cc=False, cv_margin=0.88):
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
    S = n_th * n_ze
    K_bs = 5 * P_bs
    M_bs = 30 * P_bs
    sr = spec_r * jnp.float32(spec_mult)
    sr2 = sr * sr

    def _cc_term(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc, w_cc, req_cc):
        d_cc, dx_cc, dy_cc, dz_cc, cj, nq, nq_end, t_seg = _bidir_seg_proj(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc, P_cc)
        sym_k, prim_j = cj // 5, cj % 5
        r_cc = (w_cc * jax.nn.relu((req_cc * 1.10 - d_cc) / req_cc)).reshape(-1)
        gcc_s = jnp.where(d_cc < req_cc * 1.10, -w_cc / req_cc / d_cc, 0.0)
        g_cc_pt = jnp.stack([gcc_s * dx_cc, gcc_s * dy_cc, gcc_s * dz_cc], axis=-1)
        J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
        g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
        B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, nq].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, nq_end].transpose(1, 2, 0)
        J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
        J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * P_cc, 225)
        return r_cc, J_cc_cm

    def step_fn(x0, w0, lam0, surf, reqs):
        sx, sy, sz, nx, ny, nz, neg_S, neg2_S, s2, mr_unit = surf
        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        cm = x0[:225].reshape(5, 3, 15)
        ci = x0[225:] * 1e5

        ccx, ccy, ccz = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        idx_cp, idx_cc1, idx_cc2, apx30, apy30, apz30, apx1, apy1, apz1 = _closest_cp_cc_sgemm(
            ccx, ccy, ccz, neg_S, P_cc, top2=top2_cc
        )

        # Exact BLAS-3 SGEMM + SO(3)-equivariant Biot-Savart forward & Jacobian (2.6x faster on 1-core ORT!)
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = cm[:, 0, :] @ dB_bs_dt, cm[:, 1, :] @ dB_bs_dt, cm[:, 2, :] @ dB_bs_dt
        px, py, pz = _sym_coords(c0x, c0y, c0z)
        dlx, dly, dlz = _sym_coords(dc0x, dc0y, dc0z)
        pxf, pyf, pzf = px.reshape(M_bs), py.reshape(M_bs), pz.reshape(M_bs)
        dlxf, dlyf, dlzf = dlx.reshape(M_bs), dly.reshape(M_bs), dlz.reshape(M_bs)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(30), P_bs)[None, :]

        P_mat = jnp.stack([pxf, pyf, pzf], axis=0)  # (3, M_bs)
        p2 = (pxf * pxf + pyf * pyf + pzf * pzf)[None, :]
        d2 = jnp.maximum(s2 + p2 + neg2_S @ P_mat, 1e-8)
        r_inv = jax.lax.rsqrt(d2)
        r2_inv = r_inv * r_inv
        inv_r3 = r_inv * r2_inv
        ww = all_I * inv_r3

        Q = jnp.stack([
            dlxf, dlyf, dlzf,
            dlyf * pzf - dlzf * pyf,
            dlzf * pxf - dlxf * pzf,
            dlxf * pyf - dlyf * pxf,
        ], axis=1)  # (M_bs, 6)
        UV = ww @ Q  # (S, 6)
        Bx = (sz[:, 0] * UV[:, 1] - sy[:, 0] * UV[:, 2] - UV[:, 3])[:, None]
        By = (sx[:, 0] * UV[:, 2] - sz[:, 0] * UV[:, 0] - UV[:, 4])[:, None]
        Bz = (sy[:, 0] * UV[:, 0] - sx[:, 0] * UV[:, 1] - UV[:, 5])[:, None]
        B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
        inv_B = jax.lax.rsqrt(B2)
        Bn = Bx * nx + By * ny + Bz * nz
        fe = (Bn * inv_B)[:, 0]

        r_fe = 0.02 * (fe / req_fe) + w0[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        dr_dfe = (0.02 / req_fe + w0[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0))[:, None]
        c_b = Bn * inv_B / B2
        ux, uy, uz = (nx * inv_B - c_b * Bx) * dr_dfe, (ny * inv_B - c_b * By) * dr_dfe, (nz * inv_B - c_b * Bz) * dr_dfe
        su_x, su_y, su_z = sy * uz - sz * uy, sz * ux - sx * uz, sx * uy - sy * ux
        U_mat = jnp.concatenate([su_x, su_y, su_z, -ux, -uy, -uz], axis=1)  # (S, 6)
        ucr = U_mat @ Q.T  # (S, M_bs)
        J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P_bs) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5

        # SO(3) equivariant contraction over k=0..5 (det(R_k)=+1) BEFORE cross-products:
        # cuts (S, M_bs) backward memory traffic by >5x (identical to 3.8e-7 FP32).
        cw = (3.0 * ucr * r2_inv) * ww
        W5 = jnp.matmul(R_MAT5[None, :, :], ww.reshape(S, 6, K_bs))
        C6 = jnp.matmul(R_MAT6[None, :, :], cw.reshape(S, 6, K_bs))
        W00, W10, W01, W11, W22 = W5[:, 0], W5[:, 1], W5[:, 2], W5[:, 3], W5[:, 4]
        Csum, C00, C10, C01, C11, C22 = C6[:, 0], C6[:, 1], C6[:, 2], C6[:, 3], C6[:, 4], C6[:, 5]

        qx, qy, qz = ux * W00 + uy * W10, ux * W01 + uy * W11, uz * W22
        c0xf, c0yf, c0zf = c0x.reshape(1, K_bs), c0y.reshape(1, K_bs), c0z.reshape(1, K_bs)
        dc0xf, dc0yf, dc0zf = dc0x.reshape(1, K_bs), dc0y.reshape(1, K_bs), dc0z.reshape(1, K_bs)

        fp_x = (sx * C00 + sy * C10 - c0xf * Csum - (qy * dc0zf - qz * dc0yf)).reshape(S, 5, P_bs)
        fp_y = (sx * C01 + sy * C11 - c0yf * Csum - (qz * dc0xf - qx * dc0zf)).reshape(S, 5, P_bs)
        fp_z = (sz * C22 - c0zf * Csum - (qx * dc0yf - qy * dc0xf)).reshape(S, 5, P_bs)

        fl_x = (su_x * W00 + su_y * W10 + (qy * c0zf - qz * c0yf)).reshape(S, 5, P_bs)
        fl_y = (su_x * W01 + su_y * W11 + (qz * c0xf - qx * c0zf)).reshape(S, 5, P_bs)
        fl_z = (su_z * W22 + (qx * c0yf - qy * c0xf)).reshape(S, 5, P_bs)

        fp_2d = jnp.stack([fp_x, fp_y, fp_z], axis=2).reshape(S * 15, P_bs)
        fl_2d = jnp.stack([fl_x, fl_y, fl_z], axis=2).reshape(S * 15, P_bs)
        J_cm_fe = (fp_2d @ B_bs_T + fl_2d @ dB_bs_dt_T).reshape(S, 225)
        J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

        # Curvature + arclength Jacobian (skip cv matmul via cond when all points below threshold)
        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
        curv = cr_norm / (spd * spd2)
        r_cv = w0[3] * jax.nn.relu((curv - req_cv * cv_margin) / req_cv)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        r_arc = 0.3 * (spd - mean_spd) / mean_spd
        # Retain v25's 1.5 Jacobian scale on tangential speed to prevent sample-node bunching
        arc_c = 1.5 / (mean_spd * spd)
        J_arc_n = jnp.stack([
            (arc_c * dcx)[:, :, None] * dB_cv.T[None],
            (arc_c * dcy)[:, :, None] * dB_cv.T[None],
            (arc_c * dcz)[:, :, None] * dB_cv.T[None],
        ], axis=2).reshape(5, P_cv, 45)
        JTJ_arc_blocks = jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
        g_arc_blocks = jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None])

        def _cv_jac(_):
            w_cv_act = jnp.where(curv > req_cv * cv_margin, w0[3] / req_cv, 0.0)
            inv_s3 = w_cv_act / (cr_norm * spd * spd2)
            vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
            gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
            coef_cv = 3.0 * w_cv_act * curv / spd2
            gdx_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx
            gdy_cv = (d2cz * vx - d2cx * vz) - coef_cv * dcy
            gdz_cv = (d2cx * vy - d2cy * vx) - coef_cv * dcz
            J_cv_n = jnp.stack([
                gdx_cv[:, :, None] * dB_cv.T[None] + gd2x[:, :, None] * d2B_cv.T[None],
                gdy_cv[:, :, None] * dB_cv.T[None] + gd2y[:, :, None] * d2B_cv.T[None],
                gdz_cv[:, :, None] * dB_cv.T[None] + gd2z[:, :, None] * d2B_cv.T[None],
            ], axis=2).reshape(5, P_cv, 45)
            return jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n), jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None])

        JTJ_cv_only, g_cv_only = jax.lax.cond(
            jnp.any(curv > req_cv * cv_margin),
            _cv_jac,
            lambda _: (jnp.zeros((5, 45, 45), jnp.float32), jnp.zeros((5, 45, 1), jnp.float32)),
            None,
        )
        JTJ_cv_blocks = JTJ_cv_only + JTJ_arc_blocks
        g_cv_cm = (g_cv_only + g_arc_blocks).reshape(225)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

        # Coil-to-plasma Jacobian (skip via cond when all surface points clear req_cp * 1.09)
        dpx, dpy, dpz = sx[:, 0] - apx1[idx_cp], sy[:, 0] - apy1[idx_cp], sz[:, 0] - apz1[idx_cp]
        d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
        r_cp = w0[2] * jax.nn.relu((req_cp * 1.09 - d_cp) / req_cp)

        def _cp_jac(_):
            cp_k, cp_j, cp_q = idx_cp // (5 * P_cc), (idx_cp // P_cc) % 5, idx_cp % P_cc
            gcp_s = jnp.where(d_cp < req_cp * 1.09, w0[2] / req_cp / d_cp, 0.0)
            gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
            g_cp_prim = jnp.stack([
                R00[cp_k] * gcpx + R10[cp_k] * gcpy,
                R01[cp_k] * gcpx + R11[cp_k] * gcpy,
                R22[cp_k] * gcpz,
            ], axis=-1)
            J_cp_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(S, 45)
            m_cp = eye5[cp_j].T[:, :, None]
            J_cp_blk = m_cp * J_cp_45[None, :, :]
            JTJ_cp_v = jax.scipy.linalg.block_diag(*[J_cp_blk[i].T @ J_cp_blk[i] for i in range(5)])
            g_cp_v = jnp.matmul(J_cp_blk.transpose(0, 2, 1), (m_cp[:, :, 0] * r_cp[None, :])[:, :, None]).reshape(225)
            return JTJ_cp_v, g_cp_v

        JTJ_cp, g_cp_cm = jax.lax.cond(
            jnp.any(d_cp < req_cp * 1.09),
            _cp_jac,
            lambda _: (jnp.zeros((225, 225), jnp.float32), jnp.zeros((225,), jnp.float32)),
            None,
        )

        # Coil-to-coil Jacobian (skip dense 225x560x225 SGEMM via cond when all pairs clear req_cc * 1.10!)
        d_cc1, dx_cc1, dy_cc1, dz_cc1, cj1, nq1, nq_end1, t_seg1 = _bidir_seg_proj(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc1, P_cc)
        r_cc1 = (w0[1] * jax.nn.relu((req_cc * 1.10 - d_cc1) / req_cc)).reshape(-1)
        cost_cc = jnp.sum(r_cc1 ** 2)

        def _cc_jac(_):
            sym_k, prim_j = cj1 // 5, cj1 % 5
            gcc_s = jnp.where(d_cc1 < req_cc * 1.10, -w0[1] / req_cc / d_cc1, 0.0)
            g_cc_pt = jnp.stack([gcc_s * dx_cc1, gcc_s * dy_cc1, gcc_s * dz_cc1], axis=-1)
            J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
            g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
            B_q_seg = (1.0 - t_seg1)[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0) + t_seg1[:, :, None] * B_cc[:, nq_end1].transpose(1, 2, 0)
            J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
            J_cc1 = (J_cc_i + J_cc_j).reshape(5 * P_cc, 225)
            return J_cc1.T @ J_cc1, J_cc1.T @ r_cc1

        JTJ_cc, g_cc_cm = jax.lax.cond(
            jnp.any(d_cc1 < req_cc * 1.10),
            _cc_jac,
            lambda _: (jnp.zeros((225, 225), jnp.float32), jnp.zeros((225,), jnp.float32)),
            None,
        )
        if top2_cc:
            r_cc2, J_cc2 = _cc_term(ccx, ccy, ccz, apx30, apy30, apz30, idx_cc2, w0[1] * jnp.float32(0.5), req_cc)
            JTJ_cc = JTJ_cc + J_cc2.T @ J_cc2
            g_cc_cm = g_cc_cm + J_cc2.T @ r_cc2
            cost_cc = cost_cc + jnp.sum(r_cc2 ** 2)

        JTJ_cm = JTJ_cp + JTJ_cc + JTJ_cv + jnp.diag(sr2)
        JTJ = J_fe.T @ J_fe
        JTJ = JTJ.at[:225, :225].add(JTJ_cm)
        JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
        g_cm = g_cp_cm + g_cc_cm + g_cv_cm + sr2 * x0[:225]
        g = J_fe.T @ r_fe
        g = g.at[:225].add(g_cm)
        A = JTJ + lam0 * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg) + 1e-4 * jnp.eye(230, dtype=jnp.float32)
        c0_val = 0.5 * (jnp.sum(r_fe ** 2) + cost_cc + jnp.sum(r_cp ** 2) + jnp.sum(r_cv ** 2) + jnp.sum(r_arc ** 2) + jnp.sum((sr * x0[:225]) ** 2))

        dx_step = solve_fn(A, -g)
        dx_step = dx_step * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx_step * dx_step) + 1e-12))
        x_try = x0 + dx_step

        # Fast SGEMM trial cost evaluation (reuses idx_cc, idx_cp!)
        cm_t = x_try[:225].reshape(5, 3, 15)
        ci_t = x_try[225:] * 1e5
        ccx_t, ccy_t, ccz_t = cm_t[:, 0, :] @ B_cc, cm_t[:, 1, :] @ B_cc, cm_t[:, 2, :] @ B_cc
        apx_t, apy_t, apz_t = _sym_coords(ccx_t, ccy_t, ccz_t)
        apx30_t, apy30_t, apz30_t = apx_t.reshape(30, P_cc), apy_t.reshape(30, P_cc), apz_t.reshape(30, P_cc)
        apx1_t, apy1_t, apz1_t = apx30_t.reshape(30 * P_cc), apy30_t.reshape(30 * P_cc), apz30_t.reshape(30 * P_cc)
        d_cc1_t, _, _, _, _, _, _, _ = _bidir_seg_proj(ccx_t, ccy_t, ccz_t, apx30_t, apy30_t, apz30_t, idx_cc1, P_cc)
        r_cc_t = w0[1] * jax.nn.relu((req_cc * 1.10 - d_cc1_t) / req_cc)
        cost_cc_t = jnp.sum(r_cc_t ** 2)
        if top2_cc:
            d_cc2_t, _, _, _, _, _, _, _ = _bidir_seg_proj(ccx_t, ccy_t, ccz_t, apx30_t, apy30_t, apz30_t, idx_cc2, P_cc)
            cost_cc_t = cost_cc_t + jnp.sum((w0[1] * jnp.float32(0.5) * jax.nn.relu((req_cc * 1.10 - d_cc2_t) / req_cc)) ** 2)
        d_cp_t = jnp.sqrt((sx[:, 0] - apx1_t[idx_cp]) ** 2 + (sy[:, 0] - apy1_t[idx_cp]) ** 2 + (sz[:, 0] - apz1_t[idx_cp]) ** 2 + 1e-8)
        r_cp_t = w0[2] * jax.nn.relu((req_cp * 1.09 - d_cp_t) / req_cp)

        fe_t = _biotsavart_fe_sgemm(cm_t, ci_t, B_bs, dB_bs_dt, surf)
        r_fe_t = 0.02 * (fe_t / req_fe) + w0[0] * jnp.sign(fe_t) * jax.nn.relu((jnp.abs(fe_t) - req_fe * 0.65) / req_fe)

        dcx_t, dcy_t, dcz_t = cm_t[:, 0, :] @ dB_cv, cm_t[:, 1, :] @ dB_cv, cm_t[:, 2, :] @ dB_cv
        d2x_t, d2y_t, d2z_t = cm_t[:, 0, :] @ d2B_cv, cm_t[:, 1, :] @ d2B_cv, cm_t[:, 2, :] @ d2B_cv
        spd2_t = dcx_t * dcx_t + dcy_t * dcy_t + dcz_t * dcz_t + 1e-8
        spd_t = jnp.sqrt(spd2_t)
        crx_t, cry_t, crz_t = dcy_t * d2z_t - dcz_t * d2y_t, dcz_t * d2x_t - dcx_t * d2z_t, dcx_t * d2y_t - dcy_t * d2x_t
        curv_t = jnp.sqrt(crx_t * crx_t + cry_t * cry_t + crz_t * crz_t + 1e-10) / (spd_t * spd2_t)
        r_cv_t = w0[3] * jax.nn.relu((curv_t - req_cv * cv_margin) / req_cv)
        mean_spd_t = jnp.mean(spd_t, axis=-1, keepdims=True) + 1e-6
        r_arc_t = 0.3 * (spd_t - mean_spd_t) / mean_spd_t
        c_try = 0.5 * (jnp.sum(r_fe_t ** 2) + cost_cc_t + jnp.sum(r_cp_t ** 2) + jnp.sum(r_cv_t ** 2) + jnp.sum(r_arc_t ** 2) + jnp.sum((sr * x_try[:225]) ** 2))

        acc = c_try < c0_val
        xv = jnp.where(acc, x_try, x0)
        lam_v = jnp.where(acc, jnp.maximum(lam0 * 0.4, 1e-3), jnp.minimum(lam0 * 3.5, 20.0))
        w_out = jnp.where(acc, jnp.minimum(w0 * 2.2, 600.0), w0)

        # Free stage-level trial metrics (reused in s30 do_check to skip redundant Biot-Savart!)
        max_fe_t = jnp.max(jnp.abs(fe_t))
        max_cv_t = jnp.max(curv_t) * mr_unit
        min_cc_t = jnp.min(d_cc1_t) / mr_unit
        min_cp_t = jnp.min(d_cp_t) / mr_unit
        # Strict chk16-equivalent early-exit trigger for s16 (prevents premature w escalation)
        stage_ok = (
            acc
            & (max_fe_t <= reqs[3] * 0.86)
            & (max_cv_t <= reqs[2] * 0.84)
            & (min_cc_t >= reqs[0] * 1.05)
            & (min_cp_t >= reqs[1] * 1.05)
        )
        return xv, w_out, lam_v, stage_ok, acc, max_fe_t, max_cv_t

    return step_fn


eval_surf_16 = make_surf_geom(16, 16)
eval_surf_24 = make_surf_geom(24, 24)
eval_surf_30 = make_surf_geom(30, 30)
eval_surf_30_dual = make_surf_geom(30, 30, stagger=True)
eval_surf_36 = make_surf_geom(36, 36)

eval_metrics_16, _ = make_metrics_checker(16, 16, 24, 64, 120)
eval_metrics_30, eval_cc_cp_30 = make_metrics_checker(30, 30, 40, 112, 192)

# Exact v25 grids with zero-mask SGEMM + SO(3) Biot-Savart + active-constraint cond-gating + recursive BLAS-3 Cholesky
s16_fn = make_stage_sgemm(16, 16, 20, 64, 96, lambda A, b: pcg_solve(A, b, 28), spec_mult=1.0, top2_cc=False, cv_margin=0.88)
s24_fn = make_stage_sgemm(24, 24, 28, 80, 120, lambda A, b: pcg_solve(A, b, 28), spec_mult=1.0, top2_cc=False, cv_margin=0.88)
s30_fn = make_stage_sgemm(30, 30, 40, 112, 192, chol_direct_solve, spec_mult=0.3, top2_cc=False, cv_margin=0.86)
s36_fn = make_stage_sgemm(36, 36, 40, 112, 192, chol_direct_solve, spec_mult=0.3, top2_cc=False, cv_margin=0.86)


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


def run_lm_loop(x0, v4_0, surf16, surf24, surf30, req, max_steps=38, k1=8, k2=15):
    bv0 = jnp.max(v4_0)

    def cond(carry):
        x, w, l, k, bx, bv, v4 = carry
        return (k < max_steps) & (bv > 0.0)

    def body(carry):
        x, w, l, k, bx, bv, v4 = carry
        l_in = jnp.where((k == k1) | (k == k2), jnp.float32(0.03), l)

        def do_16(z):
            return s16_fn(z[0], z[1], z[2], surf16, req)

        def do_24(z):
            return s24_fn(z[0], z[1], z[2], surf24, req)

        def do_30(z):
            return s30_fn(z[0], z[1], z[2], surf30, req)

        x_try, _, l_try, stage_ok, acc, fe_t, cv_t = jax.lax.cond(
            k < k1,
            do_16,
            lambda z: jax.lax.cond(k < k2, do_24, do_30, z),
            (x, w, l_in),
        )

        def do_check(z):
            xt, lt = z
            # On accepted s30 steps (k >= k2), fe_t (primal 30x30, P_bs=40) and cv_t (P_cv=192)
            # are already exact on surf30! Reuse them and run only 1.7ms eval_cc_cp_30.
            def _eval_s30_fast(__):
                m_cc, m_cp = eval_cc_cp_30(xt, surf30)
                return metrics_to_viol4(m_cc, m_cp, cv_t, fe_t, req)

            def _eval_full(__):
                m_cc, m_cp, m_cv, m_fe = eval_metrics_30(xt, surf30)
                return metrics_to_viol4(m_cc, m_cp, m_cv, m_fe, req)

            v4_t = jax.lax.cond((k >= k2) & acc, _eval_s30_fast, _eval_full, None)
            vt = jnp.max(v4_t)
            better = vt < bv
            ok_step = vt < bv + 0.05
            nbx = jnp.where(better, xt, bx)
            nbv = jnp.where(better, vt, bv)
            nx = jnp.where(ok_step, xt, bx)
            nl = jnp.where(ok_step, lt, jnp.minimum(l_in * 4.0, 20.0))
            nv4 = jnp.where(ok_step, v4_t, v4)
            nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
            fixed_pt = (
                (k >= k2 + 1)
                & (vt >= bv + 0.05)
                & (l_in >= jnp.float32(19.99))
                & (jnp.max(jnp.abs(nw - w)) <= jnp.float32(0.0))
                & (jnp.max(jnp.abs(nx - x)) <= jnp.float32(0.0))
            )
            nk = jnp.where(fixed_pt, jnp.int32(max_steps), k + jnp.int32(1))
            return nx, nw, nl, nk, nbx, nbv, nv4

        def skip_check(z):
            xt, lt = z
            return xt, w, lt, k + jnp.int32(1), bx, bv, v4

        # Exact v25 check cadence: stage_ok in s16, every 2 steps in s24/s30, or last step
        need_chk = jax.lax.cond(
            k < k1,
            lambda _: (k == k1 - 1) | stage_ok,
            lambda _: (k % 2 == 1) | (k == max_steps - 1),
            None,
        )
        return jax.lax.cond(need_chk, do_check, skip_check, (x_try, l_try))

    init = (x0, wt, jnp.float32(0.05), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[4], out[5]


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

    # Two-tier ultra-fast Stage-0 exit:
    # Tier 0A (~1.5ms): strict coarse-grid check -> instant exit for clearly feasible shapes!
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
        # Detect severe initial coil-to-coil collision directly from c16 to avoid wasting eval_metrics_30(x0)
        severe_cc0 = ((reqs[0] * 1.04 - c16) / reqs[0]) > jnp.float32(0.20)

        def _ev_x0(__):
            mc, mp, mv, mf = eval_metrics_30(x0, surf30)
            return mc, mp, mv, mf, metrics_to_viol4(mc, mp, mv, mf, reqs)

        def _skip_x0(__):
            z = jnp.float32(0.0)
            return z, z, z, z, jnp.full((4,), 10.0, jnp.float32)

        m_cc0, m_cp0, m_cv0, m_fe0, v4_x0 = jax.lax.cond(maybe_ok0 | (~severe_cc0), _ev_x0, _skip_x0, None)
        ok0_exact = maybe_ok0 & metrics_ok_x0(m_cc0, m_cp0, m_cv0, m_fe0, reqs)

        def run_fallback(__):
            surf24 = eval_surf_24(rc_n, zs_n)

            def get_seed_and_v4(att):
                def s_x0(___):
                    return jax.lax.cond(
                        severe_cc0,
                        lambda ____: (x0, metrics_to_viol4(*eval_metrics_30(x0, surf30), reqs)),
                        lambda ____: (x0, v4_x0),
                        None,
                    )

                def s125(___):
                    cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.25)
                    xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
                    m_cc, m_cp, m_cv, m_fe = eval_metrics_30(xs, surf30)
                    return xs, metrics_to_viol4(m_cc, m_cp, m_cv, m_fe, reqs)

                def s145(___):
                    cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.45)
                    xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
                    m_cc, m_cp, m_cv, m_fe = eval_metrics_30(xs, surf30)
                    return xs, metrics_to_viol4(m_cc, m_cp, m_cv, m_fe, reqs)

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
                xt, bvt = run_lm_loop(xs, v4_s, surf16, surf24, surf30, reqs, max_steps=38, k1=8, k2=15)
                better = bvt < bvb
                return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)

            out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
            x_cand = out[0]

            # Post-exit staggered dual-grid anti-aliasing guard (~1.5ms check!):
            # Only when inter-sample surface ripple exceeds 0.90*req_fe, run up to 3 early-exit fine-grid (36x36) polish steps.
            surf30_dual = eval_surf_30_dual(rc_n, zs_n)
            fe_dual = _eval_fe_only(x_cand, surf30_dual)

            def _polish_36(___):
                surf36 = eval_surf_36(rc_n, zs_n)

                def _pcond(c):
                    return (c[3] < 3) & (~c[4])

                def _pbody(c):
                    xp, wp, lp, i, _ = c
                    xn, wn, ln, sok, _, _, _ = s36_fn(xp, wp, lp, surf36, reqs)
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


if __name__ == "__main__":
    import argparse

    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--out", type=str, default="")
    _a, _ = _ap.parse_known_args()

    print(f"Tracing to_onnx (ckpt={_loaded_ckpt})...", flush=True)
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

    fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

    # Only compress large initializers to FP16 if raw model exceeds 46 MiB (avoids Cast latency!)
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
    out = _a.out or os.environ.get("HQ_ONNX_OUT") or str(Path(os.environ.get("HQ_ARTIFACTS_DIR", Path.home() / "coilstellaration-work")) / "onnx" / "fresh_lm_fixed_candidate.onnx")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out)
    print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB (raw={raw_bytes/1e6:.2f} MB)", flush=True)
