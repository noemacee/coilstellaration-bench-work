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


def surf_basis_half_compact(n_th, n_ze):
    """Stellarator-symmetric half-period [0, pi] surface basis using only (cos, sin) matrices.

    Derivatives dR/dth, dR/dnze, dZ/dth, dZ/dnze are computed via mode-weighted RHS vectors
    against the same (cos_s, sin_s) matrices, eliminating 4/6 surface basis tensors (~0.31M params).
    """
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


def make_surf_geom(n_th, n_ze):
    """Precompute half-period surface points, unit normals, SGEMM keys, and dual tangent-cell basis."""
    cos_s, sin_s, ms_f, ns_f, nze_f = surf_basis_half_compact(n_th, n_ze)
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
        # Precompute 2x2 non-orthogonal dual tangent-cell vectors for _surf_cell_proj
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


def closest_cp_cc_top1(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, same_c0, c_i_idx):
    """BLAS-SGEMM nearest-coil-point search for cp and Top-1 cc (used in viol4)."""
    N_C0 = n_b * P_cc
    M_cc = s_b * N_C0
    apx_1, apy_1, apz_1 = apx.reshape(M_cc), apy.reshape(M_cc), apz.reshape(M_cc)
    v_cc_1 = jnp.broadcast_to(valid_sc, (s_b, n_b, P_cc)).reshape(M_cc)
    ax_v = jnp.where(v_cc_1, apx_1, jnp.float32(0.0))
    ay_v = jnp.where(v_cc_1, apy_1, jnp.float32(0.0))
    az_v = jnp.where(v_cc_1, apz_1, jnp.float32(0.0))
    A_pts_T = jnp.stack([ax_v, ay_v, az_v], axis=0)
    half_a2 = jnp.where(v_cc_1, jnp.float32(0.5) * (ax_v * ax_v + ay_v * ay_v + az_v * az_v), jnp.float32(1e9))

    idx_cp = jnp.argmin(neg_S_pts @ A_pts_T + half_a2[None, :], axis=1)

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
    return idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1


def closest_cp_cc_top2(cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off):
    """BLAS-SGEMM nearest-coil search for cp and Top-2 distinct non-self coils for cc."""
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

    # Guard against self-selection (e.g. if nfp=1, ncoils=1 has only 1 other coil)
    valid_sc_pair_1d = valid_sc_pair.reshape(N_C0 * S_C)
    ok1 = valid_sc_pair_1d[row_sc_off + sc1]
    ok2 = valid_sc_pair_1d[row_sc_off + sc2] & (sc2 != sc1)
    p1 = p_pc_1d[row_sc_off + sc1]
    p2 = p_pc_1d[row_sc_off + sc2]
    return idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1


def make_viol4_b(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv):
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    M_tot = s_b * n_b * P_bs
    same_c0 = jnp.arange(n_b)[:, None, None, None] == jnp.arange(n_b)[None, None, :, None]
    c_i_idx = jnp.repeat(jnp.arange(n_b, dtype=jnp.int32), P_cc)

    def viol4(x, reqs, mr_unit, surf_geom, sym_ctx):
        cm = x[:n_b * 45].reshape(n_b, 3, 15)
        ci = x[n_b * 45:]
        (
            sx, sy, sz, sx1, sy1, sz1, nx, ny, nz, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = surf_geom
        R_sym, s_sign, _, mask_c, valid_sc = sym_ctx

        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs) * dt_bs, (cm[:, 1, :] @ dB_bs) * dt_bs, (cm[:, 2, :] @ dB_bs) * dt_bs
        px = R_sym[:, 0, 0, None, None] * c0x + R_sym[:, 0, 1, None, None] * c0y
        py = R_sym[:, 1, 0, None, None] * c0x + R_sym[:, 1, 1, None, None] * c0y
        pz = R_sym[:, 2, 2, None, None] * c0z
        dlx = R_sym[:, 0, 0, None, None] * dc0x + R_sym[:, 0, 1, None, None] * dc0y
        dly = R_sym[:, 1, 0, None, None] * dc0x + R_sym[:, 1, 1, None, None] * dc0y
        dlz = R_sym[:, 2, 2, None, None] * dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

        If = jnp.broadcast_to(I_sc, (s_b, n_b, P_bs)).reshape(1, M_tot)
        udlx, udly, udlz = dlx.reshape(1, M_tot) * If, dly.reshape(1, M_tot) * If, dlz.reshape(1, M_tot) * If
        rx, ry, rz = sx - px.reshape(1, M_tot), sy - py.reshape(1, M_tot), sz - pz.reshape(1, M_tot)
        r2 = rx * rx + ry * ry + rz * rz + 1e-12
        r_inv = jax.lax.rsqrt(r2)
        r3_inv = r_inv * (r_inv * r_inv)
        Bx = jnp.sum((udly * rz - udlz * ry) * r3_inv, axis=1)
        By = jnp.sum((udlz * rx - udlx * rz) * r3_inv, axis=1)
        Bz = jnp.sum((udlx * ry - udly * rx) * r3_inv, axis=1)
        max_fe = jnp.max(jnp.abs(Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx * Bx + By * By + Bz * Bz + 1e-12))

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        idx_cp, idx_j, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1 = closest_cp_cc_top1(
            cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, same_c0, c_i_idx
        )
        cpx_v, cpy_v, cpz_v = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx_v, spy_v, spz_v = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_v, cpy_v, cpz_v
        )
        min_cp = jnp.sqrt(jnp.min((spx_v - cpx_v)**2 + (spy_v - cpy_v)**2 + (spz_v - cpz_v)**2) + 1e-8) / mr_unit

        p_j = idx_j % P_cc
        base_j = idx_j - p_j
        dx_cc, dy_cc, dz_cc, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, base_j, p_j, P_cc)
        min_cc = jnp.sqrt(jnp.min(jnp.where(jnp.repeat(mask_c, P_cc), dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc, 1e6)) + 1e-8) / mr_unit

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        ddcx, ddcy, ddcz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cx_n, cy_n, cz_n = dcy * ddcz - dcz * ddcy, dcz * ddcx - dcx * ddcz, dcx * ddcy - dcy * ddcx
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-12
        curv = jnp.where(mask_c[:, None], jnp.sqrt(cx_n * cx_n + cy_n * cy_n + cz_n * cz_n + 1e-12) / (spd2 * jnp.sqrt(spd2)), 0.0) * mr_unit
        max_cv = jnp.max(curv)

        return jnp.array([
            jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3],
            jnp.maximum(0.0, reqs[0] * 1.08 - min_cc) / reqs[0],
            jnp.maximum(0.0, reqs[1] * 1.09 - min_cp) / reqs[1],
            jnp.maximum(0.0, max_cv - reqs[2] * 0.90) / reqs[2],
        ])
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
    r_coil = r_max + jnp.float32(d_mult) * reqs[1] * mr_unit
    Ro = Rc + r_coil * jnp.cos(th[None, :]); Zo = Zc + r_coil * jnp.sin(th[None, :])
    Xo, Yo = Ro * jnp.cos(ze[:, None]), Ro * jnp.sin(ze[:, None])
    B32, _, _, _ = coil_basis(32)
    w_proj = jnp.concatenate([jnp.full(7, 2.0 / 32.0, jnp.float32), jnp.array([1.0 / 32.0], jnp.float32), jnp.full(7, 2.0 / 32.0, jnp.float32)])
    cm = jnp.stack([(Xo @ B32.T) * w_proj[None, :], (Yo @ B32.T) * w_proj[None, :], (Zo @ B32.T) * w_proj[None, :]], axis=1)
    cu = jnp.full((N_MAX,), 3.0, jnp.float32)
    return jnp.concatenate([cm.reshape(N_MAX * 45), cu]).astype(jnp.float32)


def make_stage_v2(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv, use_pcg=False):
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_bs_T = B_bs.T
    dB_bs_dt_T = (dB_bs * dt_bs).T
    B_cc, _, _, _ = coil_basis(P_cc)
    B_cc_T = B_cc.T
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    dB_cv_T = dB_cv.T
    d2B_cv_T = d2B_cv.T
    N_S = n_th * n_ze
    N_V = n_b * 46
    N_C0 = n_b * P_cc
    S_C = s_b * n_b
    K_bs = n_b * P_bs
    M_tot = s_b * K_bs
    eye_n = jnp.eye(n_b, dtype=jnp.float32)
    c_i_idx = jnp.repeat(jnp.arange(n_b, dtype=jnp.int32), P_cc)
    p_i_idx = jnp.tile(jnp.arange(P_cc, dtype=jnp.int32), n_b)
    sc_ids = jnp.arange(S_C, dtype=jnp.int32)[None, :]
    row_sc_off = jnp.arange(N_C0, dtype=jnp.int32) * S_C
    m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)
    spec_r = 0.005 * m_wt
    cv_norm = jnp.float32(np.sqrt(160.0 / P_cv)) if P_cv > 160 else jnp.float32(1.0)

    def chol_solve(A, b):
        B = 46; K = n_b
        idx = jnp.arange(B)
        I_B = jnp.eye(B, dtype=jnp.float32)
        def factor_inv_46(M):
            def body_c(k, L):
                col = M[:, k] - L @ L[k, :]
                diag = jnp.sqrt(jnp.maximum(col[k], 1e-8))
                return L.at[:, k].set(jnp.where(idx >= k, col / diag, 0.0))
            L = jax.lax.fori_loop(0, B, body_c, jnp.zeros((B, B), jnp.float32))
            def body_f(k, Y):
                rhs = I_B[k, :] - L[k, :] @ Y
                return Y.at[k, :].set(rhs / L[k, k])
            return jax.lax.fori_loop(0, B, body_f, jnp.zeros((B, B), jnp.float32))
        blocks = [[A[i*B:(i+1)*B, j*B:(j+1)*B] for j in range(K)] for i in range(K)]
        Linvs = [None] * K
        L_sub = [[None] * K for _ in range(K)]
        for j in range(K):
            Linv_j = factor_inv_46(blocks[j][j])
            Linvs[j] = Linv_j
            for i in range(j + 1, K):
                L_ij = blocks[i][j] @ Linv_j.T
                L_sub[i][j] = L_ij
                for l in range(j + 1, i + 1):
                    blocks[i][l] = blocks[i][l] - L_ij @ L_sub[l][j].T
        bv = [b[i*B:(i+1)*B] for i in range(K)]
        yv = [None] * K
        for i in range(K):
            rhs = bv[i]
            for j in range(i):
                rhs = rhs - L_sub[i][j] @ yv[j]
            yv[i] = Linvs[i] @ rhs
        xv = [None] * K
        for i in range(K - 1, -1, -1):
            rhs = yv[i]
            for j in range(i + 1, K):
                rhs = rhs - L_sub[j][i].T @ xv[j]
            xv[i] = Linvs[i].T @ rhs
        return jnp.concatenate(xv)

    def step_fn(x, w, lam, reqs, mr_unit, surf_geom, sym_ctx):
        (
            sx, sy, sz, sx1, sy1, sz1, nx, ny, nz, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = surf_geom
        R_sym, s_sign, _, mask_c, valid_sc = sym_ctx

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        cm = x[:n_b * 45].reshape(n_b, 3, 15); ci = x[n_b * 45:] * 1e5
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs) * dt_bs, (cm[:, 1, :] @ dB_bs) * dt_bs, (cm[:, 2, :] @ dB_bs) * dt_bs
        px = R_sym[:, 0, 0, None, None] * c0x + R_sym[:, 0, 1, None, None] * c0y
        py = R_sym[:, 1, 0, None, None] * c0x + R_sym[:, 1, 1, None, None] * c0y
        pz = R_sym[:, 2, 2, None, None] * c0z
        dlx = R_sym[:, 0, 0, None, None] * dc0x + R_sym[:, 0, 1, None, None] * dc0y
        dly = R_sym[:, 1, 0, None, None] * dc0x + R_sym[:, 1, 1, None, None] * dc0y
        dlz = R_sym[:, 2, 2, None, None] * dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

        pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
        dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
        If = jnp.broadcast_to(I_sc, (s_b, n_b, P_bs)).reshape(1, M_tot)

        rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
        r2 = rx * rx + ry * ry + rz * rz + 1e-12
        r_inv = jax.lax.rsqrt(r2)
        r2_inv = r_inv * r_inv
        r3_inv = r_inv * r2_inv
        wI = If * r3_inv
        cx_v, cy_v, cz_v = dlyf * rz - dlzf * ry, dlzf * rx - dlxf * rz, dlxf * ry - dlyf * rx
        Bx, By, Bz = jnp.sum(cx_v * wI, axis=1), jnp.sum(cy_v * wI, axis=1), jnp.sum(cz_v * wI, axis=1)

        B2 = Bx * Bx + By * By + Bz * Bz + 1e-12; sB = jax.lax.rsqrt(B2); Bn = Bx * nx + By * ny + Bz * nz; fe = Bn * sB
        r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.45) / req_fe)
        fe_wt = (0.02 + jnp.where(jnp.abs(fe) > req_fe * 0.45, w[0], 0.0)) / req_fe
        Bn_B2 = Bn * (sB * sB)
        sB_w = sB * fe_wt
        gBx, gBy, gBz = (nx - Bn_B2 * Bx) * sB_w, (ny - Bn_B2 * By) * sB_w, (nz - Bn_B2 * Bz) * sB_w

        gB_c = gBx[:, None] * cx_v + gBy[:, None] * cy_v + gBz[:, None] * cz_v
        rxgx = ry * gBz[:, None] - rz * gBy[:, None]
        rxgy = rz * gBx[:, None] - rx * gBz[:, None]
        rxgz = rx * gBy[:, None] - ry * gBx[:, None]
        g3 = (3.0 * gB_c * wI) * r2_inv
        gd_x = (dlyf * gBz[:, None] - dlzf * gBy[:, None]) * wI + g3 * rx
        gd_y = (dlzf * gBx[:, None] - dlxf * gBz[:, None]) * wI + g3 * ry
        gd_z = (dlxf * gBy[:, None] - dlyf * gBx[:, None]) * wI + g3 * rz
        gl_x, gl_y, gl_z = rxgx * wI, rxgy * wI, rxgz * wI

        # Block-diagonal R_sym contraction + single 2D SGEMM for J_cm (fe_wt already folded into gB)
        r00 = R_sym[None, :, 0, 0, None]; r10 = R_sym[None, :, 1, 0, None]
        r01 = R_sym[None, :, 0, 1, None]; r11 = R_sym[None, :, 1, 1, None]
        r22 = R_sym[None, :, 2, 2, None]
        gdx3, gdy3, gdz3 = gd_x.reshape(N_S, s_b, K_bs), gd_y.reshape(N_S, s_b, K_bs), gd_z.reshape(N_S, s_b, K_bs)
        glx3, gly3, glz3 = gl_x.reshape(N_S, s_b, K_bs), gl_y.reshape(N_S, s_b, K_bs), gl_z.reshape(N_S, s_b, K_bs)
        fp_x = jnp.sum(gdx3 * r00 + gdy3 * r10, axis=1).reshape(N_S, n_b, P_bs)
        fp_y = jnp.sum(gdx3 * r01 + gdy3 * r11, axis=1).reshape(N_S, n_b, P_bs)
        fp_z = jnp.sum(gdz3 * r22, axis=1).reshape(N_S, n_b, P_bs)
        fl_x = jnp.sum(glx3 * r00 + gly3 * r10, axis=1).reshape(N_S, n_b, P_bs)
        fl_y = jnp.sum(glx3 * r01 + gly3 * r11, axis=1).reshape(N_S, n_b, P_bs)
        fl_z = jnp.sum(glz3 * r22, axis=1).reshape(N_S, n_b, P_bs)
        fp_2d = jnp.stack([fp_x, fp_y, fp_z], axis=2).reshape(N_S * n_b * 3, P_bs)
        fl_2d = jnp.stack([fl_x, fl_y, fl_z], axis=2).reshape(N_S * n_b * 3, P_bs)
        J_cm = (fp_2d @ B_bs_T + fl_2d @ dB_bs_dt_T).reshape(N_S, n_b, 3, 15) * mask_c[None, :, None, None].astype(jnp.float32)
        J_ci = jnp.sum((gB_c * r3_inv).reshape(N_S, s_b, n_b, P_bs) * (s_sign[None, :, None, None] * valid_sc[None, :, :, :]), axis=(1, 3)) * 1e5
        J_fe_w = jnp.concatenate([J_cm.reshape(N_S, n_b * 45), J_ci], axis=1)

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8; spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
        curv = cr_norm / (spd * spd2)
        w_cv_s = w[3] * cv_norm
        r_cv = w_cv_s * jax.nn.relu((curv - req_cv * 0.88) / req_cv)
        w_cv_act = jnp.where(curv > req_cv * 0.88, w_cv_s / req_cv, 0.0)
        inv_s3 = w_cv_act / (cr_norm * spd * spd2)
        vx_c, vy_c, vz_c = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
        gd2x, gd2y, gd2z = vy_c * dcz - vz_c * dcy, vz_c * dcx - vx_c * dcz, vx_c * dcy - vy_c * dcx
        coef_cv = 3.0 * w_cv_act * curv / spd2
        gdx_cv, gdy_cv, gdz_cv = (d2cy * vz_c - d2cz * vy_c) - coef_cv * dcx, (d2cz * vx_c - d2cx * vz_c) - coef_cv * dcy, (d2cx * vy_c - d2cy * vx_c) - coef_cv * dcz
        J_cv_n = jnp.stack([gdx_cv[:, :, None] * dB_cv_T[None] + gd2x[:, :, None] * d2B_cv_T[None], gdy_cv[:, :, None] * dB_cv_T[None] + gd2y[:, :, None] * d2B_cv_T[None], gdz_cv[:, :, None] * dB_cv_T[None] + gd2z[:, :, None] * d2B_cv_T[None]], axis=2).reshape(n_b, P_cv, 45)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        arc_w = jnp.float32(0.3) * cv_norm
        r_arc = arc_w * (spd - mean_spd) / mean_spd
        arc_c = arc_w / (mean_spd * spd)
        J_arc_n = jnp.stack([(arc_c * dcx)[:, :, None] * dB_cv_T[None], (arc_c * dcy)[:, :, None] * dB_cv_T[None], (arc_c * dcz)[:, :, None] * dB_cv_T[None]], axis=2).reshape(n_b, P_cv, 45)
        JTJ_cv_blocks = (jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)) * mask_c[:, None, None].astype(jnp.float32)
        g_cv_cm = ((jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None]))[:, :, 0] * mask_c[:, None].astype(jnp.float32)).reshape(n_b * 45)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(n_b)])

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1 = closest_cp_cc_top2(
            cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, s_b, n_b, P_cc, c_i_idx, sc_ids, row_sc_off
        )
        cp_k = idx_cp // N_C0; cp_j = (idx_cp // P_cc) % n_b; cp_q = idx_cp % P_cc
        cpx_n, cpy_n, cpz_n = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx, spy, spz = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_n, cpy_n, cpz_n
        )
        dpx, dpy, dpz = spx - cpx_n, spy - cpy_n, spz - cpz_n
        d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
        r_cp = w[2] * jax.nn.relu((req_cp * 1.12 - d_cp) / req_cp)
        gcp_s = jnp.where(d_cp < req_cp * 1.12, w[2] / req_cp / d_cp, 0.0)
        gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
        Rk = R_sym[cp_k]
        g_cp_prim = jnp.stack([Rk[:, 0, 0] * gcpx + Rk[:, 1, 0] * gcpy, Rk[:, 0, 1] * gcpx + Rk[:, 1, 1] * gcpy, Rk[:, 2, 2] * gcpz], axis=-1)
        J_cp_45 = (g_cp_prim[:, :, None] * B_cc_T[cp_q][:, None, :]).reshape(N_S, 45)
        m_cp = eye_n[cp_j].T[:, :, None]
        J_cp_blk = m_cp * J_cp_45[None, :, :]
        JTJ_cp = jax.scipy.linalg.block_diag(*[J_cp_blk[i].T @ J_cp_blk[i] for i in range(n_b)])
        g_cp_cm = jnp.matmul(J_cp_blk.transpose(0, 2, 1), (m_cp[:, :, 0] * r_cp[None, :])[:, :, None]).reshape(n_b * 45)

        v_i_flat = jnp.repeat(mask_c, P_cc)
        m_ci = eye_n[c_i_idx][:, :, None]

        def _cc_term(sc_j, p_j, ok_j, wt_scale):
            s_j = sc_j // n_b; c_j = sc_j % n_b
            dx_cc, dy_cc, dz_cc, t_seg, p_o = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc_j * P_cc, p_j, P_cc)
            d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
            act_cc = v_i_flat & ok_j & (d_cc < req_cc * 1.13)
            sc_cc = (w[1] * jnp.float32(wt_scale)) / req_cc
            r_cc_v = jnp.where(act_cc, sc_cc * (req_cc * 1.13 - d_cc), 0.0)
            inv_dcc = -sc_cc / d_cc
            g_ccx = jnp.where(act_cc, dx_cc * inv_dcc, 0.0)
            g_ccy = jnp.where(act_cc, dy_cc * inv_dcc, 0.0)
            g_ccz = jnp.where(act_cc, dz_cc * inv_dcc, 0.0)
            Rj = R_sym[s_j]
            g_loc_j = jnp.stack([-(Rj[:, 0, 0] * g_ccx + Rj[:, 1, 0] * g_ccy), -(Rj[:, 0, 1] * g_ccx + Rj[:, 1, 1] * g_ccy), -(Rj[:, 2, 2] * g_ccz)], axis=-1)
            row_i = (jnp.stack([g_ccx, g_ccy, g_ccz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(N_C0, 45)
            B_q_seg = (1.0 - t_seg)[:, None] * B_cc_T[p_j] + t_seg[:, None] * B_cc_T[p_o]
            row_j = (g_loc_j[:, :, None] * B_q_seg[:, None, :]).reshape(N_C0, 45)
            J_cc_cm = (m_ci * row_i[:, None, :] + eye_n[c_j][:, :, None] * row_j[:, None, :]).reshape(N_C0, n_b * 45)
            return J_cc_cm.T @ J_cc_cm, J_cc_cm.T @ r_cc_v

        A_cc1, g_cc1 = _cc_term(sc1, p1, ok1, 1.0)
        A_cc2, g_cc2 = _cc_term(sc2, p2, ok2, 0.5)

        spec_v = jnp.broadcast_to(spec_r[None, None, :], (n_b, 3, 15)).reshape(n_b * 45) * jnp.repeat(mask_c, 45).astype(jnp.float32)
        A_cm = JTJ_cv + JTJ_cp + A_cc1 + A_cc2 + jnp.diag(spec_v**2)
        g_cm = g_cv_cm + g_cp_cm + g_cc1 + g_cc2 + (spec_v**2) * x[:n_b * 45]
        A_full_cm = jnp.zeros((N_V, N_V), jnp.float32).at[:n_b * 45, :n_b * 45].set(A_cm)
        g_full_cm = jnp.concatenate([g_cm, jnp.zeros(n_b, jnp.float32)])

        A = J_fe_w.T @ J_fe_w + A_full_cm
        g = J_fe_w.T @ r_fe + g_full_cm
        var_mask = jnp.concatenate([jnp.repeat(mask_c, 45), mask_c]).astype(jnp.float32)
        diag_A = jnp.maximum(jnp.diag(A), 1.0) * lam
        ci_reg = jnp.concatenate([jnp.zeros(n_b * 45, jnp.float32), jnp.where(mask_c, jnp.float32(0.04), jnp.float32(0.0))])
        A_reg = A + jnp.diag(jnp.where(var_mask > 0.5, diag_A + ci_reg + 1e-4, 1.0))
        if use_pcg:
            def pcg_var(A_m, b_v):
                d_inv = 1.0 / (jnp.diag(A_m) + 1e-6)
                xv = jnp.zeros_like(b_v); rv = b_v; zv = d_inv * rv; pv = zv; rz = jnp.dot(rv, zv)
                for _ in range(28):
                    Ap = A_m @ pv; alpha = rz / (jnp.dot(pv, Ap) + 1e-12)
                    xv = xv + alpha * pv; rv = rv - alpha * Ap; zv = d_inv * rv
                    rz_n = jnp.dot(rv, zv); pv = zv + (rz_n / (rz + 1e-12)) * pv; rz = rz_n
                return xv
            dx = pcg_var(A_reg, -g) * var_mask
        else:
            dx = chol_solve(A_reg, -g) * var_mask
        dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        return x + dx, w, jnp.maximum(lam * 0.7, jnp.float32(1e-3))
    return step_fn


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
wt = jnp.array([16., 24., 26., 16.], jnp.float32)


def make_bucket_solver(s_b, n_b):
    s16 = make_stage_v2(s_b, n_b, 16, 16, 20, 64, 96, use_pcg=True)
    s24 = make_stage_v2(s_b, n_b, 24, 24, 28, 80, 120, use_pcg=True)
    s30 = make_stage_v2(s_b, n_b, 30, 30, 40, 112, 320)
    v4_16 = make_viol4_b(s_b, n_b, 16, 16, 20, 64, 96)
    v4_30 = make_viol4_b(s_b, n_b, 30, 30, 48, 112, 320)

    def run_bucket(x0_full, b_rcos, b_zsin, req, mr_u, nfp, ncoils, surf16, surf24, surf30):
        mask_c = jnp.arange(n_b, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats_b(nfp, s_b)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
        sym_ctx = (R_sym, s_sign, mask_s, mask_c, valid_sc)

        cm0 = x0_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b]
        cu0 = x0_full[N_MAX * 45:][:n_b]
        x0 = jnp.concatenate([cm0.reshape(n_b * 45), cu0]).astype(jnp.float32)
        v4_0 = v4_30(x0, req, mr_u, surf30, sym_ctx).astype(jnp.float32)

        def run_lm(x_init, v4_init):
            bv0 = jnp.max(v4_init).astype(jnp.float32)
            def cond(c): return (c[3] < 44) & (c[5] > 0.0)
            def body(c):
                x, w, l, k, bx, bv, v4 = c
                l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
                xt, _, lt = jax.lax.cond(
                    k < 8,
                    lambda z: s16(z[0], z[1], z[2], req, mr_u, surf16, sym_ctx),
                    lambda z: jax.lax.cond(
                        k < 16,
                        lambda zz: s24(zz[0], zz[1], zz[2], req, mr_u, surf24, sym_ctx),
                        lambda zz: s30(zz[0], zz[1], zz[2], req, mr_u, surf30, sym_ctx),
                        z,
                    ),
                    (x, w, l_in),
                )
                def do_chk(z):
                    xt_, lt_ = z
                    v4_t = v4_30(xt_, req, mr_u, surf30, sym_ctx).astype(jnp.float32)
                    vt = jnp.max(v4_t); better = vt < bv; ok_step = vt < bv + 0.05
                    nbx = jnp.where(better, xt_, bx); nbv = jnp.where(better, vt, bv)
                    nx = jnp.where(ok_step, xt_, bx); nl = jnp.where(ok_step, lt_, jnp.minimum(l_in * 4.0, 20.0))
                    nv4 = jnp.where(ok_step, v4_t, v4); nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
                    fixed_pt = (
                        (k >= 16)
                        & (vt >= bv + 0.05)
                        & (l_in >= jnp.float32(19.99))
                        & (jnp.max(jnp.abs(nw - w)) <= jnp.float32(0.0))
                        & (jnp.max(jnp.abs(nx - x)) <= jnp.float32(0.0))
                    )
                    nk = jnp.where(fixed_pt, jnp.int32(44), k + jnp.int32(1))
                    return nx, nw, nl, nk, nbx, nbv, nv4
                need_chk = jax.lax.cond(
                    k < 8,
                    lambda _: (k == 7) | (jnp.max(v4_16(xt, req, mr_u, surf16, sym_ctx)) <= 0.0),
                    lambda _: jnp.bool_(True),
                    None,
                )
                return jax.lax.cond(
                    need_chk,
                    do_chk,
                    lambda z: (z[0], w, z[1], k + jnp.int32(1), bx, bv, v4),
                    (xt, lt),
                )
            out = jax.lax.while_loop(cond, body, (x_init, wt, jnp.float32(0.05), jnp.int32(0), x_init, bv0, v4_init))
            return out[4], out[5]

        def fb(_):
            def get_seed(att):
                def mk_so(dm):
                    xs_full = smooth_circ_init_var(b_rcos, b_zsin, req, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b].reshape(n_b * 45), xs_full[N_MAX * 45:][:n_b]]).astype(jnp.float32)
                def mk_sh(dm):
                    xs_full = smooth_offset_init_var(b_rcos, b_zsin, req, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b].reshape(n_b * 45), xs_full[N_MAX * 45:][:n_b]]).astype(jnp.float32)
                return jax.lax.cond(att == 0, lambda __: x0, lambda __: jax.lax.cond(att == 1, lambda ___: mk_so(1.25), lambda ___: mk_sh(1.25), None), None)
            def att_cond(c): return (c[2] < 3) & ((c[2] == 0) | (c[1] > 0.015))
            def att_body(c):
                xb, bvb, att = c
                xs = get_seed(att)
                v4_s = jax.lax.cond(att == 0, lambda __: v4_0, lambda __: v4_30(xs, req, mr_u, surf30, sym_ctx).astype(jnp.float32), None)
                xt, bvt = run_lm(xs, v4_s)
                better = bvt < bvb
                return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)
            return jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))[0]

        xf = jax.lax.cond(jnp.max(v4_0) <= 0.0, lambda _: x0, fb, None)
        cm_pad = jnp.pad(xf[:n_b * 45].reshape(n_b, 3, 15), ((0, N_MAX - n_b), (0, 0), (0, 0))) if n_b < N_MAX else xf[:n_b * 45].reshape(n_b, 3, 15)
        cu_pad = jnp.pad(xf[n_b * 45:], ((0, N_MAX - n_b),)) if n_b < N_MAX else xf[n_b * 45:]
        return cm_pad, cu_pad
    return run_bucket


eval_surf_16 = make_surf_geom(16, 16)
eval_surf_24 = make_surf_geom(24, 24)
eval_surf_30 = make_surf_geom(30, 30)

solve_c4 = make_bucket_solver(10, 4)
solve_c5 = make_bucket_solver(8, 5)
solve_large = make_bucket_solver(10, 8)


def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur, _, mr_u, _ = forward_var(v8_p, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    x0_full = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
    surf16 = eval_surf_16(rc_n, zs_n, nfp)
    surf24 = eval_surf_24(rc_n, zs_n, nfp)
    surf30 = eval_surf_30(rc_n, zs_n, nfp)
    cm_f, cu_f = jax.lax.cond(
        ncoils <= 4,
        lambda _: solve_c4(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, surf16, surf24, surf30),
        lambda _: jax.lax.cond(
            (nfp <= 4) & (ncoils <= 5),
            lambda __: solve_c5(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, surf16, surf24, surf30),
            lambda __: solve_large(x0_full, b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, surf16, surf24, surf30),
            None,
        ),
        None,
    )
    cm_f = cm_f * R0; cu_f = cu_f * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cu_f


if __name__ == "__main__":
    print("Tracing fresh_lm_var_v13...", flush=True)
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
    fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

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
    print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
