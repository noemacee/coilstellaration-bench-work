import argparse
import os
import pickle
import time
from pathlib import Path

import numpy as np

import paths

paths.ensure_lib_on_path()

N_MAX = 8


def make_stage_gpu(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv):
    """Exact export_fresh_lm_var_v19 physics with equilibrated dense solve for fast GPU vmap."""
    import jax
    import jax.numpy as jnp
    from test_fresh_lm_var import coil_basis
    from export_fresh_lm_var_v19 import _seg_proj_bidir_1d, _surf_cell_proj, closest_cp_cc_top2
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
    m_wt = jnp.array(
        [0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4],
        jnp.float32,
    )
    spec_r = 0.005 * m_wt
    cv_norm = jnp.float32(np.sqrt(160.0 / P_cv)) if P_cv > 160 else jnp.float32(1.0)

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

        cm = x[:n_b * 45].reshape(n_b, 3, 15)
        ci = x[n_b * 45:] * 1e5
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (
            (cm[:, 0, :] @ dB_bs) * dt_bs,
            (cm[:, 1, :] @ dB_bs) * dt_bs,
            (cm[:, 2, :] @ dB_bs) * dt_bs,
        )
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

        B2 = Bx * Bx + By * By + Bz * Bz + 1e-12
        sB = jax.lax.rsqrt(B2)
        Bn = Bx * nx + By * ny + Bz * nz
        fe = Bn * sB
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
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
        curv = cr_norm / (spd * spd2)
        w_cv_s = w[3] * cv_norm
        r_cv = w_cv_s * jax.nn.relu((curv - req_cv * 0.87) / req_cv)
        w_cv_act = jnp.where(curv > req_cv * 0.87, w_cv_s / req_cv, 0.0)
        inv_s3 = w_cv_act / (cr_norm * spd * spd2)
        vx_c, vy_c, vz_c = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
        gd2x, gd2y, gd2z = vy_c * dcz - vz_c * dcy, vz_c * dcx - vx_c * dcz, vx_c * dcy - vy_c * dcx
        coef_cv = 3.0 * w_cv_act * curv / spd2
        gdx_cv = (d2cy * vz_c - d2cz * vy_c) - coef_cv * dcx
        gdy_cv = (d2cz * vx_c - d2cx * vz_c) - coef_cv * dcy
        gdz_cv = (d2cx * vy_c - d2cy * vx_c) - coef_cv * dcz
        J_cv_n = jnp.stack([
            gdx_cv[:, :, None] * dB_cv_T[None] + gd2x[:, :, None] * d2B_cv_T[None],
            gdy_cv[:, :, None] * dB_cv_T[None] + gd2y[:, :, None] * d2B_cv_T[None],
            gdz_cv[:, :, None] * dB_cv_T[None] + gd2z[:, :, None] * d2B_cv_T[None],
        ], axis=2).reshape(n_b, P_cv, 45)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        arc_w = jnp.float32(0.3) * cv_norm
        r_arc = arc_w * (spd - mean_spd) / mean_spd
        arc_c = arc_w / (mean_spd * spd)
        J_arc_n = jnp.stack([
            (arc_c * dcx)[:, :, None] * dB_cv_T[None],
            (arc_c * dcy)[:, :, None] * dB_cv_T[None],
            (arc_c * dcz)[:, :, None] * dB_cv_T[None],
        ], axis=2).reshape(n_b, P_cv, 45)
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
        r_cp = w[2] * jax.nn.relu((req_cp * 1.13 - d_cp) / req_cp)
        gcp_s = jnp.where(d_cp < req_cp * 1.13, w[2] / req_cp / d_cp, 0.0)
        gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
        Rk = R_sym[cp_k]
        g_cp_prim = jnp.stack([
            Rk[:, 0, 0] * gcpx + Rk[:, 1, 0] * gcpy,
            Rk[:, 0, 1] * gcpx + Rk[:, 1, 1] * gcpy,
            Rk[:, 2, 2] * gcpz,
        ], axis=-1)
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
            act_cc = v_i_flat & ok_j & (d_cc < req_cc * 1.14)
            sc_cc = (w[1] * jnp.float32(wt_scale)) / req_cc
            r_cc_v = jnp.where(act_cc, sc_cc * (req_cc * 1.14 - d_cc), 0.0)
            inv_dcc = -sc_cc / d_cc
            g_ccx = jnp.where(act_cc, dx_cc * inv_dcc, 0.0)
            g_ccy = jnp.where(act_cc, dy_cc * inv_dcc, 0.0)
            g_ccz = jnp.where(act_cc, dz_cc * inv_dcc, 0.0)
            Rj = R_sym[s_j]
            g_loc_j = jnp.stack([
                -(Rj[:, 0, 0] * g_ccx + Rj[:, 1, 0] * g_ccy),
                -(Rj[:, 0, 1] * g_ccx + Rj[:, 1, 1] * g_ccy),
                -(Rj[:, 2, 2] * g_ccz),
            ], axis=-1)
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

        # Jacobi equilibration for FP32 stability at large penalty weights
        s_eq = jax.lax.rsqrt(jnp.maximum(jnp.diag(A_reg), jnp.float32(1e-8)))
        A_eq = (s_eq[:, None] * A_reg) * s_eq[None, :]
        dx = (s_eq * jnp.linalg.solve(A_eq, -(s_eq * g))) * var_mask
        dx = jnp.where(jnp.isfinite(dx), dx, 0.0)
        dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        return x + dx, w, jnp.maximum(lam * 0.7, jnp.float32(1e-3))

    return step_fn


def make_teacher_solver_gpu(s_b, n_b, nn_params):
    import jax
    import jax.numpy as jnp
    from train_coil_equiv_var import forward_var
    from test_fresh_lm_var import smooth_offset_init_var
    from export_fresh_lm_var_v19 import (
        eval_surf_16, eval_surf_24, eval_surf_30, make_viol4_b, smooth_circ_init_var, sym_mats_b,
    )
    s16 = make_stage_gpu(s_b, n_b, 16, 16, 20, 64, 96)
    s24 = make_stage_gpu(s_b, n_b, 24, 24, 28, 80, 120)
    s30 = make_stage_gpu(s_b, n_b, 30, 30, 40, 112, 320)
    v4_16 = make_viol4_b(s_b, n_b, 16, 16, 20, 64, 96)
    v4_30 = make_viol4_b(s_b, n_b, 30, 30, 48, 112, 320)
    wt = jnp.array([16.0, 28.0, 26.0, 16.0], jnp.float32)

    def solve_one(b_rcos, b_zsin, reqs, nfp, ncoils):
        R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
        rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
        cx, cy, cz, cur, _, mr_u, _ = forward_var(nn_params, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
        x0_full = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])

        surf16 = eval_surf_16(rc_n, zs_n, nfp)
        surf24 = eval_surf_24(rc_n, zs_n, nfp)
        surf30 = eval_surf_30(rc_n, zs_n, nfp)
        mask_c = jnp.arange(n_b, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats_b(nfp, s_b)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
        sym_ctx = (R_sym, s_sign, mask_s, mask_c, valid_sc)

        def trunc(xf):
            return jnp.concatenate([
                xf[:N_MAX * 45].reshape(N_MAX, 3, 15)[:n_b].reshape(n_b * 45),
                xf[N_MAX * 45:][:n_b],
            ]).astype(jnp.float32)

        x0 = trunc(x0_full)
        v4_0 = v4_30(x0, reqs[:4], mr_u, surf30, sym_ctx).astype(jnp.float32)

        def run_lm(x_init, v4_init):
            bv0 = jnp.max(v4_init).astype(jnp.float32)

            def cond(c):
                return (c[3] < 48) & (c[5] > 0.0)

            def body(c):
                x, w, l, k, bx, bv, v4 = c
                l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
                xt, _, lt = jax.lax.cond(
                    k < 8,
                    lambda z: s16(z[0], z[1], z[2], reqs[:4], mr_u, surf16, sym_ctx),
                    lambda z: jax.lax.cond(
                        k < 16,
                        lambda zz: s24(zz[0], zz[1], zz[2], reqs[:4], mr_u, surf24, sym_ctx),
                        lambda zz: s30(zz[0], zz[1], zz[2], reqs[:4], mr_u, surf30, sym_ctx),
                        z,
                    ),
                    (x, w, l_in),
                )

                def do_chk(z):
                    xt_, lt_ = z
                    v4_t = v4_30(xt_, reqs[:4], mr_u, surf30, sym_ctx).astype(jnp.float32)
                    vt = jnp.max(v4_t)
                    better = vt < bv
                    ok_step = vt < bv + 0.05
                    nbx = jnp.where(better, xt_, bx)
                    nbv = jnp.where(better, vt, bv)
                    nx = jnp.where(ok_step, xt_, bx)
                    nl = jnp.where(ok_step, lt_, jnp.minimum(l_in * 4.0, 20.0))
                    nv4 = jnp.where(ok_step, v4_t, v4)
                    nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
                    fixed_pt = (
                        (k >= 16)
                        & (vt >= bv + 0.05)
                        & (l_in >= jnp.float32(19.99))
                        & (jnp.max(jnp.abs(nw - w)) <= jnp.float32(0.0))
                        & (jnp.max(jnp.abs(nx - x)) <= jnp.float32(0.0))
                    )
                    nk = jnp.where(fixed_pt, jnp.int32(48), k + jnp.int32(1))
                    return nx, nw, nl, nk, nbx, nbv, nv4

                need_chk = jax.lax.cond(
                    k < 8,
                    lambda _: (k == 7) | (jnp.max(v4_16(xt, reqs[:4], mr_u, surf16, sym_ctx)) <= 0.0),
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
                return jax.lax.cond(
                    att == 0,
                    lambda __: x0,
                    lambda __: jax.lax.cond(
                        att == 1,
                        lambda ___: trunc(smooth_circ_init_var(b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, 1.25)),
                        lambda ___: trunc(smooth_offset_init_var(b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, 1.25)),
                        None,
                    ),
                    None,
                )

            def att_cond(c):
                return (c[2] < 3) & ((c[2] == 0) | (c[1] > 0.0))

            def att_body(c):
                xb, bvb, att = c
                xs = get_seed(att)
                v4_s = jax.lax.cond(
                    att == 0,
                    lambda __: v4_0,
                    lambda __: v4_30(xs, reqs[:4], mr_u, surf30, sym_ctx).astype(jnp.float32),
                    None,
                )
                xt, bvt = run_lm(xs, v4_s)
                better = bvt < bvb
                return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)

            out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
            return out[0], out[1]

        xf, bvf = jax.lax.cond(jnp.max(v4_0) <= 0.0, lambda _: (x0, jnp.max(v4_0)), fb, None)
        cm_pad = jnp.pad(xf[:n_b * 45].reshape(n_b, 3, 15), ((0, N_MAX - n_b), (0, 0), (0, 0))) if n_b < N_MAX else xf[:n_b * 45].reshape(n_b, 3, 15)
        cu_pad = jnp.pad(xf[n_b * 45:], ((0, N_MAX - n_b),)) if n_b < N_MAX else xf[n_b * 45:]
        cm_pad = cm_pad * R0
        cu_pad = cu_pad * 1e5 * R0
        return cm_pad[:, 0, :], cm_pad[:, 1, :], cm_pad[:, 2, :], cu_pad, bvf

    return jax.jit(jax.vmap(solve_one))


def build_pair_sampler(nfp_arr, nc_arr):
    """Balanced (nfp, nc) sampler emphasizing hard nfp=5/nc=4 and under-represented high-nc pairs."""
    weight_map = {
        (5, 4): 4.0,
        (4, 4): 1.6,
        (4, 5): 1.8,
        (3, 5): 1.8,
        (3, 6): 1.5,
        (4, 6): 1.4,
        (4, 7): 1.3,
        (4, 8): 1.3,
        (3, 4): 0.8,
        (5, 5): 0.8,
        (5, 6): 0.7,
        (5, 7): 0.6,
    }
    groups_c4, weights_c4 = [], []
    groups_c8, weights_c8 = [], []
    pairs = sorted(set(zip(nfp_arr.tolist(), nc_arr.tolist())))
    for nf, nc in pairs:
        idxs = np.where((nfp_arr == nf) & (nc_arr == nc))[0]
        if len(idxs) == 0:
            continue
        w = weight_map.get((int(nf), int(nc)), 0.45)
        if nc <= 4:
            groups_c4.append(idxs)
            weights_c4.append(w)
        else:
            groups_c8.append(idxs)
            weights_c8.append(w)
    p_c4 = np.array(weights_c4, dtype=np.float64); p_c4 /= p_c4.sum()
    p_c8 = np.array(weights_c8, dtype=np.float64); p_c8 /= p_c8.sum()
    return groups_c4, p_c4, groups_c8, p_c8


# Coarse 8x8 surface basis for fast safe fatness augmentation check
_u8 = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False, dtype=np.float32)
_v8 = np.linspace(0.0, np.pi, 8, endpoint=True, dtype=np.float32)
_U8, _V8 = np.meshgrid(_u8, _v8, indexing="ij")
_M8 = np.arange(5, dtype=np.float32)[:, None]
_N8 = np.arange(-4, 5, dtype=np.float32)[None, :]
_COS8 = np.cos(_M8[None, None] * _U8[:, :, None, None] - _N8[None, None] * _V8[:, :, None, None]).reshape(64, 45)


def augment_fatness(brc, bzs, rng, prob=0.25):
    """Randomly scale m>=1 poloidal harmonics to cover low-aspect-ratio (fat) plasmas safely."""
    brc = brc.copy()
    bzs = bzs.copy()
    bs = len(brc)
    do_aug = rng.random(bs) < prob
    if not do_aug.any():
        return brc, bzs
    idx_aug = np.where(do_aug)[0]
    fats = np.exp(rng.uniform(np.log(0.75), np.log(2.25), size=len(idx_aug))).astype(np.float32)
    for ii, f in zip(idx_aug, fats):
        r0 = max(abs(float(brc[ii, 0, 4])), 0.1)
        cand = brc[ii].copy()
        cand[1:, :] *= f
        r_min = float(np.min(_COS8 @ cand.reshape(45)))
        if r_min < 0.25 * r0:
            # Shrink factor safely toward 1.0
            base_min = float(np.min(_COS8 @ brc[ii].reshape(45)))
            if base_min > 0.25 * r0 and base_min > r_min:
                alpha = 0.85 * (base_min - 0.25 * r0) / (base_min - r_min + 1e-8)
                f = 1.0 + alpha * (f - 1.0)
            else:
                f = 1.0
        brc[ii, 1:, :] *= f
        bzs[ii, 1:, :] *= f
    return brc, bzs


def sample_reqs_stratified(rng, bs, nfp_b, nc_b):
    """Sample broad loose/medium/tight/ultra-tight requirements covering the full benchmark."""
    bq = np.zeros((bs, 4), dtype=np.float32)
    for i in range(bs):
        mod = i % 10
        if mod < 3:
            # Loose (incl. low req_cp down to 0.30 and high req_fe up to 0.36)
            bq[i] = [
                rng.uniform(0.24, 0.98),
                rng.uniform(0.32, 0.88),
                rng.uniform(1.50, 5.60),
                np.exp(rng.uniform(np.log(0.08), np.log(0.36))),
            ]
        elif mod < 6:
            # Medium
            bq[i] = [
                rng.uniform(0.25, 0.90),
                rng.uniform(0.45, 1.15),
                rng.uniform(1.50, 5.50),
                np.exp(rng.uniform(np.log(0.020), np.log(0.11))),
            ]
        else:
            # Tight & ultra-tight (incl. fe down to 0.0045 and cp up to 1.45)
            fe_lo = 0.0045 if (nfp_b[i] == 5 and nc_b[i] == 4) else 0.0075
            bq[i] = [
                rng.uniform(0.32, 0.72),
                rng.uniform(0.68, 1.45),
                rng.uniform(1.55, 6.40),
                np.exp(rng.uniform(np.log(fe_lo), np.log(0.032))),
            ]
    return bq


_WORKER_SESS = None


def _ort_worker_init(onnx_path):
    global _WORKER_SESS
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    _WORKER_SESS = ort.InferenceSession(onnx_path, sess_options=so, providers=["CPUExecutionProvider"])


def _ort_worker_chunk(task):
    """Run 1-core CPU ORT inference on a small chunk of strictly ~is_holdout train samples."""
    idx_c, brc_c, bzs_c, req_c, nfp_c, nc_c = task
    sess = _WORKER_SESS
    n = len(req_c)
    cx_out = np.zeros((n, N_MAX, 15), dtype=np.float32)
    cy_out = np.zeros((n, N_MAX, 15), dtype=np.float32)
    cz_out = np.zeros((n, N_MAX, 15), dtype=np.float32)
    cu_out = np.zeros((n, N_MAX), dtype=np.float32)
    ok_out = np.zeros((n,), dtype=bool)
    for i in range(n):
        nc_i = int(nc_c[i])
        try:
            cx, cy, cz, cu = sess.run(None, {
                "boundary_r_cos": brc_c[i],
                "boundary_z_sin": bzs_c[i],
                "requirement_metrics": req_c[i],
                "n_field_periods": np.array(int(nfp_c[i]), dtype=np.int64),
                "n_coils_per_half_period": np.array(nc_i, dtype=np.int64),
            })
            if np.all(np.isfinite(cx)) and np.all(np.isfinite(cy)) and np.all(np.isfinite(cz)) and np.all(np.isfinite(cu)):
                cx_out[i, :nc_i] = cx
                cy_out[i, :nc_i] = cy
                cz_out[i, :nc_i] = cz
                cu_out[i, :nc_i] = cu
                ok_out[i] = True
        except Exception:
            pass
    return idx_c, cx_out, cy_out, cz_out, cu_out, ok_out


def generate_via_onnx_parallel(args, dv, tr, t0):
    """Fast multi-core CPU ORT teacher generation using H3v3+ ONNX + DESC-aligned (40x21+40x20, P_bs=72) GPU filter."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor

    brc_all = dv["boundary_r_cos"][tr].astype(np.float32)
    bzs_all = dv["boundary_z_sin"][tr].astype(np.float32)
    req_all = dv["reqs"][tr].astype(np.float32)
    nfp_all = dv["n_field_periods"][tr].astype(np.int32)
    nc_all = dv["n_coils_per_half_period"][tr].astype(np.int32)

    groups_c4, p_c4, groups_c8, p_c8 = build_pair_sampler(nfp_all, nc_all)
    rng = np.random.default_rng(args.seed)
    n_cand = int(args.max_tried)

    # Balanced 30% relaxed-real Loose + 35% real Medium (fe>=0.025) + 35% real Tight (0.004<=fe<0.025)
    # strictly from ~is_holdout train pairs (~95%+ physically feasible -> ~60 shapes/s across 32 workers!).
    weight_map = {
        (5, 4): 3.0, (4, 4): 1.5, (4, 5): 1.6, (3, 5): 1.8, (3, 6): 1.4,
        (4, 6): 1.5, (4, 7): 1.5, (4, 8): 1.5, (5, 5): 1.2, (5, 6): 1.0,
    }
    pair_w = np.array([weight_map.get((int(a), int(b)), 0.7) for a, b in zip(nfp_all, nc_all)], dtype=np.float64)
    fe_tr = req_all[:, 3]
    idx_all = np.arange(len(fe_tr))
    idx_m = np.where(fe_tr >= 0.025)[0]
    idx_t = np.where((fe_tr >= 0.004) & (fe_tr < 0.025))[0]

    def _sample_stratum(idxs, k):
        p = pair_w[idxs]
        p = p / p.sum()
        return rng.choice(idxs, size=k, replace=True, p=p)

    n_l = int(n_cand * 0.30)
    n_m = int(n_cand * 0.35)
    n_t = n_cand - n_l - n_m

    i_l = _sample_stratum(idx_all, n_l)
    i_m = _sample_stratum(idx_m, n_m)
    i_t = _sample_stratum(idx_t, n_t)

    # Loose: relax real train reqs into full loose support (incl. req_cp down to 0.05 & req_fe up to 0.55)
    rq_l = req_all[i_l].copy()
    rq_l[:, 0] = np.minimum(rq_l[:, 0], rng.uniform(0.10, 0.72, size=n_l).astype(np.float32))
    rq_l[:, 1] = np.minimum(rq_l[:, 1], rng.uniform(0.05, 0.85, size=n_l).astype(np.float32))
    rq_l[:, 2] = np.maximum(rq_l[:, 2], np.exp(rng.uniform(np.log(2.0), np.log(12.0), size=n_l)).astype(np.float32))
    rq_l[:, 3] = np.exp(rng.uniform(np.log(0.10), np.log(0.55), size=n_l)).astype(np.float32)

    # Medium: real train fe in [0.025, 0.10] with gentle +-12% jitter + cp occasionally up to 1.20
    rq_m = req_all[i_m].copy() * np.exp(rng.uniform(-0.12, 0.12, size=(n_m, 4))).astype(np.float32)
    cp_hi_m = rng.random(n_m) < 0.25
    rq_m[cp_hi_m, 1] *= rng.uniform(1.0, 1.22, size=int(cp_hi_m.sum())).astype(np.float32)

    # Tight: real train fe in [0.004, 0.025) with gentle +-10% jitter + cp occasionally up to 1.20
    rq_t = req_all[i_t].copy() * np.exp(rng.uniform(-0.10, 0.10, size=(n_t, 4))).astype(np.float32)
    cp_hi_t = rng.random(n_t) < 0.25
    rq_t[cp_hi_t, 1] *= rng.uniform(1.0, 1.18, size=int(cp_hi_t.sum())).astype(np.float32)

    all_idx = np.concatenate([i_l, i_m, i_t])
    br = brc_all[all_idx].copy()
    bz = bzs_all[all_idx].copy()
    rq = np.concatenate([rq_l, rq_m, rq_t], axis=0)
    nf = nfp_all[all_idx].copy()
    nc = nc_all[all_idx].copy()

    # Mild fatness augmentation on 20% of loose/medium samples
    lm_mask = rq[:, 3] >= 0.03
    if lm_mask.any():
        br[lm_mask], bz[lm_mask] = augment_fatness(br[lm_mask], bz[lm_mask], rng, prob=0.20)
    perm = rng.permutation(n_cand)
    br, bz, rq, nf, nc = br[perm], bz[perm], rq[perm], nf[perm], nc[perm]

    n_workers = max(1, int(args.workers))
    chunk_sz = 100
    tasks = [
        (np.arange(st, min(st + chunk_sz, n_cand)), br[st:st + chunk_sz], bz[st:st + chunk_sz],
         rq[st:st + chunk_sz], nf[st:st + chunk_sz], nc[st:st + chunk_sz])
        for st in range(0, n_cand, chunk_sz)
    ]
    cx = np.zeros((n_cand, N_MAX, 15), dtype=np.float32)
    cy = np.zeros((n_cand, N_MAX, 15), dtype=np.float32)
    cz = np.zeros((n_cand, N_MAX, 15), dtype=np.float32)
    cu = np.zeros((n_cand, N_MAX), dtype=np.float32)
    ok_ort = np.zeros((n_cand,), dtype=bool)
    done_cnt = 0
    print(f"Running {args.onnx} on {n_cand} ~is_holdout train samples across {n_workers} CPU workers ({len(tasks)} chunks)...", flush=True)
    from concurrent.futures import as_completed
    with ProcessPoolExecutor(
        max_workers=n_workers, mp_context=mp.get_context("spawn"),
        initializer=_ort_worker_init, initargs=(args.onnx,),
    ) as ex:
        futs = [ex.submit(_ort_worker_chunk, t) for t in tasks]
        for fut in as_completed(futs):
            idx_c, cx_c, cy_c, cz_c, cu_c, ok_c = fut.result()
            cx[idx_c] = cx_c
            cy[idx_c] = cy_c
            cz[idx_c] = cz_c
            cu[idx_c] = cu_c
            ok_ort[idx_c] = ok_c
            done_cnt += len(idx_c)
            if done_cnt <= chunk_sz or done_cnt % 1000 < chunk_sz or done_cnt == n_cand:
                rate = done_cnt / max(time.time() - t0, 1e-3)
                print(f"  ORT progress: {done_cnt:5d}/{n_cand} ({rate:.1f} shapes/s, {time.time()-t0:.1f}s)", flush=True)
    print(f"ORT solve complete: {int(ok_ort.sum())}/{n_cand} finite in {time.time()-t0:.1f}s; certifying on GPU with DESC-aligned (40x21+40x20, P_bs=72)...", flush=True)

    # Now import CUDA JAX strictly AFTER the CPU ORT worker pool has exited (zero fork/CUDA conflict!)
    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    from train_coil_equiv_var import make_var_tokens
    from export_fresh_lm_var_v19 import (
        esc_margin, make_metrics_checker_b, make_surf_geom, metrics_to_viol4_var, sym_mats_b,
    )
    Path("/tmp/hq-jax-cache").mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", "/tmp/hq-jax-cache")
    print("GPU certification devices:", jax.devices(), flush=True)

    # Strict GPU certification on DESC-aligned (40x21+40x20, P_bs=72, P_cc=224 midpoint, P_cv=336, 0.18 cusp)
    eval_40p = make_surf_geom(40, 21, stagger=False)
    eval_40d = make_surf_geom(40, 20, stagger=True)
    ev_m40, _ = make_metrics_checker_b(10, N_MAX, 40, 21, 72, 224, 336, c2f_stride=4)

    @jax.jit
    def check_batch(brc_b, bzs_b, req_b, nfp_b, nc_b, cx_b, cy_b, cz_b, cu_b):
        def one(r, z, q, nf_, nc_, x_, y_, zz_, u_):
            R0 = jnp.maximum(jnp.abs(r[0, 4]), 0.1)
            rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
            _, _, _, _, mr_u, _ = make_var_tokens(r, z, q, nf_, nc_)
            x0 = jnp.concatenate([(jnp.stack([x_, y_, zz_], axis=1) / R0).reshape(N_MAX * 45), u_ / (1e5 * R0)])
            sp = eval_40p(rc_n, zs_n, nf_)
            sd = eval_40d(rc_n, zs_n, nf_)
            mask_c = jnp.arange(N_MAX, dtype=jnp.int32) < nc_
            R_sym, s_sign, mask_s = sym_mats_b(nf_, 10)
            sym_ctx = (R_sym, s_sign, mask_s, mask_c, (mask_s[:, None] & mask_c[None, :])[:, :, None])
            mc, mp, mv, mf, msr = ev_m40(x0, mr_u, sp, sym_ctx, surf_dual=sd)
            v4 = metrics_to_viol4_var(mc, mp, mv, mf, msr, q[:4])
            # Strictly feasible with >= 1.5% DESC safety cushion on all 4 metrics (vr <= 0.0)
            return jnp.max(v4 - esc_margin)
        return jax.vmap(one)(brc_b, bzs_b, req_b, nfp_b, nc_b, cx_b, cy_b, cz_b, cu_b)

    vr_all = np.full(n_cand, 1e9, dtype=np.float32)
    chunk_g = 256
    for st in range(0, n_cand, chunk_g):
        en = min(st + chunk_g, n_cand)
        vr_all[st:en] = np.asarray(check_batch(
            jnp.asarray(br[st:en]), jnp.asarray(bz[st:en]), jnp.asarray(rq[st:en]),
            jnp.asarray(nf[st:en]), jnp.asarray(nc[st:en]),
            jnp.asarray(cx[st:en]), jnp.asarray(cy[st:en]), jnp.asarray(cz[st:en]), jnp.asarray(cu[st:en]),
        ))
    keep = ok_ort & np.isfinite(vr_all) & (vr_all <= 0.0)
    print(f"GPU DESC-aligned certification: {int(keep.sum())}/{n_cand} ({keep.mean():.4f}) passed in {time.time()-t0:.1f}s", flush=True)
    out_path = Path(args.out) if args.out else (paths.DATA_CACHE_DIR / "var_lm_teacher_h4.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        boundary_r_cos=br[keep].astype(np.float32),
        boundary_z_sin=bz[keep].astype(np.float32),
        reqs=rq[keep].astype(np.float32),
        n_field_periods=nf[keep].astype(np.int32),
        n_coils_per_half_period=nc[keep].astype(np.int32),
        coil_x_n=cx[keep].astype(np.float32),
        coil_y_n=cy[keep].astype(np.float32),
        coil_z_n=cz[keep].astype(np.float32),
        currents=cu[keep].astype(np.float32),
    )
    print(f"Saved {out_path}: {int(keep.sum())} certified H4 teachers in {time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-target", type=int, default=8192)
    ap.add_argument("--max-tried", type=int, default=20000)
    ap.add_argument("--bs-c4", type=int, default=128)
    ap.add_argument("--bs-c8", type=int, default=96)
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--onnx", type=str, default="", help="Fast parallel CPU ORT teacher generation using exported ONNX")
    ap.add_argument("--workers", type=int, default=64, help="Parallel 1-core CPU ORT workers for --onnx mode")
    ap.add_argument("--append", action="store_true", help="Append to existing output npz if present")
    args = ap.parse_args()

    t0 = time.time()
    dv = np.load(paths.data_cache("variable_shape_train.npz"))
    tr = ~dv["is_holdout"]
    if args.onnx:
        generate_via_onnx_parallel(args, dv, tr, t0)
        return

    os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    import jax
    import jax.numpy as jnp
    Path("/tmp/hq-jax-cache").mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", "/tmp/hq-jax-cache")
    print("Devices:", jax.devices(), flush=True)
    brc_all = dv["boundary_r_cos"][tr]
    bzs_all = dv["boundary_z_sin"][tr]
    nfp_all = dv["n_field_periods"][tr].astype(np.int32)
    nc_all = dv["n_coils_per_half_period"][tr].astype(np.int32)

    groups_c4, p_c4, groups_c8, p_c8 = build_pair_sampler(nfp_all, nc_all)

    v9_ckpt = paths.checkpoint("coil_equiv_var_v9_distill_best.pkl")
    nn_params = jax.tree_util.tree_map(
        lambda x: jnp.asarray(x, jnp.float32),
        pickle.load(open(v9_ckpt, "rb"))["params"],
    )
    solve_c4 = make_teacher_solver_gpu(10, 4, nn_params)
    solve_c8 = make_teacher_solver_gpu(10, 8, nn_params)

    rng = np.random.default_rng(args.seed)
    out_r, out_z, out_q, out_nf, out_nc = [], [], [], [], []
    out_cx, out_cy, out_cz, out_cu = [], [], [], []
    tot_tried = 0
    tot_ok = 0
    step_i = 0

    while tot_ok < args.n_target and tot_tried < args.max_tried:
        use_c4 = (step_i % 2 == 0)
        step_i += 1
        if use_c4:
            bs = args.bs_c4
            g_choices = rng.choice(len(groups_c4), size=bs, p=p_c4)
            idx = np.array([groups_c4[g][rng.integers(0, len(groups_c4[g]))] for g in g_choices])
            solver = solve_c4
        else:
            bs = args.bs_c8
            g_choices = rng.choice(len(groups_c8), size=bs, p=p_c8)
            idx = np.array([groups_c8[g][rng.integers(0, len(groups_c8[g]))] for g in g_choices])
            solver = solve_c8

        br = brc_all[idx].copy()
        bz = bzs_all[idx].copy()
        bnf = nfp_all[idx]
        bnc = nc_all[idx]
        bq = sample_reqs_stratified(rng, bs, bnf, bnc)
        is_lm = bq[:, 3] >= 0.03
        if is_lm.any():
            br[is_lm], bz[is_lm] = augment_fatness(br[is_lm], bz[is_lm], rng, prob=0.40)
        if (~is_lm).any():
            br[~is_lm], bz[~is_lm] = augment_fatness(br[~is_lm], bz[~is_lm], rng, prob=0.10)

        cx, cy, cz, cu, bv = solver(
            jnp.asarray(br, jnp.float32),
            jnp.asarray(bz, jnp.float32),
            jnp.asarray(bq, jnp.float32),
            jnp.asarray(bnf, jnp.int32),
            jnp.asarray(bnc, jnp.int32),
        )
        bv_np = np.asarray(bv)
        ok = np.isfinite(bv_np) & (bv_np <= 0.0)
        tot_tried += bs
        tot_ok += int(ok.sum())
        if ok.sum() > 0:
            out_r.append(br[ok].astype(np.float32))
            out_z.append(bz[ok].astype(np.float32))
            out_q.append(bq[ok].astype(np.float32))
            out_nf.append(bnf[ok].astype(np.int32))
            out_nc.append(bnc[ok].astype(np.int32))
            out_cx.append(np.asarray(cx)[ok].astype(np.float32))
            out_cy.append(np.asarray(cy)[ok].astype(np.float32))
            out_cz.append(np.asarray(cz)[ok].astype(np.float32))
            out_cu.append(np.asarray(cu)[ok].astype(np.float32))
        if step_i <= 2 or step_i % 4 == 0 or tot_ok >= args.n_target:
            tag = "c4" if use_c4 else "c8"
            print(
                f"batch {step_i:3d} ({tag}) | tried={tot_tried:5d} feasible={tot_ok:5d} ({tot_ok/max(tot_tried,1):.3f}) | {time.time()-t0:.1f}s",
                flush=True,
            )

    out_path = Path(args.out) if args.out else (paths.DATA_CACHE_DIR / "var_lm_teacher_r04.npz")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.append and out_path.exists():
        prev = np.load(out_path)
        out_r.insert(0, prev["boundary_r_cos"].astype(np.float32))
        out_z.insert(0, prev["boundary_z_sin"].astype(np.float32))
        out_q.insert(0, prev["reqs"].astype(np.float32))
        out_nf.insert(0, prev["n_field_periods"].astype(np.int32))
        out_nc.insert(0, prev["n_coils_per_half_period"].astype(np.int32))
        out_cx.insert(0, prev["coil_x_n"].astype(np.float32))
        out_cy.insert(0, prev["coil_y_n"].astype(np.float32))
        out_cz.insert(0, prev["coil_z_n"].astype(np.float32))
        out_cu.insert(0, prev["currents"].astype(np.float32))
    tot_saved = sum(len(a) for a in out_q)
    np.savez_compressed(
        out_path,
        boundary_r_cos=np.concatenate(out_r, 0),
        boundary_z_sin=np.concatenate(out_z, 0),
        reqs=np.concatenate(out_q, 0),
        n_field_periods=np.concatenate(out_nf, 0),
        n_coils_per_half_period=np.concatenate(out_nc, 0),
        coil_x_n=np.concatenate(out_cx, 0),
        coil_y_n=np.concatenate(out_cy, 0),
        coil_z_n=np.concatenate(out_cz, 0),
        currents=np.concatenate(out_cu, 0),
    )
    print(f"Saved {out_path}: {tot_saved} v4_30-certified feasible samples ({tot_ok} new) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
