import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx

from train_coil_equiv_var import N_MAX, forward_var
from test_fresh_lm_var import coil_basis, surf_basis, smooth_offset_init_var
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

def make_viol4_b(s_b, n_b, n_th, n_ze, P_bs, P_cc, P_cv):
    cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f = surf_basis(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)

    def viol4(x, rc_n, zs_n, reqs, mr_unit, nfp, ncoils):
        cm = x[:n_b*45].reshape(n_b, 3, 15)
        ci = x[n_b*45:]
        nfp_f = jnp.asarray(nfp, jnp.float32)
        mask_c = jnp.arange(n_b, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats_b(nfp, s_b)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]

        ze_s = nze_f / nfp_f
        R_s, Z_s = cos_s @ rc_n, sin_s @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, (dcos_dnze @ rc_n) * nfp_f
        dZ_th, dZ_ze = dsin_dth @ zs_n, (dsin_dnze @ zs_n) * nfp_f
        cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
        sx, sy, sz = (R_s * cze)[:, None], (R_s * sze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
        ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
        nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs) * dt_bs, (cm[:, 1, :] @ dB_bs) * dt_bs, (cm[:, 2, :] @ dB_bs) * dt_bs
        px = R_sym[:, 0, 0, None, None]*c0x + R_sym[:, 0, 1, None, None]*c0y + R_sym[:, 0, 2, None, None]*c0z
        py = R_sym[:, 1, 0, None, None]*c0x + R_sym[:, 1, 1, None, None]*c0y + R_sym[:, 1, 2, None, None]*c0z
        pz = R_sym[:, 2, 0, None, None]*c0x + R_sym[:, 2, 1, None, None]*c0y + R_sym[:, 2, 2, None, None]*c0z
        dlx = R_sym[:, 0, 0, None, None]*dc0x + R_sym[:, 0, 1, None, None]*dc0y + R_sym[:, 0, 2, None, None]*dc0z
        dly = R_sym[:, 1, 0, None, None]*dc0x + R_sym[:, 1, 1, None, None]*dc0y + R_sym[:, 1, 2, None, None]*dc0z
        dlz = R_sym[:, 2, 0, None, None]*dc0x + R_sym[:, 2, 1, None, None]*dc0y + R_sym[:, 2, 2, None, None]*dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)
        M_tot = s_b * n_b * P_bs
        rx, ry, rz = sx - px.reshape(1, M_tot), sy - py.reshape(1, M_tot), sz - pz.reshape(1, M_tot)
        r2 = rx*rx + ry*ry + rz*rz + 1e-12
        wI = jnp.broadcast_to(I_sc, (s_b, n_b, P_bs)).reshape(1, M_tot) * (jax.lax.rsqrt(r2) / r2)
        Bx = jnp.sum((dly.reshape(1, M_tot) * rz - dlz.reshape(1, M_tot) * ry) * wI, axis=1)
        By = jnp.sum((dlz.reshape(1, M_tot) * rx - dlx.reshape(1, M_tot) * rz) * wI, axis=1)
        Bz = jnp.sum((dlx.reshape(1, M_tot) * ry - dly.reshape(1, M_tot) * rx) * wI, axis=1)
        max_fe = jnp.max(jnp.abs(Bx * nx[:, 0] + By * ny[:, 0] + Bz * nz[:, 0]) / jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12))

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
        apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
        apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
        M_cc = s_b * n_b * P_cc
        apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
        v_cc_flat = jnp.broadcast_to(valid_sc, (s_b, n_b, P_cc)).reshape(1, M_cc)
        min_cp = jnp.sqrt(jnp.min(jnp.where(v_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)) + 1e-8) / mr_unit

        c0xf, c0yf, c0zf = cc0x.reshape(n_b * P_cc, 1), cc0y.reshape(n_b * P_cc, 1), cc0z.reshape(n_b * P_cc, 1)
        c_id = jnp.repeat(jnp.arange(n_b), P_cc)[:, None]
        sc_s = jnp.repeat(jnp.arange(s_b), n_b * P_cc)[None, :]
        sc_c = jnp.tile(jnp.repeat(jnp.arange(n_b), P_cc), s_b)[None, :]
        v_pair = jnp.repeat(mask_c, P_cc)[:, None] & v_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
        d2_cc_v = jnp.where(v_pair, (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
        idx_j = jnp.argmin(d2_cc_v, axis=1)
        s_j = idx_j // (n_b * P_cc); rem_j = idx_j % (n_b * P_cc); c_j = rem_j // P_cc; p_j = rem_j % P_cc
        p_j1 = (p_j + 1) % P_cc
        ax, ay, az = apx[s_j, c_j, p_j], apy[s_j, c_j, p_j], apz[s_j, c_j, p_j]
        abx, aby, abz = apx[s_j, c_j, p_j1] - ax, apy[s_j, c_j, p_j1] - ay, apz[s_j, c_j, p_j1] - az
        t_seg = jnp.clip(((c0xf[:, 0] - ax) * abx + (c0yf[:, 0] - ay) * aby + (c0zf[:, 0] - az) * abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0)
        dx_cc, dy_cc, dz_cc = c0xf[:, 0] - (ax + t_seg * abx), c0yf[:, 0] - (ay + t_seg * aby), c0zf[:, 0] - (az + t_seg * abz)
        min_cc = jnp.sqrt(jnp.min(jnp.where(jnp.repeat(mask_c, P_cc), dx_cc*dx_cc + dy_cc*dy_cc + dz_cc*dz_cc, 1e6)) + 1e-8) / mr_unit

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        ddcx, ddcy, ddcz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cx_n, cy_n, cz_n = dcy * ddcz - dcz * ddcy, dcz * ddcx - dcx * ddcz, dcx * ddcy - dcy * ddcx
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-12
        curv = jnp.where(mask_c[:, None], jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd2 * jnp.sqrt(spd2)), 0.0) * mr_unit
        max_cv = jnp.max(curv)

        return jnp.array([
            jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3],
            jnp.maximum(0.0, reqs[0] * 1.07 - min_cc) / reqs[0],
            jnp.maximum(0.0, reqs[1] * 1.11 - min_cp) / reqs[1],
            jnp.maximum(0.0, max_cv - reqs[2] * 0.90) / reqs[2],
        ])
    return viol4



def smooth_circ_init_var(b_rcos, b_zsin, reqs, mr_unit, nfp, ncoils, d_mult=1.25):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    nfp_f = jnp.asarray(nfp, jnp.float32); nc_f = jnp.asarray(ncoils, jnp.float32)
    th = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False, dtype=jnp.float32)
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
    cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f = surf_basis(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    N_S = n_th * n_ze
    N_V = n_b * 46
    eye_n = jnp.eye(n_b, dtype=jnp.float32)
    m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)
    spec_r = 0.005 * m_wt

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

    def step_fn(x, w, lam, rc_n, zs_n, reqs, mr_unit, nfp, ncoils):
        nfp_f = jnp.asarray(nfp, jnp.float32)
        mask_c = jnp.arange(n_b, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats_b(nfp, s_b)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        ze_s = nze_f / nfp_f
        R_s, Z_s = cos_s @ rc_n, sin_s @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, (dcos_dnze @ rc_n) * nfp_f
        dZ_th, dZ_ze = dsin_dth @ zs_n, (dsin_dnze @ zs_n) * nfp_f
        cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
        sx, sy, sz = (R_s * cze)[:, None], (R_s * sze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
        ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
        nx, ny, nz = nvx * inv_nv, nvy * inv_nv, nvz * inv_nv

        cm = x[:n_b*45].reshape(n_b, 3, 15); ci = x[n_b*45:] * 1e5
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs) * dt_bs, (cm[:, 1, :] @ dB_bs) * dt_bs, (cm[:, 2, :] @ dB_bs) * dt_bs
        px = R_sym[:, 0, 0, None, None]*c0x + R_sym[:, 0, 1, None, None]*c0y + R_sym[:, 0, 2, None, None]*c0z
        py = R_sym[:, 1, 0, None, None]*c0x + R_sym[:, 1, 1, None, None]*c0y + R_sym[:, 1, 2, None, None]*c0z
        pz = R_sym[:, 2, 0, None, None]*c0x + R_sym[:, 2, 1, None, None]*c0y + R_sym[:, 2, 2, None, None]*c0z
        dlx = R_sym[:, 0, 0, None, None]*dc0x + R_sym[:, 0, 1, None, None]*dc0y + R_sym[:, 0, 2, None, None]*dc0z
        dly = R_sym[:, 1, 0, None, None]*dc0x + R_sym[:, 1, 1, None, None]*dc0y + R_sym[:, 1, 2, None, None]*dc0z
        dlz = R_sym[:, 2, 0, None, None]*dc0x + R_sym[:, 2, 1, None, None]*dc0y + R_sym[:, 2, 2, None, None]*dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

        M_tot = s_b * n_b * P_bs
        pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
        dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
        If = jnp.broadcast_to(I_sc, (s_b, n_b, P_bs)).reshape(1, M_tot)
        rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
        r2 = rx*rx + ry*ry + rz*rz + 1e-12
        r3_inv = jax.lax.rsqrt(r2) / r2; wI = If * r3_inv
        cx_v, cy_v, cz_v = dlyf * rz - dlzf * ry, dlzf * rx - dlxf * rz, dlxf * ry - dlyf * rx
        Bx, By, Bz = jnp.sum(cx_v * wI, axis=1), jnp.sum(cy_v * wI, axis=1), jnp.sum(cz_v * wI, axis=1)
        B2 = Bx*Bx + By*By + Bz*Bz + 1e-12; Bmag = jnp.sqrt(B2); Bn = Bx * nx + By * ny + Bz * nz; fe = Bn / Bmag
        sB = 1.0 / Bmag; gBx, gBy, gBz = (nx - Bn * Bx / B2) * sB, (ny - Bn * By / B2) * sB, (nz - Bn * Bz / B2) * sB
        gB_c = (gBx[:, None] * cx_v + gBy[:, None] * cy_v + gBz[:, None] * cz_v)
        rxgx, rxgy, rxgz = ry * gBz[:, None] - rz * gBy[:, None], rz * gBx[:, None] - rx * gBz[:, None], rx * gBy[:, None] - ry * gBx[:, None]
        g3 = 3.0 * gB_c * wI / r2
        gd_x = (dlyf * gBz[:, None] - dlzf * gBy[:, None]) * wI + g3 * rx
        gd_y = (dlzf * gBx[:, None] - dlxf * gBz[:, None]) * wI + g3 * ry
        gd_z = (dlxf * gBy[:, None] - dlyf * gBx[:, None]) * wI + g3 * rz
        gl_x, gl_y, gl_z = rxgx * wI, rxgy * wI, rxgz * wI
        fp_loc = jnp.sum(jnp.stack([gd_x, gd_y, gd_z], axis=-1).reshape(N_S, s_b, n_b * P_bs, 3) @ R_sym[None, :, :, :], axis=1).reshape(N_S, n_b, P_bs, 3)
        fl_loc = jnp.sum(jnp.stack([gl_x, gl_y, gl_z], axis=-1).reshape(N_S, s_b, n_b * P_bs, 3) @ R_sym[None, :, :, :], axis=1).reshape(N_S, n_b, P_bs, 3)
        J_cm = (fp_loc.transpose(0, 1, 3, 2) @ B_bs.T + fl_loc.transpose(0, 1, 3, 2) @ (dB_bs * dt_bs).T) * mask_c[None, :, None, None].astype(jnp.float32)
        J_ci = jnp.sum((gB_c * r3_inv).reshape(N_S, s_b, n_b, P_bs) * (s_sign[None, :, None, None] * valid_sc[None, :, :, :]), axis=(1, 3)) * 1e5
        J_fe = jnp.concatenate([J_cm.reshape(N_S, n_b * 45), J_ci], axis=1)

        r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.45) / req_fe)
        fe_wt = (0.02 + jnp.where(jnp.abs(fe) > req_fe * 0.45, w[0], 0.0)) / req_fe
        J_fe_w = fe_wt[:, None] * J_fe

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8; spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        cr_norm = jnp.sqrt(crx_cv*crx_cv + cry_cv*cry_cv + crz_cv*crz_cv + 1e-10)
        curv = cr_norm / (spd * spd2)
        r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.88) / req_cv)
        w_cv_act = jnp.where(curv > req_cv * 0.88, w[3] / req_cv, 0.0)
        inv_s3 = w_cv_act / (cr_norm * spd * spd2)
        vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
        gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
        coef_cv = 3.0 * w_cv_act * curv / spd2
        gdx_cv, gdy_cv, gdz_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx, (d2cz * vx - d2cx * vz) - coef_cv * dcy, (d2cx * vy - d2cy * vx) - coef_cv * dcz
        J_cv_n = jnp.stack([gdx_cv[:,:,None]*dB_cv.T[None]+gd2x[:,:,None]*d2B_cv.T[None], gdy_cv[:,:,None]*dB_cv.T[None]+gd2y[:,:,None]*d2B_cv.T[None], gdz_cv[:,:,None]*dB_cv.T[None]+gd2z[:,:,None]*d2B_cv.T[None]], axis=2).reshape(n_b, P_cv, 45)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        r_arc = 0.3 * (spd - mean_spd) / mean_spd
        arc_c = 0.3 / (mean_spd * spd)
        J_arc_n = jnp.stack([(arc_c*dcx)[:,:,None]*dB_cv.T[None], (arc_c*dcy)[:,:,None]*dB_cv.T[None], (arc_c*dcz)[:,:,None]*dB_cv.T[None]], axis=2).reshape(n_b, P_cv, 45)
        JTJ_cv_blocks = (jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)) * mask_c[:, None, None].astype(jnp.float32)
        g_cv_cm = ((jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None]))[:, :, 0] * mask_c[:, None].astype(jnp.float32)).reshape(n_b * 45)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(n_b)])

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
        apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
        apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
        M_cc = s_b * n_b * P_cc
        apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
        v_cc_flat = jnp.broadcast_to(valid_sc, (s_b, n_b, P_cc)).reshape(1, M_cc)
        d2_cp = jnp.where(v_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)
        idx_cp = jnp.argmin(d2_cp, axis=1)
        cp_k = idx_cp // (n_b * P_cc); cp_j = (idx_cp // P_cc) % n_b; cp_q = idx_cp % P_cc
        dpx, dpy, dpz = sx[:, 0] - apxf[0, idx_cp], sy[:, 0] - apyf[0, idx_cp], sz[:, 0] - apzf[0, idx_cp]
        d_cp = jnp.sqrt(dpx*dpx + dpy*dpy + dpz*dpz + 1e-8)
        r_cp = w[2] * jax.nn.relu((req_cp * 1.13 - d_cp) / req_cp)
        gcp_s = jnp.where(d_cp < req_cp * 1.13, w[2] / req_cp / d_cp, 0.0)
        gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
        Rk = R_sym[cp_k]
        g_cp_prim = jnp.stack([Rk[:,0,0]*gcpx+Rk[:,1,0]*gcpy+Rk[:,2,0]*gcpz, Rk[:,0,1]*gcpx+Rk[:,1,1]*gcpy+Rk[:,2,1]*gcpz, Rk[:,0,2]*gcpx+Rk[:,1,2]*gcpy+Rk[:,2,2]*gcpz], axis=-1)
        J_cp_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(N_S, 45)
        m_cp = eye_n[cp_j].T[:, :, None]
        J_cp_blk = m_cp * J_cp_45[None, :, :]
        JTJ_cp = jax.scipy.linalg.block_diag(*[J_cp_blk[i].T @ J_cp_blk[i] for i in range(n_b)])
        g_cp_cm = jnp.matmul(J_cp_blk.transpose(0, 2, 1), (m_cp[:, :, 0] * r_cp[None, :])[:, :, None]).reshape(n_b * 45)

        c0xf, c0yf, c0zf = cc0x.reshape(1, n_b * P_cc), cc0y.reshape(1, n_b * P_cc), cc0z.reshape(1, n_b * P_cc)
        v_i_flat = jnp.repeat(mask_c, P_cc)
        c_id = jnp.repeat(jnp.arange(n_b), P_cc)[:, None]
        sc_s = jnp.repeat(jnp.arange(s_b), n_b * P_cc)[None, :]
        sc_c = jnp.tile(jnp.repeat(jnp.arange(n_b), P_cc), s_b)[None, :]
        v_pair = v_i_flat[:, None] & v_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
        d2_cc = jnp.where(v_pair, (c0xf.T - apxf)**2 + (c0yf.T - apyf)**2 + (c0zf.T - apzf)**2, 1e6)
        idx_j = jnp.argmin(d2_cc, axis=1)
        B_cc_T = B_cc.T
        s_j = idx_j // (n_b * P_cc); rem_j = idx_j % (n_b * P_cc); c_j = rem_j // P_cc; p_j = rem_j % P_cc
        p_j1 = (p_j + 1) % P_cc
        ax, ay, az = apx[s_j, c_j, p_j], apy[s_j, c_j, p_j], apz[s_j, c_j, p_j]
        abx, aby, abz = apx[s_j, c_j, p_j1] - ax, apy[s_j, c_j, p_j1] - ay, apz[s_j, c_j, p_j1] - az
        t_seg = jnp.clip(((c0xf[0] - ax) * abx + (c0yf[0] - ay) * aby + (c0zf[0] - az) * abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0)
        dx_cc, dy_cc, dz_cc = c0xf[0] - (ax + t_seg * abx), c0yf[0] - (ay + t_seg * aby), c0zf[0] - (az + t_seg * abz)
        d_cc = jnp.sqrt(dx_cc*dx_cc + dy_cc*dy_cc + dz_cc*dz_cc + 1e-10)
        act_cc = v_i_flat & (d_cc < req_cc * 1.14)
        sc_cc = w[1] / req_cc
        r_cc_v = jnp.where(act_cc, sc_cc * (req_cc * 1.14 - d_cc), 0.0)
        inv_dcc = -sc_cc / d_cc
        g_ccx = jnp.where(act_cc, dx_cc * inv_dcc, 0.0)
        g_ccy = jnp.where(act_cc, dy_cc * inv_dcc, 0.0)
        g_ccz = jnp.where(act_cc, dz_cc * inv_dcc, 0.0)
        g_loc_j = jnp.matmul(R_sym[s_j].transpose(0, 2, 1), jnp.stack([-g_ccx, -g_ccy, -g_ccz], axis=-1)[:, :, None])[:, :, 0]
        c_i_idx = jnp.repeat(jnp.arange(n_b), P_cc); p_i_idx = jnp.tile(jnp.arange(P_cc), n_b)
        row_i = (jnp.stack([g_ccx, g_ccy, g_ccz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(n_b * P_cc, 45)
        B_q_seg = (1.0 - t_seg)[:, None] * B_cc_T[p_j] + t_seg[:, None] * B_cc_T[p_j1]
        row_j = (g_loc_j[:, :, None] * B_q_seg[:, None, :]).reshape(n_b * P_cc, 45)
        J_cc_full = jnp.zeros((n_b * P_cc, n_b, 45), jnp.float32).at[jnp.arange(n_b * P_cc), c_i_idx].add(row_i).at[jnp.arange(n_b * P_cc), c_j].add(row_j)
        J_cc_mat = jnp.concatenate([J_cc_full.reshape(n_b * P_cc, n_b * 45), jnp.zeros((n_b * P_cc, n_b), jnp.float32)], axis=1)

        spec_v = jnp.broadcast_to(spec_r[None, None, :], (n_b, 3, 15)).reshape(n_b * 45) * jnp.repeat(mask_c, 45).astype(jnp.float32)
        A_cm = JTJ_cv + JTJ_cp + jnp.diag(spec_v**2)
        g_cm = g_cv_cm + g_cp_cm + (spec_v**2) * x[:n_b*45]
        A_full_cm = jnp.zeros((N_V, N_V), jnp.float32).at[:n_b*45, :n_b*45].set(A_cm)
        g_full_cm = jnp.concatenate([g_cm, jnp.zeros(n_b, jnp.float32)])

        A = J_fe_w.T @ J_fe_w + J_cc_mat.T @ J_cc_mat + A_full_cm
        g = J_fe_w.T @ r_fe + J_cc_mat.T @ r_cc_v + g_full_cm
        var_mask = jnp.concatenate([jnp.repeat(mask_c, 45), mask_c]).astype(jnp.float32)
        diag_A = jnp.maximum(jnp.diag(A), 1.0) * lam
        A_reg = A + jnp.diag(jnp.where(var_mask > 0.5, diag_A + 1e-4, 1.0))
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
        return x + dx, w, lam * 0.7
    return step_fn

v8_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v9_distill_best.pkl", "rb"))["params"])
wt = jnp.array([16., 28., 28., 16.], jnp.float32)

def make_bucket_solver(s_b, n_b):
    s16 = make_stage_v2(s_b, n_b, 16, 16, 20, 64, 96, use_pcg=True)
    s24 = make_stage_v2(s_b, n_b, 24, 24, 28, 80, 120, use_pcg=True)
    s30 = make_stage_v2(s_b, n_b, 30, 30, 40, 112, 160)
    v4_16 = make_viol4_b(s_b, n_b, 16, 16, 20, 64, 96)
    v4_30 = make_viol4_b(s_b, n_b, 30, 30, 40, 112, 160)

    def run_bucket(x0_full, b_rcos, b_zsin, rc_n, zs_n, req, mr_u, nfp, ncoils):
        cm0 = x0_full[:N_MAX*45].reshape(N_MAX, 3, 15)[:n_b]
        cu0 = x0_full[N_MAX*45:][:n_b]
        x0 = jnp.concatenate([cm0.reshape(n_b*45), cu0]).astype(jnp.float32)
        v4_0 = v4_30(x0, rc_n, zs_n, req, mr_u, nfp, ncoils).astype(jnp.float32)
        def run_lm(x_init):
            bv0 = jnp.max(v4_30(x_init, rc_n, zs_n, req, mr_u, nfp, ncoils)).astype(jnp.float32)
            def cond(c): return (c[3] < 44) & (c[5] > 0.0)
            def body(c):
                x, w, l, k, bx, bv, v4 = c
                l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
                xt, _, lt = jax.lax.cond(k < 8, lambda z: s16(z[0], z[1], z[2], rc_n, zs_n, req, mr_u, nfp, ncoils),
                                         lambda z: jax.lax.cond(k < 16, lambda zz: s24(zz[0], zz[1], zz[2], rc_n, zs_n, req, mr_u, nfp, ncoils),
                                                                         lambda zz: s30(zz[0], zz[1], zz[2], rc_n, zs_n, req, mr_u, nfp, ncoils), z), (x, w, l_in))
                def do_chk(z):
                    xt_, lt_ = z
                    v4_t = v4_30(xt_, rc_n, zs_n, req, mr_u, nfp, ncoils).astype(jnp.float32)
                    vt = jnp.max(v4_t); better = vt < bv; ok_step = vt < bv + 0.05
                    nbx = jnp.where(better, xt_, bx); nbv = jnp.where(better, vt, bv)
                    nx = jnp.where(ok_step, xt_, bx); nl = jnp.where(ok_step, lt_, jnp.minimum(l_in*4.0, 20.0))
                    nv4 = jnp.where(ok_step, v4_t, v4); nw = jnp.where(nv4 > 0.0, jnp.minimum(w*1.4, 800.0), w)
                    return nx, nw, nl, nbx, nbv, nv4
                need_chk = jax.lax.cond(k < 8, lambda _: (k == 7) | (jnp.max(v4_16(xt, rc_n, zs_n, req, mr_u, nfp, ncoils)) <= 0.0), lambda _: jnp.bool_(True), None)
                nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond(need_chk, do_chk, lambda z: (z[0], w, z[1], bx, bv, v4), (xt, lt))
                return (nx, nw, nl, k + 1, nbx, nbv, nv4)
            out = jax.lax.while_loop(cond, body, (x_init, wt, jnp.float32(0.05), jnp.int32(0), x_init, bv0, v4_0))
            return out[4], out[5]

        def fb(_):
            def get_seed(att):
                def mk_so(dm):
                    xs_full = smooth_circ_init_var(b_rcos, b_zsin, req, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX*45].reshape(N_MAX,3,15)[:n_b].reshape(n_b*45), xs_full[N_MAX*45:][:n_b]]).astype(jnp.float32)
                def mk_sh(dm):
                    xs_full = smooth_offset_init_var(b_rcos, b_zsin, req, mr_u, nfp, ncoils, dm)
                    return jnp.concatenate([xs_full[:N_MAX*45].reshape(N_MAX,3,15)[:n_b].reshape(n_b*45), xs_full[N_MAX*45:][:n_b]]).astype(jnp.float32)
                return jax.lax.cond(att == 0, lambda __: x0, lambda __: jax.lax.cond(att == 1, lambda ___: mk_so(1.25), lambda ___: mk_sh(1.25), None), None)
            def att_cond(c): return (c[2] < 3) & ((c[2] == 0) | (c[1] > 0.015))
            def att_body(c):
                xb, bvb, att = c
                xs = get_seed(att)
                xt, bvt = run_lm(xs)
                better = bvt < bvb
                return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)
            return jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))[0]

        xf = jax.lax.cond(jnp.max(v4_0) <= 0.0, lambda _: x0, fb, None)
        cm_pad = jnp.pad(xf[:n_b*45].reshape(n_b, 3, 15), ((0, N_MAX - n_b), (0, 0), (0, 0))) if n_b < N_MAX else xf[:n_b*45].reshape(n_b, 3, 15)
        cu_pad = jnp.pad(xf[n_b*45:], ((0, N_MAX - n_b),)) if n_b < N_MAX else xf[n_b*45:]
        return cm_pad, cu_pad
    return run_bucket

solve_small = make_bucket_solver(8, 5)
solve_large = make_bucket_solver(10, 8)

def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur, _, mr_u, _ = forward_var(v8_p, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    x0_full = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
    cm_f, cu_f = jax.lax.cond(
        (nfp <= 4) & (ncoils <= 5),
        lambda _: solve_small(x0_full, b_rcos, b_zsin, rc_n, zs_n, reqs[:4], mr_u, nfp, ncoils),
        lambda _: solve_large(x0_full, b_rcos, b_zsin, rc_n, zs_n, reqs[:4], mr_u, nfp, ncoils),
        None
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
