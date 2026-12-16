import os, time, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from train_coil_equiv_var import N_MAX, S_MAX, forward_var

def coil_basis(P):
    t = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False, dtype=np.float32)
    ks = np.arange(-7, 8, dtype=np.float32)[:, None]
    B = np.where(ks < 0, np.sin((-ks) * t[None, :]), np.cos(ks * t[None, :]))
    dB = np.where(ks < 0, (-ks) * np.cos((-ks) * t[None, :]), -ks * np.sin(ks * t[None, :]))
    d2B = -(ks**2) * B
    return jnp.asarray(B, jnp.float32), jnp.asarray(dB, jnp.float32), jnp.asarray(d2B, jnp.float32), jnp.float32(2.0 * np.pi / P)

def surf_basis(n_th, n_ze):
    u_s = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False, dtype=np.float32)
    v_s = np.linspace(0.0, 2.0 * np.pi, n_ze, endpoint=False, dtype=np.float32)
    US, VS = np.meshgrid(u_s, v_s, indexing="ij")
    ms_s = np.arange(5, dtype=np.float32)[:, None]
    ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
    ang = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
    cos_s = jnp.asarray(np.cos(ang).reshape(n_th * n_ze, 45), jnp.float32)
    sin_s = jnp.asarray(np.sin(ang).reshape(n_th * n_ze, 45), jnp.float32)
    dcos_dth = jnp.asarray((-ms_s[None, None, :, :] * np.sin(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dcos_dnze = jnp.asarray((ns_s[None, None, :, :] * np.sin(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dsin_dth = jnp.asarray((ms_s[None, None, :, :] * np.cos(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dsin_dnze = jnp.asarray((-ns_s[None, None, :, :] * np.cos(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    return cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, jnp.asarray(VS.reshape(n_th * n_ze), jnp.float32)

def sym_mats(nfp):
    nfp_f = jnp.asarray(nfp, jnp.float32)
    s_idx = jnp.arange(S_MAX, dtype=jnp.int32)
    mask_s = s_idx < (2 * nfp)
    ang = jnp.where(s_idx % 2 == 0, s_idx // 2, (s_idx + 1) // 2) * (2.0 * jnp.pi / nfp_f)
    ca, sa = jnp.cos(ang), jnp.sin(ang)
    is_refl = (s_idx % 2 == 1)
    R = jnp.zeros((S_MAX, 3, 3), jnp.float32)
    R = R.at[:, 0, 0].set(ca)
    R = R.at[:, 0, 1].set(jnp.where(is_refl, sa, -sa))
    R = R.at[:, 1, 0].set(sa)
    R = R.at[:, 1, 1].set(jnp.where(is_refl, -ca, ca))
    R = R.at[:, 2, 2].set(jnp.where(is_refl, -1.0, 1.0))
    s_sign = jnp.where(is_refl, -1.0, 1.0)
    return R, s_sign, mask_s

def smooth_offset_init_var(b_rcos, b_zsin, reqs, mr_unit, nfp, ncoils, d_mult=1.25):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    nfp_f = jnp.asarray(nfp, jnp.float32)
    nc_f = jnp.asarray(ncoils, jnp.float32)
    th = jnp.linspace(0.0, 2.0 * jnp.pi, 32, endpoint=False, dtype=jnp.float32)
    k_idx = jnp.arange(N_MAX, dtype=jnp.float32)
    ze = (k_idx + 0.5) * jnp.pi / (nfp_f * nc_f)
    nze = ze * nfp_f
    ms = jnp.arange(5, dtype=jnp.float32)[:, None]
    ns = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
    ang = ms[:, :, None, None] * th[None, None, None, :] - ns[:, :, None, None] * nze[None, None, :, None]
    R_p = jnp.sum(rc_n.reshape(5, 9, 1, 1) * jnp.cos(ang), axis=(0, 1))
    Z_p = jnp.sum(zs_n.reshape(5, 9, 1, 1) * jnp.sin(ang), axis=(0, 1))
    Rc = jnp.mean(R_p, axis=1, keepdims=True)
    Zc = jnp.mean(Z_p, axis=1, keepdims=True)
    off = d_mult * reqs[1] * mr_unit
    a_r = jnp.max(jnp.abs(R_p - Rc), axis=1, keepdims=True) + off
    a_z = jnp.max(jnp.abs(Z_p - Zc), axis=1, keepdims=True) + off
    Ro = Rc + a_r * jnp.cos(th[None, :])
    Zo = Zc + a_z * jnp.sin(th[None, :])
    Xo, Yo = Ro * jnp.cos(ze[:, None]), Ro * jnp.sin(ze[:, None])
    B32, _, _, _ = coil_basis(32)
    w_proj = jnp.concatenate([jnp.full(7, 2.0 / 32.0), jnp.array([1.0 / 32.0]), jnp.full(7, 2.0 / 32.0)])
    cx = (Xo @ B32.T) * w_proj[None, :]
    cy = (Yo @ B32.T) * w_proj[None, :]
    cz = (Zo @ B32.T) * w_proj[None, :]
    cm = jnp.stack([cx, cy, cz], axis=1)
    cu = jnp.full((N_MAX,), 0.8 * (5.0 / nc_f) * (3.0 / nfp_f), jnp.float32)
    return jnp.concatenate([cm.reshape(N_MAX * 45), cu])

def make_viol4_var(n_th=30, n_ze=30, P_bs=40, P_cc=112, P_cv=160):
    cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f = surf_basis(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)

    def viol4(x, rc_n, zs_n, reqs, mr_unit, nfp, ncoils):
        cm = x[:N_MAX*45].reshape(N_MAX, 3, 15)
        ci = x[N_MAX*45:]
        nfp_f = jnp.asarray(nfp, jnp.float32)
        mask_c = jnp.arange(N_MAX, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats(nfp)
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
        M_tot = S_MAX * N_MAX * P_bs
        pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
        dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
        If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, P_bs)).reshape(1, M_tot)
        rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
        r2 = rx*rx + ry*ry + rz*rz + 1e-12
        wI = If * (jax.lax.rsqrt(r2) / r2)
        Bx = jnp.sum((dlyf * rz - dlzf * ry) * wI, axis=1)
        By = jnp.sum((dlzf * rx - dlxf * rz) * wI, axis=1)
        Bz = jnp.sum((dlxf * ry - dlyf * rx) * wI, axis=1)
        max_fe = jnp.max(jnp.abs(Bx * nx[:, 0] + By * ny[:, 0] + Bz * nz[:, 0]) / jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12))

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
        apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
        apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
        M_cc = S_MAX * N_MAX * P_cc
        apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
        v_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_cc)).reshape(1, M_cc)
        d2_cp = jnp.where(v_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)
        min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit

        c0xf, c0yf, c0zf = cc0x.reshape(N_MAX * P_cc, 1), cc0y.reshape(N_MAX * P_cc, 1), cc0z.reshape(N_MAX * P_cc, 1)
        c_id = jnp.repeat(jnp.arange(N_MAX), P_cc)[:, None]
        sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_cc)[None, :]
        sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_cc), S_MAX)[None, :]
        v_i = jnp.repeat(mask_c, P_cc)[:, None]
        v_pair = v_i & v_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
        d2_cc = jnp.where(v_pair, (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
        min_cc = jnp.sqrt(jnp.min(d2_cc) + 1e-8) / mr_unit

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        ddcx, ddcy, ddcz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cx_n = dcy * ddcz - dcz * ddcy
        cy_n = dcz * ddcx - dcx * ddcz
        cz_n = dcx * ddcy - dcy * ddcx
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-12
        curv = jnp.where(mask_c[:, None], jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd2 * jnp.sqrt(spd2)), 0.0) * mr_unit
        max_cv = jnp.max(curv)

        return jnp.array([
            jnp.maximum(0.0, max_fe - reqs[3] * 0.95) / reqs[3],
            jnp.maximum(0.0, reqs[0] * 1.02 - min_cc) / reqs[0],
            jnp.maximum(0.0, reqs[1] * 1.02 - min_cp) / reqs[1],
            jnp.maximum(0.0, max_cv - reqs[2] * 0.97) / reqs[2],
        ])
    return viol4

def make_stage_var(n_th, n_ze, P_bs, P_cc, P_cv, use_pcg=False):
    cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f = surf_basis(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    N_S = n_th * n_ze
    N_V = N_MAX * 46

    def pcg_solve(A, b):
        d_inv = 1.0 / (jnp.diag(A) + 1e-6)
        x = jnp.zeros_like(b); r = b; z = d_inv * r; p = z; rz = jnp.dot(r, z)
        for _ in range(32):
            Ap = A @ p
            alpha = rz / (jnp.dot(p, Ap) + 1e-12)
            x = x + alpha * p; r = r - alpha * Ap
            z = d_inv * r; rz_new = jnp.dot(r, z)
            p = z + (rz_new / (rz + 1e-12)) * p; rz = rz_new
        return x

    def chol_solve(A, b):
        idx = jnp.arange(N_V)
        def body_chol(k, L):
            col = A[:, k] - L @ L[k, :]
            diag = jnp.sqrt(jnp.maximum(col[k], 1e-8))
            return L.at[:, k].set(jnp.where(idx >= k, col / diag, 0.0))
        L = jax.lax.fori_loop(0, N_V, body_chol, jnp.zeros_like(A))
        def body_fwd(k, y):
            return y.at[k].set((b[k] - jnp.dot(L[k, :], y)) / L[k, k])
        y = jax.lax.fori_loop(0, N_V, body_fwd, jnp.zeros_like(b))
        def body_bwd(i, x):
            k = N_V - 1 - i
            return x.at[k].set((y[k] - jnp.dot(L[:, k], x)) / L[k, k])
        return jax.lax.fori_loop(0, N_V, body_bwd, jnp.zeros_like(b))

    lin_solve = pcg_solve if use_pcg else chol_solve

    def step_fn(x, w, lam, rc_n, zs_n, reqs, mr_unit, nfp, ncoils):
        nfp_f = jnp.asarray(nfp, jnp.float32)
        mask_c = jnp.arange(N_MAX, dtype=jnp.int32) < ncoils
        R_sym, s_sign, mask_s = sym_mats(nfp)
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
        nx, ny, nz = nvx * inv_nv, nvy * inv_nv, nvz * inv_nv

        cm = x[:N_MAX*45].reshape(N_MAX, 3, 15)
        ci = x[N_MAX*45:]

        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs) * dt_bs, (cm[:, 1, :] @ dB_bs) * dt_bs, (cm[:, 2, :] @ dB_bs) * dt_bs
        px = R_sym[:, 0, 0, None, None]*c0x + R_sym[:, 0, 1, None, None]*c0y + R_sym[:, 0, 2, None, None]*c0z
        py = R_sym[:, 1, 0, None, None]*c0x + R_sym[:, 1, 1, None, None]*c0y + R_sym[:, 1, 2, None, None]*c0z
        pz = R_sym[:, 2, 0, None, None]*c0x + R_sym[:, 2, 1, None, None]*c0y + R_sym[:, 2, 2, None, None]*c0z
        dlx = R_sym[:, 0, 0, None, None]*dc0x + R_sym[:, 0, 1, None, None]*dc0y + R_sym[:, 0, 2, None, None]*dc0z
        dly = R_sym[:, 1, 0, None, None]*dc0x + R_sym[:, 1, 1, None, None]*dc0y + R_sym[:, 1, 2, None, None]*dc0z
        dlz = R_sym[:, 2, 0, None, None]*dc0x + R_sym[:, 2, 1, None, None]*dc0y + R_sym[:, 2, 2, None, None]*dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

        M_tot = S_MAX * N_MAX * P_bs
        pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
        dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
        If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, P_bs)).reshape(1, M_tot)
        rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
        r2 = rx*rx + ry*ry + rz*rz + 1e-12
        r_inv = jax.lax.rsqrt(r2)
        r3_inv = r_inv / r2
        wI = If * r3_inv
        cx_v, cy_v, cz_v = dlyf * rz - dlzf * ry, dlzf * rx - dlxf * rz, dlxf * ry - dlyf * rx
        Bx = jnp.sum(cx_v * wI, axis=1)
        By = jnp.sum(cy_v * wI, axis=1)
        Bz = jnp.sum(cz_v * wI, axis=1)
        B2 = Bx*Bx + By*By + Bz*Bz + 1e-12
        Bmag = jnp.sqrt(B2)
        Bn = Bx * nx + By * ny + Bz * nz
        fe = Bn / Bmag
        sB = 1.0 / Bmag
        gBx = (nx - Bn * Bx / B2) * sB
        gBy = (ny - Bn * By / B2) * sB
        gBz = (nz - Bn * Bz / B2) * sB

        gB_c = (gBx[:, None] * cx_v + gBy[:, None] * cy_v + gBz[:, None] * cz_v)
        rxgx = ry * gBz[:, None] - rz * gBy[:, None]
        rxgy = rz * gBx[:, None] - rx * gBz[:, None]
        rxgz = rx * gBy[:, None] - ry * gBx[:, None]
        g3 = 3.0 * gB_c * wI / r2
        gd_x = (dlyf * gBz[:, None] - dlzf * gBy[:, None]) * wI + g3 * rx
        gd_y = (dlzf * gBx[:, None] - dlxf * gBz[:, None]) * wI + g3 * ry
        gd_z = (dlxf * gBy[:, None] - dlyf * gBx[:, None]) * wI + g3 * rz
        gl_x, gl_y, gl_z = rxgx * wI, rxgy * wI, rxgz * wI

        fp_3 = jnp.stack([gd_x, gd_y, gd_z], axis=-1).reshape(N_S, S_MAX, N_MAX * P_bs, 3)
        fl_3 = jnp.stack([gl_x, gl_y, gl_z], axis=-1).reshape(N_S, S_MAX, N_MAX * P_bs, 3)
        Rt = R_sym[None, :, :, :]
        fp_loc = jnp.sum(fp_3 @ Rt, axis=1).reshape(N_S, N_MAX, P_bs, 3)
        fl_loc = jnp.sum(fl_3 @ Rt, axis=1).reshape(N_S, N_MAX, P_bs, 3)
        J_cm = fp_loc.transpose(0, 1, 3, 2) @ B_bs.T + fl_loc.transpose(0, 1, 3, 2) @ (dB_bs * dt_bs).T
        J_cm = J_cm * mask_c[None, :, None, None].astype(jnp.float32)
        J_ci = jnp.sum((gB_c * r3_inv).reshape(N_S, S_MAX, N_MAX, P_bs) * (s_sign[None, :, None, None] * valid_sc[None, :, :, :]), axis=(1, 3))
        J_fe = jnp.concatenate([J_cm.reshape(N_S, N_MAX * 45), J_ci], axis=1)

        act_fe = (jnp.abs(fe) > 0.3 * reqs[3]).astype(jnp.float32)
        r_fe = jnp.sqrt(w[0]) * jnp.maximum(0.0, jnp.abs(fe) - 0.3 * reqs[3]) / reqs[3]
        J_fe_w = (jnp.sqrt(w[0]) / reqs[3]) * (jnp.sign(fe) * act_fe)[:, None] * J_fe

        def analytic_cc_cp(cm_in):
            cc0x, cc0y, cc0z = cm_in[:, 0, :] @ B_cc, cm_in[:, 1, :] @ B_cc, cm_in[:, 2, :] @ B_cc
            apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
            apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
            apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
            M_cc = S_MAX * N_MAX * P_cc
            apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
            v_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_cc)).reshape(M_cc)

            # Coil-to-plasma: for each coil point in base half-period (N_MAX*P_cc), find closest surface point
            c0xf, c0yf, c0zf = cc0x.reshape(1, N_MAX * P_cc), cc0y.reshape(1, N_MAX * P_cc), cc0z.reshape(1, N_MAX * P_cc)
            d2_cp0 = (sx - c0xf)**2 + (sy - c0yf)**2 + (sz - c0zf)**2  # (N_S, N_MAX*P_cc)
            idx_s = jnp.argmin(d2_cp0, axis=0)  # (N_MAX*P_cc,)
            d2_cp_min = d2_cp0[idx_s, jnp.arange(N_MAX * P_cc)]
            d_cp = jnp.sqrt(d2_cp_min + 1e-8) / mr_unit
            v_i_flat = jnp.repeat(mask_c, P_cc)
            act_cp = v_i_flat & (d_cp < reqs[1] * 1.09)
            sc_cp = jnp.sqrt(w[2]) / reqs[1]
            r_cp = jnp.where(act_cp, sc_cp * (reqs[1] * 1.09 - d_cp), 0.0)
            inv_dcp = -sc_cp / (jnp.sqrt(d2_cp_min + 1e-8) * mr_unit)
            g_cpx = jnp.where(act_cp, (c0xf[0] - sx[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            g_cpy = jnp.where(act_cp, (c0yf[0] - sy[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            g_cpz = jnp.where(act_cp, (c0zf[0] - sz[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            # Project onto 15 modes per coil -> (N_MAX, 3, 15)
            J_cp_cm = jnp.stack([g_cpx @ B_cc.T, g_cpy @ B_cc.T, g_cpz @ B_cc.T], axis=1)  # (N_MAX, 3, 15)
            # Each coil point i contributes independently -> A_cp block-diagonal per coil + g_cp
            A_cp_blk = jnp.einsum("cik,cil->ckl", J_cp_cm.reshape(N_MAX, 1, 45), J_cp_cm.reshape(N_MAX, 1, 45)) if False else (
                jnp.matmul(J_cp_cm.reshape(N_MAX, 45, 1), J_cp_cm.reshape(N_MAX, 1, 45))
            )
            g_cp_cm = (r_cp.reshape(N_MAX, P_cc, 1) * J_cp_cm.reshape(N_MAX, 1, 45)) if False else None

            # Coil-to-coil: for each point i in (N_MAX*P_cc), find closest other coil point j in M_cc
            c_id = jnp.repeat(jnp.arange(N_MAX), P_cc)[:, None]
            sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_cc)[None, :]
            sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_cc), S_MAX)[None, :]
            v_pair = v_i_flat[:, None] & v_cc_flat[None, :] & ~((sc_s == 0) & (c_id == sc_c))
            d2_cc = jnp.where(v_pair, (c0xf.T - apxf)**2 + (c0yf.T - apyf)**2 + (c0zf.T - apzf)**2, 1e6)
            idx_j = jnp.argmin(d2_cc, axis=1)
            d2_cc_min = d2_cc[jnp.arange(N_MAX * P_cc), idx_j]
            d_cc = jnp.sqrt(d2_cc_min + 1e-8) / mr_unit
            act_cc = v_i_flat & (d_cc < reqs[0] * 1.10)
            sc_cc = jnp.sqrt(w[1]) / reqs[0]
            r_cc = jnp.where(act_cc, sc_cc * (reqs[0] * 1.10 - d_cc), 0.0)
            inv_dcc = -sc_cc / (jnp.sqrt(d2_cc_min + 1e-8) * mr_unit)
            g_ccx = jnp.where(act_cc, (c0xf[0] - apxf[0, idx_j]) * inv_dcc, 0.0)
            g_ccy = jnp.where(act_cc, (c0yf[0] - apyf[0, idx_j]) * inv_dcc, 0.0)
            g_ccz = jnp.where(act_cc, (c0zf[0] - apzf[0, idx_j]) * inv_dcc, 0.0)
            # Only return total scalar cost + exact block/full gradient via per-point sum? Wait: build (N_MAX*P_cc, N_V) is tiny (8*112 x 368)!
            return r_cp, J_cp_cm, g_cpx, g_cpy, g_cpz, r_cc, g_ccx, g_ccy, g_ccz, idx_j

        # Wait: even simpler! Build exact sparse/dense rows for active cp and cc? Or per-coil A_cp + full g_cp + full g_cc!
        # Let us check: for cp, each point i on coil c only affects coil c!
        # For cc, point i on coil c_i and point j on (s_j, c_j) -> at most 2 coils per pair!
        r_cp_v, J_cp_cm, g_cpx, g_cpy, g_cpz, r_cc_v, g_ccx, g_ccy, g_ccz, idx_j = analytic_cc_cp(cm)
        # Per-point J_cp row: for point (c, p), derivative wrt cm[c] is g_cp[c,p] * B_cc[:, p]!
        B_cc_T = B_cc.T  # (P_cc, 15)
        J_cp_pts = jnp.stack([
            g_cpx[:, :, None] * B_cc_T[None, :, :],
            g_cpy[:, :, None] * B_cc_T[None, :, :],
            g_cpz[:, :, None] * B_cc_T[None, :, :],
        ], axis=2).reshape(N_MAX, P_cc, 45)
        A_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), J_cp_pts)  # (N_MAX, 45, 45)
        g_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), r_cp_v.reshape(N_MAX, P_cc, 1))[:, :, 0]  # (N_MAX, 45)

        # For cc: gradient wrt coil c_i + symmetric coil (s_j, c_j)
        # Map j in [0, S_MAX*N_MAX*P_cc) -> (s_j, c_j, p_j)
        s_j = idx_j // (N_MAX * P_cc)
        rem_j = idx_j % (N_MAX * P_cc)
        c_j = rem_j // P_cc
        p_j = rem_j % P_cc
        # World grad on point j is -(g_ccx, g_ccy, g_ccz); local grad on c_j is R_sym[s_j].T @ (-g_cc)
        g_w_j = jnp.stack([-g_ccx, -g_ccy, -g_ccz], axis=-1)  # (N_MAX*P_cc, 3)
        g_loc_j = jnp.matmul(R_sym[s_j].transpose(0, 2, 1), g_w_j[:, :, None])[:, :, 0]  # (N_MAX*P_cc, 3)
        # Build J_cc_pts (N_MAX*P_cc, N_MAX, 45): scatter i -> c_i and j -> c_j
        c_i_idx = jnp.repeat(jnp.arange(N_MAX), P_cc)
        p_i_idx = jnp.tile(jnp.arange(P_cc), N_MAX)
        row_i = (jnp.stack([g_ccx, g_ccy, g_ccz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(N_MAX * P_cc, 45)
        row_j = (g_loc_j[:, :, None] * B_cc_T[p_j][:, None, :]).reshape(N_MAX * P_cc, 45)
        J_cc_full = jnp.zeros((N_MAX * P_cc, N_MAX, 45), jnp.float32)
        J_cc_full = J_cc_full.at[jnp.arange(N_MAX * P_cc), c_i_idx].add(row_i)
        J_cc_full = J_cc_full.at[jnp.arange(N_MAX * P_cc), c_j].add(row_j)
        J_cc_mat = jnp.concatenate([J_cc_full.reshape(N_MAX * P_cc, N_MAX * 45), jnp.zeros((N_MAX * P_cc, N_MAX), jnp.float32)], axis=1)

        m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)
        def one_coil_res(c45):
            c3 = c45.reshape(3, 15)
            dcx, dcy, dcz = c3[0] @ dB_cv, c3[1] @ dB_cv, c3[2] @ dB_cv
            ddcx, ddcy, ddcz = c3[0] @ d2B_cv, c3[1] @ d2B_cv, c3[2] @ d2B_cv
            cx_n = dcy * ddcz - dcz * ddcy
            cy_n = dcz * ddcx - dcx * ddcz
            cz_n = dcx * ddcy - dcy * ddcx
            spd = jnp.sqrt(dcx*dcx + dcy*dcy + dcz*dcz + 1e-12)
            curv = jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd**3) * mr_unit
            r_cv = jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]
            r_sp = (0.05 / jnp.sqrt(float(P_cv))) * (spd - jnp.mean(spd))
            r_hf = (0.05 * c3 * m_wt[None, :]).reshape(-1)
            return jnp.concatenate([r_cv, r_sp, r_hf])

        def one_coil_Ag(c45):
            r_c = one_coil_res(c45)
            J_c = jax.jacfwd(one_coil_res)(c45)
            return J_c.T @ J_c, J_c.T @ r_c

        A_coils, g_coils = jax.vmap(one_coil_Ag)(cm.reshape(N_MAX, 45))
        A_coils = A_coils * mask_c[:, None, None].astype(jnp.float32)
        g_coils = g_coils * mask_c[:, None].astype(jnp.float32)
        A_blk = jax.scipy.linalg.block_diag(*[A_coils[i] for i in range(N_MAX)])
        A_full_cm = jnp.zeros((N_V, N_V), jnp.float32).at[:N_MAX*45, :N_MAX*45].set(A_blk)
        g_full_cm = jnp.concatenate([g_coils.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])

        A_cp_blk = jax.scipy.linalg.block_diag(*[A_cp_coils[i] for i in range(N_MAX)])
        A_cp_full = jnp.zeros((N_V, N_V), jnp.float32).at[:N_MAX*45, :N_MAX*45].set(A_cp_blk)
        g_cp_full = jnp.concatenate([g_cp_coils.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])
        A = J_fe_w.T @ J_fe_w + J_cc_mat.T @ J_cc_mat + A_cp_full + A_full_cm
        g = J_fe_w.T @ r_fe + J_cc_mat.T @ r_cc_v + g_cp_full + g_full_cm
        var_mask = jnp.concatenate([jnp.repeat(mask_c, 45), mask_c]).astype(jnp.float32)
        diag_A = jnp.maximum(jnp.diag(A), 1.0) * lam
        A_reg = A + jnp.diag(jnp.where(var_mask > 0.5, diag_A + 1e-4, 1.0))
        dx = lin_solve(A_reg, -g) * var_mask
        dx_norm = jnp.sqrt(jnp.sum(dx * dx) + 1e-12)
        dx = dx * jnp.minimum(1.0, 1.5 / dx_norm)
        x_try = x + dx
        # Fast cost check for LM trust region
        def eval_cost(x_in):
            cm_t = x_in[:N_MAX*45].reshape(N_MAX, 3, 15); ci_t = x_in[N_MAX*45:]
            c0x_t, c0y_t, c0z_t = cm_t[:, 0, :] @ B_bs, cm_t[:, 1, :] @ B_bs, cm_t[:, 2, :] @ B_bs
            dc0x_t, dc0y_t, dc0z_t = (cm_t[:, 0, :] @ dB_bs) * dt_bs, (cm_t[:, 1, :] @ dB_bs) * dt_bs, (cm_t[:, 2, :] @ dB_bs) * dt_bs
            px_t = R_sym[:, 0, 0, None, None]*c0x_t + R_sym[:, 0, 1, None, None]*c0y_t + R_sym[:, 0, 2, None, None]*c0z_t
            py_t = R_sym[:, 1, 0, None, None]*c0x_t + R_sym[:, 1, 1, None, None]*c0y_t + R_sym[:, 1, 2, None, None]*c0z_t
            pz_t = R_sym[:, 2, 0, None, None]*c0x_t + R_sym[:, 2, 1, None, None]*c0y_t + R_sym[:, 2, 2, None, None]*c0z_t
            dlx_t = R_sym[:, 0, 0, None, None]*dc0x_t + R_sym[:, 0, 1, None, None]*dc0y_t + R_sym[:, 0, 2, None, None]*dc0z_t
            dly_t = R_sym[:, 1, 0, None, None]*dc0x_t + R_sym[:, 1, 1, None, None]*dc0y_t + R_sym[:, 1, 2, None, None]*dc0z_t
            dlz_t = R_sym[:, 2, 0, None, None]*dc0x_t + R_sym[:, 2, 1, None, None]*dc0y_t + R_sym[:, 2, 2, None, None]*dc0z_t
            I_t = (s_sign[:, None] * ci_t[None, :])[:, :, None] * valid_sc.astype(jnp.float32)
            Mt = S_MAX * N_MAX * P_bs
            rx_t, ry_t, rz_t = sx - px_t.reshape(1, Mt), sy - py_t.reshape(1, Mt), sz - pz_t.reshape(1, Mt)
            r2_t = rx_t*rx_t + ry_t*ry_t + rz_t*rz_t + 1e-12
            wI_t = jnp.broadcast_to(I_t, (S_MAX, N_MAX, P_bs)).reshape(1, Mt) * (jax.lax.rsqrt(r2_t) / r2_t)
            Bx_t = jnp.sum((dly_t.reshape(1, Mt) * rz_t - dlz_t.reshape(1, Mt) * ry_t) * wI_t, axis=1)
            By_t = jnp.sum((dlz_t.reshape(1, Mt) * rx_t - dlx_t.reshape(1, Mt) * rz_t) * wI_t, axis=1)
            Bz_t = jnp.sum((dlx_t.reshape(1, Mt) * ry_t - dly_t.reshape(1, Mt) * rx_t) * wI_t, axis=1)
            fe_t = (Bx_t * nx + By_t * ny + Bz_t * nz) / jnp.sqrt(Bx_t*Bx_t + By_t*By_t + Bz_t*Bz_t + 1e-12)
            c_fe = w[0] * jnp.sum((jnp.maximum(0.0, jnp.abs(fe_t) - 0.3 * reqs[3]) / reqs[3])**2)
            r_cp_t, _, _, _, _, r_cc_t, _, _, _, _ = analytic_cc_cp(cm_t)
            c_cccp = jnp.sum(r_cp_t**2) + jnp.sum(r_cc_t**2)
            c_coils = jnp.sum(jax.vmap(one_coil_res)(cm_t.reshape(N_MAX, 45))**2 * mask_c[:, None].astype(jnp.float32))
            return c_fe + c_cccp + c_coils
        c_old = jnp.sum(r_fe**2) + jnp.sum(r_cp_v**2) + jnp.sum(r_cc_v**2) + jnp.sum(jax.vmap(one_coil_res)(cm.reshape(N_MAX, 45))**2 * mask_c[:, None].astype(jnp.float32))
        c_new = eval_cost(x_try)
        acc = c_new < c_old
        return jnp.where(acc, x_try, x), w, jnp.where(acc, jnp.maximum(lam * 0.4, 1e-3), jnp.minimum(lam * 3.5, 20.0))

    return step_fn

def main():
    ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v6_best.pkl", "rb"))
    p_v6 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    s16 = jax.jit(make_stage_var(16, 16, 20, 64, 96, use_pcg=True))
    s24 = jax.jit(make_stage_var(24, 24, 28, 80, 120, use_pcg=True))
    s30 = jax.jit(make_stage_var(30, 30, 40, 112, 160, use_pcg=False))
    v4_30 = jax.jit(make_viol4_var())
    fwd_j = jax.jit(forward_var)
    soi_j = jax.jit(smooth_offset_init_var)

    dv = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    ho = dv["is_holdout"]
    brc, bzs, req, nfp_a, nc_a = dv["boundary_r_cos"][ho], dv["boundary_z_sin"][ho], dv["reqs"][ho], dv["n_field_periods"][ho], dv["n_coils_per_half_period"][ho]
    t0 = time.time()
    x_w = jnp.zeros(N_MAX * 46, jnp.float32)
    w_w = jnp.array([8., 16., 16., 16.], jnp.float32)
    rc_w, zs_w, rq_w = jnp.asarray(brc[0]), jnp.asarray(bzs[0]), jnp.asarray(req[0])
    _, _, _, _, _, mr_w, _ = fwd_j(p_v6, rc_w, zs_w, rq_w, jnp.int32(3), jnp.int32(5))
    s16(x_w, w_w, jnp.float32(0.05), rc_w.reshape(45), zs_w.reshape(45), rq_w, mr_w, jnp.int32(3), jnp.int32(5))
    s24(x_w, w_w, jnp.float32(0.05), rc_w.reshape(45), zs_w.reshape(45), rq_w, mr_w, jnp.int32(3), jnp.int32(5))
    s30(x_w, w_w, jnp.float32(0.05), rc_w.reshape(45), zs_w.reshape(45), rq_w, mr_w, jnp.int32(3), jnp.int32(5))
    v4_30(x_w, rc_w.reshape(45), zs_w.reshape(45), rq_w, mr_w, jnp.int32(3), jnp.int32(5))
    print(f"Compiled in {time.time()-t0:.1f}s", flush=True)

    ok_cnt = 0; times = []
    for i in range(15):
        ts = time.perf_counter()
        r, z, q, nf, nc_ = jnp.asarray(brc[i]), jnp.asarray(bzs[i]), jnp.asarray(req[i]), jnp.int32(nfp_a[i]), jnp.int32(nc_a[i])
        R0 = jnp.maximum(jnp.abs(r[0, 4]), 0.1)
        rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
        cx, cy, cz, cur, _, mr_u, _ = fwd_j(p_v6, r, z, q, nf, nc_)
        x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
        v4 = v4_30(x0, rc_n, zs_n, q, mr_u, nf, nc_)
        bx, bv = x0, float(jnp.max(v4))
        if bv > 0.0:
            for att_x in [x0, soi_j(r, z, q, mr_u, nf, nc_, 1.25), soi_j(r, z, q, mr_u, nf, nc_, 1.08)]:
                x, w, lam = att_x, w_w, jnp.float32(0.05)
                for k in range(44):
                    if k == 8 or k == 16: lam = jnp.float32(0.03)
                    fn = s16 if k < 8 else (s24 if k < 16 else s30)
                    x, w, lam = fn(x, w, lam, rc_n, zs_n, q, mr_u, nf, nc_)
                    if k % 2 == 1 or k == 43:
                        vt_vec = np.asarray(v4_30(x, rc_n, zs_n, q, mr_u, nf, nc_))
                        vt = float(np.max(vt_vec))
                        if vt < bv:
                            bv, bx = vt, x
                        elif vt > bv + 0.05:
                            x = bx
                            lam = jnp.minimum(lam * 4.0, 20.0)
                        w = jnp.where(jnp.asarray(vt_vec) > 0.0, jnp.minimum(w * 1.4, 800.0), w)
                        if bv <= 0.0: break
                if bv <= 0.0: break
        dt = (time.perf_counter() - ts) * 1000
        times.append(dt)
        ok_cnt += (bv <= 0.0)
        if i < 10 or bv > 0.0:
            print(f"i={i:2d} nfp={int(nfp_a[i])} nc={int(nc_a[i])} bv={bv:.4f} dt={dt:.1f}ms", flush=True)
    print(f"15 variable_shape holdout: bv<=0 rate = {ok_cnt}/15 ({ok_cnt/15:.3f}) | mean_dt = {np.mean(times):.1f}ms")

if __name__ == "__main__":
    main()
