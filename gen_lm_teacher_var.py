import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from train_coil_equiv_var import N_MAX, S_MAX, forward_var
from test_fresh_lm_var import make_viol4_var, smooth_offset_init_var, coil_basis, surf_basis, sym_mats

# GPU version of make_stage_var using exact jnp.linalg.solve (cuSOLVER!)
def make_stage_var_gpu(n_th, n_ze, P_bs, P_cc, P_cv):
    cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f = surf_basis(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    N_S = n_th * n_ze
    N_V = N_MAX * 46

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
        Bx, By, Bz = jnp.sum(cx_v * wI, axis=1), jnp.sum(cy_v * wI, axis=1), jnp.sum(cz_v * wI, axis=1)
        B2 = Bx*Bx + By*By + Bz*Bz + 1e-12
        Bmag = jnp.sqrt(B2); Bn = Bx * nx + By * ny + Bz * nz; fe = Bn / Bmag
        sB = 1.0 / Bmag; gBx, gBy, gBz = (nx - Bn * Bx / B2) * sB, (ny - Bn * By / B2) * sB, (nz - Bn * Bz / B2) * sB
        gB_c = (gBx[:, None] * cx_v + gBy[:, None] * cy_v + gBz[:, None] * cz_v)
        rxgx, rxgy, rxgz = ry * gBz[:, None] - rz * gBy[:, None], rz * gBx[:, None] - rx * gBz[:, None], rx * gBy[:, None] - ry * gBx[:, None]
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
            c0xf, c0yf, c0zf = cc0x.reshape(1, N_MAX * P_cc), cc0y.reshape(1, N_MAX * P_cc), cc0z.reshape(1, N_MAX * P_cc)
            d2_cp0 = (sx - c0xf)**2 + (sy - c0yf)**2 + (sz - c0zf)**2
            idx_s = jnp.argmin(d2_cp0, axis=0)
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
            return r_cp, g_cpx, g_cpy, g_cpz, r_cc, g_ccx, g_ccy, g_ccz, idx_j, apxf

        r_cp_v, g_cpx, g_cpy, g_cpz, r_cc_v, g_ccx, g_ccy, g_ccz, idx_j, _ = analytic_cc_cp(cm)
        B_cc_T = B_cc.T
        J_cp_pts = jnp.stack([g_cpx[:, :, None]*B_cc_T[None,:,:], g_cpy[:, :, None]*B_cc_T[None,:,:], g_cpz[:, :, None]*B_cc_T[None,:,:]], axis=2).reshape(N_MAX, P_cc, 45)
        A_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), J_cp_pts)
        g_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), r_cp_v.reshape(N_MAX, P_cc, 1))[:, :, 0]

        s_j = idx_j // (N_MAX * P_cc); rem_j = idx_j % (N_MAX * P_cc); c_j = rem_j // P_cc; p_j = rem_j % P_cc
        g_w_j = jnp.stack([-g_ccx, -g_ccy, -g_ccz], axis=-1)
        g_loc_j = jnp.matmul(R_sym[s_j].transpose(0, 2, 1), g_w_j[:, :, None])[:, :, 0]
        c_i_idx = jnp.repeat(jnp.arange(N_MAX), P_cc); p_i_idx = jnp.tile(jnp.arange(P_cc), N_MAX)
        row_i = (jnp.stack([g_ccx, g_ccy, g_ccz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(N_MAX * P_cc, 45)
        row_j = (g_loc_j[:, :, None] * B_cc_T[p_j][:, None, :]).reshape(N_MAX * P_cc, 45)
        J_cc_full = jnp.zeros((N_MAX * P_cc, N_MAX, 45), jnp.float32).at[jnp.arange(N_MAX * P_cc), c_i_idx].add(row_i).at[jnp.arange(N_MAX * P_cc), c_j].add(row_j)
        J_cc_mat = jnp.concatenate([J_cc_full.reshape(N_MAX * P_cc, N_MAX * 45), jnp.zeros((N_MAX * P_cc, N_MAX), jnp.float32)], axis=1)

        m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)
        def one_coil_res(c45):
            c3 = c45.reshape(3, 15)
            dcx, dcy, dcz = c3[0] @ dB_cv, c3[1] @ dB_cv, c3[2] @ dB_cv
            ddcx, ddcy, ddcz = c3[0] @ d2B_cv, c3[1] @ d2B_cv, c3[2] @ d2B_cv
            cx_n, cy_n, cz_n = dcy * ddcz - dcz * ddcy, dcz * ddcx - dcx * ddcz, dcx * ddcy - dcy * ddcx
            spd = jnp.sqrt(dcx*dcx + dcy*dcy + dcz*dcz + 1e-12)
            curv = jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd**3) * mr_unit
            r_cv = jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]
            r_sp = (0.05 / jnp.sqrt(float(P_cv))) * (spd - jnp.mean(spd))
            r_hf = (0.05 * c3 * m_wt[None, :]).reshape(-1)
            return jnp.concatenate([r_cv, r_sp, r_hf])

        A_coils, g_coils = jax.vmap(lambda c: (jax.jacfwd(one_coil_res)(c).T @ jax.jacfwd(one_coil_res)(c), jax.jacfwd(one_coil_res)(c).T @ one_coil_res(c)))(cm.reshape(N_MAX, 45))
        A_coils = A_coils * mask_c[:, None, None].astype(jnp.float32); g_coils = g_coils * mask_c[:, None].astype(jnp.float32)
        A_blk = jax.scipy.linalg.block_diag(*[A_coils[i] for i in range(N_MAX)])
        A_cp_blk = jax.scipy.linalg.block_diag(*[A_cp_coils[i] for i in range(N_MAX)])
        A_full_cm = jnp.zeros((N_V, N_V), jnp.float32).at[:N_MAX*45, :N_MAX*45].set(A_blk + A_cp_blk)
        g_full_cm = jnp.concatenate([g_coils.reshape(N_MAX*45) + g_cp_coils.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])

        A = J_fe_w.T @ J_fe_w + J_cc_mat.T @ J_cc_mat + A_full_cm
        g = J_fe_w.T @ r_fe + J_cc_mat.T @ r_cc_v + g_full_cm
        var_mask = jnp.concatenate([jnp.repeat(mask_c, 45), mask_c]).astype(jnp.float32)
        diag_A = jnp.maximum(jnp.diag(A), 1.0) * lam
        A_reg = A + jnp.diag(jnp.where(var_mask > 0.5, diag_A + 1e-4, 1.0))
        dx = jnp.linalg.solve(A_reg, -g) * var_mask
        dx = dx * jnp.minimum(1.0, 1.5 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        x_try = x + dx
        return x_try, w, lam * 0.7
    return step_fn

s16_fn = make_stage_var_gpu(16, 16, 20, 64, 96)
s24_fn = make_stage_var_gpu(24, 24, 28, 80, 120)
s30_fn = make_stage_var_gpu(30, 30, 40, 112, 160)
v4_30 = make_viol4_var()
v6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v6_best.pkl", "rb"))["params"])
wt = jnp.array([8., 16., 16., 16.], jnp.float32)

def solve_one(r, z, q, nf, nc_):
    R0 = jnp.maximum(jnp.abs(r[0, 4]), 0.1)
    rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
    cx, cy, cz, cur, _, mr_u, _ = forward_var(v6_p, r, z, q, nf, nc_)
    x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
    xs = smooth_offset_init_var(r, z, q, mr_u, nf, nc_, 1.25)

    def run_lm(x_init):
        v4_0 = v4_30(x_init, rc_n, zs_n, q, mr_u, nf, nc_)
        bv0 = jnp.max(v4_0)
        def cond(c): return (c[3] < 36) & (c[5] > 0.0)
        def body(c):
            x, w, l, k, bx, bv, v4 = c
            l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
            xt, _, lt = jax.lax.cond(k < 8, lambda z_: s16_fn(z_[0], z_[1], z_[2], rc_n, zs_n, q, mr_u, nf, nc_),
                lambda z_: jax.lax.cond(k < 16, lambda zz: s24_fn(zz[0], zz[1], zz[2], rc_n, zs_n, q, mr_u, nf, nc_),
                                                 lambda zz: s30_fn(zz[0], zz[1], zz[2], rc_n, zs_n, q, mr_u, nf, nc_), z_),
                (x, w, l_in))
            def do_chk(z_):
                xt_, lt_ = z_
                v4_t = v4_30(xt_, rc_n, zs_n, q, mr_u, nf, nc_)
                vt = jnp.max(v4_t)
                better = vt < bv; ok_step = vt < bv + 0.05
                nbx = jnp.where(better, xt_, bx); nbv = jnp.where(better, vt, bv)
                nx = jnp.where(ok_step, xt_, bx); nl = jnp.where(ok_step, lt_, jnp.minimum(l_in * 4.0, 20.0))
                nv4 = jnp.where(ok_step, v4_t, v4); nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
                return nx, nw, nl, nbx, nbv, nv4
            nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond((k % 2 == 1) | (k == 35), do_chk, lambda z_: (z_[0], w, z_[1], bx, bv, v4), (xt, lt))
            return (nx, nw, nl, k + 1, nbx, nbv, nv4)
        out = jax.lax.while_loop(cond, body, (x_init, wt, jnp.float32(0.05), jnp.int32(0), x_init, bv0, v4_0))
        return out[4], out[5]

    x1, bv1 = run_lm(x0)
    x2, bv2 = jax.lax.cond(bv1 > 0.0, lambda _: run_lm(xs), lambda _: (x1, bv1), None)
    use2 = bv2 < bv1
    xf = jnp.where(use2, x2, x1); bvf = jnp.where(use2, bv2, bv1)
    cm_f = xf[:N_MAX*45].reshape(N_MAX, 3, 15) * R0; cur_f = xf[N_MAX*45:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f, bvf

solve_batch = jax.jit(jax.vmap(solve_one))

def main():
    t0 = time.time()
    dv = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    tr = ~dv["is_holdout"]
    brc, bzs, nfp, nc = dv["boundary_r_cos"][tr], dv["boundary_z_sin"][tr], dv["n_field_periods"][tr], dv["n_coils_per_half_period"][tr]
    rng = np.random.default_rng(101)
    N_target = 12288; bs = 64
    out_r, out_z, out_q, out_nf, out_nc, out_cx, out_cy, out_cz, out_cu = [], [], [], [], [], [], [], [], []
    tot_tried = 0; tot_ok = 0
    while tot_ok < N_target and tot_tried < 32000:
        idx = rng.integers(0, len(brc), size=bs)
        br, bz, bnf, bnc = brc[idx], bzs[idx], nfp[idx], nc[idx]
        bq = np.zeros((bs, 4), np.float32)
        for i in range(bs):
            if i % 3 == 0:
                bq[i] = [rng.uniform(0.55, 1.05), rng.uniform(0.55, 0.90), rng.uniform(2.2, 3.8), rng.uniform(0.08, 0.35)]
            elif i % 3 == 1:
                bq[i] = [rng.uniform(0.48, 0.85), rng.uniform(0.95, 1.25), rng.uniform(2.8, 4.2), rng.uniform(0.022, 0.065)]
            else:
                bq[i] = [rng.uniform(0.45, 0.80), rng.uniform(1.05, 1.30), rng.uniform(3.0, 4.3), rng.uniform(0.012, 0.028)]
        cx, cy, cz, cu, bv = solve_batch(jnp.asarray(br), jnp.asarray(bz), jnp.asarray(bq), jnp.asarray(bnf), jnp.asarray(bnc))
        ok = np.asarray(bv) <= 0.0
        tot_tried += bs; tot_ok += int(ok.sum())
        if ok.sum() > 0:
            out_r.append(br[ok]); out_z.append(bz[ok]); out_q.append(bq[ok]); out_nf.append(bnf[ok]); out_nc.append(bnc[ok])
            out_cx.append(np.asarray(cx)[ok]); out_cy.append(np.asarray(cy)[ok]); out_cz.append(np.asarray(cz)[ok]); out_cu.append(np.asarray(cu)[ok])
        if tot_tried % 512 == 0:
            print(f"tried={tot_tried:5d} feasible={tot_ok:5d} ({tot_ok/tot_tried:.3f}) | {time.time()-t0:.1f}s", flush=True)
    out_path = Path.home() / "coilstellaration-work/data_cache/var_lm_teacher_mt.npz"
    np.savez_compressed(
        out_path,
        boundary_r_cos=np.concatenate(out_r, 0), boundary_z_sin=np.concatenate(out_z, 0),
        reqs=np.concatenate(out_q, 0), n_field_periods=np.concatenate(out_nf, 0), n_coils_per_half_period=np.concatenate(out_nc, 0),
        coil_x_n=np.concatenate(out_cx, 0), coil_y_n=np.concatenate(out_cy, 0),
        coil_z_n=np.concatenate(out_cz, 0), currents=np.concatenate(out_cu, 0),
    )
    print(f"Saved {out_path}: {tot_ok} feasible samples in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
