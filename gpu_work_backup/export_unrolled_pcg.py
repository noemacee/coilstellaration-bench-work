import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
import train_distill as td
from test_2d_pareto import precompute_halfperiod_surf, R_sym, s_sym, eye5, spec_r, diag_reg
from bench_pinv_pcg import blocked_cholesky_inv

def blocked_cholesky_inv_unrolled(A):
    # N=230, M=240, B=48 -> 5 blocks, ZERO Loop ops!
    N, B, M = 230, 48, 240
    Ap = jnp.eye(M, dtype=A.dtype).at[:N, :N].set(A)

    def chol_small(X):
        L = jnp.zeros_like(X)
        for i in range(B):
            s = X[i, i] - (jnp.sum(L[i, :i] ** 2) if i > 0 else 0.0)
            L_ii = jnp.sqrt(jnp.maximum(s, 1e-12))
            L = L.at[i, i].set(L_ii)
            if i + 1 < B:
                row_dots = (L[i+1:, :i] @ L[i, :i]) if i > 0 else 0.0
                L = L.at[i+1:, i].set((X[i+1:, i] - row_dots) / L_ii)
        return L

    def tri_solve_lower_T(L_bb, R):
        Rt = R.T
        Y = jnp.zeros_like(Rt)
        for i in range(B):
            acc = Rt[i] - (L_bb[i, :i] @ Y[:i] if i > 0 else 0.0)
            Y = Y.at[i].set(acc / L_bb[i, i])
        return Y.T

    def tri_solve_lower_mat(L_bb, rhs_mat):
        Y = jnp.zeros_like(rhs_mat)
        for i in range(B):
            acc = rhs_mat[i] - (L_bb[i, :i] @ Y[:i] if i > 0 else 0.0)
            Y = Y.at[i].set(acc / L_bb[i, i])
        return Y

    nb = M // B  # 5
    L_full = jnp.zeros((M, M), dtype=A.dtype)
    Am = Ap
    for k in range(nb):
        start = k * B
        Abb = Am[start:start+B, start:start+B]
        Lbb = chol_small(Abb)
        L_full = L_full.at[start:start+B, start:start+B].set(Lbb)
        if k + 1 < nb:
            panel = Am[start+B:, start:start+B]
            L_panel = tri_solve_lower_T(Lbb, panel)
            L_full = L_full.at[start+B:, start:start+B].set(L_panel)
            Am = Am.at[start+B:, start+B:].add(-L_panel @ L_panel.T)

    Y = jnp.zeros((M, M), dtype=A.dtype)
    I_M = jnp.eye(M, dtype=A.dtype)
    for k in range(nb):
        start = k * B
        rhs = I_M[start:start+B, :]
        if k > 0:
            rhs = rhs - L_full[start:start+B, :start] @ Y[:start, :]
        Lbb = L_full[start:start+B, start:start+B]
        Y = Y.at[start:start+B, :].set(tri_solve_lower_mat(Lbb, rhs))

    L_inv = Y[:N, :N]
    return L_inv.T @ L_inv

def pcg_solve_unrolled(A, b, M_inv, n_iters=8):
    x = M_inv @ b
    r = b - A @ x
    z = M_inv @ r
    p = z
    rz = jnp.sum(r * z)
    for _ in range(n_iters):
        Ap = A @ p
        alpha = rz / (jnp.sum(p * Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_inv @ r
        rz_new = jnp.sum(r * z)
        beta = rz_new / (rz + 1e-12)
        p = z + beta * p
        rz = rz_new
    return x

def make_stage_unrolled(n_th, n_ze, P, Pcc=80, Pcv=140, n_pcg=8):
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
    B_cc = jnp.asarray(bases_cc[0], jnp.float32)
    dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
    S = cos_a.shape[0]
    dt_w = jnp.float32(2.0 * np.pi / P)
    mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)
    

    def run_stage(x0, w0, lam0, rc_n, zs_n, reqs, n_steps):
        R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
        dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
        sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
        ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
        nvx = ethy * ezez - ethz * ezey
        nvy = ethz * ezex - ethx * ezez
        nvz = ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
        nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
        mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)
        s_sq = sx * sx + sy * sy + sz * sz

        def eval_cost_fast(xv, w, idx_cc, idx_cp):
            cm = xv[:225].reshape(5, 3, 15)
            ci = xv[225:] * 1e5
            ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
            acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
            acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
            acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
            acxf, acyf, aczf = acx.reshape(1, 30 * Pcc), acy.reshape(1, 30 * Pcc), acz.reshape(1, 30 * Pcc)
            cj, nq = idx_cc // Pcc, idx_cc % Pcc
            nq1 = (nq + 1) % Pcc
            ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
            abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
            cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
            t_seg = jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
            dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
            d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
            dpx, dpy, dpz = sx[:, 0] - acxf[0, idx_cp], sy[:, 0] - acyf[0, idx_cp], sz[:, 0] - aczf[0, idx_cp]
            d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)

            c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
            dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
            px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
            py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
            pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
            dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
            dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
            dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
            all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]
            dx, dy, dz = sx - px, sy - py, sz - pz
            d2 = dx * dx + dy * dy + dz * dz + 1e-8
            ww = all_I * jax.lax.rsqrt(d2) / d2
            Bx = jnp.sum((dly * dz - dlz * dy) * ww, axis=1, keepdims=True)
            By = jnp.sum((dlz * dx - dlx * dz) * ww, axis=1, keepdims=True)
            Bz = jnp.sum((dlx * dy - dly * dx) * ww, axis=1, keepdims=True)
            fe = ((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx * Bx + By * By + Bz * Bz + 1e-8))[:, 0]

            dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
            d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
            spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
            spd = jnp.sqrt(spd2)
            crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
            curv = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10) / (spd * spd2)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 1.5 * (spd - mean_spd) / mean_spd

            r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
            r_cc = w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
            return 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((spec_r * xv[:225])**2))

        def build_Agc(xv, lam_v, w):
            cm = xv[:225].reshape(5, 3, 15)
            ci = xv[225:] * 1e5
            ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
            acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
            acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
            acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
            acxf, acyf, aczf = acx.reshape(1, 30 * Pcc), acy.reshape(1, 30 * Pcc), acz.reshape(1, 30 * Pcc)
            c_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T
            a_sq = acxf * acxf + acyf * acyf + aczf * aczf
            idx_cc = jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1)
            idx_cp = jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1)

            c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
            dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
            px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
            py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
            pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
            dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
            dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
            dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
            all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]
            dx, dy, dz = sx - px, sy - py, sz - pz
            d2 = dx * dx + dy * dy + dz * dz + 1e-8
            inv_r3 = jax.lax.rsqrt(d2) / d2
            crx, cry, crz = dly * dz - dlz * dy, dlz * dx - dlx * dz, dlx * dy - dly * dx
            ww = all_I * inv_r3
            Bx, By, Bz = jnp.sum(crx * ww, axis=1, keepdims=True), jnp.sum(cry * ww, axis=1, keepdims=True), jnp.sum(crz * ww, axis=1, keepdims=True)
            B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
            inv_B = jax.lax.rsqrt(B2)
            Bn = Bx * nx + By * ny + Bz * nz
            fe = (Bn * inv_B)[:, 0]
            r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
            dr_dfe = (0.02 / req_fe + w[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0))[:, None]
            c_b = Bn * inv_B / B2
            ux, uy, uz = (nx * inv_B - c_b * Bx) * dr_dfe, (ny * inv_B - c_b * By) * dr_dfe, (nz * inv_B - c_b * Bz) * dr_dfe
            ucr = ux * crx + uy * cry + uz * crz
            J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
            gdx, gdy, gdz = (dy * uz - dz * uy) * ww, (dz * ux - dx * uz) * ww, (dx * uy - dy * ux) * ww
            coef = 3.0 * ucr * ww / d2
            gpx, gpy, gpz = coef * dx - (uy * dlz - uz * dly) * ww, coef * dy - (uz * dlx - ux * dlz) * ww, coef * dz - (ux * dly - uy * dlx) * ww
            gpx_k, gpy_k, gpz_k = gpx.reshape(S, 6, 5 * P), gpy.reshape(S, 6, 5 * P), gpz.reshape(S, 6, 5 * P)
            gdx_k, gdy_k, gdz_k = gdx.reshape(S, 6, 5 * P), gdy.reshape(S, 6, 5 * P), gdz.reshape(S, 6, 5 * P)
            gc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gpx_k + R_sym[None, :, 1, 0:1] * gpy_k + R_sym[None, :, 2, 0:1] * gpz_k, axis=1)
            gc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gpx_k + R_sym[None, :, 1, 1:2] * gpy_k + R_sym[None, :, 2, 1:2] * gpz_k, axis=1)
            gc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gpx_k + R_sym[None, :, 1, 2:3] * gpy_k + R_sym[None, :, 2, 2:3] * gpz_k, axis=1)
            gdc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gdx_k + R_sym[None, :, 1, 0:1] * gdy_k + R_sym[None, :, 2, 0:1] * gdz_k, axis=1) * dt_w
            gdc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gdx_k + R_sym[None, :, 1, 1:2] * gdy_k + R_sym[None, :, 2, 1:2] * gdz_k, axis=1) * dt_w
            gdc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gdx_k + R_sym[None, :, 1, 2:3] * gdy_k + R_sym[None, :, 2, 2:3] * gdz_k, axis=1) * dt_w
            J_cm_fe = jnp.stack([gc0x.reshape(S, 5, P) @ B_coil.T + gdc0x.reshape(S, 5, P) @ dB_coil.T,
                                 gc0y.reshape(S, 5, P) @ B_coil.T + gdc0y.reshape(S, 5, P) @ dB_coil.T,
                                 gc0z.reshape(S, 5, P) @ B_coil.T + gdc0z.reshape(S, 5, P) @ dB_coil.T], axis=2).reshape(S, 225)
            J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=1)

            dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
            d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
            spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
            spd = jnp.sqrt(spd2)
            crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
            crn = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
            curv = crn / (spd * spd2)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 1.5 * (spd - mean_spd) / mean_spd
            gsp = 1.5 / mean_spd
            J_arc = ((gsp * dcx / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcx / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :],
                     (gsp * dcy / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcy / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :],
                     (gsp * dcz / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcz / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :])
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
            gcv = jnp.where(curv > req_cv * 0.90, w[3] / req_cv, 0.0)
            ux_c, uy_c, uz_c = crx_cv / crn, cry_cv / crn, crz_cv / crn
            inv_s3 = gcv / (spd * spd2)
            inv_s5 = -3.0 * gcv * crn / (spd2 * spd2 * spd)
            gd2x = (uz_c * dcy - uy_c * dcz) * inv_s3
            gd2y = (ux_c * dcz - uz_c * dcx) * inv_s3
            gd2z = (uy_c * dcx - ux_c * dcy) * inv_s3
            gdx_c = (uy_c * d2cz - uz_c * d2cy) * inv_s3 + inv_s5 * dcx
            gdy_c = (uz_c * d2cx - ux_c * d2cz) * inv_s3 + inv_s5 * dcy
            gdz_c = (ux_c * d2cy - uy_c * d2cx) * inv_s3 + inv_s5 * dcz
            J_cv = (gdx_c[:, :, None] * dB_cv.T[None, :, :] + gd2x[:, :, None] * d2B_cv.T[None, :, :],
                    gdy_c[:, :, None] * dB_cv.T[None, :, :] + gd2y[:, :, None] * d2B_cv.T[None, :, :],
                    gdz_c[:, :, None] * dB_cv.T[None, :, :] + gd2z[:, :, None] * d2B_cv.T[None, :, :])
            JTJ_cv = jnp.zeros((225, 225), dtype=jnp.float32)
            g_cv_cm = jnp.zeros((225,), dtype=jnp.float32)
            for c_i in range(5):
                Ja_i = jnp.concatenate([J_arc[0][c_i], J_arc[1][c_i], J_arc[2][c_i]], axis=1)
                Jc_i = jnp.concatenate([J_cv[0][c_i], J_cv[1][c_i], J_cv[2][c_i]], axis=1)
                s0, s1 = c_i * 45, (c_i + 1) * 45
                JTJ_cv = JTJ_cv.at[s0:s1, s0:s1].add(Ja_i.T @ Ja_i + Jc_i.T @ Jc_i)
                g_cv_cm = g_cv_cm.at[s0:s1].add(Ja_i.T @ r_arc[c_i] + Jc_i.T @ r_cv[c_i])

            dpx, dpy, dpz = sx[:, 0] - acxf[0, idx_cp], sy[:, 0] - acyf[0, idx_cp], sz[:, 0] - aczf[0, idx_cp]
            d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
            gcp_s = jnp.where(d_cp < req_cp * 1.07, -w[2] / req_cp / d_cp, 0.0)
            g_cp_pt = jnp.stack([gcp_s * dpx, gcp_s * dpy, gcp_s * dpz], axis=-1)
            k_cp, q_cp = idx_cp // Pcc, idx_cp % Pcc
            g_cp_prim = jnp.sum(R_sym[k_cp // 5] * (-g_cp_pt)[:, None, :], axis=-1)
            J_cp_cm = (eye5[k_cp % 5][:, :, None, None] * (g_cp_prim[:, None, :, None] * B_cc[:, q_cp].T[:, None, None, :])).reshape(S, 225)
            JTJ_cp = J_cp_cm.T @ J_cp_cm
            g_cp_cm = J_cp_cm.T @ r_cp

            cj, nq = idx_cc // Pcc, idx_cc % Pcc
            nq1 = (nq + 1) % Pcc
            ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
            abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
            cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
            t_seg = jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
            dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
            d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
            r_cc = (w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)).reshape(-1)
            gcc_s = jnp.where(d_cc < req_cc * 1.12, -w[1] / req_cc / d_cc, 0.0)
            g_cc_pt = jnp.stack([gcc_s * dx_cc, gcc_s * dy_cc, gcc_s * dz_cc], axis=-1)
            J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
            g_cc_prim = jnp.sum(R_sym[cj // 5] * (-g_cc_pt)[:, :, None, :], axis=-1)
            B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, nq].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0)
            J_cc_j = eye5[cj % 5][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
            J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)

            JTJ_cm = JTJ_cp + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(spec_r**2)
            JTJ = J_fe.T @ J_fe
            JTJ = JTJ.at[:225, :225].add(JTJ_cm)
            JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
            g_cm = g_cp_cm + J_cc_cm.T @ r_cc + g_cv_cm + (spec_r**2) * xv[:225]
            g = J_fe.T @ r_fe
            g = g.at[:225].add(g_cm)
            A = JTJ + lam_v * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
            c0_val = 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((spec_r * xv[:225])**2))
            return A, g, c0_val, idx_cc, idx_cp

        A0, g0, c0_val0, icc0, icp0 = build_Agc(x0, lam0, w0)
        P_inv = blocked_cholesky_inv(A0)
        dx0 = P_inv @ (-g0)
        dx0 = dx0 * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx0 * dx0) + 1e-12))
        x_try0 = x0 + dx0
        acc0 = eval_cost_fast(x_try0, w0, icc0, icp0) < c0_val0
        xv = jnp.where(acc0, x_try0, x0)
        lam_v = jnp.where(acc0, jnp.maximum(lam0 * 0.4, 1e-3), jnp.minimum(lam0 * 3.5, 20.0))
        w = jnp.where(acc0, jnp.minimum(w0 * 2.2, 600.0), w0)

        def step_fn(carry, _):
            xv_c, lam_c, w_c = carry
            A, g, c0_val, icc, icp = build_Agc(xv_c, lam_c, w_c)
            dx = pcg_solve_unrolled(A, -g, P_inv, n_iters=n_pcg)
            dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
            x_try = xv_c + dx
            acc = eval_cost_fast(x_try, w_c, icc, icp) < c0_val
            return (jnp.where(acc, x_try, xv_c), jnp.where(acc, jnp.maximum(lam_c * 0.4, 1e-3), jnp.minimum(lam_c * 3.5, 20.0)), jnp.where(acc, jnp.minimum(w_c * 2.2, 600.0), w_c)), None
        (xv, lam_v, w), _ = jax.lax.scan(step_fn, (xv, lam_v, w), None, length=n_steps - 1)
        return xv, w, lam_v
    return run_stage

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

stg16 = make_stage_unrolled(16, 16, 24, Pcc=80, Pcv=140, n_pcg=8)
stg24 = make_stage_unrolled(24, 24, 32, Pcc=96, Pcv=140, n_pcg=8)

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, boundary_r_cos, boundary_z_sin, requirement_metrics, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w = jnp.ones(4, jnp.float32)
    lam = jnp.float32(0.05)
    x, w, lam = stg16(x, w, lam, rc_n, zs_n, requirement_metrics, 4)
    x, w, lam = stg24(x, w, lam, rc_n, zs_n, requirement_metrics, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="unrolled_pcg_44")
for idx, name in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = name
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = name
for idx, name in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = name
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = name
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "unrolled_pcg_44.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path, "size MB:", out_path.stat().st_size / 1e6)
