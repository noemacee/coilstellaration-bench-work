import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

import train_step4_v3_nedo as base
import train_distill as td
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
from train_flow_seed import sample_euler
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym, eye5, diag_reg, spec_r

def make_lm_v3(n_th, n_ze, P, Pcc=96, Pcv=160, spec_scale=0.25, fe_margin=0.90, dx_cap=4.0):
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
    sr = spec_r * spec_scale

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

        def eval_cost_fresh(xv, w):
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
            inv_r3 = jax.lax.rsqrt(d2) / d2
            crx, cry, crz = dly * dz - dlz * dy, dlz * dx - dlx * dz, dlx * dy - dly * dx
            ww = all_I * inv_r3
            Bx, By, Bz = jnp.sum(crx * ww, axis=1, keepdims=True), jnp.sum(cry * ww, axis=1, keepdims=True), jnp.sum(crz * ww, axis=1, keepdims=True)
            B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
            fe = ((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(B2))[:, 0]

            dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
            d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
            spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
            spd = jnp.sqrt(spd2)
            crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
            curv = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10) / (spd * spd2)

            r_fe = 0.005 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * fe_margin) / req_fe)
            r_cc = (w[1] * jax.nn.relu((req_cc * 1.04 - d_cc) / req_cc)).reshape(-1)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.03 - d_cp) / req_cp)
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.96) / req_cv)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 0.4 * (spd - mean_spd) / mean_spd
            return 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((sr * xv[:225])**2))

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
            r_fe = 0.005 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * fe_margin) / req_fe)
            dr_dfe = (0.005 / req_fe + w[0] * jnp.where(jnp.abs(fe) > req_fe * fe_margin, 1.0 / req_fe, 0.0))[:, None]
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
            J_x = (gc0x.reshape(S * 5, P) @ B_coil.T + gdc0x.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
            J_y = (gc0y.reshape(S * 5, P) @ B_coil.T + gdc0y.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
            J_z = (gc0z.reshape(S * 5, P) @ B_coil.T + gdc0z.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
            J_fe = jnp.concatenate([jnp.stack([J_x, J_y, J_z], axis=2).reshape(S, 225), J_ci_fe], axis=-1)

            dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
            d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
            spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
            spd = jnp.sqrt(spd2)
            crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
            cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
            curv = cr_norm / (spd * spd2)
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.96) / req_cv)
            w_cv_act = jnp.where(curv > req_cv * 0.96, w[3] / req_cv, 0.0)
            inv_s3 = w_cv_act / (cr_norm * spd * spd2)
            vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
            gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
            coef_cv = 3.0 * w_cv_act * curv / spd2
            gdx_cv, gdy_cv, gdz_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx, (d2cz * vx - d2cx * vz) - coef_cv * dcy, (d2cx * vy - d2cy * vx) - coef_cv * dcz
            J_cv_n = jnp.stack([gdx_cv[:,:,None]*dB_cv.T[None]+gd2x[:,:,None]*d2B_cv.T[None], gdy_cv[:,:,None]*dB_cv.T[None]+gd2y[:,:,None]*d2B_cv.T[None], gdz_cv[:,:,None]*dB_cv.T[None]+gd2z[:,:,None]*d2B_cv.T[None]], axis=2).reshape(5, Pcv, 45)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 0.4 * (spd - mean_spd) / mean_spd
            arc_c = 0.4 / (mean_spd * spd)
            J_arc_n = jnp.stack([(arc_c*dcx)[:,:,None]*dB_cv.T[None], (arc_c*dcy)[:,:,None]*dB_cv.T[None], (arc_c*dcz)[:,:,None]*dB_cv.T[None]], axis=2).reshape(5, Pcv, 45)
            JTJ_cv_blocks = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
            g_cv_cm = (jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None])).reshape(225)
            JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

            cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
            dpx, dpy, dpz = sx[:, 0] - acxf[0, idx_cp], sy[:, 0] - acyf[0, idx_cp], sz[:, 0] - aczf[0, idx_cp]
            d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.03 - d_cp) / req_cp)
            gcp_s = jnp.where(d_cp < req_cp * 1.03, w[2] / req_cp / d_cp, 0.0)
            gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
            Rk = R_sym[cp_k]
            g_cp_prim = jnp.stack([Rk[:,0,0]*gcpx+Rk[:,1,0]*gcpy+Rk[:,2,0]*gcpz, Rk[:,0,1]*gcpx+Rk[:,1,1]*gcpy+Rk[:,2,1]*gcpz, Rk[:,0,2]*gcpx+Rk[:,1,2]*gcpy+Rk[:,2,2]*gcpz], axis=-1)
            J_cp_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(S, 45)
            m_cp = eye5[cp_j].T[:, :, None]
            J_cp_blk = m_cp * J_cp_45[None, :, :]
            JTJ_cp = jax.scipy.linalg.block_diag(*[J_cp_blk[i].T @ J_cp_blk[i] for i in range(5)])
            g_cp_cm = jnp.matmul(J_cp_blk.transpose(0, 2, 1), (m_cp[:, :, 0] * r_cp[None, :])[:, :, None]).reshape(225)

            cj, nq = idx_cc // Pcc, idx_cc % Pcc
            nq1 = (nq + 1) % Pcc
            sym_k, prim_j = cj // 5, cj % 5
            ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
            abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
            cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
            t_seg = jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
            dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
            d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
            r_cc = (w[1] * jax.nn.relu((req_cc * 1.04 - d_cc) / req_cc)).reshape(-1)
            gcc_s = jnp.where(d_cc < req_cc * 1.04, -w[1] / req_cc / d_cc, 0.0)
            g_cc_pt = jnp.stack([gcc_s * dx_cc, gcc_s * dy_cc, gcc_s * dz_cc], axis=-1)
            J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
            g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
            B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, nq].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0)
            J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
            J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)

            JTJ_cm = JTJ_cp + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(sr**2)
            JTJ = J_fe.T @ J_fe
            JTJ = JTJ.at[:225, :225].add(JTJ_cm)
            JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
            g_cm = g_cp_cm + J_cc_cm.T @ r_cc + g_cv_cm + (sr**2) * xv[:225]
            g = J_fe.T @ r_fe
            g = g.at[:225].add(g_cm)
            A = JTJ + lam_v * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
            c0_val = 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((sr * xv[:225])**2))
            return A, g, c0_val

        def lm_step(carry, _):
            xv, lam_v, w = carry
            A, g, c0_val = build_Agc(xv, lam_v, w)
            dx = jnp.linalg.solve(A, -g)
            dx = dx * jnp.minimum(1.0, dx_cap / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
            x_try = xv + dx
            acc = eval_cost_fresh(x_try, w) < c0_val
            return (jnp.where(acc, x_try, xv), jnp.where(acc, jnp.maximum(lam_v * 0.4, 1e-3), jnp.minimum(lam_v * 3.5, 20.0)), jnp.where(acc, jnp.minimum(w * 2.0, 2000.0), w)), None

        (xf, lam_f, w_f), _ = jax.lax.scan(lm_step, (x0, lam0, w0), None, length=n_steps)
        return xf, w_f, lam_f
    return run_stage

lm_16 = make_lm_v3(16, 16, 24, Pcc=80, Pcv=160)
lm_24 = make_lm_v3(24, 24, 32, Pcc=96, Pcv=160)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

f_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt["params"])
dx_std = jnp.asarray(f_ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(f_ckpt["z_bank"], jnp.float32)

train, val = base.load_data()
rng = np.random.default_rng(777)
B = 128
brc = jnp.asarray(val["boundary_r_cos"][:B])
bzs = jnp.asarray(val["boundary_z_sin"][:B])
mr = jnp.asarray(val["minor_radius"][:B])
reqs = jnp.asarray(sample_wide_reqs(rng, B))

@jax.jit
def run_both(b_rc, b_zs, m, rq):
    def one_ws(rc, zs, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        x, w, lam = lm_16(x, w, lam, rc_n, zs_n, q, 12)
        x, w, lam = lm_24(x, w, lam, rc_n, zs_n, q, 16)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    def one_flow(rc, zs, m_i, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        def eval_z(zv):
            x, y, zc, c = sample_euler(f_p, rc, zs, q, zv, dx_std, 4)
            pl, _ = physics_loss_v4(rc[None], zs[None], m_i[None], x[None], y[None], zc[None], c[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
            return pl, x, y, zc, c
        pls, xs, ys, zcs, cs = jax.vmap(eval_z)(z_bank[:4])
        best = jnp.argmin(pls)
        cm = jnp.stack([xs[best], ys[best], zcs[best]], axis=1) / R0
        cur = cs[best] / R0
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        x, w, lam = lm_16(x, w, lam, rc_n, zs_n, q, 12)
        x, w, lam = lm_24(x, w, lam, rc_n, zs_n, q, 16)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    px1, py1, pz1, pi1 = jax.vmap(one_ws)(b_rc, b_zs, rq)
    px2, py2, pz2, pi2 = jax.vmap(one_flow)(b_rc, b_zs, m, rq)

    def per_s(rc, zs, m_i, x, y, zc, c, q):
        pl, (sp, vfe, vcc, vcp, vcv) = physics_loss_v4(rc[None], zs[None], m_i[None], x[None], y[None], zc[None], c[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
        return pl, sp, vfe, vcc, vcp, vcv

    pl1, sp1, fe1, cc1, cp1, cv1 = jax.vmap(per_s)(b_rc, b_zs, m, px1, py1, pz1, pi1, rq)
    pl2, sp2, fe2, cc2, cp2, cv2 = jax.vmap(per_s)(b_rc, b_zs, m, px2, py2, pz2, pi2, rq)
    pick_flow = pl2 < pl1
    sp_u = jnp.where(pick_flow, sp2, sp1)
    sp_orb = jnp.maximum(sp1, sp2)
    return (jnp.mean(sp1), jnp.mean(fe1), jnp.mean(cc1), jnp.mean(cp1), jnp.mean(cv1)), \
           (jnp.mean(sp2), jnp.mean(fe2), jnp.mean(cc2), jnp.mean(cp2), jnp.mean(cv2)), \
           jnp.mean(sp_u), jnp.mean(sp_orb)

m1, m2, su, sorb = run_both(brc, bzs, mr, reqs)
print(f"LM v3 ws_clip  (12+16): strict={float(m1[0]):.4f} fe={float(m1[1]):.4f} cc={float(m1[2]):.4f} cp={float(m1[3]):.4f} cv={float(m1[4]):.4f}")
print(f"LM v3 Flow Bo4 (12+16): strict={float(m2[0]):.4f} fe={float(m2[1]):.4f} cc={float(m2[2]):.4f} cp={float(m2[3]):.4f} cv={float(m2[4]):.4f}")
print(f"Union (pick lower loss): strict={float(su):.4f} (oracle={float(sorb):.4f})")
