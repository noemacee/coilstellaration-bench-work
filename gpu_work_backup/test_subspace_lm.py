import pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
import train_step4_v3_nedo as base
import train_distill as td
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from jax.scipy.linalg import cho_factor, cho_solve

# Test optimizing only modes [7-M .. 7+M] (e.g. M=3 -> 7 modes = 110 vars; M=4 -> 9 modes = 140 vars)
# while keeping higher modes fixed from p_init_distill!
with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    ws = pickle.load(f)
pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

R_list, s_list = [], []
for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0), jnp.float32)
R_sym_T = jnp.asarray(np.stack(R_list, 0).transpose(0, 2, 1), jnp.float32)
s_sym = jnp.asarray(np.array(s_list, np.float32), jnp.float32)
eye5 = jnp.eye(5, dtype=jnp.float32)

def precompute_halfperiod_surf(n_pol, n_tor, n_th, n_ze, nfp=3):
    N_tor = (n_tor - 1) // 2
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

def make_sub_solver(M_sub, n_th, n_ze, P, Pcc, Pcv, K):
    # M_sub: half-width around mode 7 (15 modes total: 0..14). n_act = 2*M_sub + 1
    sl = slice(7 - M_sub, 7 + M_sub + 1)
    n_act = 2 * M_sub + 1
    n_cvar = 5 * 3 * n_act
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
    B_cc = jnp.asarray(bases_cc[0], jnp.float32)
    dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
    B_coil_a, dB_coil_a = B_coil[sl], dB_coil[sl]
    B_cc_a = B_cc[sl]
    dB_cv_a, d2B_cv_a = dB_cv[sl], d2B_cv[sl]

    S = cos_a.shape[0]
    dt_w = jnp.float32(2.0 * np.pi / P)
    mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)
    ns_a = jnp.arange(-M_sub, M_sub + 1, dtype=jnp.float32)
    spec_r = jnp.broadcast_to((0.002 * ns_a**2)[None, None, :], (5, 3, n_act)).reshape(-1)
    diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns_a**2)[None, None, :], (5, 3, n_act)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])

    @jax.jit
    def solve(b_rcos, b_zsin, reqs):
        c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(pi, st, b_rcos, b_zsin, reqs, 9, 5, 15)
        R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
        dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
        surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
        e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
        e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
        n_vec = jnp.cross(e_th, e_ze, axis=-1)
        surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
        mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)
        x_sub0 = jnp.concatenate([c_modes[:, :, sl].reshape(-1), curr / 1e5]).astype(jnp.float32)
        s_sq = jnp.sum(surf_pts * surf_pts, axis=-1, keepdims=True)

        def full_cm(xs):
            return c_modes.at[:, :, sl].set(xs[:n_cvar].reshape(5, 3, n_act))

        def eval_cost(xs, w):
            cm = full_cm(xs)
            ci = xs[n_cvar:] * 1e5
            c_pts_cc = jnp.matmul(cm, B_cc).transpose(0, 2, 1)
            c_flat = c_pts_cc.reshape(5 * Pcc, 3)
            all_cc = (R_sym @ c_flat.T).transpose(0, 2, 1).reshape(30, Pcc, 3)
            all_cc_flat = all_cc.reshape(30 * Pcc, 3)
            c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
            a_sq = jnp.sum(all_cc_flat * all_cc_flat, axis=-1)[None, :]
            idx_cc = jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (c_flat @ all_cc_flat.T), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1)
            coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
            node_q1 = (node_q + 1) % Pcc
            a_seg, b_seg = all_cc[coil_j, node_q], all_cc[coil_j, node_q1]
            ab = b_seg - a_seg
            t_seg = jnp.clip(jnp.sum((c_pts_cc - a_seg) * ab, axis=-1) / (jnp.sum(ab * ab, axis=-1) + 1e-10), 0.0, 1.0)
            d_cc = jnp.sqrt(jnp.sum((c_pts_cc - ((1.0 - t_seg)[:, :, None] * a_seg + t_seg[:, :, None] * b_seg))**2, axis=-1) + 1e-10)
            d_cp = jnp.sqrt(jnp.maximum(jnp.min(s_sq + a_sq - 2.0 * (surf_pts @ all_cc_flat.T), axis=-1), 0.0) + 1e-8)
            c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)
            dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt_w
            all_pts = (R_sym @ c0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
            all_dl = (R_sym @ dc0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
            all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
            diff = surf_pts[:, None, :] - all_pts[None, :, :]
            d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
            inv_r3 = jax.lax.rsqrt(d2) / d2
            B = jnp.sum(jnp.cross(all_dl[None, :, :], diff) * (all_I[None, :] * inv_r3)[:, :, None], axis=1)
            fe = jnp.sum(B * surf_n, axis=-1) * jax.lax.rsqrt(jnp.sum(B * B, axis=-1) + 1e-8)
            dc = jnp.matmul(cm, dB_cv).transpose(0, 2, 1)
            d2c = jnp.matmul(cm, d2B_cv).transpose(0, 2, 1)
            spd2 = jnp.sum(dc * dc, axis=-1) + 1e-8
            spd = jnp.sqrt(spd2)
            curv = jnp.sqrt(jnp.sum(jnp.cross(dc, d2c, axis=-1)**2, axis=-1) + 1e-10) / (spd * spd2)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 1.5 * (spd - mean_spd) / mean_spd
            r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
            r_cc = w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
            return 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((spec_r * xs[:n_cvar])**2))

        def lm_step(carry, _):
            xs, lam_v, w = carry
            cm = full_cm(xs)
            ci = xs[n_cvar:] * 1e5
            c_pts_cc = jnp.matmul(cm, B_cc).transpose(0, 2, 1)
            c_flat = c_pts_cc.reshape(5 * Pcc, 3)
            all_cc = (R_sym @ c_flat.T).transpose(0, 2, 1).reshape(30, Pcc, 3)
            all_cc_flat = all_cc.reshape(30 * Pcc, 3)
            c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
            a_sq = jnp.sum(all_cc_flat * all_cc_flat, axis=-1)[None, :]
            idx_cc = jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (c_flat @ all_cc_flat.T), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1)
            idx_cp = jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (surf_pts @ all_cc_flat.T), 0.0), axis=-1)

            c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)
            dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt_w
            all_pts = (R_sym @ c0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
            all_dl = (R_sym @ dc0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
            all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
            diff = surf_pts[:, None, :] - all_pts[None, :, :]
            d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
            inv_r3 = jax.lax.rsqrt(d2) / d2
            cr = jnp.cross(all_dl[None, :, :], diff)
            ww = (all_I[None, :] * inv_r3)[:, :, None]
            B = jnp.sum(cr * ww, axis=1)
            B2 = jnp.sum(B * B, axis=-1) + 1e-8
            inv_B = jax.lax.rsqrt(B2)
            Bn = jnp.sum(B * surf_n, axis=-1)
            fe = Bn * inv_B
            r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
            dr_dfe = 0.02 / req_fe + w[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0)
            u = ((surf_n * inv_B[:, None]) - ((Bn * inv_B / B2)[:, None] * B)) * dr_dfe[:, None]
            ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
            J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
            g_dl = jnp.cross(diff, u[:, None, :]) * ww
            g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
            g_p_k = g_pts.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
            g_d_k = g_dl.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
            g_c0 = jnp.sum(jnp.matmul(R_sym_T, g_p_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)
            g_dc0 = (jnp.sum(jnp.matmul(R_sym_T, g_d_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)) * dt_w
            J_cm_fe = (g_c0 @ B_coil_a.T + g_dc0 @ dB_coil_a.T).reshape(S, n_cvar)
            J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

            dc = jnp.matmul(cm, dB_cv).transpose(0, 2, 1)
            d2c = jnp.matmul(cm, d2B_cv).transpose(0, 2, 1)
            spd2 = jnp.sum(dc * dc, axis=-1) + 1e-8
            spd = jnp.sqrt(spd2)
            cr_cv = jnp.cross(dc, d2c, axis=-1)
            cr_norm = jnp.sqrt(jnp.sum(cr_cv * cr_cv, axis=-1) + 1e-10)
            curv = cr_norm / (spd * spd2)
            r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
            w_cv_act = jnp.where(curv > req_cv * 0.90, w[3] / req_cv, 0.0)
            v_cr = cr_cv * (w_cv_act / (cr_norm * spd * spd2))[:, :, None]
            g_d2c = jnp.cross(v_cr, dc, axis=-1)
            g_dc = jnp.cross(d2c, v_cr, axis=-1) - (3.0 * w_cv_act * curv / spd2)[:, :, None] * dc
            J_cv_n = (g_dc[:, :, :, None] * dB_cv_a.T[None, :, None, :] + g_d2c[:, :, :, None] * d2B_cv_a.T[None, :, None, :]).reshape(5, Pcv, 3 * n_act)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = 1.5 * (spd - mean_spd) / mean_spd
            g_dc_arc = (1.5 / (mean_spd * spd))[:, :, None] * dc
            J_arc_n = (g_dc_arc[:, :, :, None] * dB_cv_a.T[None, :, None, :]).reshape(5, Pcv, 3 * n_act)
            JTJ_cv_blocks = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
            g_cv_cm = (jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None])).reshape(n_cvar)
            JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

            cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
            diff_cp0 = surf_pts - all_cc_flat[idx_cp]
            d_cp = jnp.sqrt(jnp.sum(diff_cp0 * diff_cp0, axis=-1) + 1e-8)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
            g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w[2] / req_cp / d_cp, 0.0)[:, None] * diff_cp0
            g_cp_prim = jnp.sum(R_sym[cp_k] * g_cp_pt[:, None, :], axis=-1)
            B_cp = B_cc_a[:, cp_q].T
            J_cp_cm = (eye5[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, n_cvar)

            coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
            node_q1 = (node_q + 1) % Pcc
            sym_k, prim_j = coil_j // 5, coil_j % 5
            a_seg, b_seg = all_cc[coil_j, node_q], all_cc[coil_j, node_q1]
            ab = b_seg - a_seg
            t_seg = jnp.clip(jnp.sum((c_pts_cc - a_seg) * ab, axis=-1) / (jnp.sum(ab * ab, axis=-1) + 1e-10), 0.0, 1.0)
            seg_pt = (1.0 - t_seg)[:, :, None] * a_seg + t_seg[:, :, None] * b_seg
            diff_cc0 = c_pts_cc - seg_pt
            d_cc = jnp.sqrt(jnp.sum(diff_cc0 * diff_cc0, axis=-1) + 1e-10)
            r_cc = (w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)).reshape(-1)
            g_cc_pt = jnp.where(d_cc < req_cc * 1.12, -w[1] / req_cc / d_cc, 0.0)[:, :, None] * diff_cc0
            J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc_a.T[None, :, None, :])[:, :, None, :, :]
            g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
            B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc_a[:, node_q].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc_a[:, node_q1].transpose(1, 2, 0)
            J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
            J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, n_cvar)

            JTJ_cm = J_cp_cm.T @ J_cp_cm + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(spec_r**2)
            JTJ = J_fe.T @ J_fe
            JTJ = JTJ.at[:n_cvar, :n_cvar].add(JTJ_cm)
            JTJ = JTJ.at[n_cvar:, n_cvar:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
            g_cm = J_cp_cm.T @ r_cp + J_cc_cm.T @ r_cc + g_cv_cm + (spec_r**2) * xs[:n_cvar]
            g = J_fe.T @ r_fe
            g = g.at[:n_cvar].add(g_cm)
            A = JTJ + lam_v * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
            dx = cho_solve(cho_factor(A), -g)
            dx = dx * jnp.minimum(1.0, 1.5 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
            x_try = xs + dx
            c0_val = 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum(r_arc**2) + jnp.sum((spec_r * xs[:n_cvar])**2))
            c1_val = eval_cost(x_try, w)
            acc = c1_val < c0_val
            return (jnp.where(acc, x_try, xs), jnp.where(acc, jnp.maximum(lam_v * 0.5, 1e-3), jnp.minimum(lam_v * 4.0, 10.0)), jnp.where(acc, jnp.minimum(w * 2.2, 600.0), w)), None

        w0 = jnp.array([15.0, 25.0, 20.0, 20.0], dtype=jnp.float32)
        (xf, _, _), _ = jax.lax.scan(lm_step, (x_sub0, jnp.float32(0.03), w0), None, length=K)
        cm_f = full_cm(xf)
        ci_f = xf[n_cvar:] * 1e5
        return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0
    return solve

for M_sub, K in [(3, 8), (4, 8), (4, 12)]:
    fn = make_sub_solver(M_sub, 24, 24, 32, 128, 240, K)
    achieved_cache = {}
    all_scores = []
    for stratum in ("loose", "medium", "tight"):
        eval_datas = eval_local.load_eval_cached("fixed_shape", stratum, 20)
        preds = []
        for d in eval_datas:
            req_arr = np.array([
                d.requirement_metrics.min_normalized_coil_to_coil_distance,
                d.requirement_metrics.min_normalized_coil_to_plasma_distance,
                d.requirement_metrics.max_normalized_coil_curvature,
                d.requirement_metrics.max_normalized_field_error,
            ], dtype=np.float32)
            px, py, pz, cur = fn(jnp.asarray(d.boundary.r_cos, jnp.float32), jnp.asarray(d.boundary.z_sin, jnp.float32), jnp.asarray(req_arr, jnp.float32))
            cs = types.Coilset(coil_x_n=np.asarray(px).tolist(), coil_y_n=np.asarray(py).tolist(), coil_z_n=np.asarray(pz).tolist(), currents=np.asarray(cur).tolist(), n_field_periods=3, is_stellarator_symmetric=True)
            preds.append(d.model_copy(update={"predicted_coilset": cs}))
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        all_scores.extend(bs.per_instance)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    sf, mn = ov["strict_feasibility"], ov["mean"]
    print(f"Subspace M_sub={M_sub} ({5*3*(2*M_sub+1)+5} vars) S=576 P=32 K={K:2d} | strict={sf:.4f} mean={mn:.4f}", flush=True)
