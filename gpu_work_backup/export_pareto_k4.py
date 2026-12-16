import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
import train_distill as td

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k4_best.pkl", "rb") as f:
    ws = pickle.load(f)

p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

def precompute_halfperiod_surf(n_pol, n_tor, n_th=16, n_ze=16, nfp=3):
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

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 16, 16, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=20, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=180, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
P, Pcc, Pcv, S = B_coil.shape[1], B_cc.shape[1], dB_cv.shape[1], cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])
eye5 = jnp.eye(5, dtype=jnp.float32)
mask_cc = jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6

def blocked_cholesky_solve(A, b):
    N = A.shape[0]
    B = 16
    M = ((N + B - 1) // B) * B
    Ap = jnp.eye(M, dtype=A.dtype)
    Ap = Ap.at[:N, :N].set(A)
    bp = jnp.zeros((M,), dtype=b.dtype)
    bp = bp.at[:N].set(b)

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

    def tri_solve_lower_vec(L_bb, rhs):
        y = jnp.zeros_like(rhs)
        for i in range(B):
            acc = rhs[i] - (jnp.dot(L_bb[i, :i], y[:i]) if i > 0 else 0.0)
            y = y.at[i].set(acc / L_bb[i, i])
        return y

    def tri_solve_upper_vec(U_bb, rhs):
        x = jnp.zeros_like(rhs)
        for i in range(B - 1, -1, -1):
            acc = rhs[i] - (jnp.dot(U_bb[i, i+1:], x[i+1:]) if i + 1 < B else 0.0)
            x = x.at[i].set(acc / U_bb[i, i])
        return x

    nb = M // B
    L_full = jnp.zeros((M, M), dtype=A.dtype)

    def body_chol(k, state):
        Am, Lm = state
        start = k * B
        Abb = jax.lax.dynamic_slice(Am, (start, start), (B, B))
        Lbb = chol_small(Abb)
        row_mask = (jnp.arange(M) >= start + B).astype(A.dtype)[:, None]
        panel = jax.lax.dynamic_slice(Am, (0, start), (M, B)) * row_mask
        L_panel = tri_solve_lower_T(Lbb, panel) * row_mask
        Lm = jax.lax.dynamic_update_slice(Lm, L_panel, (0, start))
        Lm = jax.lax.dynamic_update_slice(Lm, Lbb, (start, start))
        Am = Am - L_panel @ L_panel.T
        return (Am, Lm)

    _, L_full = jax.lax.fori_loop(0, nb, body_chol, (Ap, L_full))

    def body_fwd(k, y):
        start = k * B
        Lbb = jax.lax.dynamic_slice(L_full, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(bp, (start,), (B,))
        prev = jax.lax.dynamic_slice(L_full, (start, 0), (B, M)) @ y
        yb = tri_solve_lower_vec(Lbb, rhs - prev)
        return jax.lax.dynamic_update_slice(y, yb, (start,))

    y = jax.lax.fori_loop(0, nb, body_fwd, jnp.zeros((M,), dtype=b.dtype))

    LT = L_full.T
    def body_bwd(k_rev, x):
        k = nb - 1 - k_rev
        start = k * B
        Ubb = jax.lax.dynamic_slice(LT, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(y, (start,), (B,))
        prev = jax.lax.dynamic_slice(LT, (start, 0), (B, M)) @ x
        xb = tri_solve_upper_vec(Ubb, rhs - prev)
        return jax.lax.dynamic_update_slice(x, xb, (start,))

    x = jax.lax.fori_loop(0, nb, body_bwd, jnp.zeros((M,), dtype=b.dtype))
    return x[:N]

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, stats, boundary_r_cos, boundary_z_sin, requirement_metrics, 9, 5, 15)
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1)
    surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(requirement_metrics[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(requirement_metrics[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(requirement_metrics[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(requirement_metrics[3], 1e-3)
    x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)
    x0_i_mean = jnp.mean(x[225:])

    weights = jnp.array([30.0, 50.0, 35.0, 40.0], dtype=jnp.float32)
    lams = [0.25, 0.12, 0.08, 0.05]

    for lam_v in lams:
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5

        # c_pts_cc via flat matmul
        c_pts_cc = jnp.matmul(cm, B_cc).transpose(0, 2, 1)  # (5, Pcc, 3)
        all_cc = (R_sym @ c_pts_cc.reshape(5 * Pcc, 3).T).transpose(0, 2, 1).reshape(30, Pcc, 3)
        diff_idx = c_pts_cc[:, :, None, None, :] - all_cc[None, None, :, :, :]
        idx_cc = jnp.argmin((jnp.sum(diff_idx * diff_idx, axis=-1) + mask_cc).reshape(5, Pcc, 30 * Pcc), axis=-1)
        idx_cp = jnp.argmin(jnp.sum((surf_pts[:, None, :] - all_cc.reshape(-1, 3)[None, :, :])**2, axis=-1), axis=-1)

        # 1. fe (flat matmuls)
        c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)
        dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt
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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + weights[0] * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + weights[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0)
        u = ((surf_n * inv_B[:, None]) - ((Bn * inv_B / B2)[:, None] * B)) * dr_dfe[:, None]
        ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
        J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
        g_dl = jnp.cross(diff, u[:, None, :]) * ww
        g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
        g_p_k = g_pts.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        g_d_k = g_dl.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        g_c0 = jnp.sum(jnp.matmul(R_sym_T, g_p_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)
        g_dc0 = (jnp.sum(jnp.matmul(R_sym_T, g_d_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)) * dt
        J_cm_fe = (g_c0 @ B_coil.T + g_dc0 @ dB_coil.T).reshape(S, 225)
        J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

        # 2. cc
        coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
        sym_k, prim_j = coil_j // 5, coil_j % 5
        diff_cc0 = c_pts_cc - all_cc[coil_j, node_q]
        d_cc = jnp.sqrt(jnp.sum(diff_cc0 * diff_cc0, axis=-1) + 1e-10)
        cc_v = jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
        r_cc = (weights[1] * cc_v).reshape(-1)
        g_cc_pt = jnp.where(d_cc < req_cc * 1.12, -weights[1] / req_cc / d_cc, 0.0)[:, :, None] * diff_cc0
        J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
        g_cc_prim = jnp.einsum("npdc,npc->npd", R_sym[sym_k], -g_cc_pt)
        B_q = B_cc[:, node_q].transpose(1, 2, 0)
        J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q[:, :, None, None, :])
        J_cc = jnp.concatenate([(J_cc_i + J_cc_j).reshape(5 * Pcc, 225), jnp.zeros((5 * Pcc, 5), jnp.float32)], axis=-1)

        # 3. cp
        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc.reshape(-1, 3)[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0 * diff_cp0, axis=-1) + 1e-8)
        cp_v = jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        r_cp = weights[2] * cp_v
        g_cp_pt = jnp.where(d_cp < req_cp * 1.07, weights[2] / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.einsum("sdc,sc->sd", R_sym[cp_k], g_cp_pt)
        B_cp = B_cc[:, cp_q].T
        J_cp = jnp.concatenate([(eye5[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225), jnp.zeros((S, 5), jnp.float32)], axis=-1)

        # 4. curv
        dc = jnp.matmul(cm, dB_cv).transpose(0, 2, 1)
        d2c = jnp.matmul(cm, d2B_cv).transpose(0, 2, 1)
        spd2 = jnp.sum(dc * dc, axis=-1) + 1e-8
        spd = jnp.sqrt(spd2)
        cr_cv = jnp.cross(dc, d2c, axis=-1)
        cr_norm = jnp.sqrt(jnp.sum(cr_cv * cr_cv, axis=-1) + 1e-10)
        curv = cr_norm / (spd * spd2)
        cv_v = jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        r_cv = (weights[3] * cv_v).reshape(-1)
        w_cv_act = jnp.where(curv > req_cv * 0.90, weights[3] / req_cv, 0.0)
        v_cr = cr_cv * (w_cv_act / (cr_norm * spd * spd2))[:, :, None]
        g_d2c = jnp.cross(v_cr, dc, axis=-1)
        g_dc = jnp.cross(d2c, v_cr, axis=-1) - (3.0 * w_cv_act * curv / spd2)[:, :, None] * dc
        J_cv_block = eye5[:, None, :, None, None] * (
            g_dc[:, :, None, :, None] * dB_cv.T[None, :, None, None, :]
            + g_d2c[:, :, None, :, None] * d2B_cv.T[None, :, None, None, :]
        )
        J_cv = jnp.concatenate([J_cv_block.reshape(5 * Pcv, 225), jnp.zeros((5 * Pcv, 5), jnp.float32)], axis=-1)

        r_all = jnp.concatenate([r_fe, r_cc, r_cp, r_cv])
        J_all = jnp.concatenate([J_fe, J_cc, J_cp, J_cv], axis=0)
        JTJ = J_all.T @ J_all + jnp.diag(jnp.concatenate([spec_r**2, jnp.full((5,), 0.04, jnp.float32)]))
        r_sm = spec_r * x[:225]
        r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
        g = J_all.T @ r_all + jnp.concatenate([spec_r * r_sm, jnp.full((5,), 0.2 * r_i, jnp.float32)])
        A = JTJ + jnp.float32(lam_v) * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
        dx = blocked_cholesky_solve(A, -g)
        dx = dx * jnp.minimum(1.0, 0.40 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        x = x + dx

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

