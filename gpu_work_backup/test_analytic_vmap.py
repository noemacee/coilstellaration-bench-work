import os, pickle, time
import numpy as np
import jax, jax.numpy as jnp
from pathlib import Path
import train_step4_v3_nedo as base

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "step4_v3_weights.pkl", "rb") as f:
    w = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=36, n_ze=36, nfp=3):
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
    return [jnp.asarray(x) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]

R_list, s_list = [], []
for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0))
s_sym = jnp.asarray(np.array(s_list, np.float32))

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 36, 36, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=64, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=400, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0]), jnp.asarray(bases_bs[1])
B_cc = jnp.asarray(bases_cc[0])
dB_cv, d2B_cv = jnp.asarray(bases_cv[1]), jnp.asarray(bases_cv[2])
P, Pcc, Pcv, S = B_coil.shape[1], B_cc.shape[1], dB_cv.shape[1], cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])

def pure_cholesky_solve(A, b):
    N = A.shape[0]
    L = jnp.zeros_like(A)
    def col_body(j, L):
        s = jnp.sum(L[j, :]**2)
        Ljj = jnp.sqrt(jnp.maximum(A[j, j] - s, 1e-12))
        L = L.at[j, j].set(Ljj)
        col = (A[:, j] - L @ L[j, :]) / Ljj
        col_upd = jnp.where(jnp.arange(N) > j, col, L[:, j])
        return L.at[:, j].set(col_upd)
    L = jax.lax.fori_loop(0, N, col_body, L)
    def fwd_body(i, y):
        return y.at[i].set((b[i] - jnp.dot(L[i, :], y)) / L[i, i])
    y = jax.lax.fori_loop(0, N, fwd_body, jnp.zeros_like(b))
    def bwd_body(k, x):
        i = N - 1 - k
        return x.at[i].set((y[i] - jnp.dot(L[:, i], x)) / L[i, i])
    return jax.lax.fori_loop(0, N, bwd_body, jnp.zeros_like(b))

def analytic_lm_solve_one(b_rcos, b_zsin, reqs):
    c_modes, curr, R0, rc_n, zs_n, _ = base.forward_warmstart(w["p_init"], w["stats"], b_rcos, b_zsin, reqs, 9, 5, 15)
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
    x0 = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)
    x0_i_mean = jnp.mean(x0[225:])

    def find_idx(x):
        cm = x[:225].reshape(5, 3, 15)
        c_pts = jnp.einsum("ncm,mp->npc", cm, B_cc)
        all_cc = jnp.einsum("kdc,npc->knpd", R_sym, c_pts).reshape(30, Pcc, 3)
        diff = c_pts[:, :, None, None, :] - all_cc[None, None, :, :, :]
        mask = jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6
        idx_cc = jnp.argmin((jnp.sum(diff**2, axis=-1) + mask).reshape(5, Pcc, 30 * Pcc), axis=-1)
        all_flat = all_cc.reshape(-1, 3)
        idx_cp = jnp.argmin(jnp.sum((surf_pts[:, None, :] - all_flat[None, :, :])**2, axis=-1), axis=-1)
        return idx_cc, idx_cp

    def cost_only(x, idx, weights):
        idx_cc, idx_cp = idx
        w_fe, w_cc, w_cp, w_cv = weights
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5
        c_pts_cc = jnp.einsum("ncm,mp->npc", cm, B_cc)
        all_cc = jnp.einsum("kdc,npc->knpd", R_sym, c_pts_cc).reshape(30, Pcc, 3)
        coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
        pt_q, pt_prev, pt_next = all_cc[coil_j, node_q], all_cc[coil_j, (node_q - 1) % Pcc], all_cc[coil_j, (node_q + 1) % Pcc]
        def pt_seg(p, a, b):
            ab = b - a
            t = jnp.clip(jnp.sum((p - a) * ab, axis=-1) / (jnp.sum(ab**2, axis=-1) + 1e-10), 0.0, 1.0)
            return jnp.sqrt(jnp.sum((p - (a + t[..., None] * ab))**2, axis=-1) + 1e-10)
        d_cc = jnp.minimum(pt_seg(c_pts_cc, pt_prev, pt_q), pt_seg(c_pts_cc, pt_q, pt_next))
        cc_v = jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
        d_cp = jnp.sqrt(jnp.sum((surf_pts - all_cc.reshape(-1, 3)[idx_cp])**2, axis=-1) + 1e-8)
        cp_v = jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
        d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
        spd = jnp.sqrt(jnp.sum(dc**2, axis=-1) + 1e-8)
        curv = jnp.sqrt(jnp.sum(jnp.cross(dc, d2c, axis=-1)**2, axis=-1) + 1e-10) / (spd**3)
        cv_v = jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        c0 = jnp.einsum("ncm,mp->npc", cm, B_coil)
        dc0 = jnp.einsum("ncm,mp->npc", cm, dB_coil) * dt
        all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(-1, 3)
        all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(-1, 3)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
        diff = surf_pts[:, None, :] - all_pts[None, :, :]
        d2 = jnp.sum(diff**2, axis=-1) + 1e-8
        B = jnp.sum(jnp.cross(all_dl[None, :, :], diff) * (all_I[None, :, None] / (d2 * jnp.sqrt(d2))[:, :, None]), axis=1)
        fe = jnp.sum(B * surf_n, axis=-1) / jnp.sqrt(jnp.sum(B**2, axis=-1) + 1e-8)
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.66) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        r_sm = spec_r * x[:225]
        r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
        cost = 0.5 * (jnp.sum(r_fe**2) + jnp.sum((w_cc * cc_v)**2) + jnp.sum((w_cp * cp_v)**2) + jnp.sum((w_cv * cv_v)**2) + jnp.sum(r_sm**2) + r_i**2)
        return cost, (jnp.max(jnp.abs(fe) / req_fe - 0.66), jnp.max(cc_v), jnp.max(cp_v), jnp.max(cv_v))

    def build_jtj_and_g(x, idx, weights):
        idx_cc, idx_cp = idx
        w_fe, w_cc, w_cp, w_cv = weights
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5

        c0 = jnp.einsum("ncm,mp->npc", cm, B_coil)
        dc0 = jnp.einsum("ncm,mp->npc", cm, dB_coil) * dt
        all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(-1, 3)
        all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(-1, 3)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
        diff = surf_pts[:, None, :] - all_pts[None, :, :]
        d2 = jnp.sum(diff**2, axis=-1) + 1e-8
        inv_r3 = 1.0 / (d2 * jnp.sqrt(d2))
        cr = jnp.cross(all_dl[None, :, :], diff)
        ww = all_I[None, :, None] * inv_r3[:, :, None]
        B = jnp.sum(cr * ww, axis=1)
        B2 = jnp.sum(B**2, axis=-1) + 1e-8
        Bmag = jnp.sqrt(B2)
        Bn = jnp.sum(B * surf_n, axis=-1)
        fe = Bn / Bmag
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.66) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + w_fe * jnp.where(jnp.abs(fe) > req_fe * 0.66, 1.0 / req_fe, 0.0)
        u = ((surf_n / Bmag[:, None]) - (Bn / (Bmag * B2))[:, None] * B) * dr_dfe[:, None]
        ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
        J_ci_fe = jnp.einsum("sknp,k->sn", (ucr * inv_r3).reshape(S, 6, 5, P), s_sym) * 1e5
        g_dl = jnp.cross(diff, u[:, None, :]) * ww
        g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
        g_c0 = jnp.einsum("sknpd,kdc->snpc", g_pts.reshape(S, 6, 5, P, 3), R_sym)
        g_dc0 = jnp.einsum("sknpd,kdc->snpc", g_dl.reshape(S, 6, 5, P, 3), R_sym) * dt
        J_cm_fe = (jnp.einsum("snpc,mp->sncm", g_c0, B_coil) + jnp.einsum("snpc,mp->sncm", g_dc0, dB_coil)).reshape(S, 225)
        J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

        c_pts_cc = jnp.einsum("ncm,mp->npc", cm, B_cc)
        all_cc = jnp.einsum("kdc,npc->knpd", R_sym, c_pts_cc).reshape(30, Pcc, 3)
        coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
        sym_k, prim_j = coil_j // 5, coil_j % 5
        pt_q, pt_prev, pt_next = all_cc[coil_j, node_q], all_cc[coil_j, (node_q - 1) % Pcc], all_cc[coil_j, (node_q + 1) % Pcc]
        def cc_both(p, prev, q, nxt):
            def f1(a, b):
                ab = b - a
                t = jnp.clip(jnp.sum((p - a) * ab) / (jnp.sum(ab**2) + 1e-10), 0.0, 1.0)
                d = jnp.sqrt(jnp.sum((p - (a + t * ab))**2) + 1e-10)
                return w_cc * jax.nn.relu((req_cc * 1.12 - d) / req_cc)
            def f(p_, prev_, q_, nxt_):
                def s1(a, b):
                    ab = b - a
                    t = jnp.clip(jnp.sum((p_ - a) * ab) / (jnp.sum(ab**2) + 1e-10), 0.0, 1.0)
                    d = jnp.sqrt(jnp.sum((p_ - (a + t * ab))**2) + 1e-10)
                    return w_cc * jax.nn.relu((req_cc * 1.12 - d) / req_cc)
                return jnp.maximum(s1(prev_, q_), s1(q_, nxt_))
            return jax.value_and_grad(f, argnums=(0, 1, 2, 3))(p, prev, q, nxt)
        r_cc, (gp, gprev, gq, gnxt) = jax.vmap(jax.vmap(cc_both))(c_pts_cc, pt_prev, pt_q, pt_next)
        J_cc_i = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * jnp.einsum("npc,mp->npcm", gp, B_cc)[:, :, None, :, :]
        oh_j = jax.nn.one_hot(prim_j, 5)[:, :, :, None, None]
        R_k = R_sym[sym_k]
        B_prev = B_cc[:, (node_q - 1) % Pcc].transpose(1, 2, 0)
        B_q = B_cc[:, node_q].transpose(1, 2, 0)
        B_nxt = B_cc[:, (node_q + 1) % Pcc].transpose(1, 2, 0)
        J_cc_j = oh_j * (
            jnp.einsum("npdc,npc->npd", R_k, gprev)[:, :, None, :, None] * B_prev[:, :, None, None, :]
            + jnp.einsum("npdc,npc->npd", R_k, gq)[:, :, None, :, None] * B_q[:, :, None, None, :]
            + jnp.einsum("npdc,npc->npd", R_k, gnxt)[:, :, None, :, None] * B_nxt[:, :, None, None, :]
        )
        J_cc = jnp.concatenate([(J_cc_i + J_cc_j).reshape(5 * Pcc, 225), jnp.zeros((5 * Pcc, 5), jnp.float32)], axis=-1)

        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc.reshape(-1, 3)[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0**2, axis=-1) + 1e-8)
        r_cp = w_cp * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w_cp / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.einsum("sdc,sc->sd", R_sym[cp_k], g_cp_pt)
        B_cp = B_cc[:, cp_q].T
        J_cp = jnp.concatenate([(jax.nn.one_hot(cp_j, 5)[:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225), jnp.zeros((S, 5), jnp.float32)], axis=-1)

        dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
        d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
        def cv_pt(dc1, d2c1):
            spd = jnp.sqrt(jnp.sum(dc1**2) + 1e-8)
            curv = jnp.sqrt(jnp.sum(jnp.cross(dc1, d2c1)**2) + 1e-10) / (spd**3)
            return w_cv * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        r_cv, (g_dc, g_d2c) = jax.vmap(jax.vmap(jax.value_and_grad(cv_pt, argnums=(0, 1))))(dc, d2c)
        J_cv_block = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * (
            g_dc[:, :, None, :, None] * dB_cv.T[None, :, None, None, :]
            + g_d2c[:, :, None, :, None] * d2B_cv.T[None, :, None, None, :]
        )
        J_cv = jnp.concatenate([J_cv_block.reshape(5 * Pcv, 225), jnp.zeros((5 * Pcv, 5), jnp.float32)], axis=-1)

        r_all = jnp.concatenate([r_fe, r_cc.reshape(-1), r_cp, r_cv.reshape(-1)])
        J_all = jnp.concatenate([J_fe, J_cc, J_cp, J_cv], axis=0)
        JTJ = J_all.T @ J_all + jnp.diag(jnp.concatenate([spec_r**2, jnp.full((5,), 0.04, jnp.float32)]))
        r_sm = spec_r * x[:225]
        r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
        g = J_all.T @ r_all + jnp.concatenate([spec_r * r_sm, jnp.full((5,), 0.2 * r_i, jnp.float32)])
        cost = 0.5 * (jnp.sum(r_all**2) + jnp.sum(r_sm**2) + r_i**2)
        return cost, JTJ, g

    def outer_body(carry, _):
        x, weights = carry
        def lm_body(lm_carry, _):
            xk, lam = lm_carry
            idx = jax.lax.stop_gradient(find_idx(xk))
            cost, JTJ, g = build_jtj_and_g(xk, idx, weights)
            A = JTJ + lam * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg)
            dx = pure_cholesky_solve(A, -g)
            dx = dx * jnp.minimum(1.0, 0.40 / jnp.sqrt(jnp.sum(dx**2) + 1e-12))
            x_try = xk + dx
            idx_try = jax.lax.stop_gradient(find_idx(x_try))
            cost_try, _ = cost_only(x_try, idx_try, weights)
            acc = cost_try < cost
            return (jnp.where(acc, x_try, xk).astype(jnp.float32), jnp.where(acc, jnp.maximum(lam * 0.3, 1e-4), jnp.minimum(lam * 3.0, 1e4)).astype(jnp.float32)), None

        (x, _), _ = jax.lax.scan(lm_body, (x, jnp.float32(0.1)), None, length=8)
        _, (m_fe, m_cc, m_cp, m_cv) = cost_only(x, find_idx(x), jnp.ones((4,), jnp.float32))
        weights_next = jnp.array([
            jnp.where(m_fe > 0.03, jnp.minimum(weights[0]*2.5, 800.0), weights[0]),
            jnp.where(m_cc > 0.015, jnp.minimum(weights[1]*2.5, 800.0), weights[1]),
            jnp.where(m_cp > 0.015, jnp.minimum(weights[2]*2.5, 800.0), weights[2]),
            jnp.where(m_cv > 0.015, jnp.minimum(weights[3]*2.5, 800.0), weights[3]),
        ], dtype=jnp.float32)
        return (x, weights_next), None

    weights0 = jnp.array([10.0, 20.0, 15.0, 15.0], dtype=jnp.float32)
    (x, _), _ = jax.lax.scan(outer_body, (x0, weights0), None, length=10)
    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

if __name__ == "__main__":
    print("Devices:", jax.devices())
    train, _ = base.load_data()
    solve_vmap = jax.jit(jax.vmap(analytic_lm_solve_one))
    B = 16
    b_rc = jnp.asarray(train["boundary_r_cos"][:B], jnp.float32)
    b_zs = jnp.asarray(train["boundary_z_sin"][:B], jnp.float32)
    rq = jnp.asarray(train["reqs"][:B], jnp.float32)
    t0 = time.time()
    x, y, z, i = solve_vmap(b_rc, b_zs, rq)
    jax.block_until_ready(x)
    print(f"Compile + batch 64: {time.time()-t0:.2f}s")
    t1 = time.time()
    x, y, z, i = solve_vmap(b_rc, b_zs, rq)
    jax.block_until_ready(x)
    print(f"Run batch 64: {time.time()-t1:.2f}s ({(time.time()-t1)/B*1000:.2f}ms/sample)")
