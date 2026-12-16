import os, pickle, time
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax, jax.numpy as jnp
import jax2onnx, onnx
from pathlib import Path
import train_step4_v3_nedo as base
import train_distill as td
from coilstellaration import coilset_utils, data_utils, desc_utils, metrics_utils_v2, types
from coilstellaration.benchmark import scoring, scoring_types
from leaderboard.src.backend import config, onnx_model

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    w = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=20, n_ze=20, nfp=3):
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

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 20, 20, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=200, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0]), jnp.asarray(bases_bs[1])
B_cc = jnp.asarray(bases_cc[0])
dB_cv, d2B_cv = jnp.asarray(bases_cv[1]), jnp.asarray(bases_cv[2])
P, Pcc, Pcv, S = B_coil.shape[1], B_cc.shape[1], dB_cv.shape[1], cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])

def cg_solve(A, b):
    inv_D = 1.0 / (jnp.diag(A) + 1e-6)
    x = jnp.zeros_like(b)
    r = b
    z = inv_D * r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(18):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = inv_D * r
        rz_n = jnp.dot(r, z)
        p = z + (rz_n / (rz + 1e-12)) * p
        rz = rz_n
    return x

def fast_solve_one(b_rcos, b_zsin, reqs):
    c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(w["p_init"], w["stats"], b_rcos, b_zsin, reqs, 9, 5, 15)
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
        cc_v = jax.nn.relu((req_cc * 1.08 - d_cc) / req_cc)
        d_cp = jnp.sqrt(jnp.sum((surf_pts - all_cc.reshape(-1, 3)[idx_cp])**2, axis=-1) + 1e-8)
        cp_v = jax.nn.relu((req_cp * 1.06 - d_cp) / req_cp)
        dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
        d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
        spd = jnp.sqrt(jnp.sum(dc**2, axis=-1) + 1e-8)
        curv = jnp.sqrt(jnp.sum(jnp.cross(dc, d2c, axis=-1)**2, axis=-1) + 1e-10) / (spd**3)
        cv_v = jax.nn.relu((curv - req_cv * 0.91) / req_cv)
        c0 = jnp.einsum("ncm,mp->npc", cm, B_coil)
        dc0 = jnp.einsum("ncm,mp->npc", cm, dB_coil) * dt
        all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(-1, 3)
        all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(-1, 3)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
        diff = surf_pts[:, None, :] - all_pts[None, :, :]
        d2 = jnp.sum(diff**2, axis=-1) + 1e-8
        B = jnp.sum(jnp.cross(all_dl[None, :, :], diff) * (all_I[None, :, None] / (d2 * jnp.sqrt(d2))[:, :, None]), axis=1)
        fe = jnp.sum(B * surf_n, axis=-1) / jnp.sqrt(jnp.sum(B**2, axis=-1) + 1e-8)
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.64) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        r_sm = spec_r * x[:225]
        r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
        cost = 0.5 * (jnp.sum(r_fe**2) + jnp.sum((w_cc * cc_v)**2) + jnp.sum((w_cp * cp_v)**2) + jnp.sum((w_cv * cv_v)**2) + jnp.sum(r_sm**2) + r_i**2)
        return cost, (jnp.max(jnp.abs(fe) / req_fe - 0.64), jnp.max(cc_v), jnp.max(cp_v), jnp.max(cv_v))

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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.64) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + w_fe * jnp.where(jnp.abs(fe) > req_fe * 0.64, 1.0 / req_fe, 0.0)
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
            def f(p_, prev_, q_, nxt_):
                def s1(a, b):
                    ab = b - a
                    t = jnp.clip(jnp.sum((p_ - a) * ab) / (jnp.sum(ab**2) + 1e-10), 0.0, 1.0)
                    d = jnp.sqrt(jnp.sum((p_ - (a + t * ab))**2) + 1e-10)
                    return w_cc * jax.nn.relu((req_cc * 1.08 - d) / req_cc)
                return jnp.maximum(s1(prev_, q_), s1(q_, nxt_))
            return jax.value_and_grad(f, argnums=(0, 1, 2, 3))(p, prev, q, nxt)
        r_cc, (gp, gprev, gq, gnxt) = jax.vmap(jax.vmap(cc_both))(c_pts_cc, pt_prev, pt_q, pt_next)
        J_cc_i = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * jnp.einsum("npc,mp->npcm", gp, B_cc)[:, :, None, :, :]
        oh_j = jnp.eye(5, dtype=jnp.float32)[prim_j][:, :, :, None, None]
        R_k = R_sym[sym_k]
        B_prev, B_q, B_nxt = B_cc[:, (node_q - 1) % Pcc].transpose(1, 2, 0), B_cc[:, node_q].transpose(1, 2, 0), B_cc[:, (node_q + 1) % Pcc].transpose(1, 2, 0)
        J_cc_j = oh_j * (
            jnp.einsum("npdc,npc->npd", R_k, gprev)[:, :, None, :, None] * B_prev[:, :, None, None, :]
            + jnp.einsum("npdc,npc->npd", R_k, gq)[:, :, None, :, None] * B_q[:, :, None, None, :]
            + jnp.einsum("npdc,npc->npd", R_k, gnxt)[:, :, None, :, None] * B_nxt[:, :, None, None, :]
        )
        J_cc = jnp.concatenate([(J_cc_i + J_cc_j).reshape(5 * Pcc, 225), jnp.zeros((5 * Pcc, 5), jnp.float32)], axis=-1)

        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc.reshape(-1, 3)[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0**2, axis=-1) + 1e-8)
        r_cp = w_cp * jax.nn.relu((req_cp * 1.06 - d_cp) / req_cp)
        g_cp_pt = jnp.where(d_cp < req_cp * 1.06, w_cp / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.einsum("sdc,sc->sd", R_sym[cp_k], g_cp_pt)
        B_cp = B_cc[:, cp_q].T
        J_cp = jnp.concatenate([(jnp.eye(5, dtype=jnp.float32)[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225), jnp.zeros((S, 5), jnp.float32)], axis=-1)

        dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
        d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
        def cv_pt(dc1, d2c1):
            spd = jnp.sqrt(jnp.sum(dc1**2) + 1e-8)
            curv = jnp.sqrt(jnp.sum(jnp.cross(dc1, d2c1)**2) + 1e-10) / (spd**3)
            return w_cv * jax.nn.relu((curv - req_cv * 0.91) / req_cv)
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

    x = x0
    weights = jnp.array([25.0, 40.0, 30.0, 30.0], dtype=jnp.float32)
    lam = jnp.float32(0.1)
    for _ in range(6):
        idx = jax.lax.stop_gradient(find_idx(x))
        cost, JTJ, g = build_jtj_and_g(x, idx, weights)
        A = JTJ + lam * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg)
        dx = cg_solve(A, -g)
        dx = dx * jnp.minimum(1.0, 0.50 / jnp.sqrt(jnp.sum(dx**2) + 1e-12))
        x_try = x + dx
        idx_try = jax.lax.stop_gradient(find_idx(x_try))
        cost_try, (m_fe, m_cc, m_cp, m_cv) = cost_only(x_try, idx_try, weights)
        acc = cost_try < cost
        x = jnp.where(acc, x_try, x)
        lam = jnp.where(acc, jnp.maximum(lam * 0.3, 1e-3), jnp.minimum(lam * 3.0, 1e4))
        weights = jnp.array([
            jnp.where(m_fe > 0.03, jnp.minimum(weights[0]*2.0, 400.0), weights[0]),
            jnp.where(m_cc > 0.015, jnp.minimum(weights[1]*2.0, 400.0), weights[1]),
            jnp.where(m_cp > 0.015, jnp.minimum(weights[2]*2.0, 400.0), weights[2]),
            jnp.where(m_cv > 0.015, jnp.minimum(weights[3]*2.0, 400.0), weights[3]),
        ], dtype=jnp.float32)

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

if __name__ == "__main__":
    jit_lm = jax.jit(fast_solve_one)
    with open("/home/noe/coilstellaration-work/eval_cache/fixed_shape_loose_n20.pkl", "rb") as f:
        ev0 = pickle.load(f)[0]
    rq0 = jnp.array([ev0.requirement_metrics.min_normalized_coil_to_coil_distance, ev0.requirement_metrics.min_normalized_coil_to_plasma_distance, ev0.requirement_metrics.max_normalized_coil_curvature, ev0.requirement_metrics.max_normalized_field_error], jnp.float32)
    _ = jit_lm(jnp.asarray(ev0.boundary.r_cos, jnp.float32), jnp.asarray(ev0.boundary.z_sin, jnp.float32), rq0)

    all_scores, times = [], []
    for stratum in ("loose", "medium", "tight"):
        with open(f"/home/noe/coilstellaration-work/eval_cache/fixed_shape_{stratum}_n20.pkl", "rb") as f:
            evals = pickle.load(f)
        str_scores = []
        for ev in evals:
            b_rc = jnp.asarray(ev.boundary.r_cos, jnp.float32)
            b_zs = jnp.asarray(ev.boundary.z_sin, jnp.float32)
            rq = jnp.array([ev.requirement_metrics.min_normalized_coil_to_coil_distance, ev.requirement_metrics.min_normalized_coil_to_plasma_distance, ev.requirement_metrics.max_normalized_coil_curvature, ev.requirement_metrics.max_normalized_field_error], jnp.float32)
            t0 = time.perf_counter()
            x1, y1, z1, i1 = jit_lm(b_rc, b_zs, rq)
            jax.block_until_ready(x1)
            times.append(time.perf_counter() - t0)
            cs = types.Coilset(coil_x_n=np.asarray(x1), coil_y_n=np.asarray(y1), coil_z_n=np.asarray(z1), currents=np.asarray(i1), n_field_periods=3, is_stellarator_symmetric=True)
            eq = desc_utils.desc_equilibrium_to_desc_object(ev.desc_equilibrium)
            ach = data_utils.metrics_to_requirement_metrics(metrics_utils_v2.evaluate_coilset_metrics(eq=eq, coilset=coilset_utils.coilstellaration_to_desc(cs, check_intersection=False), subset_metrics=True))
            str_scores.append(scoring.score_eval_data(ev, ach, config.SCORING_SETTINGS))
        summ = scoring.aggregate_instances(str_scores, config.SCORING_SETTINGS)
        sf, mn = summ["strict_feasibility"], summ["mean"]
        print(f"[fixed_shape/{stratum}] strict={sf:.4f} mean={mn:.4f} jax_time={np.mean(times[-20:])*1000:.1f}ms", flush=True)
        all_scores.extend(str_scores)

    overall = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    osf, omn = overall["strict_feasibility"], overall["mean"]
    print(f"OVERALL (n=60): strict={osf:.4f} mean={omn:.4f} jax_time={np.mean(times)*1000:.1f}ms")
    for fld in scoring_types.REQUIREMENT_METRIC_DIRECTIONS:
        viols = [s.metric_scores.violations[fld] for s in all_scores]
        print(f"  {fld:44s} | pass={np.mean([v<=1e-3 for v in viols]):.3f} | med_viol={np.median(viols):.4f}")

    def infer_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        x, y, z, curr = fast_solve_one(boundary_r_cos[0], boundary_z_sin[0], requirement_metrics[0])
        return x[None, ...], y[None, ...], z[None, ...], curr[None, ...]
    specs = [jax.ShapeDtypeStruct((1, 5, 9), jnp.float32), jax.ShapeDtypeStruct((1, 5, 9), jnp.float32), jax.ShapeDtypeStruct((1, 4), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((1,), jnp.int32)]
    model = jax2onnx.to_onnx(infer_fn, specs, input_names=["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"], output_names=["coil_x_n", "coil_y_n", "coil_z_n", "currents"], opset=20)
    meta = model.metadata_props.add(); meta.key = "supported_tracks"; meta.value = "fixed_shape"
    out_path = Path.home() / "coilstellaration-work" / "pareto_k6.onnx"
    onnx.save(model, str(out_path))
    m = onnx_model.OnnxModel(str(out_path))
    feed = {"boundary_r_cos": np.asarray(ev0.boundary.r_cos, np.float32)[None, ...], "boundary_z_sin": np.asarray(ev0.boundary.z_sin, np.float32)[None, ...], "requirement_metrics": np.asarray(rq0, np.float32)[None, ...], "n_field_periods": np.array([3], np.int32), "n_coils_per_half_period": np.array([5], np.int32)}
    _ = m.session.run(None, feed)
    t1 = time.perf_counter()
    for _ in range(5): _ = m.session.run(None, feed)
    print(f"ORT CPU K=6 time: {(time.perf_counter()-t1)/5*1000:.1f}ms | params={onnx_model.count_parameters(str(out_path))}")
