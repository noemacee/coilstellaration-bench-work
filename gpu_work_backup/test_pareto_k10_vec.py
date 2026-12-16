import os, pickle, time
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
import jax2onnx, onnx
from pathlib import Path
import train_step4_v3_nedo as base
import train_distill as td

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    w = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=24, n_ze=24, nfp=3):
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
s_sym = jnp.asarray(np.array(s_list, np.float32), jnp.float32)

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 24, 24, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=112, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=240, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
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
        diff_cc0 = c_pts_cc - all_cc[coil_j, node_q]
        d_cc = jnp.sqrt(jnp.sum(diff_cc0**2, axis=-1) + 1e-10)
        cc_v = jax.nn.relu((req_cc * 1.10 - d_cc) / req_cc)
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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        r_sm = spec_r * x[:225]
        r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
        cost = 0.5 * (jnp.sum(r_fe**2) + jnp.sum((w_cc * cc_v)**2) + jnp.sum((w_cp * cp_v)**2) + jnp.sum((w_cv * cv_v)**2) + jnp.sum(r_sm**2) + r_i**2)
        return cost, (jnp.max(fe_v), jnp.max(cc_v), jnp.max(cp_v), jnp.max(cv_v))

    def step_fn(carry, _):
        x, weights, lam = carry
        idx_cc, idx_cp = jax.lax.stop_gradient(find_idx(x))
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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + w_fe * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0)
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
        diff_cc0 = c_pts_cc - all_cc[coil_j, node_q]
        d_cc = jnp.sqrt(jnp.sum(diff_cc0**2, axis=-1) + 1e-10)
        cc_v = jax.nn.relu((req_cc * 1.10 - d_cc) / req_cc)
        r_cc = (w_cc * cc_v).reshape(-1)
        g_cc_pt = jnp.where(d_cc < req_cc * 1.10, -w_cc / req_cc / d_cc, 0.0)[:, :, None] * diff_cc0
        J_cc_i = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * jnp.einsum("npc,mp->npcm", g_cc_pt, B_cc)[:, :, None, :, :]
        g_cc_prim = jnp.einsum("npdc,npc->npd", R_sym[sym_k], -g_cc_pt)
        B_q = B_cc[:, node_q].transpose(1, 2, 0)
        J_cc_j = jnp.eye(5, dtype=jnp.float32)[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q[:, :, None, None, :])
        J_cc = jnp.concatenate([(J_cc_i + J_cc_j).reshape(5 * Pcc, 225), jnp.zeros((5 * Pcc, 5), jnp.float32)], axis=-1)

        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc.reshape(-1, 3)[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0**2, axis=-1) + 1e-8)
        cp_v = jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        r_cp = w_cp * cp_v
        g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w_cp / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.einsum("sdc,sc->sd", R_sym[cp_k], g_cp_pt)
        B_cp = B_cc[:, cp_q].T
        J_cp = jnp.concatenate([(jnp.eye(5, dtype=jnp.float32)[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225), jnp.zeros((S, 5), jnp.float32)], axis=-1)

        dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
        d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
        spd2 = jnp.sum(dc**2, axis=-1) + 1e-8
        spd = jnp.sqrt(spd2)
        cr_cv = jnp.cross(dc, d2c, axis=-1)
        cr_norm = jnp.sqrt(jnp.sum(cr_cv**2, axis=-1) + 1e-10)
        curv = cr_norm / (spd * spd2)
        cv_v = jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        r_cv = (w_cv * cv_v).reshape(-1)
        w_cv_act = jnp.where(curv > req_cv * 0.90, w_cv / req_cv, 0.0)
        v_cr = cr_cv * (w_cv_act / (cr_norm * spd * spd2))[:, :, None]
        g_d2c = jnp.cross(v_cr, dc, axis=-1)
        g_dc = jnp.cross(d2c, v_cr, axis=-1) - (3.0 * w_cv_act * curv / spd2)[:, :, None] * dc
        J_cv_block = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * (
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
        cost = 0.5 * (jnp.sum(r_all**2) + jnp.sum(r_sm**2) + r_i**2)
        A = JTJ + lam * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg)
        dx = pure_cholesky_solve(A, -g)
        dx = dx * jnp.minimum(1.0, 0.45 / jnp.sqrt(jnp.sum(dx**2) + 1e-12))
        x_try = (x + dx).astype(jnp.float32)
        idx_try = jax.lax.stop_gradient(find_idx(x_try))
        cost_try, (m_fe, m_cc, m_cp, m_cv) = cost_only(x_try, idx_try, weights)
        acc = cost_try < cost
        x_next = jnp.where(acc, x_try, x).astype(jnp.float32)
        lam_next = jnp.where(acc, jnp.maximum(lam * 0.3, 1e-4), jnp.minimum(lam * 3.0, 1e4)).astype(jnp.float32)
        weights_next = jnp.array([
            jnp.where(m_fe > 0.03, jnp.minimum(weights[0]*1.5, 500.0), weights[0]),
            jnp.where(m_cc > 0.015, jnp.minimum(weights[1]*1.5, 500.0), weights[1]),
            jnp.where(m_cp > 0.015, jnp.minimum(weights[2]*1.5, 500.0), weights[2]),
            jnp.where(m_cv > 0.015, jnp.minimum(weights[3]*1.5, 500.0), weights[3]),
        ], dtype=jnp.float32)
        return (x_next, weights_next, lam_next), None

    weights0 = jnp.array([25.0, 40.0, 30.0, 30.0], dtype=jnp.float32)
    (x, _, _), _ = jax.lax.scan(step_fn, (x0, weights0, jnp.float32(0.1)), None, length=10)
    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return (cm_f[:, 0, :] * R0).astype(jnp.float32), (cm_f[:, 1, :] * R0).astype(jnp.float32), (cm_f[:, 2, :] * R0).astype(jnp.float32), (ci_f * R0).astype(jnp.float32)

if __name__ == "__main__":
    def infer_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        return fast_solve_one(boundary_r_cos, boundary_z_sin, requirement_metrics)
    specs = [
        jax.ShapeDtypeStruct((5, 9), jnp.float32),
        jax.ShapeDtypeStruct((5, 9), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int64),
        jax.ShapeDtypeStruct((), jnp.int64),
    ]
    model = jax2onnx.to_onnx(infer_fn, specs, input_names=["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"], output_names=["coil_x_n", "coil_y_n", "coil_z_n", "currents"], opset=20)
    meta = model.metadata_props.add(); meta.key = "supported_tracks"; meta.value = "fixed_shape"
    out_onnx = Path.home() / "coilstellaration-work" / "pareto_k10_vec.onnx"
    onnx.save(model, str(out_onnx))
    print(f"Exported {out_onnx} ({out_onnx.stat().st_size/1e6:.2f} MB)")
