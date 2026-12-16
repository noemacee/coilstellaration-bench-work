import os, pickle, time
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path

import train_step4_v3_nedo as base
import train_p_init_v2 as ws2
from coilstellaration import coilset_utils, data_utils, desc_utils, metrics_utils_v2, types
from coilstellaration.benchmark import scoring, scoring_types
from leaderboard.src.backend import config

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

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 36, 36, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=64, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=400, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0]), jnp.asarray(bases_bs[1])
B_160 = jnp.asarray(bases_cc[0])
dB_400, d2B_400 = jnp.asarray(bases_cv[1]), jnp.asarray(bases_cv[2])
P, P160, P400, S = B_coil.shape[1], B_160.shape[1], dB_400.shape[1], cos_a.shape[0]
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

def fast_lm_solve_one(b_rcos, b_zsin, reqs):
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

    def eval_coils_160(x):
        cm = x[:225].reshape(5, 3, 15)
        cx, cy, cz = cm[:, 0, :] @ B_160, cm[:, 1, :] @ B_160, cm[:, 2, :] @ B_160
        c_pts = jnp.stack([cx, cy, cz], axis=-1)
        pts_l = []
        for k in range(3):
            a = 2.0 * jnp.pi * k / 3.0
            ca, sa = jnp.cos(a), jnp.sin(a)
            pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
            pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
        return c_pts, jnp.concatenate(pts_l, 0)

    def eval_bs(x):
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5
        cx, cy, cz = cm[:, 0, :] @ B_coil, cm[:, 1, :] @ B_coil, cm[:, 2, :] @ B_coil
        dcx, dcy, dcz = cm[:, 0, :] @ dB_coil, cm[:, 1, :] @ dB_coil, cm[:, 2, :] @ dB_coil
        pts_l, dl_l, i_l = [], [], []
        for k in range(3):
            a = 2.0 * jnp.pi * k / 3.0
            ca, sa = jnp.cos(a), jnp.sin(a)
            pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
            dl_l.append(jnp.stack([ca*dcx - sa*dcy, sa*dcx + ca*dcy, dcz], -1) * dt)
            i_l.append(ci)
            pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
            dl_l.append(jnp.stack([ca*dcx + sa*dcy, sa*dcx - ca*dcy, -dcz], -1) * dt)
            i_l.append(-ci)
        return jnp.concatenate(pts_l, 0).reshape(-1, 3), jnp.concatenate(dl_l, 0).reshape(-1, 3), jnp.repeat(jnp.concatenate(i_l, 0), P)

    def find_idx(x):
        c_pts160, all_pts160 = eval_coils_160(x)
        diff = c_pts160[:, :, None, None, :] - all_pts160[None, None, :, :, :]
        mask = jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6
        idx_cc = jnp.argmin((jnp.sum(diff**2, axis=-1) + mask).reshape(5, P160, 30 * P160), axis=-1)
        all_flat = all_pts160.reshape(-1, 3)
        idx_cp = jnp.argmin(jnp.sum((surf_pts[:, None, :] - all_flat[None, :, :])**2, axis=-1), axis=-1)
        return idx_cc, idx_cp

    def pt_to_seg_dist(p, a, b):
        ab = b - a
        t = jnp.clip(jnp.sum((p - a) * ab, axis=-1) / (jnp.sum(ab**2, axis=-1) + 1e-10), 0.0, 1.0)
        proj = a + t[..., None] * ab
        return jnp.sqrt(jnp.sum((p - proj)**2, axis=-1) + 1e-10)

    def fast_res(x, idx, weights):
        idx_cc, idx_cp = idx
        w_fe, w_cc, w_cp, w_cv = weights
        c_pts160, all_pts160 = eval_coils_160(x)
        coil_j = idx_cc // P160
        node_q = idx_cc % P160
        pt_q = all_pts160[coil_j, node_q]
        pt_prev = all_pts160[coil_j, (node_q - 1) % P160]
        pt_next = all_pts160[coil_j, (node_q + 1) % P160]
        d_cc = jnp.minimum(pt_to_seg_dist(c_pts160, pt_prev, pt_q), pt_to_seg_dist(c_pts160, pt_q, pt_next))
        cc_viol = jax.nn.relu((req_cc * 1.10 - d_cc) / req_cc)
        r_cc = w_cc * cc_viol.reshape(-1)
        r_cc_max = jnp.array([w_cc * 4.0 * jnp.max(cc_viol)], dtype=jnp.float32)

        all_flat160 = all_pts160.reshape(-1, 3)
        d_cp = jnp.sqrt(jnp.sum((surf_pts - all_flat160[idx_cp])**2, axis=-1) + 1e-8)
        r_cp = w_cp * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)

        cm = x[:225].reshape(5, 3, 15)
        dc400 = jnp.stack([cm[:,0,:] @ dB_400, cm[:,1,:] @ dB_400, cm[:,2,:] @ dB_400], axis=-1)
        d2c400 = jnp.stack([cm[:,0,:] @ d2B_400, cm[:,1,:] @ d2B_400, cm[:,2,:] @ d2B_400], axis=-1)
        spd400 = jnp.sqrt(jnp.sum(dc400**2, axis=-1) + 1e-8)
        curv = jnp.sqrt(jnp.sum(jnp.cross(dc400, d2c400, axis=-1)**2, axis=-1) + 1e-10) / (spd400 ** 3)
        cv_viol = jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        r_cv = w_cv * cv_viol.reshape(-1)
        r_cv_max = jnp.array([w_cv * 3.0 * jnp.max(cv_viol)], dtype=jnp.float32)

        spd_mean = jnp.mean(spd400, axis=-1, keepdims=True)
        spd_rel = spd400 / spd_mean
        r_arc = (0.4 * (spd_rel - 1.0) + 10.0 * jax.nn.relu(0.5 - spd_rel)).reshape(-1)

        all_pts, all_dl, all_I = eval_bs(x)
        diff_cp = surf_pts[:, None, :] - all_pts[None, :, :]
        d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
        B = jnp.sum(jnp.cross(all_dl[None, :, :], diff_cp) * (all_I[None, :, None] / (d2_cp * jnp.sqrt(d2_cp))[:, :, None]), axis=1)
        fe = jnp.sum(B * surf_n, axis=-1) / jnp.sqrt(jnp.sum(B**2, axis=-1) + 1e-8)
        fe_viol = jax.nn.relu((jnp.abs(fe) - req_fe * 0.66) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_viol
        r_fe_max = jnp.array([w_fe * 3.0 * jnp.max(fe_viol)], dtype=jnp.float32)
        r_sm = spec_r * x[:225]
        r_i = jnp.array([(jnp.mean(x[225:]) - jnp.mean(x0[225:])) * 1.0], dtype=jnp.float32)
        return jnp.concatenate([r_fe, r_cc, r_cp, r_cv, r_cc_max, r_cv_max, r_fe_max, r_arc, r_sm, r_i])

    def outer_body(carry, _):
        x, weights = carry
        def lm_body(lm_carry, _):
            xk, lam = lm_carry
            idx = jax.lax.stop_gradient(find_idx(xk))
            r = fast_res(xk, idx, weights)
            cost = 0.5 * jnp.sum(r**2)
            J = jax.jacfwd(lambda z: fast_res(z, idx, weights))(xk)
            JTJ, g = J.T @ J, J.T @ r
            A = JTJ + lam * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg)
            dx = pure_cholesky_solve(A, -g)
            dx_norm = jnp.sqrt(jnp.sum(dx**2) + 1e-12)
            dx = dx * jnp.minimum(1.0, 0.40 / dx_norm)
            x_try = xk + dx
            idx_try = jax.lax.stop_gradient(find_idx(x_try))
            cost_try = 0.5 * jnp.sum(fast_res(x_try, idx_try, weights)**2)
            acc = cost_try < cost
            return (jnp.where(acc, x_try, xk).astype(jnp.float32), jnp.where(acc, jnp.maximum(lam * 0.3, 1e-4), jnp.minimum(lam * 3.0, 1e4)).astype(jnp.float32)), None

        (x, _), _ = jax.lax.scan(lm_body, (x, jnp.float32(0.1)), None, length=10)
        idx = find_idx(x)
        r_now = fast_res(x, idx, jnp.ones((4,), jnp.float32))
        r_fe = r_now[:S]
        r_cc = r_now[S:S+5*P160]
        r_cp = r_now[S+5*P160:2*S+5*P160]
        r_cv = r_now[2*S+5*P160:2*S+5*P160+5*P400]
        weights_next = jnp.array([
            jnp.where(jnp.max(jnp.abs(r_fe)) > 0.03, jnp.minimum(weights[0]*2.5, 800.0), weights[0]),
            jnp.where(jnp.max(r_cc) > 0.015, jnp.minimum(weights[1]*2.5, 800.0), weights[1]),
            jnp.where(jnp.max(r_cp) > 0.015, jnp.minimum(weights[2]*2.5, 800.0), weights[2]),
            jnp.where(jnp.max(r_cv) > 0.015, jnp.minimum(weights[3]*2.5, 800.0), weights[3]),
        ], dtype=jnp.float32)
        return (x, weights_next), None

    weights0 = jnp.array([10.0, 20.0, 15.0, 15.0], dtype=jnp.float32)
    (x, _), _ = jax.lax.scan(outer_body, (x0, weights0), None, length=10)

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

if __name__ == "__main__":
    jit_lm = jax.jit(fast_lm_solve_one)
    with open(Path.home() / "coilstellaration-work" / "eval_cache" / "fixed_shape_loose_n20.pkl", "rb") as f:
        ev0 = pickle.load(f)[0]
    rq0 = jnp.array([ev0.requirement_metrics.min_normalized_coil_to_coil_distance, ev0.requirement_metrics.min_normalized_coil_to_plasma_distance, ev0.requirement_metrics.max_normalized_coil_curvature, ev0.requirement_metrics.max_normalized_field_error], jnp.float32)
    _ = jit_lm(jnp.asarray(ev0.boundary.r_cos, jnp.float32), jnp.asarray(ev0.boundary.z_sin, jnp.float32), rq0)

    all_scores, times = [], []
    for stratum in ("loose", "medium", "tight"):
        with open(Path.home() / "coilstellaration-work" / "eval_cache" / f"fixed_shape_{stratum}_n20.pkl", "rb") as f:
            evals = pickle.load(f)
        str_scores = []
        for idx_e, ev in enumerate(evals):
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
            sc = scoring.score_eval_data(ev, ach, config.SCORING_SETTINGS)
            str_scores.append(sc)
            agg1 = scoring.aggregate_instances([sc], config.SCORING_SETTINGS)
            if agg1["strict_feasibility"] < 0.5:
                viols = {k: round(v, 4) for k, v in sc.metric_scores.violations.items() if v > 1e-3}
                print(f"  FAIL {stratum}[{idx_e:2d}] mean={agg1['mean']:.4f} viols={viols}", flush=True)
        summ = scoring.aggregate_instances(str_scores, config.SCORING_SETTINGS)
        sf, mn = summ["strict_feasibility"], summ["mean"]
        print(f"[fixed_shape/{stratum}] strict={sf:.4f} mean={mn:.4f} time={np.mean(times[-20:])*1000:.1f}ms", flush=True)
        all_scores.extend(str_scores)

    overall = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    osf, omn = overall["strict_feasibility"], overall["mean"]
    print(f"OVERALL (n=60): strict={osf:.4f} mean={omn:.4f} time={np.mean(times)*1000:.1f}ms", flush=True)
    for fld in scoring_types.REQUIREMENT_METRIC_DIRECTIONS:
        viols = [s.metric_scores.violations[fld] for s in all_scores]
        print(f"  {fld:44s} | pass={np.mean([v<=1e-3 for v in viols]):.3f} | med_viol={np.median(viols):.4f}")
