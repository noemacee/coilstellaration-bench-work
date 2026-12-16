import os, pickle, time
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax
import jax.numpy as jnp
from pathlib import Path

import train_step4_v3_nedo as base
from coilstellaration import coilset_utils, data_utils, desc_utils, metrics_utils_v2, types
from coilstellaration.benchmark import scoring, scoring_types
from leaderboard.src.backend import config

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "step4_v3_weights.pkl", "rb") as f:
    w = pickle.load(f)

bases = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=20, n_ze=20, nfp=3)
bases_curv = base.precompute_bases(5, 9, n_modes=15, n_pts=64, n_th=4, n_ze=4, nfp=3)
dB_64, d2B_64 = jnp.asarray(bases_curv[1]), jnp.asarray(bases_curv[2])
(B_coil, dB_coil, d2B_coil, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze) = [jnp.asarray(x) for x in bases]
P = B_coil.shape[1]
S = cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_w = jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([spec_w, jnp.ones(5, dtype=jnp.float32)])

def smooth_relu(z, tau=0.02):
    return tau * jnp.logaddexp(0.0, z / tau)

def cholesky_solve(A, b):
    # Pure JAX Cholesky (ONNX-friendly via jnp.linalg.cholesky or unrolled; using jax.scipy.linalg.cho_solve)
    L = jnp.linalg.cholesky(A)
    y = jax.scipy.linalg.solve_triangular(L, b, lower=True)
    return jax.scipy.linalg.solve_triangular(L.T, y, lower=False)

def fast_lm_solve_one(b_rcos, b_zsin, reqs, n_steps=20):
    c_modes, curr, R0, rc_n, zs_n, _ = base.forward_warmstart(w["p_init"], w["stats"], b_rcos, b_zsin, reqs, 9, 5, 15)
    R_s = cos_a @ rc_n
    Z_s = sin_a @ zs_n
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

    def eval_coils(x):
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5
        cx, cy, cz = cm[:, 0, :] @ B_coil, cm[:, 1, :] @ B_coil, cm[:, 2, :] @ B_coil
        dcx, dcy, dcz = cm[:, 0, :] @ dB_coil, cm[:, 1, :] @ dB_coil, cm[:, 2, :] @ dB_coil
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_coil, cm[:, 1, :] @ d2B_coil, cm[:, 2, :] @ d2B_coil
        c_pts = jnp.stack([cx, cy, cz], axis=-1)
        dc_pts = jnp.stack([dcx, dcy, dcz], axis=-1)
        d2c_pts = jnp.stack([d2cx, d2cy, d2cz], axis=-1)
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
        all_pts = jnp.concatenate(pts_l, 0)         # (30, P, 3)
        all_dl = jnp.concatenate(dl_l, 0).reshape(-1, 3)
        all_I = jnp.repeat(jnp.concatenate(i_l, 0), P)
        return c_pts, dc_pts, d2c_pts, all_pts, all_dl, all_I

    def find_closest_indices(x):
        c_pts, _, _, all_pts, _, _ = eval_coils(x)
        # cc: closest point pair per (5, 30)
        diff_cc = c_pts[:, None, :, None, :] - all_pts[None, :, None, :, :]
        d2_cc = jnp.sum(diff_cc**2, axis=-1) + jnp.eye(5, 30, dtype=jnp.float32)[:, :, None, None] * 1e6
        idx_cc = jnp.argmin(d2_cc.reshape(5, 30, P * P), axis=-1)  # (5, 30)
        p_idx = idx_cc // P
        q_idx = idx_cc % P
        # cp: closest coil point per surface point (S,)
        all_pts_flat = all_pts.reshape(-1, 3)
        diff_cp = surf_pts[:, None, :] - all_pts_flat[None, :, :]
        d2_cp = jnp.sum(diff_cp**2, axis=-1)
        idx_cp = jnp.argmin(d2_cp, axis=-1)  # (S,)
        return p_idx, q_idx, idx_cp

    def fast_residual(x, indices, weights):
        p_idx, q_idx, idx_cp = indices
        w_fe, w_cc, w_cp, w_cv = weights
        c_pts, dc_pts, d2c_pts, all_pts, all_dl, all_I = eval_coils(x)

        # 64-point curvature with hard relu (zero gradient when feasible)
        cm = x[:225].reshape(5, 3, 15)
        dc64 = jnp.stack([cm[:,0,:] @ dB_64, cm[:,1,:] @ dB_64, cm[:,2,:] @ dB_64], axis=-1)
        d2c64 = jnp.stack([cm[:,0,:] @ d2B_64, cm[:,1,:] @ d2B_64, cm[:,2,:] @ d2B_64], axis=-1)
        cross12 = jnp.cross(dc64, d2c64, axis=-1)
        spd = jnp.sqrt(jnp.sum(dc64**2, axis=-1) + 1e-8)
        curv = jnp.sqrt(jnp.sum(cross12**2, axis=-1) + 1e-10) / (spd ** 3)
        r_cv = w_cv * jax.nn.relu((curv - req_cv * 0.94) / req_cv).reshape(-1)

        # Gathered cc (only 5*30 = 150 pairs!)
        ci_grid = jnp.arange(5)[:, None]
        cj_grid = jnp.arange(30)[None, :]
        pt_i = c_pts[ci_grid, p_idx]          # (5, 30, 3)
        pt_j = all_pts[cj_grid, q_idx]        # (5, 30, 3)
        d_cc = jnp.sqrt(jnp.sum((pt_i - pt_j)**2, axis=-1) + jnp.eye(5, 30, dtype=jnp.float32) * 1e6 + 1e-10)
        r_cc = w_cc * jax.nn.relu((req_cc * 1.04 - d_cc) / req_cc).reshape(-1)

        # Gathered cp (only S = 256 pairs!)
        all_pts_flat = all_pts.reshape(-1, 3)
        cp_j = all_pts_flat[idx_cp]           # (S, 3)
        d_cp_min = jnp.sqrt(jnp.sum((surf_pts - cp_j)**2, axis=-1) + 1e-8)
        r_cp = w_cp * jax.nn.relu((req_cp * 1.04 - d_cp_min) / req_cp)

        # Biot-Savart fe
        diff_cp = surf_pts[:, None, :] - all_pts_flat[None, :, :]
        d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
        r3 = d2_cp * jnp.sqrt(d2_cp)
        B = jnp.sum(jnp.cross(all_dl[None, :, :], diff_cp) * (all_I[None, :, None] / r3[:, :, None]), axis=1)
        Bn = jnp.sum(B * surf_n, axis=-1)
        B2 = jnp.sum(B**2, axis=-1) + 1e-8
        fe = Bn / jnp.sqrt(B2)
        r_fe = 0.25 * (fe / req_fe) + w_fe * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.88) / req_fe)
        r_i = (x[225:] - x0[225:]) * 0.05
        return jnp.concatenate([r_fe, r_cc, r_cp, r_cv, r_i])

    x = x0
    weights = jnp.array([2.5, 15.0, 15.0, 10.0], dtype=jnp.float32)

    for _outer in range(4):
        def lm_body(carry, _):
            xk, lam = carry
            idx = jax.lax.stop_gradient(find_closest_indices(xk))
            r = fast_residual(xk, idx, weights)
            cost = 0.5 * jnp.sum(r**2)
            J = jax.jacfwd(lambda z: fast_residual(z, idx, weights))(xk)
            JTJ = J.T @ J
            g = J.T @ r
            diag_JTJ = jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg
            A = JTJ + lam * jnp.diag(diag_JTJ)
            dx = jnp.linalg.solve(A, -g)
            dx_norm = jnp.sqrt(jnp.sum(dx**2) + 1e-12)
            dx = dx * jnp.minimum(1.0, 0.20 / dx_norm)
            x_try = xk + dx
            idx_try = jax.lax.stop_gradient(find_closest_indices(x_try))
            r_try = fast_residual(x_try, idx_try, weights)
            cost_try = 0.5 * jnp.sum(r_try**2)
            acc = cost_try < cost
            x_next = jnp.where(acc, x_try, xk).astype(jnp.float32)
            lam_next = jnp.where(acc, jnp.maximum(lam * 0.3, 1e-4), jnp.minimum(lam * 3.0, 1e4)).astype(jnp.float32)
            return (x_next, lam_next), None

        (x, _), _ = jax.lax.scan(lm_body, (x, jnp.float32(1.0)), None, length=5)
        idx = find_closest_indices(x)
        r_now = fast_residual(x, idx, jnp.ones((4,), jnp.float32))
        r_fe, r_cc, r_cp, r_cv = r_now[:S], r_now[S:S+150], r_now[S+150:2*S+150], r_now[2*S+150:-5]
        weights = jnp.array([
            jnp.where(jnp.max(jnp.abs(r_fe)) > 0.05, jnp.minimum(weights[0]*2.5, 40.0), weights[0]),
            jnp.where(jnp.max(r_cc) > 0.025, jnp.minimum(weights[1]*3.0, 200.0), weights[1]),
            jnp.where(jnp.max(r_cp) > 0.025, jnp.minimum(weights[2]*3.0, 200.0), weights[2]),
            jnp.where(jnp.max(r_cv) > 0.025, jnp.minimum(weights[3]*3.0, 200.0), weights[3]),
        ], dtype=jnp.float32)

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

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
    print(f"[fixed_shape/{stratum}] strict={sf:.4f} mean={mn:.4f} time={np.mean(times[-20:])*1000:.1f}ms")
    all_scores.extend(str_scores)

overall = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
osf, omn = overall["strict_feasibility"], overall["mean"]
print(f"OVERALL (n=60): strict={osf:.4f} mean={omn:.4f} time={np.mean(times)*1000:.1f}ms")
for fld in scoring_types.REQUIREMENT_METRIC_DIRECTIONS:
    viols = [s.metric_scores.violations[fld] for s in all_scores]
    print(f"  {fld:44s} | pass={np.mean([v<=1e-3 for v in viols]):.3f} | med_viol={np.median(viols):.4f}")
