import os, time, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from test_fast_analytic_lm2 import s16_2, s24_2, s30_2, viol_30, j_v20, j_soi, eval_by_s, wt

# Fast 16x16 check ONLY for inner-loop early screening; only call viol_30 when viol_16 <= 0 or at stage end!
with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_16v = src_c.replace("precompute_halfperiod_surf(5, 9, 30, 30, 3)", "precompute_halfperiod_surf(5, 9, 16, 16, 3)")
src_16v = src_16v.replace("n_pts=40", "n_pts=24").replace("5 * 40", "5 * 24").replace("30 * 40", "30 * 24").replace(", 40)", ", 24)").replace("/ 40", "/ 24").replace("n_pts=160", "n_pts=96")
src_16v = src_16v.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    """v_cc = jnp.maximum(0.0, reqs[0] * 1.03 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.03 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.95) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.92) / reqs[3]
    return jnp.array([v_fe, v_cc, v_cp, v_cv])"""
)
ns_16 = {}; exec(src_16v, ns_16); viol4_16 = jax.jit(ns_16["check_feasible_30"])

r0 = eval_by_s["loose"][0]
brc0, bzs0, req0 = jnp.asarray(r0.boundary.r_cos, jnp.float32), jnp.asarray(r0.boundary.z_sin, jnp.float32), jnp.asarray(r0.requirement_metrics.to_array(), jnp.float32)
R0 = jnp.maximum(jnp.abs(brc0[0,4]), 0.1)
_ = viol4_16(j_v20(brc0, bzs0, req0), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0).block_until_ready()

def solve_100(x, rc_n, zs_n, req, max_rounds=16):
    w = wt
    l = jnp.float32(0.05)
    best_x = x
    v4 = np.asarray(viol4_16(x, rc_n, zs_n, req))
    best_v = float(np.max(v4))
    for rnd in range(max_rounds):
        if best_v <= 0.0:
            if float(viol_30(best_x, rc_n, zs_n, req)) <= 0.0:
                return best_x, True, 0.0
        # Boost only violated weights
        w = jnp.asarray(np.where(v4 > 0.0, np.minimum(np.asarray(w) * 1.6, 800.0), np.asarray(w)), jnp.float32)
        fn = s16_2 if rnd < 5 else (s24_2 if rnd < 10 else s30_2)
        if rnd in (5, 10):
            l = jnp.float32(0.03)
        x_try, _, l_try = fn(x, w, l, rc_n, zs_n, req)
        v4_try = np.asarray(viol4_16(x_try, rc_n, zs_n, req))
        v_try = float(np.max(v4_try))
        if v_try < best_v:
            best_v, best_x = v_try, x_try
            v4 = v4_try
            x = x_try
            l = l_try
        elif v_try < best_v + 0.04:
            x = x_try
            v4 = v4_try
            l = l_try
        else:
            x = best_x
            l = jnp.minimum(l * 4.0, 20.0)
    v30 = float(viol_30(best_x, rc_n, zs_n, req))
    return best_x, v30 <= 0.0, v30

class LM100:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs["boundary_r_cos"], jnp.float32)
        bzs = jnp.asarray(inputs["boundary_z_sin"], jnp.float32)
        req = jnp.asarray(inputs["requirement_metrics"], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0,4]), 0.1))
        rc_n, zs_n = (brc/R0).reshape(45), (bzs/R0).reshape(45)
        x = j_v20(brc, bzs, req)
        x, ok, bv = solve_100(x, rc_n, zs_n, req, max_rounds=16)
        if not ok:
            x2 = j_soi(brc, bzs, req)
            x2, ok2, bv2 = solve_100(x2, rc_n, zs_n, req, max_rounds=16)
            if ok2 or bv2 < bv:
                x = x2
        self.times.append((time.perf_counter() - t0)*1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {"coil_x_n": cm_f[:,0,:], "coil_y_n": cm_f[:,1,:], "coil_z_n": cm_f[:,2,:], "currents": cur_f}

m = LM100()
all_i, all_t = [], []
for s in ("loose", "medium", "tight"):
    m.times.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_i.extend(bs.per_instance); all_t.extend(m.times)
    print(f"LM100 {s:6s}: strict={sm['strict_feasibility']:.4f} mean={sm['mean']:.4f} avg_ms={np.mean(m.times):.1f}", flush=True)
tot = scoring.aggregate_instances(all_i, config.SCORING_SETTINGS)
print(f"TOTAL | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} avg_ms={np.mean(all_t):.1f}", flush=True)
