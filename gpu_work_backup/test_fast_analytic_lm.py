import os, time, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
from smooth_eqI_mod import smooth_offset_init

with open("/home/noe/coilstellaration-work/test_diag_stages.py") as f:
    src_d_base = f.read().split("specs_st =")[0]
# Use analytic build_Agc + exact linalg.solve + while_loop early exit
src_s = src_d_base.replace("src_u = f.read().split(\x27st_unr =\x27)[0]",
    "src_u = f.read().split(\x27st_unr =\x27)[0].replace(\x27req_cc * 1.12\x27, \x27req_cc * 1.15\x27).replace(\x27req_cp * 1.07\x27, \x27req_cp * 1.12\x27).replace(\x27req_cv * 0.90\x27, \x27req_cv * 0.84\x27)")
src_s = src_s.replace("pcg_diag(A, -g, n_pcg)", "jnp.linalg.solve(A + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g)")
src_s = src_s.replace("pcg_diag(A0, -g0, n_pcg)", "jnp.linalg.solve(A0 + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g0)")
ns_s = {}; exec(src_s, ns_s); mk_t = ns_s["make_stage_diag"]

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_30v = src_c.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    """v_cc = jnp.maximum(0.0, reqs[0] * 1.03 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.03 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.97) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.92) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))"""
)
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30["check_feasible_30"])

# 2-step micro-stages so we exit as soon as viol_30 == 0!
s16_2 = jax.jit(lambda x, w, l, r, z, q: mk_t(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)(x, w, l, r, z, q, 2))
s24_2 = jax.jit(lambda x, w, l, r, z, q: mk_t(24, 24, 28, Pcc=80, Pcv=120, n_pcg=1)(x, w, l, r, z, q, 2))
s30_2 = jax.jit(lambda x, w, l, r, z, q: mk_t(30, 30, 36, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 2))

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
j_v20 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v20_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))
j_soi = jax.jit(lambda rc, zs, q: (lambda cm, cur, R0, *_: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.20)))

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}
wt = jnp.array([16., 64., 64., 128.], jnp.float32)

# Warmup
r0 = eval_by_s["loose"][0]
brc0, bzs0, req0 = jnp.asarray(r0.boundary.r_cos, jnp.float32), jnp.asarray(r0.boundary.z_sin, jnp.float32), jnp.asarray(r0.requirement_metrics.to_array(), jnp.float32)
R0 = jnp.maximum(jnp.abs(brc0[0,4]), 0.1)
for fn in (s16_2, s24_2, s30_2):
    _ = fn(j_v20(brc0, bzs0, req0), wt, jnp.float32(0.05), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0)[0].block_until_ready()
print("Warmup done!", flush=True)

def solve_with_stages(x, rc_n, zs_n, req, max_rounds=8):
    w, l = wt, jnp.float32(0.05)
    for rnd in range(max_rounds):
        if float(viol_30(x, rc_n, zs_n, req)) <= 0.0:
            return x, True
        fn = s16_2 if rnd < 2 else (s24_2 if rnd < 4 else s30_2)
        x, w, l = fn(x, w, l, rc_n, zs_n, req)
    return x, float(viol_30(x, rc_n, zs_n, req)) <= 0.0

class FastAnalyticLM:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs["boundary_r_cos"], jnp.float32)
        bzs = jnp.asarray(inputs["boundary_z_sin"], jnp.float32)
        req = jnp.asarray(inputs["requirement_metrics"], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0,4]), 0.1))
        rc_n, zs_n = (brc/R0).reshape(45), (bzs/R0).reshape(45)
        x = j_v20(brc, bzs, req)
        x, ok = solve_with_stages(x, rc_n, zs_n, req, max_rounds=8)
        if not ok:
            x2 = j_soi(brc, bzs, req)
            x2, ok2 = solve_with_stages(x2, rc_n, zs_n, req, max_rounds=8)
            if ok2 or float(viol_30(x2, rc_n, zs_n, req)) < float(viol_30(x, rc_n, zs_n, req)):
                x = x2
        self.times.append((time.perf_counter() - t0)*1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {"coil_x_n": cm_f[:,0,:], "coil_y_n": cm_f[:,1,:], "coil_z_n": cm_f[:,2,:], "currents": cur_f}

if __name__ == '__main__':
  m = FastAnalyticLM()
  all_i, all_t = [], []
  for s in ("loose", "medium", "tight"):
    m.times.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_i.extend(bs.per_instance); all_t.extend(m.times)
    print(f"AnalyticLM {s:6s}: strict={sm['strict_feasibility']:.4f} mean={sm['mean']:.4f} avg_ms={np.mean(m.times):.1f}", flush=True)
  tot = scoring.aggregate_instances(all_i, config.SCORING_SETTINGS)
  print(f"TOTAL | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} avg_ms={np.mean(all_t):.1f}", flush=True)
