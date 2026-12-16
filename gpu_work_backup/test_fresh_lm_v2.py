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
# Keep w controlled inside 1-step (1.2x instead of 2.2x) so w_fe doesnt saturate and crush cc!
src_s = src_d_base.replace(
    "src_u = f.read().split('st_unr =')[0]",
    "src_u = f.read().split('st_unr =')[0]"
    ".replace('req_cc * 1.12', 'req_cc * 1.08')"
    ".replace('req_cp * 1.07', 'req_cp * 1.06')"
    ".replace('req_cv * 0.90', 'req_cv * 0.90')"
    ".replace('1.5 * (spd - mean_spd)', '0.4 * (spd - mean_spd)')"
    ".replace('1.5 * d_mean_spd', '0.4 * d_mean_spd')"
    ""
)
src_s = src_s.replace("pcg_diag(A, -g, n_pcg)", "jnp.linalg.solve(A + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g)")
src_s = src_s.replace("pcg_diag(A0, -g0, n_pcg)", "jnp.linalg.solve(A0 + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g0)")
ns_s = {}; exec(src_s, ns_s); mk_t = ns_s["make_stage_diag"]

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_30v = src_c.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    """v_cc = jnp.maximum(0.0, reqs[0] * 1.02 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.02 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.98) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.93) / reqs[3]
    return jnp.array([v_fe, v_cc, v_cp, v_cv])"""
)
ns_30 = {}; exec(src_30v, ns_30); viol4_30 = jax.jit(ns_30["check_feasible_30"])

s16_1 = jax.jit(lambda x, w, l, r, z, q: mk_t(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)(x, w, l, r, z, q, 1))
s24_1 = jax.jit(lambda x, w, l, r, z, q: mk_t(24, 24, 28, Pcc=80, Pcv=120, n_pcg=1)(x, w, l, r, z, q, 1))
s30_1 = jax.jit(lambda x, w, l, r, z, q: mk_t(30, 30, 36, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 1))

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
j_v20 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v20_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))
j_soi_125 = jax.jit(lambda rc, zs, q: (lambda cm, cur, R0, *_: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.25)))
j_soi_108 = jax.jit(lambda rc, zs, q: (lambda cm, cur, R0, *_: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.08)))

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}
wt = jnp.array([8., 16., 16., 16.], jnp.float32)

r0 = eval_by_s["loose"][0]
brc0, bzs0, req0 = jnp.asarray(r0.boundary.r_cos, jnp.float32), jnp.asarray(r0.boundary.z_sin, jnp.float32), jnp.asarray(r0.requirement_metrics.to_array(), jnp.float32)
R0 = jnp.maximum(jnp.abs(brc0[0,4]), 0.1)
for fn in (s16_1, s24_1, s30_1):
    _ = fn(j_v20(brc0, bzs0, req0), wt, jnp.float32(0.05), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0)[0].block_until_ready()
_ = viol4_30(j_v20(brc0, bzs0, req0), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0).block_until_ready()
print("Warmup done!", flush=True)

def solve_fresh2(x, rc_n, zs_n, req, max_steps=36):
    w = wt
    l = jnp.float32(0.05)
    best_x = x
    v4 = np.asarray(viol4_30(x, rc_n, zs_n, req))
    best_v = float(np.max(v4))
    for k in range(max_steps):
        if best_v <= 0.0:
            return best_x, True, 0.0
        fn = s16_1 if k < 8 else (s24_1 if k < 16 else s30_1)
        if k in (8, 16):
            l = jnp.float32(0.03)
        x_try, _, l_try = fn(x, w, l, rc_n, zs_n, req)
        if k % 2 == 1 or k == max_steps - 1:
            v4_try = np.asarray(viol4_30(x_try, rc_n, zs_n, req))
            v_try = float(np.max(v4_try))
            if v_try < best_v:
                best_v, best_x = v_try, x_try
                v4 = v4_try
                x = x_try
                l = l_try
            elif v_try < best_v + 0.05:
                x = x_try
                v4 = v4_try
                l = l_try
            else:
                x = best_x
                l = jnp.minimum(l * 4.0, 20.0)
            # Selective boost ONLY on violated metrics!
            w = jnp.asarray(np.where(v4 > 0.0, np.minimum(np.asarray(w) * 1.4, 800.0), np.asarray(w)), jnp.float32)
        else:
            x = x_try
            l = l_try
    return best_x, best_v <= 0.0, best_v

class FreshLM2:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs["boundary_r_cos"], jnp.float32)
        bzs = jnp.asarray(inputs["boundary_z_sin"], jnp.float32)
        req = jnp.asarray(inputs["requirement_metrics"], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0,4]), 0.1))
        rc_n, zs_n = (brc/R0).reshape(45), (bzs/R0).reshape(45)
        x = j_v20(brc, bzs, req)
        x, ok, bv = solve_fresh2(x, rc_n, zs_n, req, max_steps=36)
        if not ok:
            x2 = j_soi_125(brc, bzs, req)
            x2, ok2, bv2 = solve_fresh2(x2, rc_n, zs_n, req, max_steps=36)
            if ok2 or bv2 < bv:
                x, ok, bv = x2, ok2, bv2
        if not ok:
            x3 = j_soi_108(brc, bzs, req)
            x3, ok3, bv3 = solve_fresh2(x3, rc_n, zs_n, req, max_steps=36)
            if ok3 or bv3 < bv:
                x = x3
        self.times.append((time.perf_counter() - t0)*1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {"coil_x_n": cm_f[:,0,:], "coil_y_n": cm_f[:,1,:], "coil_z_n": cm_f[:,2,:], "currents": cur_f}

if __name__ == "__main__":
    m = FreshLM2()
    all_i, all_t = [], []
    for s in ("loose", "medium", "tight"):
        m.times.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_i.extend(bs.per_instance); all_t.extend(m.times)
        print(f"FreshLM2 {s:6s}: strict={sm['strict_feasibility']:.4f} mean={sm['mean']:.4f} avg_ms={np.mean(m.times):.1f}", flush=True)
    tot = scoring.aggregate_instances(all_i, config.SCORING_SETTINGS)
    print(f"TOTAL | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} avg_ms={np.mean(all_t):.1f}", flush=True)
