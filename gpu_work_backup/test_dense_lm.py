import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_dense_nn import forward_dense, stats as dense_stats
from export_pcg_v3 import make_stage_v3
from export_pcg_v2 import make_stage_v2

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

v3_16 = make_stage_v3(16, 16, 24, Pcc=64, Pcv=100, n_pcg=10)
v3_24 = make_stage_v3(24, 24, 32, Pcc=80, Pcv=120, n_pcg=10)
v2_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

class JaxRunner:
    def __init__(self, fn_jit): self.fn = fn_jit
    def run(self, inputs):
        cx, cy, cz, cur = self.fn(jnp.asarray(inputs["boundary_r_cos"], jnp.float32), jnp.asarray(inputs["boundary_z_sin"], jnp.float32), jnp.asarray(inputs["requirement_metrics"], jnp.float32))
        return {"coil_x_n": np.asarray(cx), "coil_y_n": np.asarray(cy), "coil_z_n": np.asarray(cz), "currents": np.asarray(cur)}

def run_eval(name, fn_jit):
    m = JaxRunner(fn_jit)
    m.run({"boundary_r_cos": eval_by_s["loose"][0].boundary.r_cos, "boundary_z_sin": eval_by_s["loose"][0].boundary.z_sin, "requirement_metrics": np.ones(4, np.float32)})
    all_inst, s_strs, cache = [], [], {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"{name:40s} | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)

for ckpt in ("p_init_dense_1024_teacher.pkl", "p_init_dense_1024_v2.pkl"):
    d = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / ckpt, "rb"))
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, d.get("p_init", d.get("params")))
    def mk(stages, pr=p):
        @jax.jit
        def fn(brc, bzs, req):
            cm, cur, R0 = forward_dense(pr, st, brc, bzs, req)
            rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
            x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
            w = jnp.ones(4, jnp.float32)
            lam = jnp.float32(0.05)
            for stg, k in stages:
                x, w, lam = stg(x, w, lam, rc_n, zs_n, req, k)
            cm_f = x[:225].reshape(5, 3, 15) * R0
            cur_f = x[225:] * 1e5 * R0
            return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
        return fn
    run_eval(ckpt[:22] + " + v3(4+4)", mk([(v3_16, 4), (v3_24, 4)]))
    run_eval(ckpt[:22] + " + 4+4+3+3", mk([(v3_16, 4), (v3_24, 4), (v2_30, 3), (v2_30, 3)]))
