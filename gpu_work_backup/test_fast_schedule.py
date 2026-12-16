import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from export_pcg_v2 import make_stage_v2

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

pcg_12 = make_stage_v2(12, 12, 20, Pcc=64, Pcv=120)
pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=140)
pcg_20 = make_stage_v2(20, 20, 28, Pcc=80, Pcv=140)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)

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

def make_chain(stages_and_ks, w0_val=1.0, lam0_val=0.05):
    @jax.jit
    def fn(brc, bzs, req):
        cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.full((4,), w0_val, jnp.float32)
        lam = jnp.float32(lam0_val)
        for stg, k in stages_and_ks:
            x, w, lam = stg(x, w, lam, rc_n, zs_n, req, k)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    return fn

for w0 in (1.0, 10.0, 30.0):
    run_eval(f"PCG 16(4)+24(4) w0={w0}", make_chain([(pcg_16, 4), (pcg_24, 4)], w0_val=w0))
for w0 in (10.0, 30.0):
    run_eval(f"PCG 16(3)+24(3+3) w0={w0}", make_chain([(pcg_16, 3), (pcg_24, 3), (pcg_24, 3)], w0_val=w0))
    run_eval(f"PCG 12(3)+20(3+3) w0={w0}", make_chain([(pcg_12, 3), (pcg_20, 3), (pcg_20, 3)], w0_val=w0))
    run_eval(f"PCG 16(4)+24(4)+24(4) w0={w0}", make_chain([(pcg_16, 4), (pcg_24, 4), (pcg_24, 4)], w0_val=w0))
