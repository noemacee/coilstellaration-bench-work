import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from export_pcg_v2 import make_stage_v2
from test_2d_pareto import make_stage

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

def load_mlp(name):
    with open(Path.home() / "coilstellaration-work" / "checkpoints" / name, "rb") as f:
        d = pickle.load(f)
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, d.get("p_init", d.get("params")))
    st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, d["stats"])
    return p, st

d_p, d_s = load_mlp("p_init_distill.pkl")
e_p, e_s = load_mlp("p_init_e2e_k3_wide_best.pkl")

pcg_16 = make_stage_v2(16, 16, 24, Pcc=96, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

ex_16 = make_stage(16, 16, 24, Pcc=96, Pcv=160)
ex_24 = make_stage(24, 24, 32, Pcc=96, Pcv=160)
ex_30 = make_stage(30, 30, 40, Pcc=112, Pcv=160)
solve_ex = lambda A, b: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), b)

class JaxRunner:
    def __init__(self, fn_jit):
        self.fn = fn_jit
    def run(self, inputs):
        cx, cy, cz, cur = self.fn(
            jnp.asarray(inputs["boundary_r_cos"], jnp.float32),
            jnp.asarray(inputs["boundary_z_sin"], jnp.float32),
            jnp.asarray(inputs["requirement_metrics"], jnp.float32),
        )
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

def make_chain(p_init, st, stages_and_ks, exact=False):
    @jax.jit
    def fn(brc, bzs, req):
        cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, st, brc, bzs, req, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        for stg, k in stages_and_ks:
            if exact:
                x, w, lam = stg(x, w, lam, rc_n, zs_n, req, k, solve_ex)
            else:
                x, w, lam = stg(x, w, lam, rc_n, zs_n, req, k)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    return fn

# 1. Exact baseline for 4+4+4 and 2+3+4
run_eval("Distill + Exact 4+4+4", make_chain(d_p, d_s, [(ex_16, 4), (ex_24, 4), (ex_30, 4)], True))
run_eval("E2E-K3 + Exact 4+4+4", make_chain(e_p, e_s, [(ex_16, 4), (ex_24, 4), (ex_30, 4)], True))
run_eval("E2E-K3 + Exact 3+3+3", make_chain(e_p, e_s, [(ex_16, 3), (ex_24, 3), (ex_30, 3)], True))
# 2. PCG-v2 with refresh every 3-4 steps
run_eval("Distill + PCG 4+4+4 (ref=stage)", make_chain(d_p, d_s, [(pcg_16, 4), (pcg_24, 4), (pcg_30, 4)], False))
run_eval("E2E-K3 + PCG 4+4+4 (ref=stage)", make_chain(e_p, e_s, [(pcg_16, 4), (pcg_24, 4), (pcg_30, 4)], False))
run_eval("E2E-K3 + PCG 4+4+3+3", make_chain(e_p, e_s, [(pcg_16, 4), (pcg_24, 4), (pcg_30, 3), (pcg_30, 3)], False))
run_eval("Distill + PCG 3+3+3+3+4+4", make_chain(d_p, d_s, [(pcg_16, 3), (pcg_16, 3), (pcg_24, 3), (pcg_24, 3), (pcg_30, 4), (pcg_30, 4)], False))
