import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_surfnet import forward_surfnet
from test_2d_pareto import make_stage
import train_distill as td

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_best_v2.pkl", "rb") as f:
    ws = pickle.load(f)
sn_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
sn_stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    dws = pickle.load(f)
d_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dws["p_init"])
d_stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dws["stats"])

stage_16 = make_stage(16, 16, 24, Pcc=96, Pcv=160)
stage_24 = make_stage(24, 24, 32, Pcc=112, Pcv=160)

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
    # warmup
    m.run({"boundary_r_cos": eval_by_s["loose"][0].boundary.r_cos, "boundary_z_sin": eval_by_s["loose"][0].boundary.z_sin, "requirement_metrics": np.ones(4, np.float32)})
    all_inst = []
    s_strs = []
    achieved_cache = {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"{name:38s} | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})")

@jax.jit
def surfnet_init(brc, bzs, req):
    cm, cur, R0 = forward_surfnet(sn_params, sn_stats, brc, bzs, req)
    x0 = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    return x0, (brc / R0).reshape(-1), (bzs / R0).reshape(-1), R0

@jax.jit
def distill_init(brc, bzs, req):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(d_params, d_stats, brc, bzs, req, 9)
    x0 = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    return x0, (brc / R0).reshape(-1), (bzs / R0).reshape(-1), R0

solve_fn = lambda A, b: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), b)

def make_runner(init_fn, stg, k1, k2=0, lam0=0.05):
    @jax.jit
    def fn(brc, bzs, req):
        x0, rc_n, zs_n, R0 = init_fn(brc, bzs, req)
        w0 = jnp.ones(4, jnp.float32)
        if k2 == 0:
            xf, _, _ = stg(x0, w0, jnp.float32(lam0), rc_n, zs_n, req, k1, solve_fn)
        else:
            x1, lam1, w1 = stg(x0, w0, jnp.float32(lam0), rc_n, zs_n, req, k1, solve_fn)
            xf, _, _ = stage_24(x1, w1, lam1, rc_n, zs_n, req, k2, solve_fn)
        cm = xf[:225].reshape(5, 3, 15) * R0
        cur = xf[225:] * 1e5 * R0
        return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur
    return fn

for k in (2, 4, 6, 8):
    run_eval(f"Distill + 16x16 K={k} (lam0=0.05)", make_runner(distill_init, stage_16, k))
    run_eval(f"SurfNet + 16x16 K={k} (lam0=0.05)", make_runner(surfnet_init, stage_16, k))
    run_eval(f"SurfNet + 24x24 K={k} (lam0=0.05)", make_runner(surfnet_init, stage_24, k))
for k1, k2 in ((2, 4), (4, 4)):
    run_eval(f"SurfNet + 16x16({k1})+24x24({k2})", make_runner(surfnet_init, stage_16, k1, k2))
