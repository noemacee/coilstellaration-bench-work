import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_nedo16 import forward_nedo
from export_pcg_v2 import make_stage_v2

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}

dv6_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
dv6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dv6_ckpt["params"])
n_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo16_best.pkl", "rb"))
n_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), n_ckpt["n_params"])
print(f"Loaded nedo16_best.pkl step={n_ckpt['step']} val_strict={n_ckpt['strict']:.3f}")

pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

class JaxRunner:
    def __init__(self, fn_jit): self.fn = fn_jit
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
    print(f"{name:45s} | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)

def make_fn(stages):
    @jax.jit
    def fn(brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        (sx, sy, sz, sc), _ = forward_nedo(dv6_p, n_p, brc, bzs, req, 4)
        x = jnp.concatenate([(jnp.stack([sx, sy, sz], axis=1) / R0).reshape(225), sc / (1e5 * R0)])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        for st, k in stages:
            x, w, lam = st(x, w, lam, rc_n, zs_n, req, k)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    return fn

run_eval("N1: NeDO16 -> pcg_30(4)", make_fn([(pcg_30,4)]))
run_eval("N2: NeDO16 -> pcg_24(4)+pcg_30(4)", make_fn([(pcg_24,4),(pcg_30,4)]))
run_eval("N3: NeDO16 -> pcg_30(4)+pcg_30(4)", make_fn([(pcg_30,4),(pcg_30,4)]))
