import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler
from test_fast_pcg30 import make_stage_fast
from test_30_exit_rates import check_feasible_30

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

f_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt["params"])
dx_std = jnp.asarray(f_ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(f_ckpt["z_bank"], jnp.float32)

p16_f = make_stage_fast(16, 16, 24, Pcc=56, Pcv=96, n_pcg=6)
p24_f = make_stage_fast(24, 24, 32, Pcc=64, Pcv=96, n_pcg=6)
p30_f = make_stage_fast(30, 30, 40, Pcc=72, Pcv=112, n_pcg=6)

@jax.jit
def run_fast_cascade(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    x0 = jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])
    ok0 = check_feasible_30(x0, rc_n, zs_n, req)

    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w, lam = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    x, w, lam = p16_f(x, w, lam, rc_n, zs_n, req, 4)
    x, w, lam = p24_f(x, w, lam, rc_n, zs_n, req, 4)
    x1, ok1 = x, check_feasible_30(x, rc_n, zs_n, req)
    x, w, lam = p30_f(x, w, lam, rc_n, zs_n, req, 4)
    x2, ok2 = x, check_feasible_30(x, rc_n, zs_n, req)
    x, w, lam = p30_f(x, w, lam, rc_n, zs_n, req, 4)
    x, w, lam = p30_f(x, w, lam, rc_n, zs_n, req, 4)

    xf = jnp.where(ok0, x0, jnp.where(ok1, x1, jnp.where(ok2, x2, x)))
    cm_f = xf[:225].reshape(5, 3, 15) * R0
    cur_f = xf[225:] * 1e5 * R0
    return cm_f[:,0,:], cm_f[:,1,:], cm_f[:,2,:], cur_f, ok0, ok1, ok2

class Runner:
    def __init__(self): self.exits = []
    def run(self, inputs):
        cx, cy, cz, cur, o0, o1, o2 = run_fast_cascade(
            jnp.asarray(inputs["boundary_r_cos"], jnp.float32),
            jnp.asarray(inputs["boundary_z_sin"], jnp.float32),
            jnp.asarray(inputs["requirement_metrics"], jnp.float32),
        )
        self.exits.append(0 if bool(o0) else (1 if bool(o1) else (2 if bool(o2) else 3)))
        return {"coil_x_n": np.asarray(cx), "coil_y_n": np.asarray(cy), "coil_z_n": np.asarray(cz), "currents": np.asarray(cur)}

m = Runner()
m.run({"boundary_r_cos": eval_by_s["loose"][0].boundary.r_cos, "boundary_z_sin": eval_by_s["loose"][0].boundary.z_sin, "requirement_metrics": np.ones(4, np.float32)})
all_inst, cache = [], {}
for s in ("loose", "medium", "tight"):
    m.exits.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    cts = [m.exits.count(i)/20.0 for i in range(4)]
    print(f"[{s:6s}] strict={sm['strict_feasibility']:.3f} mean={sm['mean']:.3f} | exits s0={cts[0]:.2f} s1={cts[1]:.2f} s2={cts[2]:.2f} s3={cts[3]:.2f}")
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f"FAST PCG CASCADE OVERALL strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f}")
