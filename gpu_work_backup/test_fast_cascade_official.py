import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler
from export_pcg_v2 import make_stage_v2
from export_flow_pcg_v2 import check_feasible_strict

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

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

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

def make_fn(stages, check_mid=False, w_init=(1.0,1.0,1.0,1.0)):
    @jax.jit
    def fn(brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
        x0_f = jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])
        ok0 = check_feasible_strict(x0_f, rc_n, zs_n, req)

        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.array(w_init, jnp.float32)
        lam = jnp.float32(0.05)
        x_mid, ok1 = x, jnp.bool_(False)
        for idx, (st, k) in enumerate(stages):
            x, w, lam = st(x, w, lam, rc_n, zs_n, req, k)
            if check_mid and idx == 1:
                x_mid = x
                ok1 = check_feasible_strict(x, rc_n, zs_n, req)
        xf = jnp.where(ok0, x0_f, jnp.where(ok1, x_mid, x))
        cm_f = xf[:225].reshape(5, 3, 15) * R0
        cur_f = xf[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    return fn

run_eval("A: Flow0 -> 16(4)+24(4)+24(4) w=1", make_fn([(pcg_16,4),(pcg_24,4),(pcg_24,4)]))
run_eval("B: Flow0 -> 16(6)+24(6)+24(6) w=2,4", make_fn([(pcg_16,6),(pcg_24,6),(pcg_24,6)], w_init=(2.0,4.0,4.0,2.0)))
run_eval("C: Flow0 -> 16(4)+24(4)+30(3)+30(3)", make_fn([(pcg_16,4),(pcg_24,4),(pcg_30,3),(pcg_30,3)]))
run_eval("D: Flow0 -> 16(4)+24(4) [mid] -> 30(4)+30(4)", make_fn([(pcg_16,4),(pcg_24,4),(pcg_30,4),(pcg_30,4)], check_mid=True))
