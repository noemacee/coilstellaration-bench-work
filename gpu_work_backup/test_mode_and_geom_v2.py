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

# 1. Test true [-7..7] DFT on GeomRunner
phi_j = (np.arange(5) + 0.5) * (np.pi / 15.0)
n_pts = 32
th = np.linspace(0, 2 * np.pi, n_pts, endpoint=False)
m_arr = np.arange(5)[:, None]
n_arr = np.arange(-4, 5)[None, :]
ang = m_arr[None, None, :, :] * th[None, :, None, None] - 3.0 * n_arr[None, None, :, :] * phi_j[:, None, None, None]
cos_b = np.cos(ang).reshape(5, n_pts, 45)
sin_b = np.sin(ang).reshape(5, n_pts, 45)

ns = np.arange(-7, 8)
dft = np.zeros((n_pts, 15), np.float32)
for idx, k in enumerate(ns):
    if k < 0:
        dft[:, idx] = (2.0 / n_pts) * np.sin((-k) * th)
    elif k == 0:
        dft[:, idx] = 1.0 / n_pts
    else:
        dft[:, idx] = (2.0 / n_pts) * np.cos(k * th)

class GeomRunner:
    def __init__(self, scale_mult, d_mult, cur_val):
        self.s, self.d, self.c = scale_mult, d_mult, cur_val
    def run(self, inputs):
        brc = np.asarray(inputs["boundary_r_cos"], np.float32).reshape(45)
        bzs = np.asarray(inputs["boundary_z_sin"], np.float32).reshape(45)
        req_cp = float(inputs["requirement_metrics"][1])
        R_s = cos_b @ brc
        Z_s = sin_b @ bzs
        Rc = np.mean(R_s, axis=1, keepdims=True)
        Zc = np.mean(Z_s, axis=1, keepdims=True)
        dR, dZ = R_s - Rc, Z_s - Zc
        rad = np.sqrt(dR**2 + dZ**2 + 1e-8)
        mr = np.mean(rad)
        offset = self.d * req_cp * mr
        R_c = Rc + dR * (self.s + offset / rad)
        Z_c = Zc + dZ * (self.s + offset / rad)
        return {
            "coil_x_n": (R_c * np.cos(phi_j[:, None])) @ dft,
            "coil_y_n": (R_c * np.sin(phi_j[:, None])) @ dft,
            "coil_z_n": Z_c @ dft,
            "currents": np.full((5,), self.c, np.float32),
        }

for sc, dm in ((1.0, 1.25), (1.05, 1.35)):
    m = GeomRunner(sc, dm, 3e5)
    all_inst, s_strs, cache = [], [], {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"Geom(s={sc:.2f}, d={dm:.2f}) | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)

# 2. Test true [-k..k] truncation on PCG 4433
with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=140)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

class JaxRunner:
    def __init__(self, fn_jit): self.fn = fn_jit
    def run(self, inputs):
        cx, cy, cz, cur = self.fn(jnp.asarray(inputs["boundary_r_cos"], jnp.float32), jnp.asarray(inputs["boundary_z_sin"], jnp.float32), jnp.asarray(inputs["requirement_metrics"], jnp.float32))
        return {"coil_x_n": np.asarray(cx), "coil_y_n": np.asarray(cy), "coil_z_n": np.asarray(cz), "currents": np.asarray(cur)}

for k_keep in (3, 4, 5, 6):
    mask = np.zeros(15, np.float32)
    mask[7 - k_keep : 8 + k_keep] = 1.0
    mask_j = jnp.asarray(mask)
    @jax.jit
    def fn(brc, bzs, req, mj=mask_j):
        cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        x, w, lam = pcg_16(x, w, lam, rc_n, zs_n, req, 4)
        x, w, lam = pcg_24(x, w, lam, rc_n, zs_n, req, 4)
        x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, req, 3)
        x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, req, 3)
        cm_f = (x[:225].reshape(5, 3, 15) * mj[None, None, :]) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    m = JaxRunner(fn)
    m.run({"boundary_r_cos": eval_by_s["loose"][0].boundary.r_cos, "boundary_z_sin": eval_by_s["loose"][0].boundary.z_sin, "requirement_metrics": np.ones(4, np.float32)})
    all_inst, s_strs, cache = [], [], {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"PCG 4433 trunc |k|<={k_keep} (nm={1+2*k_keep}) | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)
