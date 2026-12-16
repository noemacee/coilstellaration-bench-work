import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_surfnet import forward_surfnet
import train_distill as td
import train_step4_v3_nedo as base
from test_2d_pareto import precompute_halfperiod_surf, R_sym, s_sym

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {}
for s in ("loose", "medium", "tight"):
    with open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb") as f:
        eval_by_s[s] = pickle.load(f)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_best_v2.pkl", "rb") as f:
    ws = pickle.load(f)
sn_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
sn_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_v2.pkl", "rb") as f:
    dws = pickle.load(f)
dn_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dws.get("p_init", dws.get("params")))
dn_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dws["stats"])

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 12, 12, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=20, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
S = cos_a.shape[0]
P = 20
dt_w = jnp.float32(2.0 * np.pi / P)

def solve_currents_5x5(cm, brc, bzs, R0):
    rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx = ethy * ezez - ethz * ezey
    nvy = ethz * ezex - ethx * ezez
    nvz = ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

    c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx * dx + dy * dy + dz * dz + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    crx, cry, crz = dly * dz - dlz * dy, dlz * dx - dlx * dz, dlx * dy - dly * dx
    # B_n contribution per coil j=0..4: shape (S, 6, 5, P)
    bn_j = jnp.sum(((crx * nx + cry * ny + crz * nz) * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3))
    G = bn_j.T @ bn_j + 1e-3 * jnp.eye(5)
    # Also compute |B| proxy via toroidal B_phi or fix sum(I) = 5e5 via Lagrange / reg toward 1e5
    I_opt = jnp.linalg.solve(G + 1e-2 * jnp.trace(G) / 5.0 * jnp.eye(5), jnp.full((5,), 1e-2 * jnp.trace(G) / 5.0 * 3e5))
    # Rescale to ~3e5 mean
    I_opt = I_opt * (3e5 / (jnp.mean(jnp.abs(I_opt)) + 1e-6))
    return I_opt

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
    print(f"{name:35s} | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)

@jax.jit
def surfnet_raw(brc, bzs, req):
    cm, cur, R0 = forward_surfnet(sn_p, sn_s, brc, bzs, req)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur * R0

@jax.jit
def surfnet_5x5(brc, bzs, req):
    cm, cur, R0 = forward_surfnet(sn_p, sn_s, brc, bzs, req)
    cur_opt = solve_currents_5x5(cm, brc, bzs, R0)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur_opt * R0

@jax.jit
def dense_raw(brc, bzs, req):
    cm, cur, R0, _, _, _ = td.forward_ws_clip(dn_p, dn_s, brc, bzs, req, 9)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur * R0

@jax.jit
def dense_5x5(brc, bzs, req):
    cm, cur, R0, _, _, _ = td.forward_ws_clip(dn_p, dn_s, brc, bzs, req, 9)
    cur_opt = solve_currents_5x5(cm, brc, bzs, R0)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur_opt * R0

run_eval("SurfNet v2 raw", surfnet_raw)
run_eval("SurfNet v2 + 5x5 I-solve", surfnet_5x5)
run_eval("Dense1024 v2 raw", dense_raw)
run_eval("Dense1024 v2 + 5x5 I-solve", dense_5x5)
