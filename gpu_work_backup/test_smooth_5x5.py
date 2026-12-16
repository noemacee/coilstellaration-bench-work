import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}

cos_s, sin_s, dcos_dth_s, dcos_dze_s, dsin_dth_s, dsin_dze_s, cos_ze_s, sin_ze_s = precompute_halfperiod_surf(5, 9, 12, 12, 3)
P_bs = 24
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_bs, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P_bs)

@jax.jit
def smooth_5x5(b_rcos, b_zsin, reqs, d_mult, reg_I):
    cm, cur0, R0, rc_f, zs_f = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=d_mult)
    R_s, Z_s = cos_s @ rc_f, sin_s @ zs_f
    dR_th_s, dR_ze_s = dcos_dth_s @ rc_f, dcos_dze_s @ rc_f
    dZ_th_s, dZ_ze_s = dsin_dth_s @ zs_f, dsin_dze_s @ zs_f
    sx, sy, sz = (R_s * cos_ze_s)[:, None], (R_s * sin_ze_s)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th_s * cos_ze_s, dR_th_s * sin_ze_s, dZ_th_s
    ezex, ezey, ezez = dR_ze_s * cos_ze_s - R_s * sin_ze_s, dR_ze_s * sin_ze_s + R_s * cos_ze_s, dZ_ze_s
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * P_bs), (cm[:, 1, :] @ B_bs).reshape(1, 5 * P_bs), (cm[:, 2, :] @ B_bs).reshape(1, 5 * P_bs)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * P_bs) * dt_w, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * P_bs) * dt_w, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * P_bs) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(6, 5, P_bs)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(6, 5, P_bs)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(6, 5, P_bs)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(6, 5, P_bs)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(6, 5, P_bs)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(6, 5, P_bs)

    dx = sx[:, None, None] - px[None, :, :, :]
    dy = sy[:, None, None] - py[None, :, :, :]
    dz = sz[:, None, None] - pz[None, :, :, :]
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    crx = dly[None, :, :, :] * dz - dlz[None, :, :, :] * dy
    cry = dlz[None, :, :, :] * dx - dlx[None, :, :, :] * dz
    crz = dlx[None, :, :, :] * dy - dly[None, :, :, :] * dx
    Bn_j = jnp.sum(((crx * nx[:, None, None] + cry * ny[:, None, None] + crz * nz[:, None, None]) * inv_r3) * s_sym[None, :, None, None], axis=(1, 3))
    M = Bn_j.T @ Bn_j
    M_norm = jnp.mean(jnp.diag(M)) + 1e-8
    A = M + reg_I * M_norm * jnp.eye(5, dtype=jnp.float32)
    cur_n = jnp.linalg.solve(A, reg_I * M_norm * jnp.ones((5,), jnp.float32))
    cur = cur_n * 3e5 * R0
    cm_out = cm * R0
    return cm_out[:, 0, :], cm_out[:, 1, :], cm_out[:, 2, :], cur

class Runner:
    def __init__(self, dm, rI): self.args = (jnp.float32(dm), jnp.float32(rI))
    def run(self, inputs):
        cx, cy, cz, cur = smooth_5x5(
            jnp.asarray(inputs["boundary_r_cos"], jnp.float32),
            jnp.asarray(inputs["boundary_z_sin"], jnp.float32),
            jnp.asarray(inputs["requirement_metrics"], jnp.float32),
            *self.args
        )
        return {"coil_x_n": np.asarray(cx), "coil_y_n": np.asarray(cy), "coil_z_n": np.asarray(cz), "currents": np.asarray(cur)}

for dm, rI in [(1.10, 0.05), (1.20, 0.05), (1.20, 0.20)]:
    m = Runner(dm, rI)
    all_inst, s_strs, cache = [], [], {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"Smooth5x5(dm={dm}, rI={rI}) | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)
