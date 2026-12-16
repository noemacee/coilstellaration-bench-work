import os, time, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_flow_seed import sample_euler
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)

# Also check direct_v7_best.pkl
with open(Path.home() / 'coilstellaration-work/train_direct_v7.py') as f:
    src_v7 = f.read().split('def main():')[0]
ns_v7 = {}
exec(src_v7, ns_v7)
forward_v7 = ns_v7['forward_v7']
v7_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/direct_v7_best.pkl', 'rb'))
v7_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v7_ckpt['params'])
print('v7 step:', v7_ckpt.get('step'), 'val:', v7_ckpt.get('val'), flush=True)

# Precompute 16x16 surface + P=24 coil Biot-Savart for 5x5 current solve
cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 16, 16, 3)
P = 24
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P)
S = cos_a.shape[0]

def solve_5x5_currents(cm, rc_n, zs_n, reg=1e-3):
    # cm: (5, 3, 15) normalized by R0
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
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
    crx, cry, crz = (dly * dz - dlz * dy) * inv_r3, (dlz * dx - dlx * dz) * inv_r3, (dlx * dy - dly * dx) * inv_r3
    # Sum over 6 symmetries and P points -> (S, 5) per-unit-current B_n contribution
    bn_per_coil = (crx * nx + cry * ny + crz * nz).reshape(S, 6, 5, P) * s_sym[None, :, None, None]
    M = jnp.sum(bn_per_coil, axis=(1, 3))  # (S, 5)
    # Also compute toroidal / total |B| for normalization scale
    H = M.T @ M + reg * jnp.eye(5, dtype=jnp.float32)
    # Solve H @ I = ones(5), normalized so mean(I) = 1.0 (or keep neural scale)
    I_sol = jnp.linalg.solve(H, jnp.ones(5, dtype=jnp.float32))
    I_sol = I_sol / (jnp.mean(I_sol) + 1e-8)
    return I_sol

@jax.jit
def run_flow(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    cm = jnp.stack([fx, fy, fz], axis=1) / R0
    return cm, fc / R0, R0

@jax.jit
def run_flow_5x5(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    cm = jnp.stack([fx, fy, fz], axis=1) / R0
    I_sol = solve_5x5_currents(cm, rc_n, zs_n, reg=1e-2) * jnp.mean(jnp.abs(fc / R0))
    return cm, I_sol, R0

@jax.jit
def run_v7(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    vx, vy, vz, vc = forward_v7(v7_p, brc, bzs, req)
    cm = jnp.stack([vx, vy, vz], axis=1) / R0
    return cm, vc / R0, R0

@jax.jit
def run_v7_5x5(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    vx, vy, vz, vc = forward_v7(v7_p, brc, bzs, req)
    cm = jnp.stack([vx, vy, vz], axis=1) / R0
    I_sol = solve_5x5_currents(cm, rc_n, zs_n, reg=1e-2) * jnp.mean(jnp.abs(vc / R0))
    return cm, I_sol, R0

class Runner:
    def __init__(self, fn): self.fn = fn
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        cm, cur, R0 = self.fn(brc, bzs, req)
        cm_f = np.asarray(cm) * float(R0)
        cur_f = np.asarray(cur) * float(R0)
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

cache = {}
for name, fn in [('flow_phys', run_flow), ('flow_phys + 5x5', run_flow_5x5), ('direct_v7 (25k)', run_v7), ('direct_v7 + 5x5', run_v7_5x5)]:
    m = Runner(fn)
    all_inst, by_s = [], {}
    for s in ('loose', 'medium', 'tight'):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f'{name:25s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
