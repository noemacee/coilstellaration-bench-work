import os
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler
from train_nedo16 import forward_nedo

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

with open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb') as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)

dv6_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/direct_v6_best.pkl', 'rb'))
dv6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dv6_ckpt['params'])
nedo_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/nedo16_best.pkl', 'rb'))
n_params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), nedo_ckpt['n_params'])

with open(Path.home() / 'coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
ns_u = {}
exec(src_u, ns_u)
make_stage_unrolled = ns_u['make_stage_unrolled']

with open(Path.home() / 'coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
check_feasible_30 = ns_c['check_feasible_30']

u16 = make_stage_unrolled(16, 16, 20, Pcc=112, Pcv=160, n_pcg=12)
u24 = make_stage_unrolled(24, 24, 32, Pcc=112, Pcv=160, n_pcg=12)
u30 = make_stage_unrolled(30, 30, 40, Pcc=112, Pcv=160, n_pcg=12)

@jax.jit
def run_flow_seed(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_nedo16_x(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    (cx, cy, cz, cur), _ = forward_nedo(dv6_p, n_params, brc, bzs, req, n_steps=4)
    return jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])

@jax.jit
def run_ws_clip(brc, bzs, req):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
    return jnp.concatenate([cm.reshape(-1), cur / 1e5])

run_u16_4 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u16(x, w, lam, rc_n, zs_n, req, 4))
run_u24_4 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u24(x, w, lam, rc_n, zs_n, req, 4))
run_u24_3 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u24(x, w, lam, rc_n, zs_n, req, 3))
run_u30_2 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u30(x, w, lam, rc_n, zs_n, req, 2))
run_u30_3 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u30(x, w, lam, rc_n, zs_n, req, 3))
run_u30_4 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u30(x, w, lam, rc_n, zs_n, req, 4))
chk30 = jax.jit(check_feasible_30)

w1 = jnp.ones(4, jnp.float32)
lam1 = jnp.float32(0.05)
lam_lo = jnp.float32(1e-2)
w32 = jnp.array([32.0, 64.0, 64.0, 32.0], jnp.float32)
w16 = jnp.array([16.0, 32.0, 32.0, 16.0], jnp.float32)
w64 = jnp.array([64.0, 64.0, 64.0, 64.0], jnp.float32)

class Runner:
    def __init__(self, fn):
        self.fn = fn
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        xf = self.fn(brc, bzs, req, rc_n, zs_n)
        cm_f = np.asarray(xf[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(xf[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

cache = {}
def eval_pipeline(name, fn):
    m = Runner(fn)
    all_inst = []
    by_s = {}
    for s in ('loose', 'medium', 'tight'):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f'{name:42s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | '
          f'L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)

def pipe_unrolled_e1(brc, bzs, req, rc_n, zs_n):
    x0 = run_flow_seed(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0
    x = run_ws_clip(brc, bzs, req)
    x, w, lam = run_u16_4(x, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u24_4(x, w, lam, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u30_4(x, w, lam, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u30_4(x, w, lam, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u30_4(x, w, lam, rc_n, zs_n, req)
    return x

def pipe_unrolled_16_24_30(brc, bzs, req, rc_n, zs_n):
    x0 = run_flow_seed(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0
    x = run_ws_clip(brc, bzs, req)
    x, w, lam = run_u16_4(x, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u24_4(x, w, lam, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u30_4(x, w, lam, rc_n, zs_n, req)
    return x

def pipe_unrolled_16_24(brc, bzs, req, rc_n, zs_n):
    x0 = run_flow_seed(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0
    x = run_ws_clip(brc, bzs, req)
    x, w, lam = run_u16_4(x, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, w, lam = run_u24_4(x, w, lam, rc_n, zs_n, req)
    return x

eval_pipeline('flow_pcg_e1_UNROLLED (16+24+30x3)', pipe_unrolled_e1)
eval_pipeline('flow_pcg_UNROLLED (16+24+30x1)', pipe_unrolled_16_24_30)
eval_pipeline('flow_pcg_UNROLLED (16+24)', pipe_unrolled_16_24)

for wname, w0 in [('w=[32,64,64,32]', w32), ('w=[16,32,32,16]', w16), ('w=[64,64,64,64]', w64)]:
    for k, fn_u in [(2, run_u30_2), (3, run_u30_3), (4, run_u30_4)]:
        def _p(brc, bzs, req, rc_n, zs_n, fn_u=fn_u, w0=w0):
            x = run_nedo16_x(brc, bzs, req)
            if bool(chk30(x, rc_n, zs_n, req)): return x
            x, _, _ = fn_u(x, w0, lam_lo, rc_n, zs_n, req)
            return x
        eval_pipeline(f'NeDO16 + u30({k}) {wname}', _p)

def pipe_nedo_u24_3(brc, bzs, req, rc_n, zs_n):
    x = run_nedo16_x(brc, bzs, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x
    x, _, _ = run_u24_3(x, w32, lam_lo, rc_n, zs_n, req)
    return x

eval_pipeline('NeDO16 + u24(3) w=[32,64,64,32]', pipe_nedo_u24_3)
