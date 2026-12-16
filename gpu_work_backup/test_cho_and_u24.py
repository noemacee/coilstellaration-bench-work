import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler

# 1. Quick check if jax2onnx supports jnp.linalg.solve
try:
    m = to_onnx(lambda A, b: jnp.linalg.solve(A, b), [jax.ShapeDtypeStruct((230, 230), jnp.float32), jax.ShapeDtypeStruct((230,), jnp.float32)], model_name='test_solve')
    print('jax2onnx supports jnp.linalg.solve! bytes:', len(m.SerializeToString()), flush=True)
except Exception as e:
    print('jax2onnx jnp.linalg.solve error:', type(e).__name__, e, flush=True)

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

u16 = make_stage_unrolled(16, 16, 20, Pcc=80, Pcv=120, n_pcg=8)
u24 = make_stage_unrolled(24, 24, 32, Pcc=96, Pcv=144, n_pcg=10)
u30 = make_stage_unrolled(30, 30, 32, Pcc=96, Pcv=144, n_pcg=10)

@jax.jit
def run_flow_seed(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_ws_clip(brc, bzs, req):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
    return jnp.concatenate([cm.reshape(-1), cur / 1e5])

j_u16 = jax.jit(lambda x, w, l, r, z, q: u16(x, w, l, r, z, q, 4))
j_u24 = jax.jit(lambda x, w, l, r, z, q: u24(x, w, l, r, z, q, 4))
j_u30 = jax.jit(lambda x, w, l, r, z, q: u30(x, w, l, r, z, q, 4))
chk30 = jax.jit(check_feasible_30)

w1 = jnp.ones(4, jnp.float32)
lam1 = jnp.float32(0.05)

class Runner:
    def __init__(self, fn):
        self.fn = fn
        self.exits = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        xf, ex = self.fn(brc, bzs, req, rc_n, zs_n)
        self.exits.append(ex)
        cm_f = np.asarray(xf[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(xf[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

cache = {}
def eval_p(name, fn):
    m = Runner(fn)
    all_inst, all_ex = [], []
    for s in ('loose', 'medium', 'tight'):
        m.exits.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        all_inst.extend(bs.per_instance)
        all_ex.extend(m.exits)
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    cts = {k: round(all_ex.count(k)/len(all_ex), 3) for k in sorted(set(all_ex))}
    print(f'{name:35s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | exits={cts}', flush=True)

def p_16_24x2(brc, bzs, req, rc_n, zs_n):
    x0 = run_flow_seed(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x = run_ws_clip(brc, bzs, req)
    x, w, l = j_u16(x, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, w, l = j_u24(x, w, l, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 2
    x, w, l = j_u24(x, w, l, rc_n, zs_n, req)
    return x, 3

def p_16_24x3(brc, bzs, req, rc_n, zs_n):
    x0 = run_flow_seed(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x = run_ws_clip(brc, bzs, req)
    x, w, l = j_u16(x, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, w, l = j_u24(x, w, l, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 2
    x, w, l = j_u24(x, w, l, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 3
    x, w, l = j_u24(x, w, l, rc_n, zs_n, req)
    return x, 4

eval_p('flow -> u16 -> u24x2', p_16_24x2)
eval_p('flow -> u16 -> u24x3', p_16_24x3)
