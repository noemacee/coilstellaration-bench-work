import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]

# Patch margins, exact solve, and per-step icc/icp
src_d = src_d.replace('req_cc * 1.12', 'req_cc * 1.03')
src_d = src_d.replace('req_cp * 1.07', 'req_cp * 1.03')
src_d = src_d.replace('req_cv * 0.90', 'req_cv * 0.96')
src_d = src_d.replace('req_fe * 0.65', 'req_fe * 0.82')
src_d = src_d.replace('dx0 = pcg_diag(A0, -g0, n_pcg)', 'dx0 = jnp.linalg.solve(A0 + 1e-4*jnp.eye(230), -g0)')
src_d = src_d.replace('dx = pcg_diag(A, -g, n_pcg)', 'dx = jnp.linalg.solve(A + 1e-4*jnp.eye(230), -g)')

ns_d = {}
exec(src_d, ns_d)
make_stage_exact = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

d24_1 = jax.jit(lambda x, w, l, r, z, q: make_stage_exact(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 1))
d30_1 = jax.jit(lambda x, w, l, r, z, q: make_stage_exact(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)(x, w, l, r, z, q, 1))

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class Runner:
    def __init__(self, fn): self.fn = fn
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

def run_exact(rc, zs, q, rn, zn):
    x = j_v14(rc, zs, q)
    if bool(chk30(x, rn, zn, q)): return x
    lam = jnp.float32(0.05)
    w = jnp.array([2.0, 24.0, 24.0, 12.0], jnp.float32)
    for _ in range(6):
        x, w, lam = d24_1(x, w, lam, rn, zn, q)
        if bool(chk30(x, rn, zn, q)): return x
    for _ in range(10):
        x, w, lam = d30_1(x, w, lam, rn, zn, q)
        if bool(chk30(x, rn, zn, q)): return x
    return x

m = Runner(run_exact)
cache = {}
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'Exact 230x230 analytic LM | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
