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

u24 = make_stage_unrolled(24, 24, 32, Pcc=112, Pcv=160, n_pcg=12)
u30 = make_stage_unrolled(30, 30, 40, Pcc=112, Pcv=160, n_pcg=12)

@jax.jit
def run_flow_seed(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_ws_clip(brc, bzs, req):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
    return jnp.concatenate([cm.reshape(-1), cur / 1e5])

run_u24_4 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u24(x, w, lam, rc_n, zs_n, req, 4))
run_u24_6 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u24(x, w, lam, rc_n, zs_n, req, 6))
run_u30_4 = jax.jit(lambda x, w, lam, rc_n, zs_n, req: u30(x, w, lam, rc_n, zs_n, req, 4))
chk30 = jax.jit(check_feasible_30)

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
def eval_pipeline(name, fn):
    m = Runner(fn)
    all_inst, by_s, all_ex = [], {}, []
    for s in ('loose', 'medium', 'tight'):
        m.exits.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        all_ex.extend(m.exits)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    cts = {k: round(all_ex.count(k)/len(all_ex), 3) for k in sorted(set(all_ex))}
    print(f'{name:38s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | '
          f'L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f} | exits={cts}', flush=True)

for wn, w0 in [('w8', [8.,16.,16.,8.]), ('w16', [16.,32.,32.,16.]), ('w32', [32.,64.,64.,32.])]:
    w0j = jnp.array(w0, jnp.float32)
    def _p30(brc, bzs, req, rc_n, zs_n, w0j=w0j):
        x0 = run_flow_seed(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
        x = run_ws_clip(brc, bzs, req)
        x, _, _ = run_u30_4(x, w0j, lam1, rc_n, zs_n, req)
        return x, 1
    eval_pipeline(f'flow -> ws -> u30(4) {wn}', _p30)

for wn, w0 in [('w8', [8.,16.,16.,8.]), ('w16', [16.,32.,32.,16.])]:
    w0j = jnp.array(w0, jnp.float32)
    def _p24(brc, bzs, req, rc_n, zs_n, w0j=w0j):
        x0 = run_flow_seed(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
        x = run_ws_clip(brc, bzs, req)
        x, _, _ = run_u24_4(x, w0j, lam1, rc_n, zs_n, req)
        return x, 1
    eval_pipeline(f'flow -> ws -> u24(4) {wn}', _p24)

    def _p24_30(brc, bzs, req, rc_n, zs_n, w0j=w0j):
        x0 = run_flow_seed(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
        x = run_ws_clip(brc, bzs, req)
        x, w, lam = run_u24_4(x, w0j, lam1, rc_n, zs_n, req)
        if bool(chk30(x, rc_n, zs_n, req)): return x, 1
        x, _, _ = run_u30_4(x, w, lam, rc_n, zs_n, req)
        return x, 2
    eval_pipeline(f'flow -> ws -> u24(4) {wn} -> u30(4)', _p24_30)
