import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

with open('/home/noe/coilstellaration-work/train_direct_v8.py') as f:
    src_v8 = f.read().split('def main():')[0]
ns_v8 = {}
exec(src_v8, ns_v8)
forward_v8 = ns_v8['forward_v8']

v8_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/direct_v8_best.pkl', 'rb'))
v8_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v8_ckpt['params'])
print('direct_v8 step:', v8_ckpt['step'], 'val strict:', v8_ckpt['strict'], flush=True)

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_diag(16, 16, 20, Pcc=80, Pcv=120, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)

j_d16 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))

@jax.jit
def run_v8(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v8(v8_p, brc, bzs, req)
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    return jnp.concatenate([cm.reshape(225), ci / (1e5 * R0)])

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

w1 = jnp.ones(4, jnp.float32)
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
w16 = jnp.array([16., 32., 32., 16.], jnp.float32)
lam1 = jnp.float32(0.05)

class Runner:
    def __init__(self, fn): self.fn = fn; self.exits = []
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
    all_inst, by_s, all_ex = [], {}, []
    for s in ('loose', 'medium', 'tight'):
        m.exits.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance); all_ex.extend(m.exits)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    cts = {k: round(all_ex.count(k)/len(all_ex), 3) for k in sorted(set(all_ex))}
    print(f'{name:35s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f} | exits={cts}', flush=True)

eval_p('direct_v8 1-shot (~1.3ms)', lambda brc, bzs, req, rc_n, zs_n: (run_v8(brc, bzs, req), 0))

def mk_1stage(st_fn, w0):
    def _p(brc, bzs, req, rc_n, zs_n):
        x0 = run_v8(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
        x, _, _ = st_fn(x0, w0, lam1, rc_n, zs_n, req)
        return x, 1
    return _p

eval_p('v8 -> d16(4) w4', mk_1stage(j_d16, w4))
eval_p('v8 -> d24(4) w1', mk_1stage(j_d24, w1))
eval_p('v8 -> d24(4) w4', mk_1stage(j_d24, w4))
eval_p('v8 -> d30(4) w4', mk_1stage(j_d30, w4))
eval_p('v8 -> d30(4) w16', mk_1stage(j_d30, w16))

def p_v8_d24_d30(brc, bzs, req, rc_n, zs_n):
    x0 = run_v8(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d24(x0, w4, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, w, l = j_d30(x, w, l, rc_n, zs_n, req)
    return x, 2

def p_v8_d16_d24_d30(brc, bzs, req, rc_n, zs_n):
    x0 = run_v8(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d16(x0, w1, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, w, l = j_d24(x, w, l, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 2
    x, w, l = j_d30(x, w, l, rc_n, zs_n, req)
    return x, 3

eval_p('v8 -> d24(4) w4 -> d30(4)', p_v8_d24_d30)
eval_p('v8 -> d16 -> d24 -> d30', p_v8_d16_d24_d30)
