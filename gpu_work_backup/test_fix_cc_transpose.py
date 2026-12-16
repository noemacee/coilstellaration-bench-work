import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
from train_direct_v7 import smooth_offset_init

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]

old_line = 'g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)'
new_line = 'g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, :, None], axis=-2)'
src_d = src_d.replace("src_u = f.read().split('st_unr =')[0]", "src_u = f.read().split('st_unr =')[0].replace('g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)', 'g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, :, None], axis=-2)')")

ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_diag(16, 16, 20, Pcc=64, Pcv=96, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
j_d16 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))
j_sm = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.20)[:2]))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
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
    print(f'{name:40s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f} | exits={cts}', flush=True)

def p_v14(rc, zs, q, rn, zn):
    x = j_v14(rc, zs, q)
    if bool(chk30(x, rn, zn, q)): return x, 0
    x, w, l = j_d24(x, w4, lam1, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 1
    x, w, l = j_d30(x, w, l, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 2
    x, _, _ = j_d30(x, w, l, rn, zn, q)
    return x, 3

def p_sm(rc, zs, q, rn, zn):
    x = j_sm(rc, zs, q)
    x, w, l = j_d16(x, w4, lam1, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 1
    x, w, l = j_d24(x, w, l, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 2
    x, w, l = j_d30(x, w, l, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 3
    x, w, l = j_d30(x, w, l, rn, zn, q)
    if bool(chk30(x, rn, zn, q)): return x, 4
    x, _, _ = j_d30(x, w, l, rn, zn, q)
    return x, 5

eval_p('v14 -> d24 -> d30x2 (FIXED R_sym.T)', p_v14)
eval_p('sm1.2 -> d16 -> d24 -> d30x3 (FIXED)', p_sm)
