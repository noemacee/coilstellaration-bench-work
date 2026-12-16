import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import diag_loss_and_fb, apply_c11

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
# Tighten chk30 margins so 0 false positives!
src_c = src_c.replace('reqs[0] * 1.02', 'reqs[0] * 1.04').replace('reqs[1] * 1.02', 'reqs[1] * 1.04').replace('reqs[2] * 0.98', 'reqs[2] * 0.94').replace('reqs[3] * 0.92', 'reqs[3] * 0.86')
ns_c = {}
exec(src_c, ns_c)
chk_strict = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_diag(16, 16, 20, Pcc=64, Pcv=96, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 48, Pcc=112, Pcv=180, n_pcg=20)
j_d16 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
def run_c12_2(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_loss_and_fb(y, rc_n, zs_n, req)
        y = apply_c11(c12_p, toks, y, g_coil, field, slack_k)
    return y
j_c12 = jax.jit(run_c12_2)

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w1 = jnp.ones(4, jnp.float32)
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
lam0 = jnp.float32(0.05)

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        # Branch A: eqI -> d16 -> d24 -> d30x3
        x = j_eqI(brc, bzs, req)
        w, l = w1, lam0
        x, w, l = j_d16(x, w, l, rc_n, zs_n, req)
        if not bool(chk_strict(x, rc_n, zs_n, req)):
            x, w, l = j_d24(x, w, l, rc_n, zs_n, req)
        for _ in range(3):
            if bool(chk_strict(x, rc_n, zs_n, req)): break
            x, w, l = j_d30(x, w, l, rc_n, zs_n, req)
        # Branch B fallback: if still not feasible, try c12(2) -> d24 -> d30x2
        if not bool(chk_strict(x, rc_n, zs_n, req)):
            xb = j_c12(brc, bzs, req)
            if bool(chk_strict(xb, rc_n, zs_n, req)):
                x = xb
            else:
                xb, wb, lb = j_d24(xb, w4, lam0, rc_n, zs_n, req)
                for _ in range(2):
                    if bool(chk_strict(xb, rc_n, zs_n, req)): break
                    xb, wb, lb = j_d30(xb, wb, lb, rc_n, zs_n, req)
                if bool(chk_strict(xb, rc_n, zs_n, req)):
                    x = xb
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Runner()
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
    print(f'{s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'Dual (eqI + c12 fallback) strict chk | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f}', flush=True)
