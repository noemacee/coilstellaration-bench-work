import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11

with open('/home/noe/coilstellaration-work/train_corrector_v11.py') as f:
    src = f.read().split('def apply_c11')[0]
src_16 = src.replace('n_th=30, n_ze=30', 'n_th=16, n_ze=16').replace('30, 30', '16, 16').replace('n_pts=40', 'n_pts=24').replace('n_pts=160', 'n_pts=96')
ns = {}; exec(src_16, ns); diag_16 = ns['diag_loss_and_fb']

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
c13_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v13_best.pkl', 'rb'))['params'])
c14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v14_best.pkl', 'rb'))['params'])

@jax.jit
def j_c14(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c13_p, toks, y, g_coil, field, slack_k)
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c14_p, toks, y, g_coil, field, slack_k)
    return y

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class C14Only:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        x = j_c14(brc, bzs, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m0 = C14Only()
all_inst = []
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m0, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    print(f'c14_only {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'c14_only TOTAL | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f}', flush=True)
