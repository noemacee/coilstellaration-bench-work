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
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
j_d24_8 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 8))
j_d30_16 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 16))

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_loose = pickle.load(open(CACHE_DIR / 'fixed_shape_loose_n20.pkl', 'rb'))
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
lam1 = jnp.float32(0.05)

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        cx, cy, cz, ci = forward_v9(v14_p, brc, bzs, req)
        x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        x, w, l = j_d24_8(x0, w4, lam1, rc_n, zs_n, req)
        x, _, _ = j_d30_16(x, w, l, rc_n, zs_n, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

preds, _ = evaluate.inference_model(model=Runner(), eval_datas=eval_loose, deadline=None)
bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
for i, inst in enumerate(bs.per_instance):
    d = inst.model_dump()
    if not d.get('strict_feasibility', d.get('feasible', False)):
        print(f'Fail idx={i}:', d)
