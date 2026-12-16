import os, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from leaderboard.src.backend import evaluate
from train_coil_equiv_v9 import forward_v9
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

d36 = make_stage_diag(36, 36, 48, Pcc=128, Pcv=192, n_pcg=20)
j_d36_8 = jax.jit(lambda x, w, l, r, z, q: d36(x, w, l, r, z, q, 8))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
cases = [
    ('loose[7]', pickle.load(open(CACHE_DIR / 'fixed_shape_loose_n20.pkl', 'rb'))[7]),
    ('medium[2]', pickle.load(open(CACHE_DIR / 'fixed_shape_medium_n20.pkl', 'rb'))[2]),
    ('medium[18]', pickle.load(open(CACHE_DIR / 'fixed_shape_medium_n20.pkl', 'rb'))[18]),
    ('tight[8]', pickle.load(open(CACHE_DIR / 'fixed_shape_tight_n20.pkl', 'rb'))[8]),
    ('tight[9]', pickle.load(open(CACHE_DIR / 'fixed_shape_tight_n20.pkl', 'rb'))[9]),
    ('tight[12]', pickle.load(open(CACHE_DIR / 'fixed_shape_tight_n20.pkl', 'rb'))[12]),
]

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

for idx, (nm, ed) in enumerate(cases):
    class R:
        def run(self, inputs):
            brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
            bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
            req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
            R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
            rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
            x = j_eqI(brc, bzs, req) if 'loose' in nm or 'medium[18]' in nm else j_v14(brc, bzs, req)
            x, w, l = j_d36_8(x, jnp.array([8., 16., 16., 8.], jnp.float32), jnp.float32(0.05), rc_n, zs_n, req)
            x, _, _ = j_d36_8(x, w, l, rc_n, zs_n, req)
            cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
            cur_f = np.asarray(x[225:]) * 1e5 * R0
            return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}
    preds, _ = evaluate.inference_model(model=R(), eval_datas=[ed], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    v = bs.per_instance[0].metric_scores.violations
    print(f'{nm:12s} | feas={bs.per_instance[0].metric_scores.strictly_feasible} | cc={v["min_normalized_coil_to_coil_distance"]:.3f} cp={v["min_normalized_coil_to_plasma_distance"]:.3f} cv={v["max_normalized_coil_curvature"]:.3f} fe={v["max_normalized_field_error"]:.3f}', flush=True)
