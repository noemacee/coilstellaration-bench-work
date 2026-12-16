import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_cb = {}; exec(src_c, ns_cb); chk30 = jax.jit(ns_cb['check_feasible_30'])
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
ns_40 = {}; exec(src_40, ns_40); chk40 = jax.jit(ns_40['check_feasible_30'])

rc = jnp.zeros(45, jnp.float32).at[4].set(1.0); zs = jnp.zeros(45, jnp.float32); q = jnp.array([0.05, 0.05, 10., 0.05], jnp.float32)
x = jnp.zeros(230, jnp.float32)
for name, fn in [('chk30', chk30), ('chk40', chk40)]:
    _ = jax.block_until_ready(fn(x, rc, zs, q))
    t0 = time.perf_counter()
    for _ in range(20): _ = jax.block_until_ready(fn(x, rc, zs, q))
    print(f'{name}: {(time.perf_counter()-t0)*50:.2f} ms', flush=True)

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
j_v19 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v19_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

class V19Only:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        x0 = j_v19(brc, bzs, req)
        cm_f = np.asarray(x0[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x0[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = V19Only()
all_inst = []
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    print(f'v19 {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'v19 TOTAL: strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f}', flush=True)
