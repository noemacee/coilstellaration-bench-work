import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9

ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v16_best.pkl', 'rb'))
v16_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt['params'])
print('v16 step:', ckpt['step'], 'val strict:', ckpt['strict'], flush=True)
j_v16 = jax.jit(lambda rc, zs, q: forward_v9(v16_p, rc, zs, q))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        cx, cy, cz, ci = j_v16(brc, bzs, req)
        return {'coil_x_n': np.asarray(cx), 'coil_y_n': np.asarray(cy), 'coil_z_n': np.asarray(cz), 'currents': np.asarray(ci)}

m = Runner()
cache = {}
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'v16 (0.242 ms) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
