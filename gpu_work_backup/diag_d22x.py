import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from leaderboard.src.backend import evaluate
from train_coil_equiv_v9 import forward_v9
from train_direct_v7 import smooth_offset_init

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']
d24_1 = jax.jit(lambda x, w, l, r, z, q: make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)(x, w, l, r, z, q, 1))
d30_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)(x, w, l, r, z, q, 2))

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
eval_loose = pickle.load(open(Path.home() / 'coilstellaration-work/eval_cache/fixed_shape_loose_n20.pkl', 'rb'))[:8]

class Runner:
    def __init__(self, use_smooth=False):
        self.use_smooth = use_smooth
        self.reqs = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        self.reqs.append(np.asarray(req))
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        if self.use_smooth:
            cm0, cur0, _, _, _ = smooth_offset_init(brc, bzs, req, d_mult=1.30)
            x = jnp.concatenate([cm0.reshape(225), cur0 / 1e5])
        else:
            cx, cy, cz, ci = forward_v9(v14_p, brc, bzs, req)
            x = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        w, l = jnp.array([16., 16., 8., 4.], jnp.float32), jnp.float32(0.05)
        for _ in range(4): x, w, l = d24_1(x, w, l, rc_n, zs_n, req)
        for _ in range(4): x, w, l = d30_2(x, w, l, rc_n, zs_n, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m1 = Runner(False)
p1, _ = evaluate.inference_model(model=m1, eval_datas=eval_loose, deadline=None)
b1, _ = evaluate.evaluate_data(p1, deadline=None, achieved_cache={})
m2 = Runner(True)
p2, _ = evaluate.inference_model(model=m2, eval_datas=eval_loose, deadline=None)
b2, _ = evaluate.evaluate_data(p2, deadline=None, achieved_cache={})

for i in range(8):
    v1 = b1.per_instance[i].metric_scores.violations
    v2 = b2.per_instance[i].metric_scores.violations
    f1 = b1.per_instance[i].metric_scores.strictly_feasible
    f2 = b2.per_instance[i].metric_scores.strictly_feasible
    print(f'idx={i} req={np.round(m1.reqs[i], 3)} | v14+recomp={f1} cc={v1["min_normalized_coil_to_coil_distance"]:.3f} cp={v1["min_normalized_coil_to_plasma_distance"]:.3f} fe={v1["max_normalized_field_error"]:.3f} | smooth1.3={f2} cc={v2["min_normalized_coil_to_coil_distance"]:.3f} cp={v2["min_normalized_coil_to_plasma_distance"]:.3f} fe={v2["max_normalized_field_error"]:.3f}', flush=True)
