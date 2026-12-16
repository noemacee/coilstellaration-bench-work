import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from leaderboard.src.backend import evaluate
from train_coil_equiv_v9 import forward_v9
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
# Reduce r_arc and spec_r so tight coils can bend freely!
src_d = src_d.replace('0.008 * (1.0 + 0.05 * ks_m**2)', '0.001 * (1.0 + 0.02 * ks_m**2)')
src_d = src_d.replace('1.5 * (spd - mean_spd)', '0.2 * (spd - mean_spd)')
src_d = src_d.replace('1.5 / (mean_spd * spd)', '0.2 / (mean_spd * spd)')
src_d = src_d.replace('req_cc * 1.12', 'req_cc * 1.05').replace('req_cp * 1.07', 'req_cp * 1.04').replace('req_cv * 0.90', 'req_cv * 0.95').replace('req_fe * 0.65', 'req_fe * 0.80')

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

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

eval_tight = pickle.load(open(Path.home() / 'coilstellaration-work/eval_cache/fixed_shape_tight_n20.pkl', 'rb'))[14:]
w0 = jnp.array([2., 4., 4., 4.], jnp.float32)
lam0 = jnp.float32(0.05)

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_eqI(brc, bzs, req)
        w, l = w0, lam0
        x, w, l = j_d16(x, w, l, rc_n, zs_n, req)
        x, w, l = j_d24(x, w, l, rc_n, zs_n, req)
        for _ in range(4):
            if bool(chk30(x, rc_n, zs_n, req)): break
            x, w, l = j_d30(x, w, l, rc_n, zs_n, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

preds, _ = evaluate.inference_model(model=Runner(), eval_datas=eval_tight, deadline=None)
bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
for i, inst in enumerate(bs.per_instance):
    v = inst.metric_scores.violations
    print(f'tight[{14+i}] feas={inst.metric_scores.strictly_feasible} | cc={v["min_normalized_coil_to_coil_distance"]:.3f} cp={v["min_normalized_coil_to_plasma_distance"]:.3f} cv={v["max_normalized_coil_curvature"]:.3f} fe={v["max_normalized_field_error"]:.3f}', flush=True)
