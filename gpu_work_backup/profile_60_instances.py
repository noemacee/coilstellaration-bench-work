import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
ns_db = {}; exec(src_d_base, ns_db); make_stage_base = ns_db['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.055 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.075 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.91) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_c = {}; exec(src_40, ns_c); max_viol_40 = jax.jit(ns_c['check_feasible_30'])

d16_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(16, 16, 20, Pcc=64, Pcv=96, n_pcg=12)(x, w, l, r, z, q, 2))
d24_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(24, 24, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 2))
d30_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 2))

v17_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v17_best.pkl', 'rb'))['params'])
j_v17 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v17_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w1 = jnp.ones(4, jnp.float32); lam0 = jnp.float32(0.05)

class Profiler:
    def __init__(self): self.split = ''; self.idx = 0
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x0 = j_v17(brc, bzs, req)
        v0 = float(max_viol_40(x0, rc_n, zs_n, req))
        if v0 <= 0:
            print(f'{self.split}[{self.idx:2d}] req3={float(req[3]):.3f} | v17 OK (0.34ms)', flush=True)
            best_x = x0
        else:
            x = j_eqI(brc, bzs, req); w = w1; l = lam0
            path = ['eqI']
            solved = False
            for name, fn, n_rep in [('d16x2', d16_2, 2), ('d24x2', d24_2, 2), ('d30x2', d30_2, 4)]:
                for _ in range(n_rep):
                    x, w, l = fn(x, w, l, rc_n, zs_n, req)
                    path.append(name)
                    if float(max_viol_40(x, rc_n, zs_n, req)) <= 0:
                        solved = True; break
                if solved: break
            v_end = float(max_viol_40(x, rc_n, zs_n, req))
            print(f'{self.split}[{self.idx:2d}] req3={float(req[3]):.3f} | solved={str(solved):5s} v={v_end:.4f} | {"->".join(path)}', flush=True)
            best_x = x
        self.idx += 1
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Profiler()
for s in ('loose', 'medium', 'tight'):
    m.split = s; m.idx = 0
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} ===', flush=True)
