import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_d_tight = src_d_base.replace("src_u = f.read().split('st_unr =')[0]", "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
ns_dt = {}; exec(src_d_tight, ns_dt); make_stage_tight = ns_dt['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.04 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.04 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.94) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.88) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_c = {}; exec(src_40, ns_c); max_viol_40 = jax.jit(ns_c['check_feasible_30'])

d24_p24_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(24, 24, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 2))
d30_p24_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(30, 30, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 2))

# Benchmark d30_p24_2 on 1-thread CPU? We'll measure inside eval
v17_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v17_best.pkl', 'rb'))['params'])
j_v17 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v17_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('medium', 'tight')}
wt = jnp.array([16., 64., 64., 128.], jnp.float32); lamt = jnp.float32(0.01)

# Warmup and time 1 call of d24_p24_2 and d30_p24_2
rc0 = jnp.zeros(45, jnp.float32).at[4].set(1.0); zs0 = jnp.zeros(45, jnp.float32); q0 = jnp.array([0.05, 0.05, 10., 0.05], jnp.float32)
x0 = jnp.zeros(230, jnp.float32)
_ = jax.block_until_ready(d24_p24_2(x0, wt, lamt, rc0, zs0, q0))
_ = jax.block_until_ready(d30_p24_2(x0, wt, lamt, rc0, zs0, q0))
t0 = time.perf_counter()
for _ in range(10): _ = jax.block_until_ready(d30_p24_2(x0, wt, lamt, rc0, zs0, q0))
print(f'd30_p24_2 (multi-cpu): {(time.perf_counter()-t0)*100:.2f} ms', flush=True)

class Test24:
    def __init__(self, use_d30=False): self.use_d30 = use_d30; self.steps = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_v17(brc, bzs, req)
        w, l = wt, lamt
        st = 0
        if float(max_viol_40(x, rc_n, zs_n, req)) > 0:
            for k in range(6):
                x, w, l = d24_p24_2(x, w, l, rc_n, zs_n, req); st += 2
                if float(max_viol_40(x, rc_n, zs_n, req)) <= 0: break
            if self.use_d30 and float(max_viol_40(x, rc_n, zs_n, req)) > 0:
                for k in range(6):
                    x, w, l = d30_p24_2(x, w, l, rc_n, zs_n, req); st += 2
                    if float(max_viol_40(x, rc_n, zs_n, req)) <= 0: break
        self.steps.append(st)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

for use_d30 in (False, True):
    m = Test24(use_d30=use_d30)
    for s in ('medium', 'tight'):
        m.steps.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        print(f'use_d30={use_d30} {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} avg_steps={np.mean(m.steps):.1f}', flush=True)
