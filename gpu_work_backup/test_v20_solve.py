import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_solve = src_d_base.replace("src_u = f.read().split('st_unr =')[0]",
    "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
src_solve = src_solve.replace('pcg_diag(A, -g, n_pcg)', 'jnp.linalg.solve(A + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)')
src_solve = src_solve.replace('pcg_diag(A0, -g0, n_pcg)', 'jnp.linalg.solve(A0 + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g0)')
ns_s = {}; exec(src_solve, ns_s); mk_t = ns_s['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_30v = src_c.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.045 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.06 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.92) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.86) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30['check_feasible_30'])

d20_4 = jax.jit(lambda x, w, l, r, z, q: mk_t(20, 20, 28, Pcc=80, Pcv=120, n_pcg=1)(x, w, l, r, z, q, 4))
d24_4 = jax.jit(lambda x, w, l, r, z, q: mk_t(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))
d30_4 = jax.jit(lambda x, w, l, r, z, q: mk_t(30, 30, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl', 'rb'))['params'])
j_v20 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v20_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
wt = jnp.array([16., 64., 64., 128.], jnp.float32); lamt = jnp.float32(0.01)

# Warmup
brc0 = jnp.zeros((5,9), jnp.float32).at[0,4].set(1.0); bzs0 = jnp.zeros((5,9), jnp.float32); req0 = jnp.array([0.05,0.05,10.,0.05], jnp.float32)
rc0, zs0 = brc0.reshape(45), bzs0.reshape(45)
xw = jax.block_until_ready(j_v20(brc0, bzs0, req0))
_ = jax.block_until_ready(viol_30(xw, rc0, zs0, req0))
for fn in [d20_4, d24_4, d30_4]: _ = jax.block_until_ready(fn(xw, wt, lamt, rc0, zs0, req0))

class V20Only:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        x = j_v20(brc, bzs, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m0 = V20Only()
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m0, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    print(f'v20_only {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f}', flush=True)

class V20Solve:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_v20(brc, bzs, req)
        if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
            x, w, l = d20_4(x, wt, lamt, rc_n, zs_n, req)
            if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
                x, w, l = d24_4(x, w, l, rc_n, zs_n, req)
                if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
                    x, w, l = d30_4(x, w, l, rc_n, zs_n, req)
        self.times.append((time.perf_counter() - t0) * 1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m1 = V20Solve()
all_inst, all_t = [], []
for s in ('loose', 'medium', 'tight'):
    m1.times.clear()
    preds, _ = evaluate.inference_model(model=m1, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_t.extend(m1.times)
    print(f'v20+solve {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} avg_ms={np.mean(m1.times):.1f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'V20+SOLVE TOTAL | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} avg_ms={np.mean(all_t):.1f}', flush=True)
