import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_solve = src_d_base.replace('pcg_diag(A, -g, n_pcg)', 'jnp.linalg.solve(A + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)')
src_solve = src_solve.replace('pcg_diag(A0, -g0, n_pcg)', 'jnp.linalg.solve(A0 + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g0)')
ns_s = {}; exec(src_solve, ns_s); mk_solve = ns_s['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_16v = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 16, 16, 3)')
src_16v = src_16v.replace('n_pts=40', 'n_pts=24').replace('5 * 40', '5 * 24').replace('30 * 40', '30 * 24').replace(', 40)', ', 24)').replace('/ 40', '/ 24')
src_16v = src_16v.replace('n_pts=160', 'n_pts=96')
src_16v = src_16v.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.03 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.03 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.95) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.88) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_16 = {}; exec(src_16v, ns_16); viol_16 = jax.jit(ns_16['check_feasible_30'])

src_30v = src_c.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.055 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.075 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.91) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30['check_feasible_30'])

d16_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)(x, w, l, r, z, q, 4))
d24_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))
d30_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(30, 30, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
j_v19 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v19_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
loose_ds = pickle.load(open(CACHE_DIR / 'fixed_shape_loose_n20.pkl', 'rb'))
w1 = jnp.ones(4, jnp.float32); lam0 = jnp.float32(0.05)

brc0 = jnp.zeros((5,9), jnp.float32).at[0,4].set(1.0); bzs0 = jnp.zeros((5,9), jnp.float32); req0 = jnp.array([0.05,0.05,10.,0.05], jnp.float32)
rc0, zs0 = brc0.reshape(45), bzs0.reshape(45)
xw = jax.block_until_ready(j_v19(brc0, bzs0, req0)); _ = jax.block_until_ready(j_eqI(brc0, bzs0, req0))
_ = jax.block_until_ready(viol_16(xw, rc0, zs0, req0)); _ = jax.block_until_ready(viol_30(xw, rc0, zs0, req0))
for fn in [d16_s4, d24_s4, d30_s4]: _ = jax.block_until_ready(fn(xw, w1, lam0, rc0, zs0, req0))

def gate_ok(x, rc_n, zs_n, req):
    if float(viol_16(x, rc_n, zs_n, req)) > 0.0: return False
    return float(viol_30(x, rc_n, zs_n, req)) <= 0.0

class LooseEqI:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_v19(brc, bzs, req)
        if not gate_ok(x, rc_n, zs_n, req):
            x = j_eqI(brc, bzs, req)
            x, w, l = d16_s4(x, w1, lam0, rc_n, zs_n, req)
            if not gate_ok(x, rc_n, zs_n, req):
                x, w, l = d24_s4(x, w, l, rc_n, zs_n, req)
                if not gate_ok(x, rc_n, zs_n, req):
                    x, w, l = d30_s4(x, w, l, rc_n, zs_n, req)
        self.times.append((time.perf_counter() - t0) * 1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = LooseEqI()
preds, _ = evaluate.inference_model(model=m, eval_datas=loose_ds, deadline=None)
bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
print(f'LOOSE EQI SOLVE | strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} avg_ms={np.mean(m.times):.1f}', flush=True)
