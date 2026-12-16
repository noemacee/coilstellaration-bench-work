import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import diag_loss_and_fb, apply_c11
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]

# Patch make_stage_diag to return (xv, w, lam_v, ok_internal) where ok_internal = (c_final <= 0.04)
def make_stage_factory(use_solve=False, tight=False):
    src = src_d_base
    patch = "src_u = f.read().split('st_unr =')[0].replace('return xv, w, lam_v', 'return xv, w, lam_v, (eval_cost_fast(xv, jnp.ones(4, jnp.float32), icc0, icp0) <= 0.04)')"
    if tight:
        patch += ".replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')"
    src = src.replace("src_u = f.read().split('st_unr =')[0]", patch)
    if use_solve:
        src = src.replace('pcg_diag(A, -g, n_pcg)', 'jnp.linalg.solve(A + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)')
        src = src.replace('pcg_diag(A0, -g0, n_pcg)', 'jnp.linalg.solve(A0 + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g0)')
    ns = {}; exec(src, ns)
    return ns['make_stage_diag']

mk_pcg_b = make_stage_factory(use_solve=False, tight=False)
mk_solve_t = make_stage_factory(use_solve=True, tight=True)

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

d16_p4 = jax.jit(lambda x, w, l, r, z, q: mk_pcg_b(16, 16, 20, Pcc=64, Pcv=96, n_pcg=12)(x, w, l, r, z, q, 4))
d24_p4 = jax.jit(lambda x, w, l, r, z, q: mk_pcg_b(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))
d30_p4 = jax.jit(lambda x, w, l, r, z, q: mk_pcg_b(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))

d20_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve_t(20, 20, 28, Pcc=80, Pcv=120, n_pcg=1)(x, w, l, r, z, q, 4))
d24_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve_t(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))
d30_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve_t(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)(x, w, l, r, z, q, 4))
d36_s6 = jax.jit(lambda x, w, l, r, z, q: mk_solve_t(36, 36, 48, Pcc=128, Pcv=192, n_pcg=1)(x, w, l, r, z, q, 6))

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
j_v19 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v19_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
def run_c12_2(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_loss_and_fb(y, rc_n, zs_n, req)
        y = apply_c11(c12_p, toks, y, g_coil, field, slack_k)
    return y
j_c12 = jax.jit(run_c12_2)

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w1 = jnp.ones(4, jnp.float32); wt = jnp.array([16., 64., 64., 128.], jnp.float32)
lam0 = jnp.float32(0.05); lamt = jnp.float32(0.01)

brc0 = jnp.zeros((5,9), jnp.float32).at[0,4].set(1.0); bzs0 = jnp.zeros((5,9), jnp.float32); req0 = jnp.array([0.05,0.05,10.,0.05], jnp.float32)
rc0, zs0 = brc0.reshape(45), bzs0.reshape(45)
for fn in [j_v19, j_eqI, j_c12]: _ = jax.block_until_ready(fn(brc0, bzs0, req0))
xw = j_v19(brc0, bzs0, req0)
_ = jax.block_until_ready(viol_16(xw, rc0, zs0, req0)); _ = jax.block_until_ready(viol_30(xw, rc0, zs0, req0))
for fn in [d16_p4, d24_p4, d30_p4, d20_s4, d24_s4, d30_s4, d36_s6]: _ = jax.block_until_ready(fn(xw, w1, lam0, rc0, zs0, req0))
print('Warmup done.', flush=True)

class Candidate:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)

        x0 = j_v19(brc, bzs, req)
        if float(viol_16(x0, rc_n, zs_n, req)) <= 0.0 and float(viol_30(x0, rc_n, zs_n, req)) <= 0.0:
            best_x = x0
        elif float(req[3]) > 0.10:
            xb = j_eqI(brc, bzs, req)
            xb, wb, lb, ok = d16_p4(xb, w1, lam0, rc_n, zs_n, req)
            if not bool(ok):
                xb, wb, lb, ok = d24_p4(xb, wb, lb, rc_n, zs_n, req)
                if not bool(ok):
                    xb, wb, lb, ok = d30_p4(xb, wb, lb, rc_n, zs_n, req)
                    if not bool(ok):
                        xb, wb, lb, ok = d30_p4(xb, wb, lb, rc_n, zs_n, req)
            best_x = xb
        else:
            x, w, l, ok = d20_s4(x0, wt, lamt, rc_n, zs_n, req)
            best_x = x
            if not bool(ok):
                x, w, l, ok = d24_s4(x, w, l, rc_n, zs_n, req); best_x = x
                if not bool(ok):
                    x, w, l, ok = d30_s4(x, w, l, rc_n, zs_n, req); best_x = x
                    if not bool(ok):
                        xc = j_c12(brc, bzs, req)
                        xc, wc, lc, ok2 = d24_s4(xc, wt, lamt, rc_n, zs_n, req)
                        if bool(ok2):
                            best_x = xc
                        else:
                            xc, wc, lc, ok2 = d30_s4(xc, wc, lc, rc_n, zs_n, req)
                            if bool(ok2):
                                best_x = xc
                            else:
                                xd, _, _, _ = d36_s6(best_x, jnp.array([16., 128., 128., 256.], jnp.float32), jnp.float32(0.005), rc_n, zs_n, req)
                                best_x = xd
        self.times.append((time.perf_counter() - t0) * 1000)
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Candidate()
all_inst, all_t = [], []
for s in ('loose', 'medium', 'tight'):
    m.times.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_t.extend(m.times)
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} avg_ms={np.mean(m.times):.1f} ===', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'CANDIDATE | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} avg_ms={np.mean(all_t):.1f}', flush=True)
