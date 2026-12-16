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
src_d_tight = src_d_base.replace("src_u = f.read().split('st_unr =')[0]", "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
ns_dt = {}; exec(src_d_tight, ns_dt); make_stage_tight = ns_dt['make_stage_diag']
ns_db = {}; exec(src_d_base, ns_db); make_stage_base = ns_db['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
# Use 24x24 (P=32) as fast check (~14 ms), and 30x30 (P=40) (~31 ms) only to confirm
src_24v = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 24, 24, 3)')
src_24v = src_24v.replace('n_pts=40', 'n_pts=32').replace('5 * 40', '5 * 32').replace('30 * 40', '30 * 32').replace(', 40)', ', 32)').replace('/ 40', '/ 32')
src_24v = src_24v.replace('n_pts=160', 'n_pts=128')
src_24v = src_24v.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.045 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.06 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.92) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.86) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_24 = {}; exec(src_24v, ns_24); viol_24 = jax.jit(ns_24['check_feasible_30'])

src_30v = src_c.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.055 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.075 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.91) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30['check_feasible_30'])

d16_2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(16, 16, 20, Pcc=64, Pcv=96, n_pcg=12)(x, w, l, r, z, q, 2))
d24_b2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 2))
d24_t4 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))
d30_b2 = jax.jit(lambda x, w, l, r, z, q: make_stage_base(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 2))
d30_t4 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(30, 30, 40, Pcc=112, Pcv=160, n_pcg=16)(x, w, l, r, z, q, 4))
d36_6 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(36, 36, 48, Pcc=128, Pcv=192, n_pcg=16)(x, w, l, r, z, q, 6))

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

# Warmup
brc0 = jnp.zeros((5,9), jnp.float32).at[0,4].set(1.0); bzs0 = jnp.zeros((5,9), jnp.float32); req0 = jnp.array([0.05,0.05,10.,0.05], jnp.float32)
rc0, zs0 = brc0.reshape(45), bzs0.reshape(45)
for fn in [j_v19, j_eqI, j_c12]: _ = jax.block_until_ready(fn(brc0, bzs0, req0))
xw = j_v19(brc0, bzs0, req0)
_ = jax.block_until_ready(viol_24(xw, rc0, zs0, req0))
_ = jax.block_until_ready(viol_30(xw, rc0, zs0, req0))
for fn in [d16_2, d24_b2, d24_t4, d30_b2, d30_t4, d36_6]: _ = jax.block_until_ready(fn(xw, w1, lam0, rc0, zs0, req0))
print('Warmup done.', flush=True)

class CleanRunner:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)

        x0 = j_v19(brc, bzs, req)
        if float(viol_24(x0, rc_n, zs_n, req)) <= 0.0 and float(viol_30(x0, rc_n, zs_n, req)) <= 0.0:
            best_x = x0
        elif float(req[3]) > 0.10:
            xb = j_eqI(brc, bzs, req); wb, lb = w1, lam0
            solved = False
            for fn, n_rep in [(d16_2, 2), (d24_b2, 2), (d30_b2, 4)]:
                for _ in range(n_rep):
                    xb, wb, lb = fn(xb, wb, lb, rc_n, zs_n, req)
                    if float(viol_24(xb, rc_n, zs_n, req)) <= 0.0 and float(viol_30(xb, rc_n, zs_n, req)) <= 0.0:
                        solved = True; break
                if solved: break
            best_x = xb
        else:
            best_x, best_v = x0, float(viol_30(x0, rc_n, zs_n, req))
            def upd(cand):
                nonlocal best_x, best_v
                v = float(viol_24(cand, rc_n, zs_n, req))
                if v <= 0.0:
                    v30 = float(viol_30(cand, rc_n, zs_n, req))
                    if v30 < best_v: best_x, best_v = cand, v30
                    return v30 <= 0.0
                if v < best_v: best_x, best_v = cand, v
                return False
            x, w, l = d24_t4(x0, wt, lamt, rc_n, zs_n, req)
            if not upd(x):
                for _ in range(2):
                    x, w, l = d30_t4(x, w, l, rc_n, zs_n, req)
                    if upd(x): break
                if best_v > 0.0:
                    xc = j_c12(brc, bzs, req)
                    if not upd(xc):
                        xc, wc, lc = d24_t4(xc, wt, lamt, rc_n, zs_n, req)
                        if not upd(xc):
                            for _ in range(2):
                                xc, wc, lc = d30_t4(xc, wc, lc, rc_n, zs_n, req)
                                if upd(xc): break
                            if best_v > 0.0:
                                xd, _, _ = d36_6(best_x, jnp.array([16., 128., 128., 256.], jnp.float32), jnp.float32(0.005), rc_n, zs_n, req)
                                upd(xd)
        self.times.append((time.perf_counter() - t0) * 1000)
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = CleanRunner()
all_inst, all_t = [], []
for s in ('loose', 'medium', 'tight'):
    m.times.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_t.extend(m.times)
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} avg_ms={np.mean(m.times):.1f} ===', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'CLEAN | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} avg_ms={np.mean(all_t):.1f}', flush=True)
