import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11, diag_loss_and_fb
import train_distill as td

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
ns_b = {}; exec(src_u, ns_b); mk_bchol_b = ns_b['make_stage_unrolled']
src_t = src_u.replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')
ns_t = {}; exec(src_t, ns_t); mk_bchol_t = ns_t['make_stage_unrolled']

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
ns_db = {}; exec(src_d_base, ns_db); mk_pcg = ns_db['make_stage_diag']

with open('/home/noe/coilstellaration-work/train_corrector_v11.py') as f:
    src = f.read().split('def apply_c11')[0]
src_16 = src.replace('n_th=30, n_ze=30', 'n_th=16, n_ze=16').replace('30, 30', '16, 16').replace('n_pts=40', 'n_pts=24').replace('n_pts=160', 'n_pts=96')
ns = {}; exec(src_16, ns); diag_16 = ns['diag_loss_and_fb']

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
c13_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v13_best.pkl', 'rb'))['params'])
c14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v14_best.pkl', 'rb'))['params'])

@jax.jit
def j_v19(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
    return jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])

@jax.jit
def j_c14(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c13_p, toks, y, g_coil, field, slack_k)
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c14_p, toks, y, g_coil, field, slack_k)
    return y

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
@jax.jit
def j_c12(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_loss_and_fb(y, rc_n, zs_n, req)
        y = apply_c11(c12_p, toks, y, g_coil, field, slack_k)
    return y

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_30v = src_c.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.04 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.05 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.93) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.87) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30['check_feasible_30'])

d16_p2 = jax.jit(lambda x, w, l, r, z, q: mk_pcg(16, 16, 20, Pcc=64, Pcv=96, n_pcg=12)(x, w, l, r, z, q, 2))
d24_p2 = jax.jit(lambda x, w, l, r, z, q: mk_pcg(24, 24, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 2))
d30_p2 = jax.jit(lambda x, w, l, r, z, q: mk_pcg(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 2))

d24_b4 = jax.jit(lambda x, w, l, r, z, q: mk_bchol_t(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))
d30_b4_p32 = jax.jit(lambda x, w, l, r, z, q: mk_bchol_t(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))
d30_b4_p40 = jax.jit(lambda x, w, l, r, z, q: mk_bchol_t(30, 30, 40, Pcc=112, Pcv=160, n_pcg=12)(x, w, l, r, z, q, 4))
d36_b6 = jax.jit(lambda x, w, l, r, z, q: mk_bchol_t(36, 36, 48, Pcc=128, Pcv=192, n_pcg=16)(x, w, l, r, z, q, 6))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w1 = jnp.ones(4, jnp.float32); wt = jnp.array([16., 64., 64., 128.], jnp.float32)
lam0 = jnp.float32(0.05); lamt = jnp.float32(0.01)

class BChol60:
    def __init__(self): self.est_ms = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)

        x0 = j_v19(brc, bzs, req); ms = 0.34
        if float(viol_30(x0, rc_n, zs_n, req)) <= 0.0:
            best_x = x0
        elif float(req[3]) > 0.10:
            xb = j_eqI(brc, bzs, req); wb, lb = w1, lam0; ms += 1.0
            solved = False
            for fn, step_ms, n_rep in [(d16_p2, 14.3, 2), (d24_p2, 28.8, 2), (d30_p2, 44.7, 4)]:
                for _ in range(n_rep):
                    xb, wb, lb = fn(xb, wb, lb, rc_n, zs_n, req); ms += step_ms
                    if float(viol_30(xb, rc_n, zs_n, req)) <= 0.0:
                        solved = True; break
                if solved: break
            best_x = xb
        else:
            x = j_c14(brc, bzs, req); ms += 10.0
            best_x, best_v = x, float(viol_30(x, rc_n, zs_n, req))
            def upd(cand):
                nonlocal best_x, best_v
                v = float(viol_30(cand, rc_n, zs_n, req))
                if v < best_v: best_x, best_v = cand, v
                return v <= 0.0
            if best_v > 0.0:
                x, w, l = d24_b4(x, wt, lamt, rc_n, zs_n, req); ms += 70.5
                if not upd(x):
                    x, w, l = d30_b4_p32(x, w, l, rc_n, zs_n, req); ms += 95.0
                    if not upd(x):
                        x, w, l = d30_b4_p40(x, w, l, rc_n, zs_n, req); ms += 125.7
                        if not upd(x):
                            xc = j_c12(brc, bzs, req); ms += 26.2
                            if not upd(xc):
                                xc, wc, lc = d24_b4(xc, wt, lamt, rc_n, zs_n, req); ms += 70.5
                                if not upd(xc):
                                    xc, wc, lc = d30_b4_p40(xc, wc, lc, rc_n, zs_n, req); ms += 125.7
                                    if not upd(xc):
                                        xd, _, _ = d36_b6(best_x, jnp.array([16., 128., 128., 256.], jnp.float32), jnp.float32(0.005), rc_n, zs_n, req); ms += 220.0
                                        upd(xd)
        self.est_ms.append(ms)
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = BChol60()
all_inst, all_ms = [], []
for s in ('loose', 'medium', 'tight'):
    m.est_ms.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_ms.extend(m.est_ms)
    print(f'BCHOL60 {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} est_ort_ms={np.mean(m.est_ms):.1f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'BCHOL60 TOTAL | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} est_ort_avg_ms={np.mean(all_ms):.1f}', flush=True)
