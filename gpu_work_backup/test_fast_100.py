import pickle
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
d20_4 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(20, 20, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 4))
d24_4 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(24, 24, 24, Pcc=80, Pcv=120, n_pcg=12)(x, w, l, r, z, q, 4))
d30_4 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12)(x, w, l, r, z, q, 4))
d36_6 = jax.jit(lambda x, w, l, r, z, q: make_stage_tight(36, 36, 48, Pcc=128, Pcv=192, n_pcg=16)(x, w, l, r, z, q, 6))

v17_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v17_best.pkl', 'rb'))['params'])
j_v17 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v17_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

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
w1 = jnp.ones(4, jnp.float32)
wt = jnp.array([16., 64., 64., 128.], jnp.float32)
lam0 = jnp.float32(0.05); lamt = jnp.float32(0.01)

class FastRunner:
    def __init__(self): self.est_ms = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        ms = 0.34
        x0 = j_v17(brc, bzs, req)
        best_x, best_v = x0, float(max_viol_40(x0, rc_n, zs_n, req))
        def upd(cand):
            nonlocal best_x, best_v
            v = float(max_viol_40(cand, rc_n, zs_n, req))
            if v < best_v: best_x, best_v = cand, v
            return v <= 0.0
        if best_v > 0.0:
            if float(req[3]) > 0.10:
                x, w, l = d16_2(x0, w1, lam0, rc_n, zs_n, req); ms += 14.3
                if not upd(x):
                    x, w, l = d20_4(x, w, l, rc_n, zs_n, req); ms += 42.0
                    if not upd(x):
                        x, w, l = d24_4(x, w, l, rc_n, zs_n, req); ms += 57.7
                        if not upd(x):
                            x, w, l = d30_4(x, w, l, rc_n, zs_n, req); ms += 111.5
                            upd(x)
            else:
                x, w, l = d20_4(x0, wt, lamt, rc_n, zs_n, req); ms += 42.0
                if not upd(x):
                    x, w, l = d24_4(x, w, l, rc_n, zs_n, req); ms += 57.7
                    if not upd(x):
                        for _ in range(2):
                            x, w, l = d30_4(x, w, l, rc_n, zs_n, req); ms += 111.5
                            if upd(x): break
                        if best_v > 0.0:
                            xc = j_c12(brc, bzs, req); ms += 26.2
                            if not upd(xc):
                                xc, wc, lc = d24_4(xc, wt, lamt, rc_n, zs_n, req); ms += 57.7
                                if not upd(xc):
                                    xc, wc, lc = d30_4(xc, wc, lc, rc_n, zs_n, req); ms += 111.5
                                    if not upd(xc):
                                        xd, _, _ = d36_6(best_x, jnp.array([16., 128., 128., 256.], jnp.float32), jnp.float32(0.005), rc_n, zs_n, req); ms += 240.0
                                        upd(xd)
        self.est_ms.append(ms)
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = FastRunner()
all_inst, all_ms = [], []
for s in ('loose', 'medium', 'tight'):
    m.est_ms.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_ms.extend(m.est_ms)
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} est_ms={np.mean(m.est_ms):.1f} ===', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'FAST | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} est_avg_ms={np.mean(all_ms):.1f}', flush=True)
