import os, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_d_tight = src_d_base.replace("src_u = f.read().split('st_unr =')[0]", "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
ns_dt = {}; exec(src_d_tight, ns_dt)
make_stage_tight = ns_dt['make_stage_diag']
ns_db = {}; exec(src_d_base, ns_db)
make_stage_base = ns_db['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_cb = {}; exec(src_c, ns_cb)
chk30_orig = jax.jit(ns_cb['check_feasible_30'])

src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.055 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.075 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.91) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_c = {}; exec(src_40, ns_c)
max_viol_40 = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_base(16, 16, 20, Pcc=64, Pcv=96, n_pcg=16)
d20 = make_stage_tight(20, 20, 24, Pcc=80, Pcv=120, n_pcg=16)
d24_b = make_stage_base(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30_f = make_stage_tight(30, 30, 32, Pcc=96, Pcv=144, n_pcg=16)
d30_b = make_stage_base(30, 30, 32, Pcc=96, Pcv=144, n_pcg=16)
d36 = make_stage_tight(36, 36, 48, Pcc=128, Pcv=192, n_pcg=20)
j_d16_4 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d20_4 = jax.jit(lambda x, w, l, r, z, q: d20(x, w, l, r, z, q, 4))
j_d24_b4 = jax.jit(lambda x, w, l, r, z, q: d24_b(x, w, l, r, z, q, 4))
j_d30_f4 = jax.jit(lambda x, w, l, r, z, q: d30_f(x, w, l, r, z, q, 4))
j_d30_b4 = jax.jit(lambda x, w, l, r, z, q: d30_b(x, w, l, r, z, q, 4))
j_d36_6 = jax.jit(lambda x, w, l, r, z, q: d36(x, w, l, r, z, q, 6))

v16_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v16_best.pkl', 'rb'))['params'])
j_v16 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v16_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w4 = jnp.array([8., 8., 8., 4.], jnp.float32)
w1 = jnp.ones(4, jnp.float32)
lam0 = jnp.float32(0.05)

class Runner:
    def __init__(self): self.est_ms = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        ms = 0.34
        x0 = j_v16(brc, bzs, req)
        if float(max_viol_40(x0, rc_n, zs_n, req)) <= 0.0:
            best_x = x0
        elif float(req[3]) > 0.10:
            xb = j_eqI(brc, bzs, req); ms += 1.0
            xb, wb, lb = j_d16_4(xb, w1, lam0, rc_n, zs_n, req); ms += 21.6
            if not bool(chk30_orig(xb, rc_n, zs_n, req)):
                xb, wb, lb = j_d24_b4(xb, wb, lb, rc_n, zs_n, req); ms += 58.2
                for _ in range(3):
                    if bool(chk30_orig(xb, rc_n, zs_n, req)): break
                    xb, wb, lb = j_d30_b4(xb, wb, lb, rc_n, zs_n, req); ms += 89.5
            best_x = xb
        else:
            best_x, best_v = x0, float(max_viol_40(x0, rc_n, zs_n, req))
            def upd(cand):
                nonlocal best_x, best_v
                v = float(max_viol_40(cand, rc_n, zs_n, req))
                if v < best_v: best_x, best_v = cand, v
                return v <= 0.0
            x, w, l = j_d20_4(x0, w4, lam0, rc_n, zs_n, req); ms += 33.4
            if not upd(x):
                for _ in range(2):
                    x, w, l = j_d30_f4(x, w, l, rc_n, zs_n, req); ms += 89.5
                    if upd(x): break
                if best_v > 0.0:
                    xb = j_eqI(brc, bzs, req); ms += 1.0
                    xb, wb, lb = j_d16_4(xb, w1, lam0, rc_n, zs_n, req); ms += 21.6
                    if not upd(xb):
                        xb, wb, lb = j_d24_b4(xb, wb, lb, rc_n, zs_n, req); ms += 58.2
                        if not upd(xb):
                            for _ in range(2):
                                xb, wb, lb = j_d30_b4(xb, wb, lb, rc_n, zs_n, req); ms += 89.5
                                if upd(xb): break
                if best_v > 0.0:
                    xd, _, _ = j_d36_6(best_x, jnp.array([16., 128., 128., 256.], jnp.float32), jnp.float32(0.005), rc_n, zs_n, req); ms += 240.0
                    upd(xd)
        self.est_ms.append(ms)
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Runner()
all_inst, all_ms = [], []
for s in ('loose', 'medium', 'tight'):
    m.est_ms.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance); all_ms.extend(m.est_ms)
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} est_ms={np.mean(m.est_ms):.1f} ===', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'LEAN 100 | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} est_avg_ms={np.mean(all_ms):.1f}', flush=True)
