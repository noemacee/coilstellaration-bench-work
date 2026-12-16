import os, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import diag_loss_and_fb, apply_c11
from train_direct_v7 import smooth_offset_init
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
src_d = src_d.replace('req_cp * 1.07', 'req_cp * 1.09')
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.045 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.065 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.94) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.84) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_c = {}
exec(src_40, ns_c)
max_viol_40 = jax.jit(ns_c['check_feasible_30'])
chk40 = lambda x, rn, zn, q: float(max_viol_40(x, rn, zn, q)) <= 0.0

d16 = make_stage_diag(16, 16, 20, Pcc=64, Pcv=96, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
d36 = make_stage_diag(36, 36, 48, Pcc=112, Pcv=180, n_pcg=20)
j_d16_4 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24_4 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30_4 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))
j_d30_8 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 8))
j_d36_4 = jax.jit(lambda x, w, l, r, z, q: d36(x, w, l, r, z, q, 4))

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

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
j_sm = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.25)[:2]))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w4 = jnp.array([8., 8., 8., 4.], jnp.float32)
w1 = jnp.ones(4, jnp.float32)
lam0 = jnp.float32(0.05)

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        best_x, best_v = None, 1e9
        def upd(cand):
            nonlocal best_x, best_v
            v = float(max_viol_40(cand, rc_n, zs_n, req))
            if v < best_v:
                best_x, best_v = cand, v
            return v <= 0.0

        # Branch 1: v14 -> d24(4) -> d30(4)x3
        x = j_v14(brc, bzs, req)
        if not upd(x):
            x, w, l = j_d24_4(x, w4, lam0, rc_n, zs_n, req)
            if not upd(x):
                for _ in range(3):
                    x, w, l = j_d30_4(x, w, l, rc_n, zs_n, req)
                    if upd(x): break
        # Branch 2: eqI -> d16(4) -> d24(4) -> d30(4)x3
        if best_v > 0.0:
            xb = j_eqI(brc, bzs, req)
            xb, wb, lb = j_d16_4(xb, w1, lam0, rc_n, zs_n, req)
            if not upd(xb):
                xb, wb, lb = j_d24_4(xb, wb, lb, rc_n, zs_n, req)
                if not upd(xb):
                    for _ in range(3):
                        xb, wb, lb = j_d30_4(xb, wb, lb, rc_n, zs_n, req)
                        if upd(xb): break
        # Branch 3: c12(2) -> d24(4) -> d30(4)x3
        if best_v > 0.0:
            xc = j_c12(brc, bzs, req)
            if not upd(xc):
                xc, wc, lc = j_d24_4(xc, w4, lam0, rc_n, zs_n, req)
                if not upd(xc):
                    for _ in range(3):
                        xc, wc, lc = j_d30_4(xc, wc, lc, rc_n, zs_n, req)
                        if upd(xc): break
        # Branch 4: w-boost on best_x
        if best_v > 0.0:
            xd, _, _ = j_d30_8(best_x, jnp.array([64., 64., 64., 64.], jnp.float32), jnp.float32(0.01), rc_n, zs_n, req)
            upd(xd)
        # Branch 5: smooth_offset_init(1.25) -> d16 -> d24 -> d30x3
        if best_v > 0.0:
            xe = j_sm(brc, bzs, req)
            xe, we, le = j_d16_4(xe, w1, lam0, rc_n, zs_n, req)
            if not upd(xe):
                xe, we, le = j_d24_4(xe, we, le, rc_n, zs_n, req)
                if not upd(xe):
                    for _ in range(3):
                        xe, we, le = j_d30_4(xe, we, le, rc_n, zs_n, req)
                        if upd(xe): break
        cm_f = np.asarray(best_x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(best_x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Runner()
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
    print(f'=== {s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} ===', flush=True)
    for i, inst in enumerate(bs.per_instance):
        if not inst.metric_scores.strictly_feasible:
            v = inst.metric_scores.violations
            print(f'  {s}[{i:2d}] {inst.boundary_id[:8]} | cc={v["min_normalized_coil_to_coil_distance"]:.3f} cp={v["min_normalized_coil_to_plasma_distance"]:.3f} cv={v["max_normalized_coil_curvature"]:.3f} fe={v["max_normalized_field_error"]:.3f}', flush=True)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'Combo v8 (min-viol + 1.10cp) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f}', flush=True)
