import os, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import diag_loss_and_fb, apply_c11
import train_distill as td

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
# Build 40x40 check_feasible_40
src_40 = src_c.replace('30, 30, 3)', '40, 40, 3)').replace('30', '40_TMP')
# Wait: easier to replace exact tokens cleanly!
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=48').replace('5 * 40', '5 * 48').replace('30 * 40', '30 * 48').replace(', 40)', ', 48)').replace('/ 40', '/ 48')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('reqs[0] * 1.02', 'reqs[0] * 1.025').replace('reqs[1] * 1.02', 'reqs[1] * 1.04').replace('reqs[2] * 0.98', 'reqs[2] * 0.98').replace('reqs[3] * 0.92', 'reqs[3] * 0.90')
ns_c = {}
exec(src_40, ns_c)
chk40 = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_diag(16, 16, 20, Pcc=64, Pcv=96, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
d36 = make_stage_diag(36, 36, 48, Pcc=112, Pcv=180, n_pcg=20)
j_d16_4 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24_4 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30_4 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))
j_d36_4 = jax.jit(lambda x, w, l, r, z, q: d36(x, w, l, r, z, q, 4))
j_d36_8 = jax.jit(lambda x, w, l, r, z, q: d36(x, w, l, r, z, q, 8))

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

        # Try v14 first (fast 0.3ms exit!)
        x = j_v14(brc, bzs, req)
        if not bool(chk40(x, rc_n, zs_n, req)):
            if float(req[3]) > 0.10:
                # Loose: eqI -> d16 -> d24 -> d30x3
                xb = j_eqI(brc, bzs, req)
                xb, wb, lb = j_d16_4(xb, w1, lam0, rc_n, zs_n, req)
                if not bool(chk40(xb, rc_n, zs_n, req)):
                    xb, wb, lb = j_d24_4(xb, wb, lb, rc_n, zs_n, req)
                for _ in range(3):
                    if bool(chk40(xb, rc_n, zs_n, req)): break
                    xb, wb, lb = j_d30_4(xb, wb, lb, rc_n, zs_n, req)
                x = xb
            else:
                # Medium/Tight: v14 -> d24 -> d30x2 -> d36
                x, w, l = j_d24_4(x, w4, lam0, rc_n, zs_n, req)
                for _ in range(2):
                    if bool(chk40(x, rc_n, zs_n, req)): break
                    x, w, l = j_d30_4(x, w, l, rc_n, zs_n, req)
                if not bool(chk40(x, rc_n, zs_n, req)):
                    x, w, l = j_d36_4(x, w, l, rc_n, zs_n, req)
        # Fallback eqI
        if not bool(chk40(x, rc_n, zs_n, req)):
            xb = j_eqI(brc, bzs, req)
            xb, wb, lb = j_d16_4(xb, w1, lam0, rc_n, zs_n, req)
            if not bool(chk40(xb, rc_n, zs_n, req)):
                xb, wb, lb = j_d24_4(xb, wb, lb, rc_n, zs_n, req)
            for _ in range(3):
                if bool(chk40(xb, rc_n, zs_n, req)): break
                xb, wb, lb = j_d30_4(xb, wb, lb, rc_n, zs_n, req)
            if bool(chk40(xb, rc_n, zs_n, req)):
                x = xb
        # Fallback c12 + d36
        if not bool(chk40(x, rc_n, zs_n, req)):
            xc = j_c12(brc, bzs, req)
            xc, wc, lc = j_d24_4(xc, w4, lam0, rc_n, zs_n, req)
            for _ in range(2):
                if bool(chk40(xc, rc_n, zs_n, req)): break
                xc, wc, lc = j_d30_4(xc, wc, lc, rc_n, zs_n, req)
            if not bool(chk40(xc, rc_n, zs_n, req)):
                xc, wc, lc = j_d36_8(xc, jnp.array([16., 16., 16., 8.], jnp.float32), jnp.float32(0.02), rc_n, zs_n, req)
            if bool(chk40(xc, rc_n, zs_n, req)):
                x = xc
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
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
print(f'Combo v6 (chk40 + d36) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f}', flush=True)
