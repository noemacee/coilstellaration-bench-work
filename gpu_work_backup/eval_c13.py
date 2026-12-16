import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11

with open('/home/noe/coilstellaration-work/train_corrector_v11.py') as f:
    src = f.read().split('def apply_c11')[0]
src_16 = src.replace('n_th=30, n_ze=30', 'n_th=16, n_ze=16').replace('30, 30', '16, 16').replace('n_pts=40', 'n_pts=24').replace('n_pts=160', 'n_pts=96')
ns = {}; exec(src_16, ns); diag_16 = ns['diag_loss_and_fb']

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
c13_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v13_best.pkl', 'rb'))['params'])

@jax.jit
def j_c13(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c13_p, toks, y, g_coil, field, slack_k)
    return y

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_solve = src_d_base.replace("src_u = f.read().split('st_unr =')[0]",
    "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
src_solve = src_solve.replace('pcg_diag(A, -g, n_pcg)', 'jnp.linalg.solve(A + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)')
src_solve = src_solve.replace('pcg_diag(A0, -g0, n_pcg)', 'jnp.linalg.solve(A0 + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g0)')
ns_s = {}; exec(src_solve, ns_s); mk_solve = ns_s['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_30v = src_c.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.02 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.02 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.98) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.92) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30['check_feasible_30'])

d20_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(20, 20, 28, Pcc=80, Pcv=120, n_pcg=1)(x, w, l, r, z, q, 4))
d24_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1)(x, w, l, r, z, q, 4))
d30_s4 = jax.jit(lambda x, w, l, r, z, q: mk_solve(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)(x, w, l, r, z, q, 4))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
wt = jnp.array([16., 64., 64., 128.], jnp.float32); lamt = jnp.float32(0.01)

class C13Only:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        x = j_c13(brc, bzs, req)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m0 = C13Only()
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m0, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    print(f'c13_only {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f}', flush=True)

class C13LM:
    def __init__(self): self.lm_ms = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_c13(brc, bzs, req)
        ms = 7.0
        if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
            x, w, l = d20_s4(x, wt, lamt, rc_n, zs_n, req); ms += 57.0
            if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
                x, w, l = d24_s4(x, w, l, rc_n, zs_n, req); ms += 75.8
                if float(viol_30(x, rc_n, zs_n, req)) > 0.0:
                    x, w, l = d30_s4(x, w, l, rc_n, zs_n, req); ms += 145.7
        self.lm_ms.append(ms)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m1 = C13LM()
for s in ('medium', 'tight'):
    m1.lm_ms.clear()
    preds, _ = evaluate.inference_model(model=m1, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    print(f'c13+LM {s:6s}: strict={sm["strict_feasibility"]:.4f} mean={sm["mean"]:.4f} est_lm_ms={np.mean(m1.lm_ms):.1f}', flush=True)
