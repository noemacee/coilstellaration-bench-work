import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_flow_seed import sample_euler

with open('/home/noe/coilstellaration-work/train_coil_equiv_v9.py') as f:
    src_v9 = f.read().split('def sample_lmt_reqs')[0]
ns_v9 = {}
exec(src_v9, ns_v9)
forward_v9 = ns_v9['forward_v9']

v9_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))
v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v9_ckpt['params'])
print('coil_equiv_v9 step:', v9_ckpt['step'], 'held-out val strict:', v9_ckpt['strict'], flush=True)

# Measure ONNX CPU latency of coil_equiv_v9 1-shot
specs_v9 = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)]
m_v9 = to_onnx(lambda rc, zs, q: forward_v9(v9_p, rc, zs, q), specs_v9, model_name='coil_equiv_v9')
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s_v9 = ort.InferenceSession(m_v9.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
inps = {s.name: np.ones(s.shape, np.float32) for s in s_v9.get_inputs()}
for _ in range(5): s_v9.run(None, inps)
t0 = time.perf_counter()
for _ in range(200): s_v9.run(None, inps)
print(f'ONNX coil_equiv_v9 1-shot CPU latency: {(time.perf_counter()-t0)/200*1000:.3f} ms', flush=True)

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

d16 = make_stage_diag(16, 16, 20, Pcc=80, Pcv=120, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
j_d16 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 4))
j_d24 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d30 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 4))

@jax.jit
def run_v9(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v9(v9_p, brc, bzs, req)
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    return jnp.concatenate([cm.reshape(225), ci / (1e5 * R0)])

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)
@jax.jit
def run_flow(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w1 = jnp.ones(4, jnp.float32)
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
lam1 = jnp.float32(0.05)

class Runner:
    def __init__(self, fn): self.fn = fn; self.exits = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        xf, ex = self.fn(brc, bzs, req, rc_n, zs_n)
        self.exits.append(ex)
        cm_f = np.asarray(xf[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(xf[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

cache = {}
def eval_p(name, fn):
    m = Runner(fn)
    all_inst, by_s, all_ex = [], {}, []
    for s in ('loose', 'medium', 'tight'):
        m.exits.clear()
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance); all_ex.extend(m.exits)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    cts = {k: round(all_ex.count(k)/len(all_ex), 3) for k in sorted(set(all_ex))}
    print(f'{name:35s} | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f} | exits={cts}', flush=True)

eval_p('v9 1-shot', lambda brc, bzs, req, rc_n, zs_n: (run_v9(brc, bzs, req), 0))

def p_union(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x1 = run_flow(brc, bzs, req)
    return x1, (1 if bool(chk30(x1, rc_n, zs_n, req)) else 2)
eval_p('v9 + flow union', p_union)

def p_v9_d16(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, _, _ = j_d16(x0, w4, lam1, rc_n, zs_n, req)
    return x, 1
eval_p('v9 -> d16(4) w4', p_v9_d16)

def p_v9_d24(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, _, _ = j_d24(x0, w4, lam1, rc_n, zs_n, req)
    return x, 1
eval_p('v9 -> d24(4) w4', p_v9_d24)

def p_v9_d24_d30(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d24(x0, w4, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, _, _ = j_d30(x, w, l, rc_n, zs_n, req)
    return x, 2
eval_p('v9 -> d24(4) w4 -> d30(4)', p_v9_d24_d30)
