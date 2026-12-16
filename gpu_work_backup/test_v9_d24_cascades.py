import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

with open('/home/noe/coilstellaration-work/train_coil_equiv_v9.py') as f:
    src_v9 = f.read().split('def sample_lmt_reqs')[0]
ns_v9 = {}
exec(src_v9, ns_v9)
forward_v9 = ns_v9['forward_v9']
v9_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))
v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v9_ckpt['params'])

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

d20 = make_stage_diag(20, 20, 24, Pcc=80, Pcv=120, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30m = make_stage_diag(30, 30, 32, Pcc=96, Pcv=144, n_pcg=16)

specs_st = [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
]
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for nm, fn in [('d20_p24_pcg16', d20), ('d30_p32_pcg16', d30m)]:
    m = to_onnx(lambda x, w, l, r, z, q, fn=fn: fn(x, w, l, r, z, q, 4)[0], specs_st, model_name=nm)
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    inps = {s.name: np.zeros(s.shape, np.float32) for s in sess.get_inputs()}
    for _ in range(3): sess.run(None, inps)
    t0 = time.perf_counter()
    for _ in range(15): sess.run(None, inps)
    print(f'ONNX {nm:20s} (4 steps): {(time.perf_counter()-t0)/15*1000:.2f} ms', flush=True)

j_d20_4 = jax.jit(lambda x, w, l, r, z, q: d20(x, w, l, r, z, q, 4))
j_d24_4 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 4))
j_d24_6 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 6))
j_d30m_4 = jax.jit(lambda x, w, l, r, z, q: d30m(x, w, l, r, z, q, 4))

@jax.jit
def run_v9(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v9(v9_p, brc, bzs, req)
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    return jnp.concatenate([cm.reshape(225), ci / (1e5 * R0)])

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
w4 = jnp.array([4., 8., 8., 4.], jnp.float32)
w8 = jnp.array([8., 16., 16., 8.], jnp.float32)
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

def p_d24_6(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, _, _ = j_d24_6(x0, w4, lam1, rc_n, zs_n, req)
    return x, 1

def p_d24_x2(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d24_4(x0, w4, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, _, _ = j_d24_4(x, w, l, rc_n, zs_n, req)
    return x, 2

def p_d20_d24(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d20_4(x0, w4, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, _, _ = j_d24_4(x, w, l, rc_n, zs_n, req)
    return x, 2

def p_d24_d30m(brc, bzs, req, rc_n, zs_n):
    x0 = run_v9(brc, bzs, req)
    if bool(chk30(x0, rc_n, zs_n, req)): return x0, 0
    x, w, l = j_d24_4(x0, w4, lam1, rc_n, zs_n, req)
    if bool(chk30(x, rc_n, zs_n, req)): return x, 1
    x, _, _ = j_d30m_4(x, w, l, rc_n, zs_n, req)
    return x, 2

eval_p('v9 -> d24(6) w4', p_d24_6)
eval_p('v9 -> d24(4) -> d24(4)', p_d24_x2)
eval_p('v9 -> d20(4) -> d24(4)', p_d20_d24)
eval_p('v9 -> d24(4) -> d30_p32(4)', p_d24_d30m)
