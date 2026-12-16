import os, time, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]

# Patch eval_cost_fast to subsample surface points by ::4 (S//4) for 4x faster line search
old_eval = '''        def eval_cost_fast(xv, w, idx_cc, idx_cp):'''
new_eval = '''        sx_ls, sy_ls, sz_ls = sx[::3], sy[::3], sz[::3]
        nx_ls, ny_ls, nz_ls = nx[::3], ny[::3], nz[::3]
        def eval_cost_fast(xv, w, idx_cc, idx_cp):'''
src_fast = src_d.replace(old_eval, new_eval)
src_fast = src_fast.replace('d_cp = jnp.sqrt((sx[:, 0] - acxf[0, idx_cp])**2 + (sy[:, 0] - acyf[0, idx_cp])**2 + (sz[:, 0] - aczf[0, idx_cp])**2 + 1e-8)',
                            'd_cp = jnp.sqrt((sx[:, 0] - acxf[0, idx_cp])**2 + (sy[:, 0] - acyf[0, idx_cp])**2 + (sz[:, 0] - aczf[0, idx_cp])**2 + 1e-8)')
src_fast = src_fast.replace('dx, dy, dz = sx - px, sy - py, sz - pz\n            d2 = dx * dx + dy * dy + dz * dz + 1e-8\n            ww = all_I * (jax.lax.rsqrt(d2) / d2)\n            Bx, By, Bz = jnp.sum((dly * dz - dlz * dy) * ww, axis=1, keepdims=True), jnp.sum((dlz * dx - dlx * dz) * ww, axis=1, keepdims=True), jnp.sum((dlx * dy - dly * dx) * ww, axis=1, keepdims=True)\n            fe = ((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]',
                            'dx, dy, dz = sx_ls - px, sy_ls - py, sz_ls - pz\n            d2 = dx * dx + dy * dy + dz * dz + 1e-8\n            ww = all_I * (jax.lax.rsqrt(d2) / d2)\n            Bx, By, Bz = jnp.sum((dly * dz - dlz * dy) * ww, axis=1, keepdims=True), jnp.sum((dlz * dx - dlx * dz) * ww, axis=1, keepdims=True), jnp.sum((dlx * dy - dly * dx) * ww, axis=1, keepdims=True)\n            fe = ((Bx * nx_ls + By * ny_ls + Bz * nz_ls) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]')
src_fast = src_fast.replace('r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)',
                            'r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)', 1)
# Scale r_fe**2 by 3.0 in eval_cost_fast only? Keep it simple, test speed+acc first!
ns_f = {}
exec(src_fast, ns_f)
make_stage_fast = ns_f['make_stage_diag']

specs_st = [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
]
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
def bench_onnx(name, fn_stage, n_steps):
    m = to_onnx(lambda x, w, l, r, z, q: fn_stage(x, w, l, r, z, q, n_steps)[0], specs_st, model_name=name)
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    inps = {s.name: np.zeros(s.shape, np.float32) for s in sess.get_inputs()}
    for _ in range(3): sess.run(None, inps)
    t0 = time.perf_counter()
    for _ in range(15): sess.run(None, inps)
    ms = (time.perf_counter() - t0) / 15 * 1000
    print(f'ONNX {name:25s} ({n_steps} steps): {ms:.2f} ms ({ms/n_steps:.2f} ms/step)', flush=True)

d24_ls = make_stage_fast(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30_ls = make_stage_fast(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
bench_onnx('d24_ls', d24_ls, 4)
bench_onnx('d30_ls', d30_ls, 4)

# Check union of flow_phys + direct_v8
with open('/home/noe/coilstellaration-work/train_direct_v8.py') as f:
    src_v8 = f.read().split('def main():')[0]
ns_v8 = {}
exec(src_v8, ns_v8)
forward_v8 = ns_v8['forward_v8']
v8_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/direct_v8_best.pkl', 'rb'))
v8_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v8_ckpt['params'])

f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

@jax.jit
def run_flow(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_v8(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    cx, cy, cz, ci = forward_v8(v8_p, brc, bzs, req)
    return jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class UnionRunner:
    def __init__(self): self.ex = []
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x0 = run_flow(brc, bzs, req)
        if bool(chk30(x0, rc_n, zs_n, req)):
            self.ex.append(0); xf = x0
        else:
            x1 = run_v8(brc, bzs, req)
            self.ex.append(1 if bool(chk30(x1, rc_n, zs_n, req)) else 2)
            xf = x1
        cm_f = np.asarray(xf[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(xf[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = UnionRunner()
all_inst = []
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None)
    all_inst.extend(bs.per_instance)
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'flow + v8 union (~2ms) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | exits={ {k: round(m.ex.count(k)/60,3) for k in set(m.ex)} }', flush=True)
