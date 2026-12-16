import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import diag_loss_and_fb, apply_c11

v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))['params'])
v11_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v11_best.pkl', 'rb'))
v11_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v11_ckpt['params'])
print('corrector_v11 step:', v11_ckpt['step'], 'held-out val strict:', v11_ckpt['strict'], 'val loss:', v11_ckpt['val'], flush=True)

def run_v11_fn(brc, bzs, req, n_rounds=2):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v9_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(n_rounds):
        g_coil, field, slack_k = diag_loss_and_fb(y, rc_n, zs_n, req)
        y = apply_c11(v11_p, toks, y, g_coil, field, slack_k)
    cm = y[:225].reshape(5, 3, 15) * R0
    cur = y[225:] * 1e5 * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)]
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for nr in (1, 2):
    m = to_onnx(lambda rc, zs, q, nr=nr: run_v11_fn(rc, zs, q, nr), specs, model_name=f'v11_r{nr}')
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    inps = {s.name: np.ones(s.shape, np.float32) for s in sess.get_inputs()}
    for _ in range(3): sess.run(None, inps)
    t0 = time.perf_counter()
    for _ in range(50): sess.run(None, inps)
    print(f'ONNX v11 ({nr} rounds) CPU latency: {(time.perf_counter()-t0)/50*1000:.3f} ms', flush=True)

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
cache = {}
for nr in (1, 2, 3):
    j_fn = jax.jit(lambda rc, zs, q, nr=nr: run_v11_fn(rc, zs, q, nr))
    class R:
        def run(self, inp):
            cx, cy, cz, ci = j_fn(jnp.asarray(inp['boundary_r_cos'], jnp.float32), jnp.asarray(inp['boundary_z_sin'], jnp.float32), jnp.asarray(inp['requirement_metrics'], jnp.float32))
            return {'coil_x_n': np.asarray(cx), 'coil_y_n': np.asarray(cy), 'coil_z_n': np.asarray(cz), 'currents': np.asarray(ci)}
    m = R()
    all_inst, by_s = [], {}
    for s in ('loose', 'medium', 'tight'):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        by_s[s] = sm['strict_feasibility']
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f'v11 ({nr} rounds) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
