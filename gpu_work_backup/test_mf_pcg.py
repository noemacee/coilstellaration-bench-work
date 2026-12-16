import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort

import train_distill as td
from export_pcg_v2 import make_stage_v2
from mf_pcg import make_stage_mf

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

ds = pickle.load(open(Path.home() / "coilstellaration-work" / "eval_cache" / "fixed_shape_tight_n20.pkl", "rb"))
brc = ds[0].boundary.r_cos.astype(np.float32)
bzs = ds[0].boundary.z_sin.astype(np.float32)
req = np.array([
    ds[0].requirement_metrics.min_normalized_coil_to_coil_distance,
    ds[0].requirement_metrics.min_normalized_coil_to_plasma_distance,
    ds[0].requirement_metrics.max_normalized_coil_curvature,
    ds[0].requirement_metrics.max_normalized_field_error,
], np.float32)
cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(req), 9)
x0 = np.array(jnp.concatenate([cm.reshape(-1), cur / 1e5]), np.float32)
rc_n, zs_n = np.array(rc_n, np.float32), np.array(zs_n, np.float32)
w0 = np.ones(4, np.float32)
lam0 = np.array(0.05, np.float32)

v2_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)
mf_16 = make_stage_mf(16, 16, 24, Pcc=80, Pcv=160, n_pcg=10)
mf_24 = make_stage_mf(24, 24, 32, Pcc=96, Pcv=160, n_pcg=10)
mf_30 = make_stage_mf(30, 30, 40, Pcc=112, Pcv=160, n_pcg=10)

y_v2 = np.array(v2_30(jnp.asarray(x0), jnp.asarray(w0), jnp.asarray(lam0), jnp.asarray(rc_n), jnp.asarray(zs_n), jnp.asarray(req), 4)[0])
y_mf = np.array(mf_30(jnp.asarray(x0), jnp.asarray(w0), jnp.asarray(lam0), jnp.asarray(rc_n), jnp.asarray(zs_n), jnp.asarray(req), 4)[0])
print(f"Max diff v2_30 vs mf_30 (n_pcg=10): {np.max(np.abs(y_v2 - y_mf)):.6f}")

def bench_onnx(name, fn, specs, feed):
    m = to_onnx(fn, specs, model_name=name)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
    in_map = {inp.name: v for inp, v in zip(sess.get_inputs(), feed)}
    for _ in range(3): sess.run(None, in_map)
    t0 = time.perf_counter()
    for _ in range(10): sess.run(None, in_map)
    dt = (time.perf_counter() - t0) * 100.0
    print(f"{name:30s}: {dt:6.2f} ms", flush=True)

specs_st = [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
]
feed_st = [x0, w0, lam0, rc_n, zs_n, req]
bench_onnx("mf_16 (4 steps)", lambda x, w, l, r, z, q: mf_16(x, w, l, r, z, q, 4)[0], specs_st, feed_st)
bench_onnx("mf_24 (4 steps)", lambda x, w, l, r, z, q: mf_24(x, w, l, r, z, q, 4)[0], specs_st, feed_st)
bench_onnx("mf_30 (4 steps)", lambda x, w, l, r, z, q: mf_30(x, w, l, r, z, q, 4)[0], specs_st, feed_st)
