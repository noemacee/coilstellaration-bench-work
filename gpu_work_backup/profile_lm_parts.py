import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
import train_distill as td
from export_pcg_v2 import make_stage_v2

# Load one sample input
import train_step4_v3_nedo as base
_, val = base.load_data()
brc = np.asarray(val["boundary_r_cos"][0], np.float32)
bzs = np.asarray(val["boundary_z_sin"][0], np.float32)
rq = np.asarray([1.0, 1.0, 3.0, 0.05], np.float32)
nfp = np.array(3, np.int64)
nc = np.array(5, np.int64)

def bench_fn(name, fn, specs, feeds):
    model = to_onnx(fn, specs, model_name=name)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(model.SerializeToString(), sess_options=so, providers=["CPUExecutionProvider"])
    inps = {inp.name: v for inp, v in zip(sess.get_inputs(), feeds)}
    for _ in range(3): sess.run(None, inps)
    t0 = time.perf_counter()
    for _ in range(20): sess.run(None, inps)
    dt = (time.perf_counter() - t0) / 20 * 1000
    print(f"{name:25s}: {dt:6.2f} ms", flush=True)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64)]
feeds = [brc, bzs, rq, nfp, nc]

def fn_init(brc, bzs, rq, nfp, nc):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, rq, 9)
    return cm, cur, R0

bench_fn("init_ws", fn_init, specs, feeds)

s24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
def fn_24_1(brc, bzs, rq, nfp, nc):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, rq, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    x, w, lam = s24(x, jnp.ones(4, jnp.float32), jnp.float32(0.05), rc_n, zs_n, rq, 1)
    return x

def fn_24_4(brc, bzs, rq, nfp, nc):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, rq, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    x, w, lam = s24(x, jnp.ones(4, jnp.float32), jnp.float32(0.05), rc_n, zs_n, rq, 4)
    return x

bench_fn("stage24_1step", fn_24_1, specs, feeds)
bench_fn("stage24_4steps", fn_24_4, specs, feeds)
