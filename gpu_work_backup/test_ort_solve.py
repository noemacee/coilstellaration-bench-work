import time
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
ns_db = {}; exec(src_d_base, ns_db); mk_pcg = ns_db['make_stage_diag']

src_solve = src_d_base.replace('pcg_diag(A, -g, n_pcg)', 'jnp.linalg.solve(A + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)')
src_solve = src_solve.replace('pcg_diag(A0, -g0, n_pcg)', 'jnp.linalg.solve(A0 + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g0)')
ns_s = {}; exec(src_solve, ns_s); mk_solve = ns_s['make_stage_diag']

specs_st = [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
]

def bench(name, fn):
    try:
        m = to_onnx(lambda x, w, l, r, z, q: fn(x, w, l, r, z, q, 4)[0], specs_st, model_name=name)
        so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
        sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
        feed = {inp.name: np.full([d for d in inp.shape], 0.1, np.float32) for inp in sess.get_inputs()}
        for _ in range(3): sess.run(None, feed)
        t0 = time.perf_counter()
        for _ in range(15): sess.run(None, feed)
        print(f'ORT {name:18s}: {(time.perf_counter()-t0)/15*1000:.2f} ms', flush=True)
    except Exception as e:
        print(f'ORT {name:18s}: FAILED ({e})', flush=True)

bench('d24_pcg12_4', mk_pcg(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12))
bench('d30_pcg12_4', mk_pcg(30, 30, 32, Pcc=96, Pcv=144, n_pcg=12))
bench('d24_solve_4', mk_solve(24, 24, 32, Pcc=96, Pcv=144, n_pcg=1))
bench('d30_solve_p40_4', mk_solve(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1))
