import os, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from export_pcg_v2 import blocked_cholesky_inv
with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src = f.read().split('st_unr =')[0]
ns = {}
exec(src, ns)
pcg_solve_unrolled = ns['pcg_solve_unrolled']

# Test timing of blocked_cholesky_inv + 10 PCG iters on 230x230
def solver_only(A, g):
    P_inv = blocked_cholesky_inv(A)
    return pcg_solve_unrolled(A, -g, P_inv, n_iters=10)

m_sol = to_onnx(solver_only, [jax.ShapeDtypeStruct((230, 230), jnp.float32), jax.ShapeDtypeStruct((230,), jnp.float32)], model_name='sol')
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s_sol = ort.InferenceSession(m_sol.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
inps = {s.name: np.eye(230, dtype=np.float32) if len(s.shape)==2 else np.ones(230, dtype=np.float32) for s in s_sol.get_inputs()}
for _ in range(5): s_sol.run(None, inps)
t0 = time.perf_counter()
for _ in range(50): s_sol.run(None, inps)
print(f'solver_only (blocked_chol + 10 PCG): {(time.perf_counter()-t0)/50*1000:.2f} ms/step', flush=True)

# Test timing of J^T @ J for (2500, 230)
m_jtj = to_onnx(lambda J: J.T @ J, [jax.ShapeDtypeStruct((2500, 230), jnp.float32)], model_name='jtj')
s_jtj = ort.InferenceSession(m_jtj.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
inps_j = {s_jtj.get_inputs()[0].name: np.ones((2500, 230), dtype=np.float32)}
for _ in range(5): s_jtj.run(None, inps_j)
t0 = time.perf_counter()
for _ in range(50): s_jtj.run(None, inps_j)
print(f'J.T @ J (2500, 230): {(time.perf_counter()-t0)/50*1000:.2f} ms/step', flush=True)

# Test timing of J^T @ J for (1200, 230)
m_jtj2 = to_onnx(lambda J: J.T @ J, [jax.ShapeDtypeStruct((1200, 230), jnp.float32)], model_name='jtj2')
s_jtj2 = ort.InferenceSession(m_jtj2.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
inps_j2 = {s_jtj2.get_inputs()[0].name: np.ones((1200, 230), dtype=np.float32)}
for _ in range(5): s_jtj2.run(None, inps_j2)
t0 = time.perf_counter()
for _ in range(50): s_jtj2.run(None, inps_j2)
print(f'J.T @ J (1200, 230): {(time.perf_counter()-t0)/50*1000:.2f} ms/step', flush=True)
