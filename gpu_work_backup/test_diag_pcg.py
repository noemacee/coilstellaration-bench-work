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

# 1. Benchmark Diagonal-Jacobi PCG (vector multiply instead of 230x230 matmul!)
def pcg_diag_unrolled(A, b, diag_inv, n_iters=16):
    x = jnp.zeros_like(b)
    r = b
    z = diag_inv * r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(n_iters):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = diag_inv * r
        rz_new = jnp.dot(r, z)
        beta = rz_new / (rz + 1e-12)
        p = z + beta * p
        rz = rz_new
    return x

def solver_diag(A, g):
    diag_inv = 1.0 / (jnp.diag(A) + 1e-6)
    return pcg_diag_unrolled(A, -g, diag_inv, n_iters=16)

m_sol = to_onnx(solver_diag, [jax.ShapeDtypeStruct((230, 230), jnp.float32), jax.ShapeDtypeStruct((230,), jnp.float32)], model_name='sol_diag')
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
s_sol = ort.InferenceSession(m_sol.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
inps = {s.name: np.eye(230, dtype=np.float32) if len(s.shape)==2 else np.ones(230, dtype=np.float32) for s in s_sol.get_inputs()}
for _ in range(5): s_sol.run(None, inps)
t0 = time.perf_counter()
for _ in range(50): s_sol.run(None, inps)
print(f'solver_diag (diag + 16 PCG): {(time.perf_counter()-t0)/50*1000:.2f} ms/step', flush=True)

# 2. Test u16, u24, u30 with diag PCG vs blocked_chol PCG on eval_cache
with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
# Replace blocked_cholesky_inv + pcg_solve_unrolled with diag + 16 PCG
src_diag = src_u.replace(
    'P_inv = blocked_cholesky_inv(A)\n            dx = pcg_solve_unrolled(A, -g, P_inv, n_iters=n_pcg)',
    'diag_inv = 1.0 / (jnp.diag(A) + 1e-6)\n            dx = pcg_diag_unrolled(A, -g, diag_inv, n_iters=n_pcg)'
)
# Wait: also check indentation in test_unroll_pcg30.py (there are two calls: line 217 and line 241!)
ns_d = {'pcg_diag_unrolled': pcg_diag_unrolled}
exec(src_u, ns_d)

# Let's check exact lines of blocked_cholesky_inv in test_unroll_pcg30.py if replace didn't hit
print('Has blocked_cholesky_inv in src_diag:', 'blocked_cholesky_inv' in src_diag, flush=True)
