import time
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

def chol_solve_pure(A, b):
    # Pure JAX Cholesky via lax.fori_loop (no custom_linear_solve)
    n = 230
    def body_k(k, L):
        # L[k, k] = sqrt(A[k, k] - sum(L[k, :k]^2))
        row_k = L[k]
        s_diag = jnp.sum(jnp.where(jnp.arange(n) < k, row_k * row_k, 0.0))
        akk = jnp.sqrt(jnp.maximum(A[k, k] - s_diag, 1e-8))
        L = L.at[k, k].set(akk)
        # col_k[i] = (A[i, k] - sum_{j<k} L[i, j]*L[k, j]) / akk for i > k
        mask_j = (jnp.arange(n) < k).astype(jnp.float32)
        dot = L @ (row_k * mask_j)
        col = (A[:, k] - dot) / akk
        mask_i = jnp.arange(n) > k
        return L.at[:, k].set(jnp.where(mask_i, col, L[:, k]))
    L = jax.lax.fori_loop(0, n, body_k, jnp.zeros((n, n), jnp.float32))
    # Forward solve L y = b
    def fwd(i, y):
        s = jnp.dot(L[i], jnp.where(jnp.arange(n) < i, y, 0.0))
        return y.at[i].set((b[i] - s) / L[i, i])
    y = jax.lax.fori_loop(0, n, fwd, jnp.zeros(n, jnp.float32))
    # Backward solve L^T x = y
    def bwd(t, x):
        i = n - 1 - t
        s = jnp.dot(L[:, i], jnp.where(jnp.arange(n) > i, x, 0.0))
        return x.at[i].set((y[i] - s) / L[i, i])
    return jax.lax.fori_loop(0, n, bwd, jnp.zeros(n, jnp.float32))

# Verify accuracy vs numpy
rng = np.random.default_rng(0)
M = rng.standard_normal((230, 230)).astype(np.float32)
A_np = M.T @ M + np.eye(230, dtype=np.float32) * 0.1
b_np = rng.standard_normal(230).astype(np.float32)
x_np = np.linalg.solve(A_np, b_np)
x_jax = np.asarray(chol_solve_pure(jnp.asarray(A_np), jnp.asarray(b_np)))
print('Max diff vs np.linalg.solve:', np.max(np.abs(x_np - x_jax)), flush=True)

specs = [jax.ShapeDtypeStruct((230, 230), jnp.float32), jax.ShapeDtypeStruct((230,), jnp.float32)]
m = to_onnx(chol_solve_pure, specs, model_name='chol230')
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
feed = {sess.get_inputs()[0].name: A_np, sess.get_inputs()[1].name: b_np}
for _ in range(5): out = sess.run(None, feed)[0]
t0 = time.perf_counter()
for _ in range(50): out = sess.run(None, feed)[0]
print(f'ORT chol230: {(time.perf_counter()-t0)/50*1000:.2f} ms | max diff: {np.max(np.abs(x_np - out)):.2e}', flush=True)
