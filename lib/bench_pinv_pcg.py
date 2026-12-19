import time, numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
ort.set_default_logger_severity(3)

def blocked_cholesky_inv(A):
    N = 230
    B = 16
    M = 240
    Ap = jnp.eye(M, dtype=A.dtype).at[:N, :N].set(A)

    def chol_small(X):
        L = jnp.zeros_like(X)
        for i in range(B):
            s = X[i, i] - (jnp.sum(L[i, :i] ** 2) if i > 0 else 0.0)
            L_ii = jnp.sqrt(jnp.maximum(s, 1e-12))
            L = L.at[i, i].set(L_ii)
            if i + 1 < B:
                row_dots = (L[i+1:, :i] @ L[i, :i]) if i > 0 else 0.0
                L = L.at[i+1:, i].set((X[i+1:, i] - row_dots) / L_ii)
        return L

    def tri_solve_lower_T(L_bb, R):
        Rt = R.T
        Y = jnp.zeros_like(Rt)
        for i in range(B):
            acc = Rt[i] - (L_bb[i, :i] @ Y[:i] if i > 0 else 0.0)
            Y = Y.at[i].set(acc / L_bb[i, i])
        return Y.T

    nb = M // B  # 15
    L_full = jnp.zeros((M, M), dtype=A.dtype)
    def body_chol(k, state):
        Am, Lm = state
        start = k * B
        Abb = jax.lax.dynamic_slice(Am, (start, start), (B, B))
        Lbb = chol_small(Abb)
        row_mask = (jnp.arange(M) >= start + B).astype(A.dtype)[:, None]
        panel = jax.lax.dynamic_slice(Am, (0, start), (M, B)) * row_mask
        L_panel = tri_solve_lower_T(Lbb, panel) * row_mask
        Lm = jax.lax.dynamic_update_slice(Lm, L_panel, (0, start))
        Lm = jax.lax.dynamic_update_slice(Lm, Lbb, (start, start))
        Am = Am - L_panel @ L_panel.T
        return (Am, Lm)

    _, L_full = jax.lax.fori_loop(0, nb, body_chol, (Ap, L_full))

    # Solve L_full @ Y = I_M in 15 block steps!
    def tri_solve_lower_mat(L_bb, rhs_mat):
        Y = jnp.zeros_like(rhs_mat)
        for i in range(B):
            acc = rhs_mat[i] - (L_bb[i, :i] @ Y[:i] if i > 0 else 0.0)
            Y = Y.at[i].set(acc / L_bb[i, i])
        return Y

    I_M = jnp.eye(M, dtype=A.dtype)
    def body_inv(k, Y):
        start = k * B
        Lbb = jax.lax.dynamic_slice(L_full, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(I_M, (start, 0), (B, M))
        prev = jax.lax.dynamic_slice(L_full, (start, 0), (B, M)) @ Y
        yb = tri_solve_lower_mat(Lbb, rhs - prev)
        return jax.lax.dynamic_update_slice(Y, yb, (start, 0))

    L_inv = jax.lax.fori_loop(0, nb, body_inv, jnp.zeros((M, M), dtype=A.dtype))
    A_inv = (L_inv.T @ L_inv)[:N, :N]
    return A_inv

def pcg_solve(A, b, M_inv, n_iters=10):
    M_s = 0.5 * (M_inv + M_inv.T)
    x = M_s @ b
    r = b - A @ x
    z = M_s @ r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(n_iters):
        Ap = A @ p
        pAp = jnp.dot(p, Ap)
        alpha = jnp.where(pAp > 1e-10, rz / jnp.maximum(pAp, 1e-10), 0.0)
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_s @ r
        rz_new = jnp.dot(r, z)
        beta = jnp.where(rz > 1e-10, rz_new / jnp.maximum(rz, 1e-10), 0.0)
        p = z + jnp.clip(beta, 0.0, 10.0) * p
        rz = rz_new
    return jnp.where(jnp.isfinite(x), x, 0.0)

