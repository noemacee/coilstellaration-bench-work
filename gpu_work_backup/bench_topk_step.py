import time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
ort.set_default_logger_severity(3)

# 5-step Blocked Cholesky for N=230 (B=46, 230 = 5 * 46, ZERO padding!)
def blocked_cholesky_b46(A, b):
    N = 230
    B = 46
    nb = 5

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

    def tri_solve_lower_vec(L_bb, rhs):
        y = jnp.zeros_like(rhs)
        for i in range(B):
            acc = rhs[i] - (jnp.dot(L_bb[i, :i], y[:i]) if i > 0 else 0.0)
            y = y.at[i].set(acc / L_bb[i, i])
        return y

    def tri_solve_upper_vec(U_bb, rhs):
        x = jnp.zeros_like(rhs)
        for i in range(B - 1, -1, -1):
            acc = rhs[i] - (jnp.dot(U_bb[i, i+1:], x[i+1:]) if i + 1 < B else 0.0)
            x = x.at[i].set(acc / U_bb[i, i])
        return x

    L_full = jnp.zeros((N, N), dtype=A.dtype)
    def body_chol(k, state):
        Am, Lm = state
        start = k * B
        Abb = jax.lax.dynamic_slice(Am, (start, start), (B, B))
        Lbb = chol_small(Abb)
        row_mask = (jnp.arange(N) >= start + B).astype(A.dtype)[:, None]
        panel = jax.lax.dynamic_slice(Am, (0, start), (N, B)) * row_mask
        L_panel = tri_solve_lower_T(Lbb, panel) * row_mask
        Lm = jax.lax.dynamic_update_slice(Lm, L_panel, (0, start))
        Lm = jax.lax.dynamic_update_slice(Lm, Lbb, (start, start))
        Am = Am - L_panel @ L_panel.T
        return (Am, Lm)

    _, L_full = jax.lax.fori_loop(0, nb, body_chol, (A, L_full))

    def body_fwd(k, y):
        start = k * B
        Lbb = jax.lax.dynamic_slice(L_full, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(b, (start,), (B,))
        prev = jax.lax.dynamic_slice(L_full, (start, 0), (B, N)) @ y
        yb = tri_solve_lower_vec(Lbb, rhs - prev)
        return jax.lax.dynamic_update_slice(y, yb, (start,))

    y = jax.lax.fori_loop(0, nb, body_fwd, jnp.zeros((N,), dtype=b.dtype))
    LT = L_full.T

    def body_bwd(k_rev, x):
        k = nb - 1 - k_rev
        start = k * B
        Ubb = jax.lax.dynamic_slice(LT, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(y, (start,), (B,))
        prev = jax.lax.dynamic_slice(LT, (start, 0), (B, N)) @ x
        xb = tri_solve_upper_vec(Ubb, rhs - prev)
        return jax.lax.dynamic_update_slice(x, xb, (start,))

    return jax.lax.fori_loop(0, nb, body_bwd, jnp.zeros((N,), dtype=b.dtype))

rng = np.random.default_rng(0)
X = rng.normal(size=(230, 230)).astype(np.float32)
A_np = (X.T @ X + 5.0 * np.eye(230)).astype(np.float32)
b_np = rng.normal(size=(230,)).astype(np.float32)
ref = np.linalg.solve(A_np, b_np)

m_chol = to_onnx(blocked_cholesky_b46, [jax.ShapeDtypeStruct((230, 230), jnp.float32), jax.ShapeDtypeStruct((230,), jnp.float32)], model_name="bchol46")
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
s_chol = ort.InferenceSession(m_chol.SerializeToString(), opts, providers=["CPUExecutionProvider"])
ins = [i.name for i in s_chol.get_inputs()]
for _ in range(3):
    s_chol.run(None, {ins[0]: A_np, ins[1]: b_np})
t0 = time.perf_counter()
for _ in range(20):
    res = s_chol.run(None, {ins[0]: A_np, ins[1]: b_np})[0]
print(f"B=46 (5-step) Blocked Cholesky ORT 1-thread: {(time.perf_counter()-t0)/20*1000:.2f} ms | err={np.max(np.abs(res - ref)):.2e}")

# Benchmark top-K J_fe at S=576, P=32, K_top=96!
S, P, K_top = 576, 32, 96
def topk_jfe(cm, ci, surf_pts, surf_n, B_coil, dB_coil, R_sym, R_sym_T, s_sym):
    dt_w = jnp.float32(2.0 * np.pi / P)
    c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)
    dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt_w
    all_pts = (R_sym @ c0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
    all_dl = (R_sym @ dc0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
    # Forward fe on all S=576 points
    diff = surf_pts[:, None, :] - all_pts[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    cr = jnp.cross(all_dl[None, :, :], diff)
    ww = (all_I[None, :] * inv_r3)[:, :, None]
    B = jnp.sum(cr * ww, axis=1)
    B2 = jnp.sum(B * B, axis=-1) + 1e-8
    inv_B = jax.lax.rsqrt(B2)
    Bn = jnp.sum(B * surf_n, axis=-1)
    fe = Bn * inv_B
    # Select top K_top worst |fe| points for Jacobian!
    _, top_idx = jax.lax.top_k(jnp.abs(fe), K_top)
    fe_t = fe[top_idx]
    sn_t = surf_n[top_idx]
    B_t = B[top_idx]
    B2_t = B2[top_idx]
    inv_B_t = inv_B[top_idx]
    Bn_t = Bn[top_idx]
    diff_t = diff[top_idx]
    d2_t = d2[top_idx]
    inv_r3_t = inv_r3[top_idx]
    cr_t = cr[top_idx]
    ww_t = ww[top_idx]

    u = (sn_t * inv_B_t[:, None]) - ((Bn_t * inv_B_t / B2_t)[:, None] * B_t)
    ucr = jnp.sum(u[:, None, :] * cr_t, axis=-1)
    J_ci = jnp.sum((ucr * inv_r3_t).reshape(K_top, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
    g_dl = jnp.cross(diff_t, u[:, None, :]) * ww_t
    g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww_t - (3.0 * ucr * all_I[None, :] * inv_r3_t / d2_t)[:, :, None] * diff_t)
    g_p_k = g_pts.reshape(K_top, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, K_top * 5 * P)
    g_d_k = g_dl.reshape(K_top, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, K_top * 5 * P)
    g_c0 = jnp.sum(jnp.matmul(R_sym_T, g_p_k), axis=0).reshape(3, K_top, 5, P).transpose(1, 2, 0, 3).reshape(K_top * 5 * 3, P)
    g_dc0 = (jnp.sum(jnp.matmul(R_sym_T, g_d_k), axis=0).reshape(3, K_top, 5, P).transpose(1, 2, 0, 3).reshape(K_top * 5 * 3, P)) * dt_w
    J_cm = (g_c0 @ B_coil.T + g_dc0 @ dB_coil.T).reshape(K_top, 225)
    return fe_t, jnp.concatenate([J_cm, J_ci], axis=-1)

specs = [
    jax.ShapeDtypeStruct((5, 3, 15), jnp.float32),
    jax.ShapeDtypeStruct((5,), jnp.float32),
    jax.ShapeDtypeStruct((S, 3), jnp.float32),
    jax.ShapeDtypeStruct((S, 3), jnp.float32),
    jax.ShapeDtypeStruct((15, P), jnp.float32),
    jax.ShapeDtypeStruct((15, P), jnp.float32),
    jax.ShapeDtypeStruct((6, 3, 3), jnp.float32),
    jax.ShapeDtypeStruct((6, 3, 3), jnp.float32),
    jax.ShapeDtypeStruct((6,), jnp.float32),
]
m_jfe = to_onnx(topk_jfe, specs, model_name="topk_jfe")
s_jfe = ort.InferenceSession(m_jfe.SerializeToString(), opts, providers=["CPUExecutionProvider"])
ins_j = [rng.normal(size=sp.shape).astype(np.float32) * 0.1 for sp in specs]
feed_j = {inp.name: val for inp, val in zip(s_jfe.get_inputs(), ins_j)}
for _ in range(3):
    s_jfe.run(None, feed_j)
t0 = time.perf_counter()
for _ in range(15):
    s_jfe.run(None, feed_j)
print(f"Top-K(96) J_fe at S=576 P=32 ORT 1-thread: {(time.perf_counter()-t0)/15*1000:.2f} ms")
