import time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
ort.set_default_logger_severity(3)

def blocked_cholesky_solve(A, b):
    N = A.shape[0]
    B = 16
    M = ((N + B - 1) // B) * B  # 240
    Ap = jnp.eye(M, dtype=A.dtype)
    Ap = Ap.at[:N, :N].set(A)
    bp = jnp.zeros((M,), dtype=b.dtype)
    bp = bp.at[:N].set(b)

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
        # R is (M, B). We want L_panel = R @ L_bb^{-T}, so L_bb @ L_panel^T = R^T
        Rt = R.T  # (B, M)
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

    nb = M // B
    L_full = jnp.zeros((M, M), dtype=A.dtype)

    def body_chol(k, state):
        Am, Lm = state
        start = k * B
        Abb = jax.lax.dynamic_slice(Am, (start, start), (B, B))
        Lbb = chol_small(Abb)
        Lm = jax.lax.dynamic_update_slice(Lm, Lbb, (start, start))
        row_mask = (jnp.arange(M) >= start + B).astype(A.dtype)[:, None]
        panel = jax.lax.dynamic_slice(Am, (0, start), (M, B)) * row_mask
        L_panel = tri_solve_lower_T(Lbb, panel) * row_mask
        # Add L_panel into Lm[:, start:start+B] (note: Lbb is only in [start:start+B], L_panel is in [start+B:])
        Lm = jax.lax.dynamic_update_slice(Lm, Lbb + jax.lax.dynamic_slice(L_panel, (start, 0), (B, B)), (start, start))
        # Wait: dynamic_update_slice(Lm, L_panel, (0, start)) would overwrite Lbb with 0! Instead set L_panel[start:start+B] = Lbb!
        # Even simpler: update Lm[:, start:start+B] with L_panel, then overwrite (start, start) with Lbb!
        Am = Am - L_panel @ L_panel.T
        return (Am, Lm)

    def body_chol_fixed(k, state):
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

    _, L_full = jax.lax.fori_loop(0, nb, body_chol_fixed, (Ap, L_full))

    def body_fwd(k, y):
        start = k * B
        Lbb = jax.lax.dynamic_slice(L_full, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(bp, (start,), (B,))
        prev = jax.lax.dynamic_slice(L_full, (start, 0), (B, M)) @ y
        yb = tri_solve_lower_vec(Lbb, rhs - prev)
        return jax.lax.dynamic_update_slice(y, yb, (start,))

    y = jax.lax.fori_loop(0, nb, body_fwd, jnp.zeros((M,), dtype=b.dtype))

    LT = L_full.T
    def body_bwd(k_rev, x):
        k = nb - 1 - k_rev
        start = k * B
        Ubb = jax.lax.dynamic_slice(LT, (start, start), (B, B))
        rhs = jax.lax.dynamic_slice(y, (start,), (B,))
        prev = jax.lax.dynamic_slice(LT, (start, 0), (B, M)) @ x
        xb = tri_solve_upper_vec(Ubb, rhs - prev)
        return jax.lax.dynamic_update_slice(x, xb, (start,))

    x = jax.lax.fori_loop(0, nb, body_bwd, jnp.zeros((M,), dtype=b.dtype))
    return x[:N]

rng = np.random.default_rng(0)
X = rng.normal(size=(230, 230)).astype(np.float32)
A_np = (X.T @ X + 5.0 * np.eye(230)).astype(np.float32)
b_np = rng.normal(size=(230,)).astype(np.float32)
ref = np.linalg.solve(A_np, b_np)
out = np.asarray(blocked_cholesky_solve(jnp.asarray(A_np), jnp.asarray(b_np)))
print("Blocked Cholesky max abs err vs np.linalg.solve:", np.max(np.abs(out - ref)))

A_spec = jax.ShapeDtypeStruct((230, 230), jnp.float32)
b_spec = jax.ShapeDtypeStruct((230,), jnp.float32)
model = to_onnx(blocked_cholesky_solve, [A_spec, b_spec], model_name="bchol")
sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 1
sess = ort.InferenceSession(model.SerializeToString(), sess_opts, providers=["CPUExecutionProvider"])
in_names = [i.name for i in sess.get_inputs()]
for _ in range(3):
    sess.run(None, {in_names[0]: A_np, in_names[1]: b_np})
t0 = time.perf_counter()
for _ in range(20):
    res = sess.run(None, {in_names[0]: A_np, in_names[1]: b_np})[0]
dt = (time.perf_counter() - t0) / 20 * 1000
print(f"Blocked Cholesky (B=16, 15 steps) ORT CPU 1-thread: {dt:.2f} ms | err={np.max(np.abs(res - ref)):.2e}")

# Also benchmark J_fe at S=256, P=20 and S=324, P=24 with flat matmuls!
for S, P in [(256, 20), (324, 24)]:
    def jfe_flat(cm, ci, surf_pts, surf_n, B_coil, dB_coil, R_sym, s_sym):
        # cm: (5, 3, 15), ci: (5,), surf_pts: (S, 3), surf_n: (S, 3)
        dt_w = jnp.float32(2.0 * np.pi / P)
        # c0 = cm @ B_coil -> (5, 3, P) -> transpose (5, P, 3)
        c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)  # (5, P, 3)
        dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt_w
        # Symmetry: R_sym (6, 3, 3) @ c0 (5, P, 3)^T -> reshape (6, 5*P, 3)
        # Flatten c0 to (5*P, 3) and multiply R_sym[:, None] -> (6, 3, 3) @ (3, 5*P)
        c0_flat = c0.reshape(5 * P, 3).T  # (3, 5*P)
        dc0_flat = dc0.reshape(5 * P, 3).T
        all_pts = (R_sym @ c0_flat).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
        all_dl = (R_sym @ dc0_flat).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
        diff = surf_pts[:, None, :] - all_pts[None, :, :]  # (S, 30P, 3)
        d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
        inv_r3 = jax.lax.rsqrt(d2) / d2
        cr = jnp.cross(all_dl[None, :, :], diff)
        ww = (all_I[None, :] * inv_r3)[:, :, None]
        B = jnp.sum(cr * ww, axis=1)
        B2 = jnp.sum(B * B, axis=-1) + 1e-8
        inv_B = jax.lax.rsqrt(B2)
        Bn = jnp.sum(B * surf_n, axis=-1)
        fe = Bn * inv_B
        u = (surf_n * inv_B[:, None]) - ((Bn * inv_B / B2)[:, None] * B)
        ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
        J_ci = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
        g_dl = jnp.cross(diff, u[:, None, :]) * ww  # (S, 30P, 3)
        g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
        # Fold R_sym^T: g_pts is (S, 6, 5*P, 3) -> R_sym^T (6, 3, 3)
        # Flatten S*(5*P) for each sym k: (6, 3, 3)^T @ (6, 3, S*5*P)
        g_p_k = g_pts.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        g_d_k = g_dl.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        R_sym_T = R_sym.transpose(0, 2, 1)
        g_c0 = jnp.sum(jnp.matmul(R_sym_T, g_p_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)
        g_dc0 = (jnp.sum(jnp.matmul(R_sym_T, g_d_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)) * dt_w
        J_cm = (g_c0 @ B_coil.T + g_dc0 @ dB_coil.T).reshape(S, 225)
        return fe, jnp.concatenate([J_cm, J_ci], axis=-1)

    specs = [
        jax.ShapeDtypeStruct((5, 3, 15), jnp.float32),
        jax.ShapeDtypeStruct((5,), jnp.float32),
        jax.ShapeDtypeStruct((S, 3), jnp.float32),
        jax.ShapeDtypeStruct((S, 3), jnp.float32),
        jax.ShapeDtypeStruct((15, P), jnp.float32),
        jax.ShapeDtypeStruct((15, P), jnp.float32),
        jax.ShapeDtypeStruct((6, 3, 3), jnp.float32),
        jax.ShapeDtypeStruct((6,), jnp.float32),
    ]
    m_jfe = to_onnx(jfe_flat, specs, model_name=f"jfe_{S}_{P}")
    s_jfe = ort.InferenceSession(m_jfe.SerializeToString(), sess_opts, providers=["CPUExecutionProvider"])
    ins = [rng.normal(size=sp.shape).astype(np.float32) for sp in specs]
    feed = {inp.name: val for inp, val in zip(s_jfe.get_inputs(), ins)}
    for _ in range(3):
        s_jfe.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20):
        s_jfe.run(None, feed)
    dt_jfe = (time.perf_counter() - t0) / 20 * 1000
    print(f"Flat J_fe (S={S}, P={P}) ORT CPU 1-thread: {dt_jfe:.2f} ms")
