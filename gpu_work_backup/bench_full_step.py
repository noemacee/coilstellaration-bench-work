import time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
ort.set_default_logger_severity(3)

# Blocked Cholesky B=24 -> 10 steps for N=230 (M=240)!
def blocked_cholesky_solve_b24(A, b):
    N = A.shape[0]
    B = 24
    M = 240
    Ap = jnp.eye(M, dtype=A.dtype).at[:N, :N].set(A)
    bp = jnp.zeros((M,), dtype=b.dtype).at[:N].set(b)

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

    nb = M // B  # 10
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
for S, P, Pcc, Pcv in [(324, 24, 96, 180), (400, 28, 112, 200)]:
    def one_step(x, surf_pts, surf_n, B_coil, dB_coil, B_cc, dB_cv, d2B_cv, R_sym, R_sym_T, s_sym, mask_flat, diag_reg, spec_r):
        dt_w = jnp.float32(2.0 * np.pi / P)
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5

        # SGEMM pairwise distances!
        c_pts_cc = jnp.matmul(cm, B_cc).transpose(0, 2, 1)  # (5, Pcc, 3)
        c_flat = c_pts_cc.reshape(5 * Pcc, 3)  # (5Pcc, 3)
        all_cc_flat = (R_sym @ c_flat.T).transpose(0, 2, 1).reshape(30 * Pcc, 3)
        c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
        a_sq = jnp.sum(all_cc_flat * all_cc_flat, axis=-1)[None, :]
        dist_cc = c_sq + a_sq - 2.0 * (c_flat @ all_cc_flat.T) + mask_flat
        idx_cc = jnp.argmin(dist_cc.reshape(5, Pcc, 30 * Pcc), axis=-1)
        s_sq = jnp.sum(surf_pts * surf_pts, axis=-1, keepdims=True)
        idx_cp = jnp.argmin(s_sq + a_sq - 2.0 * (surf_pts @ all_cc_flat.T), axis=-1)

        # 1. fe (flat matmuls)
        c0 = jnp.matmul(cm, B_coil).transpose(0, 2, 1)
        dc0 = jnp.matmul(cm, dB_coil).transpose(0, 2, 1) * dt_w
        all_pts = (R_sym @ c0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
        all_dl = (R_sym @ dc0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * P, 3)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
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
        fe_v = jax.nn.relu((jnp.abs(fe) - 0.02) / 0.03)
        r_fe = 0.02 * (fe / 0.03) + 30.0 * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / 0.03 + 30.0 * jnp.where(jnp.abs(fe) > 0.02, 1.0 / 0.03, 0.0)
        u = ((surf_n * inv_B[:, None]) - ((Bn * inv_B / B2)[:, None] * B)) * dr_dfe[:, None]
        ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
        J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
        g_dl = jnp.cross(diff, u[:, None, :]) * ww
        g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
        g_p_k = g_pts.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        g_d_k = g_dl.reshape(S, 6, 5 * P, 3).transpose(1, 3, 0, 2).reshape(6, 3, S * 5 * P)
        g_c0 = jnp.sum(jnp.matmul(R_sym_T, g_p_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)
        g_dc0 = (jnp.sum(jnp.matmul(R_sym_T, g_d_k), axis=0).reshape(3, S, 5, P).transpose(1, 2, 0, 3).reshape(S * 5 * 3, P)) * dt_w
        J_cm_fe = (g_c0 @ B_coil.T + g_dc0 @ dB_coil.T).reshape(S, 225)
        J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

        # 2. Block-sparse curv: (5, Pcv, 45) -> batched JTJ_cv (5, 45, 45) -> block_diag!
        dc = jnp.matmul(cm, dB_cv).transpose(0, 2, 1)
        d2c = jnp.matmul(cm, d2B_cv).transpose(0, 2, 1)
        spd2 = jnp.sum(dc * dc, axis=-1) + 1e-8
        spd = jnp.sqrt(spd2)
        cr_cv = jnp.cross(dc, d2c, axis=-1)
        cr_norm = jnp.sqrt(jnp.sum(cr_cv * cr_cv, axis=-1) + 1e-10)
        curv = cr_norm / (spd * spd2)
        cv_v = jax.nn.relu((curv - 0.45) / 0.5)
        r_cv = 40.0 * cv_v  # (5, Pcv)
        w_cv_act = jnp.where(curv > 0.45, 40.0 / 0.5, 0.0)
        v_cr = cr_cv * (w_cv_act / (cr_norm * spd * spd2))[:, :, None]
        g_d2c = jnp.cross(v_cr, dc, axis=-1)
        g_dc = jnp.cross(d2c, v_cr, axis=-1) - (3.0 * w_cv_act * curv / spd2)[:, :, None] * dc
        J_cv_n = (g_dc[:, :, :, None] * dB_cv.T[None, :, None, :] + g_d2c[:, :, :, None] * d2B_cv.T[None, :, None, :]).reshape(5, Pcv, 45)
        JTJ_cv_blocks = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n)  # (5, 45, 45)
        g_cv_cm = jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]).reshape(225)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

        # 3. cp (1 coil per point)
        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc_flat[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0 * diff_cp0, axis=-1) + 1e-8)
        cp_v = jax.nn.relu((0.32 - d_cp) / 0.3)
        r_cp = 35.0 * cp_v
        g_cp_pt = jnp.where(d_cp < 0.32, 35.0 / 0.3 / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.sum(R_sym[cp_k] * g_cp_pt[:, None, :], axis=-1)
        B_cp = B_cc[:, cp_q].T
        J_cp_cm = (jnp.eye(5, dtype=jnp.float32)[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225)

        # 4. cc
        coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
        sym_k, prim_j = coil_j // 5, coil_j % 5
        diff_cc0 = c_pts_cc - all_cc_flat[coil_j * Pcc + node_q]
        d_cc = jnp.sqrt(jnp.sum(diff_cc0 * diff_cc0, axis=-1) + 1e-10)
        cc_v = jax.nn.relu((0.22 - d_cc) / 0.2)
        r_cc = (50.0 * cc_v).reshape(-1)
        g_cc_pt = jnp.where(d_cc < 0.22, -50.0 / 0.2 / d_cc, 0.0)[:, :, None] * diff_cc0
        J_cc_i = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
        g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
        B_q = B_cc[:, node_q].transpose(1, 2, 0)
        J_cc_j = jnp.eye(5, dtype=jnp.float32)[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q[:, :, None, None, :])
        J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)

        JTJ_cm = J_cp_cm.T @ J_cp_cm + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(spec_r**2)
        JTJ = J_fe.T @ J_fe
        JTJ = JTJ.at[:225, :225].add(JTJ_cm)
        JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
        g_cm = J_cp_cm.T @ r_cp + J_cc_cm.T @ r_cc + g_cv_cm + (spec_r**2) * x[:225]
        g = J_fe.T @ r_fe
        g = g.at[:225].add(g_cm)
        A = JTJ + jnp.float32(0.05) * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
        return x + blocked_cholesky_solve_b24(A, -g)

    specs = [
        jax.ShapeDtypeStruct((230,), jnp.float32),
        jax.ShapeDtypeStruct((S, 3), jnp.float32),
        jax.ShapeDtypeStruct((S, 3), jnp.float32),
        jax.ShapeDtypeStruct((15, P), jnp.float32),
        jax.ShapeDtypeStruct((15, P), jnp.float32),
        jax.ShapeDtypeStruct((15, Pcc), jnp.float32),
        jax.ShapeDtypeStruct((15, Pcv), jnp.float32),
        jax.ShapeDtypeStruct((15, Pcv), jnp.float32),
        jax.ShapeDtypeStruct((6, 3, 3), jnp.float32),
        jax.ShapeDtypeStruct((6, 3, 3), jnp.float32),
        jax.ShapeDtypeStruct((6,), jnp.float32),
        jax.ShapeDtypeStruct((5 * Pcc, 30 * Pcc), jnp.float32),
        jax.ShapeDtypeStruct((230,), jnp.float32),
        jax.ShapeDtypeStruct((225,), jnp.float32),
    ]
    m = to_onnx(one_step, specs, model_name=f"step_{S}_{P}")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    ins = [rng.normal(size=sp.shape).astype(np.float32) * 0.1 for sp in specs]
    feed = {inp.name: val for inp, val in zip(sess.get_inputs(), ins)}
    for _ in range(3):
        sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(15):
        sess.run(None, feed)
    dt = (time.perf_counter() - t0) / 15 * 1000
    print(f"Full optimized 1 LM step (S={S}, P={P}, Pcc={Pcc}, Pcv={Pcv}, B=24): {dt:.2f} ms")
