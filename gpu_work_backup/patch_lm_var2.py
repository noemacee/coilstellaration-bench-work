p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

# Use pcg_solve (32 iters) in s30 as well, and top-16 jacrev for cc/cp + LM step acceptance!
s = s.replace("for _ in range(24):", "for _ in range(32):")
s = s.replace("s30 = jax.jit(make_stage_var(30, 30, 40, 112, 160, use_pcg=False))",
              "s30 = jax.jit(make_stage_var(30, 30, 40, 112, 160, use_pcg=True))")

old_cccp = """        def cc_cp_fn(cm_in):
            cc0x, cc0y, cc0z = cm_in[:, 0, :] @ B_cc, cm_in[:, 1, :] @ B_cc, cm_in[:, 2, :] @ B_cc
            apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
            apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
            apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
            M_cc = S_MAX * N_MAX * P_cc
            apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
            v_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_cc)).reshape(1, M_cc)
            d2_cp = jnp.where(v_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)
            min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit
            c0xf, c0yf, c0zf = cc0x.reshape(N_MAX * P_cc, 1), cc0y.reshape(N_MAX * P_cc, 1), cc0z.reshape(N_MAX * P_cc, 1)
            c_id = jnp.repeat(jnp.arange(N_MAX), P_cc)[:, None]
            sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_cc)[None, :]
            sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_cc), S_MAX)[None, :]
            v_i = jnp.repeat(mask_c, P_cc)[:, None]
            v_pair = v_i & v_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
            d2_cc = jnp.where(v_pair, (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
            min_cc = jnp.sqrt(jnp.min(d2_cc) + 1e-8) / mr_unit
            r_cc = jnp.sqrt(w[1]) * jnp.maximum(0.0, reqs[0] * 1.10 - min_cc) / reqs[0]
            r_cp = jnp.sqrt(w[2]) * jnp.maximum(0.0, reqs[1] * 1.09 - min_cp) / reqs[1]
            return r_cc, r_cp

        r_cc, g_cc_cm = jax.value_and_grad(lambda c: cc_cp_fn(c)[0])(cm)
        r_cp, g_cp_cm = jax.value_and_grad(lambda c: cc_cp_fn(c)[1])(cm)
        g_cc = jnp.concatenate([g_cc_cm.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])
        g_cp = jnp.concatenate([g_cp_cm.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])"""

new_cccp = """        def topk_cc_cp(cm_in):
            cc0x, cc0y, cc0z = cm_in[:, 0, :] @ B_cc, cm_in[:, 1, :] @ B_cc, cm_in[:, 2, :] @ B_cc
            apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
            apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
            apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
            M_cc = S_MAX * N_MAX * P_cc
            apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
            v_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_cc)).reshape(1, M_cc)
            d2_cp = jnp.where(v_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)
            # Top-16 closest surface-coil pairs
            neg_cp16, _ = jax.lax.top_k(-d2_cp.reshape(-1), 16)
            d_cp16 = jnp.sqrt(jnp.maximum(-neg_cp16, 1e-8)) / mr_unit
            r_cp16 = jnp.sqrt(w[2]) * jnp.maximum(0.0, reqs[1] * 1.09 - d_cp16) / reqs[1]

            c0xf, c0yf, c0zf = cc0x.reshape(N_MAX * P_cc, 1), cc0y.reshape(N_MAX * P_cc, 1), cc0z.reshape(N_MAX * P_cc, 1)
            c_id = jnp.repeat(jnp.arange(N_MAX), P_cc)[:, None]
            sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_cc)[None, :]
            sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_cc), S_MAX)[None, :]
            v_i = jnp.repeat(mask_c, P_cc)[:, None]
            v_pair = v_i & v_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
            d2_cc = jnp.where(v_pair, (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
            neg_cc16, _ = jax.lax.top_k(-d2_cc.reshape(-1), 16)
            d_cc16 = jnp.sqrt(jnp.maximum(-neg_cc16, 1e-8)) / mr_unit
            r_cc16 = jnp.sqrt(w[1]) * jnp.maximum(0.0, reqs[0] * 1.10 - d_cc16) / reqs[0]
            return jnp.concatenate([r_cc16, r_cp16])

        r_cccp = topk_cc_cp(cm)
        J_cccp_cm = jax.jacrev(topk_cc_cp)(cm).reshape(32, N_MAX * 45)
        J_cccp = jnp.concatenate([J_cccp_cm, jnp.zeros((32, N_MAX), jnp.float32)], axis=1)"""

assert old_cccp in s
s = s.replace(old_cccp, new_cccp)

old_Ag = """        A = J_fe_w.T @ J_fe_w + g_cc[:, None] @ g_cc[None, :] + g_cp[:, None] @ g_cp[None, :] + A_full_cm
        g = J_fe_w.T @ r_fe + r_cc * g_cc + r_cp * g_cp + g_full_cm"""

new_Ag = """        A = J_fe_w.T @ J_fe_w + J_cccp.T @ J_cccp + A_full_cm
        g = J_fe_w.T @ r_fe + J_cccp.T @ r_cccp + g_full_cm"""

assert old_Ag in s
s = s.replace(old_Ag, new_Ag)

old_ret = """        dx = dx * jnp.minimum(1.0, 1.5 / dx_norm)
        return x + dx, w, lam * 0.7"""

new_ret = """        dx = dx * jnp.minimum(1.0, 1.5 / dx_norm)
        x_try = x + dx
        # Fast cost check for LM trust region
        def eval_cost(x_in):
            cm_t = x_in[:N_MAX*45].reshape(N_MAX, 3, 15); ci_t = x_in[N_MAX*45:]
            c0x_t, c0y_t, c0z_t = cm_t[:, 0, :] @ B_bs, cm_t[:, 1, :] @ B_bs, cm_t[:, 2, :] @ B_bs
            dc0x_t, dc0y_t, dc0z_t = (cm_t[:, 0, :] @ dB_bs) * dt_bs, (cm_t[:, 1, :] @ dB_bs) * dt_bs, (cm_t[:, 2, :] @ dB_bs) * dt_bs
            px_t = R_sym[:, 0, 0, None, None]*c0x_t + R_sym[:, 0, 1, None, None]*c0y_t + R_sym[:, 0, 2, None, None]*c0z_t
            py_t = R_sym[:, 1, 0, None, None]*c0x_t + R_sym[:, 1, 1, None, None]*c0y_t + R_sym[:, 1, 2, None, None]*c0z_t
            pz_t = R_sym[:, 2, 0, None, None]*c0x_t + R_sym[:, 2, 1, None, None]*c0y_t + R_sym[:, 2, 2, None, None]*c0z_t
            dlx_t = R_sym[:, 0, 0, None, None]*dc0x_t + R_sym[:, 0, 1, None, None]*dc0y_t + R_sym[:, 0, 2, None, None]*dc0z_t
            dly_t = R_sym[:, 1, 0, None, None]*dc0x_t + R_sym[:, 1, 1, None, None]*dc0y_t + R_sym[:, 1, 2, None, None]*dc0z_t
            dlz_t = R_sym[:, 2, 0, None, None]*dc0x_t + R_sym[:, 2, 1, None, None]*dc0y_t + R_sym[:, 2, 2, None, None]*dc0z_t
            I_t = (s_sign[:, None] * ci_t[None, :])[:, :, None] * valid_sc.astype(jnp.float32)
            Mt = S_MAX * N_MAX * P_bs
            rx_t, ry_t, rz_t = sx - px_t.reshape(1, Mt), sy - py_t.reshape(1, Mt), sz - pz_t.reshape(1, Mt)
            r2_t = rx_t*rx_t + ry_t*ry_t + rz_t*rz_t + 1e-12
            wI_t = jnp.broadcast_to(I_t, (S_MAX, N_MAX, P_bs)).reshape(1, Mt) * (jax.lax.rsqrt(r2_t) / r2_t)
            Bx_t = jnp.sum((dly_t.reshape(1, Mt) * rz_t - dlz_t.reshape(1, Mt) * ry_t) * wI_t, axis=1)
            By_t = jnp.sum((dlz_t.reshape(1, Mt) * rx_t - dlx_t.reshape(1, Mt) * rz_t) * wI_t, axis=1)
            Bz_t = jnp.sum((dlx_t.reshape(1, Mt) * ry_t - dly_t.reshape(1, Mt) * rx_t) * wI_t, axis=1)
            fe_t = (Bx_t * nx + By_t * ny + Bz_t * nz) / jnp.sqrt(Bx_t*Bx_t + By_t*By_t + Bz_t*Bz_t + 1e-12)
            c_fe = w[0] * jnp.sum((fe_t / reqs[3])**2)
            c_cccp = jnp.sum(topk_cc_cp(cm_t)**2)
            c_coils = jnp.sum(jax.vmap(one_coil_res)(cm_t.reshape(N_MAX, 45))**2 * mask_c[:, None].astype(jnp.float32))
            return c_fe + c_cccp + c_coils
        c_old = jnp.sum(r_fe**2) + jnp.sum(r_cccp**2) + jnp.sum(jax.vmap(one_coil_res)(cm.reshape(N_MAX, 45))**2 * mask_c[:, None].astype(jnp.float32))
        c_new = eval_cost(x_try)
        acc = c_new < c_old
        return jnp.where(acc, x_try, x), w, jnp.where(acc, jnp.maximum(lam * 0.4, 1e-3), jnp.minimum(lam * 3.5, 20.0))"""

assert old_ret in s
s = s.replace(old_ret, new_ret)
s = s.replace("for i in range(30):", "for i in range(15):")
s = s.replace("30 variable_shape holdout", "15 variable_shape holdout").replace("/30", "/15")
open(p, "w").write(s)
print("Patched!")
