p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

old_oth = """        def other_res(x_in):
            cm_i = x_in[:N_MAX*45].reshape(N_MAX, 3, 15)
            cc0x, cc0y, cc0z = cm_i[:, 0, :] @ B_cc, cm_i[:, 1, :] @ B_cc, cm_i[:, 2, :] @ B_cc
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

            dcx, dcy, dcz = cm_i[:, 0, :] @ dB_cv, cm_i[:, 1, :] @ dB_cv, cm_i[:, 2, :] @ dB_cv
            ddcx, ddcy, ddcz = cm_i[:, 0, :] @ d2B_cv, cm_i[:, 1, :] @ d2B_cv, cm_i[:, 2, :] @ d2B_cv
            cx_n = dcy * ddcz - dcz * ddcy
            cy_n = dcz * ddcx - dcx * ddcz
            cz_n = dcx * ddcy - dcy * ddcx
            spd = jnp.sqrt(dcx*dcx + dcy*dcy + dcz*dcz + 1e-12)
            curv = jnp.where(mask_c[:, None], jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd**3), 0.0) * mr_unit
            r_cc = jnp.sqrt(w[1]) * jnp.maximum(0.0, reqs[0] * 1.10 - min_cc) / reqs[0]
            r_cp = jnp.sqrt(w[2]) * jnp.maximum(0.0, reqs[1] * 1.09 - min_cp) / reqs[1]
            r_cv = (jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]).reshape(-1)
            mean_spd = jnp.mean(spd, axis=1, keepdims=True)
            r_sp = (0.3 * (spd - mean_spd) * mask_c[:, None]).reshape(-1)
            m_wt = jnp.array([0., 0., 0., 0.01, 0.01, 0.02, 0.02, 0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.4, 0.4], jnp.float32)
            r_hf = (cm_i * m_wt[None, None, :] * mask_c[:, None, None]).reshape(-1)
            return jnp.concatenate([jnp.array([r_cc, r_cp]), r_cv, r_sp, r_hf])

        r_oth = other_res(x)
        J_oth = jax.jacfwd(other_res)(x)

        A = J_fe_w.T @ J_fe_w + J_oth.T @ J_oth
        g = J_fe_w.T @ r_fe + J_oth.T @ r_oth"""

new_oth = """        def cc_cp_fn(cm_in):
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
        g_cp = jnp.concatenate([g_cp_cm.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])

        m_wt = jnp.array([0., 0., 0., 0.01, 0.01, 0.02, 0.02, 0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.4, 0.4], jnp.float32)
        def one_coil_res(c45):
            c3 = c45.reshape(3, 15)
            dcx, dcy, dcz = c3[0] @ dB_cv, c3[1] @ dB_cv, c3[2] @ dB_cv
            ddcx, ddcy, ddcz = c3[0] @ d2B_cv, c3[1] @ d2B_cv, c3[2] @ d2B_cv
            cx_n = dcy * ddcz - dcz * ddcy
            cy_n = dcz * ddcx - dcx * ddcz
            cz_n = dcx * ddcy - dcy * ddcx
            spd = jnp.sqrt(dcx*dcx + dcy*dcy + dcz*dcz + 1e-12)
            curv = jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-12) / (spd**3) * mr_unit
            r_cv = jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]
            r_sp = 0.3 * (spd - jnp.mean(spd))
            r_hf = (c3 * m_wt[None, :]).reshape(-1)
            return jnp.concatenate([r_cv, r_sp, r_hf])

        def one_coil_Ag(c45):
            r_c = one_coil_res(c45)
            J_c = jax.jacfwd(one_coil_res)(c45)
            return J_c.T @ J_c, J_c.T @ r_c

        A_coils, g_coils = jax.vmap(one_coil_Ag)(cm.reshape(N_MAX, 45))
        A_coils = A_coils * mask_c[:, None, None].astype(jnp.float32)
        g_coils = g_coils * mask_c[:, None].astype(jnp.float32)
        A_blk = jax.scipy.linalg.block_diag(*[A_coils[i] for i in range(N_MAX)])
        A_full_cm = jnp.zeros((N_V, N_V), jnp.float32).at[:N_MAX*45, :N_MAX*45].set(A_blk)
        g_full_cm = jnp.concatenate([g_coils.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])

        A = J_fe_w.T @ J_fe_w + g_cc[:, None] @ g_cc[None, :] + g_cp[:, None] @ g_cp[None, :] + A_full_cm
        g = J_fe_w.T @ r_fe + r_cc * g_cc + r_cp * g_cp + g_full_cm"""

assert old_oth in s, "old_oth not found"
s = s.replace(old_oth, new_oth)
open(p, "w").write(s)
print("Patched test_fresh_lm_var.py")
