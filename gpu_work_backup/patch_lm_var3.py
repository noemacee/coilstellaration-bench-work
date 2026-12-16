p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

start_marker = "        def topk_cc_cp(cm_in):"
end_marker = "        J_cccp = jnp.concatenate([J_cccp_cm, jnp.zeros((32, N_MAX), jnp.float32)], axis=1)"
i0 = s.index(start_marker)
i1 = s.index(end_marker) + len(end_marker)

analytic_cccp = """        def analytic_cc_cp(cm_in):
            cc0x, cc0y, cc0z = cm_in[:, 0, :] @ B_cc, cm_in[:, 1, :] @ B_cc, cm_in[:, 2, :] @ B_cc
            apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
            apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
            apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
            M_cc = S_MAX * N_MAX * P_cc
            apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
            v_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_cc)).reshape(M_cc)

            # Coil-to-plasma: for each coil point in base half-period (N_MAX*P_cc), find closest surface point
            c0xf, c0yf, c0zf = cc0x.reshape(1, N_MAX * P_cc), cc0y.reshape(1, N_MAX * P_cc), cc0z.reshape(1, N_MAX * P_cc)
            d2_cp0 = (sx - c0xf)**2 + (sy - c0yf)**2 + (sz - c0zf)**2  # (N_S, N_MAX*P_cc)
            idx_s = jnp.argmin(d2_cp0, axis=0)  # (N_MAX*P_cc,)
            d2_cp_min = d2_cp0[idx_s, jnp.arange(N_MAX * P_cc)]
            d_cp = jnp.sqrt(d2_cp_min + 1e-8) / mr_unit
            v_i_flat = jnp.repeat(mask_c, P_cc)
            act_cp = v_i_flat & (d_cp < reqs[1] * 1.09)
            sc_cp = jnp.sqrt(w[2]) / reqs[1]
            r_cp = jnp.where(act_cp, sc_cp * (reqs[1] * 1.09 - d_cp), 0.0)
            inv_dcp = -sc_cp / (jnp.sqrt(d2_cp_min + 1e-8) * mr_unit)
            g_cpx = jnp.where(act_cp, (c0xf[0] - sx[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            g_cpy = jnp.where(act_cp, (c0yf[0] - sy[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            g_cpz = jnp.where(act_cp, (c0zf[0] - sz[idx_s, 0]) * inv_dcp, 0.0).reshape(N_MAX, P_cc)
            # Project onto 15 modes per coil -> (N_MAX, 3, 15)
            J_cp_cm = jnp.stack([g_cpx @ B_cc.T, g_cpy @ B_cc.T, g_cpz @ B_cc.T], axis=1)  # (N_MAX, 3, 15)
            # Each coil point i contributes independently -> A_cp block-diagonal per coil + g_cp
            A_cp_blk = jnp.einsum("cik,cil->ckl", J_cp_cm.reshape(N_MAX, 1, 45), J_cp_cm.reshape(N_MAX, 1, 45)) if False else (
                jnp.matmul(J_cp_cm.reshape(N_MAX, 45, 1), J_cp_cm.reshape(N_MAX, 1, 45))
            )
            g_cp_cm = (r_cp.reshape(N_MAX, P_cc, 1) * J_cp_cm.reshape(N_MAX, 1, 45)) if False else None

            # Coil-to-coil: for each point i in (N_MAX*P_cc), find closest other coil point j in M_cc
            c_id = jnp.repeat(jnp.arange(N_MAX), P_cc)[:, None]
            sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_cc)[None, :]
            sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_cc), S_MAX)[None, :]
            v_pair = v_i_flat[:, None] & v_cc_flat[None, :] & ~((sc_s == 0) & (c_id == sc_c))
            d2_cc = jnp.where(v_pair, (c0xf.T - apxf)**2 + (c0yf.T - apyf)**2 + (c0zf.T - apzf)**2, 1e6)
            idx_j = jnp.argmin(d2_cc, axis=1)
            d2_cc_min = d2_cc[jnp.arange(N_MAX * P_cc), idx_j]
            d_cc = jnp.sqrt(d2_cc_min + 1e-8) / mr_unit
            act_cc = v_i_flat & (d_cc < reqs[0] * 1.10)
            sc_cc = jnp.sqrt(w[1]) / reqs[0]
            r_cc = jnp.where(act_cc, sc_cc * (reqs[0] * 1.10 - d_cc), 0.0)
            inv_dcc = -sc_cc / (jnp.sqrt(d2_cc_min + 1e-8) * mr_unit)
            g_ccx = jnp.where(act_cc, (c0xf[0] - apxf[0, idx_j]) * inv_dcc, 0.0)
            g_ccy = jnp.where(act_cc, (c0yf[0] - apyf[0, idx_j]) * inv_dcc, 0.0)
            g_ccz = jnp.where(act_cc, (c0zf[0] - apzf[0, idx_j]) * inv_dcc, 0.0)
            # Only return total scalar cost + exact block/full gradient via per-point sum? Wait: build (N_MAX*P_cc, N_V) is tiny (8*112 x 368)!
            return r_cp, J_cp_cm, g_cpx, g_cpy, g_cpz, r_cc, g_ccx, g_ccy, g_ccz, idx_j

        # Wait: even simpler! Build exact sparse/dense rows for active cp and cc? Or per-coil A_cp + full g_cp + full g_cc!
        # Let us check: for cp, each point i on coil c only affects coil c!
        # For cc, point i on coil c_i and point j on (s_j, c_j) -> at most 2 coils per pair!
        r_cp_v, J_cp_cm, g_cpx, g_cpy, g_cpz, r_cc_v, g_ccx, g_ccy, g_ccz, idx_j = analytic_cc_cp(cm)
        # Per-point J_cp row: for point (c, p), derivative wrt cm[c] is g_cp[c,p] * B_cc[:, p]!
        B_cc_T = B_cc.T  # (P_cc, 15)
        J_cp_pts = jnp.stack([
            g_cpx[:, :, None] * B_cc_T[None, :, :],
            g_cpy[:, :, None] * B_cc_T[None, :, :],
            g_cpz[:, :, None] * B_cc_T[None, :, :],
        ], axis=2).reshape(N_MAX, P_cc, 45)
        A_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), J_cp_pts)  # (N_MAX, 45, 45)
        g_cp_coils = jnp.matmul(J_cp_pts.transpose(0, 2, 1), r_cp_v.reshape(N_MAX, P_cc, 1))[:, :, 0]  # (N_MAX, 45)

        # For cc: gradient wrt coil c_i + symmetric coil (s_j, c_j)
        # Map j in [0, S_MAX*N_MAX*P_cc) -> (s_j, c_j, p_j)
        s_j = idx_j // (N_MAX * P_cc)
        rem_j = idx_j % (N_MAX * P_cc)
        c_j = rem_j // P_cc
        p_j = rem_j % P_cc
        # World grad on point j is -(g_ccx, g_ccy, g_ccz); local grad on c_j is R_sym[s_j].T @ (-g_cc)
        g_w_j = jnp.stack([-g_ccx, -g_ccy, -g_ccz], axis=-1)  # (N_MAX*P_cc, 3)
        g_loc_j = jnp.matmul(R_sym[s_j].transpose(0, 2, 1), g_w_j[:, :, None])[:, :, 0]  # (N_MAX*P_cc, 3)
        # Build J_cc_pts (N_MAX*P_cc, N_MAX, 45): scatter i -> c_i and j -> c_j
        c_i_idx = jnp.repeat(jnp.arange(N_MAX), P_cc)
        p_i_idx = jnp.tile(jnp.arange(P_cc), N_MAX)
        row_i = (jnp.stack([g_ccx, g_ccy, g_ccz], axis=-1)[:, :, None] * B_cc_T[p_i_idx][:, None, :]).reshape(N_MAX * P_cc, 45)
        row_j = (g_loc_j[:, :, None] * B_cc_T[p_j][:, None, :]).reshape(N_MAX * P_cc, 45)
        J_cc_full = jnp.zeros((N_MAX * P_cc, N_MAX, 45), jnp.float32)
        J_cc_full = J_cc_full.at[jnp.arange(N_MAX * P_cc), c_i_idx].add(row_i)
        J_cc_full = J_cc_full.at[jnp.arange(N_MAX * P_cc), c_j].add(row_j)
        J_cc_mat = jnp.concatenate([J_cc_full.reshape(N_MAX * P_cc, N_MAX * 45), jnp.zeros((N_MAX * P_cc, N_MAX), jnp.float32)], axis=1)"""

s = s[:i0] + analytic_cccp + s[i1:]

s = s.replace(
    "A = J_fe_w.T @ J_fe_w + J_cccp.T @ J_cccp + A_full_cm\n        g = J_fe_w.T @ r_fe + J_cccp.T @ r_cccp + g_full_cm",
    "A_cp_blk = jax.scipy.linalg.block_diag(*[A_cp_coils[i] for i in range(N_MAX)])\n"
    "        A_cp_full = jnp.zeros((N_V, N_V), jnp.float32).at[:N_MAX*45, :N_MAX*45].set(A_cp_blk)\n"
    "        g_cp_full = jnp.concatenate([g_cp_coils.reshape(N_MAX*45), jnp.zeros(N_MAX, jnp.float32)])\n"
    "        A = J_fe_w.T @ J_fe_w + J_cc_mat.T @ J_cc_mat + A_cp_full + A_full_cm\n"
    "        g = J_fe_w.T @ r_fe + J_cc_mat.T @ r_cc_v + g_cp_full + g_full_cm"
)

s = s.replace(
    "c_cccp = jnp.sum(topk_cc_cp(cm_t)**2)",
    "r_cp_t, _, _, _, _, r_cc_t, _, _, _, _ = analytic_cc_cp(cm_t)\n            c_cccp = jnp.sum(r_cp_t**2) + jnp.sum(r_cc_t**2)"
)
s = s.replace(
    "c_old = jnp.sum(r_fe**2) + jnp.sum(r_cccp**2)",
    "c_old = jnp.sum(r_fe**2) + jnp.sum(r_cp_v**2) + jnp.sum(r_cc_v**2)"
)

open(p, "w").write(s)
print("Patched analytic cc/cp!")
