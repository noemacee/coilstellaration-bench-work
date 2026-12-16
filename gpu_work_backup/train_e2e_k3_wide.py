import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import physics_loss
from train_phys_wide import forward_wide, sample_wide_reqs
import train_e2e_k3_fast as ek3

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys_wide.pkl", "rb") as f:
    ws = pickle.load(f)

def solve_k3_wide(p_init, stats, b_rcos, b_zsin, reqs):
    c_modes, curr, R0, rc_n, zs_n, _ = forward_wide(p_init, stats, b_rcos, b_zsin, reqs, 9, 5, 15)
    R_s, Z_s = ek3.cos_a @ rc_n, ek3.sin_a @ zs_n
    dR_th, dR_ze = ek3.dcos_dth @ rc_n, ek3.dcos_dze @ rc_n
    dZ_th, dZ_ze = ek3.dsin_dth @ zs_n, ek3.dsin_dze @ zs_n
    surf_pts = jnp.stack([R_s * ek3.cos_ze, R_s * ek3.sin_ze, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * ek3.cos_ze, dR_th * ek3.sin_ze, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * ek3.cos_ze - R_s * ek3.sin_ze, dR_ze * ek3.sin_ze + R_s * ek3.cos_ze, dZ_ze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1)
    surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)
    x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)
    s_sq = jnp.sum(surf_pts * surf_pts, axis=-1, keepdims=True)

    schedule = [
        (0.08, jnp.array([25.0, 40.0, 30.0, 30.0], dtype=jnp.float32)),
        (0.03, jnp.array([60.0, 90.0, 60.0, 60.0], dtype=jnp.float32)),
        (0.01, jnp.array([120.0, 160.0, 100.0, 100.0], dtype=jnp.float32)),
    ]

    for lam_v, w in schedule:
        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5
        c_pts_cc = jnp.matmul(cm, ek3.B_cc).transpose(0, 2, 1)
        c_flat = c_pts_cc.reshape(5 * ek3.Pcc, 3)
        all_cc = (ek3.R_sym @ c_flat.T).transpose(0, 2, 1).reshape(30, ek3.Pcc, 3)
        all_cc_flat = all_cc.reshape(30 * ek3.Pcc, 3)
        c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
        a_sq = jnp.sum(all_cc_flat * all_cc_flat, axis=-1)[None, :]
        idx_cc = jax.lax.stop_gradient(jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (c_flat @ all_cc_flat.T), 0.0) + ek3.mask_flat).reshape(5, ek3.Pcc, 30 * ek3.Pcc), axis=-1))
        idx_cp = jax.lax.stop_gradient(jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (surf_pts @ all_cc_flat.T), 0.0), axis=-1))

        c0 = jnp.matmul(cm, ek3.B_coil).transpose(0, 2, 1)
        dc0 = jnp.matmul(cm, ek3.dB_coil).transpose(0, 2, 1) * ek3.dt_w
        all_pts = (ek3.R_sym @ c0.reshape(5 * ek3.P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * ek3.P, 3)
        all_dl = (ek3.R_sym @ dc0.reshape(5 * ek3.P, 3).T).transpose(0, 2, 1).reshape(6 * 5 * ek3.P, 3)
        all_I = jnp.repeat((ek3.s_sym[:, None] * ci[None, :]).reshape(-1), ek3.P)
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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + w[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0)
        u = ((surf_n * inv_B[:, None]) - ((Bn * inv_B / B2)[:, None] * B)) * dr_dfe[:, None]
        ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
        J_ci_fe = jnp.sum((ucr * inv_r3).reshape(ek3.S, 6, 5, ek3.P) * ek3.s_sym[None, :, None, None], axis=(1, 3)) * 1e5
        g_dl = jnp.cross(diff, u[:, None, :]) * ww
        g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * ww - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
        g_p_k = g_pts.reshape(ek3.S, 6, 5 * ek3.P, 3).transpose(1, 3, 0, 2).reshape(6, 3, ek3.S * 5 * ek3.P)
        g_d_k = g_dl.reshape(ek3.S, 6, 5 * ek3.P, 3).transpose(1, 3, 0, 2).reshape(6, 3, ek3.S * 5 * ek3.P)
        g_c0 = jnp.sum(jnp.matmul(ek3.R_sym_T, g_p_k), axis=0).reshape(3, ek3.S, 5, ek3.P).transpose(1, 2, 0, 3).reshape(ek3.S * 5 * 3, ek3.P)
        g_dc0 = (jnp.sum(jnp.matmul(ek3.R_sym_T, g_d_k), axis=0).reshape(3, ek3.S, 5, ek3.P).transpose(1, 2, 0, 3).reshape(ek3.S * 5 * 3, ek3.P)) * ek3.dt_w
        J_cm_fe = (g_c0 @ ek3.B_coil.T + g_dc0 @ ek3.dB_coil.T).reshape(ek3.S, 225)
        J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

        dc = jnp.matmul(cm, ek3.dB_cv).transpose(0, 2, 1)
        d2c = jnp.matmul(cm, ek3.d2B_cv).transpose(0, 2, 1)
        spd2 = jnp.sum(dc * dc, axis=-1) + 1e-8
        spd = jnp.sqrt(spd2)
        cr_cv = jnp.cross(dc, d2c, axis=-1)
        cr_norm = jnp.sqrt(jnp.sum(cr_cv * cr_cv, axis=-1) + 1e-10)
        curv = cr_norm / (spd * spd2)
        r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        w_cv_act = jnp.where(curv > req_cv * 0.90, w[3] / req_cv, 0.0)
        v_cr = cr_cv * (w_cv_act / (cr_norm * spd * spd2))[:, :, None]
        g_d2c = jnp.cross(v_cr, dc, axis=-1)
        g_dc = jnp.cross(d2c, v_cr, axis=-1) - (3.0 * w_cv_act * curv / spd2)[:, :, None] * dc
        J_cv_n = (g_dc[:, :, :, None] * ek3.dB_cv.T[None, :, None, :] + g_d2c[:, :, :, None] * ek3.d2B_cv.T[None, :, None, :]).reshape(5, ek3.Pcv, 45)
        mean_spd = jax.lax.stop_gradient(jnp.mean(spd, axis=-1, keepdims=True)) + 1e-6
        r_arc = 1.5 * (spd - mean_spd) / mean_spd
        g_dc_arc = (1.5 / (mean_spd * spd))[:, :, None] * dc
        J_arc_n = (g_dc_arc[:, :, :, None] * ek3.dB_cv.T[None, :, None, :]).reshape(5, ek3.Pcv, 45)
        JTJ_cv_blocks = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
        g_cv_cm = (jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None])).reshape(225)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

        cp_k, cp_j, cp_q = idx_cp // ek3.Pcc // 5, (idx_cp // ek3.Pcc) % 5, idx_cp % ek3.Pcc
        diff_cp0 = surf_pts - all_cc_flat[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0 * diff_cp0, axis=-1) + 1e-8)
        r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w[2] / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.sum(ek3.R_sym[cp_k] * g_cp_pt[:, None, :], axis=-1)
        B_cp = ek3.B_cc[:, cp_q].T
        J_cp_cm = (ek3.eye5[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(ek3.S, 225)

        coil_j, node_q = idx_cc // ek3.Pcc, idx_cc % ek3.Pcc
        node_q1 = (node_q + 1) % ek3.Pcc
        sym_k, prim_j = coil_j // 5, coil_j % 5
        a_seg, b_seg = all_cc[coil_j, node_q], all_cc[coil_j, node_q1]
        ab = b_seg - a_seg
        t_seg = jax.lax.stop_gradient(jnp.clip(jnp.sum((c_pts_cc - a_seg) * ab, axis=-1) / (jnp.sum(ab * ab, axis=-1) + 1e-10), 0.0, 1.0))
        seg_pt = (1.0 - t_seg)[:, :, None] * a_seg + t_seg[:, :, None] * b_seg
        diff_cc0 = c_pts_cc - seg_pt
        d_cc = jnp.sqrt(jnp.sum(diff_cc0 * diff_cc0, axis=-1) + 1e-10)
        r_cc = (w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)).reshape(-1)
        g_cc_pt = jnp.where(d_cc < req_cc * 1.12, -w[1] / req_cc / d_cc, 0.0)[:, :, None] * diff_cc0
        J_cc_i = ek3.eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * ek3.B_cc.T[None, :, None, :])[:, :, None, :, :]
        g_cc_prim = jnp.sum(ek3.R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
        B_q_seg = (1.0 - t_seg)[:, :, None] * ek3.B_cc[:, node_q].transpose(1, 2, 0) + t_seg[:, :, None] * ek3.B_cc[:, node_q1].transpose(1, 2, 0)
        J_cc_j = ek3.eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
        J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * ek3.Pcc, 225)

        JTJ_cm = J_cp_cm.T @ J_cp_cm + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(ek3.spec_r**2)
        JTJ = J_fe.T @ J_fe
        JTJ = JTJ.at[:225, :225].add(JTJ_cm)
        JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
        g_cm = J_cp_cm.T @ r_cp + J_cc_cm.T @ r_cc + g_cv_cm + (ek3.spec_r**2) * x[:225]
        g = J_fe.T @ r_fe
        g = g.at[:225].add(g_cm)
        A = JTJ + jnp.float32(lam_v) * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * ek3.diag_reg)
        dx = jnp.linalg.solve(A, -g)
        dx = dx * jnp.minimum(1.0, 1.2 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        x = x + dx

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = ws["p_init"]
    stats = ws["stats"]
    rng = np.random.default_rng(314)
    B = 32
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(sample_wide_reqs(rng, B)),
        }
    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:64]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:64]),
        "mr": jnp.asarray(val["minor_radius"][:64]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 64)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.apply_if_finite(
            optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 4e-5, 100, 1500, 1e-6), weight_decay=1e-4),
            max_consecutive_errors=10,
        ),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_k3_wide(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.03)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.03)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.03)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.03)
        sp = jnp.mean((phys["min_cc"] >= req_cc) & (phys["min_cp"] >= req_cp) & (phys["max_curv"] <= req_cv) & (phys["max_fe"] <= req_fe))
        l = jnp.mean(3.0 * (jnp.log1p(v_cc) + v_cc) + 2.0 * (jnp.log1p(v_cp) + v_cp) + 2.0 * (jnp.log1p(v_cv) + v_cv) + 5.0 * (jnp.log1p(v_fe) + 0.5 * v_fe))
        return l, (sp, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training p_init_e2e_k3_wide (1,500 steps)...")
    for s in range(1, 1501):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 150 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
