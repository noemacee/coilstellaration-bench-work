import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import train_distill as td
import physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys.pkl", "rb") as f:
    ws = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=18, n_ze=18, nfp=3):
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return [jnp.asarray(x, jnp.float32) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]

R_list, s_list = [], []
for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0), jnp.float32)
R_sym_T = jnp.asarray(np.stack(R_list, 0).transpose(0, 2, 1), jnp.float32)
s_sym = jnp.asarray(np.array(s_list, np.float32), jnp.float32)
eye5 = jnp.eye(5, dtype=jnp.float32)

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 18, 18, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=24, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=180, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
P, Pcc, Pcv, S = B_coil.shape[1], B_cc.shape[1], dB_cv.shape[1], cos_a.shape[0]
dt_w = jnp.float32(2.0 * np.pi / P)
mask_flat = (jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6)
mask_flat = jnp.broadcast_to(mask_flat, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])

def solve_k3(p_init, stats, b_rcos, b_zsin, reqs):
    c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, stats, b_rcos, b_zsin, reqs, 9, 5, 15)
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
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
        c_pts_cc = jnp.matmul(cm, B_cc).transpose(0, 2, 1)
        c_flat = c_pts_cc.reshape(5 * Pcc, 3)
        all_cc = (R_sym @ c_flat.T).transpose(0, 2, 1).reshape(30, Pcc, 3)
        all_cc_flat = all_cc.reshape(30 * Pcc, 3)
        c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
        a_sq = jnp.sum(all_cc_flat * all_cc_flat, axis=-1)[None, :]
        idx_cc = jax.lax.stop_gradient(jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (c_flat @ all_cc_flat.T), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1))
        idx_cp = jax.lax.stop_gradient(jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (surf_pts @ all_cc_flat.T), 0.0), axis=-1))

        # 1. fe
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
        fe_v = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * fe_v
        dr_dfe = 0.02 / req_fe + w[0] * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0)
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

        # 2. curv + r_arc
        dc = jnp.matmul(cm, dB_cv).transpose(0, 2, 1)
        d2c = jnp.matmul(cm, d2B_cv).transpose(0, 2, 1)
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
        J_cv_n = (g_dc[:, :, :, None] * dB_cv.T[None, :, None, :] + g_d2c[:, :, :, None] * d2B_cv.T[None, :, None, :]).reshape(5, Pcv, 45)
        # r_arc
        mean_spd = jax.lax.stop_gradient(jnp.mean(spd, axis=-1, keepdims=True)) + 1e-6
        r_arc = 1.5 * (spd - mean_spd) / mean_spd
        g_dc_arc = (1.5 / (mean_spd * spd))[:, :, None] * dc
        J_arc_n = (g_dc_arc[:, :, :, None] * dB_cv.T[None, :, None, :]).reshape(5, Pcv, 45)
        JTJ_cv_blocks = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n) + jnp.matmul(J_arc_n.transpose(0, 2, 1), J_arc_n)
        g_cv_cm = (jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None]) + jnp.matmul(J_arc_n.transpose(0, 2, 1), r_arc[:, :, None])).reshape(225)
        JTJ_cv = jax.scipy.linalg.block_diag(*[JTJ_cv_blocks[i] for i in range(5)])

        # 3. cp
        cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
        diff_cp0 = surf_pts - all_cc_flat[idx_cp]
        d_cp = jnp.sqrt(jnp.sum(diff_cp0 * diff_cp0, axis=-1) + 1e-8)
        r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w[2] / req_cp / d_cp, 0.0)[:, None] * diff_cp0
        g_cp_prim = jnp.sum(R_sym[cp_k] * g_cp_pt[:, None, :], axis=-1)
        B_cp = B_cc[:, cp_q].T
        J_cp_cm = (eye5[cp_j][:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225)

        # 4. cc with pt_to_seg_dist
        coil_j, node_q = idx_cc // Pcc, idx_cc % Pcc
        node_q1 = (node_q + 1) % Pcc
        sym_k, prim_j = coil_j // 5, coil_j % 5
        a_seg = all_cc[coil_j, node_q]
        b_seg = all_cc[coil_j, node_q1]
        ab = b_seg - a_seg
        t_seg = jax.lax.stop_gradient(jnp.clip(jnp.sum((c_pts_cc - a_seg) * ab, axis=-1) / (jnp.sum(ab * ab, axis=-1) + 1e-10), 0.0, 1.0))
        seg_pt = (1.0 - t_seg)[:, :, None] * a_seg + t_seg[:, :, None] * b_seg
        diff_cc0 = c_pts_cc - seg_pt
        d_cc = jnp.sqrt(jnp.sum(diff_cc0 * diff_cc0, axis=-1) + 1e-10)
        r_cc = (w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)).reshape(-1)
        g_cc_pt = jnp.where(d_cc < req_cc * 1.12, -w[1] / req_cc / d_cc, 0.0)[:, :, None] * diff_cc0
        J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
        g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
        B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, node_q].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, node_q1].transpose(1, 2, 0)
        J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
        J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)

        JTJ_cm = J_cp_cm.T @ J_cp_cm + J_cc_cm.T @ J_cc_cm + JTJ_cv + jnp.diag(spec_r**2)
        JTJ = J_fe.T @ J_fe
        JTJ = JTJ.at[:225, :225].add(JTJ_cm)
        JTJ = JTJ.at[225:, 225:].add(jnp.diag(jnp.full((5,), 0.04, jnp.float32)))
        g_cm = J_cp_cm.T @ r_cp + J_cc_cm.T @ r_cc + g_cv_cm + (spec_r**2) * x[:225]
        g = J_fe.T @ r_fe
        g = g.at[:225].add(g_cm)
        A = JTJ + jnp.float32(lam_v) * jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-2) * diag_reg)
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
    rng = np.random.default_rng(99)
    B = 32
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
        }
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:64]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:64]),
        "mr": jnp.asarray(val["minor_radius"][:64]),
        "reqs": jnp.asarray(val["reqs"][:64]),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.apply_if_finite(
            optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 3e-5, 100, 1200, 1e-6), weight_decay=1e-4),
            max_consecutive_errors=10,
        ),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_k3(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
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
    print("Training p_init_e2e_k3 (S=324, P=24, K=3, pt_to_seg+r_arc, 1,200 steps)...")
    for s in range(1, 1201):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 100 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_best.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
