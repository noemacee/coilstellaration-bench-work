import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax, jax2onnx, onnx
import train_step4_v3_nedo as base
import train_distill as td
import physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    ws = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=20, n_ze=20, nfp=3):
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
    return [jnp.asarray(x) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]

R_list, s_list = [], []
for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0))
s_sym = jnp.asarray(np.array(s_list, np.float32))

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 20, 20, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=64, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0]), jnp.asarray(bases_bs[1])
B_cc, dB_cc, d2B_cc = jnp.asarray(bases_cc[0]), jnp.asarray(bases_cc[1]), jnp.asarray(bases_cc[2])
P, Pcc, S = B_coil.shape[1], B_cc.shape[1], cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)

def init_nedo(key, h=192):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 6)
    # Per-coil conditioning: 45 modes + 1 curr + 45 g_fe + 1 gi_fe + 45 g_geom + 1 gi_geom + 4 reqs + 4 viols + 1 step = 147
    in_dim = 147
    return {
        "in": mk(keys[0], in_dim, h),
        "l1": mk(keys[1], h, h),
        "l2": mk(keys[2], h, h, scale=0.1),
        "l3": mk(keys[3], h, h),
        "out": mk(keys[4], h, 2 * 46, scale=0.01),
        "alpha": jnp.array(-1.5, dtype=jnp.float32),
    }

def make_predict_fn(p_init_frozen, stats, K=5):
    c_mean, c_std = jnp.asarray(stats["c_mean"]), jnp.asarray(stats["c_std"])
    i_mean, i_std = jnp.asarray(stats["i_mean"]), jnp.asarray(stats["i_std"])

    def predict_one(p_nedo, b_rcos, b_zsin, reqs):
        cm, ci, R0, rc_n, zs_n, rn = td.forward_ws_clip(p_init_frozen, stats, b_rcos, b_zsin, reqs, 9, 5, 15)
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

        def eval_fe(cm_, ci_):
            c0 = jnp.einsum("ncm,mp->npc", cm_, B_coil)
            dc0 = jnp.einsum("ncm,mp->npc", cm_, dB_coil) * dt
            all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(-1, 3)
            all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(-1, 3)
            all_I = jnp.repeat((s_sym[:, None] * ci_[None, :]).reshape(-1), P)
            diff = surf_pts[:, None, :] - all_pts[None, :, :]
            d2 = jnp.sum(diff**2, axis=-1) + 1e-8
            B = jnp.sum(jnp.cross(all_dl[None, :, :], diff) * (all_I[None, :, None] / (d2 * jnp.sqrt(d2))[:, :, None]), axis=1)
            fe = jnp.sum(B * surf_n, axis=-1) / jnp.sqrt(jnp.sum(B**2, axis=-1) + 1e-8)
            v_fe = jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
            return jnp.mean(v_fe**2) + 0.05 * jnp.mean((fe / req_fe)**2), jnp.max(v_fe)

        def eval_geom(cm_):
            c_pts = jnp.einsum("ncm,mp->npc", cm_, B_cc)
            all_cc = jnp.einsum("kdc,npc->knpd", R_sym, c_pts).reshape(30, Pcc, 3)
            diff_cc = c_pts[:, :, None, None, :] - all_cc[None, None, :, :, :]
            mask = jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6
            d_cc = jnp.sqrt(jnp.min(jnp.sum(diff_cc**2, axis=-1) + mask, axis=(2, 3)) + 1e-10)
            v_cc = jax.nn.relu((req_cc * 1.08 - d_cc) / req_cc)
            d_cp = jnp.sqrt(jnp.min(jnp.sum((surf_pts[:, None, :] - all_cc.reshape(-1, 3)[None, :, :])**2, axis=-1), axis=-1) + 1e-8)
            v_cp = jax.nn.relu((req_cp * 1.06 - d_cp) / req_cp)
            dc = jnp.einsum("ncm,mp->npc", cm_, dB_cc)
            d2c = jnp.einsum("ncm,mp->npc", cm_, d2B_cc)
            spd = jnp.sqrt(jnp.sum(dc**2, axis=-1) + 1e-8)
            curv = jnp.sqrt(jnp.sum(jnp.cross(dc, d2c, axis=-1)**2, axis=-1) + 1e-10) / (spd**3)
            v_cv = jax.nn.relu((curv - req_cv * 0.90) / req_cv)
            return jnp.mean(v_cc**2) + jnp.mean(v_cp**2) + jnp.mean(v_cv**2), (jnp.max(v_cc), jnp.max(v_cp), jnp.max(v_cv))

        vg_fe = jax.value_and_grad(eval_fe, argnums=(0, 1), has_aux=True)
        vg_gm = jax.value_and_grad(eval_geom, has_aux=True)
        step_scale = jax.nn.sigmoid(p_nedo["alpha"]) * 0.25

        for step_idx in range(K):
            (_, m_fe), (g_cm_fe, g_ci_fe) = vg_fe(cm, ci)
            (_, (m_cc, m_cp, m_cv)), g_cm_gm = vg_gm(cm)
            g_cm_fe_n = g_cm_fe * c_std
            g_ci_fe_n = g_ci_fe * i_std
            g_cm_gm_n = g_cm_gm * c_std
            # Normalize gradients cleanly per coil
            def norm_coil(g):
                nrm = jnp.sqrt(jnp.sum(g**2, axis=-1, keepdims=True) + 1e-8)
                return g / jnp.maximum(nrm, 1.0)
            g1 = jnp.concatenate([norm_coil(g_cm_fe_n.reshape(5, 45)), (g_ci_fe_n / (jnp.abs(g_ci_fe_n) + 1.0))[:, None]], axis=-1)
            g2 = jnp.concatenate([norm_coil(g_cm_gm_n.reshape(5, 45)), jnp.zeros((5, 1), jnp.float32)], axis=-1)
            x_cur = jnp.concatenate([((cm - c_mean) / c_std).reshape(5, 45), ((ci - i_mean) / i_std)[:, None]], axis=-1)
            viols_feat = jnp.broadcast_to(jnp.array([m_fe, m_cc, m_cp, m_cv, step_idx / float(K)], jnp.float32), (5, 5))
            rn_b = jnp.broadcast_to(rn[None, :], (5, 4))
            inp = jnp.concatenate([x_cur, g1, g2, rn_b[:, :3], viols_feat], axis=-1) # 46+46+46+3+5 = 146 -> pad 1
            inp = jnp.concatenate([inp, jnp.ones((5, 1), jnp.float32)], axis=-1) # 147
            h = jax.nn.gelu(base.lin(p_nedo["in"], inp))
            h = h + jax.nn.gelu(base.lin(p_nedo["l2"], jax.nn.gelu(base.lin(p_nedo["l1"], h))))
            h = jax.nn.gelu(base.lin(p_nedo["l3"], h))
            out = base.lin(p_nedo["out"], h)
            precond = 2.0 * jax.nn.sigmoid(out[:, :46])
            res_step = jnp.tanh(out[:, 46:])
            delta = -step_scale * (precond * (g1 + g2) - 0.2 * res_step)
            cm = cm + delta[:, :45].reshape(5, 3, 15) * c_std
            ci = ci + delta[:, 45] * i_std

        return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, ci * R0
    return predict_one

def main():
    t0 = time.time()
    train, _ = base.load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    p_nedo = init_nedo(jax.random.PRNGKey(99), h=192)
    pred_fn = make_predict_fn(ws["p_init"], ws["stats"], K=5)

    rng = np.random.default_rng(42)
    B = 64
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
        }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 300, 5000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(p_nedo)

    def loss_fn(pn, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: pred_fn(pn, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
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
        l = jnp.mean(3.0 * (jnp.log1p(v_cc) + v_cc) + 2.0 * (jnp.log1p(v_cp) + v_cp) + 2.0 * (jnp.log1p(v_cv) + v_cv) + 5.0 * (jnp.log1p(v_fe) + 0.5 * v_fe))
        return l, (jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    print(f"Training NeDO K=5 ({sum(x.size for x in jax.tree.leaves(p_nedo)):,} NeDO params, 5,000 steps)...")
    for s in range(1, 5001):
        p_nedo, opt_s, l, aux = step(p_nedo, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | loss={float(l):.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_distilled_k5.pkl", "wb") as f:
        pickle.dump({"p_nedo": jax.device_get(p_nedo)}, f)

    # Export ONNX!
    def infer_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        x, y, z, curr = pred_fn(p_nedo, boundary_r_cos[0], boundary_z_sin[0], requirement_metrics[0])
        return x[None, ...], y[None, ...], z[None, ...], curr[None, ...]
    specs = [jax.ShapeDtypeStruct((1, 5, 9), jnp.float32), jax.ShapeDtypeStruct((1, 5, 9), jnp.float32), jax.ShapeDtypeStruct((1, 4), jnp.float32), jax.ShapeDtypeStruct((1,), jnp.int32), jax.ShapeDtypeStruct((1,), jnp.int32)]
    model = jax2onnx.to_onnx(infer_fn, specs, input_names=["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"], output_names=["coil_x_n", "coil_y_n", "coil_z_n", "currents"], opset=20)
    meta = model.metadata_props.add(); meta.key = "supported_tracks"; meta.value = "fixed_shape"
    out_onnx = Path.home() / "coilstellaration-work" / "nedo_distilled_k5.onnx"
    onnx.save(model, str(out_onnx))
    print(f"Exported {out_onnx}")

if __name__ == "__main__":
    main()
