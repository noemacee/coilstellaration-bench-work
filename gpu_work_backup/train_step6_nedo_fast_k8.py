import os
import pickle
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import jax2onnx
import onnx

import physics_loss
import train_step4_v3_nedo as base

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"


def init_nedo_v2(key, n_modes=15, h_nedo=128, K=8):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 6)
    # Input: norm_modes(45) + grad_fe(45) + grad_geom(45) + curr(1) + g_curr(1) + reqs(4) + aux(4) = 145
    nedo_in = n_modes * 3 * 3 + 2 + 4 + 4
    D = n_modes * 3 + 1
    return {
        "n_in": mk(keys[0], nedo_in, h_nedo),
        "n_l1": mk(keys[1], h_nedo, h_nedo),
        "n_l2": mk(keys[2], h_nedo, h_nedo, scale=0.1),
        # Output: w_fe (D), w_geom (D), res (D)
        "n_out": mk(keys[3], h_nedo, 3 * D, scale=0.01),
        "alphas": jnp.full((K,), -1.5, dtype=jnp.float32),
    }


def make_nedo_v2_fn(p_init, p_nedo, stats, bases, n_pol, n_tor, n_coils=5, n_modes=15, K=8):
    (B_coil, dB_coil, d2B_coil, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze) = [
        jnp.asarray(x) for x in bases
    ]
    c_mean = jnp.asarray(stats["c_mean"])
    c_std = jnp.asarray(stats["c_std"])
    i_mean = jnp.asarray(stats["i_mean"])
    i_std = jnp.asarray(stats["i_std"])
    dt = jnp.float32(2.0 * np.pi / B_coil.shape[1])

    def predict_one(b_rcos, b_zsin, reqs):
        c_modes, curr, R0, rc_n, zs_n, rn = base.forward_warmstart(
            p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils, n_modes
        )
        R_s = cos_a @ rc_n
        Z_s = sin_a @ zs_n
        dR_th = dcos_dth @ rc_n
        dR_ze = dcos_dze @ rc_n
        dZ_th = dsin_dth @ zs_n
        dZ_ze = dsin_dze @ zs_n
        surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
        e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
        e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
        n_vec = jnp.cross(e_th, e_ze, axis=-1)
        surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
        mr_unit = jnp.sqrt(jnp.mean((R_s - 1.0)**2 + Z_s**2) + 1e-6)

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        def fe_energy(cm, ci):
            cx = cm[:, 0, :] @ B_coil
            cy = cm[:, 1, :] @ B_coil
            cz = cm[:, 2, :] @ B_coil
            dcx = cm[:, 0, :] @ dB_coil
            dcy = cm[:, 1, :] @ dB_coil
            dcz = cm[:, 2, :] @ dB_coil
            pts_l, dl_l, i_l = [], [], []
            for k in range(3):
                a = 2.0 * jnp.pi * k / 3.0
                ca, sa = jnp.cos(a), jnp.sin(a)
                pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
                dl_l.append(jnp.stack([ca*dcx - sa*dcy, sa*dcx + ca*dcy, dcz], -1) * dt)
                i_l.append(ci)
                pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
                dl_l.append(jnp.stack([ca*dcx + sa*dcy, sa*dcx - ca*dcy, -dcz], -1) * dt)
                i_l.append(-ci)
            all_pts_flat = jnp.concatenate(pts_l, 0).reshape(-1, 3)
            all_dl = jnp.concatenate(dl_l, 0).reshape(-1, 3)
            all_I = jnp.repeat(jnp.concatenate(i_l, 0), B_coil.shape[1])

            diff_cp = surf_pts[:, None, :] - all_pts_flat[None, :, :]
            d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
            d_cp = jnp.sqrt(d2_cp)
            r3 = d2_cp * d_cp
            B = jnp.sum(jnp.cross(all_dl[None, :, :], diff_cp) * (all_I[None, :, None] / r3[:, :, None]), axis=1)
            Bn = jnp.sum(B * surf_n, axis=-1)
            B2 = jnp.sum(B**2, axis=-1) + 1e-8
            fe = jnp.sqrt((Bn**2) / B2 + 1e-10)
            l_fe = jnp.mean(fe**2) + 2.0 * jnp.mean(jax.nn.relu(fe - req_fe * 0.90) ** 2)
            return l_fe, l_fe

        def geom_energy(cm):
            cx = cm[:, 0, :] @ B_coil
            cy = cm[:, 1, :] @ B_coil
            cz = cm[:, 2, :] @ B_coil
            dcx = cm[:, 0, :] @ dB_coil
            dcy = cm[:, 1, :] @ dB_coil
            dcz = cm[:, 2, :] @ dB_coil
            d2cx = cm[:, 0, :] @ d2B_coil
            d2cy = cm[:, 1, :] @ d2B_coil
            d2cz = cm[:, 2, :] @ d2B_coil
            c_pts = jnp.stack([cx, cy, cz], axis=-1)
            dc_pts = jnp.stack([dcx, dcy, dcz], axis=-1)
            d2c_pts = jnp.stack([d2cx, d2cy, d2cz], axis=-1)
            cross12 = jnp.cross(dc_pts, d2c_pts, axis=-1)
            spd2 = jnp.sum(dc_pts**2, axis=-1) + 1e-8
            curv = jnp.sqrt(jnp.sum(cross12**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2))
            l_cv = jnp.mean(jax.nn.relu(curv - req_cv * 0.95) ** 2)

            pts_l = []
            for k in range(3):
                a = 2.0 * jnp.pi * k / 3.0
                ca, sa = jnp.cos(a), jnp.sin(a)
                pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
                pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
            all_pts = jnp.concatenate(pts_l, 0)
            diff_cc = c_pts[:, None, :, None, :] - all_pts[None, :, None, :, :]
            d2_cc = jnp.sum(diff_cc**2, axis=-1) + 1e-10
            self_diag = jnp.eye(n_coils, 30)[:, :, None, None] * 1e6
            d_cc = jnp.sqrt(d2_cc + self_diag)
            l_cc = jnp.mean(jax.nn.relu(req_cc * 1.05 - d_cc) ** 2)

            all_pts_flat = all_pts.reshape(-1, 3)
            d_cp = jnp.sqrt(jnp.sum((surf_pts[:, None, :] - all_pts_flat[None, :, :])**2, axis=-1) + 1e-8)
            l_cp = jnp.mean(jax.nn.relu(req_cp * 1.05 - d_cp) ** 2)
            return l_cc + l_cp + 0.5 * l_cv, jnp.stack([l_cc, l_cp, l_cv])

        D = n_modes * 3 + 1
        for k_step in range(K):
            (l_fe, _), (g_fe_cm, g_fe_ci) = jax.value_and_grad(fe_energy, argnums=(0, 1), has_aux=True)(c_modes, curr)
            (_, aux_g), g_geom_cm = jax.value_and_grad(geom_energy, has_aux=True)(c_modes)

            g_fe_cm = jax.lax.stop_gradient(g_fe_cm) * c_std
            g_fe_ci = jax.lax.stop_gradient(g_fe_ci) * i_std
            g_geom_cm = jax.lax.stop_gradient(g_geom_cm) * c_std
            aux_all = jax.lax.stop_gradient(jnp.concatenate([jnp.array([l_fe]), aux_g]))

            g_fe_n = g_fe_cm / (jnp.sqrt(jnp.mean(g_fe_cm**2)) + 1e-6)
            g_ci_n = g_fe_ci / (jnp.sqrt(jnp.mean(g_fe_ci**2)) + 1e-6)
            g_gm_n = g_geom_cm / (jnp.sqrt(jnp.mean(g_geom_cm**2)) + 1e-6)

            coil_feats = jnp.concatenate([
                ((c_modes - c_mean) / c_std).reshape(n_coils, -1),
                g_fe_n.reshape(n_coils, -1),
                g_gm_n.reshape(n_coils, -1),
                ((curr - i_mean) / i_std)[:, None],
                g_ci_n[:, None],
                jnp.broadcast_to(rn[None, :], (n_coils, 4)),
                jnp.broadcast_to(jnp.log1p(aux_all)[None, :], (n_coils, 4)),
            ], axis=-1)

            hn = jax.nn.gelu(base.lin(p_nedo["n_in"], coil_feats))
            hn = hn + 0.5 * jnp.mean(hn, axis=0, keepdims=True)
            hn = hn + base.lin(p_nedo["n_l2"], jax.nn.gelu(base.lin(p_nedo["n_l1"], hn)))
            out_n = base.lin(p_nedo["n_out"], hn)

            w_fe = 2.0 * jax.nn.sigmoid(out_n[:, :D])
            w_gm = 2.0 * jax.nn.sigmoid(out_n[:, D:2*D])
            res = jnp.tanh(out_n[:, 2*D:])

            alpha = jax.nn.sigmoid(p_nedo["alphas"][k_step]) * 0.25
            dm_norm = -alpha * (
                w_fe[:, :-1].reshape(n_coils, 3, n_modes) * g_fe_n
                + w_gm[:, :-1].reshape(n_coils, 3, n_modes) * g_gm_n
                - 0.1 * res[:, :-1].reshape(n_coils, 3, n_modes)
            )
            di_norm = -alpha * (w_fe[:, -1] * g_ci_n - 0.1 * res[:, -1])

            c_modes = c_modes + dm_norm * c_std
            curr = curr + di_norm * i_std

        return c_modes[:, 0, :] * R0, c_modes[:, 1, :] * R0, c_modes[:, 2, :] * R0, curr * R0

    return predict_one


def main():
    t0 = time.time()
    train, _ = base.load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]
    # Fast 16x(6x6) grid for inner NeDO loop (~4x faster on CPU!)
    bases = base.precompute_bases(n_pol, n_tor, n_modes=n_modes, n_pts=16, n_th=6, n_ze=6, nfp=3)

    with open(OUT_DIR / "step4_v3_weights.pkl", "rb") as f:
        w_prev = pickle.load(f)
    p_init = jax.tree.map(jnp.asarray, w_prev["p_init"])
    stats = w_prev["stats"]

    p_nedo = init_nedo_v2(jax.random.PRNGKey(123), n_modes=n_modes, h_nedo=128, K=8)
    print(f"Step 6 NeDO v2 K=8 params: {sum(x.size for x in jax.tree.leaves(p_nedo)):,}")

    n_steps = 10000
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 300, n_steps, 1e-5), weight_decay=1e-4),
    )
    os_state = opt.init(p_nedo)

    def loss_fn(pn, pi_frozen, batch):
        pred_one = make_nedo_v2_fn(pi_frozen, pn, stats, bases, n_pol, n_tor, n_coils, n_modes, K=8)
        px, py, pz, pi = jax.vmap(pred_one)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return base.eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor)

    @jax.jit
    def train_step(pn, pi_frozen, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pn, pi_frozen, b)
        u, o = opt.update(g, o, pn)
        return optax.apply_updates(pn, u), o, l, aux

    rng = np.random.default_rng(1)
    B = 128
    for s in range(1, n_steps + 1):
        idx = rng.integers(0, N, size=B)
        batch = {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
            "cx": jnp.asarray(train["coil_x_n"][idx]),
            "cy": jnp.asarray(train["coil_y_n"][idx]),
            "cz": jnp.asarray(train["coil_z_n"][idx]),
            "ci": jnp.asarray(train["currents"][idx]),
        }
        p_nedo, os_state, l, aux = train_step(p_nedo, p_init, os_state, batch)
        if s == 1 or s % 2000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    p_init_cpu = jax.device_get(p_init)
    p_nedo_cpu = jax.device_get(p_nedo)
    pred_cpu = make_nedo_v2_fn(p_init_cpu, p_nedo_cpu, stats, bases, n_pol, n_tor, n_coils, n_modes, K=8)

    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        return pred_cpu(boundary_r_cos, boundary_z_sin, requirement_metrics)

    jax.config.update("jax_enable_x64", True)
    model_onnx = jax2onnx.to_onnx(
        onnx_fn,
        inputs=[
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        ],
        opset=20,
    )
    in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
    out_names = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]
    for i, nm in enumerate(in_names):
        old = model_onnx.graph.input[i].name
        model_onnx.graph.input[i].name = nm
        for node in model_onnx.graph.node:
            for k, inp in enumerate(node.input):
                if inp == old:
                    node.input[k] = nm
    for i, nm in enumerate(out_names):
        old = model_onnx.graph.output[i].name
        model_onnx.graph.output[i].name = nm
        for node in model_onnx.graph.node:
            for k, outp in enumerate(node.output):
                if outp == old:
                    node.output[k] = nm

    meta = model_onnx.metadata_props.add()
    meta.key = "supported_tracks"
    meta.value = "fixed_shape"

    out_path = OUT_DIR / "step6_nedo_fast_k8.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
