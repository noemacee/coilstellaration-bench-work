import os
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import jax2onnx
import onnx

import physics_loss

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    d = np.load(DATA_PATH)
    tr = ~d["is_holdout"]
    ho = d["is_holdout"]
    return {k: d[k][tr] for k in d.files if k != "is_holdout"}, {k: d[k][ho] for k in d.files if k != "is_holdout"}


def precompute_geom_matrices(n_pol, n_tor, n_modes=15, n_pts=24, n_th=8, n_ze=8, nfp=3):
    # Coil Fourier -> 3D points (M, P) and pseudo-inverse (P, M)
    M = (n_modes - 1) // 2
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    ns = np.arange(-M, M + 1)
    B_coil = np.where(ns[:, None] < 0, np.sin((-ns[:, None]) * t[None, :]), np.cos(ns[:, None] * t[None, :])).astype(np.float32)  # (M, P)
    B_coil_pinv = np.linalg.pinv(B_coil.T).T.astype(np.float32)  # (P, M): pts @ pinv -> modes, wait: (M,P).T=(P,M), pinv=(M,P), so pts(...,P) @ pinv.T(P,M) -> (...,M)
    # Check: modes @ B_coil = pts; pts @ B_coil_pinv.T = modes @ B_coil @ B_coil_pinv.T
    B_pinv_T = np.linalg.pinv(B_coil).astype(np.float32)  # (P, M)

    # Surface Fourier -> (S, n_pol*n_tor) for cos and sin
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_ze, endpoint=False)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = np.sin(ang).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return B_coil, B_pinv_T, cos_a, sin_a, cos_ze, sin_ze


def init_nedo(key, in_dim, n_coils, n_modes, hidden_init=256, hidden_step=160):
    def lin(k, d_in, d_out, scale=1.0):
        return {
            "w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)),
            "b": jnp.zeros((d_out,)),
        }
    keys = jax.random.split(key, 12)
    out_dim = n_coils * n_modes * 3 + n_coils
    params = {
        "init_l1": lin(keys[0], in_dim, hidden_init),
        "init_l2": lin(keys[1], hidden_init, hidden_init),
        "init_out": lin(keys[2], hidden_init, out_dim, scale=0.05),
        # Step network: node features (21) -> hidden_step -> dx(3) + d_curr_feat(8)
        "step_in": lin(keys[3], 22, hidden_step),
        "step_l1": lin(keys[4], hidden_step, hidden_step),
        "step_l2": lin(keys[5], hidden_step, hidden_step, scale=0.2),
        "step_dx": lin(keys[6], hidden_step, 3, scale=0.02),
        "step_di": lin(keys[7], hidden_step, 1, scale=0.02),
        "g1": jnp.ones((hidden_step,)),
        "b1": jnp.zeros((hidden_step,)),
    }
    return params


def layer_norm(x, g, b, eps=1e-5):
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * g + b


def make_nedo_fn(params, stats, geom, n_pol, n_tor, n_coils=5, n_modes=15, K=4):
    B_coil, B_pinv_T, cos_a, sin_a, cos_ze, sin_ze = [jnp.asarray(g) for g in geom]
    b_mean = jnp.asarray(stats["b_mean"])
    b_std = jnp.asarray(stats["b_std"])
    r_mean = jnp.asarray(stats["r_mean"])
    r_std = jnp.asarray(stats["r_std"])
    c_mean = jnp.asarray(stats["c_mean"])
    c_std = jnp.asarray(stats["c_std"])
    i_mean = jnp.asarray(stats["i_mean"])
    i_std = jnp.asarray(stats["i_std"])

    def lin_fn(p, x):
        return x @ p["w"] + p["b"]

    def predict_one(b_rcos, b_zsin, reqs):
        # b_rcos, b_zsin: (n_pol, n_tor), reqs: (4,)
        R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
        bn = jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1)
        bn = (bn - b_mean) / b_std
        rn = (reqs - r_mean) / r_std
        x_in = jnp.concatenate([bn, rn], axis=-1)

        # 1. Initializer (unit R0)
        h0 = jax.nn.gelu(lin_fn(params["init_l1"], x_in))
        h0 = h0 + jax.nn.gelu(lin_fn(params["init_l2"], h0))
        out0 = lin_fn(params["init_out"], h0)
        c_modes = out0[:n_coils * n_modes * 3].reshape(n_coils, 3, n_modes) * c_std + c_mean
        curr = out0[n_coils * n_modes * 3:] * i_std + i_mean  # (C,)

        # Plasma surface points in unit R0: (S, 3)
        rc_flat = (b_rcos / R0).reshape(-1)
        zs_flat = (b_zsin / R0).reshape(-1)
        R_s = cos_a @ rc_flat
        Z_s = sin_a @ zs_flat
        surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)  # (S, 3)

        # 2. Unrolled K NeDO refinement steps in 3D filament space
        P = B_coil.shape[1]
        for _ in range(K):
            # Map Fourier modes -> 3D points: (C, 3, P) -> (C, P, 3)
            pts = jnp.swapaxes(c_modes @ B_coil, 1, 2)  # (C, P, 3)

            # Ring neighbor tangent & discrete curvature vector
            pts_prev = jnp.roll(pts, 1, axis=1)
            pts_next = jnp.roll(pts, -1, axis=1)
            tang = pts_next - pts_prev               # (C, P, 3)
            lap = 0.5 * (pts_next + pts_prev) - pts  # (C, P, 3)

            # Nearest plasma surface point for each coil point
            d_cp = surf_pts[None, None, :, :] - pts[:, :, None, :]  # (C, P, S, 3)
            dist2_cp = jnp.sum(d_cp ** 2, axis=-1)                  # (C, P, S)
            w_cp = jax.nn.softmax(-dist2_cp / 0.05, axis=-1)        # (C, P, S)
            vec_cp = jnp.einsum("cps,cpsd->cpd", w_cp, d_cp)        # (C, P, 3)
            min_d_cp = jnp.sqrt(jnp.sum(vec_cp ** 2, axis=-1, keepdims=True) + 1e-8)

            # Nearest OTHER coil point
            pts_all = pts.reshape(n_coils * P, 3)
            d_cc = pts_all[None, None, :, :] - pts[:, :, None, :]   # (C, P, C*P, 3)
            dist2_cc = jnp.sum(d_cc ** 2, axis=-1)
            # Mask same coil
            same_coil = jnp.eye(n_coils)[:, None, :, None]          # (C, 1, C, 1)
            same_mask = jnp.broadcast_to(same_coil, (n_coils, P, n_coils, P)).reshape(n_coils, P, n_coils * P)
            dist2_cc = jnp.where(same_mask > 0.5, 1e6, dist2_cc)
            w_cc = jax.nn.softmax(-dist2_cc / 0.05, axis=-1)        # (C, P, C*P)
            vec_cc = jnp.einsum("cpm,cpmd->cpd", w_cc, d_cc)        # (C, P, 3)
            min_d_cc = jnp.sqrt(jnp.sum(vec_cc ** 2, axis=-1, keepdims=True) + 1e-8)

            # Node features: 3(pts) + 3(tang) + 3(lap) + 3(vec_cp) + 1(d_cp) + 3(vec_cc) + 1(d_cc) + 1(curr) + 4(reqs) = 22
            curr_feat = jnp.broadcast_to(curr[:, None, None], (n_coils, P, 1))
            req_feat = jnp.broadcast_to(rn[None, None, :], (n_coils, P, 4))
            feats = jnp.concatenate([pts, tang, lap, vec_cp, min_d_cp, vec_cc, min_d_cc, curr_feat, req_feat], axis=-1)

            hs = jax.nn.gelu(lin_fn(params["step_in"], feats))
            # Coil-level context pooling (global + per-coil)
            hs_coil = jnp.mean(hs, axis=1, keepdims=True)
            hs = hs + 0.5 * hs_coil
            hz = layer_norm(hs, params["g1"], params["b1"])
            hz = jax.nn.gelu(lin_fn(params["step_l1"], hz))
            hs = hs + lin_fn(params["step_l2"], hz)

            dx = 0.08 * jnp.tanh(lin_fn(params["step_dx"], hs))      # (C, P, 3)
            di = 0.10 * jnp.tanh(jnp.mean(lin_fn(params["step_di"], hs), axis=(1, 2)))  # (C,)

            # Project 3D displacement back to Fourier modes
            dc_modes = jnp.swapaxes(dx, 1, 2) @ B_pinv_T            # (C, 3, M)
            c_modes = c_modes + dc_modes
            curr = curr + di

        # Rescale back to physical units
        c_phys = c_modes * R0
        i_phys = curr * R0
        return c_phys[:, 0, :], c_phys[:, 1, :], c_phys[:, 2, :], i_phys

    return predict_one


def main():
    t0 = time.time()
    train, holdout = load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]
    geom = precompute_geom_matrices(n_pol, n_tor, n_modes=n_modes, n_pts=24, n_th=8, n_ze=8, nfp=3)

    R0 = np.abs(train["boundary_r_cos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    bn = np.concatenate([train["boundary_r_cos"] / R0, train["boundary_z_sin"] / R0], axis=-1).reshape(N, -1)
    coils = np.stack([train["coil_x_n"], train["coil_y_n"], train["coil_z_n"]], axis=2) / R0[..., None]
    currs = train["currents"] / R0[:, 0, 0][:, None]

    stats = {
        "b_mean": bn.mean(axis=0).astype(np.float32),
        "b_std": (bn.std(axis=0) + 1e-4).astype(np.float32),
        "r_mean": train["reqs"].mean(axis=0).astype(np.float32),
        "r_std": (train["reqs"].std(axis=0) + 1e-4).astype(np.float32),
        "c_mean": coils.mean(axis=0).astype(np.float32),
        "c_std": (coils.std(axis=0) + 1e-4).astype(np.float32),
        "i_mean": currs.mean(axis=0).astype(np.float32),
        "i_std": (currs.std(axis=0) + 1e-4).astype(np.float32),
    }

    in_dim = bn.shape[1] + 4
    params = init_nedo(jax.random.PRNGKey(42), in_dim, n_coils, n_modes, hidden_init=256, hidden_step=160)
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"NeDO params: {n_params:,}")

    n_steps = 16000
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5, peak_value=1e-3, warmup_steps=500, decay_steps=n_steps, end_value=1e-5
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4))
    opt_state = optimizer.init(params)

    c_mean_j, c_std_j = jnp.asarray(stats["c_mean"]), jnp.asarray(stats["c_std"])
    i_mean_j, i_std_j = jnp.asarray(stats["i_mean"]), jnp.asarray(stats["i_std"])

    def loss_fn(p, batch):
        pred_one = make_nedo_fn(p, stats, geom, n_pol, n_tor, n_coils, n_modes, K=4)
        px, py, pz, pi = jax.vmap(pred_one)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        R0_b = jnp.abs(batch["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6

        p_coils = jnp.stack([px, py, pz], axis=2) / R0_b[..., None]
        t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0_b[..., None]
        mse_c = jnp.mean((p_coils - t_coils) ** 2) * 100.0
        p_i = pi / R0_b[:, 0, 0][:, None]
        t_i = batch["ci"] / R0_b[:, 0, 0][:, None]
        mse_i = jnp.mean(((p_i - t_i) / i_std_j[None]) ** 2)

        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
        )
        req_cc = jnp.maximum(batch["reqs"][:, 0], 1e-3)
        req_cp = jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv = jnp.maximum(batch["reqs"][:, 2], 1e-3)
        req_fe = jnp.maximum(batch["reqs"][:, 3], 1e-3)

        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.02)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.02)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.02)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.02)

        phys_loss = jnp.mean(
            2.0 * (jnp.log1p(v_cc) + v_cc)
            + 2.0 * (jnp.log1p(v_cp) + v_cp)
            + 2.0 * (jnp.log1p(v_cv) + v_cv)
            + 4.0 * (jnp.log1p(v_fe) + 0.5 * v_fe)
        )
        total = phys_loss + 0.25 * (mse_c + mse_i)
        return total, (phys_loss, mse_c, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def train_step(p, os_state, batch):
        (loss, aux), grads = jax.value_and_grad(loss_fn, has_aux=True)(p, batch)
        updates, os_state = optimizer.update(grads, os_state, p)
        p = optax.apply_updates(p, updates)
        return p, os_state, loss, aux

    rng = np.random.default_rng(0)
    B = 128
    for step in range(1, n_steps + 1):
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
        params, opt_state, loss, aux = train_step(params, opt_state, batch)
        if step == 1 or step % 2000 == 0:
            pl, mc, vfe, vcc, vcp, vcv = [float(a) for a in aux]
            print(
                f"step {step:5d} ({time.time()-t0:5.1f}s) | loss={float(loss):.4f} "
                f"phys={pl:.4f} mse={mc:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}",
                flush=True,
            )

    params_cpu = jax.device_get(params)
    stats_cpu = jax.device_get(stats)
    pred_cpu = make_nedo_fn(params_cpu, stats_cpu, geom, n_pol, n_tor, n_coils, n_modes, K=4)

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

    out_path = OUT_DIR / "step3_nedo_k4.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
