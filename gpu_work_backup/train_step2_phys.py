import os
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import jax2onnx
import onnx
from onnx import helper

import physics_loss

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    d = np.load(DATA_PATH)
    tr = ~d["is_holdout"]
    ho = d["is_holdout"]
    train = {k: d[k][tr] for k in d.files if k != "is_holdout"}
    holdout = {k: d[k][ho] for k in d.files if k != "is_holdout"}
    return train, holdout


def init_resmlp(key, in_dim, hidden_dim, num_blocks, out_dim):
    params = {}
    keys = jax.random.split(key, 2 + 2 * num_blocks + 2)
    def linear(k, d_in, d_out, scale=1.0):
        w = jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in))
        b = jnp.zeros((d_out,))
        return {"w": w, "b": b}
    params["in"] = linear(keys[0], in_dim, hidden_dim)
    params["blocks"] = []
    for i in range(num_blocks):
        params["blocks"].append({
            "l1": linear(keys[1 + 2*i], hidden_dim, hidden_dim),
            "l2": linear(keys[2 + 2*i], hidden_dim, hidden_dim, scale=0.1),
            "g": jnp.ones((hidden_dim,)),
            "beta": jnp.zeros((hidden_dim,)),
        })
    params["out"] = linear(keys[-1], hidden_dim, out_dim, scale=0.01)
    return params


def layer_norm(x, g, beta, eps=1e-5):
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * g + beta


def forward_resmlp(params, x):
    h = jax.nn.gelu(x @ params["in"]["w"] + params["in"]["b"])
    for blk in params["blocks"]:
        z = layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(z @ blk["l1"]["w"] + blk["l1"]["b"])
        z = z @ blk["l2"]["w"] + blk["l2"]["b"]
        h = h + z
    return h @ params["out"]["w"] + params["out"]["b"]


def make_model_fn(params, stats, n_pol, n_tor, n_coils=5, n_modes=15):
    b_mean = jnp.asarray(stats["b_mean"])
    b_std = jnp.asarray(stats["b_std"])
    r_mean = jnp.asarray(stats["r_mean"])
    r_std = jnp.asarray(stats["r_std"])
    c_mean = jnp.asarray(stats["c_mean"])
    c_std = jnp.asarray(stats["c_std"])
    i_mean = jnp.asarray(stats["i_mean"])
    i_std = jnp.asarray(stats["i_std"])

    def predict(b_rcos, b_zsin, reqs):
        # b_rcos, b_zsin: (..., n_pol, n_tor), reqs: (..., 4)
        # Normalize by major radius R0 = b_rcos[..., 0, n_tor // 2]
        R0 = jnp.abs(b_rcos[..., 0, n_tor // 2])[..., None, None] + 1e-6
        bn = jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(*b_rcos.shape[:-2], -1)
        bn = (bn - b_mean) / b_std
        rn = (reqs - r_mean) / r_std
        x = jnp.concatenate([bn, rn], axis=-1)
        out = forward_resmlp(params, x)
        coil_flat = out[..., :n_coils * n_modes * 3].reshape(*b_rcos.shape[:-2], n_coils, 3, n_modes)
        curr_flat = out[..., n_coils * n_modes * 3:]
        coil_phys = (coil_flat * c_std + c_mean) * R0[..., None]
        curr_phys = (curr_flat * i_std + i_mean) * R0[..., 0, 0][..., None]
        return coil_phys[..., 0, :], coil_phys[..., 1, :], coil_phys[..., 2, :], curr_phys

    return predict


def main():
    t0 = time.time()
    train, holdout = load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]

    # Compute normalization stats on train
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
    out_dim = n_coils * n_modes * 3 + n_coils
    key = jax.random.PRNGKey(42)
    params = init_resmlp(key, in_dim, hidden_dim=384, num_blocks=4, out_dim=out_dim)
    n_params = sum(x.size for x in jax.tree.leaves(params))
    print(f"ResMLP params: {n_params:,}")

    schedule = optax.warmup_cosine_decay_schedule(
        init_value=1e-5, peak_value=1e-3, warmup_steps=500, decay_steps=16000, end_value=1e-5
    )
    optimizer = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(schedule, weight_decay=1e-4))
    opt_state = optimizer.init(params)

    c_mean_j = jnp.asarray(stats["c_mean"])
    c_std_j = jnp.asarray(stats["c_std"])
    i_mean_j = jnp.asarray(stats["i_mean"])
    i_std_j = jnp.asarray(stats["i_std"])

    def loss_fn(p, batch):
        predict = make_model_fn(p, stats, n_pol, n_tor, n_coils, n_modes)
        px, py, pz, pi = predict(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        R0_b = jnp.abs(batch["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6

        # Supervised anchor in normalized space
        p_coils = jnp.stack([px, py, pz], axis=2) / R0_b[..., None]
        t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0_b[..., None]
        mse_c = jnp.mean(((p_coils - t_coils) / c_std_j[None]) ** 2)
        p_i = pi / R0_b[:, 0, 0][:, None]
        t_i = batch["ci"] / R0_b[:, 0, 0][:, None]
        mse_i = jnp.mean(((p_i - t_i) / i_std_j[None]) ** 2)

        # Differentiable physics loss
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
        )
        req_cc = jnp.maximum(batch["reqs"][:, 0], 1e-3)
        req_cp = jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv = jnp.maximum(batch["reqs"][:, 2], 1e-3)
        req_fe = jnp.maximum(batch["reqs"][:, 3], 1e-3)

        # Hinge with small safety margin (0.02) so predictions clear strict_feasibility
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.02)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.02)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.02)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.02)

        # Smooth log1p + linear penalty so gradients stay well-conditioned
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

    # Move dataset to GPU
    rng = np.random.default_rng(0)
    B = 128
    n_steps = 16000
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
        if step == 1 or step % 1000 == 0:
            pl, mc, vfe, vcc, vcp, vcv = [float(a) for a in aux]
            print(
                f"step {step:4d} ({time.time()-t0:5.1f}s) | loss={float(loss):.4f} "
                f"phys={pl:.4f} mse={mc:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}",
                flush=True,
            )

    # Export to ONNX following Space contract
    params_cpu = jax.device_get(params)
    stats_cpu = jax.device_get(stats)
    predict_cpu = make_model_fn(params_cpu, stats_cpu, n_pol, n_tor, n_coils, n_modes)

    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        cx, cy, cz, ci = predict_cpu(boundary_r_cos, boundary_z_sin, requirement_metrics)
        return cx, cy, cz, ci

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
    # Rename I/O to exact contract names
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

    out_path = OUT_DIR / "step2_phys_resmlp.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
