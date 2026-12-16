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

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    d = np.load(DATA_PATH)
    tr = ~d["is_holdout"]
    ho = d["is_holdout"]
    return {k: d[k][tr] for k in d.files if k != "is_holdout"}, {k: d[k][ho] for k in d.files if k != "is_holdout"}


def lin(p, x):
    return x @ p["w"] + p["b"]


def layer_norm(x, g, b, eps=1e-5):
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * g + b


def init_warmstart(key, in_dim, n_coils=5, n_modes=15, h_init=512, num_blocks=6):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 4 + 2 * num_blocks)
    out_dim = n_coils * n_modes * 3 + n_coils
    blocks = []
    for i in range(num_blocks):
        blocks.append({
            "l1": mk(keys[1 + 2*i], h_init, h_init),
            "l2": mk(keys[2 + 2*i], h_init, h_init, scale=0.1),
            "g": jnp.ones((h_init,)),
            "beta": jnp.zeros((h_init,)),
        })
    return {"in": mk(keys[0], in_dim, h_init), "blocks": blocks, "out": mk(keys[-1], h_init, out_dim, scale=0.01)}


def forward_warmstart(p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    rn = (reqs - jnp.asarray(stats["r_mean"])) / jnp.asarray(stats["r_std"])
    x_in = jnp.concatenate([bn, rn])
    h = jax.nn.gelu(lin(p_init["in"], x_in))
    for blk in p_init["blocks"]:
        z = layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(lin(blk["l1"], z))
        h = h + lin(blk["l2"], z)
    out0 = lin(p_init["out"], h)
    c_modes = out0[:n_coils * n_modes * 3].reshape(n_coils, 3, n_modes) * jnp.asarray(stats["c_std"]) + jnp.asarray(stats["c_mean"])
    curr = out0[n_coils * n_modes * 3:] * jnp.asarray(stats["i_std"]) + jnp.asarray(stats["i_mean"])
    return c_modes, curr, R0


def main():
    t0 = time.time()
    train, holdout = load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]

    R0 = np.abs(train["boundary_r_cos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    bn = np.concatenate([train["boundary_r_cos"] / R0, train["boundary_z_sin"] / R0], axis=-1).reshape(N, -1)
    coils = np.stack([train["coil_x_n"], train["coil_y_n"], train["coil_z_n"]], axis=2) / R0[..., None]
    currs = train["currents"] / R0[:, 0, 0][:, None]
    stats = {
        "b_mean": bn.mean(axis=0).astype(np.float32), "b_std": (bn.std(axis=0) + 1e-4).astype(np.float32),
        "r_mean": train["reqs"].mean(axis=0).astype(np.float32), "r_std": (train["reqs"].std(axis=0) + 1e-4).astype(np.float32),
        "c_mean": coils.mean(axis=0).astype(np.float32), "c_std": (coils.std(axis=0) + 1e-4).astype(np.float32),
        "i_mean": currs.mean(axis=0).astype(np.float32), "i_std": (currs.std(axis=0) + 1e-4).astype(np.float32),
    }

    p_init = init_warmstart(jax.random.PRNGKey(42), bn.shape[1] + 4, n_coils, n_modes, h_init=512, num_blocks=6)
    print(f"Step 5 Strong Init params: {sum(x.size for x in jax.tree.leaves(p_init)):,}")

    n_steps = 25000
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1.5e-3, 1000, n_steps, 1e-5), weight_decay=1e-4),
    )
    os_state = opt.init(p_init)
    c_std_j, i_std_j = jnp.asarray(stats["c_std"]), jnp.asarray(stats["i_std"])

    def loss_fn(pi_p, batch):
        def f1(b_rc, b_zs, rq):
            cm, ci, R0_1 = forward_warmstart(pi_p, stats, b_rc, b_zs, rq, n_tor, n_coils, n_modes)
            return cm[:, 0, :] * R0_1, cm[:, 1, :] * R0_1, cm[:, 2, :] * R0_1, ci * R0_1
        px, py, pz, pi = jax.vmap(f1)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        R0_b = jnp.abs(batch["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6

        p_coils = jnp.stack([px, py, pz], axis=2) / R0_b[..., None]
        t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0_b[..., None]
        mse_c = jnp.mean(((p_coils - t_coils) / c_std_j[None]) ** 2)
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

        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.04)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.04)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.04)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.04)

        phys_l = jnp.mean(
            2.0 * (jnp.log1p(v_cc) + v_cc)
            + 2.0 * (jnp.log1p(v_cp) + v_cp)
            + 2.0 * (jnp.log1p(v_cv) + v_cv)
            + 6.0 * (jnp.log1p(v_fe) + 0.5 * v_fe)
        )
        return phys_l + 0.15 * (mse_c + mse_i), (phys_l, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def train_step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    rng = np.random.default_rng(0)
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
        p_init, os_state, l, aux = train_step(p_init, os_state, batch)
        if s == 1 or s % 5000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    p_init_cpu = jax.device_get(p_init)
    with open(OUT_DIR / "step5_init_weights.pkl", "wb") as f:
        pickle.dump({"p_init": p_init_cpu, "stats": stats}, f)

    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        cm, ci, R0_1 = forward_warmstart(p_init_cpu, stats, boundary_r_cos, boundary_z_sin, requirement_metrics, n_tor, n_coils, n_modes)
        return cm[:, 0, :] * R0_1, cm[:, 1, :] * R0_1, cm[:, 2, :] * R0_1, ci * R0_1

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

    out_path = OUT_DIR / "step5_strong_init.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
