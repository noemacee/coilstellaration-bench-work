import os, pickle, time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import train_step4_v3_nedo as base

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_PATH = Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_v2.pkl"

def forward_ws_v2(p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    rc_n = (b_rcos / R0).reshape(-1)
    zs_n = (b_zsin / R0).reshape(-1)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    log_r = jnp.log(jnp.maximum(reqs, 1e-4))
    rn = jnp.clip((log_r - jnp.asarray(stats["lr_mean"])) / jnp.asarray(stats["lr_std"]), -3.5, 3.5)
    x_in = jnp.concatenate([bn, rn])
    h = jax.nn.gelu(base.lin(p_init["in"], x_in))
    for blk in p_init["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    out0 = base.lin(p_init["out"], h)
    c_modes = out0[:n_coils * n_modes * 3].reshape(n_coils, 3, n_modes) * jnp.asarray(stats["c_std"]) + jnp.asarray(stats["c_mean"])
    curr = out0[n_coils * n_modes * 3:] * jnp.asarray(stats["i_std"]) + jnp.asarray(stats["i_mean"])
    return c_modes, curr, R0, rc_n, zs_n, rn

def main():
    t0 = time.time()
    train, _ = base.load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]

    R0 = np.abs(train["boundary_r_cos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    bn = np.concatenate([train["boundary_r_cos"] / R0, train["boundary_z_sin"] / R0], axis=-1).reshape(N, -1)
    coils = np.stack([train["coil_x_n"], train["coil_y_n"], train["coil_z_n"]], axis=2) / R0[..., None]
    currs = train["currents"] / R0[:, 0, 0][:, None]
    log_reqs = np.log(np.maximum(train["reqs"], 1e-4))
    stats = {
        "b_mean": bn.mean(axis=0).astype(np.float32), "b_std": (bn.std(axis=0) + 1e-4).astype(np.float32),
        "lr_mean": log_reqs.mean(axis=0).astype(np.float32), "lr_std": (log_reqs.std(axis=0) + 1e-4).astype(np.float32),
        "c_mean": coils.mean(axis=0).astype(np.float32), "c_std": (coils.std(axis=0) + 1e-4).astype(np.float32),
        "i_mean": currs.mean(axis=0).astype(np.float32), "i_std": (currs.std(axis=0) + 1e-4).astype(np.float32),
    }

    rng = np.random.default_rng(123)
    B = 256
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
            "cx": jnp.asarray(train["coil_x_n"][idx]),
            "cy": jnp.asarray(train["coil_y_n"][idx]),
            "cz": jnp.asarray(train["coil_z_n"][idx]),
            "ci": jnp.asarray(train["currents"][idx]),
        }

    p_init = base.init_warmstart(jax.random.PRNGKey(7), bn.shape[1] + 4, n_coils, n_modes, h_init=512, num_blocks=5)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1.2e-3, 400, 8000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        def f1(b_rc, b_zs, rq):
            cm, ci, R0_1, _, _, _ = forward_ws_v2(pi_p, stats, b_rc, b_zs, rq, n_tor, n_coils, n_modes)
            return cm[:, 0, :] * R0_1, cm[:, 1, :] * R0_1, cm[:, 2, :] * R0_1, ci * R0_1
        px, py, pz, pi = jax.vmap(f1)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return base.eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor)

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    print(f"Training p_init_v2 ({sum(x.size for x in jax.tree.leaves(p_init)):,} params, 8,000 steps)...")
    for s in range(1, 8001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    with open(OUT_PATH, "wb") as f:
        pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
    print(f"Saved {OUT_PATH}")

if __name__ == "__main__":
    main()
