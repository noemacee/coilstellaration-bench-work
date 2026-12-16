import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import physics_loss

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "v11_teacher_12k.npz"
OUT_PATH = Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill_v2.pkl"

def forward_ws_clip(p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    rc_n = (b_rcos / R0).reshape(-1)
    zs_n = (b_zsin / R0).reshape(-1)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    rn = jnp.clip((reqs - jnp.asarray(stats["r_mean"])) / jnp.asarray(stats["r_std"]), -3.0, 3.0)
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
    d = np.load(DATA_PATH)
    N, n_pol, n_tor = d["b_rcos"].shape
    n_coils, n_modes = d["cx"].shape[1], d["cx"].shape[2]
    R0 = np.abs(d["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    bn = np.concatenate([d["b_rcos"] / R0, d["b_zsin"] / R0], axis=-1).reshape(N, -1)
    coils = np.stack([d["cx"], d["cy"], d["cz"]], axis=2) / R0[..., None]
    currs = d["ci"] / R0[:, 0, 0][:, None]
    stats = {
        "b_mean": bn.mean(axis=0).astype(np.float32), "b_std": (bn.std(axis=0) + 1e-4).astype(np.float32),
        "r_mean": d["reqs"].mean(axis=0).astype(np.float32), "r_std": (d["reqs"].std(axis=0) + 1e-4).astype(np.float32),
        "c_mean": coils.mean(axis=0).astype(np.float32), "c_std": (coils.std(axis=0) + 1e-4).astype(np.float32),
        "i_mean": currs.mean(axis=0).astype(np.float32), "i_std": (currs.std(axis=0) + 1e-4).astype(np.float32),
    }

    rng = np.random.default_rng(7)
    B = 256
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {k: jnp.asarray(d[k][idx]) for k in d.files}

    p_init = base.init_warmstart(jax.random.PRNGKey(11), bn.shape[1] + 4, n_coils, n_modes, h_init=512, num_blocks=5)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1.5e-3, 300, 10000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    c_std_j, i_std_j = jnp.asarray(stats["c_std"]), jnp.asarray(stats["i_std"])
    def loss_fn(pi_p, batch):
        def f1(b_rc, b_zs, rq):
            cm, ci, R0_1, _, _, _ = forward_ws_clip(pi_p, stats, b_rc, b_zs, rq, n_tor, n_coils, n_modes)
            return cm[:, 0, :] * R0_1, cm[:, 1, :] * R0_1, cm[:, 2, :] * R0_1, ci * R0_1
        px, py, pz, pi = jax.vmap(f1)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        R0_b = jnp.abs(batch["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
        p_coils = jnp.stack([px, py, pz], axis=2) / R0_b[..., None]
        t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0_b[..., None]
        mse_c = jnp.mean(((p_coils - t_coils) / c_std_j[None]) ** 2)
        mse_i = jnp.mean(((pi / R0_b[:, 0, 0][:, None] - batch["ci"] / R0_b[:, 0, 0][:, None]) / i_std_j[None]) ** 2)
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jnp.mean(jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.02))
        v_cp = jnp.mean(jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.02))
        v_cv = jnp.mean(jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.02))
        v_fe = jnp.mean(jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.02))
        loss = 1.0 * mse_c + 0.5 * mse_i + 2.0 * v_cc + 1.5 * v_cp + 1.5 * v_cv + 4.0 * v_fe
        return loss, (mse_c, v_fe, v_cc, v_cp, v_cv)

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    print(f"Distilling p_init_distill ({sum(x.size for x in jax.tree.leaves(p_init)):,} params, 6,000 steps)...")
    for s in range(1, 6001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            mc, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | mse_c={mc:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    with open(OUT_PATH, "wb") as f:
        pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
    print(f"Saved {OUT_PATH}")

if __name__ == "__main__":
    main()
