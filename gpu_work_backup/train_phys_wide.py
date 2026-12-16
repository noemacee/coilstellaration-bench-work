import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys.pkl", "rb") as f:
    ws = pickle.load(f)

def forward_wide(p_init, stats, b_rcos, b_zsin, reqs, n_tor=9, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    rc_n = (b_rcos / R0).reshape(-1)
    zs_n = (b_zsin / R0).reshape(-1)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    rn = jnp.clip((reqs - jnp.asarray(stats["r_mean"])) / jnp.asarray(stats["r_std"]), -10.0, 10.0)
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

def sample_wide_reqs(rng, B):
    # Mix of loose, medium, tight requirement distributions
    reqs = np.zeros((B, 4), dtype=np.float32)
    for i in range(B):
        r = i % 3
        if r == 0:  # loose
            reqs[i] = [rng.uniform(0.25, 1.65), rng.uniform(0.35, 1.15), rng.uniform(1.5, 5.5), rng.uniform(0.10, 0.45)]
        elif r == 1:  # medium
            reqs[i] = [rng.uniform(0.40, 1.30), rng.uniform(0.65, 1.30), rng.uniform(1.8, 5.5), rng.uniform(0.02, 0.12)]
        else:  # tight
            reqs[i] = [rng.uniform(0.30, 0.85), rng.uniform(0.85, 1.45), rng.uniform(1.6, 6.5), rng.uniform(0.009, 0.035)]
    return reqs

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = ws["p_init"]
    stats = ws["stats"]
    rng = np.random.default_rng(2026)
    B = 64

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
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 2e-4, 300, 10000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        c_modes, curr, R0, _, _, _ = jax.vmap(
            lambda brc, bzs, rq: forward_wide(pi_p, stats, brc, bzs, rq, 9, 5, 15)
        )(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px = c_modes[:, :, 0, :] * R0[:, None, None]
        py = c_modes[:, :, 1, :] * R0[:, None, None]
        pz = c_modes[:, :, 2, :] * R0[:, None, None]
        pi = curr * R0[:, None]
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=20, n_zeta=20,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.04)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.04)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.04)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.04)
        strict_pass = jnp.mean(
            (phys["min_cc"] >= req_cc) & (phys["min_cp"] >= req_cp) &
            (phys["max_curv"] <= req_cv) & (phys["max_fe"] <= req_fe)
        )
        l = jnp.mean(
            3.0 * (jnp.log1p(v_cc) + v_cc)
            + 2.0 * (jnp.log1p(v_cp) + v_cp)
            + 2.0 * (jnp.log1p(v_cv) + v_cv)
            + 6.0 * (jnp.log1p(v_fe) + 0.8 * v_fe)
        )
        return l, (strict_pass, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training p_init_phys_wide on wide loose/medium/tight reqs (10,000 steps, B=64)...")
    for s in range(1, 10001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys_wide.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
