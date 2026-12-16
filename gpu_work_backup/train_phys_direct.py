import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import train_distill as td
import physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    ws = pickle.load(f)

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = ws["p_init"]
    stats = ws["stats"]
    rng = np.random.default_rng(123)
    B = 64

    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
        }

    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(val["reqs"][:128]),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 1.5e-4, 200, 4000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        px, py, pz, pi, _, _, _ = jax.vmap(
            lambda brc, bzs, rq: td.forward_ws_clip(pi_p, stats, brc, bzs, rq, 9, 5, 15)
        )(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        # Note: forward_ws_clip returns (c_modes, curr, R0, rc_n, zs_n, ...)
        # Wait! Multiply by R0!
        return None

    def loss_fn2(pi_p, batch):
        c_modes, curr, R0, _, _, _ = jax.vmap(
            lambda brc, bzs, rq: td.forward_ws_clip(pi_p, stats, brc, bzs, rq, 9, 5, 15)
        )(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px = c_modes[:, :, 0, :] * R0[:, None, None]
        py = c_modes[:, :, 1, :] * R0[:, None, None]
        pz = c_modes[:, :, 2, :] * R0[:, None, None]
        pi = curr * R0[:, None]
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        # Penalize violations + small margin (0.04) so it passes strict!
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
        (l, aux), g = jax.value_and_grad(loss_fn2, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn2(p, val_b)

    best_val = 1e9
    print("Fine-tuning p_init directly on physics_loss (4,000 steps, B=64)...")
    for s in range(1, 4001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 400 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
