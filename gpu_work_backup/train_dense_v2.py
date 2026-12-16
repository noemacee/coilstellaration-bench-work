import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_dense_nn import forward_dense, dense_physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "rb") as f:
    ws = pickle.load(f)
p_init = ws["p_init"]
stats = ws["stats"]

def sample_reqs_mt(rng, B):
    reqs = np.zeros((B, 4), dtype=np.float32)
    for i in range(B):
        r = i % 10
        if r < 2:  # 20% loose
            reqs[i] = [rng.uniform(0.25, 1.65), rng.uniform(0.35, 1.15), rng.uniform(1.5, 5.5), rng.uniform(0.10, 0.45)]
        elif r < 7:  # 50% medium
            reqs[i] = [rng.uniform(0.40, 1.30), rng.uniform(0.65, 1.30), rng.uniform(1.8, 5.5), rng.uniform(0.02, 0.12)]
        else:  # 30% tight
            reqs[i] = [rng.uniform(0.30, 0.85), rng.uniform(0.85, 1.45), rng.uniform(1.6, 6.5), rng.uniform(0.009, 0.035)]
    return reqs

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    rng = np.random.default_rng(888)
    B = 64

    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(sample_reqs_mt(rng, B)),
        }

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_reqs_mt(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 2e-4, 500, 25000, 1e-6), weight_decay=1e-4),
    )
    p_init = ws["p_init"]
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        c_modes, curr, R0 = jax.vmap(lambda brc, bzs, rq: forward_dense(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return dense_physics_loss(
            batch["b_rcos"], batch["b_zsin"], batch["mr"],
            c_modes[:, :, 0, :] * R0[:, None, None],
            c_modes[:, :, 1, :] * R0[:, None, None],
            c_modes[:, :, 2, :] * R0[:, None, None],
            curr * R0[:, None], batch["reqs"], n_coil_pts=48, n_th=24, n_ze=24,
        )

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Fine-tuning dense_1024_v2 (25,000 steps, B=64, 24x24)...")
    for s in range(1, 25001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 2500 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_v2.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
