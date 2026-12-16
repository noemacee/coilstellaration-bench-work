import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import forward_dense, dense_physics_loss
from train_neural_bs import eval_feedback_1, forward_corr

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "rb") as f:
    ws0 = pickle.load(f)
stats = ws0["stats"]

def init_corr_zero(key, in_dim, out_dim=230, h=768, num_blocks=4):
    k1, *ks = jax.random.split(key, num_blocks + 1)
    def lin(k, i, o, scale=1.0):
        w = jax.random.normal(k, (i, o), dtype=jnp.float32) * (scale / np.sqrt(i))
        return {"w": w, "b": jnp.zeros((o,), dtype=jnp.float32)}
    blocks = []
    for bk in ks:
        bk1, bk2 = jax.random.split(bk)
        blocks.append({
            "g": jnp.ones((h,), dtype=jnp.float32), "beta": jnp.zeros((h,), dtype=jnp.float32),
            "l1": lin(bk1, h, h), "l2": lin(bk2, h, h, scale=0.5),
        })
    return {
        "in": lin(k1, in_dim, h),
        "blocks": blocks,
        "out": {"w": jnp.zeros((h, out_dim), dtype=jnp.float32), "b": jnp.zeros((out_dim,), dtype=jnp.float32)},
    }

def forward_model(params, b_rcos, b_zsin, reqs):
    c_modes, curr, R0 = forward_dense(params["base"], stats, b_rcos, b_zsin, reqs, 9, 5, 15)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    log_r = (jnp.log(jnp.maximum(reqs, 1e-4)) - jnp.array([-0.5, -0.2, 1.2, -3.0], jnp.float32)) / jnp.array([0.5, 0.4, 0.4, 1.2], jnp.float32)
    x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)

    for corr_p in params["corrs"]:
        fb = eval_feedback_1(b_rcos, b_zsin, reqs, x, R0)
        feat = jnp.concatenate([bn, log_r, x, fb])
        x = x + forward_corr(corr_p, feat)

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    in_corr = 90 + 4 + 230 + 832  # 1156
    params = {
        "base": ws0["p_init"],
        "corrs": [
            init_corr_zero(jax.random.PRNGKey(201), in_corr, 230, h=768, num_blocks=4),
            init_corr_zero(jax.random.PRNGKey(202), in_corr, 230, h=768, num_blocks=4),
            init_corr_zero(jax.random.PRNGKey(203), in_corr, 230, h=768, num_blocks=4),
        ],
    }
    rng = np.random.default_rng(777)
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
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 2e-4, 400, 10000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_model(p, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"])

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training zero-init 3-round Neural-Biot-Savart Corrector (10,000 steps, B=64)...")
    for s in range(1, 10001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "neural_bs_3round_zero.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
