import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
from train_flow_seed import sample_euler

def physics_loss_fe_boost(b_rcos, b_zsin, mr, px, py, pz, pi, reqs):
    # Same exact geometry/physics as physics_loss_v4, but compute v4 and add extra FE focus
    l_v4, aux = physics_loss_v4(b_rcos, b_zsin, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=24, n_ze=24)
    # aux = (strict_pass, mean_v_fe_max, mean_v_cc_min, mean_v_cp_min, mean_v_cv_max)
    # Directly penalize v_fe_max strongly so Flow learns to cancel normal field error
    return l_v4 + 8.0 * aux[1], aux

def main():
    t0 = time.time()
    ckpt_path = Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl"
    ckpt = pickle.load(open(ckpt_path, "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    dx_std_np = np.asarray(ckpt["dx_std"], dtype=np.float32)
    dx_std = jnp.asarray(dx_std_np)
    z_bank = jnp.asarray(ckpt["z_bank"], jnp.float32)
    print(f"Loaded {ckpt_path} (step={ckpt['step']}, 1shot={ckpt['s1_strict']:.3f}, Bo4={ckpt['sel4_strict']:.3f})", flush=True)

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N_b = tr_brc.shape[0]

    rng = np.random.default_rng(2026)
    B = 128

    def sample_batch():
        i1 = rng.integers(0, N_b, size=B)
        i2 = rng.integers(0, N_b, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B) < 0.45, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr *= fat
        reqs = sample_wide_reqs(rng, B)
        return {
            "brc": jnp.asarray(brc),
            "bzs": jnp.asarray(bzs),
            "mr": jnp.asarray(mr),
            "reqs": jnp.asarray(reqs),
            "z": jnp.asarray(rng.standard_normal((B, 230), dtype=np.float32)),
        }

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val["boundary_r_cos"][:256])
    val_bzs = jnp.asarray(val["boundary_z_sin"][:256])
    val_mr = jnp.asarray(val["minor_radius"][:256])
    val_reqs = jnp.asarray(sample_wide_reqs(val_rng, 256))

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(1.5e-4, 20000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, b):
        px, py, pz, pi = jax.vmap(
            lambda rc, zs, q, z: sample_euler(pr, rc, zs, q, z, dx_std, 4)
        )(b["brc"], b["bzs"], b["reqs"], b["z"])
        return physics_loss_fe_boost(b["brc"], b["bzs"], b["mr"], px, py, pz, pi, b["reqs"])

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        z_b = jnp.broadcast_to(z_bank[0][None, :], (256, 230))
        px, py, pz, pi = jax.vmap(
            lambda rc, zs, q, z: sample_euler(pr, rc, zs, q, z, dx_std, 4)
        )(val_brc, val_bzs, val_reqs, z_b)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=24, n_ze=24)

    best_st = -1.0
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "flow_fe_best.pkl"
    print("Stage C: Pure-Physics FE-boosted 4-step Flow fine-tuning (B=128, 20k steps)...", flush=True)
    for s in range(1, 20001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 500 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, "wb") as f:
                    pickle.dump({
                        "params": jax.device_get(params),
                        "dx_std": dx_std_np,
                        "z_bank": np.array(z_bank),
                        "step": s,
                        "s1_strict": sp,
                        "val_phys": float(vl),
                    }, f)
            print(
                f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val_phys={float(vl):.3f} "
                f"| 1-shot={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}",
                flush=True
            )

if __name__ == "__main__":
    main()
