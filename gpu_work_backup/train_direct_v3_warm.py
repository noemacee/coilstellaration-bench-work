import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import dense_physics_loss
from smooth_eqI_mod import smooth_offset_init

ks = np.arange(-7, 8, dtype=np.float32)
old_spec_cm = np.broadcast_to(1.0 / (1.0 + 0.35 * ks**2), (5, 3, 15)).reshape(225) * 0.3
new_spec_cm = np.broadcast_to(1.0 / (1.0 + 0.05 * ks**2), (5, 3, 15)).reshape(225)
spec_scale = jnp.concatenate([jnp.asarray(new_spec_cm), jnp.full((5,), 1.0, jnp.float32)])
ratio = np.concatenate([old_spec_cm / new_spec_cm, np.ones((5,), np.float32)])

def forward_warm(params, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    x_in = jnp.concatenate([rc_n, zs_n, reqs])
    h = jax.nn.silu(base.lin(params["in"], x_in))
    for blk in params["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    raw = base.lin(params["out"], h) * spec_scale
    cm0, cur0, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.20)
    cm = (cm0 + raw[:225].reshape(5, 3, 15)) * R0
    cur = (cur0 + raw[225:] * 1e5) * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def main():
    t0 = time.time()
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N = tr_brc.shape[0]

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v2_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    params["out"]["w"] = params["out"]["w"] * jnp.asarray(ratio[None, :])
    params["out"]["b"] = params["out"]["b"] * jnp.asarray(ratio)

    rng = np.random.default_rng(9876)
    B = 64

    def sample_batch():
        i1 = rng.integers(0, N, size=B)
        i2 = rng.integers(0, N, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        return {
            "b_rcos": jnp.asarray(alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]),
            "b_zsin": jnp.asarray(alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]),
            "mr": jnp.asarray(alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]),
            "reqs": jnp.asarray(sample_wide_reqs(rng, B)),
        }

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:256]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:256]),
        "mr": jnp.asarray(val["minor_radius"][:256]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 256)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(2e-4, 30000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_warm(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=96, n_th=24, n_ze=24)

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v3_warm_best.pkl"
    print("Training direct_v3_warm (512x4 warm-started from direct_v2, uncrushed spec, 30k steps)...", flush=True)
    for s in range(1, 30001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f}, f)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            print(f"  step {s:5d} ({time.time()-t0:6.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
