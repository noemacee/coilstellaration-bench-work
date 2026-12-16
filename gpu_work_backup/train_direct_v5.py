import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4

MODE = os.environ.get("V5_MODE", "warm")  # "warm" or "fresh_log"

ks = np.arange(-7, 8, dtype=np.float32)
old_spec_cm = np.broadcast_to(1.0 / (1.0 + 0.35 * ks**2), (5, 3, 15)).reshape(225) * 0.3
new_spec_cm = np.broadcast_to(1.0 / (1.0 + 0.15 * ks**2), (5, 3, 15)).reshape(225) * 0.6
spec_scale = jnp.concatenate([jnp.asarray(new_spec_cm), jnp.full((5,), 1.0, jnp.float32)])
ratio = np.concatenate([old_spec_cm / new_spec_cm, np.ones((5,), np.float32)])

def init_net(key, in_dim, h=512, n_layers=4):
    keys = jax.random.split(key, n_layers * 2 + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = [{"l1": lin(keys[2*i+1], h, h), "l2": lin(keys[2*i+2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)} for i in range(n_layers)]
    return {"in": lin(keys[0], in_dim, h), "blocks": blocks, "out": lin(keys[-1], h, 230, 0.005)}

def forward_v5(params, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    if MODE == "warm":
        x_in = jnp.concatenate([rc_n, zs_n, reqs])
    else:
        log_reqs = jnp.log(jnp.maximum(reqs, 1e-4))
        mr_est = jnp.array([jnp.abs(b_rcos[1, 4]) / R0], jnp.float32)
        x_in = jnp.concatenate([rc_n, zs_n, reqs, log_reqs, mr_est])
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

    if MODE == "warm":
        ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v4_lmfocus_best.pkl", "rb"))
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
        params["out"]["w"] = params["out"]["w"] * jnp.asarray(ratio[None, :])
        params["out"]["b"] = params["out"]["b"] * jnp.asarray(ratio)
        lr, n_steps = 1.5e-4, 30000
    else:
        params = init_net(jax.random.PRNGKey(3030), in_dim=99)
        lr, n_steps = 3e-4, 40000

    rng = np.random.default_rng(5151)
    B = 128

    def sample_batch():
        i1 = rng.integers(0, N, size=B)
        i2 = rng.integers(0, N, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        # Fat-boundary minor-radius augmentation (covers eval b14 up to 0.30+)
        fat = np.where(rng.random(B) < 0.35, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr *= fat
        return {"b_rcos": jnp.asarray(brc), "b_zsin": jnp.asarray(bzs), "mr": jnp.asarray(mr), "reqs": jnp.asarray(sample_wide_reqs(rng, B))}

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:256]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:256]),
        "mr": jnp.asarray(val["minor_radius"][:256]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 256)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(lr, n_steps, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_v5(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        l, aux = physics_loss_v4(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=96, n_th=24, n_ze=24)
        # Re-weight loose+medium vs impossible tight via fe_max? Already bounded in physics_loss_v4; keep clean!
        return l, aux

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / f"direct_v5_{MODE}_best.pkl"
    print(f"Training direct_v5_{MODE} (B=128, fat_aug, 0.6/(1+0.15k^2), {n_steps} steps)...", flush=True)
    for s in range(1, n_steps + 1):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f, "mode": MODE}, f)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            print(f"  step {s:5d} ({time.time()-t0:6.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
