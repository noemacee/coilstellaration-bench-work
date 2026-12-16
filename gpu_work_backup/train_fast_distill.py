import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
import train_direct_v5 as dv5
dv5.MODE = "warm"
from train_direct_v4 import physics_loss_v4

H = int(os.environ.get("H_DIM", "256"))
NL = int(os.environ.get("N_LAYERS", "3"))
LR = float(os.environ.get("LR", "5e-4"))
TAG = os.environ.get("TAG", f"fast_{H}x{NL}")

teacher_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
teacher_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), teacher_ckpt["params"])

def init_net(key, h=H, n_layers=NL):
    keys = jax.random.split(key, n_layers * 2 + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = [{"l1": lin(keys[2*i+1], h, h), "l2": lin(keys[2*i+2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)} for i in range(n_layers)]
    return {"in": lin(keys[0], 94, h), "blocks": blocks, "out": lin(keys[-1], h, 230, 0.01)}

def main():
    t0 = time.time()
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N = tr_brc.shape[0]

    params = init_net(jax.random.PRNGKey(7070), h=H, n_layers=NL)
    rng = np.random.default_rng(6161)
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
        fat = np.where(rng.random(B) < 0.45, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]; bzs[:, 1:, :] *= fat[:, None, None]; mr *= fat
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
        optax.adamw(optax.cosine_decay_schedule(LR, 25000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        tx, ty, tz, ti = jax.lax.stop_gradient(jax.vmap(lambda brc, bzs, rq: dv5.forward_v5(teacher_p, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"]))
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: dv5.forward_v5(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        l_phys, aux = physics_loss_v4(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=96, n_th=24, n_ze=24)
        l_mse = jnp.mean((px - tx)**2 + (py - ty)**2 + (pz - tz)**2) + 1e-10 * jnp.mean((pi - ti)**2)
        return l_phys + 20.0 * l_mse, aux

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / f"{TAG}_best.pkl"
    print(f"Training {TAG} (distilled from direct_v6 + physics_loss_v4, 25k steps)...", flush=True)
    for s in range(1, 25001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f, "h": H, "nl": NL}, f)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            print(f"  step {s:5d} ({time.time()-t0:6.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
