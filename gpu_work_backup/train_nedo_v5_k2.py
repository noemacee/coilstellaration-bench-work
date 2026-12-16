import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
import train_nedo_gn as ng
import train_direct_v5 as dv5
from train_phys_wide import sample_wide_reqs
from train_direct_v4 import physics_loss_v4

dv5.MODE = "warm"
g12 = ng.make_grid(12, 12, 20, Pcc=64, Pcv=96)

ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v5_warm_best.pkl", "rb"))
p_init_frozen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])

def solve_nedo_k2(nedo_p, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = dv5.forward_v5(p_init_frozen, b_rcos, b_zsin, reqs)
    cm_n = jnp.stack([cx, cy, cz], axis=1) / R0
    xv = jnp.concatenate([cm_n.reshape(-1), cur / (1e5 * R0)]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)

    for wv, step_idx in [(4.0, 0), (20.0, 1)]:
        g_vec, d_vec, s_feat = ng.compute_grad_diag(xv, jnp.float32(wv), rc_n, zs_n, reqs, g12)
        g_vec = jax.lax.stop_gradient(g_vec)
        d_vec = jax.lax.stop_gradient(d_vec)
        s_feat = jax.lax.stop_gradient(s_feat)
        prog = jnp.array([float(step_idx), float(step_idx == 0), float(step_idx == 1), 0.0, 0.0, 0.0], jnp.float32)
        dx = ng.forward_nedo(nedo_p, g_vec, d_vec, xv, prev_dx, jnp.concatenate([s_feat, prog]))
        xv = xv + dx
        prev_dx = dx

    cm_f = xv[:225].reshape(5, 3, 15) * R0
    ci_f = xv[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N = tr_brc.shape[0]

    nedo_p = ng.init_nedo(jax.random.PRNGKey(888))
    nedo_p["out"]["w"] = nedo_p["out"]["w"] * 0.005
    nedo_p["out"]["b"] = nedo_p["out"]["b"] * 0.005
    if "g" in nedo_p: nedo_p["g"] = nedo_p["g"] * 0.005

    rng = np.random.default_rng(7777)
    B = 64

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
        optax.adamw(optax.cosine_decay_schedule(2e-4, 20000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(nedo_p)

    def loss_fn(np_p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_nedo_k2(np_p, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return physics_loss_v4(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=96, n_th=24, n_ze=24)

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_v5_k2_best.pkl"
    print("Training nedo_v5_k2 (v5_warm + 2x 12x12 zero-init NeDO-GN, 20k steps)...", flush=True)
    for s in range(1, 20001):
        nedo_p, opt_s, l, aux = step(nedo_p, opt_s, sample_batch())
        if s == 1 or s % 500 == 0:
            vl, vaux = eval_val(nedo_p)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"nedo": jax.device_get(nedo_p), "step": s, "val": vl_f}, f)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            print(f"  step {s:5d} ({time.time()-t0:6.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
