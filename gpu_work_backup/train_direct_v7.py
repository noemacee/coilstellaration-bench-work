import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
from train_flow_seed import make_cond

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(0.6 / (1.0 + 0.15 * ks**2), (5, 3, 15)).reshape(225))
spec_scale = jnp.concatenate([spec_scale_cm, jnp.full((5,), 1.0, jnp.float32)])

def init_net_v7(key, in_dim=99, h=768, n_layers=4):
    keys = jax.random.split(key, n_layers * 2 + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = [{"l1": lin(keys[2*i+1], h, h), "l2": lin(keys[2*i+2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)} for i in range(n_layers)]
    return {"in": lin(keys[0], in_dim, h), "blocks": blocks, "out": lin(keys[-1], h, 230, 0.02)}

def forward_v7(params, b_rcos, b_zsin, reqs):
    cond, R0 = make_cond(b_rcos, b_zsin, reqs)
    h = jax.nn.silu(base.lin(params["in"], cond))
    for blk in params["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    raw = base.lin(params["out"], h) * spec_scale
    cm0, cur0, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.20)
    cm = (cm0 + raw[:225].reshape(5, 3, 15) * 0.4) * R0
    cur = (cur0 + raw[225:] * 1e5) * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def main():
    t0 = time.time()
    d = np.load(Path.home() / "coilstellaration-work" / "lm_teacher_25k.npz")
    t_brc, t_bzs, t_mr, t_reqs = d["boundary_r_cos"], d["boundary_z_sin"], d["minor_radius"], d["reqs"]
    t_cx, t_cy, t_cz, t_ci = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
    N_t = t_brc.shape[0] - 512

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N_b = tr_brc.shape[0]

    params = init_net_v7(jax.random.PRNGKey(2029), in_dim=99, h=768, n_layers=4)
    rng = np.random.default_rng(7771)
    B_h = 64

    def sample_batch():
        it = rng.integers(0, N_t, size=B_h)
        i1 = rng.integers(0, N_b, size=B_h)
        i2 = rng.integers(0, N_b, size=B_h)
        alpha = rng.uniform(0.0, 1.0, size=(B_h, 1, 1)).astype(np.float32)
        mask = (rng.random(B_h) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc_b = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs_b = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr_b = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B_h) < 0.45, rng.uniform(1.0, 1.45, size=B_h), 1.0).astype(np.float32)
        brc_b[:, 1:, :] *= fat[:, None, None]
        bzs_b[:, 1:, :] *= fat[:, None, None]
        mr_b *= fat
        return {
            "t_brc": jnp.asarray(t_brc[it]), "t_bzs": jnp.asarray(t_bzs[it]), "t_mr": jnp.asarray(t_mr[it]), "t_reqs": jnp.asarray(t_reqs[it]),
            "t_cx": jnp.asarray(t_cx[it]), "t_cy": jnp.asarray(t_cy[it]), "t_cz": jnp.asarray(t_cz[it]), "t_ci": jnp.asarray(t_ci[it]),
            "b_brc": jnp.asarray(brc_b), "b_bzs": jnp.asarray(bzs_b), "b_mr": jnp.asarray(mr_b), "b_reqs": jnp.asarray(sample_wide_reqs(rng, B_h)),
        }

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val["boundary_r_cos"][:256])
    val_bzs = jnp.asarray(val["boundary_z_sin"][:256])
    val_mr = jnp.asarray(val["minor_radius"][:256])
    val_reqs = jnp.asarray(sample_wide_reqs(val_rng, 256))

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 3e-4, 500, 30000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, b, w_teach):
        all_brc = jnp.concatenate([b["t_brc"], b["b_brc"]], axis=0)
        all_bzs = jnp.concatenate([b["t_bzs"], b["b_bzs"]], axis=0)
        all_mr = jnp.concatenate([b["t_mr"], b["b_mr"]], axis=0)
        all_reqs = jnp.concatenate([b["t_reqs"], b["b_reqs"]], axis=0)
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v7(pr, rc, zs, q))(all_brc, all_bzs, all_reqs)
        phys_l, aux = physics_loss_v4(all_brc, all_bzs, all_mr, px, py, pz, pi, all_reqs, n_coil_pts=96, n_th=30, n_ze=30)

        # Gentle teacher L1 on normalized coils for first half (decays over training)
        R0_t = jnp.maximum(jnp.abs(b["t_brc"][:, 0, 4]), 0.1)[:, None, None]
        l_t = (
            jnp.mean(jnp.abs(px[:B_h] - b["t_cx"]) / R0_t)
            + jnp.mean(jnp.abs(py[:B_h] - b["t_cy"]) / R0_t)
            + jnp.mean(jnp.abs(pz[:B_h] - b["t_cz"]) / R0_t)
            + 0.2 * jnp.mean(jnp.abs(pi[:B_h] - b["t_ci"]) / (1e5 * R0_t[:, :, 0]))
        )
        return phys_l + 6.0 * aux[1] + w_teach * l_t, (phys_l, l_t, aux)

    @jax.jit
    def step(pr, o, b, wt):
        (l, extra), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b, wt)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, extra

    @jax.jit
    def eval_val(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v7(pr, rc, zs, q))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = -1.0
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v7_best.pkl"
    print("Training direct_v7 (768x4, 30x30 physics + decaying teacher anchor, 30k steps)...", flush=True)
    for s in range(1, 30001):
        wt = np.float32(max(0.0, 2.0 * (1.0 - s / 15000.0)))
        params, opt_s, l, (pl, lt, _) = step(params, opt_s, sample_batch(), wt)
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "strict": sp, "val": float(vl)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr_p={float(pl):.3f} lt={float(lt):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
