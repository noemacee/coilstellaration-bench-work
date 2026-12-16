import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import dense_physics_loss
from train_surfnet import init_surfnet, forward_surfnet, stats, wt_brc, wt_bzs, wt_mr, wt_rq, wt_cx, wt_cy, wt_cz, wt_ci

print("Devices:", jax.devices(), flush=True)

def main():
    t0 = time.time()
    train, _ = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0] - 256
    p = init_surfnet(jax.random.PRNGKey(4242))
    rng = np.random.default_rng(777)
    B = 128

    def sample_batch():
        idx = rng.integers(0, N, size=B // 2)
        widx = rng.integers(0, Nw, size=B // 2) + 256
        return {
            "b_rcos": jnp.asarray(np.concatenate([train["boundary_r_cos"][idx], wt_brc[widx]], 0)),
            "b_zsin": jnp.asarray(np.concatenate([train["boundary_z_sin"][idx], wt_bzs[widx]], 0)),
            "mr": jnp.asarray(np.concatenate([train["minor_radius"][idx], wt_mr[widx]], 0)),
            "reqs": jnp.asarray(np.concatenate([sample_wide_reqs(rng, B // 2), wt_rq[widx]], 0)),
            "t_cx": jnp.asarray(wt_cx[widx]), "t_cy": jnp.asarray(wt_cy[widx]),
            "t_cz": jnp.asarray(wt_cz[widx]), "t_ci": jnp.asarray(wt_ci[widx]),
        }

    val_b = {
        "b_rcos": jnp.asarray(wt_brc[:256]), "b_zsin": jnp.asarray(wt_bzs[:256]),
        "mr": jnp.asarray(wt_mr[:256]), "reqs": jnp.asarray(wt_rq[:256]),
        "t_cx": jnp.asarray(wt_cx[:256]), "t_cy": jnp.asarray(wt_cy[:256]),
        "t_cz": jnp.asarray(wt_cz[:256]), "t_ci": jnp.asarray(wt_ci[:256]),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(2e-4, 25000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(p)

    def loss_fn(pr, batch, w_mse=0.5):
        cm, cur, R0 = jax.vmap(lambda brc, bzs, rq: forward_surfnet(pr, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px, py, pz, pi = cm[:, :, 0, :] * R0[:, None, None], cm[:, :, 1, :] * R0[:, None, None], cm[:, :, 2, :] * R0[:, None, None], cur * R0[:, None]
        l_phys, aux = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=20, n_ze=20)
        # Ordered MSE on wide_teacher half (no Chamfer sign/permutation ambiguity!)
        m = B // 2 if px.shape[0] == B else 0
        if m > 0:
            l_mse = jnp.mean((px[m:] - batch["t_cx"])**2 + (py[m:] - batch["t_cy"])**2 + (pz[m:] - batch["t_cz"])**2) + jnp.mean(((pi[m:] - batch["t_ci"]) / 1e5)**2)
        else:
            l_mse = jnp.mean((px - batch["t_cx"])**2 + (py - batch["t_cy"])**2 + (pz - batch["t_cz"])**2) + jnp.mean(((pi - batch["t_ci"]) / 1e5)**2)
        return l_phys + w_mse * l_mse, aux

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b, 0.5)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b, 0.0)

    best_val = 1e9
    print("Training SurfNet-Ordered (25,000 steps, B=128, GPU 4)...", flush=True)
    for s in range(1, 25001):
        p, opt_s, l, aux = step(p, opt_s, sample_batch())
        if s == 1 or s % 2500 == 0:
            vl, vaux = eval_val(p)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_ordered_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(p), "stats": jax.device_get(stats)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
