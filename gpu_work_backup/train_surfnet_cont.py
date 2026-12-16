import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import dense_physics_loss
from train_surfnet import forward_surfnet, chamfer_loss, wt_brc, wt_bzs, wt_mr, wt_rq, wt_cx, wt_cy, wt_cz, wt_ci

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_best.pkl", "rb") as f:
    ws = pickle.load(f)
stats = ws["stats"]

def main():
    t0 = time.time()
    train, _ = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0] - 256
    p = ws["params"]
    rng = np.random.default_rng(9999)
    B = 64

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
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-6, 1.5e-4, 500, 25000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(p)

    def loss_fn(params, batch, is_val=False):
        c_modes, curr, R0 = jax.vmap(lambda brc, bzs, rq: forward_surfnet(params, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px, py, pz = c_modes[:, :, 0, :] * R0[:, None, None], c_modes[:, :, 1, :] * R0[:, None, None], c_modes[:, :, 2, :] * R0[:, None, None]
        pi = curr * R0[:, None]
        l_phys, (sp, vfe, vcc, vcp, vcv) = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=24, n_ze=24)
        if is_val:
            return l_phys, (sp, vfe, vcc, vcp, vcv)
        h = B // 2
        l_ch = chamfer_loss(px[h:], py[h:], pz[h:], pi[h:], batch["t_cx"], batch["t_cy"], batch["t_cz"], batch["t_ci"], R0[h:])
        return l_phys + 0.5 * l_ch, (sp, vfe, vcc, vcp, vcv)

    @jax.jit
    def step(params, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b, False)
        u, o = opt.update(g, o, params)
        return optax.apply_updates(params, u), o, l, aux

    @jax.jit
    def eval_val(params):
        return loss_fn(params, val_b, True)

    best_val = 1e9
    print("Continuing SurfNet (25,000 steps, 24x24, 0.5*Chamfer + dense physics)...")
    for s in range(1, 25001):
        p, opt_s, l, aux = step(p, opt_s, sample_batch())
        if s == 1 or s % 2500 == 0:
            vl, vaux = eval_val(p)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_best_v2.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(p), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
