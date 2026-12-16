import pickle, time, glob
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import forward_dense, dense_physics_loss, stats as dense_stats

files = sorted(glob.glob(str(Path.home() / "coilstellaration-work" / "data_cache" / "wide_teacher_w*.npz")))
print("Loading teacher files:", files, flush=True)
datas = [np.load(f) for f in files]
wt_brc = np.concatenate([d["b_rcos"] for d in datas], 0)
wt_bzs = np.concatenate([d["b_zsin"] for d in datas], 0)
wt_mr = np.concatenate([d["mr"] for d in datas], 0)
wt_rq = np.concatenate([d["reqs"] for d in datas], 0)
wt_cx = np.concatenate([d["cx"] for d in datas], 0)
wt_cy = np.concatenate([d["cy"] for d in datas], 0)
wt_cz = np.concatenate([d["cz"] for d in datas], 0)
wt_ci = np.concatenate([d["ci"] for d in datas], 0)
print(f"Total wide_teacher samples: {wt_brc.shape[0]}", flush=True)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_teacher.pkl", "rb") as f:
    ws = pickle.load(f)
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

def main():
    t0 = time.time()
    train, _ = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0] - 512
    p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws.get("p_init", ws.get("params")))
    rng = np.random.default_rng(2027)
    B = 128

    def sample_batch():
        idx = rng.integers(0, N, size=B // 2)
        widx = rng.integers(0, Nw, size=B // 2) + 512
        return {
            "b_rcos": jnp.asarray(np.concatenate([train["boundary_r_cos"][idx], wt_brc[widx]], 0)),
            "b_zsin": jnp.asarray(np.concatenate([train["boundary_z_sin"][idx], wt_bzs[widx]], 0)),
            "mr": jnp.asarray(np.concatenate([train["minor_radius"][idx], wt_mr[widx]], 0)),
            "reqs": jnp.asarray(np.concatenate([sample_wide_reqs(rng, B // 2), wt_rq[widx]], 0)),
            "t_cx": jnp.asarray(wt_cx[widx]), "t_cy": jnp.asarray(wt_cy[widx]),
            "t_cz": jnp.asarray(wt_cz[widx]), "t_ci": jnp.asarray(wt_ci[widx]),
        }

    val_b = {
        "b_rcos": jnp.asarray(wt_brc[:512]), "b_zsin": jnp.asarray(wt_bzs[:512]),
        "mr": jnp.asarray(wt_mr[:512]), "reqs": jnp.asarray(wt_rq[:512]),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(1e-4, 30000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(p)

    def loss_fn(pr, batch, use_mse=True):
        cm, cur, R0 = jax.vmap(lambda brc, bzs, rq: forward_dense(pr, st, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px, py, pz, pi = cm[:, :, 0, :] * R0[:, None, None], cm[:, :, 1, :] * R0[:, None, None], cm[:, :, 2, :] * R0[:, None, None], cur * R0[:, None]
        l_phys, aux = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=20, n_ze=20)
        if use_mse:
            m = B // 2
            l_mse = jnp.mean((px[m:] - batch["t_cx"])**2 + (py[m:] - batch["t_cy"])**2 + (pz[m:] - batch["t_cz"])**2) + jnp.mean(((pi[m:] - batch["t_ci"]) / 1e5)**2)
            return l_phys + 0.25 * l_mse, aux
        return l_phys, aux

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b, True)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b, False)

    best_val = 1e9
    print("Training Dense1024-20k (30,000 steps, B=128, GPU 3)...", flush=True)
    for s in range(1, 30001):
        p, opt_s, l, aux = step(p, opt_s, sample_batch())
        if s == 1 or s % 3000 == 0:
            vl, vaux = eval_val(p)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_20k.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p), "stats": jax.device_get(st)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
