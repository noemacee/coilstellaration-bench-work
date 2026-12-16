import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
import physics_loss
import train_distill as td
from train_phys_wide import sample_wide_reqs
from test_2d_pareto import make_stage

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ws = pickle.load(f)

stg16 = make_stage(16, 16, 24, Pcc=64, Pcv=100)
solve_fn = lambda A, b: jax.scipy.linalg.cho_solve(jax.scipy.linalg.cho_factor(A), b)

def solve_k4_16(p_init, stats, b_rcos, b_zsin, reqs):
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, stats, b_rcos, b_zsin, reqs, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    w = jnp.ones(4, jnp.float32)
    lam = jnp.float32(0.05)
    xf, _, _ = stg16(x, w, lam, rc_n, zs_n, reqs, 4, solve_fn)
    cm_f = xf[:225].reshape(5, 3, 15) * R0
    ci_f = xf[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
    stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])
    rng = np.random.default_rng(42)
    B = 32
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
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:64]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:64]),
        "mr": jnp.asarray(val["minor_radius"][:64]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 64)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(3e-5, 1000, alpha=0.1), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_k4_16(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=24, n_zeta=24,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.03)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.03)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.03)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.03)
        sp = jnp.mean((phys["min_cc"] >= req_cc) & (phys["min_cp"] >= req_cp) & (phys["max_curv"] <= req_cv) & (phys["max_fe"] <= req_fe))
        l = jnp.mean(3.0 * (jnp.log1p(v_cc) + v_cc) + 2.0 * (jnp.log1p(v_cp) + v_cp) + 2.0 * (jnp.log1p(v_cv) + v_cv) + 5.0 * (jnp.log1p(v_fe) + 0.5 * v_fe))
        return l, (sp, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training p_init_e2e_v3 (1,000 steps, K=4 @ 16x16, loss @ 24x24)...", flush=True)
    for s in range(1, 1001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 100 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_v3_best.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": jax.device_get(stats)}, f)
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
