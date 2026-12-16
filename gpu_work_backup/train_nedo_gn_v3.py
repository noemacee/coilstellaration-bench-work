import pickle, time, glob
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import forward_dense, dense_physics_loss, stats as dense_stats
from train_nedo_gn import g16, g24, compute_grad_diag, init_nedo
from test_2d_pareto import diag_reg

files = sorted(glob.glob(str(Path.home() / "coilstellaration-work" / "data_cache" / "wide_teacher_w*.npz")))
datas = [np.load(f) for f in files]
wt_brc = np.concatenate([d["b_rcos"] for d in datas], 0)
wt_bzs = np.concatenate([d["b_zsin"] for d in datas], 0)
wt_mr = np.concatenate([d["mr"] for d in datas], 0)
wt_rq = np.concatenate([d["reqs"] for d in datas], 0)
wt_cx = np.concatenate([d["cx"] for d in datas], 0)
wt_cy = np.concatenate([d["cy"] for d in datas], 0)
wt_cz = np.concatenate([d["cz"] for d in datas], 0)
wt_ci = np.concatenate([d["ci"] for d in datas], 0)
print(f"Loaded {wt_brc.shape[0]} wide_teacher samples", flush=True)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_20k.pkl", "rb") as f:
    ws = pickle.load(f)
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(1.0 / (1.0 + 0.5 * ks**2), (5, 3, 15)).reshape(225))
spec_scale = jnp.concatenate([spec_scale_cm * 0.2, jnp.full((5,), 0.05, jnp.float32)])

def forward_nedo_v2(np_p, g_vec, d_vec, prev_dx, stats_feat):
    dx_diag = -g_vec / (d_vec + 0.05 * jnp.maximum(d_vec, 1e-2) * diag_reg)
    dx_diag = jnp.clip(dx_diag, -0.5, 0.5)
    log_d = (jnp.log1p(jnp.maximum(d_vec, 0.0)) - 3.0) * 0.25
    x_in = jnp.concatenate([dx_diag, log_d, prev_dx, stats_feat])
    h = jax.nn.silu(base.lin(np_p["in"], x_in))
    for blk in np_p["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    dx_corr = base.lin(np_p["out"], h) * spec_scale
    gate = jax.nn.softplus(np_p["alpha"] - 2.0)
    dx = gate * dx_diag + dx_corr
    dx = dx * jnp.minimum(1.0, 0.30 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
    return dx

p_init_frozen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
def solve_nedo_gn_k4_frozen(params, b_rcos, b_zsin, reqs):
    p_init, np_p = p_init_frozen, params
    cm, cur, R0 = forward_dense(p_init, st, b_rcos, b_zsin, reqs)
    rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    sched = [(g16, 1.0, 0), (g16, 2.5, 1), (g24, 6.0, 2), (g24, 15.0, 3)]
    for gr, wv, step_idx in sched:
        g_vec, d_vec, s_feat = compute_grad_diag(xv, jnp.float32(wv), rc_n, zs_n, reqs, gr)
        prog = jnp.array([step_idx / 3.0, float(step_idx < 2), float(step_idx >= 2), 0.0, 0.0, 0.0], jnp.float32)
        dx = forward_nedo_v2(np_p, g_vec, d_vec, prev_dx, jnp.concatenate([s_feat, prog]))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    ci_f = xv[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0]
    p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
    nedo_p = init_nedo(jax.random.PRNGKey(4242))
    params = nedo_p

    rng = np.random.default_rng(31415)
    B = 64
    def sample_batch():
        idx = rng.integers(0, N, size=B // 2)
        widx = rng.integers(0, Nw, size=B // 2)
        return {
            "b_rcos": jnp.asarray(np.concatenate([train["boundary_r_cos"][idx], wt_brc[widx]], 0)),
            "b_zsin": jnp.asarray(np.concatenate([train["boundary_z_sin"][idx], wt_bzs[widx]], 0)),
            "mr": jnp.asarray(np.concatenate([train["minor_radius"][idx], wt_mr[widx]], 0)),
            "reqs": jnp.asarray(np.concatenate([sample_wide_reqs(rng, B // 2), wt_rq[widx]], 0)),
            "t_cx": jnp.asarray(wt_cx[widx]), "t_cy": jnp.asarray(wt_cy[widx]),
            "t_cz": jnp.asarray(wt_cz[widx]), "t_ci": jnp.asarray(wt_ci[widx]),
        }

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(2e-4, 8000, alpha=0.05), weight_decay=2e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch, use_mse=True):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_nedo_gn_k4_frozen(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        l_phys, aux = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=20, n_ze=20)
        if use_mse:
            m = B // 2
            l_mse = jnp.mean((px[m:] - batch["t_cx"])**2 + (py[m:] - batch["t_cy"])**2 + (pz[m:] - batch["t_cz"])**2) + jnp.mean(((pi[m:] - batch["t_ci"]) / 1e5)**2)
            return l_phys + 0.5 * l_mse, aux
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
    print("Training NeDO-GN v2 (K=4: 16x16(2)+24x24(2), 12,000 steps, GPU 3)...", flush=True)
    for s in range(1, 8001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_gn_v3_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={float(vaux[0]):.3f} v_fe={float(vaux[1]):.3f} v_cc={float(vaux[2]):.3f} v_cp={float(vaux[3]):.3f} v_cv={float(vaux[4]):.3f}", flush=True)

if __name__ == "__main__":
    main()
