import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4

def init_flow_net(key, in_dim=336, h=512, n_layers=4):
    keys = jax.random.split(key, n_layers * 2 + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = [{"l1": lin(keys[2*i+1], h, h), "l2": lin(keys[2*i+2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)} for i in range(n_layers)]
    return {"in": lin(keys[0], in_dim, h), "blocks": blocks, "out": lin(keys[-1], h, 230, 0.02)}

def make_cond(b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    log_reqs = jnp.log(jnp.maximum(reqs, 1e-4))
    mr_est = jnp.array([jnp.abs(b_rcos[1, 4]) / R0], jnp.float32)
    return jnp.concatenate([rc_n, zs_n, reqs, log_reqs, mr_est]), R0

def forward_vel(params, x_t, t, cond):
    f1, f2, f3 = 2.0 * np.pi * t, 4.0 * np.pi * t, 8.0 * np.pi * t
    t_emb = jnp.array([t, jnp.sin(f1), jnp.cos(f1), jnp.sin(f2), jnp.cos(f2), jnp.sin(f3), jnp.cos(f3)], jnp.float32)
    x_in = jnp.concatenate([x_t, cond, t_emb])
    h = jax.nn.silu(base.lin(params["in"], x_in))
    for blk in params["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    return base.lin(params["out"], h)

def sample_euler(params, b_rcos, b_zsin, reqs, z, dx_std, n_steps=4):
    cond, R0 = make_cond(b_rcos, b_zsin, reqs)
    cm0, cur0, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.20)
    x0_base = jnp.concatenate([cm0.reshape(225), cur0 / 1e5])
    x = z
    dt = jnp.float32(1.0 / n_steps)
    for k in range(n_steps):
        t = jnp.float32(k / n_steps)
        v = forward_vel(params, x, t, cond)
        x = x + dt * v
    x_full = x0_base + x * dx_std
    cm = x_full[:225].reshape(5, 3, 15) * R0
    cur = x_full[225:] * 1e5 * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def main():
    t0 = time.time()
    d = np.load(Path.home() / "coilstellaration-work" / "lm_teacher_25k.npz")
    brc, bzs, mr, reqs = d["boundary_r_cos"], d["boundary_z_sin"], d["minor_radius"], d["reqs"]
    cx, cy, cz, ci = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
    N_all = brc.shape[0]
    print(f"Loaded lm_teacher_25k: N={N_all}, req_fe quantiles={np.quantile(reqs[:,3], [0.1,0.5,0.9])}", flush=True)

    # Precompute R0-normalized dx1 = x1 - x0_base and per-dim std
    @jax.jit
    def compute_dx1(b_rc, b_zs, rq, x, y, z, cur):
        def one(rc, zs, q, xi, yi, zi, c):
            R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
            cm0, cur0, _, _, _ = smooth_offset_init(rc, zs, q, d_mult=1.20)
            x0_base = jnp.concatenate([cm0.reshape(225), cur0 / 1e5])
            cm_n = jnp.stack([xi, yi, zi], axis=1) / R0
            x1 = jnp.concatenate([cm_n.reshape(225), c / (1e5 * R0)])
            return x1 - x0_base
        return jax.vmap(one)(b_rc, b_zs, rq, x, y, z, cur)

    dx1_list = []
    for i in range(0, N_all, 1024):
        s = slice(i, min(i + 1024, N_all))
        dx1_list.append(np.array(compute_dx1(jnp.asarray(brc[s]), jnp.asarray(bzs[s]), jnp.asarray(reqs[s]), jnp.asarray(cx[s]), jnp.asarray(cy[s]), jnp.asarray(cz[s]), jnp.asarray(ci[s]))))
    dx1_all = np.concatenate(dx1_list, 0)
    dx_std_np = np.maximum(np.std(dx1_all[:20000], axis=0), 0.02).astype(np.float32)
    dx_std = jnp.asarray(dx_std_np)
    dx1_norm = (dx1_all / dx_std_np[None, :]).astype(np.float32)

    N_tr = N_all - 512
    params = init_flow_net(jax.random.PRNGKey(2030), in_dim=336, h=512, n_layers=4)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(5e-4, 40000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    rng = np.random.default_rng(4242)
    B = 256

    def sample_batch():
        idx = rng.integers(0, N_tr, size=B)
        return {
            "b_rcos": jnp.asarray(brc[idx]),
            "b_zsin": jnp.asarray(bzs[idx]),
            "reqs": jnp.asarray(reqs[idx]),
            "dx1n": jnp.asarray(dx1_norm[idx]),
            "z": jnp.asarray(rng.standard_normal((B, 230), dtype=np.float32)),
            "t": jnp.asarray(rng.uniform(0.0, 1.0, size=(B,)).astype(np.float32)),
        }

    val_rng = np.random.default_rng(999)
    val_brc = jnp.asarray(brc[N_tr:N_tr+256])
    val_bzs = jnp.asarray(bzs[N_tr:N_tr+256])
    val_mr = jnp.asarray(mr[N_tr:N_tr+256])
    val_reqs = jnp.asarray(reqs[N_tr:N_tr+256])
    val_z = jnp.asarray(val_rng.standard_normal((256, 230), dtype=np.float32))

    def loss_fn(pr, b):
        def one(rc, zs, q, dx1n, z, t):
            cond, _ = make_cond(rc, zs, q)
            xt = (1.0 - t) * z + t * dx1n
            vp = forward_vel(pr, xt, t, cond)
            return jnp.mean((vp - (dx1n - z)) ** 2)
        return jnp.mean(jax.vmap(one)(b["b_rcos"], b["b_zsin"], b["reqs"], b["dx1n"], b["z"], b["t"]))

    @jax.jit
    def step(pr, o, b):
        l, g = jax.value_and_grad(loss_fn)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l

    @jax.jit
    def eval_physics(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q, z: sample_euler(pr, rc, zs, q, z, dx_std, 4))(val_brc, val_bzs, val_reqs, val_z)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=24, n_ze=24)

    best_strict = -1.0
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "flow_seed_best.pkl"
    print("Training Rectified Flow Seed Generator (512x4, 40k steps)...", flush=True)
    for s in range(1, 40001):
        params, opt_s, l = step(params, opt_s, sample_batch())
        if s == 1 or s % 2000 == 0:
            vl, vaux = eval_physics(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_strict or s == 1:
                best_strict = max(best_strict, sp)
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "dx_std": dx_std_np, "step": s, "strict": sp, "val": float(vl)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | fm_mse={float(l):.4f} | val_phys={float(vl):.3f} | 4-step strict={sp:.3f} (best={best_strict:.3f}) v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
