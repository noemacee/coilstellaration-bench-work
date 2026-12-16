import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import forward_dense, dense_physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "rb") as f:
    ws0 = pickle.load(f)
stats = ws0["stats"]

# Precompute fast 16x16 half-period surface & P=32 coil bases for feedback features!
def precompute_fb(n_pol=5, n_tor=9, n_th=16, n_ze=16, P=32, nfp=3):
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    bases_c = base.precompute_bases(n_pol, n_tor, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=nfp)
    R_list, s_list = [], []
    for k in range(nfp):
        a = 2.0 * np.pi * k / nfp
        ca, sa = np.cos(a), np.sin(a)
        R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
        s_list.append(1.0)
        R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
        s_list.append(-1.0)
    return {
        "cos_a": jnp.asarray(cos_a), "sin_a": jnp.asarray(sin_a),
        "dcos_dth": jnp.asarray(dcos_dth), "dcos_dze": jnp.asarray(dcos_dze),
        "dsin_dth": jnp.asarray(dsin_dth), "dsin_dze": jnp.asarray(dsin_dze),
        "cos_ze": jnp.asarray(cos_ze), "sin_ze": jnp.asarray(sin_ze),
        "Bc": jnp.asarray(bases_c[0], jnp.float32), "dBc": jnp.asarray(bases_c[1], jnp.float32), "d2Bc": jnp.asarray(bases_c[2], jnp.float32),
        "R_sym": jnp.asarray(np.stack(R_list, 0), jnp.float32), "s_sym": jnp.asarray(np.array(s_list, np.float32), jnp.float32),
        "mask": jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, P, 30, P)).reshape(5 * P, 30 * P),
    }

FB = precompute_fb()

def eval_feedback_1(b_rcos, b_zsin, reqs, x_norm, R0):
    # x_norm: (230,) normalized coil modes (c_modes) & currents (curr / 1e5)
    rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
    R_s, Z_s = FB["cos_a"] @ rc_n, FB["sin_a"] @ zs_n
    dR_th, dR_ze = FB["dcos_dth"] @ rc_n, FB["dcos_dze"] @ rc_n
    dZ_th, dZ_ze = FB["dsin_dth"] @ zs_n, FB["dsin_dze"] @ zs_n
    surf_pts = jnp.stack([R_s * FB["cos_ze"], R_s * FB["sin_ze"], Z_s], axis=-1)
    e_th = jnp.stack([dR_th * FB["cos_ze"], dR_th * FB["sin_ze"], dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * FB["cos_ze"] - R_s * FB["sin_ze"], dR_ze * FB["sin_ze"] + R_s * FB["cos_ze"], dZ_ze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1)
    surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)

    cm = x_norm[:225].reshape(5, 3, 15)
    ci = x_norm[225:] * 1e5
    P = FB["Bc"].shape[1]
    dt_w = jnp.float32(2.0 * np.pi / P)
    c0 = jnp.matmul(cm, FB["Bc"]).transpose(0, 2, 1)  # (5, P, 3)
    dc0 = jnp.matmul(cm, FB["dBc"]).transpose(0, 2, 1)
    d2c0 = jnp.matmul(cm, FB["d2Bc"]).transpose(0, 2, 1)
    all_pts = (FB["R_sym"] @ c0.reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(30 * P, 3)
    all_dl = (FB["R_sym"] @ (dc0 * dt_w).reshape(5 * P, 3).T).transpose(0, 2, 1).reshape(30 * P, 3)
    all_I = jnp.repeat((FB["s_sym"][:, None] * ci[None, :]).reshape(-1), P)

    diff = surf_pts[:, None, :] - all_pts[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    B = jnp.sum(jnp.cross(all_dl[None, :, :], diff) * (all_I[None, :] * inv_r3)[:, :, None], axis=1)
    fe = jnp.sum(B * surf_n, axis=-1) * jax.lax.rsqrt(jnp.sum(B * B, axis=-1) + 1e-8)

    c_flat = c0.reshape(5 * P, 3)
    c_sq = jnp.sum(c_flat * c_flat, axis=-1, keepdims=True)
    a_sq = jnp.sum(all_pts * all_pts, axis=-1)[None, :]
    d_cc = jnp.sqrt(jnp.maximum(jnp.min(jnp.maximum(c_sq + a_sq - 2.0 * (c_flat @ all_pts.T), 0.0) + FB["mask"], axis=-1), 0.0) + 1e-10)
    d_cp = jnp.sqrt(jnp.maximum(jnp.min(d2, axis=-1), 0.0) + 1e-8)
    spd2 = jnp.sum(dc0 * dc0, axis=-1) + 1e-8
    curv = jnp.sqrt(jnp.sum(jnp.cross(dc0, d2c0, axis=-1)**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2))

    # Normalized physics residuals (clipped for stability): 256 + 160 + 256 + 160 = 832 dims
    f_fe = jnp.clip(fe / req_fe, -10.0, 10.0)
    f_cc = jnp.clip((req_cc - d_cc) / req_cc, -2.0, 5.0)
    f_cp = jnp.clip((req_cp - d_cp) / req_cp, -2.0, 5.0)
    f_cv = jnp.clip((curv - req_cv) / req_cv, -2.0, 5.0).reshape(-1)
    return jnp.concatenate([f_fe, f_cc, f_cp, f_cv])

def init_corr(key, in_dim, out_dim=230, h=768, num_blocks=4):
    k1, k2, *ks = jax.random.split(key, num_blocks + 2)
    def lin(k, i, o, scale=1.0):
        w = jax.random.normal(k, (i, o), dtype=jnp.float32) * (scale / np.sqrt(i))
        return {"w": w, "b": jnp.zeros((o,), dtype=jnp.float32)}
    blocks = []
    for bk in ks:
        bk1, bk2 = jax.random.split(bk)
        blocks.append({
            "g": jnp.ones((h,), dtype=jnp.float32), "beta": jnp.zeros((h,), dtype=jnp.float32),
            "l1": lin(bk1, h, h), "l2": lin(bk2, h, h, scale=0.5),
        })
    return {"in": lin(k1, in_dim, h), "blocks": blocks, "out": lin(k2, h, out_dim, scale=0.05)}

def forward_corr(p_c, feat):
    h = jax.nn.gelu(base.lin(p_c["in"], feat))
    for blk in p_c["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    return base.lin(p_c["out"], h)

def forward_model(params, b_rcos, b_zsin, reqs):
    c_modes, curr, R0 = forward_dense(params["base"], stats, b_rcos, b_zsin, reqs, 9, 5, 15)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    log_r = (jnp.log(jnp.maximum(reqs, 1e-4)) - jnp.array([-0.5, -0.2, 1.2, -3.0], jnp.float32)) / jnp.array([0.5, 0.4, 0.4, 1.2], jnp.float32)
    x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)

    for corr_p in params["corrs"]:
        fb = eval_feedback_1(b_rcos, b_zsin, reqs, x, R0)
        feat = jnp.concatenate([bn, log_r, x, fb])
        x = x + 0.3 * forward_corr(corr_p, feat)

    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    in_corr = 90 + 4 + 230 + 832  # 1156
    params = {
        "base": ws0["p_init"],
        "corrs": [
            init_corr(jax.random.PRNGKey(101), in_corr, 230, h=768, num_blocks=4),
            init_corr(jax.random.PRNGKey(102), in_corr, 230, h=768, num_blocks=4),
        ],
    }
    rng = np.random.default_rng(555)
    B = 64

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
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 3e-4, 400, 10000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(p, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_model(p, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"])

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training 2-round Neural-Biot-Savart Corrector (10,000 steps, B=64)...")
    for s in range(1, 10001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "neural_bs_2round.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
