import pickle, time, glob
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import dense_physics_loss
from nescoil_mod import (
    cos_p, sin_p, dcos_dth_p, dcos_dze_p, dsin_dth_p, dsin_dze_p, cos_ze_p, sin_ze_p,
    cos_w, sin_w, cos_ze_w, sin_ze_w, th_w_j, n_th_w, n_ze_w,
    B_ze_pinv, dB_ze_j, R_fp, dPhi_th_all, dPhi_ze_all, dth_dze, M_modes, reg_diag,
    modes_m, modes_n, th_c_j, ks_ze_abs, ks_ze_neg, targets_phi, B_pinv_filt
)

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

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(1.0 / (1.0 + 0.5 * ks**2), (5, 3, 15)).reshape(225))

def init_mlp(key, in_dim=94, h=512, out_dim=2+M_modes+5+225):
    keys = jax.random.split(key, 5)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    return {
        "in": lin(keys[0], in_dim, h),
        "b1": {"l1": lin(keys[1], h, h), "l2": lin(keys[2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)},
        "b2": {"l1": lin(keys[3], h, h), "l2": lin(keys[4], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)},
        "out": lin(keys[4], h, out_dim, 0.01),
    }

def forward_neural_nescoil(params, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_f = (b_rcos / R0).reshape(45)
    zs_f = (b_zsin / R0).reshape(45)
    x_in = jnp.concatenate([rc_f, zs_f, reqs])
    h = jax.nn.silu(base.lin(params["in"], x_in))
    for blk in (params["b1"], params["b2"]):
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    raw = base.lin(params["out"], h)
    d_mult = 1.25 + 0.4 * jnp.tanh(raw[0])
    lam_val = 40.0 * jnp.exp(jnp.clip(raw[1], -3.0, 2.0))
    c_delta = 0.2 * jnp.tanh(raw[2:2+M_modes])
    cur_scale = 1.0 + 0.5 * jnp.tanh(raw[2+M_modes:7+M_modes])
    dx_cm = raw[7+M_modes:] * spec_scale_cm * 0.2

    R_p = (cos_p @ rc_f[:, None])[:, 0]
    Z_p = (sin_p @ zs_f[:, None])[:, 0]
    dR_th_p = (dcos_dth_p @ rc_f[:, None])[:, 0]
    dR_ze_p = (dcos_dze_p @ rc_f[:, None])[:, 0]
    dZ_th_p = (dsin_dth_p @ zs_f[:, None])[:, 0]
    dZ_ze_p = (dsin_dze_p @ zs_f[:, None])[:, 0]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_p * dZ_th_p)) + 1e-8)
    p_pts = jnp.stack([R_p * cos_ze_p, R_p * sin_ze_p, Z_p], axis=-1)
    eth_p = jnp.stack([dR_th_p * cos_ze_p, dR_th_p * sin_ze_p, dZ_th_p], axis=-1)
    eze_p = jnp.stack([dR_ze_p * cos_ze_p - R_p * sin_ze_p, dR_ze_p * sin_ze_p + R_p * cos_ze_p, dZ_ze_p], axis=-1)
    nv_p = jnp.cross(eth_p, eze_p)
    p_n = nv_p * jax.lax.rsqrt(jnp.sum(nv_p * nv_p, axis=-1, keepdims=True) + 1e-12)

    R_w0 = (cos_w @ rc_f[:, None])[:, 0].reshape(n_th_w, n_ze_w)
    Z_w0 = (sin_w @ zs_f[:, None])[:, 0].reshape(n_th_w, n_ze_w)
    R_ctr = jnp.mean(R_w0, axis=0)
    Z_ctr = jnp.mean(Z_w0, axis=0)
    dR = R_w0 - R_ctr[None, :]
    dZ = Z_w0 - Z_ctr[None, :]
    r_max = jnp.max(jnp.sqrt(dR * dR + dZ * dZ + 1e-8), axis=0)
    d_off = jnp.maximum(reqs[1], 0.5) * mr_unit * d_mult
    r_coil = r_max + d_off

    c_Rctr = (R_ctr[None, :] @ B_ze_pinv)[0]
    c_Zctr = (Z_ctr[None, :] @ B_ze_pinv)[0]
    c_rcoil = (r_coil[None, :] @ B_ze_pinv)[0]
    dR_ctr_ze = (c_Rctr[None, :] @ dB_ze_j)[0]
    dZ_ctr_ze = (c_Zctr[None, :] @ dB_ze_j)[0]
    drcoil_ze = (c_rcoil[None, :] @ dB_ze_j)[0]

    R_w = R_ctr[None, :] + r_coil[None, :] * jnp.cos(th_w_j)
    Z_w = Z_ctr[None, :] + r_coil[None, :] * jnp.sin(th_w_j)
    dR_th_w = -r_coil[None, :] * jnp.sin(th_w_j)
    dZ_th_w = r_coil[None, :] * jnp.cos(th_w_j)
    dR_ze_w = dR_ctr_ze[None, :] + drcoil_ze[None, :] * jnp.cos(th_w_j)
    dZ_ze_w = dZ_ctr_ze[None, :] + drcoil_ze[None, :] * jnp.sin(th_w_j)

    w_pts_per = jnp.stack([R_w * cos_ze_w, R_w * sin_ze_w, Z_w], axis=-1).reshape(256, 3)
    w_rth_per = jnp.stack([dR_th_w * cos_ze_w, dR_th_w * sin_ze_w, dZ_th_w], axis=-1).reshape(256, 3)
    w_rze_per = jnp.stack([dR_ze_w * cos_ze_w - R_w * sin_ze_w, dR_ze_w * sin_ze_w + R_w * cos_ze_w, dZ_ze_w], axis=-1).reshape(256, 3)

    W_pts = jnp.einsum("fij,nj->fni", R_fp, w_pts_per).reshape(768, 3)
    W_rth = jnp.einsum("fij,nj->fni", R_fp, w_rth_per).reshape(768, 3)
    W_rze = jnp.einsum("fij,nj->fni", R_fp, w_rze_per).reshape(768, 3)

    diff = p_pts[:, None, :] - W_pts[None, :, :]
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    ww = (jax.lax.rsqrt(d2) / d2) * dth_dze
    G_flat = (jnp.cross(diff, p_n[:, None, :]) * ww[:, :, None]).reshape(100, 768 * 3)
    b0 = (G_flat @ W_rth.reshape(768 * 3, 1))[:, 0]
    K_modes = (dPhi_ze_all[:, :, None] * W_rth[None, :, :] - dPhi_th_all[:, :, None] * W_rze[None, :, :]).reshape(M_modes, 768 * 3).T
    A = G_flat @ K_modes

    H = A.T @ A + lam_val * jnp.diag(reg_diag)
    g_rhs = -(A.T @ b0[:, None])[:, 0]
    inv_d = 1.0 / jnp.maximum(jnp.diag(H), 1e-3)
    c = jnp.zeros(M_modes, jnp.float32)
    r = g_rhs
    z = inv_d * r
    p = z
    rz = jnp.sum(r * z)
    for _ in range(16):
        Ap = jnp.sum(H * p[None, :], axis=1)
        pAp = jnp.sum(p * Ap)
        al = rz / jnp.maximum(pAp, 1e-10)
        c = c + al * p
        r = r - al * Ap
        z = inv_d * r
        rz_new = jnp.sum(r * z)
        p = z + (rz_new / jnp.maximum(rz, 1e-10)) * p
        rz = rz_new
    c = c + c_delta

    ze_k = jnp.broadcast_to(targets_phi[:, None], (5, 32))
    for _ in range(6):
        ang = modes_m[:, None, None] * th_c_j[None, None, :] - modes_n[:, None, None] * ze_k[None, :, :]
        f_val = (ze_k - targets_phi[:, None]) + jnp.sum(c[:, None, None] * jnp.sin(ang), axis=0)
        df_val = 1.0 + jnp.sum((c * (-modes_n))[:, None, None] * jnp.cos(ang), axis=0)
        ze_k = ze_k - f_val / jnp.clip(df_val, 0.25, 4.0)

    ang_z = ks_ze_abs[:, None, None] * ze_k[None, :, :]
    B_zk = jnp.where(ks_ze_neg[:, None, None], jnp.sin(ang_z), jnp.cos(ang_z))
    R_ctr_k = jnp.sum(c_Rctr[:, None, None] * B_zk, axis=0)
    Z_ctr_k = jnp.sum(c_Zctr[:, None, None] * B_zk, axis=0)
    r_coil_k = jnp.sum(c_rcoil[:, None, None] * B_zk, axis=0)
    Rk = R_ctr_k + r_coil_k * jnp.cos(th_c_j[None, :])
    Zk = Z_ctr_k + r_coil_k * jnp.sin(th_c_j[None, :])
    cx_m = jnp.sum((Rk * jnp.cos(ze_k))[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cy_m = jnp.sum((Rk * jnp.sin(ze_k))[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cz_m = jnp.sum(Zk[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cm = (jnp.stack([cx_m, cy_m, cz_m], axis=1) + dx_cm.reshape(5, 3, 15)) * R0
    cur = 3e5 * cur_scale * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0]
    params = init_mlp(jax.random.PRNGKey(5050))
    rng = np.random.default_rng(1212)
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
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(optax.cosine_decay_schedule(2e-4, 15000, alpha=0.05), weight_decay=1e-4))
    opt_s = opt.init(params)

    def loss_fn(pr, batch, use_mse=True):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_neural_nescoil(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        l_phys, aux = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=24, n_ze=24)
        if use_mse:
            m = B // 2
            l_mse = jnp.mean((px[m:] - batch["t_cx"])**2 + (py[m:] - batch["t_cy"])**2 + (pz[m:] - batch["t_cz"])**2) + jnp.mean(((pi[m:] - batch["t_ci"]) / 1e5)**2)
            return l_phys + 0.1 * l_mse, aux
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
    print("Training Neural-NESCOIL (~3.2ms target, 15,000 steps, GPU 2)...", flush=True)
    for s in range(1, 15001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "neural_nescoil_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={float(vaux[0]):.3f} v_fe={float(vaux[1]):.3f} v_cc={float(vaux[2]):.3f} v_cp={float(vaux[3]):.3f} v_cv={float(vaux[4]):.3f}", flush=True)

if __name__ == "__main__":
    main()
