import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from train_coil_equiv_v9 import forward_v9
from train_coil_equiv_var import N_MAX, make_var_tokens
from train_coil_equiv_var_v6 import var_loss_v6

# Fast 16x16 physics loss for L2O gradient feedback
from test_fresh_lm_var import coil_basis, surf_basis, sym_mats

cos16, sin16, dcos_dth16, dcos_dnze16, dsin_dth16, dsin_dnze16, nze16 = surf_basis(16, 16)
B20, dB20, _, dt20 = coil_basis(20)
B48, _, _, _ = coil_basis(48)
_, dB64, d2B64, _ = coil_basis(64)
R_sym3, s_sign3, mask_s3 = sym_mats(jnp.int32(3))
# Keep only first 6 (2*3)
R3 = R_sym3[:6]; ss3 = s_sign3[:6]

def phys_grad_and_viol(cm5, ci5, rc_n, zs_n, req, mr_u):
    # cm5: (5, 3, 15), ci5: (5,) in R0=1 units
    def loss_fn(cm, ci):
        ze_s = nze16 / 3.0
        R_s, Z_s = cos16 @ rc_n, sin16 @ zs_n
        dR_th, dR_ze = dcos_dth16 @ rc_n, (dcos_dnze16 @ rc_n) * 3.0
        dZ_th, dZ_ze = dsin_dth16 @ zs_n, (dsin_dnze16 @ zs_n) * 3.0
        cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
        sx, sy, sz = (R_s * cze)[:, None], (R_s * sze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
        ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
        nx, ny, nz = nvx * inv_nv, nvy * inv_nv, nvz * inv_nv

        c0x, c0y, c0z = cm[:, 0, :] @ B20, cm[:, 1, :] @ B20, cm[:, 2, :] @ B20
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB20) * dt20, (cm[:, 1, :] @ dB20) * dt20, (cm[:, 2, :] @ dB20) * dt20
        px = R3[:, 0, 0, None, None]*c0x + R3[:, 0, 1, None, None]*c0y + R3[:, 0, 2, None, None]*c0z
        py = R3[:, 1, 0, None, None]*c0x + R3[:, 1, 1, None, None]*c0y + R3[:, 1, 2, None, None]*c0z
        pz = R3[:, 2, 0, None, None]*c0x + R3[:, 2, 1, None, None]*c0y + R3[:, 2, 2, None, None]*c0z
        dlx = R3[:, 0, 0, None, None]*dc0x + R3[:, 0, 1, None, None]*dc0y + R3[:, 0, 2, None, None]*dc0z
        dly = R3[:, 1, 0, None, None]*dc0x + R3[:, 1, 1, None, None]*dc0y + R3[:, 1, 2, None, None]*dc0z
        dlz = R3[:, 2, 0, None, None]*dc0x + R3[:, 2, 1, None, None]*dc0y + R3[:, 2, 2, None, None]*dc0z
        I_sc = (ss3[:, None] * ci[None, :])[:, :, None]
        M = 6 * 5 * 20
        rx, ry, rz = sx - px.reshape(1, M), sy - py.reshape(1, M), sz - pz.reshape(1, M)
        r2 = rx*rx + ry*ry + rz*rz + 1e-12
        wI = jnp.broadcast_to(I_sc, (6, 5, 20)).reshape(1, M) * (jax.lax.rsqrt(r2) / r2)
        Bx = jnp.sum((dly.reshape(1, M) * rz - dlz.reshape(1, M) * ry) * wI, axis=1)
        By = jnp.sum((dlz.reshape(1, M) * rx - dlx.reshape(1, M) * rz) * wI, axis=1)
        Bz = jnp.sum((dlx.reshape(1, M) * ry - dly.reshape(1, M) * rx) * wI, axis=1)
        fe = (Bx * nx + By * ny + Bz * nz) / jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
        l_fe = jnp.mean(jax.nn.relu((jnp.abs(fe) - 0.5 * req[3]) / req[3])**2)
        max_fe = jnp.max(jnp.abs(fe))

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B48, cm[:, 1, :] @ B48, cm[:, 2, :] @ B48
        apx = R3[:, 0, 0, None, None]*cc0x + R3[:, 0, 1, None, None]*cc0y + R3[:, 0, 2, None, None]*cc0z
        apy = R3[:, 1, 0, None, None]*cc0x + R3[:, 1, 1, None, None]*cc0y + R3[:, 1, 2, None, None]*cc0z
        apz = R3[:, 2, 0, None, None]*cc0x + R3[:, 2, 1, None, None]*cc0y + R3[:, 2, 2, None, None]*cc0z
        Mcc = 6 * 5 * 48
        apxf, apyf, apzf = apx.reshape(1, Mcc), apy.reshape(1, Mcc), apz.reshape(1, Mcc)
        d2_cp = (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2
        d_cp = jnp.sqrt(jnp.min(d2_cp, axis=1) + 1e-8) / mr_u
        l_cp = jnp.mean(jax.nn.relu((req[1] * 1.07 - d_cp) / req[1])**2)
        min_cp = jnp.min(d_cp)

        c0xf, c0yf, c0zf = cc0x.reshape(5 * 48, 1), cc0y.reshape(5 * 48, 1), cc0z.reshape(5 * 48, 1)
        c_id = jnp.repeat(jnp.arange(5), 48)[:, None]
        sc_s = jnp.repeat(jnp.arange(6), 5 * 48)[None, :]
        sc_c = jnp.tile(jnp.repeat(jnp.arange(5), 48), 6)[None, :]
        d2_cc = jnp.where(~((sc_s == 0) & (c_id == sc_c)), (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
        d_cc = jnp.sqrt(jnp.min(d2_cc, axis=1) + 1e-8) / mr_u
        l_cc = jnp.mean(jax.nn.relu((req[0] * 1.08 - d_cc) / req[0])**2)
        min_cc = jnp.min(d_cc)

        dcx, dcy, dcz = cm[:, 0, :] @ dB64, cm[:, 1, :] @ dB64, cm[:, 2, :] @ dB64
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B64, cm[:, 1, :] @ d2B64, cm[:, 2, :] @ d2B64
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
        cx_n, cy_n, cz_n = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        curv = jnp.sqrt(cx_n*cx_n + cy_n*cy_n + cz_n*cz_n + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_u
        l_cv = jnp.mean(jax.nn.relu((curv - req[2] * 0.90) / req[2])**2)
        max_cv = jnp.max(curv)

        tot = l_fe + 2.0 * l_cc + 2.0 * l_cp + 2.0 * l_cv
        v4 = jnp.array([
            (max_fe - req[3]) / req[3],
            (req[0] - min_cc) / req[0],
            (req[1] - min_cp) / req[1],
            (max_cv - req[2]) / req[2],
        ])
        return tot, v4

    (tot, v4), (gcm, gci) = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(cm5, ci5)
    return gcm, gci, v4

def init_step_net(key, hid=192):
    keys = jax.random.split(key, 8)
    def lin(k, d_in, d_out, scale=0.05):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    # Per-coil input: cm(45) + gcm_log(45) + gcm_unit(45) + ci(1) + gci_log(1) + v4(4) + req(4) + step_oh(8) = 153
    return {
        "in_proj": lin(keys[0], 153, hid, 1.0),
        "attn_q": lin(keys[1], hid, hid, 1.0),
        "attn_k": lin(keys[2], hid, hid, 1.0),
        "attn_v": lin(keys[3], hid, hid, 1.0),
        "ff1": lin(keys[4], hid, hid * 2, 1.0),
        "ff2": lin(keys[5], hid * 2, hid, 0.5),
        "out": lin(keys[6], hid, 47, 0.02),  # 45 dcm + 1 dci + 1 log_alpha
    }

def step_net_fwd(sp, cm5, ci5, gcm, gci, v4, req, step_idx):
    # Log-signed compression of gradients (exact L2O trick from Andrychowicz et al.)
    gcm_f = gcm.reshape(5, 45)
    gcm_log = jnp.sign(gcm_f) * jnp.log1p(jnp.abs(gcm_f) * 10.0) * 0.2
    gcm_u = gcm_f / (jnp.linalg.norm(gcm_f, axis=-1, keepdims=True) + 1e-6)
    gci_log = (jnp.sign(gci) * jnp.log1p(jnp.abs(gci) * 10.0) * 0.2)[:, None]
    step_oh = jnp.asarray(np.eye(8, dtype=np.float32)[step_idx])[None, :].repeat(5, axis=0)
    v4_b = jnp.broadcast_to(jnp.clip(v4, -1.0, 3.0), (5, 4))
    req_b = jnp.broadcast_to(req, (5, 4))
    x_in = jnp.concatenate([cm5.reshape(5, 45), gcm_log, gcm_u, ci5[:, None], gci_log, v4_b, req_b, step_oh], axis=-1)
    h = jax.nn.silu(x_in @ sp["in_proj"]["w"] + sp["in_proj"]["b"])
    q = h @ sp["attn_q"]["w"] + sp["attn_q"]["b"]
    k = h @ sp["attn_k"]["w"] + sp["attn_k"]["b"]
    v = h @ sp["attn_v"]["w"] + sp["attn_v"]["b"]
    att = jax.nn.softmax((q @ k.T) / np.sqrt(h.shape[-1]), axis=-1) @ v
    h = h + att
    h = h + jax.nn.silu(h @ sp["ff1"]["w"] + sp["ff1"]["b"]) @ sp["ff2"]["w"] + sp["ff2"]["b"]
    out = h @ sp["out"]["w"] + sp["out"]["b"]
    dcm = jnp.tanh(out[:, :45]).reshape(5, 3, 15)
    dci = jnp.tanh(out[:, 45])
    alpha = jax.nn.sigmoid(out[:, 46]) * 0.04
    return cm5 - alpha[:, None, None] * dcm, ci5 - alpha * dci

def main():
    t0 = time.time()
    d = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_shape_train.npz")
    dt = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_lm_teacher_mt.npz")
    tr = ~d["is_holdout"]
    n_t = len(dt["reqs"]); n_val_t = 512
    brc = np.concatenate([d["boundary_r_cos"][tr], dt["boundary_r_cos"][:n_t-n_val_t]], axis=0)
    bzs = np.concatenate([d["boundary_z_sin"][tr], dt["boundary_z_sin"][:n_t-n_val_t]], axis=0)
    req = np.concatenate([d["reqs"][tr], dt["reqs"][:n_t-n_val_t]], axis=0)
    n_orig = int(tr.sum()); n_mt = n_t - n_val_t

    va_brc = jnp.asarray(dt["boundary_r_cos"][n_t-n_val_t:])
    va_bzs = jnp.asarray(dt["boundary_z_sin"][n_t-n_val_t:])
    va_req = jnp.asarray(dt["reqs"][n_t-n_val_t:])

    v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
    sp = init_step_net(jax.random.PRNGKey(42), hid=192)
    steps = 15000
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(2e-4, steps, alpha=0.02), weight_decay=1e-4))
    opt_state = opt.init(sp)
    mask5 = jnp.arange(N_MAX) < 5

    def rollout_one(sp_in, r, z, q):
        cx, cy, cz, cur = forward_v9(v20_p, r, z, q)
        _, _, _, R0, mr_u, _ = make_var_tokens(r, z, q, jnp.int32(3), jnp.int32(5))
        rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
        cm = jnp.stack([cx, cy, cz], axis=1) / R0
        ci = cur / (1e5 * R0)
        tot_l = jnp.float32(0.0)
        for k in range(6):
            gcm, gci, v4 = jax.lax.stop_gradient(phys_grad_and_viol(cm, ci, rc_n, zs_n, q, mr_u)); gcm = jnp.nan_to_num(gcm, 0.0); gci = jnp.nan_to_num(gci, 0.0); v4 = jnp.nan_to_num(v4, 1.0)
            cm, ci = step_net_fwd(sp_in, cm, ci, gcm, gci, v4, q, k)
            cx8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cm[:, 0, :] * R0)
            cy8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cm[:, 1, :] * R0)
            cz8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cm[:, 2, :] * R0)
            cu8 = jnp.zeros((N_MAX,), jnp.float32).at[:5].set(ci * 1e5 * R0)
            pl, ok, fe = var_loss_v6(cx8, cy8, cz8, cu8, r, z, q, jnp.int32(3), jnp.int32(5), mask5, mr_u, R0)
            tot_l = tot_l + (0.5 if k < 5 else 2.0) * pl
        return tot_l / 4.5, ok, fe

    @jax.jit
    def step_fn(sp_in, st, br, bz, bq):
        def bl(s_):
            ls, oks, fes = jax.vmap(lambda r, z, q: rollout_one(s_, r, z, q))(br, bz, bq)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))
        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(sp_in)
        ups, st = opt.update(grads, st, sp_in)
        return optax.apply_updates(sp_in, ups), st, l, aux

    @jax.jit
    def val_fn(sp_in):
        ls, oks, fes = jax.vmap(lambda r, z, q: rollout_one(sp_in, r, z, q))(va_brc, va_bzs, va_req)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(7)
    best_ok = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/l2o_fixed_best.pkl"
    for s in range(1, steps + 1):
        i1 = rng.integers(0, n_orig, size=24)
        i2 = n_orig + rng.integers(0, n_mt, size=40)
        idx = np.concatenate([i1, i2])
        sp, opt_state, l, (ok, fe) = step_fn(sp, opt_state, jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]))
        if s == 1 or s % 1000 == 0 or s == steps:
            vl, vok, vfe = val_fn(sp)
            if float(vok) > best_ok:
                best_ok = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, sp), "step": s, "val_strict": best_ok}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(ok):.3f} | mt_val_l={float(vl):.4f} mt_strict={float(vok):.3f} (best={best_ok:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
