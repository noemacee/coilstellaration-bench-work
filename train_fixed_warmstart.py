import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

import paths
paths.ensure_lib_on_path()

from train_coil_equiv_v9 import forward_v9
from train_coil_equiv_var import N_MAX, S_MAX, make_var_tokens


def _smooth_hinge(x, scale=0.05):
    pos = jax.nn.softplus(x / scale) * scale
    return jnp.where(pos < 1.0, 0.5 * pos * pos, pos - 0.5)


def _build_var_loss_v6():
    n_th_s, n_ze_s = 24, 24
    u_s = np.linspace(0, 2 * np.pi, n_th_s, endpoint=False, dtype=np.float32)
    v_s = np.linspace(0, 2 * np.pi, n_ze_s, endpoint=False, dtype=np.float32)
    US, VS = np.meshgrid(u_s, v_s, indexing="ij")
    ms_s = np.arange(5, dtype=np.float32)[:, None]
    ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
    ang_s = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
    cos_s24 = jnp.asarray(np.cos(ang_s).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    sin_s24 = jnp.asarray(np.sin(ang_s).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    dcos_dth24 = jnp.asarray((-ms_s[None, None, :, :] * np.sin(ang_s)).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    dcos_dnze24 = jnp.asarray((ns_s[None, None, :, :] * np.sin(ang_s)).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    dsin_dth24 = jnp.asarray((ms_s[None, None, :, :] * np.cos(ang_s)).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    dsin_dnze24 = jnp.asarray((-ns_s[None, None, :, :] * np.cos(ang_s)).reshape(n_th_s * n_ze_s, 45), jnp.float32)
    vs_flat24 = jnp.asarray(VS.reshape(n_th_s * n_ze_s), jnp.float32)

    ks = np.arange(-7, 8, dtype=np.float32)
    t_bs = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False, dtype=np.float32)
    B_bs32 = jnp.asarray(np.where(ks[:, None] < 0, np.sin((-ks[:, None]) * t_bs[None, :]), np.cos(ks[:, None] * t_bs[None, :])), jnp.float32)
    dB_bs32 = jnp.asarray(np.where(ks[:, None] < 0, (-ks[:, None]) * np.cos((-ks[:, None]) * t_bs[None, :]), -ks[:, None] * np.sin(ks[:, None] * t_bs[None, :])), jnp.float32)
    dt_bs32 = jnp.float32(2.0 * np.pi / 32)
    t_cc = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False, dtype=np.float32)
    B_cc = jnp.asarray(np.where(ks[:, None] < 0, np.sin((-ks[:, None]) * t_cc[None, :]), np.cos(ks[:, None] * t_cc[None, :])), jnp.float32)
    t_cv = np.linspace(0.0, 2.0 * np.pi, 96, endpoint=False, dtype=np.float32)
    dB_cv = jnp.asarray(np.where(ks[:, None] < 0, (-ks[:, None]) * np.cos((-ks[:, None]) * t_cv[None, :]), -ks[:, None] * np.sin(ks[:, None] * t_cv[None, :])), jnp.float32)
    d2B_cv = jnp.asarray(np.where(ks[:, None] < 0, -((-ks[:, None]) ** 2) * np.sin((-ks[:, None]) * t_cv[None, :]), -(ks[:, None] ** 2) * np.cos(ks[:, None] * t_cv[None, :])), jnp.float32)

    def var_loss_v6(cx, cy, cz, cur, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0):
        cm = jnp.stack([cx, cy, cz], axis=1) / R0
        ci = cur / R0
        nfp_f = jnp.asarray(nfp, jnp.float32)
        s_idx = jnp.arange(S_MAX, dtype=jnp.int32)
        mask_s = s_idx < (2 * nfp)
        ang_rot = jnp.where(s_idx % 2 == 0, s_idx // 2, (s_idx + 1) // 2) * (2.0 * jnp.pi / nfp_f)
        ca, sa = jnp.cos(ang_rot), jnp.sin(ang_rot)
        is_refl = (s_idx % 2 == 1)
        R_sym = jnp.zeros((S_MAX, 3, 3), jnp.float32)
        R_sym = R_sym.at[:, 0, 0].set(ca).at[:, 0, 1].set(jnp.where(is_refl, sa, -sa))
        R_sym = R_sym.at[:, 1, 0].set(sa).at[:, 1, 1].set(jnp.where(is_refl, -ca, ca)).at[:, 2, 2].set(jnp.where(is_refl, -1.0, 1.0))
        s_sign = jnp.where(is_refl, -1.0, 1.0)

        rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
        ze_s = vs_flat24 / nfp_f
        R_s, Z_s = cos_s24 @ rc_n, sin_s24 @ zs_n
        dR_th, dR_ze = dcos_dth24 @ rc_n, (dcos_dnze24 @ rc_n) * nfp_f
        dZ_th, dZ_ze = dsin_dth24 @ zs_n, (dsin_dnze24 @ zs_n) * nfp_f
        cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
        sx, sy, sz = (R_s * cze)[:, None], (R_s * sze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
        ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
        nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

        c0x, c0y, c0z = cm[:, 0, :] @ B_bs32, cm[:, 1, :] @ B_bs32, cm[:, 2, :] @ B_bs32
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs32) * dt_bs32, (cm[:, 1, :] @ dB_bs32) * dt_bs32, (cm[:, 2, :] @ dB_bs32) * dt_bs32
        px = R_sym[:, 0, 0, None, None] * c0x + R_sym[:, 0, 1, None, None] * c0y + R_sym[:, 0, 2, None, None] * c0z
        py = R_sym[:, 1, 0, None, None] * c0x + R_sym[:, 1, 1, None, None] * c0y + R_sym[:, 1, 2, None, None] * c0z
        pz = R_sym[:, 2, 0, None, None] * c0x + R_sym[:, 2, 1, None, None] * c0y + R_sym[:, 2, 2, None, None] * c0z
        dlx = R_sym[:, 0, 0, None, None] * dc0x + R_sym[:, 0, 1, None, None] * dc0y + R_sym[:, 0, 2, None, None] * dc0z
        dly = R_sym[:, 1, 0, None, None] * dc0x + R_sym[:, 1, 1, None, None] * dc0y + R_sym[:, 1, 2, None, None] * dc0z
        dlz = R_sym[:, 2, 0, None, None] * dc0x + R_sym[:, 2, 1, None, None] * dc0y + R_sym[:, 2, 2, None, None] * dc0z
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)
        M_tot = S_MAX * N_MAX * 32
        pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
        dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
        If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, 32)).reshape(1, M_tot)
        rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
        r2 = rx * rx + ry * ry + rz * rz + 1e-8
        wI = If * (jax.lax.rsqrt(r2) / r2)
        Bx = jnp.sum((dlyf * rz - dlzf * ry) * wI, axis=1, keepdims=True)
        By = jnp.sum((dlzf * rx - dlxf * rz) * wI, axis=1, keepdims=True)
        Bz = jnp.sum((dlxf * ry - dlyf * rx) * wI, axis=1, keepdims=True)
        fe = jnp.abs(Bx * nx + By * ny + Bz * nz) / jnp.sqrt(Bx * Bx + By * By + Bz * Bz + 1e-12)
        max_fe = jnp.max(fe)
        loss_fe = jnp.mean(_smooth_hinge((fe - reqs[3] * 0.85) / reqs[3], 0.08)) + 1.5 * _smooth_hinge((max_fe - reqs[3] * 0.90) / reqs[3], 0.08)

        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y + R_sym[:, 0, 2, None, None] * cc0z
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y + R_sym[:, 1, 2, None, None] * cc0z
        apz = R_sym[:, 2, 0, None, None] * cc0x + R_sym[:, 2, 1, None, None] * cc0y + R_sym[:, 2, 2, None, None] * cc0z
        M_cc = S_MAX * N_MAX * 64
        apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
        valid_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, 64)).reshape(1, M_cc)
        min_cp = jnp.sqrt(jnp.min(jnp.where(valid_cc_flat, (sx - apxf) ** 2 + (sy - apyf) ** 2 + (sz - apzf) ** 2, 1e6)) + 1e-8) / mr_unit
        loss_cp = _smooth_hinge((reqs[1] * 1.07 - min_cp) / reqs[1], 0.05)

        c0xf, c0yf, c0zf = cc0x.reshape(N_MAX * 64, 1), cc0y.reshape(N_MAX * 64, 1), cc0z.reshape(N_MAX * 64, 1)
        c_id = jnp.repeat(jnp.arange(N_MAX), 64)[:, None]
        sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * 64)[None, :]
        sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), 64), S_MAX)[None, :]
        valid_pair = jnp.repeat(mask_c, 64)[:, None] & valid_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
        min_cc = jnp.sqrt(jnp.min(jnp.where(valid_pair, (c0xf - apxf) ** 2 + (c0yf - apyf) ** 2 + (c0zf - apzf) ** 2, 1e6)) + 1e-8) / mr_unit
        loss_cc = _smooth_hinge((reqs[0] * 1.08 - min_cc) / reqs[0], 0.05)

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        cv = jnp.where(mask_c[:, None], jnp.sqrt(cxx * cxx + cxy * cxy + cxz * cxz + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_unit, 0.0)
        max_cv = jnp.max(cv)
        loss_cv = _smooth_hinge((max_cv - reqs[2] * 0.90) / reqs[2], 0.05)
        strict_ok = (min_cc >= reqs[0]) & (min_cp >= reqs[1]) & (max_cv <= reqs[2]) & (max_fe <= reqs[3])
        return 3.0 * loss_fe + 6.0 * loss_cc + 4.0 * loss_cp + 4.0 * loss_cv, strict_ok, max_fe

    return var_loss_v6


def main():
    t0 = time.time()
    var_loss_v6 = _build_var_loss_v6()
    d = np.load(paths.data_cache("fixed_shape_train.npz"))
    dt = np.load(paths.data_cache("fixed_lm_teacher_mt.npz"))
    tr, ho = ~d["is_holdout"], d["is_holdout"]

    # Split teacher 90/10 train/val
    n_t = len(dt["reqs"])
    n_val_t = 512
    tr_t = slice(0, n_t - n_val_t)
    va_t = slice(n_t - n_val_t, n_t)

    brc = np.concatenate([d["boundary_r_cos"][tr], dt["boundary_r_cos"][tr_t]], axis=0)
    bzs = np.concatenate([d["boundary_z_sin"][tr], dt["boundary_z_sin"][tr_t]], axis=0)
    req = np.concatenate([d["reqs"][tr], dt["reqs"][tr_t]], axis=0)
    tcx = np.concatenate([d["coil_x_n"][tr], dt["coil_x_n"][tr_t]], axis=0)
    tcy = np.concatenate([d["coil_y_n"][tr], dt["coil_y_n"][tr_t]], axis=0)
    tcz = np.concatenate([d["coil_z_n"][tr], dt["coil_z_n"][tr_t]], axis=0)
    tcu = np.concatenate([d["currents"][tr], dt["currents"][tr_t]], axis=0)
    n_orig = int(tr.sum())
    n_mt = int(n_t - n_val_t)

    va_brc = jnp.asarray(dt["boundary_r_cos"][va_t])
    va_bzs = jnp.asarray(dt["boundary_z_sin"][va_t])
    va_req = jnp.asarray(dt["reqs"][va_t])

    ckpt = pickle.load(open(paths.checkpoint("coil_equiv_v20_best.pkl"), "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    steps = 80000
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-4, steps, alpha=0.02), weight_decay=1e-4))
    opt_state = opt.init(params)
    mask5 = jnp.arange(N_MAX) < 5

    def loss_one(p, r, z, q, yx, yy, yz, yu):
        cx, cy, cz, cur = forward_v9(p, r, z, q)
        _, _, _, R0, mr_unit, _ = make_var_tokens(r, z, q, jnp.int32(3), jnp.int32(5))
        cx8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cx)
        cy8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cy)
        cz8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cz)
        cu8 = jnp.zeros((N_MAX,), jnp.float32).at[:5].set(cur)
        phys_l, ok, fe = var_loss_v6(cx8, cy8, cz8, cu8, r, z, q, jnp.int32(3), jnp.int32(5), mask5, mr_unit, R0)
        mse_c = (jnp.mean((cx - yx)**2) + jnp.mean((cy - yy)**2) + jnp.mean((cz - yz)**2)) / (R0 * R0)
        mse_i = jnp.mean(((cur - yu) / (1e5 * R0))**2)
        return phys_l + 5.0 * mse_c + 1.0 * mse_i, ok, fe

    @jax.jit
    def step_fn(p, st, br, bz, bq, bx, by, bzz, bu):
        def bl(pp):
            ls, oks, fes = jax.vmap(lambda r, z, q, x, y, zz, u: loss_one(pp, r, z, q, x, y, zz, u))(br, bz, bq, bx, by, bzz, bu)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))
        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(p)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def vl_one(r, z, q):
            cx, cy, cz, cur = forward_v9(p, r, z, q)
            _, _, _, R0, mr_unit, _ = make_var_tokens(r, z, q, jnp.int32(3), jnp.int32(5))
            cx8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cx)
            cy8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cy)
            cz8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cz)
            cu8 = jnp.zeros((N_MAX,), jnp.float32).at[:5].set(cur)
            return var_loss_v6(cx8, cy8, cz8, cu8, r, z, q, jnp.int32(3), jnp.int32(5), mask5, mr_unit, R0)
        ls, oks, fes = jax.vmap(vl_one)(va_brc, va_bzs, va_req)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(77)
    best_ok = -1.0
    out_pkl = paths.checkpoint("coil_equiv_v23_distill_best.pkl")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)
    for s in range(1, steps + 1):
        i1 = rng.integers(0, n_orig, size=64)
        i2 = n_orig + rng.integers(0, n_mt, size=64)
        idx = np.concatenate([i1, i2])
        params, opt_state, l, (ok, fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]),
            jnp.asarray(tcx[idx]), jnp.asarray(tcy[idx]), jnp.asarray(tcz[idx]), jnp.asarray(tcu[idx]),
        )
        if s == 1 or s % 1500 == 0 or s == steps:
            vl, vok, vfe = val_fn(params)
            if float(vok) > best_ok:
                best_ok = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": s, "val_strict": best_ok}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(ok):.3f} | mt_val_l={float(vl):.4f} mt_strict={float(vok):.3f} (best={best_ok:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
