import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from train_coil_equiv_var import N_MAX, S_MAX, forward_var
from train_coil_equiv_var_v2 import smooth_hinge
from train_coil_equiv_var_v4 import dB_cv, d2B_cv, B_cc

# High-res 24x24 surface + P_BS=32 Biot-Savart so zero aliasing gap vs eval_local!
N_TH_S, N_ZE_S = 24, 24
u_s = np.linspace(0, 2 * np.pi, N_TH_S, endpoint=False, dtype=np.float32)
v_s = np.linspace(0, 2 * np.pi, N_ZE_S, endpoint=False, dtype=np.float32)
US, VS = np.meshgrid(u_s, v_s, indexing="ij")
ms_s = np.arange(5, dtype=np.float32)[:, None]
ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
ang_s = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
cos_s24 = jnp.asarray(np.cos(ang_s).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
sin_s24 = jnp.asarray(np.sin(ang_s).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dcos_dth24 = jnp.asarray((-ms_s[None, None, :, :] * np.sin(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dcos_dnze24 = jnp.asarray((ns_s[None, None, :, :] * np.sin(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dsin_dth24 = jnp.asarray((ms_s[None, None, :, :] * np.cos(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dsin_dnze24 = jnp.asarray((-ns_s[None, None, :, :] * np.cos(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
vs_flat24 = jnp.asarray(VS.reshape(N_TH_S * N_ZE_S), jnp.float32)

P_BS = 32
M_c = 7
ks = np.arange(-M_c, M_c + 1, dtype=np.float32)
t_bs = np.linspace(0.0, 2.0 * np.pi, P_BS, endpoint=False, dtype=np.float32)
B_bs32 = jnp.asarray(np.where(ks[:, None] < 0, np.sin((-ks[:, None]) * t_bs[None, :]), np.cos(ks[:, None] * t_bs[None, :])), jnp.float32)
dB_bs32 = jnp.asarray(np.where(ks[:, None] < 0, (-ks[:, None]) * np.cos((-ks[:, None]) * t_bs[None, :]), -ks[:, None] * np.sin(ks[:, None] * t_bs[None, :])), jnp.float32)
dt_bs32 = jnp.float32(2.0 * np.pi / P_BS)

P_CC = 64
P_CV = 96

def var_loss_v5(cx, cy, cz, cur, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0):
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    ci = cur / R0
    nfp_f = jnp.asarray(nfp, jnp.float32)

    s_idx = jnp.arange(S_MAX, dtype=jnp.int32)
    mask_s = s_idx < (2 * nfp)
    ang_rot = (jnp.where(s_idx % 2 == 0, s_idx // 2, (s_idx + 1) // 2) * (2.0 * jnp.pi / nfp_f))
    ca, sa = jnp.cos(ang_rot), jnp.sin(ang_rot)
    is_refl = (s_idx % 2 == 1)
    R_sym = jnp.zeros((S_MAX, 3, 3), jnp.float32)
    R_sym = R_sym.at[:, 0, 0].set(ca)
    R_sym = R_sym.at[:, 0, 1].set(jnp.where(is_refl, sa, -sa))
    R_sym = R_sym.at[:, 1, 0].set(sa)
    R_sym = R_sym.at[:, 1, 1].set(jnp.where(is_refl, -ca, ca))
    R_sym = R_sym.at[:, 2, 2].set(jnp.where(is_refl, -1.0, 1.0))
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
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

    # Biot-Savart (24x24 surface, P_BS=32)
    c0x, c0y, c0z = cm[:, 0, :] @ B_bs32, cm[:, 1, :] @ B_bs32, cm[:, 2, :] @ B_bs32
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs32) * dt_bs32, (cm[:, 1, :] @ dB_bs32) * dt_bs32, (cm[:, 2, :] @ dB_bs32) * dt_bs32
    px = R_sym[:, 0, 0, None, None]*c0x + R_sym[:, 0, 1, None, None]*c0y + R_sym[:, 0, 2, None, None]*c0z
    py = R_sym[:, 1, 0, None, None]*c0x + R_sym[:, 1, 1, None, None]*c0y + R_sym[:, 1, 2, None, None]*c0z
    pz = R_sym[:, 2, 0, None, None]*c0x + R_sym[:, 2, 1, None, None]*c0y + R_sym[:, 2, 2, None, None]*c0z
    dlx = R_sym[:, 0, 0, None, None]*dc0x + R_sym[:, 0, 1, None, None]*dc0y + R_sym[:, 0, 2, None, None]*dc0z
    dly = R_sym[:, 1, 0, None, None]*dc0x + R_sym[:, 1, 1, None, None]*dc0y + R_sym[:, 1, 2, None, None]*dc0z
    dlz = R_sym[:, 2, 0, None, None]*dc0x + R_sym[:, 2, 1, None, None]*dc0y + R_sym[:, 2, 2, None, None]*dc0z
    valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
    I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)
    M_tot = S_MAX * N_MAX * P_BS
    pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
    dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
    If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, P_BS)).reshape(1, M_tot)
    rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
    r2 = rx*rx + ry*ry + rz*rz + 1e-8
    wI = If * (jax.lax.rsqrt(r2) / r2)
    Bx = jnp.sum((dlyf * rz - dlzf * ry) * wI, axis=1, keepdims=True)
    By = jnp.sum((dlzf * rx - dlxf * rz) * wI, axis=1, keepdims=True)
    Bz = jnp.sum((dlxf * ry - dlyf * rx) * wI, axis=1, keepdims=True)
    B_mag = jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
    fe = jnp.abs(Bx * nx + By * ny + Bz * nz) / B_mag
    max_fe = jnp.max(fe)
    loss_fe = jnp.mean(smooth_hinge((fe - reqs[3] * 0.80) / reqs[3], 0.08)) + 2.0 * smooth_hinge((max_fe - reqs[3] * 0.88) / reqs[3], 0.08)

    # High-res distances (P_CC=64)
    cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
    apx = R_sym[:, 0, 0, None, None]*cc0x + R_sym[:, 0, 1, None, None]*cc0y + R_sym[:, 0, 2, None, None]*cc0z
    apy = R_sym[:, 1, 0, None, None]*cc0x + R_sym[:, 1, 1, None, None]*cc0y + R_sym[:, 1, 2, None, None]*cc0z
    apz = R_sym[:, 2, 0, None, None]*cc0x + R_sym[:, 2, 1, None, None]*cc0y + R_sym[:, 2, 2, None, None]*cc0z
    M_cc = S_MAX * N_MAX * P_CC
    apxf, apyf, apzf = apx.reshape(1, M_cc), apy.reshape(1, M_cc), apz.reshape(1, M_cc)
    valid_cc_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_CC)).reshape(1, M_cc)

    d2_cp = jnp.where(valid_cc_flat, (sx - apxf)**2 + (sy - apyf)**2 + (sz - apzf)**2, 1e6)
    min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit
    loss_cp = smooth_hinge((reqs[1] * 1.06 - min_cp) / reqs[1], 0.05)

    c0xf, c0yf, c0zf = cc0x.reshape(N_MAX * P_CC, 1), cc0y.reshape(N_MAX * P_CC, 1), cc0z.reshape(N_MAX * P_CC, 1)
    c_id = jnp.repeat(jnp.arange(N_MAX), P_CC)[:, None]
    sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_CC)[None, :]
    sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_CC), S_MAX)[None, :]
    valid_i = jnp.repeat(mask_c, P_CC)[:, None]
    valid_pair = valid_i & valid_cc_flat & ~((sc_s == 0) & (c_id == sc_c))
    d2_cc = jnp.where(valid_pair, (c0xf - apxf)**2 + (c0yf - apyf)**2 + (c0zf - apzf)**2, 1e6)
    min_cc = jnp.sqrt(jnp.min(d2_cc) + 1e-8) / mr_unit
    loss_cc = smooth_hinge((reqs[0] * 1.06 - min_cc) / reqs[0], 0.05)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    cv = jnp.sqrt(cxx*cxx + cxy*cxy + cxz*cxz + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_unit
    cv = jnp.where(mask_c[:, None], cv, 0.0)
    max_cv = jnp.max(cv)
    loss_cv = smooth_hinge((max_cv - reqs[2] * 0.90) / reqs[2], 0.05)

    strict_ok = (min_cc >= reqs[0]) & (min_cp >= reqs[1]) & (max_cv <= reqs[2]) & (max_fe <= reqs[3])
    return 4.0 * loss_fe + 3.0 * (loss_cc + loss_cp + loss_cv), strict_ok, max_fe

def main():
    t0 = time.time()
    dv = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    df = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_shape_train.npz")
    tr_v, ho_v = ~dv["is_holdout"], dv["is_holdout"]
    tr_f = ~df["is_holdout"]

    brc = np.concatenate([dv["boundary_r_cos"][tr_v], df["boundary_r_cos"][tr_f]], axis=0)
    bzs = np.concatenate([dv["boundary_z_sin"][tr_v], df["boundary_z_sin"][tr_f]], axis=0)
    req = np.concatenate([dv["reqs"][tr_v], df["reqs"][tr_f]], axis=0)
    nfp = np.concatenate([dv["n_field_periods"][tr_v], np.full(int(tr_f.sum()), 3, np.int32)], axis=0)
    nc = np.concatenate([dv["n_coils_per_half_period"][tr_v], np.full(int(tr_f.sum()), 5, np.int32)], axis=0)
    N_tot = len(brc)

    va_brc = jnp.asarray(dv["boundary_r_cos"][ho_v][:512])
    va_bzs = jnp.asarray(dv["boundary_z_sin"][ho_v][:512])
    va_req = jnp.asarray(dv["reqs"][ho_v][:512])
    va_nfp = jnp.asarray(dv["n_field_periods"][ho_v][:512])
    va_nc = jnp.asarray(dv["n_coils_per_half_period"][ho_v][:512])

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v4_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    steps = 50000
    sched = optax.cosine_decay_schedule(2e-4, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def batch_loss(p, b_r, b_z, b_q, b_nf, b_nc):
        def one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            return var_loss_v5(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        ls, oks, fes = jax.vmap(one)(b_r, b_z, b_q, b_nf, b_nc)
        return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))

    @jax.jit
    def step_fn(p, st, b_r, b_z, b_q, b_nf, b_nc):
        (l, aux), grads = jax.value_and_grad(batch_loss, has_aux=True)(p, b_r, b_z, b_q, b_nf, b_nc)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            return var_loss_v5(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        ls, oks, fes = jax.vmap(one)(va_brc, va_bzs, va_req, va_nfp, va_nc)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(5)
    bs = 128
    best_strict = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v5_best.pkl"
    for s in range(1, steps + 1):
        idx = rng.integers(0, N_tot, size=bs)
        q_b = req[idx].copy()
        j_mask = rng.random(bs) < 0.25
        if j_mask.any():
            m = j_mask.sum()
            q_b[j_mask, 0] = rng.uniform(0.3, 1.3, size=m).astype(np.float32)
            q_b[j_mask, 1] = rng.uniform(0.4, 1.2, size=m).astype(np.float32)
            q_b[j_mask, 2] = rng.uniform(1.8, 5.5, size=m).astype(np.float32)
            q_b[j_mask, 3] = np.exp(rng.uniform(np.log(0.012), np.log(0.35), size=m)).astype(np.float32)
        params, opt_state, l, (tr_ok, tr_fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(q_b),
            jnp.asarray(nfp[idx]), jnp.asarray(nc[idx]),
        )
        if s == 1 or s % 1500 == 0:
            vl, vok, vfe = val_fn(params)
            if float(vok) > best_strict:
                best_strict = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": s, "val_strict": best_strict}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(tr_ok):.3f} | val_l={float(vl):.4f} strict={float(vok):.3f} (best={best_strict:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
