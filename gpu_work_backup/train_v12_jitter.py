import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from export_pcg_v2 import R_sym, s_sym
from train_coil_equiv_v9 import forward_v9, sample_lmt_reqs
from train_direct_v4 import physics_loss_v4

# Precompute coil bases for jittered 30x30 surface loss
P_BS = 32
b_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_BS, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(b_bs[0], jnp.float32), jnp.asarray(b_bs[1], jnp.float32)
dt_bs = jnp.float32(2.0 * np.pi / P_BS)

P_CC = 96
b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=P_CC, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(b_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(b_cc[1], jnp.float32), jnp.asarray(b_cc[2], jnp.float32)
mask_cc = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, P_CC, 30, P_CC)).reshape(5 * P_CC, 30 * P_CC)

ms_b = jnp.arange(5, dtype=jnp.float32)[:, None]
ns_b = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
th_base = jnp.linspace(0.0, 2.0 * np.pi, 30, endpoint=False, dtype=jnp.float32)
ze_base = jnp.linspace(0.0, np.pi / 3.0, 30, endpoint=False, dtype=jnp.float32)
dth_step = jnp.float32(2.0 * np.pi / 30.0)
dze_step = jnp.float32(np.pi / 3.0 / 30.0)

def jittered_surf(du, dv):
    th = th_base + du * dth_step
    ze = ze_base + dv * dze_step
    TH, ZE = jnp.meshgrid(th, ze, indexing='ij')
    th_f, ze_f = TH.reshape(-1), ZE.reshape(-1)
    ang = ms_b[None, :, :] * th_f[:, None, None] - ns_b[None, :, :] * (3.0 * ze_f[:, None, None])
    c, s = jnp.cos(ang).reshape(900, 45), jnp.sin(ang).reshape(900, 45)
    dc_th = (-ms_b[None, :, :] * jnp.sin(ang)).reshape(900, 45)
    dc_ze = (3.0 * ns_b[None, :, :] * jnp.sin(ang)).reshape(900, 45)
    ds_th = (ms_b[None, :, :] * jnp.cos(ang)).reshape(900, 45)
    ds_ze = (-3.0 * ns_b[None, :, :] * jnp.cos(ang)).reshape(900, 45)
    return c, s, dc_th, dc_ze, ds_th, ds_ze, jnp.cos(ze_f), jnp.sin(ze_f)

def jittered_loss_one(brc, bzs, cx, cy, cz, ci, reqs, du, dv):
    cos_a, sin_a, dcos_th, dcos_ze, dsin_th, dsin_ze, cos_ze, sin_ze = jittered_surf(du, dv)
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_th @ rc_n, dcos_ze @ rc_n
    dZ_th, dZ_ze = dsin_th @ zs_n, dsin_ze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)

    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    cur = ci / R0
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * P_BS), (cm[:, 1, :] @ B_bs).reshape(1, 5 * P_BS), (cm[:, 2, :] @ B_bs).reshape(1, 5 * P_BS)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * P_BS) * dt_bs, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * P_BS) * dt_bs, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * P_BS) * dt_bs
    px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * P_BS)
    py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * P_BS)
    pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * P_BS)
    dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * P_BS)
    dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * P_BS)
    dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * P_BS)
    all_I = jnp.repeat((s_sym[:, None] * cur[None, :]).reshape(-1), P_BS)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    ww = all_I * (jax.lax.rsqrt(d2) / d2)
    Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*ww, 1, keepdims=True), jnp.sum((dlz*dx - dlx*dz)*ww, 1, keepdims=True), jnp.sum((dlx*dy - dly*dx)*ww, 1, keepdims=True)
    fe = jnp.abs((Bx*nx + By*ny + Bz*nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 1, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 2, :] @ B_cc).reshape(1, 5 * P_CC)
    acxf = (R_sym[:, 0:1, 0]*ccx + R_sym[:, 0:1, 1]*ccy + R_sym[:, 0:1, 2]*ccz).reshape(1, 30 * P_CC)
    acyf = (R_sym[:, 1:2, 0]*ccx + R_sym[:, 1:2, 1]*ccy + R_sym[:, 1:2, 2]*ccz).reshape(1, 30 * P_CC)
    aczf = (R_sym[:, 2:3, 0]*ccx + R_sym[:, 2:3, 1]*ccy + R_sym[:, 2:3, 2]*ccz).reshape(1, 30 * P_CC)
    c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
    a_sq = acxf*acxf + acyf*acyf + aczf*aczf
    s_sq = sx*sx + sy*sy + sz*sz
    d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc).reshape(5*P_CC, 30*P_CC), axis=-1) + 1e-8)
    d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0), axis=-1) + 1e-8)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)

    # phanerozoic-style theta=0.85, margins=(1.04, 1.03, 0.985), log1p(l_fe + 300*l_g)
    l_fe = jnp.mean(jax.nn.relu(fe / req_fe - 0.85)**2) + 0.02 * jnp.mean((fe / req_fe)**2)
    l_cc = jnp.mean(jax.nn.relu(1.04 - d_cc / req_cc)**2)
    l_cp = jnp.mean(jax.nn.relu(1.03 - d_cp / req_cp)**2)
    l_cv = jnp.mean(jax.nn.relu(curv / req_cv - 0.985)**2)
    mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
    l_arc = 0.05 * jnp.mean(((spd - mean_spd) / mean_spd)**2)
    return jnp.log1p(l_fe + 300.0 * (l_cc + l_cp + l_cv) + l_arc)

def main():
    t0 = time.time()
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))['params'])
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    rng = np.random.default_rng(8484)
    B = 96
    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    def sample_batch():
        i1 = rng.integers(0, N_b, size=B)
        i2 = rng.integers(0, N_b, size=B)
        w = (rng.uniform(0.0, 0.6, size=(B, 1, 1)) * (rng.random((B, 1, 1)) < 0.75)).astype(np.float32)
        s1 = np.sqrt(1.0 - w * w)
        brc = (brc_mean + s1 * (tr_brc[i1] - brc_mean) + w * (tr_brc[i2] - brc_mean)).astype(np.float32)
        bzs = (bzs_mean + s1 * (tr_bzs[i1] - bzs_mean) + w * (tr_bzs[i2] - bzs_mean)).astype(np.float32)
        fat = rng.uniform(0.90, 1.25, size=B).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(sample_lmt_reqs(rng, B)), jnp.float32(rng.random()), jnp.float32(rng.random())

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 2e-4, 500, 25000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, brc, bzs, reqs, du, dv):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v9(pr, rc, zs, q))(brc, bzs, reqs)
        ls = jax.vmap(lambda rc, zs, x, y, z, i, q: jittered_loss_one(rc, zs, x, y, z, i, q, du, dv))(brc, bzs, px, py, pz, pi, reqs)
        return jnp.mean(ls)

    @jax.jit
    def step(pr, o, brc, bzs, reqs, du, dv):
        l, g = jax.value_and_grad(loss_fn)(pr, brc, bzs, reqs, du, dv)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l

    @jax.jit
    def eval_val(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v9(pr, rc, zs, q))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(params)
    print(f'  step     0 | val={float(vl0):.3f} | strict={float(vaux0[0]):.3f} fe={float(vaux0[1]):.3f}', flush=True)
    best_st = float(vaux0[0])
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl'

    for s in range(1, 25001):
        params, opt_s, l = step(params, opt_s, *sample_batch())
        if s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st:
                best_st = sp
                with open(out_ckpt, 'wb') as f:
                    pickle.dump({'params': jax.device_get(params), 'step': s, 'strict': sp, 'val': float(vl)}, f)
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
