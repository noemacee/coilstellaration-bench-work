import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
import train_direct_v5 as dv5
dv5.MODE = "warm"
from train_flow_seed import make_cond
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

# Fast 16x16 physics gradient oracle (S=256, P=24, Pcc=64, Pcv=96)
n_th, n_ze, P, Pcc, Pcv = 16, 16, 24, 64, 96
cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(0.6 / (1.0 + 0.15 * ks**2), (5, 3, 15)).reshape(225))
spec_scale = jnp.concatenate([spec_scale_cm, jnp.full((5,), 1.0, jnp.float32)])

def get_indices_16(xv, sx, sy, sz):
    cm = xv[:225].reshape(5, 3, 15)
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
    acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
    acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
    idx_cc = jnp.argmin((ccx.T - acx)**2 + (ccy.T - acy)**2 + (ccz.T - acz)**2 + mask_flat, axis=-1)
    idx_cp = jnp.argmin((sx - acx)**2 + (sy - acy)**2 + (sz - acz)**2, axis=-1)
    return idx_cc, idx_cp

def fe_loss_16(xv, sx, sy, sz, nx, ny, nz, req_fe):
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    wI = all_I * (jax.lax.rsqrt(d2) / d2)
    Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*wI, axis=1), jnp.sum((dlz*dx - dlx*dz)*wI, axis=1), jnp.sum((dlx*dy - dly*dx)*wI, axis=1)
    fe = jnp.abs(Bx * nx[:, 0] + By * ny[:, 0] + Bz * nz[:, 0]) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8)
    v_fe = jax.nn.relu((fe - req_fe * 0.80) / req_fe)
    return jnp.mean(v_fe + v_fe**2)

def geom_loss_16(xv, sx, sy, sz, mr_unit, reqs, idx_cc, idx_cp):
    req_cc, req_cp, req_cv = jnp.maximum(reqs[0], 1e-3) * mr_unit, jnp.maximum(reqs[1], 1e-3) * mr_unit, jnp.maximum(reqs[2], 1e-3) / mr_unit
    cm = xv[:225].reshape(5, 3, 15)
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
    acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
    acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
    acx, acy, acz = acx30.reshape(1, 30 * Pcc), acy30.reshape(1, 30 * Pcc), acz30.reshape(1, 30 * Pcc)
    cj, nq = idx_cc // Pcc, idx_cc % Pcc
    nq1 = (nq + 1) % Pcc
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jax.lax.stop_gradient(jnp.clip(((ccx[0] - ax) * abx + (ccy[0] - ay) * aby + (ccz[0] - az) * abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0))
    d_cc = jnp.sqrt((ccx[0] - (ax + t_seg * abx))**2 + (ccy[0] - (ay + t_seg * aby))**2 + (ccz[0] - (az + t_seg * abz))**2 + 1e-10)
    d_cp = jnp.sqrt((sx[:,0] - acx[0, idx_cp])**2 + (sy[:,0] - acy[0, idx_cp])**2 + (sz[:,0] - acz[0, idx_cp])**2 + 1e-8)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)
    v_cc = jax.nn.relu((req_cc * 1.05 - d_cc) / req_cc)
    v_cp = jax.nn.relu((req_cp * 1.04 - d_cp) / req_cp)
    v_cv = jax.nn.relu((curv - req_cv * 0.95) / req_cv)
    return jnp.mean(v_cc + v_cc**2) + jnp.mean(v_cp + v_cp**2) + jnp.mean(v_cv + v_cv**2)

def init_nedo(key, in_dim=793, h=384, n_layers=3):
    keys = jax.random.split(key, n_layers * 2 + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = [{"l1": lin(keys[2*i+1], h, h), "l2": lin(keys[2*i+2], h, h, 0.2), "g": jnp.ones(h, jnp.float32), "beta": jnp.zeros(h, jnp.float32)} for i in range(n_layers)]
    return {"in": lin(keys[0], in_dim, h), "blocks": blocks, "out": lin(keys[-1], h, 230, 0.02)}

def nedo_step_net(n_params, x_in):
    h = jax.nn.silu(base.lin(n_params["in"], x_in))
    for blk in n_params["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    return 0.25 * jnp.tanh(base.lin(n_params["out"], h)) * spec_scale

def forward_nedo(dv6_p, n_params, b_rcos, b_zsin, reqs, n_steps=4):
    cond, R0 = make_cond(b_rcos, b_zsin, reqs)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx = ethy * ezez - ethz * ezey
    nvy = ethz * ezex - ethx * ezez
    nvz = ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    req_fe = jnp.maximum(reqs[3], 1e-3)

    cx0, cy0, cz0, cur0 = dv5.forward_v5(dv6_p, b_rcos, b_zsin, reqs)
    x = jnp.concatenate([(jnp.stack([cx0, cy0, cz0], axis=1) / R0).reshape(225), cur0 / (1e5 * R0)])

    xs_mid = None
    for k in range(n_steps):
        icc, icp = get_indices_16(x, sx, sy, sz)
        v_fe, g_fe = jax.value_and_grad(fe_loss_16)(x, sx, sy, sz, nx, ny, nz, req_fe)
        v_gm, g_gm = jax.value_and_grad(geom_loss_16)(x, sx, sy, sz, mr_unit, reqs, icc, icp)
        g_fe_n = g_fe * jax.lax.rsqrt(jnp.sum(g_fe * g_fe) + 1e-6)
        g_gm_n = g_gm * jax.lax.rsqrt(jnp.sum(g_gm * g_gm) + 1e-6)
        sc = jnp.array([jnp.log(v_fe + 1e-4), jnp.log(v_gm + 1e-4), jnp.float32(k / n_steps), jnp.float32(1.0)], jnp.float32)
        x_in = jnp.concatenate([x, g_fe_n, g_gm_n, cond, sc])
        x = x + nedo_step_net(n_params, x_in)
        if k == 1:
            xs_mid = x

    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    cm_m = xs_mid[:225].reshape(5, 3, 15) * R0
    cur_m = xs_mid[225:] * 1e5 * R0
    return (cm_f[:,0,:], cm_f[:,1,:], cm_f[:,2,:], cur_f), (cm_m[:,0,:], cm_m[:,1,:], cm_m[:,2,:], cur_m)

def main():
    t0 = time.time()
    dv6_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
    dv6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dv6_ckpt["params"])
    n_params = init_nedo(jax.random.PRNGKey(2028), in_dim=793, h=384, n_layers=3)

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N_b = tr_brc.shape[0]
    rng = np.random.default_rng(9090)
    B = 32

    def sample_batch():
        i1 = rng.integers(0, N_b, size=B)
        i2 = rng.integers(0, N_b, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B) < 0.45, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr *= fat
        return {"brc": jnp.asarray(brc), "bzs": jnp.asarray(bzs), "mr": jnp.asarray(mr), "reqs": jnp.asarray(sample_wide_reqs(rng, B))}

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val["boundary_r_cos"][:256])
    val_bzs = jnp.asarray(val["boundary_z_sin"][:256])
    val_mr = jnp.asarray(val["minor_radius"][:256])
    val_reqs = jnp.asarray(sample_wide_reqs(val_rng, 256))

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 3e-4, 300, 10000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(n_params)

    def loss_fn(np_pr, b):
        (fx, fy, fz, fc), (mx, my, mz, mc) = jax.vmap(lambda rc, zs, q: forward_nedo(dv6_p, np_pr, rc, zs, q, 4))(b["brc"], b["bzs"], b["reqs"])
        lf, auxf = physics_loss_v4(b["brc"], b["bzs"], b["mr"], fx, fy, fz, fc, b["reqs"], n_coil_pts=96, n_th=30, n_ze=30)
        lm, _ = physics_loss_v4(b["brc"], b["bzs"], b["mr"], mx, my, mz, mc, b["reqs"], n_coil_pts=96, n_th=24, n_ze=24)
        return lf + 6.0 * auxf[1] + 0.25 * lm, auxf

    @jax.jit
    def step(np_pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(np_pr, b)
        u, o = opt.update(g, o, np_pr)
        return optax.apply_updates(np_pr, u), o, l, aux

    @jax.jit
    def eval_val(np_pr):
        (fx, fy, fz, fc), _ = jax.vmap(lambda rc, zs, q: forward_nedo(dv6_p, np_pr, rc, zs, q, 4))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, fx, fy, fz, fc, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = -1.0
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "nedo16_best.pkl"
    print("Training NeDO-16 (dv6 + 4x Biot-Savart grad-16 + 384x3 MLP, 10k steps)...", flush=True)
    for s in range(1, 10001):
        n_params, opt_s, l, _ = step(n_params, opt_s, sample_batch())
        if s == 1 or s % 500 == 0:
            vl, vaux = eval_val(n_params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"n_params": jax.device_get(n_params), "step": s, "strict": sp, "val": float(vl)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
