import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

with open('/home/noe/coilstellaration-work/train_coil_equiv_v9.py') as f:
    src_v9 = f.read().split('def sample_lmt_reqs')[0]
ns_v9 = {}
exec(src_v9, ns_v9)
forward_v9 = ns_v9['forward_v9']

# Feedback grid: 16x32 = 512 surface points, P=24 coil points, Pcc=64
N_TH_FB, N_ZE_FB = 16, 32
S_FB = N_TH_FB * N_ZE_FB
cos_fb, sin_fb, dcos_th_fb, dcos_ze_fb, dsin_th_fb, dsin_ze_fb, cos_ze_fb, sin_ze_fb = precompute_halfperiod_surf(5, 9, N_TH_FB, N_ZE_FB, 3)

P_FB = 24
bases_bs_fb = base.precompute_bases(5, 9, n_modes=15, n_pts=P_FB, n_th=4, n_ze=4, nfp=3)
B_bs_fb, dB_bs_fb = jnp.asarray(bases_bs_fb[0], jnp.float32), jnp.asarray(bases_bs_fb[1], jnp.float32)
dt_fb = jnp.float32(2.0 * np.pi / P_FB)

P_CC_FB = 64
bases_cc_fb = base.precompute_bases(5, 9, n_modes=15, n_pts=P_CC_FB, n_th=4, n_ze=4, nfp=3)
B_cc_fb = jnp.asarray(bases_cc_fb[0], jnp.float32)
dB_cv_fb, d2B_cv_fb = jnp.asarray(bases_cc_fb[1], jnp.float32), jnp.asarray(bases_cc_fb[2], jnp.float32)
mask_cc_fb = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, P_CC_FB, 30, P_CC_FB)).reshape(5 * P_CC_FB, 30 * P_CC_FB)

def compute_feedback(cm, cur, rc_n, zs_n, reqs):
    # cm: (5, 3, 15) normalized by R0; cur: (5,) normalized by (1e5 * R0)
    R_s, Z_s = cos_fb @ rc_n, sin_fb @ zs_n
    dR_th, dR_ze = dcos_th_fb @ rc_n, dcos_ze_fb @ rc_n
    dZ_th, dZ_ze = dsin_th_fb @ zs_n, dsin_ze_fb @ zs_n
    sx, sy, sz = (R_s * cos_ze_fb)[:, None], (R_s * sin_ze_fb)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze_fb, dR_th * sin_ze_fb, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze_fb - R_s * sin_ze_fb, dR_ze * sin_ze_fb + R_s * cos_ze_fb, dZ_ze
    nvx = ethy * ezez - ethz * ezey
    nvy = ethz * ezex - ethx * ezez
    nvz = ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)

    ci = cur * 1e5
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs_fb).reshape(1, 5 * P_FB), (cm[:, 1, :] @ B_bs_fb).reshape(1, 5 * P_FB), (cm[:, 2, :] @ B_bs_fb).reshape(1, 5 * P_FB)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs_fb).reshape(1, 5 * P_FB) * dt_fb, (cm[:, 1, :] @ dB_bs_fb).reshape(1, 5 * P_FB) * dt_fb, (cm[:, 2, :] @ dB_bs_fb).reshape(1, 5 * P_FB) * dt_fb
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P_FB)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P_FB)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P_FB)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P_FB)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P_FB)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P_FB)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P_FB)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    ww = all_I * (jax.lax.rsqrt(d2) / d2)
    Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*ww, 1, keepdims=True), jnp.sum((dlz*dx - dlx*dz)*ww, 1, keepdims=True), jnp.sum((dlx*dy - dly*dx)*ww, 1, keepdims=True)
    fe_signed = ((Bx*nx + By*ny + Bz*nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]
    field = jnp.clip(fe_signed / req_fe, -8.0, 8.0)

    # Per-coil min cc, min cp, max curv slack
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc_fb).reshape(1, 5 * P_CC_FB), (cm[:, 1, :] @ B_cc_fb).reshape(1, 5 * P_CC_FB), (cm[:, 2, :] @ B_cc_fb).reshape(1, 5 * P_CC_FB)
    acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * P_CC_FB)
    acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * P_CC_FB)
    aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * P_CC_FB)
    c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
    a_sq = acxf*acxf + acyf*acyf + aczf*aczf
    s_sq = sx*sx + sy*sy + sz*sz
    d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc_fb).reshape(5, P_CC_FB, 30*P_CC_FB), axis=-1) + 1e-8)
    min_cc_k = jnp.min(d_cc, axis=1) / req_cc - 1.0  # (5,)

    d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0), axis=0).reshape(30, P_CC_FB)[:5] + 1e-8)
    min_cp_k = jnp.min(d_cp, axis=1) / req_cp - 1.0  # (5,)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv_fb, cm[:, 1, :] @ dB_cv_fb, cm[:, 2, :] @ dB_cv_fb
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv_fb, cm[:, 1, :] @ d2B_cv_fb, cm[:, 2, :] @ d2B_cv_fb
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)
    max_cv_k = 1.0 - jnp.max(curv, axis=1) / req_cv  # (5,)

    slack = jnp.clip(jnp.concatenate([min_cc_k, min_cp_k, max_cv_k]), -1.0, 3.0)
    return field, slack

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale = jnp.concatenate([jnp.broadcast_to(jnp.asarray(0.1 / (1.0 + 0.15 * ks**2)), (5, 3, 15)).reshape(225), jnp.full((5,), 0.2, jnp.float32)])

IN_DIM = 45 + 45 + 4 + 4 + 230 + S_FB + 15  # 855

def init_corrector(key, in_dim=IN_DIM, h=640, n_blocks=5):
    keys = jax.random.split(key, 1 + 2 * n_blocks + 1)
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    blocks = []
    for i in range(n_blocks):
        w1 = jax.random.normal(keys[1+2*i], (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(keys[2+2*i], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        blocks.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    # Zero-initialized output head
    return {'in': (w0, jnp.zeros(h, jnp.float32)), 'blocks': blocks, 'out': (jnp.zeros((h, 230), jnp.float32), jnp.zeros(230, jnp.float32))}

def apply_corrector(c_params, y, rc_n, zs_n, reqs, field, slack):
    inp = jnp.concatenate([rc_n, zs_n, reqs, jnp.log(jnp.maximum(reqs, 1e-4)), y, field, slack])
    w0, b0 = c_params['in']
    h = jax.nn.silu(inp @ w0 + b0)
    for w1, b1, w2, b2 in c_params['blocks']:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    h = (h - jnp.mean(h)) * jax.lax.rsqrt(jnp.var(h) + 1e-5)
    wo, bo = c_params['out']
    dy = (h @ wo + bo) * spec_scale
    return y + dy

def sample_lmt_reqs(rng, B):
    r_cc = rng.uniform(0.35, 1.15, size=(B, 1)).astype(np.float32)
    r_cp = rng.uniform(0.45, 1.25, size=(B, 1)).astype(np.float32)
    r_cv = rng.uniform(1.6, 5.0, size=(B, 1)).astype(np.float32)
    r_fe = np.exp(rng.uniform(np.log(0.015), np.log(0.35), size=(B, 1))).astype(np.float32)
    return np.concatenate([r_cc, r_cp, r_cv, r_fe], axis=1)

def main():
    t0 = time.time()
    v9_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))
    v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v9_ckpt['params'])

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    c_params = init_corrector(jax.random.PRNGKey(2030), IN_DIM, h=640, n_blocks=5)
    n_p = sum(x.size for x in jax.tree_util.tree_leaves(c_params))
    print(f'corrector_v10 params: {n_p:,}', flush=True)

    rng = np.random.default_rng(6262)
    B = 64

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    def sample_batch():
        i1 = rng.integers(0, N_b, size=B)
        i2 = rng.integers(0, N_b, size=B)
        brc1, bzs1 = tr_brc[i1], tr_bzs[i1]
        brc2, bzs2 = tr_brc[i2], tr_bzs[i2]
        # Spherical boundary blending on 75% of batch (phanerozoic style)
        w = (rng.uniform(0.0, 0.6, size=(B, 1, 1)) * (rng.random((B, 1, 1)) < 0.75)).astype(np.float32)
        s1 = np.sqrt(1.0 - w * w)
        brc = (brc_mean + s1 * (brc1 - brc_mean) + w * (brc2 - brc_mean)).astype(np.float32)
        bzs = (bzs_mean + s1 * (bzs1 - bzs_mean) + w * (bzs2 - bzs_mean)).astype(np.float32)
        fat = rng.uniform(0.90, 1.25, size=B).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr = (tr_mr[i1] * fat).astype(np.float32)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(mr), jnp.asarray(sample_lmt_reqs(rng, B))

    def forward_rounds(cp, brc, bzs, req, n_rounds):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n = (brc / R0).reshape(45)
        zs_n = (bzs / R0).reshape(45)
        cx, cy, cz, ci = jax.lax.stop_gradient(forward_v9(v9_p, brc, bzs, req))
        y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        for _ in range(n_rounds):
            y_det = jax.lax.stop_gradient(y)
            field, slack = jax.lax.stop_gradient(compute_feedback(y_det[:225].reshape(5, 3, 15), y_det[225:], rc_n, zs_n, req))
            y = apply_corrector(cp, y_det, rc_n, zs_n, req, field, slack)
        cm = y[:225].reshape(5, 3, 15) * R0
        cur = y[225:] * 1e5 * R0
        return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

    def make_step(n_r):
        def loss_fn(cp, brc, bzs, mr, reqs):
            px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_rounds(cp, rc, zs, q, n_r))(brc, bzs, reqs)
            phys_l, aux = physics_loss_v4(brc, bzs, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=30, n_ze=30)
            return jnp.log1p(phys_l + 6.0 * aux[1]), aux

        @jax.jit
        def step(cp, o, brc, bzs, mr, reqs):
            (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(cp, brc, bzs, mr, reqs)
            u, o = opt.update(g, o, cp)
            return optax.apply_updates(cp, u), o, l, aux
        return step

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-4, 500, 20000, 1e-5), weight_decay=0.0),
    )
    opt_s = opt.init(c_params)
    step_fns = [make_step(r) for r in (1, 2)]

    @jax.jit
    def eval_val(cp):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_rounds(cp, rc, zs, q, 2))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(c_params)
    print(f'  step     0 | val={float(vl0):.3f} | strict={float(vaux0[0]):.3f} fe={float(vaux0[1]):.3f} cc={float(vaux0[2]):.3f} cp={float(vaux0[3]):.3f} cv={float(vaux0[4]):.3f}', flush=True)
    best_st = float(vaux0[0])
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/corrector_v10_best.pkl'

    for s in range(1, 20001):
        r_idx = int(rng.integers(0, 2))
        c_params, opt_s, l, _ = step_fns[r_idx](c_params, opt_s, *sample_batch())
        if s % 1000 == 0:
            vl, vaux = eval_val(c_params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st:
                best_st = sp
                with open(out_ckpt, 'wb') as f:
                    pickle.dump({'params': jax.device_get(c_params), 'step': s, 'strict': sp, 'val': float(vl)}, f)
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
