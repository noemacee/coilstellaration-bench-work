import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
from train_coil_equiv_v9 import forward_v9, make_coil_tokens, TOK_DIM

# 24x24, P=32, Pcc=80, Pcv=120 diagnostic gradient + 16x16 field
cos_24, sin_24, dcos_th24, dcos_ze24, dsin_th24, dsin_ze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)
P_24 = 32
b_bs24 = base.precompute_bases(5, 9, n_modes=15, n_pts=P_24, n_th=4, n_ze=4, nfp=3)
B_bs24, dB_bs24 = jnp.asarray(b_bs24[0], jnp.float32), jnp.asarray(b_bs24[1], jnp.float32)
dt_24 = jnp.float32(2.0 * np.pi / P_24)

P_CC = 80
b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=P_CC, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(b_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(b_cc[1], jnp.float32), jnp.asarray(b_cc[2], jnp.float32)
mask_cc = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, P_CC, 30, P_CC)).reshape(5 * P_CC, 30 * P_CC)

# Downsample 24x24 (576) -> 16x16 (256) indices for field token
idx_256 = jnp.asarray(np.linspace(0, 575, 256, dtype=np.int32))

def diag_loss_and_fb(y, rc_n, zs_n, reqs):
    R_s, Z_s = cos_24 @ rc_n, sin_24 @ zs_n
    dR_th, dR_ze = dcos_th24 @ rc_n, dcos_ze24 @ rc_n
    dZ_th, dZ_ze = dsin_th24 @ zs_n, dsin_ze24 @ zs_n
    sx, sy, sz = (R_s * cos_ze24)[:, None], (R_s * sin_ze24)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze24, dR_th * sin_ze24, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze24 - R_s * sin_ze24, dR_ze * sin_ze24 + R_s * cos_ze24, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)
    s_sq = sx*sx + sy*sy + sz*sz

    def loss_of_y(yv):
        cm = yv[:225].reshape(5, 3, 15)
        ci = yv[225:] * 1e5
        c0x, c0y, c0z = (cm[:, 0, :] @ B_bs24).reshape(1, 5 * P_24), (cm[:, 1, :] @ B_bs24).reshape(1, 5 * P_24), (cm[:, 2, :] @ B_bs24).reshape(1, 5 * P_24)
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24, (cm[:, 1, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24, (cm[:, 2, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24
        px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * P_24)
        py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * P_24)
        pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * P_24)
        dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * P_24)
        dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * P_24)
        dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * P_24)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P_24)[None, :]
        dx, dy, dz = sx - px, sy - py, sz - pz
        d2 = dx*dx + dy*dy + dz*dz + 1e-8
        ww = all_I * (jax.lax.rsqrt(d2) / d2)
        Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*ww, 1, keepdims=True), jnp.sum((dlz*dx - dlx*dz)*ww, 1, keepdims=True), jnp.sum((dlx*dy - dly*dx)*ww, 1, keepdims=True)
        fe_s = ((Bx*nx + By*ny + Bz*nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

        ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 1, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 2, :] @ B_cc).reshape(1, 5 * P_CC)
        acxf = (R_sym[:, 0:1, 0]*ccx + R_sym[:, 0:1, 1]*ccy + R_sym[:, 0:1, 2]*ccz).reshape(1, 30 * P_CC)
        acyf = (R_sym[:, 1:2, 0]*ccx + R_sym[:, 1:2, 1]*ccy + R_sym[:, 1:2, 2]*ccz).reshape(1, 30 * P_CC)
        aczf = (R_sym[:, 2:3, 0]*ccx + R_sym[:, 2:3, 1]*ccy + R_sym[:, 2:3, 2]*ccz).reshape(1, 30 * P_CC)
        c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
        a_sq = acxf*acxf + acyf*acyf + aczf*aczf
        d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc).reshape(5, P_CC, 30*P_CC), axis=-1) + 1e-8)
        d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0), axis=0).reshape(30, P_CC)[:5] + 1e-8)

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
        curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)

        l_fe = jnp.mean(jax.nn.relu(jnp.abs(fe_s) / req_fe - 0.85)**2) + 0.05 * jnp.mean((fe_s / req_fe)**2)
        l_cc = jnp.sum(jax.nn.relu(1.04 - d_cc / req_cc)**2)
        l_cp = jnp.sum(jax.nn.relu(1.03 - d_cp / req_cp)**2)
        l_cv = jnp.sum(jax.nn.relu(curv / req_cv - 0.98)**2)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        l_arc = 0.05 * jnp.mean(((spd - mean_spd) / mean_spd)**2)
        tot = l_fe + 10.0 * (l_cc + l_cp + l_cv) + l_arc

        field = jnp.clip((fe_s / req_fe)[idx_256], -8.0, 8.0)
        slack_k = jnp.clip(jnp.stack([
            jnp.min(d_cc, axis=1) / req_cc - 1.0,
            jnp.min(d_cp, axis=1) / req_cp - 1.0,
            1.0 - jnp.max(curv, axis=1) / req_cv,
        ], axis=1), -1.0, 3.0)  # (5, 3)
        return tot, (field, slack_k)

    (_, (field, slack_k)), g = jax.value_and_grad(loss_of_y, has_aux=True)(y)
    g_cm = g[:225].reshape(5, 45)
    g_ci = g[225:][:, None]
    g_coil = jnp.asinh(jnp.concatenate([g_cm, g_ci], axis=1))  # (5, 46)
    return g_coil, field, slack_k

ks = np.arange(-7, 8, dtype=np.float32)
spec_cm1 = jnp.asarray(0.15 / (1.0 + 0.15 * ks**2))
spec_scale = jnp.concatenate([jnp.broadcast_to(spec_cm1, (3, 15)).reshape(45), jnp.array([0.2], jnp.float32)])

C_IN_DIM = TOK_DIM + 46 + 46 + 3 + 256  # 245 + 95 + 256 = 596

def init_c11(key, in_dim=C_IN_DIM, h=512, n_blocks=4):
    keys = jax.random.split(key, 1 + 2 * n_blocks + 5)
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    blocks = []
    for i in range(n_blocks):
        w1 = jax.random.normal(keys[1+2*i], (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(keys[2+2*i], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        blocks.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    wq = jax.random.normal(keys[-5], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wk = jax.random.normal(keys[-4], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wv = jax.random.normal(keys[-3], (h, h), jnp.float32) * (0.1 * jnp.sqrt(1.0 / h))
    wo_attn = jax.random.normal(keys[-2], (h, h), jnp.float32) * (0.1 * jnp.sqrt(1.0 / h))
    return {
        'in': (w0, jnp.zeros(h, jnp.float32)),
        'blocks': blocks,
        'attn': (wq, wk, wv, wo_attn),
        'out': (jnp.zeros((h, 46), jnp.float32), jnp.zeros(46, jnp.float32)),
    }

def apply_c11(cp, toks, y, g_coil, field, slack_k):
    y_coil = jnp.concatenate([y[:225].reshape(5, 45), y[225:][:, None]], axis=1)
    f5 = jnp.broadcast_to(field[None, :], (5, 256))
    inp = jnp.concatenate([toks, y_coil, g_coil, slack_k, f5], axis=1)  # (5, 596)
    wi, bi = cp['in']
    h = jax.nn.silu(inp @ wi + bi)
    for w1, b1, w2, b2 in cp['blocks'][:2]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wq, wk, wv, wo_a = cp['attn']
    q = (h @ wq).reshape(5, 4, 128).transpose(1, 0, 2)
    k = (h @ wk).reshape(5, 4, 128).transpose(1, 0, 2)
    v = (h @ wv).reshape(5, 4, 128).transpose(1, 0, 2)
    att = jax.nn.softmax(jnp.matmul(q, k.transpose(0, 2, 1)) / jnp.sqrt(128.0), axis=-1)
    h = h + jnp.matmul(att, v).transpose(1, 0, 2).reshape(5, 512) @ wo_a
    for w1, b1, w2, b2 in cp['blocks'][2:]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    h = (h - jnp.mean(h, axis=-1, keepdims=True)) * jax.lax.rsqrt(jnp.var(h, axis=-1, keepdims=True) + 1e-5)
    wo, bo = cp['out']
    dy = (h @ wo + bo) * spec_scale[None, :]
    y_new_coil = y_coil + dy
    return jnp.concatenate([y_new_coil[:, :45].reshape(225), y_new_coil[:, 45]])

def sample_lmt_reqs(rng, B):
    r_cc = rng.uniform(0.35, 1.15, size=(B, 1)).astype(np.float32)
    r_cp = rng.uniform(0.45, 1.25, size=(B, 1)).astype(np.float32)
    r_cv = rng.uniform(1.6, 5.0, size=(B, 1)).astype(np.float32)
    r_fe = np.exp(rng.uniform(np.log(0.015), np.log(0.35), size=(B, 1))).astype(np.float32)
    return np.concatenate([r_cc, r_cp, r_cv, r_fe], axis=1)

def main():
    t0 = time.time()
    v9_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl', 'rb'))['params'])
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    c_params = init_c11(jax.random.PRNGKey(3031))
    print(f'corrector_v11 params: {sum(x.size for x in jax.tree_util.tree_leaves(c_params)):,}', flush=True)

    rng = np.random.default_rng(7373)
    B = 48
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
        mr = (tr_mr[i1] * fat).astype(np.float32)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(mr), jnp.asarray(sample_lmt_reqs(rng, B))

    def forward_rounds(cp, brc, bzs, req, n_rounds):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        toks, _, _, _ = jax.lax.stop_gradient(make_coil_tokens(brc, bzs, req))
        cx, cy, cz, ci = jax.lax.stop_gradient(forward_v9(v9_p, brc, bzs, req))
        y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        for _ in range(n_rounds):
            y_det = jax.lax.stop_gradient(y)
            g_coil, field, slack_k = jax.lax.stop_gradient(diag_loss_and_fb(y_det, rc_n, zs_n, req))
            y = apply_c11(cp, toks, y_det, g_coil, field, slack_k)
        cm = y[:225].reshape(5, 3, 15) * R0
        cur = y[225:] * 1e5 * R0
        return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 2e-4, 500, 20000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(c_params)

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

    step_fns = [make_step(r) for r in (1, 2)]

    @jax.jit
    def eval_val(cp):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_rounds(cp, rc, zs, q, 2))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(c_params)
    print(f'  step     0 | val={float(vl0):.3f} | strict={float(vaux0[0]):.3f} fe={float(vaux0[1]):.3f} cc={float(vaux0[2]):.3f} cp={float(vaux0[3]):.3f} cv={float(vaux0[4]):.3f}', flush=True)
    best_st = float(vaux0[0])
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/corrector_v11_best.pkl'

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
