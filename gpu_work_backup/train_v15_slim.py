import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from train_coil_equiv_v9 import make_coil_tokens, sample_lmt_reqs, init_v9, spec_scale, TOK_DIM
from train_corrector_v11 import diag_loss_and_fb, apply_c11
from train_v12_jitter import jittered_surf, B_bs, dB_bs, dt_bs, B_cc, dB_cv, d2B_cv, mask_cc
from export_pcg_v2 import R_sym, s_sym

def forward_slim(params, b_rcos, b_zsin, reqs):
    toks, cm0, cur0, R0 = make_coil_tokens(b_rcos, b_zsin, reqs)
    wi, bi = params['in']
    h = jax.nn.silu(toks @ wi + bi)  # (5, 256)
    for w1, b1, w2, b2 in params['blocks'][:2]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wq, wk, wv, wo_a = params['attn']
    q = (h @ wq).reshape(5, 4, 64).transpose(1, 0, 2)
    k = (h @ wk).reshape(5, 4, 64).transpose(1, 0, 2)
    v = (h @ wv).reshape(5, 4, 64).transpose(1, 0, 2)
    att = jax.nn.softmax(jnp.matmul(q, k.transpose(0, 2, 1)) / jnp.sqrt(64.0), axis=-1)
    h_att = jnp.matmul(att, v).transpose(1, 0, 2).reshape(5, 256) @ wo_a
    h = h + h_att
    for w1, b1, w2, b2 in params['blocks'][2:]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wo, bo = params['out']
    raw = (h @ wo + bo) * spec_scale[None, :]
    cm = (cm0 + raw[:, :45].reshape(5, 3, 15)) * R0
    cur = (cur0 + raw[:, 45] * 1e5) * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def jittered_loss_maxfe(brc, bzs, cx, cy, cz, ci, reqs, du, dv):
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
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * 32), (cm[:, 1, :] @ B_bs).reshape(1, 5 * 32), (cm[:, 2, :] @ B_bs).reshape(1, 5 * 32)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * 32) * dt_bs, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * 32) * dt_bs, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * 32) * dt_bs
    px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * 32)
    py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * 32)
    pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * 32)
    dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * 32)
    dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * 32)
    dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * 32)
    all_I = jnp.repeat((s_sym[:, None] * cur[None, :]).reshape(-1), 32)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    ww = all_I * (jax.lax.rsqrt(d2) / d2)
    Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*ww, 1, keepdims=True), jnp.sum((dlz*dx - dlx*dz)*ww, 1, keepdims=True), jnp.sum((dlx*dy - dly*dx)*ww, 1, keepdims=True)
    fe = jnp.abs((Bx*nx + By*ny + Bz*nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * 96), (cm[:, 1, :] @ B_cc).reshape(1, 5 * 96), (cm[:, 2, :] @ B_cc).reshape(1, 5 * 96)
    acxf = (R_sym[:, 0:1, 0]*ccx + R_sym[:, 0:1, 1]*ccy + R_sym[:, 0:1, 2]*ccz).reshape(1, 30 * 96)
    acyf = (R_sym[:, 1:2, 0]*ccx + R_sym[:, 1:2, 1]*ccy + R_sym[:, 1:2, 2]*ccz).reshape(1, 30 * 96)
    aczf = (R_sym[:, 2:3, 0]*ccx + R_sym[:, 2:3, 1]*ccy + R_sym[:, 2:3, 2]*ccz).reshape(1, 30 * 96)
    c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
    a_sq = acxf*acxf + acyf*acyf + aczf*aczf
    s_sq = sx*sx + sy*sy + sz*sz
    d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc).reshape(5*96, 30*96), axis=-1) + 1e-8)
    d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0), axis=-1) + 1e-8)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)

    l_fe = jnp.mean(jax.nn.relu(fe / req_fe - 0.80)**2) + 0.15 * jax.nn.relu(jnp.max(fe) / req_fe - 0.88)**2 + 0.02 * jnp.mean((fe / req_fe)**2)
    l_cc = jnp.mean(jax.nn.relu(1.04 - d_cc / req_cc)**2)
    l_cp = jnp.mean(jax.nn.relu(1.03 - d_cp / req_cp)**2)
    l_cv = jnp.mean(jax.nn.relu(curv / req_cv - 0.985)**2)
    mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
    l_arc = 0.05 * jnp.mean(((spd - mean_spd) / mean_spd)**2)
    return jnp.log1p(2.0 * l_fe + 150.0 * (l_cc + l_cp + l_cv) + l_arc)

def main():
    t0 = time.time()
    params = init_v9(jax.random.PRNGKey(1515), in_dim=TOK_DIM, h=256, n_blocks=4)
    n_p = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f'v15_slim params: {n_p:,}', flush=True)

    v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
    c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
    from train_coil_equiv_v9 import forward_v9

    d = np.load(Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz')
    feas = d['feasible'].astype(bool)
    t_brc = d['boundary_r_cos'][feas].astype(np.float32)
    t_bzs = d['boundary_z_sin'][feas].astype(np.float32)
    t_reqs = d['reqs'][feas].astype(np.float32)
    t_R0 = np.maximum(np.abs(t_brc[:, 0, 4]), 0.1).astype(np.float32)
    t_cm = np.stack([d['coil_x_n'][feas], d['coil_y_n'][feas], d['coil_z_n'][feas]], axis=2).astype(np.float32) / t_R0[:, None, None, None]
    t_ci = d['currents'][feas].astype(np.float32) / (1e5 * t_R0[:, None])
    t_y = np.concatenate([t_cm.reshape(-1, 225), t_ci], axis=1).astype(np.float32)
    N_t = t_brc.shape[0]

    train, val = base.load_data()
    tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    rng = np.random.default_rng(1515)
    B_h = 32
    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    @jax.jit
    def c12_teacher(brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        toks, _, _, _ = make_coil_tokens(brc, bzs, req)
        cx, cy, cz, ci = forward_v9(v14_p, brc, bzs, req)
        y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        for _ in range(2):
            g_c, fld, slk = diag_loss_and_fb(y, rc_n, zs_n, req)
            y = apply_c11(c12_p, toks, y, g_c, fld, slk)
        return y

    def sample_batch():
        it = rng.integers(0, N_t, size=B_h)
        i1 = rng.integers(0, N_b, size=B_h)
        i2 = rng.integers(0, N_b, size=B_h)
        w = (rng.uniform(0.0, 0.6, size=(B_h, 1, 1)) * (rng.random((B_h, 1, 1)) < 0.75)).astype(np.float32)
        s1 = np.sqrt(1.0 - w * w)
        brc2 = (brc_mean + s1 * (tr_brc[i1] - brc_mean) + w * (tr_brc[i2] - brc_mean)).astype(np.float32)
        bzs2 = (bzs_mean + s1 * (tr_bzs[i1] - bzs_mean) + w * (tr_bzs[i2] - bzs_mean)).astype(np.float32)
        fat = rng.uniform(0.90, 1.25, size=B_h).astype(np.float32)
        brc2[:, 1:, :] *= fat[:, None, None]
        bzs2[:, 1:, :] *= fat[:, None, None]
        req2 = sample_lmt_reqs(rng, B_h)
        brc = np.concatenate([t_brc[it], brc2], axis=0)
        bzs = np.concatenate([t_bzs[it], bzs2], axis=0)
        reqs = np.concatenate([t_reqs[it], req2], axis=0)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(reqs), jnp.asarray(t_y[it]), jnp.float32(rng.random()), jnp.float32(rng.random())

    def loss_one(p, brc, bzs, req, y_tgt, du, dv):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        cx, cy, cz, ci = forward_slim(p, brc, bzs, req)
        y0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        return jittered_loss_maxfe(brc, bzs, cx, cy, cz, ci, req, du, dv) + 0.5 * jnp.mean((y0 - y_tgt)**2)

    lr_sched = optax.cosine_decay_schedule(5e-4, 25000, 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr_sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def train_step(params, opt_state, brc, bzs, req, y_t1, du, dv):
        y_t2 = jax.lax.stop_gradient(jax.vmap(c12_teacher)(brc[B_h:], bzs[B_h:], req[B_h:]))
        y_tgt = jnp.concatenate([y_t1, y_t2], axis=0)
        loss, grads = jax.value_and_grad(lambda p: jnp.mean(jax.vmap(loss_one, (None,0,0,0,0,None,None))(p, brc, bzs, req, y_tgt, du, dv)))(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_val(params):
        cx, cy, cz, ci = jax.vmap(forward_slim, (None, 0, 0, 0))(params, val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, cx, cy, cz, ci, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = 0.0
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v15_slim_best.pkl'
    for s in range(1, 25001):
        brc, bzs, req, y_t1, du, dv = sample_batch()
        params, opt_state, loss = train_step(params, opt_state, brc, bzs, req, y_t1, du, dv)
        if s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st:
                best_st = sp
                pickle.dump({'params': jax.device_get(params), 'step': s, 'strict': sp, 'val': float(vl)}, open(out_ckpt, 'wb'))
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(loss):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
