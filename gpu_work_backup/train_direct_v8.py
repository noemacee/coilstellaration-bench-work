import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4
from export_pcg_v2 import precompute_halfperiod_surf

# Precompute 8x8 surface basis (S=64) for 3D geometric input features
cos_8, sin_8, dcos_th8, dcos_ze8, dsin_th8, dsin_ze8, cos_ze8, sin_ze8 = precompute_halfperiod_surf(5, 9, 8, 8, 3)

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(0.6 / (1.0 + 0.15 * ks**2), (5, 3, 15)).reshape(225))
spec_scale = jnp.concatenate([spec_scale_cm, jnp.full((5,), 1.0, jnp.float32)])

def make_features(b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    R_s = cos_8 @ rc_n
    Z_s = sin_8 @ zs_n
    dR_th, dR_ze = dcos_th8 @ rc_n, dcos_ze8 @ rc_n
    dZ_th, dZ_ze = dsin_th8 @ zs_n, dsin_ze8 @ zs_n
    ethx, ethy, ethz = dR_th * cos_ze8, dR_th * sin_ze8, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze8 - R_s * sin_ze8, dR_ze * sin_ze8 + R_s * cos_ze8, dZ_ze
    nvx = ethy * ezez - ethz * ezey
    nvy = ethz * ezex - ethx * ezez
    nvz = ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = nvx * inv_nv, nvy * inv_nv, nvz * inv_nv
    feat = jnp.concatenate([rc_n, zs_n, reqs, jnp.log(jnp.maximum(reqs, 1e-4)), R_s, Z_s, nx, ny, nz])
    return feat, R0

IN_DIM = 45 + 45 + 4 + 4 + 64 * 5  # 418

def init_v8(key, in_dim=IN_DIM, h=1024, n_layers=6):
    keys = jax.random.split(key, 1 + 2 * n_layers + 1)
    layers = []
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    layers.append((w0, jnp.zeros(h, jnp.float32)))
    for i in range(n_layers):
        k1, k2 = keys[1 + 2*i], keys[2 + 2*i]
        w1 = jax.random.normal(k1, (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(k2, (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        layers.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    wo = jax.random.normal(keys[-1], (h, 230), jnp.float32) * 1e-3
    return {'layers': layers, 'out': (wo, jnp.zeros(230, jnp.float32))}

def forward_v8(params, b_rcos, b_zsin, reqs):
    feat, R0 = make_features(b_rcos, b_zsin, reqs)
    cm0, cur0, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.20)
    w0, b0 = params['layers'][0]
    h = jax.nn.silu(feat @ w0 + b0)
    for w1, b1, w2, b2 in params['layers'][1:]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wo, bo = params['out']
    raw = (h @ wo + bo) * spec_scale
    cm = (cm0 + raw[:225].reshape(5, 3, 15)) * R0
    cur = (cur0 + raw[225:] * 1e5) * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def main():
    t0 = time.time()
    d = np.load(Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz')
    ok = d['feasible'].astype(bool)
    t_brc = d['boundary_r_cos'][ok]
    t_bzs = d['boundary_z_sin'][ok]
    t_mr = d['minor_radius'][ok]
    t_reqs = d['reqs'][ok]
    t_cx = d['coil_x_n'][ok]
    t_cy = d['coil_y_n'][ok]
    t_cz = d['coil_z_n'][ok]
    t_ci = d['currents'][ok]
    N_tot = t_brc.shape[0]
    N_val = 256
    N_tr = N_tot - N_val
    print(f'Loaded {N_tot} strictly feasible LMT teacher examples (train={N_tr}, val={N_val})', flush=True)

    params = init_v8(jax.random.PRNGKey(2029), IN_DIM, h=1024, n_layers=6)
    n_p = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f'direct_v8 params: {n_p:,}', flush=True)

    rng = np.random.default_rng(7777)
    B = 64

    val_brc = jnp.asarray(t_brc[N_tr:])
    val_bzs = jnp.asarray(t_bzs[N_tr:])
    val_mr = jnp.asarray(t_mr[N_tr:])
    val_reqs = jnp.asarray(t_reqs[N_tr:])

    def sample_batch():
        idx = rng.integers(0, N_tr, size=B)
        return (jnp.asarray(t_brc[idx]), jnp.asarray(t_bzs[idx]), jnp.asarray(t_mr[idx]), jnp.asarray(t_reqs[idx]),
                jnp.asarray(t_cx[idx]), jnp.asarray(t_cy[idx]), jnp.asarray(t_cz[idx]), jnp.asarray(t_ci[idx]))

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 3e-4, 500, 20000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, brc, bzs, mr, reqs, tcx, tcy, tcz, tci, wt):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v8(pr, rc, zs, q))(brc, bzs, reqs)
        phys_l, aux = physics_loss_v4(brc, bzs, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=30, n_ze=30)
        R0 = jnp.maximum(jnp.abs(brc[:, 0, 4]), 0.1)[:, None, None]
        l_t = (jnp.mean(jnp.abs(px - tcx) / R0) + jnp.mean(jnp.abs(py - tcy) / R0) +
               jnp.mean(jnp.abs(pz - tcz) / R0) + 0.2 * jnp.mean(jnp.abs(pi - tci) / (1e5 * R0[:, :, 0])))
        return phys_l + 6.0 * aux[1] + wt * l_t, (phys_l, l_t, aux)

    @jax.jit
    def step(pr, o, b, wt):
        (l, extra), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, *b, wt)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, extra

    @jax.jit
    def eval_val(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v8(pr, rc, zs, q))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = -1.0
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/direct_v8_best.pkl'
    for s in range(1, 20001):
        wt = np.float32(max(0.4, 2.0 * (1.0 - s / 15000.0)))
        params, opt_s, l, (pl, lt, _) = step(params, opt_s, sample_batch(), wt)
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, 'wb') as f:
                    pickle.dump({'params': jax.device_get(params), 'step': s, 'strict': sp, 'val': float(vl)}, f)
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr_p={float(pl):.3f} lt={float(lt):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
