import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4

# Precompute cross-section evaluation at 5 coil angles + neighbor angles (with stellarator reflection)
n_th_c = 16
th_c = np.linspace(0, 2 * np.pi, n_th_c, endpoint=False, dtype=np.float32)
ze_c = (np.arange(5, dtype=np.float32) + 0.5) * (np.pi / 15.0)
ze_all = np.concatenate([[ -ze_c[0] ], ze_c, [ 2*(np.pi/3.0) - ze_c[4] ]])  # 7 angles: k=-1..5

ms_b = np.arange(5, dtype=np.float32)[:, None]
ns_b = np.arange(-4, 5, dtype=np.float32)[None, :]
# (7, 16, 5, 9)
TH, ZE = np.meshgrid(th_c, ze_all, indexing='ij')  # (16, 7)
ang = ms_b[None, None, :, :] * TH[:, :, None, None] - ns_b[None, None, :, :] * (3.0 * ZE[:, :, None, None])
cos_x = jnp.asarray(np.cos(ang).transpose(1, 0, 2, 3).reshape(7, n_th_c, 45))
sin_x = jnp.asarray(np.sin(ang).transpose(1, 0, 2, 3).reshape(7, n_th_c, 45))
dcos_ze_x = jnp.asarray((3.0 * ns_b[None, None, :, :] * np.sin(ang)).transpose(1, 0, 2, 3).reshape(7, n_th_c, 45))
dsin_ze_x = jnp.asarray((-3.0 * ns_b[None, None, :, :] * np.cos(ang)).transpose(1, 0, 2, 3).reshape(7, n_th_c, 45))

ks = np.arange(-7, 8, dtype=np.float32)
spec_cm1 = jnp.asarray(0.5 / (1.0 + 0.15 * ks**2))
spec_scale = jnp.concatenate([jnp.broadcast_to(spec_cm1, (3, 15)).reshape(45), jnp.array([1.0], jnp.float32)])
eye5 = jnp.eye(5, dtype=jnp.float32)

def make_coil_tokens(b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    # Cross sections at 7 angles: (7, 16)
    R7 = cos_x @ rc_n
    Z7 = sin_x @ zs_n
    dR7 = dcos_ze_x @ rc_n
    dZ7 = dsin_ze_x @ zs_n
    cm0, cur0, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.20)  # (5, 3, 15), (5,)
    cm0_flat = cm0.reshape(5, 45)
    # Global summary (98,)
    glob = jnp.concatenate([rc_n, zs_n, reqs, jnp.log(jnp.maximum(reqs, 1e-4))])
    glob5 = jnp.broadcast_to(glob[None, :], (5, glob.shape[0]))
    # Per-coil local features: R(16), Z(16), dR_ze(16), dZ_ze(16), R_prev[::2](8), Z_prev[::2](8), R_next[::2](8), Z_next[::2](8), cm0(45), cur0(1), eye5(5)
    toks = jnp.concatenate([
        R7[1:6], Z7[1:6], dR7[1:6], dZ7[1:6],
        R7[0:5, ::2], Z7[0:5, ::2], R7[2:7, ::2], Z7[2:7, ::2],
        cm0_flat, (cur0 / 1e5)[:, None], eye5, glob5
    ], axis=1)  # (5, 245)
    return toks, cm0, cur0, R0

TOK_DIM = 16*4 + 8*4 + 45 + 1 + 5 + 98  # 245

def init_v9(key, in_dim=TOK_DIM, h=512, n_blocks=4):
    keys = jax.random.split(key, 1 + 2 * n_blocks + 5)
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    blocks = []
    for i in range(n_blocks):
        w1 = jax.random.normal(keys[1+2*i], (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(keys[2+2*i], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        blocks.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    # Cross-coil attention (single-head / 4-head)
    wq = jax.random.normal(keys[-5], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wk = jax.random.normal(keys[-4], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wv = jax.random.normal(keys[-3], (h, h), jnp.float32) * (0.1 * jnp.sqrt(1.0 / h))
    wo_attn = jax.random.normal(keys[-2], (h, h), jnp.float32) * (0.1 * jnp.sqrt(1.0 / h))
    w_out = jax.random.normal(keys[-1], (h, 46), jnp.float32) * 1e-3
    return {
        'in': (w0, jnp.zeros(h, jnp.float32)),
        'blocks': blocks,
        'attn': (wq, wk, wv, wo_attn),
        'out': (w_out, jnp.zeros(46, jnp.float32)),
    }

def forward_v9(params, b_rcos, b_zsin, reqs):
    toks, cm0, cur0, R0 = make_coil_tokens(b_rcos, b_zsin, reqs)
    wi, bi = params['in']
    h = jax.nn.silu(toks @ wi + bi)  # (5, 512)
    for w1, b1, w2, b2 in params['blocks'][:2]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    # 4-head self-attention across 5 coils
    wq, wk, wv, wo_a = params['attn']
    q = (h @ wq).reshape(5, 4, 128).transpose(1, 0, 2)
    k = (h @ wk).reshape(5, 4, 128).transpose(1, 0, 2)
    v = (h @ wv).reshape(5, 4, 128).transpose(1, 0, 2)
    att = jax.nn.softmax(jnp.matmul(q, k.transpose(0, 2, 1)) / jnp.sqrt(128.0), axis=-1)
    h_att = jnp.matmul(att, v).transpose(1, 0, 2).reshape(5, 512) @ wo_a
    h = h + h_att
    for w1, b1, w2, b2 in params['blocks'][2:]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wo, bo = params['out']
    raw = (h @ wo + bo) * spec_scale[None, :]  # (5, 46)
    cm = (cm0 + raw[:, :45].reshape(5, 3, 15)) * R0
    cur = (cur0 + raw[:, 45] * 1e5) * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

def sample_lmt_reqs(rng, B):
    r_cc = rng.uniform(0.35, 1.15, size=(B, 1)).astype(np.float32)
    r_cp = rng.uniform(0.45, 1.25, size=(B, 1)).astype(np.float32)
    r_cv = rng.uniform(1.6, 5.0, size=(B, 1)).astype(np.float32)
    r_fe = np.exp(rng.uniform(np.log(0.015), np.log(0.35), size=(B, 1))).astype(np.float32)
    return np.concatenate([r_cc, r_cp, r_cv, r_fe], axis=1)

def main():
    t0 = time.time()
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    params = init_v9(jax.random.PRNGKey(999))
    n_p = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f'coil_equiv_v9 params: {n_p:,}', flush=True)

    rng = np.random.default_rng(5151)
    B = 64

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    def sample_batch():
        idx = rng.integers(0, N_b, size=B)
        brc = tr_brc[idx].copy()
        bzs = tr_bzs[idx].copy()
        mr = tr_mr[idx].copy()
        fat = rng.uniform(0.85, 1.35, size=B).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr *= fat
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(mr), jnp.asarray(sample_lmt_reqs(rng, B))

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 3e-4, 500, 20000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, brc, bzs, mr, reqs):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v9(pr, rc, zs, q))(brc, bzs, reqs)
        phys_l, aux = physics_loss_v4(brc, bzs, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=30, n_ze=30)
        return phys_l + 6.0 * aux[1], aux

    @jax.jit
    def step(pr, o, brc, bzs, mr, reqs):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, brc, bzs, mr, reqs)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_v9(pr, rc, zs, q))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = -1.0
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v9_best.pkl'
    for s in range(1, 20001):
        params, opt_s, l, _ = step(params, opt_s, *sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, 'wb') as f:
                    pickle.dump({'params': jax.device_get(params), 'step': s, 'strict': sp, 'val': float(vl)}, f)
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
