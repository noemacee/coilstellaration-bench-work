import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from train_coil_equiv_v9 import forward_v9, make_coil_tokens, sample_lmt_reqs
from train_corrector_v11 import diag_loss_and_fb, init_c11, apply_c11
from train_v12_jitter import jittered_loss_one

def main():
    t0 = time.time()
    v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
    train, val = base.load_data()
    tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    c_params = init_c11(jax.random.PRNGKey(4041))
    rng = np.random.default_rng(9595)
    B = 64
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

    def forward_rounds(cp, brc, bzs, req, n_rounds):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        toks, _, _, _ = jax.lax.stop_gradient(make_coil_tokens(brc, bzs, req))
        cx, cy, cz, ci = jax.lax.stop_gradient(forward_v9(v12_p, brc, bzs, req))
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
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 2e-4, 500, 25000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(c_params)

    def make_step(n_r):
        def loss_fn(cp, brc, bzs, reqs, du, dv):
            px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_rounds(cp, rc, zs, q, n_r))(brc, bzs, reqs)
            ls = jax.vmap(lambda rc, zs, x, y, z, i, q: jittered_loss_one(rc, zs, x, y, z, i, q, du, dv))(brc, bzs, px, py, pz, pi, reqs)
            return jnp.mean(ls)
        @jax.jit
        def step(cp, o, brc, bzs, reqs, du, dv):
            l, g = jax.value_and_grad(loss_fn)(cp, brc, bzs, reqs, du, dv)
            u, o = opt.update(g, o, cp)
            return optax.apply_updates(cp, u), o, l
        return step

    step_fns = [make_step(r) for r in (1, 2)]

    @jax.jit
    def eval_val(cp):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: forward_rounds(cp, rc, zs, q, 2))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(c_params)
    print(f'  step     0 | val={float(vl0):.3f} | strict={float(vaux0[0]):.3f} fe={float(vaux0[1]):.3f}', flush=True)
    best_st = float(vaux0[0])
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl'

    for s in range(1, 25001):
        r_idx = int(rng.integers(0, 2))
        c_params, opt_s, l = step_fns[r_idx](c_params, opt_s, *sample_batch())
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
