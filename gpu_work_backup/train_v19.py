import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from train_coil_equiv_v9 import forward_v9, sample_lmt_reqs
from train_v17 import jittered_loss_v16

def load_npz(path):
    d = np.load(path)
    feas = d['feasible'].astype(bool)
    brc = d['boundary_r_cos'][feas].astype(np.float32)
    bzs = d['boundary_z_sin'][feas].astype(np.float32)
    reqs = d['reqs'][feas].astype(np.float32)
    R0 = np.maximum(np.abs(brc[:, 0, 4]), 0.1).astype(np.float32)
    cm = np.stack([d['coil_x_n'][feas], d['coil_y_n'][feas], d['coil_z_n'][feas]], axis=2).astype(np.float32) / R0[:, None, None, None]
    ci = d['currents'][feas].astype(np.float32) / (1e5 * R0[:, None])
    y = np.concatenate([cm.reshape(-1, 225), ci], axis=1).astype(np.float32)
    return brc, bzs, reqs, y

def main():
    t0 = time.time()
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v17_best.pkl', 'rb'))['params'])
    b1, z1, r1, y1 = load_npz(Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz')
    b2, z2, r2, y2 = load_npz(Path.home() / 'coilstellaration-work/tight_teacher_4k.npz')
    # Combine with 3x oversampling of tight_teacher_4k
    t_brc = np.concatenate([b1, b2, b2, b2], axis=0)
    t_bzs = np.concatenate([z1, z2, z2, z2], axis=0)
    t_reqs = np.concatenate([r1, r2, r2, r2], axis=0)
    t_y = np.concatenate([y1, y2, y2, y2], axis=0)
    N_t = t_brc.shape[0]
    print(f'Teacher pool: {N_t} samples (tight_4k={len(b2)}, lmt_16k={len(b1)})', flush=True)

    train, val = base.load_data()
    tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    rng = np.random.default_rng(1919)
    B_t, B_s = 48, 16
    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    def sample_batch():
        it = rng.integers(0, N_t, size=B_t)
        i1 = rng.integers(0, N_b, size=B_s)
        i2 = rng.integers(0, N_b, size=B_s)
        w = (rng.uniform(0.0, 0.6, size=(B_s, 1, 1)) * (rng.random((B_s, 1, 1)) < 0.75)).astype(np.float32)
        s1 = np.sqrt(1.0 - w * w)
        brc2 = (brc_mean + s1 * (tr_brc[i1] - brc_mean) + w * (tr_brc[i2] - brc_mean)).astype(np.float32)
        bzs2 = (bzs_mean + s1 * (tr_bzs[i1] - bzs_mean) + w * (tr_bzs[i2] - bzs_mean)).astype(np.float32)
        req2 = sample_lmt_reqs(rng, B_s)
        brc = np.concatenate([t_brc[it], brc2], axis=0)
        bzs = np.concatenate([t_bzs[it], bzs2], axis=0)
        reqs = np.concatenate([t_reqs[it], req2], axis=0)
        y_t = np.concatenate([t_y[it], np.zeros((B_s, 230), np.float32)], axis=0)
        has_t = np.concatenate([np.ones(B_t), np.zeros(B_s)]).astype(np.float32)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(reqs), jnp.asarray(y_t), jnp.asarray(has_t), jnp.float32(rng.random()), jnp.float32(rng.random())

    def loss_one(p, brc, bzs, req, y_t, has_t, du, dv):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        cx, cy, cz, ci = forward_v9(p, brc, bzs, req)
        y0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        return jittered_loss_v16(brc, bzs, cx, cy, cz, ci, req, du, dv) + has_t * 1.0 * jnp.mean((y0 - y_t)**2)

    lr_sched = optax.cosine_decay_schedule(2e-4, 25000, 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr_sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def train_step(params, opt_state, brc, bzs, req, y_t, has_t, du, dv):
        loss, grads = jax.value_and_grad(lambda p: jnp.mean(jax.vmap(loss_one, (None,0,0,0,0,0,None,None))(p, brc, bzs, req, y_t, has_t, du, dv)))(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_val(params):
        cx, cy, cz, ci = jax.vmap(forward_v9, (None, 0, 0, 0))(params, val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, cx, cy, cz, ci, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(params)
    best_st = float(vaux0[0])
    print(f'  step     0 | val={float(vl0):.3f} | strict={best_st:.3f} fe={float(vaux0[1]):.3f}', flush=True)
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl'
    pickle.dump({'params': jax.device_get(params), 'step': 0, 'strict': best_st, 'val': float(vl0)}, open(out_ckpt, 'wb'))
    for s in range(1, 25001):
        brc, bzs, req, y_t, has_t, du, dv = sample_batch()
        params, opt_state, loss = train_step(params, opt_state, brc, bzs, req, y_t, has_t, du, dv)
        if s % 1000 == 0:
            vl, vaux = eval_val(params)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp >= best_st:
                best_st = sp
                pickle.dump({'params': jax.device_get(params), 'step': s, 'strict': sp, 'val': float(vl)}, open(out_ckpt, 'wb'))
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(loss):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
