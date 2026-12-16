import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from train_coil_equiv_v9 import forward_v9, make_coil_tokens, sample_lmt_reqs
from train_corrector_v11 import diag_loss_and_fb, apply_c11
from train_v12_jitter import jittered_loss_one

def main():
    t0 = time.time()
    v_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
    c_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
    params = {'v': v_init, 'c': c_init}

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
    print(f'Loaded {N_t} feasible teacher solutions', flush=True)

    train, val = base.load_data()
    tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
    N_b = tr_brc.shape[0]
    brc_mean = np.mean(tr_brc, axis=0, keepdims=True)
    bzs_mean = np.mean(tr_bzs, axis=0, keepdims=True)

    rng = np.random.default_rng(1313)
    B = 64
    B_h = 32
    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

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
        # Emphasize tight req_fe
        tight_m = rng.random(B_h) < 0.30
        req2[tight_m, 3] *= rng.uniform(0.50, 0.90, size=tight_m.sum()).astype(np.float32)

        brc = np.concatenate([t_brc[it], brc2], axis=0)
        bzs = np.concatenate([t_bzs[it], bzs2], axis=0)
        reqs = np.concatenate([t_reqs[it], req2], axis=0)
        y_tgt = np.concatenate([t_y[it], np.zeros((B_h, 230), np.float32)], axis=0)
        has_tgt = np.concatenate([np.ones(B_h, np.float32), np.zeros(B_h, np.float32)], axis=0)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(reqs), jnp.asarray(y_tgt), jnp.asarray(has_tgt), jnp.float32(rng.random()), jnp.float32(rng.random())

    def forward_one(p, brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        toks, _, _, _ = make_coil_tokens(brc, bzs, req)
        cx, cy, cz, ci = forward_v9(p['v'], brc, bzs, req)
        y0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        g1, f1, s1 = diag_loss_and_fb(y0, rc_n, zs_n, req)
        y1 = apply_c11(p['c'], toks, y0, g1, f1, s1)
        g2, f2, s2 = diag_loss_and_fb(y1, rc_n, zs_n, req)
        y2 = apply_c11(p['c'], toks, y1, g2, f2, s2)
        return y0, y1, y2, R0

    def loss_one(p, brc, bzs, req, y_tgt, has_tgt, du, dv):
        y0, y1, y2, R0 = forward_one(p, brc, bzs, req)
        def jloss(yv):
            cm = yv[:225].reshape(5, 3, 15) * R0
            ci = yv[225:] * (1e5 * R0)
            return jittered_loss_one(brc, bzs, cm[:,0,:], cm[:,1,:], cm[:,2,:], ci, req, du, dv)
        l0 = jloss(y0)
        l1 = jloss(y1)
        l2 = jloss(y2)
        mse0 = jnp.mean((y0 - y_tgt)**2)
        mse2 = jnp.mean((y2 - y_tgt)**2)
        return 0.5 * l0 + 1.0 * l1 + 2.0 * l2 + has_tgt * (0.15 * mse0 + 0.15 * mse2)

    lr_sched = optax.cosine_decay_schedule(2e-4, 20000, 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr_sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def train_step(params, opt_state, brc, bzs, req, y_tgt, has_tgt, du, dv):
        loss, grads = jax.value_and_grad(lambda p: jnp.mean(jax.vmap(loss_one, (None,0,0,0,0,0,None,None))(p, brc, bzs, req, y_tgt, has_tgt, du, dv)))(params)
        updates, opt_state = opt.update(grads, opt_state, params)
        return optax.apply_updates(params, updates), opt_state, loss

    @jax.jit
    def eval_val(params):
        y0, _, y2, R0 = jax.vmap(forward_one, (None, 0, 0, 0))(params, val_brc, val_bzs, val_reqs)
        def ph(yv):
            cm = yv[:, :225].reshape(-1, 5, 3, 15) * R0[:, None, None, None]
            ci = yv[:, 225:] * (1e5 * R0[:, None])
            return physics_loss_v4(val_brc, val_bzs, val_mr, cm[:,:,0,:], cm[:,:,1,:], cm[:,:,2,:], ci, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)
        _, (s0, fe0, _, _, _) = ph(y0)
        _, (s2, fe2, _, _, _) = ph(y2)
        return s0, s2, fe0, fe2

    best_s0, best_s2 = 0.0, 0.0
    for step in range(1, 20001):
        brc, bzs, req, y_tgt, has_tgt, du, dv = sample_batch()
        params, opt_state, loss = train_step(params, opt_state, brc, bzs, req, y_tgt, has_tgt, du, dv)
        if step % 1000 == 0:
            s0, s2, fe0, fe2 = eval_val(params)
            s0, s2, fe0, fe2 = float(s0), float(s2), float(fe0), float(fe2)
            if s0 > best_s0:
                best_s0 = s0
                pickle.dump({'params': jax.tree_util.tree_map(np.asarray, params['v']), 'step': step, 'strict': s0},
                            open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v13_best.pkl', 'wb'))
            if s2 > best_s2:
                best_s2 = s2
                pickle.dump({'params': jax.tree_util.tree_map(np.asarray, params['c']), 'step': step, 'strict': s2},
                            open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v13_best.pkl', 'wb'))
                pickle.dump({'params': jax.tree_util.tree_map(np.asarray, params), 'step': step, 'strict': s2},
                            open(Path.home() / 'coilstellaration-work/checkpoints/joint_v13_best.pkl', 'wb'))
            print(f'  step {step:5d} ({time.time()-t0:5.1f}s) | tr={float(loss):.3f} | v13 strict={s0:.3f} (best={best_s0:.3f}) fe={fe0:.3f} | c13(2) strict={s2:.3f} (best={best_s2:.3f}) fe={fe2:.3f}', flush=True)

if __name__ == '__main__':
    main()
