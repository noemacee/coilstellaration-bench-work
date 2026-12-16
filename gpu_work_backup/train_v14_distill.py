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
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v13_best.pkl', 'rb'))['params'])
    v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
    c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])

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

    rng = np.random.default_rng(1414)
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
        cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
        y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        for _ in range(3):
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
        tight_m = rng.random(B_h) < 0.35
        req2[tight_m, 3] *= rng.uniform(0.50, 0.90, size=tight_m.sum()).astype(np.float32)

        brc = np.concatenate([t_brc[it], brc2], axis=0)
        bzs = np.concatenate([t_bzs[it], bzs2], axis=0)
        reqs = np.concatenate([t_reqs[it], req2], axis=0)
        return jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(reqs), jnp.asarray(t_y[it]), jnp.float32(rng.random()), jnp.float32(rng.random())

    def loss_one(p, brc, bzs, req, y_tgt, du, dv):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        cx, cy, cz, ci = forward_v9(p, brc, bzs, req)
        y0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        l_phys = jittered_loss_one(brc, bzs, cx, cy, cz, ci, req, du, dv)
        l_mse = jnp.mean((y0 - y_tgt)**2)
        return l_phys + 0.30 * l_mse

    lr_sched = optax.cosine_decay_schedule(1e-4, 20000, 0.05)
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
        cx, cy, cz, ci = jax.vmap(forward_v9, (None, 0, 0, 0))(params, val_brc, val_bzs, val_reqs)
        vl, vaux = physics_loss_v4(val_brc, val_bzs, val_mr, cx, cy, cz, ci, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)
        return vl, vaux

    vl0, vaux0 = eval_val(params)
    best_st = float(vaux0[0])
    print(f'  step     0 | val={float(vl0):.3f} | strict={best_st:.3f} fe={float(vaux0[1]):.3f}', flush=True)
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl'

    for s in range(1, 20001):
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
