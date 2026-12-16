import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_direct_v4 import physics_loss_v4
from train_coil_equiv_v9 import forward_v9, make_coil_tokens, sample_lmt_reqs
from train_corrector_v11 import apply_c11
from train_v17 import jittered_loss_v16
from train_v19 import load_npz

with open('/home/noe/coilstellaration-work/train_corrector_v11.py') as f:
    src = f.read().split('def apply_c11')[0]
src_16 = src.replace('n_th=30, n_ze=30', 'n_th=16, n_ze=16').replace('30, 30', '16, 16').replace('n_pts=40', 'n_pts=24').replace('n_pts=160', 'n_pts=96')
ns16 = {}; exec(src_16, ns16); diag_16 = ns16['diag_loss_and_fb']

src_24 = src.replace('n_th=30, n_ze=30', 'n_th=24, n_ze=24').replace('30, 30', '24, 24').replace('n_pts=40', 'n_pts=32').replace('n_pts=160', 'n_pts=128')
ns24 = {}; exec(src_24, ns24); diag_24 = ns24['diag_loss_and_fb']

def main():
    t0 = time.time()
    v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
    c13_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v13_best.pkl', 'rb'))['params'])
    c14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v14_best.pkl', 'rb'))['params'])
    c15_p = jax.tree_util.tree_map(lambda x: jnp.array(x, copy=True), c14_p)

    b1, z1, r1, y1 = load_npz(Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz')
    b2, z2, r2, y2 = load_npz(Path.home() / 'coilstellaration-work/tight_teacher_4k.npz')
    b3, z3, r3, y3 = load_npz(Path.home() / 'coilstellaration-work/tight_teacher_v2_4k.npz')
    t_brc = np.concatenate([b1, b2, b2, b3, b3], axis=0)
    t_bzs = np.concatenate([z1, z2, z2, z3, z3], axis=0)
    t_reqs = np.concatenate([r1, r2, r2, r3, r3], axis=0)
    t_y = np.concatenate([y1, y2, y2, y3, y3], axis=0)
    N_t = t_brc.shape[0]

    train, val = base.load_data()
    tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
    N_b = tr_brc.shape[0]
    brc_mean, bzs_mean = np.mean(tr_brc, axis=0, keepdims=True), np.mean(tr_bzs, axis=0, keepdims=True)

    rng = np.random.default_rng(1515)
    B_t, B_s = 32, 16
    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:256])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:256])
    val_mr = jnp.asarray(val['minor_radius'][:256])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 256))

    def sample_batch():
        it = rng.integers(0, N_t, size=B_t)
        i1 = rng.integers(0, N_b, size=B_s); i2 = rng.integers(0, N_b, size=B_s)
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

    def rollout_c15(cp15, brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        toks, _, _, _ = make_coil_tokens(brc, bzs, req)
        cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
        y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        for _ in range(2):
            g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
            y = apply_c11(c13_p, toks, y, g_coil, field, slack_k)
        for _ in range(2):
            g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
            y = apply_c11(c14_p, toks, y, g_coil, field, slack_k)
        y = jax.lax.stop_gradient(y)
        ys = []
        for _ in range(2):
            g_coil, field, slack_k = diag_24(y, rc_n, zs_n, req)
            y = apply_c11(cp15, toks, y, g_coil, field, slack_k)
            ys.append(y)
        return ys, R0

    def loss_one(cp15, brc, bzs, req, y_t, has_t, du, dv):
        ys, R0 = rollout_c15(cp15, brc, bzs, req)
        tot = 0.0
        for wi, yi in zip([0.3, 1.0], ys):
            cm = yi[:225].reshape(5, 3, 15) * R0
            cur = yi[225:] * 1e5 * R0
            l_p = jittered_loss_v16(brc, bzs, cm[:,0,:], cm[:,1,:], cm[:,2,:], cur, req, du, dv)
            l_m = has_t * 2.0 * jnp.mean((yi - y_t)**2)
            tot = tot + wi * (l_p + l_m)
        return tot

    lr_sched = optax.cosine_decay_schedule(2e-4, 15000, 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(lr_sched, weight_decay=1e-4))
    opt_state = opt.init(c15_p)

    @jax.jit
    def train_step(cp, opt_state, brc, bzs, req, y_t, has_t, du, dv):
        loss, grads = jax.value_and_grad(lambda p: jnp.mean(jax.vmap(loss_one, (None,0,0,0,0,0,None,None))(p, brc, bzs, req, y_t, has_t, du, dv)))(cp)
        updates, opt_state = opt.update(grads, opt_state, cp)
        return optax.apply_updates(cp, updates), opt_state, loss

    @jax.jit
    def eval_val(cp):
        def one(brc, bzs, req):
            ys, R0 = rollout_c15(cp, brc, bzs, req)
            yi = ys[-1]
            cm = yi[:225].reshape(5, 3, 15) * R0
            cur = yi[225:] * 1e5 * R0
            return cm[:,0,:], cm[:,1,:], cm[:,2,:], cur
        cx, cy, cz, ci = jax.vmap(one)(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, cx, cy, cz, ci, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    vl0, vaux0 = eval_val(c15_p)
    best_st = float(vaux0[0])
    print(f'  step     0 | val={float(vl0):.3f} | strict={best_st:.3f} fe={float(vaux0[1]):.3f}', flush=True)
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/corrector_v15_best.pkl'
    for s in range(1, 15001):
        brc, bzs, req, y_t, has_t, du, dv = sample_batch()
        c15_p, opt_state, loss = train_step(c15_p, opt_state, brc, bzs, req, y_t, has_t, du, dv)
        if s % 1000 == 0:
            vl, vaux = eval_val(c15_p)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st:
                best_st = sp
                pickle.dump({'params': jax.device_get(c15_p), 'step': s, 'strict': sp, 'val': float(vl)}, open(out_ckpt, 'wb'))
            print(f'  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(loss):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
