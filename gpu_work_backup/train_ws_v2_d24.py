import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
import train_distill as td
from train_direct_v4 import physics_loss_v4

with open(Path.home() / 'coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]

old_block = '''        A0, g0, c0_val0, icc0, icp0 = build_Agc(x0, lam0, w0)
        P_inv = blocked_cholesky_inv(A0)
        dx0 = P_inv @ (-g0)
        dx0 = dx0 * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx0 * dx0) + 1e-12))
        x_try0 = x0 + dx0
        acc0 = eval_cost_fast(x_try0, w0, icc0, icp0) < c0_val0
        xv = jnp.where(acc0, x_try0, x0)
        lam_v = jnp.where(acc0, jnp.maximum(lam0 * 0.4, 1e-3), jnp.minimum(lam0 * 3.5, 20.0))
        w = jnp.where(acc0, jnp.minimum(w0 * 2.2, 600.0), w0)

        for _ in range(n_steps - 1):
            A, g, c0_val, _, _ = build_Agc(xv, lam_v, w, icc0, icp0)
            dx = pcg_solve_unrolled(A, -g, P_inv, n_iters=n_pcg)
            dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
            x_try = xv + dx
            acc = eval_cost_fast(x_try, w, icc0, icp0) < c0_val
            xv = jnp.where(acc, x_try, xv)
            lam_v = jnp.where(acc, jnp.maximum(lam_v * 0.4, 1e-3), jnp.minimum(lam_v * 3.5, 20.0))
            w = jnp.where(acc, jnp.minimum(w * 2.2, 600.0), w)'''

new_block = '''        def pcg_diag(A, b, n_iters):
            d_inv = 1.0 / (jnp.diag(A) + 1e-6)
            x = jnp.zeros_like(b)
            r = b
            z = d_inv * r
            p = z
            rz = jnp.dot(r, z)
            for _ in range(n_iters):
                Ap = A @ p
                alpha = rz / (jnp.dot(p, Ap) + 1e-12)
                x = x + alpha * p
                r = r - alpha * Ap
                z = d_inv * r
                rz_new = jnp.dot(r, z)
                beta = rz_new / (rz + 1e-12)
                p = z + beta * p
                rz = rz_new
            return x

        A0, g0, c0_val0, icc0, icp0 = build_Agc(x0, lam0, w0)
        icc0 = jax.lax.stop_gradient(icc0)
        icp0 = jax.lax.stop_gradient(icp0)
        dx0 = pcg_diag(jax.lax.stop_gradient(A0), -g0, n_pcg)
        dx0 = dx0 * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx0 * dx0) + 1e-12))
        x_try0 = x0 + dx0
        acc0 = jax.lax.stop_gradient(eval_cost_fast(x_try0, w0, icc0, icp0) < c0_val0)
        xv = jnp.where(acc0, x_try0, x0)
        lam_v = jnp.where(acc0, jnp.maximum(lam0 * 0.4, 1e-3), jnp.minimum(lam0 * 3.5, 20.0))
        w = jnp.where(acc0, jnp.minimum(w0 * 2.2, 600.0), w0)

        for _ in range(n_steps - 1):
            A, g, c0_val, _, _ = build_Agc(xv, lam_v, w, icc0, icp0)
            dx = pcg_diag(jax.lax.stop_gradient(A), -g, n_pcg)
            dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
            x_try = xv + dx
            acc = jax.lax.stop_gradient(eval_cost_fast(x_try, w, icc0, icp0) < c0_val)
            xv = jnp.where(acc, x_try, xv)
            lam_v = jnp.where(acc, jnp.maximum(lam_v * 0.4, 1e-3), jnp.minimum(lam_v * 3.5, 20.0))
            w = jnp.where(acc, jnp.minimum(w * 2.2, 600.0), w)'''

assert old_block in src_u
ns_d = {}
exec(src_u.replace(old_block, new_block), ns_d)
d24 = ns_d['make_stage_unrolled'](24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)

def sample_lmt_reqs(rng, B):
    r_cc = rng.uniform(0.35, 1.15, size=(B, 1)).astype(np.float32)
    r_cp = rng.uniform(0.45, 1.25, size=(B, 1)).astype(np.float32)
    r_cv = rng.uniform(1.6, 5.0, size=(B, 1)).astype(np.float32)
    # Log-uniform fe covering tight (0.015) to loose (0.35)
    r_fe = np.exp(rng.uniform(np.log(0.015), np.log(0.35), size=(B, 1))).astype(np.float32)
    return np.concatenate([r_cc, r_cp, r_cv, r_fe], axis=1)

def main():
    t0 = time.time()
    ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
    p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['p_init'])
    stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    rng = np.random.default_rng(4242)
    B = 16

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

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val['boundary_r_cos'][:128])
    val_bzs = jnp.asarray(val['boundary_z_sin'][:128])
    val_mr = jnp.asarray(val['minor_radius'][:128])
    val_reqs = jnp.asarray(sample_lmt_reqs(val_rng, 128))

    w1 = jnp.ones(4, jnp.float32)
    lam1 = jnp.float32(0.05)

    def rollout_one(pr, brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        cm, cur, _, _, _, _ = td.forward_ws_clip(pr, stats, brc, bzs, req, 9)
        x0 = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        xf, _, _ = d24(x0, w1, lam1, rc_n, zs_n, req, 4)
        cm_f = xf[:225].reshape(5, 3, 15) * R0
        cur_f = xf[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    def loss_fn(pr, brc, bzs, mr, reqs):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: rollout_one(pr, rc, zs, q))(brc, bzs, reqs)
        phys_l, aux = physics_loss_v4(brc, bzs, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=30, n_ze=30)
        return phys_l + 6.0 * aux[1], aux

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 2e-4, 200, 4000, 1e-5), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    @jax.jit
    def step(pr, o, brc, bzs, mr, reqs):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, brc, bzs, mr, reqs)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        px, py, pz, pi = jax.vmap(lambda rc, zs, q: rollout_one(pr, rc, zs, q))(val_brc, val_bzs, val_reqs)
        return physics_loss_v4(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs, n_coil_pts=96, n_th=30, n_ze=30)

    best_st = -1.0
    out_ckpt = Path.home() / 'coilstellaration-work/checkpoints/ws_v2_d24_best.pkl'
    print('Training ws_v2 end-to-end through 4-step d24_diag on GPU 6...', flush=True)
    vl0, vaux0 = eval_val(p_init)
    sp0 = float(vaux0[0])
    print(f"  step    0 | val={float(vl0):.3f} | strict={sp0:.3f} fe={float(vaux0[1]):.3f} cc={float(vaux0[2]):.3f} cp={float(vaux0[3]):.3f} cv={float(vaux0[4]):.3f}", flush=True)
    best_st = sp0
    for s in range(1, 4001):
        brc, bzs, mr, reqs = sample_batch()
        p_init, opt_s, l, _ = step(p_init, opt_s, brc, bzs, mr, reqs)
        if s == 1 or s % 100 == 0:
            vl, vaux = eval_val(p_init)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if sp > best_st or s == 1:
                best_st = max(best_st, sp)
                with open(out_ckpt, 'wb') as f:
                    pickle.dump({'p_init': jax.device_get(p_init), 'stats': jax.device_get(stats), 'step': s, 'strict': sp, 'val': float(vl)}, f)
            print(f'  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} | val={float(vl):.3f} | strict={sp:.3f} (best={best_st:.3f}) fe={vfe:.3f} cc={vcc:.3f} cp={vcp:.3f} cv={vcv:.3f}', flush=True)

if __name__ == '__main__':
    main()
