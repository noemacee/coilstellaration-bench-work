import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
import train_distill as td
from train_direct_v4 import physics_loss_v4
from export_pcg_v2 import make_stage_v2

with open(Path.home() / 'coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
check_feasible_30 = ns_c['check_feasible_30']

s16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
s24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
s30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

def sample_lmt_reqs(rng, B):
    r_cc = rng.uniform(0.35, 1.15, size=(B, 1)).astype(np.float32)
    r_cp = rng.uniform(0.45, 1.25, size=(B, 1)).astype(np.float32)
    r_cv = rng.uniform(1.6, 5.0, size=(B, 1)).astype(np.float32)
    r_fe = np.exp(rng.uniform(np.log(0.015), np.log(0.35), size=(B, 1))).astype(np.float32)
    return np.concatenate([r_cc, r_cp, r_cv, r_fe], axis=1)

def main():
    t0 = time.time()
    ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
    e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['p_init'])
    e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])

    train, _ = base.load_data()
    tr_brc, tr_bzs, tr_mr = train['boundary_r_cos'], train['boundary_z_sin'], train['minor_radius']
    N_b = tr_brc.shape[0]
    rng = np.random.default_rng(12345)

    w1 = jnp.ones(4, jnp.float32)
    lam1 = jnp.float32(0.05)

    def solve_one(brc, bzs, req):
        R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        x, w, lam = s16(x, w1, lam1, rc_n, zs_n, req, 4)
        x, w, lam = s24(x, w, lam, rc_n, zs_n, req, 4)
        x, w, lam = s30(x, w, lam, rc_n, zs_n, req, 4)
        x, w, lam = s30(x, w, lam, rc_n, zs_n, req, 4)
        x, w, lam = s30(x, w, lam, rc_n, zs_n, req, 4)
        ok = check_feasible_30(x, rc_n, zs_n, req)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f, ok

    solve_batch = jax.jit(jax.vmap(solve_one))

    B = 64
    N_total = 16000
    all_brc, all_bzs, all_mr, all_reqs = [], [], [], []
    all_cx, all_cy, all_cz, all_ci, all_ok = [], [], [], [], []

    n_batches = N_total // B
    for bi in range(n_batches):
        idx = rng.integers(0, N_b, size=B)
        brc = tr_brc[idx].copy()
        bzs = tr_bzs[idx].copy()
        mr = tr_mr[idx].copy()
        fat = rng.uniform(0.85, 1.35, size=B).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]
        bzs[:, 1:, :] *= fat[:, None, None]
        mr *= fat
        reqs = sample_lmt_reqs(rng, B)

        cx, cy, cz, ci, ok = solve_batch(jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(reqs))
        all_brc.append(brc); all_bzs.append(bzs); all_mr.append(mr); all_reqs.append(reqs)
        all_cx.append(np.asarray(cx)); all_cy.append(np.asarray(cy)); all_cz.append(np.asarray(cz))
        all_ci.append(np.asarray(ci)); all_ok.append(np.asarray(ok))
        if (bi + 1) % 25 == 0 or bi == 0:
            ok_rate = np.mean(np.concatenate(all_ok))
            print(f'  batch {bi+1:3d}/{n_batches} ({(bi+1)*B:5d}) | {time.time()-t0:5.1f}s | feas30={ok_rate:.3f}', flush=True)

    np.savez(
        Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz',
        boundary_r_cos=np.concatenate(all_brc, 0),
        boundary_z_sin=np.concatenate(all_bzs, 0),
        minor_radius=np.concatenate(all_mr, 0),
        reqs=np.concatenate(all_reqs, 0),
        coil_x_n=np.concatenate(all_cx, 0),
        coil_y_n=np.concatenate(all_cy, 0),
        coil_z_n=np.concatenate(all_cz, 0),
        currents=np.concatenate(all_ci, 0),
        feasible=np.concatenate(all_ok, 0),
    )
    print(f'Saved lmt_teacher_16k.npz in {time.time()-t0:.1f}s!', flush=True)

if __name__ == '__main__':
    main()
