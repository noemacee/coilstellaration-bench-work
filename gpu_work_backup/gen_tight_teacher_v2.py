import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
print('Devices:', jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
src_d_tight = src_d_base.replace("src_u = f.read().split('st_unr =')[0]", "src_u = f.read().split('st_unr =')[0].replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')")
ns_dt = {}; exec(src_d_tight, ns_dt); make_stage_tight = ns_dt['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
src_40 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 40, 40, 3)')
src_40 = src_40.replace('n_pts=40', 'n_pts=64').replace('5 * 40', '5 * 64').replace('30 * 40', '30 * 64').replace(', 40)', ', 64)').replace('/ 40', '/ 64')
src_40 = src_40.replace('n_pts=160', 'n_pts=192')
src_40 = src_40.replace('return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)',
                        '''v_cc = jnp.maximum(0.0, reqs[0] * 1.02 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.02 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.98) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.92) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))''')
ns_c = {}; exec(src_40, ns_c); max_viol_40 = ns_c['check_feasible_30']

d24 = make_stage_tight(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_tight(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)

v17_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])

@jax.jit
def solve_batch(brc, bzs, req):
    def solve_one(brc1, bzs1, req1):
        R0 = jnp.maximum(jnp.abs(brc1[0, 4]), 0.1)
        rc_n, zs_n = (brc1 / R0).reshape(45), (bzs1 / R0).reshape(45)
        cx, cy, cz, ci = forward_v9(v17_p, brc1, bzs1, req1)
        x = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
        w = jnp.array([16., 64., 64., 128.], jnp.float32)
        lam = jnp.float32(0.01)
        x, w, lam = d24(x, w, lam, rc_n, zs_n, req1, 6)
        x, w, lam = d30(x, w, lam, rc_n, zs_n, req1, 8)
        v = max_viol_40(x, rc_n, zs_n, req1)
        cm = x[:225].reshape(5, 3, 15) * R0
        cur = x[225:] * 1e5 * R0
        return cm[:,0,:], cm[:,1,:], cm[:,2,:], cur, v <= 0.0
    return jax.vmap(solve_one)(brc, bzs, req)

train, _ = base.load_data()
tr_brc, tr_bzs = train['boundary_r_cos'], train['boundary_z_sin']
N_b = tr_brc.shape[0]
brc_mean, bzs_mean = np.mean(tr_brc, axis=0, keepdims=True), np.mean(tr_bzs, axis=0, keepdims=True)
rng = np.random.default_rng(2026)

B = 256
all_brc, all_bzs, all_req, all_cx, all_cy, all_cz, all_ci, all_ok = [], [], [], [], [], [], [], []
t0 = time.time()
for bi in range(16):
    i1 = rng.integers(0, N_b, size=B); i2 = rng.integers(0, N_b, size=B)
    w = (rng.uniform(0.0, 0.5, size=(B, 1, 1)) * (rng.random((B, 1, 1)) < 0.7)).astype(np.float32)
    s1 = np.sqrt(1.0 - w * w)
    brc = (brc_mean + s1 * (tr_brc[i1] - brc_mean) + w * (tr_brc[i2] - brc_mean)).astype(np.float32)
    bzs = (bzs_mean + s1 * (tr_bzs[i1] - bzs_mean) + w * (tr_bzs[i2] - bzs_mean)).astype(np.float32)
    # Sample tight and medium reqs
    is_tight = rng.random(B) < 0.85
    cc = np.where(is_tight, rng.uniform(0.06, 0.14, B), rng.uniform(0.04, 0.10, B)).astype(np.float32)
    cp = np.where(is_tight, rng.uniform(0.10, 0.22, B), rng.uniform(0.06, 0.16, B)).astype(np.float32)
    cv = np.where(is_tight, rng.uniform(3.0, 7.0, B), rng.uniform(4.0, 10.0, B)).astype(np.float32)
    fe = np.where(is_tight, rng.uniform(0.008, 0.025, B), rng.uniform(0.025, 0.10, B)).astype(np.float32)
    req = np.stack([cc, cp, cv, fe], axis=1).astype(np.float32)
    cx, cy, cz, ci, ok = solve_batch(jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(req))
    ok_np = np.asarray(ok)
    all_brc.append(brc); all_bzs.append(bzs); all_req.append(req)
    all_cx.append(np.asarray(cx)); all_cy.append(np.asarray(cy)); all_cz.append(np.asarray(cz)); all_ci.append(np.asarray(ci))
    all_ok.append(ok_np)
    print(f'batch {bi+1:2d}/16 ({time.time()-t0:5.1f}s) | feas={ok_np.sum()}/{B}', flush=True)

ok_all = np.concatenate(all_ok)
np.savez(Path.home() / 'coilstellaration-work/tight_teacher_v2_4k.npz',
         boundary_r_cos=np.concatenate(all_brc),
         boundary_z_sin=np.concatenate(all_bzs),
         reqs=np.concatenate(all_req),
         coil_x_n=np.concatenate(all_cx),
         coil_y_n=np.concatenate(all_cy),
         coil_z_n=np.concatenate(all_cz),
         currents=np.concatenate(all_ci),
         feasible=ok_all)
print(f'DONE! Total feasible: {ok_all.sum()}/{len(ok_all)} in {time.time()-t0:.1f}s', flush=True)
