import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

import train_distill as td
from train_direct_v4 import physics_loss_v4
from train_flow_seed import sample_euler
from test_lm_upgrades import make_lm_v2
from export_pcg_v2 import precompute_halfperiod_surf

lm_16 = make_lm_v2(16, 16, 24, Pcc=80, Pcv=160)
lm_24 = make_lm_v2(24, 24, 32, Pcc=96, Pcv=160)
cos_a24, sin_a24, dcos_dth24, dcos_dze24, dsin_dth24, dsin_dze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

f_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt["params"])
dx_std = jnp.asarray(f_ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(f_ckpt["z_bank"], jnp.float32)

@jax.jit
def eval_stratum(b_rc, b_zs, rq):
    def get_mr(rc, zs):
        R_s = cos_a24 @ rc.reshape(45)
        dZ_th = dsin_dth24 @ zs.reshape(45)
        return jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    m = jax.vmap(get_mr)(b_rc, b_zs)

    def one_flow_1shot(rc, zs, q):
        return sample_euler(f_p, rc, zs, q, z_bank[0], dx_std, 4)

    def one_flow_lm(rc, zs, q):
        x, y, zc, c = one_flow_1shot(rc, zs, q)
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        cm = jnp.stack([x, y, zc], axis=1) / R0
        cur = c / R0
        xv = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        xv, w, lam = lm_16(xv, w, lam, rc_n, zs_n, q, 8)
        xv, w, lam = lm_24(xv, w, lam, rc_n, zs_n, q, 12)
        cm_f = xv[:225].reshape(5, 3, 15) * R0
        cur_f = xv[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    def one_ws_lm(rc, zs, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)
        xv = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        xv, w, lam = lm_16(xv, w, lam, rc_n, zs_n, q, 8)
        xv, w, lam = lm_24(xv, w, lam, rc_n, zs_n, q, 12)
        cm_f = xv[:225].reshape(5, 3, 15) * R0
        cur_f = xv[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    fx, fy, fz, fi = jax.vmap(one_flow_1shot)(b_rc, b_zs, rq)
    _, a_f = physics_loss_v4(b_rc, b_zs, m, fx, fy, fz, fi, rq, n_coil_pts=96, n_th=24, n_ze=24)

    flx, fly, flz, fli = jax.vmap(one_flow_lm)(b_rc, b_zs, rq)
    _, a_fl = physics_loss_v4(b_rc, b_zs, m, flx, fly, flz, fli, rq, n_coil_pts=96, n_th=24, n_ze=24)

    wlx, wly, wlz, wli = jax.vmap(one_ws_lm)(b_rc, b_zs, rq)
    _, a_wl = physics_loss_v4(b_rc, b_zs, m, wlx, wly, wlz, wli, rq, n_coil_pts=96, n_th=24, n_ze=24)

    def per_s(rc, zs, m_i, x, y, zc, c, q):
        pl, (sp, *_) = physics_loss_v4(rc[None], zs[None], m_i[None], x[None], y[None], zc[None], c[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
        return pl, sp
    pl1, sp1 = jax.vmap(per_s)(b_rc, b_zs, m, flx, fly, flz, fli, rq)
    pl2, sp2 = jax.vmap(per_s)(b_rc, b_zs, m, wlx, wly, wlz, wli, rq)
    u_sp = jnp.mean(jnp.where(pl1 < pl2, sp1, sp2))
    orb_sp = jnp.mean(jnp.maximum(sp1, sp2))
    return a_f[0], a_fl[0], a_wl[0], u_sp, orb_sp

for st in ("loose", "medium", "tight"):
    ds = pickle.load(open(Path.home() / "coilstellaration-work" / "eval_cache" / f"fixed_shape_{st}_n20.pkl", "rb"))
    b_rc = jnp.asarray(np.stack([x.boundary.r_cos for x in ds]), jnp.float32)
    b_zs = jnp.asarray(np.stack([x.boundary.z_sin for x in ds]), jnp.float32)
    rq = jnp.asarray(np.stack([[
        x.requirement_metrics.min_normalized_coil_to_coil_distance,
        x.requirement_metrics.min_normalized_coil_to_plasma_distance,
        x.requirement_metrics.max_normalized_coil_curvature,
        x.requirement_metrics.max_normalized_field_error,
    ] for x in ds]), jnp.float32)
    sf, sfl, swl, su, sorb = [float(x) for x in eval_stratum(b_rc, b_zs, rq)]
    print(f"eval_cache [{st:6s} n=20] | Flow_1shot={sf:.3f} | Flow+LM={sfl:.3f} | ws_clip+LM={swl:.3f} | Union={su:.3f} (orb={sorb:.3f})")
