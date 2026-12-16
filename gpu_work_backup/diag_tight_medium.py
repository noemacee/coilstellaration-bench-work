import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

import train_distill as td
from train_direct_v4 import physics_loss_v4
from test_lm_upgrades import make_lm_v2
from export_pcg_v2 import precompute_halfperiod_surf
from smooth_eqI_mod import smooth_offset_init

lm_16 = make_lm_v2(16, 16, 24, Pcc=80, Pcv=160)
lm_24 = make_lm_v2(24, 24, 32, Pcc=96, Pcv=160)
lm_30 = make_lm_v2(30, 30, 40, Pcc=112, Pcv=160)
cos_a24, sin_a24, dcos_dth24, dcos_dze24, dsin_dth24, dsin_dze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

def load_st(st):
    ds = pickle.load(open(Path.home() / "coilstellaration-work" / "eval_cache" / f"fixed_shape_{st}_n20.pkl", "rb"))
    b_rc = jnp.asarray(np.stack([x.boundary.r_cos for x in ds]), jnp.float32)
    b_zs = jnp.asarray(np.stack([x.boundary.z_sin for x in ds]), jnp.float32)
    rq = jnp.asarray(np.stack([[
        x.requirement_metrics.min_normalized_coil_to_coil_distance,
        x.requirement_metrics.min_normalized_coil_to_plasma_distance,
        x.requirement_metrics.max_normalized_coil_curvature,
        x.requirement_metrics.max_normalized_field_error,
    ] for x in ds]), jnp.float32)
    return b_rc, b_zs, rq

@jax.jit
def run_test(b_rc, b_zs, rq):
    def get_mr(rc, zs):
        R_s = cos_a24 @ rc.reshape(45)
        dZ_th = dsin_dth24 @ zs.reshape(45)
        return jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    m = jax.vmap(get_mr)(b_rc, b_zs)

    def one_ws_long(rc, zs, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)
        xv = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        xv, w, lam = lm_16(xv, w, lam, rc_n, zs_n, q, 12)
        xv, w, lam = lm_24(xv, w, lam, rc_n, zs_n, q, 20)
        xv, w, lam = lm_30(xv, w, lam, rc_n, zs_n, q, 12)
        cm_f = xv[:225].reshape(5, 3, 15) * R0
        cur_f = xv[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    def one_soi_long(rc, zs, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        cm, cur, _, _, _ = smooth_offset_init(rc, zs, q, d_mult=1.35)
        xv = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w, lam = jnp.array([4.0, 8.0, 8.0, 4.0], jnp.float32), jnp.float32(0.05)
        xv, w, lam = lm_16(xv, w, lam, rc_n, zs_n, q, 12)
        xv, w, lam = lm_24(xv, w, lam, rc_n, zs_n, q, 20)
        xv, w, lam = lm_30(xv, w, lam, rc_n, zs_n, q, 12)
        cm_f = xv[:225].reshape(5, 3, 15) * R0
        cur_f = xv[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    px1, py1, pz1, pi1 = jax.vmap(one_ws_long)(b_rc, b_zs, rq)
    _, a1 = physics_loss_v4(b_rc, b_zs, m, px1, py1, pz1, pi1, rq, n_coil_pts=96, n_th=24, n_ze=24)

    px2, py2, pz2, pi2 = jax.vmap(one_soi_long)(b_rc, b_zs, rq)
    _, a2 = physics_loss_v4(b_rc, b_zs, m, px2, py2, pz2, pi2, rq, n_coil_pts=96, n_th=24, n_ze=24)

    def per_s(rc, zs, m_i, x, y, zc, c, q):
        pl, (sp, vfe, vcc, vcp, vcv) = physics_loss_v4(rc[None], zs[None], m_i[None], x[None], y[None], zc[None], c[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
        return pl, sp, vfe, vcc, vcp, vcv
    pl1, sp1, fe1, cc1, cp1, cv1 = jax.vmap(per_s)(b_rc, b_zs, m, px1, py1, pz1, pi1, rq)
    pl2, sp2, fe2, cc2, cp2, cv2 = jax.vmap(per_s)(b_rc, b_zs, m, px2, py2, pz2, pi2, rq)
    u_sp = jnp.mean(jnp.where(pl1 < pl2, sp1, sp2))
    orb_sp = jnp.mean(jnp.maximum(sp1, sp2))
    return a1, a2, u_sp, orb_sp

for st in ("loose", "medium", "tight"):
    b_rc, b_zs, rq = load_st(st)
    a1, a2, u_sp, orb_sp = run_test(b_rc, b_zs, rq)
    print(f"[{st:6s}] ws_clip+LM(12+20+12): strict={float(a1[0]):.3f} fe={float(a1[1]):.3f} cc={float(a1[2]):.3f} cp={float(a1[3]):.3f} cv={float(a1[4]):.3f} | soi1.35+LM: strict={float(a2[0]):.3f} | Union={float(u_sp):.3f} (orb={float(orb_sp):.3f})")
