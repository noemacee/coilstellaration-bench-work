import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

import train_distill as td
from train_direct_v4 import physics_loss_v4
from train_flow_seed import sample_euler
from export_pcg_v2 import make_stage_v2, precompute_halfperiod_surf, R_sym
import train_step4_v3_nedo as base

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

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
def eval_cascade(b_rc, b_zs, rq):
    def get_mr(rc, zs):
        R_s = cos_a24 @ rc.reshape(45)
        dZ_th = dsin_dth24 @ zs.reshape(45)
        return jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    m = jax.vmap(get_mr)(b_rc, b_zs)

    def check_ok(rc, zs, m_i, q, xv, R0):
        cm_f = xv[:225].reshape(5, 3, 15) * R0
        cur_f = xv[225:] * 1e5 * R0
        _, (sp, *_) = physics_loss_v4(rc[None], zs[None], m_i[None], cm_f[:,0:1,:].squeeze(1)[None], cm_f[:,1:2,:].squeeze(1)[None], cm_f[:,2:3,:].squeeze(1)[None], cur_f[None], q[None], n_coil_pts=96, n_th=24, n_ze=24)
        return sp > 0.5

    def one(rc, zs, m_i, q):
        R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
        rc_n, zs_n = (rc / R0).reshape(45), (zs / R0).reshape(45)
        # Stage 0: Flow 1shot
        fx, fy, fz, fc = sample_euler(f_p, rc, zs, q, z_bank[0], dx_std, 4)
        x0_f = jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])
        ok0 = check_ok(rc, zs, m_i, q, x0_f, R0)

        # Stage 1: ws_clip + pcg_16(6) + pcg_24(4)
        cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)
        x1 = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.array([2.0, 4.0, 4.0, 2.0], jnp.float32)
        lam = jnp.float32(0.05)
        x1, w, lam = pcg_16(x1, w, lam, rc_n, zs_n, q, 6)
        x1, w, lam = pcg_24(x1, w, lam, rc_n, zs_n, q, 4)
        ok1 = check_ok(rc, zs, m_i, q, x1, R0)

        # Stage 2: pcg_24(6)
        x2, w, lam = pcg_24(x1, w, lam, rc_n, zs_n, q, 6)
        ok2 = check_ok(rc, zs, m_i, q, x2, R0)

        # Stage 3: pcg_30(4) + pcg_30(4)
        x3, w, lam = pcg_30(x2, w, lam, rc_n, zs_n, q, 4)
        x3, w, lam = pcg_30(x3, w, lam, rc_n, zs_n, q, 4)

        xf = jnp.where(ok0, x0_f, jnp.where(ok1, x1, jnp.where(ok2, x2, x3)))
        cm_f = xf[:225].reshape(5, 3, 15) * R0
        cur_f = xf[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f, ok0, ok1, ok2

    px, py, pz, pi, ok0, ok1, ok2 = jax.vmap(one)(b_rc, b_zs, m, rq)
    _, a = physics_loss_v4(b_rc, b_zs, m, px, py, pz, pi, rq, n_coil_pts=96, n_th=24, n_ze=24)
    e0 = jnp.mean(ok0)
    e1 = jnp.mean((~ok0) & ok1)
    e2 = jnp.mean((~ok0) & (~ok1) & ok2)
    e3 = jnp.mean((~ok0) & (~ok1) & (~ok2))
    return a[0], e0, e1, e2, e3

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
    sp, e0, e1, e2, e3 = [float(x) for x in eval_cascade(b_rc, b_zs, rq)]
    print(f"[{st:6s}] strict={sp:.3f} | exit0(Flow)={e0:.2f} exit1(16+24)={e1:.2f} exit2(+24)={e2:.2f} exit3(+30x2)={e3:.2f}")
