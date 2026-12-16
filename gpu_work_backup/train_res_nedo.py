import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
import physics_loss
from train_dense_nn import forward_dense, stats as dense_stats
from train_phys_wide import sample_wide_reqs
from test_2d_pareto import precompute_halfperiod_surf, R_sym, s_sym

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_teacher.pkl", "rb") as f:
    ws = pickle.load(f)
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

n_th, n_ze, P, Pcc, Pcv = 12, 12, 16, 48, 64
cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
S = cos_a.shape[0]
dt_w = jnp.float32(2.0 * np.pi / P)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

def eval_residuals_only(xv, rc_n, zs_n, reqs):
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    req_cc, req_cp = jnp.maximum(reqs[0], 1e-3) * mr_unit, jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv, req_fe = jnp.maximum(reqs[2], 1e-3) / mr_unit, jnp.maximum(reqs[3], 1e-3)
    s_sq = sx * sx + sy * sy + sz * sz

    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
    acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
    aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
    c_sq, a_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T, acxf * acxf + acyf * acyf + aczf * aczf
    d2_cc = jnp.min((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1)
    d_cc_min = jnp.sqrt(jnp.min(d2_cc, axis=1) + 1e-10)
    d2_cp = jnp.min(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1)
    d_cp_min = jnp.sqrt(jnp.min(d2_cp) + 1e-8)

    c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx * dx + dy * dy + dz * dz + 1e-8
    ww = all_I * jax.lax.rsqrt(d2) / d2
    Bx = jnp.sum((dly * dz - dlz * dy) * ww, axis=1, keepdims=True)
    By = jnp.sum((dlz * dx - dlx * dz) * ww, axis=1, keepdims=True)
    Bz = jnp.sum((dlx * dy - dly * dx) * ww, axis=1, keepdims=True)
    fe = ((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx * Bx + By * By + Bz * Bz + 1e-8))[:, 0]

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
    curv_max = jnp.max(jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10) / (spd * spd2), axis=1)

    fe_feat = jnp.clip(fe / req_fe, -5.0, 5.0)
    cc_feat = jnp.clip((req_cc - d_cc_min) / req_cc, -1.0, 5.0)
    cv_feat = jnp.clip((curv_max - req_cv) / req_cv, -1.0, 5.0)
    cp_feat = jnp.clip((req_cp - d_cp_min) / req_cp, -1.0, 5.0)
    s_feat = jnp.array([jnp.mean(jnp.abs(fe)) / req_fe, jnp.max(jnp.abs(fe)) / req_fe,
                        jnp.min(d_cc_min) / req_cc, d_cp_min / req_cp,
                        jnp.max(curv_max) / req_cv, cp_feat], dtype=jnp.float32)
    return jnp.concatenate([fe_feat, cc_feat, cv_feat, s_feat])

def init_res_nedo(key, in_dim=230 + 160 + 230 + 4, h=512, n_layers=3):
    keys = jax.random.split(key, n_layers + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = []
    for i in range(n_layers):
        k1, k2 = jax.random.split(keys[i + 1])
        blocks.append({"l1": lin(k1, h, h), "l2": lin(k2, h, h, 0.2), "g": jnp.ones((h,), jnp.float32), "beta": jnp.zeros((h,), jnp.float32)})
    return {"in": lin(keys[0], in_dim, h), "blocks": blocks, "out": lin(keys[-2], h, 230, 0.02)}

def solve_res_nedo(params, b_rcos, b_zsin, reqs):
    p_init, np_p = params["p_init"], params["nedo"]
    cm, cur, R0 = forward_dense(p_init, st, b_rcos, b_zsin, reqs)
    rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    for k in range(4):
        res_f = eval_residuals_only(xv, rc_n, zs_n, reqs)
        step_oh = jax.nn.one_hot(k, 4, dtype=jnp.float32)
        x_in = jnp.concatenate([xv, res_f, prev_dx, step_oh])
        h = jax.nn.silu(base.lin(np_p["in"], x_in))
        for blk in np_p["blocks"]:
            z = base.layer_norm(h, blk["g"], blk["beta"])
            z = jax.nn.silu(base.lin(blk["l1"], z))
            h = h + base.lin(blk["l2"], z)
        dx = base.lin(np_p["out"], h)
        dx = dx * jnp.minimum(1.0, 0.5 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    ci_f = xv[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws.get("p_init", ws.get("params")))
    nedo_p = init_res_nedo(jax.random.PRNGKey(2029))
    params = {"p_init": p_init, "nedo": nedo_p}

    rng = np.random.default_rng(555)
    B = 64
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(sample_wide_reqs(rng, B)),
        }
    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(1e-4, 15000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_res_nedo(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=20, n_zeta=20,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.03)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.03)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.03)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.03)
        sp = jnp.mean((phys["min_cc"] >= req_cc) & (phys["min_cp"] >= req_cp) & (phys["max_curv"] <= req_cv) & (phys["max_fe"] <= req_fe))
        l = jnp.mean(3.0 * (jnp.log1p(v_cc) + v_cc) + 2.0 * (jnp.log1p(v_cp) + v_cp) + 2.0 * (jnp.log1p(v_cv) + v_cv) + 5.0 * (jnp.log1p(v_fe) + 0.5 * v_fe))
        return l, (sp, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    print("Training Residual-NeDO (15,000 steps, K=4 @ 12x12, NO Jacobians, GPU 7)...", flush=True)
    for s in range(1, 15001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1500 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "res_nedo_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "stats": jax.device_get(st)}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
