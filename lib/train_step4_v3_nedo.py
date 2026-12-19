import os
import pickle
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import jax2onnx
import onnx

import physics_loss

DATA_PATH = Path.home() / "coilstellaration-work" / "data_cache" / "fixed_shape_train.npz"
OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    d = np.load(DATA_PATH)
    tr = ~d["is_holdout"]
    ho = d["is_holdout"]
    return {k: d[k][tr] for k in d.files if k != "is_holdout"}, {k: d[k][ho] for k in d.files if k != "is_holdout"}


def precompute_bases(n_pol, n_tor, n_modes=15, n_pts=24, n_th=8, n_ze=8, nfp=3):
    M = (n_modes - 1) // 2
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    ns = np.arange(-M, M + 1)
    B_coil = np.where(ns[:, None] < 0, np.sin((-ns[:, None]) * t[None, :]), np.cos(ns[:, None] * t[None, :])).astype(np.float32)
    dB_coil = np.where(ns[:, None] < 0, (-ns[:, None]) * np.cos((-ns[:, None]) * t[None, :]), -ns[:, None] * np.sin(ns[:, None] * t[None, :])).astype(np.float32)
    d2B_coil = np.where(ns[:, None] < 0, -((-ns[:, None])**2) * np.sin((-ns[:, None]) * t[None, :]), -(ns[:, None]**2) * np.cos(ns[:, None] * t[None, :])).astype(np.float32)

    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_ze, endpoint=False)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return B_coil, dB_coil, d2B_coil, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze


def lin(p, x):
    return x @ p["w"] + p["b"]


def layer_norm(x, g, b, eps=1e-5):
    m = jnp.mean(x, axis=-1, keepdims=True)
    v = jnp.var(x, axis=-1, keepdims=True)
    return (x - m) / jnp.sqrt(v + eps) * g + b


def init_warmstart(key, in_dim, n_coils=5, n_modes=15, h_init=384, num_blocks=4):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 4 + 2 * num_blocks)
    out_dim = n_coils * n_modes * 3 + n_coils
    blocks = []
    for i in range(num_blocks):
        blocks.append({
            "l1": mk(keys[1 + 2*i], h_init, h_init),
            "l2": mk(keys[2 + 2*i], h_init, h_init, scale=0.1),
            "g": jnp.ones((h_init,)),
            "beta": jnp.zeros((h_init,)),
        })
    return {"in": mk(keys[0], in_dim, h_init), "blocks": blocks, "out": mk(keys[-1], h_init, out_dim, scale=0.01)}


def init_nedo(key, n_modes=15, h_nedo=128):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 5)
    nedo_in = n_modes * 3 * 2 + 2 + 4 + 4
    return {
        "n_in": mk(keys[0], nedo_in, h_nedo),
        "n_l1": mk(keys[1], h_nedo, h_nedo),
        "n_l2": mk(keys[2], h_nedo, h_nedo, scale=0.1),
        "n_out": mk(keys[3], h_nedo, 2 * (n_modes * 3 + 1), scale=0.01),
        "n_alpha": jnp.array(-2.0, dtype=jnp.float32),
    }


def forward_warmstart(p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    rc_n = (b_rcos / R0).reshape(-1)
    zs_n = (b_zsin / R0).reshape(-1)
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(stats["b_mean"])) / jnp.asarray(stats["b_std"])
    rn = (reqs - jnp.asarray(stats["r_mean"])) / jnp.asarray(stats["r_std"])
    x_in = jnp.concatenate([bn, rn])
    h = jax.nn.gelu(lin(p_init["in"], x_in))
    for blk in p_init["blocks"]:
        z = layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(lin(blk["l1"], z))
        h = h + lin(blk["l2"], z)
    out0 = lin(p_init["out"], h)
    c_modes = out0[:n_coils * n_modes * 3].reshape(n_coils, 3, n_modes) * jnp.asarray(stats["c_std"]) + jnp.asarray(stats["c_mean"])
    curr = out0[n_coils * n_modes * 3:] * jnp.asarray(stats["i_std"]) + jnp.asarray(stats["i_mean"])
    return c_modes, curr, R0, rc_n, zs_n, rn


def make_nedo_fn(p_init, p_nedo, stats, bases, n_pol, n_tor, n_coils=5, n_modes=15, K=4):
    (B_coil, dB_coil, d2B_coil, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze) = [
        jnp.asarray(x) for x in bases
    ]
    c_mean = jnp.asarray(stats["c_mean"])
    c_std = jnp.asarray(stats["c_std"])
    i_mean = jnp.asarray(stats["i_mean"])
    i_std = jnp.asarray(stats["i_std"])
    dt = jnp.float32(2.0 * np.pi / B_coil.shape[1])

    def predict_one(b_rcos, b_zsin, reqs):
        c_modes, curr, R0, rc_n, zs_n, rn = forward_warmstart(
            p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils, n_modes
        )
        R_s = cos_a @ rc_n
        Z_s = sin_a @ zs_n
        dR_th = dcos_dth @ rc_n
        dR_ze = dcos_dze @ rc_n
        dZ_th = dsin_dth @ zs_n
        dZ_ze = dsin_dze @ zs_n
        surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
        e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
        e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
        n_vec = jnp.cross(e_th, e_ze, axis=-1)
        surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
        mr_unit = jnp.sqrt(jnp.mean((R_s - 1.0)**2 + Z_s**2) + 1e-6)

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        def inner_energy(cm, ci):
            cx = cm[:, 0, :] @ B_coil
            cy = cm[:, 1, :] @ B_coil
            cz = cm[:, 2, :] @ B_coil
            dcx = cm[:, 0, :] @ dB_coil
            dcy = cm[:, 1, :] @ dB_coil
            dcz = cm[:, 2, :] @ dB_coil
            d2cx = cm[:, 0, :] @ d2B_coil
            d2cy = cm[:, 1, :] @ d2B_coil
            d2cz = cm[:, 2, :] @ d2B_coil

            c_pts = jnp.stack([cx, cy, cz], axis=-1)
            dc_pts = jnp.stack([dcx, dcy, dcz], axis=-1)
            d2c_pts = jnp.stack([d2cx, d2cy, d2cz], axis=-1)
            cross12 = jnp.cross(dc_pts, d2c_pts, axis=-1)
            spd2 = jnp.sum(dc_pts**2, axis=-1) + 1e-8
            curv = jnp.sqrt(jnp.sum(cross12**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2))
            l_cv = jnp.mean(jax.nn.relu(curv - req_cv * 0.95) ** 2)

            pts_l, dl_l, i_l = [], [], []
            for k in range(3):
                a = 2.0 * jnp.pi * k / 3.0
                ca, sa = jnp.cos(a), jnp.sin(a)
                pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
                dl_l.append(jnp.stack([ca*dcx - sa*dcy, sa*dcx + ca*dcy, dcz], -1) * dt)
                i_l.append(ci)
                pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
                dl_l.append(jnp.stack([ca*dcx + sa*dcy, sa*dcx - ca*dcy, -dcz], -1) * dt)
                i_l.append(-ci)
            all_pts = jnp.concatenate(pts_l, 0)
            all_dl = jnp.concatenate(dl_l, 0).reshape(-1, 3)
            all_I = jnp.repeat(jnp.concatenate(i_l, 0), B_coil.shape[1])

            diff_cc = c_pts[:, None, :, None, :] - all_pts[None, :, None, :, :]
            d2_cc = jnp.sum(diff_cc**2, axis=-1) + 1e-10
            self_diag = jnp.eye(n_coils, 30)[:, :, None, None] * 1e6
            d_cc = jnp.sqrt(d2_cc + self_diag)
            l_cc = jnp.mean(jax.nn.relu(req_cc * 1.05 - d_cc) ** 2)

            all_pts_flat = all_pts.reshape(-1, 3)
            diff_cp = surf_pts[:, None, :] - all_pts_flat[None, :, :]
            d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
            d_cp = jnp.sqrt(d2_cp)
            l_cp = jnp.mean(jax.nn.relu(req_cp * 1.05 - d_cp) ** 2)

            r3 = d2_cp * d_cp
            B = jnp.sum(jnp.cross(all_dl[None, :, :], diff_cp) * (all_I[None, :, None] / r3[:, :, None]), axis=1)
            Bn = jnp.sum(B * surf_n, axis=-1)
            B2 = jnp.sum(B**2, axis=-1) + 1e-8
            fe = jnp.sqrt((Bn**2) / B2 + 1e-10)
            l_fe = jnp.mean(fe**2) + 2.0 * jnp.mean(jax.nn.relu(fe - req_fe * 0.90) ** 2)

            total_e = 10.0 * l_fe + 5.0 * l_cc + 5.0 * l_cp + 1.0 * l_cv
            return total_e, jnp.stack([l_fe, l_cc, l_cp, l_cv])

        step_scale = jax.nn.sigmoid(p_nedo["n_alpha"]) * 0.20
        D = n_modes * 3 + 1
        for _ in range(K):
            (_, aux_e), (gcm, gci) = jax.value_and_grad(inner_energy, argnums=(0, 1), has_aux=True)(c_modes, curr)
            gcm = jax.lax.stop_gradient(gcm)
            gci = jax.lax.stop_gradient(gci)
            aux_e = jax.lax.stop_gradient(aux_e)

            gcm_s = gcm * c_std
            gcm_norm = gcm_s / (jnp.sqrt(jnp.mean(gcm_s**2)) + 1e-6)
            gci_s = gci * i_std
            gci_norm = gci_s / (jnp.sqrt(jnp.mean(gci_s**2)) + 1e-6)

            coil_feats = jnp.concatenate([
                ((c_modes - c_mean) / c_std).reshape(n_coils, -1),
                gcm_norm.reshape(n_coils, -1),
                ((curr - i_mean) / i_std)[:, None],
                gci_norm[:, None],
                jnp.broadcast_to(rn[None, :], (n_coils, 4)),
                jnp.broadcast_to(jnp.log1p(aux_e)[None, :], (n_coils, 4)),
            ], axis=-1)

            hn = jax.nn.gelu(lin(p_nedo["n_in"], coil_feats))
            hn = hn + 0.5 * jnp.mean(hn, axis=0, keepdims=True)
            hn = hn + lin(p_nedo["n_l2"], jax.nn.gelu(lin(p_nedo["n_l1"], hn)))
            out_n = lin(p_nedo["n_out"], hn)

            # ONNX-safe positive preconditioner (no Softplus!)
            precond = 2.0 * jax.nn.sigmoid(out_n[:, :D])
            res_step = jnp.tanh(out_n[:, D:])

            dm_norm = -step_scale * (precond[:, :-1].reshape(n_coils, 3, n_modes) * gcm_norm - 0.1 * res_step[:, :-1].reshape(n_coils, 3, n_modes))
            di_norm = -step_scale * (precond[:, -1] * gci_norm - 0.1 * res_step[:, -1])

            c_modes = c_modes + dm_norm * c_std
            curr = curr + di_norm * i_std

        return c_modes[:, 0, :] * R0, c_modes[:, 1, :] * R0, c_modes[:, 2, :] * R0, curr * R0

    return predict_one


def eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor):
    R0_b = jnp.abs(batch["b_rcos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    c_std_j, i_std_j = jnp.asarray(stats["c_std"]), jnp.asarray(stats["i_std"])
    p_coils = jnp.stack([px, py, pz], axis=2) / R0_b[..., None]
    t_coils = jnp.stack([batch["cx"], batch["cy"], batch["cz"]], axis=2) / R0_b[..., None]
    mse_c = jnp.mean(((p_coils - t_coils) / c_std_j[None]) ** 2)
    p_i = pi / R0_b[:, 0, 0][:, None]
    t_i = batch["ci"] / R0_b[:, 0, 0][:, None]
    mse_i = jnp.mean(((p_i - t_i) / i_std_j[None]) ** 2)

    phys = physics_loss.compute_physics_metrics_batch(
        batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
        nfp=3, n_coil_pts=48, n_theta=16, n_zeta=16,
    )
    req_cc = jnp.maximum(batch["reqs"][:, 0], 1e-3)
    req_cp = jnp.maximum(batch["reqs"][:, 1], 1e-3)
    req_cv = jnp.maximum(batch["reqs"][:, 2], 1e-3)
    req_fe = jnp.maximum(batch["reqs"][:, 3], 1e-3)

    v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.02)
    v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.02)
    v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.02)
    v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.02)

    phys_l = jnp.mean(
        2.0 * (jnp.log1p(v_cc) + v_cc)
        + 2.0 * (jnp.log1p(v_cp) + v_cp)
        + 2.0 * (jnp.log1p(v_cv) + v_cv)
        + 4.0 * (jnp.log1p(v_fe) + 0.5 * v_fe)
    )
    return phys_l + 0.25 * (mse_c + mse_i), (phys_l, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))


def main():
    t0 = time.time()
    train, _ = load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]
    bases = precompute_bases(n_pol, n_tor, n_modes=n_modes, n_pts=24, n_th=8, n_ze=8, nfp=3)

    R0 = np.abs(train["boundary_r_cos"][:, 0, n_tor // 2])[:, None, None] + 1e-6
    bn = np.concatenate([train["boundary_r_cos"] / R0, train["boundary_z_sin"] / R0], axis=-1).reshape(N, -1)
    coils = np.stack([train["coil_x_n"], train["coil_y_n"], train["coil_z_n"]], axis=2) / R0[..., None]
    currs = train["currents"] / R0[:, 0, 0][:, None]
    stats = {
        "b_mean": bn.mean(axis=0).astype(np.float32), "b_std": (bn.std(axis=0) + 1e-4).astype(np.float32),
        "r_mean": train["reqs"].mean(axis=0).astype(np.float32), "r_std": (train["reqs"].std(axis=0) + 1e-4).astype(np.float32),
        "c_mean": coils.mean(axis=0).astype(np.float32), "c_std": (coils.std(axis=0) + 1e-4).astype(np.float32),
        "i_mean": currs.mean(axis=0).astype(np.float32), "i_std": (currs.std(axis=0) + 1e-4).astype(np.float32),
    }

    rng = np.random.default_rng(0)
    B = 128

    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
            "cx": jnp.asarray(train["coil_x_n"][idx]),
            "cy": jnp.asarray(train["coil_y_n"][idx]),
            "cz": jnp.asarray(train["coil_z_n"][idx]),
            "ci": jnp.asarray(train["currents"][idx]),
        }

    # --- Stage 1: Train Warm-Start ResMLP ---
    p_init = init_warmstart(jax.random.PRNGKey(42), bn.shape[1] + 4, n_coils, n_modes)
    opt1 = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 500, 12000, 1e-5), weight_decay=1e-4),
    )
    os1 = opt1.init(p_init)

    def loss1(pi_p, batch):
        def f1(b_rc, b_zs, rq):
            cm, ci, R0_1, _, _, _ = forward_warmstart(pi_p, stats, b_rc, b_zs, rq, n_tor, n_coils, n_modes)
            return cm[:, 0, :] * R0_1, cm[:, 1, :] * R0_1, cm[:, 2, :] * R0_1, ci * R0_1
        px, py, pz, pi = jax.vmap(f1)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor)

    @jax.jit
    def step1(p, o, b):
        (l, aux), g = jax.value_and_grad(loss1, has_aux=True)(p, b)
        u, o = opt1.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    print("=== Stage 1: Warm-Start ResMLP (12,000 steps) ===")
    for s in range(1, 12001):
        p_init, os1, l, aux = step1(p_init, os1, sample_batch())
        if s == 1 or s % 3000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"  S1 step {s:5d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    # --- Stage 2: Freeze Warm-Start, Train NeDO Preconditioner (K=4) ---
    p_nedo = init_nedo(jax.random.PRNGKey(99), n_modes=n_modes, h_nedo=128)
    print(f"=== Stage 2: Frozen Init + NeDO K=4 ({sum(x.size for x in jax.tree.leaves(p_nedo)):,} NeDO params, 8,000 steps) ===")
    opt2 = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 300, 8000, 1e-5), weight_decay=1e-4),
    )
    os2 = opt2.init(p_nedo)

    def loss2(pn, pi_frozen, batch):
        pred_one = make_nedo_fn(pi_frozen, pn, stats, bases, n_pol, n_tor, n_coils, n_modes, K=4)
        px, py, pz, pi = jax.vmap(pred_one)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor)

    @jax.jit
    def step2(pn, pi_frozen, o, b):
        (l, aux), g = jax.value_and_grad(loss2, has_aux=True)(pn, pi_frozen, b)
        u, o = opt2.update(g, o, pn)
        return optax.apply_updates(pn, u), o, l, aux

    for s in range(1, 8001):
        p_nedo, os2, l, aux = step2(p_nedo, p_init, os2, sample_batch())
        if s == 1 or s % 2000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"  S2 step {s:5d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    # Save weights & export ONNX
    p_init_cpu = jax.device_get(p_init)
    p_nedo_cpu = jax.device_get(p_nedo)
    with open(OUT_DIR / "step4_v3_weights.pkl", "wb") as f:
        pickle.dump({"p_init": p_init_cpu, "p_nedo": p_nedo_cpu, "stats": stats}, f)

    pred_cpu = make_nedo_fn(p_init_cpu, p_nedo_cpu, stats, bases, n_pol, n_tor, n_coils, n_modes, K=4)
    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        return pred_cpu(boundary_r_cos, boundary_z_sin, requirement_metrics)

    jax.config.update("jax_enable_x64", True)
    model_onnx = jax2onnx.to_onnx(
        onnx_fn,
        inputs=[
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        ],
        opset=20,
    )
    in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
    out_names = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]
    for i, nm in enumerate(in_names):
        old = model_onnx.graph.input[i].name
        model_onnx.graph.input[i].name = nm
        for node in model_onnx.graph.node:
            for k, inp in enumerate(node.input):
                if inp == old:
                    node.input[k] = nm
    for i, nm in enumerate(out_names):
        old = model_onnx.graph.output[i].name
        model_onnx.graph.output[i].name = nm
        for node in model_onnx.graph.node:
            for k, outp in enumerate(node.output):
                if outp == old:
                    node.output[k] = nm

    meta = model_onnx.metadata_props.add()
    meta.key = "supported_tracks"
    meta.value = "fixed_shape"

    out_path = OUT_DIR / "step4_v3_nedo_k4.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
