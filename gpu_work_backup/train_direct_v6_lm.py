import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
import train_direct_v5 as dv5
dv5.MODE = "warm"
forward_direct_blend = dv5.forward_v5

# Non-aliasing point-to-segment + bounded tight loss so loose/medium are not drowned out
def physics_loss_v4(b_rcos, b_zsin, mr, px, py, pz, pi, reqs, n_coil_pts=96, n_th=24, n_ze=24):
    B, n_pol, n_tor = b_rcos.shape
    N_tor = (n_tor - 1) // 2
    nfp = 3

    th = jnp.linspace(0.0, 2.0 * jnp.pi, n_th, endpoint=False)
    ze = jnp.linspace(0.0, jnp.pi / nfp, n_ze, endpoint=True)
    TH, ZE = jnp.meshgrid(th, ze, indexing="ij")
    ms = jnp.arange(n_pol)[:, None]
    ns_s = jnp.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a, sin_a = jnp.cos(ang), jnp.sin(ang)
    R_s = jnp.einsum("bmn,ijmn->bij", b_rcos, cos_a)
    Z_s = jnp.einsum("bmn,ijmn->bij", b_zsin, sin_a)
    dR_th = jnp.einsum("bmn,ijmn->bij", b_rcos, -ms[None, None] * sin_a)
    dR_ze = jnp.einsum("bmn,ijmn->bij", b_rcos, ns_s[None, None] * nfp * sin_a)
    dZ_th = jnp.einsum("bmn,ijmn->bij", b_zsin, ms[None, None] * cos_a)
    dZ_ze = jnp.einsum("bmn,ijmn->bij", b_zsin, -ns_s[None, None] * nfp * cos_a)
    cos_z, sin_z = jnp.cos(ZE)[None], jnp.sin(ZE)[None]
    surf_pts = jnp.stack([R_s * cos_z, R_s * sin_z, Z_s], axis=-1).reshape(B, n_th * n_ze, 3)
    e_th = jnp.stack([dR_th * cos_z, dR_th * sin_z, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * cos_z - R_s * sin_z, dR_ze * sin_z + R_s * cos_z, dZ_ze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1).reshape(B, n_th * n_ze, 3)
    surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)

    n_modes = px.shape[2]
    dt = 2.0 * np.pi / n_coil_pts
    bases_c = base.precompute_bases(5, 9, n_modes=n_modes, n_pts=n_coil_pts, n_th=4, n_ze=4, nfp=3)
    Bc, dBc, d2Bc = jnp.asarray(bases_c[0], jnp.float32), jnp.asarray(bases_c[1], jnp.float32), jnp.asarray(bases_c[2], jnp.float32)
    cm = jnp.stack([px, py, pz], axis=2)
    c_pts = jnp.einsum("bncm,mp->bnpc", cm, Bc)
    dc_dt = jnp.einsum("bncm,mp->bnpc", cm, dBc)
    d2c_dt2 = jnp.einsum("bncm,mp->bnpc", cm, d2Bc)

    R_list, s_list = [], []
    for k in range(nfp):
        a = 2.0 * np.pi * k / nfp
        ca, sa = np.cos(a), np.sin(a)
        R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
        s_list.append(1.0)
        R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
        s_list.append(-1.0)
    R_mats = jnp.asarray(np.stack(R_list, 0), jnp.float32)
    s_signs = jnp.asarray(np.array(s_list, np.float32), jnp.float32)
    all_pts = jnp.einsum("kdc,bnpc->bknpd", R_mats, c_pts).reshape(B, 30, n_coil_pts, 3)
    all_dl = jnp.einsum("kdc,bnpc->bknpd", R_mats, dc_dt * dt).reshape(B, 30, n_coil_pts, 3)
    all_I = (s_signs[None, :, None] * pi[:, None, :]).reshape(B, 30)

    spd2 = jnp.sum(dc_dt**2, axis=-1) + 1e-8
    curv = jnp.sqrt(jnp.sum(jnp.cross(dc_dt, d2c_dt2, axis=-1)**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr[:, None, None]

    # Point-to-segment CC distance (catches curve crossings between grid points!)
    c_flat = c_pts.reshape(B, 5 * n_coil_pts, 3)
    a_flat = all_pts.reshape(B, 30 * n_coil_pts, 3)
    a_next = jnp.roll(all_pts, -1, axis=2).reshape(B, 30 * n_coil_pts, 3)
    ab = a_next - a_flat
    ab2 = jnp.sum(ab * ab, axis=-1) + 1e-10
    d2_pt = jnp.sum((c_flat[:, :, None, :] - a_flat[:, None, :, :])**2, axis=-1)
    mask = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[None, :, None, :, None] * 1e6, (B, 5, n_coil_pts, 30, n_coil_pts)).reshape(B, 5 * n_coil_pts, 30 * n_coil_pts)
    idx_min = jax.lax.stop_gradient(jnp.argmin(d2_pt + mask, axis=-1))
    a_sel = jnp.take_along_axis(a_flat, idx_min[:, :, None], axis=1)
    ab_sel = jnp.take_along_axis(ab, idx_min[:, :, None], axis=1)
    ab2_sel = jnp.take_along_axis(ab2, idx_min, axis=1)
    t_seg = jnp.clip(jnp.sum((c_flat - a_sel) * ab_sel, axis=-1) / ab2_sel, 0.0, 1.0)
    d_cc_pts = jnp.sqrt(jnp.sum((c_flat - (a_sel + t_seg[:, :, None] * ab_sel))**2, axis=-1) + 1e-10) / mr[:, None]

    diff_cp = surf_pts[:, :, None, :] - a_flat[:, None, :, :]
    d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
    d_cp_pts = jnp.sqrt(jnp.min(d2_cp, axis=-1) + 1e-10) / mr[:, None]

    all_dl_f = all_dl.reshape(B, 30 * n_coil_pts, 3)
    all_I_f = jnp.repeat(all_I, n_coil_pts, axis=1)
    inv_r3 = jax.lax.rsqrt(d2_cp) / d2_cp
    cr = jnp.cross(all_dl_f[:, None, :, :], diff_cp, axis=-1)
    B_vec = jnp.sum(cr * (all_I_f[:, None, :] * inv_r3)[:, :, :, None], axis=2)
    B_mag = jnp.sqrt(jnp.sum(B_vec**2, axis=-1) + 1e-12)
    fe_pts = jnp.abs(jnp.sum(B_vec * surf_n, axis=-1)) / B_mag

    req_cc, req_cp = jnp.maximum(reqs[:, 0], 1e-3), jnp.maximum(reqs[:, 1], 1e-3)
    req_cv, req_fe = jnp.maximum(reqs[:, 2], 1e-3), jnp.maximum(reqs[:, 3], 1e-3)

    v_fe_pts = jax.nn.relu((fe_pts - 0.80 * req_fe[:, None]) / req_fe[:, None])
    v_fe_max = jax.nn.relu((jnp.max(fe_pts, axis=-1) - req_fe) / req_fe + 0.03)
    v_cc_pts = jax.nn.relu((1.02 * req_cc[:, None] - d_cc_pts) / req_cc[:, None])
    v_cc_min = jax.nn.relu((req_cc - jnp.min(d_cc_pts, axis=-1)) / req_cc + 0.03)
    v_cp_pts = jax.nn.relu((1.02 * req_cp[:, None] - d_cp_pts) / req_cp[:, None])
    v_cp_min = jax.nn.relu((req_cp - jnp.min(d_cp_pts, axis=-1)) / req_cp + 0.03)
    v_cv_pts = jax.nn.relu((curv - 0.92 * req_cv[:, None, None]) / req_cv[:, None, None])
    v_cv_max = jax.nn.relu((jnp.max(curv, axis=(1, 2)) - req_cv) / req_cv + 0.03)

    huber_fe_pts = jnp.where(v_fe_pts < 1.5, 0.5 * v_fe_pts**2, 1.5 * (v_fe_pts - 0.75))
    huber_fe_max = jnp.where(v_fe_max < 1.5, v_fe_max, 1.5 + jnp.log1p(v_fe_max - 1.5))

    mean_spd = jnp.mean(jnp.sqrt(spd2), axis=-1, keepdims=True) + 1e-6
    l_arc = jnp.mean(((jnp.sqrt(spd2) - mean_spd) / mean_spd) ** 2)

    strict_pass = jnp.mean(
        (jnp.min(d_cc_pts, axis=-1) >= req_cc)
        & (jnp.min(d_cp_pts, axis=-1) >= req_cp)
        & (jnp.max(curv, axis=(1, 2)) <= req_cv)
        & (jnp.max(fe_pts, axis=-1) <= req_fe)
    )

    w_s = jnp.where(req_fe >= 0.022, 1.0, 0.05)
    l = (
        12.0 * jnp.mean(w_s[:, None] * (jnp.log1p(v_fe_pts) + huber_fe_pts)) + 8.0 * jnp.mean(w_s * huber_fe_max)
        + 4.0 * jnp.mean(v_cc_pts + v_cc_pts**2) + 2.0 * jnp.mean(jnp.log1p(v_cc_min) + v_cc_min)
        + 3.0 * jnp.mean(v_cp_pts + v_cp_pts**2) + 1.5 * jnp.mean(jnp.log1p(v_cp_min) + v_cp_min)
        + 3.0 * jnp.mean(v_cv_pts + v_cv_pts**2) + 1.5 * jnp.mean(jnp.log1p(v_cv_max) + v_cv_max)
        + 0.05 * l_arc
    )
    return l, (strict_pass, jnp.mean(v_fe_max), jnp.mean(v_cc_min), jnp.mean(v_cp_min), jnp.mean(v_cv_max))

def main():
    t0 = time.time()
    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N = tr_brc.shape[0]

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v5_warm_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])

    rng = np.random.default_rng(1111)
    B = 128

    def sample_batch():
        i1 = rng.integers(0, N, size=B)
        i2 = rng.integers(0, N, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B) < 0.45, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]; bzs[:, 1:, :] *= fat[:, None, None]; mr *= fat
        return {"b_rcos": jnp.asarray(brc), "b_zsin": jnp.asarray(bzs), "mr": jnp.asarray(mr), "reqs": jnp.asarray(sample_wide_reqs(rng, B))}

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:256]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:256]),
        "mr": jnp.asarray(val["minor_radius"][:256]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 256)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(1.2e-4, 30000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: forward_direct_blend(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return physics_loss_v4(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=96, n_th=24, n_ze=24)

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_lm_best.pkl"
    print("Training direct_v6_lm (loose+medium 20x weighted) (v5_warm + fe_weight=10 + margin=1.02 + fat_aug) (warm-started direct_v2 + point-to-seg CC + Huber FE, 40k steps)...", flush=True)
    for s in range(1, 30001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(out_ckpt, "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f}, f)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            print(f"  step {s:5d} ({time.time()-t0:6.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
