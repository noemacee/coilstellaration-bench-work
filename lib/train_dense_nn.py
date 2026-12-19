import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs

# Load stats from p_init_phys_wide for input/output normalization
with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys_wide.pkl", "rb") as f:
    ws_ref = pickle.load(f)
stats = ws_ref["stats"]

def init_resmlp(key, in_dim, n_coils=5, n_modes=15, h=1024, num_blocks=6):
    return base.init_warmstart(key, in_dim, n_coils, n_modes, h_init=h, num_blocks=num_blocks)

def forward_dense(p_init, st, b_rcos, b_zsin, reqs, n_tor=9, n_coils=5, n_modes=15):
    R0 = jnp.abs(b_rcos[0, n_tor // 2]) + 1e-6
    bn = (jnp.concatenate([b_rcos / R0, b_zsin / R0], axis=-1).reshape(-1) - jnp.asarray(st["b_mean"])) / jnp.asarray(st["b_std"])
    rn = jnp.clip((reqs - jnp.asarray(st["r_mean"])) / jnp.asarray(st["r_std"]), -10.0, 10.0)
    log_r = (jnp.log(jnp.maximum(reqs, 1e-4)) - jnp.array([-0.5, -0.2, 1.2, -3.0], jnp.float32)) / jnp.array([0.5, 0.4, 0.4, 1.2], jnp.float32)
    x_in = jnp.concatenate([bn, rn, log_r])
    h = jax.nn.gelu(base.lin(p_init["in"], x_in))
    for blk in p_init["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    out0 = base.lin(p_init["out"], h)
    c_modes = out0[:n_coils * n_modes * 3].reshape(n_coils, 3, n_modes) * jnp.asarray(st["c_std"]) + jnp.asarray(st["c_mean"])
    curr = out0[n_coils * n_modes * 3:] * jnp.asarray(st["i_std"]) + jnp.asarray(st["i_mean"])
    return c_modes, curr, R0

def dense_physics_loss(b_rcos, b_zsin, mr, px, py, pz, pi, reqs, n_coil_pts=48, n_th=20, n_ze=20):
    import physics_loss as pl
    B, n_pol, n_tor = b_rcos.shape
    N_tor = (n_tor - 1) // 2
    nfp = 3

    # Surface (half period)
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

    # Coils
    n_modes = px.shape[2]
    n_max = (n_modes - 1) // 2
    t_c = jnp.linspace(0.0, 2.0 * jnp.pi, n_coil_pts, endpoint=False)
    dt = 2.0 * jnp.pi / n_coil_pts
    # Fourier basis: [1, cos(t)..cos(n_max t), sin(t)..sin(n_max t)]? Use pl._coil_pts_and_derivs!
    bases_c = base.precompute_bases(5, 9, n_modes=n_modes, n_pts=n_coil_pts, n_th=4, n_ze=4, nfp=3)
    Bc, dBc, d2Bc = jnp.asarray(bases_c[0], jnp.float32), jnp.asarray(bases_c[1], jnp.float32), jnp.asarray(bases_c[2], jnp.float32)
    cm = jnp.stack([px, py, pz], axis=2)  # (B, 5, 3, M)
    c_pts = jnp.einsum("bncm,mp->bnpc", cm, Bc)
    dc_dt = jnp.einsum("bncm,mp->bnpc", cm, dBc)
    d2c_dt2 = jnp.einsum("bncm,mp->bnpc", cm, d2Bc)

    # Symmetry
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

    # Curvature (dense over all P points)
    spd2 = jnp.sum(dc_dt**2, axis=-1) + 1e-8
    curv = jnp.sqrt(jnp.sum(jnp.cross(dc_dt, d2c_dt2, axis=-1)**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr[:, None, None]

    # CC distance (dense over all 5*P points)
    c_flat = c_pts.reshape(B, 5 * n_coil_pts, 3)
    a_flat = all_pts.reshape(B, 30 * n_coil_pts, 3)
    d2_cc = jnp.sum((c_flat[:, :, None, :] - a_flat[:, None, :, :])**2, axis=-1)
    mask = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[None, :, None, :, None] * 1e6, (B, 5, n_coil_pts, 30, n_coil_pts)).reshape(B, 5 * n_coil_pts, 30 * n_coil_pts)
    d_cc_pts = jnp.sqrt(jnp.min(d2_cc + mask, axis=-1) + 1e-10) / mr[:, None]

    # CP distance (dense over all S surface points)
    diff_cp = surf_pts[:, :, None, :] - a_flat[:, None, :, :]  # (B, S, 30P, 3)
    d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
    d_cp_pts = jnp.sqrt(jnp.min(d2_cp, axis=-1) + 1e-10) / mr[:, None]

    # Biot-Savart fe (dense over all S surface points)
    all_dl_f = all_dl.reshape(B, 30 * n_coil_pts, 3)
    all_I_f = jnp.repeat(all_I, n_coil_pts, axis=1)
    inv_r3 = jax.lax.rsqrt(d2_cp) / d2_cp
    cr = jnp.cross(all_dl_f[:, None, :, :], diff_cp, axis=-1)
    B_vec = jnp.sum(cr * (all_I_f[:, None, :] * inv_r3)[:, :, :, None], axis=2)
    B_mag = jnp.sqrt(jnp.sum(B_vec**2, axis=-1) + 1e-12)
    fe_pts = jnp.abs(jnp.sum(B_vec * surf_n, axis=-1)) / B_mag  # (B, S)

    req_cc, req_cp = jnp.maximum(reqs[:, 0], 1e-3), jnp.maximum(reqs[:, 1], 1e-3)
    req_cv, req_fe = jnp.maximum(reqs[:, 2], 1e-3), jnp.maximum(reqs[:, 3], 1e-3)

    # Dense per-point losses + max/min tail!
    v_fe_pts = jax.nn.relu((fe_pts - 0.75 * req_fe[:, None]) / req_fe[:, None])
    v_fe_max = jax.nn.relu((jnp.max(fe_pts, axis=-1) - req_fe) / req_fe + 0.03)
    v_cc_pts = jax.nn.relu((1.05 * req_cc[:, None] - d_cc_pts) / req_cc[:, None])
    v_cc_min = jax.nn.relu((req_cc - jnp.min(d_cc_pts, axis=-1)) / req_cc + 0.03)
    v_cp_pts = jax.nn.relu((1.05 * req_cp[:, None] - d_cp_pts) / req_cp[:, None])
    v_cp_min = jax.nn.relu((req_cp - jnp.min(d_cp_pts, axis=-1)) / req_cp + 0.03)
    v_cv_pts = jax.nn.relu((curv - 0.92 * req_cv[:, None, None]) / req_cv[:, None, None])
    v_cv_max = jax.nn.relu((jnp.max(curv, axis=(1, 2)) - req_cv) / req_cv + 0.03)

    # Also gentle arclength uniformity so coil modes stay smooth
    mean_spd = jnp.mean(jnp.sqrt(spd2), axis=-1, keepdims=True) + 1e-6
    l_arc = jnp.mean(((jnp.sqrt(spd2) - mean_spd) / mean_spd) ** 2)

    strict_pass = jnp.mean(
        (jnp.min(d_cc_pts, axis=-1) >= req_cc)
        & (jnp.min(d_cp_pts, axis=-1) >= req_cp)
        & (jnp.max(curv, axis=(1, 2)) <= req_cv)
        & (jnp.max(fe_pts, axis=-1) <= req_fe)
    )

    l = (
        6.0 * jnp.mean(jnp.log1p(v_fe_pts) + 0.5 * v_fe_pts**2) + 3.0 * jnp.mean(jnp.log1p(v_fe_max) + 0.5 * v_fe_max)
        + 4.0 * jnp.mean(v_cc_pts + v_cc_pts**2) + 2.0 * jnp.mean(jnp.log1p(v_cc_min) + v_cc_min)
        + 3.0 * jnp.mean(v_cp_pts + v_cp_pts**2) + 1.5 * jnp.mean(jnp.log1p(v_cp_min) + v_cp_min)
        + 3.0 * jnp.mean(v_cv_pts + v_cv_pts**2) + 1.5 * jnp.mean(jnp.log1p(v_cv_max) + v_cv_max)
        + 0.2 * l_arc
    )
    return l, (strict_pass, jnp.mean(v_fe_max), jnp.mean(v_cc_min), jnp.mean(v_cp_min), jnp.mean(v_cv_max))

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    in_dim = train["boundary_r_cos"].shape[1] * train["boundary_r_cos"].shape[2] * 2 + 8
    p_init = init_resmlp(jax.random.PRNGKey(42), in_dim, 5, 15, h=1024, num_blocks=6)
    rng = np.random.default_rng(2027)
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
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 5e-4, 500, 12000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(p_init)

    def loss_fn(pi_p, batch):
        c_modes, curr, R0 = jax.vmap(lambda brc, bzs, rq: forward_dense(pi_p, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return dense_physics_loss(
            batch["b_rcos"], batch["b_zsin"], batch["mr"],
            c_modes[:, :, 0, :] * R0[:, None, None],
            c_modes[:, :, 1, :] * R0[:, None, None],
            c_modes[:, :, 2, :] * R0[:, None, None],
            curr * R0[:, None], batch["reqs"],
        )

    @jax.jit
    def step(p, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(p, b)
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, l, aux

    @jax.jit
    def eval_val(p):
        return loss_fn(p, val_b)

    best_val = 1e9
    print("Training 1024x6 dense-physics ResMLP with log(reqs) (12,000 steps, B=64)...")
    for s in range(1, 12001):
        p_init, opt_s, l, aux = step(p_init, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(p_init)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "wb") as f:
                    pickle.dump({"p_init": jax.device_get(p_init), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
