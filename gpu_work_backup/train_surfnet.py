import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import dense_physics_loss

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024.pkl", "rb") as f:
    ws_ref = pickle.load(f)
stats = ws_ref["stats"]

# Load wide_teacher (4,096) for parameterization-invariant Chamfer guidance!
dc = Path.home() / "coilstellaration-work" / "data_cache"
w0 = np.load(dc / "wide_teacher_w0.npz")
w1 = np.load(dc / "wide_teacher_w1.npz")
wt_brc = np.concatenate([w0["b_rcos"], w1["b_rcos"]], 0)
wt_bzs = np.concatenate([w0["b_zsin"], w1["b_zsin"]], 0)
wt_mr = np.concatenate([w0["mr"], w1["mr"]], 0)
wt_rq = np.concatenate([w0["reqs"], w1["reqs"]], 0)
wt_cx = np.concatenate([w0["cx"], w1["cx"]], 0)
wt_cy = np.concatenate([w0["cy"], w1["cy"]], 0)
wt_cz = np.concatenate([w0["cz"], w1["cz"]], 0)
wt_ci = np.concatenate([w0["ci"], w1["ci"]], 0)

# Precompute 12x12 half-period surface basis for SurfNet encoder
N_TH, N_ZE, NFP = 12, 12, 3
th = np.linspace(0.0, 2.0 * np.pi, N_TH, endpoint=False)
ze = np.linspace(0.0, np.pi / NFP, N_ZE, endpoint=True)
TH, ZE = np.meshgrid(th, ze, indexing="ij")
ms = np.arange(5)[:, None]
ns_s = np.arange(-4, 5)[None, :]
ang = ms[None, None] * TH[:, :, None, None] - ns_s[None, None] * (NFP * ZE[:, :, None, None])
CA = jnp.asarray(np.cos(ang).reshape(N_TH * N_ZE, -1), jnp.float32)
SA = jnp.asarray(np.sin(ang).reshape(N_TH * N_ZE, -1), jnp.float32)
DCA_TH = jnp.asarray((-ms[None, None] * np.sin(ang)).reshape(N_TH * N_ZE, -1), jnp.float32)
DCA_ZE = jnp.asarray((ns_s[None, None] * NFP * np.sin(ang)).reshape(N_TH * N_ZE, -1), jnp.float32)
DSA_TH = jnp.asarray((ms[None, None] * np.cos(ang)).reshape(N_TH * N_ZE, -1), jnp.float32)
DSA_ZE = jnp.asarray((-ns_s[None, None] * NFP * np.cos(ang)).reshape(N_TH * N_ZE, -1), jnp.float32)
CZ = jnp.asarray(np.cos(ZE).reshape(-1), jnp.float32)
SZ = jnp.asarray(np.sin(ZE).reshape(-1), jnp.float32)

B_ch = jnp.asarray(base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)[0], jnp.float32)

def init_surfnet(key):
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), dtype=jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), dtype=jnp.float32)}
    keys = jax.random.split(key, 12)
    pt_enc = [lin(keys[0], 6, 64), lin(keys[1], 64, 128)]
    # Global max+mean (256) + 4 toroidal-slice means (4*128=512? use 64-dim proj -> 256) + bn(90)+rn(4)+log_r(4) = 610
    slice_proj = lin(keys[2], 128, 64)
    in_dim = 90 + 4 + 4 + 256 + 256  # 610
    mlp = base.init_warmstart(keys[3], in_dim, 5, 15, h_init=1024, num_blocks=6)
    return {"pt_enc": pt_enc, "slice_proj": slice_proj, "mlp": mlp}

def forward_surfnet(p, st, b_rcos, b_zsin, reqs):
    R0 = jnp.abs(b_rcos[0, 4]) + 1e-6
    rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
    R_s, Z_s = CA @ rc_n, SA @ zs_n
    dR_th, dR_ze = DCA_TH @ rc_n, DCA_ZE @ rc_n
    dZ_th, dZ_ze = DSA_TH @ zs_n, DSA_ZE @ zs_n
    pts = jnp.stack([R_s * CZ, R_s * SZ, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * CZ, dR_th * SZ, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * CZ - R_s * SZ, dR_ze * SZ + R_s * CZ, dZ_ze], axis=-1)
    nv = jnp.cross(e_th, e_ze, axis=-1)
    nhat = nv / jnp.sqrt(jnp.sum(nv**2, axis=-1, keepdims=True) + 1e-12)

    pt_feat = jnp.concatenate([pts, nhat], axis=-1)  # (144, 6)
    h_pt = jax.nn.gelu(pt_feat @ p["pt_enc"][0]["w"] + p["pt_enc"][0]["b"])
    h_pt = jax.nn.gelu(h_pt @ p["pt_enc"][1]["w"] + p["pt_enc"][1]["b"])  # (144, 128)
    g_mean = jnp.mean(h_pt, axis=0)
    g_max = jnp.max(h_pt, axis=0)
    # 4 toroidal slices (12, 12, 128) -> mean over theta & 3 zeta slices -> (4, 128)
    h_slice = jnp.mean(h_pt.reshape(12, 4, 3, 128), axis=(0, 2))  # (4, 128)
    s_feat = (h_slice @ p["slice_proj"]["w"] + p["slice_proj"]["b"]).reshape(-1)  # (256,)

    bn = (jnp.concatenate([rc_n, zs_n]) - jnp.asarray(st["b_mean"])) / jnp.asarray(st["b_std"])
    rn = jnp.clip((reqs - jnp.asarray(st["r_mean"])) / jnp.asarray(st["r_std"]), -10.0, 10.0)
    log_r = (jnp.log(jnp.maximum(reqs, 1e-4)) - jnp.array([-0.5, -0.2, 1.2, -3.0], jnp.float32)) / jnp.array([0.5, 0.4, 0.4, 1.2], jnp.float32)
    x_in = jnp.concatenate([bn, rn, log_r, g_mean, g_max, s_feat])

    h = jax.nn.gelu(base.lin(p["mlp"]["in"], x_in))
    for blk in p["mlp"]["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.gelu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    out0 = base.lin(p["mlp"]["out"], h)
    c_modes = out0[:225].reshape(5, 3, 15) * jnp.asarray(st["c_std"]) + jnp.asarray(st["c_mean"])
    curr = out0[225:] * jnp.asarray(st["i_std"]) + jnp.asarray(st["i_mean"])
    return c_modes, curr, R0

def chamfer_loss(px, py, pz, pi, tx, ty, tz, ti, R0):
    # Parameterization-invariant point-cloud distance per coil!
    p_cm = jnp.stack([px, py, pz], axis=2) / R0[:, None, None, None]  # (B, 5, 3, 15)
    t_cm = jnp.stack([tx, ty, tz], axis=2) / R0[:, None, None, None]
    p_pts = jnp.einsum("bncm,mp->bnpc", p_cm, B_ch)  # (B, 5, 32, 3)
    t_pts = jnp.einsum("bncm,mp->bnpc", t_cm, B_ch)
    d2 = jnp.sum((p_pts[:, :, :, None, :] - t_pts[:, :, None, :, :])**2, axis=-1)  # (B, 5, 32, 32)
    ch = jnp.mean(jnp.min(d2, axis=-1)) + jnp.mean(jnp.min(d2, axis=-2))
    ci_l = jnp.mean(((pi - ti) / (1e5 * R0[:, None]))**2)
    return ch + 0.5 * ci_l

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0] - 256
    p = init_surfnet(jax.random.PRNGKey(2028))
    rng = np.random.default_rng(1234)
    B = 64

    def sample_batch():
        # Mix 50% random boundaries + wide reqs, 50% wide_teacher with Chamfer guidance
        idx = rng.integers(0, N, size=B // 2)
        widx = rng.integers(0, Nw, size=B // 2) + 256
        return {
            "b_rcos": jnp.asarray(np.concatenate([train["boundary_r_cos"][idx], wt_brc[widx]], 0)),
            "b_zsin": jnp.asarray(np.concatenate([train["boundary_z_sin"][idx], wt_bzs[widx]], 0)),
            "mr": jnp.asarray(np.concatenate([train["minor_radius"][idx], wt_mr[widx]], 0)),
            "reqs": jnp.asarray(np.concatenate([sample_wide_reqs(rng, B // 2), wt_rq[widx]], 0)),
            "t_cx": jnp.asarray(wt_cx[widx]), "t_cy": jnp.asarray(wt_cy[widx]),
            "t_cz": jnp.asarray(wt_cz[widx]), "t_ci": jnp.asarray(wt_ci[widx]),
        }

    val_b = {
        "b_rcos": jnp.asarray(wt_brc[:256]), "b_zsin": jnp.asarray(wt_bzs[:256]),
        "mr": jnp.asarray(wt_mr[:256]), "reqs": jnp.asarray(wt_rq[:256]),
        "t_cx": jnp.asarray(wt_cx[:256]), "t_cy": jnp.asarray(wt_cy[:256]),
        "t_cz": jnp.asarray(wt_cz[:256]), "t_ci": jnp.asarray(wt_ci[:256]),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 5e-4, 600, 20000, 1e-6), weight_decay=1e-4),
    )
    opt_s = opt.init(p)

    def loss_fn(params, batch, is_val=False):
        c_modes, curr, R0 = jax.vmap(lambda brc, bzs, rq: forward_surfnet(params, stats, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        px, py, pz = c_modes[:, :, 0, :] * R0[:, None, None], c_modes[:, :, 1, :] * R0[:, None, None], c_modes[:, :, 2, :] * R0[:, None, None]
        pi = curr * R0[:, None]
        l_phys, (sp, vfe, vcc, vcp, vcv) = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=20, n_ze=20)
        if is_val:
            return l_phys, (sp, vfe, vcc, vcp, vcv)
        h = B // 2
        l_ch = chamfer_loss(px[h:], py[h:], pz[h:], pi[h:], batch["t_cx"], batch["t_cy"], batch["t_cz"], batch["t_ci"], R0[h:])
        return l_phys + 2.0 * l_ch, (sp, vfe, vcc, vcp, vcv)

    @jax.jit
    def step(params, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(params, b, False)
        u, o = opt.update(g, o, params)
        return optax.apply_updates(params, u), o, l, aux

    @jax.jit
    def eval_val(params):
        return loss_fn(params, val_b, True)

    best_val = 1e9
    print("Training SurfNet (20,000 steps, B=64, Chamfer + dense physics)...")
    for s in range(1, 20001):
        p, opt_s, l, aux = step(p, opt_s, sample_batch())
        if s == 1 or s % 2000 == 0:
            vl, vaux = eval_val(p)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(p), "stats": stats}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
