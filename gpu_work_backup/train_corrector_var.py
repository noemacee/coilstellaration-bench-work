import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from train_coil_equiv_var import N_MAX, S_MAX, make_var_tokens, forward_var, spec_scale
from train_coil_equiv_var_v5 import cos_s24, sin_s24, dcos_dth24, dcos_dnze24, dsin_dth24, dsin_dnze24, vs_flat24, B_bs32, dB_bs32, dt_bs32
from train_coil_equiv_var_v6 import var_loss_v6
from train_coil_equiv_var_v4 import dB_cv, d2B_cv, B_cc

# Compute compact per-coil physics gradient & slack features for arbitrary (nfp, ncoils)
def diag_var(cm, ci, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0):
    def loss_of_coil(cm_in, ci_in):
        cx, cy, cz = cm_in[:, 0, :] * R0, cm_in[:, 1, :] * R0, cm_in[:, 2, :] * R0
        cur = ci_in * 1e5 * R0
        l, _, fe = var_loss_v6(cx, cy, cz, cur, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0)
        return l, fe
    (l_val, fe_val), (gcm, gci) = jax.value_and_grad(loss_of_coil, argnums=(0, 1), has_aux=True)(cm, ci)
    # Clip & normalize gradients for stability
    g_raw = jnp.concatenate([gcm.reshape(N_MAX, 45), gci[:, None]], axis=1)  # (N_MAX, 46)
    g_norm = jnp.sqrt(jnp.sum(g_raw * g_raw, axis=-1, keepdims=True) + 1e-8)
    g_feat = g_raw / (1.0 + g_norm)
    scalar_feat = jnp.broadcast_to(jnp.array([jnp.log1p(l_val), fe_val / reqs[3]], jnp.float32)[None, :], (N_MAX, 2))
    return g_feat, scalar_feat

def init_corr_var(key, tok_dim=249, h=384):
    in_dim = tok_dim + 46 + 46 + 2  # toks(249) + y(46) + g_feat(46) + scalar(2) = 343
    keys = jax.random.split(key, 10)
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    blocks = []
    for i in range(3):
        w1 = jax.random.normal(keys[1+2*i], (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(keys[2+2*i], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        blocks.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    wq = jax.random.normal(keys[7], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wk = jax.random.normal(keys[8], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
    wv = jax.random.normal(keys[9], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
    w_out = jnp.zeros((h, 46), jnp.float32)
    return {"in": (w0, jnp.zeros(h, jnp.float32)), "blocks": blocks, "attn": (wq, wk, wv), "out": (w_out, jnp.zeros(46, jnp.float32))}

def apply_corr_var(p, toks, cm, ci, g_feat, sc_feat, mask_c):
    y = jnp.concatenate([cm.reshape(N_MAX, 45), ci[:, None]], axis=1)
    x = jnp.concatenate([toks, y, g_feat, sc_feat], axis=1)
    wi, bi = p["in"]
    h = jax.nn.silu(x @ wi + bi)
    for w1, b1, w2, b2 in p["blocks"]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    wq, wk, wv = p["attn"]
    q = (h @ wq).reshape(N_MAX, 4, 96).transpose(1, 0, 2)
    k = (h @ wk).reshape(N_MAX, 4, 96).transpose(1, 0, 2)
    v = (h @ wv).reshape(N_MAX, 4, 96).transpose(1, 0, 2)
    logits = jnp.where(mask_c[None, None, :], jnp.matmul(q, k.transpose(0, 2, 1)) / jnp.sqrt(96.0), -1e9)
    h = h + jnp.matmul(jax.nn.softmax(logits, axis=-1), v).transpose(1, 0, 2).reshape(N_MAX, 384)
    wo, bo = p["out"]
    dy = (h @ wo + bo) * spec_scale[None, :] * 0.5
    y_new = y + dy
    return y_new[:, :45].reshape(N_MAX, 3, 15), y_new[:, 45]

def main():
    t0 = time.time()
    dv = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    df = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_shape_train.npz")
    tr_v, ho_v = ~dv["is_holdout"], dv["is_holdout"]
    tr_f = ~df["is_holdout"]
    brc = np.concatenate([dv["boundary_r_cos"][tr_v], df["boundary_r_cos"][tr_f]], axis=0)
    bzs = np.concatenate([dv["boundary_z_sin"][tr_v], df["boundary_z_sin"][tr_f]], axis=0)
    req = np.concatenate([dv["reqs"][tr_v], df["reqs"][tr_f]], axis=0)
    nfp = np.concatenate([dv["n_field_periods"][tr_v], np.full(int(tr_f.sum()), 3, np.int32)], axis=0)
    nc = np.concatenate([dv["n_coils_per_half_period"][tr_v], np.full(int(tr_f.sum()), 5, np.int32)], axis=0)
    N_tot = len(brc)

    va_brc = jnp.asarray(dv["boundary_r_cos"][ho_v][:512])
    va_bzs = jnp.asarray(dv["boundary_z_sin"][ho_v][:512])
    va_req = jnp.asarray(dv["reqs"][ho_v][:512])
    va_nfp = jnp.asarray(dv["n_field_periods"][ho_v][:512])
    va_nc = jnp.asarray(dv["n_coils_per_half_period"][ho_v][:512])

    base_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32),
        pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v6_best.pkl", "rb"))["params"])
    corr_p = init_corr_var(jax.random.PRNGKey(7))
    steps = 40000
    sched = optax.cosine_decay_schedule(3e-4, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(corr_p)

    def one_sample(cp, r, z, q, nf, nc_):
        toks, _, _, _, _, _ = make_var_tokens(r, z, q, nf, nc_)
        cx, cy, cz, cur, mask_c, mr_unit, R0 = jax.lax.stop_gradient(forward_var(base_p, r, z, q, nf, nc_))
        cm = jnp.stack([cx, cy, cz], axis=1) / R0
        ci = cur / (1e5 * R0)
        l_tot = jnp.float32(0.0)
        for _ in range(2):
            gf, sf = diag_var(cm, ci, r, z, q, nf, nc_, mask_c, mr_unit, R0)
            cm, ci = apply_corr_var(cp, toks, cm, ci, gf, sf, mask_c)
            l_step, ok, fe = var_loss_v6(cm[:,0,:]*R0, cm[:,1,:]*R0, cm[:,2,:]*R0, ci*1e5*R0, r, z, q, nf, nc_, mask_c, mr_unit, R0)
            l_tot = l_tot + l_step
        return l_step + 0.25 * l_tot, ok, fe

    @jax.jit
    def step_fn(cp, st, b_r, b_z, b_q, b_nf, b_nc):
        def bl(p):
            ls, oks, fes = jax.vmap(lambda r, z, q, nf, nc_: one_sample(p, r, z, q, nf, nc_))(b_r, b_z, b_q, b_nf, b_nc)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))
        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(cp)
        ups, st = opt.update(grads, st, cp)
        return optax.apply_updates(cp, ups), st, l, aux

    @jax.jit
    def val_fn(cp):
        ls, oks, fes = jax.vmap(lambda r, z, q, nf, nc_: one_sample(cp, r, z, q, nf, nc_))(va_brc, va_bzs, va_req, va_nfp, va_nc)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(11)
    bs = 128
    best_strict = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/corrector_var_best.pkl"
    for s in range(1, steps + 1):
        idx = rng.integers(0, N_tot, size=bs)
        corr_p, opt_state, l, (tr_ok, tr_fe) = step_fn(
            corr_p, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]),
            jnp.asarray(nfp[idx]), jnp.asarray(nc[idx]),
        )
        if s == 1 or s % 1500 == 0:
            vl, vok, vfe = val_fn(corr_p)
            if float(vok) > best_strict:
                best_strict = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, corr_p), "step": s, "val_strict": best_strict}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(tr_ok):.3f} | val_l={float(vl):.4f} strict={float(vok):.3f} (best={best_strict:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
