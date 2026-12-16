import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
from train_coil_equiv_var import forward_var
from train_coil_equiv_var_v2 import var_loss_v2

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

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v2_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    steps = 100000
    sched = optax.cosine_decay_schedule(2e-4, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def batch_loss(p, b_r, b_z, b_q, b_nf, b_nc):
        def one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            return var_loss_v2(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        ls, oks, fes = jax.vmap(one)(b_r, b_z, b_q, b_nf, b_nc)
        return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))

    @jax.jit
    def step_fn(p, st, b_r, b_z, b_q, b_nf, b_nc):
        (l, aux), grads = jax.value_and_grad(batch_loss, has_aux=True)(p, b_r, b_z, b_q, b_nf, b_nc)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            return var_loss_v2(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        ls, oks, fes = jax.vmap(one)(va_brc, va_bzs, va_req, va_nfp, va_nc)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(2)
    bs = 512
    best_strict = float(ckpt.get("val_strict", 0.38))
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v3_best.pkl"
    for s in range(1, steps + 1):
        idx = rng.integers(0, N_tot, size=bs)
        q_b = req[idx].copy()
        j_mask = rng.random(bs) < 0.25
        if j_mask.any():
            m = j_mask.sum()
            q_b[j_mask, 0] = rng.uniform(0.3, 1.3, size=m).astype(np.float32)
            q_b[j_mask, 1] = rng.uniform(0.4, 1.2, size=m).astype(np.float32)
            q_b[j_mask, 2] = rng.uniform(1.8, 5.5, size=m).astype(np.float32)
            q_b[j_mask, 3] = np.exp(rng.uniform(np.log(0.012), np.log(0.35), size=m)).astype(np.float32)
        params, opt_state, l, (tr_ok, tr_fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(q_b),
            jnp.asarray(nfp[idx]), jnp.asarray(nc[idx]),
        )
        if s == 1 or s % 2000 == 0:
            vl, vok, vfe = val_fn(params)
            if float(vok) > best_strict:
                best_strict = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": s, "val_strict": best_strict}, f)
            print(f"step {s:6d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(tr_ok):.3f} | val_l={float(vl):.4f} strict={float(vok):.3f} (best={best_strict:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
