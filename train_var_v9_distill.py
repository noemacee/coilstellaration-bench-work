import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from train_coil_equiv_var import N_MAX, forward_var
from train_coil_equiv_var_v6 import var_loss_v6

def main():
    t0 = time.time()
    d = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    dt1 = np.load(Path.home() / "coilstellaration-work/data_cache/var_lm_teacher_mt.npz")
    dt2 = np.load(Path.home() / "coilstellaration-work/data_cache/var_lm_teacher_v2.npz")
    tr = ~d["is_holdout"]

    n_val = 512
    # Use dt2 tail as val, concat dt1 + dt2_tr as teacher pool
    n2 = len(dt2["reqs"])
    tr2 = slice(0, n2 - n_val); va2 = slice(n2 - n_val, n2)

    brc = np.concatenate([d["boundary_r_cos"][tr], dt1["boundary_r_cos"], dt2["boundary_r_cos"][tr2]], axis=0)
    bzs = np.concatenate([d["boundary_z_sin"][tr], dt1["boundary_z_sin"], dt2["boundary_z_sin"][tr2]], axis=0)
    req = np.concatenate([d["reqs"][tr], dt1["reqs"], dt2["reqs"][tr2]], axis=0)
    nfp = np.concatenate([d["n_field_periods"][tr], dt1["n_field_periods"], dt2["n_field_periods"][tr2]], axis=0).astype(np.int32)
    nc  = np.concatenate([d["n_coils_per_half_period"][tr], dt1["n_coils_per_half_period"], dt2["n_coils_per_half_period"][tr2]], axis=0).astype(np.int32)
    tcx = np.concatenate([d["coil_x_n"][tr], dt1["coil_x_n"], dt2["coil_x_n"][tr2]], axis=0)
    tcy = np.concatenate([d["coil_y_n"][tr], dt1["coil_y_n"], dt2["coil_y_n"][tr2]], axis=0)
    tcz = np.concatenate([d["coil_z_n"][tr], dt1["coil_z_n"], dt2["coil_z_n"][tr2]], axis=0)
    tcu = np.concatenate([d["currents"][tr], dt1["currents"], dt2["currents"][tr2]], axis=0)
    n_orig = int(tr.sum())
    n_mt = len(dt1["reqs"]) + (n2 - n_val)

    va_brc = jnp.asarray(dt2["boundary_r_cos"][va2])
    va_bzs = jnp.asarray(dt2["boundary_z_sin"][va2])
    va_req = jnp.asarray(dt2["reqs"][va2])
    va_nfp = jnp.asarray(dt2["n_field_periods"][va2], jnp.int32)
    va_nc  = jnp.asarray(dt2["n_coils_per_half_period"][va2], jnp.int32)

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v8_distill_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    steps = 60000
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(1.5e-4, steps, alpha=0.02), weight_decay=1e-4))
    opt_state = opt.init(params)

    def loss_one(p, r, z, q, nf, nc_, yx, yy, yz, yu):
        cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
        phys_l, ok, fe = var_loss_v6(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        mf = mask_c.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mf), 1.0)
        mse_c = (jnp.sum(jnp.mean((cx - yx)**2, axis=-1) * mf) +
                 jnp.sum(jnp.mean((cy - yy)**2, axis=-1) * mf) +
                 jnp.sum(jnp.mean((cz - yz)**2, axis=-1) * mf)) / (3.0 * denom * R0 * R0)
        mse_i = jnp.sum(((cur - yu) / (1e5 * R0))**2 * mf) / denom
        return phys_l + 5.0 * mse_c + 1.0 * mse_i, ok, fe

    @jax.jit
    def step_fn(p, st, br, bz, bq, bnf, bnc, bx, by, bzz, bu):
        def bl(pp):
            ls, oks, fes = jax.vmap(lambda r, z, q, nf, nc_, x, y, zz, u: loss_one(pp, r, z, q, nf, nc_, x, y, zz, u))(br, bz, bq, bnf, bnc, bx, by, bzz, bu)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))
        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(p)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def vl_one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            return var_loss_v6(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        ls, oks, fes = jax.vmap(vl_one)(va_brc, va_bzs, va_req, va_nfp, va_nc)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(456)
    best_ok = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v9_distill_best.pkl"
    for s in range(1, steps + 1):
        i1 = rng.integers(0, n_orig, size=48)
        i2 = n_orig + rng.integers(0, n_mt, size=80)
        idx = np.concatenate([i1, i2])
        params, opt_state, l, (ok, fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]),
            jnp.asarray(nfp[idx]), jnp.asarray(nc[idx]),
            jnp.asarray(tcx[idx]), jnp.asarray(tcy[idx]), jnp.asarray(tcz[idx]), jnp.asarray(tcu[idx]),
        )
        if s == 1 or s % 1500 == 0 or s == steps:
            vl, vok, vfe = val_fn(params)
            if float(vok) > best_ok:
                best_ok = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": s, "val_strict": best_ok}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(ok):.3f} | mt_val_l={float(vl):.4f} mt_strict={float(vok):.3f} (best={best_ok:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
