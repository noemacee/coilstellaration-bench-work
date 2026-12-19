import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

from train_coil_equiv_v9 import forward_v9
from train_coil_equiv_var import N_MAX, make_var_tokens
from train_coil_equiv_var_v6 import var_loss_v6

def main():
    t0 = time.time()
    d = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_shape_train.npz")
    dt = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_lm_teacher_mt.npz")
    tr, ho = ~d["is_holdout"], d["is_holdout"]

    # Split teacher 90/10 train/val
    n_t = len(dt["reqs"])
    n_val_t = 512
    tr_t = slice(0, n_t - n_val_t)
    va_t = slice(n_t - n_val_t, n_t)

    brc = np.concatenate([d["boundary_r_cos"][tr], dt["boundary_r_cos"][tr_t]], axis=0)
    bzs = np.concatenate([d["boundary_z_sin"][tr], dt["boundary_z_sin"][tr_t]], axis=0)
    req = np.concatenate([d["reqs"][tr], dt["reqs"][tr_t]], axis=0)
    tcx = np.concatenate([d["coil_x_n"][tr], dt["coil_x_n"][tr_t]], axis=0)
    tcy = np.concatenate([d["coil_y_n"][tr], dt["coil_y_n"][tr_t]], axis=0)
    tcz = np.concatenate([d["coil_z_n"][tr], dt["coil_z_n"][tr_t]], axis=0)
    tcu = np.concatenate([d["currents"][tr], dt["currents"][tr_t]], axis=0)
    n_orig = int(tr.sum())
    n_mt = int(n_t - n_val_t)

    va_brc = jnp.asarray(dt["boundary_r_cos"][va_t])
    va_bzs = jnp.asarray(dt["boundary_z_sin"][va_t])
    va_req = jnp.asarray(dt["reqs"][va_t])

    ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    steps = 30000
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(optax.cosine_decay_schedule(2.5e-4, steps, alpha=0.02), weight_decay=1e-4))
    opt_state = opt.init(params)
    mask5 = jnp.arange(N_MAX) < 5

    def loss_one(p, r, z, q, yx, yy, yz, yu):
        cx, cy, cz, cur = forward_v9(p, r, z, q)
        _, _, _, R0, mr_unit, _ = make_var_tokens(r, z, q, jnp.int32(3), jnp.int32(5))
        cx8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cx)
        cy8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cy)
        cz8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cz)
        cu8 = jnp.zeros((N_MAX,), jnp.float32).at[:5].set(cur)
        phys_l, ok, fe = var_loss_v6(cx8, cy8, cz8, cu8, r, z, q, jnp.int32(3), jnp.int32(5), mask5, mr_unit, R0)
        mse_c = (jnp.mean((cx - yx)**2) + jnp.mean((cy - yy)**2) + jnp.mean((cz - yz)**2)) / (R0 * R0)
        mse_i = jnp.mean(((cur - yu) / (1e5 * R0))**2)
        return phys_l + 5.0 * mse_c + 1.0 * mse_i, ok, fe

    @jax.jit
    def step_fn(p, st, br, bz, bq, bx, by, bzz, bu):
        def bl(pp):
            ls, oks, fes = jax.vmap(lambda r, z, q, x, y, zz, u: loss_one(pp, r, z, q, x, y, zz, u))(br, bz, bq, bx, by, bzz, bu)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))
        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(p)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def vl_one(r, z, q):
            cx, cy, cz, cur = forward_v9(p, r, z, q)
            _, _, _, R0, mr_unit, _ = make_var_tokens(r, z, q, jnp.int32(3), jnp.int32(5))
            cx8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cx)
            cy8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cy)
            cz8 = jnp.zeros((N_MAX, 15), jnp.float32).at[:5].set(cz)
            cu8 = jnp.zeros((N_MAX,), jnp.float32).at[:5].set(cur)
            return var_loss_v6(cx8, cy8, cz8, cu8, r, z, q, jnp.int32(3), jnp.int32(5), mask5, mr_unit, R0)
        ls, oks, fes = jax.vmap(vl_one)(va_brc, va_bzs, va_req)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(77)
    best_ok = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v22_distill_best.pkl"
    for s in range(1, steps + 1):
        # Balanced 50% original (loose) + 50% LM-teacher (medium/tight)
        i1 = rng.integers(0, n_orig, size=64)
        i2 = n_orig + rng.integers(0, n_mt, size=64)
        idx = np.concatenate([i1, i2])
        params, opt_state, l, (ok, fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]),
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
