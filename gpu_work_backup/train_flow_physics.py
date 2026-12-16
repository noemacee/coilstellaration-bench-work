import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from smooth_eqI_mod import smooth_offset_init
from train_direct_v4 import physics_loss_v4, sample_wide_reqs
from train_flow_seed import make_cond, forward_vel, sample_euler

def main():
    t0 = time.time()
    ckpt_path = Path.home() / "coilstellaration-work" / "checkpoints" / "flow_seed_best.pkl"
    ckpt = pickle.load(open(ckpt_path, "rb"))
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    dx_std_np = np.asarray(ckpt["dx_std"], dtype=np.float32)
    dx_std = jnp.asarray(dx_std_np)
    print(f"Loaded {ckpt_path} (step={ckpt['step']}, strict={ckpt['strict']:.4f})", flush=True)

    d = np.load(Path.home() / "coilstellaration-work" / "lm_teacher_25k.npz")
    t_brc, t_bzs, t_mr, t_reqs = d["boundary_r_cos"], d["boundary_z_sin"], d["minor_radius"], d["reqs"]
    cx, cy, cz, ci = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
    N_t = t_brc.shape[0] - 512

    @jax.jit
    def compute_dx1(b_rc, b_zs, rq, x, y, z, cur):
        def one(rc, zs, q, xi, yi, zi, c):
            R0 = jnp.maximum(jnp.abs(rc[0, 4]), 0.1)
            cm0, cur0, _, _, _ = smooth_offset_init(rc, zs, q, d_mult=1.20)
            x0_base = jnp.concatenate([cm0.reshape(225), cur0 / 1e5])
            cm_n = jnp.stack([xi, yi, zi], axis=1) / R0
            x1 = jnp.concatenate([cm_n.reshape(225), c / (1e5 * R0)])
            return (x1 - x0_base) / dx_std
        return jax.vmap(one)(b_rc, b_zs, rq, x, y, z, cur)

    dx1_list = []
    for i in range(0, N_t, 1024):
        s = slice(i, min(i + 1024, N_t))
        dx1_list.append(np.array(compute_dx1(
            jnp.asarray(t_brc[s]), jnp.asarray(t_bzs[s]), jnp.asarray(t_reqs[s]),
            jnp.asarray(cx[s]), jnp.asarray(cy[s]), jnp.asarray(cz[s]), jnp.asarray(ci[s])
        )))
    t_dx1n = np.concatenate(dx1_list, 0).astype(np.float32)

    train, val = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N_b = tr_brc.shape[0]

    rng = np.random.default_rng(31415)
    B_half = 32

    def sample_batch():
        it = rng.integers(0, N_t, size=B_half)
        i1 = rng.integers(0, N_b, size=B_half)
        i2 = rng.integers(0, N_b, size=B_half)
        alpha = rng.uniform(0.0, 1.0, size=(B_half, 1, 1)).astype(np.float32)
        mask = (rng.random(B_half) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc_b = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs_b = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr_b = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B_half) < 0.45, rng.uniform(1.0, 1.45, size=B_half), 1.0).astype(np.float32)
        brc_b[:, 1:, :] *= fat[:, None, None]
        bzs_b[:, 1:, :] *= fat[:, None, None]
        mr_b *= fat
        req_b = sample_wide_reqs(rng, B_half)

        return {
            "t_brc": jnp.asarray(t_brc[it]),
            "t_bzs": jnp.asarray(t_bzs[it]),
            "t_mr": jnp.asarray(t_mr[it]),
            "t_reqs": jnp.asarray(t_reqs[it]),
            "t_dx1n": jnp.asarray(t_dx1n[it]),
            "t_fm_t": jnp.asarray(rng.uniform(0.0, 1.0, size=(B_half,)).astype(np.float32)),
            "b_brc": jnp.asarray(brc_b),
            "b_bzs": jnp.asarray(bzs_b),
            "b_mr": jnp.asarray(mr_b),
            "b_reqs": jnp.asarray(req_b),
            "z": jnp.asarray(rng.standard_normal((2 * B_half, 230), dtype=np.float32)),
        }

    val_rng = np.random.default_rng(777)
    val_brc = jnp.asarray(val["boundary_r_cos"][:256])
    val_bzs = jnp.asarray(val["boundary_z_sin"][:256])
    val_mr = jnp.asarray(val["minor_radius"][:256])
    val_reqs = jnp.asarray(sample_wide_reqs(val_rng, 256))
    z_bank = jnp.asarray(np.random.default_rng(123).standard_normal((8, 230), dtype=np.float32))

    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.cosine_decay_schedule(2e-4, 15000, alpha=0.02), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, b):
        all_brc = jnp.concatenate([b["t_brc"], b["b_brc"]], axis=0)
        all_bzs = jnp.concatenate([b["t_bzs"], b["b_bzs"]], axis=0)
        all_mr = jnp.concatenate([b["t_mr"], b["b_mr"]], axis=0)
        all_reqs = jnp.concatenate([b["t_reqs"], b["b_reqs"]], axis=0)

        px, py, pz, pi = jax.vmap(
            lambda rc, zs, q, z: sample_euler(pr, rc, zs, q, z, dx_std, 4)
        )(all_brc, all_bzs, all_reqs, b["z"])
        phys_l, aux = physics_loss_v4(
            all_brc, all_bzs, all_mr, px, py, pz, pi, all_reqs,
            n_coil_pts=96, n_th=24, n_ze=24
        )

        def fm_one(rc, zs, q, dx1n, z, t):
            cond, _ = make_cond(rc, zs, q)
            xt = (1.0 - t) * z + t * dx1n
            vp = forward_vel(pr, xt, t, cond)
            return jnp.mean((vp - (dx1n - z)) ** 2)

        fm_l = jnp.mean(jax.vmap(fm_one)(
            b["t_brc"], b["t_bzs"], b["t_reqs"], b["t_dx1n"], b["z"][:B_half], b["t_fm_t"]
        ))
        return phys_l + 0.1 * fm_l, (phys_l, fm_l, aux)

    @jax.jit
    def step(pr, o, b):
        (l, extra), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, extra

    @jax.jit
    def eval_best_of_k(pr):
        def eval_one_z(z_vec):
            z_b = jnp.broadcast_to(z_vec[None, :], (256, 230))
            px, py, pz, pi = jax.vmap(
                lambda rc, zs, q, z: sample_euler(pr, rc, zs, q, z, dx_std, 4)
            )(val_brc, val_bzs, val_reqs, z_b)
            def per_sample(rc, zs, m, x, y, zc, c, q):
                pl, (sp, vfe, vcc, vcp, vcv) = physics_loss_v4(
                    rc[None], zs[None], m[None], x[None], y[None], zc[None], c[None], q[None],
                    n_coil_pts=96, n_th=24, n_ze=24
                )
                return pl, sp, vfe, vcc, vcp, vcv
            return jax.vmap(per_sample)(val_brc, val_bzs, val_mr, px, py, pz, pi, val_reqs)

        pls, sps, vfes, vccs, vcps, vcvs = jax.vmap(eval_one_z)(z_bank)
        s1_strict = jnp.mean(sps[0])
        s1_phys = jnp.mean(pls[0])
        s1_vfe, s1_vcc = jnp.mean(vfes[0]), jnp.mean(vccs[0])
        b4_strict = jnp.mean(jnp.max(sps[:4], axis=0))
        b8_strict = jnp.mean(jnp.max(sps[:8], axis=0))
        idx4 = jnp.argmin(pls[:4], axis=0)
        sel4_strict = jnp.mean(sps[idx4, jnp.arange(256)])
        idx8 = jnp.argmin(pls[:8], axis=0)
        sel8_strict = jnp.mean(sps[idx8, jnp.arange(256)])
        return s1_phys, s1_strict, s1_vfe, s1_vcc, sel4_strict, b4_strict, sel8_strict, b8_strict

    best_sel4 = -1.0
    out_ckpt = Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl"
    print("Stage B: Physics-guided 4-step Flow Matching fine-tuning (15k steps)...", flush=True)
    for s in range(1, 15001):
        params, opt_s, l, (phys_l, fm_l, aux) = step(params, opt_s, sample_batch())
        if s == 1 or s % 500 == 0:
            v_metrics = [float(x) for x in eval_best_of_k(params)]
            s1_p, s1_st, s1_fe, s1_cc, sel4, orb4, sel8, orb8 = v_metrics
            if sel4 > best_sel4 or s == 1:
                best_sel4 = max(best_sel4, sel4)
                with open(out_ckpt, "wb") as f:
                    pickle.dump({
                        "params": jax.device_get(params),
                        "dx_std": dx_std_np,
                        "z_bank": np.array(z_bank),
                        "step": s,
                        "s1_strict": s1_st,
                        "sel4_strict": sel4,
                        "sel8_strict": sel8,
                        "val_phys": s1_p,
                    }, f)
            print(
                f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr_phys={float(phys_l):.3f} fm={float(fm_l):.4f} "
                f"| val 1-shot={s1_st:.3f} (phys={s1_p:.3f} fe={s1_fe:.3f} cc={s1_cc:.3f}) "
                f"| Bo4={sel4:.3f} (orb={orb4:.3f}) | Bo8={sel8:.3f} (orb={orb8:.3f}) [best_Bo4={best_sel4:.3f}]",
                flush=True
            )

if __name__ == "__main__":
    main()
