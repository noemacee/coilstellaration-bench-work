import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
import train_distill as td
import train_direct_v5 as dv5
dv5.MODE = "warm"
from train_phys_wide import sample_wide_reqs
from train_direct_v4 import physics_loss_v4
from gen_lm_teacher import lm_16, lm_24, lm_30, e_p, e_s

d6_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
d6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), d6_ckpt["params"])

def check_strict_each(b_rcos, b_zsin, mr, px, py, pz, pi, reqs):
    # Per-sample strict check using physics_loss_v4 components
    def single(brc, bzs, m, x, y, z, i, rq):
        _, aux = physics_loss_v4(brc[None], bzs[None], m[None], x[None], y[None], z[None], i[None], rq[None], n_coil_pts=96, n_th=24, n_ze=24)
        return aux[0] > 0.5
    return jax.vmap(single)(b_rcos, b_zsin, mr, px, py, pz, pi, reqs)

def solve_two_seeds(b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)

    # Seed A: e2e ws_clip
    cm_a, cur_a, _, _, _, _ = td.forward_ws_clip(e_p, e_s, b_rcos, b_zsin, reqs, 9)
    xa = jnp.concatenate([cm_a.reshape(-1), cur_a / 1e5])
    wa, lama = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    xa, wa, lama = lm_16(xa, wa, lama, rc_n, zs_n, reqs, 6)
    xa, wa, lama = lm_24(xa, wa, lama, rc_n, zs_n, reqs, 8)
    xa, wa, lama = lm_30(xa, wa, lama, rc_n, zs_n, reqs, 10)

    # Seed B: direct_v6
    cx, cy, cz, cur_b = dv5.forward_v5(d6_p, b_rcos, b_zsin, reqs)
    cm_b = jnp.stack([cx, cy, cz], axis=1) / R0
    xb = jnp.concatenate([cm_b.reshape(-1), cur_b / (1e5 * R0)])
    wb, lamb = jnp.array([1.0, 2.0, 2.0, 2.0], jnp.float32), jnp.float32(0.2)
    xb, wb, lamb = lm_24(xb, wb, lamb, rc_n, zs_n, reqs, 8)
    xb, wb, lamb = lm_30(xb, wb, lamb, rc_n, zs_n, reqs, 10)

    def unpack(x):
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f
    return unpack(xa), unpack(xb)

@jax.jit
def solve_batch(brc, bzs, mr, reqs):
    (ax, ay, az, ai), (bx, by, bz, bi) = jax.vmap(solve_two_seeds)(brc, bzs, reqs)
    ok_a = check_strict_each(brc, bzs, mr, ax, ay, az, ai, reqs)
    ok_b = check_strict_each(brc, bzs, mr, bx, by, bz, bi, reqs)
    # Prefer Seed B (smoother direct_v6 basin) if both pass, else whichever passes
    use_b = ok_b
    px = jnp.where(use_b[:, None, None], bx, ax)
    py = jnp.where(use_b[:, None, None], by, ay)
    pz = jnp.where(use_b[:, None, None], bz, az)
    pi = jnp.where(use_b[:, None], bi, ai)
    ok = ok_a | ok_b
    return px, py, pz, pi, ok

def main():
    t0 = time.time()
    train, _ = base.load_data()
    tr_brc, tr_bzs, tr_mr = train["boundary_r_cos"], train["boundary_z_sin"], train["minor_radius"]
    N = tr_brc.shape[0]
    rng = np.random.default_rng(2029)
    B = 128
    target = 25000

    out_brc, out_bzs, out_mr, out_reqs, out_x, out_y, out_z, out_i = [], [], [], [], [], [], [], []
    total_solved, total_tried = 0, 0
    step = 0
    while total_solved < target:
        step += 1
        i1 = rng.integers(0, N, size=B)
        i2 = rng.integers(0, N, size=B)
        alpha = rng.uniform(0.0, 1.0, size=(B, 1, 1)).astype(np.float32)
        mask = (rng.random(B) < 0.5).astype(np.float32)[:, None, None]
        alpha = np.where(mask > 0.5, alpha, 1.0)
        brc = (alpha * tr_brc[i1] + (1.0 - alpha) * tr_brc[i2]).copy()
        bzs = (alpha * tr_bzs[i1] + (1.0 - alpha) * tr_bzs[i2]).copy()
        mr = (alpha[:, 0, 0] * tr_mr[i1] + (1.0 - alpha[:, 0, 0]) * tr_mr[i2]).copy()
        fat = np.where(rng.random(B) < 0.35, rng.uniform(1.0, 1.45, size=B), 1.0).astype(np.float32)
        brc[:, 1:, :] *= fat[:, None, None]; bzs[:, 1:, :] *= fat[:, None, None]; mr *= fat
        reqs = sample_wide_reqs(rng, B)

        px, py, pz, pi, ok = solve_batch(jnp.asarray(brc), jnp.asarray(bzs), jnp.asarray(mr), jnp.asarray(reqs))
        ok_np = np.array(ok)
        n_ok = int(np.sum(ok_np))
        total_tried += B
        total_solved += n_ok
        if n_ok > 0:
            out_brc.append(brc[ok_np])
            out_bzs.append(bzs[ok_np])
            out_mr.append(mr[ok_np])
            out_reqs.append(reqs[ok_np])
            out_x.append(np.array(px)[ok_np])
            out_y.append(np.array(py)[ok_np])
            out_z.append(np.array(pz)[ok_np])
            out_i.append(np.array(pi)[ok_np])
        if step == 1 or step % 25 == 0:
            print(f"  batch {step:3d} ({time.time()-t0:5.1f}s) | solved={total_solved}/{total_tried} ({100*total_solved/total_tried:.1f}%)", flush=True)

    np.savez(
        Path.home() / "coilstellaration-work" / "lm_teacher_25k.npz",
        boundary_r_cos=np.concatenate(out_brc, 0)[:target],
        boundary_z_sin=np.concatenate(out_bzs, 0)[:target],
        minor_radius=np.concatenate(out_mr, 0)[:target],
        reqs=np.concatenate(out_reqs, 0)[:target],
        coil_x_n=np.concatenate(out_x, 0)[:target],
        coil_y_n=np.concatenate(out_y, 0)[:target],
        coil_z_n=np.concatenate(out_z, 0)[:target],
        currents=np.concatenate(out_i, 0)[:target],
    )
    print(f"Saved lm_teacher_25k.npz in {time.time()-t0:.1f}s!", flush=True)

if __name__ == "__main__":
    main()
