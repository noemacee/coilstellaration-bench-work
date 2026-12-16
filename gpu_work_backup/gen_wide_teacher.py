import os, sys, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import train_step4_v3_nedo as base
import test_analytic_vmap as tav
from train_phys_wide import sample_wide_reqs

def main():
    worker_id = int(sys.argv[1])
    n_samples = int(sys.argv[2])  # e.g. 2048
    B = 32
    n_batches = n_samples // B
    train, _ = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    rng = np.random.default_rng(1000 + worker_id)

    vmap_solve = jax.jit(jax.vmap(tav.analytic_lm_solve_one))
    t0 = time.time()
    out_brc, out_bzs, out_mr, out_rq, out_cx, out_cy, out_cz, out_ci = [], [], [], [], [], [], [], []
    for i in range(n_batches):
        idx = rng.integers(0, N, size=B)
        b_rc = train["boundary_r_cos"][idx]
        b_zs = train["boundary_z_sin"][idx]
        mr = train["minor_radius"][idx]
        rq = sample_wide_reqs(rng, B)
        cx, cy, cz, ci = vmap_solve(jnp.asarray(b_rc), jnp.asarray(b_zs), jnp.asarray(rq))
        out_brc.append(b_rc); out_bzs.append(b_zs); out_mr.append(mr); out_rq.append(rq)
        out_cx.append(np.asarray(cx)); out_cy.append(np.asarray(cy)); out_cz.append(np.asarray(cz)); out_ci.append(np.asarray(ci))
        if i == 0 or (i + 1) % 16 == 0:
            print(f"[worker {worker_id}] batch {i+1}/{n_batches} ({time.time()-t0:.1f}s)", flush=True)

    out_path = Path.home() / "coilstellaration-work" / "data_cache" / f"wide_teacher_w{worker_id}.npz"
    np.savez(
        out_path,
        b_rcos=np.concatenate(out_brc, 0),
        b_zsin=np.concatenate(out_bzs, 0),
        mr=np.concatenate(out_mr, 0),
        reqs=np.concatenate(out_rq, 0),
        cx=np.concatenate(out_cx, 0),
        cy=np.concatenate(out_cy, 0),
        cz=np.concatenate(out_cz, 0),
        ci=np.concatenate(out_ci, 0),
    )
    print(f"[worker {worker_id}] Saved {out_path} ({n_samples} samples) in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
