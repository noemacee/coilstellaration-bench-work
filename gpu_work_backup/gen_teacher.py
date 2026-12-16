import os, sys, time
import numpy as np
import jax, jax.numpy as jnp
from pathlib import Path
import train_step4_v3_nedo as base
import test_analytic_vmap as av

shard_id = int(sys.argv[1])
n_shards = int(sys.argv[2])
total_n = int(sys.argv[3])
per_shard = total_n // n_shards
start = shard_id * per_shard
end = start + per_shard

train, _ = base.load_data()
solve_vmap = jax.jit(jax.vmap(av.analytic_lm_solve_one))

B = 16
xs, ys, zs, cis = [], [], [], []
t0 = time.time()
for i in range(start, end, B):
    b_rc = jnp.asarray(train["boundary_r_cos"][i:i+B], jnp.float32)
    b_zs = jnp.asarray(train["boundary_z_sin"][i:i+B], jnp.float32)
    rq = jnp.asarray(train["reqs"][i:i+B], jnp.float32)
    x, y, z, ci = solve_vmap(b_rc, b_zs, rq)
    xs.append(np.asarray(x)); ys.append(np.asarray(y)); zs.append(np.asarray(z)); cis.append(np.asarray(ci))
    if (i - start) // B % 32 == 0:
        print(f"[shard {shard_id}] {i-start}/{per_shard} ({time.time()-t0:.1f}s)", flush=True)

out_dir = Path.home() / "coilstellaration-work" / "data_cache"
np.savez(
    out_dir / f"teacher_shard_{shard_id}.npz",
    b_rcos=train["boundary_r_cos"][start:end],
    b_zsin=train["boundary_z_sin"][start:end],
    reqs=train["reqs"][start:end],
    mr=train["minor_radius"][start:end],
    cx=np.concatenate(xs, 0),
    cy=np.concatenate(ys, 0),
    cz=np.concatenate(zs, 0),
    ci=np.concatenate(cis, 0),
)
print(f"[shard {shard_id}] DONE in {time.time()-t0:.1f}s", flush=True)
