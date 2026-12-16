import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d_base = f.read().split('specs_st =')[0]
ns_db = {}; exec(src_d_base, ns_db)
make_stage = ns_db['make_stage_diag']

# Benchmark 1-thread CPU time of different (n_th, P, n_pcg, n_steps)
rc = jnp.zeros((5, 9), jnp.float32); rc = rc.at[0, 4].set(1.0); rc = rc.at[1, 4].set(0.1)
zs = jnp.zeros((5, 9), jnp.float32); zs = zs.at[1, 4].set(0.1)
rc_n, zs_n = rc.reshape(45), zs.reshape(45)
req = jnp.array([0.05, 0.05, 10.0, 0.05], jnp.float32)
x = jnp.zeros(230, jnp.float32); w = jnp.ones(4, jnp.float32); l = jnp.float32(0.05)

for name, (n, P, Pcc, Pcv, pcg, steps) in [
    ('d16_pcg8_4',  (16, 20, 64, 96, 8, 4)),
    ('d16_pcg12_4', (16, 20, 64, 96, 12, 4)),
    ('d20_pcg8_4',  (20, 24, 80, 120, 8, 4)),
    ('d20_pcg12_4', (20, 24, 80, 120, 12, 4)),
    ('d24_pcg8_4',  (24, 24, 80, 120, 8, 4)),
    ('d24_pcg12_4', (24, 32, 96, 144, 12, 4)),
    ('d30_pcg8_4',  (30, 32, 96, 144, 8, 4)),
    ('d30_pcg12_4', (30, 32, 96, 144, 12, 4)),
    ('d30_pcg16_4', (30, 32, 96, 144, 16, 4)),
]:
    st = make_stage(n, n, P, Pcc=Pcc, Pcv=Pcv, n_pcg=pcg)
    fn = jax.jit(lambda x, w, l, r, z, q: st(x, w, l, r, z, q, steps))
    _ = jax.block_until_ready(fn(x, w, l, rc_n, zs_n, req))
    t0 = time.perf_counter()
    for _ in range(10):
        _ = jax.block_until_ready(fn(x, w, l, rc_n, zs_n, req))
    dt = (time.perf_counter() - t0) * 1000 / 10
    print(f'{name:14s}: {dt:6.2f} ms', flush=True)
