import time, re
import jax, jax.numpy as jnp

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src = f.read()

# Find what build_Agc uses
for pat in ['jacfwd', 'jacrev', 'grad', 'vjp', 'jvp', 'vmap', 'einsum', '@']:
    cnt = len(re.findall(pat, src))
    print(f'count({pat}): {cnt}')

# Print lines 110-165 of test_unroll_pcg30.py? No, just time forward vs 1 step of d30
with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns = {}; exec(src_d, ns)
d30_1 = jax.jit(lambda x, w, l, r, z, q: ns['make_stage_diag'](30, 30, 32, Pcc=96, Pcv=144, n_pcg=16)(x, w, l, r, z, q, 1))
d30_4 = jax.jit(lambda x, w, l, r, z, q: ns['make_stage_diag'](30, 30, 32, Pcc=96, Pcv=144, n_pcg=16)(x, w, l, r, z, q, 4))

rc = jnp.zeros(45, jnp.float32).at[4].set(1.0); zs = jnp.zeros(45, jnp.float32); req = jnp.array([0.05, 0.05, 10., 0.05], jnp.float32)
x = jnp.zeros(230, jnp.float32); w = jnp.ones(4, jnp.float32); l = jnp.float32(0.05)

for name, fn in [('d30_1', d30_1), ('d30_4', d30_4)]:
    _ = jax.block_until_ready(fn(x, w, l, rc, zs, req))
    t0 = time.perf_counter()
    for _ in range(10): _ = jax.block_until_ready(fn(x, w, l, rc, zs, req))
    print(f'{name}: {(time.perf_counter()-t0)*100:.2f} ms', flush=True)
