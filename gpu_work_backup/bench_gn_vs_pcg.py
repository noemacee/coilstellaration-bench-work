import time
import jax, jax.numpy as jnp

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
ns = {}; exec(src_u, ns)
eval_cost_fast = ns['eval_cost_fast']

# Build residual vector for 20x20, P=24
from train_direct_v7 import precompute_halfperiod_surf
surf = precompute_halfperiod_surf(5, 9, 20, 20, 3)

rc = jnp.zeros(45, jnp.float32); rc = rc.at[4].set(1.0); rc = rc.at[13].set(0.1)
zs = jnp.zeros(45, jnp.float32); zs = zs.at[13].set(0.1)
req = jnp.array([0.05, 0.05, 10.0, 0.05], jnp.float32)
x = jnp.zeros(230, jnp.float32)
w = jnp.ones(4, jnp.float32)

# Time eval_cost_fast alone (n=20, P=24)
# Check signature of eval_cost_fast
import inspect
print('eval_cost_fast sig:', inspect.signature(eval_cost_fast))
