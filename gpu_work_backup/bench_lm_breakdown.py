import time
import jax, jax.numpy as jnp

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]

# Print lines where build_Agc is defined
for i, line in enumerate(src_u.splitlines()):
    if 'def build_Agc' in line or 'jacfwd' in line or 'jacrev' in line or 'vjp' in line or 'jvp' in line:
        print(f'L{i+1}: {line}')
