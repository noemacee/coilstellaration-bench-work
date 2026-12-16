import time
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]

# Check where blocked_cholesky_inv is called in test_unroll_pcg30.py
for i, line in enumerate(src_u.splitlines()):
    if 'blocked_cholesky_inv' in line or 'P_inv' in line:
        print(f'L{i+1}: {line}')
