import time, pickle
from pathlib import Path
import jax, jax.numpy as jnp
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11

# Build 16x16 diag_loss_and_fb
with open('/home/noe/coilstellaration-work/train_corrector_v11.py') as f:
    src = f.read().split('def apply_c11')[0]
src_16 = src.replace('n_th=30, n_ze=30', 'n_th=16, n_ze=16').replace('30, 30', '16, 16').replace('n_pts=40', 'n_pts=24').replace('n_pts=160', 'n_pts=96')
ns = {}; exec(src_16, ns)
diag_16 = ns['diag_loss_and_fb']

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])
c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])

@jax.jit
def run_2r(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v19_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_coil, field, slack_k = diag_16(y, rc_n, zs_n, req)
        y = apply_c11(c12_p, toks, y, g_coil, field, slack_k)
    return y

brc = jnp.zeros((5,9), jnp.float32).at[0,4].set(1.0)
bzs = jnp.zeros((5,9), jnp.float32)
req = jnp.array([0.05, 0.05, 10., 0.05], jnp.float32)
_ = jax.block_until_ready(run_2r(brc, bzs, req))
t0 = time.perf_counter()
for _ in range(20): _ = jax.block_until_ready(run_2r(brc, bzs, req))
print(f'v19 + 2r_c13_16 (1-thread CPU): {(time.perf_counter()-t0)*50:.2f} ms', flush=True)
