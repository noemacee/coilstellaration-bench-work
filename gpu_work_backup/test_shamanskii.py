import time, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
src_t = src_u.replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')

# Check if we can do 2 inner steps reusing A0 / P_inv? We only have g from build_Agc, so to reuse A we need grad_fast or build_Agc.
# Wait: in test_unroll_pcg30.py, A0, g0, c0_val0, _, _ = build_Agc(...)
# Let's check how fast 2 steps of build_Agc vs 4 steps is first!
ns_t = {}; exec(src_t, ns_t); mk_bchol_t = ns_t['make_stage_unrolled']

# Actually let's test n_steps=2 of d24_bchol and n_steps=2 of d30_bchol in ORT!
specs_st = [
    jax.ShapeDtypeStruct((230,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32), jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32),
]
for name, (n, P, Pcc, Pcv, st) in [('d24_bchol_2', (24, 32, 96, 144, 2)), ('d30_bchol_2', (30, 40, 112, 160, 2)), ('d24_bchol_3', (24, 32, 96, 144, 3)), ('d30_bchol_3', (30, 40, 112, 160, 3))]:
    fn = mk_bchol_t(n, n, P, Pcc=Pcc, Pcv=Pcv, n_pcg=12)
    m_o = to_onnx(lambda x, w, l, r, z, q: fn(x, w, l, r, z, q, st)[0], specs_st, model_name=name)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
    sess = ort.InferenceSession(m_o.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    feed = {inp.name: np.full([d for d in inp.shape], 0.1, np.float32) for inp in sess.get_inputs()}
    for _ in range(3): sess.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(10): sess.run(None, feed)
    print(f'ORT {name:14s}: {(time.perf_counter()-t0)/10*1000:.2f} ms', flush=True)
