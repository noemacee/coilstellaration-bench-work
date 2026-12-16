import os, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

def make_resnet(in_dim, h, n_layers, out_dim=230):
    rng = np.random.default_rng(0)
    layers = [(jnp.asarray(rng.normal(0, 0.02, (in_dim, h)), jnp.float32), jnp.zeros(h, jnp.float32))]
    for _ in range(n_layers):
        layers.append((
            jnp.asarray(rng.normal(0, 0.02, (h, h)), jnp.float32), jnp.zeros(h, jnp.float32),
            jnp.asarray(rng.normal(0, 0.02, (h, h)), jnp.float32), jnp.zeros(h, jnp.float32),
        ))
    out_w = (jnp.asarray(rng.normal(0, 0.02, (h, out_dim)), jnp.float32), jnp.zeros(out_dim, jnp.float32))
    n_params = sum(x.size for x in jax.tree_util.tree_leaves((layers, out_w)))

    def fwd(x):
        h0 = jax.nn.silu(x @ layers[0][0] + layers[0][1])
        cur = h0
        for w1, b1, w2, b2 in layers[1:]:
            cur = cur + jax.nn.silu(jax.nn.silu(cur @ w1 + b1) @ w2 + b2)
        return cur @ out_w[0] + out_w[1]
    return fwd, n_params

so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for h, nl in [(512, 4), (768, 5), (1024, 4), (1024, 6), (1280, 5)]:
    fwd, n_p = make_resnet(256, h, nl)
    m = to_onnx(fwd, [jax.ShapeDtypeStruct((256,), jnp.float32)], model_name=f'res_{h}_{nl}')
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    inp = {sess.get_inputs()[0].name: np.zeros((256,), np.float32)}
    for _ in range(10): sess.run(None, inp)
    t0 = time.perf_counter()
    for _ in range(200): sess.run(None, inp)
    ms = (time.perf_counter() - t0) / 200 * 1000
    print(f'ResNet {h}x{nl} ({n_p:,} params): {ms:.3f} ms', flush=True)
