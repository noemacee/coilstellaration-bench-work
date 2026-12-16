import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx

from train_nedo16 import forward_nedo

dv6_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
dv6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), dv6_ckpt["params"])
n_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo16_best.pkl", "rb"))
n_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), n_ckpt["n_params"])
print(f"Exporting nedo16_best.pkl step={n_ckpt['step']} strict={n_ckpt['strict']:.3f}")

def nedo16_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    (cx, cy, cz, cur), _ = forward_nedo(dv6_p, n_p, b_rcos, b_zsin, reqs, 4)
    return cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
m = to_onnx(nedo16_fn, specs, model_name="nedo16")
for idx, nm in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = m.graph.input[idx].name
    m.graph.input[idx].name = nm
    for node in m.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
for idx, nm in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = m.graph.output[idx].name
    m.graph.output[idx].name = nm
    for node in m.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = nm
meta = m.metadata_props.add()
meta.key, meta.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "nedo16.onnx"
onnx.save(m, str(out_path))
print("Saved", out_path)
