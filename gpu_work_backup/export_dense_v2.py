import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_dense_nn import forward_dense

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_v2.pkl", "rb") as f:
    ws = pickle.load(f)
p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    cm, cur, R0 = forward_dense(p_init, stats, boundary_r_cos, boundary_z_sin, requirement_metrics, 9, 5, 15)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur * R0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="dense_1024_k0")
for idx, name in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = name
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old:
                node.input[i] = name
for idx, name in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = name
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o == old:
                node.output[i] = name
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "dense_1024_k0_v2.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path)
