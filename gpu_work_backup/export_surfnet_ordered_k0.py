import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_surfnet import forward_surfnet

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "surfnet_ordered_best.pkl", "rb") as f:
    ws = pickle.load(f)
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
stats = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    cm, cur, R0 = forward_surfnet(params, stats, boundary_r_cos, boundary_z_sin, requirement_metrics)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur * R0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="surfnet_k0")
for idx, name in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = name
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = name
for idx, name in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = name
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = name
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "surfnet_ordered_k0.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path)
