import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_nedo_gn_v3 import solve_nedo_gn_k4_frozen

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_gn_v3_best.pkl", "rb") as f:
    ws = pickle.load(f)
pr = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
print("Loaded step:", ws["step"], "val:", ws["val"], flush=True)

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    return solve_nedo_gn_k4_frozen(pr, boundary_r_cos, boundary_z_sin, requirement_metrics)

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="nedo_gn_v3")
for idx, nm in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = nm
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
for idx, nm in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = nm
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = nm
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "nedo_gn_v3.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path, flush=True)
