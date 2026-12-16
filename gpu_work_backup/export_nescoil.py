from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from nescoil_mod import solve_nescoil_jax

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    cm, cur, R0, _, _ = solve_nescoil_jax(boundary_r_cos, boundary_z_sin, requirement_metrics, d_mult=1.25, lam_val=40.0)
    cm_f = cm * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur * R0

specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64)]
model = to_onnx(forward_fn, specs, model_name="nescoil_init")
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
out_path = Path.home() / "coilstellaration-work" / "nescoil_init.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path, flush=True)
