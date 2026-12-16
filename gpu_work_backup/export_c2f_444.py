import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_distill as td
from export_pareto_k4 import blocked_cholesky_solve
from test_2d_pareto import make_stage

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    ws = pickle.load(f)
pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

s1 = make_stage(16, 16, 24, 96, 180)
s2 = make_stage(24, 24, 32, 128, 240)
s3 = make_stage(30, 30, 40, 144, 300)

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(pi, st, boundary_r_cos, boundary_z_sin, requirement_metrics, 9, 5, 15)
    x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)
    w = jnp.array([15.0, 25.0, 20.0, 20.0], dtype=jnp.float32)
    lam = jnp.float32(0.05)
    x, w, lam = s1(x, w, lam, rc_n, zs_n, requirement_metrics, 4, blocked_cholesky_solve)
    x, w, lam = s2(x, w, lam, rc_n, zs_n, requirement_metrics, 4, blocked_cholesky_solve)
    x, w, lam = s3(x, w, lam, rc_n, zs_n, requirement_metrics, 4, blocked_cholesky_solve)
    cm_f = x[:225].reshape(5, 3, 15)
    ci_f = x[225:] * 1e5
    return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
t0 = time.time()
model = to_onnx(forward_fn, specs, model_name="c2f_444")
def rename_in_graph(g, old, new):
    for node in g.node:
        for i, inp in enumerate(node.input):
            if inp == old:
                node.input[i] = new
        for i, o in enumerate(node.output):
            if o == old:
                node.output[i] = new
        for attr in node.attribute:
            if attr.HasField("g"):
                rename_in_graph(attr.g, old, new)
            for sg in attr.graphs:
                rename_in_graph(sg, old, new)
for idx, name in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = name
    rename_in_graph(model.graph, old, name)
for idx, name in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = name
    rename_in_graph(model.graph, old, name)
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "c2f_444.onnx"
onnx.save(model, str(out_path))
print(f"Exported {out_path} ({out_path.stat().st_size/1e6:.2f} MB) in {time.time()-t0:.1f}s")
