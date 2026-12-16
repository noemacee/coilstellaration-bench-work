import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
from train_dense_nn import forward_dense
from train_res_nedo import eval_residuals_only, st

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "res_nedo_best.pkl", "rb") as f:
    ws = pickle.load(f)
pr = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    p_init, np_p = pr["p_init"], pr["nedo"]
    cm, cur, R0 = forward_dense(p_init, st, boundary_r_cos, boundary_z_sin, requirement_metrics)
    rc_n, zs_n = (boundary_r_cos / R0).reshape(-1), (boundary_z_sin / R0).reshape(-1)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    eye4 = np.eye(4, dtype=np.float32)
    for k in range(4):
        res_f = eval_residuals_only(xv, rc_n, zs_n, requirement_metrics)
        step_oh = jnp.asarray(eye4[k])
        x_in = jnp.concatenate([xv, res_f, prev_dx, step_oh])
        h = jax.nn.silu(base.lin(np_p["in"], x_in))
        for blk in np_p["blocks"]:
            z = base.layer_norm(h, blk["g"], blk["beta"])
            z = jax.nn.silu(base.lin(blk["l1"], z))
            h = h + base.lin(blk["l2"], z)
        dx = base.lin(np_p["out"], h)
        dx = dx * jnp.minimum(1.0, 0.5 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], xv[225:] * 1e5 * R0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="res_nedo_k4")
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
out_path = Path.home() / "coilstellaration-work" / "res_nedo_k4.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path)
