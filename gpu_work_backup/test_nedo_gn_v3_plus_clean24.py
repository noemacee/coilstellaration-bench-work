import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_nedo_gn_v3 import solve_nedo_gn_k4_frozen
from test_clean_stage24 import make_clean_stage24

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_gn_v3_best.pkl", "rb") as f:
    ws = pickle.load(f)
pr = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
s24 = make_clean_stage24()

def export_m(name, n_steps):
    def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        cx, cy, cz, cur = solve_nedo_gn_k4_frozen(pr, boundary_r_cos, boundary_z_sin, requirement_metrics)
        R0 = jnp.maximum(jnp.abs(boundary_r_cos[0, 4]), 0.1)
        cm = jnp.stack([cx, cy, cz], axis=1) / R0
        cur_n = cur / R0
        rc_n = (boundary_r_cos / R0).reshape(-1)
        zs_n = (boundary_z_sin / R0).reshape(-1)
        x = jnp.concatenate([cm.reshape(-1), cur_n / 1e5])
        x, w, lam = s24(x, jnp.ones(4, jnp.float32), jnp.float32(0.15), rc_n, zs_n, requirement_metrics, n_steps)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64)]
    model = to_onnx(forward_fn, specs, model_name=name)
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
    out_path = Path.home() / "coilstellaration-work" / f"{name}.onnx"
    onnx.save(model, str(out_path))
    print("Saved", out_path, flush=True)

export_m("nedo_v3_clean24_1", 1)
export_m("nedo_v3_clean24_3", 3)
