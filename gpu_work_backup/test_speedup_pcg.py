import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_distill as td
from export_pcg_v2 import make_stage_v2

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

# Slimmer quadrature: P=16/20/24, Pcc=48/56/64, Pcv=64/80/96
s16 = make_stage_v2(16, 16, 16, Pcc=48, Pcv=64)
s24 = make_stage_v2(24, 24, 20, Pcc=56, Pcv=80)
s30 = make_stage_v2(30, 30, 24, Pcc=64, Pcv=96)

def export_m(name, stages):
    def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(e_p, e_s, boundary_r_cos, boundary_z_sin, requirement_metrics, 9)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        for stg, n_it in stages:
            x, w, lam = stg(x, w, lam, rc_n, zs_n, requirement_metrics, n_it)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

    specs = [
        jax.ShapeDtypeStruct((5, 9), jnp.float32),
        jax.ShapeDtypeStruct((5, 9), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.int64),
        jax.ShapeDtypeStruct((), jnp.int64),
    ]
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

export_m("slim_4433", [(s16, 4), (s24, 4), (s30, 3), (s30, 3)])
export_m("slim_333", [(s16, 3), (s24, 3), (s30, 3)])
