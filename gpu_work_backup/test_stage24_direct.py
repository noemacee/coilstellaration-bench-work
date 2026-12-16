import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_dense_nn import forward_dense, stats as dense_stats
from train_res_nedo_v2 import solve_res_nedo_v2
from export_pcg_v2 import make_stage_v2

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_20k.pkl", "rb") as f:
    dws = pickle.load(f)
d_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dws["p_init"])
d_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "res_nedo_v2_best.pkl", "rb") as f:
    rws = pickle.load(f)
r_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, rws["params"])

s24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)

def export_m(name, init_mode, n_steps, lam0):
    def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        if init_mode == "dense":
            cm, cur, R0 = forward_dense(d_p, d_s, boundary_r_cos, boundary_z_sin, requirement_metrics)
        else:
            cx, cy, cz, cur = solve_res_nedo_v2(r_p, boundary_r_cos, boundary_z_sin, requirement_metrics)
            R0 = jnp.maximum(jnp.abs(boundary_r_cos[0, 4]), 0.1)
            cm = jnp.stack([cx, cy, cz], axis=1) / R0
            cur = cur / R0
        rc_n = (boundary_r_cos / R0).reshape(-1)
        zs_n = (boundary_z_sin / R0).reshape(-1)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(lam0)
        x, w, lam = s24(x, w, lam, rc_n, zs_n, requirement_metrics, n_steps)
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

export_m("d20k_24_2", "dense", 2, 0.3)
export_m("d20k_24_4", "dense", 4, 0.3)
export_m("resv2_24_2", "resv2", 2, 0.3)
export_m("resv2_24_4", "resv2", 4, 0.3)
