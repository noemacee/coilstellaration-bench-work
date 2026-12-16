from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from nescoil_mod import solve_nescoil_jax
from export_pcg_v2 import make_stage_v2

s16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
s24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)

def export_m(name, n16, n24):
    def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        cm, cur, R0, rc_n, zs_n = solve_nescoil_jax(boundary_r_cos, boundary_z_sin, requirement_metrics, d_mult=1.25, lam_val=40.0)
        x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        if n16 > 0:
            x, w, lam = s16(x, w, lam, rc_n, zs_n, requirement_metrics, n16)
        if n24 > 0:
            x, w, lam = s24(x, w, lam, rc_n, zs_n, requirement_metrics, n24)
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

export_m("nescoil_pcg24", 2, 4)
