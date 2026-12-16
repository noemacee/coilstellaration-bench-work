from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf

n_th_c = 32
th_c = np.linspace(0, 2 * np.pi, n_th_c, endpoint=False, dtype=np.float32)
ze_c = (np.arange(5, dtype=np.float32) + 0.5) * (np.pi / 15.0)
TH, ZE = np.meshgrid(th_c, ze_c, indexing="ij")
ms_s = np.arange(5, dtype=np.float32)[:, None]
ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
ang_c = ms_s[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (3.0 * ZE[:, :, None, None])
cos_c = jnp.asarray(np.cos(ang_c).reshape(n_th_c, 5, 45).transpose(1, 0, 2))
sin_c = jnp.asarray(np.sin(ang_c).reshape(n_th_c, 5, 45).transpose(1, 0, 2))
cos_ze_c = jnp.asarray(np.cos(ze_c)[:, None])
sin_ze_c = jnp.asarray(np.sin(ze_c)[:, None])
th_j = jnp.asarray(th_c[None, :], jnp.float32)

bases_c = base.precompute_bases(5, 9, n_modes=15, n_pts=n_th_c, n_th=4, n_ze=4, nfp=3)
B_c = np.asarray(bases_c[0], np.float32)
B_pinv = jnp.asarray(np.linalg.pinv(B_c.T).T, jnp.float32)

cos_s, sin_s, dcos_dth_s, dcos_dze_s, dsin_dth_s, dsin_dze_s, cos_ze_s, sin_ze_s = precompute_halfperiod_surf(5, 9, 12, 12, 3)

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    rc_f = boundary_r_cos.reshape(45)
    zs_f = boundary_z_sin.reshape(45)
    R_c = jnp.sum(cos_c * rc_f[None, None, :], axis=-1)
    Z_c = jnp.sum(sin_c * zs_f[None, None, :], axis=-1)
    R_ctr = jnp.mean(R_c, axis=-1, keepdims=True)
    Z_ctr = jnp.mean(Z_c, axis=-1, keepdims=True)

    dR_th_s = (dcos_dth_s @ rc_f[:, None])[:, 0]
    R_s = (cos_s @ rc_f[:, None])[:, 0]
    dZ_th_s = (dsin_dth_s @ zs_f[:, None])[:, 0]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th_s)) + 1e-8)

    dR = R_c - R_ctr
    dZ = Z_c - Z_ctr
    r_max = jnp.max(jnp.sqrt(dR * dR + dZ * dZ + 1e-8), axis=-1, keepdims=True)
    d_off = requirement_metrics[1] * mr_unit * 1.15
    r_coil = r_max + d_off
    R_coil = R_ctr + r_coil * jnp.cos(th_j)
    Z_coil = Z_ctr + r_coil * jnp.sin(th_j)

    cx_pts = R_coil * cos_ze_c
    cy_pts = R_coil * sin_ze_c
    cz_pts = Z_coil
    cx_m = jnp.sum(cx_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cy_m = jnp.sum(cy_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cz_m = jnp.sum(cz_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cur = jnp.full((5,), 3e5, jnp.float32)
    return cx_m * 1.0, cy_m * 1.0, cz_m * 1.0, cur

specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64)]
model = to_onnx(forward_fn, specs, model_name="smooth_eqI")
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
out_path = Path.home() / "coilstellaration-work" / "smooth_eqI.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path, flush=True)
