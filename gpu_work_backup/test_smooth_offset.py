from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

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

bases_c = base.precompute_bases(5, 9, n_modes=15, n_pts=n_th_c, n_th=4, n_ze=4, nfp=3)
B_c = np.asarray(bases_c[0], np.float32)  # (15, 32)
ks = np.arange(-7, 8, dtype=np.float32)
mode_filt = np.where(np.abs(ks) <= 3, 1.0, 0.0).astype(np.float32)
B_pinv_filt = jnp.asarray(np.linalg.pinv(B_c.T).T , jnp.float32)  # (32, 15)

cos_s, sin_s, dcos_dth_s, dcos_dze_s, dsin_dth_s, dsin_dze_s, cos_ze_s, sin_ze_s = precompute_halfperiod_surf(5, 9, 12, 12, 3)
P_bs = 24
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_bs, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P_bs)

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    rc_f = boundary_r_cos.reshape(45)
    zs_f = boundary_z_sin.reshape(45)
    R_c = jnp.sum(cos_c * rc_f[None, None, :], axis=-1)  # (5, 32)
    Z_c = jnp.sum(sin_c * zs_f[None, None, :], axis=-1)
    R_ctr = jnp.mean(R_c, axis=-1, keepdims=True)
    Z_ctr = jnp.mean(Z_c, axis=-1, keepdims=True)

    R_s = (cos_s @ rc_f[:, None])[:, 0]
    Z_s = (sin_s @ zs_f[:, None])[:, 0]
    dR_th_s = (dcos_dth_s @ rc_f[:, None])[:, 0]
    dR_ze_s = (dcos_dze_s @ rc_f[:, None])[:, 0]
    dZ_th_s = (dsin_dth_s @ zs_f[:, None])[:, 0]
    dZ_ze_s = (dsin_dze_s @ zs_f[:, None])[:, 0]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th_s)) + 1e-8)

    # Smooth circular coil enclosing each toroidal cross-section: r_coil = max_r + d_off
    dR = R_c - R_ctr
    dZ = Z_c - Z_ctr
    r_max = jnp.max(jnp.sqrt(dR * dR + dZ * dZ + 1e-8), axis=-1, keepdims=True)
    d_off = requirement_metrics[1] * mr_unit * 1.15
    r_coil = r_max + d_off
    th_j = jnp.asarray(th_c[None, :], jnp.float32)
    R_coil = R_ctr + r_coil * jnp.cos(th_j)
    Z_coil = Z_ctr + r_coil * jnp.sin(th_j)

    cx_pts = R_coil * cos_ze_c
    cy_pts = R_coil * sin_ze_c
    cz_pts = Z_coil
    cx_m = jnp.sum(cx_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cy_m = jnp.sum(cy_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cz_m = jnp.sum(cz_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)

    sx, sy, sz = (R_s * cos_ze_s)[:, None], (R_s * sin_ze_s)[:, None], Z_s[:, None]
    ethx_s, ethy_s, ethz_s = dR_th_s * cos_ze_s, dR_th_s * sin_ze_s, dZ_th_s
    ezex_s, ezey_s, ezez_s = dR_ze_s * cos_ze_s - R_s * sin_ze_s, dR_ze_s * sin_ze_s + R_s * cos_ze_s, dZ_ze_s
    nvx_s = ethy_s * ezez_s - ethz_s * ezey_s
    nvy_s = ethz_s * ezex_s - ethx_s * ezez_s
    nvz_s = ethx_s * ezey_s - ethy_s * ezex_s
    inv_nv_s = jax.lax.rsqrt(nvx_s * nvx_s + nvy_s * nvy_s + nvz_s * nvz_s + 1e-12)
    nx_s, ny_s, nz_s = (nvx_s * inv_nv_s)[:, None], (nvy_s * inv_nv_s)[:, None], (nvz_s * inv_nv_s)[:, None]

    c0x, c0y, c0z = (cx_m @ B_bs).reshape(1, 5 * P_bs), (cy_m @ B_bs).reshape(1, 5 * P_bs), (cz_m @ B_bs).reshape(1, 5 * P_bs)
    dc0x, dc0y, dc0z = (cx_m @ dB_bs).reshape(1, 5 * P_bs) * dt_w, (cy_m @ dB_bs).reshape(1, 5 * P_bs) * dt_w, (cz_m @ dB_bs).reshape(1, 5 * P_bs) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P_bs)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P_bs)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P_bs)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P_bs)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P_bs)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P_bs)
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx * dx + dy * dy + dz * dz + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    crx, cry, crz = (dly * dz - dlz * dy) * inv_r3, (dlz * dx - dlx * dz) * inv_r3, (dlx * dy - dly * dx) * inv_r3
    bn_k = jnp.sum((crx * nx_s + cry * ny_s + crz * nz_s).reshape(144, 6, 5, P_bs) * s_sym[None, :, None, None], axis=(1, 3))
    bphi_k = jnp.sum(((-crx * sin_ze_s[:, None] + cry * cos_ze_s[:, None])).reshape(144, 6, 5, P_bs) * s_sym[None, :, None, None], axis=(1, 3))
    bphi_mean = jnp.mean(bphi_k, axis=0)
    A_i = bn_k.T @ bn_k + 1e-2 * jnp.eye(5, dtype=jnp.float32) + bphi_mean[:, None] * bphi_mean[None, :]
    x_i = jnp.zeros(5, jnp.float32)
    r_i = bphi_mean - jnp.sum(A_i * x_i[None, :], axis=1)
    p_i = r_i
    rr = jnp.sum(r_i * r_i)
    for _ in range(6):
        Ap = jnp.sum(A_i * p_i[None, :], axis=1)
        alpha = rr / (jnp.sum(p_i * Ap) + 1e-12)
        x_i = x_i + alpha * p_i
        r_i = r_i - alpha * Ap
        rr_new = jnp.sum(r_i * r_i)
        p_i = r_i + (rr_new / (rr + 1e-12)) * p_i
        rr = rr_new
    cur = x_i * 1e6
    return cx_m * 1.0, cy_m * 1.0, cz_m * 1.0, cur

specs = [jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64)]
model = to_onnx(forward_fn, specs, model_name="smooth_offset")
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
out_path = Path.home() / "coilstellaration-work" / "smooth_offset.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path, flush=True)
