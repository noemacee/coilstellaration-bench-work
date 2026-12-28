import numpy as np
import jax, jax.numpy as jnp
import train_step4_v3_nedo as base


def precompute_halfperiod_surf(n_pol, n_tor, n_th, n_ze, nfp=3):
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return [jnp.asarray(x, jnp.float32) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]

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
P_bs = 24
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P_bs, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P_bs)

def smooth_offset_init(boundary_r_cos, boundary_z_sin, requirement_metrics, d_mult=1.25):
    R0 = jnp.maximum(jnp.abs(boundary_r_cos[0, 4]), 0.1)
    rc_f = (boundary_r_cos / R0).reshape(45)
    zs_f = (boundary_z_sin / R0).reshape(45)
    R_c = jnp.sum(cos_c * rc_f[None, None, :], axis=-1)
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

    dR = R_c - R_ctr
    dZ = Z_c - Z_ctr
    r_max = jnp.max(jnp.sqrt(dR * dR + dZ * dZ + 1e-8), axis=-1, keepdims=True)
    d_off = requirement_metrics[1] * mr_unit * d_mult
    r_coil = r_max + d_off
    R_coil = R_ctr + r_coil * jnp.cos(th_j)
    Z_coil = Z_ctr + r_coil * jnp.sin(th_j)

    cx_pts = R_coil * cos_ze_c
    cy_pts = R_coil * sin_ze_c
    cz_pts = Z_coil
    cx_m = jnp.sum(cx_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cy_m = jnp.sum(cy_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cz_m = jnp.sum(cz_pts[:, :, None] * B_pinv[None, :, :], axis=1)
    cm = jnp.stack([cx_m, cy_m, cz_m], axis=1)  # (5, 3, 15)

    cur = jnp.full((5,), 3e5, jnp.float32)
    return cm, cur, R0, rc_f, zs_f
