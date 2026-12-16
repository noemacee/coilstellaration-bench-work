import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx

from train_flow_seed import sample_euler
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
dx_std = jnp.asarray(ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(ckpt["z_bank"], jnp.float32)

cos_a24, sin_a24, dcos_dth24, dcos_dze24, dsin_dth24, dsin_dze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)
bases_bs24 = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc24 = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv24 = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
B_bs24, dB_bs24 = jnp.asarray(bases_bs24[0], jnp.float32), jnp.asarray(bases_bs24[1], jnp.float32)
B_cc24 = jnp.asarray(bases_cc24[0], jnp.float32)
dB_cv24, d2B_cv24 = jnp.asarray(bases_cv24[1], jnp.float32), jnp.asarray(bases_cv24[2], jnp.float32)
dt_24 = jnp.float32(2.0 * np.pi / 32)
mask_cc24 = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, 96, 30, 96)).reshape(5 * 96, 30 * 96)

def score_candidate(cx, cy, cz, cur, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    R_s, Z_s = cos_a24 @ rc_n, sin_a24 @ zs_n
    dR_th, dR_ze = dcos_dth24 @ rc_n, dcos_dze24 @ rc_n
    dZ_th, dZ_ze = dsin_dth24 @ zs_n, dsin_dze24 @ zs_n
    sx, sy, sz = (R_s * cos_ze24)[:, None], (R_s * sin_ze24)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze24, dR_th * sin_ze24, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze24 - R_s * sin_ze24, dR_ze * sin_ze24 + R_s * cos_ze24, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    ci = cur / R0
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc24).reshape(1, 5 * 96), (cm[:, 1, :] @ B_cc24).reshape(1, 5 * 96), (cm[:, 2, :] @ B_cc24).reshape(1, 5 * 96)
    acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, 96)
    acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, 96)
    acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, 96)
    acx, acy, acz = acx30.reshape(1, 30 * 96), acy30.reshape(1, 30 * 96), acz30.reshape(1, 30 * 96)
    idx_cc = jnp.argmin((ccx.T - acx) ** 2 + (ccy.T - acy) ** 2 + (ccz.T - acz) ** 2 + mask_cc24, axis=-1)
    cj, nq = idx_cc // 96, idx_cc % 96
    nq1 = (nq + 1) % 96
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jnp.clip(((ccx[0] - ax) * abx + (ccy[0] - ay) * aby + (ccz[0] - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
    dx_cc, dy_cc, dz_cc = ccx[0] - (ax + t_seg * abx), ccy[0] - (ay + t_seg * aby), ccz[0] - (az + t_seg * abz)
    min_cc = jnp.sqrt(jnp.min(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc) + 1e-10) / mr_unit
    min_cp = jnp.sqrt(jnp.min((sx - acx) ** 2 + (sy - acy) ** 2 + (sz - acz) ** 2) + 1e-8) / mr_unit
    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv24, cm[:, 1, :] @ dB_cv24, cm[:, 2, :] @ dB_cv24
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv24, cm[:, 1, :] @ d2B_cv24, cm[:, 2, :] @ d2B_cv24
    cx_x, cx_y, cx_z = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
    spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
    max_cv = jnp.max(jnp.sqrt(cx_x * cx_x + cx_y * cx_y + cx_z * cx_z + 1e-10) / (spd2 * jnp.sqrt(spd2))) * mr_unit
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs24).reshape(1, 5 * 32), (cm[:, 1, :] @ B_bs24).reshape(1, 5 * 32), (cm[:, 2, :] @ B_bs24).reshape(1, 5 * 32)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24, (cm[:, 1, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24, (cm[:, 2, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * 32)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * 32)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * 32)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * 32)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * 32)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * 32)
    I_rep = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), 32)[None, :]
    rx, ry, rz = sx - px, sy - py, sz - pz
    r2 = rx * rx + ry * ry + rz * rz + 1e-8
    wI = I_rep * (jax.lax.rsqrt(r2) / r2)
    Bx = jnp.sum((dly * rz - dlz * ry) * wI, axis=1, keepdims=True)
    By = jnp.sum((dlz * rx - dlx * rz) * wI, axis=1, keepdims=True)
    Bz = jnp.sum((dlx * ry - dly * rx) * wI, axis=1, keepdims=True)
    B_mag = jnp.sqrt(Bx * Bx + By * By + Bz * Bz + 1e-12)
    max_fe = jnp.max(jnp.abs(Bx * nx + By * ny + Bz * nz) / B_mag)
    v_cc = jax.nn.relu((reqs[0] * 1.02 - min_cc) / reqs[0])
    v_cp = jax.nn.relu((reqs[1] * 1.02 - min_cp) / reqs[1])
    v_cv = jax.nn.relu((max_cv - reqs[2] * 0.98) / reqs[2])
    v_fe = jax.nn.relu((max_fe - reqs[3] * 0.92) / reqs[3])
    return v_cc + v_cp + v_cv + 2.0 * v_fe

def flow_bo4_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    def eval_one(zv):
        cx, cy, cz, cur = sample_euler(f_p, b_rcos, b_zsin, reqs, zv, dx_std, 4)
        sc = score_candidate(cx, cy, cz, cur, b_rcos, b_zsin, reqs)
        return sc, cx, cy, cz, cur
    res = [eval_one(z_bank[k]) for k in range(4)]; scs, xs, ys, zs, cs = [jnp.stack([r[i] for r in res]) for i in range(5)]
    best = jnp.argmin(scs)
    return xs[best] * 1.0, ys[best] * 1.0, zs[best] * 1.0, cs[best] * 1.0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
m4 = to_onnx(flow_bo4_fn, specs, model_name="flow_phys_bo4")
for idx, nm in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = m4.graph.input[idx].name
    m4.graph.input[idx].name = nm
    for node in m4.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
for idx, nm in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = m4.graph.output[idx].name
    m4.graph.output[idx].name = nm
    for node in m4.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = nm
meta = m4.metadata_props.add()
meta.key, meta.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "flow_phys_bo4.onnx"
onnx.save(m4, str(out_path))
print("Saved", out_path)
