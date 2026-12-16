import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from onnx import helper, TensorProto

import train_distill as td
from train_flow_seed import sample_euler
from export_pcg_v2 import make_stage_v2, precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

f_ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt["params"])
dx_std = jnp.asarray(f_ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(f_ckpt["z_bank"], jnp.float32)

cos_a24, sin_a24, dcos_dth24, dcos_dze24, dsin_dth24, dsin_dze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)
bases_bs24 = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc24 = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv24 = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
B_bs24, dB_bs24 = jnp.asarray(bases_bs24[0], jnp.float32), jnp.asarray(bases_bs24[1], jnp.float32)
B_cc24 = jnp.asarray(bases_cc24[0], jnp.float32)
dB_cv24, d2B_cv24 = jnp.asarray(bases_cv24[1], jnp.float32), jnp.asarray(bases_cv24[2], jnp.float32)
dt_24 = jnp.float32(2.0 * np.pi / 32)
mask_cc24 = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, 96, 30, 96)).reshape(5 * 96, 30 * 96)

def check_feasible_strict(xv, rc_n, zs_n, reqs):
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
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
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
    return (min_cc >= reqs[0] * 1.03) & (min_cp >= reqs[1] * 1.03) & (max_cv <= reqs[2] * 0.97) & (max_fe <= reqs[3] * 0.84)

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

def prefix_graph(g, pfx, input_map, is_sub=False):
    name_map = dict(input_map)
    if is_sub:
        for gi in g.input:
            name_map[gi.name] = pfx + gi.name
            gi.name = pfx + gi.name
    for init in g.initializer:
        name_map[init.name] = pfx + init.name
        init.name = pfx + init.name
    for node in g.node:
        if node.name:
            node.name = pfx + node.name
        for i, inp in enumerate(node.input):
            if inp in name_map: node.input[i] = name_map[inp]
            elif inp:
                name_map[inp] = pfx + inp
                node.input[i] = name_map[inp]
        for i, out in enumerate(node.output):
            if out:
                name_map[out] = pfx + out
                node.output[i] = name_map[out]
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                prefix_graph(attr.g, pfx, {k: v for k, v in name_map.items()}, is_sub=True)
    for out in g.output:
        if out.name in name_map: out.name = name_map[out.name]

def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = sample_euler(f_p, b_rcos, b_zsin, reqs, z_bank[0], dx_std, 4)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok0 = check_feasible_strict(xv, rc_n, zs_n, reqs)
    return rc_n * 1.0, zs_n * 1.0, R0 * 1.0, ok0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

def fallback_fn(b_rcos, b_zsin, rc_n, zs_n, reqs, R0):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, b_rcos, b_zsin, reqs, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w, lam = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    x, w, lam = pcg_16(x, w, lam, rc_n, zs_n, reqs, 4)
    x, w, lam = pcg_24(x, w, lam, rc_n, zs_n, reqs, 4)
    x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, reqs, 4)
    x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, reqs, 4)
    x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, reqs, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    return cm_f[:,0,:] * 1.0, cm_f[:,1,:] * 1.0, cm_f[:,2,:] * 1.0, cur_f * 1.0

m0 = to_onnx(s0_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
], model_name="s0")
for idx, nm in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = m0.graph.input[idx].name
    m0.graph.input[idx].name = nm
    for node in m0.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
rcn_t, zsn_t, R0_t, ok0_t, cx0_t, cy0_t, cz0_t, cur0_t = [o.name for o in m0.graph.output]

mf = to_onnx(fallback_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="fb")
prefix_graph(mf.graph, "fb_", {
    mf.graph.input[0].name: "boundary_r_cos",
    mf.graph.input[1].name: "boundary_z_sin",
    mf.graph.input[2].name: rcn_t,
    mf.graph.input[3].name: zsn_t,
    mf.graph.input[4].name: "requirement_metrics",
    mf.graph.input[5].name: R0_t,
})

then0_outs = [
    helper.make_tensor_value_info("t0_x", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("t0_y", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("t0_z", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("t0_c", TensorProto.FLOAT, [5]),
]
then0_g = helper.make_graph([
    helper.make_node("Identity", [cx0_t], ["t0_x"]),
    helper.make_node("Identity", [cy0_t], ["t0_y"]),
    helper.make_node("Identity", [cz0_t], ["t0_z"]),
    helper.make_node("Identity", [cur0_t], ["t0_c"]),
], "then0", [], then0_outs)
else0_g = helper.make_graph(list(mf.graph.node), "else0", [], list(mf.graph.output), initializer=list(mf.graph.initializer))
if0_node = helper.make_node("If", inputs=[ok0_t], outputs=["coil_x_n", "coil_y_n", "coil_z_n", "currents"], then_branch=then0_g, else_branch=else0_g)

final_outs = [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
]
final_graph = helper.make_graph(list(m0.graph.node) + [if0_node], "flow_pcg_e1", list(m0.graph.input), final_outs, initializer=list(m0.graph.initializer))
final_model = helper.make_model(final_graph, opset_imports=m0.opset_import, ir_version=m0.ir_version)
meta = final_model.metadata_props.add()
meta.key, meta.value = "supported_tracks", "fixed_shape"
onnx.checker.check_model(final_model)
out_path = Path.home() / "coilstellaration-work" / "flow_pcg_e1.onnx"
onnx.save(final_model, str(out_path))
print("Saved & checked", out_path)
