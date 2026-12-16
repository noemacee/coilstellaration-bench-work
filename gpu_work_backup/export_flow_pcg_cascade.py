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

def check_feasible_24_seg(xv, rc_n, zs_n, reqs):
    R_s, Z_s = cos_a24 @ rc_n, sin_a24 @ zs_n
    dR_th, dR_ze = dcos_dth24 @ rc_n, dcos_dze24 @ rc_n
    dZ_th, dZ_ze = dsin_dth24 @ zs_n, dsin_dze24 @ zs_n
    sx, sy, sz = (R_s * cos_ze24)[:, None], (R_s * sin_ze24)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze24, dR_th * sin_ze24, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze24 - R_s * sin_ze24, dR_ze * sin_ze24 + R_s * cos_ze24, dZ_ze
    nvx = ethy * ezez - ethz * ezey
    nvy = ethz * ezex - ethx * ezez
    nvz = ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx = (cm[:, 0, :] @ B_cc24).reshape(1, 5 * 96)
    ccy = (cm[:, 1, :] @ B_cc24).reshape(1, 5 * 96)
    ccz = (cm[:, 2, :] @ B_cc24).reshape(1, 5 * 96)
    acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, 96)
    acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, 96)
    acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, 96)
    acx, acy, acz = acx30.reshape(1, 30 * 96), acy30.reshape(1, 30 * 96), acz30.reshape(1, 30 * 96)

    d2_cc_pts = (ccx.T - acx) ** 2 + (ccy.T - acy) ** 2 + (ccz.T - acz) ** 2 + mask_cc24
    idx_cc = jnp.argmin(d2_cc_pts, axis=-1)
    cj, nq = idx_cc // 96, idx_cc % 96
    nq1 = (nq + 1) % 96
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jnp.clip(((ccx[0] - ax) * abx + (ccy[0] - ay) * aby + (ccz[0] - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
    dx_cc, dy_cc, dz_cc = ccx[0] - (ax + t_seg * abx), ccy[0] - (ay + t_seg * aby), ccz[0] - (az + t_seg * abz)
    min_cc = jnp.sqrt(jnp.min(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc) + 1e-10) / mr_unit

    d2_cp = (sx - acx) ** 2 + (sy - acy) ** 2 + (sz - acz) ** 2
    min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit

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
    inv_r3 = jax.lax.rsqrt(r2) / r2
    wI = I_rep * inv_r3
    Bx = jnp.sum((dly * rz - dlz * ry) * wI, axis=1, keepdims=True)
    By = jnp.sum((dlz * rx - dlx * rz) * wI, axis=1, keepdims=True)
    Bz = jnp.sum((dlx * ry - dly * rx) * wI, axis=1, keepdims=True)
    B_mag = jnp.sqrt(Bx * Bx + By * By + Bz * Bz + 1e-12)
    max_fe = jnp.max(jnp.abs(Bx * nx + By * ny + Bz * nz) / B_mag)
    return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.96)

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
            if inp in name_map:
                node.input[i] = name_map[inp]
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
        if out.name in name_map:
            out.name = name_map[out.name]

def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = sample_euler(f_p, b_rcos, b_zsin, reqs, z_bank[0], dx_std, 4)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok0 = check_feasible_24_seg(xv, rc_n, zs_n, reqs)
    return rc_n * 1.0, zs_n * 1.0, R0 * 1.0, ok0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

def s1_fn(b_rcos, b_zsin, rc_n, zs_n, reqs, R0):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, b_rcos, b_zsin, reqs, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w, lam = jnp.array([2.0, 4.0, 4.0, 2.0], jnp.float32), jnp.float32(0.05)
    x, w, lam = pcg_16(x, w, lam, rc_n, zs_n, reqs, 6)
    x, w, lam = pcg_24(x, w, lam, rc_n, zs_n, reqs, 4)
    ok1 = check_feasible_24_seg(x, rc_n, zs_n, reqs)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    return x * 1.0, w * 1.0, lam * 1.0, ok1, cm_f[:,0,:], cm_f[:,1,:], cm_f[:,2,:], cur_f

def s2_fn(x, w, lam, rc_n, zs_n, reqs, R0):
    x, w, lam = pcg_24(x, w, lam, rc_n, zs_n, reqs, 6)
    ok2 = check_feasible_24_seg(x, rc_n, zs_n, reqs)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    return x * 1.0, w * 1.0, lam * 1.0, ok2, cm_f[:,0,:], cm_f[:,1,:], cm_f[:,2,:], cur_f

def s3_fn(x, w, lam, rc_n, zs_n, reqs, R0):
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
in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
for idx, nm in enumerate(in_names):
    old = m0.graph.input[idx].name
    m0.graph.input[idx].name = nm
    for node in m0.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
rcn_t, zsn_t, R0_t, ok0_t, cx0_t, cy0_t, cz0_t, cur0_t = [o.name for o in m0.graph.output]

m1 = to_onnx(s1_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s1")
prefix_graph(m1.graph, "s1_", {
    m1.graph.input[0].name: "boundary_r_cos",
    m1.graph.input[1].name: "boundary_z_sin",
    m1.graph.input[2].name: rcn_t,
    m1.graph.input[3].name: zsn_t,
    m1.graph.input[4].name: "requirement_metrics",
    m1.graph.input[5].name: R0_t,
})
x1_t, w1_t, lam1_t, ok1_t, cx1_t, cy1_t, cz1_t, cur1_t = [o.name for o in m1.graph.output]

m2 = to_onnx(s2_fn, [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s2")
prefix_graph(m2.graph, "s2_", {
    m2.graph.input[0].name: x1_t,
    m2.graph.input[1].name: w1_t,
    m2.graph.input[2].name: lam1_t,
    m2.graph.input[3].name: rcn_t,
    m2.graph.input[4].name: zsn_t,
    m2.graph.input[5].name: "requirement_metrics",
    m2.graph.input[6].name: R0_t,
})
x2_t, w2_t, lam2_t, ok2_t, cx2_t, cy2_t, cz2_t, cur2_t = [o.name for o in m2.graph.output]

m3 = to_onnx(s3_fn, [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s3")
prefix_graph(m3.graph, "s3_", {
    m3.graph.input[0].name: x2_t,
    m3.graph.input[1].name: w2_t,
    m3.graph.input[2].name: lam2_t,
    m3.graph.input[3].name: rcn_t,
    m3.graph.input[4].name: zsn_t,
    m3.graph.input[5].name: "requirement_metrics",
    m3.graph.input[6].name: R0_t,
})

# Build nested If: If(ok0) -> s0 else (s1 -> If(ok1) -> s1_out else (s2 -> If(ok2) -> s2_out else s3))
def make_outs(pfx):
    return [
        helper.make_tensor_value_info(pfx + "x", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx + "y", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx + "z", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx + "c", TensorProto.FLOAT, [5]),
    ]

def id_nodes(src, dst_pfx):
    return [helper.make_node("Identity", [s], [dst_pfx + k]) for s, k in zip(src, ["x", "y", "z", "c"])]

# Innermost If2 (after s2):
then2_g = helper.make_graph(id_nodes([cx2_t, cy2_t, cz2_t, cur2_t], "t2_"), "then2", [], make_outs("t2_"))
else2_g = helper.make_graph(list(m3.graph.node), "else2", [], list(m3.graph.output), initializer=list(m3.graph.initializer))
if2_node = helper.make_node("If", inputs=[ok2_t], outputs=["if2_x", "if2_y", "if2_z", "if2_c"], then_branch=then2_g, else_branch=else2_g)

# Middle If1 (after s1):
then1_g = helper.make_graph(id_nodes([cx1_t, cy1_t, cz1_t, cur1_t], "t1_"), "then1", [], make_outs("t1_"))
else1_g = helper.make_graph(list(m2.graph.node) + [if2_node], "else1", [], make_outs("if2_"), initializer=list(m2.graph.initializer))
if1_node = helper.make_node("If", inputs=[ok1_t], outputs=["if1_x", "if1_y", "if1_z", "if1_c"], then_branch=then1_g, else_branch=else1_g)

# Outer If0 (after s0):
then0_g = helper.make_graph(id_nodes([cx0_t, cy0_t, cz0_t, cur0_t], "t0_"), "then0", [], make_outs("t0_"))
else0_g = helper.make_graph(list(m1.graph.node) + [if1_node], "else0", [], make_outs("if1_"), initializer=list(m1.graph.initializer))
if0_node = helper.make_node("If", inputs=[ok0_t], outputs=["coil_x_n", "coil_y_n", "coil_z_n", "currents"], then_branch=then0_g, else_branch=else0_g)

final_outs = [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
]
final_graph = helper.make_graph(
    list(m0.graph.node) + [if0_node],
    "flow_pcg_cascade",
    list(m0.graph.input),
    final_outs,
    initializer=list(m0.graph.initializer),
)
final_model = helper.make_model(final_graph, opset_imports=m0.opset_import, ir_version=m0.ir_version)
meta = final_model.metadata_props.add()
meta.key, meta.value = "supported_tracks", "fixed_shape"
onnx.checker.check_model(final_model)
out_path = Path.home() / "coilstellaration-work" / "flow_pcg_cascade.onnx"
onnx.save(final_model, str(out_path))
print("Saved & checked", out_path)
