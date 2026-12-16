import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from onnx import helper, TensorProto

from train_direct_blend import forward_direct_blend
from export_pcg_v2 import make_stage_v2, precompute_halfperiod_surf, R_sym
import train_step4_v3_nedo as base

ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v2_best.pkl", "rb"))
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])

cos_a24, sin_a24, dcos_dth24, dcos_dze24, dsin_dth24, dsin_dze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)
bases_bs24 = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc24 = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv24 = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
B_bs24, dB_bs24 = jnp.asarray(bases_bs24[0], jnp.float32), jnp.asarray(bases_bs24[1], jnp.float32)
B_cc24 = jnp.asarray(bases_cc24[0], jnp.float32)
dB_cv24, d2B_cv24 = jnp.asarray(bases_cv24[1], jnp.float32), jnp.asarray(bases_cv24[2], jnp.float32)
dt_24 = jnp.float32(2.0 * np.pi / 32)
mask_cc24 = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, 96, 30, 96)).reshape(5 * 96, 30 * 96)

def check_feasible_24(xv, rc_n, zs_n, reqs):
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
    acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * 96)
    acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * 96)
    acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * 96)
    d2_cc = (ccx.T - acx) ** 2 + (ccy.T - acy) ** 2 + (ccz.T - acz) ** 2 + mask_cc24
    min_cc = jnp.sqrt(jnp.min(d2_cc) + 1e-10) / mr_unit
    d2_cp = (sx - acx) ** 2 + (sy - acy) ** 2 + (sz - acz) ** 2
    min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv24, cm[:, 1, :] @ dB_cv24, cm[:, 2, :] @ dB_cv24
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv24, cm[:, 1, :] @ d2B_cv24, cm[:, 2, :] @ d2B_cv24
    cx_x = dcy * d2z - dcz * d2y
    cx_y = dcz * d2x - dcx * d2z
    cx_z = dcx * d2y - dcy * d2x
    spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
    curv = jnp.sqrt(cx_x * cx_x + cx_y * cx_y + cx_z * cx_z + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_unit
    max_cv = jnp.max(curv)

    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs24).reshape(1, 5 * 32), (cm[:, 1, :] @ B_bs24).reshape(1, 5 * 32), (cm[:, 2, :] @ B_bs24).reshape(1, 5 * 32)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24, (cm[:, 1, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24, (cm[:, 2, :] @ dB_bs24).reshape(1, 5 * 32) * dt_24
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * 32)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * 32)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * 32)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * 32)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * 32)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * 32)
    I_rep = jnp.repeat(jnp.array([1.0,-1.0,1.0,-1.0,1.0,-1.0], jnp.float32)[:, None] * ci[None, :], 32, axis=1).reshape(1, 30 * 32)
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

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

def init_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_direct_blend(params, b_rcos, b_zsin, reqs)
    cm_n = jnp.stack([cx, cy, cz], axis=1) / R0
    x0 = jnp.concatenate([cm_n.reshape(-1), cur / (1e5 * R0)])
    ok = check_feasible_24(x0, rc_n, zs_n, reqs)
    return x0 * 1.0, rc_n * 1.0, zs_n * 1.0, R0 * 1.0, ok, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

specs_init = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
m_init = to_onnx(init_fn, specs_init, model_name="init")
in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
for idx, nm in enumerate(in_names):
    old = m_init.graph.input[idx].name
    m_init.graph.input[idx].name = nm
    for node in m_init.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = nm
init_out_names = [o.name for o in m_init.graph.output]
# init_out_names: [x0, rc_n, zs_n, R0, ok, cx, cy, cz, cur]

def export_hybrid(name, n16, n24, n30):
    def pcg_fn(x0, rc_n, zs_n, reqs, R0):
        x = x0
        w = jnp.ones(4, jnp.float32)
        lam = jnp.float32(0.05)
        if n16 > 0: x, w, lam = pcg_16(x, w, lam, rc_n, zs_n, reqs, n16)
        if n24 > 0: x, w, lam = pcg_24(x, w, lam, rc_n, zs_n, reqs, n24)
        if n30 > 0: x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, reqs, n30)
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return cm_f[:, 0, :] * 1.0, cm_f[:, 1, :] * 1.0, cm_f[:, 2, :] * 1.0, cur_f * 1.0

    m_pcg = to_onnx(pcg_fn, [
        jax.ShapeDtypeStruct((230,), jnp.float32),
        jax.ShapeDtypeStruct((45,), jnp.float32),
        jax.ShapeDtypeStruct((45,), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
    ], model_name=name + "_pcg")

    g_init = onnx.ModelProto()
    g_init.CopyFrom(m_init)
    x0_t, rcn_t, zsn_t, R0_t, ok_t, cx_t, cy_t, cz_t, cur_t = init_out_names

    pcg_in_map = {
        m_pcg.graph.input[0].name: x0_t,
        m_pcg.graph.input[1].name: rcn_t,
        m_pcg.graph.input[2].name: zsn_t,
        m_pcg.graph.input[3].name: "requirement_metrics",
        m_pcg.graph.input[4].name: R0_t,
    }
    prefix_graph(m_pcg.graph, "pcg_", pcg_in_map)

    then_outs = [
        helper.make_tensor_value_info("then_x", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("then_z", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("then_c", TensorProto.FLOAT, [5]),
    ]
    then_nodes = [
        helper.make_node("Identity", [cx_t], ["then_x"]),
        helper.make_node("Identity", [cy_t], ["then_y"]),
        helper.make_node("Identity", [cz_t], ["then_z"]),
        helper.make_node("Identity", [cur_t], ["then_c"]),
    ]
    then_graph = helper.make_graph(then_nodes, "then_branch", [], then_outs)

    else_outs = list(m_pcg.graph.output)
    else_graph = helper.make_graph(
        list(m_pcg.graph.node), "else_branch", [], else_outs, initializer=list(m_pcg.graph.initializer)
    )

    if_node = helper.make_node(
        "If",
        inputs=[ok_t],
        outputs=["coil_x_n", "coil_y_n", "coil_z_n", "currents"],
        then_branch=then_graph,
        else_branch=else_graph,
    )
    final_outs = [
        helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
    ]
    final_graph = helper.make_graph(
        list(g_init.graph.node) + [if_node],
        name,
        list(g_init.graph.input),
        final_outs,
        initializer=list(g_init.graph.initializer),
    )
    final_model = helper.make_model(final_graph, opset_imports=g_init.opset_import, ir_version=g_init.ir_version)
    mp = final_model.metadata_props.add()
    mp.key, mp.value = "supported_tracks", "fixed_shape"
    out = Path.home() / "coilstellaration-work" / f"{name}.onnx"
    onnx.save(final_model, str(out))
    print("Saved", out)

export_hybrid("direct_v2_pcg_fast", 2, 2, 0)
export_hybrid("direct_v2_pcg_med", 3, 4, 3)
