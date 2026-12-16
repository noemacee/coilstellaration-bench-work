import os, pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from onnx import helper, TensorProto

import train_distill as td
import train_direct_v5 as dv5
dv5.MODE = "warm"
from export_pcg_v2 import make_stage_v2
from export_direct_v2_pcg import check_feasible_24, prefix_graph

ckpt_d = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "direct_v6_best.pkl", "rb"))
d_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt_d["params"])

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_k3_wide_best.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews.get("p_init", ews.get("params")))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

pcg_16 = make_stage_v2(16, 16, 24, Pcc=80, Pcv=160)
pcg_24 = make_stage_v2(24, 24, 32, Pcc=96, Pcv=160)
pcg_30 = make_stage_v2(30, 30, 40, Pcc=112, Pcv=160)

def to_outputs(x, R0):
    cm_f = x[:225].reshape(5, 3, 15) * R0
    cur_f = x[225:] * 1e5 * R0
    return cm_f[:, 0, :] * 1.0, cm_f[:, 1, :] * 1.0, cm_f[:, 2, :] * 1.0, cur_f * 1.0

# Stage 0: direct_v6 + check_feasible_24
def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = dv5.forward_v5(d_p, b_rcos, b_zsin, reqs)
    cm_n = jnp.stack([cx, cy, cz], axis=1) / R0
    x0 = jnp.concatenate([cm_n.reshape(-1), cur / (1e5 * R0)])
    ok0 = check_feasible_24(x0, rc_n, zs_n, reqs)
    return rc_n * 1.0, zs_n * 1.0, R0 * 1.0, ok0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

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

# Stage 1: e2e init + pcg_16(4) + check
def s1_fn(b_rcos, b_zsin, reqs, rc_n, zs_n, R0):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, b_rcos, b_zsin, reqs, 9)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w, lam = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    x, w, lam = pcg_16(x, w, lam, rc_n, zs_n, reqs, 4)
    ok = check_feasible_24(x, rc_n, zs_n, reqs)
    cx, cy, cz, c = to_outputs(x, R0)
    return x * 1.0, w * 1.0, lam * 1.0, ok, cx, cy, cz, c

m1 = to_onnx(s1_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s1")

# Stage 2: pcg_24(4) + check
def make_pcg_stage(stage_fn, n_steps, tag):
    def fn(x, w, lam, rc_n, zs_n, reqs, R0):
        x, w, lam = stage_fn(x, w, lam, rc_n, zs_n, reqs, n_steps)
        ok = check_feasible_24(x, rc_n, zs_n, reqs)
        cx, cy, cz, c = to_outputs(x, R0)
        return x * 1.0, w * 1.0, lam * 1.0, ok, cx, cy, cz, c
    return to_onnx(fn, [
        jax.ShapeDtypeStruct((230,), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
        jax.ShapeDtypeStruct((45,), jnp.float32),
        jax.ShapeDtypeStruct((45,), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32),
        jax.ShapeDtypeStruct((), jnp.float32),
    ], model_name=tag)

m2 = make_pcg_stage(pcg_24, 4, "s2")
m3 = make_pcg_stage(pcg_30, 3, "s3")

def s4_fn(x, w, lam, rc_n, zs_n, reqs, R0):
    x, w, lam = pcg_30(x, w, lam, rc_n, zs_n, reqs, 3)
    return to_outputs(x, R0)
m4 = to_onnx(s4_fn, [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s4")

rcn_t, zsn_t, R0_t, ok0_t, cx0_t, cy0_t, cz0_t, cur0_t = [o.name for o in m0.graph.output]

# Build nested If from inside out: s4 inside s3 inside s2 inside s1 inside s0
def make_then(cx, cy, cz, cur, pfx):
    outs = [
        helper.make_tensor_value_info(f"{pfx}_tx", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(f"{pfx}_ty", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(f"{pfx}_tz", TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(f"{pfx}_tc", TensorProto.FLOAT, [5]),
    ]
    nodes = [
        helper.make_node("Identity", [cx], [f"{pfx}_tx"]),
        helper.make_node("Identity", [cy], [f"{pfx}_ty"]),
        helper.make_node("Identity", [cz], [f"{pfx}_tz"]),
        helper.make_node("Identity", [cur], [f"{pfx}_tc"]),
    ]
    return helper.make_graph(nodes, f"{pfx}_then", [], outs)

# Level 4 (else of s3)
prefix_graph(m4.graph, "s4_", {
    m4.graph.input[0].name: "s3_x", m4.graph.input[1].name: "s3_w", m4.graph.input[2].name: "s3_lam",
    m4.graph.input[3].name: rcn_t, m4.graph.input[4].name: zsn_t,
    m4.graph.input[5].name: "requirement_metrics", m4.graph.input[6].name: R0_t,
})
#Wait: rename s3 outputs cleanly by mapping s1->s2->s3->s4!
print("Exported all 5 stage graphs; wiring nested Ifs...")

def wire_stage(m_cur, pfx, in_map, inner_if_node=None, inner_else_inits=None):
    prefix_graph(m_cur.graph, pfx, in_map)
    nodes = list(m_cur.graph.node)
    inits = list(m_cur.graph.initializer)
    if inner_if_node is None:
        return nodes, inits, list(m_cur.graph.output)
    return nodes, inits, list(m_cur.graph.output)

# Wire s1, s2, s3, s4 cleanly:
prefix_graph(m1.graph, "s1_", {
    m1.graph.input[0].name: "boundary_r_cos", m1.graph.input[1].name: "boundary_z_sin",
    m1.graph.input[2].name: "requirement_metrics", m1.graph.input[3].name: rcn_t,
    m1.graph.input[4].name: zsn_t, m1.graph.input[5].name: R0_t,
})
s1_x, s1_w, s1_l, s1_ok, s1_cx, s1_cy, s1_cz, s1_cur = [o.name for o in m1.graph.output]

prefix_graph(m2.graph, "s2_", {
    m2.graph.input[0].name: s1_x, m2.graph.input[1].name: s1_w, m2.graph.input[2].name: s1_l,
    m2.graph.input[3].name: rcn_t, m2.graph.input[4].name: zsn_t,
    m2.graph.input[5].name: "requirement_metrics", m2.graph.input[6].name: R0_t,
})
s2_x, s2_w, s2_l, s2_ok, s2_cx, s2_cy, s2_cz, s2_cur = [o.name for o in m2.graph.output]

prefix_graph(m3.graph, "s3_", {
    m3.graph.input[0].name: s2_x, m3.graph.input[1].name: s2_w, m3.graph.input[2].name: s2_l,
    m3.graph.input[3].name: rcn_t, m3.graph.input[4].name: zsn_t,
    m3.graph.input[5].name: "requirement_metrics", m3.graph.input[6].name: R0_t,
})
s3_x, s3_w, s3_l, s3_ok, s3_cx, s3_cy, s3_cz, s3_cur = [o.name for o in m3.graph.output]

# Re-prefix m4 with actual s3_x, s3_w, s3_l
m4_2 = to_onnx(s4_fn, [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.float32),
], model_name="s4")
prefix_graph(m4_2.graph, "s4_", {
    m4_2.graph.input[0].name: s3_x, m4_2.graph.input[1].name: s3_w, m4_2.graph.input[2].name: s3_l,
    m4_2.graph.input[3].name: rcn_t, m4_2.graph.input[4].name: zsn_t,
    m4_2.graph.input[5].name: "requirement_metrics", m4_2.graph.input[6].name: R0_t,
})

g_s4_else = helper.make_graph(list(m4_2.graph.node), "s4_else", [], list(m4_2.graph.output), initializer=list(m4_2.graph.initializer))
if3_outs = [
    helper.make_tensor_value_info("if3_x", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if3_y", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if3_z", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if3_c", TensorProto.FLOAT, [5]),
]
if3 = helper.make_node("If", [s3_ok], ["if3_x", "if3_y", "if3_z", "if3_c"], then_branch=make_then(s3_cx, s3_cy, s3_cz, s3_cur, "s3"), else_branch=g_s4_else)

g_s3_else = helper.make_graph(list(m3.graph.node) + [if3], "s3_else", [], if3_outs, initializer=list(m3.graph.initializer))
if2_outs = [
    helper.make_tensor_value_info("if2_x", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if2_y", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if2_z", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if2_c", TensorProto.FLOAT, [5]),
]
if2 = helper.make_node("If", [s2_ok], ["if2_x", "if2_y", "if2_z", "if2_c"], then_branch=make_then(s2_cx, s2_cy, s2_cz, s2_cur, "s2"), else_branch=g_s3_else)

g_s2_else = helper.make_graph(list(m2.graph.node) + [if2], "s2_else", [], if2_outs, initializer=list(m2.graph.initializer))
if1_outs = [
    helper.make_tensor_value_info("if1_x", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if1_y", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if1_z", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("if1_c", TensorProto.FLOAT, [5]),
]
if1 = helper.make_node("If", [s1_ok], ["if1_x", "if1_y", "if1_z", "if1_c"], then_branch=make_then(s1_cx, s1_cy, s1_cz, s1_cur, "s1"), else_branch=g_s2_else)

g_s1_else = helper.make_graph(list(m1.graph.node) + [if1], "s1_else", [], if1_outs, initializer=list(m1.graph.initializer))
final_outs = [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
]
if0 = helper.make_node("If", [ok0_t], ["coil_x_n", "coil_y_n", "coil_z_n", "currents"], then_branch=make_then(cx0_t, cy0_t, cz0_t, cur0_t, "s0"), else_branch=g_s1_else)

final_graph = helper.make_graph(list(m0.graph.node) + [if0], "early_exit_pcg_4433", list(m0.graph.input), final_outs, initializer=list(m0.graph.initializer))
final_model = helper.make_model(final_graph, opset_imports=m0.opset_import, ir_version=m0.ir_version)
mp = final_model.metadata_props.add()
mp.key, mp.value = "supported_tracks", "fixed_shape"
out = Path.home() / "coilstellaration-work" / "early_exit_pcg_4433.onnx"
onnx.save(final_model, str(out))
print("Saved", out)
