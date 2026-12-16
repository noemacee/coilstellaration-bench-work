import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_v9 import forward_v9

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]

src_16 = src_c.replace("precompute_halfperiod_surf(5, 9, 30, 30, 3)", "precompute_halfperiod_surf(5, 9, 16, 16, 3)")
src_16 = src_16.replace("n_pts=40", "n_pts=24").replace("5 * 40", "5 * 24").replace("30 * 40", "30 * 24").replace(", 40)", ", 24)").replace("/ 40", "/ 24")
src_16 = src_16.replace("n_pts=160", "n_pts=96")
src_16 = src_16.replace("1.02", "1.06").replace("0.98", "0.82").replace("0.92", "0.84")
ns16 = {}; exec(src_16, ns16); chk16 = ns16["check_feasible_30"]

v20_p = jax.tree_util.tree_map(
    lambda x: jnp.asarray(x, jnp.float32),
    pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"],
)

def fast_prop_fn(b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, reqs)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok16 = chk16(xv, rc_n, zs_n, reqs)
    return ok16, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

m0 = to_onnx(fast_prop_fn, [
    jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
], model_name="fast_prop", opset=17)

in_names0 = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics"]
for inp, nm in zip(m0.graph.input, in_names0):
    old = inp.name; inp.name = nm
    for node in m0.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm

# Fix opset-17 ReduceMean/Min/Max inside m0
inits0 = {i.name: i for i in m0.graph.initializer}
for n in m0.graph.node:
    if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits0:
        axes = numpy_helper.to_array(inits0[n.input[1]]).tolist()
        if isinstance(axes, int): axes = [axes]
        n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
        del n.input[1]

# Shrink 7.53MB float32 mask_cc in m0 (shape (560, 3360)) via Expand + Reshape
for idx, init in enumerate(list(m0.graph.initializer)):
    arr = numpy_helper.to_array(init)
    if arr.shape == (560, 3360) and arr.dtype == np.float32:
        tname = init.name
        del m0.graph.initializer[idx]
        small = (np.eye(5, 30, dtype=np.float32) * 1e6)[:, None, :, None]
        m0.graph.initializer.append(numpy_helper.from_array(small, name="m0_mask_small"))
        m0.graph.initializer.append(numpy_helper.from_array(np.array([5, 112, 30, 112], dtype=np.int64), name="m0_mask_exp_s"))
        m0.graph.initializer.append(numpy_helper.from_array(np.array([560, 3360], dtype=np.int64), name="m0_mask_res_s"))
        m0.graph.node.insert(0, helper.make_node("Reshape", ["m0_mask_exp_out", "m0_mask_res_s"], [tname], name="m0_mask_res"))
        m0.graph.node.insert(0, helper.make_node("Expand", ["m0_mask_small", "m0_mask_exp_s"], ["m0_mask_exp_out"], name="m0_mask_exp"))
        print("Shrunk mask_cc:", tname)
        break

# Quantize large float32 weights in m0 (>= 500KB) to int8 * per-column scale
for idx in range(len(m0.graph.initializer) - 1, -1, -1):
    init = m0.graph.initializer[idx]
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.ndim == 2 and arr.nbytes >= 500_000:
        wname = init.name
        scale = np.maximum(np.max(np.abs(arr), axis=0, keepdims=True) / 127.0, 1e-8).astype(np.float32)
        q = np.clip(np.round(arr / scale), -127, 127).astype(np.int8)
        del m0.graph.initializer[idx]
        q_name = wname + "_q8"
        s_name = wname + "_s32"
        c_name = wname + "_f32"
        m0.graph.initializer.append(numpy_helper.from_array(q, name=q_name))
        m0.graph.initializer.append(numpy_helper.from_array(scale, name=s_name))
        m0.graph.node.insert(0, helper.make_node("Mul", [c_name, s_name], [wname], name=wname+"_mul"))
        m0.graph.node.insert(0, helper.make_node("Cast", [q_name], [c_name], to=TensorProto.FLOAT, name=wname+"_cast"))

# Wrap m0 inside If(reqs[3] >= 0.032) so tight shapes skip v20 + chk16 completely
nq = onnx.load("/home/noe/coilstellaration-work/nannaqin_hf/model.onnx")

gate_idx = numpy_helper.from_array(np.array([3], dtype=np.int64), name="gate_idx3")
gate_thr = numpy_helper.from_array(np.array([0.032], dtype=np.float32), name="gate_thr")
gate_nodes = [
    helper.make_node("Reshape", ["requirement_metrics", "gate_flat_shape"], ["req_flat"], name="gate_res"),
    helper.make_node("Gather", ["req_flat", "gate_idx3"], ["req_fe_1"], axis=0, name="gate_gath"),
    helper.make_node("Squeeze", ["req_fe_1", "gate_sq_ax"], ["req_fe"], name="gate_sq"),
    helper.make_node("GreaterOrEqual", ["req_fe", "gate_thr_s"], ["run_fast_prop"], name="gate_ge"),
]
gate_inits = [
    gate_idx,
    numpy_helper.from_array(np.array([4], dtype=np.int64), name="gate_flat_shape"),
    numpy_helper.from_array(np.array([0], dtype=np.int64), name="gate_sq_ax"),
    numpy_helper.from_array(np.array(0.032, dtype=np.float32), name="gate_thr_s"),
]

ok16_t, cx_t, cy_t, cz_t, cur_t = [o.name for o in m0.graph.output]
fast_then_outs = [
    helper.make_tensor_value_info(ok16_t, TensorProto.BOOL, []),
    helper.make_tensor_value_info(cx_t, TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info(cy_t, TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info(cz_t, TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info(cur_t, TensorProto.FLOAT, [5]),
]
fast_then_g = helper.make_graph(list(m0.graph.node), "fast_then", [], fast_then_outs, initializer=list(m0.graph.initializer))

z_bool = numpy_helper.from_array(np.array(False, dtype=np.bool_), name="z_bool")
z_coils = numpy_helper.from_array(np.zeros((5,15), dtype=np.float32), name="z_coils")
z_cur = numpy_helper.from_array(np.zeros((5,), dtype=np.float32), name="z_cur")
fast_else_outs = [
    helper.make_tensor_value_info("f_ok", TensorProto.BOOL, []),
    helper.make_tensor_value_info("f_x", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("f_y", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("f_z", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("f_c", TensorProto.FLOAT, [5]),
]
fast_else_g = helper.make_graph([
    helper.make_node("Constant", [], ["f_ok"], value=z_bool),
    helper.make_node("Constant", [], ["f_x"], value=z_coils),
    helper.make_node("Constant", [], ["f_y"], value=z_coils),
    helper.make_node("Constant", [], ["f_z"], value=z_coils),
    helper.make_node("Constant", [], ["f_c"], value=z_cur),
], "fast_else", [], fast_else_outs)

if_gate = helper.make_node("If", ["run_fast_prop"], ["ok16", "v20_x", "v20_y", "v20_z", "v20_c"], then_branch=fast_then_g, else_branch=fast_else_g)

# Main If(ok16): then v20 else nq.graph
then_v20_g = helper.make_graph([
    helper.make_node("Identity", ["v20_x"], ["t_x"]),
    helper.make_node("Identity", ["v20_y"], ["t_y"]),
    helper.make_node("Identity", ["v20_z"], ["t_z"]),
    helper.make_node("Identity", ["v20_c"], ["t_c"]),
], "then_v20", [], [
    helper.make_tensor_value_info("t_x", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_y", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_z", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_c", TensorProto.FLOAT, [5]),
])

# Quantize fp16 proposal_net weights in nq.graph to int8*scale (-7.2MB -> <45MB)
for idx in range(len(nq.graph.initializer) - 1, -1, -1):
    init = nq.graph.initializer[idx]
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float16 and arr.ndim == 2 and arr.nbytes >= 300_000:
        wname = init.name
        arr_f = arr.astype(np.float32)
        scale = np.maximum(np.max(np.abs(arr_f), axis=0, keepdims=True) / 127.0, 1e-8).astype(np.float16)
        q = np.clip(np.round(arr_f / scale.astype(np.float32)), -127, 127).astype(np.int8)
        del nq.graph.initializer[idx]
        q_name, s_name, c_name = wname + "_nq8", wname + "_ns16", wname + "_nf16"
        nq.graph.initializer.append(numpy_helper.from_array(q, name=q_name))
        nq.graph.initializer.append(numpy_helper.from_array(scale, name=s_name))
        nq.graph.node.insert(0, helper.make_node("Mul", [c_name, s_name], [wname], name=wname+"_nmul"))
        nq.graph.node.insert(0, helper.make_node("Cast", [q_name], [c_name], to=TensorProto.FLOAT16, name=wname+"_ncast"))

else_nq_g = helper.make_graph(list(nq.graph.node), "else_nq", [], [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
], initializer=list(nq.graph.initializer))

if_main = helper.make_node("If", ["ok16"], ["coil_x_n", "coil_y_n", "coil_z_n", "currents"], then_branch=then_v20_g, else_branch=else_nq_g)

final_g = helper.make_graph(
    gate_nodes + [if_gate, if_main],
    "v20_chk16_gated_nq",
    list(nq.graph.input),
    list(nq.graph.output)[:4],
    initializer=gate_inits,
)
final_m = helper.make_model(final_g, opset_imports=nq.opset_import, ir_version=nq.ir_version)
final_m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
out = "/home/noe/coilstellaration-work/v20_chk16_gated_nq.onnx"
onnx.save(final_m, out)
sz = os.path.getsize(out)
print(f"Saved {out}: {sz:,} bytes ({sz/1e6:.2f} MB, {sz/(1024*1024):.2f} MiB)", flush=True)
