import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import jax, jax.numpy as jnp
import onnx
from onnx import helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_v9 import forward_v9

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]

src_16 = src_c.replace("precompute_halfperiod_surf(5, 9, 30, 30, 3)", "precompute_halfperiod_surf(5, 9, 16, 16, 3)")
src_16 = src_16.replace("n_pts=40", "n_pts=24").replace("5 * 40", "5 * 24").replace("30 * 40", "30 * 24").replace(", 40)", ", 24)").replace("/ 40", "/ 24")
src_16 = src_16.replace("n_pts=160", "n_pts=96")
# Conservative margins for 16x16x24 check so false-positive rate = 0
src_16 = src_16.replace("1.02", "1.06").replace("0.98", "0.90").replace("0.92", "0.84")
ns16 = {}; exec(src_16, ns16); chk16 = ns16["check_feasible_30"]

v20_p = jax.tree_util.tree_map(
    lambda x: jnp.asarray(x, jnp.float32),
    pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"],
)

def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, reqs)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    # Gate chk16: skip expensive check on ultra-tight field error targets where v20 has 0% pass
    # Wait: let us first test without reqs gate or with loose gate; test chk16 directly first!
    ok16 = chk16(xv, rc_n, zs_n, reqs)
    return ok16, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

m0 = to_onnx(s0_fn, [
    jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64),
], model_name="s0", opset=17)

in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
for inp, nm in zip(m0.graph.input, in_names):
    old = inp.name; inp.name = nm
    for node in m0.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm

ok16_t, cx_t, cy_t, cz_t, cur_t = [o.name for o in m0.graph.output]

# Load full NannaQin model as the else_branch of If(ok16_t)
nq = onnx.load("/home/noe/coilstellaration-work/nannaqin_hf/model.onnx")

then_outs = [
    helper.make_tensor_value_info("t_x", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_y", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_z", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("t_c", TensorProto.FLOAT, [5]),
]
then_g = helper.make_graph([
    helper.make_node("Identity", [cx_t], ["t_x"]),
    helper.make_node("Identity", [cy_t], ["t_y"]),
    helper.make_node("Identity", [cz_t], ["t_z"]),
    helper.make_node("Identity", [cur_t], ["t_c"]),
], "then_v20", [], then_outs)

# nq.graph becomes else_branch (with inputs removed since they come from outer scope)
else_outs = [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
]
else_g = helper.make_graph(
    list(nq.graph.node),
    "else_nq",
    [],
    else_outs,
    initializer=list(nq.graph.initializer),
)

if_node = helper.make_node(
    "If",
    inputs=[ok16_t],
    outputs=["coil_x_n", "coil_y_n", "coil_z_n", "currents"],
    then_branch=then_g,
    else_branch=else_g,
)

final_outs = [
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, [5]),
]
final_g = helper.make_graph(
    list(m0.graph.node) + [if_node],
    "v20_chk16_nq",
    list(m0.graph.input),
    final_outs,
    initializer=list(m0.graph.initializer),
)
final_m = helper.make_model(final_g, opset_imports=nq.opset_import, ir_version=nq.ir_version)
final_m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
out = "/home/noe/coilstellaration-work/v20_chk16_nq_raw.onnx"
onnx.save(final_m, out)
print("Saved", out, "MB:", os.path.getsize(out)/1e6, flush=True)
