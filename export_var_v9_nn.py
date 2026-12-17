import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_var import forward_var

ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v9_distill_best.pkl", "rb"))
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
print("Loaded coil_equiv_var_v6_best, val_strict:", ckpt.get("val_strict"))

def infer_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    cx, cy, cz, cur, _, _, _ = forward_var(params, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    return cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

m = to_onnx(infer_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int32),
    jax.ShapeDtypeStruct((), jnp.int32),
], model_name="coil_equiv_var_v6", opset=17)

in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "nfp_i32", "ncoils_i32"]
for inp, nm in zip(m.graph.input, in_names):
    old = inp.name; inp.name = nm
    for node in m.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm

# Replace last two inputs with int64 inputs + Cast to int32
m.graph.input[3].name = "n_field_periods"
m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
m.graph.input[4].name = "n_coils_per_half_period"
m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
m.graph.node.insert(0, helper.make_node("Cast", ["n_coils_per_half_period"], ["ncoils_i32"], to=TensorProto.INT32, name="cast_nc"))
m.graph.node.insert(0, helper.make_node("Cast", ["n_field_periods"], ["nfp_i32"], to=TensorProto.INT32, name="cast_nfp"))

inits = {i.name: i for i in m.graph.initializer}
for n in m.graph.node:
    if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
        axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
        if isinstance(axes, int): axes = [axes]
        n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
        del n.input[1]

raw_outs = [o.name for o in m.graph.output]
m.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name="sl_start"))
m.graph.initializer.append(numpy_helper.from_array(np.array([0], dtype=np.int64), name="sl_axis"))
m.graph.node.append(helper.make_node("Unsqueeze", ["n_coils_per_half_period", "sl_axis"], ["sl_end"], name="sl_unsq"))

final_names = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]
for raw, fin in zip(raw_outs, final_names):
    m.graph.node.append(helper.make_node("Slice", [raw, "sl_start", "sl_end", "sl_axis"], [fin], name=f"sl_{fin}"))

del m.graph.output[:]
m.graph.output.extend([
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, ["n_coils"]),
])

for idx in range(len(m.graph.initializer) - 1, -1, -1):
    init = m.graph.initializer[idx]
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.nbytes >= 200_000:
        wname = init.name
        del m.graph.initializer[idx]
        hname = wname + "_f16"
        m.graph.initializer.append(numpy_helper.from_array(arr.astype(np.float16), name=hname))
        m.graph.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))

m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape,variable_shape"))
out = "/home/noe/coilstellaration-work/coil_equiv_var_v9.onnx"
onnx.save(m, out)
print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
