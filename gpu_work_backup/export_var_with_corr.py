import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_var import make_var_tokens, forward_var
from train_corrector_var import diag_var, apply_corr_var

base_ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v6_best.pkl", "rb"))
base_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), base_ckpt["params"])
corr_ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/corrector_var_best.pkl", "rb"))
corr_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), corr_ckpt["params"])
print("Loaded base v6:", base_ckpt.get("val_strict"), "corr:", corr_ckpt.get("val_strict"), "step:", corr_ckpt.get("step"))

def infer_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    toks, _, _, _, _, _ = make_var_tokens(b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(base_p, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    ci = cur / (1e5 * R0)
    for _ in range(2):
        gf, sf = diag_var(cm, ci, b_rcos, b_zsin, reqs[:4], nfp, ncoils, mask_c, mr_unit, R0)
        cm, ci = apply_corr_var(corr_p, toks, cm, ci, gf, sf, mask_c)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, ci * 1e5 * R0

m = to_onnx(infer_fn, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int32),
    jax.ShapeDtypeStruct((), jnp.int32),
], model_name="coil_equiv_var_v6_corr", opset=17)

def rename_var_rec(g, old, new):
    for node in g.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = new
        for i, x in enumerate(node.output):
            if x == old: node.output[i] = new
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                rename_var_rec(attr.g, old, new)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    rename_var_rec(sg, old, new)

in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "nfp_i32", "ncoils_i32"]
for inp, nm in zip(m.graph.input, in_names):
    old = inp.name; inp.name = nm
    rename_var_rec(m.graph, old, nm)

m.graph.input[3].name = "n_field_periods"
m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
m.graph.input[4].name = "n_coils_per_half_period"
m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
m.graph.node.insert(0, helper.make_node("Cast", ["n_coils_per_half_period"], ["ncoils_i32"], to=TensorProto.INT32, name="cast_nc"))
m.graph.node.insert(0, helper.make_node("Cast", ["n_field_periods"], ["nfp_i32"], to=TensorProto.INT32, name="cast_nfp"))

def fix_reduces(g, inits):
    for n in g.node:
        if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
            axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
            if isinstance(axes, int): axes = [axes]
            n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
            del n.input[1]
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                sub = dict(inits); sub.update({i.name: i for i in attr.g.initializer})
                fix_reduces(attr.g, sub)

fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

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
    if arr.dtype == np.float32 and arr.nbytes >= 100_000:
        wname = init.name
        del m.graph.initializer[idx]
        hname = wname + "_f16"
        m.graph.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
        m.graph.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))

m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape,variable_shape"))
out = "/home/noe/coilstellaration-work/coil_equiv_var_v6_corr.onnx"
onnx.save(m, out)
print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
