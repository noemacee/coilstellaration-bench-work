import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx

from train_coil_equiv_v9 import forward_v9
from train_coil_equiv_var import make_var_tokens
from train_l2o_fixed import phys_grad_and_viol, step_net_fwd

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
sp = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/l2o_fixed_best.pkl", "rb"))["params"])

def l2o_forward(b_rcos, b_zsin, reqs):
    q = reqs[:4]
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, q)
    _, _, _, R0, mr_u, _ = make_var_tokens(b_rcos, b_zsin, q, jnp.int32(3), jnp.int32(5))
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    ci = cur / (1e5 * R0)
    for k in range(6):
        gcm, gci, v4 = phys_grad_and_viol(cm, ci, rc_n, zs_n, q, mr_u)
        gcm = jnp.nan_to_num(gcm, 0.0); gci = jnp.nan_to_num(gci, 0.0); v4 = jnp.nan_to_num(v4, 1.0)
        cm, ci = step_net_fwd(sp, cm, ci, gcm, gci, v4, q, k)
    cm_f = cm * R0; cur_f = ci * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

print("Tracing l2o_fixed...", flush=True)
m = to_onnx(l2o_forward, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
], model_name="l2o_fixed", opset=17)

def rename_var_rec(g, old, new):
    for node in g.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = new
        for i, x in enumerate(node.output):
            if x == old: node.output[i] = new

for inp, nm in zip(m.graph.input, ["boundary_r_cos", "boundary_z_sin", "requirement_metrics"]):
    old = inp.name; inp.name = nm; rename_var_rec(m.graph, old, nm)
for outp, nm in zip(m.graph.output, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = outp.name; outp.name = nm; rename_var_rec(m.graph, old, nm)

def fix_reduces(g, inits):
    for n in g.node:
        if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
            axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
            if isinstance(axes, int): axes = [axes]
            n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
            del n.input[1]
fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

for idx in range(len(m.graph.initializer) - 1, -1, -1):
    init = m.graph.initializer[idx]; arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.nbytes >= 400_000:
        wname = init.name; del m.graph.initializer[idx]; hname = wname + "_f16"
        m.graph.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
        m.graph.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))

m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
out = "/home/noe/coilstellaration-work/l2o_fixed.onnx"
onnx.save(m, out)
print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
