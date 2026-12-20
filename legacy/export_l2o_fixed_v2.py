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
from train_l2o_fixed_v2 import phys_grad_and_viol_v2, step_net_fwd, solve_5x5_currents

# Import check_x0_exit from export_fresh_lm_fixed_v13
with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_exit = src_c.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    "return (min_cc >= reqs[0] * 1.008) & (min_cp >= reqs[1] * 1.008) & (max_cv <= reqs[2] * 0.985) & (max_fe <= reqs[3] * 0.98)"
)
ns_exit = {}; exec(src_exit, ns_exit); check_x0_exit = ns_exit["check_feasible_30"]

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
sp = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/l2o_fixed_v2_best.pkl", "rb"))["params"])

def l2o_forward(b_rcos, b_zsin, reqs, nfp, ncoils):
    q = reqs[:4]
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, q)
    _, _, _, R0, mr_u, _ = make_var_tokens(b_rcos, b_zsin, q, jnp.int32(3), jnp.int32(5))
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cm0 = jnp.stack([cx, cy, cz], axis=1) / R0
    ci0 = cur / (1e5 * R0)
    x0 = jnp.concatenate([cm0.reshape(225), ci0])
    ok0 = check_x0_exit(x0, rc_n, zs_n, q)

    def run_l2o(_):
        def cond(c): return c[2] < 6
        def body(c):
            cm, ci, k = c
            gcm, gci, v4 = phys_grad_and_viol_v2(cm, ci, rc_n, zs_n, q, mr_u)
            gcm = jnp.nan_to_num(gcm, 0.0); gci = jnp.nan_to_num(gci, 0.0); v4 = jnp.nan_to_num(v4, 1.0)
            cm, ci_raw = step_net_fwd(sp, cm, ci, gcm, gci, v4, q, k)
            ci = solve_5x5_currents(cm, rc_n, zs_n, ci_raw)
            return cm.astype(jnp.float32), ci.astype(jnp.float32), k + 1
        cm_out, ci_out, _ = jax.lax.while_loop(cond, body, (cm0, ci0, jnp.int32(0)))
        return cm_out.astype(jnp.float32), ci_out.astype(jnp.float32)

    cm_f, ci_f = jax.lax.cond(ok0, lambda _: (cm0, ci0), run_l2o, None)
    cm_f = cm_f * R0; cur_f = ci_f * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

print("Tracing l2o_fixed_v2...", flush=True)
m = to_onnx(l2o_forward, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32), jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32),
], model_name="l2o_fixed_v2", opset=17)

def rename_var_rec(g, old, new):
    for node in g.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = new
        for i, x in enumerate(node.output):
            if x == old: node.output[i] = new
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH: rename_var_rec(attr.g, old, new)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs: rename_var_rec(sg, old, new)

for inp, nm in zip(m.graph.input, ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = inp.name; inp.name = nm; rename_var_rec(m.graph, old, nm)
m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64

for outp, nm in zip(m.graph.output, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = outp.name; outp.name = nm; rename_var_rec(m.graph, old, nm)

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

def compress_fp16_rec(g):
    for idx in range(len(g.initializer) - 1, -1, -1):
        init = g.initializer[idx]; arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.nbytes >= 400_000:
            wname = init.name; del g.initializer[idx]; hname = wname + "_f16"
            g.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
            g.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))
    for node in g.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH: compress_fp16_rec(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs: compress_fp16_rec(sg)
compress_fp16_rec(m.graph)

m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
out = "/home/noe/coilstellaration-work/l2o_fixed_v2.onnx"
onnx.save(m, out)
print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
