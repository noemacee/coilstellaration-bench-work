import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx

from train_coil_equiv_var import N_MAX, S_MAX, forward_var
from test_fresh_lm_var import make_stage_var, make_viol4_var, smooth_offset_init_var

v6_ckpt = pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_v6_best.pkl", "rb"))
v6_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v6_ckpt["params"])

s16_fn = make_stage_var(16, 16, 20, 64, 96, use_pcg=True)
s24_fn = make_stage_var(24, 24, 28, 80, 120, use_pcg=True)
s30_fn = make_stage_var(30, 30, 40, 112, 160, use_pcg=False)
viol4_30 = make_viol4_var()
viol4_16 = make_viol4_var(16, 16, 20, 64, 96)

wt = jnp.array([8., 16., 16., 16.], jnp.float32)

def run_lm_loop(x0, rc_n, zs_n, req, mr_u, nfp, ncoils, max_steps=44):
    v4_0 = viol4_30(x0, rc_n, zs_n, req, mr_u, nfp, ncoils)
    bv0 = jnp.max(v4_0)
    def cond(carry):
        x, w, l, k, bx, bv, v4 = carry
        return (k < max_steps) & (bv > 0.0)
    def body(carry):
        x, w, l, k, bx, bv, v4 = carry
        l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
        def do_16(z): return s16_fn(z[0], z[1], z[2], rc_n, zs_n, req, mr_u, nfp, ncoils)
        def do_24(z): return s24_fn(z[0], z[1], z[2], rc_n, zs_n, req, mr_u, nfp, ncoils)
        def do_30(z): return s30_fn(z[0], z[1], z[2], rc_n, zs_n, req, mr_u, nfp, ncoils)
        x_try, _, l_try = jax.lax.cond(
            k < 8, do_16,
            lambda z: jax.lax.cond(k < 16, do_24, do_30, z),
            (x, w, l_in)
        )
        def do_check(z):
            xt, lt = z
            v4_t = viol4_30(xt, rc_n, zs_n, req, mr_u, nfp, ncoils)
            vt = jnp.max(v4_t)
            better = vt < bv
            ok_step = vt < bv + 0.05
            nbx = jnp.where(better, xt, bx)
            nbv = jnp.where(better, vt, bv)
            nx = jnp.where(ok_step, xt, bx)
            nl = jnp.where(ok_step, lt, jnp.minimum(l_in * 4.0, 20.0))
            nv4 = jnp.where(ok_step, v4_t, v4)
            nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
            return nx, nw, nl, nbx, nbv, nv4
        def skip_check(z):
            xt, lt = z
            return xt, w, lt, bx, bv, v4
        nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond((k % 2 == 1) | (k == max_steps - 1), do_check, skip_check, (x_try, l_try))
        return (nx, nw, nl, k + 1, nbx, nbv, nv4)

    init = (x0, wt, jnp.float32(0.05), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[4], out[5]

def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur, _, mr_u, _ = forward_var(v6_p, b_rcos, b_zsin, reqs[:4], nfp, ncoils)
    x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
    ok16 = jnp.max(viol4_16(x0, rc_n, zs_n, reqs[:4], mr_u, nfp, ncoils)) <= 0.0
    ok0 = jax.lax.cond(ok16, lambda _: jnp.max(viol4_30(x0, rc_n, zs_n, reqs[:4], mr_u, nfp, ncoils)) <= 0.0, lambda _: jnp.bool_(False), None)

    def run_fallback(_):
        def get_seed(att):
            def s125(_): return smooth_offset_init_var(b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, 1.25)
            def s145(_): return smooth_offset_init_var(b_rcos, b_zsin, reqs[:4], mr_u, nfp, ncoils, 1.45)
            return jax.lax.cond(att == 0, lambda _: x0, lambda _: jax.lax.cond(att == 1, s125, s145, None), None)

        def att_cond(c):
            xb, bvb, att = c
            return (att < 3) & (bvb > 0.0)
        def att_body(c):
            xb, bvb, att = c
            xs = get_seed(att)
            xt, bvt = run_lm_loop(xs, rc_n, zs_n, reqs[:4], mr_u, nfp, ncoils, max_steps=44)
            better = bvt < bvb
            return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)
        out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
        return out[0]

    xf = jax.lax.cond(ok0, lambda _: x0, run_fallback, None)
    cm_f = xf[:N_MAX * 45].reshape(N_MAX, 3, 15) * R0
    cur_f = xf[N_MAX * 45:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

print("Tracing fresh_lm_var to_onnx...", flush=True)
m = to_onnx(solve_full, [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int32),
    jax.ShapeDtypeStruct((), jnp.int32),
], model_name="fresh_lm_var", opset=17)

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

m.graph.input[3].name = "n_field_periods"; m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
m.graph.input[4].name = "n_coils_per_half_period"; m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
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
for raw, fin in zip(raw_outs, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    m.graph.node.append(helper.make_node("Slice", [raw, "sl_start", "sl_end", "sl_axis"], [fin], name=f"sl_{fin}"))
del m.graph.output[:]
m.graph.output.extend([
    helper.make_tensor_value_info("coil_x_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("coil_y_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("coil_z_n", TensorProto.FLOAT, ["n_coils", 15]),
    helper.make_tensor_value_info("currents", TensorProto.FLOAT, ["n_coils"]),
])

def compress_fp16_rec(g):
    for idx in range(len(g.initializer) - 1, -1, -1):
        init = g.initializer[idx]
        arr = numpy_helper.to_array(init)
        if arr.dtype == np.float32 and arr.nbytes >= 100_000:
            wname = init.name; del g.initializer[idx]
            hname = wname + "_f16"
            g.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
            g.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))
    for node in g.node:
        for attr in node.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                compress_fp16_rec(attr.g)
            elif attr.type == onnx.AttributeProto.GRAPHS:
                for sg in attr.graphs:
                    compress_fp16_rec(sg)

compress_fp16_rec(m.graph)
m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape,variable_shape"))
out = "/home/noe/coilstellaration-work/fresh_lm_var.onnx"
onnx.save(m, out)
print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
