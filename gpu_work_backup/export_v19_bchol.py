import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import jax, jax.numpy as jnp
import onnx
from onnx import helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_unroll_pcg30.py') as f:
    src_u = f.read().split('st_unr =')[0]
src_t = src_u.replace('req_cc * 1.12', 'req_cc * 1.15').replace('req_cp * 1.07', 'req_cp * 1.12').replace('req_cv * 0.90', 'req_cv * 0.84')
ns_t = {}; exec(src_t, ns_t); mk_bchol_t = ns_t['make_stage_unrolled']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}; exec(src_c, ns_c); chk30 = ns_c['check_feasible_30']

d24 = mk_bchol_t(24, 24, 32, Pcc=96, Pcv=144, n_pcg=12)
d30 = mk_bchol_t(30, 30, 40, Pcc=112, Pcv=160, n_pcg=12)

v19_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v19_best.pkl', 'rb'))['params'])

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
        if node.name: node.name = pfx + node.name
        for i, inp in enumerate(node.input):
            if inp in name_map: node.input[i] = name_map[inp]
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
        if out.name in name_map: out.name = name_map[out.name]

def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v19_p, b_rcos, b_zsin, reqs)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok0 = chk30(xv, rc_n, zs_n, reqs)
    w = jnp.where(reqs[3] > 0.10, jnp.array([1., 1., 1., 1.], jnp.float32), jnp.array([16., 64., 64., 128.], jnp.float32))
    lam = jnp.where(reqs[3] > 0.10, jnp.float32(0.05), jnp.float32(0.01))
    return rc_n * 1.0, zs_n * 1.0, R0 * 1.0, ok0, xv * 1.0, w * 1.0, lam * 1.0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

def s1_fn(xv, w, lam, rc_n, zs_n, reqs, R0):
    x1, w1, l1 = d24(xv, w, lam, rc_n, zs_n, reqs, 4)
    ok1 = chk30(x1, rc_n, zs_n, reqs)
    cm = x1[:225].reshape(5, 3, 15) * R0
    cur = x1[225:] * 1e5 * R0
    return ok1, x1 * 1.0, w1 * 1.0, l1 * 1.0, cm[:,0,:] * 1.0, cm[:,1,:] * 1.0, cm[:,2,:] * 1.0, cur * 1.0

def s2_fn(xv, w, lam, rc_n, zs_n, reqs, R0):
    x2, w2, l2 = d30(xv, w, lam, rc_n, zs_n, reqs, 4)
    ok2 = chk30(x2, rc_n, zs_n, reqs)
    cm = x2[:225].reshape(5, 3, 15) * R0
    cur = x2[225:] * 1e5 * R0
    return ok2, x2 * 1.0, w2 * 1.0, l2 * 1.0, cm[:,0,:] * 1.0, cm[:,1,:] * 1.0, cm[:,2,:] * 1.0, cur * 1.0

def s3_fn(xv, w, lam, rc_n, zs_n, reqs, R0):
    x3, _, _ = d30(xv, w, lam, rc_n, zs_n, reqs, 4)
    cm = x3[:225].reshape(5, 3, 15) * R0
    cur = x3[225:] * 1e5 * R0
    return cm[:,0,:] * 1.0, cm[:,1,:] * 1.0, cm[:,2,:] * 1.0, cur * 1.0

m0 = to_onnx(s0_fn, [
    jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64),
], model_name='s0')
in_names = ['boundary_r_cos', 'boundary_z_sin', 'requirement_metrics', 'n_field_periods', 'n_coils_per_half_period']
for inp, nm in zip(m0.graph.input, in_names):
    old = inp.name; inp.name = nm
    for node in m0.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm
rcn_t, zsn_t, R0_t, ok0_t, x0_t, w0_t, l0_t, cx0_t, cy0_t, cz0_t, cur0_t = [o.name for o in m0.graph.output]

st_specs = [jax.ShapeDtypeStruct((230,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.float32),
            jax.ShapeDtypeStruct((45,), jnp.float32), jax.ShapeDtypeStruct((45,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.float32)]

m1 = to_onnx(s1_fn, st_specs, model_name='s1')
prefix_graph(m1.graph, 's1_', {m1.graph.input[0].name: x0_t, m1.graph.input[1].name: w0_t, m1.graph.input[2].name: l0_t,
                               m1.graph.input[3].name: rcn_t, m1.graph.input[4].name: zsn_t, m1.graph.input[5].name: 'requirement_metrics', m1.graph.input[6].name: R0_t})
ok1_t, x1_t, w1_t, l1_t, cx1_t, cy1_t, cz1_t, cur1_t = [o.name for o in m1.graph.output]

m2 = to_onnx(s2_fn, st_specs, model_name='s2')
prefix_graph(m2.graph, 's2_', {m2.graph.input[0].name: x1_t, m2.graph.input[1].name: w1_t, m2.graph.input[2].name: l1_t,
                               m2.graph.input[3].name: rcn_t, m2.graph.input[4].name: zsn_t, m2.graph.input[5].name: 'requirement_metrics', m2.graph.input[6].name: R0_t})
ok2_t, x2_t, w2_t, l2_t, cx2_t, cy2_t, cz2_t, cur2_t = [o.name for o in m2.graph.output]

m3 = to_onnx(s3_fn, st_specs, model_name='s3')
prefix_graph(m3.graph, 's3_', {m3.graph.input[0].name: x2_t, m3.graph.input[1].name: w2_t, m3.graph.input[2].name: l2_t,
                               m3.graph.input[3].name: rcn_t, m3.graph.input[4].name: zsn_t, m3.graph.input[5].name: 'requirement_metrics', m3.graph.input[6].name: R0_t})

def make_outs(pfx):
    return [helper.make_tensor_value_info(f'{pfx}_x', TensorProto.FLOAT, [5,15]),
            helper.make_tensor_value_info(f'{pfx}_y', TensorProto.FLOAT, [5,15]),
            helper.make_tensor_value_info(f'{pfx}_z', TensorProto.FLOAT, [5,15]),
            helper.make_tensor_value_info(f'{pfx}_c', TensorProto.FLOAT, [5])]

def make_then(pfx, cx, cy, cz, cu):
    outs = make_outs(pfx)
    return helper.make_graph([
        helper.make_node('Identity', [cx], [f'{pfx}_x']),
        helper.make_node('Identity', [cy], [f'{pfx}_y']),
        helper.make_node('Identity', [cz], [f'{pfx}_z']),
        helper.make_node('Identity', [cu], [f'{pfx}_c']),
    ], f'then_{pfx}', [], outs)

else2_g = helper.make_graph(list(m3.graph.node), 'else2', [], list(m3.graph.output), initializer=list(m3.graph.initializer))
if2_node = helper.make_node('If', inputs=[ok2_t], outputs=['e1_x', 'e1_y', 'e1_z', 'e1_c'], then_branch=make_then('t2', cx2_t, cy2_t, cz2_t, cur2_t), else_branch=else2_g)

else1_outs = make_outs('e1')
else1_g = helper.make_graph(list(m2.graph.node) + [if2_node], 'else1', [], else1_outs, initializer=list(m2.graph.initializer))
if1_node = helper.make_node('If', inputs=[ok1_t], outputs=['e0_x', 'e0_y', 'e0_z', 'e0_c'], then_branch=make_then('t1', cx1_t, cy1_t, cz1_t, cur1_t), else_branch=else1_g)

else0_outs = make_outs('e0')
else0_g = helper.make_graph(list(m1.graph.node) + [if1_node], 'else0', [], else0_outs, initializer=list(m1.graph.initializer))
if0_node = helper.make_node('If', inputs=[ok0_t], outputs=['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents'], then_branch=make_then('t0', cx0_t, cy0_t, cz0_t, cur0_t), else_branch=else0_g)

final_outs = [
    helper.make_tensor_value_info('coil_x_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('coil_y_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('coil_z_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('currents', TensorProto.FLOAT, [5]),
]
final_g = helper.make_graph(list(m0.graph.node) + [if0_node], 'v19_bchol_hybrid', list(m0.graph.input), final_outs, initializer=list(m0.graph.initializer))
final_m = helper.make_model(final_g, opset_imports=m0.opset_import, ir_version=m0.ir_version)
final_m.metadata_props.append(onnx.StringStringEntryProto(key='supported_tracks', value='fixed_shape'))
out = '/home/noe/coilstellaration-work/v19_bchol_hybrid.onnx'
onnx.save(final_m, out)
print('Exported', out, 'KB:', os.path.getsize(out)/1024, flush=True)
