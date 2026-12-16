import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import jax, jax.numpy as jnp
import onnx
from onnx import helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_v9 import forward_v9

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]

src_16 = src_c.replace('precompute_halfperiod_surf(5, 9, 30, 30, 3)', 'precompute_halfperiod_surf(5, 9, 16, 16, 3)')
src_16 = src_16.replace('n_pts=40', 'n_pts=24').replace('5 * 40', '5 * 24').replace('30 * 40', '30 * 24').replace(', 40)', ', 24)').replace('/ 40', '/ 24')
src_16 = src_16.replace('n_pts=160', 'n_pts=96')
src_16 = src_16.replace('1.02', '1.03').replace('0.98', '0.95').replace('0.92', '0.88')
ns16 = {}; exec(src_16, ns16); chk16 = ns16['check_feasible_30']

src_30 = src_c.replace('1.02', '1.045').replace('0.98', '0.92').replace('0.92', '0.86')
ns30 = {}; exec(src_30, ns30); chk30 = ns30['check_feasible_30']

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

# Stage 0: v19 + chk16 -> returns (rc_n, zs_n, ok16, xv, cx, cy, cz, cur)
def s0_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v19_p, b_rcos, b_zsin, reqs)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok16 = chk16(xv, rc_n, zs_n, reqs)
    return rc_n * 1.0, zs_n * 1.0, ok16, xv * 1.0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

m0 = to_onnx(s0_fn, [
    jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int64), jax.ShapeDtypeStruct((), jnp.int64),
], model_name='s0', opset=17)
in_names = ['boundary_r_cos', 'boundary_z_sin', 'requirement_metrics', 'n_field_periods', 'n_coils_per_half_period']
for inp, nm in zip(m0.graph.input, in_names):
    old = inp.name; inp.name = nm
    for node in m0.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm
rcn_t, zsn_t, ok16_t, xv_t, cx_t, cy_t, cz_t, cur_t = [o.name for o in m0.graph.output]

# Dense check subgraph (only runs if ok16 is True!)
m_chk30 = to_onnx(lambda x, r, z, q: chk30(x, r, z, q), [
    jax.ShapeDtypeStruct((230,), jnp.float32), jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32),
], model_name='chk30', opset=17)
prefix_graph(m_chk30.graph, 'c30_', {
    m_chk30.graph.input[0].name: xv_t, m_chk30.graph.input[1].name: rcn_t,
    m_chk30.graph.input[2].name: zsn_t, m_chk30.graph.input[3].name: 'requirement_metrics',
})
ok30_out = m_chk30.graph.output[0].name

# If(ok16): then chk30 else False
const_false = helper.make_tensor('const_false', TensorProto.BOOL, [], [False])
else_chk_g = helper.make_graph([helper.make_node('Constant', [], ['f_out'], value=const_false)], 'else_chk', [], [helper.make_tensor_value_info('f_out', TensorProto.BOOL, [])])
then_chk_g = helper.make_graph(list(m_chk30.graph.node), 'then_chk', [], [helper.make_tensor_value_info(ok30_out, TensorProto.BOOL, [])], initializer=list(m_chk30.graph.initializer))
if_chk_node = helper.make_node('If', inputs=[ok16_t], outputs=['proposal_ok'], then_branch=then_chk_g, else_branch=else_chk_g)

# Load NannaQin else_branch from If[499]
nq = onnx.load('/home/noe/coilstellaration-work/nannaqin_hf/model.onnx')
if499 = nq.graph.node[499]
nq_else = None
for attr in if499.attribute:
    if attr.name == 'else_branch':
        nq_else = attr.g

# nq_else outputs 8 tensors; we only need first 4 (coil_x_n, coil_y_n, coil_z_n, currents)
# Keep its exact 8 outputs and let final graph output only the first 4!
then_prop_outs = [
    helper.make_tensor_value_info('t_x', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('t_y', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('t_z', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('t_c', TensorProto.FLOAT, [5]),
    helper.make_tensor_value_info('t_u', TensorProto.BOOL, []),
    helper.make_tensor_value_info('t_pa', TensorProto.BOOL, []),
    helper.make_tensor_value_info('t_pp', TensorProto.BOOL, []),
    helper.make_tensor_value_info('t_pm', TensorProto.BOOL, []),
]
const_true = helper.make_tensor('const_true', TensorProto.BOOL, [], [True])
then_prop_g = helper.make_graph([
    helper.make_node('Identity', [cx_t], ['t_x']),
    helper.make_node('Identity', [cy_t], ['t_y']),
    helper.make_node('Identity', [cz_t], ['t_z']),
    helper.make_node('Identity', [cur_t], ['t_c']),
    helper.make_node('Constant', [], ['t_u'], value=const_true),
    helper.make_node('Constant', [], ['t_pa'], value=const_false),
    helper.make_node('Constant', [], ['t_pp'], value=const_false),
    helper.make_node('Constant', [], ['t_pm'], value=const_false),
], 'then_prop', [], then_prop_outs)

if_main_node = helper.make_node('If', inputs=['proposal_ok'], outputs=['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents', '_u', '_pa', '_pp', '_pm'], then_branch=then_prop_g, else_branch=nq_else)

final_outs = [
    helper.make_tensor_value_info('coil_x_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('coil_y_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('coil_z_n', TensorProto.FLOAT, [5,15]),
    helper.make_tensor_value_info('currents', TensorProto.FLOAT, [5]),
]
final_g = helper.make_graph(list(m0.graph.node) + [if_chk_node, if_main_node], 'v19_nannaqin_opt', list(m0.graph.input), final_outs, initializer=list(m0.graph.initializer))
final_m = helper.make_model(final_g, opset_imports=nq.opset_import, ir_version=nq.ir_version)
final_m.metadata_props.append(onnx.StringStringEntryProto(key='supported_tracks', value='fixed_shape'))
out = '/home/noe/coilstellaration-work/v19_nannaqin_opt.onnx'
onnx.save(final_m, out)
print('Exported', out, 'KB:', os.path.getsize(out)/1024, flush=True)
