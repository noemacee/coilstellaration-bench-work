import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update('jax_enable_x64', True)
from jax2onnx import to_onnx
import onnx
from onnx import helper, TensorProto

from train_flow_seed import sample_euler
with open('/home/noe/coilstellaration-work/export_flow_pcg_e1.py') as f:
    src_e1 = f.read().split('pcg_16 =')[0]
ns_e1 = {}
exec(src_e1, ns_e1)
check_feasible_strict = ns_e1['check_feasible_strict']
f_p, dx_std, z_bank = ns_e1['f_p'], ns_e1['dx_std'], ns_e1['z_bank']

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
        if node.name:
            node.name = pfx + node.name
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
    cx, cy, cz, cur = sample_euler(f_p, b_rcos, b_zsin, reqs, z_bank[0], dx_std, 4)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    ok0 = check_feasible_strict(xv, rc_n, zs_n, reqs)
    return ok0, cx * 1.0, cy * 1.0, cz * 1.0, cur * 1.0

def chk_fn(cx, cy, cz, cur, b_rcos, b_zsin, reqs):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    xv = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    return check_feasible_strict(xv, rc_n, zs_n, reqs)

specs_main = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
m0 = to_onnx(s0_fn, specs_main, model_name='s0')
in_names = ['boundary_r_cos', 'boundary_z_sin', 'requirement_metrics', 'n_field_periods', 'n_coils_per_half_period']
for idx, nm in enumerate(in_names):
    old = m0.graph.input[idx].name
    m0.graph.input[idx].name = nm
    for node in m0.graph.node:
        for i, v in enumerate(node.input):
            if v == old: node.input[i] = nm

s0_outs = ['ok0', 's0_cx', 's0_cy', 's0_cz', 's0_cur']
for idx, nm in enumerate(s0_outs):
    old = m0.graph.output[idx].name
    m0.graph.output[idx].name = nm
    for node in m0.graph.node:
        for i, v in enumerate(node.output):
            if v == old: node.output[i] = nm
        for i, v in enumerate(node.input):
            if v == old: node.input[i] = nm

# Export checker subgraph for phanerozoic outputs
m_chk = to_onnx(chk_fn, [
    jax.ShapeDtypeStruct((5, 15), jnp.float32),
    jax.ShapeDtypeStruct((5, 15), jnp.float32),
    jax.ShapeDtypeStruct((5, 15), jnp.float32),
    jax.ShapeDtypeStruct((5,), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
], model_name='chk')

# Load phanerozoic and nannaqin models
m_ph = onnx.load('/home/noe/coilstellaration-work/ref_models/phanerozoic_corrected.onnx')
def upgrade_reduce_axes(g, pfx='up_'):
    cnt = [0]
    def _walk(gr):
        for node in gr.node:
            if node.op_type in ('ReduceMin', 'ReduceMax', 'ReduceMean', 'ReduceSum', 'ReduceProd', 'ReduceL2', 'ReduceLogSumExp'):
                axes_attr = None
                for i, a in enumerate(node.attribute):
                    if a.name == 'axes':
                        axes_attr = list(a.ints)
                        del node.attribute[i]
                        break
                if axes_attr is not None and len(node.input) == 1:
                    iname = f'{pfx}ax_{cnt[0]}'
                    cnt[0] += 1
                    g.initializer.append(helper.make_tensor(iname, TensorProto.INT64, [len(axes_attr)], axes_attr))
                    node.input.append(iname)
            if node.op_type == 'Split' and len(node.input) == 1 and not any(a.name == 'num_outputs' for a in node.attribute):
                node.attribute.append(helper.make_attribute('num_outputs', len(node.output)))
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _walk(attr.g)
    _walk(g)

m_nq = onnx.load('/home/noe/coilstellaration-work/ref_models/nannaqin_ctbv.onnx')
upgrade_reduce_axes(m_ph.graph, 'phax_')
upgrade_reduce_axes(m_nq.graph, 'nqax_')

def make_out_tensors(pfx):
    return [
        helper.make_tensor_value_info(pfx+'cx', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cy', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cz', TensorProto.FLOAT, [5, 15]),
        helper.make_tensor_value_info(pfx+'cur', TensorProto.FLOAT, [5]),
    ]

# Build nannaqin subgraph (used inside else1)
nq_in_map = {nm: nm for nm in in_names}
prefix_graph(m_nq.graph, 'nq_', nq_in_map, is_sub=False)
# Keep only first 4 outputs (coil_x_n, coil_y_n, coil_z_n, currents)
nq_outs = [m_nq.graph.output[i] for i in range(4)]
nq_graph = helper.make_graph(list(m_nq.graph.node), 'else_nq', [], nq_outs, initializer=list(m_nq.graph.initializer))

# Build phanerozoic branch (if0_else): runs phanerozoic -> chk -> If(ok1)
ph_in_map = {nm: nm for nm in in_names}
prefix_graph(m_ph.graph, 'ph_', ph_in_map, is_sub=False)
ph_cx, ph_cy, ph_cz, ph_cur = [m_ph.graph.output[i].name for i in range(4)]

chk_in_map = {
    m_chk.graph.input[0].name: ph_cx,
    m_chk.graph.input[1].name: ph_cy,
    m_chk.graph.input[2].name: ph_cz,
    m_chk.graph.input[3].name: ph_cur,
    m_chk.graph.input[4].name: 'boundary_r_cos',
    m_chk.graph.input[5].name: 'boundary_z_sin',
    m_chk.graph.input[6].name: 'requirement_metrics',
}
prefix_graph(m_chk.graph, 'chk1_', chk_in_map, is_sub=False)
ok1_name = m_chk.graph.output[0].name

then1_nodes = [
    helper.make_node('Identity', [ph_cx], ['t1_cx']),
    helper.make_node('Identity', [ph_cy], ['t1_cy']),
    helper.make_node('Identity', [ph_cz], ['t1_cz']),
    helper.make_node('Identity', [ph_cur], ['t1_cur']),
]
then1_g = helper.make_graph(then1_nodes, 'then1', [], make_out_tensors('t1_'))
if1_node = helper.make_node('If', [ok1_name], ['e0_cx', 'e0_cy', 'e0_cz', 'e0_cur'], then_branch=then1_g, else_branch=nq_graph)

else0_nodes = list(m_ph.graph.node) + list(m_chk.graph.node) + [if1_node]
else0_inits = list(m_ph.graph.initializer) + list(m_chk.graph.initializer)
else0_g = helper.make_graph(else0_nodes, 'else0', [], make_out_tensors('e0_'), initializer=else0_inits)

then0_nodes = [
    helper.make_node('Identity', ['s0_cx'], ['t0_cx']),
    helper.make_node('Identity', ['s0_cy'], ['t0_cy']),
    helper.make_node('Identity', ['s0_cz'], ['t0_cz']),
    helper.make_node('Identity', ['s0_cur'], ['t0_cur']),
]
then0_g = helper.make_graph(then0_nodes, 'then0', [], make_out_tensors('t0_'))

if0_node = helper.make_node('If', ['ok0'], ['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents'], then_branch=then0_g, else_branch=else0_g)

main_outs = [
    helper.make_tensor_value_info('coil_x_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('coil_y_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('coil_z_n', TensorProto.FLOAT, [5, 15]),
    helper.make_tensor_value_info('currents', TensorProto.FLOAT, [5]),
]
final_g = helper.make_graph(list(m0.graph.node) + [if0_node], 'flow_ctbv_fast', list(m0.graph.input), main_outs, initializer=list(m0.graph.initializer))

opsets = [helper.make_opsetid('', 23), helper.make_opsetid('com.microsoft', 1)]
final_m = helper.make_model(final_g, opset_imports=opsets, ir_version=max(m0.ir_version, m_nq.ir_version))
p_meta = final_m.metadata_props.add()
p_meta.key = 'supported_tracks'
p_meta.value = 'fixed_shape'
onnx.save(final_m, 'flow_ctbv_fast.onnx')
print('Saved flow_ctbv_fast.onnx, size MB:', Path('flow_ctbv_fast.onnx').stat().st_size / 1e6, flush=True)
