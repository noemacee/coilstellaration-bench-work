import os, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import jax, jax.numpy as jnp
import onnx
from onnx import helper, TensorProto
from jax2onnx import to_onnx
from train_v15_slim import forward_slim

p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v15_slim_best.pkl', 'rb'))['params'])
def infer(boundary_r_cos, boundary_z_sin, requirement_metrics):
    return forward_slim(p, boundary_r_cos, boundary_z_sin, requirement_metrics)

m = to_onnx(infer, [jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)])
in_names = ['boundary_r_cos', 'boundary_z_sin', 'requirement_metrics']
out_names = ['coil_x_n', 'coil_y_n', 'coil_z_n', 'currents']
in_map = {inp.name: nm for inp, nm in zip(m.graph.input, in_names)}
out_map = {out.name: nm for out, nm in zip(m.graph.output, out_names)}
for inp, nm in zip(m.graph.input, in_names): inp.name = nm
for out, nm in zip(m.graph.output, out_names): out.name = nm
for node in m.graph.node:
    for i, s in enumerate(node.input):
        if s in in_map: node.input[i] = in_map[s]
    for i, s in enumerate(node.output):
        if s in out_map: node.output[i] = out_map[s]
m.graph.input.append(helper.make_tensor_value_info('n_field_periods', TensorProto.INT64, ()))
m.graph.input.append(helper.make_tensor_value_info('n_coils_per_half_period', TensorProto.INT64, ()))
m.metadata_props.append(onnx.StringStringEntryProto(key='supported_tracks', value='fixed_shape'))
out = '/home/noe/coilstellaration-work/coil_equiv_v15_slim.onnx'
onnx.save(m, out)
print('Exported', out, 'KB:', os.path.getsize(out)/1024)
