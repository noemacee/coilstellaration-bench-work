import onnx
from onnx import helper, numpy_helper

def to_opset17_reduces(g, inits):
    for n in g.node:
        if n.name == '' and n.op_type == 'If' and n.output[0] == 'coil_x_n':
            continue  # skip nq_else
        if n.op_type in ('ReduceMean', 'ReduceMin', 'ReduceMax') and len(n.input) == 2:
            ax_name = n.input[1]
            if ax_name in inits:
                axes = numpy_helper.to_array(inits[ax_name]).tolist()
                if isinstance(axes, int): axes = [axes]
                n.attribute.append(helper.make_attribute('axes', [int(a) for a in axes]))
                del n.input[1]
        for attr in n.attribute:
            if attr.type == onnx.AttributeProto.GRAPH:
                sub_inits = dict(inits)
                sub_inits.update({i.name: i for i in attr.g.initializer})
                to_opset17_reduces(attr.g, sub_inits)

m = onnx.load('/home/noe/coilstellaration-work/v19_nannaqin_opt.onnx')
to_opset17_reduces(m.graph, {i.name: i for i in m.graph.initializer})
onnx.save(m, '/home/noe/coilstellaration-work/v19_nannaqin_opt.onnx')
print('Fixed Reduce* nodes for opset 17')
