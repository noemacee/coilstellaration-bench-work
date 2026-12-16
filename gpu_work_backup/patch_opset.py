with open('/home/noe/coilstellaration-work/export_flow_ctbv_fast.py') as f:
    s = f.read()

helper_fn = '''def upgrade_reduce_axes(g, pfx='up_'):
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
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    _walk(attr.g)
    _walk(g)
'''

s = s.replace("to_onnx(s0_fn, specs_main, model_name='s0', opset=17)", "to_onnx(s0_fn, specs_main, model_name='s0')")
s = s.replace("model_name='chk', opset=17)", "model_name='chk')")
s = s.replace("m_nq = onnx.load('/home/noe/coilstellaration-work/ref_models/nannaqin_ctbv.onnx')",
              helper_fn + "\nm_nq = onnx.load('/home/noe/coilstellaration-work/ref_models/nannaqin_ctbv.onnx')\nupgrade_reduce_axes(m_ph.graph, 'phax_')\nupgrade_reduce_axes(m_nq.graph, 'nqax_')")
s = s.replace("opsets = [helper.make_opsetid('', 17), helper.make_opsetid('com.microsoft', 1)]",
              "opsets = [helper.make_opsetid('', 23), helper.make_opsetid('com.microsoft', 1)]")
with open('/home/noe/coilstellaration-work/export_flow_ctbv_fast.py', 'w') as f:
    f.write(s)
