import time, pickle
import numpy as np
import onnx, onnxruntime as ort
from pathlib import Path

m = onnx.load('/home/noe/coilstellaration-work/nannaqin_hf/model.onnx')
print('Graph inputs:', [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in m.graph.input])
print('Graph outputs:', [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in m.graph.output])

# Print nested Ifs inside If[499].else_branch
if499 = m.graph.node[499]
for attr in if499.attribute:
    if attr.name == 'else_branch':
        for j, n in enumerate(attr.g.node):
            if n.op_type == 'If':
                print(f'  Nested If[{j}]: {n.name} in={list(n.input)} out={list(n.output)}')
                for a2 in n.attribute:
                    if a2.type == onnx.AttributeProto.GRAPH:
                        ifs2 = [x.name for x in a2.g.node if x.op_type == 'If']
                        print(f'    {a2.name}: {len(a2.g.node)} nodes, ifs={len(ifs2)}')

# Profile runtime & flags on eval_cache
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
sess = ort.InferenceSession('/home/noe/coilstellaration-work/nannaqin_hf/model.onnx', sess_options=so, providers=['CPUExecutionProvider'])
out_names = [o.name for o in sess.get_outputs()]

# Test how fast top-level up to proxy_survives is by building a truncated model? First profile full model flags!
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
for s in ('loose', 'medium', 'tight'):
    ds = pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb'))
    times = []
    # Run via onnx_model or direct session? Direct session needs inputs dict
    from leaderboard.src.backend.onnx_model import OnnxModel
    om = OnnxModel(Path('/home/noe/coilstellaration-work/nannaqin_hf/model.onnx'))
    preds, _ = evaluate.inference_model(model=om, eval_datas=ds, deadline=None)
    # Also run raw sess on first few to see extra outputs if any
    print(f'split {s}: done', flush=True)
