import os
import onnx
from onnx import helper, numpy_helper
import numpy as np

src = "/home/noe/coilstellaration-work/v19_nannaqin_opt.onnx"
dst = "/home/noe/coilstellaration-work/v19_nannaqin_opt_50mb.onnx"

m = onnx.load(src)

def replace_mask_initializer(g, target_name, prefix):
    found = False
    for idx, init in enumerate(list(g.initializer)):
        if init.name == target_name:
            arr = numpy_helper.to_array(init)
            assert arr.shape == (560, 3360)
            small = (np.eye(5, 30, dtype=np.float32) * 1e6)[:, None, :, None]
            del g.initializer[idx]
            small_name = f"{prefix}_small"
            shape_1_name = f"{prefix}_exp_shape"
            shape_2_name = f"{prefix}_res_shape"
            exp_out = f"{prefix}_exp_out"
            g.initializer.append(numpy_helper.from_array(small, name=small_name))
            g.initializer.append(numpy_helper.from_array(np.array([5, 112, 30, 112], dtype=np.int64), name=shape_1_name))
            g.initializer.append(numpy_helper.from_array(np.array([560, 3360], dtype=np.int64), name=shape_2_name))
            n_exp = helper.make_node("Expand", inputs=[small_name, shape_1_name], outputs=[exp_out], name=f"{prefix}_expand")
            n_res = helper.make_node("Reshape", inputs=[exp_out, shape_2_name], outputs=[target_name], name=f"{prefix}_reshape")
            g.node.insert(0, n_res)
            g.node.insert(0, n_exp)
            found = True
            break
    assert found, f"{target_name} not found"

replace_mask_initializer(m.graph, "const_52", "shrink_top")
if_node = [n for n in m.graph.node if n.op_type == "If"][0]
tb = [a.g for a in if_node.attribute if a.name == "then_branch"][0]
replace_mask_initializer(tb, "c30_const_10", "shrink_c30")

onnx.save(m, dst)
sz = os.path.getsize(dst)
print(f"Saved {dst}: {sz:,} bytes ({sz / 1e6:.2f} MB, {sz / (1024*1024):.2f} MiB)")
