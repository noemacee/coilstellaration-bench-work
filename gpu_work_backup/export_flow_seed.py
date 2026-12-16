import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx

from train_flow_seed import sample_euler
from train_direct_v4 import physics_loss_v4

ckpt = pickle.load(open(Path.home() / "coilstellaration-work" / "checkpoints" / "flow_phys_best.pkl", "rb"))
params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
dx_std = jnp.asarray(ckpt["dx_std"], jnp.float32)
z_bank = jnp.asarray(ckpt["z_bank"], jnp.float32)
print(f"Exporting flow_phys_best.pkl (step={ckpt['step']}, 1-shot={ckpt['s1_strict']:.3f}, Bo4={ckpt['sel4_strict']:.3f})")

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
out_names = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]

def rename_io(m):
    for idx, nm in enumerate(in_names):
        old = m.graph.input[idx].name
        m.graph.input[idx].name = nm
        for node in m.graph.node:
            for i, inp in enumerate(node.input):
                if inp == old:
                    node.input[i] = nm
    for idx, nm in enumerate(out_names):
        old = m.graph.output[idx].name
        m.graph.output[idx].name = nm
        for node in m.graph.node:
            for i, out in enumerate(node.output):
                if out == old:
                    node.output[i] = nm
    return m

def flow_1shot_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    x, y, z, c = sample_euler(params, b_rcos, b_zsin, reqs, z_bank[0], dx_std, 4)
    return x * 1.0, y * 1.0, z * 1.0, c * 1.0

m1 = rename_io(to_onnx(flow_1shot_fn, specs, model_name="flow_phys_1shot"))
p1 = Path.home() / "coilstellaration-work" / "flow_phys_1shot.onnx"
onnx.save(m1, str(p1))
print("Saved", p1)

def flow_bo4_fn(b_rcos, b_zsin, reqs, nfp, ncoils):
    # Estimate minor_radius from boundary_r_cos / boundary_z_sin for scoring (invariant ratio cancels in reqs!)
    mr_est = jnp.array([1.0], jnp.float32)
    def eval_z(zv):
        x, y, zc, c = sample_euler(params, b_rcos, b_zsin, reqs, zv, dx_std, 4)
        pl, _ = physics_loss_v4(b_rcos[None], b_zsin[None], mr_est, x[None], y[None], zc[None], c[None], reqs[None], n_coil_pts=96, n_th=24, n_ze=24)
        return pl, x, y, zc, c
    pls, xs, ys, zcs, cs = jax.vmap(eval_z)(z_bank[:4])
    best = jnp.argmin(pls)
    return xs[best] * 1.0, ys[best] * 1.0, zcs[best] * 1.0, cs[best] * 1.0

m4 = rename_io(to_onnx(flow_bo4_fn, specs, model_name="flow_phys_bo4"))
p4 = Path.home() / "coilstellaration-work" / "flow_phys_bo4.onnx"
onnx.save(m4, str(p4))
print("Saved", p4)
