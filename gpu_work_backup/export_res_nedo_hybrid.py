import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_res_nedo_v2 import solve_res_nedo_v2
from export_pcg_v3 import make_stage_v3

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "res_nedo_v2_best.pkl", "rb") as f:
    ws = pickle.load(f)
pr = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])

stg16 = make_stage_v3(16, 16, 24, Pcc=64, Pcv=100, n_pcg=10)
stg24 = make_stage_v3(24, 24, 32, Pcc=80, Pcv=120, n_pcg=10)

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]

def save_onnx(fn, name):
    model = to_onnx(fn, specs, model_name=name)
    for idx, nm in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
        old = model.graph.input[idx].name
        model.graph.input[idx].name = nm
        for node in model.graph.node:
            for i, inp in enumerate(node.input):
                if inp == old: node.input[i] = nm
    for idx, nm in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
        old = model.graph.output[idx].name
        model.graph.output[idx].name = nm
        for node in model.graph.node:
            for i, o in enumerate(node.output):
                if o == old: node.output[i] = nm
    m = model.metadata_props.add()
    m.key, m.value = "supported_tracks", "fixed_shape"
    out_path = Path.home() / "coilstellaration-work" / f"{name}.onnx"
    onnx.save(model, str(out_path))
    print("Saved", out_path)

def fwd_hybrid_4(brc, bzs, req, nfp, nc):
    cx, cy, cz, cur = solve_res_nedo_v2(pr, brc, bzs, req)
    R0 = jnp.abs(brc[0, 4]) + 1e-6
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
    x = jnp.concatenate([cm.reshape(-1), (cur / R0) / 1e5])
    x, _, _ = stg16(x, jnp.ones(4, jnp.float32), jnp.float32(0.05), rc_n, zs_n, req, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], x[225:] * 1e5 * R0

def fwd_hybrid_44(brc, bzs, req, nfp, nc):
    cx, cy, cz, cur = solve_res_nedo_v2(pr, brc, bzs, req)
    R0 = jnp.abs(brc[0, 4]) + 1e-6
    cm = jnp.stack([cx, cy, cz], axis=1) / R0
    rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
    x = jnp.concatenate([cm.reshape(-1), (cur / R0) / 1e5])
    w, lam = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    x, w, lam = stg16(x, w, lam, rc_n, zs_n, req, 4)
    x, w, lam = stg24(x, w, lam, rc_n, zs_n, req, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], x[225:] * 1e5 * R0

save_onnx(fwd_hybrid_4, "res_nedo_v2_lm4")
save_onnx(fwd_hybrid_44, "res_nedo_v2_lm44")
