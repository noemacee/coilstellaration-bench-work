import pickle
from pathlib import Path
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
from train_dense_nn import forward_dense
from export_pcg_v3 import make_stage_v3

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_20k.pkl", "rb") as f:
    ews = pickle.load(f)
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["p_init"])
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ews["stats"])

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

def fwd_k0(brc, bzs, req, nfp, nc):
    cm, cur, R0 = forward_dense(e_p, e_s, brc, bzs, req)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, cur * R0

def fwd_4(brc, bzs, req, nfp, nc):
    cm, cur, R0 = forward_dense(e_p, e_s, brc, bzs, req)
    rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    x, _, _ = stg16(x, jnp.ones(4, jnp.float32), jnp.float32(0.05), rc_n, zs_n, req, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], x[225:] * 1e5 * R0

def fwd_44(brc, bzs, req, nfp, nc):
    cm, cur, R0 = forward_dense(e_p, e_s, brc, bzs, req)
    rc_n, zs_n = (brc / R0).reshape(-1), (bzs / R0).reshape(-1)
    x = jnp.concatenate([cm.reshape(-1), cur / 1e5])
    w, lam = jnp.ones(4, jnp.float32), jnp.float32(0.05)
    x, w, lam = stg16(x, w, lam, rc_n, zs_n, req, 4)
    x, w, lam = stg24(x, w, lam, rc_n, zs_n, req, 4)
    cm_f = x[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], x[225:] * 1e5 * R0

save_onnx(fwd_k0, "dense_1024_20k")
save_onnx(fwd_4, "pcg_20k_4")
save_onnx(fwd_44, "pcg_20k_44")
