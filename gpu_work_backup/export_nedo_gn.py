import pickle
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnx
import train_step4_v3_nedo as base
import train_distill as td
from test_2d_pareto import precompute_halfperiod_surf, R_sym, s_sym, eye5, spec_r, diag_reg

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_gn_best.pkl", "rb") as f:
    ws = pickle.load(f)
pr = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["params"])
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

def make_grid(n_th, n_ze, P, Pcc, Pcv):
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    return {
        "cos_a": cos_a, "sin_a": sin_a, "dcos_dth": dcos_dth, "dcos_dze": dcos_dze,
        "dsin_dth": dsin_dth, "dsin_dze": dsin_dze, "cos_ze": cos_ze, "sin_ze": sin_ze,
        "B_coil": jnp.asarray(bases_bs[0], jnp.float32), "dB_coil": jnp.asarray(bases_bs[1], jnp.float32),
        "B_cc": jnp.asarray(bases_cc[0], jnp.float32),
        "dB_cv": jnp.asarray(bases_cv[1], jnp.float32), "d2B_cv": jnp.asarray(bases_cv[2], jnp.float32),
        "S": cos_a.shape[0], "P": P, "Pcc": Pcc, "Pcv": Pcv,
        "dt_w": jnp.float32(2.0 * np.pi / P),
        "mask_flat": jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc),
    }

g16 = make_grid(16, 16, 24, 64, 100)
g24 = make_grid(24, 24, 32, 80, 120)

def forward_nedo(np_p, g_vec, d_vec, prev_dx, stats_feat):
    dx_diag = jnp.clip(-g_vec / (d_vec + 0.05 * jnp.maximum(d_vec, 1e-2) * diag_reg), -1.0, 1.0)
    log_d = (jnp.log1p(jnp.maximum(d_vec, 0.0)) - 3.0) * 0.25
    x_in = jnp.concatenate([dx_diag, log_d, prev_dx, stats_feat])
    h = jax.nn.silu(base.lin(np_p["in"], x_in))
    for blk in np_p["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    dx = jax.nn.softplus(np_p["alpha"]) * dx_diag + base.lin(np_p["out"], h)
    return dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))

from train_nedo_gn import compute_grad_diag

def forward_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
    p_init, np_p = pr["p_init"], pr["nedo"]
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, st, boundary_r_cos, boundary_z_sin, requirement_metrics, 9)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    sched = [(g16, 1.0, 0), (g16, 2.2, 1), (g16, 4.8, 2), (g16, 10.6, 3),
             (g24, 23.4, 4), (g24, 51.5, 5), (g24, 113.0, 6), (g24, 250.0, 7)]
    for gr, wv, step_idx in sched:
        g_vec, d_vec, s_feat = compute_grad_diag(xv, jnp.float32(wv), rc_n, zs_n, requirement_metrics, gr)
        prog = jnp.array([step_idx / 7.0, float(step_idx < 4), float(step_idx >= 4), 0.0, 0.0, 0.0], jnp.float32)
        dx = forward_nedo(np_p, g_vec, d_vec, prev_dx, jnp.concatenate([s_feat, prog]))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], xv[225:] * 1e5 * R0

specs = [
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((5, 9), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((), jnp.int64),
    jax.ShapeDtypeStruct((), jnp.int64),
]
model = to_onnx(forward_fn, specs, model_name="nedo_gn_k8")
for idx, name in enumerate(["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]):
    old = model.graph.input[idx].name
    model.graph.input[idx].name = name
    for node in model.graph.node:
        for i, inp in enumerate(node.input):
            if inp == old: node.input[i] = name
for idx, name in enumerate(["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
    old = model.graph.output[idx].name
    model.graph.output[idx].name = name
    for node in model.graph.node:
        for i, o in enumerate(node.output):
            if o == old: node.output[i] = name
m = model.metadata_props.add()
m.key, m.value = "supported_tracks", "fixed_shape"
out_path = Path.home() / "coilstellaration-work" / "nedo_gn_k8.onnx"
onnx.save(model, str(out_path))
print("Saved", out_path)
