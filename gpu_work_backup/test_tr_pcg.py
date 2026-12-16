import pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
import train_distill as td
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from test_2d_pareto import make_stage
from jax.scipy.linalg import cho_factor, cho_solve

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_distill.pkl", "rb") as f:
    ws = pickle.load(f)
pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

s1 = make_stage(16, 16, 24, 96, 180)
s2 = make_stage(24, 24, 32, 128, 240)
s3 = make_stage(30, 30, 40, 144, 300)

def jax_solve(A, b):
    return cho_solve(cho_factor(A), b)

for label, k1, k2, k3 in [
    ("C2F 4+6+6 (16 steps)", 4, 6, 6),
    ("C2F 6+6+8 (20 steps)", 6, 6, 8),
]:
    @jax.jit
    def fn(b_rcos, b_zsin, reqs):
        c_modes, curr, R0, rc_n, zs_n, _ = td.forward_ws_clip(pi, st, b_rcos, b_zsin, reqs, 9, 5, 15)
        x = jnp.concatenate([c_modes.reshape(-1), curr / 1e5]).astype(jnp.float32)
        w = jnp.array([15.0, 25.0, 20.0, 20.0], dtype=jnp.float32)
        lam = jnp.float32(0.05)
        if k1 > 0: x, w, lam = s1(x, w, lam, rc_n, zs_n, reqs, k1, jax_solve)
        if k2 > 0: x, w, lam = s2(x, w, lam, rc_n, zs_n, reqs, k2, jax_solve)
        if k3 > 0: x, w, lam = s3(x, w, lam, rc_n, zs_n, reqs, k3, jax_solve)
        cm_f = x[:225].reshape(5, 3, 15)
        ci_f = x[225:] * 1e5
        return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, ci_f * R0

    achieved_cache = {}
    all_scores = []
    for stratum in ("loose", "medium", "tight"):
        eval_datas = eval_local.load_eval_cached("fixed_shape", stratum, 20)
        preds = []
        for d in eval_datas:
            req_arr = np.array([
                d.requirement_metrics.min_normalized_coil_to_coil_distance,
                d.requirement_metrics.min_normalized_coil_to_plasma_distance,
                d.requirement_metrics.max_normalized_coil_curvature,
                d.requirement_metrics.max_normalized_field_error,
            ], dtype=np.float32)
            px, py, pz, cur = fn(jnp.asarray(d.boundary.r_cos, jnp.float32), jnp.asarray(d.boundary.z_sin, jnp.float32), jnp.asarray(req_arr, jnp.float32))
            cs = types.Coilset(coil_x_n=np.asarray(px).tolist(), coil_y_n=np.asarray(py).tolist(), coil_z_n=np.asarray(pz).tolist(), currents=np.asarray(cur).tolist(), n_field_periods=3, is_stellarator_symmetric=True)
            preds.append(d.model_copy(update={"predicted_coilset": cs}))
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        all_scores.extend(bs.per_instance)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    sf, mn = ov["strict_feasibility"], ov["mean"]
    print(f"{label:28s} | strict={sf:.4f} mean={mn:.4f}", flush=True)
