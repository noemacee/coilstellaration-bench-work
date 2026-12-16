import pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
from test_scan_k6 import make_solver
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

for ckpt in ["p_init_dense_1024.pkl", "p_init_dense_1024_teacher.pkl"]:
    with open(Path.home() / "coilstellaration-work" / "checkpoints" / ckpt, "rb") as f:
        ws = pickle.load(f)
    pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
    st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])
    for nth, P, Pcc, Pcv, K in [(18, 24, 96, 180, 0), (18, 24, 96, 180, 2), (18, 24, 96, 180, 3), (20, 28, 112, 200, 3)]:
        fn = make_solver(pi, st, True, nth, nth, P, Pcc, Pcv, K)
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
        print(f"{ckpt:30s} S={nth*nth} P={P} K={K} | strict={sf:.4f} mean={mn:.4f}", flush=True)
