import numpy as np, jax, jax.numpy as jnp
import ablate_k4 as ak
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

fn = ak.make_solver(20, 20, 28, 112, 200, [0.05, 0.02, 0.01, 0.005], 1.50)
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
    summ = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    print(f"[{stratum}] strict={summ["strict_feasibility"]:.4f} mean={summ["mean"]:.4f}", flush=True)

overall = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
print(f"OVERALL n=60: strict={overall["strict_feasibility"]:.4f} mean={overall["mean"]:.4f}")
for field in ("min_normalized_coil_to_coil_distance", "min_normalized_coil_to_plasma_distance", "max_normalized_coil_curvature", "max_normalized_field_error"):
    viols = [s.violations[field] for s in all_scores]
    passes = [v <= 0.0 for v in viols]
    print(f"  {field:40s} pass={np.mean(passes):.3f} med_viol={np.median(viols):.4f}")
