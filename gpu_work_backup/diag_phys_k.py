import pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
import test_fast_tr_lm as tr
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_phys.pkl", "rb") as f:
    ws = pickle.load(f)
pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

fields = [
    "min_normalized_coil_to_coil_distance",
    "min_normalized_coil_to_plasma_distance",
    "max_normalized_coil_curvature",
    "max_normalized_field_error",
]

for label, nth, P, Pcc, Pcv, K in [
    ("K=0 pure-NN", 18, 24, 96, 180, 0),
    ("S=324 P=24 K=4", 18, 24, 96, 180, 4),
    ("S=576 P=32 K=4", 24, 32, 128, 240, 4),
    ("S=576 P=32 K=8", 24, 32, 128, 240, 8),
]:
    fn = tr.make_tr_solver(pi, st, nth, nth, P, Pcc, Pcv, K)
    achieved_cache = {}
    all_scores = []
    for stratum in ("loose", "medium", "tight"):
        eval_datas = eval_local.load_eval_cached("fixed_shape", stratum, 20)
        preds = []
        for d in eval_datas:
            req_arr = np.array([getattr(d.requirement_metrics, f) for f in fields], dtype=np.float32)
            px, py, pz, cur = fn(jnp.asarray(d.boundary.r_cos, jnp.float32), jnp.asarray(d.boundary.z_sin, jnp.float32), jnp.asarray(req_arr, jnp.float32))
            cs = types.Coilset(coil_x_n=np.asarray(px).tolist(), coil_y_n=np.asarray(py).tolist(), coil_z_n=np.asarray(pz).tolist(), currents=np.asarray(cur).tolist(), n_field_periods=3, is_stellarator_symmetric=True)
            preds.append(d.model_copy(update={"predicted_coilset": cs}))
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        all_scores.extend(bs.per_instance)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    sf, ms = ov["strict_feasibility"], ov["mean"]
    print(f"\n=== {label} | strict={sf:.4f} mean={ms:.4f} ===", flush=True)
    for f in fields:
        pass_r = np.mean([s.metric_scores.violations[f] <= 1e-3 for s in all_scores])
        med_v = np.median([s.metric_scores.violations[f] for s in all_scores])
        print(f"  {f:40s} pass={pass_r:.3f} med_viol={med_v:.4f}", flush=True)
