import pickle, numpy as np, jax, jax.numpy as jnp
from pathlib import Path
import train_e2e_k4_stable as ek4
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate

eval_datas = eval_local.load_eval_cached("fixed_shape", "tight", 20)

for name, ckpt in [("p_init_distill", "p_init_distill.pkl"), ("p_init_e2e_k4_best", "p_init_e2e_k4_best.pkl")]:
    with open(Path.home() / "coilstellaration-work" / "checkpoints" / ckpt, "rb") as f:
        ws = pickle.load(f)
    pi = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
    st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])
    jit_solve = jax.jit(lambda brc, bzs, rq: ek4.solve_k4(pi, st, brc, bzs, rq))
    preds = []
    for d in eval_datas:
        req_arr = np.array([
            d.requirement_metrics.min_normalized_coil_to_coil_distance,
            d.requirement_metrics.min_normalized_coil_to_plasma_distance,
            d.requirement_metrics.max_normalized_coil_curvature,
            d.requirement_metrics.max_normalized_field_error,
        ], dtype=np.float32)
        px, py, pz, cur = jit_solve(
            jnp.asarray(d.boundary.r_cos, jnp.float32),
            jnp.asarray(d.boundary.z_sin, jnp.float32),
            jnp.asarray(req_arr, jnp.float32),
        )
        cs = types.Coilset(
            coil_x_n=np.asarray(px).tolist(),
            coil_y_n=np.asarray(py).tolist(),
            coil_z_n=np.asarray(pz).tolist(),
            currents=np.asarray(cur).tolist(),
            n_field_periods=int(d.boundary.n_field_periods), is_stellarator_symmetric=True,
        )
        preds.append(d.model_copy(update={"predicted_coilset": cs}))
    bs, nf = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    summ = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    sf, ms = summ["strict_feasibility"], summ["mean"]
    print(f"=== {name} (S=256, P=20, K=4) on tight n=20 ===")
    print(f"  strict={sf:.4f} mean={ms:.4f}")
    for k, v in summ.get("per_metric", {}).items():
        pr, mv = v["pass_rate"], v["median_violation"]
        print(f"    {k:40s} pass={pr:.3f} med_viol={mv:.4f}")
