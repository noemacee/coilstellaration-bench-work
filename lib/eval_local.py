import argparse
import os
import pickle
from pathlib import Path
import numpy as np

os.environ.setdefault("JAX_PLATFORMS", "cpu")

from coilstellaration import data_utils
from coilstellaration.benchmark import scoring, scoring_types
from leaderboard.src.backend import config, evaluate, onnx_model

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def load_eval_cached(track: str, stratum: str, n: int):
    cache_file = CACHE_DIR / f"{track}_{stratum}_n{n}.pkl"
    if cache_file.exists():
        with open(cache_file, "rb") as f:
            return pickle.load(f)
    data = data_utils.load_benchmark_dataset(track=track, stratum=stratum, split="eval", n=n)
    with open(cache_file, "wb") as f:
        pickle.dump(data, f)
    return data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("onnx_path", type=str)
    p.add_argument("--track", type=str, default="fixed_shape")
    p.add_argument("--n", type=int, default=20)
    args = p.parse_args()

    model = onnx_model.OnnxModel(args.onnx_path)
    n_params = onnx_model.count_parameters(args.onnx_path)
    errors = onnx_model.validate_onnx_contract(args.onnx_path)
    if errors:
        print("ONNX CONTRACT ERRORS:", errors)

    all_scores = []
    all_times = []
    achieved_cache = {}

    for stratum in ("loose", "medium", "tight"):
        eval_datas = load_eval_cached(args.track, stratum, args.n)
        preds, times = evaluate.inference_model(model=model, eval_datas=eval_datas, deadline=None)
        bench_score, n_failed = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        summary = scoring.aggregate_instances(bench_score.per_instance, config.SCORING_SETTINGS)
        t_ms = np.nanmean(times) * 1000.0
        sf = summary["strict_feasibility"]
        s09 = summary["feasibility_rate_0p9"]
        mn = summary["mean"]
        print(
            f"[{args.track}/{stratum} n={len(eval_datas)}] "
            f"strict={sf:.4f} soft0.9={s09:.4f} mean={mn:.4f} time={t_ms:.3f}ms failed={n_failed}"
        )
        all_scores.extend(bench_score.per_instance)
        all_times.extend(times)

    overall = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    t_ms_all = np.nanmean(all_times) * 1000.0
    print("=" * 72)
    osf = overall["strict_feasibility"]
    os09 = overall["feasibility_rate_0p9"]
    omn = overall["mean"]
    omd = overall["median"]
    op10 = overall["p10"]
    print(
        f"OVERALL ({args.track}, n={len(all_scores)}, params={n_params:,}, time={t_ms_all:.3f}ms): "
        f"strict={osf:.4f} soft0.9={os09:.4f} mean={omn:.4f} median={omd:.4f} p10={op10:.4f}"
    )

    fields = list(scoring_types.REQUIREMENT_METRIC_DIRECTIONS)
    print("Per-metric breakdown:")
    for fld in fields:
        softs = [s.metric_scores.soft_scores[fld] for s in all_scores]
        viols = [s.metric_scores.violations[fld] for s in all_scores]
        pass_rate = np.mean([v <= 1e-3 for v in viols])
        med_viol = np.median(viols)
        print(f"  {fld:44s} | pass={pass_rate:.3f} | mean_soft={np.mean(softs):.3f} | med_viol={med_viol:.4f}")


if __name__ == "__main__":
    main()
