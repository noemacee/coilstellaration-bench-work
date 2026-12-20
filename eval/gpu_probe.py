#!/usr/bin/env python3
"""Fast GPU jax.vmap / JIT diagnostic & ablation probe for Proxima CoilStellaration-Bench.

Lets worker agents test 5-10 solver/physics ideas on the RTX PRO 6000 in ~15-30s
before spending time on full jax2onnx tracing + 1-core ORT evaluation.

Usage examples:
  # Probe variable_shape tight stratum on GPU with exact DESC scoring:
  python3 eval/gpu_probe.py --module export_fresh_lm_var_v19 --fn solve_full \
      --track variable_shape --stratum tight --n 20 --desc

  # Probe only the 5 failing tight indices (super fast ~15s):
  python3 eval/gpu_probe.py --module export_fresh_lm_var_v19 --fn solve_full \
      --track variable_shape --stratum tight --n 20 --indices 2,3,6,13,17 --desc

  # Probe fixed_shape with jax.vmap batching on GPU:
  python3 eval/gpu_probe.py --module export_fresh_lm_fixed --fn solve_full \
      --track fixed_shape --stratum all --n 20 --vmap --desc
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
REPO_DIR = Path(__file__).resolve().parent.parent
for _p in (str(REPO_DIR), str(REPO_DIR / "lib")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_cached(cache_dir: Path, track: str, stratum: str, split: str, n: int):
    from coilstellaration import data_utils

    cache_dir.mkdir(parents=True, exist_ok=True)
    tag = "full" if n == 0 else f"n{n}"
    prefix = "" if split == "eval" else f"{split}_"
    p = cache_dir / f"{prefix}{track}_{stratum}_{tag}.pkl"
    if p.exists():
        with p.open("rb") as f:
            return pickle.load(f)
    data = data_utils.load_benchmark_dataset(track=track, stratum=stratum, split=split, n=n)
    with p.open("wb") as f:
        pickle.dump(data, f)
    return data


def main() -> int:
    parser = argparse.ArgumentParser(description="Fast GPU JAX/vmap diagnostic probe")
    parser.add_argument("--module", required=True, help="Python module name inside repo/ (e.g. export_fresh_lm_var_v19)")
    parser.add_argument("--fn", default="solve_full", help="Solver function name in module")
    parser.add_argument("--track", choices=("fixed_shape", "variable_shape"), default="variable_shape")
    parser.add_argument("--stratum", choices=("all", "loose", "medium", "tight"), default="tight")
    parser.add_argument("--split", choices=("eval", "train"), default="eval")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--indices", type=str, default="", help="Optional comma-separated indices within stratum")
    parser.add_argument("--vmap", action="store_true", help="Batch all instances via jax.vmap on GPU")
    parser.add_argument("--desc", action="store_true", help="Run exact DESC scoring on predicted coilsets")
    parser.add_argument("--cpu", action="store_true", help="Force CPU instead of GPU")
    parser.add_argument("--out", type=str, default="", help="Optional path to write JSON summary")
    args = parser.parse_args()

    if args.cpu:
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ["JAX_PLATFORMS"] = "cuda,cpu"
        try:
            import desc
            desc.set_device("gpu")
        except Exception as exc:
            print(f"[WARN] desc.set_device('gpu') failed: {exc}", file=sys.stderr, flush=True)

    import jax
    import jax.numpy as jnp
    import numpy as np

    Path("/tmp/hq-jax-cache").mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", "/tmp/hq-jax-cache")

    # Initialize CUDA backend BEFORE importing coilstellaration/leaderboard/onnxruntime
    # so JAX stays locked on CudaDevice(id=0).
    _devs = jax.devices()
    from coilstellaration.benchmark import scoring, scoring_types
    from leaderboard.src.backend import config, evaluate, marshal

    print(f"gpu_probe devices: {_devs}", flush=True)
    mod = importlib.import_module(args.module)
    fn = getattr(mod, args.fn)

    cache_dir = Path.home() / "coilstellaration-work" / "eval_cache"
    if not cache_dir.exists() and "HQ_ARTIFACTS_DIR" in os.environ:
        cache_dir = Path(os.environ["HQ_ARTIFACTS_DIR"]).expanduser() / "eval_cache"

    strata = ("loose", "medium", "tight") if args.stratum == "all" else (args.stratum,)
    idx_filter = [int(x) for x in args.indices.split(",") if x.strip()] if args.indices else None

    eval_items = []
    stratum_tags = []
    for s in strata:
        ds = load_cached(cache_dir, args.track, s, args.split, args.n)
        if idx_filter is not None:
            ds = [ds[i] for i in idx_filter if i < len(ds)]
        for ed in ds:
            eval_items.append(ed)
            stratum_tags.append(s)

    if not eval_items:
        print("No eval items selected.", file=sys.stderr)
        return 1

    # Marshal inputs into arrays; auto-detect 3-arg vs 5-arg solver signature
    inputs_list = [marshal.eval_data_to_inputs(ed.boundary, ed.requirement_metrics) for ed in eval_items]
    n_args = len(inspect.signature(fn).parameters)
    takes_shape_args = n_args >= 5

    t0 = time.perf_counter()
    if args.vmap:
        brc = jnp.asarray(np.stack([inp["boundary_r_cos"] for inp in inputs_list]), jnp.float32)
        bzs = jnp.asarray(np.stack([inp["boundary_z_sin"] for inp in inputs_list]), jnp.float32)
        req = jnp.asarray(np.stack([inp["requirement_metrics"] for inp in inputs_list]), jnp.float32)
        if takes_shape_args:
            nfp = jnp.asarray([int(inp["n_field_periods"]) for inp in inputs_list], jnp.int32)
            nc = jnp.asarray([int(inp["n_coils_per_half_period"]) for inp in inputs_list], jnp.int32)
            vfn = jax.jit(jax.vmap(fn))
            cx_b, cy_b, cz_b, cu_b = vfn(brc, bzs, req, nfp, nc)
        else:
            vfn = jax.jit(jax.vmap(fn))
            cx_b, cy_b, cz_b, cu_b = vfn(brc, bzs, req)
        jax.block_until_ready(cu_b)
        compile_and_run_s = time.perf_counter() - t0
        cx_np, cy_np, cz_np, cu_np = np.asarray(cx_b), np.asarray(cy_b), np.asarray(cz_b), np.asarray(cu_b)
        outputs_list = []
        for i, inp in enumerate(inputs_list):
            k = int(inp["n_coils_per_half_period"])
            outputs_list.append({
                "coil_x_n": cx_np[i, :k],
                "coil_y_n": cy_np[i, :k],
                "coil_z_n": cz_np[i, :k],
                "currents": cu_np[i, :k],
            })
        solve_s = compile_and_run_s
    else:
        jfn = jax.jit(fn)
        outputs_list = []
        for i, inp in enumerate(inputs_list):
            brc = jnp.asarray(inp["boundary_r_cos"], jnp.float32)
            bzs = jnp.asarray(inp["boundary_z_sin"], jnp.float32)
            req = jnp.asarray(inp["requirement_metrics"], jnp.float32)
            if takes_shape_args:
                cx, cy, cz, cu = jfn(brc, bzs, req, jnp.int32(inp["n_field_periods"]), jnp.int32(inp["n_coils_per_half_period"]))
            else:
                cx, cy, cz, cu = jfn(brc, bzs, req)
            jax.block_until_ready(cu)
            k = int(inp["n_coils_per_half_period"])
            outputs_list.append({
                "coil_x_n": np.asarray(cx)[:k],
                "coil_y_n": np.asarray(cy)[:k],
                "coil_z_n": np.asarray(cz)[:k],
                "currents": np.asarray(cu)[:k],
            })
        solve_s = time.perf_counter() - t0

    print(f"GPU solve finished {len(eval_items)} instances in {solve_s:.2f}s (vmap={args.vmap})", flush=True)

    summary_out: dict = {
        "module": args.module,
        "fn": args.fn,
        "track": args.track,
        "stratum": args.stratum,
        "n_total": len(eval_items),
        "solve_seconds": round(solve_s, 3),
        "vmap": args.vmap,
        "devices": [str(d) for d in jax.devices()],
    }

    if args.desc:
        t_desc = time.perf_counter()
        preds = []
        for ed, out in zip(eval_items, outputs_list):
            ed_c = ed.model_copy()
            ed_c.predicted_coilset = marshal.outputs_to_coilset(out, ed.desc_equilibrium)
            preds.append(ed_c)
        bench_score, n_failed = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
        desc_s = time.perf_counter() - t_desc
        agg = scoring.aggregate_instances(bench_score.per_instance, config.SCORING_SETTINGS)

        per_metric = {}
        for fld in list(scoring_types.REQUIREMENT_METRIC_DIRECTIONS):
            viols = [float(s.metric_scores.violations[fld]) for s in bench_score.per_instance]
            per_metric[fld] = {
                "pass_rate": float(np.mean([v <= 1e-3 for v in viols])),
                "max_viol": float(np.max(viols)),
            }

        failures = []
        for idx, (s_tag, ed, inst) in enumerate(zip(stratum_tags, preds, bench_score.per_instance)):
            if not inst.metric_scores.strictly_feasible:
                viols = {k: round(float(v), 4) for k, v in inst.metric_scores.violations.items() if v > 1e-3}
                failures.append({
                    "stratum": s_tag,
                    "idx": idx,
                    "boundary_id": ed.boundary_id,
                    "nfp": int(ed.boundary.n_field_periods),
                    "ncoils": int(ed.predicted_coilset.coil_x_n.shape[0]),
                    "agg": round(float(inst.aggregate), 4),
                    "viols": viols,
                })

        summary_out.update({
            "desc_seconds": round(desc_s, 3),
            "n_failed": int(n_failed),
            "strict_feasibility": float(agg["strict_feasibility"]),
            "feasibility_rate_0p9": float(agg["feasibility_rate_0p9"]),
            "mean": float(agg["mean"]),
            "p10": float(agg["p10"]),
            "per_metric": per_metric,
            "failures": failures,
        })
        print(
            f"DESC [{args.track}/{args.stratum} n={len(eval_items)}] "
            f"strict={agg['strict_feasibility']:.4f} mean={agg['mean']:.4f} p10={agg['p10']:.4f} "
            f"failed={n_failed} (solve={solve_s:.1f}s, desc={desc_s:.1f}s)",
            flush=True,
        )
        for fld, md in per_metric.items():
            print(f"  {fld:42s} pass={md['pass_rate']:.3f} max_viol={md['max_viol']:.4f}")
        for fl in failures:
            print(f"  FAIL {fl['stratum']}[{fl['idx']}] {fl['boundary_id']} nfp={fl['nfp']} nc={fl['ncoils']} agg={fl['agg']} {fl['viols']}")

    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary_out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
