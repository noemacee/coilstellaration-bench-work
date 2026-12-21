#!/usr/bin/env python3
"""Phase 3 Baseline Scoreboard Runner: ID-Bench, OOD-Bench, and Init-Bench (Tier A & Tier B).

Runs honest, apples-to-apples baselines across all frozen suites:
  1. circular_offset      — Analytic modular circular-offset initializer
  2. regcoil_sweep        — Fair 8-point lambda-swept Landreman (2017) linear-PDE REGCOIL (offset matched to req_cp)
  3. pareto_h4_var_nn     — Existing train-only equivariant Coil-Transformer (0-step + frozen downstream opts;
                            plus K=16 requirement-jitter sampling on ID-Bench to exercise Pass@K & Chamfer)
  4. pareto_h5v4_var_onnx — Frozen hybrid solver reference upper bound on ID-Bench (1-core CPU ORT)

Writes comprehensive structured JSON to --out (default $HQ_RUN_DIR/phase3_id_ood_init_baselines.json).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths

paths.ensure_lib_on_path()

from eval import research_bench as rb


def _load_h4_nn_predictor(ckpt_path: Path):
    """Load frozen train-only pareto_h4_var.pkl equivariant Coil-Transformer predictor."""
    import jax
    import jax.numpy as jnp
    from train_coil_equiv_var import N_MAX, forward_var

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])

    @jax.jit
    def _pred_jit(brc, bzs, reqs, nfp, nc):
        cx, cy, cz, cur, _, _, _ = forward_var(params, brc, bzs, reqs, nfp, nc)
        return cx, cy, cz, cur

    # Warm-up compile once
    _ = _pred_jit(
        jnp.zeros((5, 9), jnp.float32),
        jnp.zeros((5, 9), jnp.float32),
        jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32),
        jnp.int32(3),
        jnp.int32(5),
    )

    def predict(r_cos: np.ndarray, z_sin: np.ndarray, reqs: np.ndarray, nfp: int, ncoils: int):
        """Predict coilset if topology fits (nfp <= 5, nc <= 8); truncates/pads boundary to (5, 9)."""
        if ncoils > N_MAX or nfp > 5 or nfp < 2:
            return None, {"supported": False, "reason": f"topology_oob(nfp={nfp},nc={ncoils})"}
        t0 = time.perf_counter()
        # Extract central (5, 9) block (M<=4, |N|<=4) — explicitly measures truncation penalty on high_order!
        M_src, N_tot = r_cos.shape
        N_src = (N_tot - 1) // 2
        brc59 = np.zeros((5, 9), dtype=np.float32)
        bzs59 = np.zeros((5, 9), dtype=np.float32)
        m_copy = min(5, M_src)
        n_copy = min(4, N_src)
        brc59[:m_copy, 4 - n_copy : 4 + n_copy + 1] = r_cos[:m_copy, N_src - n_copy : N_src + n_copy + 1]
        bzs59[:m_copy, 4 - n_copy : 4 + n_copy + 1] = z_sin[:m_copy, N_src - n_copy : N_src + n_copy + 1]
        # Same OOD req_cv clamp used in export_universal_solver
        rq = np.array(
            [
                np.clip(reqs[0], 0.05, 2.0),
                np.clip(reqs[1], 0.05, 2.5),
                np.clip(reqs[2], 0.5, 12.0),
                np.clip(reqs[3], 0.002, 1.0),
            ],
            dtype=np.float32,
        )
        cx, cy, cz, cur = _pred_jit(
            jnp.asarray(brc59), jnp.asarray(bzs59), jnp.asarray(rq), jnp.int32(nfp), jnp.int32(ncoils)
        )
        cx.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return (
            np.asarray(cx[:ncoils], dtype=np.float64),
            np.asarray(cy[:ncoils], dtype=np.float64),
            np.asarray(cz[:ncoils], dtype=np.float64),
            np.asarray(cur[:ncoils], dtype=np.float64),
        ), {"supported": True, "init_ms": dt_ms, "truncated_boundary": (M_src > 5 or N_src > 4)}

    return predict


def _extract_surf_points_for_lm(eq, nfp: int, sym: bool) -> tuple[np.ndarray, np.ndarray, float]:
    """Evaluate 32x16 half-period surface points + normals for frozen JAX LM (512 pts = divisible by 8)."""
    from desc.grid import LinearGrid

    sg = LinearGrid(M=31, N=15, NFP=nfp, sym=sym)
    sd = eq.compute(["x", "n_rho"], grid=sg, basis="xyz")
    xyz = np.asarray(sd["x"], dtype=np.float32)
    nrm = np.asarray(sd["n_rho"], dtype=np.float32)
    # Pad to multiple of 8 for jax.lax.map chunking
    rem = xyz.shape[0] % 8
    if rem != 0:
        pad = 8 - rem
        xyz = np.concatenate([xyz, xyz[:pad]], axis=0)
        nrm = np.concatenate([nrm, nrm[:pad]], axis=0)
    a = float(np.asarray(eq.compute("a")["a"]))
    return xyz, nrm, a


def _summarize_eval_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"n": 0}
    n = len(recs)
    n_supp = sum(1 for r in recs if r.get("supported", True))
    strict_all = [1.0 if r.get("strict", False) else 0.0 for r in recs]
    has_phys = any((r.get("physically_valid_strict") is not None) for r in recs if r.get("supported", True))
    phys_strict = [1.0 if r.get("physically_valid_strict") else 0.0 for r in recs]
    soft_all = [1.0 if r.get("soft09", False) else 0.0 for r in recs]
    score_all = [float(r.get("score", 0.0)) for r in recs]
    init_ms = [float(r["init_ms"]) for r in recs if r.get("init_ms") is not None and np.isfinite(r["init_ms"])]
    fe_vals = [float(r["fe"]) for r in recs if r.get("fe") is not None and np.isfinite(r["fe"])]
    lk_vals = [
        1.0 if r["linking_passed"] else 0.0
        for r in recs
        if r.get("supported", True) and r.get("linking_passed") is not None
    ]
    gate_keys = (
        "linking_passed", "coils_outside_plasma", "no_self_intersection",
        "anti_cusp_ok", "current_balance_ok", "net_current_eff_ok", "length_ok",
    )
    gate_rates = {}
    for gk in gate_keys:
        vals = [1.0 if r.get("physical_gates", {}).get(gk, True) else 0.0 for r in recs if r.get("supported", True) and r.get("physical_gates")]
        if vals:
            gate_rates[gk] = float(np.mean(vals))
    per_m = {}
    for mk in ("cc", "cp", "cv", "fe"):
        v = [1.0 if (r.get("violations", {}).get(mk, 1.0) <= 1e-3) else 0.0 for r in recs]
        per_m[mk] = float(np.mean(v))
    return {
        "n": n,
        "n_supported": n_supp,
        "strict": float(np.mean(strict_all)),
        "physically_valid_strict": float(np.mean(phys_strict)) if has_phys else None,
        "soft09": float(np.mean(soft_all)),
        "mean_score": float(np.mean(score_all)),
        "median_score": float(np.median(score_all)),
        "per_metric_pass": per_m,
        "fe_median": float(np.median(fe_vals)) if fe_vals else None,
        "linking_pass_rate": float(np.mean(lk_vals)) if lk_vals else None,
        "physical_gate_rates": gate_rates,
        "init_ms_mean": float(np.mean(init_ms)) if init_ms else None,
        "init_ms_median": float(np.median(init_ms)) if init_ms else None,
    }


def load_id_eval_instances(n_per_stratum: int = 20, unique_boundaries: bool = True) -> list[rb.BenchmarkInstance]:
    """Load official variable_shape eval instances with 60 COMPLETELY UNIQUE plasma boundaries (v1.1)!

    Fixes the v1.0 flaw where taking the first 20 consecutive rows per stratum yielded only ~9
    unique boundary_ids across all 60 shapes.
    """
    from coilstellaration import data_utils
    from desc.equilibrium import Equilibrium

    out: list[rb.BenchmarkInstance] = []
    rng = np.random.default_rng(20261221)
    used_bids: set[str] = set()

    for strat in ("loose", "medium", "tight"):
        if unique_boundaries:
            df = data_utils.load_benchmark_dataframe(track="variable_shape", stratum=strat, split="eval")
            perm = rng.permutation(len(df))
            picked_pos: list[int] = []
            bid_col = df["constellaration_boundary_id"].astype(str).to_numpy()
            for pos in perm:
                bid = bid_col[pos]
                if bid in used_bids:
                    continue
                used_bids.add(bid)
                picked_pos.append(int(pos))
                if len(picked_pos) >= n_per_stratum:
                    break
            sub_df = df.iloc[picked_pos].reset_index(drop=True)
            evs = data_utils.load_dataset(sub_df, n=0)
        else:
            evs = data_utils.load_benchmark_dataset(track="variable_shape", stratum=strat, split="eval", n=n_per_stratum)
        for idx, e in enumerate(evs):
            r_cos = np.asarray(e.boundary.r_cos, dtype=np.float64)
            z_sin = np.asarray(e.boundary.z_sin, dtype=np.float64)
            nfp = int(e.boundary.n_field_periods)
            sym = bool(e.boundary.is_stellarator_symmetric)
            rm = e.requirement_metrics
            nc = int(rm.n_coils_per_half_period)
            reqs = np.array(
                [
                    float(rm.min_normalized_coil_to_coil_distance),
                    float(rm.min_normalized_coil_to_plasma_distance),
                    float(rm.max_normalized_coil_curvature),
                    float(rm.max_normalized_field_error),
                ],
                dtype=np.float64,
            )
            dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            a = abs(float(np.asarray(eq.compute("a")["a"])))
            out.append(
                rb.BenchmarkInstance(
                    instance_id=f"id_{strat}_{idx:03d}_{e.boundary_id}",
                    category=strat,
                    source="coilstellaration_eval",
                    nfp=nfp,
                    ncoils=nc,
                    sym=sym,
                    r_cos=r_cos,
                    z_sin=z_sin,
                    reqs=reqs,
                    minor_radius=a,
                    meta={"stratum": strat, "boundary_id": str(e.boundary_id)},
                )
            )
    n_u = len({x.meta["boundary_id"] for x in out})
    print(f"[ID-Bench v1.1] Loaded {len(out)} shapes spanning {n_u} UNIQUE plasma boundaries!", flush=True)
    return out


def run_initializer_and_init_bench(
    instances: list[rb.BenchmarkInstance],
    suite_name: str,
    nn_predict,
    jax_lm_getter,
    checkpoints: tuple[int, ...] = (0, 5, 15, 40),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Run all 3 initializers (0-step + Init-Bench Tier A frozen JAX LM) on a suite."""
    from desc.equilibrium import Equilibrium

    methods = ["circular_offset", "regcoil_sweep", "pareto_h4_var_nn"]
    step_records: dict[str, dict[int, list[dict[str, Any]]]] = {
        m: {s: [] for s in checkpoints} for m in methods
    }
    init_cache: dict[str, dict[str, Any]] = {}  # instance_id -> method -> (cx,cy,cz,cur,init_ms)
    steps_to_feas: dict[str, list[int]] = {m: [] for m in methods}
    wall_to_feas_ms: dict[str, list[float]] = {m: [] for m in methods}

    for i_idx, inst in enumerate(instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, inst.nfp, inst.sym)
        init_cache[inst.instance_id] = {}

        for method in methods:
            # 1. Produce 0-step initialization
            if method == "circular_offset":
                t0 = time.perf_counter()
                cx0, cy0, cz0, cur0 = rb.circular_offset_init(
                    inst.r_cos, inst.z_sin, inst.nfp, inst.ncoils, inst.reqs[1], inst.minor_radius, coil_order=7
                )
                init_ms = (time.perf_counter() - t0) * 1000.0
                supported = True
                extra_info = {}
            elif method == "regcoil_sweep":
                cx0, cy0, cz0, cur0, extra_info = rb.regcoil_lambda_sweep_init(
                    eq, ncoils=inst.ncoils, reqs=inst.reqs, coil_order=7
                )
                init_ms = float(extra_info["init_ms"])
                supported = True
            else:
                res_nn, extra_info = nn_predict(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils)
                if res_nn is None:
                    supported = False
                    cx0 = cy0 = cz0 = cur0 = None
                    init_ms = None
                else:
                    cx0, cy0, cz0, cur0 = res_nn
                    init_ms = float(extra_info["init_ms"])
                    supported = True

            if not supported:
                for s in checkpoints:
                    step_records[method][s].append(
                        {
                            "instance_id": inst.instance_id,
                            "category": inst.category,
                            "supported": False,
                            "strict": False,
                            "physically_valid_strict": False,
                            "soft09": False,
                            "score": 0.0,
                            "init_ms": None,
                            "extra": extra_info,
                        }
                    )
                continue

            init_cache[inst.instance_id][method] = {
                "cx": cx0, "cy": cy0, "cz": cz0, "cur": cur0, "init_ms": init_ms, "extra": extra_info,
            }

            # 2. Run frozen JAX LM trajectory (0, 5, 15, 40 steps)
            runner = jax_lm_getter(inst.nfp, inst.ncoils, coil_order=7, sym=inst.sym)
            snaps = runner(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, inst.reqs, checkpoints=checkpoints)

            first_feas_step = None
            first_feas_wall = None
            for s in checkpoints:
                cxs, cys, czs, curs, opt_ms = snaps[s]
                full_gates = s in (0, checkpoints[-1])
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs,
                    reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
                    surf_m=80, surf_n=80, coil_n=200,
                    check_linking=full_gates,
                    check_outside_plasma=full_gates,
                    check_self_intersection=full_gates,
                    axis_curve=ax_xyz,
                    r_cos=inst.r_cos,
                    z_sin=inst.z_sin,
                )
                rec = {
                    "instance_id": inst.instance_id,
                    "category": inst.category,
                    "supported": True,
                    "strict": ev["strict"],
                    "physically_valid_strict": ev["physically_valid_strict"] if full_gates else None,
                    "soft09": ev["soft09"],
                    "score": ev["score"],
                    "fe": ev["max_normalized_field_error"],
                    "bn_rms": ev["bn_rms"],
                    "violations": ev["violations"],
                    "linking_passed": ev["linking"]["linking_passed"] if (full_gates and ev["linking"]) else None,
                    "physical_gates": ev["physical_gates"] if full_gates else {},
                    "init_ms": init_ms,
                    "opt_ms": opt_ms,
                    "total_ms": init_ms + opt_ms,
                    "extra": extra_info if s == 0 else {},
                }
                step_records[method][s].append(rec)
                if ev["strict"] and first_feas_step is None:
                    first_feas_step = s
                    first_feas_wall = init_ms + opt_ms

            if first_feas_step is not None:
                steps_to_feas[method].append(first_feas_step)
                wall_to_feas_ms[method].append(first_feas_wall)

        if (i_idx + 1) % 10 == 0 or (i_idx + 1) == len(instances):
            print(
                f"  [{suite_name}] {i_idx + 1}/{len(instances)} evaluated | "
                + " | ".join(
                    f"{m} s0={np.mean([r['strict'] for r in step_records[m][0]]):.3f} "
                    f"s40={np.mean([r['strict'] for r in step_records[m][40]]):.3f}"
                    for m in methods
                ),
                flush=True,
            )

    # Aggregate summaries overall and by category
    categories = sorted({inst.category for inst in instances})
    summary = {}
    for method in methods:
        by_step = {}
        for s in checkpoints:
            recs = step_records[method][s]
            by_step[f"step_{s}"] = {
                "overall": _summarize_eval_records(recs),
                "by_category": {
                    cat: _summarize_eval_records([r for r in recs if r["category"] == cat])
                    for cat in categories
                },
            }
        # Trapped-basin failure rate = fraction failing to reach strict feasibility by max checkpoint
        max_s = checkpoints[-1]
        max_recs = [r for r in step_records[method][max_s] if r.get("supported", True)]
        trapped_rate = float(np.mean([0.0 if r["strict"] else 1.0 for r in max_recs])) if max_recs else 1.0
        regcoil_fail_n = sum(
            1 for r in step_records[method][0] if r.get("extra", {}).get("regcoil_failed", False)
        )
        n_supp_max = max(len(max_recs), 1)
        summary[method] = {
            "by_step": by_step,
            "trapped_basin_failure_rate_at_max_step": trapped_rate,
            "ever_strict_rate_among_supported": float(len(steps_to_feas[method]) / n_supp_max),
            "n_reached_strict": len(steps_to_feas[method]),
            "median_steps_to_strict_when_solved": (
                float(np.median(steps_to_feas[method])) if steps_to_feas[method] else None
            ),
            "median_wall_ms_to_strict_when_solved": (
                float(np.median(wall_to_feas_ms[method])) if wall_to_feas_ms[method] else None
            ),
            "regcoil_cut_failures": int(regcoil_fail_n),
            "step_max_per_instance": [
                {
                    "instance_id": r["instance_id"],
                    "supported": r.get("supported", True),
                    "score": r.get("score", 0.0),
                    "fe": r.get("fe"),
                    "strict": r.get("strict", False),
                    "physically_valid_strict": r.get("physically_valid_strict", False),
                }
                for r in step_records[method][max_s]
            ],
        }
    return summary, init_cache


def run_id_pass_at_k_and_onnx_ref(
    id_instances: list[rb.BenchmarkInstance],
    nn_predict,
    onnx_path: Path,
    multibasin_npz: Path | None = None,
) -> dict[str, Any]:
    """Evaluate K=16 requirement-jittered NN (Pass@K + stratum Chamfer + Holdout Mode Recall) & frozen ONNX ref."""
    from desc.equilibrium import Equilibrium

    # 1. K=16 requirement-jittered sampling with pareto_h4_var.pkl on all 60 unique-boundary ID shapes
    print("\n[ID-Bench v1.1 Pass@K] Running K=16 requirement-jittered samples on pareto_h4_var_nn...", flush=True)
    rng = np.random.default_rng(12345)
    K = 16
    samples_per_shape = []
    for inst in id_instances:
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        shape_s = []
        for k in range(K):
            if k == 0:
                rq_k = inst.reqs.copy()
            else:
                rq_k = inst.reqs * np.exp(rng.normal(0.0, 0.12, size=4))
            res_nn, _ = nn_predict(inst.r_cos, inst.z_sin, rq_k, inst.nfp, inst.ncoils)
            cx, cy, cz, cur = res_nn
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs,
                nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
            phys_valid_strict = False
            if ev["strict"] and ev["all_physical_gates_passed"]:
                pts_lk, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
                lk_ok = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=inst.nfp, sym=inst.sym)["linking_passed"]
                out_ok = rb.check_coils_outside_plasma(pts_u, inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)["coils_outside_plasma"]
                si_ok = rb.check_coil_self_intersection(pts_u, minor_radius=ev["minor_radius"])["no_self_intersection"]
                phys_valid_strict = bool(lk_ok and out_ok and si_ok)
            shape_s.append(
                {
                    "category": inst.category,
                    "strict": ev["strict"],
                    "physically_valid_strict": phys_valid_strict,
                    "soft09": ev["soft09"],
                    "score": ev["score"],
                    "mean_length_over_a": ev["planarity"]["mean_length_over_a"],
                    "pts_unique": pts_u,
                    "nfp": inst.nfp,
                    "sym": inst.sym,
                    "minor_radius": inst.minor_radius,
                }
            )
        samples_per_shape.append(shape_s)
    nn_pass_at_k = rb.compute_pass_at_k_and_diversity(samples_per_shape, ks=(1, 4, 16), n_arclength_pts=96)
    print(f"  pareto_h4_var_nn jittered Pass@K: {nn_pass_at_k}", flush=True)

    # 1b. Holdout Multi-Basin Mode Recall / Precision baseline (30 unseen holdout boundaries with >=8-12 real coilsets!)
    mode_recall = {}
    if multibasin_npz is not None and multibasin_npz.exists():
        print(f"\n[ID-Bench v1.1 Holdout Mode Recall] Evaluating K=16 NN on {multibasin_npz.name}...", flush=True)
        mb_d = np.load(multibasin_npz, allow_pickle=False)
        mb_idx = json.loads(str(mb_d["__index_json__"]))
        mb_gens: list[list[dict[str, Any]]] = []
        mb_refs: list[list[np.ndarray]] = []
        mb_nfps: list[int] = []
        mb_as: list[float] = []
        for rec in mb_idx:
            p = f"mb_{rec['idx']:03d}"
            r_c = np.array(mb_d[f"{p}_r_cos"], dtype=np.float64)
            z_s = np.array(mb_d[f"{p}_z_sin"], dtype=np.float64)
            reqs_mb = np.array(mb_d[f"{p}_reqs"], dtype=np.float64)
            rcx = np.array(mb_d[f"{p}_ref_cx"], dtype=np.float64)
            rcy = np.array(mb_d[f"{p}_ref_cy"], dtype=np.float64)
            rcz = np.array(mb_d[f"{p}_ref_cz"], dtype=np.float64)
            nf = int(rec["nfp"])
            nc = int(rec["ncoils"])
            a_mb = float(rec["minor_radius"])
            dsurf = rb.build_desc_surface(r_c, z_s, nfp=nf, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            refs_i = [rb.eval_fourier_coils(rcx[m], rcy[m], rcz[m], n_pts=96)[0] for m in range(rcx.shape[0])]
            gens_i = []
            for k in range(K):
                rq_k = reqs_mb if k == 0 else reqs_mb * np.exp(rng.normal(0.0, 0.12, size=4))
                res_nn, _ = nn_predict(r_c, z_s, rq_k, nf, nc)
                if res_nn is None:
                    continue
                cx_k, cy_k, cz_k, cur_k = res_nn
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=reqs_mb,
                    nfp=nf, sym=True, surf_m=80, surf_n=80, coil_n=200,
                    check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                    axis_curve=ax_xyz, r_cos=r_c, z_sin=z_s,
                )
                pts_k, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
                phys_valid_strict = False
                if ev["strict"] and ev["all_physical_gates_passed"]:
                    pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
                    lk_ok = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nf, sym=True)["linking_passed"]
                    out_ok = rb.check_coils_outside_plasma(pts_k, r_c, z_s, nfp=nf, sym=True)["coils_outside_plasma"]
                    si_ok = rb.check_coil_self_intersection(pts_k, minor_radius=ev["minor_radius"])["no_self_intersection"]
                    phys_valid_strict = bool(lk_ok and out_ok and si_ok)
                gens_i.append({"strict": ev["strict"], "physically_valid_strict": phys_valid_strict, "pts_unique": pts_k})
            mb_gens.append(gens_i)
            mb_refs.append(refs_i)
            mb_nfps.append(nf)
            mb_as.append(a_mb)
        mode_recall = rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
        print(f"  Holdout Mode Recall/Precision: {mode_recall}", flush=True)

    # 2. Frozen Hybrid ONNX Reference (`pareto_h5v4_var.onnx`) on exact same 60 unique-boundary ID shapes
    onnx_ref = {}
    if onnx_path.exists():
        print(f"\n[ID-Bench Frozen Hybrid Ref] Evaluating {onnx_path.name} on 1-core CPU ORT...", flush=True)
        import onnxruntime as ort
        from eval import eval_oracle

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        with eval_oracle.dedicated_cpu_lease(1):
            sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
            raw_preds = []
            for inst in id_instances:
                t0 = time.perf_counter()
                cx, cy, cz, cur = sess.run(
                    None,
                    {
                        "boundary_r_cos": inst.r_cos.astype(np.float32),
                        "boundary_z_sin": inst.z_sin.astype(np.float32),
                        "requirement_metrics": inst.reqs.astype(np.float32),
                        "n_field_periods": np.array(inst.nfp, dtype=np.int64),
                        "n_coils_per_half_period": np.array(inst.ncoils, dtype=np.int64),
                    },
                )
                dt_ms = (time.perf_counter() - t0) * 1000.0
                raw_preds.append((inst, cx, cy, cz, cur, dt_ms))
        eval_recs = []
        for inst, cx, cy, cz, cur, dt_ms in raw_preds:
            dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs,
                nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            eval_recs.append(
                {
                    "instance_id": inst.instance_id,
                    "category": inst.category,
                    "supported": True,
                    "strict": ev["strict"],
                    "physically_valid_strict": ev["physically_valid_strict"],
                    "soft09": ev["soft09"],
                    "score": ev["score"],
                    "fe": ev["max_normalized_field_error"],
                    "violations": ev["violations"],
                    "linking_passed": ev["linking"]["linking_passed"],
                    "physical_gates": ev["physical_gates"],
                    "init_ms": dt_ms,
                }
            )
        onnx_ref = {
            "onnx": onnx_path.name,
            "overall": _summarize_eval_records(eval_recs),
            "by_category": {
                cat: _summarize_eval_records([r for r in eval_recs if r["category"] == cat])
                for cat in ("loose", "medium", "tight")
            },
        }
        print(
            f"  Frozen Hybrid Ref ({onnx_path.name}): strict={onnx_ref['overall']['strict']:.4f}, "
            f"phys_strict={onnx_ref['overall']['physically_valid_strict']:.4f}, "
            f"mean={onnx_ref['overall']['mean_score']:.4f}, ms={onnx_ref['overall']['init_ms_mean']:.1f}, "
            f"gates={onnx_ref['overall']['physical_gate_rates']}",
            flush=True,
        )

    return {
        "pareto_h4_var_nn_jitter_pass_at_k": nn_pass_at_k,
        "pareto_h4_var_nn_holdout_mode_recall": mode_recall,
        "frozen_hybrid_onnx_ref": onnx_ref,
    }


def run_init_bench_tier_b_simsopt(
    subset_instances: list[rb.BenchmarkInstance],
    init_caches: dict[str, dict[str, Any]],
    checkpoints: tuple[int, ...] = (50, 150, 400),
) -> dict[str, Any]:
    """Init-Bench Tier B1: Real community SIMSOPT L-BFGS on the 20-shape balanced ID+OOD subset."""
    from desc.equilibrium import Equilibrium

    print(f"\n[Init-Bench Tier B1] Running real SIMSOPT L-BFGS (ckpts={checkpoints}) on {len(subset_instances)} ID+OOD shapes...", flush=True)
    methods = ["circular_offset", "regcoil_sweep", "pareto_h4_var_nn"]
    records: dict[str, dict[int, list[dict[str, Any]]]] = {m: {c: [] for c in checkpoints} for m in methods}

    for idx, inst in enumerate(subset_instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        domain = "ID" if inst.source == "coilstellaration_eval" else "OOD"

        for m in methods:
            ic = init_caches.get(inst.instance_id, {}).get(m)
            if ic is None:
                for ck in checkpoints:
                    records[m][ck].append(
                        {
                            "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                            "supported": False, "strict": False, "physically_valid_strict": False,
                            "soft09": False, "score": 0.0, "init_ms": None, "opt_ms": None,
                        }
                    )
                continue
            try:
                snaps = rb.run_frozen_simsopt_coil_opt(
                    inst.r_cos, inst.z_sin, inst.nfp, inst.sym, inst.minor_radius,
                    ic["cx"], ic["cy"], ic["cz"], ic["cur"], reqs=inst.reqs, checkpoints=checkpoints,
                )
                for ck in checkpoints:
                    cxs, cys, czs, curs, opt_ms = snaps[ck]
                    full_g = ck == checkpoints[-1]
                    ev = rb.evaluate_coilset_desc_full(
                        eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs, reqs=inst.reqs,
                        nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                        check_linking=full_g, check_outside_plasma=full_g, check_self_intersection=full_g,
                        axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                    )
                    records[m][ck].append(
                        {
                            "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                            "supported": True, "strict": ev["strict"],
                            "physically_valid_strict": ev["physically_valid_strict"] if full_g else None,
                            "soft09": ev["soft09"], "score": ev["score"],
                            "fe": ev["max_normalized_field_error"], "violations": ev["violations"],
                            "linking_passed": ev["linking"]["linking_passed"] if (full_g and ev["linking"]) else None,
                            "physical_gates": ev["physical_gates"] if full_g else {},
                            "init_ms": ic["init_ms"], "opt_ms": opt_ms, "total_ms": ic["init_ms"] + opt_ms,
                        }
                    )
            except Exception as e:
                print(f"  [SIMSOPT ERR] {inst.instance_id} / {m}: {e}", flush=True)
                for ck in checkpoints:
                    records[m][ck].append(
                        {
                            "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                            "supported": True, "strict": False, "physically_valid_strict": False,
                            "soft09": False, "score": 0.0, "init_ms": ic["init_ms"], "opt_ms": None, "error": str(e)[:120],
                        }
                    )
        print(f"  [Tier B1 SIMSOPT] {idx + 1}/{len(subset_instances)} ({inst.instance_id}, {domain}) done", flush=True)

    out = {"n_subset": len(subset_instances), "checkpoints": list(checkpoints), "methods": {}}
    max_ck = checkpoints[-1]
    for m in methods:
        by_ck = {}
        for ck in checkpoints:
            recs = records[m][ck]
            opt_times = [r["opt_ms"] for r in recs if r.get("opt_ms") is not None]
            by_ck[f"iter_{ck}"] = {
                "overall": _summarize_eval_records(recs),
                "id_10": _summarize_eval_records([r for r in recs if r["domain"] == "ID"]),
                "ood_10": _summarize_eval_records([r for r in recs if r["domain"] == "OOD"]),
                "opt_ms_median": float(np.median(opt_times)) if opt_times else None,
            }
        out["methods"][m] = {"by_iter": by_ck, "per_instance_final": records[m][max_ck]}
    return out


def run_init_bench_tier_b_desc(
    subset_instances: list[rb.BenchmarkInstance],
    init_caches: dict[str, dict[str, Any]],
    maxiter: int = 500,
) -> dict[str, Any]:
    """Init-Bench Tier B2: Real DESC CoilSet ESS optimization (maxiter=500) on 20 ID+OOD shapes."""
    from desc.equilibrium import Equilibrium

    print(f"\n[Init-Bench Tier B2] Running real DESC CoilSet ESS opt (maxiter={maxiter}) on {len(subset_instances)} ID+OOD shapes...", flush=True)
    methods = ["circular_offset", "regcoil_sweep", "pareto_h4_var_nn"]
    records: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}

    for idx, inst in enumerate(subset_instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        domain = "ID" if inst.source == "coilstellaration_eval" else "OOD"

        for m in methods:
            ic = init_caches.get(inst.instance_id, {}).get(m)
            if ic is None:
                records[m].append(
                    {
                        "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                        "supported": False, "strict": False, "physically_valid_strict": False,
                        "soft09": False, "score": 0.0, "init_ms": None, "desc_opt_ms": None,
                    }
                )
                continue
            try:
                cx_f, cy_f, cz_f, cur_f, opt_ms = rb.run_frozen_desc_coil_opt(
                    eq, ic["cx"], ic["cy"], ic["cz"], ic["cur"], reqs=inst.reqs, maxiter=maxiter
                )
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_f, cy=cy_f, cz=cz_f, currents=cur_f, reqs=inst.reqs,
                    nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                    check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                )
                records[m].append(
                    {
                        "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                        "supported": True, "strict": ev["strict"],
                        "physically_valid_strict": ev["physically_valid_strict"],
                        "soft09": ev["soft09"], "score": ev["score"],
                        "fe": ev["max_normalized_field_error"], "violations": ev["violations"],
                        "linking_passed": ev["linking"]["linking_passed"],
                        "physical_gates": ev["physical_gates"],
                        "init_ms": ic["init_ms"], "desc_opt_ms": opt_ms, "total_ms": ic["init_ms"] + opt_ms,
                    }
                )
            except Exception as e:
                print(f"  [DESC ERR] {inst.instance_id} / {m}: {e}", flush=True)
                records[m].append(
                    {
                        "instance_id": inst.instance_id, "domain": domain, "category": inst.category,
                        "supported": True, "strict": False, "physically_valid_strict": False,
                        "soft09": False, "score": 0.0, "init_ms": ic["init_ms"], "desc_opt_ms": None, "error": str(e)[:120],
                    }
                )
        print(f"  [Tier B2 DESC] {idx + 1}/{len(subset_instances)} ({inst.instance_id}, {domain}) done", flush=True)

    out = {"n_subset": len(subset_instances), "maxiter": maxiter, "methods": {}}
    for m in methods:
        recs = records[m]
        opt_times = [r["desc_opt_ms"] for r in recs if r.get("desc_opt_ms") is not None]
        tot_times = [r["total_ms"] for r in recs if r.get("total_ms") is not None]
        out["methods"][m] = {
            "overall": _summarize_eval_records(recs),
            "id_10": _summarize_eval_records([r for r in recs if r["domain"] == "ID"]),
            "ood_10": _summarize_eval_records([r for r in recs if r["domain"] == "OOD"]),
            "desc_opt_ms_median": float(np.median(opt_times)) if opt_times else None,
            "total_ms_median": float(np.median(tot_times)) if tot_times else None,
            "per_instance": recs,
        }
    return out


def _spearman_tier_correlation(
    tier_a_id: dict[str, Any],
    tier_a_ood: dict[str, Any],
    tier_b_recs_by_method: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """Compute Spearman rank correlation between Tier A (step_40) and Tier B final outcomes across shared runs."""
    from scipy.stats import spearmanr

    a_map: dict[tuple[str, str], dict[str, Any]] = {}
    for src in (tier_a_id, tier_a_ood):
        for m, md in src.items():
            for r in md.get("step_max_per_instance", []):
                a_map[(m, r["instance_id"])] = r
    xs_sc, ys_sc, xs_fe, ys_fe = [], [], [], []
    for m, recs in tier_b_recs_by_method.items():
        for r in recs:
            if not r.get("supported", True):
                continue
            ra = a_map.get((m, r["instance_id"]))
            if ra is None or not ra.get("supported", True):
                continue
            xs_sc.append(float(ra["score"]))
            ys_sc.append(float(r["score"]))
            if ra.get("fe") is not None and r.get("fe") is not None:
                xs_fe.append(float(ra["fe"]))
                ys_fe.append(float(r["fe"]))
    r_sc = spearmanr(xs_sc, ys_sc) if len(xs_sc) >= 5 else None
    r_fe = spearmanr(xs_fe, ys_fe) if len(xs_fe) >= 5 else None
    return {
        "n_pairs": len(xs_sc),
        "score_spearman_rho": float(r_sc.statistic) if (r_sc is not None and np.isfinite(r_sc.statistic)) else None,
        "score_spearman_p": float(r_sc.pvalue) if (r_sc is not None and np.isfinite(r_sc.pvalue)) else None,
        "fe_spearman_rho": float(r_fe.statistic) if (r_fe is not None and np.isfinite(r_fe.statistic)) else None,
        "fe_spearman_p": float(r_fe.pvalue) if (r_fe is not None and np.isfinite(r_fe.pvalue)) else None,
    }


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Run Phase 3 v1.1 ID-Bench, OOD-Bench, and Init-Bench baselines")
    parser.add_argument("--ood-npz", type=str, default=str(paths.DATA_CACHE_DIR / "ood_eval_suite.npz"))
    parser.add_argument("--multibasin-npz", type=str, default=str(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz"))
    parser.add_argument("--id-n", type=int, default=20, help="Unique-boundary instances per stratum on ID-Bench (20 -> 60 total)")
    parser.add_argument("--nn-ckpt", type=str, default=str(paths.checkpoint("pareto_h4_var.pkl")))
    parser.add_argument("--hybrid-onnx", type=str, default=str(paths.ONNX_DIR / "pareto_h5v4_var.onnx"))
    parser.add_argument("--desc-maxiter", type=int, default=400)
    parser.add_argument("--out", type=str, default=str(paths.RUN_DIR / "phase3_id_ood_init_baselines.json"))
    args = parser.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    partial_report: dict[str, Any] = {"version": "1.1", "status": "in_progress"}

    def _checkpoint(stage: str) -> None:
        partial_report["last_stage"] = stage
        partial_report["elapsed_s"] = round(time.time() - t0, 1)
        out_p.write_text(json.dumps(partial_report, indent=2), encoding="utf-8")

    t0 = time.time()
    print("[1/6] Loading v1.1 unique-boundary ID-Bench, OOD-Bench, pareto_h4_var.pkl, and frozen JAX LM...", flush=True)
    id_instances = load_id_eval_instances(n_per_stratum=args.id_n, unique_boundaries=True)
    ood_instances, ood_meta = rb.load_suite_npz(args.ood_npz)
    nn_predict = _load_h4_nn_predictor(Path(args.nn_ckpt))
    jax_lm_getter = rb.make_frozen_jax_lm_optimizer()

    print(f"\n[2/6] Running ID-Bench + Init-Bench Tier A (n={len(id_instances)}, 60 unique boundaries)...", flush=True)
    id_summary, id_cache = run_initializer_and_init_bench(id_instances, "ID-Bench", nn_predict, jax_lm_getter)
    partial_report["id_bench"] = {
        "n_total": len(id_instances),
        "n_unique_boundaries": len({x.meta["boundary_id"] for x in id_instances}),
        "initializers_and_tier_a": id_summary,
    }
    _checkpoint("id_tier_a")

    print(f"\n[3/6] Running ID-Bench Pass@K, Holdout Mode Recall & Frozen Hybrid ONNX ref...", flush=True)
    id_extra = run_id_pass_at_k_and_onnx_ref(
        id_instances, nn_predict, Path(args.hybrid_onnx), multibasin_npz=Path(args.multibasin_npz)
    )
    partial_report["id_bench"].update(id_extra)
    _checkpoint("id_extra")

    print(f"\n[4/6] Running OOD-Bench v1.1 + Init-Bench Tier A (n={len(ood_instances)})...", flush=True)
    ood_summary, ood_cache = run_initializer_and_init_bench(ood_instances, "OOD-Bench", nn_predict, jax_lm_getter)
    partial_report["ood_bench"] = {"ood_meta": ood_meta, "initializers_and_tier_a": ood_summary}
    _checkpoint("ood_tier_a")

    # Balanced 20-shape Init-Bench Tier B subset: 10 unique ID + 10 balanced OOD (incl. real QUASR QA/QH + DESC!)
    tier_b_id: list[rb.BenchmarkInstance] = []
    for strat, k_pick in [("loose", 3), ("medium", 3), ("tight", 4)]:
        tier_b_id.extend([x for x in id_instances if x.category == strat][:k_pick])
    tier_b_ood: list[rb.BenchmarkInstance] = []
    desc_qa = [x for x in ood_instances if x.category == "qa_qh" and x.source == "desc_builtin"]
    quasr_qa = [x for x in ood_instances if x.category == "qa_qh" and x.source == "quasr"]
    tier_b_ood.extend(desc_qa[:2] + quasr_qa[:2])
    tier_b_ood.extend([x for x in ood_instances if x.category == "unseen_topology"][:2])
    desc_ho = [x for x in ood_instances if x.category == "high_order" and x.source == "desc_builtin"]
    quasr_ho = [x for x in ood_instances if x.category == "high_order" and x.source == "quasr"]
    tier_b_ood.extend((desc_ho[:1] + quasr_ho[:2])[:2])
    tier_b_ood.extend([x for x in ood_instances if x.category == "extreme_geom"][:2])
    tier_b_subset = tier_b_id + tier_b_ood
    merged_cache = {**id_cache, **ood_cache}

    print(f"\n[5/6] Running Init-Bench Tier B1 real SIMSOPT L-BFGS (n={len(tier_b_subset)})...", flush=True)
    tier_b1_simsopt = run_init_bench_tier_b_simsopt(tier_b_subset, merged_cache, checkpoints=(50, 150, 400))
    partial_report["init_bench_tier_b1_simsopt"] = tier_b1_simsopt
    _checkpoint("tier_b1_simsopt")

    print(f"\n[6/6] Running Init-Bench Tier B2 real DESC ESS opt (maxiter={args.desc_maxiter}, n={len(tier_b_subset)})...", flush=True)
    tier_b2_desc = run_init_bench_tier_b_desc(tier_b_subset, merged_cache, maxiter=args.desc_maxiter)

    corr_simsopt = _spearman_tier_correlation(
        id_summary, ood_summary,
        {m: tier_b1_simsopt["methods"][m]["per_instance_final"] for m in tier_b1_simsopt["methods"]},
    )
    corr_desc = _spearman_tier_correlation(
        id_summary, ood_summary,
        {m: tier_b2_desc["methods"][m]["per_instance"] for m in tier_b2_desc["methods"]},
    )
    print(f"\n[Tier-A vs Tier-B Spearman Correlation] SIMSOPT={corr_simsopt} | DESC={corr_desc}", flush=True)

    partial_report.update(
        {
            "status": "complete",
            "last_stage": "done",
            "elapsed_s": round(time.time() - t0, 1),
            "init_bench_tier_b2_desc": tier_b2_desc,
            "tier_a_vs_tier_b_rank_correlation": {"vs_simsopt": corr_simsopt, "vs_desc": corr_desc},
        }
    )
    out_p.write_text(json.dumps(partial_report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Phase 3 v1.1 ID/OOD/Init baselines saved to {out_p} in {partial_report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
