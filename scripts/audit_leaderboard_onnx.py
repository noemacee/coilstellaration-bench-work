#!/usr/bin/env python3
"""Apples-to-Apples Audit of External Public CoilStellaration-Bench ONNX Leaders.

Evaluates external public ONNX models strictly under the frozen v1.1 protocol:
  1. Static ONNX Graph Dissection: exact SHA256, MiB, metadata (`supported_tracks`),
     input/output signature (fixed (5,9) vs arbitrary (M,N), constraint interface check),
     op-type histogram (`Loop`/`If`/`Scan`/`MatMul`/`Gemm`), and initializer parameter count.
  2. Official Oracle Check: `eval/eval_oracle.py --n 20 --cpus 1` on `variable_shape`
     and `fixed_shape` (strict 1-core CPU ORT).
  3. Frozen `ID-60` (unique boundaries, all 7 v1.1 physical gates: `SI`, `Lk`, `outP`,
     `anti_cusp`, `current_balance`, `net_current_eff`, `length`, plus fair gauge-normalized
     current scaling for dimensionless unit-current models so `non_degenerate_B` never
     unfairly penalizes scale-invariant outputs).
  4. Frozen `OOD-64` (`Step-0` + `+40` Frozen JAX LM polish): reports BOTH native `(M, N)`
     support (`n_supported_native / 64`) AND center-cropped/padded `(5, 9)` evaluation
     graded against the TRUE untruncated `(M, N)` plasma boundary (plus 0%-leakage `DESC-7`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths

paths.ensure_lib_on_path()

from eval import eval_oracle
from eval import research_bench as rb
from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm, load_id_eval_instances


# =============================================================================
# 1. Static ONNX Graph Dissection
# =============================================================================

def inspect_onnx_graph(onnx_path: Path) -> dict[str, Any]:
    """Dissect ONNX file size, SHA256, I/O contract, ops, control flow, and param count."""
    import onnx

    raw = onnx_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    model = onnx.load(str(onnx_path))
    meta_props = {p.key: p.value for p in model.metadata_props}

    def _shape_str(vi):
        t = vi.type.tensor_type
        dims = []
        for d in t.shape.dim:
            dims.append(d.dim_param if d.dim_param else int(d.dim_value))
        return {"dtype": int(t.elem_type), "shape": dims}

    inputs = {vi.name: _shape_str(vi) for vi in model.graph.input}
    outputs = {vi.name: _shape_str(vi) for vi in model.graph.output}

    # Recursively count ops and parameters across main graph + Loop/If/Scan subgraphs
    op_counts: Counter[str] = Counter()
    subgraph_depth = 0
    param_elems = 0
    int8_param_elems = 0
    n_initializers = 0

    def _walk(graph, depth: int = 0) -> None:
        nonlocal subgraph_depth, param_elems, int8_param_elems, n_initializers
        subgraph_depth = max(subgraph_depth, depth)
        for init in graph.initializer:
            n_initializers += 1
            sz = 1
            for d in init.dims:
                sz *= int(d)
            if init.data_type in (1, 10, 11, 16):  # FLOAT, FLOAT16, DOUBLE, BFLOAT16
                param_elems += sz
            elif init.data_type in (2, 3):  # UINT8, INT8 (quantized weights, e.g. CoilNewton-Swift)
                int8_param_elems += sz
        for node in graph.node:
            op_counts[node.op_type] += 1
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.g is not None:
                    _walk(attr.g, depth + 1)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        _walk(sg, depth + 1)

    _walk(model.graph, 0)
    # Also count Constant float tensors (many JAX/PyTorch ONNX exports embed weights as Constant ops)
    const_float_elems = 0
    def _walk_const(graph):
        nonlocal const_float_elems
        for node in graph.node:
            if node.op_type == "Constant":
                for attr in node.attribute:
                    if attr.name == "value" and attr.t is not None and attr.t.data_type in (1, 10, 11, 16):
                        sz = 1
                        for d in attr.t.dims:
                            sz *= int(d)
                        const_float_elems += sz
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH and attr.g is not None:
                    _walk_const(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        _walk_const(sg)
    _walk_const(model.graph)

    r_shape = inputs.get("boundary_r_cos", {}).get("shape", [])
    fixed_5x9 = (r_shape == [5, 9])
    req_shape = inputs.get("requirement_metrics", {}).get("shape", [])
    accepts_custom_constraints = any(
        k not in ("boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period")
        for k in inputs
    )

    return {
        "file": onnx_path.name,
        "bytes": len(raw),
        "mib": round(len(raw) / 1048576.0, 2),
        "sha256": sha,
        "ir_version": int(model.ir_version),
        "opset": [int(o.version) for o in model.opset_import],
        "metadata": meta_props,
        "inputs": inputs,
        "outputs": outputs,
        "fixed_5x9_input": fixed_5x9,
        "req_shape": req_shape,
        "accepts_custom_constraints": accepts_custom_constraints,
        "total_nodes": int(sum(op_counts.values())),
        "subgraph_max_depth": int(subgraph_depth),
        "n_loop_ops": int(op_counts.get("Loop", 0)),
        "n_if_ops": int(op_counts.get("If", 0)),
        "n_scan_ops": int(op_counts.get("Scan", 0)),
        "n_matmul_gemm_ops": int(op_counts.get("MatMul", 0) + op_counts.get("Gemm", 0) + op_counts.get("Einsum", 0)),
        "n_trig_ops": int(op_counts.get("Sin", 0) + op_counts.get("Cos", 0)),
        "initializer_float_params": int(param_elems),
        "initializer_int8_params": int(int8_param_elems),
        "constant_float_elems": int(const_float_elems),
        "top_ops": op_counts.most_common(15),
    }


# =============================================================================
# 2. Fair Gauge-Normalized Current Scaling & (5,9) Center Crop/Pad Helper
# =============================================================================

def center_crop_or_pad_5x9(r_cos: np.ndarray, z_sin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract central (5, 9) Fourier modes (m=0..4, n=-4..4) matching CoilStellaration ONNX I/O."""
    M, N2 = r_cos.shape
    Nmax = (N2 - 1) // 2
    out_r = np.zeros((5, 9), dtype=np.float32)
    out_z = np.zeros((5, 9), dtype=np.float32)
    m_cp = min(5, M)
    n_cp = min(4, Nmax)
    out_r[:m_cp, 4 - n_cp : 5 + n_cp] = r_cos[:m_cp, Nmax - n_cp : Nmax + 1 + n_cp]
    out_z[:m_cp, 4 - n_cp : 5 + n_cp] = z_sin[:m_cp, Nmax - n_cp : Nmax + 1 + n_cp]
    return out_r, out_z


def pad_coil_fourier_order(arr: np.ndarray, target_order: int = 7) -> np.ndarray:
    """Zero-pad or keep DESC FourierXYZ array (nc, 2*ord_in + 1) to (nc, 2*target_order + 1).

    DESC FourierXYZ mode order is symmetric around the DC mode at index `ord_in`:
    `[sin(N), ..., sin(1), const, cos(1), ..., cos(N)]`.
    """
    arr = np.asarray(arr, dtype=np.float64)
    nc_a, n_m = arr.shape
    if n_m % 2 != 1:
        raise ValueError(f"Expected odd Fourier mode count 2*order+1, got shape {arr.shape}")
    ord_in = (n_m - 1) // 2
    t_ord = max(int(target_order), ord_in)
    if ord_in == t_ord:
        return arr.copy()
    out = np.zeros((nc_a, 2 * t_ord + 1), dtype=np.float64)
    out[:, t_ord - ord_in : t_ord + 1 + ord_in] = arr
    return out


def gauge_normalize_currents_for_eval(currents: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """Scale dimensionless unit-current outputs (`mean|I| < 1e3`) to `1e5 A` for `non_degenerate_B`.

    Because Maxwell's vacuum Biot-Savart equations and ALL official + v1.1 metrics
    (`fe`, `cc`, `cp`, `cv`, `Lk`, `SI`, `outP`, `anti_cusp`, `current_balance`, `net_current_eff`,
    `length`) are 100% invariant to positive scalar current rescaling, this prevents dimensionless
    unit-current ONNX models (like PARIS) from being unfairly failed by the `mean|B| >= 1e-3 T` check.
    """
    cur = np.asarray(currents, dtype=np.float64)
    mean_abs = float(np.mean(np.abs(cur))) if cur.size > 0 else 0.0
    if 1e-12 < mean_abs < 1e3:
        return cur * (1e5 / mean_abs), True, mean_abs
    return cur, False, mean_abs


def _make_ort_sess(onnx_path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    return ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])


def _run_ort_one(sess, r_cos: np.ndarray, z_sin: np.ndarray, reqs: np.ndarray, nfp: int, ncoils: int):
    feed = {
        "boundary_r_cos": np.asarray(r_cos, dtype=np.float32),
        "boundary_z_sin": np.asarray(z_sin, dtype=np.float32),
        "requirement_metrics": np.asarray(reqs, dtype=np.float32),
        "n_field_periods": np.array(int(nfp), dtype=np.int64),
        "n_coils_per_half_period": np.array(int(ncoils), dtype=np.int64),
    }
    t0 = time.perf_counter()
    outs = sess.run(None, feed)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    cx, cy, cz, cur = [np.asarray(x, dtype=np.float64) for x in outs]
    if not (np.all(np.isfinite(cx)) and np.all(np.isfinite(cy)) and np.all(np.isfinite(cz)) and np.all(np.isfinite(cur))):
        raise ValueError("Non-finite ONNX output")
    if cx.ndim != 2 or cy.shape != cx.shape or cz.shape != cx.shape or cx.shape[0] != int(ncoils) or cx.shape[1] < 3 or (cx.shape[1] % 2) != 1:
        raise ValueError(f"Invalid coil shape: got {cx.shape}, expected ({int(ncoils)}, 2*order+1)")
    cur = cur.reshape(-1)
    if cur.shape[0] != int(ncoils):
        raise ValueError(f"Invalid current shape: got {cur.shape}, expected ({int(ncoils)},)")
    return (cx, cy, cz, cur), dt_ms


# =============================================================================
# 3. CPU-Parallel DESC 80x80 + 7 Physical Gates + Optional +40 JAX LM Worker
# =============================================================================

_WORKER_LM = None


def _eval_one_desc_worker(task: dict[str, Any]) -> dict[str, Any]:
    global _WORKER_LM
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    import jax
    Path("/tmp/hq-jax-cpu-cache").mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", "/tmp/hq-jax-cpu-cache")
    from desc.equilibrium import Equilibrium

    inst_id = task["instance_id"]
    cat = task["category"]
    nfp = int(task["nfp"])
    ncoils = int(task["ncoils"])
    sym = bool(task["sym"])
    r_cos = task["r_cos"]
    z_sin = task["z_sin"]
    reqs = task["reqs"]

    if not task["ok"]:
        return {
            "instance_id": inst_id, "category": cat, "nfp": nfp, "ncoils": ncoils,
            "shape": list(r_cos.shape), "supported": False, "native_supported": bool(task["native_ok"]),
            "err": task["err"], "strict": False, "phys": False, "soft09": False, "score": 0.0,
        }

    cx, cy, cz, cur_raw = task["coils"]
    cur_eval, gauge_rescaled, raw_cur_mean = gauge_normalize_currents_for_eval(cur_raw)
    eq = Equilibrium(surface=rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym), check_orientation=False, ensure_nested=False)
    ax_xyz = rb.extract_magnetic_axis_xyz(eq)
    ev = rb.evaluate_coilset_desc_full(
        eq=eq, cx=cx, cy=cy, cz=cz, currents=cur_eval, reqs=reqs, nfp=nfp, sym=sym,
        surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
        axis_curve=ax_xyz, r_cos=r_cos, z_sin=z_sin,
    )
    rec: dict[str, Any] = {
        "instance_id": inst_id, "category": cat, "nfp": nfp, "ncoils": ncoils,
        "shape": list(r_cos.shape), "supported": True, "native_supported": bool(task["native_ok"]),
        "coil_order_out": int((cx.shape[1] - 1) // 2),
        "ms": round(float(task["ms"]), 3),
        "gauge_rescaled": bool(gauge_rescaled), "raw_cur_mean_abs": round(raw_cur_mean, 4),
        "strict": bool(ev["strict"]), "phys": bool(ev["physically_valid_strict"]),
        "soft09": bool(ev["soft09"]), "score": float(ev["score"]),
        "fe": float(ev["max_normalized_field_error"]),
        "cc": float(ev["min_normalized_coil_to_coil_distance"]),
        "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
        "cv": float(ev["max_normalized_coil_curvature"]),
        "lk": bool(ev["linking"]["linking_passed"]),
        "si": bool(ev["physical_gates"]["no_self_intersection"]),
        "out": bool(ev["physical_gates"]["coils_outside_plasma"]),
        "all_gates": bool(ev["all_physical_gates_passed"]),
        "gates": {k: bool(v) for k, v in ev["physical_gates"].items()},
        "len_a": float(ev["planarity"]["mean_length_over_a"]),
        "dperp_a": float(ev["planarity"]["max_dperp_over_a"]),
    }
    if task["run_s40"]:
        if _WORKER_LM is None:
            _WORKER_LM = rb.make_frozen_jax_lm_optimizer()
        xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, nfp, sym)
        lm_order = max(7, int((cx.shape[1] - 1) // 2))
        snaps = _WORKER_LM(nfp, ncoils, coil_order=lm_order, sym=sym)(
            pad_coil_fourier_order(cx, lm_order),
            pad_coil_fourier_order(cy, lm_order),
            pad_coil_fourier_order(cz, lm_order),
            cur_eval, xyz_lm, n_lm, a_lm, reqs, checkpoints=(0, 5, 40),
        )
        c40, y40, z40, u40, _ = snaps[40]
        ev40 = rb.evaluate_coilset_desc_full(
            eq=eq, cx=c40, cy=y40, cz=z40, currents=u40, reqs=reqs, nfp=nfp, sym=sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=r_cos, z_sin=z_sin,
        )
        rec["s40_strict"] = bool(ev40["strict"])
        rec["s40_phys"] = bool(ev40["physically_valid_strict"])
        rec["s40_score"] = float(ev40["score"])
        rec["s40_lk"] = bool(ev40["linking"]["linking_passed"])
        rec["s40_si"] = bool(ev40["physical_gates"]["no_self_intersection"])
        rec["s40_out"] = bool(ev40["physical_gates"]["coils_outside_plasma"])
        rec["s40_all_gates"] = bool(ev40["all_physical_gates_passed"])
        rec["s40_fe"] = float(ev40["max_normalized_field_error"])
    return rec


def _agg_records(recs: list[dict[str, Any]], run_s40: bool) -> dict[str, Any]:
    def _a(rs: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rs)
        if n == 0:
            return {}
        s_rs = [r for r in rs if r["supported"]]
        nat_rs = [r for r in rs if r.get("native_supported", False)]
        out: dict[str, Any] = {
            "n": n,
            "n_supported": len(s_rs),
            "n_native_supported": len(nat_rs),
            "strict": float(np.mean([r["strict"] for r in rs])),
            "phys": float(np.mean([r["phys"] for r in rs])),
            "soft09": float(np.mean([r["soft09"] for r in rs])),
            "mean_score": float(np.mean([r["score"] for r in rs])),
        }
        if s_rs:
            out.update({
                "ms_median": float(np.median([r["ms"] for r in s_rs])),
                "ms_mean": float(np.mean([r["ms"] for r in s_rs])),
                "fe_median": float(np.nanmedian([r["fe"] for r in s_rs])),
                "lk_rate": float(np.mean([r["lk"] for r in s_rs])),
                "si_rate": float(np.mean([r["si"] for r in s_rs])),
                "out_rate": float(np.mean([r["out"] for r in s_rs])),
                "all_gates_rate": float(np.mean([r["all_gates"] for r in s_rs])),
                "n_gauge_rescaled": int(sum(1 for r in s_rs if r.get("gauge_rescaled"))),
                "coil_orders_out": sorted({int(r["coil_order_out"]) for r in s_rs if "coil_order_out" in r}),
                "len_a_median": float(np.median([r["len_a"] for r in s_rs])),
                "dperp_a_median": float(np.median([r["dperp_a"] for r in s_rs])),
            })
            gate_keys = list(s_rs[0]["gates"].keys())
            out["gate_rates"] = {gk: float(np.mean([r["gates"][gk] for r in s_rs])) for gk in gate_keys}
            if run_s40:
                out.update({
                    "s40_strict": float(np.mean([r.get("s40_strict", False) for r in rs])),
                    "s40_phys": float(np.mean([r.get("s40_phys", False) for r in rs])),
                    "s40_mean": float(np.mean([r.get("s40_score", 0.0) for r in rs])),
                    "s40_lk_rate": float(np.mean([r["s40_lk"] for r in s_rs])),
                    "s40_si_rate": float(np.mean([r["s40_si"] for r in s_rs])),
                    "s40_out_rate": float(np.mean([r["s40_out"] for r in s_rs])),
                    "s40_all_gates_rate": float(np.mean([r["s40_all_gates"] for r in s_rs])),
                })
        return out

    by_cat = {c: _a([r for r in recs if r["category"] == c]) for c in sorted({r["category"] for r in recs})}
    desc7 = [r for r in recs if r["instance_id"].startswith("desc_")]
    res = {"overall": _a(recs), "by_category": by_cat, "records": recs}
    if desc7:
        res["desc7_zero_leakage"] = _a(desc7)
    return res


def eval_onnx_on_suite(
    name: str,
    onnx_path: Path,
    insts: list[Any],
    suite_name: str,
    run_s40: bool = False,
    allow_trunc59: bool = True,
    workers: int = 12,
    executor: ProcessPoolExecutor | None = None,
) -> dict[str, Any]:
    t0 = time.time()
    tasks = []
    # Step A: Strictly 1-core leased CPU ONNX inference!
    with eval_oracle.dedicated_cpu_lease(1):
        sess = _make_ort_sess(onnx_path)
        # 2 warmup runs on first instance if (5,9) compatible
        w_rc, w_zs = center_crop_or_pad_5x9(insts[0].r_cos, insts[0].z_sin)
        for _ in range(2):
            try:
                _run_ort_one(sess, w_rc, w_zs, insts[0].reqs, insts[0].nfp, insts[0].ncoils)
            except Exception:
                break
        for inst in insts:
            native_ok = False
            ok = False
            coils = None
            dt_ms = None
            err = None
            # Try native exact (M, N) first
            try:
                coils, dt_ms = _run_ort_one(sess, inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils)
                native_ok = True
                ok = True
            except Exception as e_nat:
                err = f"{type(e_nat).__name__}: {str(e_nat)[:160]}"
                if allow_trunc59 and inst.r_cos.shape != (5, 9):
                    try:
                        rc5, zs5 = center_crop_or_pad_5x9(inst.r_cos, inst.z_sin)
                        coils, dt_ms = _run_ort_one(sess, rc5, zs5, inst.reqs, inst.nfp, inst.ncoils)
                        ok = True
                        err = None
                    except Exception as e_tr:
                        err = f"native={err} | trunc59={type(e_tr).__name__}: {str(e_tr)[:120]}"
            tasks.append({
                "instance_id": inst.instance_id, "category": inst.category,
                "nfp": int(inst.nfp), "ncoils": int(inst.ncoils), "sym": bool(inst.sym),
                "r_cos": np.asarray(inst.r_cos, dtype=np.float64),
                "z_sin": np.asarray(inst.z_sin, dtype=np.float64),
                "reqs": np.asarray(inst.reqs, dtype=np.float64),
                "ok": ok, "native_ok": native_ok, "coils": coils, "ms": dt_ms, "err": err,
                "run_s40": bool(run_s40),
            })
    del sess

    # Step B: Parallel CPU exact float64 DESC 80x80 + 7 physical gates (+ optional +40 JAX LM)!
    # Group tasks by (nfp, ncoils, sym) so each worker compiles fewer distinct JAX LM shapes,
    # then restore original instance order. Always use 'spawn' (never Linux 'fork').
    order = sorted(
        range(len(tasks)),
        key=lambda i: (tasks[i]["nfp"], tasks[i]["ncoils"], int(tasks[i]["sym"]), i),
    )
    ordered_tasks = [tasks[i] for i in order]
    chunksize = max(1, len(ordered_tasks) // max(1, int(workers))) if run_s40 else 1
    if executor is not None:
        ordered_recs = list(executor.map(_eval_one_desc_worker, ordered_tasks, chunksize=chunksize))
    else:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=max(1, int(workers)), mp_context=mp_ctx) as ex:
            ordered_recs = list(ex.map(_eval_one_desc_worker, ordered_tasks, chunksize=chunksize))
    recs = [None] * len(tasks)
    for orig_i, r in zip(order, ordered_recs):
        recs[orig_i] = r

    res = _agg_records(recs, run_s40=run_s40)
    ov = res["overall"]
    s40_s = f" | s40: strict={ov.get('s40_strict',0):.3f} phys={ov.get('s40_phys',0):.3f} mean={ov.get('s40_mean',0):.3f} SI={ov.get('s40_si_rate',0):.3f} Lk={ov.get('s40_lk_rate',0):.3f}" if run_s40 and ov["n_supported"] > 0 else ""
    print(
        f"[{name:25s} | {suite_name:6s}] sup={ov['n_supported']:2d}/{ov['n']} (nat={ov['n_native_supported']:2d}) | "
        f"strict={ov['strict']:.4f} phys={ov['phys']:.4f} mean={ov['mean_score']:.4f} | "
        f"SI={ov.get('si_rate',0):.3f} Lk={ov.get('lk_rate',0):.3f} out={ov.get('out_rate',0):.3f} | "
        f"ms={ov.get('ms_median',-1):.2f}{s40_s} ({time.time()-t0:.1f}s)",
        flush=True,
    )
    return res


def run_official_oracle(onnx_path: Path, out_dir: Path, slug: str, n: int = 20) -> dict[str, Any]:
    """Run untouched immutable eval/eval_oracle.py strictly on 1 CPU core (`--cpus 1`)."""
    out_p = out_dir / f"oracle_{slug}_both_n{n}.json"
    if out_p.exists() and out_p.stat().st_size > 200:
        return json.loads(out_p.read_text(encoding="utf-8"))
    cmd = [
        sys.executable, str(REPO_DIR / "eval" / "eval_oracle.py"),
        str(onnx_path), "--track", "both", "--split", "eval", "--n", str(n),
        "--repeats", "1", "--cpus", "1", "--desc-device", "cpu", "--out", str(out_p),
    ]
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["JAX_PLATFORMS"] = "cpu"
    env["OMP_NUM_THREADS"] = "1"
    cs_root = Path.home() / "coilstellaration-work" / "coilstellaration"
    if cs_root.exists():
        prev_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{cs_root}:{prev_pp}" if prev_pp else str(cs_root)
    proc = subprocess.run(cmd, cwd=str(REPO_DIR), env=env, capture_output=True, text=True, timeout=600)
    if proc.returncode != 0 or not out_p.exists():
        print(f"  [ORACLE ERROR {slug}] rc={proc.returncode} stderr={proc.stderr[-300:]}", flush=True)
        return {"ok": False, "rc": proc.returncode, "stderr": proc.stderr[-500:]}
    data = json.loads(out_p.read_text(encoding="utf-8"))
    for tr_k, tr_v in data.get("tracks", {}).items():
        ov = tr_v.get("overall", {})
        print(
            f"  [ORACLE {slug} | {tr_k}] strict={ov.get('strict_feasibility', -1):.4f} "
            f"mean={ov.get('mean', -1):.4f} time={ov.get('time_ms', -1):.2f}ms failed={tr_v.get('n_failed')}",
            flush=True,
        )
    return data


def main() -> int:
    ap = argparse.ArgumentParser(description="Apples-to-Apples Audit of External Public CoilStellaration-Bench ONNX Models")
    ap.add_argument("--onnx-dir", required=True, help="Directory containing downloaded *.onnx files")
    ap.add_argument("--out-dir", required=True, help="Output directory for audit JSONs")
    ap.add_argument("--models", nargs="+", required=True, help="Model slugs (<slug>.onnx in --onnx-dir)")
    ap.add_argument("--oracle-n", type=int, default=20, help="Instances per stratum for eval_oracle.py")
    ap.add_argument("--workers", type=int, default=12, help="Parallel CPU workers for DESC 80x80 + LM")
    ap.add_argument("--skip-oracle", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Reuse existing audit_<slug>.json if present")
    args = ap.parse_args()

    onnx_dir = Path(args.onnx_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")

    os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
    mp_ctx = multiprocessing.get_context("spawn")
    all_res: dict[str, Any] = {}
    with ProcessPoolExecutor(max_workers=max(1, int(args.workers)), mp_context=mp_ctx) as shared_ex:
        for slug in args.models:
            p = onnx_dir / f"{slug}.onnx"
            if not p.exists():
                raise FileNotFoundError(p)
            cached = out_dir / f"audit_{slug}.json"
            if args.resume and cached.exists() and cached.stat().st_size > 200:
                model_out = json.loads(cached.read_text(encoding="utf-8"))
                ora = model_out.get("oracle_n20", {})
                if not args.skip_oracle and (not ora or ora.get("ok") is False or "tracks" not in ora):
                    print(f"\n[RESUME] Re-running official oracle only for {slug}", flush=True)
                    model_out["oracle_n20"] = run_official_oracle(p, out_dir, slug, n=int(args.oracle_n))
                    cached.write_text(json.dumps(model_out, indent=2), encoding="utf-8")
                else:
                    print(f"\n[RESUME] Loaded complete cached {cached.name}", flush=True)
                all_res[slug] = model_out
                continue
            print(f"\n==================== AUDITING {slug} ({p.name}) ====================", flush=True)
            graph_info = inspect_onnx_graph(p)
            print(
                f"  [GRAPH] {graph_info['mib']} MiB | nodes={graph_info['total_nodes']} "
                f"(Loop={graph_info['n_loop_ops']}, If={graph_info['n_if_ops']}, Scan={graph_info['n_scan_ops']}, "
                f"MM/Gemm={graph_info['n_matmul_gemm_ops']}, Trig={graph_info['n_trig_ops']}) | "
                f"init_params={graph_info['initializer_float_params']:,} const_floats={graph_info['constant_float_elems']:,} | "
                f"fixed_5x9={graph_info['fixed_5x9_input']} in_r={graph_info['inputs'].get('boundary_r_cos', {}).get('shape')} "
                f"custom_con={graph_info['accepts_custom_constraints']} | "
                f"tracks={graph_info['metadata'].get('supported_tracks')}",
                flush=True,
            )
            oracle_res = {} if args.skip_oracle else run_official_oracle(p, out_dir, slug, n=int(args.oracle_n))
            id_res = eval_onnx_on_suite(
                slug, p, id_insts, "ID-60", run_s40=False, allow_trunc59=True,
                workers=int(args.workers), executor=shared_ex,
            )
            ood_res = eval_onnx_on_suite(
                slug, p, ood_insts, "OOD-64", run_s40=True, allow_trunc59=True,
                workers=int(args.workers), executor=shared_ex,
            )

            model_out = {
                "slug": slug,
                "graph": graph_info,
                "oracle_n20": oracle_res,
                "id_60_v11": id_res,
                "ood_64_v11": ood_res,
            }
            cached.write_text(json.dumps(model_out, indent=2), encoding="utf-8")
            all_res[slug] = model_out

    (out_dir / "leaderboard_top5_audit.json").write_text(json.dumps(all_res, indent=2), encoding="utf-8")
    print(f"\n[ALL {len(args.models)} MODELS AUDITED] Saved {out_dir / 'leaderboard_top5_audit.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
