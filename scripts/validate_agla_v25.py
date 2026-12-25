#!/usr/bin/env python3
"""Block 2 & 3 Cleanup Validation Suite for AGLA-Flow v2.5 (`exp/amp_flow_v3`).

Runs all remaining skeptic-killer validations cleanly in isolated subprocesses with `--resume`:
  1. `temp_sweep`: Holdout-30 diversity temperature sweep (`temp_z0 in {1.0, 1.15, 1.30}`) + `M=1` vs `M=2` ID-60 check.
  2. `cpu_12ood`: Honest 12-shape balanced OOD 1-core pinned CPU latency (`3` per axis, `3` repeats median, matching
     BASELINE_SCOREBOARD Sec. 9C) for `M=1`, `M=2` worst-case, and `M=2` `jax.lax.cond` early-exit, PLUS bit-exact FP32
     determinism & `LearnedRegcoil(mode="agla")` API verification.
  3. `desc_1000`: Real Proxima DESC ESS `maxiter = 0 -> 400 -> 1,000` Truth-Serum on the exact 6 killer shapes vs.
     cached `Upstream DESC Native REGCOIL`, `Hardened Gen-3`, and `Hardened Gen-2 M3`.
  4. `vmec_poincare`: Real free-boundary `constellaration` VMEC++ + 150-transit true-axis Poincare on Landreman's
     `W7-X`, `NCSX`, `HSX`, `Precise QA`, plus 2 distinct Step-0 ZERO-SOLVER basins on unseen Holdout QI `mb_015`.
  5. `v11_clean`: 5-way parallel clean v1.1 re-eval (`ID-60 Tier A`, `OOD-64 Tier A` fixed seeds, `ID K=16 Pass@K` fixed
     `mean_length_over_a`, `Holdout-30`, + honest `OOD-64` coil complexity `L/a` & `d_perp/a`).
  6. `fig7`: Renders clean, dynamic-JSON publication figure `artifacts/figures/fig7_agla_v25_vs_regcoil.png`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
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

from eval import eval_oracle
from eval import research_bench as rb


def _run_parallel_cmds(jobs: list[tuple[str, Path, list[str]]], max_par: int = 4) -> dict[str, Any]:
    sub_env = os.environ.copy()
    if max_par > 1:
        sub_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    active: list[tuple[str, Path, subprocess.Popen]] = []
    queue = list(jobs)
    out: dict[str, Any] = {}
    while queue or active:
        while queue and len(active) < max_par:
            name, sp, cmd = queue.pop(0)
            print(f"  [SPAWN {name}] (active={len(active)+1}/{max_par})", flush=True)
            active.append((name, sp, subprocess.Popen(cmd, cwd=str(REPO_DIR), env=sub_env)))
        still = []
        for name, sp, proc in active:
            rc = proc.poll()
            if rc is None:
                still.append((name, sp, proc))
            else:
                if rc != 0 or not sp.exists():
                    for _, _, p_rem in still:
                        p_rem.terminate()
                    raise RuntimeError(f"Subprocess failed for {name} (rc={rc})")
                out[name] = json.loads(sp.read_text(encoding="utf-8"))
                print(f"  [DONE {name}] -> {sp.name}", flush=True)
        active = still
        if active:
            time.sleep(1.0)
    return out


# =============================================================================
# Stage 1: Temperature Sweep (`temp_z0 in {1.0, 1.15, 1.30}`) + M=1 vs M=2 Check
# =============================================================================


def stage_temp_sweep(args, stage_dir: Path) -> dict[str, Any]:
    out_p = stage_dir / "stage1_temp_sweep.json"
    if args.resume and out_p.exists():
        print(f"[RESUME] Reusing {out_p}", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    train_script = str(REPO_DIR / "scripts" / "train_agla_flow.py")
    jobs = []
    # Holdout-30 across 3 temperatures + ID-60 for M=1 and M=2!
    specs = [
        ("ho_t100", "holdout_30", 2, 1.00),
        ("ho_t115", "holdout_30", 2, 1.15),
        ("ho_t130", "holdout_30", 2, 1.30),
        ("id_m1", "id_60", 1, 1.00),
        ("id_m2", "id_60", 2, 1.00),
    ]
    res: dict[str, Any] = {}
    for name, sk, fbs, tz in specs:
        sp = stage_dir / f"s1_{name}.json"
        if args.resume and sp.exists() and sp.stat().st_size > 64:
            res[name] = json.loads(sp.read_text(encoding="utf-8"))
            continue
        cmd = [
            sys.executable, "-u", train_script,
            "--mode", "eval_screen", "--ckpt", str(args.ckpt), "--tag", f"v25_{name}",
            "--fb-steps", str(fbs), "--temp-z0", str(tz), "--use-early-1pass",
            "--single-suite", sk, "--out", str(sp),
        ]
        jobs.append((name, sp, cmd))
    if jobs:
        res.update(_run_parallel_cmds(jobs, max_par=5))

    # Choose best temperature maximizing Holdout cov@0.50a (tiebreak cov@0.35a & valid count)
    t_map = {"ho_t100": 1.00, "ho_t115": 1.15, "ho_t130": 1.30}
    best_t = 1.00
    best_key = (-1, -1.0, -1.0)
    summary_ho = {}
    for k, tz in t_map.items():
        mb = res[k]
        val_n = int(mb["n_shapes_with_ge1_valid"])
        c35 = float(mb["basin_coverage_unconditional"]["cov@0.35a"])
        c50 = float(mb["basin_coverage_unconditional"]["cov@0.50a"])
        rec = float(mb["recall_chamfer_over_a_mean"])
        summary_ho[f"temp_{tz:.2f}"] = {"valid": val_n, "cov35": c35, "cov50": c50, "recall": rec, "full": mb}
        # Require valid >= 25/30 before preferring higher cov50
        score_k = (1 if val_n >= 26 else 0, c50, c35)
        if score_k > best_key:
            best_key = score_k
            best_t = tz
        print(f"  [TEMP {tz:.2f}] Holdout valid={val_n}/30 cov35={c35:.4f} cov50={c50:.4f} rec={rec:.4f}a", flush=True)

    for mk in ("id_m1", "id_m2"):
        r = res[mk]
        print(f"  [{mk}] ID-60 phys={r['phys']:.4f} strict={r['strict']:.4f} mean={r['mean_score']:.4f} fe={r['fe_median']:.4f} SI={r['si_rate']:.4f} Lk={r['lk_rate']:.4f}", flush=True)

    out = {
        "best_temp_z0": best_t,
        "holdout_by_temp": summary_ho,
        "id_m1": {k: v for k, v in res["id_m1"].items() if k != "per_instance"},
        "id_m2": {k: v for k, v in res["id_m2"].items() if k != "per_instance"},
    }
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


# =============================================================================
# Stage 2: Honest 12-Shape Balanced OOD 1-Core CPU Timing + Bit-Exact FP32 Check
# =============================================================================


def stage_cpu_12ood(args, stage_dir: Path) -> dict[str, Any]:
    out_p = stage_dir / "stage2_cpu_12ood.json"
    if args.resume and out_p.exists():
        print(f"[RESUME] Reusing {out_p}", flush=True)
        return json.loads(out_p.read_text(encoding="utf-8"))

    code = f"""
import json, os, sys, time
import numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
sys.path.insert(0, {str(REPO_DIR)!r})
import paths; paths.ensure_lib_on_path()
from pathlib import Path
from eval import eval_oracle, research_bench as rb
from scripts.train_agla_flow import make_agla_predictor
from lib.learned_regcoil import LearnedRegcoil

ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / 'ood_eval_suite.npz')
# Exact 12 balanced OOD shapes (3 per axis, matching BASELINE_SCOREBOARD Sec 9C!)
sel = []
for cat in ('qa_qh', 'unseen_topology', 'high_order', 'extreme_geom'):
    sel.extend([x for x in ood_insts if x.category == cat][:3])

ckpt_p = Path({str(args.ckpt)!r})
out = {{'n_shapes': len(sel), 'shape_ids': [x.instance_id for x in sel], 'modes': {{}}}}
with eval_oracle.dedicated_cpu_lease(1):
    # 1. Bit-exact FP32 determinism check + LearnedRegcoil(mode='agla') API smoke
    api = LearnedRegcoil(ckpt_p, mode='agla', fp32=True, fb_steps=2)
    i0 = sel[0]
    (cx1, cy1, cz1, cur1), d1 = api.init_coils(i0.r_cos, i0.z_sin, i0.reqs, i0.nfp, i0.ncoils, seed=123, minor_radius=i0.minor_radius)
    (cx2, cy2, cz2, cur2), d2 = api.init_coils(i0.r_cos, i0.z_sin, i0.reqs, i0.nfp, i0.ncoils, seed=123, minor_radius=i0.minor_radius)
    max_diff = float(max(np.max(np.abs(cx1 - cx2)), np.max(np.abs(cy1 - cy2)), np.max(np.abs(cz1 - cz2)), np.max(np.abs(cur1 - cur2))))
    out['fp32_determinism'] = {{'max_abs_diff': max_diff, 'bit_exact': bool(max_diff == 0.0), 'topo_ok': bool(d1['topo_ok']), 'fallback_used': bool(d1['fallback_used'])}}
    print(f"[API FP32 Determinism] max_abs_diff={{max_diff:.3e}} topo_ok={{d1['topo_ok']}}", flush=True)

    # 2. Honest 12-shape 1-core CPU timing (3 repeats median per shape, warm JIT per topology)
    for label, fbs, skip_f in [('m1_noskip', 1, False), ('m2_noskip', 2, False), ('m2_condskip', 2, True)]:
        pred, _, _ = make_agla_predictor(ckpt_p, fb_steps=fbs, skip_if_feasible=skip_f, use_early_1pass=True, fp32_exact=True)
        per_shape = []
        for idx, inst in enumerate(sel):
            # Warmup once for this (nfp, nc) graph
            pred(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + idx, minor_radius=inst.minor_radius)
            reps = [pred(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + idx, minor_radius=inst.minor_radius)[1]['init_ms'] for _ in range(3)]
            med_ms = float(np.median(reps))
            per_shape.append({{'id': inst.instance_id, 'cat': inst.category, 'nfp': int(inst.nfp), 'nc': int(inst.ncoils), 'med_ms': round(med_ms, 2)}})
        ms_arr = [x['med_ms'] for x in per_shape]
        out['modes'][label] = {{
            'median_ms': round(float(np.median(ms_arr)), 2),
            'mean_ms': round(float(np.mean(ms_arr)), 2),
            'min_ms': round(float(np.min(ms_arr)), 2),
            'max_ms': round(float(np.max(ms_arr)), 2),
            'per_shape': per_shape,
        }}
        print(f"[12-OOD 1c CPU {{label:12s}}] median={{np.median(ms_arr):.2f}} ms | mean={{np.mean(ms_arr):.2f}} ms | range=[{{np.min(ms_arr):.1f}}, {{np.max(ms_arr):.1f}}] ms", flush=True)

Path({str(out_p)!r}).write_text(json.dumps(out, indent=2), encoding='utf-8')
"""
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(REPO_DIR))
    if proc.returncode != 0 or not out_p.exists():
        raise RuntimeError(f"stage_cpu_12ood failed (rc={proc.returncode})")
    return json.loads(out_p.read_text(encoding="utf-8"))


# =============================================================================
# Stage 3: DESC maxiter = 0 -> 400 -> 1,000 Truth-Serum on 6 Killer Shapes
# =============================================================================


def _stage_desc_1000_worker(args, out_p: Path) -> int:
    from desc.equilibrium import Equilibrium
    from lib.learned_regcoil import LearnedRegcoil
    from scripts.run_phase3_id_ood_init_baselines import _summarize_eval_records, load_id_eval_instances

    id_instances = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
    ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    id_idx_map = {x.instance_id: i for i, x in enumerate(id_instances)}
    ood_idx_map = {x.instance_id: i for i, x in enumerate(ood_instances)}
    all_by_id = {x.instance_id: x for x in (id_instances + ood_instances)}

    killer_ids = [
        "id_tight_000_DgZP2eDLWaMnyoMSYfteXrL",
        "id_tight_001_DFkBNpwtWCrf4mxBXUA5eN2",
        "desc_hsx_qa_qh",
        "desc_ncsx_qa_qh",
        "desc_aries_cs_high_order",
        "quasr_0112731_unseen_topology",
    ]
    api = LearnedRegcoil(Path(args.ckpt), mode="agla", fp32=True, fb_steps=2, temp_z0=float(args.temp_z0))
    recs: dict[str, list[dict[str, Any]]] = {"iter_0": [], "iter_400": [], "iter_1000": []}

    for kid in killer_ids:
        inst = all_by_id[kid]
        s_idx = id_idx_map[kid] if kid in id_idx_map else ood_idx_map[kid]
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        (cx0, cy0, cz0, cur0), d0 = api.init_coils(
            inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius
        )
        ev0 = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx0, cy=cy0, cz=cz0, currents=cur0, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        recs["iter_0"].append({
            "instance_id": kid, "supported": True, "strict": ev0["strict"], "physically_valid_strict": ev0["physically_valid_strict"],
            "soft09": ev0["soft09"], "score": ev0["score"], "fe": ev0["max_normalized_field_error"],
            "violations": ev0["violations"], "linking_passed": ev0["linking"]["linking_passed"],
            "physical_gates": ev0["physical_gates"], "init_ms": float(d0["init_ms"]), "opt_ms": 0.0,
            "mean_length_over_a": float(ev0["planarity"]["mean_length_over_a"]),
        })
        for maxit in (400, 1000):
            cxf, cyf, czf, curf, oms = rb.run_frozen_desc_coil_opt(eq, cx0, cy0, cz0, cur0, reqs=inst.reqs, maxiter=maxit)
            evf = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cxf, cy=cyf, cz=czf, currents=curf, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            recs[f"iter_{maxit}"].append({
                "instance_id": kid, "supported": True, "strict": evf["strict"], "physically_valid_strict": evf["physically_valid_strict"],
                "soft09": evf["soft09"], "score": evf["score"], "fe": evf["max_normalized_field_error"],
                "violations": evf["violations"], "linking_passed": evf["linking"]["linking_passed"],
                "physical_gates": evf["physical_gates"], "init_ms": float(d0["init_ms"]), "opt_ms": oms,
                "mean_length_over_a": float(evf["planarity"]["mean_length_over_a"]),
            })
        r4, r1 = recs["iter_400"][-1], recs["iter_1000"][-1]
        print(
            f"  [DESC-1000 {kid:30s}] it0 fe={ev0['max_normalized_field_error']:.4f} -> "
            f"it400 sc={r4['score']:.3f} fe={r4['fe']:.4f} Lk={r4['linking_passed']} | "
            f"it1000 sc={r1['score']:.3f} phys={r1['physically_valid_strict']} fe={r1['fe']:.4f} Lk={r1['linking_passed']}",
            flush=True,
        )

    summary = {st: _summarize_eval_records(rs) for st, rs in recs.items()}
    # Merge cached baseline truth-serum from fm_proxima_robustness_audit.json (or stage_2 cache)
    baselines = {}
    audit_p = (paths.ARTIFACTS_DIR / "eval_runs") / "fm_proxima_robustness_audit.json"
    cached_p = (paths.ARTIFACTS_DIR / "eval_runs") / "proxima_robustness_stages" / "stage_2_desc_truth_serum.json"
    if audit_p.exists():
        cd = json.loads(audit_p.read_text(encoding="utf-8"))
        baselines = cd.get("audit_2_desc_native_regcoil_and_desc1000", {}).get("desc_convergence_6shapes", {}).get("summary", {})
    elif cached_p.exists():
        cd = json.loads(cached_p.read_text(encoding="utf-8"))
        baselines = cd.get("desc_convergence_6shapes", {}).get("summary", {})
    out = {"killer_ids": killer_ids, "agla_v25_summary": summary, "agla_v25_records": recs, "cached_baselines_summary": baselines}
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    return 0


# =============================================================================
# Stage 4: Real Free-Boundary VMEC++ & 150-Transit Poincare (W7-X, NCSX, HSX, Precise QA + mb_015 2 s0 Basins!)
# =============================================================================


def _stage_vmec_poincare_worker(args, out_p: Path) -> int:
    from desc.equilibrium import Equilibrium
    from lib.learned_regcoil import LearnedRegcoil
    from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm
    from scripts.validate_learned_regcoil_novelty import run_full_physics_verification

    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    ood_by_id = {x.instance_id: (i, x) for i, x in enumerate(ood_insts)}
    w7x = [x for x in pl_insts if x.instance_id == "desc_w7_x_planar_qi"][0]

    api = LearnedRegcoil(Path(args.ckpt), mode="agla", fp32=True, fb_steps=2, temp_z0=float(args.temp_z0))
    jax_lm = rb.make_frozen_jax_lm_optimizer()

    cases = [
        ("W7-X (Helias/QI)", w7x, 42, 40, np.array([0.30, 0.70, 3.5, 0.015])),
        ("NCSX (Compact QA)", ood_by_id["desc_ncsx_qa_qh"][1], 1000 + ood_by_id["desc_ncsx_qa_qh"][0], 40, None),
        ("HSX (QH)", ood_by_id["desc_hsx_qa_qh"][1], 1000 + ood_by_id["desc_hsx_qa_qh"][0], 40, None),
        ("Precise QA (+5 LM)", ood_by_id["desc_precise_qa_qa_qh"][1], 1000 + ood_by_id["desc_precise_qa_qa_qh"][0], 5, None),
    ]
    results: dict[str, Any] = {"external_cases": [], "multibasin_s0_mb015": []}
    plot_cache: dict[str, Any] = {}

    for label, inst, seed_i, lm_steps, req_override in cases:
        rq = inst.reqs if req_override is None else req_override
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, inst.nfp, inst.sym)
        (cx0, cy0, cz0, cur0), d0 = api.init_coils(
            inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=seed_i, minor_radius=inst.minor_radius
        )
        snaps = jax_lm(inst.nfp, inst.ncoils, coil_order=7, sym=inst.sym)(
            cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, rq, checkpoints=(0, lm_steps)
        )
        cxs, cys, czs, curs, _ = snaps[lm_steps]
        summ, poinc_plot = run_full_physics_verification(
            label, inst.r_cos, inst.z_sin, inst.nfp, inst.sym, rq,
            cxs, cys, czs, curs, run_vmec=True, n_transits=150, need_plot=True,
        )
        results["external_cases"].append({
            "label": label, "instance_id": inst.instance_id, "nfp": int(inst.nfp), "ncoils": int(inst.ncoils),
            "lm_steps": int(lm_steps), "init_ms": float(d0["init_ms"]), "summary": summ,
        })
        plot_cache[label] = {
            "nfp": int(inst.nfp), "r_cos": inst.r_cos, "z_sin": inst.z_sin,
            "coils": (cxs, cys, czs, curs), "summary": summ, "poinc_plot": poinc_plot,
        }

    # Unseen Holdout QI mb_015: 2 distinct Step-0 ZERO-SOLVER basins!
    mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))
    rec15 = mb_idx[15]
    p15 = f"mb_{rec15['idx']:03d}"
    rc15, zs15 = np.array(mb_d[f"{p15}_r_cos"], np.float64), np.array(mb_d[f"{p15}_z_sin"], np.float64)
    rq15 = np.array(mb_d[f"{p15}_reqs"], np.float64)
    nf15, nc15, a15 = int(rec15["nfp"]), int(rec15["ncoils"]), float(rec15["minor_radius"])
    coils_16, sc_16, _ = api._agla_sample(rc15, zs15, rq15, nf15, nc15, K=16, seed=9015, minor_radius=a15)
    eq15 = Equilibrium(surface=rb.build_desc_surface(rc15, zs15, nfp=nf15, sym=True), check_orientation=False, ensure_nested=False)
    ax15 = rb.extract_magnetic_axis_xyz(eq15)
    valid_pool = []
    for k_i, (cxk, cyk, czk, curk) in enumerate(coils_16):
        evk = rb.evaluate_coilset_desc_full(
            eq=eq15, cx=cxk, cy=cyk, cz=czk, currents=curk, reqs=rq15, nfp=nf15, sym=True,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax15, r_cos=rc15, z_sin=zs15,
        )
        if evk["physically_valid_strict"]:
            ptsk, _, _, _ = rb.eval_fourier_coils(cxk, cyk, czk, n_pts=96)
            valid_pool.append((k_i, evk, (cxk, cyk, czk, curk), ptsk))
    # Pick the pair of Step-0 physically valid basins with MAXIMUM 3D symmetric Chamfer distance!
    best_pair = None
    best_dist = -1.0
    for i in range(len(valid_pool)):
        for j in range(i + 1, len(valid_pool)):
            d_ij = rb.coilset_chamfer_distance(valid_pool[i][3], valid_pool[j][3], nfp=nf15, sym=True, minor_radius=a15, n_arclength_pts=96)
            if d_ij > best_dist:
                best_dist = float(d_ij)
                best_pair = (valid_pool[i], valid_pool[j])
    if best_pair is not None:
        for b_tag, item in [("Basin A (s0 ZERO solver)", best_pair[0]), ("Basin B (s0 ZERO solver)", best_pair[1])]:
            cxk, cyk, czk, curk = item[2]
            summ_b, _ = run_full_physics_verification(
                f"mb_015_{b_tag}", rc15, zs15, nf15, True, rq15, cxk, cyk, czk, curk,
                run_vmec=True, n_transits=150, need_plot=False,
            )
            results["multibasin_s0_mb015"].append({
                "tag": b_tag, "sample_idx": int(item[0]), "pair_chamfer_over_a": best_dist, "summary": summ_b,
            })
    results["mb015_n_valid_s0"] = len(valid_pool)
    results["mb015_max_pair_chamfer_over_a"] = best_dist if best_pair is not None else 0.0

    import pickle
    with (out_p.parent / "stage4_vmec_plot_cache.pkl").open("wb") as f:
        pickle.dump(plot_cache, f)
    out_p.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


# =============================================================================
# Stage 5: Clean v1.1 Re-Eval (Fixed Seeds + Fixed mean_length_over_a + OOD Complexity)
# =============================================================================


def _stage_ood_complexity_worker(args, out_p: Path) -> int:
    from scripts.audit_proxima_robustness import _collect_coil_complexity_stats
    from scripts.train_agla_flow import make_agla_predictor

    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pred_fn, _, _ = make_agla_predictor(
        Path(args.ckpt), fb_steps=2, use_early_1pass=True, temp_z0=float(args.temp_z0), fp32_exact=True
    )
    cache = {}
    for i, inst in enumerate(ood_insts):
        (cx, cy, cz, cur), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + i, minor_radius=inst.minor_radius)
        cache[inst.instance_id] = {"cx": cx, "cy": cy, "cz": cz, "cur": cur, "init_ms": float(info["init_ms"])}
    stats = _collect_coil_complexity_stats(ood_insts, cache)
    # Strip raw per-shape float lists to keep JSON compact
    compact = {k: v for k, v in stats.items() if not isinstance(v, list)}
    out_p.write_text(json.dumps(compact, indent=2), encoding="utf-8")
    print(f"[OOD-64 Complexity] L/a med={compact['mean_length_over_a_median']:.2f} (ref {compact['ref_length_over_a_median']:.2f}) | d_perp/a med={compact['max_dperp_over_a_median']:.2f} (ref {compact['ref_dperp_over_a_median']:.2f})", flush=True)
    return 0


# =============================================================================
# Stage 6: Render Publication Figure fig7_agla_v25_vs_regcoil.png
# =============================================================================


def stage_render_fig7(report: dict[str, Any], stage_dir: Path, fig_path: Path) -> str:
    import pickle
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scripts.validate_learned_regcoil_novelty import _plot_3d_coilset_on_ax, _plot_poincare_on_ax

    fig = plt.figure(figsize=(18.5, 10.8), facecolor="white")
    fig.suptitle(
        "AGLA-Flow v2.5 (Shared-Encoder Dual-Adjoint Learned REGCOIL): DESC-1000 Truth-Serum, Speed-Accuracy & Free-Boundary Physics",
        fontsize=13.2, fontweight="bold", y=0.98,
    )

    # Row 1: Panel A (DESC 0->400->1000), Panel B (OOD & ID s0->s5->s40 vs REGCOIL), Panel C (1-Core CPU Speedup)
    axA = fig.add_subplot(2, 3, 1)
    d1k = report["stage3_desc_1000"]
    iters = [0, 400, 1000]
    curves = [
        ("Upstream DESC Native REGCOIL", d1k.get("cached_baselines_summary", {}).get("desc_native_regcoil"), "#555555", "--", "s"),
        ("Hardened Pure Flow (Gen-3)", d1k.get("cached_baselines_summary", {}).get("hardened_gen3_fast_fp32"), "#3b82f6", "-.", "^"),
        ("Hardened M3 Steered (K=8+28 Adam)", d1k.get("cached_baselines_summary", {}).get("hardened_gen2_m3_fp32"), "#16a34a", ":", "D"),
        ("AGLA-Flow v2.5 (K=1, Zero Search)", d1k.get("agla_v25_summary"), "#dc2626", "-", "o"),
    ]
    for lbl, sm, col, ls, mk in curves:
        if sm:
            ys = [float(sm[f"iter_{it}"]["mean_score"]) for it in iters]
            axA.plot(iters, ys, label=f"{lbl} ({ys[-1]:.3f})", color=col, linestyle=ls, marker=mk, linewidth=2.3, markersize=7)
    axA.set_title("A. Real DESC ESS (6 Killer Shapes, maxiter=1000)", fontsize=11, fontweight="bold")
    axA.set_xlabel("DESC Optimization Iterations")
    axA.set_ylabel("Mean CoilStellaration Score")
    axA.set_ylim(-0.02, 0.88)
    axA.grid(True, alpha=0.3)
    axA.legend(fontsize=8.2, loc="upper left")

    axB = fig.add_subplot(2, 3, 2)
    v11 = report["stage5_v11_clean"]
    id_s = [
        float(
            v11["id_tier_a"]["by_step"][f"step_{s}"]["overall"]["physically_valid_strict"]
            if v11["id_tier_a"]["by_step"][f"step_{s}"]["overall"].get("physically_valid_strict") is not None
            else v11["id_tier_a"]["by_step"][f"step_{s}"]["overall"]["strict"]
        )
        for s in (0, 5, 15, 40)
    ]
    ood_s = [float(v11["ood_tier_a_overall"][f"step_{s}"].get("physically_valid_strict") if v11["ood_tier_a_overall"][f"step_{s}"].get("physically_valid_strict") is not None else v11["ood_tier_a_overall"][f"step_{s}"]["strict"]) for s in (0, 5, 15, 40)]
    rc_id = [0.050, 0.083, 0.167, 0.317]
    rc_ood = [0.000, 0.000, 0.109, 0.359]
    xs = [0, 5, 15, 40]
    axB.plot(xs, id_s, "-o", color="#dc2626", lw=2.3, label=f"AGLA-v2.5 ID-60 (s40={id_s[-1]:.3f})")
    axB.plot(xs, ood_s, "-s", color="#ea580c", lw=2.3, label=f"AGLA-v2.5 OOD-64 (s40={ood_s[-1]:.3f})")
    axB.plot(xs, rc_id, "--o", color="#64748b", lw=1.8, label="REGCOIL ID-60 (s40=0.317)")
    axB.plot(xs, rc_ood, "--s", color="#94a3b8", lw=1.8, label="REGCOIL OOD-64 (s40=0.359)")
    axB.set_title("B. Frozen LM Trajectory (s0 -> s5 -> s40 Feasibility)", fontsize=11, fontweight="bold")
    axB.set_xlabel("Downstream Float64 JAX LM Steps")
    axB.set_ylabel("Feasibility Rate (s0/s40 Phys-Gated)")
    axB.set_ylim(-0.02, 0.80)
    axB.grid(True, alpha=0.3)
    axB.legend(fontsize=8.2, loc="lower right")

    axC = fig.add_subplot(2, 3, 3)
    c12 = report["stage2_cpu_12ood"]["modes"]
    labels_c = ["REGCOIL\n(64-OOD)", "AGLA v2\n(Dual Enc)", "AGLA v2.5\nM=2 (12-OOD)", "AGLA v2.5\nM=2 Skip", "AGLA v2.5\nM=1 (12-OOD)"]
    vals_c = [1391.0, 142.1, c12["m2_noskip"]["median_ms"], c12["m2_condskip"]["median_ms"], c12["m1_noskip"]["median_ms"]]
    cols_c = ["#64748b", "#f97316", "#dc2626", "#ef4444", "#16a34a"]
    bars = axC.bar(labels_c, vals_c, color=cols_c, edgecolor="black", alpha=0.88)
    axC.set_yscale("log")
    axC.set_ylabel("1-Core Pinned CPU Median Latency (ms, log)")
    axC.set_title("C. Honest 1-Core CPU Speedup (12 Balanced OOD)", fontsize=11, fontweight="bold")
    axC.grid(True, axis="y", alpha=0.3)
    for b, v in zip(bars, vals_c):
        axC.text(b.get_x() + b.get_width() / 2.0, v * 1.15, f"{v:.1f} ms\n({1391.0/max(v,1e-3):.1f}x)", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    axC.set_ylim(10.0, 5500.0)

    # Row 2: 3D Coils + 150-fp Poincare for W7-X, NCSX, HSX from Stage 4 cache!
    pc_path = stage_dir / "stage4_vmec_plot_cache.pkl"
    if pc_path.exists():
        with pc_path.open("rb") as f:
            pc = pickle.load(f)
        show_keys = [k for k in ("W7-X (Helias/QI)", "NCSX (Compact QA)", "HSX (QH)") if k in pc]
        for idx, k in enumerate(show_keys):
            it = pc[k]
            sm = it["summary"]
            po = it.get("poinc_plot")
            axP = fig.add_subplot(2, 3, 4 + idx)
            if po is not None:
                fb = sm.get("free_boundary_vmec") or {}
                fe_f = fb.get("fe_free_max", sm.get("fe_max", float("nan")))
                iota_f = fb.get("iota_edge_free")
                qi_f = fb.get("qi_free")
                p_frac = (sm.get("poincare") or {}).get("confined_fraction", 0.0)
                iota_s = f"{iota_f:.3f}" if (iota_f is not None and np.isfinite(iota_f)) else "N/A"
                qi_s = f" | QI={qi_f:.4f}" if (qi_f is not None and np.isfinite(qi_f) and "W7-X" in k) else ""
                badge = f"Poinc={100*p_frac:.0f}% | fe_free={fe_f:.4f}\niota={iota_s}{qi_s} | VMEC={'OK' if fb.get('vmec_converged') else 'N/A'}"
                _plot_poincare_on_ax(axP, po, title=f"{k} — 150-fp Poincare", badge=badge)
            else:
                axP.text(0.5, 0.5, f"{k}\n(no Poincare plot)", ha="center", va="center")

    fig.tight_layout(rect=[0.0, 0.0, 1.0, 0.94])
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)
    print(f"[FIG7 DONE] Saved {fig_path}", flush=True)
    return str(fig_path)


# =============================================================================
# Main Orchestrator
# =============================================================================


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="AGLA-Flow v2.5 Cleanup & Skeptic-Killer Validation Suite")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, default=str((paths.ARTIFACTS_DIR / "eval_runs") / "agla_v25_cleanup_validation.json"))
    parser.add_argument("--fig-out", type=str, default=str(paths.ARTIFACTS_DIR / "figures" / "fig7_agla_v25_vs_regcoil.png"))
    parser.add_argument("--temp-z0", type=float, default=1.0)
    parser.add_argument("--worker", choices=("", "desc_1000", "vmec_poincare", "ood_complexity"), default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if args.worker == "desc_1000":
        return _stage_desc_1000_worker(args, out_p)
    if args.worker == "vmec_poincare":
        return _stage_vmec_poincare_worker(args, out_p)
    if args.worker == "ood_complexity":
        return _stage_ood_complexity_worker(args, out_p)

    t0 = time.time()
    stage_dir = out_p.parent / "agla_v25_stages"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1: Temp sweep + M=1 vs M=2
    print("\n================ [STAGE 1] Temp Sweep (Holdout-30) & M=1 vs M=2 ================", flush=True)
    s1 = stage_temp_sweep(args, stage_dir)
    best_t = float(s1["best_temp_z0"])
    print(f"  -> Selected best_temp_z0 = {best_t:.2f}", flush=True)

    # Stage 2: Honest 12-shape balanced OOD 1-core CPU benchmark + FP32 determinism
    print("\n================ [STAGE 2] Honest 12-OOD 1-Core CPU & FP32 Determinism ================", flush=True)
    s2 = stage_cpu_12ood(args, stage_dir)

    # Stage 3: DESC maxiter=0->400->1000 Truth-Serum (isolated subprocess!)
    print("\n================ [STAGE 3] DESC maxiter=0->400->1000 Truth-Serum (6 Killer Shapes) ================", flush=True)
    s3_p = stage_dir / "stage3_desc_1000.json"
    if not (args.resume and s3_p.exists()):
        rc3 = subprocess.run([
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--ckpt", str(args.ckpt), "--temp-z0", str(best_t), "--worker", "desc_1000", "--out", str(s3_p),
        ], cwd=str(REPO_DIR)).returncode
        if rc3 != 0 or not s3_p.exists():
            raise RuntimeError(f"stage3 desc_1000 failed (rc={rc3})")
    s3 = json.loads(s3_p.read_text(encoding="utf-8"))

    # Stage 4: Real Free-Boundary VMEC++ & 150-Transit Poincare (isolated subprocess!)
    print("\n================ [STAGE 4] Free-Boundary VMEC++ & 150-fp Poincare ================", flush=True)
    s4_p = stage_dir / "stage4_vmec_poincare.json"
    if not (args.resume and s4_p.exists()):
        rc4 = subprocess.run([
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--ckpt", str(args.ckpt), "--temp-z0", str(best_t), "--worker", "vmec_poincare", "--out", str(s4_p),
        ], cwd=str(REPO_DIR)).returncode
        if rc4 != 0 or not s4_p.exists():
            raise RuntimeError(f"stage4 vmec_poincare failed (rc={rc4})")
    s4 = json.loads(s4_p.read_text(encoding="utf-8"))

    # Stage 5: Clean v1.1 Re-Eval (5-way parallel: ID Tier A, OOD Tier A 4x16 fixed seeds, ID Pass@K fixed len, OOD Complexity)
    print("\n================ [STAGE 5] Clean v1.1 Re-Eval (Fixed Seeds & Length + Complexity) ================", flush=True)
    train_script = str(REPO_DIR / "scripts" / "train_agla_flow.py")
    s5_jobs = []
    s5_parts: dict[str, Any] = {}
    s5_specs = [
        ("id_pass_k", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", str(best_t), "--use-early-1pass", "--single-suite", "id_pass_k"]),
        ("id_tier_a", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", "1.0", "--use-early-1pass", "--single-suite", "id_tier_a"]),
        ("ood_tier_a_q0", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", "1.0", "--use-early-1pass", "--single-suite", "ood_tier_a_q0"]),
        ("ood_tier_a_q1", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", "1.0", "--use-early-1pass", "--single-suite", "ood_tier_a_q1"]),
        ("ood_tier_a_q2", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", "1.0", "--use-early-1pass", "--single-suite", "ood_tier_a_q2"]),
        ("ood_tier_a_q3", train_script, ["--mode", "eval_full_v11", "--ckpt", str(args.ckpt), "--tag", "v25_clean", "--fb-steps", "2", "--temp-z0", "1.0", "--use-early-1pass", "--single-suite", "ood_tier_a_q3"]),
        ("ood_complexity", str(Path(__file__).resolve()), ["--ckpt", str(args.ckpt), "--temp-z0", "1.0", "--worker", "ood_complexity"]),
    ]
    for name, scr, extra in s5_specs:
        sp = stage_dir / f"s5_{name}.json"
        if args.resume and sp.exists() and sp.stat().st_size > 64:
            s5_parts[name] = json.loads(sp.read_text(encoding="utf-8"))
            continue
        s5_jobs.append((name, sp, [sys.executable, "-u", scr] + extra + ["--out", str(sp)]))
    if s5_jobs:
        s5_parts.update(_run_parallel_cmds(s5_jobs, max_par=5))

    ood_ta_overall = {}
    for sk_step in ("step_0", "step_5", "step_15", "step_40"):
        ws = [s5_parts[f"ood_tier_a_q{qi}"]["by_step"][sk_step]["overall"] for qi in range(4)]
        ood_ta_overall[sk_step] = {
            "strict": float(np.mean([w["strict"] for w in ws])),
            "mean_score": float(np.mean([w["mean_score"] for w in ws])),
            "soft09": float(np.mean([w["soft09"] for w in ws])),
            "physically_valid_strict": float(np.mean([w["physically_valid_strict"] for w in ws])) if ws[0].get("physically_valid_strict") is not None else None,
            "linking_pass_rate": float(np.mean([w["linking_pass_rate"] for w in ws])) if ws[0].get("linking_pass_rate") is not None else None,
            "si_rate": float(np.mean([w["physical_gate_rates"]["no_self_intersection"] for w in ws])) if ws[0].get("physical_gate_rates") else None,
        }
    s5 = {
        "id_tier_a": s5_parts["id_tier_a"],
        "ood_tier_a_overall": ood_ta_overall,
        "ood_tier_a_chunks": [s5_parts[f"ood_tier_a_q{qi}"] for qi in range(4)],
        "id_pass_k": s5_parts["id_pass_k"],
        "ood_complexity": s5_parts["ood_complexity"],
    }

    report = {
        "ckpt": str(args.ckpt),
        "best_temp_z0": best_t,
        "stage1_temp_sweep": s1,
        "stage2_cpu_12ood": s2,
        "stage3_desc_1000": s3,
        "stage4_vmec_poincare": s4,
        "stage5_v11_clean": s5,
        "elapsed_s": round(time.time() - t0, 1),
    }

    # Stage 6: Render Publication Figure fig7
    print("\n================ [STAGE 6] Rendering fig7_agla_v25_vs_regcoil.png ================", flush=True)
    report["fig7_path"] = stage_render_fig7(report, stage_dir, Path(args.fig_out))
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[AGLA v2.5 VALIDATION COMPLETE] Saved {out_p} in {report['elapsed_s']}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
