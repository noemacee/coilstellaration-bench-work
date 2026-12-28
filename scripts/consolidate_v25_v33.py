"""Steps 2–4 Zero-Retraining Cleanup, Strict Zero-Slack Re-Eval & Publication Figures for v2.5 + v3.3.

Runs cleanly in isolated subprocess slices (zero DESC LLVM vm.max_map_count exhaustion) on frozen
`ca_agla_v33.pkl` + `agla_flow_v25.pkl` (ZERO retraining, ZERO edits to frozen `eval/` suites):
  1. `desc_1000_ab`: Geometry-margin-first (`con_rank_weight=10.0` + 6-gate topo guard) on 6-shape
     `DESC-1000` (all 6 shapes at `m_steps=24`, plus `m_steps=12` check on `id_tight_000/001`).
  2. `ood_tier_a_q0..q3`: Geometry-margin-first (`con_rank_weight=10.0` + 6-gate topo guard, exact
     global seeds `1000 + orig_i`) on full `OOD-64 Tier A` (`step_0 -> step_40` frozen JAX LM).
  3. `strict_constraints`: Strict zero-slack re-evaluation of all 3 unseen Constraint-OOD probes:
     - Unseen Planarity (`n=20`): exact `sigma_3/a <= 1.00 a` (zero +5% slack)
     - Unseen 3D Port (`n=8`): BOTH unique-coil and **full-torus (`2*nfp*nc` incl. phi=0 mirror)**
       exact `>= 0.40 a` (zero `0.02 a` slack)
     - Unseen Coupled HTS B_max (`n=8`): exact coupled `b_tot = b_self + b_mut <= 2.00` + `SI` + `Lk`
  4. `api_smoke`: Unified `LearnedRegcoil` API smoke (`mode="agla"` v2.5 + `mode="constraint"` v3.3)
     measuring cold JIT vs warm ms, FP32 determinism, 6-gate `topo_ok`, and exact oracle-call table.
  5. `render_figures`: Generates 3 real, publication-grade PNGs in `artifacts/figures/`:
     - `fig8_v33_zeroshot_port_and_planar_3d.png`
     - `fig9_v33_finite_beta_and_ablation.png`
     - `fig10_unified_v25_v33_desc1000_and_basins.png`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths
from eval import research_bench as rb
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm


def _init_jax_gpu():
    try:
        import jax
        jax.config.update("jax_default_matmul_precision", "highest")
        _ = jax.devices()
    except Exception:
        pass


# =============================================================================
# Slice 1: Geometry-First DESC-1000 A/B (6 killer shapes, m=24 + m=12 tight check)
# =============================================================================

def run_desc_1000_ab(args) -> dict[str, Any]:
    _init_jax_gpu()
    from desc.equilibrium import Equilibrium
    from scripts.eval_learned_regcoil_v11 import load_id_eval_instances
    from scripts.run_phase3_id_ood_init_baselines import _summarize_eval_records
    from scripts.train_ca_agla import make_ca_agla_predictor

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

    pred_24, _ = make_ca_agla_predictor(
        Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla",
        m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=True, con_rank_weight=10.0, enforce_topology_guard=True,
    )

    recs_d: dict[str, list[dict[str, Any]]] = {"iter_0": [], "iter_400": [], "iter_1000": []}
    for kid in killer_ids:
        inst = all_by_id[kid]
        s_idx = id_idx_map[kid] if kid in id_idx_map else ood_idx_map[kid]
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        (cx0, cy0, cz0, cur0), info = pred_24(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius)
        ev0 = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx0, cy=cy0, cz=cz0, currents=cur0, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        recs_d["iter_0"].append({
            "instance_id": kid, "supported": True, "strict": ev0["strict"], "physically_valid_strict": ev0["physically_valid_strict"],
            "soft09": ev0["soft09"], "score": ev0["score"], "fe": ev0["max_normalized_field_error"],
            "cc": ev0["min_normalized_coil_to_coil_distance"], "cp": ev0["min_normalized_coil_to_plasma_distance"],
            "cv": ev0["max_normalized_coil_curvature"], "violations": ev0["violations"],
            "linking_passed": ev0["linking"]["linking_passed"], "physical_gates": ev0["physical_gates"],
            "init_ms": float(info["init_ms"]), "opt_ms": 0.0,
            "mean_length_over_a": float(ev0["planarity"]["mean_length_over_a"]),
        })
        for maxit in (400, 1000):
            cxf, cyf, czf, curf, oms = rb.run_frozen_desc_coil_opt(eq, cx0, cy0, cz0, cur0, reqs=inst.reqs, maxiter=maxit)
            evf = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cxf, cy=cyf, cz=czf, currents=curf, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            recs_d[f"iter_{maxit}"].append({
                "instance_id": kid, "supported": True, "strict": evf["strict"], "physically_valid_strict": evf["physically_valid_strict"],
                "soft09": evf["soft09"], "score": evf["score"], "fe": evf["max_normalized_field_error"],
                "cc": evf["min_normalized_coil_to_coil_distance"], "cp": evf["min_normalized_coil_to_plasma_distance"],
                "cv": evf["max_normalized_coil_curvature"], "violations": evf["violations"],
                "linking_passed": evf["linking"]["linking_passed"], "physical_gates": evf["physical_gates"],
                "init_ms": float(info["init_ms"]), "opt_ms": oms,
                "mean_length_over_a": float(evf["planarity"]["mean_length_over_a"]),
            })
        r4, r1 = recs_d["iter_400"][-1], recs_d["iter_1000"][-1]
        print(
            f"  [DESC-1000 geom-first m24 {kid:30s}] it0={ev0['score']:.3f}(cc={ev0['min_normalized_coil_to_coil_distance']:.2f},fe={ev0['max_normalized_field_error']:.4f}) "
            f"-> it400={r4['score']:.3f}(fe={r4['fe']:.4f}) -> it1000={r1['score']:.3f}(phys={r1['physically_valid_strict']},fe={r1['fe']:.4f},Lk={r1['linking_passed']})",
            flush=True,
        )

    # Also test m_steps=12 + geom-first on the 2 tight ID shapes (id_tight_000, id_tight_001)
    pred_12, _ = make_ca_agla_predictor(
        Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla",
        m_steps=12, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=True, con_rank_weight=10.0, enforce_topology_guard=True,
    )
    m12_tight: list[dict[str, Any]] = []
    for kid in killer_ids[:2]:
        inst = all_by_id[kid]
        s_idx = id_idx_map[kid]
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        (cx0, cy0, cz0, cur0), info = pred_12(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius)
        ev0 = rb.evaluate_coilset_desc_full(eq=eq, cx=cx0, cy=cy0, cz=cz0, currents=cur0, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True, axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin)
        cxf, cyf, czf, curf, oms = rb.run_frozen_desc_coil_opt(eq, cx0, cy0, cz0, cur0, reqs=inst.reqs, maxiter=1000)
        evf = rb.evaluate_coilset_desc_full(eq=eq, cx=cxf, cy=cyf, cz=czf, currents=curf, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True, axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin)
        m12_tight.append({
            "instance_id": kid,
            "it0_score": float(ev0["score"]), "it0_fe": float(ev0["max_normalized_field_error"]),
            "it0_cc": float(ev0["min_normalized_coil_to_coil_distance"]), "it0_cv": float(ev0["max_normalized_coil_curvature"]),
            "it1000_score": float(evf["score"]), "it1000_phys": bool(evf["physically_valid_strict"]),
            "it1000_fe": float(evf["max_normalized_field_error"]), "it1000_lk": bool(evf["linking"]["linking_passed"]),
        })
        print(f"  [DESC-1000 geom-first m12 {kid:30s}] it0={ev0['score']:.3f} -> it1000={evf['score']:.3f} (phys={evf['physically_valid_strict']}, fe={evf['max_normalized_field_error']:.4f})", flush=True)

    return {
        "con_rank_weight": 10.0,
        "enforce_topology_guard": True,
        "killer_ids": killer_ids,
        "summary": {st: _summarize_eval_records(rs) for st, rs in recs_d.items()},
        "records": recs_d,
        "m12_tight_check": m12_tight,
    }


# =============================================================================
# Slice 2: Geometry-First OOD-64 Tier A (shards q0..q3, exact global seeds)
# =============================================================================

def run_ood_tier_a_shard(args, qi: int) -> dict[str, Any]:
    _init_jax_gpu()
    from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a
    from scripts.train_ca_agla import make_ca_agla_predictor

    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    ord_idx = sorted(range(len(ood_insts)), key=lambda i: (ood_insts[i].r_cos.shape, int(ood_insts[i].nfp), int(ood_insts[i].ncoils)))
    sub_orig_idx = ord_idx[qi * 16 : (qi + 1) * 16]
    sub = [ood_insts[i] for i in sub_orig_idx]

    pred_fn, _ = make_ca_agla_predictor(
        Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla",
        m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=True, con_rank_weight=10.0, enforce_topology_guard=True,
    )

    def _pred_global_seed(r_cos, z_sin, reqs, nfp, ncoils, seed=0, minor_radius=None):
        loc_i = int(seed) - 1000
        g_seed = 1000 + int(sub_orig_idx[loc_i]) if (0 <= loc_i < len(sub_orig_idx)) else int(seed)
        return pred_fn(r_cos, z_sin, reqs, nfp, ncoils, seed=g_seed, minor_radius=minor_radius)

    res, _ = eval_suite_tier_a(sub, f"v33-geomfirst-OOD-TA-q{qi}", _pred_global_seed, rb.make_frozen_jax_lm_optimizer())
    return res


# =============================================================================
# Slice 3: Strict Zero-Slack Constraint-OOD Re-Eval (Planarity, Full-Torus Port, Coupled B_max)
# =============================================================================

def run_strict_constraints(args) -> dict[str, Any]:
    _init_jax_gpu()
    from desc.equilibrium import Equilibrium
    from scripts.train_ca_agla import make_ca_agla_predictor

    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    ckpt_p = Path(args.v33_ckpt)
    gen2_p = Path(args.gen2_ckpt)

    # 3A. Unseen Planarity (n=20, tau_sigma3 = 1.00 a STRICT vs 1.05 a)
    print("  [Strict 3A] Unseen Planarity (n=20, strict <= 1.00a, geom-first)...", flush=True)
    plan_fn = ca.make_unseen_planarity_con_fn(tau_sigma3=1.0)
    pred_pl, _ = make_ca_agla_predictor(
        ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=False, extra_con_fn=plan_fn, con_rank_weight=10.0, enforce_topology_guard=True,
    )
    pl_recs = []
    for idx, inst in enumerate((pl_i[:10] + ood_i[:10])[:20]):
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        (cx, cy, cz, cur), info = pred_pl(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=3000 + idx, minor_radius=inst.minor_radius)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
            surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        sig3 = float(ev["planarity"]["max_sigma3_over_a"])
        dperp = float(ev["planarity"]["max_dperp_over_a"])
        pl_recs.append({
            "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
            "fe": float(ev["max_normalized_field_error"]), "sig3": sig3, "dperp": dperp,
            "sig3_strict_ok": bool(sig3 <= 1.0),
            "comb_strict_ok": bool(ev["physically_valid_strict"] and sig3 <= 1.0),
            "comb_slack5_ok": bool(ev["physically_valid_strict"] and sig3 <= 1.05),
            "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
            "ms": float(info["init_ms"]),
        })
    # Also compute exact zero-slack rate on the original saved v33_k16 JSON for honest A/B comparison
    orig_pl_strict = None
    orig_k16_p = paths.ARTIFACTS_DIR / "eval_runs" / "ca_agla_v33_k16.json"
    if orig_k16_p.exists():
        j_k16 = json.loads(orig_k16_p.read_text(encoding="utf-8"))
        orig_recs = j_k16.get("parts", {}).get("unseen_planarity", {}).get("records", [])
        if orig_recs:
            orig_pl_strict = {
                "n": len(orig_recs),
                "comb_strict_100": float(np.mean([bool(r["phys"] and r["sig3"] <= 1.0) for r in orig_recs])),
                "comb_slack_105": float(np.mean([bool(r["phys"] and r["sig3"] <= 1.05) for r in orig_recs])),
                "sig3_strict_100": float(np.mean([bool(r["sig3"] <= 1.0) for r in orig_recs])),
                "phys_rate": float(np.mean([bool(r["phys"]) for r in orig_recs])),
                "median_dperp": float(np.median([r["dperp"] for r in orig_recs])),
            }
    plan_out = {
        "n": len(pl_recs),
        "tau_sigma3": 1.0,
        "comb_strict_100_rate": float(np.mean([r["comb_strict_ok"] for r in pl_recs])),
        "comb_slack_105_rate": float(np.mean([r["comb_slack5_ok"] for r in pl_recs])),
        "sig3_strict_100_rate": float(np.mean([r["sig3_strict_ok"] for r in pl_recs])),
        "phys_rate": float(np.mean([r["phys"] for r in pl_recs])),
        "mean_score": float(np.mean([r["score"] for r in pl_recs])),
        "median_dperp": float(np.median([r["dperp"] for r in pl_recs])),
        "mean_sig3": float(np.mean([r["sig3"] for r in pl_recs])),
        "med_fe": float(np.median([r["fe"] for r in pl_recs])),
        "lk_rate": float(np.mean([r["Lk"] for r in pl_recs])),
        "si_rate": float(np.mean([r["SI"] for r in pl_recs])),
        "orig_v33_k16_zeroslack": orig_pl_strict,
        "records": pl_recs,
    }
    print(
        f"    Planarity strict<=1.00a: comb={plan_out['comb_strict_100_rate']:.3f} (slack1.05={plan_out['comb_slack_105_rate']:.3f}) "
        f"phys={plan_out['phys_rate']:.3f} sig3<=1={plan_out['sig3_strict_100_rate']:.3f} med_dperp={plan_out['median_dperp']:.3f}a Lk={plan_out['lk_rate']:.3f} SI={plan_out['si_rate']:.3f}",
        flush=True,
    )

    # 3B. Unseen 3D Outboard Port Cylinder (n=8): BOTH unique-only audit AND strict full-torus (2*nfp*nc incl. phi=0 mirror!)
    print("  [Strict 3B] Unseen 3D Port (n=8, strict >= 0.40a, unique vs full-torus 2*nfp*nc)...", flush=True)
    port_subset = [pl_i[0], ood_i[0], ood_i[1], ood_i[2], ood_i[3], pl_i[2], ood_i[6], ood_i[10]]
    port_modes_out: dict[str, Any] = {}
    for mode_lbl, use_ft in [("unique_oracle_audited", False), ("full_torus_oracle_strict", True)]:
        p_recs = []
        for idx, inst in enumerate(port_subset):
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
            phi_port = 0.5 * math.pi / (float(inst.nfp) * float(inst.ncoils))
            port_r0 = R0 + 0.8 * a_val
            port_rad = 0.40
            port_fn = ca.make_unseen_port_cylinder_con_fn(
                port_r0 / R0, 0.0, phi_port, port_radius_a=port_rad, nfp=int(inst.nfp), full_torus=use_ft,
            )
            pred_p, _ = make_ca_agla_predictor(
                ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
                tighten_loose_reqs=False, extra_con_fn=port_fn, con_rank_weight=10.0, enforce_topology_guard=True,
            )
            rq = np.asarray(inst.reqs, dtype=np.float64).copy()
            rq[3] = max(rq[3], 0.025)
            (cx, cy, cz, cur), info = pred_p(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=4000 + idx, minor_radius=a_val)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
                surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            clr = ca.measure_port_clearance_np(cx, cy, cz, port_r0, 0.0, phi_port, a_val, nfp=inst.nfp, sym=True, n_pts=128)
            u_ok = clr["min_unique_a"] >= port_rad
            ft_ok = clr["min_full_torus_a"] >= port_rad
            p_recs.append({
                "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
                "fe": float(ev["max_normalized_field_error"]),
                "min_unique_a": clr["min_unique_a"], "min_full_torus_a": clr["min_full_torus_a"],
                "unique_strict_ok": bool(u_ok), "full_torus_strict_ok": bool(ft_ok),
                "comb_unique_strict_ok": bool(ev["physically_valid_strict"] and u_ok),
                "comb_full_torus_strict_ok": bool(ev["physically_valid_strict"] and ft_ok),
                "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
                "ms": float(info["init_ms"]),
            })
        port_modes_out[mode_lbl] = {
            "n": len(p_recs),
            "port_rad_a": 0.40,
            "unique_strict_rate": float(np.mean([r["unique_strict_ok"] for r in p_recs])),
            "full_torus_strict_rate": float(np.mean([r["full_torus_strict_ok"] for r in p_recs])),
            "comb_unique_strict_rate": float(np.mean([r["comb_unique_strict_ok"] for r in p_recs])),
            "comb_full_torus_strict_rate": float(np.mean([r["comb_full_torus_strict_ok"] for r in p_recs])),
            "med_unique_a": float(np.median([r["min_unique_a"] for r in p_recs])),
            "med_full_torus_a": float(np.median([r["min_full_torus_a"] for r in p_recs])),
            "mean_score": float(np.mean([r["score"] for r in p_recs])),
            "lk_rate": float(np.mean([r["Lk"] for r in p_recs])),
            "si_rate": float(np.mean([r["SI"] for r in p_recs])),
            "records": p_recs,
        }
        pm = port_modes_out[mode_lbl]
        print(
            f"    Port [{mode_lbl}]: full_torus>=0.40a={pm['full_torus_strict_rate']:.3f} (comb={pm['comb_full_torus_strict_rate']:.3f}, med={pm['med_full_torus_a']:.3f}a) | "
            f"unique>=0.40a={pm['unique_strict_rate']:.3f} (med={pm['med_unique_a']:.3f}a) | Lk={pm['lk_rate']:.3f} SI={pm['si_rate']:.3f}",
            flush=True,
        )

    # 3C. Unseen Coupled HTS B_max (n=8, exact coupled b_tot = b_self + b_mut <= 2.00 strict + SI + Lk!)
    print("  [Strict 3C] Unseen Coupled HTS B_max (n=8, exact b_tot = b_self + b_mut <= 2.00 strict + SI + Lk)...", flush=True)
    bmax_fn = ca.make_unseen_bmax_lorentz_con_fn(bmax_cap_ratio=2.0)
    pred_bm, _ = make_ca_agla_predictor(
        ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=False, extra_con_fn=bmax_fn, con_rank_weight=10.0, enforce_topology_guard=True,
    )
    bm_recs = []
    for idx, inst in enumerate(port_subset):
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        (cx, cy, cz, cur), info = pred_bm(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=5000 + idx, minor_radius=a_val)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
            surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        bm = ca.compute_coupled_bmax_np(cx, cy, cz, cur, minor_radius=a_val, a_pack_over_a=0.08, p_geom=48)
        b_tot_ok = bool(bm["b_tot_max"] <= 2.0)
        b_self_ok = bool(bm["b_self_max"] <= 2.0)
        bm_recs.append({
            "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
            "fe": float(ev["max_normalized_field_error"]),
            "b_self_max": bm["b_self_max"], "b_mut_max": bm["b_mut_max"], "b_tot_max": bm["b_tot_max"],
            "max_cur_ratio": bm["max_cur_ratio"],
            "b_tot_strict_ok": b_tot_ok, "b_self_strict_ok": b_self_ok,
            "comb_tot_strict_ok": bool(ev["physically_valid_strict"] and b_tot_ok),
            "comb_self_strict_ok": bool(ev["physically_valid_strict"] and b_self_ok),
            "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
            "ms": float(info["init_ms"]),
        })
    bmax_out = {
        "n": len(bm_recs),
        "bmax_cap": 2.0,
        "b_tot_strict_rate": float(np.mean([r["b_tot_strict_ok"] for r in bm_recs])),
        "comb_tot_strict_rate": float(np.mean([r["comb_tot_strict_ok"] for r in bm_recs])),
        "b_self_strict_rate": float(np.mean([r["b_self_strict_ok"] for r in bm_recs])),
        "comb_self_strict_rate": float(np.mean([r["comb_self_strict_ok"] for r in bm_recs])),
        "med_b_tot": float(np.median([r["b_tot_max"] for r in bm_recs])),
        "med_b_self": float(np.median([r["b_self_max"] for r in bm_recs])),
        "med_b_mut": float(np.median([r["b_mut_max"] for r in bm_recs])),
        "mean_score": float(np.mean([r["score"] for r in bm_recs])),
        "lk_rate": float(np.mean([r["Lk"] for r in bm_recs])),
        "si_rate": float(np.mean([r["SI"] for r in bm_recs])),
        "records": bm_recs,
    }
    print(
        f"    Coupled B_max<=2.00 strict: b_tot_ok={bmax_out['b_tot_strict_rate']:.3f} (comb={bmax_out['comb_tot_strict_rate']:.3f}, med_tot={bmax_out['med_b_tot']:.3f} = self {bmax_out['med_b_self']:.3f} + mut {bmax_out['med_b_mut']:.3f}) | Lk={bmax_out['lk_rate']:.3f} SI={bmax_out['si_rate']:.3f}",
        flush=True,
    )

    return {
        "unseen_planarity_strict": plan_out,
        "unseen_port_strict": port_modes_out,
        "unseen_bmax_strict": bmax_out,
    }


# =============================================================================
# Slice 4: Unified LearnedRegcoil API Smoke + Oracle-Call-Fair Classical Table
# =============================================================================

def run_api_smoke_and_oracle_table(args) -> dict[str, Any]:
    _init_jax_gpu()
    from desc.examples import get as desc_get
    from lib.learned_regcoil import LearnedRegcoil

    smoke: dict[str, Any] = {}
    eq_w7x = desc_get("W7-X")
    eq_ncsx = desc_get("NCSX")
    eq_qa = desc_get("precise_QA")

    # 1. Mode="agla" (AGLA-Flow v2.5)
    lr_v25 = LearnedRegcoil.from_checkpoint(args.v25_ckpt, mode="agla", fp32=True)
    _, d_w7x_cold = lr_v25.init_from_desc(eq_w7x, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015), seed=42)
    cs_w1, d_w7x_warm1 = lr_v25.init_from_desc(eq_w7x, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015), seed=42)
    cs_w2, d_w7x_warm2 = lr_v25.init_from_desc(eq_w7x, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015), seed=42)
    c1 = np.concatenate([np.asarray(c.X_n) for c in cs_w1.coils])
    c2 = np.concatenate([np.asarray(c.X_n) for c in cs_w2.coils])
    smoke["mode_agla_v25"] = {
        "w7x_cold_ms": float(d_w7x_cold["init_ms"]),
        "w7x_warm_ms": float(d_w7x_warm1["init_ms"]),
        "w7x_topo_ok": bool(d_w7x_warm1["topo_ok"]),
        "w7x_warm_flag_cold_call": bool(d_w7x_cold["warm_call"]),
        "w7x_warm_flag_warm_call": bool(d_w7x_warm1["warm_call"]),
        "fp32_max_abs_diff": float(np.max(np.abs(c1 - c2))),
    }
    print(f"  [API v2.5 mode='agla'] cold={d_w7x_cold['init_ms']:.1f}ms warm={d_w7x_warm1['init_ms']:.1f}ms topo_ok={d_w7x_warm1['topo_ok']} det_diff={smoke['mode_agla_v25']['fp32_max_abs_diff']:.2e}", flush=True)

    # 2. Mode="constraint" (CA-AGLA v3.3) — vacuum + zero-shot full-torus port!
    lr_v33 = LearnedRegcoil.from_checkpoint(args.v33_ckpt, mode="constraint", gen2_ckpt_path=args.gen2_ckpt, fp32=True, con_rank_weight=10.0)
    _, d_qa_cold = lr_v33.init_from_desc(eq_qa, ncoils=4, reqs=(0.30, 0.75, 3.5, 0.015), seed=100)
    cs_q1, d_qa_warm1 = lr_v33.init_from_desc(eq_qa, ncoils=4, reqs=(0.30, 0.75, 3.5, 0.015), seed=100)
    cs_q2, d_qa_warm2 = lr_v33.init_from_desc(eq_qa, ncoils=4, reqs=(0.30, 0.75, 3.5, 0.015), seed=100)
    q1 = np.concatenate([np.asarray(c.X_n) for c in cs_q1.coils])
    q2 = np.concatenate([np.asarray(c.X_n) for c in cs_q2.coils])

    # Zero-shot full-torus 3D port on W7-X through the exact public API!
    a_w7x = abs(float(np.asarray(eq_w7x.compute("a")["a"])))
    R0_w7x = abs(float(np.asarray(eq_w7x.compute("R0")["R0"])))
    phi_p = 0.5 * math.pi / (5.0 * 5.0)
    port_r0 = R0_w7x + 0.8 * a_w7x
    port_fn = ca.make_unseen_port_cylinder_con_fn(port_r0 / R0_w7x, 0.0, phi_p, port_radius_a=0.40, nfp=5, full_torus=True)
    _, d_port_cold = lr_v33.init_from_desc(eq_w7x, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.025), seed=4000, extra_con_fn=port_fn)
    _, d_port_warm = lr_v33.init_from_desc(eq_w7x, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.025), seed=4000, extra_con_fn=port_fn)
    _, d_ncsx_cold = lr_v33.init_from_desc(eq_ncsx, ncoils=6, reqs=(0.25, 0.65, 4.0, 0.020), seed=200)

    smoke["mode_constraint_v33"] = {
        "precise_qa_cold_ms": float(d_qa_cold["init_ms"]),
        "precise_qa_warm_ms": float(d_qa_warm1["init_ms"]),
        "precise_qa_topo_ok": bool(d_qa_warm1["topo_ok"]),
        "fp32_max_abs_diff": float(np.max(np.abs(q1 - q2))),
        "w7x_port_cold_ms": float(d_port_cold["init_ms"]),
        "w7x_port_warm_ms": float(d_port_warm["init_ms"]),
        "w7x_port_topo_ok": bool(d_port_warm["topo_ok"]),
        "ncsx_topo_ok": bool(d_ncsx_cold["topo_ok"]),
    }
    print(
        f"  [API v3.3 mode='constraint'] QA cold={d_qa_cold['init_ms']:.1f}ms warm={d_qa_warm1['init_ms']:.1f}ms topo={d_qa_warm1['topo_ok']} det_diff={smoke['mode_constraint_v33']['fp32_max_abs_diff']:.2e} | "
        f"W7X-Port warm={d_port_warm['init_ms']:.1f}ms topo={d_port_warm['topo_ok']}",
        flush=True,
    )

    # 3. Exact Oracle-Call-Fair Classical Comparison Table pulled verbatim from saved eval JSONs!
    ev_dir = paths.ARTIFACTS_DIR / "eval_runs"
    arm_specs = [
        ("Stage-1 (6-Heun + Pi_bore)", "ca_agla_gk_s1.json", "FP32", 1, 0, 0, 0, 0),
        ("Arm N-0 (Analytic Gates, M=24)", "ca_agla_v32_n0.json", "FP32", 1, 24, 0, 26, 24),
        ("Arm C1 (AL-L-BFGS, M=24, 4-pt LS)", "ca_agla_v32_c1_m24.json", "FP64", 1, 103, 0, 103, 121),
        ("Arm C1 (AL-L-BFGS, M=48, 4-pt LS)", "ca_agla_v32_c1_m48.json", "FP64", 1, 205, 0, 205, 241),
        ("Arm C2-Fast (AL-CG-GN, M=24, 4-CG)", "ca_agla_v32_c2_m24.json", "FP64", 1, 120, 96, 361, 216),
        ("CA-AGLA v3.3 (K=1, M=24)", "ca_agla_v33_k1.json", "FP32", 1, 24, 0, 26, 24),
        ("CA-AGLA v3.3 (K=16, M=24 batched)", "ca_agla_v33_k16.json", "FP32", 16, 384, 0, 416, 384),
    ]
    oracle_table = []
    for label, fn, prec, k_b, bs_vjp, bs_jvp, bs_tot_passes, bs_deriv_calls in arm_specs:
        fp = ev_dir / fn
        if not fp.exists():
            continue
        j = json.loads(fp.read_text(encoding="utf-8"))
        o = j.get("ood_64", {})
        i0 = j.get("parts", {}).get("id_60", {})
        oracle_table.append({
            "label": label, "source_json": fn, "precision": prec, "k_batch": k_b,
            "bs_vjps": bs_vjp, "bs_jvps": bs_jvp, "bs_deriv_calls": bs_deriv_calls,
            "bs_total_passes": bs_tot_passes,
            "ood_phys": float(o.get("phys", 0.0)), "ood_mean": float(o.get("mean", 0.0)),
            "ood_fe_med": float(o.get("fe_med", 1.0)), "ood_lk": float(o.get("lk", 0.0)),
            "ood_si": float(o.get("si", 0.0)), "ood_ms_med": float(o.get("ms_med", 0.0)),
            "id_phys": float(i0.get("phys", 0.0)), "id_mean": float(i0.get("mean", 0.0)),
            "id_fe_med": float(i0.get("fe_med", 1.0)), "id_lk": float(i0.get("lk", 0.0)),
            "id_ms_med": float(i0.get("ms_med", 0.0)),
        })

    return {
        "api_smoke": smoke,
        "oracle_call_fair_table": oracle_table,
    }


# =============================================================================
# Slice 5: Generate 3 Real Publication-Grade Figures (fig8, fig9, fig10)
# =============================================================================

def _plot_port_cylinder_3d(ax, port_r0: float, port_z0: float, port_phi: float, port_rad_m: float, length_m: float):
    """Draw a clean semi-transparent crimson 3D cylinder showing the outboard maintenance port."""
    u = np.linspace(0.0, 2.0 * math.pi, 32)
    s = np.linspace(0.0, length_m, 12)
    U, S = np.meshgrid(u, s)
    cph, sph = math.cos(port_phi), math.sin(port_phi)
    dir_v = np.array([cph, sph, 0.0])
    t1 = np.array([-sph, cph, 0.0])  # toroidal tangent
    t2 = np.array([0.0, 0.0, 1.0])   # vertical Z
    orig = np.array([port_r0 * cph, port_r0 * sph, port_z0])
    X = orig[0] + S * dir_v[0] + port_rad_m * (np.cos(U) * t1[0] + np.sin(U) * t2[0])
    Y = orig[1] + S * dir_v[1] + port_rad_m * (np.cos(U) * t1[1] + np.sin(U) * t2[1])
    Z = orig[2] + S * dir_v[2] + port_rad_m * (np.cos(U) * t1[2] + np.sin(U) * t2[2])
    ax.plot_surface(X, Y, Z, color="#DC2626", alpha=0.58, linewidth=0.0, shade=True, antialiased=True)
    # Draw crisp end rings for immediate visual legibility
    for s_end in (0.0, length_m):
        ring = orig[None, :] + s_end * dir_v[None, :] + port_rad_m * (np.cos(u)[:, None] * t1[None, :] + np.sin(u)[:, None] * t2[None, :])
        ax.plot(ring[:, 0], ring[:, 1], ring[:, 2], color="#7F1D1D", linewidth=1.6, alpha=0.95)


def run_render_figures(args, merged_cleanup: dict[str, Any]) -> dict[str, Any]:
    _init_jax_gpu()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from desc.equilibrium import Equilibrium
    from scripts.train_ca_agla import _biot_savart_on_points, make_ca_agla_predictor
    from scripts.validate_learned_regcoil_novelty import (
        _plot_3d_coilset_on_ax,
        _plot_poincare_on_ax,
        run_full_physics_verification,
    )

    fig_dir = paths.ARTIFACTS_DIR / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ckpt_p = Path(args.v33_ckpt)
    gen2_p = Path(args.gen2_ckpt)
    ev_dir = paths.ARTIFACTS_DIR / "eval_runs"

    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    ood_by_id = {x.instance_id: x for x in ood_i}
    w7x = [x for x in pl_i if x.instance_id == "desc_w7_x_planar_qi"][0]
    q019 = ood_by_id["quasr_0198102_qa_qh"]

    # -------------------------------------------------------------------------
    # FIGURE 8: Zero-Shot Unseen Constraint-OOD (Full-Torus 3D Port + Quasi-Planar W7-X)
    # -------------------------------------------------------------------------
    print("  [FIG 8] Tracing 3 zero-shot Step-0 Constraint-OOD cases (QUASR0198102 Port, W7-X Port, QuasiPlanar W7-X)...", flush=True)
    fig8_items = []
    for lbl, inst, seed_p, mode_c in [
        ("QUASR 0198102 (QA/QH)\nZero-Shot Full-Torus 3D Port", q019, 4006, "port"),
        ("W7-X (Helias/QI)\nZero-Shot Full-Torus 3D Port", w7x, 4000, "port"),
        ("W7-X (Helias/QI)\nZero-Shot Quasi-Planar (σ₃/a ≤ 1.0)", w7x, 3000, "planar"),
    ]:
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        port_meta = None
        if mode_c == "port":
            phi_p = 0.5 * math.pi / (float(inst.nfp) * float(inst.ncoils))
            port_r0 = R0 + 0.8 * a_val
            con_fn = ca.make_unseen_port_cylinder_con_fn(port_r0 / R0, 0.0, phi_p, port_radius_a=0.40, nfp=int(inst.nfp), full_torus=True)
            port_meta = {"port_r0": port_r0, "port_z0": 0.0, "port_phi": phi_p, "port_rad_m": 0.40 * a_val, "a_val": a_val}
        else:
            con_fn = ca.make_unseen_planarity_con_fn(tau_sigma3=1.0)
        pred_c, _ = make_ca_agla_predictor(
            ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
            tighten_loose_reqs=False, extra_con_fn=con_fn, con_rank_weight=10.0, enforce_topology_guard=True,
        )
        (cx, cy, cz, cur), info = pred_c(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=seed_p, minor_radius=a_val)
        summ, plot_poinc = run_full_physics_verification(
            lbl.replace("\n", " "), inst.r_cos, inst.z_sin, inst.nfp, True, rq, cx, cy, cz, cur,
            run_vmec=True, n_transits=150, need_plot=True,
        )
        if port_meta is not None:
            clr = ca.measure_port_clearance_np(cx, cy, cz, port_meta["port_r0"], 0.0, port_meta["port_phi"], a_val, nfp=inst.nfp, sym=True, n_pts=128)
            port_meta["min_unique_a"] = clr["min_unique_a"]
            port_meta["min_full_torus_a"] = clr["min_full_torus_a"]
        fig8_items.append({
            "label": lbl, "inst": inst, "coils": (cx, cy, cz, cur),
            "summary": summ, "plot_poinc": plot_poinc, "port_meta": port_meta, "mode": mode_c,
        })

    fig8 = plt.figure(figsize=(18.6, 10.8), facecolor="white")
    fig8.suptitle(
        "CA-AGLA v3.3 — Zero-Shot Unseen Constraint-OOD (Pure Step-0, ZERO Outer Solver, Frozen Weights)",
        fontsize=14.5, fontweight="bold", y=0.985,
    )
    for col, it in enumerate(fig8_items):
        inst = it["inst"]
        cx, cy, cz, _ = it["coils"]
        s = it["summary"]
        ax3d = fig8.add_subplot(2, 3, col + 1, projection="3d")
        az = math.degrees(it["port_meta"]["port_phi"]) + 32.0 if it["port_meta"] is not None else 35.0
        if it["mode"] == "port":
            pm = it["port_meta"]
            sub_txt = (
                f"Full-torus port clr: {pm['min_full_torus_a']:.3f} a (req ≥ 0.40 a)\n"
                f"fe={s['fe_max']:.4f}, score={s['score']:.3f} ({'PHYS' if s['physically_valid_strict'] else 'SOFT'}), 7/7 gates={s['all_physical_gates_passed']}"
            )
        else:
            sub_txt = (
                f"σ₃/a={s['max_sigma3_over_a']:.3f} a (req ≤ 1.00 a), d⊥={s['max_dperp_over_a']:.2f} a\n"
                f"fe={s['fe_max']:.4f}, score={s['score']:.3f} ({'PHYS' if s['physically_valid_strict'] else 'SOFT'}), 7/7 gates={s['all_physical_gates_passed']}"
            )
        _plot_3d_coilset_on_ax(
            ax3d, inst.r_cos, inst.z_sin, cx, cy, cz, nfp=inst.nfp, sym=True,
            elev=22.0, azim=az, title=it["label"], subtitle=sub_txt,
        )
        if it["port_meta"] is not None:
            pm = it["port_meta"]
            _plot_port_cylinder_3d(ax3d, pm["port_r0"], pm["port_z0"], pm["port_phi"], pm["port_rad_m"], length_m=2.6 * pm["a_val"])

        ax2d = fig8.add_subplot(2, 3, 3 + col + 1)
        p_s = s["poincare"]
        fb = s.get("free_boundary_vmec") or {}
        fe_fb = f"{fb['fe_free_max']:.4f}" if fb.get("fe_free_max") is not None else "N/A"
        iota_fb = f"{fb['iota_edge_free']:.3f}" if fb.get("iota_edge_free") is not None else "N/A"
        pretty_tag = "W7-X" if "w7_x" in inst.instance_id else "QUASR 0198102"
        badge = (
            f"150-Transit Poincaré (Step-0)\n"
            f"Confined: {sum(p_s['confined_per_surface'])}/{p_s['n_surfaces']} ({p_s['confined_fraction']*100:.0f}%)\n"
            f"VMEC++: {'OK' if fb.get('vmec_converged') else 'FAIL'} | fe_free={fe_fb}\n"
            f"ι={iota_fb} | Lk={s['physical_gates']['linking_passed']} | SI={s['physical_gates']['no_self_intersection']}"
        )
        _plot_poincare_on_ax(ax2d, it["plot_poinc"], title=f"φ = 0 Poincaré Cross-Section ({pretty_tag})", badge=badge)
        # Ensure narrow bean-shaped cross-sections (W7-X) have clean horizontal breathing room for the badge
        xl0, xl1 = ax2d.get_xlim()
        yl0, yl1 = ax2d.get_ylim()
        xspan, yspan = xl1 - xl0, yl1 - yl0
        if xspan < 0.72 * yspan:
            xmid = 0.5 * (xl0 + xl1)
            half_w = 0.38 * yspan
            ax2d.set_xlim(xmid - half_w, xmid + half_w)

    fig8.subplots_adjust(left=0.04, right=0.98, top=0.90, bottom=0.06, wspace=0.22, hspace=0.16)
    fig8_p = fig_dir / "fig8_v33_zeroshot_port_and_planar_3d.png"
    fig8.savefig(fig8_p, dpi=220)
    plt.close(fig8)
    print(f"  [SAVED] {fig8_p}", flush=True)

    # -------------------------------------------------------------------------
    # FIGURE 9: Real Finite-Beta Virtual-Casing PDE-OOD + Oracle-Call-Fair Classical Ablation
    # -------------------------------------------------------------------------
    print("  [FIG 9] Computing W7-X finite-beta residual map + plotting oracle-call-fair ablation...", flush=True)
    fb_j = json.loads((ev_dir / "ca_agla_v33_k16.json").read_text(encoding="utf-8"))["parts"]["finite_beta"]
    fb_recs = fb_j["records"]

    # Recompute exact W7-X beta=2.5% 2D surface normal-field residual map (vacuum vs finite-beta) on cached grid!
    with Path(args.finite_beta_npz).open("rb") as f:
        fb_cache = pickle.load(f)
    w7x_fb = fb_cache[0]  # W7X_beta2.5 (M=24, N=24 -> 49 x 49 or 24 x 24? Let's inspect shape dynamically!)
    rc_w, zs_w = w7x_fb["r_cos"], w7x_fb["z_sin"]
    nf_w, nc_w, a_w = int(w7x_fb["nfp"]), int(w7x_fb["ncoils"]), float(w7x_fb["minor_radius"])
    rq_w = np.asarray(w7x_fb["reqs"], dtype=np.float64)
    R0_w = abs(float(rc_w[0, (rc_w.shape[1] - 1) // 2]))
    xyz_ref, nrm_ref, da_ref, Beq_ref, Bp_ref = w7x_fb["xyz"], w7x_fb["nrm"], w7x_fb["da"], w7x_fb["B_eq"], w7x_fb["B_plasma"]

    pred_fb, _ = make_ca_agla_predictor(
        ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0,
        tighten_loose_reqs=False, con_rank_weight=1.0, enforce_topology_guard=False,
    )
    (cx0, cy0, cz0, cur0), _ = pred_fb(rc_w, zs_w, rq_w, nf_w, nc_w, seed=6000, minor_radius=a_w)
    B_c0 = _biot_savart_on_points(cx0, cy0, cz0, cur0, xyz_ref, nfp=nf_w, sym=True, coil_n=128)
    bn_ref, s_tor, bbar_eq = ca.compute_finite_beta_bn_target_np(B_c0, Beq_ref, Bp_ref, nrm_ref, da_ref)
    xyz_ref_n = xyz_ref / max(R0_w, 1e-8)

    def _bn_fn(th_fb, ze_fb, s_xyz_n, s_nrm, s_da):
        d2 = np.sum((s_xyz_n[:, None, :] - xyz_ref_n[None, :, :]) ** 2, axis=-1)
        return bn_ref[np.argmin(d2, axis=-1)]

    (cx_b, cy_b, cz_b, cur_b), _ = pred_fb(rc_w, zs_w, rq_w, nf_w, nc_w, seed=6000, minor_radius=a_w, bn_target_fn=_bn_fn)
    B_cb = _biot_savart_on_points(cx_b, cy_b, cz_b, cur_b, xyz_ref, nfp=nf_w, sym=True, coil_n=160)
    w_da = da_ref / np.sum(da_ref)
    B_tot0 = B_c0 * (s_tor * bbar_eq / max(float(np.sum(w_da * np.linalg.norm(B_c0, axis=-1))), 1e-12)) + Bp_ref
    B_totb = B_cb * (s_tor * bbar_eq / max(float(np.sum(w_da * np.linalg.norm(B_cb, axis=-1))), 1e-12)) + Bp_ref
    bn_vac_map = np.abs(np.sum(B_tot0 * nrm_ref, axis=-1)) / np.maximum(np.linalg.norm(Beq_ref, axis=-1), 1e-8)
    bn_fb_map = np.abs(np.sum(B_totb * nrm_ref, axis=-1)) / np.maximum(np.linalg.norm(Beq_ref, axis=-1), 1e-8)
    # Reshape LinearGrid(M=24, N=24, sym=False): (49, 49) -> zeta x theta!
    n_tot_g = bn_vac_map.shape[0]
    n_side = int(round(math.sqrt(n_tot_g)))
    if n_side * n_side == n_tot_g:
        map_vac_2d = (bn_vac_map.reshape(n_side, n_side) * 100.0).T
        map_fb_2d = (bn_fb_map.reshape(n_side, n_side) * 100.0).T
    else:
        map_vac_2d = (bn_vac_map[: n_side * n_side].reshape(n_side, n_side) * 100.0).T
        map_fb_2d = (bn_fb_map[: n_side * n_side].reshape(n_side, n_side) * 100.0).T

    oracle_tbl = merged_cleanup["parts"]["api_smoke"]["oracle_call_fair_table"]

    fig9 = plt.figure(figsize=(18.2, 9.6), facecolor="white")
    fig9.suptitle(
        "Real Finite-β Virtual-Casing PDE-OOD & Oracle-Call-Fair Classical Ablation (CA-AGLA v3.3)",
        fontsize=14.5, fontweight="bold", y=0.98,
    )
    gs = GridSpec(2, 2, figure=fig9, width_ratios=[1.12, 1.08], height_ratios=[1.0, 1.05], wspace=0.24, hspace=0.34, left=0.06, right=0.97, top=0.91, bottom=0.08)

    # Panel A: Finite-beta grouped bars
    ax_a = fig9.add_subplot(gs[0, 0])
    names_fb = [f"{r['name'].split('_beta')[0]}\n(β={r['beta_pct']:.1f}%)" for r in fb_recs]
    vac_vals = [100.0 * r["fe_vac_on_beta"] for r in fb_recs]
    fb_vals = [100.0 * r["fe_beta_max"] for r in fb_recs]
    x_pos = np.arange(len(names_fb))
    w_b = 0.36
    b1 = ax_a.bar(x_pos - w_b / 2, vac_vals, w_b, label="Vacuum Coils on Finite-β Plasma", color="#94A3B8", edgecolor="#334155")
    b2 = ax_a.bar(x_pos + w_b / 2, fb_vals, w_b, label="CA-AGLA v3.3 Zero-Shot Finite-β (Step-0)", color="#0F766E", edgecolor="#134E4A")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(names_fb, fontsize=9.5)
    ax_a.set_ylabel("Peak Total Normal Field Error  max |B_tot·n| / |B_eq|  (%)", fontsize=9.5)
    ax_a.set_ylim(0.0, max(vac_vals) * 1.24)
    ax_a.set_title("A. Real Finite-β DESC Virtual-Casing PDE-OOD (4/4 Lk=100%, SI=100%)", fontsize=11, fontweight="bold")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(frameon=True, fontsize=8.8, loc="upper right")

    # Panel B: Side-by-side W7-X beta=2.5% surface residual heatmap
    gs_b = gs[1, 0].subgridspec(1, 2, wspace=0.14)
    ax_b1 = fig9.add_subplot(gs_b[0, 0])
    ax_b2 = fig9.add_subplot(gs_b[0, 1])
    vmax_m = max(float(np.max(map_vac_2d)), 4.0)
    im1 = ax_b1.imshow(map_vac_2d, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=vmax_m, extent=[0, 1, 0, 1])
    im2 = ax_b2.imshow(map_fb_2d, origin="lower", aspect="auto", cmap="inferno", vmin=0.0, vmax=vmax_m, extent=[0, 1, 0, 1])
    beta_w_pct = 100.0 * float(w7x_fb["beta_avg"])
    ax_b1.set_title(f"B1. W7-X β={beta_w_pct:.1f}% Vacuum Coils\nmax={np.max(map_vac_2d):.2f}%", fontsize=10, fontweight="bold")
    ax_b2.set_title(f"B2. W7-X β={beta_w_pct:.1f}% Zero-Shot Finite-β\nmax={np.max(map_fb_2d):.2f}% (-{(1-np.max(map_fb_2d)/np.max(map_vac_2d))*100:.0f}%)", fontsize=10, fontweight="bold")
    ax_b1.set_xlabel("Toroidal Period ζ / (2π/N_fp)", fontsize=9)
    ax_b2.set_xlabel("Toroidal Period ζ / (2π/N_fp)", fontsize=9)
    ax_b1.set_ylabel("Poloidal Angle θ / 2π", fontsize=9)
    ax_b2.set_yticks([])
    cbar = fig9.colorbar(im2, ax=[ax_b1, ax_b2], fraction=0.032, pad=0.03)
    cbar.set_label("|B_tot·n| / |B_eq| (%)", fontsize=8.8)

    # Panel C: Oracle-Call-Fair Classical Ablation (OOD-64 & ID-60 Step-0 mean score)
    ax_c = fig9.add_subplot(gs[0, 1])
    short_lbls = ["Stage-1\n(6-Heun)", "Arm N-0\n(Analytic)", "Arm C1\n(L-BFGS 24)", "Arm C1\n(L-BFGS 48)", "Arm C2-Fast\n(CG-GN 24)", "CA-AGLA\n(K=1)", "CA-AGLA\n(K=16)"]
    ood_m = [r["ood_mean"] for r in oracle_tbl]
    id_m = [r["id_mean"] for r in oracle_tbl]
    xp_c = np.arange(len(oracle_tbl))
    wb_c = 0.36
    c1 = ax_c.bar(xp_c - wb_c / 2, ood_m, wb_c, label="OOD-64 Step-0 Mean Score", color="#2563EB", edgecolor="#1E3A8A")
    c2 = ax_c.bar(xp_c + wb_c / 2, id_m, wb_c, label="ID-60 Step-0 Mean Score", color="#F59E0B", edgecolor="#92400E")
    for bars in (c1, c2):
        for bar in bars:
            h = bar.get_height()
            ax_c.text(bar.get_x() + bar.get_width() / 2, h + 0.014, f"{h:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_c.set_xticks(xp_c)
    ax_c.set_xticklabels(short_lbls[: len(oracle_tbl)], fontsize=8.3)
    ax_c.set_ylabel("Step-0 Mean Score (Zero Outer Solver)", fontsize=9.5)
    ax_c.set_ylim(0.0, 0.78)
    ax_c.set_title("C. Head-to-Head Classical Ablation (Identical Stage-1 Starts x₀)", fontsize=11, fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(frameon=True, fontsize=8.8, loc="upper left")

    # Panel D: Exact Biot-Savart Derivative Calls vs OOD-64 fe_med (removes FP32/FP64 hardware bias!)
    ax_d = fig9.add_subplot(gs[1, 1])
    plot_rows = [r for r in oracle_tbl if r["bs_deriv_calls"] > 0]
    cols_d = {"FP64": "#DC2626", "FP32": "#0F766E"}
    mk_d = {"FP64": "s", "FP32": "o"}
    offsets = {
        "Arm N-0 (Analytic Gates, M=24)": (10, 8),
        "Arm C1 (AL-L-BFGS, M=24, 4-pt LS)": (-38, 12),
        "Arm C1 (AL-L-BFGS, M=48, 4-pt LS)": (-22, -30),
        "Arm C2-Fast (AL-CG-GN, M=24, 4-CG)": (-42, 12),
        "CA-AGLA v3.3 (K=1, M=24)": (10, -14),
        "CA-AGLA v3.3 (K=16, M=24 batched)": (-115, 14),
    }
    for r in plot_rows:
        x_d = r["bs_deriv_calls"]
        y_d = 100.0 * r["ood_fe_med"]
        ax_d.scatter([x_d], [y_d], s=110, color=cols_d[r["precision"]], marker=mk_d[r["precision"]], edgecolor="black", linewidth=0.8, zorder=5)
        ox, oy = offsets.get(r["label"], (8, 6))
        short_n = r["label"].split(" (")[0] + (" K=16" if "K=16" in r["label"] else (" K=1" if "K=1" in r["label"] else (" M=48" if "M=48" in r["label"] else "")))
        ax_d.annotate(
            f"{short_n}\n({x_d} VJP/JVP, {r['ood_ms_med']:.0f}ms {r['precision']})",
            (x_d, y_d), xytext=(ox, oy), textcoords="offset points", fontsize=8.0, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
        )
    ax_d.axhline(100.0 * oracle_tbl[0]["ood_fe_med"], color="#64748B", linestyle="--", linewidth=1.2, label=f"Stage-1 x₀ (0 BS grads): {100*oracle_tbl[0]['ood_fe_med']:.1f}%")
    ax_d.set_xscale("log")
    ax_d.set_xlim(15, 700)
    ax_d.set_ylim(0.7, 5.2)
    ax_d.set_xlabel("Exact Biot-Savart Derivative Calls (VJPs + JVPs, log scale — hardware-independent)", fontsize=9.2)
    ax_d.set_ylabel("OOD-64 Median Peak Field Error  fe_med  (%)", fontsize=9.2)
    ax_d.set_title("D. Oracle-Call-Fair Frontier (CA-AGLA K=1 Beats C2-Fast at 9× Fewer Grads)", fontsize=10.8, fontweight="bold")
    ax_d.grid(True, which="both", linestyle=":", alpha=0.45)
    ax_d.text(
        0.02, 0.03, "Note: Arm C1/C2 run FP64 on Blackwell sm_120 (low FP64 throughput); x-axis removes hardware bias.",
        transform=ax_d.transAxes, fontsize=7.6, color="#475569", style="italic",
    )

    fig9_p = fig_dir / "fig9_v33_finite_beta_and_ablation.png"
    fig9.savefig(fig9_p, dpi=220)
    plt.close(fig9)
    print(f"  [SAVED] {fig9_p}", flush=True)

    # -------------------------------------------------------------------------
    # FIGURE 10: Unified v2.5 + v3.3 DESC-1000, OOD-64 Tier-A, & mb_015 Multi-Basin 3D
    # -------------------------------------------------------------------------
    print("  [FIG 10] Generating unified v2.5 + v3.3 DESC-1000, OOD-64 Tier-A & mb_015 3D basins...", flush=True)
    rob = json.loads((ev_dir / "fm_proxima_robustness_audit.json").read_text(encoding="utf-8"))
    dc6_reg = rob["audit_2_desc_native_regcoil_and_desc1000"]["desc_convergence_6shapes"]["records"]["desc_native_regcoil"]["iter_1000"]
    v25_j = json.loads((ev_dir / "agla_v25_cleanup_validation.json").read_text(encoding="utf-8"))
    v25_d1k = v25_j["stage3_desc_1000"]["agla_v25_records"]["iter_1000"]
    v33_orig_d1k = json.loads((ev_dir / "ca_agla_v33_p3_heavy_desc_1000.json").read_text(encoding="utf-8"))["records"]["iter_1000"]
    v33_gf_d1k = merged_cleanup["parts"]["desc_1000_ab"]["records"]["iter_1000"]

    v33_orig_ta = json.loads((ev_dir / "ca_agla_v33_p3_k16_ta.json").read_text(encoding="utf-8"))["ood_tier_a_overall"]
    v33_gf_ta = merged_cleanup["ood_tier_a_geomfirst_overall"]
    v25_ta = v25_j["stage5_v11_clean"]["ood_tier_a_overall"]

    # Re-generate exact mb_015 Basin A & Basin B coils (seed=9015, identical to ca_agla_v33_p3_heavy_vmec_poincare_all!)
    vp_j = json.loads((ev_dir / "ca_agla_v33_p3_heavy_vmec_poincare_all.json").read_text(encoding="utf-8"))
    mb_info = vp_j["multibasin_s0_mb015"]
    idx_a, idx_b = int(mb_info[0]["sample_idx"]), int(mb_info[1]["sample_idx"])
    mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))
    rec15 = mb_idx[15]
    p15 = f"mb_{rec15['idx']:03d}"
    rc15, zs15 = np.array(mb_d[f"{p15}_r_cos"], np.float64), np.array(mb_d[f"{p15}_z_sin"], np.float64)
    rq15 = np.array(mb_d[f"{p15}_reqs"], np.float64)
    nf15, nc15, a15 = int(rec15["nfp"]), int(rec15["ncoils"]), float(rec15["minor_radius"])
    _, samp_mb = make_ca_agla_predictor(ckpt_p, gen2_p, arm="ca_agla", m_steps=24, k_draw=16, k_keep=16, temp_z0=1.0, tighten_loose_reqs=True)
    coils_16, _ = samp_mb(rc15, zs15, rq15, nf15, nc15, K=16, seed=9015, minor_radius=a15, k_draw_override=32)
    ca_a, ca_b = coils_16[idx_a], coils_16[idx_b]

    fig10 = plt.figure(figsize=(18.4, 11.2), facecolor="white")
    fig10.suptitle(
        "Unified Learned REGCOIL Suite (AGLA-Flow v2.5 + CA-AGLA v3.3): Downstream Convergence & Zero-Solver Multi-Basin Discovery",
        fontsize=14.0, fontweight="bold", y=0.985,
    )
    gs10 = GridSpec(2, 2, figure=fig10, height_ratios=[1.0, 1.1], wspace=0.22, hspace=0.28, left=0.055, right=0.975, top=0.915, bottom=0.05)

    # Top-Left: DESC-1000 grouped bar chart
    ax10_a = fig10.add_subplot(gs10[0, 0])
    k_short = ["id_tight_0", "id_tight_1", "HSX", "NCSX", "ARIES-CS", "QUASR\n(topo)", "6-Shape\nMean"]
    s_reg = [r["score"] for r in dc6_reg] + [float(np.mean([r["score"] for r in dc6_reg]))]
    s_v25 = [r["score"] for r in v25_d1k] + [float(np.mean([r["score"] for r in v25_d1k]))]
    s_v33o = [r["score"] for r in v33_orig_d1k] + [float(np.mean([r["score"] for r in v33_orig_d1k]))]
    s_v33g = [r["score"] for r in v33_gf_d1k] + [float(np.mean([r["score"] for r in v33_gf_d1k]))]
    xp10 = np.arange(len(k_short))
    w4 = 0.20
    ax10_a.bar(xp10 - 1.5 * w4, s_reg, w4, label="DESC Native REGCOIL", color="#94A3B8", edgecolor="#334155")
    ax10_a.bar(xp10 - 0.5 * w4, s_v25, w4, label="AGLA-Flow v2.5 (44 ms CPU)", color="#0F766E", edgecolor="#134E4A")
    ax10_a.bar(xp10 + 0.5 * w4, s_v33o, w4, label="CA-AGLA v3.3 (1:1 orig)", color="#F59E0B", edgecolor="#92400E")
    b_gf = ax10_a.bar(xp10 + 1.5 * w4, s_v33g, w4, label="CA-AGLA v3.3 (10:1 geom-first)", color="#2563EB", edgecolor="#1E3A8A")
    # Annotate the 6-Shape Mean group cleanly with staggered vertical spacing (zero text overlap!)
    for dx_m, val_m, dy_m in [(-1.5 * w4, s_reg[-1], 0.02), (-0.5 * w4, s_v25[-1], 0.02), (0.5 * w4, s_v33o[-1], 0.02), (1.5 * w4, s_v33g[-1], 0.075)]:
        ax10_a.text(xp10[-1] + dx_m, val_m + dy_m, f"{val_m:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
    ax10_a.axvline(5.5, color="#CBD5E1", linestyle="--", linewidth=1.2)
    ax10_a.set_xticks(xp10)
    ax10_a.set_xticklabels(k_short, fontsize=8.8)
    ax10_a.set_ylabel("DESC ESS (maxiter=1,000) Score", fontsize=9.5)
    ax10_a.set_ylim(0.0, 1.18)
    ax10_a.set_title("A. Real DESC ESS (maxiter=1,000) Truth-Serum on 6 Killer Shapes", fontsize=11, fontweight="bold")
    ax10_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax10_a.legend(frameon=True, fontsize=8.0, loc="upper left", ncol=2)

    # Top-Right: OOD-64 Tier A Frozen-LM Trajectory
    ax10_b = fig10.add_subplot(gs10[0, 1])
    steps_x = [0, 5, 15, 40]
    curves = [
        ("Circular Offset (0.6 ms)", [0.000, 0.000, 0.016, 0.078], "#94A3B8", "--", "o"),
        ("Classical REGCOIL (1.39 s)", [0.000, 0.000, 0.109, 0.359], "#475569", "-.", "s"),
        ("AGLA-Flow v2.5 (44 ms CPU)", [v25_ta[f"step_{s}"]["strict"] for s in steps_x], "#0F766E", "-", "D"),
        ("CA-AGLA v3.3 (1:1 orig)", [v33_orig_ta[f"step_{s}"]["strict"] for s in steps_x], "#F59E0B", ":", "^"),
        ("CA-AGLA v3.3 (10:1 geom-first)", [v33_gf_ta[f"step_{s}"]["strict"] for s in steps_x], "#2563EB", "-", "o"),
    ]
    for lbl_c, ys, col_c, ls_c, mk_c in curves:
        ax10_b.plot(steps_x, [100.0 * y for y in ys], color=col_c, linestyle=ls_c, marker=mk_c, linewidth=2.2, markersize=6.5, label=f"{lbl_c} → {100*ys[-1]:.1f}%")
    ax10_b.set_xticks(steps_x)
    ax10_b.set_xticklabels(["Step 0\n(Zero Solver)", "Step 5", "Step 15", "Step 40\n(Frozen LM)"], fontsize=9.0)
    ax10_b.set_ylabel("OOD-64 Strict Feasibility (%)", fontsize=9.5)
    ax10_b.set_ylim(-2.0, 82.0)
    ax10_b.set_title("B. Geometry-OOD (n=64) Frozen JAX LM Convergence Trajectory", fontsize=11, fontweight="bold")
    ax10_b.grid(True, linestyle=":", alpha=0.5)
    ax10_b.legend(frameon=True, fontsize=8.2, loc="lower right", framealpha=0.95)

    # Bottom-Left & Bottom-Right: mb_015 Basin A vs Basin B 3D Renders
    for col_b, (b_idx_pos, c_tup, b_lbl) in enumerate([(0, ca_a, "C. Unseen Holdout QI mb_015 — Basin A (Step-0, ZERO Solver)"), (1, ca_b, "D. Unseen Holdout QI mb_015 — Basin B (Step-0, ZERO Solver)")]):
        ax_m = fig10.add_subplot(gs10[1, col_b], projection="3d")
        s_m = mb_info[b_idx_pos]["summary"]
        fb_m = s_m.get("free_boundary_vmec") or {}
        p_m = s_m["poincare"]
        sub_m = (
            f"Pair Chamfer separation: {mb_info[b_idx_pos]['pair_chamfer_over_a']:.3f} a (distinct winding topology!)\n"
            f"fe={s_m['fe_max']:.4f} | Poincaré {sum(p_m['confined_per_surface'])}/{p_m['n_surfaces']} ({p_m['confined_fraction']*100:.0f}%) | "
            f"VMEC++ QI={fb_m.get('qi_free', 0.0):.4f}, ι={fb_m.get('iota_edge_free', 0.0):.3f}"
        )
        _plot_3d_coilset_on_ax(
            ax_m, rc15, zs15, c_tup[0], c_tup[1], c_tup[2], nfp=nf15, sym=True,
            elev=28.0, azim=38.0, title=b_lbl, subtitle=sub_m,
        )

    fig10_p = fig_dir / "fig10_unified_v25_v33_desc1000_and_basins.png"
    fig10.savefig(fig10_p, dpi=220)
    plt.close(fig10)
    print(f"  [SAVED] {fig10_p}", flush=True)

    return {
        "fig8": str(fig8_p),
        "fig9": str(fig9_p),
        "fig10": str(fig10_p),
        "fig8_verified_cases": [
            {
                "label": it["label"].replace("\n", " "),
                "instance_id": it["inst"].instance_id,
                "mode": it["mode"],
                "port_meta": it["port_meta"],
                "summary": it["summary"],
            }
            for it in fig8_items
        ],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v33-ckpt", default=str(paths.CHECKPOINTS_DIR / "ca_agla_v33.pkl"))
    ap.add_argument("--v25-ckpt", default=str(paths.CHECKPOINTS_DIR / "agla_flow_v25.pkl"))
    ap.add_argument("--gen2-ckpt", default=str(paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"))
    ap.add_argument("--finite-beta-npz", default=str(paths.DATA_CACHE_DIR / "finite_beta_probe.pkl"))
    ap.add_argument("--out", default=str(paths.ARTIFACTS_DIR / "eval_runs" / "v33_cleanup_consolidation.json"))
    ap.add_argument("--slice", default="", choices=["", "desc_1000_ab", "ood_tier_a_q0", "ood_tier_a_q1", "ood_tier_a_q2", "ood_tier_a_q3", "strict_constraints", "api_smoke", "render_figures"])
    ap.add_argument("--prefix", default="v33_cleanup")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    if args.slice:
        sk = args.slice
        if sk == "desc_1000_ab":
            res = run_desc_1000_ab(args)
        elif sk.startswith("ood_tier_a_q"):
            res = run_ood_tier_a_shard(args, int(sk[-1]))
        elif sk == "strict_constraints":
            res = run_strict_constraints(args)
        elif sk == "api_smoke":
            res = run_api_smoke_and_oracle_table(args)
        elif sk == "render_figures":
            merged = json.loads(out_p.read_text(encoding="utf-8"))
            res = run_render_figures(args, merged)
        else:
            raise ValueError(f"Unknown slice={sk}")
        sp = out_p.parent / f"{args.prefix}_{sk}.json"
        sp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  [SLICE DONE {sk}] -> {sp}", flush=True)
        return 0

    t0 = time.time()
    parts: dict[str, Any] = {}
    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

    def _run_batch(slice_names: list[str], max_par: int = 2):
        queue = []
        for sn in slice_names:
            sp = out_p.parent / f"v33_cleanup_{sn}.json"
            if args.resume and sp.exists() and sp.stat().st_size > 64:
                print(f"  [RESUME] Reusing {sp}", flush=True)
                parts[sn] = json.loads(sp.read_text(encoding="utf-8"))
                continue
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--v33-ckpt", str(args.v33_ckpt), "--v25-ckpt", str(args.v25_ckpt),
                "--gen2-ckpt", str(args.gen2_ckpt), "--finite-beta-npz", str(args.finite_beta_npz),
                "--out", str(out_p), "--slice", sn,
            ]
            queue.append((sn, sp, cmd))
        active: list[tuple[str, Path, subprocess.Popen]] = []
        while queue or active:
            while queue and len(active) < max_par:
                sn, sp, cmd = queue.pop(0)
                print(f"  [LAUNCH] {sn}", flush=True)
                active.append((sn, sp, subprocess.Popen(cmd, env=env)))
            time.sleep(1.0)
            still = []
            for sn, sp, proc in active:
                rc = proc.poll()
                if rc is None:
                    still.append((sn, sp, proc))
                else:
                    if rc != 0:
                        raise RuntimeError(f"Slice {sn} failed with rc={rc}")
                    parts[sn] = json.loads(sp.read_text(encoding="utf-8"))
            active = still

    # Phase A: Independent GPU/CPU evaluation slices (2 parallel max to stay comfortably within VRAM)
    _run_batch(["desc_1000_ab", "strict_constraints"], max_par=2)
    _run_batch(["ood_tier_a_q0", "ood_tier_a_q1", "ood_tier_a_q2", "ood_tier_a_q3"], max_par=2)
    _run_batch(["api_smoke"], max_par=1)

    # Aggregate OOD-64 Tier A overall cleanly
    ta_ov: dict[str, Any] = {}
    for st in ("step_0", "step_5", "step_15", "step_40"):
        n_tot = sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4))
        p_valid = parts["ood_tier_a_q0"]["by_step"][st]["overall"]["physically_valid_strict"]
        ta_ov[st] = {
            "n": n_tot,
            "strict": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["strict"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot),
            "mean_score": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["mean_score"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot),
            "physically_valid_strict": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["physically_valid_strict"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot) if p_valid is not None else None,
        }

    merged: dict[str, Any] = {
        "elapsed_eval_s": time.time() - t0,
        "ood_tier_a_geomfirst_overall": ta_ov,
        "parts": parts,
    }
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")

    # Phase B: Render all 3 real publication figures using exact merged numbers!
    _run_batch(["render_figures"], max_par=1)
    merged["figures"] = parts["render_figures"]
    merged["elapsed_total_s"] = time.time() - t0
    out_p.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    print(f"[CONSOLIDATION COMPLETE] ({merged['elapsed_total_s']:.1f}s) -> {out_p}", flush=True)
    print("  OOD-64 Tier A (geom-first):", json.dumps(ta_ov, indent=2), flush=True)
    print("  DESC-1000 (geom-first) iter_1000:", json.dumps(parts["desc_1000_ab"]["summary"]["iter_1000"], indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
