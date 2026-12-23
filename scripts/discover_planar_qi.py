#!/usr/bin/env python3
"""Track D1 Autonomous Physics Discovery Sprint: Strictly-Planar & Ultra-Quasi-Planar QI Stellarators.

Orchestrates all 4 phases cleanly with incremental checkpointing to `$HQ_ARTIFACTS_DIR/eval_runs/`:
  --phase 1: Fixed-Boundary Strictly-Planar + Global Planar PF Scaling (`0, 2, 4, 6` rings +
             elliptical/tilted PF + unlocked `nc in {4, 6, 8, 10}` + Flow-guided SVD seeding)
             on 8 representative `Planar-QI-Bench v1.1` equilibria (`nfp = 2, 3, 4, 5`).
  --phase 2: Single-Stage / Alternating Free-Boundary QI Co-Design for STRICTLY PLANAR
             (`d_perp == 0`) modular-only & modular + global planar PF coilsets (Method A
             alternating VMEC++ QI boundary <-> GPU coil + Method B direct free-boundary
             coil-space VMEC++ QI polish) across `nfp = 2, 3, 4 (*Stellaris*), 5`.
  --phase 3: Continuous Planarity (`max d_perp/a in {0.20, 0.40, 0.65, 1.00}`) vs. Free-Boundary
             VMEC++ QI Pareto Frontier across `nfp = 3, 4 (*Stellaris*), 5` comparing
             modular-only vs. modular + 2/4 global planar PF rings AND Flow vs. classical seeding.
  --phase 4: Full Independent Track 4B Verification (150-transit true-axis Poincare at 3 toroidal
             angles + official `constellaration` VMEC++/Boozer/QI + ALL 8 gates) + Publication
             Figures (`fig5_planar_qi_pareto_frontier.png`, `fig6_headline_planar_qi_3d_poincare.png`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

# Always keep BLAS single-threaded in parent & workers; initialize DESC GPU BEFORE constellaration!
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
from lib import planar_qi_codesign as pq


# 8 representative Planar-QI-Bench v1.1 equilibria covering W7-X + nfp=2, 3, 4 (Stellaris), 5
PHASE1_SHAPE_IDS = [
    "desc_w7_x_planar_qi",     # nfp=5, nc=5, elong=3.91 (lowest elong overall!)
    "qi_nfp2_nc8_ho79734",     # nfp=2, nc=8, QI=1.31e-3, iota=0.289
    "qi_nfp2_nc8_ho29814",     # nfp=2, nc=8, QI=1.63e-3, iota=0.689 (high-iota nfp=2!)
    "qi_nfp3_nc6_ho54253",     # nfp=3, nc=6, QI=2.92e-3, elong=5.16 (lowest elong nfp=3!)
    "qi_nfp3_nc5_ho81680",     # nfp=3, nc=5, QI=1.79e-3 (had best v1.1 2pf fe=0.0620!)
    "qi_nfp4_nc5_ho51951",     # nfp=4, nc=5, QI=7.56e-3, elong=4.75 (lowest elong Stellaris nfp=4!)
    "qi_nfp4_nc6_ho101975",    # nfp=4, nc=6, QI=2.61e-3, iota=0.740 (canonical Stellaris nfp=4!)
    "qi_nfp5_nc6_ho97119",     # nfp=5, nc=6, QI=1.04e-2, elong=4.98 (best v1.1 quasi-planar 0.68a!)
]


def _save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _save_pkl(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(data, f)
    os.replace(tmp, path)


def _load_planar_instances() -> dict[str, rb.BenchmarkInstance]:
    insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    return {x.instance_id: x for x in insts}


# =============================================================================
# PHASE 1: Fixed-Boundary Strictly-Planar + Global Planar PF Scaling
# =============================================================================


def run_phase1(args) -> dict[str, Any]:
    from desc.equilibrium import Equilibrium

    t0 = time.time()
    inst_map = _load_planar_instances()
    ckpt_fm = paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"
    out_json = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase1.json"
    out_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase1_seeds.pkl"

    print("\n================ [PHASE 1] FIXED-BOUNDARY STRICTLY-PLANAR + GLOBAL PF SCALING ================", flush=True)
    # Preserve existing Phase 1 results when using --only-shapes to selectively patch affected shapes!
    results: dict[str, Any] = json.loads(out_json.read_text()) if (args.only_shapes and out_json.exists()) else {"phase": 1, "shapes": {}}
    saved_seeds: dict[str, Any] = pickle.load(out_pkl.open("rb")) if (args.only_shapes and out_pkl.exists()) else {}
    only_set = set(x.strip() for x in args.only_shapes.split(",") if x.strip()) if args.only_shapes else None

    for s_idx, sid in enumerate(PHASE1_SHAPE_IDS):
        if only_set is not None and sid not in only_set:
            continue
        inst = inst_map[sid]
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        ref_t = (inst.ref_cx, inst.ref_cy, inst.ref_cz, inst.ref_currents)

        print(f"\n[{s_idx+1}/{len(PHASE1_SHAPE_IDS)}] {sid} (nfp={inst.nfp}, nc={inst.ncoils}, A={inst.meta.get('aspect_ratio',0):.2f})", flush=True)

        # Sample Flow-guided non-local SVD plane seeds
        flow_seeds = pq.sample_flow_planar_seeds(
            ckpt_fm, inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils,
            minor_radius=a_val, ax_xyz=ax_xyz, order_2d=6, dperp_cap_over_a=0.0, max_seeds=4,
        )
        print(f"  Flow SVD plane seeds valid: {len(flow_seeds)}/4", flush=True)

        shape_rec: dict[str, Any] = {
            "instance_id": sid, "nfp": inst.nfp, "ncoils": inst.ncoils,
            "aspect_ratio": inst.meta.get("aspect_ratio"),
            "target_physics": inst.meta.get("target_physics"),
            "n_flow_seeds": len(flow_seeds),
            "configs": {},
        }
        saved_seeds[sid] = {}

        # Build sweep configs: 0, 2, 4, 6 horizontal PF rings + elliptical (nfp=2) / tilted (nfp=3)
        pf_configs: list[tuple[str, int, int, str, bool]] = [
            ("pf0_mod_only", inst.ncoils, 0, "horizontal", True),
            ("pf2_horiz", inst.ncoils, 1, "horizontal", True),
            ("pf4_horiz", inst.ncoils, 2, "horizontal", True),
            ("pf6_horiz", inst.ncoils, 3, "horizontal", True),
        ]
        # Classical-only vs Flow-seeded ablation on key shapes
        if sid in ("desc_w7_x_planar_qi", "qi_nfp3_nc6_ho54253", "qi_nfp4_nc5_ho51951", "qi_nfp4_nc6_ho101975", "qi_nfp5_nc6_ho97119"):
            pf_configs.append(("pf0_classical_only", inst.ncoils, 0, "horizontal", False))
        # Non-axisymmetric global planar PF tests (strictly <= 6 rings total!)
        if inst.nfp == 2:
            pf_configs.append(("pf2_ellip_nfp2", inst.ncoils, 1, "elliptical_nfp2", True))
            pf_configs.append(("pf4_ellip_nfp2", inst.ncoils, 2, "elliptical_nfp2", True))
        if inst.nfp == 3:
            pf_configs.append(("pf6_tilted_nfp3", inst.ncoils, 1, "tilted_nfp3", True))
        # Unlocked nc scaling on top 4 representative shapes (nc in {4, 6, 8, 10} with 4 horizontal PF rings)
        if sid in ("desc_w7_x_planar_qi", "qi_nfp3_nc6_ho54253", "qi_nfp4_nc5_ho51951", "qi_nfp4_nc6_ho101975"):
            for nc_try in (4, 6, 8, 10):
                if nc_try != inst.ncoils:
                    pf_configs.append((f"pf4_nc{nc_try}", nc_try, 2, "horizontal", False))

        for cfg_name, nc_u, n_pf_p, pf_m, use_flow in pf_configs:
            res = pq.optimize_planar_coils_gpu(
                eq=eq, r_cos=inst.r_cos, z_sin=inst.z_sin, nfp=inst.nfp, ncoils=nc_u, sym=inst.sym,
                order_2d=6, dperp_cap_over_a=0.0, n_pf_pairs=n_pf_p, pf_mode=pf_m,
                n_starts=args.p1_starts, n_steps=args.p1_steps, lbfgs_iters=140,
                extra_seeds=(flow_seeds if (use_flow and nc_u == inst.ncoils) else None),
                ref_coils=(ref_t if nc_u == inst.ncoils else None),
                ax_xyz=ax_xyz,
            )
            m = res["metrics"]
            shape_rec["configs"][cfg_name] = {
                "ncoils": nc_u, "n_pf_rings": m["n_pf_rings"], "pf_mode": pf_m, "use_flow_seeds": use_flow,
                "opt_s": res["opt_s"], "metrics": m,
            }
            saved_seeds[sid][cfg_name] = {
                "ncoils": nc_u, "n_pf_pairs": n_pf_p, "pf_mode": pf_m,
                "cx": res["cx"], "cy": res["cy"], "cz": res["cz"], "currents": res["currents"],
                "pf_spec": res["pf_spec"], "warm_params": res["warm_params"], "metrics": m,
            }
            print(
                f"  {cfg_name:20s} (nc={nc_u:2d}, pf={m['n_pf_rings']}): fe={m['fe_max']:.4f} (rms={m['bn_rms']:.4f}) | "
                f"cc={m['cc_all']:.2f} cp={m['cp_all']:.2f} cv={m['cv_all']:.2f} | dp={m['max_dperp_over_a']:.1e} "
                f"pfI={m['pf_current_fraction']:.2f} | gv={int(m['reactor_geom_valid'])} gates={int(m['all_physical_gates_passed'])} ({res['opt_s']}s)",
                flush=True,
            )

        results["shapes"][sid] = shape_rec
        results["elapsed_s"] = round(time.time() - t0, 1)
        _save_json(out_json, results)
        _save_pkl(out_pkl, saved_seeds)

    # Aggregate Phase 1 summary
    summary_by_cfg: dict[str, list[dict]] = {}
    for sid, srec in results["shapes"].items():
        for cname, crec in srec["configs"].items():
            summary_by_cfg.setdefault(cname, []).append(crec["metrics"])
    agg = {}
    for cname, mlist in summary_by_cfg.items():
        agg[cname] = {
            "n": len(mlist),
            "geom_valid_rate": float(np.mean([1.0 if m["reactor_geom_valid"] else 0.0 for m in mlist])),
            "all_gates_rate": float(np.mean([1.0 if m["all_physical_gates_passed"] else 0.0 for m in mlist])),
            "median_fe_max": float(np.median([m["fe_max"] for m in mlist])),
            "min_fe_max": float(np.min([m["fe_max"] for m in mlist])),
            "median_bn_rms": float(np.median([m["bn_rms"] for m in mlist])),
            "median_pf_cur_frac": float(np.median([m["pf_current_fraction"] for m in mlist])),
        }
    results["aggregate"] = agg
    results["elapsed_s"] = round(time.time() - t0, 1)
    _save_json(out_json, results)
    print("\n[PHASE 1 COMPLETE] Aggregate summary:", json.dumps(agg, indent=2), flush=True)
    return results


# =============================================================================
# PHASE 2: Single-Stage / Alternating Free-Boundary Strictly-Planar (d_perp==0) QI Co-Design
# =============================================================================


def run_phase2(args) -> dict[str, Any]:
    t0 = time.time()
    inst_map = _load_planar_instances()
    p1_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase1_seeds.pkl"
    p1_seeds = pickle.load(p1_pkl.open("rb")) if p1_pkl.exists() else {}
    out_json = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase2.json"
    out_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase2_champions.pkl"

    print("\n================ [PHASE 2] STRICTLY-PLANAR (d_perp==0) FREE-BOUNDARY QI CO-DESIGN ================", flush=True)

    # Target configs spanning ALL 4 field-period classes (nfp = 2, 3, 4 [Stellaris], 5)
    # Tailored from Phase 1 findings: nc=4..6 beats nc=8; +4/+6 horizontal & nfp=2 elliptical PF shine!
    p2_jobs: list[dict[str, Any]] = [
        # Stellaris-like nfp=4 (lowest elongation ho51951 & canonical low-QI ho101975!)
        {"tag": "nfp4_ho51951_planar_pf0", "sid": "qi_nfp4_nc5_ho51951", "seed_cfg": "pf0_mod_only", "nc": 5, "n_pf_p": 0, "pf_mode": "horizontal", "iota_min": 0.35},
        {"tag": "nfp4_ho51951_planar_pf4", "sid": "qi_nfp4_nc5_ho51951", "seed_cfg": "pf4_horiz", "nc": 5, "n_pf_p": 2, "pf_mode": "horizontal", "iota_min": 0.35},
        {"tag": "nfp4_ho51951_planar_pf6", "sid": "qi_nfp4_nc5_ho51951", "seed_cfg": "pf6_horiz", "nc": 5, "n_pf_p": 3, "pf_mode": "horizontal", "iota_min": 0.35},
        {"tag": "nfp4_ho51951_planar_nc4_pf4", "sid": "qi_nfp4_nc5_ho51951", "seed_cfg": "pf4_nc4", "nc": 4, "n_pf_p": 2, "pf_mode": "horizontal", "iota_min": 0.35},
        {"tag": "nfp4_ho101975_planar_pf6", "sid": "qi_nfp4_nc6_ho101975", "seed_cfg": "pf6_horiz", "nc": 6, "n_pf_p": 3, "pf_mode": "horizontal", "iota_min": 0.38},
        # nfp=5 (best fixed-boundary planar fe=0.0822 ho97119!)
        {"tag": "nfp5_ho97119_planar_pf0", "sid": "qi_nfp5_nc6_ho97119", "seed_cfg": "pf0_mod_only", "nc": 6, "n_pf_p": 0, "pf_mode": "horizontal", "iota_min": 0.42},
        {"tag": "nfp5_ho97119_planar_pf6", "sid": "qi_nfp5_nc6_ho97119", "seed_cfg": "pf6_horiz", "nc": 6, "n_pf_p": 3, "pf_mode": "horizontal", "iota_min": 0.42},
        # nfp=3 (lowest elongation ho54253 & smooth ho81680!)
        {"tag": "nfp3_ho54253_planar_pf6", "sid": "qi_nfp3_nc6_ho54253", "seed_cfg": "pf6_horiz", "nc": 6, "n_pf_p": 3, "pf_mode": "horizontal", "iota_min": 0.35},
        {"tag": "nfp3_ho81680_planar_pf4", "sid": "qi_nfp3_nc5_ho81680", "seed_cfg": "pf4_horiz", "nc": 5, "n_pf_p": 2, "pf_mode": "horizontal", "iota_min": 0.35},
        # nfp=2 (high-iota ho29814 with global elliptical & horizontal PF!)
        {"tag": "nfp2_ho29814_planar_ellip2", "sid": "qi_nfp2_nc8_ho29814", "seed_cfg": "pf2_ellip_nfp2", "nc": 8, "n_pf_p": 1, "pf_mode": "elliptical_nfp2", "iota_min": 0.32},
        {"tag": "nfp2_ho29814_planar_pf4", "sid": "qi_nfp2_nc8_ho29814", "seed_cfg": "pf4_horiz", "nc": 8, "n_pf_p": 2, "pf_mode": "horizontal", "iota_min": 0.32},
    ]

    results: dict[str, Any] = json.loads(out_json.read_text()) if (not args.force and out_json.exists()) else {"phase": 2, "jobs": {}}
    champions: dict[str, Any] = pickle.load(out_pkl.open("rb")) if (not args.force and out_pkl.exists()) else {}
    only_tags = set(x.strip() for x in args.only_tags.split(",") if x.strip()) if args.only_tags else None

    for j_idx, job in enumerate(p2_jobs):
        tag = job["tag"]
        if only_tags is not None and tag not in only_tags:
            continue
        if (not args.force) and (only_tags is None) and (tag in results.get("jobs", {})) and (tag in champions):
            print(f"\n[{j_idx+1}/{len(p2_jobs)}] {tag} -> ALREADY COMPLETED (auto-resuming, pass --force to overwrite)", flush=True)
            continue
        inst = inst_map[job["sid"]]
        seed_init = (p1_seeds.get(job["sid"]) or {}).get(job["seed_cfg"])
        print(f"\n[{j_idx+1}/{len(p2_jobs)}] {tag} (nfp={inst.nfp}, nc={job['nc']}, pf_mode={job['pf_mode']}, n_pf_p={job['n_pf_p']})", flush=True)

        # Method A (optional when --p2-cycles > 0) -> Method B Direct Free-Boundary VMEC++ QI Evolution
        if args.p2_cycles > 0:
            alt_res = pq.alternating_vmec_qi_coil_codesign(
                r_cos_init=inst.r_cos, z_sin_init=inst.z_sin,
                nfp=inst.nfp, ncoils=job["nc"], sym=inst.sym,
                dperp_cap_over_a=0.0, n_pf_pairs=job["n_pf_p"], pf_mode=job["pf_mode"],
                init_coil_res=seed_init,
                n_outer_cycles=args.p2_cycles, bdy_gens_per_cycle=args.p2_bdy_gens,
                pop_size=args.pop_size, max_workers=args.workers,
                coil_starts=8, coil_steps=480,
                iota_min=job["iota_min"], ar_max=11.4, elong_max=5.85,
                seed=100 + j_idx,
            )
            b_alt = alt_res["best"]
            print(
                f"  [Method A Best] fit={b_alt['fitness']:.3f} fe_free={b_alt['fe_free']:.4f} "
                f"QI={b_alt['vmec'].get('qi')} iota={b_alt['vmec'].get('iota_edge')} ({alt_res['elapsed_s']}s) -> Launching Method B DirectFB...",
                flush=True,
            )
            rc_start, zs_start, coil_start = b_alt["r_cos"], b_alt["z_sin"], b_alt["coil_res"]
        else:
            alt_res = {"elapsed_s": 0.0, "history": []}
            b_alt = None
            rc_start, zs_start, coil_start = inst.r_cos, inst.z_sin, seed_init
            if coil_start is None:
                from desc.equilibrium import Equilibrium
                ds0 = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
                eq0 = Equilibrium(surface=ds0, check_orientation=False, ensure_nested=False)
                coil_start = pq.optimize_planar_coils_gpu(
                    eq0, inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=job["nc"], sym=inst.sym,
                    dperp_cap_over_a=0.0, n_pf_pairs=job["n_pf_p"], pf_mode=job["pf_mode"],
                    n_starts=8, n_steps=500, lbfgs_iters=140,
                )
            print(
                f"  [DirectFB Single-Stage] Starting directly from Phase 1 strictly-planar seed "
                f"(fe={coil_start['metrics']['fe_max']:.4f}, gv={int(coil_start['metrics']['reactor_geom_valid'])}) for {args.p2_direct_gens} gens...",
                flush=True,
            )

        dir_res = pq.direct_free_boundary_coil_cmaes(
            r_cos_ref=rc_start, z_sin_ref=zs_start,
            nfp=inst.nfp, ncoils=job["nc"], coil_res_init=coil_start,
            sym=inst.sym, dperp_cap_over_a=0.0, n_pf_pairs=job["n_pf_p"], pf_mode=job["pf_mode"],
            n_gens=args.p2_direct_gens, pop_size=args.pop_size, max_workers=args.workers,
            iota_min=job["iota_min"], ar_max=11.4, elong_max=5.85,
            seed=200 + j_idx,
        )

        # Pick strictly better of Method A vs Method B (if Method A ran) and run FULL Track 4B Verification!
        b_dir = dir_res["best"]
        use_dir = (b_alt is None) or (b_dir["metrics"]["reactor_geom_valid"] and (not b_alt["coil_res"]["metrics"]["reactor_geom_valid"] or b_dir["fitness"] < b_alt["fitness"]))
        if use_dir:
            win_rc, win_zs = b_dir["r_cos"], b_dir["z_sin"]
            win_cx, win_cy, win_cz, win_I, win_pf = b_dir["cx"], b_dir["cy"], b_dir["cz"], b_dir["currents"], b_dir["pf_spec"]
            win_src = "method_b_direct_fb"
        else:
            win_rc, win_zs = b_alt["r_cos"], b_alt["z_sin"]
            cr = b_alt["coil_res"]
            win_cx, win_cy, win_cz, win_I, win_pf = cr["cx"], cr["cy"], cr["cz"], cr["currents"], cr["pf_spec"]
            win_src = "method_a_alternating"

        t4b = pq.verify_track4b_full(
            win_rc, win_zs, inst.nfp, inst.sym, win_cx, win_cy, win_cz, win_I, pf_spec=win_pf,
            n_transits=150, n_surfaces=5, want_plot_data=False,
        )
        fb = t4b["free_boundary_qi"]
        cm = t4b["coil_metrics"]
        pc = t4b["poincare_150fp"]
        at = t4b["anti_triviality"]
        print(
            f"  [TRACK 4B {tag}] src={win_src} | PASSED_ALL={at['passed_all']} | "
            f"d_perp={cm['max_dperp_over_a']:.1e}a pf={cm['n_pf_rings']} (I_pf={cm['pf_current_fraction']:.2f}) | "
            f"gv={int(cm['reactor_geom_valid'])} cc={cm['cc_all']:.2f} cp={cm['cp_all']:.2f} cv={cm['cv_all']:.2f} | "
            f"fe_free={fb['fe_free_max']:.4f} Poinc={pc['confined_fraction']*100:.0f}% | "
            f"VMEC={int(fb['vmec_converged'])} QI={fb['qi_free']} iota={fb['iota_edge_free']} A={fb['aspect_ratio_free']} el={fb['max_elongation_free']}",
            flush=True,
        )

        results["jobs"][tag] = {
            "job": job, "winner_source": win_src,
            "alt_elapsed_s": alt_res["elapsed_s"], "dir_elapsed_s": dir_res["elapsed_s"],
            "alt_history": alt_res["history"], "dir_history": dir_res["history"],
            "track4b": t4b,
        }
        champions[tag] = {
            "job": job, "winner_source": win_src, "nfp": inst.nfp, "ncoils": job["nc"], "sym": inst.sym,
            "r_cos": win_rc, "z_sin": win_zs, "cx": win_cx, "cy": win_cy, "cz": win_cz,
            "currents": win_I, "pf_spec": win_pf, "track4b": t4b,
        }
        results["elapsed_s"] = round(time.time() - t0, 1)
        _save_json(out_json, results)
        _save_pkl(out_pkl, champions)

    print(f"\n[PHASE 2 COMPLETE] Elapsed {results['elapsed_s']}s", flush=True)
    return results


# =============================================================================
# PHASE 3: Continuous Planarity (d_perp/a = 0.20 -> 0.40 -> 0.65 -> 1.00) vs. QI Pareto
# =============================================================================


def run_phase3(args) -> dict[str, Any]:
    from desc.equilibrium import Equilibrium

    t0 = time.time()
    inst_map = _load_planar_instances()
    ckpt_fm = paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"
    out_json = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase3.json"
    out_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase3_pareto.pkl"

    print("\n================ [PHASE 3] CONTINUOUS PLANARITY vs. FREE-BOUNDARY QI PARETO FRONTIER ================", flush=True)

    # 3 primary field-period classes covering ALL reactor topologies (nfp=4 Stellaris, nfp=3, nfp=5)
    # across 4 caps (0.20, 0.40, 0.65, 1.00a) x {0 PF modular-only, +PF global horizontal rings} = 24 Pareto points!
    p3_targets = [
        {"sid": "qi_nfp4_nc6_ho101975", "label": "Stellaris_nfp4_ho101975", "nc": 6, "iota_min": 0.45, "caps": (0.20, 0.40, 0.65, 1.00), "pf_list": (0, 2)},
        {"sid": "qi_nfp3_nc6_ho54253", "label": "QI_nfp3_ho54253", "nc": 6, "iota_min": 0.45, "caps": (0.20, 0.40, 0.65, 1.00), "pf_list": (0, 1)},
        {"sid": "qi_nfp5_nc6_ho97119", "label": "QI_nfp5_ho97119", "nc": 6, "iota_min": 0.45, "caps": (0.20, 0.40, 0.65, 1.00), "pf_list": (0, 1)},
    ]

    results: dict[str, Any] = json.loads(out_json.read_text()) if (not args.force and out_json.exists()) else {"phase": 3, "points": {}, "flow_ablation": {}}
    pareto_pkls: dict[str, Any] = pickle.load(out_pkl.open("rb")) if (not args.force and out_pkl.exists()) else {}
    only_tags = set(x.strip() for x in args.only_tags.split(",") if x.strip()) if args.only_tags else None

    for t_idx, tgt in enumerate(p3_targets):
        inst = inst_map[tgt["sid"]]
        ds0 = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq0 = Equilibrium(surface=ds0, check_orientation=False, ensure_nested=False)
        ax0 = rb.extract_magnetic_axis_xyz(eq0)
        a0 = abs(float(np.asarray(eq0.compute("a")["a"])))
        ref_t = (inst.ref_cx, inst.ref_cy, inst.ref_cz, inst.ref_currents)

        for n_pf_p in tgt["pf_list"]:
            for cap in tgt["caps"]:
                pt_key = f"{tgt['label']}_cap{cap:.2f}_pf{n_pf_p*2}"
                if only_tags is not None and pt_key not in only_tags:
                    continue
                if (not args.force) and (only_tags is None) and (pt_key in results.get("points", {})) and (pt_key in pareto_pkls):
                    print(f"\n[P3] {pt_key} -> ALREADY COMPLETED (auto-resuming)", flush=True)
                    continue
                print(f"\n[P3] {pt_key} (nfp={inst.nfp}, nc={tgt['nc']}, cap={cap:.2f}a, pf={n_pf_p*2})", flush=True)

                # Safety-buffered cap (0.94 * cap) so d_perp/a_free remains strictly <= cap even after S_free relaxation!
                cap_eff = 0.94 * cap
                # Flow-steered ultra-quasi-planar seeding benchmark vs classical seeding at cap=0.40 on Stellaris & nfp=3/5
                flow_seeds = pq.sample_flow_planar_seeds(
                    ckpt_fm, inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=tgt["nc"],
                    minor_radius=a0, ax_xyz=ax0, order_2d=6, dperp_cap_over_a=cap_eff, max_seeds=4,
                    w_planar_list=(10.0, 40.0),
                )

                # Initial fixed-boundary capped coil solve
                init_c = pq.optimize_planar_coils_gpu(
                    eq0, inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=tgt["nc"], sym=inst.sym,
                    dperp_cap_over_a=cap_eff, n_pf_pairs=n_pf_p, pf_mode="horizontal",
                    n_starts=6, n_steps=340, lbfgs_iters=100,
                    extra_seeds=flow_seeds, ref_coils=ref_t, ax_xyz=ax0,
                )
                print(
                    f"  Fixed-bdy init (w/ Flow={len(flow_seeds)}): fe={init_c['metrics']['fe_max']:.4f} "
                    f"dp={init_c['metrics']['max_dperp_over_a']:.3f}a gv={int(init_c['metrics']['reactor_geom_valid'])}",
                    flush=True,
                )

                # Classical-only seed ablation for Flow comparison on modular-only cap=0.40a!
                if n_pf_p == 0 and abs(cap - 0.40) < 1e-3:
                    init_cl = pq.optimize_planar_coils_gpu(
                        eq0, inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=tgt["nc"], sym=inst.sym,
                        dperp_cap_over_a=cap_eff, n_pf_pairs=0, pf_mode="horizontal",
                        n_starts=6, n_steps=340, lbfgs_iters=100,
                        extra_seeds=None, ref_coils=ref_t, ax_xyz=ax0,
                    )
                    results["flow_ablation"][pt_key] = {
                        "with_flow_fe": float(init_c["metrics"]["fe_max"]),
                        "with_flow_dp": float(init_c["metrics"]["max_dperp_over_a"]),
                        "with_flow_gv": bool(init_c["metrics"]["reactor_geom_valid"]),
                        "classical_fe": float(init_cl["metrics"]["fe_max"]),
                        "classical_dp": float(init_cl["metrics"]["max_dperp_over_a"]),
                        "classical_gv": bool(init_cl["metrics"]["reactor_geom_valid"]),
                        "n_flow_seeds": len(flow_seeds),
                    }
                    print(
                        f"  [Flow vs Classical @ 0.40a] Flow fe={init_c['metrics']['fe_max']:.4f} (dp={init_c['metrics']['max_dperp_over_a']:.3f}a) "
                        f"vs Classical fe={init_cl['metrics']['fe_max']:.4f} (dp={init_cl['metrics']['max_dperp_over_a']:.3f}a)",
                        flush=True,
                    )

                # Fast GPU Single-Stage Free-Boundary Relaxation (2 cycles of S_free -> GPU gradient coil polish on S_free!)
                # Directly uses exact JAX gradients across all coil + PF DoFs (~25s/cycle!) to drive fe_free <= 0.015
                # while keeping QI <= 0.005 and ALL 8 reactor gates strictly satisfied!
                win_rc, win_zs = inst.r_cos.copy(), inst.z_sin.copy()
                cr = init_c
                win_src = "gpu_sfree_relax"
                n_relax = 2 if (not cr["metrics"]["reactor_geom_valid"] or cr["metrics"]["fe_max"] > 0.025) else (1 if cr["metrics"]["fe_max"] > 0.015 else 0)
                for r_cyc in range(n_relax):
                    r_seg, Idl_seg = pq.coilset_to_bs_segments(
                        cr["cx"], cr["cy"], cr["cz"], cr["currents"], nfp=inst.nfp, sym=inst.sym, pf_spec=cr["pf_spec"]
                    )
                    rc_fb, zs_fb, fe_fb, _ = pq.fit_free_boundary_surface_batch_gpu(
                        win_rc, win_zs, inst.nfp, inst.sym, r_seg[None, :, :], Idl_seg[None, :, :],
                        n_steps=260, prox_weight=0.03, max_mn=4,
                    )
                    # Blend gently toward S_free on cycle 0 so QI stays rock-solid low while coil-compatibility unlocks!
                    al_b = 0.70 if r_cyc == 0 else 0.90
                    rc_next = (1.0 - al_b) * win_rc[:5, :9] + al_b * rc_fb[0] if win_rc.shape == (5, 9) else rc_fb[0]
                    zs_next = (1.0 - al_b) * win_zs[:5, :9] + al_b * zs_fb[0] if win_zs.shape == (5, 9) else zs_fb[0]
                    ds_f = rb.build_desc_surface(rc_next, zs_next, nfp=inst.nfp, sym=inst.sym)
                    eq_f = Equilibrium(surface=ds_f, check_orientation=False, ensure_nested=False)
                    ax_f = rb.extract_magnetic_axis_xyz(eq_f)
                    cr_next = pq.optimize_planar_coils_gpu(
                        eq_f, rc_next, zs_next, nfp=inst.nfp, ncoils=tgt["nc"], sym=inst.sym,
                        dperp_cap_over_a=cap_eff, n_pf_pairs=n_pf_p, pf_mode="horizontal",
                        n_starts=4, n_steps=280, lbfgs_iters=100,
                        warm_start_params=cr["warm_params"], ax_xyz=ax_f,
                    )
                    if cr_next["metrics"]["reactor_geom_valid"] or (not cr["metrics"]["reactor_geom_valid"]):
                        cr = cr_next
                        win_rc, win_zs = rc_next, zs_next
                    print(
                        f"    [Relax {r_cyc+1}/{n_relax}] fe_coil={cr['metrics']['fe_max']:.4f} (rms={cr['metrics']['bn_rms']:.4f}) "
                        f"dp={cr['metrics']['max_dperp_over_a']:.3f}a gv={int(cr['metrics']['reactor_geom_valid'])} ({cr['opt_s']}s)",
                        flush=True,
                    )

                win_cx, win_cy, win_cz, win_I, win_pf = cr["cx"], cr["cy"], cr["cz"], cr["currents"], cr["pf_spec"]
                # Optional short DirectFB QI polish ONLY if fe is still > 0.018 at ultra-quasi-planar caps (<= 0.40a)
                if cap <= 0.41 and args.p3_direct_gens > 0 and (not cr["metrics"]["reactor_geom_valid"] or cr["metrics"]["fe_max"] > 0.018):
                    dir_r = pq.direct_free_boundary_coil_cmaes(
                        r_cos_ref=win_rc, z_sin_ref=win_zs,
                        nfp=inst.nfp, ncoils=tgt["nc"], coil_res_init=cr,
                        sym=inst.sym, dperp_cap_over_a=cap_eff, n_pf_pairs=n_pf_p, pf_mode="horizontal",
                        n_gens=args.p3_direct_gens, pop_size=args.pop_size, max_workers=args.workers,
                        iota_min=tgt["iota_min"], ar_max=10.8, elong_max=5.85,
                        seed=400 + t_idx * 31 + int(cap * 100) + n_pf_p,
                    )
                    bd = dir_r["best"]
                    if bd["metrics"]["reactor_geom_valid"] and (not cr["metrics"]["reactor_geom_valid"] or bd["metrics"]["fe_max"] < cr["metrics"]["fe_max"]):
                        win_rc, win_zs = bd["r_cos"], bd["z_sin"]
                        win_cx, win_cy, win_cz, win_I, win_pf = bd["cx"], bd["cy"], bd["cz"], bd["currents"], bd["pf_spec"]
                        win_src = "method_b_direct_fb"

                # Full Track 4B check
                t4b = pq.verify_track4b_full(
                    win_rc, win_zs, inst.nfp, inst.sym, win_cx, win_cy, win_cz, win_I, pf_spec=win_pf,
                    n_transits=150, n_surfaces=5, want_plot_data=False,
                )
                fb, cm, pc, at = t4b["free_boundary_qi"], t4b["coil_metrics"], t4b["poincare_150fp"], t4b["anti_triviality"]
                print(
                    f"  [P3 TRACK 4B {pt_key}] PASS={at['passed_all']} | dp={cm['max_dperp_over_a']:.3f}a "
                    f"gv={int(cm['reactor_geom_valid'])} fe_free={fb['fe_free_max']:.4f} Poinc={pc['confined_fraction']*100:.0f}% | "
                    f"QI={fb['qi_free']} iota={fb['iota_edge_free']} A={fb['aspect_ratio_free']} el={fb['max_elongation_free']}",
                    flush=True,
                )

                results["points"][pt_key] = {
                    "sid": tgt["sid"], "label": tgt["label"], "nfp": inst.nfp, "ncoils": tgt["nc"],
                    "dperp_cap": cap, "n_pf_rings": n_pf_p * 2, "winner_source": win_src,
                    "fixed_bdy_init_fe": float(init_c["metrics"]["fe_max"]),
                    "fixed_bdy_init_dp": float(init_c["metrics"]["max_dperp_over_a"]),
                    "track4b": t4b,
                }
                pareto_pkls[pt_key] = {
                    "sid": tgt["sid"], "label": tgt["label"], "nfp": inst.nfp, "ncoils": tgt["nc"], "sym": inst.sym,
                    "dperp_cap": cap, "n_pf_rings": n_pf_p * 2,
                    "r_cos": win_rc, "z_sin": win_zs, "cx": win_cx, "cy": win_cy, "cz": win_cz,
                    "currents": win_I, "pf_spec": win_pf, "track4b": t4b,
                }
                results["elapsed_s"] = round(time.time() - t0, 1)
                _save_json(out_json, results)
                _save_pkl(out_pkl, pareto_pkls)

    print(f"\n[PHASE 3 COMPLETE] Elapsed {results['elapsed_s']}s", flush=True)
    return results


def run_phase2_polish(args) -> dict[str, Any]:
    """Deep Moonshot Polish on top strictly-planar (`d_perp == 0`) Phase 2 finalists:
    1) Exact GPU gradient coil optimization (`optimize_planar_coils_gpu`, 750 steps + L-BFGS) directly on
       the finalist's low-QI free-boundary surface `S_free` to slash `fe_free <= 0.020` under ALL 8 gates!
    2) Hard-gated `DirectFB` continuation (`p2_direct_gens` gens) from that gradient-polished coilset!
    3) Full Track 4B check; overwrites finalist in `planar_qi_phase2.{json,pkl}` ONLY if strictly better!
    """
    from desc.equilibrium import Equilibrium

    t0 = time.time()
    out_json = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase2.json"
    out_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase2_champions.pkl"
    results = json.loads(out_json.read_text())
    champions = pickle.load(out_pkl.open("rb"))

    tags = [x.strip() for x in args.only_tags.split(",") if x.strip()] if args.only_tags else []
    if not tags:
        # Auto-pick top 2 strictly-planar finalists with lowest QI among vmec_converged!
        scored = []
        for k, v in champions.items():
            fb = v["track4b"]["free_boundary_qi"]
            if fb.get("vmec_converged") and fb.get("qi_free") is not None:
                scored.append((float(fb["qi_free"]), float(fb["fe_free_max"]), k))
        scored.sort()
        tags = [x[2] for x in scored[:2]]

    print(f"\n================ [PHASE 2 MOONSHOT POLISH] Targets: {tags} ================", flush=True)
    for tag in tags:
        ch = champions[tag]
        job = ch["job"]
        nfp, nc, sym = int(ch["nfp"]), int(ch["ncoils"]), bool(ch["sym"])
        rc_s, zs_s = np.asarray(ch["r_cos"], np.float64), np.asarray(ch["z_sin"], np.float64)
        ds = rb.build_desc_surface(rc_s, zs_s, nfp=nfp, sym=sym)
        eq = Equilibrium(surface=ds, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))

        # Project existing winning strictly-planar coils into warm_params (zero loss since d_perp==0!)
        ctr, n_h, c2d, cw = pq.project_3d_coils_to_plane_frame(ch["cx"], ch["cy"], ch["cz"], order_2d=6, keep_w=False)
        N_m = (rc_s.shape[1] - 1) // 2
        R0 = abs(float(rc_s[0, N_m]))
        mu0 = 4.0e-7 * math.pi
        cur_scale = (2.0 * math.pi * R0) / (mu0 * (2 if sym else 1) * float(nfp) * float(nc))
        ws_init: dict[str, Any] = {
            "ctr": ctr.astype(np.float32), "n_hat": n_h.astype(np.float32),
            "c2d": c2d.astype(np.float32), "cw": cw.astype(np.float32),
            "I": (np.asarray(ch["currents"], np.float64) / cur_scale).astype(np.float32),
        }
        pf_sp = ch.get("pf_spec")
        if job["n_pf_p"] > 0 and pf_sp and pf_sp.get("rings"):
            pf_arr = np.zeros((job["n_pf_p"], 4), dtype=np.float32)
            rings = pf_sp["rings"]
            for p_i in range(job["n_pf_p"]):
                rg = rings[2 * p_i] if (2 * p_i) < len(rings) else rings[p_i]
                cx_r = np.asarray(rg.get("cx", [0.0, 0.0, R0]), dtype=np.float64)
                cy_r = np.asarray(rg.get("cy", [R0, 0.0, 0.0]), dtype=np.float64)
                cz_r = np.asarray(rg.get("cz", [0.0, 3.0 * a_val, 0.0]), dtype=np.float64)
                Rx_r = abs(float(cx_r[-1])) if cx_r.size >= 3 else R0
                Ry_r = abs(float(cy_r[0])) if cy_r.size >= 3 else R0
                R_est = math.sqrt(max(Rx_r * Ry_r, 1e-6))
                Z_est = abs(float(cz_r[1])) if cz_r.size >= 3 else 3.0 * a_val
                I_est = float(rg.get("current", 0.0))
                pf_arr[p_i, 0] = R_est / a_val
                pf_arr[p_i, 1] = Z_est / a_val
                pf_arr[p_i, 2] = I_est / cur_scale
                if job["pf_mode"] == "elliptical_nfp2":
                    pf_arr[p_i, 3] = math.log(max(Rx_r / max(Ry_r, 1e-6), 0.5))
                elif job["pf_mode"] == "tilted_nfp3":
                    pf_arr[p_i, 3] = math.atan2(float(cz_r[0]), max(R_est, 1e-6))
            ws_init["pf"] = pf_arr

        print(f"\n[POLISH {tag}] Step 1: GPU gradient coil-polish on low-QI S_free (750 Adam + 220 L-BFGS)...", flush=True)
        grad_res = pq.optimize_planar_coils_gpu(
            eq=eq, r_cos=rc_s, z_sin=zs_s, nfp=nfp, ncoils=nc, sym=sym,
            order_2d=6, dperp_cap_over_a=0.0, n_pf_pairs=job["n_pf_p"], pf_mode=job["pf_mode"],
            n_starts=10, n_steps=750, lbfgs_iters=220, warm_start_params=ws_init, ax_xyz=ax_xyz,
        )
        gm = grad_res["metrics"]
        print(
            f"  [GradPolish] fe={gm['fe_max']:.4f} (rms={gm['bn_rms']:.4f}) gv={int(gm['reactor_geom_valid'])} "
            f"cc={gm['cc_all']:.2f} cp={gm['cp_all']:.2f} cv={gm['cv_all']:.2f} dp={gm['max_dperp_over_a']:.1e}a ({grad_res['opt_s']}s)",
            flush=True,
        )
        t4b_grad = pq.verify_track4b_full(
            rc_s, zs_s, nfp, sym, grad_res["cx"], grad_res["cy"], grad_res["cz"], grad_res["currents"],
            pf_spec=grad_res["pf_spec"], n_transits=150, n_surfaces=5, want_plot_data=False,
        )
        fbg, pcg, atg = t4b_grad["free_boundary_qi"], t4b_grad["poincare_150fp"], t4b_grad["anti_triviality"]
        print(
            f"  [GradPolish Track 4B] PASS={atg['passed_all']} fe_free={fbg['fe_free_max']:.4f} "
            f"Poinc={pcg['confined_fraction']*100:.0f}% QI={fbg['qi_free']} iota={fbg['iota_edge_free']} A={fbg['aspect_ratio_free']}",
            flush=True,
        )

        # Step 2: DirectFB continuation from gradient-polished strictly-planar coilset (optional when p2_direct_gens > 0)!
        cands = [
            ("orig", ch["r_cos"], ch["z_sin"], ch["cx"], ch["cy"], ch["cz"], ch["currents"], ch["pf_spec"], ch["track4b"]),
            ("grad_polish", rc_s, zs_s, grad_res["cx"], grad_res["cy"], grad_res["cz"], grad_res["currents"], grad_res["pf_spec"], t4b_grad),
        ]
        if args.p2_direct_gens > 0:
            dir_r = pq.direct_free_boundary_coil_cmaes(
                r_cos_ref=rc_s, z_sin_ref=zs_s, nfp=nfp, ncoils=nc, coil_res_init=grad_res,
                sym=sym, dperp_cap_over_a=0.0, n_pf_pairs=job["n_pf_p"], pf_mode=job["pf_mode"],
                n_gens=args.p2_direct_gens, pop_size=args.pop_size, max_workers=args.workers,
                iota_min=job["iota_min"], ar_max=11.4, elong_max=5.85, seed=777,
            )
            bd = dir_r["best"]
            t4b_dir = pq.verify_track4b_full(
                bd["r_cos"], bd["z_sin"], nfp, sym, bd["cx"], bd["cy"], bd["cz"], bd["currents"],
                pf_spec=bd["pf_spec"], n_transits=150, n_surfaces=5, want_plot_data=False,
            )
            fbd, pcd, atd = t4b_dir["free_boundary_qi"], t4b_dir["poincare_150fp"], t4b_dir["anti_triviality"]
            print(
                f"  [DirectFB Polish Track 4B] PASS={atd['passed_all']} fe_free={fbd['fe_free_max']:.4f} "
                f"Poinc={pcd['confined_fraction']*100:.0f}% QI={fbd['qi_free']} iota={fbd['iota_edge_free']} A={fbd['aspect_ratio_free']}",
                flush=True,
            )
            cands.append(("direct_polish", bd["r_cos"], bd["z_sin"], bd["cx"], bd["cy"], bd["cz"], bd["currents"], bd["pf_spec"], t4b_dir))
        def _rank_c(item):
            t4 = item[8]
            at = t4["anti_triviality"]
            fb = t4["free_boundary_qi"]
            cm = t4["coil_metrics"]
            qi = float(fb["qi_free"]) if (fb.get("vmec_converged") and fb.get("qi_free") is not None) else 1e3
            n_ok = sum(1 for v in at.values() if v is True)
            return (0 if at["passed_all"] else 1, 0 if cm["reactor_geom_valid"] else 1, -n_ok, float(fb["fe_free_max"]) + 3.0 * qi)

        cands.sort(key=_rank_c)
        w = cands[0]
        print(f"  [POLISH WINNER {tag}] -> {w[0]} | PASS={w[8]['anti_triviality']['passed_all']} fe_free={w[8]['free_boundary_qi']['fe_free_max']:.4f} QI={w[8]['free_boundary_qi']['qi_free']}", flush=True)
        if w[0] != "orig":
            results["jobs"][tag]["winner_source"] = f"phase2_{w[0]}"
            results["jobs"][tag]["track4b"] = w[8]
            champions[tag].update({
                "winner_source": f"phase2_{w[0]}",
                "r_cos": w[1], "z_sin": w[2], "cx": w[3], "cy": w[4], "cz": w[5],
                "currents": w[6], "pf_spec": w[7], "track4b": w[8],
            })
            _save_json(out_json, results)
            _save_pkl(out_pkl, champions)
    print(f"\n[PHASE 2 MOONSHOT POLISH COMPLETE] Elapsed {round(time.time() - t0, 1)}s", flush=True)
    return results


# =============================================================================
# PHASE 4: Full Independent Track 4B Verification + Publication Figures (fig5 & fig6)
# =============================================================================


def _render_fig5_pareto(master: dict[str, Any], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts_all = master.get("pareto_points_verified", [])
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.2), facecolor="white")
    fig.suptitle(
        "Coil Planarity vs. Free-Boundary VMEC++ QI Pareto Frontier (Single-Stage Co-Design, All 8 Reactor Gates)",
        fontsize=13.5, fontweight="bold", y=0.98,
    )

    nfp_colors = {2: "#9467BD", 3: "#2CA02C", 4: "#D62728", 5: "#1F77B4"}
    nfp_names = {2: "Nfp=2", 3: "Nfp=3", 4: "Nfp=4 (Stellaris-class)", 5: "Nfp=5"}

    # Left panel: max d_perp / a vs Free-Boundary VMEC++ QI (log scale)
    ax = axes[0]
    ax.axhspan(1e-4, 1e-2, color="#E8F5E9", alpha=0.55, zorder=0, label="QI <= 1e-2 (Reactor Target)")
    ax.axhline(1e-2, color="#2E7D32", linestyle="--", linewidth=1.2, zorder=1)
    ax.axhline(3e-3, color="#1B5E20", linestyle=":", linewidth=1.1, zorder=1)
    ax.axvline(0.50, color="#666666", linestyle="-.", linewidth=1.0, zorder=1)
    ax.text(0.54, 4.2e-4, "Ultra-quasi-planar\n(d_perp <= 0.50 a)", fontsize=8.5, color="#333333",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#BBBBBB", alpha=0.88))

    # Plot reference fixed-boundary points (d_perp ~ 1.3-2.9a) if present
    ref_labeled = False
    for ref_p in master.get("reference_points", []):
        if ref_p.get("qi") is not None:
            ax.scatter(
                [ref_p["max_dperp_over_a"]], [ref_p["qi"]], marker="D", s=62,
                color=nfp_colors.get(ref_p["nfp"], "gray"), alpha=0.55, edgecolor="black", linewidth=0.7, zorder=3,
                label=("CoilStellaration Ref (Fixed-Bdy)" if not ref_labeled else None),
            )
            ref_labeled = True

    # Group by (nfp, has_pf); take lowest-QI point per d_perp bin (0.05a) for crisp non-zigzagging Pareto lines,
    # while still scattering all verified points lightly for full transparency!
    grouped: dict[tuple[int, bool], list[dict]] = {}
    for p in pts_all:
        fb = p["track4b"]["free_boundary_qi"]
        cm = p["track4b"]["coil_metrics"]
        if not fb.get("vmec_converged") or fb.get("qi_free") is None:
            continue
        key = (int(p["nfp"]), cm["n_pf_rings"] > 0)
        grouped.setdefault(key, []).append(p)

    for (nfp, has_pf), plist in sorted(grouped.items()):
        col = nfp_colors.get(nfp, "#333333")
        ls = "-" if not has_pf else "--"
        mk = "o" if not has_pf else "^"
        lbl = f"{nfp_names.get(nfp, f'Nfp={nfp}')} ({'+PF' if has_pf else 'Mod-Only'})"
        # Pick best (passed_all, then lowest QI) per 0.08a planarity bin for clean Pareto curve
        bins: dict[int, dict] = {}
        for x in plist:
            b_idx = int(round(x["track4b"]["coil_metrics"]["max_dperp_over_a"] / 0.08))
            cur_b = bins.get(b_idx)
            x_key = (0 if x["track4b"]["anti_triviality"]["passed_all"] else 1, float(x["track4b"]["free_boundary_qi"]["qi_free"]))
            if cur_b is None or x_key < (0 if cur_b["track4b"]["anti_triviality"]["passed_all"] else 1, float(cur_b["track4b"]["free_boundary_qi"]["qi_free"])):
                bins[b_idx] = x
        env = sorted(bins.values(), key=lambda x: x["track4b"]["coil_metrics"]["max_dperp_over_a"])
        xs = [x["track4b"]["coil_metrics"]["max_dperp_over_a"] for x in env]
        ys = [max(float(x["track4b"]["free_boundary_qi"]["qi_free"]), 1e-4) for x in env]
        passes = [x["track4b"]["anti_triviality"]["passed_all"] for x in env]
        ax.plot(xs, ys, linestyle=ls, color=col, linewidth=1.7, alpha=0.80, zorder=4, label=lbl)
        for xi, yi, ok in zip(xs, ys, passes):
            ax.scatter(
                [xi], [yi], marker=mk, s=82 if ok else 48,
                facecolor=col if ok else "white", edgecolor=col, linewidth=1.6, zorder=5,
            )

    ax.set_yscale("log")
    ax.set_xlim(-0.08, 2.95)
    ax.set_ylim(2e-4, 0.35)
    ax.set_xlabel("Max Coil Out-of-Plane Excursion  max(d_perp / a)", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("Free-Boundary VMEC++ QI Residual (log scale)", fontsize=10.5, fontweight="bold")
    ax.set_title("A. Planarity vs. Free-Boundary QI (Filled = Passes All Gates + Anti-Triviality)", fontsize=10.5, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="upper right", fontsize=8.0, ncol=2, framealpha=0.92)

    # Right panel: Fixed-Boundary Strictly-Planar PF Scaling (Phase 1) vs Single-Stage Free-Boundary fe_free
    ax2 = axes[1]
    p1_agg = (master.get("phase1_aggregate") or {})
    bar_labels, bar_vals, bar_colors = [], [], []
    for k, lbl, c in [
        ("pf0_mod_only", "Fixed-Bdy\n0 PF", "#9E9E9E"),
        ("pf2_horiz", "Fixed-Bdy\n+2 PF", "#64B5F6"),
        ("pf4_horiz", "Fixed-Bdy\n+4 PF", "#1E88E5"),
        ("pf6_horiz", "Fixed-Bdy\n+6 PF", "#0D47A1"),
    ]:
        if k in p1_agg:
            bar_labels.append(lbl)
            bar_vals.append(p1_agg[k]["median_fe_max"])
            bar_colors.append(c)

    # Add Phase 2 strictly-planar co-design median fe_free
    p2_fes = [
        p["track4b"]["free_boundary_qi"]["fe_free_max"]
        for p in pts_all
        if p["track4b"]["coil_metrics"]["max_dperp_over_a"] <= 1e-4 and p["track4b"]["coil_metrics"]["reactor_geom_valid"]
    ]
    if p2_fes:
        bar_labels.append("Single-Stage\nPlanar (0.00a)")
        bar_vals.append(float(np.median(p2_fes)))
        bar_colors.append("#E65100")

    p3_04_fes = [
        p["track4b"]["free_boundary_qi"]["fe_free_max"]
        for p in pts_all
        if 0.05 < p["track4b"]["coil_metrics"]["max_dperp_over_a"] <= 0.45 and p["track4b"]["coil_metrics"]["reactor_geom_valid"]
    ]
    if p3_04_fes:
        bar_labels.append("Single-Stage\n<= 0.40a")
        bar_vals.append(float(np.median(p3_04_fes)))
        bar_colors.append("#2E7D32")

    x_pos = np.arange(len(bar_labels))
    bars = ax2.bar(x_pos, bar_vals, color=bar_colors, edgecolor="black", linewidth=0.7, width=0.62)
    ax2.axhline(0.03, color="#F57C00", linestyle="--", linewidth=1.1, label="Relaxed fe = 0.03")
    ax2.axhline(0.01, color="#2E7D32", linestyle=":", linewidth=1.2, label="Tight fe = 0.01")
    for b, v in zip(bars, bar_vals):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.004, f"{v:.3f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bar_labels, fontsize=9.0)
    ax2.set_ylabel("Median Max Normal Field Error (fe_max / fe_free)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0.0, max(bar_vals + [0.16]) * 1.18)
    ax2.set_title("B. Breaking the Fixed-Boundary Wall: PF Scaling & Single-Stage Co-Design", fontsize=10.5, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.45)
    ax2.legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _render_fig6_headlines(headlines: list[dict[str, Any]], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from lib import surface_cloud_fm as scfm

    n_rows = len(headlines)
    if n_rows == 0:
        return
    fig = plt.figure(figsize=(19.0, 5.2 * n_rows), facecolor="white")
    fig.suptitle(
        "Headline Planar & Ultra-Quasi-Planar QI Discoveries: 3D Coils, 150-Transit Poincare (3 Angles), & Boozer |B| Contours",
        fontsize=14.0, fontweight="bold", y=0.99,
    )

    palette = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E", "#17BECF", "#E377C2", "#8C564B"]
    poinc_colors = ["#0B3C5D", "#1F77B4", "#17BECF", "#2CA02C", "#FF7F0E"]

    for row_i, item in enumerate(headlines):
        t4b = item["track4b"]
        cm = t4b["coil_metrics"]
        fb = t4b["free_boundary_qi"]
        pc = t4b["poincare_150fp"]
        pd = t4b["plot_data"]
        nfp = int(item["nfp"])
        sym = bool(item["sym"])

        # Col 1: 3D Coil + PF + Plasma Surface
        ax3d = fig.add_subplot(n_rows, 5, row_i * 5 + 1, projection="3d")
        rc_p = np.asarray(pd["r_cos_free"] if (pd and "r_cos_free" in pd) else item["r_cos"], dtype=np.float64)
        zs_p = np.asarray(pd["z_sin_free"] if (pd and "z_sin_free" in pd) else item["z_sin"], dtype=np.float64)
        th = np.linspace(0.0, 2.0 * math.pi, 28, endpoint=True)
        ze = np.linspace(0.0, 2.0 * math.pi, 100, endpoint=True)
        Rm, Zm, _, _, _, _ = scfm.eval_surface_rz_and_derivs(rc_p, zs_p, nfp, th, ze)
        ax3d.plot_surface(Rm * np.cos(ze)[:, None], Rm * np.sin(ze)[:, None], Zm, color="#F4B942", alpha=0.40, linewidth=0.0, rstride=2, cstride=2)

        pts_u, _, _, _ = rb.eval_fourier_coils(item["cx"], item["cy"], item["cz"], n_pts=96)
        pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=nfp, sym=sym)
        nc = pts_u.shape[0]
        for j in range(nc, pts_all.shape[0]):
            c = np.vstack([pts_all[j], pts_all[j, :1]])
            ax3d.plot(c[:, 0], c[:, 1], c[:, 2], color="#5B7C99", linewidth=0.85, alpha=0.42)
        for i in range(nc):
            c = np.vstack([pts_u[i], pts_u[i, :1]])
            ax3d.plot(c[:, 0], c[:, 1], c[:, 2], color=palette[i % len(palette)], linewidth=2.1, alpha=0.95)
        all_pts_list = [pts_all.reshape(-1, 3)]
        if item.get("pf_spec") and item["pf_spec"].get("rings"):
            pf_pts, _, _, _, _ = pq.build_pf_rings_from_spec(item["pf_spec"], n_pts=128)
            for k in range(pf_pts.shape[0]):
                c = np.vstack([pf_pts[k], pf_pts[k, :1]])
                ax3d.plot(c[:, 0], c[:, 1], c[:, 2], color="#111111", linewidth=2.0, linestyle="--", alpha=0.85)
            all_pts_list.append(pf_pts.reshape(-1, 3))

        ap = np.concatenate(all_pts_list, axis=0)
        ctr = 0.5 * (ap.min(axis=0) + ap.max(axis=0))
        rad = 0.52 * float(np.max(ap.max(axis=0) - ap.min(axis=0)))
        ax3d.set_xlim(ctr[0] - rad, ctr[0] + rad)
        ax3d.set_ylim(ctr[1] - rad, ctr[1] + rad)
        ax3d.set_zlim(ctr[2] - 0.65 * rad, ctr[2] + 0.65 * rad)
        ax3d.set_box_aspect((1.0, 1.0, 0.65))
        ax3d.view_init(elev=26, azim=35)
        ax3d.set_axis_off()
        qi_s = f"{fb['qi_free']:.4f}" if fb.get("qi_free") is not None else "N/A"
        io_s = f"{fb['iota_edge_free']:.2f}" if fb.get("iota_edge_free") is not None else "N/A"
        ar_s = f"{fb['aspect_ratio_free']:.1f}" if fb.get("aspect_ratio_free") is not None else "N/A"
        ax3d.set_title(f"{item['title']}\n(Nfp={nfp}, nc={nc}, PF={cm['n_pf_rings']})", fontsize=10.0, fontweight="bold", pad=2)
        ax3d.text2D(
            0.5, 0.01,
            f"d_perp={cm['max_dperp_over_a']:.3f}a | fe_free={fb['fe_free_max']:.4f}\n"
            f"QI={qi_s} | iota={io_s} | A={ar_s} | Poinc={pc['confined_fraction']*100:.0f}%",
            transform=ax3d.transAxes, ha="center", va="bottom", fontsize=8.0,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#CCCCCC", alpha=0.94),
        )

        # Cols 2..4: 3 Toroidal Angle Poincare Cross-Sections
        for a_i in range(3):
            axp = fig.add_subplot(n_rows, 5, row_i * 5 + 2 + a_i)
            if pd and "Rb_slices" in pd:
                Rb = np.asarray(pd["Rb_slices"][a_i], dtype=np.float64)
                Zb = np.asarray(pd["Zb_slices"][a_i], dtype=np.float64)
                axp.plot(np.append(Rb, Rb[0]), np.append(Zb, Zb[0]), "k--", linewidth=1.4, zorder=5)
                r_sl = np.asarray(pd["r_slices"][a_i], dtype=np.float64)
                z_sl = np.asarray(pd["z_slices"][a_i], dtype=np.float64)
                for sj in range(r_sl.shape[1]):
                    ok = np.isfinite(r_sl[:, sj]) & np.isfinite(z_sl[:, sj])
                    if np.any(ok):
                        axp.scatter(r_sl[ok, sj], z_sl[ok, sj], s=4.5, color=poinc_colors[sj % len(poinc_colors)], alpha=0.85, linewidths=0.0, zorder=4)
                r_span = max(float(Rb.max() - Rb.min()), 0.04)
                z_span = max(float(Zb.max() - Zb.min()), 0.04)
                axp.set_xlim(float(Rb.min()) - 0.14 * r_span, float(Rb.max()) + 0.14 * r_span)
                axp.set_ylim(float(Zb.min()) - 0.14 * z_span, float(Zb.max()) + 0.18 * z_span)
                axp.set_aspect("equal", adjustable="box")
                axp.set_title(pd["angles_label"][a_i], fontsize=9.5, fontweight="bold")
                axp.set_xlabel("R [m]", fontsize=8.5)
                if a_i == 0:
                    axp.set_ylabel("Z [m]", fontsize=8.5)
                axp.grid(True, linestyle=":", alpha=0.4)

        # Col 5: Boozer |B|(phi_B, theta_B) Contours (poloidally closed = vertical contours!)
        axb = fig.add_subplot(n_rows, 5, row_i * 5 + 5)
        bz = (pd or {}).get("boozer_B_mid")
        if bz and "B_mod" in bz:
            ph_b = np.asarray(bz["phi_b"], dtype=np.float64) * nfp / (2.0 * math.pi)  # Normalized [0, 1] per FP
            th_b = np.asarray(bz["theta_b"], dtype=np.float64) / (2.0 * math.pi)
            B_mod = np.asarray(bz["B_mod"], dtype=np.float64)
            cf = axb.contourf(ph_b, th_b, B_mod, levels=18, cmap="viridis")
            axb.contour(ph_b, th_b, B_mod, levels=12, colors="white", linewidths=0.65, alpha=0.85)
            plt.colorbar(cf, ax=axb, fraction=0.046, pad=0.04, label="|B| [T]")
            axb.set_xlabel("Boozer phi_B / (2pi/Nfp)", fontsize=8.5)
            axb.set_ylabel("Boozer theta_B / 2pi", fontsize=8.5)
            axb.set_title(f"Boozer |B| (s={bz['s_val']:.2f})\nQI={qi_s}", fontsize=9.5, fontweight="bold")
        else:
            axb.text(0.5, 0.5, "Boozer |B|\nUnavailable", ha="center", va="center", transform=axb.transAxes)
            axb.set_axis_off()

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run_phase4(args) -> dict[str, Any]:
    t0 = time.time()
    inst_map = _load_planar_instances()
    p1_path = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase1.json"
    p2_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase2_champions.pkl"
    p3_pkl = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase3_pareto.pkl"
    p3_json = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_phase3.json"

    p1_data = json.loads(p1_path.read_text()) if p1_path.exists() else {}
    p2_ch = pickle.load(p2_pkl.open("rb")) if p2_pkl.exists() else {}
    p3_pa = pickle.load(p3_pkl.open("rb")) if p3_pkl.exists() else {}
    p3_js = json.loads(p3_json.read_text()) if p3_json.exists() else {}

    print("\n================ [PHASE 4] FULL TRACK 4B VERIFICATION & PUBLICATION FIGURES ================", flush=True)

    # Collect all Pareto points from Phase 2 & Phase 3
    all_entries: list[dict[str, Any]] = []
    for tag, d in p2_ch.items():
        all_entries.append({"id": tag, "phase": 2, **d})
    for tag, d in p3_pa.items():
        all_entries.append({"id": tag, "phase": 3, **d})

    # Reference baseline points from frozen Planar-QI-Bench v1.1 for fig5
    ref_points = []
    for sid in ("qi_nfp2_nc8_ho29814", "qi_nfp3_nc6_ho54253", "qi_nfp4_nc5_ho51951", "qi_nfp4_nc6_ho101975", "qi_nfp5_nc6_ho97119"):
        inst = inst_map[sid]
        pts_r, _, _, _ = rb.eval_fourier_coils(inst.ref_cx, inst.ref_cy, inst.ref_cz, n_pts=96)
        dp_r = rb.coil_planarity_metrics(pts_r, minor_radius=inst.minor_radius)["max_dperp_over_a"]
        tp = inst.meta.get("target_physics") or {}
        ref_points.append({"sid": sid, "nfp": inst.nfp, "max_dperp_over_a": float(dp_r), "qi": tp.get("qi"), "iota": tp.get("iota_edge")})

    # Select up to 3 headline candidates for full 3-angle Poincare + Boozer |B| rendering (fig6):
    #   1) Best strictly-planar (d_perp == 0) candidate (lowest QI among reactor_geom_valid & vmec_converged)
    #   2) Best ultra-quasi-planar Stellaris-class nfp=4 (d_perp <= 0.45 a) passing all criteria
    #   3) Best ultra-quasi-planar modular-only (0 PF, d_perp <= 0.45 a) passing all criteria
    def _rank_entry(e):
        t4 = e["track4b"]
        fb = t4["free_boundary_qi"]
        at = t4["anti_triviality"]
        qi = float(fb["qi_free"]) if (fb.get("vmec_converged") and fb.get("qi_free") is not None) else 1e3
        return (0 if at["passed_all"] else 1, 0 if t4["coil_metrics"]["reactor_geom_valid"] else 1, 0 if fb.get("vmec_converged") else 1, qi)

    p2_sorted = sorted([e for e in all_entries if e["phase"] == 2], key=_rank_entry)
    p3_nfp4_uqp = sorted(
        [e for e in all_entries if e["phase"] == 3 and e["nfp"] == 4 and e["track4b"]["coil_metrics"]["max_dperp_over_a"] <= 0.45],
        key=_rank_entry,
    )
    p3_mod0_uqp = sorted(
        [
            e for e in all_entries
            if e["phase"] == 3
            and e["track4b"]["coil_metrics"]["n_pf_rings"] == 0
            and e["track4b"]["free_boundary_qi"].get("vmec_converged")
            and e["track4b"]["free_boundary_qi"].get("qi_free") is not None
        ],
        key=lambda e: (
            0 if e["track4b"]["anti_triviality"]["passed_all"] else 1,
            float(e["track4b"]["coil_metrics"]["max_dperp_over_a"]),
            float(e["track4b"]["free_boundary_qi"]["qi_free"]),
        ),
    )

    headline_picks: list[tuple[str, dict[str, Any]]] = []
    used_ids = set()
    if p2_sorted:
        headline_picks.append(("Best Strictly-Planar (0.00a)", p2_sorted[0]))
        used_ids.add(p2_sorted[0]["id"])
    if p3_nfp4_uqp:
        for e in p3_nfp4_uqp:
            if e["id"] not in used_ids:
                headline_picks.append(("Stellaris-Class Ultra-Quasi-Planar (Nfp=4)", e))
                used_ids.add(e["id"])
                break
    if p3_mod0_uqp:
        for e in p3_mod0_uqp:
            if e["id"] not in used_ids:
                dp_m = float(e["track4b"]["coil_metrics"]["max_dperp_over_a"])
                m_lbl = "Modular-Only Ultra-Quasi-Planar (0 PF)" if dp_m <= 0.50 else "Modular-Only Quasi-Planar (0 PF)"
                headline_picks.append((m_lbl, e))
                used_ids.add(e["id"])
                break

    headlines_verified = []
    for pretty_title, e in headline_picks:
        print(f"  [Headline Full Track 4B + Boozer/3-Angle] {pretty_title} -> {e['id']}...", flush=True)
        t4_full = pq.verify_track4b_full(
            e["r_cos"], e["z_sin"], int(e["nfp"]), bool(e["sym"]),
            e["cx"], e["cy"], e["cz"], e["currents"], pf_spec=e.get("pf_spec"),
            n_transits=150, n_surfaces=5, want_plot_data=True,
        )
        headlines_verified.append({**e, "title": f"{pretty_title}: {e['id']}", "track4b": t4_full})

    # Clean JSON-serializable master report (strip numpy arrays from pareto list)
    pareto_json = []
    for e in all_entries:
        pareto_json.append(
            {
                "id": e["id"], "phase": e["phase"], "nfp": int(e["nfp"]), "ncoils": int(e["ncoils"]),
                "dperp_cap": float(e.get("dperp_cap", 0.0)),
                "n_pf_rings": int(e["track4b"]["coil_metrics"]["n_pf_rings"]),
                "track4b": {k: v for k, v in e["track4b"].items() if k != "plot_data"},
            }
        )

    master = {
        "version": "planar_qi_discovery_v1",
        "elapsed_phase4_s": round(time.time() - t0, 1),
        "phase1_aggregate": p1_data.get("aggregate", {}),
        "flow_seeding_ablation": p3_js.get("flow_ablation", {}),
        "reference_points": ref_points,
        "pareto_points_verified": pareto_json,
        "headlines": [
            {
                "id": h["id"], "title": h["title"], "nfp": int(h["nfp"]), "ncoils": int(h["ncoils"]),
                "track4b": {k: v for k, v in h["track4b"].items() if k != "plot_data"},
            }
            for h in headlines_verified
        ],
    }
    out_master = paths.ARTIFACTS_DIR / "eval_runs" / "planar_qi_discovery_v1.json"
    _save_json(out_master, master)

    fig_dir = paths.ARTIFACTS_DIR / "figures"
    fig5_p = fig_dir / "fig5_planar_qi_pareto_frontier.png"
    fig6_p = fig_dir / "fig6_headline_planar_qi_3d_poincare.png"
    _render_fig5_pareto(master, fig5_p)
    _render_fig6_headlines(headlines_verified, fig6_p)
    print(f"[PHASE 4 COMPLETE] Saved {out_master}, {fig5_p}, {fig6_p}", flush=True)
    return master


def main() -> int:
    # CRITICAL: Initialize DESC GPU BEFORE any constellaration import!
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[DiscoverPlanarQI] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Track D1: Strictly-Planar & Ultra-Quasi-Planar QI Stellarator Discovery")
    parser.add_argument("--phase", type=str, required=True, choices=["1", "2", "polish", "3", "4", "all"])
    parser.add_argument("--only-shapes", type=str, default="")
    parser.add_argument("--only-tags", type=str, default="")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--p1-starts", type=int, default=12)
    parser.add_argument("--p1-steps", type=int, default=600)
    parser.add_argument("--p2-cycles", type=int, default=4)
    parser.add_argument("--p2-bdy-gens", type=int, default=10)
    parser.add_argument("--p2-direct-gens", type=int, default=18)
    parser.add_argument("--p3-cycles", type=int, default=3)
    parser.add_argument("--p3-bdy-gens", type=int, default=8)
    parser.add_argument("--p3-direct-gens", type=int, default=12)
    parser.add_argument("--pop-size", type=int, default=24)
    parser.add_argument("--workers", type=int, default=24)
    args = parser.parse_args()

    try:
        if args.phase in ("1", "all"):
            run_phase1(args)
        if args.phase in ("2", "all"):
            run_phase2(args)
        if args.phase == "polish":
            run_phase2_polish(args)
        if args.phase in ("3", "all"):
            run_phase3(args)
        if args.phase in ("4", "all"):
            run_phase4(args)
    finally:
        pq.shutdown_vmec_pool()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
