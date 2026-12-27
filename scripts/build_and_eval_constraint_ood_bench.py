"""Build, Dual-Certify, Baseline-Benchmark, and Visualize `Constraint-OOD-Bench v1.0`.

Modes:
  1. `--mode build`:
     Constructs `artifacts/data_cache/constraint_ood_suite_v1.npz` (balanced G-ID Holdout QI +
     G-OOD DESC/QUASR across all 6 axes) enforcing BOTH:
       - Gate B (Non-Triviality): Both unconstrained `C_ref` and vacuum `AGLA-Flow v2.5` violate
         the active unseen constraint(s) by >= 15-20% (blocking vacuum free-riding).
       - Gate A (Certified Feasibility): Explicit stored witness `C_cert` found by independent
         multi-start constrained CG-GN (`Precision.HIGHEST` FP32) verified in exact `float64` DESC
         80x80 (`coil_n=200`), all 8 physical gates (`7 v1.1 + min|I_c|/I_rms >= 0.40`), and strict
         0-slack `[cc,cp,cv,fe]` + active constraints.
  2. `--mode eval_baselines`:
     Evaluates 5 honest baselines in isolated subprocesses (zero LLVM mmap exhaustion) across all
     certified tasks:
       - `circular_offset` (+0 / +10 / +40 frozen Precision.HIGHEST FP32 constrained CG-GN)
       - `regcoil_sweep` (+0 / +10 / +40 frozen Precision.HIGHEST FP32 constrained CG-GN)
       - `agla_flow_v25` (vacuum +0 / +10 / +40 frozen Precision.HIGHEST FP32 constrained CG-GN)
       - `stage1_arm_c2_f32` (Stage-1 + M=24 Precision.HIGHEST FP32 AL-CG-GN, hardware-fair classical baseline)
       - `ca_agla_v33` (`K=1 M=24`, `K=16 M=24`, and `K=16 M=12` +10/+40 constrained polish)
     Plus Constrained Multi-Basin Diversity (`n=12, K=16`) and 4 Free-Boundary VMEC++/Poincaré checks.
  3. `--mode plot`:
     Renders publication-grade `artifacts/figures/fig11_constraint_ood_bench_v1.png` directly from JSONs.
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
from eval import constraint_ood_bench as cood
from eval import research_bench as rb
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm


def _init_jax_gpu(x64: bool = False):
    try:
        import jax
        if x64:
            jax.config.update("jax_enable_x64", True)
        else:
            jax.config.update("jax_default_matmul_precision", "highest")
        _ = jax.devices()
    except Exception:
        pass


# =============================================================================
# 1. Candidate Unseen Boundary Pool Loader (50% G-ID Holdout QI + 50% G-OOD)
# =============================================================================

def _load_candidate_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load strictly unseen zero-leakage G-ID (holdout QI) and G-OOD (DESC/QUASR) boundary pools."""
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")

    mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))

    g_id: list[dict[str, Any]] = []
    seen_id = set()
    # First add planar_qi_suite is_holdout QI shapes (excluding W7-X which is G-OOD!)
    for inst in pl_i:
        if "w7_x" in inst.instance_id.lower():
            continue
        if inst.ref_cx is None or inst.ncoils > 10:
            continue
        R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
        g_id.append({
            "id": inst.instance_id, "source": "planar_qi_holdout", "geom_split": "G-ID",
            "nfp": int(inst.nfp), "ncoils": int(inst.ncoils), "sym": True,
            "minor_radius": float(inst.minor_radius), "R0": R0,
            "r_cos": inst.r_cos.copy(), "z_sin": inst.z_sin.copy(), "reqs": inst.reqs.copy(),
            "ref_cx": inst.ref_cx.copy(), "ref_cy": inst.ref_cy.copy(), "ref_cz": inst.ref_cz.copy(),
            "ref_cur": inst.ref_currents.copy(),
        })
        seen_id.add(inst.instance_id)

    # Next add unseen id_holdout_multibasin QI shapes (picking ref basin 0!)
    for row in mb_idx:
        p = f"mb_{row['idx']:03d}"
        rc = np.array(mb_d[f"{p}_r_cos"], dtype=np.float64)
        zs = np.array(mb_d[f"{p}_z_sin"], dtype=np.float64)
        rq = np.array(mb_d[f"{p}_reqs"], dtype=np.float64)
        rcx = np.array(mb_d[f"{p}_ref_cx"], dtype=np.float64)[0]
        rcy = np.array(mb_d[f"{p}_ref_cy"], dtype=np.float64)[0]
        rcz = np.array(mb_d[f"{p}_ref_cz"], dtype=np.float64)[0]
        rcur = np.array(mb_d[f"{p}_ref_currents"], dtype=np.float64)[0]
        R0 = abs(float(rc[0, (rc.shape[1] - 1) // 2]))
        cid = f"holdout_qi_{p}"
        if cid in seen_id or int(row["ncoils"]) > 10:
            continue
        g_id.append({
            "id": cid, "source": "id_holdout_multibasin", "geom_split": "G-ID",
            "nfp": int(row["nfp"]), "ncoils": int(row["ncoils"]), "sym": True,
            "minor_radius": float(row["minor_radius"]), "R0": R0,
            "r_cos": rc, "z_sin": zs, "reqs": rq,
            "ref_cx": rcx, "ref_cy": rcy, "ref_cz": rcz, "ref_cur": rcur,
        })

    # G-OOD pool: W7-X + DESC built-ins + clean QUASR across qa_qh, high_order, unseen_topology, extreme_geom
    g_ood: list[dict[str, Any]] = []
    for inst in pl_i:
        if "w7_x" in inst.instance_id.lower() and inst.ref_cx is not None:
            R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
            g_ood.append({
                "id": "desc_w7x", "source": "desc_builtin", "geom_split": "G-OOD",
                "nfp": int(inst.nfp), "ncoils": int(inst.ncoils), "sym": True,
                "minor_radius": float(inst.minor_radius), "R0": R0,
                "r_cos": inst.r_cos.copy(), "z_sin": inst.z_sin.copy(), "reqs": inst.reqs.copy(),
                "ref_cx": inst.ref_cx.copy(), "ref_cy": inst.ref_cy.copy(), "ref_cz": inst.ref_cz.copy(),
                "ref_cur": inst.ref_currents.copy(),
            })
    # Prioritize DESC built-ins first, then stratified QUASR across categories
    ood_ordered = sorted(
        ood_i,
        key=lambda x: (
            0 if x.source == "desc_builtin" else 1,
            {"qa_qh": 0, "high_order": 1, "unseen_topology": 2, "extreme_geom": 3}.get(x.category, 4),
            x.instance_id,
        ),
    )
    for inst in ood_ordered:
        if inst.ref_cx is None or inst.ncoils > 10 or inst.ncoils < 3 or inst.nfp > 6:
            continue
        R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
        g_ood.append({
            "id": inst.instance_id, "source": f"{inst.source}_{inst.category}", "geom_split": "G-OOD",
            "nfp": int(inst.nfp), "ncoils": int(inst.ncoils), "sym": True,
            "minor_radius": float(inst.minor_radius), "R0": R0,
            "r_cos": inst.r_cos.copy(), "z_sin": inst.z_sin.copy(), "reqs": inst.reqs.copy(),
            "ref_cx": inst.ref_cx.copy(), "ref_cy": inst.ref_cy.copy(), "ref_cz": inst.ref_cz.copy(),
            "ref_cur": inst.ref_currents.copy(),
        })
    return g_id, g_ood


def _build_finite_beta_records(g_id: list[dict[str, Any]], g_ood: list[dict[str, Any]], cache_p: Path) -> list[dict[str, Any]]:
    """Build or reuse 8 real DESC finite-beta virtual-casing equilibria (4 G-OOD + 4 G-ID holdout QI)."""
    if cache_p.exists() and cache_p.stat().st_size > 2048:
        with cache_p.open("rb") as f:
            recs = pickle.load(f)
        if len(recs) >= 8:
            print(f"[FB-POOL] Reusing cached {len(recs)} finite-beta equilibria from {cache_p}", flush=True)
            return recs

    from desc.equilibrium import Equilibrium
    from desc.grid import LinearGrid
    from desc.integrals import compute_B_plasma
    from desc.profiles import PowerSeriesProfile

    # 1. Start with our 4 already-verified G-OOD finite-beta equilibria from finite_beta_probe.pkl!
    existing_p = paths.DATA_CACHE_DIR / "finite_beta_probe.pkl"
    fb_recs: list[dict[str, Any]] = []
    ood_by_short = {
        "W7X_beta2.5": ("desc_w7x", "G-OOD"),
        "NCSX_beta3.5": ("desc_ncsx_qa_qh", "G-OOD"),
        "precise_QA_beta2.5": ("desc_precise_qa_qa_qh", "G-OOD"),
        "HSX_beta2.0": ("desc_hsx_qa_qh", "G-OOD"),
    }
    ood_map = {x["id"]: x for x in g_ood}
    if existing_p.exists():
        with existing_p.open("rb") as f:
            ex_list = pickle.load(f)
        for er in ex_list:
            oid, gsplit = ood_by_short.get(er["name"], (er["name"], "G-OOD"))
            base = ood_map.get(oid)
            if base is None:
                continue
            R0 = abs(float(er["r_cos"][0, (er["r_cos"].shape[1] - 1) // 2]))
            # CRITICAL: Scale R0=1 normalized reference coils cleanly into physical meters of `er`!
            scale_r = R0 / max(float(base["R0"]), 1e-12)
            ref_cx_s = np.asarray(base["ref_cx"], dtype=np.float64) * scale_r
            ref_cy_s = np.asarray(base["ref_cy"], dtype=np.float64) * scale_r
            ref_cz_s = np.asarray(base["ref_cz"], dtype=np.float64) * scale_r
            pts_chk, _, _, _ = rb.eval_fourier_coils(ref_cx_s, ref_cy_s, ref_cz_s, n_pts=32)
            r_mean_chk = float(np.mean(np.hypot(pts_chk[:, :, 0], pts_chk[:, :, 1])))
            assert abs(r_mean_chk / max(R0, 1e-8) - 1.0) < 0.35, f"Unscaled ref coils for {oid}: mean_R={r_mean_chk} vs R0={R0}"
            fb_recs.append({
                "id": f"fb_{oid}", "source": base["source"], "geom_split": gsplit,
                "nfp": int(er["nfp"]), "ncoils": int(er["ncoils"]), "sym": True,
                "minor_radius": float(er["minor_radius"]), "R0": R0,
                "r_cos": er["r_cos"], "z_sin": er["z_sin"], "reqs": np.asarray(er["reqs"], dtype=np.float64),
                "ref_cx": ref_cx_s, "ref_cy": ref_cy_s, "ref_cz": ref_cz_s, "ref_cur": np.asarray(base["ref_cur"], dtype=np.float64).copy(),
                "beta_avg": float(er["beta_avg"]),
                "fb_xyz": er["xyz"], "fb_nrm": er["nrm"], "fb_da": er["da"],
                "fb_B_eq": er["B_eq"], "fb_B_plasma": er["B_plasma"],
            })

    # 2. Solve 4 unseen G-ID is_holdout QI equilibria at <beta> ~ 2.5-3.0% in DESC!
    picked_nfps = set()
    for cand in g_id:
        if len(fb_recs) >= 8:
            break
        nf = int(cand["nfp"])
        if nf in picked_nfps and len(picked_nfps) < 4:
            continue
        try:
            dsurf = rb.build_desc_surface(cand["r_cos"], cand["z_sin"], nfp=nf, sym=True)
            eq0 = Equilibrium(surface=dsurf, L=6, M=6, N=6, Psi=1.0, check_orientation=False)
            eq0.solve(verbose=0, maxiter=50)
            B_mag0 = np.asarray(eq0.compute("|B|")["|B|"], dtype=np.float64)
            p_mag = float(np.mean(B_mag0 * B_mag0)) / (2.0 * 4.0e-7 * math.pi)
            target_beta = 0.028
            p0 = 2.0 * target_beta * p_mag
            eq = eq0.copy()
            eq.pressure = PowerSeriesProfile([p0, 0.0, -p0])
            eq.solve(verbose=0, maxiter=60)
            beta_avg = float(np.asarray(eq.compute("<beta>_vol")["<beta>_vol"]))
            if not (0.015 <= beta_avg <= 0.065):
                continue
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            grid_eval = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=nf, sym=False)
            grid_src = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=nf, sym=False)
            dat_e = eq.compute(["R", "phi", "Z", "B", "n_rho", "|e_theta x e_zeta|"], grid=grid_eval)
            R_e, phi_e, Z_e = np.asarray(dat_e["R"]), np.asarray(dat_e["phi"]), np.asarray(dat_e["Z"])
            cph, sph = np.cos(phi_e), np.sin(phi_e)
            xyz_e = np.stack([R_e * cph, R_e * sph, Z_e], axis=-1)
            B_cyl = np.asarray(dat_e["B"])
            B_eq_xyz = np.stack([B_cyl[:, 0] * cph - B_cyl[:, 1] * sph, B_cyl[:, 0] * sph + B_cyl[:, 1] * cph, B_cyl[:, 2]], axis=-1)
            n_cyl = np.asarray(dat_e["n_rho"])
            n_xyz = np.stack([n_cyl[:, 0] * cph - n_cyl[:, 1] * sph, n_cyl[:, 0] * sph + n_cyl[:, 1] * cph, n_cyl[:, 2]], axis=-1)
            n_xyz = n_xyz / np.maximum(np.linalg.norm(n_xyz, axis=-1, keepdims=True), 1e-12)
            da_e = np.asarray(dat_e["|e_theta x e_zeta|"])
            Bp_cyl = np.asarray(compute_B_plasma(eq, eval_grid=grid_eval, source_grid=grid_src))
            Bp_xyz = np.stack([Bp_cyl[:, 0] * cph - Bp_cyl[:, 1] * sph, Bp_cyl[:, 0] * sph + Bp_cyl[:, 1] * cph, Bp_cyl[:, 2]], axis=-1)
            bn_pl = np.abs(np.sum(Bp_xyz * n_xyz, axis=-1)) / np.maximum(np.linalg.norm(B_eq_xyz, axis=-1), 1e-8)
            bn_max = float(np.max(bn_pl))
            if not (0.015 <= bn_max <= 0.12):
                print(f"  [FB G-ID REJECT] {cand['id']:26s} non-physical/unnested max|Bp.n|/|B|={bn_max:.4f}", flush=True)
                continue
            print(f"  [FB G-ID] {cand['id']:26s} nfp={nf} <beta>={100*beta_avg:.2f}% max|Bp.n|/|B|={bn_max:.4f}", flush=True)
            picked_nfps.add(nf)
            fb_recs.append({
                "id": f"fb_{cand['id']}", "source": cand["source"], "geom_split": "G-ID",
                "nfp": nf, "ncoils": int(cand["ncoils"]), "sym": True,
                "minor_radius": a_val, "R0": cand["R0"],
                "r_cos": cand["r_cos"], "z_sin": cand["z_sin"], "reqs": cand["reqs"].copy(),
                "ref_cx": cand["ref_cx"], "ref_cy": cand["ref_cy"], "ref_cz": cand["ref_cz"], "ref_cur": cand["ref_cur"],
                "beta_avg": beta_avg,
                "fb_xyz": xyz_e, "fb_nrm": n_xyz, "fb_da": da_e,
                "fb_B_eq": B_eq_xyz, "fb_B_plasma": Bp_xyz,
            })
        except Exception as exc:
            print(f"  [FB G-ID SKIP] {cand['id']}: {exc}", flush=True)

    cache_p.parent.mkdir(parents=True, exist_ok=True)
    with cache_p.open("wb") as f:
        pickle.dump(fb_recs, f)
    print(f"[FB-POOL] Cached {len(fb_recs)} real finite-beta equilibria -> {cache_p}", flush=True)
    return fb_recs


# =============================================================================
# 2. Task Specification Factory + Dual Pre-Freeze Certification (Gates A & B)
# =============================================================================

def _measure_unconstrained_baseline_props(cand: dict[str, Any], cx, cy, cz, cur) -> dict[str, Any]:
    """Measure unconstrained coil properties on a candidate boundary for exact non-trivial cap calibration."""
    pts_u, d1_u, d2_u, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=128)
    pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=cand["nfp"], sym=True)
    a = float(cand["minor_radius"])
    R0 = float(cand["R0"])

    # Outboard equatorial point of Coil 0 (largest R where |Z| is small)
    R_c0 = np.sqrt(pts_u[0, :, 0] ** 2 + pts_u[0, :, 1] ** 2)
    Z_c0 = pts_u[0, :, 2]
    idx_out = int(np.argmax(R_c0 - 1.5 * np.abs(Z_c0)))
    p_out = pts_u[0, idx_out]
    phi_out = float(math.atan2(p_out[1], p_out[0]))

    # Top vertical point of Coil 0/1 (largest +Z) for divertor pumping duct placement
    ci_div = 1 if pts_u.shape[0] >= 2 else 0
    idx_top = int(np.argmax(pts_u[ci_div, :, 2]))
    p_top = pts_u[ci_div, idx_top]
    r_top = float(math.hypot(p_top[0], p_top[1]))
    phi_top = float(math.atan2(p_top[1], p_top[0]))
    z_top = float(p_top[2])

    cl_s = scfm.extract_surface_cloud(cand["r_cos"], cand["z_sin"], nfp=cand["nfp"], sym=True, n_th=16, n_ze=20, minor_radius=a, canonical_arclength=False)
    r_wp_a = min(0.08, 0.35 * max(float(cand["reqs"][0]), 0.18))
    em = cood.eval_lha2023_hts_em_np(cx, cy, cz, cur, cl_s["surf_xyz"] * R0, cl_s["surf_da"], nfp=cand["nfp"], minor_radius=a, r_wp_over_a=r_wp_a, sym=True, n_pts=96)
    st = cood.eval_rebco_centroid_strain_np(pts_u, d1_u, d2_u, minor_radius=a)
    pl = rb.coil_planarity_metrics(pts_u, minor_radius=a, d1=d1_u, d2=d2_u)
    dt_p = 2.0 * math.pi / 128.0
    max_len_a = float(np.max(np.sum(np.linalg.norm(d1_u, axis=-1), axis=-1) * dt_p / a))

    # Max plasma R & Z on surface cloud for port/divertor origin strictly outside plasma
    s_phys = cl_s["surf_xyz"] * R0
    r_pl_max = float(np.max(np.sqrt(s_phys[:, 0] ** 2 + s_phys[:, 1] ** 2)))
    z_pl_max = float(np.max(np.abs(s_phys[:, 2])))

    return {
        "phi_out": phi_out,
        "r_port_0": r_pl_max + 0.48 * a,
        "phi_top": phi_top,
        "r_div_0": r_top,
        "z_div_0": max(z_pl_max + 0.30 * a, z_top - 0.12 * a),
        "z_pl_max": z_pl_max,
        "r_wp_a": r_wp_a,
        "b_surf_max": em["b_surf_max"],
        "f_lorentz_max": em["f_lorentz_max"],
        "rebco_strain": st["max_strain"],
        "dperp_max": float(pl["max_dperp_over_a"]),
        "max_len_a": max_len_a,
        "pts_all": pts_all,
        "pts_u": pts_u,
    }


def _select_shared_port_and_div_geom(
    cand: dict[str, Any],
    p_ref: dict[str, Any],
    p_vac: dict[str, Any],
    port_r: float,
    div_r: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Place equatorial port & top divertor duct where BOTH C_ref and C_vac collide (handles toroidal phase offsets!)."""
    R0 = float(cand["R0"])
    a = float(cand["minor_radius"])
    nfp = int(cand["nfp"])
    r_port_0 = float(p_ref["r_port_0"])

    # 1. Scan 48 outboard equatorial angles in [0, 2*pi/nfp) and minimize max(d(C_ref), d(C_vac))
    phis = np.linspace(0.0, 2.0 * math.pi / float(nfp), 48, endpoint=False)
    best_phi = float(p_ref["phi_out"])
    best_d = 1e9
    for ph in phis:
        gv = cood.build_port_geom_vec(r_port_0 / R0, 0.0, float(ph), radius_a=port_r, direction="radial")
        dr = cood.eval_cad_keepout_np(p_ref["pts_all"], gv, R0, a)
        dv = cood.eval_cad_keepout_np(p_vac["pts_all"], gv, R0, a)
        dm = max(dr, dv)
        if dm < best_d:
            best_d = dm
            best_phi = float(ph)
    port_geom = cood.build_port_geom_vec(r_port_0 / R0, 0.0, best_phi, radius_a=port_r, direction="radial")

    # 2. Scan top-crown candidate points from BOTH C_ref and C_vac (plus midpoints) for vertical divertor duct
    cand_pts = []
    for pr in (p_ref, p_vac):
        pu = pr["pts_u"]
        for ci in range(pu.shape[0]):
            iz = int(np.argmax(pu[ci, :, 2]))
            cand_pts.append(pu[ci, iz])
    # Also include pairwise midpoints between top crowns of C_ref and C_vac
    n_c = len(cand_pts)
    mids = []
    for i in range(n_c):
        for j in range(i + 1, n_c):
            mids.append(0.5 * (cand_pts[i] + cand_pts[j]))
    cand_pts.extend(mids)

    best_div = cood.build_port_geom_vec(p_ref["r_div_0"] / R0, p_ref["z_div_0"] / R0, p_ref["phi_top"], radius_a=div_r, direction="vertical_up")
    best_dd = 1e9
    z_pl_max = float(p_ref["z_pl_max"])
    for pt in cand_pts:
        rt = float(math.hypot(pt[0], pt[1]))
        ph = float(math.atan2(pt[1], pt[0]))
        zt = max(z_pl_max + 0.30 * a, float(pt[2]) - 0.12 * a)
        gv = cood.build_port_geom_vec(rt / R0, zt / R0, ph, radius_a=div_r, direction="vertical_up")
        dr = cood.eval_cad_keepout_np(p_ref["pts_all"], gv, R0, a)
        dv = cood.eval_cad_keepout_np(p_vac["pts_all"], gv, R0, a)
        dm = max(dr, dv)
        if dm < best_dd:
            best_dd = dm
            best_div = gv
    return port_geom, best_div


def _make_task_spec_for_subfamily(
    cand: dict[str, Any],
    subfamily: str,
    p_ref: dict[str, Any],
    p_vac: dict[str, Any],
    relax_scale: float = 1.0,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Construct exact non-trivial `ConstraintSpec` and engineering `reqs` for a given subfamily."""
    spec = cood.make_empty_constraint_spec_np()
    rq = np.asarray(cand["reqs"], dtype=np.float64).copy()
    # Clean realistic reactor base floors while allowing room for unseen engineering trade-offs
    rq[0] = max(min(rq[0], 0.35), 0.18)
    rq[1] = max(min(rq[1], 0.90), 0.45)
    rq[2] = max(rq[2], 4.5)
    rq[3] = max(rq[3], 0.025)

    R0 = float(cand["R0"])
    r_wp_a = float(p_ref["r_wp_a"])
    # Anchor port/divertor where BOTH C_ref and C_vac collide (handles G-OOD toroidal phase offsets cleanly!)
    port_r = max(0.28, min(0.42, 0.38 / relax_scale))
    div_r = max(0.27, min(0.40, 0.36 / relax_scale))
    spec["port_geom"], spec["div_geom"] = _select_shared_port_and_div_geom(cand, p_ref, p_vac, port_r=port_r, div_r=div_r)

    b_min = min(p_ref["b_surf_max"], p_vac["b_surf_max"])
    f_min = min(p_ref["f_lorentz_max"], p_vac["f_lorentz_max"])
    st_min = min(p_ref["rebco_strain"], p_vac["rebco_strain"])
    dp_min = min(p_ref["dperp_max"], p_vac["dperp_max"])
    len_base = max(p_ref["max_len_a"], p_vac["max_len_a"])

    # Tight physically authentic caps (respecting Ampere's Law on straight-wire B_surf while
    # guaranteeing >= 19% Gate B violation on f_lorentz, rebco_strain, d_perp, and >= 40% on ports!)
    b_cap = b_min * min(0.935, 0.89 * relax_scale)
    f_cap = f_min * min(0.84, 0.78 * relax_scale)
    st_cap = st_min * min(0.84, 0.72 * relax_scale)
    dp_cap = max(0.45, dp_min * min(0.84, 0.74 * relax_scale))
    # Strict cost cap on planar_cost (1.08x), anti-ballooning guard on port/divertor (1.24x)
    len_mult = 1.08 if "planar" in subfamily else 1.24
    len_cap = len_base * (len_mult * relax_scale)

    spec["em_caps"] = np.array([r_wp_a, b_cap, f_cap, cood.MIN_CURRENT_RMS_RATIO_GATE], dtype=np.float32)
    spec["mech_caps"] = np.array([st_cap, dp_cap, len_cap, 0.0], dtype=np.float32)

    if subfamily == "port_equatorial":
        spec["active_mask"][0] = 1.0
        spec["active_mask"][5] = 1.0  # anti-ballooning length budget!
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(rq[3], 0.028)
    elif subfamily == "divertor_duct":
        spec["active_mask"][1] = 1.0
        spec["active_mask"][5] = 1.0
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(rq[3], 0.028)
    elif subfamily == "hts_em_load":
        spec["active_mask"][2] = 1.0
    elif subfamily == "rebco_strain":
        spec["active_mask"][3] = 1.0
    elif subfamily == "planar_cost":
        spec["active_mask"][4] = 1.0
        spec["active_mask"][5] = 1.0
    elif subfamily == "comp_port_planar":
        spec["active_mask"][0] = 1.0
        spec["active_mask"][4] = 1.0
        spec["active_mask"][5] = 1.0
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(rq[3], 0.030)
    elif subfamily == "comp_em_strain":
        spec["active_mask"][2] = 1.0
        spec["active_mask"][3] = 1.0
        rq[3] = max(rq[3], 0.030)
    elif subfamily == "comp_port_em":
        spec["active_mask"][0] = 1.0
        spec["active_mask"][2] = 1.0
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(rq[3], 0.032)
    elif subfamily == "comp_port_planar_strain":
        spec["active_mask"][0] = 1.0
        spec["active_mask"][3] = 1.0
        spec["active_mask"][4] = 1.0
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(rq[3], 0.034)
    elif subfamily == "fb_pure":
        rq[3] = max(0.014, min(0.038, rq[3] * relax_scale))
    elif subfamily == "fb_port":
        spec["active_mask"][0] = 1.0
        rq[0] = max(min(rq[0], 0.24), 0.18)
        rq[3] = max(0.026, min(0.042, 0.032 * relax_scale))
    elif subfamily == "fb_planar":
        spec["active_mask"][4] = 1.0
        rq[3] = max(0.025, min(0.040, 0.030 * relax_scale))
    elif subfamily == "fb_strain":
        spec["active_mask"][3] = 1.0
        rq[3] = max(0.025, min(0.040, 0.030 * relax_scale))
    else:
        raise ValueError(f"Unknown subfamily={subfamily!r}")

    return spec, rq


def _build_one_axis_shard(args, axis_target: str) -> int:
    """Build & dual-certify ONE axis shard cleanly in its own isolated subprocess (3x parallel, zero mmap bloat!)."""
    _init_jax_gpu(x64=False)
    from desc.equilibrium import Equilibrium
    from scripts.train_agla_flow import make_agla_predictor

    t0 = time.time()
    g_id, g_ood = _load_candidate_pools()
    fb_cache_p = paths.DATA_CACHE_DIR / "cood_finite_beta_pool_8.pkl"
    fb_pool = _build_finite_beta_records(g_id, g_ood, fb_cache_p) if axis_target == "finite_beta" else []

    pred_v25, _, _ = make_agla_predictor(
        Path(args.v25_ckpt), fb_steps=2, skip_if_feasible=True, tighten_loose_reqs=True, k_select=1, temp_z0=1.0, fp32_exact=True,
    )
    opt_cert = cood.make_frozen_constrained_f64_optimizer(p_bs=48, p_geom=48, n_inner=5, cg_iters=4, damping=0.05, dtype_str="float32")
    vac_cache: dict[str, tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any], dict[str, Any]]] = {}

    def _get_props(cand: dict[str, Any]):
        cid = cand["id"]
        if cid not in vac_cache:
            (vx, vy, vz, vcur), _ = pred_v25(cand["r_cos"], cand["z_sin"], cand["reqs"], cand["nfp"], cand["ncoils"], seed=700, minor_radius=cand["minor_radius"])
            p_ref = _measure_unconstrained_baseline_props(cand, cand["ref_cx"], cand["ref_cy"], cand["ref_cz"], cand["ref_cur"])
            p_vac = _measure_unconstrained_baseline_props(cand, vx, vy, vz, vcur)
            vac_cache[cid] = ((vx, vy, vz, vcur), p_ref, p_vac)
        return vac_cache[cid]

    all_slots: dict[str, list[tuple[str, str, int]]] = {
        "cad_keepout": [("port_equatorial", "G-ID", 3), ("divertor_duct", "G-ID", 3), ("port_equatorial", "G-OOD", 3), ("divertor_duct", "G-OOD", 3)],
        "hts_em_load": [("hts_em_load", "G-ID", 6), ("hts_em_load", "G-OOD", 6)],
        "rebco_strain": [("rebco_strain", "G-ID", 6), ("rebco_strain", "G-OOD", 6)],
        "planar_cost": [("planar_cost", "G-ID", 6), ("planar_cost", "G-OOD", 6)],
        "composed": [
            ("comp_port_planar", "G-ID", 2), ("comp_em_strain", "G-ID", 2), ("comp_port_em", "G-ID", 2), ("comp_port_planar_strain", "G-ID", 2),
            ("comp_port_planar", "G-OOD", 2), ("comp_em_strain", "G-OOD", 2), ("comp_port_em", "G-OOD", 2), ("comp_port_planar_strain", "G-OOD", 2),
        ],
        "finite_beta": [
            ("fb_port", "G-ID", 1), ("fb_planar", "G-ID", 1), ("fb_pure", "G-ID", 2),
            ("fb_port", "G-OOD", 1), ("fb_planar", "G-OOD", 1), ("fb_pure", "G-OOD", 2),
        ],
    }
    ax_offset = cood.COOD_AXES.index(axis_target) * 7
    certified: list[cood.ConstraintOODInstance] = []
    cert_log: list[dict[str, Any]] = []
    used_ids: set[str] = set()

    for subfam, gsplit, target_cnt in all_slots[axis_target]:
        if axis_target == "finite_beta":
            pool = [r for r in fb_pool if r["geom_split"] == gsplit and r["id"] not in used_ids]
        else:
            raw_pool = g_id if gsplit == "G-ID" else g_ood
            st_off = (ax_offset + len(certified)) % len(raw_pool)
            pool = raw_pool[st_off:] + raw_pool[:st_off]

        got = 0
        max_tries = 42 if axis_target != "finite_beta" else len(pool)
        # On finite_beta, allow clean physically authentic fallback (fb_port -> fb_strain, or fb_pure -> fb_strain)
        # so every G-ID / G-OOD finite-beta task passes BOTH Gate A AND strict Gate B on properly scaled C_ref!
        if subfam == "fb_port":
            subfam_try_list = ["fb_port", "fb_strain"]
        elif subfam == "fb_pure":
            subfam_try_list = ["fb_pure", "fb_strain"]
        else:
            subfam_try_list = [subfam]
        for active_sf in subfam_try_list:
            if got >= target_cnt:
                break
            tries = 0
            for cand in pool:
                if got >= target_cnt or tries >= max_tries:
                    break
                if cand["id"] in used_ids:
                    continue
                tries += 1

                # Hard physical scale guard: ensure ref coils match cand['R0'] (prevents unscaled R0=1 bugs!)
                pts_rchk, _, _, _ = rb.eval_fourier_coils(cand["ref_cx"], cand["ref_cy"], cand["ref_cz"], n_pts=32)
                r_m_chk = float(np.mean(np.hypot(pts_rchk[:, :, 0], pts_rchk[:, :, 1])))
                assert abs(r_m_chk / max(float(cand["R0"]), 1e-8) - 1.0) < 0.40, (
                    f"Scale mismatch on {cand['id']}: ref mean R={r_m_chk:.4f} vs R0={cand['R0']:.4f}"
                )

                (vx, vy, vz, vcur), p_ref, p_vac = _get_props(cand)
                eq = Equilibrium(surface=rb.build_desc_surface(cand["r_cos"], cand["z_sin"], nfp=cand["nfp"], sym=True), check_orientation=False, ensure_nested=False)
                ax_xyz = rb.extract_magnetic_axis_xyz(eq)
                min_gate_b = 0.145 if ("em" in active_sf or "fb_" in active_sf or "comp_" in active_sf) else 0.195
                accepted_inst = None

                for relax in (1.00, 1.08, 1.16):
                    spec, rq = _make_task_spec_for_subfamily(cand, active_sf, p_ref, p_vac, relax_scale=relax)
                    has_fb = (axis_target == "finite_beta")
                    draft = cood.ConstraintOODInstance(
                        instance_id=f"cood_{axis_target}_{len(certified):02d}_{active_sf}_{cand['id']}",
                        axis=axis_target, subfamily=active_sf, geom_split=gsplit, source=cand["source"],
                        nfp=int(cand["nfp"]), ncoils=int(cand["ncoils"]), sym=True,
                        minor_radius=float(cand["minor_radius"]), R0=float(cand["R0"]),
                        r_cos=cand["r_cos"], z_sin=cand["z_sin"], reqs=rq, spec=spec,
                        ref_cx=cand["ref_cx"], ref_cy=cand["ref_cy"], ref_cz=cand["ref_cz"], ref_cur=cand["ref_cur"],
                        cert_cx=cand["ref_cx"], cert_cy=cand["ref_cy"], cert_cz=cand["ref_cz"], cert_cur=cand["ref_cur"],
                        has_finite_beta=has_fb, beta_avg=float(cand.get("beta_avg", 0.0)),
                        fb_xyz=cand.get("fb_xyz"), fb_nrm=cand.get("fb_nrm"), fb_da=cand.get("fb_da"),
                        fb_B_eq=cand.get("fb_B_eq"), fb_B_plasma=cand.get("fb_B_plasma"),
                    )

                    # Fast pure-NumPy pre-check of Gate B before invoking DESC or CG-GN!
                    am = spec["active_mask"]
                    if not has_fb:
                        def _fast_viol(pr):
                            vs = []
                            if am[0] > 0.5:
                                d = cood.eval_cad_keepout_np(pr["pts_all"], spec["port_geom"], cand["R0"], cand["minor_radius"])
                                vs.append(max(0.0, (float(spec["port_geom"][7]) - d) / float(spec["port_geom"][7])))
                            if am[1] > 0.5:
                                d = cood.eval_cad_keepout_np(pr["pts_all"], spec["div_geom"], cand["R0"], cand["minor_radius"])
                                vs.append(max(0.0, (float(spec["div_geom"][7]) - d) / float(spec["div_geom"][7])))
                            if am[2] > 0.5:
                                vs.append(max(0.0, (pr["b_surf_max"] - float(spec["em_caps"][1])) / float(spec["em_caps"][1]), (pr["f_lorentz_max"] - float(spec["em_caps"][2])) / float(spec["em_caps"][2])))
                            if am[3] > 0.5:
                                vs.append(max(0.0, (pr["rebco_strain"] - float(spec["mech_caps"][0])) / float(spec["mech_caps"][0])))
                            if am[4] > 0.5:
                                vs.append(max(0.0, (pr["dperp_max"] - float(spec["mech_caps"][1])) / float(spec["mech_caps"][1])))
                            return max(vs) if vs else 0.0
                        if min(_fast_viol(p_ref), _fast_viol(p_vac)) < min_gate_b:
                            continue
                    else:
                        ev_ref_fb = cood.verify_constraint_ood_exact_np(draft, cand["ref_cx"], cand["ref_cy"], cand["ref_cz"], cand["ref_cur"], eq=eq, ax_xyz=ax_xyz)
                        ev_vac_fb = cood.verify_constraint_ood_exact_np(draft, vx, vy, vz, vcur, eq=eq, ax_xyz=ax_xyz)
                        if active_sf == "fb_pure":
                            min_fb_vac = min(ev_ref_fb["fe"], ev_vac_fb["fe"])
                            rq_fb = rq.copy()
                            # Guarantees >= 18% true finite-beta Gate B violation on BOTH scaled C_ref and C_vac!
                            rq_fb[3] = max(0.008, min(0.040, min_fb_vac / 1.18))
                            draft.reqs = rq_fb

                    # GATE A: Run frozen constrained CG-GN from C_ref & C_vac (independent of CA-AGLA!)
                    n_cert_st = 65 if has_fb else 55
                    best_ev = None
                    best_coils = None
                    best_src = ""
                    for s_name, sx0, sy0, sz0, scur0 in [("vac", vx, vy, vz, vcur), ("ref", cand["ref_cx"], cand["ref_cy"], cand["ref_cz"], cand["ref_cur"])]:
                        snaps = opt_cert(draft, sx0, sy0, sz0, scur0, checkpoints=(n_cert_st,))
                        cx_w, cy_w, cz_w, cur_w, _ = snaps[n_cert_st]
                        ev_w = cood.verify_constraint_ood_exact_np(draft, cx_w, cy_w, cz_w, cur_w, eq=eq, ax_xyz=ax_xyz)
                        if ev_w["comb_strict"]:
                            best_ev = ev_w
                            best_coils = (cx_w, cy_w, cz_w, cur_w)
                            best_src = s_name
                            break

                    if best_ev is not None and best_ev["comb_strict"] and best_coils is not None:
                        # Exact high-res DESC 80x80 Gate B audit on BOTH C_ref and C_vac!
                        ev_ref = cood.verify_constraint_ood_exact_np(draft, cand["ref_cx"], cand["ref_cy"], cand["ref_cz"], cand["ref_cur"], eq=eq, ax_xyz=ax_xyz)
                        ev_vac = cood.verify_constraint_ood_exact_np(draft, vx, vy, vz, vcur, eq=eq, ax_xyz=ax_xyz)
                        viol_ref = float(ev_ref["max_con_rel_viol"])
                        viol_vac = float(ev_vac["max_con_rel_viol"])
                        if (not ev_ref["con_strict"]) and (not ev_vac["con_strict"]) and (min(viol_ref, viol_vac) >= min_gate_b):
                            draft.cert_cx, draft.cert_cy, draft.cert_cz, draft.cert_cur = best_coils
                            draft.cert_meta = {
                                "gate_a_certified": True,
                                "gate_b_nontrivial": True,
                                "witness_start": best_src,
                                "relax_scale": relax,
                                "ref_max_con_rel_viol": viol_ref,
                                "vac_max_con_rel_viol": viol_vac,
                                "ref_con_strict": bool(ev_ref["con_strict"]),
                                "vac_con_strict": bool(ev_vac["con_strict"]),
                                "cert_fe": float(best_ev["fe"]),
                                "cert_comb_score": float(best_ev["comb_score"]),
                                "cert_con_metrics": best_ev["con_metrics"],
                                "cert_all_8_gates": bool(best_ev["all_8_gates"]),
                            }
                            accepted_inst = draft
                            break

                if accepted_inst is not None:
                    certified.append(accepted_inst)
                    used_ids.add(cand["id"])
                    got += 1
                    cm = accepted_inst.cert_meta
                    print(
                        f"  [{axis_target:12s} {len(certified):02d}] {active_sf:22s} | {gsplit:5s} | {cand['id'][:22]:22s} | "
                        f"GateB(ref={cm['ref_max_con_rel_viol']:.2f}, vac={cm['vac_max_con_rel_viol']:.2f}) | "
                        f"GateA(src={cm['witness_start']}, fe={cm['cert_fe']:.4f}, 8/8=True)",
                        flush=True,
                    )
                    cert_log.append({"instance_id": accepted_inst.instance_id, "axis": axis_target, "subfamily": active_sf, "geom_split": gsplit, **cm})
        if got < target_cnt:
            print(f"  [WARN {axis_target}] ({subfam}, {gsplit}) got {got}/{target_cnt}", flush=True)

    shard_npz = Path(args.suite_npz).parent / f"cood_shard_{axis_target}.npz"
    cood.save_constraint_ood_suite_npz(shard_npz, certified, {"axis": axis_target, "n": len(certified), "elapsed_s": round(time.time() - t0, 1), "records": cert_log})
    print(f"  [AXIS SHARD DONE {axis_target}] certified={len(certified)} in {time.time()-t0:.1f}s -> {shard_npz}", flush=True)
    return 0


def build_and_certify_suite(args) -> int:
    """Orchestrate 6 parallel axis build shards -> merge into frozen `constraint_ood_suite_v1.npz`."""
    if args.build_axis:
        return _build_one_axis_shard(args, str(args.build_axis))

    t0 = time.time()
    out_npz = Path(args.suite_npz)
    # Pre-build/verify finite-beta 8-equilibrium cache once before parallel launch
    fb_cache_p = paths.DATA_CACHE_DIR / "cood_finite_beta_pool_8.pkl"
    if not (fb_cache_p.exists() and fb_cache_p.stat().st_size > 2048):
        g_id, g_ood = _load_candidate_pools()
        _build_finite_beta_records(g_id, g_ood, fb_cache_p)

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    queue = []
    for ax in cood.COOD_AXES:
        sp = out_npz.parent / f"cood_shard_{ax}.npz"
        if args.resume and sp.exists() and sp.stat().st_size > 1024:
            print(f"  [RESUME BUILD] Reusing {sp}", flush=True)
            continue
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--mode", "build", "--build-axis", ax,
            "--suite-npz", str(out_npz), "--v25-ckpt", str(args.v25_ckpt),
        ]
        queue.append((ax, sp, cmd))

    active: list[tuple[str, Path, subprocess.Popen]] = []
    while queue or active:
        while queue and len(active) < 3:
            ax, sp, cmd = queue.pop(0)
            print(f"  [LAUNCH BUILD AXIS] {ax}", flush=True)
            active.append((ax, sp, subprocess.Popen(cmd, env=env)))
        time.sleep(1.0)
        still = []
        for ax, sp, proc in active:
            rc = proc.poll()
            if rc is None:
                still.append((ax, sp, proc))
            else:
                if rc != 0:
                    raise RuntimeError(f"Build axis {ax} failed with rc={rc}")
        active = still

    # Merge all 6 axis shards cleanly with sequential canonical instance IDs!
    certified: list[cood.ConstraintOODInstance] = []
    cert_log: list[dict[str, Any]] = []
    for ax in cood.COOD_AXES:
        sp = out_npz.parent / f"cood_shard_{ax}.npz"
        insts_a, meta_a = cood.load_constraint_ood_suite_npz(sp)
        for inst in insts_a:
            new_id = f"cood_{len(certified):03d}_{inst.axis}_{inst.subfamily}_{inst.instance_id.split(inst.subfamily + '_')[-1]}"
            inst.instance_id = new_id
            certified.append(inst)
            cert_log.append({"instance_id": new_id, "axis": inst.axis, "subfamily": inst.subfamily, "geom_split": inst.geom_split, **inst.cert_meta})

    suite_meta = {
        "name": "Constraint-OOD-Bench v1.0",
        "version": "1.0",
        "n_instances": len(certified),
        "n_gid": sum(1 for x in certified if x.geom_split == "G-ID"),
        "n_good": sum(1 for x in certified if x.geom_split == "G-OOD"),
        "by_axis": {ax: sum(1 for x in certified if x.axis == ax) for ax in cood.COOD_AXES},
        "gate_a_pass_rate": float(np.mean([x.cert_meta["gate_a_certified"] for x in certified])) if certified else 0.0,
        "gate_b_pass_rate": float(np.mean([x.cert_meta["gate_b_nontrivial"] for x in certified])) if certified else 0.0,
        "min_ref_rel_viol": float(min(x.cert_meta["ref_max_con_rel_viol"] for x in certified)) if certified else 0.0,
        "min_vac_rel_viol": float(min(x.cert_meta["vac_max_con_rel_viol"] for x in certified)) if certified else 0.0,
        "allowed_train_aux_constraints": list(cood.ALLOWED_TRAIN_AUX_CONSTRAINTS),
        "reserved_test_only_constraints": list(cood.RESERVED_TEST_ONLY_CONSTRAINTS),
        "elapsed_build_s": round(time.time() - t0, 1),
    }
    cood.save_constraint_ood_suite_npz(out_npz, certified, suite_meta)
    audit_p = paths.DATA_CACHE_DIR / "constraint_ood_suite_v1_cert_audit.json"
    audit_p.write_text(json.dumps({"meta": suite_meta, "records": cert_log}, indent=2), encoding="utf-8")
    print(f"[BUILD COMPLETE] Certified {len(certified)} instances (G-ID={suite_meta['n_gid']}, G-OOD={suite_meta['n_good']}) -> {out_npz} in {suite_meta['elapsed_build_s']}s", flush=True)
    print("  by_axis:", json.dumps(suite_meta["by_axis"]), flush=True)
    return 0


# =============================================================================
# 3. Honest 5-Baseline Evaluation Engine (Isolated Subprocess Slices!)
# =============================================================================

def _make_bn_target_fn_for_inst(inst: cood.ConstraintOODInstance, cx0, cy0, cz0, cur0):
    if not inst.has_finite_beta or inst.fb_xyz is None:
        return None
    from desc.grid import LinearGrid

    cs_desc = rb.build_desc_coilset(cx0, cy0, cz0, cur0, nfp=inst.nfp, sym=inst.sym)
    B_c0 = np.asarray(cs_desc.compute_magnetic_field(inst.fb_xyz, source_grid=LinearGrid(N=128), basis="xyz"), dtype=np.float64)
    bn_ref, _, _ = ca.compute_finite_beta_bn_target_np(B_c0, inst.fb_B_eq, inst.fb_B_plasma, inst.fb_nrm, inst.fb_da)
    xyz_ref_n = inst.fb_xyz / max(inst.R0, 1e-8)

    def _bn_fn(th_fb, ze_fb, s_xyz_n, s_nrm, s_da):
        d2 = np.sum((s_xyz_n[:, None, :] - xyz_ref_n[None, :, :]) ** 2, axis=-1)
        return bn_ref[np.argmin(d2, axis=-1)]

    return _bn_fn


def _summarize_cood_records(recs: list[dict[str, Any]]) -> dict[str, Any]:
    if not recs:
        return {"n": 0}
    def _agg(sub):
        return {
            "n": len(sub),
            "comb_strict": float(np.mean([r["comb_strict"] for r in sub])),
            "con_strict": float(np.mean([r["con_strict"] for r in sub])),
            "base_phys_strict": float(np.mean([r["base_phys_strict"] for r in sub])),
            "comb_score": float(np.mean([r["comb_score"] for r in sub])),
            "all_8_gates": float(np.mean([r["all_8_gates"] for r in sub])),
            "Lk": float(np.mean([r["Lk"] for r in sub])),
            "SI": float(np.mean([r["SI"] for r in sub])),
            "min_i_ok": float(np.mean([r["min_i_ok"] for r in sub])),
            "fe_med": float(np.median([r["fe"] for r in sub])),
            "max_con_viol_med": float(np.median([r["max_con_rel_viol"] for r in sub])),
            "init_ms_med": float(np.median([r.get("init_ms", 0.0) for r in sub])),
            "total_ms_med": float(np.median([r.get("init_ms", 0.0) + r.get("opt_ms", 0.0) for r in sub])),
        }
    return {
        "overall": _agg(recs),
        "by_split": {sp: _agg([r for r in recs if r["geom_split"] == sp]) for sp in ("G-ID", "G-OOD") if any(r["geom_split"] == sp for r in recs)},
        "by_axis": {ax: _agg([r for r in recs if r["axis"] == ax]) for ax in cood.COOD_AXES if any(r["axis"] == ax for r in recs)},
    }


def eval_one_baseline_slice(args) -> dict[str, Any]:
    """Evaluate ONE method cleanly across all certified tasks (or patch ONE axis cleanly via `--patch-axis`)."""
    meth = str(args.method_slice)
    patch_axis = str(getattr(args, "patch_axis", "") or "")
    use_x64 = meth == "stage1_arm_c2_f64"
    _init_jax_gpu(x64=use_x64)
    from desc.equilibrium import Equilibrium
    from scripts.train_agla_flow import make_agla_predictor
    from scripts.train_ca_agla import make_ca_agla_predictor

    insts, _ = cood.load_constraint_ood_suite_npz(Path(args.suite_npz))
    # Sort by (ncoils, nfp) so XLA caches stay maximally warm and minimal!
    order = sorted(range(len(insts)), key=lambda i: (insts[i].ncoils, insts[i].nfp))
    prev_slice = None
    if patch_axis:
        sp_prev = Path(args.out).parent / f"cood_v1_slice_{meth}.json"
        prev_slice = json.loads(sp_prev.read_text(encoding="utf-8"))
        order = [i for i in order if insts[i].axis == patch_axis]

    do_polish = meth in ("circular_offset", "regcoil_sweep", "agla_flow_v25", "ca_agla_v33_k16_m12_handoff")
    opt_f64 = cood.make_frozen_constrained_f64_optimizer(p_bs=48, p_geom=48, n_inner=5, cg_iters=4, damping=0.05, dtype_str="float32") if do_polish else None

    pred_fn = None
    samp_fn = None
    bs_deriv_calls_step0 = 0
    precision_str = "FP32"

    # Stage-1 + FP32 Precision.HIGHEST CG-GN (fair hardware-matched classical baseline — 30x faster on sm_120!)
    if meth == "stage1_arm_c2_f32":
        opt_c2 = cood.make_frozen_constrained_f64_optimizer(p_bs=48, p_geom=48, n_inner=4, cg_iters=4, damping=0.05, dtype_str="float32")
        pred_s1, _ = make_ca_agla_predictor(
            None, Path(args.gen2_ckpt), arm="stage1_only", m_steps=0, k_draw=1, k_keep=1,
            tighten_loose_reqs=False, con_rank_weight=10.0, enforce_topology_guard=False,
        )
        bs_deriv_calls_step0 = 216
        precision_str = "FP32"
    elif meth == "agla_flow_v25":
        pred_fn, _, _ = make_agla_predictor(
            Path(args.v25_ckpt), fb_steps=2, skip_if_feasible=True, tighten_loose_reqs=True, k_select=1, temp_z0=1.0, fp32_exact=True,
        )
        bs_deriv_calls_step0 = 2
    elif meth == "stage1_arm_c2_f64":
        pred_fn, _ = make_ca_agla_predictor(
            None, Path(args.gen2_ckpt), arm="arm_c2", m_steps=24, cg_iters=4, k_draw=1, k_keep=1,
            tighten_loose_reqs=False, con_rank_weight=10.0, enforce_topology_guard=False,
        )
        bs_deriv_calls_step0 = 216
        precision_str = "FP64"
    elif meth == "ca_agla_v33_k1":
        pred_fn, _ = make_ca_agla_predictor(
            Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla", m_steps=24, k_draw=1, k_keep=1,
            tighten_loose_reqs=False, con_rank_weight=10.0, enforce_topology_guard=False,
        )
        bs_deriv_calls_step0 = 24
    elif meth == "ca_agla_v33_k16":
        pred_fn, samp_fn = make_ca_agla_predictor(
            Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla", m_steps=24, k_draw=16, k_keep=16,
            tighten_loose_reqs=False, con_rank_weight=10.0, enforce_topology_guard=True,
        )
        bs_deriv_calls_step0 = 384
    elif meth == "ca_agla_v33_k16_m12_handoff":
        pred_fn, _ = make_ca_agla_predictor(
            Path(args.v33_ckpt), Path(args.gen2_ckpt), arm="ca_agla", m_steps=12, k_draw=16, k_keep=16,
            tighten_loose_reqs=False, con_rank_weight=10.0, enforce_topology_guard=True,
        )
        bs_deriv_calls_step0 = 192
    elif meth == "regcoil_sweep":
        precision_str = "FP64"
    elif meth == "circular_offset":
        precision_str = "FP64"

    steps_keys = (0, 10, 40) if do_polish else (0,)
    by_step_recs: dict[int, list[dict[str, Any]]] = {s: [] for s in steps_keys}
    t_all = time.time()

    for pos, idx in enumerate(order):
        inst = insts[idx]
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)

        t0 = time.perf_counter()
        if meth == "circular_offset":
            cx0, cy0, cz0, cur0 = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
            init_ms = (time.perf_counter() - t0) * 1000.0
        elif meth == "regcoil_sweep":
            cx0, cy0, cz0, cur0, rc_info = rb.regcoil_lambda_sweep_init(eq, ncoils=inst.ncoils, reqs=inst.reqs, coil_order=7)
            init_ms = float(rc_info["init_ms"])
        elif meth == "stage1_arm_c2_f32":
            (cx_s1, cy_s1, cz_s1, cur_s1), info_s1 = pred_s1(
                inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils,
                seed=2000 + idx, minor_radius=inst.minor_radius,
            )
            sn_c2 = opt_c2(inst, cx_s1, cy_s1, cz_s1, cur_s1, checkpoints=(24,))
            cx0, cy0, cz0, cur0, c2_ms = sn_c2[24]
            init_ms = float(info_s1["init_ms"]) + float(c2_ms)
        elif meth == "agla_flow_v25":
            (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=2000 + idx, minor_radius=inst.minor_radius)
            init_ms = float(info["init_ms"])
        else:
            # Constraint-aware neural/classical arm using zero-recompile `cood_spec` pytree!
            bn_fn = None
            if inst.has_finite_beta:
                # Auto-detect toroidal sign cleanly from circular anchor (fast, 100% deterministic!)
                cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
                bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
            (cx0, cy0, cz0, cur0), info = pred_fn(
                inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils,
                seed=2000 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec,
            )
            init_ms = float(info["init_ms"])

        if do_polish and opt_f64 is not None:
            snaps = opt_f64(inst, cx0, cy0, cz0, cur0, checkpoints=steps_keys)
        else:
            snaps = {0: (cx0, cy0, cz0, cur0, 0.0)}

        for st in steps_keys:
            cxs, cys, czs, curs, oms = snaps[st]
            ev = cood.verify_constraint_ood_exact_np(inst, cxs, cys, czs, curs, eq=eq, ax_xyz=ax_xyz)
            ev["init_ms"] = init_ms
            ev["opt_ms"] = float(oms)
            by_step_recs[st].append(ev)

        if (pos + 1) % 18 == 0 or (pos + 1) == len(order):
            s0_p = np.mean([r["comb_strict"] for r in by_step_recs[0]])
            s_end = steps_keys[-1]
            se_p = np.mean([r["comb_strict"] for r in by_step_recs[s_end]])
            print(f"  [{meth:26s}] {pos+1:02d}/{len(order)} | s0 comb={s0_p:.3f} | s{s_end} comb={se_p:.3f} ({time.time()-t_all:.1f}s)", flush=True)

    if patch_axis and prev_slice is not None:
        # Splice newly evaluated patch_axis records cleanly onto existing non-patch_axis records!
        for s in steps_keys:
            kept = [r for r in prev_slice["records"][f"step_{s}"] if r["axis"] != patch_axis]
            by_step_recs[s] = kept + by_step_recs[s]

    out: dict[str, Any] = {
        "method": meth,
        "precision": precision_str,
        "bs_deriv_calls_step0": bs_deriv_calls_step0,
        "elapsed_s": round(time.time() - t_all, 1),
        "by_step": {f"step_{s}": _summarize_cood_records(by_step_recs[s]) for s in steps_keys},
        "records": {f"step_{s}": by_step_recs[s] for s in steps_keys},
    }

    # For ca_agla_v33_k16, ALSO run Constrained Multi-Basin Diversity (n=12, 2 per axis) + 4 VMEC++/Poincaré hooks!
    if meth == "ca_agla_v33_k16" and samp_fn is not None:
        if patch_axis and prev_slice is not None and "constrained_multibasin_12" in prev_slice:
            print(f"  [Multi-Basin PATCH] Re-evaluating {patch_axis} (2 tasks) inside n=12...", flush=True)
            mb_recs = [r for r in prev_slice["constrained_multibasin_12"]["records"] if r["axis"] != patch_axis]
            mb_picked = [i for i, x in enumerate(insts) if x.axis == patch_axis][:2]
        else:
            print("  [Multi-Basin] Evaluating constrained K=16 diversity on 12 stratified tasks (2 per axis)...", flush=True)
            mb_recs = []
            mb_picked = []
            for ax in cood.COOD_AXES:
                ax_cands = [i for i, x in enumerate(insts) if x.axis == ax]
                mb_picked.extend(ax_cands[:2])
        for idx in mb_picked:
            inst = insts[idx]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            bn_fn = None
            if inst.has_finite_beta:
                cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
                bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
            coils_16, _ = samp_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=16, seed=5500 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, k_draw_override=16, cood_spec=inst.spec)
            mb_r = cood.eval_constrained_multibasin_diversity(inst, coils_16, eq=eq, ax_xyz=ax_xyz)
            mb_recs.append(mb_r)
        out["constrained_multibasin_12"] = {
            "n": len(mb_recs),
            "pass@1": float(np.mean([r["pass@1"] for r in mb_recs])),
            "pass@4": float(np.mean([r["pass@4"] for r in mb_recs])),
            "pass@16": float(np.mean([r["pass@16"] for r in mb_recs])),
            "n_any_valid": int(sum(1 for r in mb_recs if r["n_comb_strict"] > 0)),
            "n_multi_valid": int(sum(1 for r in mb_recs if r["n_comb_strict"] >= 2)),
            "feas_chamfer_mean_a": float(np.mean([r["feas_chamfer_mean_a"] for r in mb_recs if r["n_comb_strict"] >= 2])) if any(r["n_comb_strict"] >= 2 for r in mb_recs) else 0.0,
            "feas_chamfer_max_a": float(max([r["feas_chamfer_max_a"] for r in mb_recs])) if mb_recs else 0.0,
            "records": mb_recs,
        }
        print(f"  [Multi-Basin DONE] Pass@1={out['constrained_multibasin_12']['pass@1']:.3f} Pass@4={out['constrained_multibasin_12']['pass@4']:.3f} Pass@16={out['constrained_multibasin_12']['pass@16']:.3f} feas_chamfer={out['constrained_multibasin_12']['feas_chamfer_mean_a']:.3f}a", flush=True)

        if patch_axis == "finite_beta" and prev_slice is not None and "vmec_poincare_hook" in prev_slice:
            out["vmec_poincare_hook"] = prev_slice["vmec_poincare_hook"]
        else:
            # Free-Boundary VMEC++ + 150-Transit Poincaré Physics Verification Hook on up to 4 passing Step-0 winners!
            from scripts.validate_learned_regcoil_novelty import run_full_physics_verification
            print("  [VMEC++ Hook] Running 150-transit Poincare + VMEC++ on up to 4 Step-0 constrained winners...", flush=True)
            vp_recs = []
            seen_ax = set()
            seen_ids = set()
            for allow_dup_ax in (False, True):
                for r0 in by_step_recs[0]:
                    if len(vp_recs) >= 4:
                        break
                    if not r0["comb_strict"] or r0["axis"] == "finite_beta" or r0["instance_id"] in seen_ids:
                        continue
                    if (not allow_dup_ax) and (r0["axis"] in seen_ax):
                        continue
                    inst = [x for x in insts if x.instance_id == r0["instance_id"]][0]
                    idx_orig = insts.index(inst)
                    (cxp, cyp, czp, curp), _ = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=2000 + idx_orig, minor_radius=inst.minor_radius, cood_spec=inst.spec)
                    try:
                        summ, _ = run_full_physics_verification(f"COOD-{inst.axis}-{inst.subfamily}", inst.r_cos, inst.z_sin, inst.nfp, True, inst.reqs, cxp, cyp, czp, curp, run_vmec=True, n_transits=150, need_plot=False)
                        vp_recs.append({"instance_id": inst.instance_id, "axis": inst.axis, "subfamily": inst.subfamily, "geom_split": inst.geom_split, "con_metrics": r0["con_metrics"], "summary": summ})
                        seen_ax.add(r0["axis"])
                        seen_ids.add(inst.instance_id)
                    except Exception as exc:
                        print(f"    [VMEC++ WARN] {inst.instance_id}: {exc}", flush=True)
            out["vmec_poincare_hook"] = vp_recs

    return out


# =============================================================================
# 4. Publication Figure (`fig11_constraint_ood_bench_v1.png`)
# =============================================================================

def render_cood_figure(args) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    res = json.loads(Path(args.out).read_text(encoding="utf-8"))
    audit = json.loads((paths.DATA_CACHE_DIR / "constraint_ood_suite_v1_cert_audit.json").read_text(encoding="utf-8"))
    meta = audit["meta"]
    meths = res["methods"]

    fig = plt.figure(figsize=(18.4, 10.6), facecolor="white")
    fig.suptitle(
        f"Constraint-OOD-Bench v1.0 (N={meta['n_instances']} Dual-Certified Tasks: {meta['n_gid']} G-ID + {meta['n_good']} G-OOD, 8 Physical Gates, 0-Slack)",
        fontsize=14.2, fontweight="bold", y=0.98,
    )
    gs = GridSpec(2, 2, figure=fig, wspace=0.25, hspace=0.34, left=0.06, right=0.97, top=0.91, bottom=0.08)

    # Panel A: Step-0 Strict Combined Pass Rate across all 6 Axes (all 5 baselines!)
    ax_a = fig.add_subplot(gs[0, 0])
    axes_lbl = ["CAD\nKeep-Out", "HTS EM\n(LHA-23)", "ReBCO\nStrain", "Planar\n+Cost", "Composed\n(2-3 Con)", "Finite-β\n(DESC)", f"ALL\n(N={meta['n_instances']})"]
    m_order_s0 = [
        ("agla_flow_v25", "AGLA-Flow v2.5 (Vacuum)", "#94A3B8"),
        ("regcoil_sweep", "REGCOIL (Vacuum)", "#64748B"),
        ("stage1_arm_c2_f32", "Stage-1 + FP32 CG-GN (216 grads)", "#DC2626"),
        ("ca_agla_v33_k1", "CA-AGLA v3.3 K=1 (24 grads)", "#F59E0B"),
        ("ca_agla_v33_k16", "CA-AGLA v3.3 K=16 (Zero-Shot)", "#0F766E"),
    ]
    xp = np.arange(len(axes_lbl))
    wb = 0.16
    for mi, (mk, mlbl, mcol) in enumerate(m_order_s0):
        if mk not in meths:
            continue
        st0 = meths[mk]["by_step"]["step_0"]
        vals = [100.0 * st0["by_axis"].get(ax_k, {}).get("comb_strict", 0.0) for ax_k in cood.COOD_AXES] + [100.0 * st0["overall"]["comb_strict"]]
        ax_a.bar(xp + (mi - 2) * wb, vals, wb, label=mlbl, color=mcol, edgecolor="#1E293B", linewidth=0.5)
    ax_a.axvline(5.5, color="#CBD5E1", linestyle="--", linewidth=1.2)
    ax_a.set_xticks(xp)
    ax_a.set_xticklabels(axes_lbl, fontsize=8.6)
    ax_a.set_ylabel("Step-0 Strict 0-Slack Pass Rate (%)", fontsize=9.5)
    ax_a.set_ylim(0, 108)
    ax_a.set_title("A. Pure Step-0 Zero-Solver Constrained Pass Rate (Vacuum ≈ 0% Proves Non-Triviality!)", fontsize=10.5, fontweight="bold")
    ax_a.grid(axis="y", linestyle=":", alpha=0.5)
    ax_a.legend(frameon=True, fontsize=7.8, loc="upper left", ncol=2)

    # Panel B: Constrained Downstream Handoff (+0 -> +10 -> +40 frozen f64 CG-GN)
    ax_b = fig.add_subplot(gs[0, 1])
    steps_x = [0, 10, 40]
    h_order = [
        ("circular_offset", "Circular Offset + CG-GN", "#94A3B8", "--", "o"),
        ("regcoil_sweep", "Classical REGCOIL + CG-GN", "#475569", "-.", "s"),
        ("agla_flow_v25", "AGLA-Flow v2.5 (Vacuum Init) + CG-GN", "#2563EB", "-", "D"),
        ("ca_agla_v33_k16_m12_handoff", "CA-AGLA v3.3 (m=12) + CG-GN", "#0F766E", "-", "^"),
    ]
    for mk, mlbl, mcol, ls, mkr in h_order:
        if mk not in meths:
            continue
        ys = [100.0 * meths[mk]["by_step"][f"step_{s}"]["overall"]["comb_strict"] for s in steps_x]
        ms_tot = meths[mk]["by_step"]["step_40"]["overall"]["total_ms_med"] / 1000.0
        ax_b.plot(steps_x, ys, color=mcol, linestyle=ls, marker=mkr, linewidth=2.3, markersize=7.0, label=f"{mlbl} → {ys[-1]:.1f}% ({ms_tot:.1f}s)")
    ax_b.set_xticks(steps_x)
    ax_b.set_xticklabels(["Step 0\n(Init)", "Step 10\n(CG-GN)", "Step 40\n(CG-GN)"], fontsize=9.0)
    ax_b.set_ylabel("Strict 0-Slack Constrained Pass Rate (%)", fontsize=9.5)
    ax_b.set_ylim(-2, 105)
    ax_b.set_title("B. Constrained Downstream Handoff Trajectory (Identical Frozen CG-GN)", fontsize=10.5, fontweight="bold")
    ax_b.grid(True, linestyle=":", alpha=0.5)
    ax_b.legend(frameon=True, fontsize=8.4, loc="upper left")

    # Panel C: Dual Pre-Freeze Certification Audit (Gate B Violation Distribution vs Gate A Certified Witness)
    ax_c = fig.add_subplot(gs[1, 0])
    recs_a = audit["records"]
    by_ax_ref = [100.0 * float(np.median([r["ref_max_con_rel_viol"] for r in recs_a if r["axis"] == ax_k])) for ax_k in cood.COOD_AXES]
    by_ax_vac = [100.0 * float(np.median([r["vac_max_con_rel_viol"] for r in recs_a if r["axis"] == ax_k])) for ax_k in cood.COOD_AXES]
    by_ax_cert = [0.0 for _ in cood.COOD_AXES]
    xp_c = np.arange(len(cood.COOD_AXES))
    w3 = 0.27
    ax_c.bar(xp_c - w3, by_ax_ref, w3, label="Unconstrained Ref Coils (C_ref)", color="#64748B", edgecolor="#1E293B")
    ax_c.bar(xp_c, by_ax_vac, w3, label="Vacuum AGLA-Flow v2.5 (C_vac)", color="#F59E0B", edgecolor="#78350F")
    ax_c.bar(xp_c + w3, by_ax_cert, w3, label="Stored Certified Witness (C_cert = 0.0% viol!)", color="#0F766E", edgecolor="#134E4A")
    ax_c.axhline(15.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Gate B Non-Triviality Floor (≥15–20%)")
    for xi, (vr, vv) in enumerate(zip(by_ax_ref, by_ax_vac)):
        ax_c.text(xi - w3, vr + 1.5, f"{vr:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
        ax_c.text(xi, vv + 1.5, f"{vv:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax_c.set_xticks(xp_c)
    ax_c.set_xticklabels(axes_lbl[:-1], fontsize=8.8)
    ax_c.set_ylabel("Median Max Unseen Constraint Violation (%)", fontsize=9.5)
    ax_c.set_ylim(0, max(max(by_ax_ref), max(by_ax_vac)) * 1.32)
    ax_c.set_title("C. Dual Pre-Freeze Certification: 100% Non-Trivial (Gate B) & 100% Solvable (Gate A)", fontsize=10.5, fontweight="bold")
    ax_c.grid(axis="y", linestyle=":", alpha=0.5)
    ax_c.legend(frameon=True, fontsize=8.0, loc="upper left")

    # Panel D: G-ID vs G-OOD Step-0 Continuous Score & Constrained Pass@K Summary
    ax_d = fig.add_subplot(gs[1, 1])
    comp_m = [
        ("agla_flow_v25", "v2.5\n(Vac)"),
        ("regcoil_sweep", "REGCOIL\n(Vac)"),
        ("stage1_arm_c2_f32", "CG-GN\n(216 gr)"),
        ("ca_agla_v33_k1", "CA-AGLA\nK=1 (24 gr)"),
        ("ca_agla_v33_k16", "CA-AGLA\nK=16"),
    ]
    gid_sc = [meths[mk]["by_step"]["step_0"]["by_split"].get("G-ID", {}).get("comb_score", 0.0) for mk, _ in comp_m if mk in meths]
    good_sc = [meths[mk]["by_step"]["step_0"]["by_split"].get("G-OOD", {}).get("comb_score", 0.0) for mk, _ in comp_m if mk in meths]
    lbls_d = [lb for mk, lb in comp_m if mk in meths]
    xp_d = np.arange(len(lbls_d))
    wd = 0.35
    b_id = ax_d.bar(xp_d - wd / 2, gid_sc, wd, label=f"G-ID (Unseen Holdout QI, N={meta['n_gid']})", color="#2563EB", edgecolor="#1E3A8A")
    b_od = ax_d.bar(xp_d + wd / 2, good_sc, wd, label=f"G-OOD (DESC + QUASR, N={meta['n_good']})", color="#0F766E", edgecolor="#134E4A")
    for bars in (b_id, b_od):
        for bar in bars:
            h = bar.get_height()
            ax_d.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax_d.set_xticks(xp_d)
    ax_d.set_xticklabels(lbls_d, fontsize=8.8)
    ax_d.set_ylabel("Step-0 Constrained Continuous Score [0, 1]", fontsize=9.5)
    ax_d.set_ylim(0, 1.20)
    ax_d.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_d.set_title("D. 2×2 Generalization Split: Geometry-ID vs Geometry-OOD Under Unseen Constraints", fontsize=10.5, fontweight="bold")
    ax_d.grid(axis="y", linestyle=":", alpha=0.5)
    ax_d.legend(frameon=True, fontsize=8.2, loc="upper left")
    if "ca_agla_v33_k16" in meths and "constrained_multibasin_12" in meths["ca_agla_v33_k16"]:
        mb = meths["ca_agla_v33_k16"]["constrained_multibasin_12"]
        ax_d.text(
            0.98, 0.97,
            f"CA-AGLA Constrained Multi-Basin (n=12, K=16)\nPass@1={mb['pass@1']*100:.1f}% | Pass@4={mb['pass@4']*100:.1f}% | Pass@16={mb['pass@16']*100:.1f}%\nFeasible 3D Chamfer: {mb['feas_chamfer_mean_a']:.3f} a (max {mb['feas_chamfer_max_a']:.3f} a)",
            transform=ax_d.transAxes, ha="right", va="top", fontsize=7.8,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#94A3B8", alpha=0.95),
        )

    fig_p = paths.ARTIFACTS_DIR / "figures" / "fig11_constraint_ood_bench_v1.png"
    fig_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_p, dpi=220)
    plt.close(fig)
    print(f"[FIG 11 SAVED] -> {fig_p}", flush=True)
    return 0


# =============================================================================
# 5. Orchestrator & CLI
# =============================================================================

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build", "eval_baselines", "eval_slice", "plot"], required=True)
    ap.add_argument("--suite-npz", default=str(paths.DATA_CACHE_DIR / "constraint_ood_suite_v1.npz"))
    ap.add_argument("--v25-ckpt", default=str(paths.CHECKPOINTS_DIR / "agla_flow_v25.pkl"))
    ap.add_argument("--v33-ckpt", default=str(paths.CHECKPOINTS_DIR / "ca_agla_v33.pkl"))
    ap.add_argument("--gen2-ckpt", default=str(paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"))
    ap.add_argument("--out", default=str(paths.ARTIFACTS_DIR / "eval_runs" / "constraint_ood_bench_v1_baselines.json"))
    ap.add_argument("--method-slice", default="")
    ap.add_argument("--build-axis", default="")
    ap.add_argument("--patch-axis", default="")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.mode == "build":
        return build_and_certify_suite(args)
    if args.mode == "plot":
        return render_cood_figure(args)
    if args.mode == "eval_slice":
        res = eval_one_baseline_slice(args)
        sp = Path(args.out).parent / f"cood_v1_slice_{args.method_slice}.json"
        sp.parent.mkdir(parents=True, exist_ok=True)
        sp.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"  [SLICE DONE {args.method_slice}] -> {sp}", flush=True)
        return 0

    # Orchestrate all baseline slices cleanly (2 parallel max to stay fast & well inside GPU VRAM)
    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    slice_names = [
        "circular_offset",
        "regcoil_sweep",
        "agla_flow_v25",
        "stage1_arm_c2_f32",
        "ca_agla_v33_k1",
        "ca_agla_v33_k16",
        "ca_agla_v33_k16_m12_handoff",
    ]
    methods_out: dict[str, Any] = {}
    queue = []
    for sn in slice_names:
        sp = out_p.parent / f"cood_v1_slice_{sn}.json"
        if args.resume and (not args.patch_axis) and sp.exists() and sp.stat().st_size > 64:
            print(f"  [RESUME] Reusing {sp}", flush=True)
            methods_out[sn] = json.loads(sp.read_text(encoding="utf-8"))
            continue
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--mode", "eval_slice", "--method-slice", sn,
            "--suite-npz", str(args.suite_npz), "--v25-ckpt", str(args.v25_ckpt),
            "--v33-ckpt", str(args.v33_ckpt), "--gen2-ckpt", str(args.gen2_ckpt),
            "--out", str(out_p),
        ]
        if args.patch_axis:
            cmd.extend(["--patch-axis", str(args.patch_axis)])
        queue.append((sn, sp, cmd))

    env = os.environ.copy()
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    active: list[tuple[str, Path, subprocess.Popen]] = []
    while queue or active:
        while queue and len(active) < 2:
            sn, sp, cmd = queue.pop(0)
            print(f"  [LAUNCH SLICE] {sn}", flush=True)
            active.append((sn, sp, subprocess.Popen(cmd, env=env)))
        time.sleep(1.0)
        still = []
        for sn, sp, proc in active:
            rc = proc.poll()
            if rc is None:
                still.append((sn, sp, proc))
            else:
                if rc != 0:
                    raise RuntimeError(f"Baseline slice {sn} failed with rc={rc}")
                methods_out[sn] = json.loads(sp.read_text(encoding="utf-8"))
        active = still

    agg = {
        "benchmark": "Constraint-OOD-Bench v1.0",
        "suite_npz": str(args.suite_npz),
        "elapsed_s": round(time.time() - t0, 1),
        "methods": methods_out,
    }
    out_p.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"[EVAL BASELINES COMPLETE] ({agg['elapsed_s']}s) -> {out_p}", flush=True)
    for mk, mv in methods_out.items():
        s0 = mv["by_step"]["step_0"]["overall"]
        s40 = mv["by_step"].get("step_40", {}).get("overall")
        s40_str = f" -> s40 comb={s40['comb_strict']:.3f} (score={s40['comb_score']:.3f}, {s40['total_ms_med']/1000:.1f}s)" if s40 else ""
        print(f"  {mk:28s} | s0 comb={s0['comb_strict']:.3f} con={s0['con_strict']:.3f} score={s0['comb_score']:.3f} Lk={s0['Lk']:.3f} SI={s0['SI']:.3f} ({s0['init_ms_med']:.0f}ms){s40_str}", flush=True)
    render_cood_figure(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
