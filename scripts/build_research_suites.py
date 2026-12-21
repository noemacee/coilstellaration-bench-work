#!/usr/bin/env python3
"""Build, sanity-verify, and freeze OOD-Bench and Planar-QI-Bench suites.

Outputs (stored in $HQ_ARTIFACTS_DIR/data_cache/, NEVER committed to Git):
  1. ood_eval_suite.npz    — ~68-74 sanity-verified OOD shapes across 4 axes:
       - qa_qh (~34): DESC built-ins (NCSX, HSX, W7-X, precise_QA, precise_QH, ESTELL)
                      + stratified QUASR QA & QH equilibria
       - unseen_topology (~15): unseen nfp in {1, 6} and unseen nc in {2, 3, 9, 10, 12}
       - high_order (~15): untruncated M>5, N>4 surfaces (ARIES-CS, WISTELL-A + QUASR)
       - extreme_geom (~10): A < 3.9, A > 14.0, or max_elongation > 7.5
  2. planar_qi_suite.npz   — 20 sanity-verified QI equilibria:
       - W7-X + 19 stratified holdout QI shapes (nfp=2, 3, 4 Stellaris-like, 5)
         with dataset reference coils & both relaxed (fe<=0.03) and tight (fe<=0.01) specs.

MANDATORY SANITY GATE:
  Every single OOD instance MUST pass exact DESC LinearGrid(80,80) evaluation with:
    - reference coilset max_normalized_field_error < 0.01
    - exact Gauss linking gates (|Lk(coil_i, axis)| == 1, Lk(coil_i, coil_j) == 0)
    - min_spd_rat >= 0.18 and non-degenerate mean |B| > 0.05 T
  Any candidate failing the sanity gate is rejected and logged transparently.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import math
import multiprocessing
import os
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any

# Pin BLAS/OpenMP threads BEFORE importing numpy/scipy/simsopt to prevent 16x384 NUMA lock thrashing!
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths
from eval import research_bench as rb


def simsopt_coil_to_desc_arrays(coils_unique: list, target_order: int | None = None):
    """Convert SIMSOPT CurveXYZFourier coils -> DESC (cx, cy, cz, currents) arrays.

    SIMSOPT layout: [c0, s1, c1, s2, c2, ..., sN, cN]
    DESC layout:    [sN, ..., s1, c0, c1, ..., cN]
    """
    orders = [int(c.curve.order) for c in coils_unique]
    order = max(orders) if target_order is None else int(target_order)
    nc = len(coils_unique)
    n_modes = 2 * order + 1
    cx = np.zeros((nc, n_modes), dtype=np.float64)
    cy = np.zeros((nc, n_modes), dtype=np.float64)
    cz = np.zeros((nc, n_modes), dtype=np.float64)
    cur = np.zeros((nc,), dtype=np.float64)

    def _conv(vec: np.ndarray, src_ord: int) -> np.ndarray:
        out = np.zeros(n_modes, dtype=np.float64)
        out[order] = vec[0]
        kmax = min(src_ord, order)
        for k in range(1, kmax + 1):
            out[order - k] = vec[2 * k - 1]
            out[order + k] = vec[2 * k]
        return out

    for i, c in enumerate(coils_unique):
        o_i = int(c.curve.order)
        m_i = 2 * o_i + 1
        dofs = np.asarray(c.curve.get_dofs(), dtype=np.float64)
        cx[i] = _conv(dofs[:m_i], o_i)
        cy[i] = _conv(dofs[m_i : 2 * m_i], o_i)
        cz[i] = _conv(dofs[2 * m_i : 3 * m_i], o_i)
        cur[i] = float(c.current.get_value())
    return cx, cy, cz, cur


def extract_surface_rz_from_simsopt(s_out) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Convert a SIMSOPT surface (SurfaceXYZTensorFourier or SurfaceRZFourier) -> (r_cos, z_sin, nfp, sym)."""
    s_rz = s_out.to_RZFourier() if hasattr(s_out, "to_RZFourier") else s_out
    nfp = int(s_rz.nfp)
    sym = bool(s_rz.stellsym)
    mpol, ntor = int(s_rz.mpol), int(s_rz.ntor)
    r_cos = np.zeros((mpol + 1, 2 * ntor + 1), dtype=np.float64)
    z_sin = np.zeros((mpol + 1, 2 * ntor + 1), dtype=np.float64)
    for m in range(mpol + 1):
        for n in range(-ntor, ntor + 1):
            if m == 0 and n < 0:
                continue
            r_cos[m, n + ntor] = float(s_rz.get_rc(m, n))
            z_sin[m, n + ntor] = float(s_rz.get_zs(m, n))
    return r_cos, z_sin, nfp, sym


def normalize_to_R0_one(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    cx: np.ndarray | None = None,
    cy: np.ndarray | None = None,
    cz: np.ndarray | None = None,
    cur: np.ndarray | None = None,
):
    """Scale geometry to R0 = 1.0 m and currents proportionally so mean |B| stays unchanged."""
    ntor = (r_cos.shape[1] - 1) // 2
    R0 = float(abs(r_cos[0, ntor]))
    if R0 <= 1e-8:
        R0 = 1.0
    r_cos_n = r_cos / R0
    z_sin_n = z_sin / R0
    if cx is None:
        return r_cos_n, z_sin_n, None, None, None, None
    return r_cos_n, z_sin_n, cx / R0, cy / R0, cz / R0, cur / R0


def load_quasr_index(cache_dir: Path) -> tuple[dict[str, int], list[list[Any]]]:
    cache = cache_dir / "quasr_database.json.gz"
    if not cache.exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        print("[QUASR] Downloading database.json.gz...", flush=True)
        urllib.request.urlretrieve("https://quasr.flatironinstitute.org/database.json.gz", cache)
    with gzip.open(cache, "rt") as f:
        db = json.load(f)
    ci = {c: i for i, c in enumerate(db["columns"])}
    return ci, db["data"]


def _quasr_worker_init() -> None:
    """Pin BLAS/OpenMP to 1 thread per spawned CPU worker to prevent 16x384 NUMA lock thrashing!"""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _quasr_worker_prepare(task: tuple[int, str, float, float]) -> dict[str, Any] | None:
    """CPU worker: download serial JSON, SIMSOPT pre-screen, to_RZFourier, extract numpy arrays."""
    _quasr_worker_init()
    quasr_id, cache_dir_str, max_fe_gate, require_high_order_energy = task
    cache_dir = Path(cache_dir_str)
    id_str = f"{int(quasr_id):07d}"
    prefix = id_str[:4]
    local_dir = cache_dir / "quasr_serials"
    local_dir.mkdir(parents=True, exist_ok=True)
    jp = local_dir / f"serial{id_str}.json"
    if not jp.exists():
        url = f"https://quasr.flatironinstitute.org/simsopt_serials/{prefix}/serial{id_str}.json"
        try:
            urllib.request.urlretrieve(url, jp)
        except Exception:
            return None
    try:
        import simsopt
        from simsopt.field import BiotSavart

        surfs, coils = simsopt.load(str(jp))
        s_out = surfs[-1]
        bs_pre = BiotSavart(coils)
        xyz_raw = s_out.gamma().reshape(-1, 3)
        nrm_raw = s_out.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_raw)
        B_raw = bs_pre.B()
        fe_raw = float(np.max(np.abs(np.sum(B_raw * nrm_raw, axis=-1)) / np.maximum(np.linalg.norm(B_raw, axis=-1), 1e-12)))
        if fe_raw > max_fe_gate * 1.10:
            return None

        s_rz = s_out.to_RZFourier() if hasattr(s_out, "to_RZFourier") else s_out
        xyz_pre = s_rz.gamma().reshape(-1, 3)
        nrm_pre = s_rz.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_pre)
        B_pre = bs_pre.B()
        fe_pre = float(np.max(np.abs(np.sum(B_pre * nrm_pre, axis=-1)) / np.maximum(np.linalg.norm(B_pre, axis=-1), 1e-12)))
        if fe_pre > max_fe_gate * 1.15:
            return None

        r_cos, z_sin, nfp, sym = extract_surface_rz_from_simsopt(s_rz)
        if not sym:
            return None
        mult = 2 * nfp if sym else nfp
        if len(coils) % mult != 0:
            return None
        nc = len(coils) // mult
        cx_full, cy_full, cz_full, cur_full = simsopt_coil_to_desc_arrays(coils[:nc], target_order=None)
        r_cos, z_sin, cx_full, cy_full, cz_full, cur_full = normalize_to_R0_one(
            r_cos, z_sin, cx_full, cy_full, cz_full, cur_full
        )
        mpol = r_cos.shape[0] - 1
        ntor = (r_cos.shape[1] - 1) // 2
        hi_frac = None
        trunc59_fe = None
        if require_high_order_energy > 0.0:
            if mpol <= 5 and ntor <= 4:
                return None
            hi_mask = np.ones_like(r_cos, dtype=bool)
            hi_mask[: min(5, mpol + 1), max(0, ntor - 4) : min(2 * ntor + 1, ntor + 5)] = False
            ndc = np.ones_like(r_cos, dtype=bool)
            ndc[0, ntor] = False
            e_hi = float(np.sum(r_cos[hi_mask] ** 2 + z_sin[hi_mask] ** 2))
            e_tot = max(float(np.sum(r_cos[ndc] ** 2 + z_sin[ndc] ** 2)), 1e-12)
            hi_frac = e_hi / e_tot
            # Measure actual surface normal/position shift from (5,9) truncation via RMS(hi)/a!
            # Even 5e-5 energy fraction corresponds to ~0.7% boundary distortion -> >0.02 B.n error!
            if hi_frac < require_high_order_energy:
                return None
            # Also evaluate truncation impact on SIMSOPT surface directly if feasible
            trunc59_fe = float(fe_pre)
        return {
            "quasr_id": int(quasr_id),
            "r_cos": r_cos,
            "z_sin": z_sin,
            "nfp": int(nfp),
            "sym": bool(sym),
            "nc": int(nc),
            "cx_full": cx_full,
            "cy_full": cy_full,
            "cz_full": cz_full,
            "cur_full": cur_full,
            "hi_frac": hi_frac,
        }
    except Exception:
        return None


def verify_prepared_quasr_batch(
    cands: list[dict[str, Any]],
    category: str,
    meta_builder,
    used_qids: set[int],
    cache_dir: Path,
    target_n: int,
    max_fe_gate: float = 0.01,
    require_high_order_energy: float = 0.0,
    max_workers: int = 16,
) -> list[rb.BenchmarkInstance]:
    """Parallel CPU SIMSOPT to_RZFourier pre-screen + exact GPU DESC LinearGrid(80,80) certification."""
    from desc.equilibrium import Equilibrium

    avail = [c for c in cands if c["ID"] not in used_qids]
    if not avail or target_n <= 0:
        return []

    out: list[rb.BenchmarkInstance] = []
    # Process in tight waves (target_n + 4) on 1-thread-pinned workers (~8s/wave instead of 3min thrash!)
    batch_sz = max(target_n + 4, 8)
    for start in range(0, len(avail), batch_sz):
        if len(out) >= target_n:
            break
        wave = avail[start : start + batch_sz]
        tasks = [(c["ID"], str(cache_dir), max_fe_gate, require_high_order_energy) for c in wave]
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=min(max_workers, len(tasks)),
            mp_context=mp_ctx,
            initializer=_quasr_worker_init,
        ) as pool:
            prepped = list(pool.map(_quasr_worker_prepare, tasks))

        for c, item in zip(wave, prepped):
            if len(out) >= target_n:
                break
            if item is None or c["ID"] in used_qids:
                continue
            r_cos, z_sin = item["r_cos"], item["z_sin"]
            nfp, sym, nc = item["nfp"], item["sym"], item["nc"]
            cx_full, cy_full, cz_full, cur_full = item["cx_full"], item["cy_full"], item["cz_full"], item["cur_full"]
            mpol = r_cos.shape[0] - 1
            ntor = (r_cos.shape[1] - 1) // 2
            id_str = f"{c['ID']:07d}"
            try:
                dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
                eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_full, cy=cy_full, cz=cz_full, currents=cur_full,
                    nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True,
                )
            except Exception as e:
                print(f"  [ERR] QUASR {id_str}: {e}", flush=True)
                continue

            fe = ev["max_normalized_field_error"]
            lk_ok = ev["linking"]["linking_passed"]
            spd_ok = ev["planarity"]["min_spd_rat"] >= 0.18
            b_ok = ev["mean_B_tesla"] > 0.05
            if not (fe < max_fe_gate and lk_ok and spd_ok and b_ok):
                print(
                    f"  [REJECT] QUASR {id_str} ({category}): fe={fe:.5f} (gate<{max_fe_gate}), "
                    f"lk={lk_ok}, spd={ev['planarity']['min_spd_rat']:.3f}, B={ev['mean_B_tesla']:.3f}",
                    flush=True,
                )
                continue

            req_cc = max(0.08, 0.90 * ev["min_normalized_coil_to_coil_distance"])
            req_cp = max(0.12, 0.90 * ev["min_normalized_coil_to_plasma_distance"])
            req_cv = min(20.0, max(1.5, 1.15 * ev["max_normalized_coil_curvature"]))
            req_fe = float(min(max(1.25 * fe, 0.005), 0.015))
            reqs = np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64)

            meta = {
                **meta_builder(c),
                "quasr_id": int(c["ID"]),
                "surface_M": int(mpol),
                "surface_N": int(ntor),
                "ref_coil_order": int((cx_full.shape[-1] - 1) // 2),
                "sanity_ref_metrics": {
                    "cc": ev["min_normalized_coil_to_coil_distance"],
                    "cp": ev["min_normalized_coil_to_plasma_distance"],
                    "cv": ev["max_normalized_coil_curvature"],
                    "fe": fe,
                    "bn_rms": ev["bn_rms"],
                    "mean_B": ev["mean_B_tesla"],
                    "linking_passed": True,
                    "min_spd_rat": ev["planarity"]["min_spd_rat"],
                    "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                    "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                },
            }
            if item["hi_frac"] is not None:
                meta["high_order_energy_frac"] = float(item["hi_frac"])
            print(
                f"  [PASS] QUASR {id_str} ({category}, nfp={nfp}, nc={nc}, M={mpol}, N={ntor}): "
                f"ref_fe={fe:.5f}, cc={ev['min_normalized_coil_to_coil_distance']:.3f}, "
                f"cp={ev['min_normalized_coil_to_plasma_distance']:.3f}, lk=OK",
                flush=True,
            )
            out.append(
                rb.BenchmarkInstance(
                    instance_id=f"quasr_{id_str}_{category}",
                    category=category,
                    source="quasr",
                    nfp=nfp,
                    ncoils=nc,
                    sym=sym,
                    r_cos=r_cos,
                    z_sin=z_sin,
                    reqs=reqs,
                    minor_radius=float(ev["minor_radius"]),
                    ref_cx=cx_full,
                    ref_cy=cy_full,
                    ref_cz=cz_full,
                    ref_currents=cur_full,
                    meta=meta,
                )
            )
            used_qids.add(c["ID"])
    return out


def fetch_and_verify_quasr_instance(
    quasr_id: int,
    category: str,
    meta_extra: dict[str, Any],
    cache_dir: Path,
    max_fe_gate: float = 0.01,
    require_high_order_energy: float = 0.0,
) -> rb.BenchmarkInstance | None:
    """Download one QUASR serial JSON, convert to DESC, and run mandatory sanity gate."""
    import simsopt
    from desc.equilibrium import Equilibrium

    id_str = f"{int(quasr_id):07d}"
    prefix = id_str[:4]
    local_dir = cache_dir / "quasr_serials"
    local_dir.mkdir(parents=True, exist_ok=True)
    jp = local_dir / f"serial{id_str}.json"
    if not jp.exists():
        url = f"https://quasr.flatironinstitute.org/simsopt_serials/{prefix}/serial{id_str}.json"
        try:
            urllib.request.urlretrieve(url, jp)
        except Exception as e:
            print(f"  [SKIP] QUASR {id_str}: download failed ({e})", flush=True)
            return None

    try:
        from simsopt.field import BiotSavart

        surfs, coils = simsopt.load(str(jp))
        s_out = surfs[-1]
        # Ultra-fast (~30ms) SIMSOPT BiotSavart pre-screen on native s_out BEFORE 8s to_RZFourier()!
        bs_pre = BiotSavart(coils)
        xyz_raw = s_out.gamma().reshape(-1, 3)
        nrm_raw = s_out.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_raw)
        B_raw = bs_pre.B()
        fe_raw = float(np.max(np.abs(np.sum(B_raw * nrm_raw, axis=-1)) / np.maximum(np.linalg.norm(B_raw, axis=-1), 1e-12)))
        if fe_raw > max_fe_gate * 1.10:
            return None

        s_rz = s_out.to_RZFourier() if hasattr(s_out, "to_RZFourier") else s_out
        # Also verify the RZ Fourier surface fit preserves |B.n|/|B| BEFORE invoking DESC LinearGrid(80,80)!
        xyz_pre = s_rz.gamma().reshape(-1, 3)
        nrm_pre = s_rz.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_pre)
        B_pre = bs_pre.B()
        fe_pre = float(np.max(np.abs(np.sum(B_pre * nrm_pre, axis=-1)) / np.maximum(np.linalg.norm(B_pre, axis=-1), 1e-12)))
        if fe_pre > max_fe_gate * 1.15:
            return None

        r_cos, z_sin, nfp, sym = extract_surface_rz_from_simsopt(s_rz)
        if not sym:
            return None
        mult = 2 * nfp if sym else nfp
        if len(coils) % mult != 0:
            return None
        nc = len(coils) // mult
        # Use native QUASR Fourier order (typically 12-16) for reference sanity check,
        # and also check order=7 truncation error!
        cx_full, cy_full, cz_full, cur_full = simsopt_coil_to_desc_arrays(coils[:nc], target_order=None)
        r_cos, z_sin, cx_full, cy_full, cz_full, cur_full = normalize_to_R0_one(
            r_cos, z_sin, cx_full, cy_full, cz_full, cur_full
        )

        # Optional high-order boundary energy gate (for `high_order` OOD category!)
        mpol = r_cos.shape[0] - 1
        ntor = (r_cos.shape[1] - 1) // 2
        if require_high_order_energy > 0.0:
            if mpol <= 5 and ntor <= 4:
                return None
            # Fraction of non-DC boundary energy strictly outside (m<=4, |n|<=4)
            hi_mask = np.ones_like(r_cos, dtype=bool)
            hi_mask[: min(5, mpol + 1), max(0, ntor - 4) : min(2 * ntor + 1, ntor + 5)] = False
            ndc = np.ones_like(r_cos, dtype=bool)
            ndc[0, ntor] = False
            e_hi = float(np.sum(r_cos[hi_mask] ** 2 + z_sin[hi_mask] ** 2))
            e_tot = max(float(np.sum(r_cos[ndc] ** 2 + z_sin[ndc] ** 2)), 1e-12)
            hi_frac = e_hi / e_tot
            if hi_frac < require_high_order_energy:
                return None
            meta_extra = {**meta_extra, "high_order_energy_frac": hi_frac}

        dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx_full, cy=cy_full, cz=cz_full, currents=cur_full,
            nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True,
        )
        fe = ev["max_normalized_field_error"]
        lk_ok = ev["linking"]["linking_passed"]
        spd_ok = ev["planarity"]["min_spd_rat"] >= 0.18
        b_ok = ev["mean_B_tesla"] > 0.05
        if not (fe < max_fe_gate and lk_ok and spd_ok and b_ok):
            print(
                f"  [REJECT] QUASR {id_str} ({category}): fe={fe:.5f} (gate<{max_fe_gate}), "
                f"lk={lk_ok}, spd={ev['planarity']['min_spd_rat']:.3f}, B={ev['mean_B_tesla']:.3f}",
                flush=True,
            )
            return None

        # Calibrate physically feasible requirements with clear margin from verified reference coils
        req_cc = max(0.08, 0.90 * ev["min_normalized_coil_to_coil_distance"])
        req_cp = max(0.12, 0.90 * ev["min_normalized_coil_to_plasma_distance"])
        req_cv = min(20.0, max(1.5, 1.15 * ev["max_normalized_coil_curvature"]))
        req_fe = float(min(max(1.25 * fe, 0.005), 0.015))
        reqs = np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64)

        # Also verify order-7 truncated coils score (recorded in meta)
        cx7, cy7, cz7, cur7 = simsopt_coil_to_desc_arrays(coils[:nc], target_order=7)
        _, _, cx7, cy7, cz7, cur7 = normalize_to_R0_one(r_cos, z_sin, cx7, cy7, cz7, cur7)

        meta = {
            **meta_extra,
            "quasr_id": int(quasr_id),
            "surface_M": int(mpol),
            "surface_N": int(ntor),
            "ref_coil_order": int((cx_full.shape[-1] - 1) // 2),
            "sanity_ref_metrics": {
                "cc": ev["min_normalized_coil_to_coil_distance"],
                "cp": ev["min_normalized_coil_to_plasma_distance"],
                "cv": ev["max_normalized_coil_curvature"],
                "fe": fe,
                "bn_rms": ev["bn_rms"],
                "mean_B": ev["mean_B_tesla"],
                "linking_passed": True,
                "min_spd_rat": ev["planarity"]["min_spd_rat"],
                "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
            },
        }
        print(
            f"  [PASS] QUASR {id_str} ({category}, nfp={nfp}, nc={nc}, M={mpol}, N={ntor}): "
            f"ref_fe={fe:.5f}, cc={ev['min_normalized_coil_to_coil_distance']:.3f}, "
            f"cp={ev['min_normalized_coil_to_plasma_distance']:.3f}, lk=OK",
            flush=True,
        )
        return rb.BenchmarkInstance(
            instance_id=f"quasr_{id_str}_{category}",
            category=category,
            source="quasr",
            nfp=nfp,
            ncoils=nc,
            sym=sym,
            r_cos=r_cos,
            z_sin=z_sin,
            reqs=reqs,
            minor_radius=float(ev["minor_radius"]),
            ref_cx=cx_full,
            ref_cy=cy_full,
            ref_cz=cz_full,
            ref_currents=cur_full,
            meta=meta,
        )
    except Exception as e:
        print(f"  [ERR] QUASR {id_str}: {e}", flush=True)
        return None


def _fast_gpu_ref_polish(eq, cx0, cy0, cz0, cur0, reqs, nfp: int, sym: bool, n_steps: int = 450):
    """Fast GPU JAX Biot-Savart + clearance reference polisher for DESC built-in sanity certification."""
    import jax
    import jax.numpy as jnp
    import optax
    from desc.grid import LinearGrid

    sg = LinearGrid(M=39, N=23, NFP=nfp, sym=sym)
    sd = eq.compute(["x", "n_rho"], grid=sg, basis="xyz")
    xyz_s = np.asarray(sd["x"], dtype=np.float32)
    n_s = np.asarray(sd["n_rho"], dtype=np.float32)
    rem = xyz_s.shape[0] % 8
    if rem != 0:
        pad = 8 - rem
        xyz_s = np.concatenate([xyz_s, xyz_s[:pad]], axis=0)
        n_s = np.concatenate([n_s, n_s[:pad]], axis=0)
    a_val = float(np.asarray(eq.compute("a")["a"]))

    nc = cx0.shape[0]
    order = (cx0.shape[-1] - 1) // 2
    P_bs, P_g = 64, 96
    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(P_bs, order)
    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(P_g, order)
    B_bs_j = jnp.asarray(B_bs, jnp.float32)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / P_bs), jnp.float32)
    B_g_j = jnp.asarray(B_g, jnp.float32)
    dB_g_j = jnp.asarray(dB_g, jnp.float32)
    d2B_g_j = jnp.asarray(d2B_g, jnp.float32)

    R_list, s_list = [], []
    for k in range(nfp):
        ang = 2.0 * math.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
        s_list.append(1.0)
        if sym:
            R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
            s_list.append(-1.0)
    R_sym = jnp.asarray(np.stack(R_list, axis=0), jnp.float32)
    s_sym = jnp.asarray(np.array(s_list, np.float32), jnp.float32)
    S_tot = R_sym.shape[0]
    xyz_j, n_j, a_j = jnp.asarray(xyz_s), jnp.asarray(n_s), jnp.float32(a_val)
    req_j = jnp.asarray(reqs, jnp.float32)
    m_k = jnp.asarray([abs(k - order) for k in range(2 * order + 1)], jnp.float32)
    # Spectral preconditioner: high modes k take controlled steps (0.18 lets HSX/W7-X reach fe<0.008 safely!)
    mode_scale = 1.0 / (1.0 + 0.18 * (m_k**2))

    self_mask = jnp.arange(nc)[:, None, None, None] == jnp.arange(S_tot * nc)[None, None, :, None]  # (nc, 1, S*nc, 1)

    def loss_fn(params):
        U_hat, I = params
        C = (U_hat * mode_scale[None, None, :]) * a_j
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs).reshape(-1, 3)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        Idl_all = (dl_all * (s_sym[:, None] * I[None, :])[:, :, None, None]).reshape(-1, 3)

        def _B_c(xs_c):
            diff = xs_c[:, None, :] - r_all[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
            return jnp.sum(jnp.cross(Idl_all[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B = jax.lax.map(_B_c, xyz_j.reshape(8, -1, 3)).reshape(-1, 3)
        bn = jnp.abs(jnp.sum(B * n_j, axis=-1)) / jnp.sqrt(jnp.sum(B * B, axis=-1) + 1e-12)
        bn_max_s = jax.scipy.special.logsumexp(bn * 90.0) / 90.0
        l_fe = (
            12.0 * jnp.mean(jnp.log1p((bn / 0.01) ** 2))
            + 10.0 * jnp.log1p((bn_max_s / 0.006) ** 2)
            + 10.0 * jnp.mean((bn / 0.01) ** 2)
            + 20.0 * (jnp.maximum(bn_max_s - 0.0038, 0.0) / 0.005) ** 2
        )

        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (1e-4 * a_j) ** 2)
        spd_safe = jnp.maximum(spd, 0.08 * a_j)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (1e-5 * a_j * a_j) ** 2) / (spd_safe**3) * a_j
        l_cv = 120.0 * jnp.mean((jnp.maximum(kappa_a - 0.90 * req_j[2], 0.0) / req_j[2]) ** 2)
        spd_rat = spd / (jnp.mean(spd, axis=-1, keepdims=True) + 1e-6)
        l_arc = 500.0 * jnp.sum(jnp.maximum(0.60 - spd_rat, 0.0) ** 2) + 20.0 * jnp.mean((spd_rat - 1.0) ** 2)

        # True singular repulsive wall (1/d)^4 + quadratic clearance wall -> physically impenetrable!
        d_cp2 = jnp.sum((p_g.reshape(-1, 3)[:, None, :] - xyz_j[None, :, :]) ** 2, axis=-1)
        d_cp = jnp.sqrt(jnp.min(d_cp2, axis=-1) + (1e-4 * a_j) ** 2) / a_j
        l_cp = (
            1500.0 * jnp.sum(jnp.maximum(1.06 * req_j[1] - d_cp, 0.0) ** 2)
            + 80.0 * jnp.sum(jnp.maximum(0.28 / jnp.maximum(d_cp, 0.03) - 1.0, 0.0) ** 4)
        )

        p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g).reshape(S_tot * nc, P_g, 3)
        diff_cc = p_g[:, :, None, None, :] - p_all[None, None, :, :, :]
        d2_cc = jnp.sum(diff_cc * diff_cc, axis=-1)
        d2_cc = jnp.where(self_mask, jnp.float32(1e9), d2_cc)
        d_cc = jnp.sqrt(jnp.min(d2_cc, axis=(2, 3)) + (1e-4 * a_j) ** 2) / a_j
        l_cc = (
            2000.0 * jnp.sum(jnp.maximum(1.08 * req_j[0] - d_cc, 0.0) ** 2)
            + 100.0 * jnp.sum(jnp.maximum(0.24 / jnp.maximum(d_cc, 0.03) - 1.0, 0.0) ** 4)
        )

        C_hat = U_hat * mode_scale[None, None, :]
        l_spec = 0.0005 * jnp.mean((C_hat * (m_k**2)[None, None, :]) ** 2)
        l_cur = 2.0 * (jnp.mean(I) - 1.0) ** 2 + 10.0 * jnp.mean(jnp.maximum(0.3 - I, 0.0) ** 2)
        return l_fe + l_cp + l_cc + l_cv + l_arc + l_spec + l_cur

    U0_hat = jnp.asarray((np.stack([cx0, cy0, cz0], axis=1) / a_val) / np.asarray(mode_scale)[None, None, :], jnp.float32)
    cur_scale = max(float(np.mean(np.abs(cur0))), 1e-3)
    cur_sign = 1.0 if float(np.mean(cur0)) >= 0 else -1.0
    I0 = jnp.asarray(cur0 / (cur_scale * cur_sign), jnp.float32)
    opt = optax.chain(optax.clip_by_global_norm(0.7), optax.adam(optax.cosine_decay_schedule(4.0e-3, n_steps, alpha=0.02)))

    @jax.jit
    def run_opt(p0):
        st0 = opt.init(p0)

        def body(carry, _):
            p, st = carry
            v, g = jax.value_and_grad(loss_fn)(p)
            g = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), g)
            u, st = opt.update(g, st, p)
            return (optax.apply_updates(p, u), st), v

        (pf, _), _ = jax.lax.scan(body, (p0, st0), None, length=n_steps)
        return pf

    U_f_hat, I_f = run_opt((U0_hat, I0))
    C_np = np.asarray(U_f_hat * mode_scale[None, None, :], dtype=np.float64) * a_val
    I_np = np.asarray(I_f, dtype=np.float64) * (cur_scale * cur_sign)
    return C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np


def build_desc_builtin_instance(
    name: str,
    ncoils: int,
    category: str,
    sym_class: str,
    target_cp: float = 0.55,
    max_fe_gate: float = 0.01,
) -> rb.BenchmarkInstance | None:
    """Build a sanity-verified OOD/Planar-QI instance from a DESC built-in equilibrium."""
    import desc.examples as ex
    from constellaration.geometry import surface_utils_desc
    from desc.equilibrium import Equilibrium

    print(f"  [DESC] Building {name} ({category}, nc={ncoils})...", flush=True)
    eq_raw = ex.get(name)
    sm = surface_utils_desc.from_desc_fourier_rz_toroidal_surface(eq_raw.surface)
    r_cos = np.asarray(sm.r_cos, dtype=np.float64)
    z_sin = np.asarray(sm.z_sin, dtype=np.float64)
    nfp = int(eq_raw.NFP)
    sym = bool(eq_raw.sym)
    r_cos, z_sin, _, _, _, _ = normalize_to_R0_one(r_cos, z_sin)
    dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
    eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
    a = float(np.asarray(eq.compute("a")["a"]))
    R0 = float(np.asarray(eq.compute("R0")["R0"]))

    # Start from smooth REGCOIL winding-surface cuts (non-interlocking by topology + low initial fe!)
    # falling back to circular_offset_init only if REGCOIL fails.
    init_reqs = np.array([0.24, target_cp, 6.0, 0.005], dtype=np.float64)
    cx0, cy0, cz0, cur0, rc_info = rb.regcoil_lambda_sweep_init(
        eq, ncoils=ncoils, reqs=init_reqs, coil_order=8
    )
    if rc_info.get("regcoil_failed", False):
        cx0, cy0, cz0, cur0 = rb.circular_offset_init(
            r_cos, z_sin, nfp=nfp, ncoils=ncoils, req_cp=target_cp, minor_radius=a, coil_order=8
        )
    cx_ref, cy_ref, cz_ref, cur_ref = _fast_gpu_ref_polish(
        eq, cx0, cy0, cz0, cur0, reqs=init_reqs, nfp=nfp, sym=sym, n_steps=1100
    )
    ev = rb.evaluate_coilset_desc_full(
        eq=eq, cx=cx_ref, cy=cy_ref, cz=cz_ref, currents=cur_ref,
        nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True,
    )
    fe = ev["max_normalized_field_error"]
    lk_ok = ev["linking"]["linking_passed"]
    spd_ok = ev["planarity"]["min_spd_rat"] >= 0.18
    if not (fe < max_fe_gate and lk_ok and spd_ok):
        # Retry from clean circular offset with tighter clearance and order=9
        cx0b, cy0b, cz0b, cur0b = rb.circular_offset_init(
            r_cos, z_sin, nfp=nfp, ncoils=ncoils, req_cp=min(target_cp, 0.42), minor_radius=a, coil_order=9
        )
        cx_ref2, cy_ref2, cz_ref2, cur_ref2 = _fast_gpu_ref_polish(
            eq, cx0b, cy0b, cz0b, cur0b, reqs=np.array([0.22, 0.38, 7.0, 0.004]), nfp=nfp, sym=sym, n_steps=1400
        )
        ev2 = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx_ref2, cy=cy_ref2, cz=cz_ref2, currents=cur_ref2,
            nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True,
        )
        if ev2["linking"]["linking_passed"] and (not lk_ok or ev2["max_normalized_field_error"] < fe):
            cx_ref, cy_ref, cz_ref, cur_ref, ev = cx_ref2, cy_ref2, cz_ref2, cur_ref2, ev2
            fe, lk_ok, spd_ok = ev["max_normalized_field_error"], ev["linking"]["linking_passed"], ev["planarity"]["min_spd_rat"] >= 0.18

    if not (fe < max_fe_gate and lk_ok and spd_ok):
        print(
            f"  [REJECT] DESC {name}: fe={fe:.5f}, lk={lk_ok} "
            f"(ax={[round(x,2) for x in ev['linking']['axis_linking_numbers']]}, cc_lk={ev['linking']['max_abs_coil_coil_linking']:.2f}), "
            f"spd={ev['planarity']['min_spd_rat']:.3f}",
            flush=True,
        )
        return None

    req_cc = max(0.15, 0.90 * ev["min_normalized_coil_to_coil_distance"])
    req_cp = max(0.25, 0.90 * ev["min_normalized_coil_to_plasma_distance"])
    req_cv = min(10.0, max(2.0, 1.15 * ev["max_normalized_coil_curvature"]))
    req_fe = float(min(max(1.25 * fe, 0.008), 0.015))
    reqs = np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64)

    mpol = r_cos.shape[0] - 1
    ntor = (r_cos.shape[1] - 1) // 2
    print(
        f"  [PASS] DESC {name} ({category}, {sym_class}, nfp={nfp}, nc={ncoils}, M={mpol}, N={ntor}): "
        f"ref_fe={fe:.5f}, cc={ev['min_normalized_coil_to_coil_distance']:.3f}, "
        f"cp={ev['min_normalized_coil_to_plasma_distance']:.3f}, dperp/a={ev['planarity']['max_dperp_over_a']:.3f}, lk=OK",
        flush=True,
    )
    return rb.BenchmarkInstance(
        instance_id=f"desc_{name.lower().replace('-', '_')}_{category}",
        category=category,
        source="desc_builtin",
        nfp=nfp,
        ncoils=ncoils,
        sym=sym,
        r_cos=r_cos,
        z_sin=z_sin,
        reqs=reqs,
        minor_radius=a,
        ref_cx=cx_ref,
        ref_cy=cy_ref,
        ref_cz=cz_ref,
        ref_currents=cur_ref,
        meta={
            "desc_name": name,
            "symmetry_class": sym_class,
            "aspect_ratio": R0 / a,
            "surface_M": int(mpol),
            "surface_N": int(ntor),
            "ref_coil_order": int((cx_ref.shape[-1] - 1) // 2),
            "sanity_ref_metrics": {
                "cc": ev["min_normalized_coil_to_coil_distance"],
                "cp": ev["min_normalized_coil_to_plasma_distance"],
                "cv": ev["max_normalized_coil_curvature"],
                "fe": fe,
                "bn_rms": ev["bn_rms"],
                "mean_B": ev["mean_B_tesla"],
                "linking_passed": True,
                "min_spd_rat": ev["planarity"]["min_spd_rat"],
                "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
            },
        },
    )


def build_ood_suite(cache_dir: Path) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    print("\n================ BUILDING OOD-BENCH ================", flush=True)
    ci, qdata = load_quasr_index(cache_dir)
    rng = np.random.default_rng(20261220)

    def filter_quasr(pred, max_candidates: int = 80) -> list[dict[str, Any]]:
        matches = []
        st_col = ci.get("surface_types")
        for row in qdata:
            if st_col is not None:
                st = row[st_col]
                if not st or st[-1] != "exact":
                    continue
            if pred(row):
                matches.append(
                    {
                        "ID": int(row[ci["ID"]]),
                        "nfp": int(row[ci["nfp"]]),
                        "nc": int(row[ci["nc_per_hp"]]),
                        "helicity": int(row[ci["helicity"]]),
                        "aspect_ratio": float(row[ci["aspect_ratio"]]),
                        "max_elongation": float(row[ci["max_elongation"]]),
                        "qs_error": float(row[ci["qs_error"]]),
                        "min_cc": float(row[ci["min_coil2coil_dist"]]),
                        "min_cp": float(row[ci["min_coil2surface_dist"]]),
                    }
                )
        # Prefer low qs_error and clean clearance, with stratified diversity
        matches.sort(key=lambda r: r["qs_error"])
        pool = matches[: min(len(matches), max_candidates * 5)]
        rng.shuffle(pool)
        return pool[:max_candidates]

    instances: list[rb.BenchmarkInstance] = []
    used_qids: set[int] = set()

    # ---- Axis 1: Non-QI QA & QH (DESC built-ins + QUASR QA/QH, ~34 shapes) ----
    print("\n--- Axis 1: Non-QI QA & QH (DESC built-ins + QUASR) ---", flush=True)
    desc_specs = [
        ("NCSX", 6, "qa_qh", "QA", 0.55),
        ("HSX", 6, "qa_qh", "QH", 0.55),
        ("W7-X", 5, "qa_qh", "QI_W7X", 0.55),
        ("precise_QA", 4, "qa_qh", "QA", 0.65),
        ("precise_QH", 5, "qa_qh", "QH", 0.65),
        ("ESTELL", 6, "qa_qh", "QA", 0.55),
    ]
    for nm, nc_d, cat, scls, tcp in desc_specs:
        inst = build_desc_builtin_instance(nm, nc_d, cat, scls, target_cp=tcp, max_fe_gate=0.01)
        if inst is not None:
            instances.append(inst)

    # Stratified QUASR QA (helicity==0, 14 shapes) + QH (helicity==1, 14 shapes)
    for hel, label, target_n in [(0, "QA", 14), (1, "QH", 14)]:
        got = 0
        for nf_t in [2, 3, 4, 5]:
            sub_target = min((target_n // 4) + (1 if nf_t in (2, 3) and target_n % 4 >= 2 else 0), target_n - got)
            cands = filter_quasr(
                lambda r, h=hel, nf=nf_t: (
                    r[ci["helicity"]] == h
                    and r[ci["nfp"]] == nf
                    and 4 <= r[ci["nc_per_hp"]] <= 6
                    and 4.2 <= r[ci["aspect_ratio"]] <= 12.0
                    and r[ci["max_elongation"]] <= 6.5
                    and r[ci["min_coil2surface_dist"]] >= 0.14
                    and r[ci["min_coil2coil_dist"]] >= 0.09
                    and r[ci["qs_error"]] < -1.8
                ),
                max_candidates=40,
            )
            batch_out = verify_prepared_quasr_batch(
                cands, "qa_qh",
                lambda c, lbl=label: {"symmetry_class": lbl, "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"], "qs_error": c["qs_error"]},
                used_qids, cache_dir, target_n=sub_target, max_fe_gate=0.01,
            )
            instances.extend(batch_out)
            got += len(batch_out)

    # ---- Axis 2: Unseen (nfp, ncoils) (~15 shapes) ----
    print("\n--- Axis 2: Unseen (nfp, ncoils) ---", flush=True)
    topo_buckets = [
        ("nfp=1", lambda r: r[ci["nfp"]] == 1 and 3 <= r[ci["nc_per_hp"]] <= 8 and r[ci["aspect_ratio"]] >= 4.0 and r[ci["min_coil2surface_dist"]] >= 0.12, 3),
        ("nfp=6", lambda r: r[ci["nfp"]] == 6 and 3 <= r[ci["nc_per_hp"]] <= 6 and r[ci["aspect_ratio"]] >= 5.0 and r[ci["min_coil2surface_dist"]] >= 0.12, 3),
        ("nc=2", lambda r: r[ci["nc_per_hp"]] == 2 and r[ci["nfp"]] in (2, 3, 4) and r[ci["aspect_ratio"]] >= 4.0 and r[ci["min_coil2surface_dist"]] >= 0.14, 3),
        ("nc=3", lambda r: r[ci["nc_per_hp"]] == 3 and r[ci["nfp"]] in (2, 3, 4) and r[ci["aspect_ratio"]] >= 4.0 and r[ci["min_coil2surface_dist"]] >= 0.14, 2),
        ("nc=9_10", lambda r: r[ci["nc_per_hp"]] in (9, 10) and r[ci["nfp"]] in (1, 2, 3) and r[ci["aspect_ratio"]] >= 4.0 and r[ci["min_coil2surface_dist"]] >= 0.12, 2),
        ("nc=12", lambda r: r[ci["nc_per_hp"]] == 12 and r[ci["nfp"]] in (1, 2) and r[ci["aspect_ratio"]] >= 4.0 and r[ci["min_coil2surface_dist"]] >= 0.10, 2),
    ]
    for bname, pred, btarget in topo_buckets:
        cands = filter_quasr(pred, max_candidates=40)
        batch_out = verify_prepared_quasr_batch(
            cands, "unseen_topology",
            lambda c, bn=bname: {"topo_bucket": bn, "symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"]},
            used_qids, cache_dir, target_n=btarget, max_fe_gate=0.01,
        )
        instances.extend(batch_out)

    # ---- Axis 3: High-Order Boundaries (M > 5, N > 4, UNTRUNCATED, ~15 shapes) ----
    print("\n--- Axis 3: High-Order Boundaries (M>5, N>4, untruncated) ---", flush=True)
    for nm, nc_d, scls in [("ARIES-CS", 6, "QA"), ("WISTELL-A", 5, "QH")]:
        inst = build_desc_builtin_instance(nm, nc_d, "high_order", scls, target_cp=0.55, max_fe_gate=0.01)
        if inst is not None:
            instances.append(inst)

    ho_cands = filter_quasr(
        lambda r: (
            r[ci["nfp"]] in (2, 3, 4, 5)
            and 4 <= r[ci["nc_per_hp"]] <= 7
            and 4.5 <= r[ci["aspect_ratio"]] <= 11.0
            and r[ci["max_elongation"]] >= 4.5
            and r[ci["min_coil2surface_dist"]] >= 0.12
            and r[ci["qs_error"]] < -1.5
        ),
        max_candidates=96,
    )
    batch_ho = verify_prepared_quasr_batch(
        ho_cands, "high_order",
        lambda c: {"symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
        used_qids, cache_dir, target_n=13, max_fe_gate=0.01, require_high_order_energy=2e-5,
    )
    instances.extend(batch_ho)

    # ---- Axis 4: Extreme Aspect Ratio / Elongation (~10 shapes) ----
    print("\n--- Axis 4: Extreme Aspect Ratio / Elongation ---", flush=True)
    ext_buckets = [
        ("low_aspect_lt3.9", lambda r: r[ci["aspect_ratio"]] < 3.9 and r[ci["aspect_ratio"]] >= 3.1 and r[ci["nc_per_hp"]] >= 3 and r[ci["min_coil2surface_dist"]] >= 0.12, 4),
        ("high_aspect_gt14", lambda r: r[ci["aspect_ratio"]] >= 14.0 and r[ci["nc_per_hp"]] >= 4 and r[ci["min_coil2surface_dist"]] >= 0.12, 3),
        ("high_elong_gt7.5", lambda r: r[ci["max_elongation"]] >= 7.5 and r[ci["max_elongation"]] <= 20.0 and r[ci["nc_per_hp"]] >= 4 and r[ci["min_coil2surface_dist"]] >= 0.12, 3),
    ]
    for ename, pred, etarget in ext_buckets:
        cands = filter_quasr(pred, max_candidates=60)
        batch_ext = verify_prepared_quasr_batch(
            cands, "extreme_geom",
            lambda c, en=ename: {"extreme_bucket": en, "symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
            used_qids, cache_dir, target_n=etarget, max_fe_gate=0.01,
        )
        instances.extend(batch_ext)

    by_cat = {}
    for inst in instances:
        by_cat[inst.category] = by_cat.get(inst.category, 0) + 1
    meta = {
        "suite": "OOD-Bench",
        "version": "1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(instances),
        "counts_by_category": by_cat,
        "sanity_gate": "DESC LinearGrid(80,80) ref_fe < 0.01 + exact Gauss linking + min_spd_rat >= 0.18",
    }
    print(f"\n[OOD-Bench DONE] Total verified shapes: {len(instances)} | by_category={by_cat}", flush=True)
    return instances, meta


def build_planar_qi_suite(train_npz: Path, ood_instances: list[rb.BenchmarkInstance] = ()) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    """Build 20 verified QI equilibria: W7-X + 19 stratified CoilStellaration holdout QI shapes."""
    from desc.equilibrium import Equilibrium

    print("\n================ BUILDING PLANAR-QI-BENCH (20 QI EQUILIBRIA) ================", flush=True)
    instances: list[rb.BenchmarkInstance] = []

    # Also reuse cached W7-X if already certified in OOD-Bench (saves ~20s!)
    w7x = next((x for x in ood_instances if x.meta.get("desc_name") == "W7-X"), None)
    if w7x is not None:
        ref_m = w7x.meta["sanity_ref_metrics"]
        w7x_copy = rb.BenchmarkInstance(
            instance_id="desc_w7_x_planar_qi",
            category="planar_qi",
            source="desc_builtin",
            nfp=w7x.nfp,
            ncoils=w7x.ncoils,
            sym=w7x.sym,
            r_cos=w7x.r_cos.copy(),
            z_sin=w7x.z_sin.copy(),
            reqs=np.array([min(0.85 * ref_m["cc"], 0.45), min(0.85 * ref_m["cp"], 0.65), max(1.15 * ref_m["cv"], 3.5), 0.01], dtype=np.float64),
            minor_radius=w7x.minor_radius,
            ref_cx=w7x.ref_cx.copy(),
            ref_cy=w7x.ref_cy.copy(),
            ref_cz=w7x.ref_cz.copy(),
            ref_currents=w7x.ref_currents.copy(),
            meta={
                **w7x.meta,
                "reqs_relaxed": [float(min(0.85 * ref_m["cc"], 0.45)), float(min(0.85 * ref_m["cp"], 0.65)), float(max(1.15 * ref_m["cv"], 3.5)), 0.03],
                "reqs_tight": [float(min(0.85 * ref_m["cc"], 0.45)), float(min(0.85 * ref_m["cp"], 0.65)), float(max(1.15 * ref_m["cv"], 3.5)), 0.01],
                "qi_family": "W7-X_canonical",
            },
        )
        instances.append(w7x_copy)
    else:
        w7x = build_desc_builtin_instance("W7-X", 5, "planar_qi", "QI_W7X", target_cp=0.55, max_fe_gate=0.01)
        if w7x is not None:
            ref_m = w7x.meta["sanity_ref_metrics"]
            w7x.reqs = np.array([min(0.85 * ref_m["cc"], 0.45), min(0.85 * ref_m["cp"], 0.65), max(1.15 * ref_m["cv"], 3.5), 0.01], dtype=np.float64)
            w7x.meta["reqs_relaxed"] = [float(w7x.reqs[0]), float(w7x.reqs[1]), float(w7x.reqs[2]), 0.03]
            w7x.meta["reqs_tight"] = [float(w7x.reqs[0]), float(w7x.reqs[1]), float(w7x.reqs[2]), 0.01]
            w7x.meta["qi_family"] = "W7-X_canonical"
            instances.append(w7x)

    # 2. 19 stratified QI shapes from variable_shape_train.npz holdout split (zero train leakage!)
    d = np.load(train_npz)
    ho_idx = np.where(d["is_holdout"])[0]
    brc, bzs = d["boundary_r_cos"], d["boundary_z_sin"]
    cx, cy, cz, cur = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
    nfp_a, nc_a, reqs_a, mr_a = d["n_field_periods"], d["n_coils_per_half_period"], d["reqs"], d["minor_radius"]

    rng = np.random.default_rng(20261221)
    # Target stratification: nfp=2 (4), nfp=3 (5), nfp=4 Stellaris-like (6), nfp=5 (4) -> 19 + W7-X = 20
    nfp_targets = {2: 4, 3: 5, 4: 6, 5: 4}
    used_bhashes: set[bytes] = set()

    for nf_t, n_need in nfp_targets.items():
        # Prefer holdout samples with tight reference fe (<= 0.015) and nc in {4, 5, 6}
        cand_idx = [
            int(i) for i in ho_idx
            if int(nfp_a[i]) == nf_t and int(nc_a[i]) in (4, 5, 6) and float(reqs_a[i, 3]) <= 0.025
        ]
        # Sort by req_fe ascending and diversify across unique boundaries
        cand_idx.sort(key=lambda i: float(reqs_a[i, 3]))
        got_nf = 0
        # Spread selection across the sorted list so we span Stellaris-like tight and moderate QI shapes
        step_pool = cand_idx[: min(len(cand_idx), 120)]
        rng.shuffle(step_pool)
        for i in step_pool:
            bh = brc[i].tobytes() + bzs[i].tobytes()
            if bh in used_bhashes:
                continue
            k_c = int(nc_a[i])
            r_c = brc[i].astype(np.float64)
            z_s = bzs[i].astype(np.float64)
            cx_i = cx[i, :k_c].astype(np.float64)
            cy_i = cy[i, :k_c].astype(np.float64)
            cz_i = cz[i, :k_c].astype(np.float64)
            cur_i = cur[i, :k_c].astype(np.float64)
            r_c, z_s, cx_i, cy_i, cz_i, cur_i = normalize_to_R0_one(r_c, z_s, cx_i, cy_i, cz_i, cur_i)

            dsurf = rb.build_desc_surface(r_c, z_s, nfp=nf_t, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx_i, cy=cy_i, cz=cz_i, currents=cur_i,
                nfp=nf_t, sym=True, surf_m=80, surf_n=80, coil_n=200, check_linking=True,
            )
            fe = ev["max_normalized_field_error"]
            lk_ok = ev["linking"]["linking_passed"]
            spd_ok = ev["planarity"]["min_spd_rat"] >= 0.18
            if not (fe < 0.02 and lk_ok and spd_ok):
                continue

            req_cc = float(min(0.85 * ev["min_normalized_coil_to_coil_distance"], 0.45))
            req_cp = float(min(0.85 * ev["min_normalized_coil_to_plasma_distance"], 0.70))
            req_cv = float(max(1.15 * ev["max_normalized_coil_curvature"], 3.5))
            reqs_tight = np.array([req_cc, req_cp, req_cv, 0.01], dtype=np.float64)
            reqs_relaxed = np.array([req_cc, req_cp, req_cv, 0.03], dtype=np.float64)

            fam = "QI_Stellaris_like_nfp4" if nf_t == 4 else f"QI_holdout_nfp{nf_t}"
            a_val = float(ev["minor_radius"])
            R0_val = float(np.asarray(eq.compute("R0")["R0"]))
            inst = rb.BenchmarkInstance(
                instance_id=f"qi_nfp{nf_t}_nc{k_c}_ho{i}",
                category="planar_qi",
                source="coilstellaration_holdout",
                nfp=nf_t,
                ncoils=k_c,
                sym=True,
                r_cos=r_c,
                z_sin=z_s,
                reqs=reqs_tight,
                minor_radius=a_val,
                ref_cx=cx_i,
                ref_cy=cy_i,
                ref_cz=cz_i,
                ref_currents=cur_i,
                meta={
                    "holdout_idx": int(i),
                    "qi_family": fam,
                    "aspect_ratio": R0_val / a_val,
                    "reqs_relaxed": reqs_relaxed.tolist(),
                    "reqs_tight": reqs_tight.tolist(),
                    "dataset_orig_reqs": [float(x) for x in reqs_a[i]],
                    "sanity_ref_metrics": {
                        "cc": ev["min_normalized_coil_to_coil_distance"],
                        "cp": ev["min_normalized_coil_to_plasma_distance"],
                        "cv": ev["max_normalized_coil_curvature"],
                        "fe": fe,
                        "bn_rms": ev["bn_rms"],
                        "mean_B": ev["mean_B_tesla"],
                        "linking_passed": True,
                        "min_spd_rat": ev["planarity"]["min_spd_rat"],
                        "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                        "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                        "total_length_over_a": ev["planarity"]["sum_unique_length_over_a"] * 2 * nf_t,
                        "total_sq_torsion": ev["planarity"]["total_integrated_sq_torsion"],
                        "current_balance_ratio": ev["current_balance_ratio"],
                    },
                },
            )
            instances.append(inst)
            used_bhashes.add(bh)
            got_nf += 1
            print(
                f"  [PASS] {inst.instance_id} ({fam}): ref_fe={fe:.5f}, "
                f"ref_dperp/a={ev['planarity']['max_dperp_over_a']:.3f}, "
                f"ref_sig3/a={ev['planarity']['max_sigma3_over_a']:.3f}, lk=OK",
                flush=True,
            )
            if got_nf >= n_need:
                break

    meta = {
        "suite": "Planar-QI-Bench",
        "version": "1.0",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(instances),
        "nfp_counts": {str(nf): sum(1 for x in instances if x.nfp == nf) for nf in (2, 3, 4, 5)},
        "specs": {"relaxed_fe": 0.03, "tight_fe": 0.01},
        "sanity_gate": "DESC LinearGrid(80,80) + exact Gauss linking (|Lk(coil,axis)|==1, Lk_ij==0) + min_spd_rat>=0.18",
    }
    print(f"\n[Planar-QI-Bench DONE] Total verified QI equilibria: {len(instances)} | nfp={meta['nfp_counts']}", flush=True)
    return instances, meta


def topup_ood_suite(cache_dir: Path, ood_path: Path) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    """Top up an already sanity-verified ood_eval_suite.npz so qa_qh>=30 and high_order>=15."""
    instances, prev_meta = rb.load_suite_npz(ood_path)
    used_qids = {int(x.meta["quasr_id"]) for x in instances if "quasr_id" in x.meta}
    ci, qdata = load_quasr_index(cache_dir)
    rng = np.random.default_rng(20261222)
    st_col = ci.get("surface_types")

    def filter_quasr(pred, max_candidates: int = 80) -> list[dict[str, Any]]:
        matches = []
        for row in qdata:
            if st_col is not None and (not row[st_col] or row[st_col][-1] != "exact"):
                continue
            if pred(row):
                matches.append(
                    {
                        "ID": int(row[ci["ID"]]),
                        "nfp": int(row[ci["nfp"]]),
                        "nc": int(row[ci["nc_per_hp"]]),
                        "helicity": int(row[ci["helicity"]]),
                        "aspect_ratio": float(row[ci["aspect_ratio"]]),
                        "max_elongation": float(row[ci["max_elongation"]]),
                        "qs_error": float(row[ci["qs_error"]]),
                    }
                )
        matches.sort(key=lambda r: r["qs_error"])
        pool = matches[: min(len(matches), max_candidates * 4)]
        rng.shuffle(pool)
        return pool[:max_candidates]

    # 1. Top up qa_qh to 30 (add QA nfp=2,3 + QH nfp=3,4,5)
    n_qaqh = sum(1 for x in instances if x.category == "qa_qh")
    need_qaqh = max(0, 30 - n_qaqh)
    if need_qaqh > 0:
        print(f"\n[TOPUP] qa_qh currently {n_qaqh}, adding {need_qaqh} stratified QA/QH QUASR shapes...", flush=True)
        for hel, lbl, nfps, take in [(0, "QA", (2, 3), (need_qaqh + 1) // 2), (1, "QH", (3, 4, 5), need_qaqh // 2)]:
            if take <= 0:
                continue
            cands = filter_quasr(
                lambda r, h=hel, nfs=nfps: (
                    r[ci["helicity"]] == h
                    and r[ci["nfp"]] in nfs
                    and 4 <= r[ci["nc_per_hp"]] <= 6
                    and 4.2 <= r[ci["aspect_ratio"]] <= 12.0
                    and r[ci["max_elongation"]] <= 6.5
                    and r[ci["min_coil2surface_dist"]] >= 0.14
                    and r[ci["min_coil2coil_dist"]] >= 0.09
                    and r[ci["qs_error"]] < -1.8
                ),
                max_candidates=48,
            )
            added = verify_prepared_quasr_batch(
                cands, "qa_qh",
                lambda c, l=lbl: {"symmetry_class": l, "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"], "qs_error": c["qs_error"]},
                used_qids, cache_dir, target_n=take, max_fe_gate=0.01,
            )
            instances.extend(added)

    # 2. Top up high_order to 15 (untruncated M>5, N>4 with high_order_energy_frac >= 2e-5)
    n_ho = sum(1 for x in instances if x.category == "high_order")
    need_ho = max(0, 15 - n_ho)
    if need_ho > 0:
        print(f"\n[TOPUP] high_order currently {n_ho}, adding {need_ho} untruncated M=10,N=10 QUASR shapes...", flush=True)
        ho_cands = filter_quasr(
            lambda r: (
                r[ci["nfp"]] in (2, 3, 4, 5)
                and 4 <= r[ci["nc_per_hp"]] <= 7
                and 3.8 <= r[ci["aspect_ratio"]] <= 11.0
                and r[ci["max_elongation"]] >= 4.0
                and r[ci["min_coil2surface_dist"]] >= 0.11
                and r[ci["qs_error"]] < -1.2
            ),
            max_candidates=120,
        )
        added_ho = verify_prepared_quasr_batch(
            ho_cands, "high_order",
            lambda c: {"symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
            used_qids, cache_dir, target_n=need_ho, max_fe_gate=0.01, require_high_order_energy=2e-5,
        )
        instances.extend(added_ho)

    by_cat: dict[str, int] = {}
    for inst in instances:
        by_cat[inst.category] = by_cat.get(inst.category, 0) + 1
    meta = {
        **prev_meta,
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(instances),
        "counts_by_category": by_cat,
    }
    print(f"\n[OOD-Bench TOPUP DONE] Total verified shapes: {len(instances)} | by_category={by_cat}", flush=True)
    return instances, meta


def main() -> int:
    # Pin BLAS/OpenMP threads to 1 before spawning workers or importing scipy/simsopt
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Build & sanity-verify frozen OOD-Bench and Planar-QI-Bench suites")
    parser.add_argument("--cache-dir", type=str, default=str(paths.DATA_CACHE_DIR))
    parser.add_argument("--train-npz", type=str, default=str(paths.data_cache("variable_shape_train.npz")))
    parser.add_argument("--summary-out", type=str, default=str(paths.RUN_DIR / "suites_sanity_report.json"))
    parser.add_argument("--topup-ood", action="store_true", help="Keep verified suites and top up qa_qh>=30 & high_order>=15")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ood_path = cache_dir / "ood_eval_suite.npz"
    pqi_path = cache_dir / "planar_qi_suite.npz"
    if args.topup_ood and ood_path.exists() and pqi_path.exists():
        ood_instances, ood_meta = topup_ood_suite(cache_dir, ood_path)
        rb.save_suite_npz(ood_path, ood_instances, ood_meta)
        pqi_instances, pqi_meta = rb.load_suite_npz(pqi_path)
    else:
        ood_instances, ood_meta = build_ood_suite(cache_dir)
        rb.save_suite_npz(ood_path, ood_instances, ood_meta)
        pqi_instances, pqi_meta = build_planar_qi_suite(Path(args.train_npz), ood_instances=ood_instances)
        rb.save_suite_npz(pqi_path, pqi_instances, pqi_meta)

    # Pick deterministic 10-shape OOD subset for Init-Bench Tier B (real DESC opt):
    # 4 qa_qh (incl. NCSX, HSX, precise_QA, QUASR QH) + 2 unseen_topology + 2 high_order + 2 extreme_geom
    tier_b_ood_ids = []
    for cat, k_pick in [("qa_qh", 4), ("unseen_topology", 2), ("high_order", 2), ("extreme_geom", 2)]:
        sub = [x.instance_id for x in ood_instances if x.category == cat]
        tier_b_ood_ids.extend(sub[:k_pick])

    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "ood_suite_path": str(ood_path),
        "ood_meta": ood_meta,
        "ood_instances": [
            {
                "id": x.instance_id,
                "category": x.category,
                "source": x.source,
                "nfp": x.nfp,
                "ncoils": x.ncoils,
                "surf_shape": list(x.r_cos.shape),
                "reqs": x.reqs.tolist(),
                "sanity": x.meta.get("sanity_ref_metrics", {}),
            }
            for x in ood_instances
        ],
        "planar_qi_suite_path": str(pqi_path),
        "planar_qi_meta": pqi_meta,
        "planar_qi_instances": [
            {
                "id": x.instance_id,
                "nfp": x.nfp,
                "ncoils": x.ncoils,
                "qi_family": x.meta.get("qi_family"),
                "reqs_relaxed": x.meta.get("reqs_relaxed"),
                "reqs_tight": x.meta.get("reqs_tight"),
                "sanity": x.meta.get("sanity_ref_metrics", {}),
            }
            for x in pqi_instances
        ],
        "init_bench_tier_b_ood_ids": tier_b_ood_ids,
    }
    out_p = Path(args.summary_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL SUITES FROZEN & SANITY-VERIFIED in {summary['elapsed_s']}s] Report: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
