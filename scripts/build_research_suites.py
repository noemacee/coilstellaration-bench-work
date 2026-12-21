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


def _quasr_worker_prepare(task: tuple[int, str, float, float, float]) -> dict[str, Any] | None:
    """CPU worker: download serial JSON, SIMSOPT pre-screen (full + trunc59 + order-7), extract numpy arrays."""
    _quasr_worker_init()
    quasr_id, cache_dir_str, max_fe_gate, require_high_order_energy, min_trunc59_fe = task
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
        from simsopt.geo import SurfaceRZFourier

        surfs, coils = simsopt.load(str(jp))
        s_out = surfs[-1]
        bs_pre = BiotSavart(coils)
        xyz_raw = s_out.gamma().reshape(-1, 3)
        nrm_raw = s_out.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_raw)
        B_raw = bs_pre.B()
        fe_raw = float(np.max(np.abs(np.sum(B_raw * nrm_raw, axis=-1)) / np.maximum(np.linalg.norm(B_raw, axis=-1), 1e-12)))
        if fe_raw > max_fe_gate * 1.15:
            return None

        s_rz = s_out.to_RZFourier() if hasattr(s_out, "to_RZFourier") else s_out
        xyz_pre = s_rz.gamma().reshape(-1, 3)
        nrm_pre = s_rz.unitnormal().reshape(-1, 3)
        bs_pre.set_points(xyz_pre)
        B_pre = bs_pre.B()
        fe_pre = float(np.max(np.abs(np.sum(B_pre * nrm_pre, axis=-1)) / np.maximum(np.linalg.norm(B_pre, axis=-1), 1e-12)))
        if fe_pre > max_fe_gate * 1.20:
            return None

        r_cos, z_sin, nfp, sym = extract_surface_rz_from_simsopt(s_rz)
        if not sym:
            return None
        mult = 2 * nfp if sym else nfp
        if len(coils) % mult != 0:
            return None
        nc = len(coils) // mult
        cx_full, cy_full, cz_full, cur_full = simsopt_coil_to_desc_arrays(coils[:nc], target_order=None)
        cx7, cy7, cz7, cur7 = simsopt_coil_to_desc_arrays(coils[:nc], target_order=7)
        r_cos, z_sin, cx7, cy7, cz7, cur7 = normalize_to_R0_one(r_cos, z_sin, cx7, cy7, cz7, cur7)

        mpol = r_cos.shape[0] - 1
        ntor = (r_cos.shape[1] - 1) // 2
        hi_frac = None
        trunc59_fe = None
        if require_high_order_energy > 0.0 or min_trunc59_fe > 0.0:
            if mpol <= 5 and ntor <= 4:
                return None
            hi_mask = np.ones_like(r_cos, dtype=bool)
            hi_mask[: min(5, mpol + 1), max(0, ntor - 4) : min(2 * ntor + 1, ntor + 5)] = False
            ndc = np.ones_like(r_cos, dtype=bool)
            ndc[0, ntor] = False
            e_hi = float(np.sum(r_cos[hi_mask] ** 2 + z_sin[hi_mask] ** 2))
            e_tot = max(float(np.sum(r_cos[ndc] ** 2 + z_sin[ndc] ** 2)), 1e-12)
            hi_frac = e_hi / e_tot
            if hi_frac < require_high_order_energy:
                return None
            # True (5, 9) truncation ablation test: evaluate reference coils on (M<=4, |N|<=4) surface!
            s_tr = SurfaceRZFourier(
                nfp=nfp, stellsym=sym, mpol=4, ntor=4,
                quadpoints_phi=s_rz.quadpoints_phi, quadpoints_theta=s_rz.quadpoints_theta,
            )
            for m in range(min(5, mpol + 1)):
                for n in range(-min(4, ntor), min(4, ntor) + 1):
                    if m == 0 and n < 0:
                        continue
                    s_tr.set_rc(m, n, float(s_rz.get_rc(m, n)))
                    if not (m == 0 and n == 0):
                        s_tr.set_zs(m, n, float(s_rz.get_zs(m, n)))
            bs_pre.set_points(s_tr.gamma().reshape(-1, 3))
            B_tr = bs_pre.B()
            n_tr = s_tr.unitnormal().reshape(-1, 3)
            trunc59_fe = float(np.max(np.abs(np.sum(B_tr * n_tr, axis=-1)) / np.maximum(np.linalg.norm(B_tr, axis=-1), 1e-12)))
            if trunc59_fe < max(min_trunc59_fe, 2.0 * fe_pre):
                return None
        return {
            "quasr_id": int(quasr_id),
            "r_cos": r_cos,
            "z_sin": z_sin,
            "nfp": int(nfp),
            "sym": bool(sym),
            "nc": int(nc),
            "cx7": cx7,
            "cy7": cy7,
            "cz7": cz7,
            "cur7": cur7,
            "native_coil_order": int((cx_full.shape[-1] - 1) // 2),
            "hi_frac": hi_frac,
            "trunc59_fe": trunc59_fe,
        }
    except Exception:
        return None


def _boundary_signature_vec(r_cos: np.ndarray, z_sin: np.ndarray, minor_radius: float) -> np.ndarray:
    """Normalized central (5, 9) boundary signature vector (divided by minor_radius) for deduplication."""
    M, Nt = r_cos.shape
    N = (Nt - 1) // 2
    brc = np.zeros((5, 9), dtype=np.float64)
    bzs = np.zeros((5, 9), dtype=np.float64)
    mc = min(5, M)
    nc = min(4, N)
    brc[:mc, 4 - nc : 4 + nc + 1] = r_cos[:mc, N - nc : N + nc + 1]
    bzs[:mc, 4 - nc : 4 + nc + 1] = z_sin[:mc, N - nc : N + nc + 1]
    brc[0, 4] = 0.0  # remove DC R0=1 so we compare actual plasma shaping!
    return np.concatenate([brc.ravel(), bzs.ravel()]) / max(float(minor_radius), 1e-4)


def _is_near_duplicate_boundary(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    minor_radius: float,
    accepted_sigs: dict[int, list[np.ndarray]],
    min_rel_diff: float = 0.08,
) -> bool:
    vec = _boundary_signature_vec(r_cos, z_sin, minor_radius)
    vn = float(np.linalg.norm(vec))
    if vn < 1e-8:
        return False
    for prev in accepted_sigs.get(int(nfp), []):
        rel = float(np.linalg.norm(vec - prev) / max(vn, float(np.linalg.norm(prev)), 1e-8))
        if rel < min_rel_diff:
            return True
    return False


def verify_prepared_quasr_batch(
    cands: list[dict[str, Any]],
    category: str,
    meta_builder,
    used_qids: set[int],
    accepted_sigs: dict[int, list[np.ndarray]],
    cache_dir: Path,
    target_n: int,
    max_fe_gate: float = 0.01,
    require_high_order_energy: float = 0.0,
    min_trunc59_fe: float = 0.0,
    min_rel_diff: float = 0.08,
    max_workers: int = 16,
) -> list[rb.BenchmarkInstance]:
    """v1.1 Parallel CPU SIMSOPT pre-screen + exact GPU DESC order-7 7-gate certification + dedup."""
    from desc.equilibrium import Equilibrium

    avail = [c for c in cands if c["ID"] not in used_qids]
    if not avail or target_n <= 0:
        return []

    out: list[rb.BenchmarkInstance] = []
    batch_sz = max(target_n * 2, 12)
    for start in range(0, len(avail), batch_sz):
        if len(out) >= target_n:
            break
        wave = avail[start : start + batch_sz]
        tasks = [(c["ID"], str(cache_dir), max_fe_gate, require_high_order_energy, min_trunc59_fe) for c in wave]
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
            cx7, cy7, cz7, cur7 = item["cx7"], item["cy7"], item["cz7"], item["cur7"]
            mpol = r_cos.shape[0] - 1
            ntor = (r_cos.shape[1] - 1) // 2
            id_str = f"{c['ID']:07d}"
            try:
                dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
                eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
                a_est = abs(float(np.asarray(eq.compute("a")["a"])))
                if _is_near_duplicate_boundary(r_cos, z_sin, nfp, a_est, accepted_sigs, min_rel_diff=min_rel_diff):
                    continue
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx7, cy=cy7, cz=cz7, currents=cur7,
                    nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
                    check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    r_cos=r_cos, z_sin=z_sin,
                )
            except Exception as e:
                print(f"  [ERR] QUASR {id_str}: {e}", flush=True)
                continue

            fe = ev["max_normalized_field_error"]
            gates_ok = ev["all_physical_gates_passed"] and (ev["mean_B_tesla"] > 0.05)
            # If order-7 truncation slightly pushed fe over gate, do a quick 300-step GPU order-7 polish!
            if gates_ok and max_fe_gate <= fe < max_fe_gate * 3.0:
                try:
                    tmp_reqs = np.array(
                        [
                            max(0.15, 0.90 * ev["min_normalized_coil_to_coil_distance"]),
                            max(0.30, 0.90 * ev["min_normalized_coil_to_plasma_distance"]),
                            min(10.0, max(2.0, 1.15 * ev["max_normalized_coil_curvature"])),
                            0.005,
                        ],
                        dtype=np.float64,
                    )
                    cx7p, cy7p, cz7p, cur7p = _fast_gpu_ref_polish(
                        eq, cx7, cy7, cz7, cur7, reqs=tmp_reqs, nfp=nfp, sym=sym, n_steps=350
                    )
                    ev_p = rb.evaluate_coilset_desc_full(
                        eq=eq, cx=cx7p, cy=cy7p, cz=cz7p, currents=cur7p,
                        nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
                        check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                        r_cos=r_cos, z_sin=z_sin,
                    )
                    if ev_p["all_physical_gates_passed"] and ev_p["max_normalized_field_error"] < fe:
                        cx7, cy7, cz7, cur7, ev = cx7p, cy7p, cz7p, cur7p, ev_p
                        fe = ev["max_normalized_field_error"]
                        gates_ok = ev["all_physical_gates_passed"] and (ev["mean_B_tesla"] > 0.05)
                except Exception:
                    pass

            if not (fe < max_fe_gate and gates_ok):
                print(
                    f"  [REJECT] QUASR {id_str} ({category}): fe7={fe:.5f} (gate<{max_fe_gate}), "
                    f"gates={ev['physical_gates']}",
                    flush=True,
                )
                continue

            # Calibrate physically feasible requirements directly from VERIFIED order-7 coils!
            req_cc = max(0.15, 0.90 * ev["min_normalized_coil_to_coil_distance"])
            req_cp = max(0.30, 0.90 * ev["min_normalized_coil_to_plasma_distance"])
            req_cv = min(10.0, max(2.0, 1.15 * ev["max_normalized_coil_curvature"]))
            req_fe = float(min(max(1.25 * fe, 0.006), 0.015))
            reqs = np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64)

            meta = {
                **meta_builder(c),
                "quasr_id": int(c["ID"]),
                "surface_M": int(mpol),
                "surface_N": int(ntor),
                "ref_coil_order": 7,
                "quasr_native_coil_order": int(item["native_coil_order"]),
                "sanity_ref_metrics": {
                    "cc": ev["min_normalized_coil_to_coil_distance"],
                    "cp": ev["min_normalized_coil_to_plasma_distance"],
                    "cv": ev["max_normalized_coil_curvature"],
                    "fe": fe,
                    "bn_rms": ev["bn_rms"],
                    "mean_B": ev["mean_B_tesla"],
                    "physical_gates": ev["physical_gates"],
                    "all_physical_gates_passed": True,
                    "min_spd_rat": ev["planarity"]["min_spd_rat"],
                    "mean_length_over_a": ev["planarity"]["mean_length_over_a"],
                    "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                    "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                },
            }
            if item["hi_frac"] is not None:
                meta["high_order_energy_frac"] = float(item["hi_frac"])
            if item["trunc59_fe"] is not None:
                meta["trunc59_fe"] = float(item["trunc59_fe"])
            print(
                f"  [PASS] QUASR {id_str} ({category}, nfp={nfp}, nc={nc}, A={1.0/ev['minor_radius']:.2f}, M={mpol}, N={ntor}): "
                f"fe7={fe:.5f}, cc={ev['min_normalized_coil_to_coil_distance']:.2f}, "
                f"cp={ev['min_normalized_coil_to_plasma_distance']:.2f}, cv={ev['max_normalized_coil_curvature']:.2f}"
                + (f", trunc59_fe={item['trunc59_fe']:.4f}" if item["trunc59_fe"] is not None else "")
                + ", 7-gates=OK",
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
                    ref_cx=cx7,
                    ref_cy=cy7,
                    ref_cz=cz7,
                    ref_currents=cur7,
                    meta=meta,
                )
            )
            used_qids.add(c["ID"])
            accepted_sigs.setdefault(int(nfp), []).append(_boundary_signature_vec(r_cos, z_sin, ev["minor_radius"]))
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

    # Start from smooth order-7 REGCOIL cuts (strictly coil_order=7 so 100% of OOD-Bench is order-7 feasible!)
    init_reqs = np.array([0.22, target_cp, 6.5, 0.005], dtype=np.float64)
    cx0, cy0, cz0, cur0, rc_info = rb.regcoil_lambda_sweep_init(
        eq, ncoils=ncoils, reqs=init_reqs, coil_order=7
    )
    if rc_info.get("regcoil_failed", False):
        cx0, cy0, cz0, cur0 = rb.circular_offset_init(
            r_cos, z_sin, nfp=nfp, ncoils=ncoils, req_cp=target_cp, minor_radius=a, coil_order=7
        )
    cx_ref, cy_ref, cz_ref, cur_ref = _fast_gpu_ref_polish(
        eq, cx0, cy0, cz0, cur0, reqs=init_reqs, nfp=nfp, sym=sym, n_steps=1600
    )
    ev = rb.evaluate_coilset_desc_full(
        eq=eq, cx=cx_ref, cy=cy_ref, cz=cz_ref, currents=cur_ref,
        nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
        check_linking=True, check_outside_plasma=True, check_self_intersection=True,
        r_cos=r_cos, z_sin=z_sin,
    )
    fe = ev["max_normalized_field_error"]
    gates_ok = ev["all_physical_gates_passed"]
    if not (fe < max_fe_gate and gates_ok):
        # Second-stage tighter order-7 polish from current best (if gates_ok) or fresh circular offset!
        if gates_ok and fe < 0.025:
            cx0b, cy0b, cz0b, cur0b = cx_ref, cy_ref, cz_ref, cur_ref
            reqs_b = np.array([0.20, min(target_cp, 0.48), 8.0, 0.003], dtype=np.float64)
        else:
            cx0b, cy0b, cz0b, cur0b = rb.circular_offset_init(
                r_cos, z_sin, nfp=nfp, ncoils=ncoils, req_cp=min(target_cp, 0.42), minor_radius=a, coil_order=7
            )
            reqs_b = np.array([0.20, 0.38, 8.0, 0.003], dtype=np.float64)
        cx_ref2, cy_ref2, cz_ref2, cur_ref2 = _fast_gpu_ref_polish(
            eq, cx0b, cy0b, cz0b, cur0b, reqs=reqs_b, nfp=nfp, sym=sym, n_steps=1800
        )
        ev2 = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx_ref2, cy=cy_ref2, cz=cz_ref2, currents=cur_ref2,
            nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
            check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            r_cos=r_cos, z_sin=z_sin,
        )
        if ev2["all_physical_gates_passed"] and (not gates_ok or ev2["max_normalized_field_error"] < fe):
            cx_ref, cy_ref, cz_ref, cur_ref, ev = cx_ref2, cy_ref2, cz_ref2, cur_ref2, ev2
            fe, gates_ok = ev["max_normalized_field_error"], ev["all_physical_gates_passed"]

    if not (fe < max_fe_gate and gates_ok):
        print(
            f"  [REJECT] DESC {name}: fe={fe:.5f}, gates={ev['physical_gates']}",
            flush=True,
        )
        return None

    req_cc = max(0.15, 0.90 * ev["min_normalized_coil_to_coil_distance"])
    req_cp = max(0.25, 0.90 * ev["min_normalized_coil_to_plasma_distance"])
    req_cv = min(12.0, max(2.0, 1.15 * ev["max_normalized_coil_curvature"]))
    req_fe = float(min(max(1.25 * fe, 0.008), 0.015))
    reqs = np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64)

    mpol = r_cos.shape[0] - 1
    ntor = (r_cos.shape[1] - 1) // 2
    # Compute (5, 9) truncation impact if high_order
    trunc59_fe = None
    if mpol > 4 or ntor > 4:
        r_tr = np.zeros_like(r_cos)
        z_tr = np.zeros_like(z_sin)
        mc, nc_t = min(5, mpol + 1), min(4, ntor)
        r_tr[:mc, ntor - nc_t : ntor + nc_t + 1] = r_cos[:mc, ntor - nc_t : ntor + nc_t + 1]
        z_tr[:mc, ntor - nc_t : ntor + nc_t + 1] = z_sin[:mc, ntor - nc_t : ntor + nc_t + 1]
        ds_tr = rb.build_desc_surface(r_tr, z_tr, nfp=nfp, sym=sym)
        eq_tr = Equilibrium(surface=ds_tr, check_orientation=False, ensure_nested=False)
        ev_tr = rb.evaluate_coilset_desc_full(
            eq=eq_tr, cx=cx_ref, cy=cy_ref, cz=cz_ref, currents=cur_ref,
            nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
            check_linking=False, check_outside_plasma=False, check_self_intersection=False,
        )
        trunc59_fe = float(ev_tr["max_normalized_field_error"])

    print(
        f"  [PASS] DESC {name} ({category}, {sym_class}, nfp={nfp}, nc={ncoils}, A={abs(R0)/abs(a):.2f}, M={mpol}, N={ntor}): "
        f"ref_fe={fe:.5f}, cc={ev['min_normalized_coil_to_coil_distance']:.2f}, "
        f"cp={ev['min_normalized_coil_to_plasma_distance']:.2f}, cv={ev['max_normalized_coil_curvature']:.2f}"
        + (f", trunc59_fe={trunc59_fe:.4f}" if trunc59_fe is not None else "")
        + ", 7-gates=OK",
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
        minor_radius=abs(a),
        ref_cx=cx_ref,
        ref_cy=cy_ref,
        ref_cz=cz_ref,
        ref_currents=cur_ref,
        meta={
            "desc_name": name,
            "symmetry_class": sym_class,
            "aspect_ratio": abs(R0) / abs(a),
            "surface_M": int(mpol),
            "surface_N": int(ntor),
            "ref_coil_order": 7,
            "trunc59_fe": trunc59_fe,
            "sanity_ref_metrics": {
                "cc": ev["min_normalized_coil_to_coil_distance"],
                "cp": ev["min_normalized_coil_to_plasma_distance"],
                "cv": ev["max_normalized_coil_curvature"],
                "fe": fe,
                "bn_rms": ev["bn_rms"],
                "mean_B": ev["mean_B_tesla"],
                "physical_gates": ev["physical_gates"],
                "all_physical_gates_passed": True,
                "min_spd_rat": ev["planarity"]["min_spd_rat"],
                "mean_length_over_a": ev["planarity"]["mean_length_over_a"],
                "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
            },
        },
    )


def build_ood_suite(cache_dir: Path) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    print("\n================ BUILDING OOD-BENCH v1.1 (DE-CONFOUNDED, ORDER-7 VERIFIED) ================", flush=True)
    ci, qdata = load_quasr_index(cache_dir)
    rng = np.random.default_rng(20261221)

    def filter_quasr(pred, max_candidates: int = 80, stratify_aspect: bool = True) -> list[dict[str, Any]]:
        """Filter QUASR WITHOUT sorting solely by qs_error (which previously collapsed onto A=20 tubes!)."""
        matches = []
        st_col = ci.get("surface_types")
        for row in qdata:
            if st_col is not None:
                st = row[st_col]
                if not st or st[-1] != "exact":
                    continue
            if pred(row):
                A = float(row[ci["aspect_ratio"]])
                matches.append(
                    {
                        "ID": int(row[ci["ID"]]),
                        "nfp": int(row[ci["nfp"]]),
                        "nc": int(row[ci["nc_per_hp"]]),
                        "helicity": int(row[ci["helicity"]]),
                        "aspect_ratio": A,
                        "max_elongation": float(row[ci["max_elongation"]]),
                        "qs_error": float(row[ci["qs_error"]]),
                        "min_cc": float(row[ci["min_coil2coil_dist"]]),
                        "min_cp": float(row[ci["min_coil2surface_dist"]]),
                        "cp_over_a": float(row[ci["min_coil2surface_dist"]]) * A,
                        "cc_over_a": float(row[ci["min_coil2coil_dist"]]) * A,
                    }
                )
        if not matches:
            return []
        if stratify_aspect and len(matches) > max_candidates:
            # Stratify evenly across 4 aspect-ratio quartiles so low/mid/high A are equally represented!
            matches.sort(key=lambda r: r["aspect_ratio"])
            n_m = len(matches)
            picked = []
            per_q = max(max_candidates // 4, 4)
            for q in range(4):
                sub = matches[(q * n_m) // 4 : ((q + 1) * n_m) // 4]
                rng.shuffle(sub)
                picked.extend(sub[:per_q])
            rng.shuffle(picked)
            return picked[:max_candidates]
        rng.shuffle(matches)
        return matches[:max_candidates]

    instances: list[rb.BenchmarkInstance] = []
    used_qids: set[int] = set()
    accepted_sigs: dict[int, list[np.ndarray]] = {}

    def _register_desc(inst: rb.BenchmarkInstance | None):
        if inst is not None:
            instances.append(inst)
            accepted_sigs.setdefault(int(inst.nfp), []).append(
                _boundary_signature_vec(inst.r_cos, inst.z_sin, inst.minor_radius)
            )

    # ---- Axis 1: Pure Non-QI QA & QH (DESC built-ins [NO W7-X!] + aspect-stratified QUASR, ~30 shapes) ----
    print("\n--- Axis 1: Pure Non-QI QA & QH (A in [4.2, 11.5], cp/a in [0.45, 1.80]) ---", flush=True)
    desc_specs = [
        ("NCSX", 6, "qa_qh", "QA", 0.55),
        ("HSX", 6, "qa_qh", "QH", 0.55),
        ("precise_QA", 4, "qa_qh", "QA", 0.65),
        ("precise_QH", 5, "qa_qh", "QH", 0.65),
        ("ESTELL", 6, "qa_qh", "QA", 0.55),
        ("reactor_QA", 5, "qa_qh", "QA", 0.60),
    ]
    for nm, nc_d, cat, scls, tcp in desc_specs:
        _register_desc(build_desc_builtin_instance(nm, nc_d, cat, scls, target_cp=tcp, max_fe_gate=0.01))

    # Stratified QUASR QA (12 shapes) + QH (12 shapes), realistic cp/a in [0.45, 1.85], dedup >= 8%
    for hel, label, target_n in [(0, "QA", 12), (1, "QH", 12)]:
        got = 0
        for nf_t in [2, 3, 4, 5]:
            sub_target = min(3, target_n - got)
            cands = filter_quasr(
                lambda r, h=hel, nf=nf_t: (
                    r[ci["helicity"]] == h
                    and r[ci["nfp"]] == nf
                    and 4 <= r[ci["nc_per_hp"]] <= 6
                    and 4.2 <= r[ci["aspect_ratio"]] <= 11.5
                    and r[ci["max_elongation"]] <= 6.5
                    and 0.45 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 1.85
                    and r[ci["min_coil2coil_dist"]] * r[ci["aspect_ratio"]] >= 0.25
                    and r[ci["qs_error"]] < -1.5
                ),
                max_candidates=60,
                stratify_aspect=True,
            )
            batch_out = verify_prepared_quasr_batch(
                cands, "qa_qh",
                lambda c, lbl=label: {"symmetry_class": lbl, "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"], "qs_error": c["qs_error"]},
                used_qids, accepted_sigs, cache_dir, target_n=sub_target, max_fe_gate=0.01,
            )
            instances.extend(batch_out)
            got += len(batch_out)

    # ---- Axis 2: Unseen (nfp, ncoils) (De-confounded A <= 12.5, realistic cp/a <= 2.2, incl. interior holes!) ----
    print("\n--- Axis 2: Unseen (nfp, ncoils) (De-confounded aspect ratio & clearances) ---", flush=True)
    topo_buckets = [
        ("nfp=1", lambda r: r[ci["nfp"]] == 1 and 4 <= r[ci["nc_per_hp"]] <= 8 and 4.0 <= r[ci["aspect_ratio"]] <= 12.0 and 0.40 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 3),
        ("nfp=6", lambda r: r[ci["nfp"]] == 6 and 3 <= r[ci["nc_per_hp"]] <= 6 and 4.5 <= r[ci["aspect_ratio"]] <= 15.0 and 0.40 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.4, 3),
        ("nc=2", lambda r: r[ci["nc_per_hp"]] == 2 and r[ci["nfp"]] in (2, 3, 4) and 4.0 <= r[ci["aspect_ratio"]] <= 12.0 and 0.40 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 3),
        ("nc=3", lambda r: r[ci["nc_per_hp"]] == 3 and r[ci["nfp"]] in (2, 3, 4) and 4.0 <= r[ci["aspect_ratio"]] <= 12.0 and 0.40 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 2),
        ("nc=9_12", lambda r: r[ci["nc_per_hp"]] in (9, 10, 12) and r[ci["nfp"]] in (1, 2, 3) and 4.0 <= r[ci["aspect_ratio"]] <= 12.0 and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 3),
        ("hole_3_78_5_8", lambda r: ((r[ci["nfp"]] == 3 and r[ci["nc_per_hp"]] in (7, 8)) or (r[ci["nfp"]] == 5 and r[ci["nc_per_hp"]] == 8)) and 4.0 <= r[ci["aspect_ratio"]] <= 12.5 and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 3),
    ]
    for bname, pred, btarget in topo_buckets:
        cands = filter_quasr(pred, max_candidates=60, stratify_aspect=True)
        batch_out = verify_prepared_quasr_batch(
            cands, "unseen_topology",
            lambda c, bn=bname: {"topo_bucket": bn, "symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"]},
            used_qids, accepted_sigs, cache_dir, target_n=btarget, max_fe_gate=0.01,
        )
        instances.extend(batch_out)

    # ---- Axis 3: TRUE High-Order Boundaries (verified (5,9) truncation fe >= 0.015 & >= 2x full fe!) ----
    print("\n--- Axis 3: TRUE High-Order Boundaries (verified (5,9) truncation breaks fe!) ---", flush=True)
    # Only include DESC built-ins whose (5,9) truncation ACTUALLY fails (ARIES-CS, ATF — drop WISTELL-A!)
    for nm, nc_d, scls in [("ARIES-CS", 6, "QA"), ("ATF", 6, "HELIOTRON")]:
        inst_d = build_desc_builtin_instance(nm, nc_d, "high_order", scls, target_cp=0.55, max_fe_gate=0.01)
        if inst_d is not None and (inst_d.meta.get("trunc59_fe") or 0.0) >= 0.015:
            _register_desc(inst_d)
        elif inst_d is not None:
            print(f"  [SKIP HO] DESC {nm} trunc59_fe={inst_d.meta.get('trunc59_fe')} < 0.015 (not true high-order)", flush=True)

    # Diverse QUASR high-order across nfp=2,3,4,5 (dedup >= 8% so ZERO cloned boundaries!)
    ho_got = 0
    for nf_ho in [2, 3, 4, 5]:
        ho_cands = filter_quasr(
            lambda r, nf=nf_ho: (
                r[ci["nfp"]] == nf
                and 3 <= r[ci["nc_per_hp"]] <= 7
                and 3.5 <= r[ci["aspect_ratio"]] <= 11.0
                and r[ci["max_elongation"]] >= 3.5
                and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.0
            ),
            max_candidates=140,
            stratify_aspect=True,
        )
        added_ho = verify_prepared_quasr_batch(
            ho_cands, "high_order",
            lambda c: {"symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
            used_qids, accepted_sigs, cache_dir, target_n=3, max_fe_gate=0.01,
            require_high_order_energy=5e-5, min_trunc59_fe=0.015, min_rel_diff=0.08,
        )
        instances.extend(added_ho)
        ho_got += len(added_ho)

    # ---- Axis 4: Extreme Aspect Ratio / Elongation (~10 shapes, de-confounded!) ----
    print("\n--- Axis 4: Extreme Aspect Ratio / Elongation (de-confounded) ---", flush=True)
    ext_buckets = [
        ("low_aspect_lt3.9", lambda r: 2.8 <= r[ci["aspect_ratio"]] < 3.9 and r[ci["nc_per_hp"]] >= 3 and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 1.8, 4),
        ("high_aspect_gt14", lambda r: 14.0 <= r[ci["aspect_ratio"]] <= 22.0 and r[ci["nc_per_hp"]] >= 4 and 0.45 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 3.0, 3),
        ("high_elong_gt7.5", lambda r: 7.5 <= r[ci["max_elongation"]] <= 18.0 and 4.0 <= r[ci["aspect_ratio"]] <= 12.0 and r[ci["nc_per_hp"]] >= 4 and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.2, 3),
    ]
    for ename, pred, etarget in ext_buckets:
        cands = filter_quasr(pred, max_candidates=80, stratify_aspect=True)
        batch_ext = verify_prepared_quasr_batch(
            cands, "extreme_geom",
            lambda c, en=ename: {"extreme_bucket": en, "symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
            used_qids, accepted_sigs, cache_dir, target_n=etarget, max_fe_gate=0.01,
        )
        instances.extend(batch_ext)

    by_cat: dict[str, int] = {}
    for inst in instances:
        by_cat[inst.category] = by_cat.get(inst.category, 0) + 1
    meta = {
        "suite": "OOD-Bench",
        "version": "1.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(instances),
        "counts_by_category": by_cat,
        "sanity_gate": "DESC LinearGrid(80,80) order-7 ref_fe < 0.01 + 7 physical gates + dedup rel>=0.08 + high_order trunc59_fe>=0.015",
    }
    print(f"\n[OOD-Bench v1.1 DONE] Total verified shapes: {len(instances)} | by_category={by_cat}", flush=True)
    return instances, meta


def _eval_constellaration_qi_worker(task: tuple[int, np.ndarray, np.ndarray, int]) -> dict[str, Any]:
    """CPU worker: evaluate exact VMEC++ + Boozer + QI residual via constellaration.forward_model."""
    _quasr_worker_init()
    idx, r_cos, z_sin, nfp = task
    try:
        from constellaration import forward_model as fm
        from constellaration.geometry import surface_rz_fourier

        settings = fm.ConstellarationSettings(turbulent_settings=None)
        try:
            surf = surface_rz_fourier.SurfaceRZFourier(
                r_cos=r_cos, z_sin=z_sin, n_field_periods=int(nfp), is_stellarator_symmetric=True
            )
            m, _ = fm.forward_model(surf, settings=settings)
        except Exception as e_first:
            if "Minimum of B" in str(e_first):
                settings_noqi = fm.ConstellarationSettings(qi_settings=None, turbulent_settings=None)
                m, _ = fm.forward_model(surf, settings=settings_noqi)
            else:
                raise
        return {
            "idx": int(idx),
            "ok": True,
            "qi": float(m.qi) if m.qi is not None else 1e9,
            "iota_edge": float(m.edge_rotational_transform_over_n_field_periods * nfp),
            "mirror_edge": float(m.edge_magnetic_mirror_ratio),
            "vacuum_well": float(m.vacuum_well),
            "aspect_ratio": float(m.aspect_ratio),
            "max_elongation": float(m.max_elongation),
        }
    except Exception as e:
        return {"idx": int(idx), "ok": False, "err": str(e)[:120]}


def build_planar_qi_suite(train_npz: Path, ood_instances: list[rb.BenchmarkInstance] = ()) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    """Build v1.1 20 high-quality QI equilibria: W7-X + 19 lowest-QI-error holdout shapes (100% ref_fe < 0.01!).

    Stores universal reactor engineering clearance floors (`cc>=0.25 a, cp>=0.50 a, cv<=5.0`) alongside
    reference-calibrated specs AND exact `constellaration.forward_model` target QI physics metrics.
    """
    from desc.equilibrium import Equilibrium

    print("\n================ BUILDING PLANAR-QI-BENCH v1.1 (20 HIGH-QUALITY QI, 100% ref_fe<0.01) ================", flush=True)
    instances: list[rb.BenchmarkInstance] = []

    # 1. Canonical W7-X (strictly order-7 ref_fe < 0.01 + 7 physical gates + constellaration QI metrics!)
    w7x = build_desc_builtin_instance("W7-X", 5, "planar_qi", "QI_W7X", target_cp=0.55, max_fe_gate=0.01)
    if w7x is not None:
        w7x_qi = _eval_constellaration_qi_worker((-1, w7x.r_cos, w7x.z_sin, w7x.nfp))
        ref_m = w7x.meta["sanity_ref_metrics"]
        w7x.reqs = np.array([0.25, 0.50, 5.0, 0.01], dtype=np.float64)
        w7x.meta.update(
            {
                "reqs_relaxed": [0.25, 0.50, 5.0, 0.03],
                "reqs_tight": [0.25, 0.50, 5.0, 0.01],
                "reqs_ref_tight": [float(min(0.85 * ref_m["cc"], 0.45)), float(min(0.85 * ref_m["cp"], 0.65)), float(max(1.15 * ref_m["cv"], 3.5)), 0.01],
                "qi_family": "W7-X_canonical",
                "target_physics": w7x_qi,
            }
        )
        instances.append(w7x)

    # 2. Screen is_holdout boundaries with STRICT ref_fe < 0.01 AND rank by constellaration QI residual!
    d = np.load(train_npz)
    ho_idx = np.where(d["is_holdout"])[0]
    brc, bzs = d["boundary_r_cos"], d["boundary_z_sin"]
    cx, cy, cz, cur = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
    nfp_a, nc_a, reqs_a = d["n_field_periods"], d["n_coils_per_half_period"], d["reqs"]

    nfp_targets = {2: 4, 3: 5, 4: 6, 5: 4}
    for nf_t, n_need in nfp_targets.items():
        # Gather unique holdout boundaries with tightest dataset req_fe (high chance of exact ref_fe < 0.01)
        cand_rows = [
            int(i) for i in ho_idx
            if int(nfp_a[i]) == nf_t and int(nc_a[i]) in (4, 5, 6) and float(reqs_a[i, 3]) <= 0.014
        ]
        cand_rows.sort(key=lambda i: float(reqs_a[i, 3]))
        uniq_cands: list[dict[str, Any]] = []
        seen_bh: set[bytes] = set()
        for i in cand_rows:
            bh = brc[i].tobytes() + bzs[i].tobytes()
            if bh in seen_bh:
                continue
            seen_bh.add(bh)
            k_c = int(nc_a[i])
            r_c, z_s, cx_i, cy_i, cz_i, cur_i = normalize_to_R0_one(
                brc[i].astype(np.float64), bzs[i].astype(np.float64),
                cx[i, :k_c].astype(np.float64), cy[i, :k_c].astype(np.float64),
                cz[i, :k_c].astype(np.float64), cur[i, :k_c].astype(np.float64),
            )
            dsurf = rb.build_desc_surface(r_c, z_s, nfp=nf_t, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx_i, cy=cy_i, cz=cz_i, currents=cur_i,
                nfp=nf_t, sym=True, surf_m=80, surf_n=80, coil_n=200,
                check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                r_cos=r_c, z_sin=z_s,
            )
            if ev["max_normalized_field_error"] < 0.01 and ev["all_physical_gates_passed"]:
                uniq_cands.append(
                    {
                        "ho_idx": i, "nc": k_c, "r_c": r_c, "z_s": z_s,
                        "cx": cx_i, "cy": cy_i, "cz": cz_i, "cur": cur_i, "ev": ev,
                        "R0": abs(float(np.asarray(eq.surface.compute("R0")["R0"]))),
                    }
                )
            if len(uniq_cands) >= n_need * 3:
                break

        # Score every ref_fe < 0.01 candidate with official constellaration VMEC++ + Boozer + QI in parallel!
        print(f"  [nfp={nf_t}] Screening {len(uniq_cands)} ref_fe<0.01 holdout boundaries via constellaration QI...", flush=True)
        tasks = [(k, uc["r_c"], uc["z_s"], nf_t) for k, uc in enumerate(uniq_cands)]
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(12, max(len(tasks), 1)), mp_context=mp_ctx, initializer=_quasr_worker_init) as pool:
            qi_res = list(pool.map(_eval_constellaration_qi_worker, tasks))
        for uc, qr in zip(uniq_cands, qi_res):
            uc["qi_res"] = qr

        # Sort by lowest QI residual (prefer Stellaris-like A in [7.5, 11.0] and converged VMEC++)
        uniq_cands.sort(key=lambda uc: (0 if uc["qi_res"].get("ok") else 1, float(uc["qi_res"].get("qi", 1e9))))
        for uc in uniq_cands[:n_need]:
            ev = uc["ev"]
            qr = uc["qi_res"]
            i = uc["ho_idx"]
            k_c = uc["nc"]
            a_val = float(ev["minor_radius"])
            fam = "QI_Stellaris_like_nfp4" if nf_t == 4 else f"QI_holdout_nfp{nf_t}"
            # Universal reactor-relevant clearance floors (cc>=0.25a, cp>=0.50a, cv<=5.0)!
            reqs_tight = np.array([0.25, 0.50, 5.0, 0.01], dtype=np.float64)
            reqs_relaxed = np.array([0.25, 0.50, 5.0, 0.03], dtype=np.float64)
            reqs_ref_tight = [
                float(min(0.85 * ev["min_normalized_coil_to_coil_distance"], 0.45)),
                float(min(0.85 * ev["min_normalized_coil_to_plasma_distance"], 0.70)),
                float(max(1.15 * ev["max_normalized_coil_curvature"], 3.5)),
                0.01,
            ]
            inst = rb.BenchmarkInstance(
                instance_id=f"qi_nfp{nf_t}_nc{k_c}_ho{i}",
                category="planar_qi",
                source="coilstellaration_holdout",
                nfp=nf_t,
                ncoils=k_c,
                sym=True,
                r_cos=uc["r_c"],
                z_sin=uc["z_s"],
                reqs=reqs_tight,
                minor_radius=a_val,
                ref_cx=uc["cx"],
                ref_cy=uc["cy"],
                ref_cz=uc["cz"],
                ref_currents=uc["cur"],
                meta={
                    "holdout_idx": int(i),
                    "qi_family": fam,
                    "aspect_ratio": uc["R0"] / a_val,
                    "reqs_relaxed": reqs_relaxed.tolist(),
                    "reqs_tight": reqs_tight.tolist(),
                    "reqs_ref_tight": reqs_ref_tight,
                    "target_physics": qr,
                    "sanity_ref_metrics": {
                        "cc": ev["min_normalized_coil_to_coil_distance"],
                        "cp": ev["min_normalized_coil_to_plasma_distance"],
                        "cv": ev["max_normalized_coil_curvature"],
                        "fe": ev["max_normalized_field_error"],
                        "bn_rms": ev["bn_rms"],
                        "mean_B": ev["mean_B_tesla"],
                        "physical_gates": ev["physical_gates"],
                        "all_physical_gates_passed": True,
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
            print(
                f"  [PASS] {inst.instance_id} ({fam}): ref_fe={ev['max_normalized_field_error']:.5f}, "
                f"qi={qr.get('qi', -1):.3e}, iota={qr.get('iota_edge', 0):.3f}, "
                f"ref_dperp/a={ev['planarity']['max_dperp_over_a']:.2f}, 7-gates=OK",
                flush=True,
            )

    meta = {
        "suite": "Planar-QI-Bench",
        "version": "1.1",
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_total": len(instances),
        "nfp_counts": {str(nf): sum(1 for x in instances if x.nfp == nf) for nf in (2, 3, 4, 5)},
        "universal_clearance_floors": {"cc_over_a": 0.25, "cp_over_a": 0.50, "cv_a": 5.0},
        "specs": {"relaxed_fe": 0.03, "tight_fe": 0.01},
        "sanity_gate": "100% ref_fe < 0.01 + 7 physical gates + constellaration VMEC++/Boozer QI ranked",
    }
    print(f"\n[Planar-QI-Bench v1.1 DONE] Total verified QI equilibria: {len(instances)} | nfp={meta['nfp_counts']}", flush=True)
    return instances, meta


def build_holdout_multibasin_suite(train_npz: Path, out_path: Path, n_boundaries: int = 30, max_refs_per_boundary: int = 12) -> dict[str, Any]:
    """Build a 30-boundary holdout multi-basin ground-truth suite (>=10 real coilsets/boundary) for ID-Bench Mode Recall."""
    print("\n================ BUILDING ID HOLDOUT MULTI-BASIN SUITE (n=30, >=10 COILSETS EACH) ================", flush=True)
    d = np.load(train_npz)
    ho_idx = np.where(d["is_holdout"])[0]
    brc = d["boundary_r_cos"][ho_idx]
    bzs = d["boundary_z_sin"][ho_idx]
    cx = d["coil_x_n"][ho_idx]
    cy = d["coil_y_n"][ho_idx]
    cz = d["coil_z_n"][ho_idx]
    cur = d["currents"][ho_idx]
    nfp_a = d["n_field_periods"][ho_idx]
    nc_a = d["n_coils_per_half_period"][ho_idx]
    reqs_a = d["reqs"][ho_idx]
    mr_a = d["minor_radius"][ho_idx]

    # Group by (boundary_bytes, nfp, nc) so all references in a group share exact topology!
    groups: dict[tuple[bytes, int, int], list[int]] = {}
    for k in range(len(ho_idx)):
        key = (brc[k].tobytes() + bzs[k].tobytes(), int(nfp_a[k]), int(nc_a[k]))
        groups.setdefault(key, []).append(k)

    # Pick groups with >= 8 coilsets of the SAME (boundary, nfp, nc), stratified across nfp=2,3,4,5
    rng = np.random.default_rng(20261223)
    by_nfp: dict[int, list[list[int]]] = {2: [], 3: [], 4: [], 5: []}
    for (_, nf, _), idxs in groups.items():
        if len(idxs) >= 8 and nf in by_nfp:
            by_nfp[nf].append(idxs)
    for nf in by_nfp:
        by_nfp[nf].sort(key=lambda lst: -len(lst))
        pool = by_nfp[nf][:40]
        rng.shuffle(pool)
        by_nfp[nf] = pool

    selected: list[list[int]] = []
    quotas = {2: 7, 3: 9, 4: 8, 5: 6}
    for nf, q in quotas.items():
        selected.extend(by_nfp[nf][:q])

    arrays: dict[str, Any] = {}
    index = []
    for idx_s, ks in enumerate(selected):
        ks_use = ks[:max_refs_per_boundary]
        k0 = ks_use[0]
        nf = int(nfp_a[k0])
        nc = int(nc_a[k0])
        r_c = brc[k0].astype(np.float64)
        z_s = bzs[k0].astype(np.float64)
        # Use tightest achievable reqs across the group? Actually use median reqs so multiple basins are feasible!
        med_reqs = np.median(reqs_a[ks_use].astype(np.float64), axis=0)
        # Slightly relax reqs to p75 so most ground-truth basins in the group satisfy the target spec!
        ref_reqs = np.array(
            [
                float(np.percentile(reqs_a[ks_use, 0], 25)),
                float(np.percentile(reqs_a[ks_use, 1], 25)),
                float(np.percentile(reqs_a[ks_use, 2], 75)),
                float(np.percentile(reqs_a[ks_use, 3], 75)),
            ],
            dtype=np.float64,
        )
        p = f"mb_{idx_s:03d}"
        arrays[f"{p}_r_cos"] = r_c
        arrays[f"{p}_z_sin"] = z_s
        arrays[f"{p}_reqs"] = ref_reqs
        arrays[f"{p}_ref_cx"] = cx[ks_use, :nc].astype(np.float64)
        arrays[f"{p}_ref_cy"] = cy[ks_use, :nc].astype(np.float64)
        arrays[f"{p}_ref_cz"] = cz[ks_use, :nc].astype(np.float64)
        arrays[f"{p}_ref_currents"] = cur[ks_use, :nc].astype(np.float64)
        index.append(
            {
                "idx": idx_s,
                "instance_id": f"ho_mb_{idx_s:03d}_nfp{nf}_nc{nc}",
                "nfp": nf,
                "ncoils": nc,
                "minor_radius": float(mr_a[k0]),
                "n_refs": len(ks_use),
                "median_reqs": med_reqs.tolist(),
                "ref_reqs": ref_reqs.tolist(),
            }
        )
    meta = {"suite": "ID-Holdout-MultiBasin", "version": "1.1", "n_boundaries": len(index)}
    arrays["__metadata_json__"] = np.array(json.dumps(meta))
    arrays["__index_json__"] = np.array(json.dumps(index))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **arrays)
    print(f"[ID-Holdout-MultiBasin v1.1 DONE] Saved {len(index)} unseen holdout boundaries to {out_path}", flush=True)
    return meta


def topup_ood_suite(cache_dir: Path, ood_path: Path) -> tuple[list[rb.BenchmarkInstance], dict[str, Any]]:
    """Top up an already sanity-verified ood_eval_suite.npz so qa_qh>=30 and high_order>=12."""
    instances, prev_meta = rb.load_suite_npz(ood_path)
    used_qids = {int(x.meta["quasr_id"]) for x in instances if "quasr_id" in x.meta}
    accepted_sigs: dict[int, list[np.ndarray]] = {}
    for x in instances:
        accepted_sigs.setdefault(int(x.nfp), []).append(_boundary_signature_vec(x.r_cos, x.z_sin, x.minor_radius))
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
        rng.shuffle(matches)
        return matches[:max_candidates]

    # 1. Top up qa_qh to 30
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
                    and 4.2 <= r[ci["aspect_ratio"]] <= 11.5
                    and r[ci["max_elongation"]] <= 6.5
                    and 0.45 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 1.85
                    and r[ci["min_coil2coil_dist"]] * r[ci["aspect_ratio"]] >= 0.25
                    and r[ci["qs_error"]] < -1.5
                ),
                max_candidates=60,
            )
            added = verify_prepared_quasr_batch(
                cands, "qa_qh",
                lambda c, l=lbl: {"symmetry_class": l, "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"], "qs_error": c["qs_error"]},
                used_qids, accepted_sigs, cache_dir, target_n=take, max_fe_gate=0.01,
            )
            instances.extend(added)

    # 2. Top up high_order to 12 with verified (5,9) truncation break >= 0.015
    n_ho = sum(1 for x in instances if x.category == "high_order")
    need_ho = max(0, 12 - n_ho)
    if need_ho > 0:
        print(f"\n[TOPUP] high_order currently {n_ho}, adding {need_ho} verified high-order QUASR shapes...", flush=True)
        ho_cands = filter_quasr(
            lambda r: (
                r[ci["nfp"]] in (2, 3, 4, 5)
                and 3 <= r[ci["nc_per_hp"]] <= 7
                and 3.5 <= r[ci["aspect_ratio"]] <= 11.0
                and r[ci["max_elongation"]] >= 3.5
                and 0.35 <= r[ci["min_coil2surface_dist"]] * r[ci["aspect_ratio"]] <= 2.0
            ),
            max_candidates=160,
        )
        added_ho = verify_prepared_quasr_batch(
            ho_cands, "high_order",
            lambda c: {"symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"]},
            used_qids, accepted_sigs, cache_dir, target_n=need_ho, max_fe_gate=0.01,
            require_high_order_energy=5e-5, min_trunc59_fe=0.015, min_rel_diff=0.08,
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


def topup_v11_suites(
    cache_dir: Path, ood_path: Path, pqi_path: Path, train_npz: Path
) -> tuple[list[rb.BenchmarkInstance], dict[str, Any], list[rb.BenchmarkInstance], dict[str, Any]]:
    """Surgical 3-minute v1.1 top-up: add NCSX, HSX, ARIES-CS to OOD-Bench + 4 polished nfp=2 & W7-X QI to Planar-QI-Bench."""
    from desc.equilibrium import Equilibrium

    ood_inst, ood_meta = rb.load_suite_npz(ood_path)
    pqi_inst, pqi_meta = rb.load_suite_npz(pqi_path)
    existing_ood_ids = {x.instance_id for x in ood_inst}

    # 1. Add missing canonical DESC built-ins (NCSX, HSX in qa_qh; ARIES-CS in high_order) at strictly order-7!
    print("\n[TOPUP v1.1] Adding canonical DESC built-ins (NCSX, HSX, ARIES-CS)...", flush=True)
    for nm, nc_d, cat, scls, tcp in [
        ("NCSX", 6, "qa_qh", "QA", 0.48),
        ("HSX", 6, "qa_qh", "QH", 0.44),
        ("ARIES-CS", 6, "high_order", "QA", 0.48),
    ]:
        expected_id = f"desc_{nm.lower().replace('-', '_')}_{cat}"
        if expected_id in existing_ood_ids:
            continue
        inst = build_desc_builtin_instance(nm, nc_d, cat, scls, target_cp=tcp, max_fe_gate=0.01)
        if inst is not None:
            if cat == "high_order" and (inst.meta.get("trunc59_fe") or 0.0) < 0.015:
                print(f"  [SKIP] {nm} trunc59_fe={inst.meta.get('trunc59_fe')} < 0.015", flush=True)
            else:
                ood_inst.insert(0 if cat == "qa_qh" else len(ood_inst), inst)
                existing_ood_ids.add(inst.instance_id)

    # Top up qa_qh to >= 26 if needed with extra QA (nfp=4,5) / QH (nfp=2) QUASR shapes
    n_qaqh = sum(1 for x in ood_inst if x.category == "qa_qh")
    if n_qaqh < 26:
        used_qids = {int(x.meta["quasr_id"]) for x in ood_inst if "quasr_id" in x.meta}
        accepted_sigs: dict[int, list[np.ndarray]] = {}
        for x in ood_inst:
            accepted_sigs.setdefault(int(x.nfp), []).append(_boundary_signature_vec(x.r_cos, x.z_sin, x.minor_radius))
        ci, qdata = load_quasr_index(cache_dir)
        rng = np.random.default_rng(20261224)
        st_col = ci.get("surface_types")
        need = 26 - n_qaqh
        cands = []
        for row in qdata:
            if st_col is not None and (not row[st_col] or row[st_col][-1] != "exact"):
                continue
            if (
                row[ci["helicity"]] in (0, 1)
                and row[ci["nfp"]] in (2, 3, 4, 5)
                and 4 <= row[ci["nc_per_hp"]] <= 6
                and 4.2 <= row[ci["aspect_ratio"]] <= 11.5
                and row[ci["max_elongation"]] <= 6.5
                and 0.45 <= row[ci["min_coil2surface_dist"]] * row[ci["aspect_ratio"]] <= 1.85
                and row[ci["min_coil2coil_dist"]] * row[ci["aspect_ratio"]] >= 0.25
                and row[ci["qs_error"]] < -1.2
            ):
                cands.append(
                    {
                        "ID": int(row[ci["ID"]]), "nfp": int(row[ci["nfp"]]), "nc": int(row[ci["nc_per_hp"]]),
                        "helicity": int(row[ci["helicity"]]), "aspect_ratio": float(row[ci["aspect_ratio"]]),
                        "max_elongation": float(row[ci["max_elongation"]]), "qs_error": float(row[ci["qs_error"]]),
                    }
                )
        rng.shuffle(cands)
        added_qa = verify_prepared_quasr_batch(
            cands[:80], "qa_qh",
            lambda c: {"symmetry_class": "QA" if c["helicity"] == 0 else "QH", "aspect_ratio": c["aspect_ratio"], "max_elongation": c["max_elongation"], "qs_error": c["qs_error"]},
            used_qids, accepted_sigs, cache_dir, target_n=need, max_fe_gate=0.01,
        )
        ood_inst.extend(added_qa)

    by_cat: dict[str, int] = {}
    for x in ood_inst:
        by_cat[x.category] = by_cat.get(x.category, 0) + 1
    ood_meta = {**ood_meta, "n_total": len(ood_inst), "counts_by_category": by_cat, "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    # 2. Re-compute W7-X target_physics using half-period phase parity fallback + add 4 polished nfp=2 QI shapes!
    for x in pqi_inst:
        if "w7_x" in x.instance_id and not (x.meta.get("target_physics") or {}).get("ok"):
            print("\n[TOPUP v1.1] Re-evaluating W7-X constellaration QI with half-period phase shift...", flush=True)
            w7x_qi = _eval_constellaration_qi_worker((-1, x.r_cos, x.z_sin, x.nfp))
            x.meta["target_physics"] = w7x_qi
            print(f"  W7-X target_physics: {w7x_qi}", flush=True)

    n_nfp2 = sum(1 for x in pqi_inst if x.nfp == 2)
    need_nfp2 = max(0, 4 - n_nfp2)
    if need_nfp2 > 0:
        print(f"\n[TOPUP v1.1] Adding {need_nfp2} polished ref_fe<0.01 nfp=2 lowest-QI holdout shapes to Planar-QI-Bench...", flush=True)
        d = np.load(train_npz)
        ho_idx = np.where(d["is_holdout"])[0]
        brc, bzs = d["boundary_r_cos"], d["boundary_z_sin"]
        cx, cy, cz, cur = d["coil_x_n"], d["coil_y_n"], d["coil_z_n"], d["currents"]
        nfp_a, nc_a, reqs_a = d["n_field_periods"], d["n_coils_per_half_period"], d["reqs"]
        cand_rows = [int(i) for i in ho_idx if int(nfp_a[i]) == 2 and int(nc_a[i]) in (5, 6, 7, 8)]
        cand_rows.sort(key=lambda i: (-int(nc_a[i]), float(reqs_a[i, 3])))
        seen_bh: set[bytes] = set()
        pool_n2 = []
        for i in cand_rows:
            bh = brc[i].tobytes() + bzs[i].tobytes()
            if bh in seen_bh:
                continue
            seen_bh.add(bh)
            k_c = int(nc_a[i])
            r_c, z_s, cx_i, cy_i, cz_i, cur_i = normalize_to_R0_one(
                brc[i].astype(np.float64), bzs[i].astype(np.float64),
                cx[i, :k_c].astype(np.float64), cy[i, :k_c].astype(np.float64),
                cz[i, :k_c].astype(np.float64), cur[i, :k_c].astype(np.float64),
            )
            pool_n2.append({"ho_idx": i, "nc": k_c, "r_c": r_c, "z_s": z_s, "cx": cx_i, "cy": cy_i, "cz": cz_i, "cur": cur_i})
            if len(pool_n2) >= 20:
                break
        # Screen QI in parallel first, then polish lowest-QI candidates to ref_fe < 0.01!
        tasks = [(k, uc["r_c"], uc["z_s"], 2) for k, uc in enumerate(pool_n2)]
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=min(12, max(len(tasks), 1)), mp_context=mp_ctx, initializer=_quasr_worker_init) as pool:
            qi_res = list(pool.map(_eval_constellaration_qi_worker, tasks))
        for uc, qr in zip(pool_n2, qi_res):
            uc["qi_res"] = qr
        pool_n2.sort(key=lambda uc: (0 if uc["qi_res"].get("ok") else 1, float(uc["qi_res"].get("qi", 1e9))))

        added_n2 = 0
        for uc in pool_n2:
            if added_n2 >= need_nfp2:
                break
            r_c, z_s = uc["r_c"], uc["z_s"]
            dsurf = rb.build_desc_surface(r_c, z_s, nfp=2, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            cx_i, cy_i, cz_i, cur_i = uc["cx"], uc["cy"], uc["cz"], uc["cur"]
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx_i, cy=cy_i, cz=cz_i, currents=cur_i, nfp=2, sym=True,
                surf_m=80, surf_n=80, coil_n=200,
                check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                r_cos=r_c, z_sin=z_s,
            )
            if not (ev["max_normalized_field_error"] < 0.01 and ev["all_physical_gates_passed"]):
                cx_i, cy_i, cz_i, cur_i = _fast_gpu_ref_polish(
                    eq, cx_i, cy_i, cz_i, cur_i, reqs=np.array([0.25, 0.50, 5.0, 0.004]), nfp=2, sym=True, n_steps=1200
                )
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_i, cy=cy_i, cz=cz_i, currents=cur_i, nfp=2, sym=True,
                    surf_m=80, surf_n=80, coil_n=200,
                    check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    r_cos=r_c, z_sin=z_s,
                )
            if not (ev["max_normalized_field_error"] < 0.01 and ev["all_physical_gates_passed"]):
                print(
                    f"  [REJECT nfp2] ho{uc['ho_idx']} nc={uc['nc']}: fe={ev['max_normalized_field_error']:.5f}, "
                    f"len={ev['planarity']['mean_length_over_a']:.1f}, gates={ev['physical_gates']}",
                    flush=True,
                )
                continue
            a_val = float(ev["minor_radius"])
            R0_val = abs(float(np.asarray(eq.surface.compute("R0")["R0"])))
            qr = uc["qi_res"]
            inst = rb.BenchmarkInstance(
                instance_id=f"qi_nfp2_nc{uc['nc']}_ho{uc['ho_idx']}",
                category="planar_qi",
                source="coilstellaration_holdout",
                nfp=2,
                ncoils=uc["nc"],
                sym=True,
                r_cos=r_c,
                z_sin=z_s,
                reqs=np.array([0.25, 0.50, 5.0, 0.01], dtype=np.float64),
                minor_radius=a_val,
                ref_cx=cx_i,
                ref_cy=cy_i,
                ref_cz=cz_i,
                ref_currents=cur_i,
                meta={
                    "holdout_idx": int(uc["ho_idx"]),
                    "qi_family": "QI_holdout_nfp2",
                    "aspect_ratio": R0_val / a_val,
                    "reqs_relaxed": [0.25, 0.50, 5.0, 0.03],
                    "reqs_tight": [0.25, 0.50, 5.0, 0.01],
                    "target_physics": qr,
                    "sanity_ref_metrics": {
                        "cc": ev["min_normalized_coil_to_coil_distance"],
                        "cp": ev["min_normalized_coil_to_plasma_distance"],
                        "cv": ev["max_normalized_coil_curvature"],
                        "fe": ev["max_normalized_field_error"],
                        "bn_rms": ev["bn_rms"],
                        "mean_B": ev["mean_B_tesla"],
                        "physical_gates": ev["physical_gates"],
                        "all_physical_gates_passed": True,
                        "min_spd_rat": ev["planarity"]["min_spd_rat"],
                        "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                        "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                        "total_length_over_a": ev["planarity"]["sum_unique_length_over_a"] * 4,
                        "total_sq_torsion": ev["planarity"]["total_integrated_sq_torsion"],
                        "current_balance_ratio": ev["current_balance_ratio"],
                    },
                },
            )
            pqi_inst.insert(1 + added_n2, inst)
            added_n2 += 1
            print(f"  [PASS] {inst.instance_id}: ref_fe={ev['max_normalized_field_error']:.5f}, qi={qr.get('qi', -1):.3e}, 7-gates=OK", flush=True)

    pqi_meta = {
        **pqi_meta,
        "n_total": len(pqi_inst),
        "nfp_counts": {str(nf): sum(1 for x in pqi_inst if x.nfp == nf) for nf in (2, 3, 4, 5)},
        "updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    return ood_inst, ood_meta, pqi_inst, pqi_meta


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
    parser.add_argument("--topup-v11", action="store_true", help="Surgical top-up adding NCSX/HSX/ARIES-CS + nfp=2 Planar-QI + W7-X QI")
    args = parser.parse_args()

    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    ood_path = cache_dir / "ood_eval_suite.npz"
    pqi_path = cache_dir / "planar_qi_suite.npz"
    mb_path = cache_dir / "id_holdout_multibasin_suite.npz"
    if args.topup_v11 and ood_path.exists() and pqi_path.exists():
        ood_instances, ood_meta, pqi_instances, pqi_meta = topup_v11_suites(
            cache_dir, ood_path, pqi_path, Path(args.train_npz)
        )
        rb.save_suite_npz(ood_path, ood_instances, ood_meta)
        rb.save_suite_npz(pqi_path, pqi_instances, pqi_meta)
        mb_meta = json.loads(str(np.load(mb_path, allow_pickle=False)["__metadata_json__"])) if mb_path.exists() else build_holdout_multibasin_suite(Path(args.train_npz), mb_path)
    elif args.topup_ood and ood_path.exists() and pqi_path.exists():
        ood_instances, ood_meta = topup_ood_suite(cache_dir, ood_path)
        rb.save_suite_npz(ood_path, ood_instances, ood_meta)
        pqi_instances, pqi_meta = rb.load_suite_npz(pqi_path)
        mb_meta = build_holdout_multibasin_suite(Path(args.train_npz), mb_path)
    else:
        ood_instances, ood_meta = build_ood_suite(cache_dir)
        rb.save_suite_npz(ood_path, ood_instances, ood_meta)
        pqi_instances, pqi_meta = build_planar_qi_suite(Path(args.train_npz), ood_instances=ood_instances)
        rb.save_suite_npz(pqi_path, pqi_instances, pqi_meta)
        mb_meta = build_holdout_multibasin_suite(Path(args.train_npz), mb_path)

    # Pick balanced 10-shape OOD subset for Init-Bench Tier B (incl. real QUASR QA/QH + DESC built-ins!):
    # 2 DESC QA/QH (NCSX, HSX) + 2 QUASR QA/QH + 2 unseen_topology + 2 high_order (1 DESC + 1 QUASR) + 2 extreme_geom
    tier_b_ood_ids = []
    desc_qa = [x.instance_id for x in ood_instances if x.category == "qa_qh" and x.source == "desc_builtin"]
    quasr_qa = [x.instance_id for x in ood_instances if x.category == "qa_qh" and x.source == "quasr"]
    tier_b_ood_ids.extend(desc_qa[:2] + quasr_qa[:2])
    tier_b_ood_ids.extend([x.instance_id for x in ood_instances if x.category == "unseen_topology"][:2])
    desc_ho = [x.instance_id for x in ood_instances if x.category == "high_order" and x.source == "desc_builtin"]
    quasr_ho = [x.instance_id for x in ood_instances if x.category == "high_order" and x.source == "quasr"]
    tier_b_ood_ids.extend((desc_ho[:1] + quasr_ho[:2])[:2])
    tier_b_ood_ids.extend([x.instance_id for x in ood_instances if x.category == "extreme_geom"][:2])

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
                "trunc59_fe": x.meta.get("trunc59_fe"),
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
                "target_physics": x.meta.get("target_physics"),
                "reqs_relaxed": x.meta.get("reqs_relaxed"),
                "reqs_tight": x.meta.get("reqs_tight"),
                "sanity": x.meta.get("sanity_ref_metrics", {}),
            }
            for x in pqi_instances
        ],
        "id_holdout_multibasin_path": str(mb_path),
        "id_holdout_multibasin_meta": mb_meta,
        "init_bench_tier_b_ood_ids": tier_b_ood_ids,
    }
    out_p = Path(args.summary_out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ALL SUITES FROZEN & SANITY-VERIFIED in {summary['elapsed_s']}s] Report: {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
