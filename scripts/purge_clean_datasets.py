#!/usr/bin/env python3
"""Purge ALL 16-Gauge + 4-Symmetry Canonical Near-Twins From Training Caches (Option B).

Produces 100% leakage-certified training caches atomically from existing caches:
  - joint_cs_quasr_train_clean.npz
  - amp_flow_v3_sidecar_clean.npz
  - amp_flow_ood_cert_clean.npz
  - clean_v45_leakage_audit.json

Closes BOTH discrete stellarator-symmetric coordinate gauges AND continuous poloidal
reparameterization warps:
  1. 16 discrete stellarator-symmetric Fourier gauges (m=0 folded cleanly BEFORE/AFTER):
       (theta -> theta+pi) x (zeta -> zeta+pi/nfp) x (theta -> -theta on m>0) x (Z -> -Z)
     checked on BOTH (5, 9) and (13, 25) signatures under BOTH R0-norm and a-shape-norm.
  2. 4-symmetry canonical arclength cross-section distance (surf_feats with
     canonical_arclength=True, which quotients out arbitrary continuous poloidal warps,
     checked across {id, Z->-Z} x {ze, pi/nfp - ze}).
  3. Hard QUASR ID blocklist across OOD-64 & COOD-66.

Protected boundary union covers EVERY frozen eval suite:
  - ood_eval_suite.npz (64, incl. DESC-7)
  - planar_qi_suite.npz (20, incl. W7-X)
  - id_holdout_multibasin_suite.npz (30)
  - constraint_ood_suite_v1.npz (66)
  - ALL unique boundaries in variable_shape_eval (or ID-60 fallback)
  - Optional variable_shape_train[is_holdout]

Enforces 8 hard remap invariants + recomputes raw & residual-frame mode_mean/mode_std
strictly from surviving ~row_is_val rows before atomic write.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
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

from eval import constraint_ood_bench as cood
from eval import research_bench as rb
from lib import surface_cloud_fm as scfm


# =============================================================================
# 1. Exact 16-Gauge Fourier Folding + 4-Symmetry Canonical Arclength Signatures
# =============================================================================


def fold_m0_symmetric(rc: np.ndarray, zs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fold m=0, n<0 entries cleanly into m=0, n>0 (exact stellarator symmetry).

    R(th, ze) = sum r_{m,n} cos(m*th - n*nfp*ze), Z(th, ze) = sum z_{m,n} sin(m*th - n*nfp*ze).
    For m=0: cos(-(-n)*phi) = cos(-n*phi) -> +r_{0,-n}; sin(-(-n)*phi) = -sin(-n*phi) -> -z_{0,-n}.
    """
    rc_f = np.asarray(rc, dtype=np.float64).copy()
    zs_f = np.asarray(zs, dtype=np.float64).copy()
    N = (rc_f.shape[1] - 1) // 2
    if N > 0:
        neg_n = np.arange(0, N)
        pos_n = 2 * N - neg_n
        rc_f[0, pos_n] += rc_f[0, neg_n]
        zs_f[0, pos_n] -= zs_f[0, neg_n]
        rc_f[0, :N] = 0.0
        zs_f[0, :N] = 0.0
    zs_f[0, N] = 0.0
    return rc_f, zs_f


def gauge16_fourier_sigs(
    rc_norm: np.ndarray, zs_norm: np.ndarray, a_n: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return all 16 discrete stellarator-symmetric gauge transforms of (rc_norm, zs_norm).

    Inputs `rc_norm, zs_norm` MUST already be normalized by R0 (so `rc_norm[0, N] == 1.0`).
    Returns `(g59_r0, g59_a, gfull_r0, gfull_a)` of shapes `(16, 90)` and `(16, 650)`.
    """
    rc_c, zs_c = fold_m0_symmetric(rc_norm, zs_norm)
    M, W = rc_c.shape
    N = (W - 1) // 2
    m = np.arange(M, dtype=np.int64)[:, None]
    n = np.arange(-N, N + 1, dtype=np.int64)[None, :]
    a_safe = max(float(a_n), 1e-4)

    def _pack(r: np.ndarray, z: np.ndarray, m_lim: int, n_lim: int) -> tuple[np.ndarray, np.ndarray]:
        rf, zf = fold_m0_symmetric(r, z)
        brc = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        bzs = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        mc = min(m_lim, M)
        nc = min(n_lim, N)
        brc[:mc, n_lim - nc : n_lim + nc + 1] = rf[:mc, N - nc : N + nc + 1]
        bzs[:mc, n_lim - nc : n_lim + nc + 1] = zf[:mc, N - nc : N + nc + 1]
        brc[0, n_lim] = 0.0
        v_r0 = np.concatenate([brc.ravel(), bzs.ravel()])
        return v_r0, v_r0 / a_safe

    out_59_r0, out_59_a, out_f_r0, out_f_a = [], [], [], []
    for flip_th in (False, True):
        r0 = rc_c.copy()
        z0 = zs_c.copy()
        if flip_th and M > 1:
            # theta -> -theta ONLY affects m > 0: cos(-m*th - n*phi)=cos(m*th + n*phi),
            # sin(-m*th - n*phi) = -sin(m*th + n*phi). m = 0 has NO theta dependence!
            r0[1:] = r0[1:, ::-1]
            z0[1:] = -z0[1:, ::-1]
        for sh_th in (0, 1):
            s_m = ((-1.0) ** m) if sh_th else 1.0
            for sh_ze in (0, 1):
                s_n = ((-1.0) ** n) if sh_ze else 1.0
                r1 = r0 * s_m * s_n
                z1 = z0 * s_m * s_n
                for flip_z in (1.0, -1.0):
                    v59_r0, v59_a = _pack(r1, flip_z * z1, 5, 4)
                    vf_r0, vf_a = _pack(r1, flip_z * z1, 13, 12)
                    out_59_r0.append(v59_r0)
                    out_59_a.append(v59_a)
                    out_f_r0.append(vf_r0)
                    out_f_a.append(vf_a)
    return (
        np.stack(out_59_r0, axis=0),
        np.stack(out_59_a, axis=0),
        np.stack(out_f_r0, axis=0),
        np.stack(out_f_a, axis=0),
    )


def canonical_single_fourier_sigs(
    rc_norm: np.ndarray, zs_norm: np.ndarray, a_n: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single canonical (m=0-folded, R0-normalized) (5,9) and (13,25) R0/a signatures for a candidate boundary."""
    rf, zf = fold_m0_symmetric(rc_norm, zs_norm)
    M, W = rf.shape
    N = (W - 1) // 2
    r0_val = float(abs(rf[0, N]))
    if r0_val > 1e-8 and abs(r0_val - 1.0) > 1e-6:
        rf = rf / r0_val
        zf = zf / r0_val
    a_safe = max(float(a_n), 1e-4)

    def _pack(m_lim: int, n_lim: int) -> tuple[np.ndarray, np.ndarray]:
        brc = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        bzs = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        mc = min(m_lim, M)
        nc = min(n_lim, N)
        brc[:mc, n_lim - nc : n_lim + nc + 1] = rf[:mc, N - nc : N + nc + 1]
        bzs[:mc, n_lim - nc : n_lim + nc + 1] = zf[:mc, N - nc : N + nc + 1]
        brc[0, n_lim] = 0.0
        v_r0 = np.concatenate([brc.ravel(), bzs.ravel()])
        return v_r0, v_r0 / a_safe

    v59_r0, v59_a = _pack(5, 4)
    vf_r0, vf_a = _pack(13, 12)
    return v59_r0, v59_a, vf_r0, vf_a


# Pure geometry shape channels of surf_feats (excludes boundary-independent angle grid channels 4,5,6,7,14,15)
SHAPE_CH_IDX = np.array([0, 1, 2, 3, 8, 9, 10, 11, 12, 13], dtype=np.int32)


def canonical_4sym_surf_sigs(rc: np.ndarray, zs: np.ndarray, nfp: int, minor_radius: float | None = None) -> np.ndarray:
    """Return (4, 256*10) pure-shape canonical arclength surf_feats across {id, Z->-Z} x {ze, ze+pi/nfp}.

    Because `canonical_arclength=True` resamples every poloidal cross-section CCW starting
    from the outboard midplane, this quotients out ALL continuous poloidal reparameterization
    warps theta -> theta + lambda(theta, zeta) AND all remaining 3D rigid stellarator symmetries.
    Uses ONLY pure shape channels (excluding grid angle channels 4,5,6,7,14,15) to avoid denominator dilution.
    """
    rc_f, zs_f = fold_m0_symmetric(rc, zs)
    M, W = rc_f.shape
    N = (W - 1) // 2
    n = np.arange(-N, N + 1, dtype=np.int64)[None, :]
    sigs = []
    for sh_ze in (0, 1):
        s_n = ((-1.0) ** n) if sh_ze else 1.0
        r1 = rc_f * s_n
        z1 = zs_f * s_n
        for flip_z in (1.0, -1.0):
            cl = scfm.extract_surface_cloud(
                r1, flip_z * z1, nfp=int(nfp), sym=True, minor_radius=minor_radius, canonical_arclength=True
            )
            sf_shape = np.asarray(cl["surf_feats"], dtype=np.float64)[:, SHAPE_CH_IDX]
            sigs.append(sf_shape.ravel())
    return np.stack(sigs, axis=0)


# =============================================================================
# 2. Vectorized Distance Engine & Protected Suite Loader
# =============================================================================


def _min_rel_l2_chunked(V: np.ndarray, P: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Compute min_j ||V_i - P_j|| / max(||V_i||, ||P_j||, 1e-8) for each row i of V."""
    n = V.shape[0]
    out = np.full(n, 1e9, dtype=np.float64)
    if n == 0 or P.shape[0] == 0:
        return out
    nV = np.linalg.norm(V, axis=1)
    nP = np.linalg.norm(P, axis=1)
    for s in range(0, n, chunk):
        e = min(s + chunk, n)
        d2 = np.maximum(0.0, nV[s:e, None] ** 2 + nP[None, :] ** 2 - 2.0 * (V[s:e] @ P.T))
        rel = np.sqrt(d2) / np.maximum(np.maximum(nV[s:e, None], nP[None, :]), 1e-8)
        out[s:e] = rel.min(axis=1)
    return out


def compute_5way_min_dists(
    bdy_rc: np.ndarray,
    bdy_zs: np.ndarray,
    bdy_nfp: np.ndarray,
    a_n: np.ndarray,
    surf_feats_canon: np.ndarray,
    prot_by_nfp: dict[int, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    """Compute all 5 minimum distances (16g_59_r0, 16g_59_a, 16g_full_r0, 16g_full_a, 4sym_surf)."""
    U = len(bdy_nfp)
    res = {k: np.full(U, 1e9, dtype=np.float64) for k in ("g59_r0", "g59_a", "gfull_r0", "gfull_a", "surf_4sym")}
    sf_arr = np.asarray(surf_feats_canon, dtype=np.float64)
    sf_flat = (sf_arr[:, :, SHAPE_CH_IDX] if sf_arr.ndim == 3 and sf_arr.shape[-1] == 16 else sf_arr).reshape(U, -1)

    for nfp_val, pbank in prot_by_nfp.items():
        idx = np.where(bdy_nfp == int(nfp_val))[0]
        if len(idx) == 0:
            continue
        v59_r0 = np.empty((len(idx), 90), dtype=np.float64)
        v59_a = np.empty((len(idx), 90), dtype=np.float64)
        vf_r0 = np.empty((len(idx), 650), dtype=np.float64)
        vf_a = np.empty((len(idx), 650), dtype=np.float64)
        for ii, u in enumerate(idx):
            v59_r0[ii], v59_a[ii], vf_r0[ii], vf_a[ii] = canonical_single_fourier_sigs(
                bdy_rc[u], bdy_zs[u], float(a_n[u])
            )
        res["g59_r0"][idx] = np.minimum(res["g59_r0"][idx], _min_rel_l2_chunked(v59_r0, pbank["g59_r0"]))
        res["g59_a"][idx] = np.minimum(res["g59_a"][idx], _min_rel_l2_chunked(v59_a, pbank["g59_a"]))
        res["gfull_r0"][idx] = np.minimum(res["gfull_r0"][idx], _min_rel_l2_chunked(vf_r0, pbank["gfull_r0"]))
        res["gfull_a"][idx] = np.minimum(res["gfull_a"][idx], _min_rel_l2_chunked(vf_a, pbank["gfull_a"]))
        res["surf_4sym"][idx] = np.minimum(res["surf_4sym"][idx], _min_rel_l2_chunked(sf_flat[idx], pbank["surf_4sym"]))
    return res


def load_all_protected_boundaries(
    data_cache_dir: Path,
    include_full_var_eval: bool = True,
    include_train_holdout: bool = True,
) -> tuple[set[int], dict[int, dict[str, np.ndarray]], dict[int, dict[str, np.ndarray]], dict[str, int]]:
    """Load ALL protected boundaries across frozen v1.1 + COOD v1.0 + official variable_shape eval.

    Returns `(prot_qids, eval_by_nfp, holdout_by_nfp, counts)` where `eval_by_nfp` covers all
    strict eval suites (`OOD-64`, `Planar-QI-20`, `Holdout-30`, `COOD-66`, full `variable_shape_eval`)
    purged at `real_thr=0.08`, and `holdout_by_nfp` covers the remaining non-Holdout-30 rows of
    `variable_shape_train[is_holdout]` checked separately at `holdout_thr=0.02` so dense CS training
    neighborhoods are preserved with zero exact/near-duplicate holdout leakage.
    """
    prot_qids: set[int] = set()
    raw_eval: dict[int, dict[str, list[np.ndarray]]] = {}
    raw_ho: dict[int, dict[str, list[np.ndarray]]] = {}
    counts: dict[str, int] = {}
    seen_eval_raw: set[tuple[int, bytes]] = set()
    seen_eval_canon: set[tuple[int, bytes]] = set()
    seen_ho_raw: set[tuple[int, bytes]] = set()

    def _add_to(
        rc: np.ndarray,
        zs: np.ndarray,
        nfp: int,
        minor_radius: float | None,
        bucket: dict[int, dict[str, list[np.ndarray]]],
        seen_raw: set[tuple[int, bytes]],
        seen_canon: set[tuple[int, bytes]] | None,
    ) -> bool:
        rc_a = np.asarray(rc, dtype=np.float64)
        zs_a = np.asarray(zs, dtype=np.float64)
        N_loc = (rc_a.shape[1] - 1) // 2
        r0_fast = float(abs(rc_a[0, N_loc]))
        if r0_fast <= 1e-8:
            r0_fast = 1.0
        raw_key = (int(nfp), np.round(rc_a / r0_fast, 6).tobytes() + np.round(zs_a / r0_fast, 6).tobytes())
        if raw_key in seen_raw:
            return False
        seen_raw.add(raw_key)

        R0, a_c, _ = scfm.compute_minor_radius_from_rz(rc_a, zs_a, int(nfp))
        a_n = (float(minor_radius) / R0) if (minor_radius is not None and float(minor_radius) > 1e-8) else (a_c / R0)
        rc_n = rc_a / R0
        zs_n = zs_a / R0
        _, _, vf_r0, _ = canonical_single_fourier_sigs(rc_n, zs_n, a_n)
        ckey = (int(nfp), np.round(vf_r0, 7).tobytes())
        if seen_canon is not None:
            if ckey in seen_canon:
                return False
            seen_canon.add(ckey)

        g59_r0, g59_a, gf_r0, gf_a = gauge16_fourier_sigs(rc_n, zs_n, a_n)
        s4 = canonical_4sym_surf_sigs(rc_a, zs_a, int(nfp), minor_radius=float(a_n * R0))
        b = bucket.setdefault(
            int(nfp), {"g59_r0": [], "g59_a": [], "gfull_r0": [], "gfull_a": [], "surf_4sym": []}
        )
        b["g59_r0"].append(g59_r0)
        b["g59_a"].append(g59_a)
        b["gfull_r0"].append(gf_r0)
        b["gfull_a"].append(gf_a)
        b["surf_4sym"].append(s4)
        return True

    def _add(rc: np.ndarray, zs: np.ndarray, nfp: int, minor_radius: float | None) -> bool:
        return _add_to(rc, zs, nfp, minor_radius, raw_eval, seen_eval_raw, seen_eval_canon)

    for fn in ("ood_eval_suite.npz", "planar_qi_suite.npz"):
        p = data_cache_dir / fn
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen suite: {p}")
        insts, _ = rb.load_suite_npz(p)
        counts[fn] = len(insts)
        for inst in insts:
            qid = inst.meta.get("quasr_id") if isinstance(getattr(inst, "meta", None), dict) else None
            if qid is not None:
                prot_qids.add(int(qid))
            _add(inst.r_cos, inst.z_sin, inst.nfp, inst.minor_radius)

    mb_p = data_cache_dir / "id_holdout_multibasin_suite.npz"
    if not mb_p.exists():
        raise FileNotFoundError(f"Missing frozen suite: {mb_p}")
    mb = np.load(mb_p, allow_pickle=False)
    mb_idx = json.loads(str(mb["__index_json__"]))
    counts["id_holdout_multibasin_suite.npz"] = len(mb_idx)
    for rec in mb_idx:
        pref = f"mb_{int(rec['idx']):03d}"
        _add(mb[f"{pref}_r_cos"], mb[f"{pref}_z_sin"], int(rec["nfp"]), float(rec["minor_radius"]))

    cood_p = data_cache_dir / "constraint_ood_suite_v1.npz"
    if not cood_p.exists():
        raise FileNotFoundError(f"Missing frozen suite: {cood_p}")
    cinsts, _ = cood.load_constraint_ood_suite_npz(cood_p)
    counts["constraint_ood_suite_v1.npz"] = len(cinsts)
    for inst in cinsts:
        cm = getattr(inst, "cert_meta", None)
        qid = cm.get("quasr_id") if isinstance(cm, dict) else None
        if qid is None:
            m_q = re.search(r"quasr[_-]?(\d+)", f"{getattr(inst, 'instance_id', '')} {getattr(inst, 'source', '')}", re.IGNORECASE)
            if m_q:
                qid = int(m_q.group(1))
        if qid is not None:
            prot_qids.add(int(qid))
        _add(inst.r_cos, inst.z_sin, inst.nfp, inst.minor_radius)

    # Official variable_shape eval split: load ALL unique boundaries via coilstellaration.data_utils first!
    n_eval_added = 0
    if include_full_var_eval:
        loaded_full = False
        try:
            from coilstellaration import data_utils

            seen_bid: set[str] = set()
            for strat in ("loose", "medium", "tight"):
                df = data_utils.load_benchmark_dataframe(track="variable_shape", stratum=strat, split="eval")
                if "constellaration_boundary_id" in df.columns:
                    keep_mask = []
                    for bid in df["constellaration_boundary_id"].tolist():
                        bstr = str(bid)
                        if bstr not in seen_bid:
                            seen_bid.add(bstr)
                            keep_mask.append(True)
                        else:
                            keep_mask.append(False)
                    sub_df = df.loc[keep_mask]
                else:
                    sub_df = df
                if len(sub_df) == 0:
                    continue
                for e in data_utils.load_dataset(sub_df, n=0):
                    if _add(e.boundary.r_cos, e.boundary.z_sin, int(e.boundary.n_field_periods), None):
                        n_eval_added += 1
            loaded_full = True
        except Exception as exc:
            print(f"  [WARN] coilstellaration full eval load unavailable ({exc}); trying EVAL_CACHE_DIR / ID-60 fallback.", flush=True)

        if not loaded_full:
            try:
                from scripts.run_phase3_id_ood_init_baselines import load_id_eval_instances

                if paths.EVAL_CACHE_DIR.exists():
                    for cand_npz in sorted(paths.EVAL_CACHE_DIR.glob("*variable_shape*eval*.npz")):
                        ev_d = np.load(cand_npz, allow_pickle=False)
                        if "boundary_r_cos" in ev_d and "boundary_z_sin" in ev_d and "n_field_periods" in ev_d:
                            rcs = np.asarray(ev_d["boundary_r_cos"], dtype=np.float64)
                            zss = np.asarray(ev_d["boundary_z_sin"], dtype=np.float64)
                            nfps = np.asarray(ev_d["n_field_periods"], dtype=np.int32)
                            for i in range(len(nfps)):
                                if _add(rcs[i], zss[i], int(nfps[i]), None):
                                    n_eval_added += 1
                            loaded_full = True
                if not loaded_full:
                    id60 = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
                    for inst in id60:
                        if _add(inst.r_cos, inst.z_sin, inst.nfp, inst.minor_radius):
                            n_eval_added += 1
            except Exception as exc2:
                print(f"  [WARN] Could not load ID-60 fallback ({exc2}); continuing with frozen suites.", flush=True)
    counts["official_id_eval_unique_added"] = n_eval_added

    # Remaining non-Holdout-30 variable_shape_train[is_holdout] unique boundaries (separate bank for holdout_thr!)
    n_ho_added = 0
    if include_train_holdout:
        vs_p = data_cache_dir / "variable_shape_train.npz"
        if vs_p.exists():
            vs = np.load(vs_p, allow_pickle=False)
            if "is_holdout" in vs:
                ho = np.asarray(vs["is_holdout"], dtype=bool)
                rcs = np.asarray(vs["boundary_r_cos"][ho], dtype=np.float64)
                zss = np.asarray(vs["boundary_z_sin"][ho], dtype=np.float64)
                nfps = np.asarray(vs["n_field_periods"][ho], dtype=np.int32)
                for i in range(len(nfps)):
                    if _add_to(rcs[i], zss[i], int(nfps[i]), None, raw_ho, seen_ho_raw, None):
                        n_ho_added += 1
    counts["train_is_holdout_unique_added"] = n_ho_added

    eval_by_nfp = {nf: {k: np.concatenate(v, axis=0) for k, v in d.items()} for nf, d in raw_eval.items()}
    ho_by_nfp = {nf: {k: np.concatenate(v, axis=0) for k, v in d.items()} for nf, d in raw_ho.items()}
    counts["unique_protected_eval_total"] = len(seen_eval_canon)
    return prot_qids, eval_by_nfp, ho_by_nfp, counts


# =============================================================================
# 3. Atomic Contiguous Purge & Remap Engine (Pure NumPy, Unit-Tested)
# =============================================================================


def purge_joint_and_sidecar_arrays(
    joint_d: dict[str, np.ndarray],
    sidecar_d: dict[str, np.ndarray],
    keep_bdy: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Atomically purge unique boundaries `~keep_bdy` from BOTH joint & sidecar with 8 hard invariants."""
    keep_bdy = np.asarray(keep_bdy, dtype=bool)
    bdy_src_old = np.asarray(joint_d["bdy_source_u"], dtype=np.int8)
    N_u = len(bdy_src_old)
    if keep_bdy.shape != (N_u,):
        raise ValueError(f"keep_bdy shape {keep_bdy.shape} != ({N_u},)")
    if sidecar_d["bdy_rc_u"].shape[0] != N_u:
        raise ValueError(f"sidecar N_u {sidecar_d['bdy_rc_u'].shape[0]} != joint N_u {N_u}")

    # Assert contiguous CS-then-QUASR block layout before slicing quasr_ids_accepted
    cs_idx = np.nonzero(bdy_src_old == 0)[0]
    q_idx = np.nonzero(bdy_src_old == 1)[0]
    if len(cs_idx) > 0 and len(q_idx) > 0 and int(cs_idx.max()) >= int(q_idx.min()):
        raise ValueError("Expected CS unique boundaries to precede QUASR unique boundaries contiguously")

    old_to_new = np.full(N_u, -1, dtype=np.int32)
    kept_bdy_idx = np.nonzero(keep_bdy)[0]
    N_u_new = len(kept_bdy_idx)
    if N_u_new == 0:
        raise ValueError("All boundaries purged!")
    old_to_new[kept_bdy_idx] = np.arange(N_u_new, dtype=np.int32)

    bdy_all_old = np.asarray(joint_d["bdy_all"], dtype=np.int32)
    keep_row = keep_bdy[bdy_all_old]
    bdy_all_new = old_to_new[bdy_all_old[keep_row]]
    N_rows = len(bdy_all_old)
    N_rows_new = int(np.sum(keep_row))
    if N_rows_new == 0:
        raise ValueError("All coil rows purged!")

    bdy_keys_joint = {
        "surf_feats_u", "surf_xyz_u", "surf_nrm_u", "surf_ze_u",
        "a_n_u", "elong_u", "bdy_source_u", "bdy_is_val",
    }
    row_keys_joint = {
        "loc_all", "ctx_all", "phi_all", "axc_all", "nfp_all", "nc_all",
        "bdy_all", "src_all", "ach_reqs", "reqs_orig_all", "d_self_min", "row_is_val",
    }

    j_new: dict[str, np.ndarray] = {}
    for k, arr in joint_d.items():
        if k == "bdy_all":
            j_new[k] = bdy_all_new
        elif k == "quasr_ids_accepted":
            q_mask = keep_bdy[bdy_src_old == 1]
            j_new[k] = np.asarray(arr)[q_mask]
        elif k in bdy_keys_joint:
            j_new[k] = np.asarray(arr)[keep_bdy]
        elif k in row_keys_joint:
            j_new[k] = np.asarray(arr)[keep_row]
        elif k in ("mode_mean", "mode_std", "res_mode_mean", "res_mode_std"):
            continue  # recomputed cleanly below strictly on surviving ~row_is_val rows!
        else:
            # Defensive: preserve any extra metadata scalars cleanly, fail loudly on unknown N_u/N_rows arrays
            a_np = np.asarray(arr)
            if a_np.ndim >= 1 and a_np.shape[0] in (N_u, N_rows):
                raise ValueError(f"Unhandled array key {k!r} with shape {a_np.shape} in joint cache")
            j_new[k] = a_np

    # Recompute BOTH raw mode_mean/mode_std AND residual-frame res_mode_mean/res_mode_std
    # strictly from ALL surviving clean real ~row_is_val rows (ZERO val or test leakage!)
    tr_mask = ~np.asarray(j_new["row_is_val"], dtype=bool)
    loc_tr = np.asarray(j_new["loc_all"][tr_mask], dtype=np.float64)
    ctx_tr = np.asarray(j_new["ctx_all"][tr_mask], dtype=np.float64).copy()
    ach_tr = np.asarray(j_new["ach_reqs"][tr_mask], dtype=np.float64)
    nc_tr = np.asarray(j_new["nc_all"][tr_mask], dtype=np.int32)
    valid_c = np.arange(loc_tr.shape[1])[None, :] < nc_tr[:, None]
    flat_raw = loc_tr[valid_c]
    j_new["mode_mean"] = np.mean(flat_raw, axis=0).astype(np.float32)
    j_new["mode_std"] = np.maximum(np.std(flat_raw, axis=0), 0.025).astype(np.float32)

    # Residual-frame stats MUST use achieved req_cp (ctx[:, -2] = ctx[:, -3] + ach_reqs[:, 1]),
    # matching train_learned_regcoil_fm.py:215 bit-for-bit!
    ctx_tr[:, :, -2] = ctx_tr[:, :, -3] + ach_tr[:, 1:2]
    base_tr = scfm.make_base_local_from_ctx_np(ctx_tr)
    flat_res = (loc_tr - base_tr)[valid_c]
    j_new["res_mode_mean"] = np.mean(flat_res, axis=0).astype(np.float32)
    j_new["res_mode_std"] = np.maximum(np.std(flat_res, axis=0), 0.025).astype(np.float32)

    s_new: dict[str, np.ndarray] = {}
    for k, arr in sidecar_d.items():
        a_np = np.asarray(arr)
        if a_np.ndim >= 1 and a_np.shape[0] == N_u:
            s_new[k] = a_np[keep_bdy]
        else:
            s_new[k] = a_np

    # ---- 8 Mandatory Hard Remap Invariants ----
    assert np.all((bdy_all_new >= 0) & (bdy_all_new < N_u_new)), "Invariant 1 failed: bdy_all out of bounds"
    assert j_new["surf_feats_u"].shape[0] == s_new["bdy_rc_u"].shape[0] == N_u_new, "Invariant 2 failed: N_u mismatch"
    if "quasr_ids_accepted" in j_new:
        assert len(j_new["quasr_ids_accepted"]) == int(np.sum(j_new["bdy_source_u"] == 1)), "Invariant 3 failed: quasr_ids len"
    assert np.array_equal(j_new["row_is_val"], j_new["bdy_is_val"][bdy_all_new]), "Invariant 4 failed: row_is_val mismatch"
    assert np.array_equal(j_new["src_all"], j_new["bdy_source_u"][bdy_all_new]), "Invariant 5 failed: src_all mismatch"
    assert np.array_equal(j_new["nfp_all"], s_new["bdy_nfp_u"][bdy_all_new]), "Invariant 6 failed: cross-file nfp mismatch"
    old_r = np.nonzero(keep_row)[0]
    check_r = old_r[:: max(1, len(old_r) // 256)]
    new_r = np.arange(len(old_r))[:: max(1, len(old_r) // 256)]
    assert np.array_equal(j_new["surf_feats_u"][bdy_all_new[new_r]], joint_d["surf_feats_u"][bdy_all_old[check_r]]), "Invariant 7a failed: surf_feats mismatch"
    assert np.array_equal(s_new["bdy_rc_u"][bdy_all_new[new_r]], sidecar_d["bdy_rc_u"][bdy_all_old[check_r]]), "Invariant 7b failed: bdy_rc mismatch"
    assert np.all(np.isfinite(j_new["res_mode_mean"])) and np.all(j_new["res_mode_std"] >= 0.025), "Invariant 8 failed: invalid stats"

    return j_new, s_new


def purge_ood_cert_arrays(
    ood_d: dict[str, np.ndarray],
    keep_mask: np.ndarray,
) -> dict[str, np.ndarray]:
    """Slice all flat (M, ...) arrays of amp_flow_ood_cert_gen2frame.npz by keep_mask."""
    keep_mask = np.asarray(keep_mask, dtype=bool)
    M = len(keep_mask)
    if int(np.sum(keep_mask)) == 0:
        raise ValueError("All OOD-cert rows purged!")
    out: dict[str, np.ndarray] = {}
    for k, arr in ood_d.items():
        a_np = np.asarray(arr)
        if a_np.ndim >= 1 and a_np.shape[0] == M:
            out[k] = a_np[keep_mask]
        else:
            out[k] = a_np
    return out


def _atomic_savez(out_path: Path, payload: dict[str, np.ndarray]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_name(out_path.name + ".tmp.npz")
    np.savez(tmp_path, **payload)
    os.replace(tmp_path, out_path)


def main() -> int:
    ap = argparse.ArgumentParser(description="16-Gauge + 4-Symmetry Canonical Leakage Purge (Option B)")
    ap.add_argument("--data-cache", default=str(paths.DATA_CACHE_DIR))
    ap.add_argument("--joint-in", default="")
    ap.add_argument("--sidecar-in", default="")
    ap.add_argument("--ood-in", default="")
    ap.add_argument("--joint-out", default="")
    ap.add_argument("--sidecar-out", default="")
    ap.add_argument("--ood-out", default="")
    ap.add_argument("--audit-json", default="")
    ap.add_argument("--real-thr", type=float, default=0.08)
    ap.add_argument("--holdout-thr", type=float, default=0.02)
    ap.add_argument("--ood-thr", type=float, default=0.12)
    args = ap.parse_args()

    t0 = time.time()
    dc = Path(args.data_cache)
    joint_in = Path(args.joint_in) if args.joint_in else (dc / "joint_cs_quasr_train.npz")
    sidecar_in = Path(args.sidecar_in) if args.sidecar_in else (dc / "amp_flow_v3_sidecar.npz")
    ood_in = Path(args.ood_in) if args.ood_in else (dc / "amp_flow_ood_cert_gen2frame.npz")
    joint_out = Path(args.joint_out) if args.joint_out else (dc / "joint_cs_quasr_train_clean.npz")
    sidecar_out = Path(args.sidecar_out) if args.sidecar_out else (dc / "amp_flow_v3_sidecar_clean.npz")
    ood_out = Path(args.ood_out) if args.ood_out else (dc / "amp_flow_ood_cert_clean.npz")
    audit_json = Path(args.audit_json) if args.audit_json else (dc / "clean_v45_leakage_audit.json")

    print("[Purge 1/5] Loading ALL protected boundaries (OOD-64 + Planar-20 + Holdout-30 + COOD-66 + full official ID eval + is_holdout)...", flush=True)
    prot_qids, eval_by_nfp, ho_by_nfp, prot_counts = load_all_protected_boundaries(dc)
    print(f"  Protected unique boundaries: {prot_counts}", flush=True)
    print(f"  Protected QUASR IDs: {len(prot_qids)} | eval by nfp: { {k: v['surf_4sym'].shape[0]//4 for k,v in sorted(eval_by_nfp.items())} }", flush=True)

    print(f"[Purge 2/5] Loading {joint_in.name}, {sidecar_in.name}, {ood_in.name}...", flush=True)
    joint_d = {k: v for k, v in np.load(joint_in, allow_pickle=False).items()}
    sidecar_d = {k: v for k, v in np.load(sidecar_in, allow_pickle=False).items()}
    ood_d = {k: v for k, v in np.load(ood_in, allow_pickle=False).items()}

    # Evaluate 5-way distances on ALL unique boundaries in joint + sidecar!
    # sidecar["surf_feats_u"] was built with canonical_arclength=True (build_amp_flow_data.py:114)!
    print("[Purge 3/5] Computing 16-gauge Fourier (5x9 + 13x25, R0 + a) & 4-sym pure-shape canonical surf_feats distances...", flush=True)
    dists_u = compute_5way_min_dists(
        bdy_rc=sidecar_d["bdy_rc_u"],
        bdy_zs=sidecar_d["bdy_zs_u"],
        bdy_nfp=sidecar_d["bdy_nfp_u"],
        a_n=joint_d["a_n_u"],
        surf_feats_canon=sidecar_d["surf_feats_u"],
        prot_by_nfp=eval_by_nfp,
    )
    thr_r = float(args.real_thr)
    thr_ho = float(args.holdout_thr)
    bad_eval_u = np.zeros(len(joint_d["bdy_source_u"]), dtype=bool)
    for k, dv in dists_u.items():
        bad_eval_u |= dv < thr_r

    bad_ho_u = np.zeros(len(joint_d["bdy_source_u"]), dtype=bool)
    dists_ho_u: dict[str, np.ndarray] = {}
    if ho_by_nfp and thr_ho > 0.0:
        dists_ho_u = compute_5way_min_dists(
            bdy_rc=sidecar_d["bdy_rc_u"],
            bdy_zs=sidecar_d["bdy_zs_u"],
            bdy_nfp=sidecar_d["bdy_nfp_u"],
            a_n=joint_d["a_n_u"],
            surf_feats_canon=sidecar_d["surf_feats_u"],
            prot_by_nfp=ho_by_nfp,
        )
        for k, dv in dists_ho_u.items():
            bad_ho_u |= dv < thr_ho

    # Also enforce hard QUASR ID blocklist!
    bdy_src = np.asarray(joint_d["bdy_source_u"], dtype=np.int8)
    q_positions = np.nonzero(bdy_src == 1)[0]
    qids_acc = np.asarray(joint_d["quasr_ids_accepted"], dtype=np.int64)
    bad_qid_mask = np.isin(qids_acc, np.asarray(sorted(prot_qids), dtype=np.int64))
    bad_u = bad_eval_u | bad_ho_u
    bad_u[q_positions[bad_qid_mask]] = True
    keep_bdy = ~bad_u

    cs_old = int(np.sum(bdy_src == 0))
    q_old = int(np.sum(bdy_src == 1))
    cs_keep_pct = 100.0 * float(np.sum(keep_bdy & (bdy_src == 0))) / max(cs_old, 1)
    q_keep_pct = 100.0 * float(np.sum(keep_bdy & (bdy_src == 1))) / max(q_old, 1)
    print(f"  Retention preview: CS={cs_keep_pct:.1f}% (eval_drop={int(np.sum(bad_eval_u & (bdy_src==0)))}, ho_drop={int(np.sum(bad_ho_u & (bdy_src==0)))}) | QUASR={q_keep_pct:.1f}% (eval_drop={int(np.sum(bad_eval_u & (bdy_src==1)))}, qid_drop={int(np.sum(bad_qid_mask))})", flush=True)
    if cs_keep_pct < 60.0:
        print(f"  [WARN] CS retention dropped to {cs_keep_pct:.1f}% (<60%); inspect dropped_per_metric carefully!", flush=True)

    j_clean, s_clean = purge_joint_and_sidecar_arrays(joint_d, sidecar_d, keep_bdy)

    # Extra alignment check: CS exact (5,9) must match < 1e-4; QUASR (padded to 13x25) median < 1e-4, max < 5e-3!
    rng = np.random.default_rng(12345)
    cs_pos_c = np.nonzero(j_clean["bdy_source_u"] == 0)[0]
    q_pos_c = np.nonzero(j_clean["bdy_source_u"] == 1)[0]
    cs_errs, q_errs = [], []
    for u in rng.choice(cs_pos_c, size=min(16, len(cs_pos_c)), replace=False):
        cl_chk = scfm.extract_surface_cloud(
            s_clean["bdy_rc_u"][u], s_clean["bdy_zs_u"][u],
            nfp=int(s_clean["bdy_nfp_u"][u]), sym=True,
            minor_radius=float(j_clean["a_n_u"][u]), canonical_arclength=False,
        )
        cs_errs.append(float(np.max(np.abs(cl_chk["surf_xyz"] - j_clean["surf_xyz_u"][u]))))
    for u in rng.choice(q_pos_c, size=min(16, len(q_pos_c)), replace=False):
        cl_chk = scfm.extract_surface_cloud(
            s_clean["bdy_rc_u"][u], s_clean["bdy_zs_u"][u],
            nfp=int(s_clean["bdy_nfp_u"][u]), sym=True,
            minor_radius=float(j_clean["a_n_u"][u]), canonical_arclength=False,
        )
        q_errs.append(float(np.max(np.abs(cl_chk["surf_xyz"] - j_clean["surf_xyz_u"][u]))))
    cs_max_err = max(cs_errs) if cs_errs else 0.0
    q_med_err = float(np.median(q_errs)) if q_errs else 0.0
    q_max_err = max(q_errs) if q_errs else 0.0
    max_xyz_err = max(cs_max_err, q_max_err)
    assert cs_max_err < 1e-4, f"Sidecar/Joint CS surf_xyz misalignment: cs_max_err={cs_max_err}"
    assert q_med_err < 1e-4 and q_max_err < 5e-3, f"Sidecar/Joint QUASR surf_xyz misalignment: med={q_med_err} max={q_max_err}"

    # Evaluate 5-way distances on ALL rows of OOD-cert!
    # Recompute canonical_arclength=True surf_feats for OOD-cert (fast, ~3.5k shapes -> ~3s)
    print("[Purge 4/5] Computing 16-gauge Fourier + 4-sym canonical surf_feats distances on OOD-cert...", flush=True)
    M_ood = len(ood_d["nfp_all"]) if "nfp_all" in ood_d else len(ood_d["nfp"])
    o_nfp_k = "nfp_all" if "nfp_all" in ood_d else "nfp"
    o_a_k = "a_n_all" if "a_n_all" in ood_d else "a_n"
    o_sf_canon = np.empty((M_ood, 256, 16), dtype=np.float32)
    for i in range(M_ood):
        cl_o = scfm.extract_surface_cloud(
            ood_d["bdy_rc"][i], ood_d["bdy_zs"][i],
            nfp=int(ood_d[o_nfp_k][i]), sym=True,
            minor_radius=float(ood_d[o_a_k][i]), canonical_arclength=True,
        )
        o_sf_canon[i] = cl_o["surf_feats"]
    dists_o = compute_5way_min_dists(
        bdy_rc=ood_d["bdy_rc"],
        bdy_zs=ood_d["bdy_zs"],
        bdy_nfp=ood_d[o_nfp_k],
        a_n=ood_d[o_a_k],
        surf_feats_canon=o_sf_canon,
        prot_by_nfp=eval_by_nfp,
    )
    thr_o = float(args.ood_thr)
    bad_o = np.zeros(M_ood, dtype=bool)
    for k, dv in dists_o.items():
        bad_o |= dv < thr_o
    if ho_by_nfp and thr_ho > 0.0:
        dists_o_ho = compute_5way_min_dists(
            bdy_rc=ood_d["bdy_rc"],
            bdy_zs=ood_d["bdy_zs"],
            bdy_nfp=ood_d[o_nfp_k],
            a_n=ood_d[o_a_k],
            surf_feats_canon=o_sf_canon,
            prot_by_nfp=ho_by_nfp,
        )
        for k, dv in dists_o_ho.items():
            bad_o |= dv < thr_ho
    keep_o = ~bad_o
    o_clean = purge_ood_cert_arrays(ood_d, keep_o)

    # Hard post-purge 0-leak assertions
    for k, dv in dists_u.items():
        assert float(np.min(dv[keep_bdy])) >= thr_r, f"Leak remained in joint[{k}]: {float(np.min(dv[keep_bdy]))}"
    for k, dv in dists_o.items():
        assert float(np.min(dv[keep_o])) >= thr_o, f"Leak remained in ood_cert[{k}]: {float(np.min(dv[keep_o]))}"

    # Verify non-empty splits
    tr_r = ~np.asarray(j_clean["row_is_val"], dtype=bool)
    cs_tr_n = int(np.sum(tr_r & (j_clean["src_all"] == 0)))
    q_tr_n = int(np.sum(tr_r & (j_clean["src_all"] == 1)))
    val_n = int(np.sum(~tr_r))
    o_n_clean = int(np.sum(keep_o))
    assert cs_tr_n >= 1000 and q_tr_n >= 1000 and val_n >= 256 and o_n_clean >= 256, (
        f"Unexpectedly small split: cs_tr={cs_tr_n} q_tr={q_tr_n} val={val_n} ood={o_n_clean}"
    )

    print(f"[Purge 5/5] Writing clean caches atomically ({time.time()-t0:.1f}s)...", flush=True)
    _atomic_savez(joint_out, j_clean)
    _atomic_savez(sidecar_out, s_clean)
    _atomic_savez(ood_out, o_clean)

    cs_new = int(np.sum(j_clean["bdy_source_u"] == 0))
    q_new = int(np.sum(j_clean["bdy_source_u"] == 1))

    audit = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "real_thr": thr_r,
        "holdout_thr": thr_ho,
        "ood_thr": thr_o,
        "protected_counts": prot_counts,
        "protected_quasr_ids": len(prot_qids),
        "joint_unique_before": {"total": len(bdy_src), "cs": cs_old, "quasr": q_old},
        "joint_unique_after": {"total": cs_new + q_new, "cs": cs_new, "quasr": q_new},
        "joint_retention_pct": {"cs": round(cs_keep_pct, 2), "quasr": round(q_keep_pct, 2)},
        "joint_rows_before": int(len(joint_d["bdy_all"])),
        "joint_rows_after": int(len(j_clean["bdy_all"])),
        "joint_splits_after": {"cs_train": cs_tr_n, "quasr_train": q_tr_n, "val": val_n},
        "joint_min_dist_after": {k: round(float(np.min(dv[keep_bdy])), 6) for k, dv in dists_u.items()},
        "joint_dropped_per_metric": {k: int(np.sum(dv < thr_r)) for k, dv in dists_u.items()},
        "joint_dropped_by_source": {
            "cs_eval": int(np.sum(bad_eval_u & (bdy_src == 0))),
            "cs_holdout": int(np.sum(bad_ho_u & (bdy_src == 0))),
            "quasr_eval": int(np.sum(bad_eval_u & (bdy_src == 1))),
            "quasr_holdout": int(np.sum(bad_ho_u & (bdy_src == 1))),
            "quasr_qid": int(np.sum(bad_qid_mask)),
        },
        "joint_bad_quasr_id_hits": int(np.sum(bad_qid_mask)),
        "sidecar_joint_xyz_err": {"cs_max": round(cs_max_err, 8), "quasr_med": round(q_med_err, 8), "quasr_max": round(q_max_err, 8)},
        "ood_cert_before": M_ood,
        "ood_cert_after": o_n_clean,
        "ood_cert_min_dist_after": {k: round(float(np.min(dv[keep_o])), 6) for k, dv in dists_o.items()},
        "ood_cert_dropped_per_metric": {k: int(np.sum(dv < thr_o)) for k, dv in dists_o.items()},
        "zero_leaks_verified": True,
        "outputs": {"joint": str(joint_out), "sidecar": str(sidecar_out), "ood_cert": str(ood_out)},
        "elapsed_s": round(time.time() - t0, 1),
    }
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[PURGE DONE in {audit['elapsed_s']}s] CS {cs_old}->{cs_new} | QUASR {q_old}->{q_new} | rows {audit['joint_rows_before']}->{audit['joint_rows_after']} | OOD-cert {M_ood}->{o_n_clean}", flush=True)
    print(f"  min dists joint (>= {thr_r}): {audit['joint_min_dist_after']}", flush=True)
    print(f"  min dists ood   (>= {thr_o}): {audit['ood_cert_min_dist_after']}", flush=True)
    print(f"  Saved audit receipt: {audit_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
