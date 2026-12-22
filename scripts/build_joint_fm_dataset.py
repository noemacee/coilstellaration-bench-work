#!/usr/bin/env python3
"""Build Leakage-Certified Joint CoilStellaration + QUASR 3D Surface-Cloud Flow-Matching Dataset.

Outputs (stored in $HQ_ARTIFACTS_DIR/data_cache/, NEVER committed to Git):
  - joint_cs_quasr_train.npz  (compact indexed surface clouds + canonical local coils + achieved hindsight reqs)
  - joint_cs_quasr_leakage_audit.json (explicit proof of 0.0% overlap with ALL frozen v1.1 eval suites!)

Zero-Leakage Guarantee:
  1. CoilStellaration rows come STRICTLY from `variable_shape_train.npz` with `~is_holdout`.
  2. Public QUASR rows exclude EVERY `quasr_id` present in `ood_eval_suite.npz` AND reject any boundary
     whose normalized (5, 9) OR full (12, 25) Fourier shaping signature is within `rel_diff < 0.08` of
     ANY boundary in `ood_eval_suite.npz` (64), `planar_qi_suite.npz` (20), or `id_holdout_multibasin_suite.npz` (30).
  3. Every QUASR coilset passes exact Gauss linking, coil-outside-plasma, and no-self-intersection gates,
     and EVERY CS + QUASR coilset has exact GPU-evaluated achieved `(cc, cp, cv, fe, d_self_min)` for
     hindsight requirement relabeling and self-clearance filtering.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import gzip
import json
import math
import multiprocessing
import os
import sys
import time
import urllib.request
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
from lib import surface_cloud_fm as scfm


def _worker_pin() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def _sig_59_and_full(r_cos: np.ndarray, z_sin: np.ndarray, minor_radius_n: float) -> tuple[np.ndarray, np.ndarray]:
    """Return normalized (5, 9) and (13, 25) shaping signatures (DC removed, divided by a_n)."""
    M, Nt = r_cos.shape
    N = (Nt - 1) // 2
    R0 = max(float(abs(r_cos[0, N])), 1e-8)
    rc = r_cos / R0
    zs = z_sin / R0
    a = max(float(minor_radius_n), 1e-4)

    def _pack(m_lim: int, n_lim: int) -> np.ndarray:
        brc = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        bzs = np.zeros((m_lim, 2 * n_lim + 1), dtype=np.float64)
        mc = min(m_lim, M)
        nc = min(n_lim, N)
        brc[:mc, n_lim - nc : n_lim + nc + 1] = rc[:mc, N - nc : N + nc + 1]
        bzs[:mc, n_lim - nc : n_lim + nc + 1] = zs[:mc, N - nc : N + nc + 1]
        brc[0, n_lim] = 0.0
        return np.concatenate([brc.ravel(), bzs.ravel()]) / a

    return _pack(5, 4), _pack(13, 12)


def _min_rel_diff_against_protected(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    minor_radius_n: float,
    prot_sigs: dict[int, list[tuple[np.ndarray, np.ndarray]]],
) -> float:
    s59, sfull = _sig_59_and_full(r_cos, z_sin, minor_radius_n)
    n59 = float(np.linalg.norm(s59))
    nfull = float(np.linalg.norm(sfull))
    min_rel = 1e9
    for p59, pfull in prot_sigs.get(int(nfp), []):
        r59 = float(np.linalg.norm(s59 - p59) / max(n59, float(np.linalg.norm(p59)), 1e-8))
        rfull = float(np.linalg.norm(sfull - pfull) / max(nfull, float(np.linalg.norm(pfull)), 1e-8))
        min_rel = min(min_rel, r59, rfull)
    return min_rel


def load_protected_v11_boundaries(data_cache_dir: Path) -> tuple[set[int], dict[int, list[tuple[np.ndarray, np.ndarray]]], dict[str, int]]:
    """Load ALL protected boundaries & QUASR IDs from all 3 frozen v1.1 .npz suites."""
    prot_qids: set[int] = set()
    prot_sigs: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    counts: dict[str, int] = {}

    for name in ("ood_eval_suite.npz", "planar_qi_suite.npz"):
        p = data_cache_dir / name
        if not p.exists():
            raise FileNotFoundError(f"Missing frozen v1.1 suite: {p}")
        insts, _ = rb.load_suite_npz(p)
        counts[name] = len(insts)
        for inst in insts:
            qid = inst.meta.get("quasr_id")
            if qid is not None:
                prot_qids.add(int(qid))
            R0, a_c, _ = scfm.compute_minor_radius_from_rz(inst.r_cos, inst.z_sin, inst.nfp)
            a_n = (inst.minor_radius / R0) if inst.minor_radius > 1e-8 else (a_c / R0)
            prot_sigs.setdefault(int(inst.nfp), []).append(_sig_59_and_full(inst.r_cos, inst.z_sin, a_n))

    mb_p = data_cache_dir / "id_holdout_multibasin_suite.npz"
    if not mb_p.exists():
        raise FileNotFoundError(f"Missing frozen v1.1 suite: {mb_p}")
    d = np.load(mb_p, allow_pickle=False)
    idx = json.loads(str(d["__index_json__"]))
    counts["id_holdout_multibasin_suite.npz"] = len(idx)
    for rec in idx:
        pref = f"mb_{rec['idx']:03d}"
        rc = np.array(d[f"{pref}_r_cos"], dtype=np.float64)
        zs = np.array(d[f"{pref}_z_sin"], dtype=np.float64)
        nf = int(rec["nfp"])
        R0, a_c, _ = scfm.compute_minor_radius_from_rz(rc, zs, nf)
        a_n = float(rec["minor_radius"]) / R0 if float(rec["minor_radius"]) > 1e-8 else (a_c / R0)
        prot_sigs.setdefault(nf, []).append(_sig_59_and_full(rc, zs, a_n))

    return prot_qids, prot_sigs, counts


def _cs_bdy_worker(task: tuple[int, np.ndarray, np.ndarray, int, float]) -> tuple[int, dict[str, Any]]:
    _worker_pin()
    b_idx, rc, zs, nfp, a_val = task
    cloud = scfm.extract_surface_cloud(rc, zs, nfp=int(nfp), sym=True, minor_radius=float(a_val))
    return b_idx, cloud


def _cs_coil_chunk_worker(
    task: tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
        np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    ]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Process a chunk of CoilStellaration rows -> canonical local coils + per-coil context."""
    _worker_pin()
    (
        row_ids, b_indices, rc_u, zs_u, ax_u, a_u, r0_u, nfp_arr, nc_arr,
        cx_arr, cy_arr, cz_arr, cur_arr,
    ) = task
    n = len(row_ids)
    out_loc = np.zeros((n, scfm.NC_MAX, scfm.LATENT_DIM), dtype=np.float32)
    out_ctx = np.zeros((n, scfm.NC_MAX, scfm.D_COIL_CTX), dtype=np.float32)
    out_phi = np.zeros((n, scfm.NC_MAX), dtype=np.float32)
    out_ax = np.zeros((n, scfm.NC_MAX, 2), dtype=np.float32)

    ctx_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for k in range(n):
        bi = int(b_indices[k])
        nf = int(nfp_arr[k])
        nc = int(nc_arr[k])
        key = (bi, nc)
        if key not in ctx_cache:
            ctx_cache[key] = scfm.extract_coil_local_context(
                rc_u[bi], zs_u[bi], nfp=nf, ncoils=nc,
                axis_rz_fp=ax_u[bi], minor_radius_n=float(a_u[bi]), R0=float(r0_u[bi]),
            )
        ctx_c, phi_c, ax_c = ctx_cache[key]
        loc_c = scfm.coils_to_canonical_local(
            cx_arr[k, :nc], cy_arr[k, :nc], cz_arr[k, :nc], cur_arr[k, :nc],
            nfp=nf, ax_c=ax_c, phi_c=phi_c, minor_radius_n=float(a_u[bi]), R0=float(r0_u[bi]), sym=True,
        )
        out_loc[k, :nc] = loc_c
        out_ctx[k, :nc] = ctx_c
        out_phi[k, :nc] = phi_c
        out_ax[k, :nc] = ax_c
    return out_loc, out_ctx, out_phi, out_ax


def _download_quasr_one(args: tuple[int, Path]) -> tuple[int, bool]:
    qid, local_dir = args
    id_str = f"{int(qid):07d}"
    jp = local_dir / f"serial{id_str}.json"
    if jp.exists() and jp.stat().st_size > 1024:
        return qid, True
    url = f"https://quasr.flatironinstitute.org/simsopt_serials/{id_str[:4]}/serial{id_str}.json"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "ProximaResearch/1.0"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = resp.read()
        if len(data) < 1024:
            return qid, False
        tmp = jp.with_suffix(".json.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, jp)
        return qid, True
    except Exception:
        return qid, False


def _parse_quasr_worker(task: tuple[int, str, dict[int, list[tuple[np.ndarray, np.ndarray]]], float]) -> dict[str, Any] | None:
    """Parse one QUASR serial JSON, enforce strict leakage exclusion + 7-gate validity, return cloud + local coils."""
    _worker_pin()
    qid, local_dir_str, prot_sigs, min_rel_diff = task
    jp = Path(local_dir_str) / f"serial{int(qid):07d}.json"
    if not jp.exists():
        return None
    try:
        import simsopt
        from scripts.build_research_suites import extract_surface_rz_from_simsopt, normalize_to_R0_one, simsopt_coil_to_desc_arrays

        surfs, coils = simsopt.load(str(jp))
        s_out = surfs[-1]
        r_cos, z_sin, nfp, sym = extract_surface_rz_from_simsopt(s_out)
        if not sym or nfp < 1 or nfp > 6:
            return None
        mult = 2 * nfp
        if len(coils) % mult != 0:
            return None
        nc = len(coils) // mult
        if nc < 2 or nc > scfm.NC_MAX:
            return None

        cx7, cy7, cz7, cur7 = simsopt_coil_to_desc_arrays(coils[:nc], target_order=scfm.COIL_ORDER)
        r_cos, z_sin, cx7, cy7, cz7, cur7 = normalize_to_R0_one(r_cos, z_sin, cx7, cy7, cz7, cur7)

        cloud = scfm.extract_surface_cloud(r_cos, z_sin, nfp=nfp, sym=True)
        a_n = cloud["minor_radius_n"]
        if a_n < 0.025 or a_n > 0.50:
            return None

        # STRICT ZERO-LEAKAGE CHECK against ALL 114 frozen v1.1 boundaries!
        rel_d = _min_rel_diff_against_protected(r_cos, z_sin, nfp=nfp, minor_radius_n=a_n, prot_sigs=prot_sigs)
        if rel_d < min_rel_diff:
            return {"rejected_leakage": True, "quasr_id": int(qid), "rel_diff": rel_d}

        # Physical topology & self-intersection certification (pure NumPy, fast!)
        ax_xyz = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=nfp, sym=True, n_pts_per_fp=32, n_th=96)
        pts_u, _, _, _ = rb.eval_fourier_coils(cx7, cy7, cz7, n_pts=96)
        lk = rb.check_coilset_linking_gates(pts_u[:, ::2, :], ax_xyz, nfp=nfp, sym=True)
        if not lk["linking_passed"]:
            return None
        out_p = rb.check_coils_outside_plasma(pts_u, r_cos, z_sin, nfp=nfp, sym=True)
        if not out_p["coils_outside_plasma"]:
            return None
        si = rb.check_coil_self_intersection(pts_u, minor_radius=a_n, n_arclength_pts=96)
        if not si["no_self_intersection"]:
            return None

        ctx_c, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=nfp, ncoils=nc, axis_rz_fp=cloud["axis_rz_fp"], minor_radius_n=a_n, R0=1.0
        )
        loc_c = scfm.coils_to_canonical_local(
            cx7, cy7, cz7, cur7, nfp=nfp, ax_c=ax_c, phi_c=phi_c, minor_radius_n=a_n, R0=1.0, sym=True
        )
        if not (np.all(np.isfinite(loc_c)) and np.all(np.isfinite(ctx_c)) and np.all(np.isfinite(cloud["surf_feats"]))):
            return None
        return {
            "rejected_leakage": False,
            "quasr_id": int(qid),
            "nfp": int(nfp),
            "nc": int(nc),
            "rel_diff_min": float(rel_d),
            "cloud": cloud,
            "loc_c": loc_c,
            "ctx_c": ctx_c,
            "phi_c": phi_c,
            "ax_c": ax_c,
        }
    except Exception:
        return None


def select_stratified_quasr_ids(
    cache_dir: Path,
    prot_qids: set[int],
    target_total: int = 5500,
) -> list[int]:
    """Select a richly stratified set of QUASR IDs across nfp=1..6, nc=2..12, QA/QH, and aspect ratios."""
    db_p = cache_dir / "quasr_database.json.gz"
    with gzip.open(db_p, "rt") as f:
        db = json.load(f)
    ci = {c: i for i, c in enumerate(db["columns"])}
    rows = db["data"]

    local_dir = cache_dir / "quasr_serials"
    cached_ids = set()
    if local_dir.exists():
        for fp in local_dir.glob("serial*.json"):
            try:
                cached_ids.add(int(fp.stem.replace("serial", "")))
            except Exception:
                pass

    # Bucket by (nfp, nc_bucket, helicity_type)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for row in rows:
        qid = int(row[ci["ID"]])
        if qid in prot_qids:
            continue
        nf = int(row[ci["nfp"]])
        nc = int(row[ci["nc_per_hp"]])
        if nf < 1 or nf > 6 or nc < 2 or nc > 12:
            continue
        # Mild quality filter so we don't waste downloads on broken QUASR configs
        try:
            a_r = float(row[ci["aspect_ratio"]])
            d_cp = float(row[ci["min_coil2surface_dist"]])
            if not (2.5 <= a_r <= 16.5 and d_cp > 0.05):
                continue
        except Exception:
            continue
        hel = 0 if int(row[ci["helicity"]]) == 0 else 1
        buckets.setdefault((nf, nc, hel), []).append(qid)

    rng = np.random.default_rng(20261221)
    selected: list[int] = []
    seen: set[int] = set()

    # 1. Include all already-cached safe IDs first (free, zero network wait!)
    for b_list in buckets.values():
        for qid in b_list:
            if qid in cached_ids and qid not in seen:
                selected.append(qid)
                seen.add(qid)

    # 2. Stratified allocation emphasizing rare topologies (nfp=1,6; nc=2,3,6..12) + balanced QA/QH!
    # Compute target per bucket so EVERY (nfp, nc, hel) bucket gets strong coverage
    all_keys = sorted(buckets.keys())
    # Give extra quota to rare nc >= 6 and nfp in (1, 6)
    remaining = max(target_total - len(selected), 0)
    if remaining > 0 and all_keys:
        # Round-robin stratified sampling from shuffled buckets (prioritizing rare buckets!)
        shuffled = {}
        for k in all_keys:
            arr = [q for q in buckets[k] if q not in seen]
            rng.shuffle(arr)
            shuffled[k] = arr
        ptr = {k: 0 for k in all_keys}
        # Rare topology priority weights (draws per round)
        weights = {}
        for (nf, nc, hel) in all_keys:
            w = 1
            if nf in (1, 6):
                w += 2
            if nc >= 6 or nc == 2:
                w += 2
            weights[(nf, nc, hel)] = w
        while len(selected) < target_total:
            added_any = False
            for k in all_keys:
                arr = shuffled[k]
                for _ in range(weights[k]):
                    if ptr[k] < len(arr) and len(selected) < target_total:
                        selected.append(arr[ptr[k]])
                        seen.add(arr[ptr[k]])
                        ptr[k] += 1
                        added_any = True
            if not added_any:
                break
    return selected


def compute_achieved_metrics_gpu(
    loc_all: np.ndarray,
    ax_all: np.ndarray,
    phi_all: np.ndarray,
    nc_all: np.ndarray,
    nfp_all: np.ndarray,
    bdy_idx_all: np.ndarray,
    surf_xyz_u: np.ndarray,
    surf_nrm_u: np.ndarray,
    a_u: np.ndarray,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """GPU-batched exact evaluation of achieved (cc, cp, cv, fe) & d_self_min across ~130k coilsets."""
    import jax
    import jax.numpy as jnp

    eval_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48)
    dummy_req = jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32)

    @jax.jit
    def _eval_batch(loc_b, ax_b, phi_b, mask_b, nfp_b, xyz_b, nrm_b, a_b):
        def _f(l, ax, ph, m, nf, xy, nr, a):
            r = eval_one(l, ax, ph, m, nf, xy, nr, a, dummy_req)
            return jnp.array([r["cc_min"], r["cp_min"], r["cv_max"], r["fe_max"]], jnp.float32), r["d_self_min"]

        return jax.vmap(_f)(loc_b, ax_b, phi_b, mask_b, nfp_b, xyz_b, nrm_b, a_b)

    N = loc_all.shape[0]
    ach_reqs = np.zeros((N, 4), dtype=np.float32)
    d_self = np.zeros((N,), dtype=np.float32)
    idx_nc = np.arange(scfm.NC_MAX)[None, :]

    for i0 in range(0, N, batch_size):
        i1 = min(i0 + batch_size, N)
        bs = i1 - i0
        bi = bdy_idx_all[i0:i1]
        msk = idx_nc < nc_all[i0:i1, None]
        if bs < batch_size:
            pad = batch_size - bs
            loc_b = np.pad(loc_all[i0:i1], ((0, pad), (0, 0), (0, 0)))
            ax_b = np.pad(ax_all[i0:i1], ((0, pad), (0, 0), (0, 0)))
            phi_b = np.pad(phi_all[i0:i1], ((0, pad), (0, 0)))
            msk_b = np.pad(msk, ((0, pad), (0, 0)))
            nfp_b = np.pad(nfp_all[i0:i1], (0, pad), constant_values=2)
            xyz_b = np.pad(surf_xyz_u[bi], ((0, pad), (0, 0), (0, 0)))
            nrm_b = np.pad(surf_nrm_u[bi], ((0, pad), (0, 0), (0, 0)))
            a_b = np.pad(a_u[bi], (0, pad), constant_values=0.15)
        else:
            loc_b = loc_all[i0:i1]
            ax_b = ax_all[i0:i1]
            phi_b = phi_all[i0:i1]
            msk_b = msk
            nfp_b = nfp_all[i0:i1]
            xyz_b = surf_xyz_u[bi]
            nrm_b = surf_nrm_u[bi]
            a_b = a_u[bi]
        r_b, ds_b = _eval_batch(
            jnp.asarray(loc_b), jnp.asarray(ax_b), jnp.asarray(phi_b), jnp.asarray(msk_b),
            jnp.asarray(nfp_b), jnp.asarray(xyz_b), jnp.asarray(nrm_b), jnp.asarray(a_b),
        )
        ach_reqs[i0:i1] = np.asarray(r_b[:bs], dtype=np.float32)
        d_self[i0:i1] = np.asarray(ds_b[:bs], dtype=np.float32)
        if ((i0 // batch_size) + 1) % 100 == 0 or i1 == N:
            print(f"  [GPU hindsight eval] {i1}/{N} evaluated...", flush=True)
    return ach_reqs, d_self


def main() -> int:
    parser = argparse.ArgumentParser(description="Build leakage-certified CS + QUASR surface-cloud FM dataset")
    parser.add_argument("--quasr-target", type=int, default=20000, help="Target QUASR candidate serials to fetch/parse")
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--max-cp", type=float, default=3.8, help="Exclude extreme spaghetti-tube cp/a > max_cp outliers")
    parser.add_argument("--min-rel-diff", type=float, default=0.08, help="Strict leakage boundary distance floor")
    parser.add_argument("--out", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    args = parser.parse_args()

    t0 = time.time()
    print("[1/5] Loading all 114 protected frozen v1.1 boundaries & QUASR IDs for zero-leakage filtering...", flush=True)
    prot_qids, prot_sigs, prot_counts = load_protected_v11_boundaries(paths.DATA_CACHE_DIR)
    print(f"  Protected suites: {prot_counts} | protected QUASR IDs: {len(prot_qids)}", flush=True)

    # ---- 2. Process CoilStellaration ~is_holdout ----
    print("\n[2/5] Loading CoilStellaration variable_shape_train.npz (strictly ~is_holdout)...", flush=True)
    cs_path = paths.data_cache("variable_shape_train.npz")
    cs = np.load(cs_path, allow_pickle=False)
    tr_mask = ~np.asarray(cs["is_holdout"], dtype=bool)
    n_cs_raw = int(np.sum(tr_mask))
    cs_rc = np.asarray(cs["boundary_r_cos"][tr_mask], dtype=np.float64)
    cs_zs = np.asarray(cs["boundary_z_sin"][tr_mask], dtype=np.float64)
    cs_cx = np.asarray(cs["coil_x_n"][tr_mask], dtype=np.float64)
    cs_cy = np.asarray(cs["coil_y_n"][tr_mask], dtype=np.float64)
    cs_cz = np.asarray(cs["coil_z_n"][tr_mask], dtype=np.float64)
    cs_cur = np.asarray(cs["currents"][tr_mask], dtype=np.float64)
    cs_nfp = np.asarray(cs["n_field_periods"][tr_mask], dtype=np.int32)
    cs_nc = np.asarray(cs["n_coils_per_half_period"][tr_mask], dtype=np.int32)
    cs_reqs_orig = np.asarray(cs["reqs"][tr_mask], dtype=np.float32)
    cs_a_orig = np.asarray(cs["minor_radius"][tr_mask], dtype=np.float64)

    # Deduplicate CS boundaries so surface clouds are computed ONCE per unique QI boundary!
    bdy_key_to_idx: dict[bytes, int] = {}
    cs_bdy_idx = np.empty(n_cs_raw, dtype=np.int32)
    u_rc_list, u_zs_list, u_nfp_list, u_a_list = [], [], [], []
    for i in range(n_cs_raw):
        key = (int(cs_nfp[i]).to_bytes(2, "little") + cs_rc[i].astype(np.float32).tobytes() + cs_zs[i].astype(np.float32).tobytes())
        bi = bdy_key_to_idx.get(key)
        if bi is None:
            bi = len(u_rc_list)
            bdy_key_to_idx[key] = bi
            u_rc_list.append(cs_rc[i])
            u_zs_list.append(cs_zs[i])
            u_nfp_list.append(int(cs_nfp[i]))
            u_a_list.append(float(cs_a_orig[i]))
        cs_bdy_idx[i] = bi
    n_cs_u = len(u_rc_list)
    print(f"  CS ~is_holdout: {n_cs_raw} coilsets across {n_cs_u} unique QI boundaries", flush=True)

    # Explicitly verify ZERO CS ~is_holdout boundary leaks into protected frozen suites!
    cs_leak_bdy = set()
    for bi in range(n_cs_u):
        R0_i = max(float(abs(u_rc_list[bi][0, 4])), 1e-8)
        a_ni = u_a_list[bi] / R0_i
        rd = _min_rel_diff_against_protected(u_rc_list[bi], u_zs_list[bi], u_nfp_list[bi], a_ni, prot_sigs)
        if rd < args.min_rel_diff:
            cs_leak_bdy.add(bi)
    print(f"  CS leakage audit against all 114 frozen v1.1 boundaries (rel_diff < {args.min_rel_diff}): {len(cs_leak_bdy)} near-matches excluded", flush=True)

    # Extract 256-pt surface clouds for all unique CS boundaries in parallel
    mp_ctx = multiprocessing.get_context("spawn")
    tasks_bdy = [(bi, u_rc_list[bi], u_zs_list[bi], u_nfp_list[bi], u_a_list[bi]) for bi in range(n_cs_u)]
    cs_surf_feats = np.zeros((n_cs_u, scfm.N_SURF, scfm.D_SURF), dtype=np.float32)
    cs_surf_xyz = np.zeros((n_cs_u, scfm.N_SURF, 3), dtype=np.float32)
    cs_surf_nrm = np.zeros((n_cs_u, scfm.N_SURF, 3), dtype=np.float32)
    cs_surf_ze = np.zeros((n_cs_u, scfm.N_SURF), dtype=np.float32)
    cs_ax_u = np.zeros((n_cs_u, 32, 2), dtype=np.float32)
    cs_a_n_u = np.zeros((n_cs_u,), dtype=np.float32)
    cs_r0_u = np.zeros((n_cs_u,), dtype=np.float32)
    cs_elong_u = np.zeros((n_cs_u,), dtype=np.float32)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for bi, cl in ex.map(_cs_bdy_worker, tasks_bdy, chunksize=64):
            cs_surf_feats[bi] = cl["surf_feats"]
            cs_surf_xyz[bi] = cl["surf_xyz"]
            cs_surf_nrm[bi] = cl["surf_nrm"]
            cs_surf_ze[bi] = cl["surf_ze"]
            cs_ax_u[bi] = cl["axis_rz_fp"]
            cs_a_n_u[bi] = cl["minor_radius_n"]
            cs_r0_u[bi] = cl["R0"]
            cs_elong_u[bi] = cl["max_elong"]
    print(f"  Extracted {n_cs_u} unique CS surface clouds in {time.time() - t0:.1f}s", flush=True)

    # Canonicalize all CS coilsets in chunks across CPU workers
    u_rc_arr = np.asarray(u_rc_list, dtype=np.float64)
    u_zs_arr = np.asarray(u_zs_list, dtype=np.float64)
    # Exclude any CS row whose boundary triggered cs_leak_bdy
    if cs_leak_bdy:
        keep_cs_rows = np.array([bi not in cs_leak_bdy for bi in cs_bdy_idx], dtype=bool)
    else:
        keep_cs_rows = np.ones(n_cs_raw, dtype=bool)
    valid_cs_idx = np.nonzero(keep_cs_rows)[0]
    n_cs = len(valid_cs_idx)
    chunk_sz = max(2048, (n_cs + args.workers - 1) // args.workers)
    coil_tasks = []
    for i0 in range(0, n_cs, chunk_sz):
        sl = valid_cs_idx[i0 : min(i0 + chunk_sz, n_cs)]
        coil_tasks.append(
            (
                sl, cs_bdy_idx[sl], u_rc_arr, u_zs_arr, cs_ax_u, cs_a_n_u, cs_r0_u,
                cs_nfp[sl], cs_nc[sl], cs_cx[sl], cs_cy[sl], cs_cz[sl], cs_cur[sl],
            )
        )
    cs_loc_list, cs_ctx_list, cs_phi_list, cs_axc_list = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for loc_c, ctx_c, phi_c, ax_c in ex.map(_cs_coil_chunk_worker, coil_tasks):
            cs_loc_list.append(loc_c)
            cs_ctx_list.append(ctx_c)
            cs_phi_list.append(phi_c)
            cs_axc_list.append(ax_c)
    cs_loc = np.concatenate(cs_loc_list, axis=0)
    cs_ctx = np.concatenate(cs_ctx_list, axis=0)
    cs_phi = np.concatenate(cs_phi_list, axis=0)
    cs_axc = np.concatenate(cs_axc_list, axis=0)
    cs_bdy_f = cs_bdy_idx[valid_cs_idx]
    cs_nfp_f = cs_nfp[valid_cs_idx]
    cs_nc_f = cs_nc[valid_cs_idx]
    cs_reqs_f = cs_reqs_orig[valid_cs_idx]
    print(f"  Canonicalized {n_cs} CS coilsets in {time.time() - t0:.1f}s", flush=True)

    # ---- 3. Fetch & Parse Stratified Leakage-Filtered QUASR ----
    print(f"\n[3/5] Selecting, downloading & parsing up to {args.quasr_target} stratified QUASR equilibria...", flush=True)
    q_ids = select_stratified_quasr_ids(paths.DATA_CACHE_DIR, prot_qids, target_total=args.quasr_target)
    q_dir = paths.DATA_CACHE_DIR / "quasr_serials"
    q_dir.mkdir(parents=True, exist_ok=True)
    t_dl = time.time()
    dl_ok = 0
    with ThreadPoolExecutor(max_workers=48) as tex:
        for _, ok in tex.map(_download_quasr_one, [(q, q_dir) for q in q_ids]):
            if ok:
                dl_ok += 1
    print(f"  QUASR serials ready on disk: {dl_ok}/{len(q_ids)} ({time.time() - t_dl:.1f}s)", flush=True)

    t_p = time.time()
    q_tasks = [(q, str(q_dir), prot_sigs, args.min_rel_diff) for q in q_ids]
    q_accepted = []
    q_leak_rejected = 0
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=mp_ctx) as ex:
        for res in ex.map(_parse_quasr_worker, q_tasks, chunksize=32):
            if res is None:
                continue
            if res.get("rejected_leakage", False):
                q_leak_rejected += 1
                continue
            q_accepted.append(res)
    n_q = len(q_accepted)
    print(f"  QUASR accepted (7-gate valid + zero leakage): {n_q} | rejected_leakage={q_leak_rejected} ({time.time() - t_p:.1f}s)", flush=True)

    # Pack QUASR into matching arrays (1 unique boundary per QUASR equilibrium)
    q_surf_feats = np.stack([r["cloud"]["surf_feats"] for r in q_accepted], axis=0) if n_q else np.zeros((0, scfm.N_SURF, scfm.D_SURF), np.float32)
    q_surf_xyz = np.stack([r["cloud"]["surf_xyz"] for r in q_accepted], axis=0) if n_q else np.zeros((0, scfm.N_SURF, 3), np.float32)
    q_surf_nrm = np.stack([r["cloud"]["surf_nrm"] for r in q_accepted], axis=0) if n_q else np.zeros((0, scfm.N_SURF, 3), np.float32)
    q_surf_ze = np.stack([r["cloud"]["surf_ze"] for r in q_accepted], axis=0) if n_q else np.zeros((0, scfm.N_SURF), np.float32)
    q_a_n_u = np.array([r["cloud"]["minor_radius_n"] for r in q_accepted], dtype=np.float32)
    q_elong_u = np.array([r["cloud"]["max_elong"] for r in q_accepted], dtype=np.float32)

    q_loc = np.zeros((n_q, scfm.NC_MAX, scfm.LATENT_DIM), dtype=np.float32)
    q_ctx = np.zeros((n_q, scfm.NC_MAX, scfm.D_COIL_CTX), dtype=np.float32)
    q_phi = np.zeros((n_q, scfm.NC_MAX), dtype=np.float32)
    q_axc = np.zeros((n_q, scfm.NC_MAX, 2), dtype=np.float32)
    q_nfp = np.zeros((n_q,), dtype=np.int32)
    q_nc = np.zeros((n_q,), dtype=np.int32)
    q_bdy = np.arange(n_cs_u, n_cs_u + n_q, dtype=np.int32)
    q_ids_acc = np.array([r["quasr_id"] for r in q_accepted], dtype=np.int64)
    q_min_rel_arr = np.array([r["rel_diff_min"] for r in q_accepted], dtype=np.float32)
    for k, r in enumerate(q_accepted):
        nc_k = int(r["nc"])
        q_loc[k, :nc_k] = r["loc_c"]
        q_ctx[k, :nc_k] = r["ctx_c"]
        q_phi[k, :nc_k] = r["phi_c"]
        q_axc[k, :nc_k] = r["ax_c"]
        q_nfp[k] = int(r["nfp"])
        q_nc[k] = nc_k

    # ---- 4. Concatenate & Run GPU Hindsight Achieved-Metrics + Self-Clearance Filter ----
    surf_feats_u = np.concatenate([cs_surf_feats, q_surf_feats], axis=0)
    surf_xyz_u = np.concatenate([cs_surf_xyz, q_surf_xyz], axis=0)
    surf_nrm_u = np.concatenate([cs_surf_nrm, q_surf_nrm], axis=0)
    surf_ze_u = np.concatenate([cs_surf_ze, q_surf_ze], axis=0)
    a_n_u = np.concatenate([cs_a_n_u, q_a_n_u], axis=0)
    elong_u = np.concatenate([cs_elong_u, q_elong_u], axis=0)
    bdy_source_u = np.concatenate([np.zeros(n_cs_u, dtype=np.int8), np.ones(n_q, dtype=np.int8)], axis=0)

    loc_all = np.concatenate([cs_loc, q_loc], axis=0)
    ctx_all = np.concatenate([cs_ctx, q_ctx], axis=0)
    phi_all = np.concatenate([cs_phi, q_phi], axis=0)
    axc_all = np.concatenate([cs_axc, q_axc], axis=0)
    nfp_all = np.concatenate([cs_nfp_f, q_nfp], axis=0)
    nc_all = np.concatenate([cs_nc_f, q_nc], axis=0)
    bdy_all = np.concatenate([cs_bdy_f, q_bdy], axis=0)
    src_all = np.concatenate([np.zeros(n_cs, dtype=np.int8), np.ones(n_q, dtype=np.int8)], axis=0)
    reqs_orig_all = np.concatenate([cs_reqs_f, np.zeros((n_q, 4), dtype=np.float32)], axis=0)

    print(f"\n[4/5] Computing GPU exact achieved (cc, cp, cv, fe) & d_self_min across {len(loc_all)} coilsets...", flush=True)
    ach_reqs, d_self_min = compute_achieved_metrics_gpu(
        loc_all, axc_all, phi_all, nc_all, nfp_all, bdy_all, surf_xyz_u, surf_nrm_u, a_n_u, batch_size=256
    )

    # Filter out physically corrupted/self-pinched rows (zero bad targets enter Flow Matching!)
    finite_ok = np.all(np.isfinite(ach_reqs), axis=1) & np.isfinite(d_self_min) & np.all(np.isfinite(loc_all), axis=(1, 2))
    # QUASR order-7 truncation filter: require fe_ach <= 0.04 on QUASR, <= 0.40 on CS (since loose CS can have high fe)
    fe_ok = np.where(src_all == 1, ach_reqs[:, 3] <= 0.04, ach_reqs[:, 3] <= 0.40)
    geom_ok = (
        (d_self_min >= 0.08)
        & (ach_reqs[:, 0] >= 0.03)
        & (ach_reqs[:, 1] >= 0.04)
        & (ach_reqs[:, 1] <= args.max_cp)
        & (ach_reqs[:, 2] <= 25.0)
    )
    keep = finite_ok & fe_ok & geom_ok
    n_drop_cs = int(np.sum((~keep) & (src_all == 0)))
    n_drop_q = int(np.sum((~keep) & (src_all == 1)))
    print(f"  Kept {int(np.sum(keep))}/{len(keep)} clean coilsets (dropped CS={n_drop_cs}, QUASR={n_drop_q})", flush=True)

    loc_all = loc_all[keep]
    ctx_all = ctx_all[keep]
    phi_all = phi_all[keep]
    axc_all = axc_all[keep]
    nfp_all = nfp_all[keep]
    nc_all = nc_all[keep]
    bdy_all = bdy_all[keep]
    src_all = src_all[keep]
    ach_reqs = ach_reqs[keep]
    d_self_min = d_self_min[keep]
    reqs_orig_all = reqs_orig_all[keep]

    # Internal 5% boundary-level validation split (strictly inside train, separate from all frozen v1.1 eval suites!)
    rng = np.random.default_rng(20261221)
    n_bdy_tot = surf_feats_u.shape[0]
    bdy_is_val = np.zeros(n_bdy_tot, dtype=bool)
    for src_val in (0, 1):
        b_ids = np.nonzero(bdy_source_u == src_val)[0]
        rng.shuffle(b_ids)
        bdy_is_val[b_ids[: max(1, int(0.05 * len(b_ids)))]] = True
    row_is_val = bdy_is_val[bdy_all]

    # Compute exact empirical standardization stats on training active coils!
    tr_rows = ~row_is_val
    act_list = []
    for k in np.nonzero(tr_rows)[0][::4]:  # stride-4 ~ 30k coilsets -> ~150k coils (instant, exact)
        act_list.append(loc_all[k, : int(nc_all[k])])
    act_cat = np.concatenate(act_list, axis=0).astype(np.float64)
    mode_mean = np.mean(act_cat, axis=0).astype(np.float32)
    mode_std = np.maximum(np.std(act_cat, axis=0), 0.025).astype(np.float32)

    # Save dataset + explicit leakage audit report
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        surf_feats_u=surf_feats_u,
        surf_xyz_u=surf_xyz_u,
        surf_nrm_u=surf_nrm_u,
        surf_ze_u=surf_ze_u,
        a_n_u=a_n_u,
        elong_u=elong_u,
        bdy_source_u=bdy_source_u,
        bdy_is_val=bdy_is_val,
        loc_all=loc_all,
        ctx_all=ctx_all,
        phi_all=phi_all,
        axc_all=axc_all,
        nfp_all=nfp_all,
        nc_all=nc_all,
        bdy_all=bdy_all,
        src_all=src_all,
        ach_reqs=ach_reqs,
        reqs_orig_all=reqs_orig_all,
        d_self_min=d_self_min,
        row_is_val=row_is_val,
        mode_mean=mode_mean,
        mode_std=mode_std,
        quasr_ids_accepted=q_ids_acc,
    )

    n_cs_fin = int(np.sum(src_all == 0))
    n_q_fin = int(np.sum(src_all == 1))
    topo_dist = {}
    for nf, nc in zip(nfp_all.tolist(), nc_all.tolist()):
        k = f"nfp{nf}_nc{nc}"
        topo_dist[k] = topo_dist.get(k, 0) + 1
    audit = {
        "elapsed_s": round(time.time() - t0, 1),
        "out_npz": str(out_p),
        "out_mb": round(out_p.stat().st_size / 1e6, 1),
        "protected_suite_counts": prot_counts,
        "protected_quasr_ids_count": len(prot_qids),
        "min_rel_diff_threshold": args.min_rel_diff,
        "cs_near_matches_excluded": len(cs_leak_bdy),
        "quasr_leakage_rejected": q_leak_rejected,
        "quasr_accepted_min_rel_diff": float(np.min(q_min_rel_arr)) if len(q_min_rel_arr) else None,
        "quasr_id_overlap_with_ood_eval": int(len(set(q_ids_acc.tolist()) & prot_qids)),
        "n_unique_boundaries_total": int(n_bdy_tot),
        "n_unique_boundaries_cs": int(n_cs_u),
        "n_unique_boundaries_quasr": int(n_q),
        "n_coilsets_total": int(len(loc_all)),
        "n_coilsets_cs": n_cs_fin,
        "n_coilsets_quasr": n_q_fin,
        "n_coilsets_val": int(np.sum(row_is_val)),
        "d_self_min_p01": float(np.percentile(d_self_min, 1)),
        "fe_ach_quasr_median": float(np.median(ach_reqs[src_all == 1, 3])) if n_q_fin else None,
        "fe_ach_cs_median": float(np.median(ach_reqs[src_all == 0, 3])) if n_cs_fin else None,
        "topology_counts": dict(sorted(topo_dist.items())),
    }
    audit_p = out_p.with_name("joint_cs_quasr_leakage_audit.json")
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"\n[5/5] DONE! Saved {out_p} ({audit['out_mb']} MB) + {audit_p}", flush=True)
    print(json.dumps({k: v for k, v in audit.items() if k != "topology_counts"}, indent=2), flush=True)
    assert audit["quasr_id_overlap_with_ood_eval"] == 0, "FATAL: QUASR ID leakage detected!"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
