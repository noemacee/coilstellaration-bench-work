#!/usr/bin/env python3
"""Build AMP-Flow v3 Sidecar (Arclength-Canonical Clouds + Boundary Fourier Coeffs) & Certified OOD Pool.

Two canonical modes (NEVER edits frozen v1.1 suites, strictly enforces zero leakage!):
  1. `--mode sidecar`: Reuses existing `joint_cs_quasr_train.npz` (30,760 unique boundaries, 134,522 coils)
     + `variable_shape_train.npz` + `quasr_serials/` to build `amp_flow_v3_sidecar.npz` (~1-2 min on CPU):
       - Re-extracts arclength-canonical CCW outboard-start (256, 16) surface clouds + exact `surf_da_u`
       - Extracts padded normalized Fourier tables `bdy_rc_u`, `bdy_zs_u` (13, 25) + `bdy_nfp_u` so Phase II
         computes GENUINE phase-jittered super-Nyquist Fourier surfaces `max(32, 3*Nc) x 24` on GPU!
       - Computes exact per-mode `(46,)` residual standardization `cinf_mode_mean`, `cinf_mode_std`
         relative to the ONNX-safe C^inf heat-flow winding anchor!
  2. `--mode ood_cert`: Generates offline Discrete-Contour REGCOIL-certified OOD tuples (`amp_flow_ood_cert.npz`):
       - Aspect-ratio continuation `a -> gamma * a` (`A in [2.4, 25]`) on zero-leakage train equilibria
       - Analytic rotating-ellipse / D-shaped tokamak families (`nfp in [1..8]`, `nc in [2..12]`)
       - Strict Jacobian positivity (`min J > 0.1 mean`, `min R > 0.3 R0`)
       - DUAL anti-leakage gate: BOTH R0-normalized AND a-normalized `rel_diff >= 0.12` vs ALL 114 frozen eval shapes!
       - Exact offline discrete-contour REGCOIL certification (`cv_max <= 0.95*r_cv`, `cc_min >= 0.85*r_cc`, `Lk=1`,
         `r_fe >= 1.15 * fe_max(lambda*)`).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import os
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
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm


def _worker_pin() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"


def load_protected_dual_sigs(data_cache_dir: Path) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Load BOTH R0-normalized and a-normalized signatures for all 114 frozen v1.1 eval/OOD/planar boundaries."""
    prot: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}

    def _add(rc: np.ndarray, zs: np.ndarray, nfp: int, minor_radius: float | None):
        R0, a_c, _ = scfm.compute_minor_radius_from_rz(rc, zs, int(nfp))
        a_n = (float(minor_radius) / R0) if (minor_radius is not None and minor_radius > 1e-8) else (a_c / R0)
        a_n = max(a_n, 1e-4)
        rc_p, zs_p = af.pad_boundary_fourier(rc, zs, R0=R0)
        s_r0 = np.concatenate([rc_p.ravel(), zs_p.ravel()]).astype(np.float64)
        s_r0[af.BDY_N_PAD] = 0.0
        s_a = s_r0 / a_n
        prot.setdefault(int(nfp), []).append((s_r0, s_a))

    for name in ("ood_eval_suite.npz", "planar_qi_suite.npz"):
        insts, _ = rb.load_suite_npz(data_cache_dir / name)
        for inst in insts:
            _add(inst.r_cos, inst.z_sin, inst.nfp, inst.minor_radius)

    mb = np.load(data_cache_dir / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    for rec in json.loads(str(mb["__index_json__"])):
        pref = f"mb_{rec['idx']:03d}"
        _add(np.array(mb[f"{pref}_r_cos"]), np.array(mb[f"{pref}_z_sin"]), int(rec["nfp"]), float(rec["minor_radius"]))
    return prot


def _extract_quasr_bdy_from_serial(json_path: Path) -> tuple[np.ndarray, np.ndarray, int, float] | None:
    """Parse SIMSOPT SurfaceRZFourier from QUASR serial JSON using exact simsopt.load loader."""
    try:
        import simsopt
        from scripts.build_research_suites import extract_surface_rz_from_simsopt

        surfs, _ = simsopt.load(str(json_path))
        rc, zs, nfp, sym = extract_surface_rz_from_simsopt(surfs[-1])
        if not sym:
            return None
        _, a_c, _ = scfm.compute_minor_radius_from_rz(rc, zs, int(nfp))
        return rc, zs, int(nfp), float(a_c)
    except Exception:
        return None


def _sidecar_bdy_worker(task: tuple[Any, ...]) -> tuple[int, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    _worker_pin()
    kind = task[0]
    if kind == "cs":
        _, b_idx, rc, zs, nfp, a_val = task
    else:
        _, b_idx, jp_str = task
        parsed = _extract_quasr_bdy_from_serial(Path(jp_str))
        if parsed is None:
            raise RuntimeError(f"Missing or invalid QUASR serial {jp_str}")
        rc, zs, nfp, a_val = parsed
    cl = scfm.extract_surface_cloud(rc, zs, nfp=int(nfp), sym=True, minor_radius=float(a_val), canonical_arclength=True)
    rc_p, zs_p = af.pad_boundary_fourier(rc, zs, R0=cl["R0"])
    return (
        int(b_idx),
        cl["surf_feats"],
        cl["surf_xyz"],
        cl["surf_nrm"],
        cl["surf_da"],
        cl["surf_ze"],
        cl["axis_rz_fp"],
        rc_p,
        zs_p,
        int(nfp),
    )


def build_sidecar(args) -> int:
    t0 = time.time()
    joint_p = Path(args.joint_dataset)
    out_p = Path(args.out)
    print(f"[Sidecar 1/4] Loading {joint_p}...", flush=True)
    d = np.load(joint_p, allow_pickle=False)
    bdy_source_u = np.asarray(d["bdy_source_u"], dtype=np.int8)
    a_n_u = np.asarray(d["a_n_u"], dtype=np.float32)
    quasr_ids_acc = np.asarray(d["quasr_ids_accepted"], dtype=np.int64)
    n_u = len(bdy_source_u)
    n_cs_u = int(np.sum(bdy_source_u == 0))
    n_q_u = int(np.sum(bdy_source_u == 1))
    print(f"  Total unique boundaries: {n_u} (CS={n_cs_u}, QUASR={n_q_u})", flush=True)

    # 1. Reconstruct exact CS unique boundaries in exact build_joint_fm_dataset.py order (~is_holdout)
    cs_train_p = paths.data_cache("variable_shape_train.npz")
    print(f"[Sidecar 2/4] Matching {n_cs_u} CS + {n_q_u} QUASR Fourier boundaries from {cs_train_p}...", flush=True)
    cs = np.load(cs_train_p, allow_pickle=False)
    keep_cs = ~np.asarray(cs["is_holdout"], dtype=bool)
    rc_cs_all = np.asarray(cs["boundary_r_cos"][keep_cs], dtype=np.float64)
    zs_cs_all = np.asarray(cs["boundary_z_sin"][keep_cs], dtype=np.float64)
    nfp_cs_all = np.asarray(cs["n_field_periods"][keep_cs], dtype=np.int32)
    a_cs_all = np.asarray(cs["minor_radius"][keep_cs], dtype=np.float64)

    # Exact 1-to-1 boundary deduplication order matching build_joint_fm_dataset.py!
    seen_cs: dict[bytes, int] = {}
    cs_rc_u: list[np.ndarray] = []
    cs_zs_u: list[np.ndarray] = []
    cs_nfp_u: list[int] = []
    cs_a_u: list[float] = []
    for i in range(len(nfp_cs_all)):
        kb = (
            int(nfp_cs_all[i]).to_bytes(2, "little")
            + rc_cs_all[i].astype(np.float32).tobytes()
            + zs_cs_all[i].astype(np.float32).tobytes()
        )
        if kb not in seen_cs:
            seen_cs[kb] = len(cs_rc_u)
            cs_rc_u.append(rc_cs_all[i])
            cs_zs_u.append(zs_cs_all[i])
            cs_nfp_u.append(int(nfp_cs_all[i]))
            cs_a_u.append(float(a_cs_all[i]))

    assert len(cs_rc_u) == n_cs_u, f"CS unique alignment mismatch: {len(cs_rc_u)} vs {n_cs_u}"
    a_n_joint = np.asarray(d["a_n_u"], dtype=np.float64)
    nfp_all = np.asarray(d["nfp_all"], dtype=np.int32)
    bdy_all = np.asarray(d["bdy_all"], dtype=np.int32)

    # Verify exact 1-to-1 a_n alignment on first 100 CS boundaries
    for bi in range(min(100, n_cs_u)):
        R0_i = max(float(abs(cs_rc_u[bi][0, (cs_rc_u[bi].shape[1] - 1) // 2])), 1e-8)
        assert abs(cs_a_u[bi] / R0_i - a_n_joint[bi]) < 1e-3, f"CS boundary {bi} mismatch!"

    # Queue CS + QUASR serials in exact order so ALL 19k QUASR JSONs parse in parallel across workers!
    q_dir = paths.DATA_CACHE_DIR / "quasr_serials"
    assert len(quasr_ids_acc) == n_q_u, f"QUASR count mismatch: {len(quasr_ids_acc)} vs {n_q_u}"
    tasks: list[tuple[Any, ...]] = []
    for bi in range(n_cs_u):
        tasks.append(("cs", bi, cs_rc_u[bi], cs_zs_u[bi], cs_nfp_u[bi], cs_a_u[bi]))
    for qi, qid in enumerate(quasr_ids_acc.tolist()):
        bi = n_cs_u + qi
        tasks.append(("quasr", bi, str(q_dir / f"serial{int(qid):07d}.json")))

    n_workers = min(args.workers, max(1, (multiprocessing.cpu_count() or 8)))
    print(f"[Sidecar 3/4] Re-extracting {len(tasks)} arclength-canonical clouds + Fourier tables on {n_workers} CPUs...", flush=True)
    surf_feats_u = np.zeros((n_u, scfm.N_SURF, scfm.D_SURF), dtype=np.float32)
    surf_xyz_u = np.zeros((n_u, scfm.N_SURF, 3), dtype=np.float32)
    surf_nrm_u = np.zeros((n_u, scfm.N_SURF, 3), dtype=np.float32)
    surf_da_u = np.zeros((n_u, scfm.N_SURF), dtype=np.float32)
    surf_ze_u = np.zeros((n_u, scfm.N_SURF), dtype=np.float32)
    axis_rz_fp_u = np.zeros((n_u, 32, 2), dtype=np.float32)
    bdy_rc_u = np.zeros((n_u, af.BDY_M_PAD, af.BDY_NT_PAD), dtype=np.float32)
    bdy_zs_u = np.zeros((n_u, af.BDY_M_PAD, af.BDY_NT_PAD), dtype=np.float32)
    bdy_nfp_u = np.zeros((n_u,), dtype=np.int32)

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_sidecar_bdy_worker, tasks, chunksize=64), start=1):
            bi, sf, sx, sn, sda, sze, ax_fp, rcp, zsp, nf = res
            surf_feats_u[bi] = sf
            surf_xyz_u[bi] = sx
            surf_nrm_u[bi] = sn
            surf_da_u[bi] = sda
            surf_ze_u[bi] = sze
            axis_rz_fp_u[bi] = ax_fp
            bdy_rc_u[bi] = rcp
            bdy_zs_u[bi] = zsp
            bdy_nfp_u[bi] = nf
            if done_i % 5000 == 0 or done_i == n_u:
                print(f"  re-extracted {done_i}/{n_u} boundaries ({time.time()-t0:.1f}s)", flush=True)

    # Compute exact per-mode (46,) C^inf anchor residual stats on training rows (stride-8 ~ 16k coilsets on GPU!)
    print("[Sidecar 4/4] Computing exact per-mode (46,) C^inf anchor residual standardization on GPU...", flush=True)
    import jax
    import jax.numpy as jnp

    loc_all = np.asarray(d["loc_all"], dtype=np.float32)
    axc_all = np.asarray(d["axc_all"], dtype=np.float32)
    phi_all = np.asarray(d["phi_all"], dtype=np.float32)
    nc_all = np.asarray(d["nc_all"], dtype=np.int32)
    ach_reqs = np.asarray(d["ach_reqs"], dtype=np.float32)
    val_np = np.asarray(d["row_is_val"], dtype=bool)
    tr_rows = np.nonzero(~val_np)[0][::8]

    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    @jax.jit
    def _batch_anchor(rc_b, zs_b, ax_b, phi_b, nc_b, req_cc_b, req_cp_b, nfp_b, a_b):
        msk_b = idx_nc_j < nc_b[:, None]
        return jax.vmap(af.make_cinf_anchor_from_fourier_jax)(
            rc_b, zs_b, ax_b, phi_b, msk_b, req_cc_b, req_cp_b, nfp_b, a_b
        )

    res_list = []
    bs = 256
    for i0 in range(0, len(tr_rows), bs):
        sub = tr_rows[i0 : i0 + bs]
        bi = bdy_all[sub]
        anc = np.asarray(
            _batch_anchor(
                jnp.asarray(bdy_rc_u[bi]),
                jnp.asarray(bdy_zs_u[bi]),
                jnp.asarray(axc_all[sub]),
                jnp.asarray(phi_all[sub]),
                jnp.asarray(nc_all[sub]),
                jnp.asarray(ach_reqs[sub, 0]),
                jnp.asarray(ach_reqs[sub, 1]),
                jnp.asarray(nfp_all[sub]),
                jnp.asarray(a_n_u[bi]),
            ),
            dtype=np.float32,
        )
        for j_i, r_i in enumerate(sub):
            nc_k = int(nc_all[r_i])
            res_list.append(loc_all[r_i, :nc_k] - anc[j_i, :nc_k])
    res_cat = np.concatenate(res_list, axis=0).astype(np.float64)
    cinf_mode_mean = np.mean(res_cat, axis=0).astype(np.float32)
    cinf_mode_std = np.maximum(np.std(res_cat, axis=0), 0.025).astype(np.float32)
    print(
        f"  C^inf residual mode_std min/med/max: {cinf_mode_std.min():.3f}/{np.median(cinf_mode_std):.3f}/{cinf_mode_std.max():.3f}",
        flush=True,
    )

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        surf_feats_u=surf_feats_u,
        surf_xyz_u=surf_xyz_u,
        surf_nrm_u=surf_nrm_u,
        surf_da_u=surf_da_u,
        surf_ze_u=surf_ze_u,
        axis_rz_fp_u=axis_rz_fp_u,
        bdy_rc_u=bdy_rc_u,
        bdy_zs_u=bdy_zs_u,
        bdy_nfp_u=bdy_nfp_u,
        cinf_mode_mean=cinf_mode_mean,
        cinf_mode_std=cinf_mode_std,
    )
    print(f"[Sidecar DONE] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)
    return 0


def _make_analytic_family_bdy(rng: np.random.Generator, nfp: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Generate clean, physical rotating-ellipse / D-shaped tokamak / multi-harmonic boundary."""
    M, N = 4, 3
    rc = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    zs = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    if nfp == 1 and rng.random() < 0.55:
        # Compact / reactor D-shaped tokamak family (A in [2.4, 5.5], kappa in [1.2, 2.0], delta in [0.1, 0.5])
        A = float(rng.uniform(2.4, 5.5))
        a = 1.0 / A
        kap = float(rng.uniform(1.2, 2.0))
        tri = float(rng.uniform(0.08, 0.45))
        rc[0, N] = 1.0
        rc[1, N] = a
        zs[1, N] = a * kap
        rc[2, N] = -0.22 * tri * a
        # Small 3D ripple optionally
        if rng.random() < 0.35:
            rc[1, N + 1] = float(rng.uniform(-0.08, 0.08)) * a
            zs[1, N + 1] = float(rng.uniform(-0.08, 0.08)) * a
    else:
        # Rotating-ellipse / shaped stellarator family (A in [3.8, 25.0])
        A = float(np.exp(rng.uniform(math.log(3.8), math.log(25.0))))
        a = 1.0 / A
        elong = float(rng.uniform(1.2, 2.6))
        d_el = 0.5 * a * (elong - 1.0) / math.sqrt(elong)
        r_m = 0.5 * a * (elong + 1.0) / math.sqrt(elong)
        hel = float(rng.uniform(0.0, min(0.08, 0.5 * a)))
        rc[0, N] = 1.0
        rc[0, N + 1] = hel
        zs[0, N + 1] = -hel * float(rng.uniform(0.5, 1.0))
        rc[1, N] = r_m
        zs[1, N] = r_m
        rc[1, N + 1] = d_el
        zs[1, N + 1] = -d_el
        # Mild triangularity / indentation (m=2)
        rc[2, N] = float(rng.uniform(-0.18, 0.12)) * a
        zs[2, N] = float(rng.uniform(-0.12, 0.12)) * a
    return rc, zs, a


def _check_surface_valid_jacobian(rc: np.ndarray, zs: np.ndarray, nfp: int) -> bool:
    """Strict Jacobian positivity & inboard bore sanity: min(J) > 0.1*mean(J) and min(R) > 0.3*R0."""
    R0 = max(float(abs(rc[0, (rc.shape[1] - 1) // 2])), 1e-8)
    rc_n, zs_n = rc / R0, zs / R0
    th = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    ze = (np.arange(16, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * 16.0))
    R, Z, dR_th, dR_ze, dZ_th, dZ_ze = scfm.eval_surface_rz_and_derivs(rc_n, zs_n, int(nfp), th, ze)
    if float(np.min(R)) <= 0.30:
        return False
    # Signed poloidal cross-section Jacobian sign consistency
    Rc = R - np.mean(R, axis=1, keepdims=True)
    Zc = Z - np.mean(Z, axis=1, keepdims=True)
    sa = 0.5 * float(np.mean(np.sum(Rc * np.roll(Zc, -1, 1) - Zc * np.roll(Rc, -1, 1), axis=1)))
    if abs(sa) < 1e-6:
        return False
    sgn = -1.0 if sa > 0.0 else 1.0
    nR = sgn * (-R * dZ_th)
    nZ = sgn * (R * dR_th)
    # Outward dot with radial vector from centroid should stay strictly positive on simple cross-sections,
    # and local poloidal speed sqrt(dR_th^2 + dZ_th^2) must not pinch!
    spd = np.hypot(dR_th, dZ_th)
    if float(np.min(spd)) <= 0.10 * float(np.mean(spd)):
        return False
    nphi = sgn * (dZ_th * dR_ze - dR_th * dZ_ze)
    jac = np.sqrt(nR**2 + nphi**2 + nZ**2)
    return float(np.min(jac)) > 0.10 * float(np.mean(jac))


def _ood_cert_worker(task: tuple[int, np.ndarray, np.ndarray, int, int, float, float, float, dict[int, list[tuple[np.ndarray, np.ndarray]]]]) -> dict[str, Any] | None:
    _worker_pin()
    seed_id, rc, zs, nfp, nc, req_cc, req_cp, req_cv, prot_sigs = task
    if not _check_surface_valid_jacobian(rc, zs, nfp):
        return None
    R0, a_c, max_elong = scfm.compute_minor_radius_from_rz(rc, zs, nfp)
    a_n = max(a_c / R0, 1e-4)
    # Dual anti-leakage filter: BOTH R0-normalized AND a-normalized >= 0.12!
    dr0, da = af.compute_dual_rel_diff_against_protected(rc, zs, nfp, a_n, prot_sigs)
    if dr0 < 0.12 or da < 0.12:
        return None
    cert = af.certify_regcoil_discrete_contour_np(rc, zs, nfp=nfp, ncoils=nc, req_cc=req_cc, req_cp=req_cp, req_cv=req_cv, minor_radius=a_c)
    if not cert.get("feasible", False):
        return None
    req_fe = float(cert["req_fe_certified"])
    if req_fe > 0.12:
        return None
    cl = scfm.extract_surface_cloud(rc, zs, nfp=nfp, sym=True, minor_radius=a_c, canonical_arclength=True)
    ctx, phi_c, ax_c = scfm.extract_coil_local_context(
        rc, zs, nfp=nfp, ncoils=nc, axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"],
        reqs=np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float64),
    )
    rc_p, zs_p = af.pad_boundary_fourier(rc, zs, R0=cl["R0"])
    return {
        "surf_feats": cl["surf_feats"],
        "surf_xyz": cl["surf_xyz"],
        "surf_nrm": cl["surf_nrm"],
        "surf_da": cl["surf_da"],
        "surf_ze": cl["surf_ze"],
        "bdy_rc": rc_p,
        "bdy_zs": zs_p,
        "ctx": ctx,
        "phi_c": phi_c,
        "ax_c": ax_c,
        "nfp": int(nfp),
        "nc": int(nc),
        "a_n": float(cl["minor_radius_n"]),
        "elong": float(cl["max_elong"]),
        "reqs": np.array([req_cc, req_cp, req_cv, req_fe], dtype=np.float32),
        "min_rel_r0": float(dr0),
        "min_rel_a": float(da),
    }


def build_ood_cert(args) -> int:
    t0 = time.time()
    sidecar_p = Path(args.sidecar)
    joint_p = Path(args.joint_dataset)
    out_p = Path(args.out)
    print(f"[OOD-Cert 1/3] Loading sidecar {sidecar_p} & all 114 protected v1.1 boundaries...", flush=True)
    sc = np.load(sidecar_p, allow_pickle=False)
    jd = np.load(joint_p, allow_pickle=False)
    bdy_rc_u = np.asarray(sc["bdy_rc_u"], dtype=np.float64)
    bdy_zs_u = np.asarray(sc["bdy_zs_u"], dtype=np.float64)
    bdy_nfp_u = np.asarray(sc["bdy_nfp_u"], dtype=np.int32)
    bdy_is_val = np.asarray(jd["bdy_is_val"], dtype=bool)
    tr_bdy_ids = np.nonzero(~bdy_is_val)[0]

    prot_sigs = load_protected_dual_sigs(paths.DATA_CACHE_DIR)
    n_prot = sum(len(v) for v in prot_sigs.values())
    print(f"  Loaded {n_prot} protected boundaries across nfp={sorted(prot_sigs.keys())}", flush=True)

    rng = np.random.default_rng(args.seed)
    n_cand = int(args.n_candidates)
    tasks = []
    for k in range(n_cand):
        if rng.random() < 0.55:
            # Aspect-ratio continuation a -> gamma * a around train equilibrium!
            bi = int(rng.choice(tr_bdy_ids))
            nfp = int(bdy_nfp_u[bi])
            rc = bdy_rc_u[bi].copy()
            zs = bdy_zs_u[bi].copy()
            gamma = float(np.exp(rng.uniform(math.log(0.45), math.log(1.65))))
            r0_dc = rc[0, af.BDY_N_PAD]
            rc *= gamma
            zs *= gamma
            rc[0, af.BDY_N_PAD] = r0_dc
        else:
            nfp = int(rng.choice([1, 2, 3, 4, 5, 6, 7, 8], p=[0.22, 0.14, 0.14, 0.16, 0.14, 0.10, 0.05, 0.05]))
            rc, zs, _ = _make_analytic_family_bdy(rng, nfp)

        # Sample wide OOD topology (nc in 2..12) and thick-blanket clearances (req_cp up to 2.2 a!)
        nc = int(rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], p=[0.06, 0.08, 0.10, 0.10, 0.11, 0.09, 0.10, 0.11, 0.09, 0.06, 0.10]))
        req_cp = float(rng.uniform(0.45, 2.20))
        req_cc = float(rng.uniform(0.20, 0.80))
        req_cv = float(rng.uniform(1.5, 6.0))
        tasks.append((k, rc, zs, nfp, nc, req_cc, req_cp, req_cv, prot_sigs))

    n_workers = min(args.workers, max(1, (multiprocessing.cpu_count() or 8)))
    print(f"[OOD-Cert 2/3] Certifying up to {args.n_target} discrete-contour REGCOIL tuples from {n_cand} candidates on {n_workers} CPUs...", flush=True)
    accepted: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        for done_i, res in enumerate(ex.map(_ood_cert_worker, tasks, chunksize=16), start=1):
            if res is not None:
                accepted.append(res)
                if len(accepted) >= args.n_target:
                    break
            if done_i % 1000 == 0:
                print(f"  checked {done_i}/{n_cand} -> certified {len(accepted)}/{args.n_target} ({time.time()-t0:.1f}s)", flush=True)

    M = len(accepted)
    if M == 0:
        raise RuntimeError("Zero certified OOD tuples generated!")
    surf_feats = np.stack([r["surf_feats"] for r in accepted], axis=0)
    surf_xyz = np.stack([r["surf_xyz"] for r in accepted], axis=0)
    surf_nrm = np.stack([r["surf_nrm"] for r in accepted], axis=0)
    surf_da = np.stack([r["surf_da"] for r in accepted], axis=0)
    surf_ze = np.stack([r["surf_ze"] for r in accepted], axis=0)
    bdy_rc = np.stack([r["bdy_rc"] for r in accepted], axis=0)
    bdy_zs = np.stack([r["bdy_zs"] for r in accepted], axis=0)
    ctx_pad = np.zeros((M, scfm.NC_MAX, scfm.D_COIL_CTX), dtype=np.float32)
    phi_pad = np.zeros((M, scfm.NC_MAX), dtype=np.float32)
    axc_pad = np.zeros((M, scfm.NC_MAX, 2), dtype=np.float32)
    for i, r in enumerate(accepted):
        nc_i = r["nc"]
        ctx_pad[i, :nc_i] = r["ctx"]
        phi_pad[i, :nc_i] = r["phi_c"]
        axc_pad[i, :nc_i] = r["ax_c"]
    nfp_arr = np.array([r["nfp"] for r in accepted], dtype=np.int32)
    nc_arr = np.array([r["nc"] for r in accepted], dtype=np.int32)
    a_arr = np.array([r["a_n"] for r in accepted], dtype=np.float32)
    el_arr = np.array([r["elong"] for r in accepted], dtype=np.float32)
    reqs_arr = np.stack([r["reqs"] for r in accepted], axis=0)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_p,
        surf_feats=surf_feats,
        surf_xyz=surf_xyz,
        surf_nrm=surf_nrm,
        surf_da=surf_da,
        surf_ze=surf_ze,
        bdy_rc=bdy_rc,
        bdy_zs=bdy_zs,
        ctx_all=ctx_pad,
        phi_all=phi_pad,
        axc_all=axc_pad,
        nfp_all=nfp_arr,
        nc_all=nc_arr,
        a_n_all=a_arr,
        elong_all=el_arr,
        reqs_all=reqs_arr,
    )
    audit = {
        "elapsed_s": round(time.time() - t0, 1),
        "n_certified": M,
        "min_rel_diff_R0_norm": float(min(r["min_rel_r0"] for r in accepted)),
        "min_rel_diff_a_shape_norm": float(min(r["min_rel_a"] for r in accepted)),
        "req_cp_p50_p90_max": [float(np.percentile(reqs_arr[:, 1], p)) for p in (50, 90, 100)],
        "req_fe_p10_p50_p90": [float(np.percentile(reqs_arr[:, 3], p)) for p in (10, 50, 90)],
        "nfp_counts": {str(k): int(np.sum(nfp_arr == k)) for k in sorted(set(nfp_arr.tolist()))},
        "nc_counts": {str(k): int(np.sum(nc_arr == k)) for k in sorted(set(nc_arr.tolist()))},
    }
    audit_p = out_p.with_name("amp_flow_ood_cert_audit.json")
    audit_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    assert audit["min_rel_diff_R0_norm"] >= 0.12 and audit["min_rel_diff_a_shape_norm"] >= 0.12
    print(f"[OOD-Cert 3/3 DONE] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) | {json.dumps(audit)}", flush=True)
    return 0


def recompute_sidecar_stats(args) -> int:
    """Fast (~15s GPU) recomputation of `cinf_mode_mean` & `cinf_mode_std` on an existing sidecar."""
    import jax
    import jax.numpy as jnp

    t0 = time.time()
    joint_p = Path(args.joint_dataset)
    sidecar_p = Path(args.out)
    print(f"[Sidecar Stats] Updating cinf_mode_mean/std inside {sidecar_p}...", flush=True)
    d = np.load(joint_p, allow_pickle=False)
    sd = dict(np.load(sidecar_p, allow_pickle=False))

    loc_all = np.asarray(d["loc_all"], dtype=np.float32)
    axc_all = np.asarray(d["axc_all"], dtype=np.float32)
    phi_all = np.asarray(d["phi_all"], dtype=np.float32)
    nc_all = np.asarray(d["nc_all"], dtype=np.int32)
    nfp_all = np.asarray(d["nfp_all"], dtype=np.int32)
    bdy_all = np.asarray(d["bdy_all"], dtype=np.int32)
    ach_reqs = np.asarray(d["ach_reqs"], dtype=np.float32)
    val_np = np.asarray(d["row_is_val"], dtype=bool)
    a_n_u = np.asarray(d["a_n_u"], dtype=np.float32)
    bdy_rc_u = np.asarray(sd["bdy_rc_u"], dtype=np.float32)
    bdy_zs_u = np.asarray(sd["bdy_zs_u"], dtype=np.float32)

    tr_rows = np.nonzero(~val_np)[0][::8]
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    @jax.jit
    def _batch_anchor(rc_b, zs_b, ax_b, phi_b, nc_b, req_cc_b, req_cp_b, nfp_b, a_b):
        msk_b = idx_nc_j < nc_b[:, None]
        return jax.vmap(af.make_cinf_anchor_from_fourier_jax)(
            rc_b, zs_b, ax_b, phi_b, msk_b, req_cc_b, req_cp_b, nfp_b, a_b
        )

    res_list = []
    for i0 in range(0, len(tr_rows), 256):
        sub = tr_rows[i0 : i0 + 256]
        bi = bdy_all[sub]
        anc = np.asarray(
            _batch_anchor(
                jnp.asarray(bdy_rc_u[bi]), jnp.asarray(bdy_zs_u[bi]),
                jnp.asarray(axc_all[sub]), jnp.asarray(phi_all[sub]),
                jnp.asarray(nc_all[sub]), jnp.asarray(ach_reqs[sub, 0]), jnp.asarray(ach_reqs[sub, 1]),
                jnp.asarray(nfp_all[sub]), jnp.asarray(a_n_u[bi]),
            ),
            dtype=np.float32,
        )
        for j_i, r_i in enumerate(sub):
            nc_k = int(nc_all[r_i])
            res_list.append(loc_all[r_i, :nc_k] - anc[j_i, :nc_k])
    res_cat = np.concatenate(res_list, axis=0).astype(np.float64)
    sd["cinf_mode_mean"] = np.mean(res_cat, axis=0).astype(np.float32)
    sd["cinf_mode_std"] = np.maximum(np.std(res_cat, axis=0), 0.025).astype(np.float32)
    tmp_p = sidecar_p.with_name(sidecar_p.stem + "_tmp.npz")
    np.savez(tmp_p, **sd)
    os.replace(tmp_p, sidecar_p)
    print(
        f"[Sidecar Stats DONE] Updated {sidecar_p} in {time.time()-t0:.1f}s | "
        f"mode_std min/med/max={sd['cinf_mode_std'].min():.3f}/{np.median(sd['cinf_mode_std']):.3f}/{sd['cinf_mode_std'].max():.3f}",
        flush=True,
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Build AMP-Flow v3 data sidecar or certified OOD pool")
    parser.add_argument("--mode", choices=("sidecar", "recompute_stats", "ood_cert"), required=True)
    parser.add_argument("--joint-dataset", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    parser.add_argument("--sidecar", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n-target", type=int, default=8000, help="Target certified OOD tuples for Bet 1")
    parser.add_argument("--n-candidates", type=int, default=24000, help="Max candidate tuples to evaluate")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20261223)
    args = parser.parse_args()
    if args.mode == "sidecar":
        return build_sidecar(args)
    if args.mode == "recompute_stats":
        return recompute_sidecar_stats(args)
    return build_ood_cert(args)


if __name__ == "__main__":
    raise SystemExit(main())
