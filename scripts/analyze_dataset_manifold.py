#!/usr/bin/env python3
"""Phase 1: Quantitative CoilStellaration Dataset & Solution-Manifold Analysis.

Computes:
  1. Multi-modality & gauge ambiguity (poloidal phase, orientation flips, current
     scaling, raw vs gauge-aligned vs 3D symmetric Chamfer distance on matched
     boundary/requirement pairs).
  2. Spectral & geometric profile (Fourier k=1..7 harmonic energy decay, coil
     length L/a, optimal 3D tilted PCA-plane non-planarity sigma_3/a and
     d_perp_max/a, plane tilt angle, torsion, and most-planar coilsets).
  3. Support boundaries & OOD gaps ((nfp, ncoils), aspect ratio, elongation,
     area/mirror ratio proxy, boundary spectral truncation, and target reqs
     across variable_shape_train.npz and official eval splits).

Writes structured JSON report to --out (default $HQ_RUN_DIR/dataset_analysis.json).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths


def desc_fourier_basis(n_pts: int, order: int = 7) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """DESC FourierXYZ layout: [sin(N)..sin(1), const, cos(1)..cos(N)]."""
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float64)
    B = np.zeros((n_pts, 2 * order + 1), dtype=np.float64)
    dB = np.zeros_like(B)
    d2B = np.zeros_like(B)
    B[:, order] = 1.0
    for k in range(1, order + 1):
        # sin(k*t) at index (order - k)
        B[:, order - k] = np.sin(k * t)
        dB[:, order - k] = k * np.cos(k * t)
        d2B[:, order - k] = -(k * k) * np.sin(k * t)
        # cos(k*t) at index (order + k)
        B[:, order + k] = np.cos(k * t)
        dB[:, order + k] = -k * np.sin(k * t)
        d2B[:, order + k] = -(k * k) * np.cos(k * t)
    return B, dB, d2B


def pct_summary(x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {}
    qs = np.percentile(x, [0, 1, 5, 10, 25, 50, 75, 90, 95, 99, 100])
    return {
        "n": int(x.size),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(qs[0]),
        "p01": float(qs[1]),
        "p05": float(qs[2]),
        "p10": float(qs[3]),
        "p25": float(qs[4]),
        "p50": float(qs[5]),
        "p75": float(qs[6]),
        "p90": float(qs[7]),
        "p95": float(qs[8]),
        "p99": float(qs[9]),
        "max": float(qs[10]),
    }


def expand_sym_curves(pts_unique: np.ndarray, nfp: int) -> np.ndarray:
    """Expand unique coils (nc, P, 3) under nfp stellarator symmetry -> (2*nfp*nc, P, 3)."""
    out = []
    for k in range(nfp):
        ang = 2.0 * np.pi * k / nfp
        ca, sa = np.cos(ang), np.sin(ang)
        R_rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]])
        R_flip = np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]])
        out.append(pts_unique @ R_rot.T)
        out.append(pts_unique @ R_flip.T)
    return np.concatenate(out, axis=0)


def chamfer_3d_coilsets(pts_a: np.ndarray, pts_b: np.ndarray, nfp: int) -> float:
    """Gauge-invariant 3D symmetric Chamfer distance between symmetry-expanded coil curves."""
    A = expand_sym_curves(pts_a, nfp).reshape(-1, 3).astype(np.float32)
    B = expand_sym_curves(pts_b, nfp).reshape(-1, 3).astype(np.float32)
    # Chunked exact L2 pairwise distance
    a2 = np.sum(A * A, axis=1, keepdims=True)
    b2 = np.sum(B * B, axis=1, keepdims=True).T
    d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
    d_ab = np.sqrt(d2.min(axis=1)).mean()
    d_ba = np.sqrt(d2.min(axis=0)).mean()
    return float(0.5 * (d_ab + d_ba))


def align_coil_gauge(cx: np.ndarray, cy: np.ndarray, cz: np.ndarray, cur: np.ndarray, B: np.ndarray):
    """Canonicalize each coil's poloidal phase (max-R at t=0), orientation, and toroidal order.

    Returns canonical (pts_aligned (nc,P,3), phase_rad (nc,), orient_sign (nc,), phi_centers (nc,)).
    """
    nc, P = cx.shape[0], B.shape[0]
    t = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    pts = np.stack([cx @ B.T, cy @ B.T, cz @ B.T], axis=-1)  # (nc, P, 3)
    R = np.sqrt(pts[:, :, 0] ** 2 + pts[:, :, 1] ** 2)
    phi_c = np.arctan2(pts[:, :, 1].mean(axis=1), pts[:, :, 0].mean(axis=1))
    # Poloidal phase of outboard midplane (max R)
    idx_maxR = np.argmax(R, axis=1)
    phase_rad = t[idx_maxR]

    # Orientation: dot product of signed area vector with local e_phi
    e_phi = np.stack([-np.sin(phi_c), np.cos(phi_c), np.zeros_like(phi_c)], axis=-1)  # (nc, 3)
    c0 = pts.mean(axis=1, keepdims=True)
    rel = pts - c0
    rel_next = np.roll(rel, -1, axis=1)
    area_vec = 0.5 * np.cross(rel, rel_next).sum(axis=1)  # (nc, 3)
    orient_sign = np.where(np.sum(area_vec * e_phi, axis=1) >= 0.0, 1.0, -1.0)

    pts_canon = np.empty_like(pts)
    for i in range(nc):
        p_i = np.roll(pts[i], -idx_maxR[i], axis=0)
        if orient_sign[i] < 0:
            p_i = np.concatenate([p_i[:1], p_i[1:][::-1]], axis=0)
        pts_canon[i] = p_i
    # Sort coils by toroidal angle in [0, pi/nfp]
    order = np.argsort(phi_c)
    return pts_canon[order], phase_rad, orient_sign, phi_c


def analyze_boundary_geometry(brc: np.ndarray, bzs: np.ndarray, nfp: np.ndarray) -> dict[str, np.ndarray]:
    """Compute aspect ratio, max cross-section elongation, mirror proxy, and high-mode energy."""
    N_samp, M_max, N_tot = brc.shape
    N_max = (N_tot - 1) // 2
    n_th, n_ph = 48, 24
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ph = np.linspace(0.0, np.pi, n_ph, endpoint=False)  # half-period in field-period angle NFP*phi
    m_vals = np.arange(M_max)[:, None]
    n_vals = np.arange(-N_max, N_max + 1)[None, :]
    # cos(m*th - n*ph) and sin(m*th - n*ph)
    # Build (n_ph, n_th, M_max, N_tot)
    ang = (
        m_vals[None, None, :, :] * th[None, :, None, None]
        - n_vals[None, None, :, :] * ph[:, None, None, None]
    )
    cos_a = np.cos(ang).reshape(n_ph * n_th, M_max * N_tot).astype(np.float32)
    sin_a = np.sin(ang).reshape(n_ph * n_th, M_max * N_tot).astype(np.float32)

    R0_arr = np.empty(N_samp, dtype=np.float32)
    a_arr = np.empty(N_samp, dtype=np.float32)
    aspect_arr = np.empty(N_samp, dtype=np.float32)
    max_elong_arr = np.empty(N_samp, dtype=np.float32)
    area_ratio_arr = np.empty(N_samp, dtype=np.float32)
    high_mode_frac = np.empty(N_samp, dtype=np.float32)

    # Boundary high-mode mask: m == M_max-1 or |n| == N_max
    hi_mask = np.zeros((M_max, N_tot), dtype=bool)
    hi_mask[-1, :] = True
    hi_mask[:, 0] = True
    hi_mask[:, -1] = True
    non_dc = np.ones((M_max, N_tot), dtype=bool)
    non_dc[0, N_max] = False

    brc_flat = brc.reshape(N_samp, -1).astype(np.float32)
    bzs_flat = bzs.reshape(N_samp, -1).astype(np.float32)
    hi_f = hi_mask.reshape(-1)
    ndc_f = non_dc.reshape(-1)

    e_hi = np.sum(brc_flat[:, hi_f] ** 2 + bzs_flat[:, hi_f] ** 2, axis=1)
    e_tot = np.maximum(np.sum(brc_flat[:, ndc_f] ** 2 + bzs_flat[:, ndc_f] ** 2, axis=1), 1e-12)
    high_mode_frac[:] = e_hi / e_tot

    bs = 2048
    for i0 in range(0, N_samp, bs):
        i1 = min(i0 + bs, N_samp)
        R = (brc_flat[i0:i1] @ cos_a.T).reshape(i1 - i0, n_ph, n_th)
        Z = (bzs_flat[i0:i1] @ sin_a.T).reshape(i1 - i0, n_ph, n_th)
        # Cross-sectional area via shoelace formula per toroidal slice
        R_next = np.roll(R, -1, axis=2)
        Z_next = np.roll(Z, -1, axis=2)
        area = 0.5 * np.abs(np.sum(R * Z_next - R_next * Z, axis=2))  # (B, n_ph)
        # Major radius R0 = mean(R_centroid weighted) or r_cos[0, N_max]
        R0 = np.abs(brc[i0:i1, 0, N_max])
        mean_area = area.mean(axis=1)
        a_eff = np.sqrt(np.maximum(mean_area / np.pi, 1e-12))
        R0_arr[i0:i1] = R0
        a_arr[i0:i1] = a_eff
        aspect_arr[i0:i1] = R0 / np.maximum(a_eff, 1e-6)
        area_ratio_arr[i0:i1] = area.max(axis=1) / np.maximum(area.min(axis=1), 1e-8)

        # Elongation via 2x2 covariance eigenvalues of each (R, Z) cross section
        Rc = R - R.mean(axis=2, keepdims=True)
        Zc = Z - Z.mean(axis=2, keepdims=True)
        cRR = np.mean(Rc * Rc, axis=2)
        cZZ = np.mean(Zc * Zc, axis=2)
        cRZ = np.mean(Rc * Zc, axis=2)
        tr = cRR + cZZ
        disc = np.sqrt(np.maximum((cRR - cZZ) ** 2 + 4.0 * cRZ * cRZ, 0.0))
        l1 = 0.5 * (tr + disc)
        l2 = np.maximum(0.5 * (tr - disc), 1e-10)
        elong = np.sqrt(l1 / l2)  # (B, n_ph)
        max_elong_arr[i0:i1] = elong.max(axis=1)

    return {
        "R0": R0_arr,
        "a_eff": a_arr,
        "aspect_ratio": aspect_arr,
        "max_elongation": max_elong_arr,
        "area_ratio_proxy": area_ratio_arr,
        "high_mode_energy_frac": high_mode_frac,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze CoilStellaration dataset manifold")
    parser.add_argument("--train-npz", type=str, default=str(paths.data_cache("variable_shape_train.npz")))
    parser.add_argument("--out", type=str, default=str(paths.RUN_DIR / "dataset_analysis.json"))
    parser.add_argument("--n-pair-samples", type=int, default=600, help="Matched pairs for gauge/multi-modality analysis")
    parser.add_argument("--skip-eval", action="store_true", help="Skip loading HF eval split")
    args = parser.parse_args()

    t0 = time.time()
    d = np.load(args.train_npz)
    brc = d["boundary_r_cos"]
    bzs = d["boundary_z_sin"]
    cx = d["coil_x_n"]
    cy = d["coil_y_n"]
    cz = d["coil_z_n"]
    cur = d["currents"]
    nfp = d["n_field_periods"].astype(np.int32)
    nc = d["n_coils_per_half_period"].astype(np.int32)
    reqs = d["reqs"]
    mr = d["minor_radius"]
    is_ho = d["is_holdout"]
    N = len(nfp)
    print(f"[1/5] Loaded {args.train_npz}: N={N}, holdout={int(is_ho.sum())}", flush=True)

    # ---- 1. Boundary multiplicity & (nfp, ncoils) support ----
    b_groups: dict[str, list[int]] = defaultdict(list)
    for i in range(N):
        h = hashlib.blake2b(
            brc[i].tobytes() + bzs[i].tobytes() + int(nfp[i]).to_bytes(2, "little"),
            digest_size=8,
        ).hexdigest()
        b_groups[h].append(i)
    group_sizes = np.array([len(v) for v in b_groups.values()], dtype=np.int32)
    joint_counts = Counter((int(nfp[i]), int(nc[i])) for i in range(N))
    joint_table = {f"nfp={k[0]},nc={k[1]}": int(v) for k, v in sorted(joint_counts.items())}
    print(f"  Unique boundaries: {len(b_groups)} (coilsets/boundary median={np.median(group_sizes):.1f}, max={group_sizes.max()})", flush=True)

    # ---- 2. Spectral decay k=1..7 & current stats ----
    print("[2/5] Computing spectral decay, coil lengths, planarity, and gauge distributions...", flush=True)
    order = 7
    mask_c = np.arange(8)[None, :] < nc[:, None]  # (N, 8)
    # Energy by harmonic k=1..7 (excluding DC center k=0)
    harm_energy = np.zeros((N, 8, order), dtype=np.float64)
    for k in range(1, order + 1):
        si, ci = order - k, order + k
        harm_energy[:, :, k - 1] = (
            cx[:, :, si] ** 2 + cx[:, :, ci] ** 2
            + cy[:, :, si] ** 2 + cy[:, :, ci] ** 2
            + cz[:, :, si] ** 2 + cz[:, :, ci] ** 2
        )
    valid_he = harm_energy[mask_c]  # (n_valid_coils, 7)
    tot_he = np.maximum(valid_he.sum(axis=1, keepdims=True), 1e-12)
    rel_he = valid_he / tot_he
    mean_rel_he = rel_he.mean(axis=0)
    cum_rel_he = np.cumsum(mean_rel_he)
    # RMS amplitude per harmonic normalized by minor radius a
    mr_coil = np.broadcast_to(mr[:, None], (N, 8))[mask_c]
    rms_amp_over_a = np.sqrt(valid_he / 2.0) / np.maximum(mr_coil[:, None], 1e-6)

    # Current statistics per coilset
    cur_abs_mean = np.zeros(N, dtype=np.float64)
    cur_ratio_max_mean = np.zeros(N, dtype=np.float64)
    cur_ratio_max_min = np.zeros(N, dtype=np.float64)
    has_alt_sign = np.zeros(N, dtype=bool)
    all_neg_cur = np.zeros(N, dtype=bool)
    for i in range(N):
        ci = cur[i, :nc[i]].astype(np.float64)
        ab = np.abs(ci)
        cur_abs_mean[i] = ab.mean()
        cur_ratio_max_mean[i] = ab.max() / max(ab.mean(), 1e-12)
        cur_ratio_max_min[i] = ab.max() / max(ab.min(), 1e-12)
        has_alt_sign[i] = (ci.min() < 0.0) and (ci.max() > 0.0)
        all_neg_cur[i] = ci.max() < 0.0

    # ---- 3. Geometry: coil length, optimal 3D PCA non-planarity, tilt angle, torsion, gauge ----
    P = 96
    B, dB, d2B = desc_fourier_basis(P, order=7)
    B32, dB32, d2B32 = B.astype(np.float32), dB.astype(np.float32), d2B.astype(np.float32)
    t_grid = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False)
    dt = 2.0 * np.pi / P

    sigma3_max_a = np.zeros(N, dtype=np.float32)
    sigma3_mean_a = np.zeros(N, dtype=np.float32)
    dperp_max_a = np.zeros(N, dtype=np.float32)
    dperp_mean_a = np.zeros(N, dtype=np.float32)
    len_total_a = np.zeros(N, dtype=np.float32)
    len_coil_mean_a = np.zeros(N, dtype=np.float32)
    tilt_deg_mean = np.zeros(N, dtype=np.float32)
    tilt_deg_max = np.zeros(N, dtype=np.float32)
    phase_all = []
    orient_pos_frac = 0
    orient_tot = 0
    phi_monotonic_frac = 0

    bs = 1024
    for i0 in range(0, N, bs):
        i1 = min(i0 + bs, N)
        Bsz = i1 - i0
        # Evaluate curves: (Bsz, 8, P, 3)
        px = np.einsum("bck,pk->bcp", cx[i0:i1], B32)
        py = np.einsum("bck,pk->bcp", cy[i0:i1], B32)
        pz = np.einsum("bck,pk->bcp", cz[i0:i1], B32)
        pts = np.stack([px, py, pz], axis=-1)  # (Bsz, 8, P, 3)

        dx = np.einsum("bck,pk->bcp", cx[i0:i1], dB32)
        dy = np.einsum("bck,pk->bcp", cy[i0:i1], dB32)
        dz = np.einsum("bck,pk->bcp", cz[i0:i1], dB32)
        spd = np.sqrt(dx * dx + dy * dy + dz * dz)  # (Bsz, 8, P)
        clen = spd.sum(axis=-1) * dt  # (Bsz, 8)

        # Center each coil and compute 3x3 covariance SVD -> smallest singular value sigma3 & plane normal
        ctr = pts.mean(axis=2, keepdims=True)  # (Bsz, 8, 1, 3)
        rel = pts - ctr  # (Bsz, 8, P, 3)
        cov = np.einsum("bcpi,bcpj->bcij", rel, rel) / float(P)  # (Bsz, 8, 3, 3)
        evals, evecs = np.linalg.eigh(cov)  # ascending eigenvalues: index 0 is smallest!
        sig3 = np.sqrt(np.maximum(evals[:, :, 0], 0.0))  # (Bsz, 8) RMS distance to optimal 3D plane
        nrm = evecs[:, :, :, 0]  # (Bsz, 8, 3) optimal plane unit normal
        dperp = np.abs(np.einsum("bcpi,bci->bcp", rel, nrm)).max(axis=-1)  # (Bsz, 8)

        # Plane tilt angle relative to local toroidal unit vector e_phi
        phi_c = np.arctan2(ctr[:, :, 0, 1], ctr[:, :, 0, 0])  # (Bsz, 8)
        e_phi = np.stack([-np.sin(phi_c), np.cos(phi_c), np.zeros_like(phi_c)], axis=-1)
        cos_tilt = np.clip(np.abs(np.sum(nrm * e_phi, axis=-1)), 0.0, 1.0)
        tilt_deg = np.degrees(np.arccos(cos_tilt))  # (Bsz, 8)

        # Poloidal phase of max-R point & orientation sign
        R_pts = np.sqrt(px * px + py * py)
        idx_maxR = np.argmax(R_pts, axis=-1)  # (Bsz, 8)
        rel_next = np.roll(rel, -1, axis=2)
        area_vec = 0.5 * np.cross(rel, rel_next).sum(axis=2)  # (Bsz, 8, 3)
        ori_pos = np.sum(area_vec * e_phi, axis=-1) >= 0.0

        for j in range(Bsz):
            gi = i0 + j
            k_c = int(nc[gi])
            a_i = max(float(mr[gi]), 1e-6)
            s3 = sig3[j, :k_c] / a_i
            dp = dperp[j, :k_c] / a_i
            lc = clen[j, :k_c] / a_i
            tl = tilt_deg[j, :k_c]
            sigma3_max_a[gi] = float(s3.max())
            sigma3_mean_a[gi] = float(s3.mean())
            dperp_max_a[gi] = float(dp.max())
            dperp_mean_a[gi] = float(dp.mean())
            len_total_a[gi] = float(lc.sum() * 2 * int(nfp[gi]))
            len_coil_mean_a[gi] = float(lc.mean())
            tilt_deg_mean[gi] = float(tl.mean())
            tilt_deg_max[gi] = float(tl.max())
            if gi % 5 == 0:  # 20% subsample for phase histogram (26k coilsets -> ~150k coils)
                phase_all.append(t_grid[idx_maxR[j, :k_c]])
            orient_pos_frac += int(ori_pos[j, :k_c].sum())
            orient_tot += k_c
            ph_j = phi_c[j, :k_c]
            if np.all(np.diff(ph_j) >= -1e-4) or np.all(np.diff(ph_j) <= 1e-4):
                phi_monotonic_frac += 1

    phase_all_arr = np.concatenate(phase_all, axis=0)
    # Circular dispersion of poloidal phase (R_bar = |mean(exp(i*phase))|; 0 = uniform, 1 = canonicalized)
    phase_Rbar = float(np.abs(np.mean(np.exp(1j * phase_all_arr))))

    # Breakdown of non-planarity by nfp and ncoils
    nonplan_by_nfp = {}
    for nf in sorted(np.unique(nfp)):
        m = nfp == nf
        nonplan_by_nfp[str(int(nf))] = {
            "n": int(m.sum()),
            "sigma3_max_a_p50": float(np.median(sigma3_max_a[m])),
            "sigma3_max_a_p10": float(np.percentile(sigma3_max_a[m], 10)),
            "dperp_max_a_p50": float(np.median(dperp_max_a[m])),
            "dperp_max_a_p10": float(np.percentile(dperp_max_a[m], 10)),
            "dperp_max_a_min": float(dperp_max_a[m].min()),
        }
    nonplan_by_nc = {}
    for k_c in sorted(np.unique(nc)):
        m = nc == k_c
        nonplan_by_nc[str(int(k_c))] = {
            "n": int(m.sum()),
            "sigma3_max_a_p50": float(np.median(sigma3_max_a[m])),
            "dperp_max_a_p50": float(np.median(dperp_max_a[m])),
            "dperp_max_a_min": float(dperp_max_a[m].min()),
        }

    # Top 10 most planar coilsets in the entire dataset
    top_planar_idx = np.argsort(dperp_max_a)[:10]
    most_planar = [
        {
            "idx": int(i),
            "nfp": int(nfp[i]),
            "nc": int(nc[i]),
            "dperp_max_a": float(dperp_max_a[i]),
            "sigma3_max_a": float(sigma3_max_a[i]),
            "tilt_deg_max": float(tilt_deg_max[i]),
            "reqs": [float(r) for r in reqs[i]],
            "minor_radius": float(mr[i]),
        }
        for i in top_planar_idx
    ]

    # ---- 4. Multi-modality & gauge ambiguity on matched same-boundary pairs ----
    print("[3/5] Quantifying gauge ambiguity vs genuine multi-modality on matched pairs...", flush=True)
    rng = np.random.default_rng(42)
    B64, _, _ = desc_fourier_basis(64, order=7)
    tight_pairs = []  # same boundary, same nc, close reqs (max rel req diff < 0.12)
    broad_pairs = []  # same boundary, same nc, any reqs
    group_list = [idxs for idxs in b_groups.values() if len(idxs) >= 2]
    rng.shuffle(group_list)
    for idxs in group_list:
        by_nc = defaultdict(list)
        for i in idxs:
            by_nc[int(nc[i])].append(i)
        for k_c, sub in by_nc.items():
            if len(sub) < 2:
                continue
            sub_arr = np.array(sub)
            r_sub = np.log(np.maximum(reqs[sub_arr], 1e-6))
            # Check pairwise req distance inside this boundary
            if len(broad_pairs) < args.n_pair_samples:
                a, b = rng.choice(sub_arr, size=2, replace=False)
                broad_pairs.append((int(a), int(b)))
            if len(tight_pairs) < args.n_pair_samples and len(sub_arr) >= 2:
                # Find closest requirement pair in log-space
                diff = np.max(np.abs(r_sub[:, None, :] - r_sub[None, :, :]), axis=-1)
                np.fill_diagonal(diff, 999.0)
                flat_min = int(np.argmin(diff))
                p0, p1 = divmod(flat_min, len(sub_arr))
                if diff[p0, p1] < 0.15:
                    tight_pairs.append((int(sub_arr[p0]), int(sub_arr[p1])))
        if len(tight_pairs) >= args.n_pair_samples and len(broad_pairs) >= args.n_pair_samples:
            break

    def eval_pair_set(pairs):
        raw_curve_rms_a = []
        canon_curve_rms_a = []
        chamfer_a = []
        phase_diff_deg = []
        orient_flip_frac = []
        cur_scale_ratio = []
        req_log_dist = []
        for a, b in pairs:
            k_c = int(nc[a])
            nf = int(nfp[a])
            a_m = max(float(mr[a]), 1e-6)
            pa_raw = np.stack([cx[a, :k_c] @ B64.T, cy[a, :k_c] @ B64.T, cz[a, :k_c] @ B64.T], axis=-1)
            pb_raw = np.stack([cx[b, :k_c] @ B64.T, cy[b, :k_c] @ B64.T, cz[b, :k_c] @ B64.T], axis=-1)
            raw_rms = float(np.sqrt(np.mean(np.sum((pa_raw - pb_raw) ** 2, axis=-1)))) / a_m
            pa_c, ph_a, or_a, _ = align_coil_gauge(cx[a, :k_c], cy[a, :k_c], cz[a, :k_c], cur[a, :k_c], B64)
            pb_c, ph_b, or_b, _ = align_coil_gauge(cx[b, :k_c], cy[b, :k_c], cz[b, :k_c], cur[b, :k_c], B64)
            canon_rms = float(np.sqrt(np.mean(np.sum((pa_c - pb_c) ** 2, axis=-1)))) / a_m
            ch = chamfer_3d_coilsets(pa_raw, pb_raw, nf) / a_m
            dph = np.abs(np.angle(np.exp(1j * (ph_a - ph_b))))
            raw_curve_rms_a.append(raw_rms)
            canon_curve_rms_a.append(canon_rms)
            chamfer_a.append(ch)
            phase_diff_deg.append(float(np.degrees(dph.mean())))
            orient_flip_frac.append(float(np.mean(or_a != or_b)))
            ca = np.abs(cur[a, :k_c]).mean()
            cb = np.abs(cur[b, :k_c]).mean()
            cur_scale_ratio.append(float(max(ca, cb) / max(min(ca, cb), 1e-12)))
            req_log_dist.append(float(np.max(np.abs(np.log(np.maximum(reqs[a], 1e-6)) - np.log(np.maximum(reqs[b], 1e-6))))))
        return {
            "n_pairs": len(pairs),
            "req_max_log_diff_p50": float(np.median(req_log_dist)) if pairs else 0.0,
            "raw_curve_rms_over_a": pct_summary(raw_curve_rms_a),
            "gauge_aligned_curve_rms_over_a": pct_summary(canon_curve_rms_a),
            "chamfer_3d_over_a": pct_summary(chamfer_a),
            "mean_poloidal_phase_diff_deg": pct_summary(phase_diff_deg),
            "orientation_flip_rate": float(np.mean(orient_flip_frac)) if pairs else 0.0,
            "current_scale_ratio": pct_summary(cur_scale_ratio),
            "gauge_variance_fraction": (
                float(1.0 - (np.mean(np.square(canon_curve_rms_a)) / max(np.mean(np.square(raw_curve_rms_a)), 1e-12)))
                if pairs else 0.0
            ),
        }

    pair_tight_stats = eval_pair_set(tight_pairs)
    pair_broad_stats = eval_pair_set(broad_pairs)
    print(
        f"  Matched tight pairs (n={len(tight_pairs)}): raw_rms/a p50={pair_tight_stats['raw_curve_rms_over_a'].get('p50',0):.3f} "
        f"-> aligned p50={pair_tight_stats['gauge_aligned_curve_rms_over_a'].get('p50',0):.3f} "
        f"| Chamfer/a p50={pair_tight_stats['chamfer_3d_over_a'].get('p50',0):.3f} "
        f"| gauge_var_frac={pair_tight_stats['gauge_variance_fraction']:.3f}",
        flush=True,
    )

    # ---- 5. Boundary geometric support (aspect ratio, elongation, mirror proxy, reqs) ----
    print("[4/5] Computing boundary geometric invariants on unique train boundaries...", flush=True)
    uniq_idx = np.array([v[0] for v in b_groups.values()], dtype=np.int32)
    bgeom = analyze_boundary_geometry(brc[uniq_idx], bzs[uniq_idx], nfp[uniq_idx])

    # Correlations between boundary geometry and coil non-planarity (unique boundary means)
    b_dperp = np.array([dperp_max_a[v].mean() for v in b_groups.values()], dtype=np.float64)
    b_sig3 = np.array([sigma3_max_a[v].mean() for v in b_groups.values()], dtype=np.float64)
    corrs = {}
    for k, arr in [
        ("aspect_ratio", bgeom["aspect_ratio"]),
        ("max_elongation", bgeom["max_elongation"]),
        ("area_ratio_proxy", bgeom["area_ratio_proxy"]),
        ("nfp", nfp[uniq_idx].astype(np.float64)),
    ]:
        corrs[k] = {
            "pearson_dperp": float(np.corrcoef(arr, b_dperp)[0, 1]),
            "pearson_sigma3": float(np.corrcoef(arr, b_sig3)[0, 1]),
        }

    # Eval split support comparison
    eval_summary = {}
    if not args.skip_eval:
        print("[5/5] Inspecting official variable_shape eval split (loose/medium/tight)...", flush=True)
        from coilstellaration import data_utils

        for strat in ("loose", "medium", "tight"):
            evs = data_utils.load_benchmark_dataset(track="variable_shape", stratum=strat, split="eval", n=0)
            ev_nfp = np.array([int(e.boundary.n_field_periods) for e in evs], dtype=np.int32)
            ev_nc = np.array([int(e.requirement_metrics.n_coils_per_half_period) for e in evs], dtype=np.int32)
            ev_reqs = np.array(
                [
                    [
                        float(e.requirement_metrics.min_normalized_coil_to_coil_distance),
                        float(e.requirement_metrics.min_normalized_coil_to_plasma_distance),
                        float(e.requirement_metrics.max_normalized_coil_curvature),
                        float(e.requirement_metrics.max_normalized_field_error),
                    ]
                    for e in evs
                ],
                dtype=np.float32,
            )
            ev_brc = np.array([np.asarray(e.boundary.r_cos, dtype=np.float32) for e in evs])
            ev_bzs = np.array([np.asarray(e.boundary.z_sin, dtype=np.float32) for e in evs])
            ev_geom = analyze_boundary_geometry(ev_brc, ev_bzs, ev_nfp)
            jc = Counter((int(ev_nfp[i]), int(ev_nc[i])) for i in range(len(evs)))
            eval_summary[strat] = {
                "n": len(evs),
                "unique_boundaries": len({e.boundary_id for e in evs}),
                "joint_nfp_nc": {f"nfp={k[0]},nc={k[1]}": int(v) for k, v in sorted(jc.items())},
                "reqs": {
                    name: pct_summary(ev_reqs[:, idx])
                    for idx, name in enumerate(["req_cc", "req_cp", "req_cv", "req_fe"])
                },
                "aspect_ratio": pct_summary(ev_geom["aspect_ratio"]),
                "max_elongation": pct_summary(ev_geom["max_elongation"]),
                "area_ratio_proxy": pct_summary(ev_geom["area_ratio_proxy"]),
            }

    report = {
        "train_npz": str(args.train_npz),
        "elapsed_s": round(time.time() - t0, 2),
        "overview": {
            "n_samples": int(N),
            "n_holdout": int(is_ho.sum()),
            "n_unique_boundaries": len(b_groups),
            "coilsets_per_boundary": pct_summary(group_sizes),
            "boundary_shape": list(brc.shape[1:]),
            "coil_fourier_order": int(order),
            "joint_nfp_nc": joint_table,
            "nfp_counts": {str(int(k)): int(v) for k, v in sorted(Counter(nfp.tolist()).items())},
            "nc_counts": {str(int(k)): int(v) for k, v in sorted(Counter(nc.tolist()).items())},
        },
        "gauge_and_multimodality": {
            "poloidal_phase_Rbar_0uniform_1canon": phase_Rbar,
            "poloidal_phase_rad_summary": pct_summary(phase_all_arr),
            "orientation_positive_frac": float(orient_pos_frac / max(orient_tot, 1)),
            "toroidal_order_monotonic_frac": float(phi_monotonic_frac / N),
            "currents": {
                "mean_abs_A": pct_summary(cur_abs_mean),
                "max_over_mean_abs": pct_summary(cur_ratio_max_mean),
                "max_over_min_abs": pct_summary(cur_ratio_max_min),
                "alternating_sign_frac": float(has_alt_sign.mean()),
                "all_negative_frac": float(all_neg_cur.mean()),
            },
            "matched_same_boundary_close_reqs": pair_tight_stats,
            "matched_same_boundary_all_reqs": pair_broad_stats,
        },
        "spectral_and_geometry": {
            "harmonic_energy_frac_k1_to_k7": [float(x) for x in mean_rel_he],
            "harmonic_cum_energy_k1_to_k7": [float(x) for x in cum_rel_he],
            "harmonic_rms_amp_over_a_median": [float(np.median(rms_amp_over_a[:, k])) for k in range(order)],
            "coil_length_mean_over_a": pct_summary(len_coil_mean_a),
            "coilset_total_length_over_a": pct_summary(len_total_a),
            "sigma3_max_over_a": pct_summary(sigma3_max_a),
            "sigma3_mean_over_a": pct_summary(sigma3_mean_a),
            "dperp_max_over_a": pct_summary(dperp_max_a),
            "dperp_mean_over_a": pct_summary(dperp_mean_a),
            "plane_tilt_deg_mean": pct_summary(tilt_deg_mean),
            "plane_tilt_deg_max": pct_summary(tilt_deg_max),
            "nonplanarity_by_nfp": nonplan_by_nfp,
            "nonplanarity_by_nc": nonplan_by_nc,
            "boundary_correlations": corrs,
            "top_10_most_planar_coilsets": most_planar,
        },
        "train_support": {
            "minor_radius": pct_summary(mr),
            "aspect_ratio": pct_summary(bgeom["aspect_ratio"]),
            "max_elongation": pct_summary(bgeom["max_elongation"]),
            "area_ratio_proxy": pct_summary(bgeom["area_ratio_proxy"]),
            "boundary_high_mode_energy_frac": pct_summary(bgeom["high_mode_energy_frac"]),
            "reqs": {
                name: pct_summary(reqs[:, idx])
                for idx, name in enumerate(["req_cc", "req_cp", "req_cv", "req_fe"])
            },
        },
        "eval_support": eval_summary,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[DONE] Wrote {out_path} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
