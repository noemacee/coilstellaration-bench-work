#!/usr/bin/env python3
"""Frozen 4-Suite Research Benchmark Harness for Proxima CoilStellaration Research.

Suites (frozen on branch `exp/research_bench_v1`):
  1. ID-Bench        — Official variable_shape eval + Pass@K (K=1,4,16) + gauge-invariant
                       3D symmetric Chamfer diversity among feasible coilsets.
  2. OOD-Bench       — Input generalization across 4 OOD regimes:
                       (a) non-QI QA/QH equilibria (DESC built-ins + QUASR),
                       (b) unseen (nfp, ncoils) topologies,
                       (c) high-order boundaries (M>5, N>4, untruncated),
                       (d) extreme aspect ratio / elongation.
                       Every OOD shape must pass a convention & feasibility sanity gate
                       (fe < 0.01 + valid Gauss linking numbers under DESC LinearGrid(80,80)).
  3. Init-Bench      — "Learned REGCOIL" initializer benchmark inside ONE frozen downstream
                       optimizer: (a) fast frozen JAX LM (0, 5, 15, 40 steps) across ID+OOD,
                       and (b) real DESC CoilSet optimization on a 20-shape ID+OOD subset.
  4. Planar-QI-Bench — OOD planar & quasi-planar modular coil discovery on 20 QI equilibria
                       (W7-X + nfp=2,3,4,5 Stellaris-like QI) at relaxed (fe<=0.03) and tight
                       (fe<=0.01) specs, gated by exact Gauss linking numbers, clearances,
                       curvature, min_spd_rat >= 0.18, DESC LinearGrid(80,80) max & RMS
                       |B.n|/|B|, current-balance ratio, and a DESC Poincare hook.

NEVER edit `eval/eval_oracle.py`. This module sits alongside it as the frozen research harness.
"""

from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths

# =============================================================================
# 1. Exact Geometric, Topological, and Gauge-Invariant Core Primitives (Pure NumPy)
# =============================================================================


def desc_fourier_basis(n_pts: int, order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """DESC FourierXYZ basis on [0, 2*pi): [sin(N)..sin(1), const, cos(1)..cos(N)].

    Returns (B, dB, d2B, d3B) each of shape (n_pts, 2*order + 1) in float64.
    """
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False, dtype=np.float64)
    M = 2 * order + 1
    B = np.zeros((n_pts, M), dtype=np.float64)
    dB = np.zeros((n_pts, M), dtype=np.float64)
    d2B = np.zeros((n_pts, M), dtype=np.float64)
    d3B = np.zeros((n_pts, M), dtype=np.float64)
    B[:, order] = 1.0
    for k in range(1, order + 1):
        sk, ck = np.sin(k * t), np.cos(k * t)
        # sin(k*t) at (order - k)
        B[:, order - k] = sk
        dB[:, order - k] = k * ck
        d2B[:, order - k] = -(k**2) * sk
        d3B[:, order - k] = -(k**3) * ck
        # cos(k*t) at (order + k)
        B[:, order + k] = ck
        dB[:, order + k] = -k * sk
        d2B[:, order + k] = -(k**2) * ck
        d3B[:, order + k] = (k**3) * sk
    return B, dB, d2B, d3B


def eval_fourier_coils(
    cx: np.ndarray, cy: np.ndarray, cz: np.ndarray, n_pts: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate (nc, 2N+1) DESC FourierXYZ coils -> (pts, d1, d2, d3) each (nc, n_pts, 3)."""
    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    cz = np.asarray(cz, dtype=np.float64)
    order = (cx.shape[-1] - 1) // 2
    B, dB, d2B, d3B = desc_fourier_basis(n_pts, order)
    pts = np.stack([cx @ B.T, cy @ B.T, cz @ B.T], axis=-1)
    d1 = np.stack([cx @ dB.T, cy @ dB.T, cz @ dB.T], axis=-1)
    d2 = np.stack([cx @ d2B.T, cy @ d2B.T, cz @ d2B.T], axis=-1)
    d3 = np.stack([cx @ d3B.T, cy @ d3B.T, cz @ d3B.T], axis=-1)
    return pts, d1, d2, d3


def expand_stellarator_symmetry(pts_unique: np.ndarray, nfp: int, sym: bool = True) -> np.ndarray:
    """Expand unique coils (nc, P, 3) under nfp rotational (+ optional stellarator flip) symmetry."""
    pts_unique = np.asarray(pts_unique, dtype=np.float64)
    blocks = []
    for k in range(int(nfp)):
        ang = 2.0 * np.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        blocks.append(pts_unique @ R_rot.T)
        if sym:
            R_flip = np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)
            blocks.append(pts_unique @ R_flip.T)
    return np.concatenate(blocks, axis=0)


def _spherical_triangle_solid_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Signed solid angle subtended by unit vectors (a, b, c) via Van Oosterom-Strackee formula.

    Inputs have shape (..., 3) and are already normalized to unit length.
    Returns signed solid angle in (-2*pi, 2*pi).
    """
    num = np.sum(a * np.cross(b, c), axis=-1)
    den = 1.0 + np.sum(a * b, axis=-1) + np.sum(b * c, axis=-1) + np.sum(c * a, axis=-1)
    return 2.0 * np.arctan2(num, den)


def gauss_linking_number(curve_a: np.ndarray, curve_b: np.ndarray, eps: float = 1e-12) -> float:
    """Exact analytical Gauss linking number of two closed polygonal 3D loops.

    Uses the exact solid-angle formula of Arai (2013) / Klenin & Langowski (2000):
    each pair of straight segments (a_i -> a_{i+1}) and (b_j -> b_{j+1}) contributes the
    exact signed solid angle of the quadrilateral spanned by the 4 difference vectors
    divided by 4*pi. Exact to machine precision (~1e-14) even on coarse polygons.
    """
    A0 = np.asarray(curve_a, dtype=np.float64)
    B0 = np.asarray(curve_b, dtype=np.float64)
    if A0.ndim != 2 or A0.shape[1] != 3 or B0.ndim != 2 or B0.shape[1] != 3:
        raise ValueError(f"Expected (N, 3) curves, got {A0.shape} and {B0.shape}")
    A1 = np.roll(A0, -1, axis=0)
    B1 = np.roll(B0, -1, axis=0)

    # Difference vectors: shape (Na, Nb, 3)
    # Four vertices of the projected quadrilateral on S^2:
    # r_a = B0 - A0, r_b = B0 - A1, r_c = B1 - A1, r_d = B1 - A0
    def _unit(v: np.ndarray) -> np.ndarray:
        n = np.linalg.norm(v, axis=-1, keepdims=True)
        return v / np.maximum(n, eps)

    # Chunk along A to keep memory small even for dense loops
    na = A0.shape[0]
    total_omega = 0.0
    chunk = 64
    for i0 in range(0, na, chunk):
        i1 = min(i0 + chunk, na)
        a0 = A0[i0:i1, None, :]
        a1 = A1[i0:i1, None, :]
        b0 = B0[None, :, :]
        b1 = B1[None, :, :]
        u_a = _unit(b0 - a0)
        u_b = _unit(b0 - a1)
        u_c = _unit(b1 - a1)
        u_d = _unit(b1 - a0)
        omega = _spherical_triangle_solid_angle(u_a, u_b, u_c) + _spherical_triangle_solid_angle(u_a, u_c, u_d)
        total_omega += float(np.sum(omega))
    return total_omega / (4.0 * np.pi)


def check_coilset_linking_gates(
    pts_unique: np.ndarray,
    axis_curve: np.ndarray,
    nfp: int,
    sym: bool = True,
    tol: float = 0.05,
) -> dict[str, Any]:
    """Verify exact Gauss linking gates: |Lk(coil_i, axis)| == 1 and Lk(coil_i, coil_j) == 0.

    Checks every unique coil against the full magnetic axis AND every unique coil against
    every other coil in the full symmetry-expanded coilset (eliminating interlocked coils
    and unlinked windowpane/dipole coils).
    """
    pts_unique = np.asarray(pts_unique, dtype=np.float64)
    axis_curve = np.asarray(axis_curve, dtype=np.float64)
    nc = pts_unique.shape[0]

    axis_lks = [gauss_linking_number(pts_unique[i], axis_curve) for i in range(nc)]
    axis_ok = all(abs(abs(lk) - 1.0) <= tol for lk in axis_lks)

    pts_full = expand_stellarator_symmetry(pts_unique, nfp=nfp, sym=sym)
    n_full = pts_full.shape[0]
    # Because of stellarator symmetry, checking unique coils 0..nc-1 against all other coils
    # 0..n_full-1 (j != i) covers every equivalence class of coil pairs!
    max_cc_lk = 0.0
    bad_pairs = []
    for i in range(nc):
        for j in range(n_full):
            if j == i:
                continue
            lk = gauss_linking_number(pts_unique[i], pts_full[j])
            if abs(lk) > max_cc_lk:
                max_cc_lk = abs(lk)
            if abs(lk) > tol:
                bad_pairs.append((int(i), int(j), float(lk)))
    cc_ok = len(bad_pairs) == 0

    return {
        "linking_passed": bool(axis_ok and cc_ok),
        "axis_linking_ok": bool(axis_ok),
        "coil_coil_linking_ok": bool(cc_ok),
        "axis_linking_numbers": [float(x) for x in axis_lks],
        "max_abs_coil_coil_linking": float(max_cc_lk),
        "bad_coil_pairs": bad_pairs[:10],
    }


def coil_planarity_metrics(
    pts: np.ndarray,
    minor_radius: float,
    d1: np.ndarray | None = None,
    d2: np.ndarray | None = None,
    d3: np.ndarray | None = None,
) -> dict[str, Any]:
    """Arclength-weighted 3D tilted PCA-plane planarity, length, and integrated squared torsion.

    Parameters
    ----------
    pts : ndarray of shape (P, 3) or (nc, P, 3)
        Closed 3D coil curve(s) sampled uniformly in parameter t in [0, 2*pi).
    minor_radius : float
        Plasma minor radius `a` used for dimensionless normalization.
    d1, d2, d3 : optional ndarrays matching `pts`
        Analytical derivatives wrt t in [0, 2*pi). If omitted, estimated via periodic FFT.

    Returns
    -------
    Dict with per-coil and max/mean summaries:
      - sigma3_over_a (RMS distance to optimal 3D plane, normalized by a; 0.0 if planar)
      - dperp_max_over_a (max excursion from optimal 3D plane, normalized by a; 0.0 if planar)
      - length_over_a (L / a)
      - integrated_sq_torsion (int tau(s)^2 * a ds; 0.0 if planar)
      - plane_normals ((nc, 3) unit normals)
      - tilt_deg (angle between plane normal and local toroidal e_phi)
    """
    pts = np.asarray(pts, dtype=np.float64)
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]
    nc, P, _ = pts.shape
    a = max(float(minor_radius), 1e-8)

    if d1 is None or d2 is None or d3 is None:
        # Exact spectral differentiation for periodic closed curves
        freqs = np.fft.rfftfreq(P, d=1.0 / P)  # integer harmonics k = 0..P//2
        # Zero out Nyquist on odd derivatives for real symmetry
        ik = 1j * freqs
        F = np.fft.rfft(pts, axis=1)
        ik_odd = ik.copy()
        if P % 2 == 0:
            ik_odd[-1] = 0.0
        d1 = np.fft.irfft(F * ik_odd[None, :, None], n=P, axis=1)
        d2 = np.fft.irfft(F * (ik**2)[None, :, None], n=P, axis=1)
        d3 = np.fft.irfft(F * (ik_odd**3)[None, :, None], n=P, axis=1)
    else:
        d1 = np.asarray(d1, dtype=np.float64)
        d2 = np.asarray(d2, dtype=np.float64)
        d3 = np.asarray(d3, dtype=np.float64)
        if single:
            d1, d2, d3 = d1[None], d2[None], d3[None]

    dt = 2.0 * np.pi / float(P)
    spd = np.linalg.norm(d1, axis=-1)  # (nc, P)
    ds = spd * dt  # (nc, P)
    lengths = ds.sum(axis=-1)  # (nc,)
    w = ds / np.maximum(lengths[:, None], 1e-12)  # (nc, P) normalized arclength weights

    # Arclength-weighted centroid and 3x3 covariance (finite-guarded)
    if not (np.all(np.isfinite(pts)) and np.all(np.isfinite(d1))):
        return {
            "sigma3_over_a_per_coil": [float("nan")] * nc,
            "dperp_max_over_a_per_coil": [float("nan")] * nc,
            "length_over_a_per_coil": [float("nan")] * nc,
            "integrated_sq_torsion_per_coil": [float("nan")] * nc,
            "tilt_deg_per_coil": [float("nan")] * nc,
            "min_spd_rat_per_coil": [0.0] * nc,
            "max_sigma3_over_a": float("nan"),
            "mean_sigma3_over_a": float("nan"),
            "max_dperp_over_a": float("nan"),
            "mean_dperp_over_a": float("nan"),
            "mean_length_over_a": float("nan"),
            "sum_unique_length_over_a": float("nan"),
            "total_integrated_sq_torsion": float("nan"),
            "min_spd_rat": 0.0,
            "plane_normals": [[0.0, 0.0, 1.0]] * nc,
        }
    ctr = np.sum(pts * w[:, :, None], axis=1, keepdims=True)  # (nc, 1, 3)
    rel = pts - ctr  # (nc, P, 3)
    cov = np.einsum("cp,cpi,cpj->cij", w, rel, rel)  # (nc, 3, 3)
    evals, evecs = np.linalg.eigh(cov)  # ascending eigenvalues
    lam_min = np.maximum(evals[:, 0], 0.0)
    sigma3 = np.sqrt(lam_min)  # (nc,)
    normals = evecs[:, :, 0]  # (nc, 3)
    # Zero out tiny numerical noise < 1e-12 * coil_radius for exact planar loops
    scale_r = np.sqrt(np.maximum(evals[:, 2], 1e-16))
    sigma3 = np.where(sigma3 < 1e-12 * scale_r, 0.0, sigma3)
    dperp = np.abs(np.einsum("cpi,ci->cp", rel, normals)).max(axis=-1)
    dperp = np.where(dperp < 1e-12 * scale_r, 0.0, dperp)

    # Plane tilt angle relative to local toroidal unit vector e_phi
    phi_c = np.arctan2(ctr[:, 0, 1], ctr[:, 0, 0])
    e_phi = np.stack([-np.sin(phi_c), np.cos(phi_c), np.zeros_like(phi_c)], axis=-1)
    cos_tilt = np.clip(np.abs(np.sum(normals * e_phi, axis=-1)), 0.0, 1.0)
    tilt_deg = np.degrees(np.arccos(cos_tilt))

    # Integrated squared torsion: int tau(s)^2 * a ds
    # tau = ((r' x r'') . r''') / |r' x r''|^2
    c12 = np.cross(d1, d2)  # (nc, P, 3)
    c12_sq = np.sum(c12 * c12, axis=-1)  # (nc, P)
    num_tau = np.sum(c12 * d3, axis=-1)  # (nc, P)
    # Regularize gently only where curvature vanishes (|r' x r''|^2 ~ 0), dimensionally consistent:
    # |r' x r''|^2 has units [L^4], while (spd^3 / a)^2 = spd^6 / a^2 also has units [L^4].
    spd3_over_a = (np.maximum(spd, 1e-8) ** 3) / a
    reg_eps = (1e-6 * spd3_over_a) ** 2
    tau = np.where(c12_sq > 1e-16 * (spd3_over_a**2), num_tau / (c12_sq + reg_eps), 0.0)
    int_sq_tau = np.sum((tau**2) * ds, axis=-1) * a  # dimensionless

    # Speed ratio min_spd / mean_spd (anti-cusp check)
    min_spd_rat = spd.min(axis=-1) / np.maximum(spd.mean(axis=-1), 1e-12)

    return {
        "sigma3_over_a_per_coil": [float(x) for x in (sigma3 / a)],
        "dperp_max_over_a_per_coil": [float(x) for x in (dperp / a)],
        "length_over_a_per_coil": [float(x) for x in (lengths / a)],
        "integrated_sq_torsion_per_coil": [float(x) for x in int_sq_tau],
        "tilt_deg_per_coil": [float(x) for x in tilt_deg],
        "min_spd_rat_per_coil": [float(x) for x in min_spd_rat],
        "max_sigma3_over_a": float(np.max(sigma3 / a)),
        "mean_sigma3_over_a": float(np.mean(sigma3 / a)),
        "max_dperp_over_a": float(np.max(dperp / a)),
        "mean_dperp_over_a": float(np.mean(dperp / a)),
        "mean_length_over_a": float(np.mean(lengths / a)),
        "sum_unique_length_over_a": float(np.sum(lengths / a)),
        "total_integrated_sq_torsion": float(np.sum(int_sq_tau)),
        "min_spd_rat": float(np.min(min_spd_rat)),
        "plane_normals": normals.tolist(),
    }


def resample_closed_curve_arclength(pts: np.ndarray, n_out: int = 96) -> np.ndarray:
    """Resample closed 3D curve(s) (..., P, 3) uniformly by cumulative arclength.

    Makes downstream point-cloud distances invariant to poloidal phase shifts,
    reparameterizations, and orientation reversals.
    """
    pts = np.asarray(pts, dtype=np.float64)
    single = pts.ndim == 2
    if single:
        pts = pts[None, :, :]
    nc, P, _ = pts.shape
    out = np.empty((nc, n_out, 3), dtype=np.float64)
    for i in range(nc):
        # Close loop explicitly
        closed = np.concatenate([pts[i], pts[i, :1]], axis=0)  # (P+1, 3)
        seg = np.linalg.norm(np.diff(closed, axis=0), axis=-1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        total = s[-1]
        if total <= 1e-12:
            out[i] = pts[i, :1]
            continue
        s_target = np.linspace(0.0, total, n_out, endpoint=False)
        for dim in range(3):
            out[i, :, dim] = np.interp(s_target, s, closed[:, dim])
    return out[0] if single else out


def coilset_chamfer_distance(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    nfp: int,
    sym: bool = True,
    n_arclength_pts: int = 96,
    minor_radius: float = 1.0,
) -> float:
    """Gauge-invariant 3D symmetric point-to-segment Chamfer distance between coilsets.

    Uses exact point-to-segment projection onto closed arclength-resampled polylines so
    discretization phase-shift error is < 0.003 a on W7-X and < 0.01 a (pure 96-gon chord
    sagitta) even on highly curved L/a ~ 45 QI coils (25-37x below the 0.10-0.23 a
    point-to-point half-step floor).

    Invariant to:
      - poloidal phase shift t -> t + delta (including worst-case half-sample shifts)
      - monotonic reparameterization t -> f(t)
      - curve orientation reversal t -> -t
      - coil index permutation
      - stellarator symmetry transformations (rotations & flips)
      - global current scaling (geometric curves only)
    Normalized by `minor_radius`.
    """
    ra = resample_closed_curve_arclength(pts_a, n_out=n_arclength_pts)
    rb = resample_closed_curve_arclength(pts_b, n_out=n_arclength_pts)
    A_curves = expand_stellarator_symmetry(ra, nfp=nfp, sym=sym).astype(np.float64)  # (S*nc, N, 3)
    B_curves = expand_stellarator_symmetry(rb, nfp=nfp, sym=sym).astype(np.float64)

    def _directed_pt_to_seg(X_curves: np.ndarray, Y_curves: np.ndarray) -> float:
        X = X_curves.reshape(-1, 3)
        n_c, n_p, _ = Y_curves.shape
        Y0 = Y_curves.reshape(-1, 3)  # segment starts
        Y1 = np.roll(Y_curves, -1, axis=1).reshape(-1, 3)  # segment ends
        # Predecessor segment index for each vertex (so every closest vertex tests BOTH incident segments!)
        c_ids = np.repeat(np.arange(n_c, dtype=np.int64), n_p)
        p_ids = np.tile(np.arange(n_p, dtype=np.int64), n_c)
        prev_idx = c_ids * n_p + ((p_ids - 1) % n_p)

        y2 = np.sum(Y0 * Y0, axis=1)[None, :]
        mins = np.empty(X.shape[0], dtype=np.float64)
        bs = 256
        k_near = min(8, Y0.shape[0])
        for i0 in range(0, X.shape[0], bs):
            i1 = min(i0 + bs, X.shape[0])
            xc = X[i0:i1]  # (B, 3)
            x2 = np.sum(xc * xc, axis=1, keepdims=True)
            d2_v = np.maximum(x2 + y2 - 2.0 * (xc @ Y0.T), 0.0)
            if k_near < Y0.shape[0]:
                top_idx = np.argpartition(d2_v, kth=k_near - 1, axis=1)[:, :k_near]
            else:
                top_idx = np.broadcast_to(np.arange(Y0.shape[0])[None, :], (i1 - i0, Y0.shape[0]))
            # Test both outgoing (top_idx) and incoming (prev_idx[top_idx]) segments per nearest vertex
            seg_idx = np.concatenate([top_idx, prev_idx[top_idx]], axis=1)  # (B, 2*k)
            p0 = Y0[seg_idx]  # (B, 2*k, 3)
            p1 = Y1[seg_idx]
            seg_v = p1 - p0
            seg_v2 = np.sum(seg_v * seg_v, axis=-1)  # (B, 2*k)
            t = np.sum((xc[:, None, :] - p0) * seg_v, axis=-1) / np.maximum(seg_v2, 1e-18)
            t = np.clip(t, 0.0, 1.0)
            proj = p0 + t[:, :, None] * seg_v
            diff = xc[:, None, :] - proj
            mins[i0:i1] = np.sqrt(np.min(np.sum(diff * diff, axis=-1), axis=1))
        return float(mins.mean())

    ch = 0.5 * (_directed_pt_to_seg(A_curves, B_curves) + _directed_pt_to_seg(B_curves, A_curves))
    return float(ch / max(float(minor_radius), 1e-8))


def pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    """Exact unbiased estimator 1 - C(n - c, k) / C(n, k) for Pass@k."""
    if n <= 0 or k <= 0:
        return 0.0
    if c <= 0:
        return 0.0
    if k > n:
        k = n
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def compute_pass_at_k_and_diversity(
    samples_per_shape: list[list[dict[str, Any]]],
    ks: tuple[int, ...] = (1, 4, 16),
    n_arclength_pts: int = 96,
) -> dict[str, Any]:
    """Compute Pass@K (strict, physically_valid_strict, soft0.9) and feasible pairwise 3D Chamfer diversity."""
    pass_strict = {f"pass@{k}": [] for k in ks}
    pass_phys = {f"pass@{k}": [] for k in ks}
    pass_soft = {f"pass@{k}": [] for k in ks}
    feasible_chamfer_pairs: list[float] = []
    n_shapes_multi_feas = 0

    for shape_samples in samples_per_shape:
        n = len(shape_samples)
        c_strict = sum(1 for s in shape_samples if s.get("strict", False))
        c_phys = sum(1 for s in shape_samples if s.get("physically_valid_strict", s.get("strict", False)))
        c_soft = sum(1 for s in shape_samples if s.get("soft09", False))
        for k in ks:
            pass_strict[f"pass@{k}"].append(pass_at_k_unbiased(n, c_strict, k))
            pass_phys[f"pass@{k}"].append(pass_at_k_unbiased(n, c_phys, k))
            pass_soft[f"pass@{k}"].append(pass_at_k_unbiased(n, c_soft, k))

        feas = [
            s for s in shape_samples
            if s.get("physically_valid_strict", s.get("strict", False)) and s.get("pts_unique") is not None
        ]
        if len(feas) >= 2:
            n_shapes_multi_feas += 1
            pair_dists = []
            for a in range(len(feas)):
                for b in range(a + 1, len(feas)):
                    d = coilset_chamfer_distance(
                        feas[a]["pts_unique"],
                        feas[b]["pts_unique"],
                        nfp=int(feas[a]["nfp"]),
                        sym=bool(feas[a].get("sym", True)),
                        minor_radius=float(feas[a].get("minor_radius", 1.0)),
                        n_arclength_pts=n_arclength_pts,
                    )
                    pair_dists.append(d)
            feasible_chamfer_pairs.append(float(np.mean(pair_dists)))

    return {
        "n_shapes": len(samples_per_shape),
        "strict_pass_at_k": {k: float(np.mean(v)) if v else 0.0 for k, v in pass_strict.items()},
        "physically_valid_pass_at_k": {k: float(np.mean(v)) if v else 0.0 for k, v in pass_phys.items()},
        "soft09_pass_at_k": {k: float(np.mean(v)) if v else 0.0 for k, v in pass_soft.items()},
        "n_shapes_with_ge2_feasible": int(n_shapes_multi_feas),
        "feasible_chamfer_diversity_over_a_mean": (
            float(np.mean(feasible_chamfer_pairs)) if feasible_chamfer_pairs else 0.0
        ),
        "feasible_chamfer_diversity_over_a_median": (
            float(np.median(feasible_chamfer_pairs)) if feasible_chamfer_pairs else 0.0
        ),
    }


# =============================================================================
# 2. DESC Physics Evaluation, Boundary Reconstruction & Sanity Verification
# =============================================================================


def build_desc_surface(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    sym: bool = True,
    r_sin: np.ndarray | None = None,
    z_cos: np.ndarray | None = None,
):
    """Build a DESC FourierRZToroidalSurface from general (M_max+1, 2*N_max+1) mode grids.

    Supports arbitrary high-order boundaries (M > 5, N > 4) without truncation to (5, 9).
    Convention matches `constellaration.geometry.surface_rz_fourier.SurfaceRZFourier`:
      R(theta, zeta) = sum_{m, n} r_cos[m, n + N_max] * cos(m*theta - n*NFP*zeta)
      Z(theta, zeta) = sum_{m, n} z_sin[m, n + N_max] * sin(m*theta - n*NFP*zeta)
    """
    from constellaration.geometry import surface_rz_fourier, surface_utils_desc

    r_cos = np.asarray(r_cos, dtype=np.float64)
    z_sin = np.asarray(z_sin, dtype=np.float64)
    surf_model = surface_rz_fourier.SurfaceRZFourier(
        r_cos=r_cos,
        z_sin=z_sin,
        r_sin=np.asarray(r_sin, dtype=np.float64) if r_sin is not None else None,
        z_cos=np.asarray(z_cos, dtype=np.float64) if z_cos is not None else None,
        n_field_periods=int(nfp),
        is_stellarator_symmetric=bool(sym),
    )
    return surface_utils_desc.to_desc_fourier_rz_toroidal_surface(surf_model)


def build_desc_coilset(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    nfp: int,
    sym: bool = True,
):
    """Build a DESC CoilSet of FourierXYZCoils from (nc, 2N+1) arrays in DESC mode layout."""
    from desc.coils import CoilSet, FourierXYZCoil

    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    cz = np.asarray(cz, dtype=np.float64)
    currents = np.asarray(currents, dtype=np.float64)
    nc = cx.shape[0]
    coils = [
        FourierXYZCoil(
            current=float(currents[i]),
            X_n=cx[i],
            Y_n=cy[i],
            Z_n=cz[i],
        )
        for i in range(nc)
    ]
    return CoilSet(*coils, NFP=int(nfp), sym=bool(sym), check_intersection=False)


def extract_magnetic_axis_xyz(eq, n_pts_per_fp: int = 32) -> np.ndarray:
    """Extract the full closed 3D magnetic axis curve (nfp * n_pts_per_fp, 3) from a DESC Equilibrium."""
    from desc.grid import LinearGrid

    nfp = int(eq.NFP)
    n_fp = max(int(n_pts_per_fp), 16)
    zeta_fp = np.linspace(0.0, 2.0 * np.pi / float(nfp), n_fp, endpoint=False)
    grid = LinearGrid(rho=np.array([0.0]), theta=np.array([0.0]), zeta=zeta_fp, NFP=nfp, sym=False)
    dat = eq.compute(["R", "phi", "Z"], grid=grid)
    R = np.asarray(dat["R"], dtype=np.float64)
    phi = np.asarray(dat["phi"], dtype=np.float64)
    Z = np.asarray(dat["Z"], dtype=np.float64)
    pts_fp = np.stack([R * np.cos(phi), R * np.sin(phi), Z], axis=-1)
    blocks = []
    for k in range(nfp):
        ang = 2.0 * math.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_rot = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        blocks.append(pts_fp @ R_rot.T)
    return np.concatenate(blocks, axis=0)


def evaluate_coilset_desc_full(
    eq,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    reqs: np.ndarray | None = None,
    nfp: int | None = None,
    sym: bool = True,
    surf_m: int = 80,
    surf_n: int = 80,
    coil_n: int = 200,
    check_linking: bool = True,
    axis_curve: np.ndarray | None = None,
) -> dict[str, Any]:
    """Comprehensive DESC LinearGrid(80,80) + Gauss linking + PCA planarity evaluation.

    Computes:
      - Exact upstream CoilStellaration metrics (cc, cp, cv, max |B.n|/|B|, RMS |B.n|/|B|,
        mean |B|, soft feasibility score S, strict pass, soft0.9 pass)
      - Exact Gauss linking gates (|Lk(coil_i, axis)|==1, Lk(coil_i, coil_j)==0)
      - Optimal 3D tilted PCA plane non-planarity (sigma3/a, dperp_max/a, L/a, torsion, min_spd_rat)
      - Current balance ratio (max|I|/mean|I|, alternating current flag)
    """
    from coilstellaration import metrics_utils_v2, types
    from coilstellaration.benchmark import scoring, scoring_types

    # Expand upstream LRU cache so heterogeneous (nfp, nc, M, N) suites don't thrash XLA compilation
    if getattr(metrics_utils_v2, "_EVALUATOR_CACHE_MAX", 8) < 64:
        metrics_utils_v2._EVALUATOR_CACHE_MAX = 64

    nfp_use = int(eq.NFP if nfp is None else nfp)
    cs = build_desc_coilset(cx, cy, cz, currents, nfp=nfp_use, sym=sym)
    m = metrics_utils_v2.evaluate_coilset_metrics(
        eq=eq, coilset=cs, surf_eval_m=surf_m, surf_eval_n=surf_n, coil_eval_n=coil_n
    )

    a = float(np.asarray(m.minor_radius))
    cc_val = float(np.min(np.asarray(m.normalized_coil_to_coil_min_distances, dtype=np.float64)))
    cp_val = float(np.min(np.asarray(m.normalized_coil_to_plasma_min_distances, dtype=np.float64)))
    cv_val = float(np.max(np.abs(np.asarray(m.coil_curvatures, dtype=np.float64))) * a)
    nfe_arr = np.abs(np.asarray(m.normalized_field_error, dtype=np.float64))
    fe_max = float(np.max(nfe_arr))
    bn_rms = float(np.sqrt(np.mean(nfe_arr**2)))
    mean_B = float(abs(m.on_axis_average_magnetic_field)) if m.on_axis_average_magnetic_field is not None else 0.0

    # Planarity & curve geometry
    pts_u, d1_u, d2_u, d3_u = eval_fourier_coils(cx, cy, cz, n_pts=128)
    plan = coil_planarity_metrics(pts_u, minor_radius=a, d1=d1_u, d2=d2_u, d3=d3_u)

    # Current balance diagnostics
    cur_arr = np.asarray(currents, dtype=np.float64)
    cur_abs = np.abs(cur_arr)
    cur_balance = float(cur_abs.max() / max(cur_abs.mean(), 1e-12))
    cur_alternating = bool((cur_arr.min() < 0.0) and (cur_arr.max() > 0.0))

    # Exact Gauss linking gates
    linking = None
    if check_linking:
        ax_xyz = axis_curve if axis_curve is not None else extract_magnetic_axis_xyz(eq)
        pts_lk, _, _, _ = eval_fourier_coils(cx, cy, cz, n_pts=64)
        linking = check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nfp_use, sym=sym)

    out: dict[str, Any] = {
        "minor_radius": a,
        "min_normalized_coil_to_coil_distance": cc_val,
        "min_normalized_coil_to_plasma_distance": cp_val,
        "max_normalized_coil_curvature": cv_val,
        "max_normalized_field_error": fe_max,
        "bn_max_direct": fe_max,
        "bn_rms": bn_rms,
        "mean_B_tesla": mean_B,
        "current_balance_ratio": cur_balance,
        "currents_alternating": cur_alternating,
        "planarity": plan,
        "linking": linking,
    }

    if reqs is not None:
        req_arr = np.asarray(reqs, dtype=np.float64)
        achieved_obj = types.RequirementMetrics(
            min_normalized_coil_to_coil_distance=cc_val,
            min_normalized_coil_to_plasma_distance=cp_val,
            max_normalized_coil_curvature=cv_val,
            max_normalized_field_error=fe_max,
            n_coils_per_half_period=int(cx.shape[0]),
        )
        target_obj = types.RequirementMetrics(
            min_normalized_coil_to_coil_distance=float(req_arr[0]),
            min_normalized_coil_to_plasma_distance=float(req_arr[1]),
            max_normalized_coil_curvature=float(req_arr[2]),
            max_normalized_field_error=float(req_arr[3]),
            n_coils_per_half_period=int(cx.shape[0]),
        )
        sc = scoring.score_instance(
            boundary_id="eval",
            achieved=achieved_obj,
            target=target_obj,
            settings=scoring_types.ScoringSettings(),
        )
        out["score"] = float(sc.aggregate)
        out["strict"] = bool(sc.metric_scores.strictly_feasible)
        out["soft09"] = bool(sc.aggregate >= 0.9)
        out["violations"] = {
            "cc": float(sc.metric_scores.violations["min_normalized_coil_to_coil_distance"]),
            "cp": float(sc.metric_scores.violations["min_normalized_coil_to_plasma_distance"]),
            "cv": float(sc.metric_scores.violations["max_normalized_coil_curvature"]),
            "fe": float(sc.metric_scores.violations["max_normalized_field_error"]),
        }
        # Physical validity combines strict feasibility + linking + anti-cusp + non-degenerate B
        phys_ok = (
            out["strict"]
            and plan["min_spd_rat"] >= 0.18
            and mean_B > 1e-3
            and (linking["linking_passed"] if linking is not None else True)
        )
        out["physically_valid_strict"] = bool(phys_ok)
    return out


def verify_poincare_desc(
    eq,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    n_surfaces: int = 4,
    n_transits: int = 30,
    out_json: str | Path | None = None,
) -> dict[str, Any]:
    """DESC field-line / Poincare verification hook for headline planar discoveries.

    Traces field lines starting on `n_surfaces` radial positions along the outboard midplane
    from axis to boundary (`rho = 0.25 .. 0.95`), checking whether field lines stay confined
    inside the plasma boundary over `n_transits` field periods and reporting radial excursion.
    """
    from desc.grid import LinearGrid
    from desc.magnetic_fields import field_line_integrate

    nfp = int(eq.NFP)
    cs = build_desc_coilset(cx, cy, cz, currents, nfp=nfp, sym=bool(eq.sym))
    rhos = np.linspace(0.25, 0.95, n_surfaces)
    g0 = LinearGrid(rho=rhos, theta=np.array([0.0]), zeta=np.array([0.0]), NFP=nfp, sym=False)
    d0 = eq.compute(["R", "Z"], grid=g0)
    r0 = np.asarray(d0["R"], dtype=np.float64)
    z0 = np.asarray(d0["Z"], dtype=np.float64)
    phis = np.linspace(0.0, 2.0 * np.pi * n_transits / float(nfp), n_transits + 1)

    # Boundary cross-section at phi=0 for confinement check
    gb = LinearGrid(rho=np.array([1.0]), M=64, zeta=np.array([0.0]), NFP=nfp, sym=False)
    db = eq.compute(["R", "Z"], grid=gb)
    Rb = np.asarray(db["R"], dtype=np.float64)
    Zb = np.asarray(db["Z"], dtype=np.float64)
    R_min, R_max = float(Rb.min()), float(Rb.max())
    Z_min, Z_max = float(Zb.min()), float(Zb.max())

    r_tr, z_tr = field_line_integrate(
        r0, z0, phis, field=cs, source_grid=LinearGrid(N=128), max_steps=4000
    )
    r_tr = np.asarray(r_tr, dtype=np.float64)  # (n_phis, n_surfaces)
    z_tr = np.asarray(z_tr, dtype=np.float64)

    confined = []
    for j in range(n_surfaces):
        rj, zj = r_tr[:, j], z_tr[:, j]
        ok = bool(
            np.all(np.isfinite(rj))
            and np.all(np.isfinite(zj))
            and rj.min() >= R_min - 0.15 * (R_max - R_min)
            and rj.max() <= R_max + 0.15 * (R_max - R_min)
            and zj.min() >= Z_min - 0.15 * (Z_max - Z_min)
            and zj.max() <= Z_max + 0.15 * (Z_max - Z_min)
        )
        confined.append(ok)

    res = {
        "n_surfaces": int(n_surfaces),
        "n_transits": int(n_transits),
        "rhos": [float(x) for x in rhos],
        "confined_per_surface": confined,
        "confined_fraction": float(np.mean(confined)),
        "boundary_box_phi0": {"R_min": R_min, "R_max": R_max, "Z_min": Z_min, "Z_max": Z_max},
    }
    if out_json is not None:
        Path(out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


# =============================================================================
# 3. Suite Serialization & Sanity Gates
# =============================================================================


@dataclass
class BenchmarkInstance:
    """Generic boundary + requirements (+ optional reference coils) for OOD / Planar-QI suites."""

    instance_id: str
    category: str  # e.g. 'qa_qh', 'unseen_topology', 'high_order', 'extreme_geom', 'planar_qi'
    source: str    # e.g. 'desc_builtin', 'quasr', 'coilstellaration_eval'
    nfp: int
    ncoils: int
    sym: bool
    r_cos: np.ndarray  # (M+1, 2N+1) arbitrary resolution, NOT truncated to (5,9)!
    z_sin: np.ndarray  # (M+1, 2N+1)
    reqs: np.ndarray   # (4,) [req_cc, req_cp, req_cv, req_fe]
    minor_radius: float
    ref_cx: np.ndarray | None = None
    ref_cy: np.ndarray | None = None
    ref_cz: np.ndarray | None = None
    ref_currents: np.ndarray | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def save_suite_npz(path: str | Path, instances: list[BenchmarkInstance], metadata: dict[str, Any]) -> None:
    """Save a heterogeneous-resolution benchmark suite cleanly into a single compressed .npz."""
    arrays: dict[str, Any] = {
        "__metadata_json__": np.array(json.dumps(metadata)),
        "__n_instances__": np.array(len(instances), dtype=np.int32),
    }
    index = []
    for idx, inst in enumerate(instances):
        p = f"inst_{idx:03d}"
        arrays[f"{p}_r_cos"] = np.asarray(inst.r_cos, dtype=np.float64)
        arrays[f"{p}_z_sin"] = np.asarray(inst.z_sin, dtype=np.float64)
        arrays[f"{p}_reqs"] = np.asarray(inst.reqs, dtype=np.float64)
        has_ref = inst.ref_cx is not None
        if has_ref:
            arrays[f"{p}_ref_cx"] = np.asarray(inst.ref_cx, dtype=np.float64)
            arrays[f"{p}_ref_cy"] = np.asarray(inst.ref_cy, dtype=np.float64)
            arrays[f"{p}_ref_cz"] = np.asarray(inst.ref_cz, dtype=np.float64)
            arrays[f"{p}_ref_currents"] = np.asarray(inst.ref_currents, dtype=np.float64)
        index.append(
            {
                "idx": idx,
                "instance_id": inst.instance_id,
                "category": inst.category,
                "source": inst.source,
                "nfp": int(inst.nfp),
                "ncoils": int(inst.ncoils),
                "sym": bool(inst.sym),
                "minor_radius": float(inst.minor_radius),
                "has_ref": bool(has_ref),
                "meta": inst.meta,
            }
        )
    arrays["__index_json__"] = np.array(json.dumps(index))
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)


def load_suite_npz(path: str | Path) -> tuple[list[BenchmarkInstance], dict[str, Any]]:
    """Load a frozen benchmark suite (.npz) preserving exact arbitrary (M, N) mode shapes."""
    d = np.load(path, allow_pickle=False)
    metadata = json.loads(str(d["__metadata_json__"]))
    index = json.loads(str(d["__index_json__"]))
    instances: list[BenchmarkInstance] = []
    for rec in index:
        p = f"inst_{rec['idx']:03d}"
        has_ref = bool(rec["has_ref"])
        instances.append(
            BenchmarkInstance(
                instance_id=rec["instance_id"],
                category=rec["category"],
                source=rec["source"],
                nfp=int(rec["nfp"]),
                ncoils=int(rec["ncoils"]),
                sym=bool(rec["sym"]),
                r_cos=np.array(d[f"{p}_r_cos"], dtype=np.float64),
                z_sin=np.array(d[f"{p}_z_sin"], dtype=np.float64),
                reqs=np.array(d[f"{p}_reqs"], dtype=np.float64),
                minor_radius=float(rec["minor_radius"]),
                ref_cx=np.array(d[f"{p}_ref_cx"], dtype=np.float64) if has_ref else None,
                ref_cy=np.array(d[f"{p}_ref_cy"], dtype=np.float64) if has_ref else None,
                ref_cz=np.array(d[f"{p}_ref_cz"], dtype=np.float64) if has_ref else None,
                ref_currents=np.array(d[f"{p}_ref_currents"], dtype=np.float64) if has_ref else None,
                meta=rec.get("meta", {}),
            )
        )
    return instances, metadata


# =============================================================================
# 4. Classical & Analytical Initializers (Honest Baselines — NO Strawmen)
# =============================================================================


def circular_offset_init(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    ncoils: int,
    req_cp: float,
    minor_radius: float,
    coil_order: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean analytic circular-offset modular coil initializer in DESC FourierXYZ layout.

    Computes the actual plasma cross-section centroid and maximum radial extent at each
    coil's toroidal angle `phi_i` so every circular coil strictly encloses elongated /
    bean-shaped cross-sections with `d_cp >= req_cp * a` and valid linking at step 0.
    """
    M_max, N_tot = r_cos.shape
    N_max = (N_tot - 1) // 2
    R0 = float(abs(r_cos[0, N_max]))
    a = max(float(minor_radius), 1e-4)
    # Place coils uniformly in half-period [0, pi/nfp]
    phis = (np.arange(ncoils, dtype=np.float64) + 0.5) * (np.pi / (float(nfp) * float(ncoils)))
    th = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    m_vals = np.arange(M_max, dtype=np.float64)[:, None]
    n_vals = np.arange(-N_max, N_max + 1, dtype=np.float64)[None, :]

    n_modes = 2 * coil_order + 1
    cx = np.zeros((ncoils, n_modes), dtype=np.float64)
    cy = np.zeros((ncoils, n_modes), dtype=np.float64)
    cz = np.zeros((ncoils, n_modes), dtype=np.float64)
    c_dc = coil_order
    c_c1 = coil_order + 1
    c_s1 = coil_order - 1
    clearance = max(1.15 * float(req_cp) * a, 0.35 * a)

    for i in range(ncoils):
        phi = float(phis[i])
        # Evaluate boundary cross-section R(theta, phi), Z(theta, phi)
        ang = m_vals[None, :, :] * th[:, None, None] - n_vals[None, :, :] * (float(nfp) * phi)
        R_th = np.sum(r_cos[None, :, :] * np.cos(ang), axis=(1, 2))
        Z_th = np.sum(z_sin[None, :, :] * np.sin(ang), axis=(1, 2))
        R_c = 0.5 * (float(R_th.min()) + float(R_th.max()))
        Z_c = 0.5 * (float(Z_th.min()) + float(Z_th.max()))
        r_plasma_max = float(np.max(np.sqrt((R_th - R_c) ** 2 + (Z_th - Z_c) ** 2)))
        r_coil = r_plasma_max + clearance
        # Keep inboard leg safely clear of origin R=0 (avoid crossing z-axis on ultra-compact A<3.5!)
        if R_c - r_coil < 0.12 * R0:
            shift_out = 0.12 * R0 - (R_c - r_coil)
            R_c += 0.5 * shift_out
            r_coil = max(r_plasma_max + 0.5 * clearance, R_c - 0.12 * R0)

        cp, sp = math.cos(phi), math.sin(phi)
        cx[i, c_dc] = R_c * cp
        cy[i, c_dc] = R_c * sp
        cz[i, c_dc] = Z_c
        cx[i, c_c1] = r_coil * cp
        cy[i, c_c1] = r_coil * sp
        cz[i, c_s1] = r_coil

    mu0 = 4.0e-7 * math.pi
    I_coil = (2.0 * math.pi * R0) / (mu0 * 2.0 * float(nfp) * float(ncoils))
    currents = np.full((ncoils,), I_coil, dtype=np.float64)
    return cx, cy, cz, currents


def _eval_surface_grid_and_normals(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    n_th: int,
    n_ze: int,
    half_period: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact surface points r(th, ze), unit outward normals n_hat, tangents, and area weights."""
    M_max, N_tot = r_cos.shape
    N_max = (N_tot - 1) // 2
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=False)
    if half_period:
        ze = (np.arange(n_ze, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * float(n_ze)))
        dze = math.pi / (float(nfp) * float(n_ze))
    else:
        ze = np.linspace(0.0, 2.0 * math.pi / float(nfp), n_ze, endpoint=False)
        dze = (2.0 * math.pi / float(nfp)) / float(n_ze)
    dth = (2.0 * math.pi) / float(n_th)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")  # (n_th, n_ze)
    m_v = np.arange(M_max, dtype=np.float64)[:, None]
    n_v = np.arange(-N_max, N_max + 1, dtype=np.float64)[None, :]
    ang = m_v[None, None, :, :] * TH[:, :, None, None] - n_v[None, None, :, :] * (float(nfp) * ZE[:, :, None, None])
    c_ang = np.cos(ang)
    s_ang = np.sin(ang)

    R = np.sum(r_cos[None, None, :, :] * c_ang, axis=(2, 3))
    Z = np.sum(z_sin[None, None, :, :] * s_ang, axis=(2, 3))
    dR_th = np.sum((-m_v * r_cos)[None, None, :, :] * s_ang, axis=(2, 3))
    dR_ze = np.sum((n_v * float(nfp) * r_cos)[None, None, :, :] * s_ang, axis=(2, 3))
    dZ_th = np.sum((m_v * z_sin)[None, None, :, :] * c_ang, axis=(2, 3))
    dZ_ze = np.sum((-n_v * float(nfp) * z_sin)[None, None, :, :] * c_ang, axis=(2, 3))

    cze, sze = np.cos(ZE), np.sin(ZE)
    xyz = np.stack([R * cze, R * sze, Z], axis=-1)
    r_th = np.stack([dR_th * cze, dR_th * sze, dZ_th], axis=-1)
    r_ze = np.stack([dR_ze * cze - R * sze, dR_ze * sze + R * cze, dZ_ze], axis=-1)
    # Outward normal: check sign via dot with (R - R0, Z) so it ALWAYS points outward regardless of handedness!
    n_vec = np.cross(r_th, r_ze)
    n_norm = np.linalg.norm(n_vec, axis=-1, keepdims=True)
    n_hat = n_vec / np.maximum(n_norm, 1e-12)
    R0_approx = float(abs(r_cos[0, N_max]))
    out_ref = np.stack([(R - R0_approx) * cze, (R - R0_approx) * sze, Z], axis=-1)
    if float(np.mean(np.sum(n_hat * out_ref, axis=-1))) < 0.0:
        n_hat = -n_hat
    dA = n_norm[..., 0] * dth * dze
    return xyz, n_hat, r_th, r_ze, dA


def regcoil_lambda_sweep_init(
    eq,
    ncoils: int,
    reqs: np.ndarray,
    coil_order: int = 7,
    lambdas: tuple[float, ...] = (1e-20, 1e-18, 1e-17, 1e-16, 1e-15, 1e-14, 1e-13, 1e-12),
    offset_mult: float = 1.30,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Fair 8-point lambda-swept classical REGCOIL initializer (exact Landreman 2017 linear PDE).

    Constructs a smooth Fourier-filtered constant-offset winding surface at distance matched to
    `req_cp * a * offset_mult` (falling back to tighter offsets on compact equilibria if needed),
    assembles the exact Landreman (2017, Nuclear Fusion 57, 046003) Biot-Savart normal-field
    matrix A_BS and surface-current-density regularization matrix R_K for stellarator-symmetric
    single-valued potential Phi_sv(th, ze) = sum Phi_mn sin(m*th - n*NFP*ze) (M_Phi=5, N_Phi=5),
    solves (A_BS^T W_s A_BS + lam * A_K^T W_w A_K) Phi = -(A_BS^T W_s b0 + lam * A_K^T W_w k0)
    across all 8 regularization weights `lambdas`, cuts `ncoils` modular filaments per half-period
    along exact contours of Phi, filters unlinked windowpane cuts via exact Gauss linking, and
    picks the best lambda by surface field error & coil curvature (no strawman single-lambda).
    """
    from constellaration.geometry import surface_utils_desc

    t0 = time.perf_counter()
    nfp = int(eq.NFP)
    sym = bool(eq.sym)
    sm = surface_utils_desc.from_desc_fourier_rz_toroidal_surface(eq.surface)
    r_cos = np.asarray(sm.r_cos, dtype=np.float64)
    z_sin = np.asarray(sm.z_sin, dtype=np.float64)
    a = abs(float(np.asarray(eq.compute("a")["a"])))
    R0 = abs(float(np.asarray(eq.surface.compute("R0")["R0"])))
    req_cc, req_cp, req_cv, req_fe = [float(x) for x in reqs]
    ax_xyz = extract_magnetic_axis_xyz(eq, n_pts_per_fp=24)

    # Offset candidates matched to req_cp (capped safely on compact low-aspect shapes so winding surface never folds)
    max_safe_offset = max(0.35 * a, min(2.4 * a, 0.48 * max(R0 - a, a)))
    off_primary = min(max(req_cp * a * offset_mult, 0.25 * a), max_safe_offset)
    offset_candidates = [off_primary]
    if off_primary > 0.65 * a:
        offset_candidates.append(0.65 * a)
    if 0.38 * a not in offset_candidates:
        offset_candidates.append(0.38 * a)

    # Plasma evaluation grid on half-period [0, pi/nfp]
    n_th_s, n_ze_s = 18, 12
    xyz_s_g, n_s_g, _, _, dA_s_g = _eval_surface_grid_and_normals(r_cos, z_sin, nfp, n_th_s, n_ze_s, half_period=True)
    xyz_s = xyz_s_g.reshape(-1, 3)   # (Ns, 3)
    n_s = n_s_g.reshape(-1, 3)       # (Ns, 3)
    w_s = dA_s_g.reshape(-1)         # (Ns,)
    w_s = w_s / max(float(np.sum(w_s)), 1e-12)

    # Winding surface grid over 1 full field period [0, 2*pi/nfp)
    n_th_w, n_ze_w = 24, 24
    xyz_p_w, n_p_w, _, _, _ = _eval_surface_grid_and_normals(r_cos, z_sin, nfp, n_th_w, n_ze_w, half_period=False)
    th_w = np.linspace(0.0, 2.0 * math.pi, n_th_w, endpoint=False)
    ze_w = np.linspace(0.0, 2.0 * math.pi / float(nfp), n_ze_w, endpoint=False)
    dth_w = (2.0 * math.pi) / float(n_th_w)
    dze_w = (2.0 * math.pi / float(nfp)) / float(n_ze_w)
    TH_W, ZE_W = np.meshgrid(th_w, ze_w, indexing="ij")

    # Build (m, n) mode list for stellarator-symmetric single-valued potential Phi_sv = sum c_k sin(m*th - n*NFP*ze)
    M_phi, N_phi = 5, 5
    mn_modes = []
    for m in range(0, M_phi + 1):
        for n in range(-N_phi, N_phi + 1):
            if m == 0 and n <= 0:
                continue
            mn_modes.append((m, n))
    K_modes = len(mn_modes)
    m_arr = np.array([mn[0] for mn in mn_modes], dtype=np.float64)
    n_arr = np.array([mn[1] for mn in mn_modes], dtype=np.float64)
    # Precompute dPhi_k/dth and dPhi_k/dze on winding grid (n_th_w*n_ze_w, K)
    ang_w = m_arr[None, :] * TH_W.reshape(-1, 1) - (n_arr * float(nfp))[None, :] * ZE_W.reshape(-1, 1)
    cos_w = np.cos(ang_w)
    dphi_dth = cos_w * m_arr[None, :]                 # (Nw, K)
    dphi_dze = cos_w * (-n_arr * float(nfp))[None, :] # (Nw, K)

    # Precompute rotational symmetry matrices across all nfp periods (for full-torus Biot-Savart)
    R_rot = np.zeros((nfp, 3, 3), dtype=np.float64)
    for k in range(nfp):
        ang = 2.0 * math.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_rot[k] = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    # Full stellarator symmetry transforms for fast filament scoring
    R_sym_list, s_sym_list = [], []
    for k in range(nfp):
        ang = 2.0 * math.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_sym_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64))
        s_sym_list.append(1.0)
        if sym:
            R_sym_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64))
            s_sym_list.append(-1.0)
    R_sym_np = np.stack(R_sym_list, axis=0)
    s_sym_np = np.array(s_sym_list, dtype=np.float64)

    mu0 = 4.0e-7 * math.pi
    G_net = 2.0 * math.pi * R0 / mu0  # Net poloidal current for B0 ~ 1 T
    # Secular potential Phi_sec(ze) = (G_net / (2*pi)) * ze  => dPhi_sec/dze = G_net / (2*pi)
    dphi0_dze = G_net / (2.0 * math.pi)
    # 2D spectral derivative wavenumbers on (n_th_w, n_ze_w)
    k_th = np.fft.fftfreq(n_th_w, d=1.0 / n_th_w)
    k_ze = np.fft.fftfreq(n_ze_w, d=1.0 / n_ze_w) * float(nfp)
    # Smooth low-pass filter mask in (R, Z) to keep constant-offset winding surface smooth (<= M=6, N=6)
    lp_mask = (np.abs(k_th)[:, None] <= 6.0) & (np.abs(np.fft.fftfreq(n_ze_w, d=1.0 / n_ze_w))[None, :] <= 6.0)

    # Fine contour-cutting grid over 1 field period (n_th_c, n_ze_c)
    n_th_c, n_ze_c = 64, 96
    th_c = np.linspace(0.0, 2.0 * math.pi, n_th_c, endpoint=False)
    ze_c = np.linspace(0.0, 2.0 * math.pi / float(nfp), n_ze_c, endpoint=False)
    TH_C, ZE_C = np.meshgrid(th_c, ze_c, indexing="ij")
    ang_c = m_arr[None, :] * TH_C.reshape(-1, 1) - (n_arr * float(nfp))[None, :] * ZE_C.reshape(-1, 1)
    sin_c = np.sin(ang_c).reshape(n_th_c, n_ze_c, K_modes)

    best_key = (9, 1e9, 1e9)
    best_tuple = None
    best_lam = float(lambdas[0])
    best_offset = off_primary
    n_valid_cuts = 0

    for offset in offset_candidates:
        try:
            # 1. Construct smooth Fourier-filtered constant-offset winding surface in cylindrical (R_w, Z_w)
            xyz_w_raw = xyz_p_w + offset * n_p_w
            R_w_raw = np.sqrt(xyz_w_raw[..., 0] ** 2 + xyz_w_raw[..., 1] ** 2)
            Z_w_raw = xyz_w_raw[..., 2]
            # Keep stellarator symmetry & low-pass smooth to M<=6, N<=6
            R_w_fft = np.fft.fft2(R_w_raw) * lp_mask
            Z_w_fft = np.fft.fft2(Z_w_raw) * lp_mask
            R_w = np.real(np.fft.ifft2(R_w_fft))
            Z_w = np.real(np.fft.ifft2(Z_w_fft))
            if float(np.min(R_w)) < 0.08 * R0:
                continue  # Winding surface collapsed to z-axis; try tighter offset!

            # Exact spectral derivatives of winding surface
            dR_w_th = np.real(np.fft.ifft2(1j * k_th[:, None] * R_w_fft))
            dR_w_ze = np.real(np.fft.ifft2(1j * k_ze[None, :] * R_w_fft))
            dZ_w_th = np.real(np.fft.ifft2(1j * k_th[:, None] * Z_w_fft))
            dZ_w_ze = np.real(np.fft.ifft2(1j * k_ze[None, :] * Z_w_fft))

            cze_w, sze_w = np.cos(ZE_W), np.sin(ZE_W)
            r_w = np.stack([R_w * cze_w, R_w * sze_w, Z_w], axis=-1).reshape(-1, 3)  # (Nw, 3)
            rw_th = np.stack([dR_w_th * cze_w, dR_w_th * sze_w, dZ_w_th], axis=-1).reshape(-1, 3)
            rw_ze = np.stack([dR_w_ze * cze_w - R_w * sze_w, dR_w_ze * sze_w + R_w * cze_w, dZ_w_ze], axis=-1).reshape(-1, 3)
            jac_w = np.linalg.norm(np.cross(rw_th, rw_ze), axis=-1)  # (Nw,)
            if float(np.min(jac_w)) < 1e-6 * a * a:
                continue  # Folded winding surface; try tighter offset!

            # 2. Exact Biot-Savart kernel from 1 period of winding surface (summed over all nfp rotations) to plasma normals!
            #    G_mat[s, w, :] = (mu0 / 4pi) * sum_p R_p^T ((x_s - R_p r_w) x n_s) / |x_s - R_p r_w|^3
            #    Wait: B(x_s) . n_s = (mu0/4pi) sum_p sum_w ((R_p (K_w dA_w)) x (x_s - R_p r_w)) . n_s / |d|^3
            #          = (mu0/4pi) sum_w (K_w dA_w) . [sum_p R_p^T ((x_s - R_p r_w) x n_s) / |d|^3] !
            #    (Triple product identity (a x b) . c = a . (b x c) + orthogonality of R_p!)
            Nw = r_w.shape[0]
            Ns = xyz_s.shape[0]
            G_vec = np.zeros((Ns, Nw, 3), dtype=np.float64)
            for p in range(nfp):
                Rp = R_rot[p]
                rw_p = r_w @ Rp.T  # (Nw, 3)
                diff = xyz_s[:, None, :] - rw_p[None, :, :]  # (Ns, Nw, 3)
                r2 = np.sum(diff * diff, axis=-1, keepdims=True) + 1e-12
                inv_r3 = r2 ** (-1.5)
                # (diff x n_s) rotated back by Rp^T
                cross_dn = np.cross(diff, n_s[:, None, :]) * inv_r3  # (Ns, Nw, 3)
                G_vec += np.einsum("ij,swi->swj", Rp, cross_dn)  # Rp^T @ v = sum_i Rp[i,j] v[i]
            G_vec *= 1e-7 * dth_w * dze_w  # (Ns, Nw, 3)

            # Project G_vec onto rw_ze and rw_th (since K dA = (dPhi/dth * rw_ze - dPhi/dze * rw_th) dth dze)
            G_ze = np.sum(G_vec * rw_ze[None, :, :], axis=-1)  # (Ns, Nw)
            G_th = np.sum(G_vec * rw_th[None, :, :], axis=-1)  # (Ns, Nw)

            # Secular RHS b0 (from dPhi_sec/dze = dphi0_dze, dPhi_sec/dth = 0 -> K0 dA = -dphi0_dze * rw_th dth dze)
            b0 = -(G_th @ np.full((Nw,), dphi0_dze, dtype=np.float64))  # (Ns,)
            # Linear Biot-Savart matrix A_BS (Ns, K)
            A_BS = G_ze @ dphi_dth - G_th @ dphi_dze

            # 3. Exact L2 surface-current regularization matrix int |K|^2 dA_w = sum_w |K dA_w|^2 / (jac_w * dth dze)
            #    Using inner products of rw_ze, rw_th weighted by inv_jac = dth_w * dze_w / jac_w
            inv_j = (dth_w * dze_w) / np.maximum(jac_w, 1e-10)  # (Nw,)
            g_zz = np.sum(rw_ze * rw_ze, axis=-1) * inv_j
            g_tt = np.sum(rw_th * rw_th, axis=-1) * inv_j
            g_zt = np.sum(rw_ze * rw_th, axis=-1) * inv_j
            # K_k = dphi_dth[:, k] * rw_ze - dphi_dze[:, k] * rw_th
            # K_0 = -dphi0_dze * rw_th
            # H_K = int K_i . K_j dA_w (K, K) and g_K = int K_i . K_0 dA_w (K,)
            H_K = (
                (dphi_dth.T * g_zz[None, :]) @ dphi_dth
                + (dphi_dze.T * g_tt[None, :]) @ dphi_dze
                - (dphi_dth.T * g_zt[None, :]) @ dphi_dze
                - (dphi_dze.T * g_zt[None, :]) @ dphi_dth
            ) * float(nfp)
            g_K = (
                -(dphi_dth.T @ (g_zt * dphi0_dze))
                + (dphi_dze.T @ (g_tt * dphi0_dze))
            ) * float(nfp)

            # Weighted normal-field Gram matrix (area-weighted on plasma surface)
            area_tot_s = float(np.sum(dA_s_g)) * (2.0 * float(nfp))
            ws_a = w_s * area_tot_s
            H_B = (A_BS.T * ws_a[None, :]) @ A_BS
            g_B = A_BS.T @ (ws_a * b0)

            # Interpolate smooth winding surface (R_w, Z_w) onto fine contour grid (n_th_c, n_ze_c) via 2D FFT zero-pad
            def _upsample_2d(fft_src: np.ndarray, m_out: int, n_out: int) -> np.ndarray:
                ms, ns = fft_src.shape
                out_f = np.zeros((m_out, n_out), dtype=np.complex128)
                mh, nh = ms // 2, ns // 2
                out_f[:mh, :nh] = fft_src[:mh, :nh]
                out_f[-mh:, :nh] = fft_src[-mh:, :nh]
                out_f[:mh, -nh:] = fft_src[:mh, -nh:]
                out_f[-mh:, -nh:] = fft_src[-mh:, -nh:]
                return np.real(np.fft.ifft2(out_f)) * (float(m_out * n_out) / float(ms * ns))

            R_wc = _upsample_2d(R_w_fft, n_th_c, n_ze_c)
            Z_wc = _upsample_2d(Z_w_fft, n_th_c, n_ze_c)

            # 4. Solve exact 8-lambda sweep & cut ncoils modular filaments per half-period!
            I_coil = G_net / (2.0 * float(nfp) * float(ncoils))
            phi_targets = [(j + 0.5) * (G_net / (2.0 * float(nfp) * float(ncoils))) for j in range(ncoils)]
            ze_ext = np.concatenate([ze_c - 2.0 * math.pi / nfp, ze_c, ze_c + 2.0 * math.pi / nfp])
            R_ext = np.concatenate([R_wc, R_wc, R_wc], axis=1)
            Z_ext = np.concatenate([Z_wc, Z_wc, Z_wc], axis=1)
            sec_ext = dphi0_dze * ze_ext[None, :]  # (1, 3*n_ze_c)
            k_1d = np.arange(1, coil_order + 1, dtype=np.float64)

            for lam in lambdas:
                try:
                    H_tot = H_B + float(lam) * H_K + 1e-24 * np.eye(K_modes)
                    rhs = -(g_B + float(lam) * g_K)
                    c_phi = np.linalg.solve(H_tot, rhs)
                    if not np.all(np.isfinite(c_phi)):
                        continue
                    phi_sv = np.tensordot(sin_c, c_phi, axes=([2], [0]))  # (n_th_c, n_ze_c)
                    phi_tot_ext = sec_ext + np.concatenate([phi_sv, phi_sv, phi_sv], axis=1)  # (n_th_c, 3*n_ze_c)

                    # Extract ncoils modular contours zeta_j(theta) for each theta row
                    cx = np.zeros((ncoils, 2 * coil_order + 1), dtype=np.float64)
                    cy = np.zeros((ncoils, 2 * coil_order + 1), dtype=np.float64)
                    cz = np.zeros((ncoils, 2 * coil_order + 1), dtype=np.float64)
                    cut_ok = True
                    for j, p_tgt in enumerate(phi_targets):
                        ze_j = np.zeros(n_th_c, dtype=np.float64)
                        R_j = np.zeros(n_th_c, dtype=np.float64)
                        Z_j = np.zeros(n_th_c, dtype=np.float64)
                        # Expected anchor zeta around (j+0.5)*pi/(nfp*ncoils)
                        z_nom = (j + 0.5) * math.pi / (float(nfp) * float(ncoils))
                        for it in range(n_th_c):
                            row = phi_tot_ext[it] - p_tgt
                            # Find sign crossings nearest z_nom
                            s_ch = np.where((row[:-1] <= 0.0) & (row[1:] > 0.0))[0]
                            if len(s_ch) == 0:
                                cut_ok = False
                                break
                            # Pick crossing closest to previous theta (or z_nom at it==0)
                            z_ref = z_nom if it == 0 else ze_j[it - 1]
                            z_cands = []
                            for idx_c in s_ch:
                                frac = -row[idx_c] / max(row[idx_c + 1] - row[idx_c], 1e-18)
                                z_cands.append(ze_ext[idx_c] + frac * (ze_ext[idx_c + 1] - ze_ext[idx_c]))
                            best_ic = int(np.argmin([abs(zc - z_ref) for zc in z_cands]))
                            idx_c = int(s_ch[best_ic])
                            frac = -row[idx_c] / max(row[idx_c + 1] - row[idx_c], 1e-18)
                            ze_j[it] = ze_ext[idx_c] + frac * (ze_ext[idx_c + 1] - ze_ext[idx_c])
                            R_j[it] = R_ext[it, idx_c] + frac * (R_ext[it, idx_c + 1] - R_ext[it, idx_c])
                            Z_j[it] = Z_ext[it, idx_c] + frac * (Z_ext[it, idx_c + 1] - Z_ext[it, idx_c])
                        if not cut_ok:
                            break
                        xj = R_j * np.cos(ze_j)
                        yj = R_j * np.sin(ze_j)
                        zj = Z_j
                        # Fit DESC FourierXYZ of order `coil_order`
                        for arr_out, vals in ((cx[j], xj), (cy[j], yj), (cz[j], zj)):
                            arr_out[coil_order] = float(np.mean(vals))
                            for k in range(1, coil_order + 1):
                                arr_out[coil_order - k] = 2.0 * float(np.mean(vals * np.sin(k * th_c)))
                                arr_out[coil_order + k] = 2.0 * float(np.mean(vals * np.cos(k * th_c)))
                    if not cut_ok:
                        continue
                    cur = np.full((ncoils,), I_coil, dtype=np.float64)
                    # Verify exact Gauss linking (rejects any saddle / windowpane contour!)
                    pts_u, d1_u, d2_u, _ = eval_fourier_coils(cx, cy, cz, n_pts=48)
                    lk_ok = all(abs(abs(gauss_linking_number(pts_u[i], ax_xyz)) - 1.0) <= 0.1 for i in range(ncoils))
                    if not lk_ok:
                        continue
                    # Fast exact vectorized Biot-Savart scoring
                    dl_u = d1_u * (2.0 * math.pi / 48.0)
                    r_all = np.einsum("sij,cpj->scpi", R_sym_np, pts_u).reshape(-1, 3)
                    dl_all = np.einsum("sij,cpj->scpi", R_sym_np, dl_u)
                    Idl_all = (dl_all * (s_sym_np[:, None] * cur[None, :])[:, :, None, None]).reshape(-1, 3)
                    B_xyz = np.zeros_like(xyz_s)
                    for b0_i in range(0, xyz_s.shape[0], 64):
                        xs_c = xyz_s[b0_i : b0_i + 64]
                        diff = xs_c[:, None, :] - r_all[None, :, :]
                        r2 = np.sum(diff * diff, axis=-1, keepdims=True) + 1e-12
                        B_xyz[b0_i : b0_i + 64] = np.sum(np.cross(Idl_all[None, :, :], diff) * (r2 ** (-1.5)), axis=1)
                    B_mag = np.linalg.norm(B_xyz, axis=-1)
                    fe_max = float(np.max(np.abs(np.sum(B_xyz * n_s, axis=-1)) / np.maximum(B_mag, 1e-12)))
                    spd = np.linalg.norm(d1_u, axis=-1)
                    curv_max = float(np.max(np.linalg.norm(np.cross(d1_u, d2_u), axis=-1) / np.maximum(spd**3, 1e-12)) * a)
                    v_fe = max(0.0, (fe_max - req_fe) / max(req_fe, 1e-6))
                    v_cv = max(0.0, (curv_max - req_cv) / max(req_cv, 1e-6))
                    key = (0, max(v_fe, v_cv), v_fe + 0.5 * v_cv)
                    n_valid_cuts += 1
                    if key < best_key:
                        best_key = key
                        best_tuple = (cx, cy, cz, cur)
                        best_lam = float(lam)
                        best_offset = float(offset)
                except Exception:
                    continue
            if best_tuple is not None:
                break
        except Exception:
            continue

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    if best_tuple is None:
        cx, cy, cz, cur = circular_offset_init(
            r_cos, z_sin, nfp=nfp, ncoils=ncoils, req_cp=req_cp, minor_radius=a, coil_order=coil_order
        )
        return cx, cy, cz, cur, {"init_ms": elapsed_ms, "regcoil_failed": True, "n_valid_cuts": 0}

    cx, cy, cz, cur = best_tuple
    return cx, cy, cz, cur, {
        "init_ms": elapsed_ms,
        "regcoil_failed": False,
        "best_lambda": best_lam,
        "n_valid_cuts": n_valid_cuts,
        "winding_offset_over_a": best_offset / a,
    }


# =============================================================================
# 5. Frozen Downstream Optimizers for Init-Bench (Tier A: JAX LM, Tier B: DESC)
# =============================================================================


def make_frozen_jax_lm_optimizer():
    """Build ONE version-locked, general-boundary JAX LM optimizer for Init-Bench Tier A.

    Works on ANY boundary resolution (M, N), ANY (nfp, ncoils), and ANY coil Fourier order
    because it takes pre-evaluated surface geometry `(xyz_s, n_s, w_s, a)` directly instead
    of assuming a fixed (5,9) Fourier table!
    """
    import jax
    import jax.numpy as jnp

    def build_for_shape(nfp: int, ncoils: int, coil_order: int = 7, sym: bool = True, P_bs: int = 48, P_geom: int = 96):
        # Run normal-equation LM strictly in float64 so J^T J (cond ~ kappa(J)^2) never suffers float32 stall!
        B_bs, dB_bs, _, _ = desc_fourier_basis(P_bs, coil_order)
        B_g, dB_g, d2B_g, _ = desc_fourier_basis(P_geom, coil_order)
        dt_bs = 2.0 * math.pi / P_bs
        B_bs_j = jnp.asarray(B_bs, jnp.float64)
        dB_bs_dt_j = jnp.asarray(dB_bs * dt_bs, jnp.float64)
        B_g_j = jnp.asarray(B_g, jnp.float64)
        dB_g_j = jnp.asarray(dB_g, jnp.float64)
        d2B_g_j = jnp.asarray(d2B_g, jnp.float64)

        # Build exact symmetry matrices (S_tot, 3, 3) and current signs (S_tot,)
        R_list, s_list = [], []
        for k in range(nfp):
            ang = 2.0 * math.pi * k / float(nfp)
            ca, sa = math.cos(ang), math.sin(ang)
            R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float64))
            s_list.append(1.0)
            if sym:
                R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float64))
                s_list.append(-1.0)
        R_sym = jnp.asarray(np.stack(R_list, axis=0), jnp.float64)  # (S, 3, 3)
        s_sym = jnp.asarray(np.array(s_list, np.float64), jnp.float64)  # (S,)
        S_tot = len(R_list)
        n_modes = 2 * coil_order + 1
        n_c_vars = ncoils * 3 * n_modes
        m_k = np.array([abs(i - coil_order) for i in range(n_modes)], dtype=np.float64)
        # Keep THEORY.md Law #3 consistent tangential & spectral stiffness (0.002*k^2 prevents JTJ nullspace stall!)
        spec_w = jnp.asarray(0.002 * (m_k**2), jnp.float64)

        def _eval_res_and_viol(x, xyz_s, n_s, a_val, reqs):
            # x = [coils (nc, 3, n_modes), currents_scaled (nc,)]
            C = x[:n_c_vars].reshape(ncoils, 3, n_modes)
            I = x[n_c_vars:]
            # Biot-Savart on surface
            r_u = jnp.einsum("cdk,pk->cpd", C, B_bs_j)         # (nc, P_bs, 3)
            dl_u = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)    # (nc, P_bs, 3)
            r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_u).reshape(-1, 3)
            dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_u)
            I_all = (s_sym[:, None] * I[None, :])[:, :, None, None]
            Idl_all = (dl_all * I_all).reshape(-1, 3)

            def _B_at_chunk(xs_chunk):
                diff = xs_chunk[:, None, :] - r_all[None, :, :]
                r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
                inv_r3 = r2 ** (-1.5)
                return jnp.sum(jnp.cross(Idl_all[None, :, :], diff) * inv_r3, axis=1)

            B = jax.lax.map(_B_at_chunk, xyz_s.reshape(8, -1, 3)).reshape(-1, 3)
            B_mag = jnp.sqrt(jnp.sum(B * B, axis=-1) + 1e-12)
            bn = jnp.sum(B * n_s, axis=-1) / B_mag  # (N_s,)
            # Active field error targeting 0.85*req_fe with smooth 0.12*bn pull (frozen once already_feas!)
            fe_tgt = 0.85 * reqs[3]
            r_fe = (jnp.maximum(jnp.abs(bn) - fe_tgt, 0.0) * jnp.sign(bn) + 0.12 * bn) / jnp.maximum(reqs[3], 1e-4)
            v_fe = jnp.maximum(jnp.max(jnp.abs(bn)) - 0.96 * reqs[3], 0.0) / jnp.maximum(reqs[3], 1e-4)

            # Geometry on P_geom points
            p_u = jnp.einsum("cdk,pk->cpd", C, B_g_j)   # (nc, P_geom, 3)
            d1 = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
            d2 = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
            spd = jnp.sqrt(jnp.sum(d1 * d1, axis=-1) + 1e-10)  # (nc, P_geom)

            # Curvature (smooth point-wise hinge)
            spd_safe = jnp.maximum(spd, 0.08 * a_val)
            kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1, d2) ** 2, axis=-1) + 1e-12) / (spd_safe**3) * a_val
            r_cv = (jnp.maximum(kappa_a - 0.92 * reqs[2], 0.0) / jnp.maximum(reqs[2], 0.1)).reshape(-1)
            v_cv = jnp.maximum(jnp.max(kappa_a) - 0.98 * reqs[2], 0.0) / jnp.maximum(reqs[2], 0.1)

            # Coil-to-plasma distance against contiguous 3-half-period band around [0, pi/nfp]
            p_flat = p_u.reshape(-1, 3)
            if sym and S_tot >= 4:
                xyz_cp = jnp.concatenate([xyz_s, xyz_s @ R_sym[1].T, xyz_s @ R_sym[3].T], axis=0)
            elif (not sym) and S_tot >= 3:
                xyz_cp = jnp.concatenate([xyz_s, xyz_s @ R_sym[1].T, xyz_s @ R_sym[-1].T], axis=0)
            elif S_tot >= 2:
                xyz_cp = jnp.concatenate([xyz_s, xyz_s @ R_sym[1].T], axis=0)
            else:
                xyz_cp = xyz_s
            d_cp2 = jnp.sum((p_flat[:, None, :] - xyz_cp[None, :, :]) ** 2, axis=-1)
            d_cp = jnp.sqrt(jnp.min(d_cp2, axis=-1) + 1e-10) / a_val  # (nc*P_geom,)
            r_cp = jnp.maximum(1.06 * reqs[1] - d_cp, 0.0) / jnp.maximum(reqs[1], 0.05)
            v_cp = jnp.maximum(1.01 * reqs[1] - jnp.min(d_cp), 0.0) / jnp.maximum(reqs[1], 0.05)

            # Coil-to-coil distance (smooth point-wise hinge)
            p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_u).reshape(S_tot * ncoils, P_geom, 3)
            d_cc_min_list = []
            for ci in range(ncoils):
                other_idx = jnp.asarray([j for j in range(S_tot * ncoils) if j != ci], dtype=jnp.int32)
                others = p_all[other_idx].reshape(-1, 3)
                d2_i = jnp.sum((p_u[ci][:, None, :] - others[None, :, :]) ** 2, axis=-1)
                d_cc_min_list.append(jnp.sqrt(jnp.min(d2_i, axis=-1) + 1e-10) / a_val)
            d_cc = jnp.concatenate(d_cc_min_list, axis=0)
            r_cc = jnp.maximum(1.06 * reqs[0] - d_cc, 0.0) / jnp.maximum(reqs[0], 0.05)
            v_cc = jnp.maximum(1.01 * reqs[0] - jnp.min(d_cc), 0.0) / jnp.maximum(reqs[0], 0.05)

            # THEORY.md Law #3 consistent tangential stiffness (0.8 / sqrt(N)) + anti-cusp + spectral damping
            spd_mean = jnp.mean(spd, axis=-1, keepdims=True)
            spd_rat = spd / (spd_mean + 1e-6)
            r_arc = 0.8 * (spd - spd_mean) / (spd_mean + 1e-6)
            r_cusp = jnp.maximum(0.35 - spd_rat, 0.0).reshape(-1)
            r_spec = (C * spec_w[None, None, :]).reshape(-1) / a_val
            r_igauge = (jnp.mean(jnp.abs(I)) - 1.0)[None] * 0.5

            res_vec = jnp.concatenate(
                [
                    r_fe * (3.5 / math.sqrt(float(xyz_s.shape[0]))),
                    r_cp * (18.0 / math.sqrt(float(ncoils * P_geom))),
                    r_cc * (18.0 / math.sqrt(float(ncoils * P_geom))),
                    r_cv * (8.0 / math.sqrt(float(ncoils * P_geom))),
                    r_cusp * (4.0 / math.sqrt(float(ncoils * P_geom))),
                    r_arc.reshape(-1) * (0.8 / math.sqrt(float(ncoils * P_geom))),
                    r_spec,
                    r_igauge,
                ]
            )
            max_viol = jnp.maximum(jnp.maximum(v_fe, v_cv), jnp.maximum(v_cp, v_cc))
            return res_vec, max_viol

        def residuals(x, xyz_s, n_s, a_val, reqs):
            res_vec, _ = _eval_res_and_viol(x, xyz_s, n_s, a_val, reqs)
            return res_vec

        jac_fn = jax.jacfwd(residuals)

        @jax.jit
        def lm_step(x, lam, xyz_s, n_s, a_val, reqs):
            r, mv0 = _eval_res_and_viol(x, xyz_s, n_s, a_val, reqs)
            cost0 = 0.5 * jnp.sum(r * r)
            # Standard feasibility-preserving stopping condition: once all 4 target constraints are
            # satisfied with safety margin (mv0 == 0), hold the feasible solution instead of drifting!
            already_feas = mv0 <= 1e-6
            J = jac_fn(x, xyz_s, n_s, a_val, reqs)
            JTJ = J.T @ J
            g = J.T @ r
            diag = jnp.maximum(jnp.diag(JTJ), 1e-6)
            A_mat = JTJ + lam * jnp.diag(diag) + 1e-6 * jnp.eye(x.shape[0], dtype=jnp.float64)
            dx = -jnp.linalg.solve(A_mat, g)
            dx = jnp.where(jnp.isfinite(dx), dx, jnp.zeros_like(dx))
            step_norm = jnp.linalg.norm(dx)
            scale = jnp.minimum(1.0, (0.5 * a_val * math.sqrt(float(ncoils))) / (step_norm + 1e-8))
            x_new = x + scale * dx
            r_new, mv1 = _eval_res_and_viol(x_new, xyz_s, n_s, a_val, reqs)
            cost1 = 0.5 * jnp.sum(r_new * r_new)
            acc = (~already_feas) & jnp.isfinite(cost1) & (cost1 < cost0)
            x_out = jnp.where(acc, x_new, x)
            lam_out = jnp.where(already_feas, lam, jnp.where(acc, jnp.maximum(lam * 0.4, 1e-4), jnp.minimum(lam * 4.0, 1e4)))
            return x_out, lam_out, jnp.where(acc, cost1, cost0)

        compiled_surf_sizes: set[int] = set()

        def run_trajectory(cx0, cy0, cz0, cur0, xyz_s, n_s, a_val, reqs, checkpoints=(0, 5, 15, 40)):
            max_step = max(checkpoints)
            c0 = np.stack([cx0, cy0, cz0], axis=1).astype(np.float64)  # (nc, 3, n_modes)
            cur_scale = max(float(np.mean(np.abs(cur0))), 1e-3)
            x = jnp.concatenate([jnp.asarray(c0.reshape(-1), jnp.float64), jnp.asarray(cur0 / cur_scale, jnp.float64)])
            xyz_j = jnp.asarray(xyz_s, jnp.float64)
            n_j = jnp.asarray(n_s, jnp.float64)
            a_j = jnp.float64(a_val)
            req_j = jnp.asarray(reqs, jnp.float64)
            lam = jnp.float64(1e-1)

            # Warm up XLA compilation once per (topology, n_surf) OUTSIDE the timer so all
            # initializers (circular_offset, regcoil_sweep, neural) get fair warm step timings!
            n_surf = int(xyz_s.shape[0])
            if n_surf not in compiled_surf_sizes:
                w_x, _, _ = lm_step(x, lam, xyz_j, n_j, a_j, req_j)
                w_x.block_until_ready()
                compiled_surf_sizes.add(n_surf)

            snaps = {}
            t_start = time.perf_counter()
            if 0 in checkpoints:
                snaps[0] = (cx0.copy(), cy0.copy(), cz0.copy(), cur0.copy(), 0.0)
            for s in range(1, max_step + 1):
                x, lam, _ = lm_step(x, lam, xyz_j, n_j, a_j, req_j)
                if s in checkpoints:
                    x.block_until_ready()
                    dt_ms = (time.perf_counter() - t_start) * 1000.0
                    x_np = np.asarray(x, dtype=np.float64)
                    C_np = x_np[:n_c_vars].reshape(ncoils, 3, n_modes)
                    I_np = x_np[n_c_vars:] * cur_scale
                    snaps[s] = (C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np, dt_ms)
            return snaps

        return run_trajectory

    cache: dict[tuple[int, int, int, bool], Any] = {}

    def get_runner(nfp: int, ncoils: int, coil_order: int = 7, sym: bool = True):
        key = (int(nfp), int(ncoils), int(coil_order), bool(sym))
        if key not in cache:
            cache[key] = build_for_shape(*key)
        return cache[key]

    return get_runner


def run_frozen_desc_coil_opt(
    eq,
    cx0: np.ndarray,
    cy0: np.ndarray,
    cz0: np.ndarray,
    cur0: np.ndarray,
    reqs: np.ndarray,
    maxiter: int = 180,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Frozen real DESC CoilSet optimization (Init-Bench Tier B) using coilstellaration's ESS recipe."""
    from coilstellaration import coilset_optimization_utils, types

    t0 = time.perf_counter()
    nfp = int(eq.NFP)
    sym = bool(eq.sym)
    coil_order = (cx0.shape[-1] - 1) // 2
    cs0 = build_desc_coilset(cx0, cy0, cz0, cur0, nfp=nfp, sym=sym)
    settings = types.DescOptimizerSettings(
        eval_grid_m=18, eval_grid_n=18, coil_grid_n=64, maxiter=int(maxiter)
    )
    cs_opt, _ = coilset_optimization_utils.optimize_filamentary_coilset(
        coilset=cs0,
        eq=eq,
        normalized_coil_coil_min_distance=float(reqs[0]),
        normalized_coil_plasma_min_distance=float(reqs[1]),
        normalized_coil_max_curvature=float(reqs[2]),
        coil_fourier_order=int(coil_order),
        objective_lambda=0.002,
        x_scale_mode="ess",
        ess_order=int(coil_order),
        settings=settings,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    cx = np.stack([np.asarray(c.X_n, dtype=np.float64) for c in cs_opt], axis=0)
    cy = np.stack([np.asarray(c.Y_n, dtype=np.float64) for c in cs_opt], axis=0)
    cz = np.stack([np.asarray(c.Z_n, dtype=np.float64) for c in cs_opt], axis=0)
    cur = np.array([float(c.current) for c in cs_opt], dtype=np.float64)
    return cx, cy, cz, cur, elapsed_ms


if __name__ == "__main__":
    print("research_bench.py loaded successfully. Run unit tests via: python3 -m unittest discover -s tests -v")
