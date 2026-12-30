"""Drop-In Topology-Guarded "Learned REGCOIL" Initializer for DESC & SIMSOPT Workflows.

Production Python interface for Proxima Fusion magnet engineers wrapping:
  - Unified `CA-AGLA v4.5` (`ca-agla-v4.5`, `mode="constraint"`, `84.8 MiB`):
    100% 16-gauge + 4-symmetry leakage-free un-distilled 6-Heun Flow Stage-1
    (`20.47M`, Stage 1A + 1B OOD-aligned) + minimal 3-equation `1.75M` GRU Stage-2
    (`66.7%` `COOD v1.0` `K=16` MAP-anchored / `65.2%` `K=1 z_0=0 @ 65 ms` /
    `73.5%` doubly-OOD `G-OOD` / `0.721` `DESC-1000` / `0.459` `Holdout-30` `cov@0.50a`).
  - Unified `CA-AGLA v4` (`mode="constraint"`, default via `mode="auto"`):
    Minimal 3-equation `1.75M`-param Stage-2 neural-secant operator over Stage-1
    (`ca-agla-v4` distilled 3-NFE prior or `ca-agla-v4-explorer` un-distilled 6-Heun
    Flow prior), supporting arbitrary zero-shot differentiable constraints
    (`@physical_constraint` + JAX-traced `con_params`) and real finite-beta DESC
    virtual-casing equilibria (`finite_beta="auto"`).
  - Unified `CA-AGLA v3.5` (`mode="constraint"`, legacy preset `ca-agla-v3.5`).
  - Fast Vacuum `AGLA-Flow v2.5` (`mode="agla"`):
    Ultra-fast vacuum initializer (`~18 ms` GPU / `~44–90 ms` 1-core CPU).
  - Pure / M3-Steered Surface-Cloud Flow (`mode="fast"` / `mode="steered"`).

Engineering guarantees:
  1. ZERO import-time `OMP_NUM_THREADS` or global thread-pool mutations.
  2. Safe pickle-free `.npz` (`allow_pickle=False`) checkpoint loading with
     legacy `.pkl` fallback and single-load initialization.
  3. Zero `constellaration` dependency for DESC & SIMSOPT I/O (pure-NumPy
     Ptolemy Double-Fourier conversion + native `desc` / `simsopt` adapters).
  4. Fast exact 6-gate topological & physical filtering (`< 2 ms` on CPU):
     Gauss linking (`|Lk(coil_i, axis)| == 1`, `Lk(coil_i, coil_j) == 0`),
     coils strictly outside plasma, zero self-intersection, anti-cusp guard,
     bounded currents, and safe `circular_offset` fallback if all draws fail.
  5. Explicit input-contract validation (`sym=True`, strict errors when
     constraint arguments are passed to vacuum-only modes).
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

import paths
from eval import research_bench as rb
from lib import agla_infer as ai
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm
from lib.agla_infer import physical_constraint

DEFAULT_HF_REPO_ID = "noemacee/learned-regcoil-ca-agla"

PRETRAINED_MODELS: dict[str, dict[str, Any]] = {
    "ca-agla-v4.5": {
        "npz": "ca_agla_v45_clean.npz",
        "pkl": "ca_agla_v45_clean.pkl",
        "mode": "constraint",
        "include_z0_zero": True,
        "sha256_npz": "d060f8c3bf13f63f7825064bb6886f16ba42cf974a99abface1ebed0c27d387c",
    },
    "ca_agla_v45": {
        "npz": "ca_agla_v45_clean.npz",
        "pkl": "ca_agla_v45_clean.pkl",
        "mode": "constraint",
        "include_z0_zero": True,
        "sha256_npz": "d060f8c3bf13f63f7825064bb6886f16ba42cf974a99abface1ebed0c27d387c",
    },
    "ca-agla-v4": {
        "npz": "ca_agla_v4.npz",
        "pkl": "ca_agla_v4.pkl",
        "mode": "constraint",
        "sha256_npz": "da791b2dc3f53f83aa7e3312f8400621530e73a486320794b3c9c3bd9de4f1b7",
    },
    "ca_agla_v4": {
        "npz": "ca_agla_v4.npz",
        "pkl": "ca_agla_v4.pkl",
        "mode": "constraint",
        "sha256_npz": "da791b2dc3f53f83aa7e3312f8400621530e73a486320794b3c9c3bd9de4f1b7",
    },
    "ca-agla-v4-explorer": {
        "npz": "ca_agla_v4_arm_d_gen2_5k.npz",
        "pkl": "ca_agla_v4_arm_d_gen2_5k.pkl",
        "mode": "constraint",
        "sha256_npz": "26e4c8183de1219aa75b230bf68a98c683e3e87e582296061b6c8aa5073c7c33",
    },
    "ca_agla_v4_explorer": {
        "npz": "ca_agla_v4_arm_d_gen2_5k.npz",
        "pkl": "ca_agla_v4_arm_d_gen2_5k.pkl",
        "mode": "constraint",
        "sha256_npz": "26e4c8183de1219aa75b230bf68a98c683e3e87e582296061b6c8aa5073c7c33",
    },
    "ca-agla-v3.5": {
        "npz": "ca_agla_v35.npz",
        "pkl": "ca_agla_v35.pkl",
        "mode": "constraint",
        "sha256_npz": "89caa57387aee4f0f0b9a56e48a5c9f38a985cfc4528406e5eb36748f55180e8",
    },
    "ca_agla_v35": {
        "npz": "ca_agla_v35.npz",
        "pkl": "ca_agla_v35.pkl",
        "mode": "constraint",
        "sha256_npz": "89caa57387aee4f0f0b9a56e48a5c9f38a985cfc4528406e5eb36748f55180e8",
    },
    "agla-flow-v2.5": {
        "npz": "agla_flow_v25.npz",
        "pkl": "agla_flow_v25.pkl",
        "mode": "agla",
        "sha256_npz": "21ab715a67395d6bc201f36b3970957c36ebe9273b809ace5230742a9b9ac321",
    },
    "agla_flow_v25": {
        "npz": "agla_flow_v25.npz",
        "pkl": "agla_flow_v25.pkl",
        "mode": "agla",
        "sha256_npz": "21ab715a67395d6bc201f36b3970957c36ebe9273b809ace5230742a9b9ac321",
    },
}

__all__ = [
    "DEFAULT_HF_REPO_ID",
    "PRETRAINED_MODELS",
    "LearnedRegcoil",
    "physical_constraint",
    "validate_inputs",
    "check_candidate_topology",
    "select_best_topologically_valid",
    "desc_surface_to_rz_arrays",
    "simsopt_surface_to_rz_arrays",
    "desc_coils_to_simsopt_dofs",
    "simsopt_dofs_to_desc_coils",
    "coils_to_simsopt",
]


# =============================================================================
# 1. Pure-NumPy DESC & SIMSOPT Geometry Adapters (Zero `constellaration` Dep!)
# =============================================================================

def desc_surface_to_rz_arrays(surface: Any) -> tuple[np.ndarray, np.ndarray]:
    """Convert a stellarator-symmetric DESC `FourierRZToroidalSurface` to `(r_cos, z_sin)` tables.

    Pure-NumPy exact Ptolemy double-Fourier -> double-angle transform matching
    `desc.vmec_utils.ptolemy_identity_rev` and `constellaration.geometry.surface_utils_desc`:
      R(theta, zeta) = sum_{m, n} r_cos[m, n + N_max] * cos(m*theta - n*NFP*zeta)
      Z(theta, zeta) = sum_{m, n} z_sin[m, n + N_max] * sin(m*theta - n*NFP*zeta)
    Requires ZERO `constellaration` or `desc` runtime imports.
    """
    if not bool(getattr(surface, "sym", True)):
        raise ValueError(
            "desc_surface_to_rz_arrays requires stellarator symmetry (`surface.sym=True`)."
        )
    modes_r = np.asarray(surface.R_basis.modes, dtype=np.int64)
    r_lmn = np.asarray(surface.R_lmn, dtype=np.float64).reshape(-1)
    modes_z = np.asarray(surface.Z_basis.modes, dtype=np.int64)
    z_lmn = np.asarray(surface.Z_lmn, dtype=np.float64).reshape(-1)

    m_r, n_r = modes_r[:, 1], modes_r[:, 2]
    m_z, n_z = modes_z[:, 1], modes_z[:, 2]
    M_max = int(max(np.max(np.abs(m_r)) if m_r.size else 0, np.max(np.abs(m_z)) if m_z.size else 0))
    N_max = int(max(np.max(np.abs(n_r)) if n_r.size else 0, np.max(np.abs(n_z)) if n_z.size else 0))

    r_cos = np.zeros((M_max + 1, 2 * N_max + 1), dtype=np.float64)
    z_sin = np.zeros((M_max + 1, 2 * N_max + 1), dtype=np.float64)

    # R basis (sym='cos'): cos(|m| th) cos(|n| NFP ze) for m>=0,n>=0; sin(|m| th) sin(|n| NFP ze) for m<0,n<0
    for m, n, val in zip(m_r, n_r, r_lmn):
        val_f = float(val)
        if val_f == 0.0:
            continue
        if m == 0 and n == 0:
            r_cos[0, N_max] += val_f
        elif m == 0 and n > 0:
            # cos(n*phi) = cos(0*th - n*phi)
            r_cos[0, N_max + n] += val_f
        elif m > 0 and n == 0:
            # cos(m*th) = cos(m*th - 0*phi)
            r_cos[m, N_max] += val_f
        elif m > 0 and n > 0:
            # cos(m*th)*cos(n*phi) = 0.5*[cos(m*th - n*phi) + cos(m*th + n*phi)]
            r_cos[m, N_max + n] += 0.5 * val_f
            r_cos[m, N_max - n] += 0.5 * val_f
        elif m < 0 and n < 0:
            mp, np_ = -m, -n
            # sin(mp*th)*sin(np_*phi) = 0.5*[cos(mp*th - np_*phi) - cos(mp*th + np_*phi)]
            r_cos[mp, N_max + np_] += 0.5 * val_f
            r_cos[mp, N_max - np_] -= 0.5 * val_f
        else:
            raise ValueError(f"Non-stellarator-symmetric R mode (m={m}, n={n}) encountered in sym=True surface.")

    # Z basis (sym='sin'): sin(|m| th) cos(|n| NFP ze) for m<0,n>=0; cos(|m| th) sin(|n| NFP ze) for m>=0,n<0
    for m, n, val in zip(m_z, n_z, z_lmn):
        val_f = float(val)
        if val_f == 0.0:
            continue
        if m == 0 and n < 0:
            np_ = -n
            # sin(np_*phi) = -sin(0*th - np_*phi)
            z_sin[0, N_max + np_] -= val_f
        elif m < 0 and n == 0:
            mp = -m
            # sin(mp*th) = sin(mp*th - 0*phi)
            z_sin[mp, N_max] += val_f
        elif m < 0 and n > 0:
            mp, np_ = -m, n
            # sin(mp*th)*cos(np_*phi) = 0.5*[sin(mp*th - np_*phi) + sin(mp*th + np_*phi)]
            z_sin[mp, N_max + np_] += 0.5 * val_f
            z_sin[mp, N_max - np_] += 0.5 * val_f
        elif m > 0 and n < 0:
            mp, np_ = m, -n
            # cos(mp*th)*sin(np_*phi) = 0.5*[sin(mp*th + np_*phi) - sin(mp*th - np_*phi)]
            z_sin[mp, N_max - np_] += 0.5 * val_f
            z_sin[mp, N_max + np_] -= 0.5 * val_f
        else:
            raise ValueError(f"Non-stellarator-symmetric Z mode (m={m}, n={n}) encountered in sym=True surface.")

    return r_cos, z_sin


def simsopt_surface_to_rz_arrays(surface: Any) -> tuple[np.ndarray, np.ndarray, int, bool]:
    """Extract `(r_cos, z_sin, nfp, sym)` from a `simsopt.geo.SurfaceRZFourier` (pure NumPy)."""
    nfp = int(surface.nfp)
    sym = bool(surface.stellsym)
    if not sym:
        raise ValueError("simsopt_surface_to_rz_arrays requires stellarator symmetry (`surface.stellsym=True`).")
    mpol = int(surface.mpol)
    ntor = int(surface.ntor)
    r_cos = np.zeros((mpol + 1, 2 * ntor + 1), dtype=np.float64)
    z_sin = np.zeros((mpol + 1, 2 * ntor + 1), dtype=np.float64)
    for m in range(mpol + 1):
        for n in range(-ntor, ntor + 1):
            if m == 0 and n < 0:
                continue
            r_cos[m, n + ntor] = float(surface.get_rc(m, n))
            if not (m == 0 and n == 0):
                z_sin[m, n + ntor] = float(surface.get_zs(m, n))
    return r_cos, z_sin, nfp, sym


def desc_coils_to_simsopt_dofs(
    cx: np.ndarray, cy: np.ndarray, cz: np.ndarray
) -> list[np.ndarray]:
    """Convert DESC FourierXYZ arrays `[sN..s1, c0, c1..cN]` to SIMSOPT `CurveXYZFourier` DOF vectors `[c0, s1, c1, ..., sN, cN]`."""
    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    cz = np.asarray(cz, dtype=np.float64)
    nc, m_len = cx.shape
    order = (m_len - 1) // 2

    def _one_axis(arr_1d: np.ndarray) -> np.ndarray:
        out = np.zeros(m_len, dtype=np.float64)
        out[0] = arr_1d[order]
        for k in range(1, order + 1):
            out[2 * k - 1] = arr_1d[order - k]
            out[2 * k] = arr_1d[order + k]
        return out

    return [
        np.concatenate([_one_axis(cx[i]), _one_axis(cy[i]), _one_axis(cz[i])], axis=0)
        for i in range(nc)
    ]


def simsopt_dofs_to_desc_coils(
    dofs_list: list[np.ndarray] | np.ndarray, order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Inverse of `desc_coils_to_simsopt_dofs`: SIMSOPT `CurveXYZFourier` DOFs -> `(cx, cy, cz)`."""
    m_len = 2 * int(order) + 1
    nc = len(dofs_list)
    cx = np.zeros((nc, m_len), dtype=np.float64)
    cy = np.zeros((nc, m_len), dtype=np.float64)
    cz = np.zeros((nc, m_len), dtype=np.float64)
    for i in range(nc):
        dofs = np.asarray(dofs_list[i], dtype=np.float64).reshape(-1)
        if dofs.shape[0] != 3 * m_len:
            raise ValueError(f"Expected {3 * m_len} DOFs for order={order}; got {dofs.shape[0]}.")
        for out_a, seg in ((cx[i], dofs[:m_len]), (cy[i], dofs[m_len : 2 * m_len]), (cz[i], dofs[2 * m_len : 3 * m_len])):
            out_a[order] = seg[0]
            for k in range(1, int(order) + 1):
                out_a[order - k] = seg[2 * k - 1]
                out_a[order + k] = seg[2 * k]
    return cx, cy, cz


def coils_to_simsopt(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    nfp: int,
    sym: bool = True,
    quadpoints: int = 64,
    fix_first_current: bool = False,
):
    """Build native SIMSOPT `(coils, base_curves, base_currents)` from `(cx, cy, cz, currents)`."""
    from simsopt.field import Current, coils_via_symmetries
    from simsopt.geo import CurveXYZFourier

    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    cz = np.asarray(cz, dtype=np.float64)
    cur = np.asarray(currents, dtype=np.float64).reshape(-1)
    order = (cx.shape[-1] - 1) // 2
    dofs_list = desc_coils_to_simsopt_dofs(cx, cy, cz)

    base_curves = []
    base_currents = []
    cur_scale = max(float(np.mean(np.abs(cur))), 1.0)
    for i, dofs_i in enumerate(dofs_list):
        cv = CurveXYZFourier(quadpoints=int(quadpoints), order=int(order))
        cv.set_dofs(dofs_i)
        base_curves.append(cv)
        base_currents.append(Current(float(cur[i]) / cur_scale) * cur_scale)
    if fix_first_current and base_currents:
        base_currents[0].fix_all()
    coils = coils_via_symmetries(base_curves, base_currents, int(nfp), bool(sym))
    return coils, base_curves, base_currents


# =============================================================================
# 2. Input Validation & Fast 6-Gate Topological Guard
# =============================================================================

def validate_inputs(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    reqs: np.ndarray,
    nfp: int,
    ncoils: int,
    sym: bool = True,
    max_nfp: int = 8,
    max_ncoils: int = scfm.NC_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate geometry & requirement contracts with clear errors for engineers."""
    if not bool(sym):
        raise ValueError(
            "LearnedRegcoil currently requires stellarator symmetry (`sym=True`). "
            "Non-stellarator-symmetric (`sym=False`) full-period clouds are not yet supported."
        )
    if not (1 <= int(nfp) <= int(max_nfp)):
        raise ValueError(f"Unsupported nfp={nfp}. Supported range is 1 <= nfp <= {max_nfp}.")
    if not (2 <= int(ncoils) <= int(max_ncoils)):
        raise ValueError(f"Unsupported ncoils={ncoils}. Supported range is 2 <= ncoils <= {max_ncoils}.")

    rc = np.asarray(r_cos, dtype=np.float64)
    zs = np.asarray(z_sin, dtype=np.float64)
    rq = np.asarray(reqs, dtype=np.float64).reshape(-1)
    if rc.ndim != 2 or zs.ndim != 2 or rc.shape != zs.shape or rc.shape[1] % 2 != 1:
        raise ValueError(f"Expected matching 2D Fourier arrays (M+1, 2N+1); got r_cos={rc.shape}, z_sin={zs.shape}.")
    if rq.shape != (4,):
        raise ValueError(f"Expected reqs of length 4 [req_cc, req_cp, req_cv, req_fe]; got shape {rq.shape}.")
    if not (np.all(np.isfinite(rc)) and np.all(np.isfinite(zs)) and np.all(np.isfinite(rq))):
        raise ValueError("Non-finite (NaN/Inf) entries in r_cos, z_sin, or reqs.")
    if np.any(rq <= 0.0):
        raise ValueError(f"All 4 target requirements must be strictly positive; got {rq.tolist()}.")
    return rc, zs, rq


def check_candidate_topology(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    ax_xyz: np.ndarray,
    nfp: int,
    minor_radius: float,
    sym: bool = True,
    n_pts_lk: int = 48,
    n_pts_geom: int = 64,
    include_planarity: bool = True,
) -> dict[str, Any]:
    """Fast exact 6-gate topological & geometric sanity check (short-circuits on failure)."""
    if not (np.all(np.isfinite(cx)) and np.all(np.isfinite(cy)) and np.all(np.isfinite(cz)) and np.all(np.isfinite(cur))):
        return {
            "topo_ok": False,
            "linking_passed": False,
            "coils_outside_plasma": False,
            "no_self_intersection": False,
            "anti_cusp_ok": False,
            "current_balance_ok": False,
            "length_ok": False,
            "mean_length_over_a": float("nan"),
            "max_dperp_over_a": float("nan"),
        }

    abs_i = np.abs(np.asarray(cur, dtype=np.float64))
    mean_abs_i = float(np.mean(abs_i))
    cur_bal = float(np.max(abs_i) / max(mean_abs_i, 1e-12))
    net_eff = float(abs(np.sum(cur)) / max(float(np.sum(abs_i)), 1e-12))
    cur_ok = bool(cur_bal <= 3.0 and net_eff >= 0.50)

    pts_g, d1_g, d2_g, d3_g = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts_geom)
    spd = np.linalg.norm(d1_g, axis=-1)
    spd_rat = spd / np.maximum(np.mean(spd, axis=-1, keepdims=True), 1e-12)
    anti_cusp_ok = bool(float(np.min(spd_rat)) >= 0.18)

    dt = 2.0 * math.pi / float(n_pts_geom)
    mean_len_a = float(np.mean(np.sum(spd, axis=-1) * dt) / max(float(minor_radius), 1e-8))
    length_ok = bool(mean_len_a <= 60.0)

    pts_lk, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts_lk)
    lk = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=int(nfp), sym=bool(sym))
    linking_ok = bool(lk["linking_passed"])

    out_ok = bool(rb.check_coils_outside_plasma(pts_g, r_cos, z_sin, nfp=int(nfp), sym=bool(sym), n_th=64)["coils_outside_plasma"])
    si_ok = bool(rb.check_coil_self_intersection(pts_g, minor_radius=float(minor_radius))["no_self_intersection"])

    topo_ok = bool(linking_ok and out_ok and si_ok and anti_cusp_ok and cur_ok and length_ok)
    out = {
        "topo_ok": topo_ok,
        "linking_passed": linking_ok,
        "coils_outside_plasma": out_ok,
        "no_self_intersection": si_ok,
        "anti_cusp_ok": anti_cusp_ok,
        "current_balance_ok": cur_ok,
        "length_ok": length_ok,
        "mean_length_over_a": mean_len_a,
    }
    if include_planarity:
        plan = rb.coil_planarity_metrics(pts_g, minor_radius=float(minor_radius), d1=d1_g, d2=d2_g, d3=d3_g)
        out["max_dperp_over_a"] = float(plan["max_dperp_over_a"])
        out["max_sigma3_over_a"] = float(plan["max_sigma3_over_a"])
    return out


def select_best_topologically_valid(
    candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    scores: np.ndarray,
    topo_reports: list[dict[str, Any]],
) -> tuple[int | None, int]:
    """Select lowest-score candidate strictly among topologically valid (`topo_ok`) entries."""
    valid_indices = [i for i, rep in enumerate(topo_reports) if rep.get("topo_ok", False)]
    if not valid_indices:
        return None, 0
    best_i = min(valid_indices, key=lambda i: float(scores[i]) if np.isfinite(scores[i]) else float("inf"))
    return int(best_i), len(valid_indices)


def _extract_desc_surface_and_minor_radius(eq_or_surface: Any) -> tuple[Any, np.ndarray, np.ndarray, float, int, bool, bool]:
    """Accept either a DESC `Equilibrium` or `FourierRZToroidalSurface` cleanly."""
    is_eq = hasattr(eq_or_surface, "surface")
    surf = eq_or_surface.surface if is_eq else eq_or_surface
    r_cos, z_sin = desc_surface_to_rz_arrays(surf)
    nfp = int(getattr(eq_or_surface, "NFP", getattr(surf, "NFP")))
    sym = bool(getattr(eq_or_surface, "sym", getattr(surf, "sym", True)))
    if hasattr(eq_or_surface, "compute"):
        a_val = abs(float(np.asarray(eq_or_surface.compute("a")["a"])))
    else:
        cl_tmp = scfm.extract_surface_cloud(r_cos, z_sin, nfp=nfp, sym=sym, n_th=16, n_ze=16, canonical_arclength=False)
        a_val = float(cl_tmp["minor_radius_n"] * cl_tmp["R0"])
    return surf, r_cos, z_sin, a_val, nfp, sym, is_eq


def _scale_desc_currents_to_eq(
    eq: Any,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    nfp: int,
    sym: bool,
    B_plasma_xyz: np.ndarray | None = None,
    xyz_ref: np.ndarray | None = None,
    B_eq_ref: np.ndarray | None = None,
    da_ref: np.ndarray | None = None,
) -> tuple[np.ndarray, float, float]:
    """Align toroidal sign & scale coil currents in physical Amperes to match `eq`'s boundary field."""
    from desc.grid import LinearGrid

    if xyz_ref is None or B_eq_ref is None or da_ref is None:
        grid = LinearGrid(rho=np.array([1.0]), M=12, N=12, NFP=int(nfp), sym=False)
        dat = eq.compute(["R", "phi", "Z", "B", "|e_theta x e_zeta|"], grid=grid)
        R_e, phi_e, Z_e = np.asarray(dat["R"]), np.asarray(dat["phi"]), np.asarray(dat["Z"])
        cph, sph = np.cos(phi_e), np.sin(phi_e)
        xyz_ref = np.stack([R_e * cph, R_e * sph, Z_e], axis=-1)
        B_cyl = np.asarray(dat["B"])
        B_eq_ref = np.stack([B_cyl[:, 0] * cph - B_cyl[:, 1] * sph, B_cyl[:, 0] * sph + B_cyl[:, 1] * cph, B_cyl[:, 2]], axis=-1)
        da_ref = np.asarray(dat["|e_theta x e_zeta|"])

    B_target = B_eq_ref if B_plasma_xyz is None else (B_eq_ref - B_plasma_xyz)
    w = da_ref / max(float(np.sum(da_ref)), 1e-12)
    bbar_tgt = float(np.sum(w * np.linalg.norm(B_target, axis=-1)))
    if not np.isfinite(bbar_tgt) or bbar_tgt <= 1e-6:
        return cur, 1.0, 0.0

    cs_tmp = rb.build_desc_coilset(cx, cy, cz, cur, nfp=int(nfp), sym=bool(sym))
    B_c = np.asarray(
        cs_tmp.compute_magnetic_field(np.asarray(xyz_ref, dtype=np.float64), source_grid=LinearGrid(N=96), basis="xyz"),
        dtype=np.float64,
    )
    bbar_c = float(np.sum(w * np.linalg.norm(B_c, axis=-1)))
    if not np.isfinite(bbar_c) or bbar_c <= 1e-12:
        return cur, 1.0, bbar_tgt
    dot_sign = float(np.sum(w * np.sum(B_c * B_target, axis=-1)))
    s_tor = 1.0 if dot_sign >= 0.0 else -1.0
    scale_I = s_tor * bbar_tgt / bbar_c
    return cur * scale_I, float(scale_I), bbar_tgt


def _verify_file_sha256(path: Path, expected_sha256: str) -> None:
    """Stream-verify SHA256 digest of a checkpoint file (4 MiB chunks)."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    actual = h.hexdigest().lower()
    expected = str(expected_sha256).strip().lower()
    if actual != expected:
        raise ValueError(
            f"SHA256 mismatch for {path.name}: expected {expected}, got {actual}. "
            "File may be corrupted or tampered; pass verify_sha256=False only if intentional."
        )


def _interp_bn_periodic_2d(
    bn_grid: np.ndarray,
    th_u: np.ndarray,
    ze_u: np.ndarray,
    th_q: np.ndarray,
    ze_q: np.ndarray,
    nfp: int,
    s_da: np.ndarray | None = None,
) -> np.ndarray:
    """Smooth 2D periodic interpolation of field-period bn(ze, th) onto (ze_q, th_q), flattened C-order.

    Uses exact 2D periodic trigonometric (Fourier) interpolation when `(ze_u, th_u)` is uniform
    on `[0, 2*pi/nfp) x [0, 2*pi)` (exact to < 1e-12 on smooth virtual-casing fields), falling
    back cleanly to 2D periodic bilinear interpolation on non-uniform grids. Enforces exact
    div(B)=0 area-weighted zero mean on `s_da` when provided.
    """
    g = np.asarray(bn_grid, dtype=np.float64)
    th_u = np.asarray(th_u, dtype=np.float64)
    ze_u = np.asarray(ze_u, dtype=np.float64)
    th_q = np.asarray(th_q, dtype=np.float64)
    ze_q = np.asarray(ze_q, dtype=np.float64)
    nz_u, nt_u = g.shape
    if nz_u != len(ze_u) or nt_u != len(th_u):
        raise ValueError(f"bn_grid shape {g.shape} does not match (len(ze_u)={len(ze_u)}, len(th_u)={len(th_u)})")

    p_ze = 2.0 * math.pi / float(nfp)
    p_th = 2.0 * math.pi
    dz_exp = p_ze / float(nz_u)
    dt_exp = p_th / float(nt_u)
    unif_ze = (nz_u >= 2) and np.allclose(ze_u - ze_u[0], np.arange(nz_u) * dz_exp, atol=1e-6 * p_ze)
    unif_th = (nt_u >= 2) and np.allclose(th_u - th_u[0], np.arange(nt_u) * dt_exp, atol=1e-6 * p_th)

    if unif_ze and unif_th:
        # Exact trigonometric interpolation using fftfreq signed integer modes
        B_hat = np.fft.fft2(g) / float(nz_u * nt_u)
        kz = np.fft.fftfreq(nz_u, d=1.0 / float(nz_u))  # signed modes in (-nz_u/2, nz_u/2]
        kt = np.fft.fftfreq(nt_u, d=1.0 / float(nt_u))
        # Handle even-N Nyquist cosine symmetrically
        d_ze_q = (ze_q - ze_u[0]) * float(nfp)
        d_th_q = th_q - th_u[0]
        E_z = np.exp(1j * d_ze_q[:, None] * kz[None, :])
        E_t = np.exp(1j * d_th_q[:, None] * kt[None, :])
        if nz_u % 2 == 0:
            E_z[:, nz_u // 2] = np.cos(d_ze_q * (nz_u // 2))
        if nt_u % 2 == 0:
            E_t[:, nt_u // 2] = np.cos(d_th_q * (nt_u // 2))
        vals = np.real((E_z @ B_hat) @ E_t.T)
    else:
        # Fallback: 2D periodic bilinear interpolation
        zq = np.mod(ze_q - ze_u[0], p_ze)
        tq = np.mod(th_q - th_u[0], p_th)
        zu_ext = np.concatenate([ze_u - ze_u[0], [p_ze]])
        tu_ext = np.concatenate([th_u - th_u[0], [p_th]])
        iz = np.clip(np.searchsorted(zu_ext, zq, side="right") - 1, 0, nz_u - 1)
        it = np.clip(np.searchsorted(tu_ext, tq, side="right") - 1, 0, nt_u - 1)
        iz1 = (iz + 1) % nz_u
        it1 = (it + 1) % nt_u
        fz = (zq - zu_ext[iz]) / np.maximum(zu_ext[iz + 1] - zu_ext[iz], 1e-12)
        ft = (tq - tu_ext[it]) / np.maximum(tu_ext[it + 1] - tu_ext[it], 1e-12)
        v00 = g[iz[:, None], it[None, :]]
        v01 = g[iz[:, None], it1[None, :]]
        v10 = g[iz1[:, None], it[None, :]]
        v11 = g[iz1[:, None], it1[None, :]]
        vals = (1.0 - fz[:, None]) * ((1.0 - ft[None, :]) * v00 + ft[None, :] * v01) + fz[:, None] * (
            (1.0 - ft[None, :]) * v10 + ft[None, :] * v11
        )

    flat = vals.reshape(-1)
    if s_da is not None:
        w = np.maximum(np.asarray(s_da, dtype=np.float64).reshape(-1), 1e-12)
        if w.shape == flat.shape:
            w = w / np.sum(w)
            flat = flat - float(np.sum(w * flat))
    return flat.astype(np.float32)


def _build_desc_finite_beta_context(
    eq: Any, r_cos: np.ndarray, z_sin: np.ndarray, nfp: int, ncoils: int, req_cp: float, a_val: float
) -> tuple[Callable, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Compute exact DESC virtual-casing `B_plasma` & sign-safe `bn_target_fn` for a finite-beta equilibrium."""
    from desc.grid import LinearGrid
    from desc.integrals import compute_B_plasma

    beta_vol = float(np.asarray(eq.compute("<beta>_vol")["<beta>_vol"]))
    grid_eval = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=int(nfp), sym=False)
    grid_src = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=int(nfp), sym=False)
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

    # Detect exact toroidal field sign with a <1 ms circular-offset reference coilset (same polarity as local_to_desc_coils)
    cx0, cy0, cz0, cur0 = rb.circular_offset_init(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), req_cp=float(req_cp), minor_radius=float(a_val))
    cs0 = rb.build_desc_coilset(cx0, cy0, cz0, cur0, nfp=int(nfp), sym=True)
    B_c0 = np.asarray(
        cs0.compute_magnetic_field(np.asarray(xyz_e, dtype=np.float64), source_grid=LinearGrid(N=64), basis="xyz"),
        dtype=np.float64,
    )
    bn_ref, _, _ = ca.compute_finite_beta_bn_target_np(B_c0, B_eq_xyz, Bp_xyz, n_xyz, da_e)
    R0 = max(abs(float(r_cos[0, (r_cos.shape[1] - 1) // 2])), 1e-8)
    xyz_ref_n = xyz_e / R0

    # Reconstruct (n_ze_e, n_th_e) table explicitly from grid_eval.nodes[:, 1:3] (immune to DESC node ordering!)
    nodes_e = np.asarray(grid_eval.nodes, dtype=np.float64)
    p_th = 2.0 * math.pi
    p_ze = 2.0 * math.pi / float(nfp)
    th_nodes = np.mod(nodes_e[:, 1], p_th)
    ze_nodes = np.mod(nodes_e[:, 2], p_ze)
    th_nodes = np.where(np.abs(th_nodes - p_th) < 1e-9, 0.0, th_nodes)
    ze_nodes = np.where(np.abs(ze_nodes - p_ze) < 1e-9, 0.0, ze_nodes)
    th_u = np.unique(np.round(th_nodes, 10))
    ze_u = np.unique(np.round(ze_nodes, 10))
    can_grid = len(th_u) * len(ze_u) == len(bn_ref)
    if can_grid:
        it_map = np.searchsorted(th_u, np.round(th_nodes, 10))
        iz_map = np.searchsorted(ze_u, np.round(ze_nodes, 10))
        bn_grid = np.zeros((len(ze_u), len(th_u)), dtype=np.float64)
        bn_grid[iz_map, it_map] = bn_ref
    else:
        bn_grid = None

    def _bn_fn(th_fb, ze_fb, s_xyz_n, s_nrm, s_da):
        if bn_grid is not None and len(th_fb) * len(ze_fb) == len(s_da):
            return _interp_bn_periodic_2d(bn_grid, th_u, ze_u, th_fb, ze_fb, int(nfp), s_da=s_da)
        d2 = np.sum((s_xyz_n[:, None, :] - xyz_ref_n[None, :, :]) ** 2, axis=-1)
        nn = np.argmin(d2, axis=-1)
        out = np.asarray(bn_ref[nn], dtype=np.float64)
        w = np.maximum(np.asarray(s_da, dtype=np.float64).reshape(-1), 1e-12)
        w = w / np.sum(w)
        return (out - float(np.sum(w * out))).astype(np.float32)

    return _bn_fn, xyz_e, B_eq_xyz, Bp_xyz, da_e, beta_vol


# =============================================================================
# 3. Hardened `LearnedRegcoil` Production Class
# =============================================================================

class LearnedRegcoil:
    """Hardened 3D Surface-Cloud Conditional Flow-Matching "Learned REGCOIL" Initializer.

    Operating modes (auto-detected by default via `mode="auto"`):
      - `mode="constraint"` (Unified `CA-AGLA v4` / `v4.5` / `v3.5`, e.g. `ca_agla_v4.npz`):
          Self-contained Stage-1 flow prior + `M=24` Constraint-Agnostic neural-secant operator.
          Supports arbitrary zero-shot differentiable constraints via `@physical_constraint` +
          JAX-traced `con_params` (zero XLA recompile across sweeps) and real finite-beta virtual
          casing (`finite_beta="auto"`). Warm GPU latency: `~62 ms` (`K=1`) / `~546 ms` (`K=16`).
      - `mode="agla"` (Fast Vacuum `AGLA-Flow v2.5`, e.g. `agla_flow_v25.npz`):
          Zero-search `K=1` 1-pass early flow + late ODE + `M=1..2` Dual-Adjoint VJP
          (`~18 ms` GPU / `~44–90 ms` 1-core CPU, supports `nfp <= 12`, `nc <= 16`).
      - `mode="fast"` / `mode="steered"` (Pure / M3-Steered Surface-Cloud Flow).
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        mode: str = "auto",
        fp32: bool = True,
        n_steps: int = 12,
        method: str = "heun",
        k_select: int | None = None,
        steer_steps: int | None = None,
        steer_lr: float = 0.06,
        w_planar: float = 0.0,
        use_final_ema: bool = True,
        tighten_loose_reqs: bool = True,
        retry_k_on_topo_fail: int = 4,
        fb_steps: int = 2,
        temp_z0: float = 1.0,
        skip_if_feasible: bool = True,
        gen2_ckpt_path: str | Path | None = None,
        m_steps: int = 24,
        k_draw: int | None = None,
        con_rank_weight: float = 10.0,
        extra_con_fn: Callable | None = None,
        n_con_slots: int = 32,
        include_z0_zero: bool = False,
        verbose_compile: bool = False,
    ) -> None:
        if mode not in ("auto", "fast", "steered", "agla", "constraint"):
            raise ValueError(f"mode must be 'auto', 'fast', 'steered', 'agla', or 'constraint'; got {mode!r}")

        import jax
        import jax.numpy as jnp

        if fp32:
            jax.config.update("jax_default_matmul_precision", "highest")

        self.ckpt_path = Path(ckpt_path)
        ckpt = ai.load_checkpoint(self.ckpt_path)
        resolved_mode = ai.detect_checkpoint_mode(ckpt) if mode == "auto" else str(mode)

        self.mode = resolved_mode
        self.fp32 = bool(fp32)
        self.n_steps = int(n_steps)
        self.method = str(method)
        default_k = 1 if resolved_mode in ("fast", "agla") else (16 if resolved_mode == "constraint" else 8)
        self.k_select = int(k_select if k_select is not None else default_k)
        self.k_draw = int(k_draw if k_draw is not None else self.k_select)
        self.steer_steps = int(steer_steps if steer_steps is not None else (0 if resolved_mode in ("fast", "agla", "constraint") else 28))
        self.steer_lr = float(steer_lr)
        self.w_planar = float(w_planar)
        self.tighten_loose_reqs = bool(tighten_loose_reqs)
        self.retry_k_on_topo_fail = int(retry_k_on_topo_fail)
        self.fb_steps = int(fb_steps)
        self.m_steps = int(m_steps)
        self.temp_z0 = float(temp_z0)
        self.skip_if_feasible = bool(skip_if_feasible)
        self.con_rank_weight = float(con_rank_weight)
        self.default_extra_con_fn = extra_con_fn
        self.n_con_slots = max(20, int(n_con_slots))
        self.include_z0_zero = bool(include_z0_zero)
        self.verbose_compile = bool(verbose_compile)
        self.gen2_ckpt_path = (
            Path(gen2_ckpt_path)
            if gen2_ckpt_path is not None
            else (self.ckpt_path.parent / "fm_gen2_phys_align.pkl")
        )
        self.max_nfp = 12 if resolved_mode in ("agla", "constraint") else 8
        self.max_ncoils = 16 if resolved_mode in ("agla", "constraint") else scfm.NC_MAX
        self._warm_keys: set[tuple[Any, ...]] = set()
        self._ckpt_cache: dict[str, Any] | None = None

        if resolved_mode == "agla":
            self._agla_pred, self._agla_sample, self.cfg = ai.make_agla_predictor(
                self.ckpt_path,
                fb_steps=self.fb_steps,
                skip_if_feasible=self.skip_if_feasible,
                tighten_loose_reqs=self.tighten_loose_reqs,
                k_select=self.k_select,
                temp_z0=self.temp_z0,
                fp32_exact=self.fp32,
                ckpt_dict=ckpt,
                verbose_compile=self.verbose_compile,
            )
            self._params = None
            self._sampler_cache = {}
            self._ca_pred_cache: dict[int, tuple[Any, Any]] = {}
            return

        if resolved_mode == "constraint":
            self._params = None
            self._sampler_cache = {}
            self._ca_pred_cache = {}
            self._ckpt_cache = ckpt
            self.cfg = dict(ckpt.get("cfg", {}))
            self.is_v4 = bool("params_v4" in ckpt and ckpt["params_v4"] is not None)
            self.stage1_type = str(ckpt.get("stage1_type", self.cfg.get("stage1_type", "gen2")))
            self.self_contained_stage1 = bool(
                ("params_stage1" in ckpt and "cfg_stage1" in ckpt)
                or ("params_gen2" in ckpt and "cfg_g2" in ckpt)
            )
            self._get_ca_predictor(self.default_extra_con_fn)
            return

        if "cfg" in ckpt:
            self.cfg = dict(ckpt["cfg"])
        elif "cfg_stage1" in ckpt:
            s1_t = str(ckpt.get("stage1_type", "gen2_heun6"))
            if s1_t in ("det_1pass", "zero"):
                raise ValueError(f"Standalone non-flow Stage-1 checkpoint (stage1_type={s1_t!r}) cannot be loaded in flow mode={resolved_mode!r}.")
            self.cfg = dict(ckpt["cfg_stage1"])
        else:
            raise KeyError("Checkpoint missing both 'cfg' and 'cfg_stage1'.")
        if self.fp32:
            self.cfg["use_bf16"] = False
        if use_final_ema and "params_ema_final" in ckpt:
            raw_p = ckpt["params_ema_final"]
        elif "params_ema" in ckpt:
            raw_p = ckpt["params_ema"]
        elif "params_stage1" in ckpt and ckpt["params_stage1"] is not None:
            raw_p = ckpt["params_stage1"]
        else:
            raise KeyError("Checkpoint missing 'params_ema' / 'params_stage1'.")
        self._params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
        self._mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
        self._mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)
        self._eval_phys_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48)
        self._sampler_cache: dict[tuple[int, int, float], Any] = {}

        warm_ks = sorted({self.k_select, self.retry_k_on_topo_fail} if resolved_mode == "fast" else {self.k_select})
        for kw in warm_ks:
            self._warmup_k(kw, self.steer_steps, self.w_planar)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, **kwargs) -> "LearnedRegcoil":
        return cls(ckpt_path=ckpt_path, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        name_or_path: str | Path = "ca-agla-v4.5",
        repo_id: str | None = None,
        revision: str | None = None,
        verify_sha256: bool = True,
        **kwargs,
    ) -> "LearnedRegcoil":
        """Load a pretrained `LearnedRegcoil` checkpoint from local disk or Hugging Face Hub.

        Resolves in order:
          1. Direct filesystem path (`name_or_path` if it exists).
          2. Local artifacts cache (`$HQ_ARTIFACTS_DIR/checkpoints/<name>.npz`, fallback `.pkl`).
          3. Hugging Face Hub download (`huggingface_hub.hf_hub_download`) if installed.
        Verifies `spec["sha256_npz"]` on `.npz` checkpoints when `verify_sha256=True` and `revision is None`.
        """
        p_direct = Path(name_or_path)
        if p_direct.exists():
            return cls(ckpt_path=p_direct, **kwargs)

        key = str(name_or_path).strip().lower()
        spec = PRETRAINED_MODELS.get(key)
        if spec is None:
            raise FileNotFoundError(
                f"Checkpoint {name_or_path!r} not found on disk and not a known alias "
                f"({sorted(PRETRAINED_MODELS.keys())})."
            )

        if "include_z0_zero" in spec:
            kwargs.setdefault("include_z0_zero", bool(spec["include_z0_zero"]))
        expected_sha = str(spec.get("sha256_npz", "")).strip()
        for fname in (spec["npz"], spec["pkl"]):
            local_p = paths.CHECKPOINTS_DIR / fname
            if local_p.exists():
                if verify_sha256 and revision is None and expected_sha and local_p.suffix.lower() == ".npz":
                    _verify_file_sha256(local_p, expected_sha)
                return cls(ckpt_path=local_p, **kwargs)

        hf_repo = repo_id or DEFAULT_HF_REPO_ID
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise FileNotFoundError(
                f"Local checkpoint not found in {paths.CHECKPOINTS_DIR} ({spec['npz']}). "
                f"Install `huggingface-hub` (`pip install 'learned-regcoil[hub]'`) to download "
                f"automatically from {hf_repo}, or pass a local `.npz` path to `LearnedRegcoil(path)`."
            ) from exc

        dl_path = Path(hf_hub_download(repo_id=hf_repo, filename=spec["npz"], revision=revision))
        if verify_sha256 and revision is None and expected_sha and dl_path.suffix.lower() == ".npz":
            _verify_file_sha256(dl_path, expected_sha)
        return cls(ckpt_path=dl_path, **kwargs)

    @staticmethod
    def _pad_nc(arr: np.ndarray, nc: int) -> np.ndarray:
        out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
        out[:nc] = arr[:nc]
        return out

    def _get_sampler(self, K: int, steer_steps: int, w_planar: float):
        import jax
        import jax.numpy as jnp

        key_c = (int(K), int(steer_steps), round(float(w_planar), 4))
        if key_c in self._sampler_cache:
            return self._sampler_cache[key_c]

        params = self._params
        cfg = self.cfg
        mode_mean = self._mode_mean
        mode_std = self._mode_std
        eval_phys_one = self._eval_phys_one
        n_steps = self.n_steps
        method = self.method
        steer_lr = self.steer_lr
        need_scores = (int(K) > 1) or (int(steer_steps) > 0)

        @jax.jit
        def _sample_k(sf, sze, ctx, phi, msk, nfp_i, glob_c, z0, ax_c, s_xyz, s_nrm, a_n, reqs_j):
            base_1 = (
                scfm.make_base_local_from_ctx_jax(ctx)
                if cfg.get("residual_base", False)
                else jnp.zeros((scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
            )

            def _pot_x(x_1):
                loc_1 = base_1 + x_1 * mode_std[None, :] + mode_mean[None, :]
                r = eval_phys_one(loc_1, ax_c, phi, msk, nfp_i, s_xyz, s_nrm, a_n, reqs_j)
                tot = (
                    1.2 * r["loss_fe"]
                    + 3.5 * r["loss_cp"]
                    + 3.5 * r["loss_cc"]
                    + 1.8 * r["loss_cv"]
                    + 8.0 * r["loss_self"]
                    + 2.0 * r["loss_cusp"]
                )
                if w_planar > 0.0:
                    tot = tot + jnp.float32(w_planar) * r["loss_planar"]
                return tot

            x_std = scfm.sample_flow_ode(
                params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0,
                cfg=cfg, n_steps=n_steps, method=method, cfg_scale=1.0, glob_uncond=None,
            )

            if steer_steps > 0:
                vg = jax.vmap(jax.value_and_grad(_pot_x))
                b1, b2, eps_a = jnp.float32(0.80), jnp.float32(0.98), jnp.float32(1e-6)

                def _step(carry, i):
                    x_cur, m_cur, v_cur = carry
                    _, g = vg(x_cur)
                    g = jnp.where(jnp.isfinite(g), g, 0.0) * msk[None, :, None]
                    gn = jnp.sqrt(jnp.sum(g * g, axis=(1, 2), keepdims=True) + 1e-8)
                    g = g * jnp.minimum(1.0, 12.0 / gn)
                    t_i = jnp.float32(i + 1)
                    m_new = b1 * m_cur + (1.0 - b1) * g
                    v_new = b2 * v_cur + (1.0 - b2) * (g * g)
                    m_hat = m_new / (1.0 - b1 ** t_i)
                    v_hat = v_new / (1.0 - b2 ** t_i)
                    frac = jnp.float32(i) / jnp.float32(max(steer_steps, 1))
                    lr_t = jnp.float32(steer_lr) * (0.20 + 0.80 * 0.5 * (1.0 + jnp.cos(3.14159265 * frac)))
                    dx = lr_t * m_hat / (jnp.sqrt(v_hat) + eps_a)
                    dx = jnp.clip(dx, -0.25, 0.25)
                    x_new = (x_cur - dx) * msk[None, :, None]
                    return (x_new, m_new, v_new), None

                z_zero = jnp.zeros_like(x_std)
                (x_std, _, _), _ = jax.lax.scan(_step, (x_std, z_zero, z_zero), jnp.arange(steer_steps))

            loc = base_1[None, :, :] + x_std * mode_std[None, None, :] + mode_mean[None, None, :]
            scores = jax.vmap(_pot_x)(x_std) if need_scores else jnp.zeros((K,), jnp.float32)
            return loc, scores

        self._sampler_cache[key_c] = _sample_k
        return _sample_k

    def _warmup_k(self, K: int, steer_steps: int, w_planar: float) -> None:
        import jax.numpy as jnp

        fn = self._get_sampler(K, steer_steps, w_planar)
        out_w, _ = fn(
            jnp.zeros((scfm.N_SURF, scfm.D_SURF), jnp.float32),
            jnp.zeros((scfm.N_SURF,), jnp.float32),
            jnp.zeros((scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32),
            jnp.zeros((scfm.NC_MAX,), jnp.float32),
            jnp.ones((scfm.NC_MAX,), jnp.bool_),
            jnp.int32(3),
            jnp.zeros((scfm.D_GLOB,), jnp.float32),
            jnp.zeros((K, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32),
            jnp.ones((scfm.NC_MAX, 2), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.float32(0.15),
            jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32),
        )
        out_w.block_until_ready()

    def _get_ca_predictor(self, extra_con_fn: Callable | None):
        """Fetch or build a cached CA-AGLA v4 / v3.5 / v3.3 predictor keyed by `id(extra_con_fn)`."""
        key = 0 if extra_con_fn is None else id(extra_con_fn)
        if key not in self._ca_pred_cache:
            if len(self._ca_pred_cache) >= 8:
                self._ca_pred_cache.clear()
            if getattr(self, "is_v4", False):
                from lib import ca_agla_v4 as ca4

                self._ca_pred_cache[key] = ca4.make_ca_agla_v4_predictor(
                    self.ckpt_path,
                    m_steps=self.m_steps,
                    k_draw=self.k_draw,
                    k_keep=self.k_select,
                    temp_z0=self.temp_z0,
                    tighten_loose_reqs=(self.tighten_loose_reqs and extra_con_fn is None),
                    extra_con_fn=extra_con_fn,
                    con_rank_weight=self.con_rank_weight,
                    enforce_topology_guard=False,  # LearnedRegcoil applies exact lazy 6-gate guard below
                    ckpt_dict=self._ckpt_cache,
                    n_con_slots=self.n_con_slots,
                    include_z0_zero=self.include_z0_zero,
                    verbose_compile=self.verbose_compile,
                )
            else:
                g2_arg = None if getattr(self, "self_contained_stage1", False) else self.gen2_ckpt_path
                self._ca_pred_cache[key] = ai.make_ca_agla_predictor(
                    self.ckpt_path,
                    g2_arg,
                    arm="ca_agla",
                    m_steps=self.m_steps,
                    k_draw=self.k_draw,
                    k_keep=self.k_select,
                    temp_z0=self.temp_z0,
                    tighten_loose_reqs=(self.tighten_loose_reqs and extra_con_fn is None),
                    extra_con_fn=extra_con_fn,
                    con_rank_weight=self.con_rank_weight,
                    enforce_topology_guard=False,  # LearnedRegcoil applies exact lazy 6-gate guard below
                    ckpt_dict=self._ckpt_cache,
                    n_con_slots=self.n_con_slots,
                    include_z0_zero=self.include_z0_zero,
                    verbose_compile=self.verbose_compile,
                )
        return self._ca_pred_cache[key]

    def _raw_sample_k(
        self,
        r_cos: np.ndarray,
        z_sin: np.ndarray,
        reqs: np.ndarray,
        nfp: int,
        ncoils: int,
        K: int,
        seed: int,
        minor_radius: float | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray, dict[str, Any]]:
        if self.mode == "agla":
            if extra_con_fn is not None or bn_target_fn is not None or cood_spec is not None or con_params is not None:
                raise ValueError(
                    "extra_con_fn, con_params, cood_spec, and bn_target_fn require mode='constraint' (CA-AGLA v4 / v3.5)."
                )
            coils_list, sc_np, _ = self._agla_sample(
                r_cos, z_sin, reqs, nfp=int(nfp), ncoils=int(ncoils), K=int(K), seed=int(seed), minor_radius=minor_radius
            )
            cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
            return coils_list, sc_np, cl
        if self.mode == "constraint":
            con_fn = self.default_extra_con_fn if extra_con_fn is None else extra_con_fn
            _, samp_fn = self._get_ca_predictor(con_fn)
            coils_list, info = samp_fn(
                r_cos, z_sin, reqs, nfp=int(nfp), ncoils=int(ncoils), K=int(K), seed=int(seed),
                minor_radius=minor_radius, bn_target_fn=bn_target_fn,
                k_draw_override=max(int(K), self.k_draw),
                cood_spec=cood_spec, con_params=con_params,
            )
            j_raw = np.asarray(info["j_raw"], dtype=np.float64)
            raw_con = np.asarray(info["raw_con"], dtype=np.float64)
            raw_fe = np.asarray(info["raw_fe"], dtype=np.float64)
            j_sup = np.asarray(info["j_sup"], dtype=np.float64)
            if self.con_rank_weight > 1.0:
                sc_np = (
                    j_sup
                    + 1e3 * (j_raw > 1e-6).astype(np.float64)
                    + 1e4 * (raw_con > 1e-6).astype(np.float64)
                    + 1e3 * (self.con_rank_weight * raw_con + raw_fe)
                )
            else:
                sc_np = j_sup + 1e3 * (j_raw > 1e-6).astype(np.float64)
            cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
            return coils_list, sc_np, cl
        if extra_con_fn is not None or bn_target_fn is not None or cood_spec is not None or con_params is not None:
            raise ValueError(
                f"extra_con_fn, con_params, cood_spec, and bn_target_fn require mode='constraint'; got mode={self.mode!r}."
            )
        import jax
        import jax.numpy as jnp

        st_s = self.steer_steps if steer_steps is None else int(steer_steps)
        wp = self.w_planar if w_planar is None else float(w_planar)
        rq_cond = np.asarray(reqs, dtype=np.float64).copy()
        if self.tighten_loose_reqs:
            rq_cond[0] = max(rq_cond[0], 0.28)
            rq_cond[1] = max(rq_cond[1], 0.45)
            rq_cond[2] = min(rq_cond[2], 6.0)
            rq_cond[3] = min(rq_cond[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, minor_radius=minor_radius)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils),
            axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond,
        )
        glob_c = scfm.make_global_cond(rq_cond, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])
        ctx_p = self._pad_nc(ctx, ncoils)
        phi_p = self._pad_nc(phi_c, ncoils)
        ax_p = self._pad_nc(ax_c, ncoils)
        msk = np.arange(scfm.NC_MAX) < int(ncoils)

        fn = self._get_sampler(int(K), st_s, wp)
        z0 = jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        loc_k, sc_k = fn(
            jnp.asarray(cl["surf_feats"]),
            jnp.asarray(cl["surf_ze"]),
            jnp.asarray(ctx_p),
            jnp.asarray(phi_p),
            jnp.asarray(msk),
            jnp.int32(nfp),
            jnp.asarray(glob_c),
            z0,
            jnp.asarray(ax_p),
            jnp.asarray(cl["surf_xyz"]),
            jnp.asarray(cl["surf_nrm"]),
            jnp.float32(cl["minor_radius_n"]),
            jnp.asarray(rq_cond, jnp.float32),
        )
        loc_k.block_until_ready()
        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        coils_list = [
            scfm.local_to_desc_coils(
                loc_np[j, :ncoils], ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            for j in range(int(K))
        ]
        return coils_list, sc_np, cl

    def init_coils(
        self,
        r_cos: np.ndarray,
        z_sin: np.ndarray,
        reqs: np.ndarray,
        nfp: int,
        ncoils: int,
        seed: int = 0,
        minor_radius: float | None = None,
        sym: bool = True,
        k_samples: int | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        enforce_topology_guard: bool = True,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
        """Generate a single topologically verified coilset `(cx, cy, cz, currents)` + diagnostics."""
        rc, zs, rq = validate_inputs(
            r_cos, z_sin, reqs, nfp=nfp, ncoils=ncoils, sym=sym, max_nfp=self.max_nfp, max_ncoils=self.max_ncoils
        )
        K = self.k_select if k_samples is None else int(k_samples)
        con_key = 0 if (extra_con_fn is None and self.default_extra_con_fn is None) else id(extra_con_fn or self.default_extra_con_fn)
        warm_sig = (self.mode, int(K), int(ncoils), con_key, cood_spec is not None, con_params is not None)
        is_warm = (self.mode in ("fast", "steered")) or (warm_sig in self._warm_keys)
        t0 = time.perf_counter()

        coils_k, sc_k, cl = self._raw_sample_k(
            rc, zs, rq, nfp=int(nfp), ncoils=int(ncoils), K=K, seed=int(seed),
            minor_radius=minor_radius, steer_steps=steer_steps, w_planar=w_planar,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
            con_params=con_params,
        )
        self._warm_keys.add(warm_sig)
        a_phys = float(minor_radius) if (minor_radius is not None and minor_radius > 1e-8) else (cl["minor_radius_n"] * cl["R0"])

        if not enforce_topology_guard:
            best_j = int(np.argmin(sc_k)) if len(sc_k) > 1 else 0
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return coils_k[best_j], {
                "supported": True, "mode": self.mode, "warm_call": is_warm,
                "init_ms": dt_ms, "topo_check_ms": 0.0,
                "k_evaluated": K, "n_topo_valid": None, "fallback_used": False,
                "fp32_deterministic": self.fp32,
            }

        t_topo0 = time.perf_counter()
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=int(nfp), sym=True, n_pts_per_fp=32, n_th=96)

        def _pick_first_valid(c_list, s_arr):
            order = sorted(range(len(c_list)), key=lambda i: float(s_arr[i]) if np.isfinite(s_arr[i]) else float("inf"))
            n_checked = 0
            for idx_i in order:
                n_checked += 1
                cx_i, cy_i, cz_i, cur_i = c_list[idx_i]
                rep_i = check_candidate_topology(
                    cx_i, cy_i, cz_i, cur_i, rc, zs, ax_xyz, nfp=int(nfp), minor_radius=a_phys,
                    sym=True, include_planarity=False,
                )
                if rep_i["topo_ok"]:
                    pts_w, d1_w, d2_w, d3_w = rb.eval_fourier_coils(cx_i, cy_i, cz_i, n_pts=64)
                    pl_w = rb.coil_planarity_metrics(pts_w, minor_radius=a_phys, d1=d1_w, d2=d2_w, d3=d3_w)
                    rep_i["max_dperp_over_a"] = float(pl_w["max_dperp_over_a"])
                    rep_i["max_sigma3_over_a"] = float(pl_w["max_sigma3_over_a"])
                    return idx_i, rep_i, n_checked
            return None, None, n_checked

        best_j, chosen_rep, n_checked = _pick_first_valid(coils_k, sc_k)
        k_eval_total = K
        retried = False

        if best_j is None and K == 1 and self.retry_k_on_topo_fail > 1:
            retried = True
            coils_r, sc_r, _ = self._raw_sample_k(
                rc, zs, rq, nfp=int(nfp), ncoils=int(ncoils), K=self.retry_k_on_topo_fail,
                seed=int(seed) + 77777, minor_radius=minor_radius, steer_steps=steer_steps, w_planar=w_planar,
                extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
                con_params=con_params,
            )
            best_r, rep_r, n_chk_r = _pick_first_valid(coils_r, sc_r)
            k_eval_total += self.retry_k_on_topo_fail
            n_checked += n_chk_r
            if best_r is not None:
                coils_k, best_j, chosen_rep = coils_r, best_r, rep_r

        fallback_used = False
        if best_j is not None and chosen_rep is not None:
            chosen = coils_k[best_j]
        else:
            fallback_used = True
            chosen = rb.circular_offset_init(
                rc, zs, nfp=int(nfp), ncoils=int(ncoils), req_cp=float(rq[1]), minor_radius=a_phys, coil_order=7
            )
            chosen_rep = check_candidate_topology(
                chosen[0], chosen[1], chosen[2], chosen[3], rc, zs, ax_xyz, nfp=int(nfp), minor_radius=a_phys, sym=True
            )

        t_end = time.perf_counter()
        diag = {
            "supported": True,
            "mode": self.mode,
            "warm_call": is_warm,
            "init_ms": (t_end - t0) * 1000.0,
            "topo_check_ms": (t_end - t_topo0) * 1000.0,
            "k_evaluated": k_eval_total,
            "topo_candidates_checked": int(n_checked),
            "retried_on_topo_fail": retried,
            "fallback_used": fallback_used,
            "fp32_deterministic": self.fp32,
            **chosen_rep,
        }
        return chosen, diag

    def init_from_desc(
        self,
        eq,
        ncoils: int,
        reqs: tuple[float, float, float, float] | np.ndarray = (0.35, 0.70, 3.5, 0.01),
        seed: int = 0,
        k_samples: int | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        enforce_topology_guard: bool = True,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
        scale_currents_to_eq: bool = True,
        finite_beta: bool | str = "auto",
    ):
        """Drop-in DESC initializer: `eq_or_surface -> (desc.coils.CoilSet, diagnostics)` (zero `constellaration` dep)."""
        _, r_cos, z_sin, a_val, nfp, sym, is_eq = _extract_desc_surface_and_minor_radius(eq)
        rq_arr = np.asarray(reqs, dtype=np.float64)

        fb_active = False
        beta_vol = 0.0
        xyz_fb = B_eq_fb = Bp_fb = da_fb = None
        bn_fn_use = bn_target_fn

        if is_eq and bn_fn_use is None and self.mode == "constraint" and finite_beta in (True, "auto"):
            want_fb = (finite_beta is True)
            if finite_beta == "auto":
                try:
                    b_try = float(np.asarray(eq.compute("<beta>_vol")["<beta>_vol"]))
                    want_fb = np.isfinite(b_try) and abs(b_try) > 1e-4
                except Exception:
                    want_fb = False
            if want_fb:
                bn_fn_use, xyz_fb, B_eq_fb, Bp_fb, da_fb, beta_vol = _build_desc_finite_beta_context(
                    eq, r_cos, z_sin, nfp=nfp, ncoils=int(ncoils), req_cp=float(rq_arr[1]), a_val=a_val
                )
                fb_active = True

        (cx, cy, cz, cur), diag = self.init_coils(
            r_cos, z_sin, rq_arr,
            nfp=nfp, ncoils=int(ncoils), seed=int(seed),
            minor_radius=a_val, sym=sym,
            k_samples=k_samples, steer_steps=steer_steps, w_planar=w_planar,
            enforce_topology_guard=enforce_topology_guard,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_fn_use, cood_spec=cood_spec,
            con_params=con_params,
        )

        cur_scale_factor = 1.0
        target_b_t = 0.0
        if is_eq and scale_currents_to_eq:
            try:
                cur, cur_scale_factor, target_b_t = _scale_desc_currents_to_eq(
                    eq, cx, cy, cz, cur, nfp=nfp, sym=sym,
                    B_plasma_xyz=Bp_fb, xyz_ref=xyz_fb, B_eq_ref=B_eq_fb, da_ref=da_fb,
                )
            except Exception:
                pass

        diag["finite_beta_active"] = fb_active
        diag["beta_vol"] = float(beta_vol)
        diag["current_scale_amp_factor"] = float(cur_scale_factor)
        diag["target_B_mean_T"] = float(target_b_t)
        cs = rb.build_desc_coilset(cx, cy, cz, cur, nfp=nfp, sym=sym)
        return cs, diag

    def sample_basins_from_desc(
        self,
        eq,
        ncoils: int,
        reqs: tuple[float, float, float, float] | np.ndarray = (0.35, 0.70, 3.5, 0.01),
        k_samples: int = 16,
        min_chamfer_over_a: float = 0.20,
        seed: int = 0,
        w_planar: float | None = None,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
        scale_currents_to_eq: bool = True,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Sample deduplicated, topologically valid distinct coil basins for a DESC equilibrium or surface."""
        _, r_cos, z_sin, a_val, nfp, sym, is_eq = _extract_desc_surface_and_minor_radius(eq)
        rc, zs, rq = validate_inputs(
            r_cos, z_sin, np.asarray(reqs, dtype=np.float64), nfp=nfp, ncoils=ncoils, sym=sym,
            max_nfp=self.max_nfp, max_ncoils=self.max_ncoils,
        )

        coils_k, sc_k, _ = self._raw_sample_k(
            rc, zs, rq, nfp=nfp, ncoils=int(ncoils), K=int(k_samples), seed=int(seed),
            minor_radius=a_val, w_planar=w_planar,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
            con_params=con_params,
        )
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=nfp, sym=True, n_pts_per_fp=32, n_th=96)

        ranked = sorted(range(len(coils_k)), key=lambda i: float(sc_k[i]))
        kept: list[tuple[Any, dict[str, Any]]] = []
        kept_pts: list[np.ndarray] = []
        for idx in ranked:
            cx, cy, cz, cur = coils_k[idx]
            rep = check_candidate_topology(cx, cy, cz, cur, rc, zs, ax_xyz, nfp=nfp, minor_radius=a_val, sym=True)
            if not rep["topo_ok"]:
                continue
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
            if all(
                rb.coilset_chamfer_distance(pts_u, kp, nfp=nfp, sym=True, n_arclength_pts=64, minor_radius=a_val) >= min_chamfer_over_a
                for kp in kept_pts
            ):
                kept_pts.append(pts_u)
                if is_eq and scale_currents_to_eq:
                    try:
                        cur, _, _ = _scale_desc_currents_to_eq(eq, cx, cy, cz, cur, nfp=nfp, sym=True)
                    except Exception:
                        pass
                rep["potential_score"] = float(sc_k[idx])
                rep["sample_idx"] = int(idx)
                kept.append((rb.build_desc_coilset(cx, cy, cz, cur, nfp=nfp, sym=True), rep))
        return kept

    def init_from_simsopt(
        self,
        surface,
        ncoils: int,
        reqs: tuple[float, float, float, float] | np.ndarray = (0.35, 0.70, 3.5, 0.01),
        seed: int = 0,
        minor_radius: float | None = None,
        k_samples: int | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        enforce_topology_guard: bool = True,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
        quadpoints: int = 64,
        fix_first_current: bool = False,
    ) -> tuple[tuple[Any, list[Any], list[Any]], dict[str, Any]]:
        """Drop-in SIMSOPT initializer: `SurfaceRZFourier -> ((coils, base_curves, base_currents), diagnostics)`."""
        r_cos, z_sin, nfp, sym = simsopt_surface_to_rz_arrays(surface)
        a_val = minor_radius
        if a_val is None and hasattr(surface, "minor_radius"):
            try:
                a_val = abs(float(surface.minor_radius()))
            except Exception:
                a_val = None
        (cx, cy, cz, cur), diag = self.init_coils(
            r_cos, z_sin, np.asarray(reqs, dtype=np.float64),
            nfp=nfp, ncoils=int(ncoils), seed=int(seed),
            minor_radius=a_val, sym=sym,
            k_samples=k_samples, steer_steps=steer_steps, w_planar=w_planar,
            enforce_topology_guard=enforce_topology_guard,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
            con_params=con_params,
        )
        sims_bundle = coils_to_simsopt(
            cx, cy, cz, cur, nfp=nfp, sym=sym, quadpoints=int(quadpoints), fix_first_current=bool(fix_first_current)
        )
        return sims_bundle, diag
