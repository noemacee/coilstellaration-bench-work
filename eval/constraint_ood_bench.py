"""Constraint-OOD-Bench v1.0 — Frozen, Dual-Certified Benchmark for General-Purpose Stellarator Coil Generation.

Strictly read-only with respect to `eval/eval_oracle.py`, `eval/research_bench.py`, and all frozen v1.1
`.npz` suites. Designed in alignment with Proxima Fusion's *Stellaris* HTS magnet engineering priorities:

  1. **6 Authentic Reactor Constraint Axes (Dual-Certified Balanced G-ID Holdout QI + G-OOD DESC/QUASR):**
       - Axis 1 (`cad_keepout`): Full-torus (2*nfp*nc) 3D CAD keep-out corridors (equatorial NBI/maintenance
         ports + vertical divertor pumping ducts; zero phi=0 mirror-coil loopholes).
       - Axis 2 (`hts_em_load`): Exact Landreman–Hurwitz–Antonsen (2023) full-torus circular-pack
         (`delta^2 = exp(-1/2) * r_wp^2`) peak conductor surface field `B_surf / B_bar_0` AND normalized
         Lorentz force density `|I x B_reg| / (I_rms * B_bar_0)`.
       - Axis 3 (`rebco_strain`): Singularity-free Centroid-Aligned Winding Frame ReBCO mechanical strain
         combining hard-way curvature `kappa_hard * a` and analytical frame twist `omega_t * a`.
       - Axis 4 (`planar_cost`): Max out-of-plane excursion `max_c d_perp / a` from optimal 3D tilted PCA
         plane + HTS conductor length cap `max_c L_c / a` (prevents coil ballooning).
       - Axis 5 (`composed`): Simultaneous 2- and 3-constraint compositions (`port+planar`, `em+strain`,
         `port+em`, `port+planar+strain`).
       - Axis 6 (`finite_beta`): Real DESC fixed-boundary virtual-casing equilibria (`<beta> = 2.0-4.1%`,
         pure finite-beta + finite-beta + geometric/strain compositions), plus free-boundary VMEC++ hook.

  2. **Zero-Recompile Array-Parameterized JAX Oracle (`ConstraintSpec` pytree):**
     All 6 constraint families share ONE fixed-shape JAX pytree (`active_mask`, `weights`, `port_geom`,
     `div_geom`, `em_caps`, `mech_caps`) — ZERO Python closures, ONE XLA compile per `(nc_pad, n_surf)`!

  3. **Strict Zero-Slack 8-Gate Exact Evaluator & Dual Pre-Freeze Certification:**
     Every frozen instance in `constraint_ood_suite_v1.npz` MUST pass BOTH:
       - Gate A (Certified Feasibility): Explicit stored witness coilset `C_cert` passing DESC 80x80 (`coil_n=200`),
         all 8 physical gates (7 v1.1 + `min|I_c|/I_rms >= 0.40`), and strict 0-slack `[cc,cp,cv,fe]` + active constraints.
       - Gate B (Certified Non-Triviality): Both unconstrained `C_ref` and vacuum `AGLA-Flow v2.5` violate the
         active unseen constraint(s) by >= 15-20% (blocking vacuum free-riding).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval import research_bench as rb
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm


# =============================================================================
# 1. Immutable Constraint-Leakage Taxonomy Contract
# =============================================================================

ALLOWED_TRAIN_AUX_CONSTRAINTS = (
    "arc_length_cap_random",
    "outer_RZ_cryostat_box_random",
    "current_target_random",
    "l2_rms_curvature_random",
    "random_latent_ball",
    "synthetic_low_mn_bn_odd",
)

RESERVED_TEST_ONLY_CONSTRAINTS = (
    "cad_keepout_port_cylinder",
    "cad_keepout_divertor_duct",
    "hts_lha2023_bmax_and_lorentz_force",
    "rebco_centroid_frame_hard_bend_and_twist_strain",
    "pca_max_dperp_planarity_with_length_budget",
    "real_desc_finite_beta_virtual_casing",
    "multi_constraint_compositions",
)

COOD_AXES = (
    "cad_keepout",
    "hts_em_load",
    "rebco_strain",
    "planar_cost",
    "composed",
    "finite_beta",
)

# Fixed-slot order in ConstraintSpec.active_mask[6] and eval_constraint_spec_jax output[8]
SPEC_SLOT_NAMES = ("port_cyl", "div_duct", "hts_em", "rebco_strain", "planar_dperp", "len_cap")
ORACLE_CHANNEL_NAMES = (
    "port_cyl",
    "div_duct",
    "hts_bmax",
    "hts_force",
    "rebco_strain",
    "planar_dperp",
    "len_cap",
    "min_i_floor",
)

MIN_CURRENT_RMS_RATIO_GATE = 0.40
LHA_CIRC_EXP_NEG_HALF = float(math.exp(-0.5))  # exact Landreman-Hurwitz-Antonsen (2023) circular delta^2 / r_wp^2


# =============================================================================
# 2. Fixed-Shape Zero-Recompile ConstraintSpec Pytree & Data Container
# =============================================================================

def make_empty_constraint_spec_np() -> dict[str, np.ndarray]:
    """Create a fixed-shape all-OFF `ConstraintSpec` pytree (zero Python closures -> zero XLA recompiles!).

    Fields:
      - `active_mask`: (6,) float32 — binary 0/1 flags for [port_cyl, div_duct, hts_em, rebco_strain, planar_dperp, len_cap]
      - `weights`:     (6,) float32 — PHR-AL constraint weights per slot
      - `port_geom`:   (8,) float32 — [ox/R0, oy/R0, oz/R0, dx, dy, dz, L_ray/R0 (<=0 => inf half-ray), radius_a]
      - `div_geom`:    (8,) float32 — [ox/R0, oy/R0, oz/R0, dx, dy, dz, L_ray/R0 (<=0 => inf half-ray), radius_a]
      - `em_caps`:     (4,) float32 — [r_wp_over_a, bmax_cap, fl_cap, min_i_ratio]
      - `mech_caps`:   (4,) float32 — [strain_cap, dperp_cap, len_cap_a, pad]
    """
    return {
        "active_mask": np.zeros((6,), dtype=np.float32),
        "weights": np.array([3.0, 3.0, 2.5, 2.5, 2.5, 2.0], dtype=np.float32),
        "port_geom": np.array([1.2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.40], dtype=np.float32),
        "div_geom": np.array([1.0, 0.0, 0.4, 0.0, 0.0, 1.0, 0.0, 0.35], dtype=np.float32),
        "em_caps": np.array([0.08, 3.0, 2.5, MIN_CURRENT_RMS_RATIO_GATE], dtype=np.float32),
        "mech_caps": np.array([4.0, 2.5, 45.0, 0.0], dtype=np.float32),
    }


def build_port_geom_vec(
    r0_over_R0: float,
    z0_over_R0: float,
    phi: float,
    radius_a: float,
    direction: str = "radial",
    l_ray_over_R0: float = 0.0,
) -> np.ndarray:
    """Build an 8-D oriented 3D CAD keep-out half-ray/capsule descriptor in R0-normalized coordinates."""
    cph, sph = math.cos(float(phi)), math.sin(float(phi))
    ox = float(r0_over_R0) * cph
    oy = float(r0_over_R0) * sph
    oz = float(z0_over_R0)
    if direction == "radial":
        dx, dy, dz = cph, sph, 0.0
    elif direction == "vertical_up":
        dx, dy, dz = 0.0, 0.0, 1.0
    elif direction == "vertical_down":
        dx, dy, dz = 0.0, 0.0, -1.0
    else:
        raise ValueError(f"Unknown direction={direction!r}")
    return np.array([ox, oy, oz, dx, dy, dz, float(l_ray_over_R0), float(radius_a)], dtype=np.float32)


def constraint_spec_to_jax(spec_np: dict[str, np.ndarray], dtype=None) -> dict[str, Any]:
    """Convert NumPy `ConstraintSpec` pytree to fixed-shape JAX arrays of given dtype."""
    import jax.numpy as jnp

    dt = jnp.float32 if dtype is None else dtype
    return {k: jnp.asarray(v, dt) for k, v in spec_np.items()}


@dataclass
class ConstraintOODInstance:
    """One dual-certified instance in frozen `Constraint-OOD-Bench v1.0`."""

    instance_id: str
    axis: str  # one of COOD_AXES
    subfamily: str  # e.g., 'port_equatorial', 'divertor_duct', 'port+planar', 'fb_pure', ...
    geom_split: str  # 'G-ID' (holdout QI) or 'G-OOD' (DESC builtin / QUASR)
    source: str
    nfp: int
    ncoils: int
    sym: bool
    minor_radius: float
    R0: float
    r_cos: np.ndarray
    z_sin: np.ndarray
    reqs: np.ndarray  # [req_cc, req_cp, req_cv, req_fe]
    spec: dict[str, np.ndarray]  # fixed-shape ConstraintSpec pytree
    # Reference unconstrained coilset (proves non-triviality!)
    ref_cx: np.ndarray
    ref_cy: np.ndarray
    ref_cz: np.ndarray
    ref_cur: np.ndarray
    # Certified feasible witness coilset (proves strict 0-slack 8-gate feasibility!)
    cert_cx: np.ndarray
    cert_cy: np.ndarray
    cert_cz: np.ndarray
    cert_cur: np.ndarray
    # Optional finite-beta virtual-casing data (populated for Axis 6 `finite_beta`)
    has_finite_beta: bool = False
    beta_avg: float = 0.0
    fb_xyz: np.ndarray | None = None
    fb_nrm: np.ndarray | None = None
    fb_da: np.ndarray | None = None
    fb_B_eq: np.ndarray | None = None
    fb_B_plasma: np.ndarray | None = None
    # Certification metadata (verbatim numbers recorded at freeze time)
    cert_meta: dict[str, Any] = field(default_factory=dict)


def save_constraint_ood_suite_npz(
    path: Path,
    instances: list[ConstraintOODInstance],
    suite_meta: dict[str, Any],
) -> None:
    """Save frozen `Constraint-OOD-Bench v1.0` suite + witnesses cleanly into a single compressed `.npz`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {}
    index: list[dict[str, Any]] = []
    for i, inst in enumerate(instances):
        p = f"c_{i:03d}"
        arrays[f"{p}_r_cos"] = np.asarray(inst.r_cos, dtype=np.float64)
        arrays[f"{p}_z_sin"] = np.asarray(inst.z_sin, dtype=np.float64)
        arrays[f"{p}_reqs"] = np.asarray(inst.reqs, dtype=np.float64)
        for sk, sv in inst.spec.items():
            arrays[f"{p}_spec_{sk}"] = np.asarray(sv, dtype=np.float32)
        arrays[f"{p}_ref_cx"] = np.asarray(inst.ref_cx, dtype=np.float64)
        arrays[f"{p}_ref_cy"] = np.asarray(inst.ref_cy, dtype=np.float64)
        arrays[f"{p}_ref_cz"] = np.asarray(inst.ref_cz, dtype=np.float64)
        arrays[f"{p}_ref_cur"] = np.asarray(inst.ref_cur, dtype=np.float64)
        arrays[f"{p}_cert_cx"] = np.asarray(inst.cert_cx, dtype=np.float64)
        arrays[f"{p}_cert_cy"] = np.asarray(inst.cert_cy, dtype=np.float64)
        arrays[f"{p}_cert_cz"] = np.asarray(inst.cert_cz, dtype=np.float64)
        arrays[f"{p}_cert_cur"] = np.asarray(inst.cert_cur, dtype=np.float64)
        if inst.has_finite_beta and inst.fb_xyz is not None:
            arrays[f"{p}_fb_xyz"] = np.asarray(inst.fb_xyz, dtype=np.float64)
            arrays[f"{p}_fb_nrm"] = np.asarray(inst.fb_nrm, dtype=np.float64)
            arrays[f"{p}_fb_da"] = np.asarray(inst.fb_da, dtype=np.float64)
            arrays[f"{p}_fb_B_eq"] = np.asarray(inst.fb_B_eq, dtype=np.float64)
            arrays[f"{p}_fb_B_plasma"] = np.asarray(inst.fb_B_plasma, dtype=np.float64)
        index.append({
            "prefix": p,
            "instance_id": inst.instance_id,
            "axis": inst.axis,
            "subfamily": inst.subfamily,
            "geom_split": inst.geom_split,
            "source": inst.source,
            "nfp": int(inst.nfp),
            "ncoils": int(inst.ncoils),
            "sym": bool(inst.sym),
            "minor_radius": float(inst.minor_radius),
            "R0": float(inst.R0),
            "has_finite_beta": bool(inst.has_finite_beta),
            "beta_avg": float(inst.beta_avg),
            "cert_meta": inst.cert_meta,
        })
    arrays["__index_json__"] = np.array(json.dumps(index))
    arrays["__meta_json__"] = np.array(json.dumps(suite_meta))
    np.savez_compressed(path, **arrays)


def load_constraint_ood_suite_npz(path: Path) -> tuple[list[ConstraintOODInstance], dict[str, Any]]:
    """Load frozen `Constraint-OOD-Bench v1.0` suite + metadata from `.npz`."""
    d = np.load(path, allow_pickle=False)
    index = json.loads(str(d["__index_json__"]))
    meta = json.loads(str(d["__meta_json__"]))
    spec_keys = tuple(make_empty_constraint_spec_np().keys())
    out: list[ConstraintOODInstance] = []
    for row in index:
        p = row["prefix"]
        spec = {sk: np.array(d[f"{p}_spec_{sk}"], dtype=np.float32) for sk in spec_keys}
        has_fb = bool(row.get("has_finite_beta", False))
        out.append(
            ConstraintOODInstance(
                instance_id=row["instance_id"],
                axis=row["axis"],
                subfamily=row["subfamily"],
                geom_split=row["geom_split"],
                source=row["source"],
                nfp=int(row["nfp"]),
                ncoils=int(row["ncoils"]),
                sym=bool(row["sym"]),
                minor_radius=float(row["minor_radius"]),
                R0=float(row["R0"]),
                r_cos=np.array(d[f"{p}_r_cos"], dtype=np.float64),
                z_sin=np.array(d[f"{p}_z_sin"], dtype=np.float64),
                reqs=np.array(d[f"{p}_reqs"], dtype=np.float64),
                spec=spec,
                ref_cx=np.array(d[f"{p}_ref_cx"], dtype=np.float64),
                ref_cy=np.array(d[f"{p}_ref_cy"], dtype=np.float64),
                ref_cz=np.array(d[f"{p}_ref_cz"], dtype=np.float64),
                ref_cur=np.array(d[f"{p}_ref_cur"], dtype=np.float64),
                cert_cx=np.array(d[f"{p}_cert_cx"], dtype=np.float64),
                cert_cy=np.array(d[f"{p}_cert_cy"], dtype=np.float64),
                cert_cz=np.array(d[f"{p}_cert_cz"], dtype=np.float64),
                cert_cur=np.array(d[f"{p}_cert_cur"], dtype=np.float64),
                has_finite_beta=has_fb,
                beta_avg=float(row.get("beta_avg", 0.0)),
                fb_xyz=np.array(d[f"{p}_fb_xyz"], dtype=np.float64) if has_fb else None,
                fb_nrm=np.array(d[f"{p}_fb_nrm"], dtype=np.float64) if has_fb else None,
                fb_da=np.array(d[f"{p}_fb_da"], dtype=np.float64) if has_fb else None,
                fb_B_eq=np.array(d[f"{p}_fb_B_eq"], dtype=np.float64) if has_fb else None,
                fb_B_plasma=np.array(d[f"{p}_fb_B_plasma"], dtype=np.float64) if has_fb else None,
                cert_meta=dict(row.get("cert_meta", {})),
            )
        )
    return out, meta


# =============================================================================
# 3. Exact Independent float64 NumPy Physics Evaluators (Zero-Slack Ground Truth)
# =============================================================================

def eval_cad_keepout_np(
    pts_all: np.ndarray,
    geom_vec: np.ndarray,
    R0: float,
    minor_radius: float,
) -> float:
    """Exact minimum Euclidean clearance (in units of `a`) across ALL `2*nfp*nc` full-torus coils."""
    orig = np.asarray(geom_vec[0:3], dtype=np.float64) * float(R0)
    dir_v = np.asarray(geom_vec[3:6], dtype=np.float64)
    dn = float(np.linalg.norm(dir_v))
    dir_v = dir_v / max(dn, 1e-12)
    l_ray = float(geom_vec[6]) * float(R0)

    rel = pts_all - orig[None, None, :]
    s_proj = np.sum(rel * dir_v[None, None, :], axis=-1)
    if l_ray > 1e-9:
        s_proj = np.clip(s_proj, 0.0, l_ray)
    else:
        s_proj = np.maximum(s_proj, 0.0)
    closest = orig[None, None, :] + s_proj[:, :, None] * dir_v[None, None, :]
    d_min = float(np.min(np.linalg.norm(pts_all - closest, axis=-1)))
    return d_min / max(float(minor_radius), 1e-12)


def eval_rebco_centroid_strain_np(
    pts: np.ndarray,
    d1: np.ndarray,
    d2: np.ndarray,
    minor_radius: float,
) -> dict[str, float]:
    """Singularity-free Centroid-Aligned Winding Frame ReBCO tape mechanical strain (Singh et al. 2020).

    Analytical exact derivatives (no 3rd derivatives, zero inflection singularity):
      u_perp = (r - r_bar) - ((r - r_bar) . t_hat) t_hat,   u_hat = u_perp / |u_perp|,   v_hat = t_hat x u_hat
      kappa_hard = (dt_hat/ds) . v_hat
      omega_t    = (du_hat/ds) . v_hat = -((r - r_bar) . t_hat) / |u_perp| * kappa_hard
      eta_strain = sqrt((kappa_hard * a)^2 + (omega_t * a)^2)
    Identically 0.0 on any planar coil of any shape (circle, D, bean).
    """
    a = max(float(minor_radius), 1e-12)
    spd = np.linalg.norm(d1, axis=-1)  # (NC, P)
    spd_safe = np.maximum(spd, 1e-12)
    t_hat = d1 / spd_safe[:, :, None]

    # Arclength-weighted coil centroid (invariant to curve parameterization)
    w_s = spd / np.maximum(np.sum(spd, axis=-1, keepdims=True), 1e-12)
    r_bar = np.sum(w_s[:, :, None] * pts, axis=1, keepdims=True)
    d_vec = pts - r_bar

    # Curvature vector dt_hat / ds
    d2_perp = d2 - np.sum(d2 * t_hat, axis=-1, keepdims=True) * t_hat
    t_s = d2_perp / (spd_safe[:, :, None] ** 2)

    # Centroid radial unit vector u_hat & binormal v_hat = t_hat x u_hat
    dt_dot = np.sum(d_vec * t_hat, axis=-1, keepdims=True)
    u_perp = d_vec - dt_dot * t_hat
    u_norm = np.maximum(np.linalg.norm(u_perp, axis=-1, keepdims=True), 1e-12 * a)
    u_hat = u_perp / u_norm
    v_hat = np.cross(t_hat, u_hat)

    kappa_hard_a = np.sum(t_s * v_hat, axis=-1) * a
    omega_t_a = -(dt_dot[..., 0] / u_norm[..., 0]) * kappa_hard_a
    eta_strain = np.sqrt(kappa_hard_a ** 2 + omega_t_a ** 2)

    return {
        "max_strain": float(np.max(eta_strain)),
        "rms_strain": float(np.sqrt(np.mean(eta_strain ** 2))),
        "max_kappa_hard_a": float(np.max(np.abs(kappa_hard_a))),
        "max_omega_t_a": float(np.max(np.abs(omega_t_a))),
    }


def eval_lha2023_hts_em_np(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    surf_xyz: np.ndarray,
    surf_da: np.ndarray,
    nfp: int,
    minor_radius: float,
    r_wp_over_a: float = 0.08,
    sym: bool = True,
    n_pts: int = 160,
) -> dict[str, float]:
    """Exact full-torus Landreman–Hurwitz–Antonsen (2023) finite-build circular-pack B_surf/B_0 & Lorentz force.

    Uses exact circular cross-section self-force regularization `delta^2 = exp(-1/2) * r_wp^2` matching
    `simsopt.field.force.regularization_circ(r_wp)`, evaluated over ALL `2*nfp*nc` symmetry-expanded coils.
    Scale-invariant in BOTH global current scaling `I -> alpha*I` and length scaling `r -> lambda*r`!
    """
    a = max(float(minor_radius), 1e-12)
    r_wp = max(float(r_wp_over_a) * a, 1e-8)
    delta2_self = LHA_CIRC_EXP_NEG_HALF * (r_wp ** 2)
    eps2_mut = (1e-4 * a) ** 2

    pts_u, d1_u, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts)  # (NC, P, 3)
    nc = pts_u.shape[0]
    dt_p = 2.0 * math.pi / float(n_pts)
    dl_u = d1_u * dt_p
    cur_u = np.asarray(cur, dtype=np.float64)

    # Full-torus symmetry expansion (positions, tangent line elements, signed currents)
    nfp_i = int(nfp)
    S = 2 * nfp_i if sym else nfp_i
    R_mats = []
    s_signs = []
    for k in range(nfp_i):
        ang = 2.0 * math.pi * k / float(nfp_i)
        ca_, sa_ = math.cos(ang), math.sin(ang)
        Rz = np.array([[ca_, -sa_, 0.0], [sa_, ca_, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        R_mats.append(Rz)
        s_signs.append(1.0)
        if sym:
            Mref = np.diag([1.0, -1.0, -1.0])
            R_mats.append(Rz @ Mref)
            s_signs.append(-1.0)
    R_arr = np.stack(R_mats, axis=0)  # (S, 3, 3)
    s_arr = np.asarray(s_signs, dtype=np.float64)  # (S,)

    pts_all = np.einsum("sij,cpj->scpi", R_arr, pts_u)  # (S, NC, P, 3)
    dl_all = np.einsum("sij,cpj->scpi", R_arr, dl_u)
    I_all = (s_arr[:, None] * cur_u[None, :])[:, :, None, None]  # (S, NC, 1, 1)
    Idl_flat = (dl_all * I_all).reshape(-1, 3)  # (S*NC*P, 3)
    r_flat = pts_all.reshape(-1, 3)  # (S*NC*P, 3)
    slot_flat = np.repeat(np.arange(S * nc), n_pts)  # unique coil slot 0..NC-1 is s=0!

    # 1. Exact area-weighted mean boundary |B_0| in mu0/(4*pi) = 1 units
    sx = np.asarray(surf_xyz, dtype=np.float64)  # (N_s, 3)
    w_da = np.maximum(np.asarray(surf_da, dtype=np.float64), 1e-16)
    w_da = w_da / np.sum(w_da)
    # Chunked Biot-Savart on surface for memory safety
    B_surf_vec = np.zeros_like(sx)
    blk = 256
    for i0 in range(0, sx.shape[0], blk):
        q = sx[i0 : i0 + blk]  # (B, 3)
        diff = q[:, None, :] - r_flat[None, :, :]  # (B, M, 3)
        r2 = np.sum(diff * diff, axis=-1) + eps2_mut
        inv_r3 = 1.0 / (r2 * np.sqrt(r2))
        B_surf_vec[i0 : i0 + blk] = np.einsum("bmj,bm->bj", np.cross(Idl_flat[None, :, :], diff), inv_r3)
    B_bar_0 = float(np.sum(w_da * np.linalg.norm(B_surf_vec, axis=-1)))
    B_bar_0 = max(B_bar_0, 1e-12)

    # 2. Regularized self + exact full-torus mutual field at every point of each unique half-period coil
    spd_u = np.maximum(np.linalg.norm(d1_u, axis=-1, keepdims=True), 1e-12)
    t_u = d1_u / spd_u
    I_rms = max(float(np.sqrt(np.mean(cur_u ** 2))), 1e-12)

    b_surf_max = 0.0
    f_lor_max = 0.0
    f_lor_rms_acc = 0.0
    for ci in range(nc):
        qi = pts_u[ci]  # (P, 3)
        diff = qi[:, None, :] - r_flat[None, :, :]  # (P, M, 3)
        r2 = np.sum(diff * diff, axis=-1)
        is_self = (slot_flat == ci)[None, :]
        reg2 = np.where(is_self, delta2_self, eps2_mut)
        inv_r3 = 1.0 / ((r2 + reg2) * np.sqrt(r2 + reg2))
        B_reg = np.einsum("pmj,pm->pj", np.cross(Idl_flat[None, :, :], diff), inv_r3)  # (P, 3)

        # Decompose into B_parallel and B_perp relative to coil tangent
        b_par = np.sum(B_reg * t_u[ci], axis=-1, keepdims=True)
        b_perp_vec = B_reg - b_par * t_u[ci]
        b_perp_mag = np.linalg.norm(b_perp_vec, axis=-1)
        # Circular conductor surface self-field in mu0/(4*pi)=1 units: mu0*|I|/(2*pi*r_wp) = 2*|I|/r_wp
        b_wire = 2.0 * abs(float(cur_u[ci])) / r_wp
        b_surf_c = np.sqrt((b_perp_mag + b_wire) ** 2 + (b_par[:, 0]) ** 2) / B_bar_0

        # Lorentz force per unit length normalized by (I_rms * B_bar_0)
        f_vec = float(cur_u[ci]) * np.cross(t_u[ci], B_reg)
        f_norm = np.linalg.norm(f_vec, axis=-1) / (I_rms * B_bar_0)

        b_surf_max = max(b_surf_max, float(np.max(b_surf_c)))
        f_lor_max = max(f_lor_max, float(np.max(f_norm)))
        f_lor_rms_acc += float(np.mean(f_norm ** 2))

    min_i_ratio = float(np.min(np.abs(cur_u)) / I_rms)
    return {
        "b_surf_max": b_surf_max,
        "f_lorentz_max": f_lor_max,
        "f_lorentz_rms": float(math.sqrt(f_lor_rms_acc / max(nc, 1))),
        "B_bar_0_unit": B_bar_0,
        "min_i_rms_ratio": min_i_ratio,
    }


def verify_constraint_ood_exact_np(
    inst: ConstraintOODInstance,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    eq=None,
    ax_xyz: np.ndarray | None = None,
    surf_m: int = 80,
    surf_n: int = 80,
    coil_n: int = 200,
) -> dict[str, Any]:
    """Strict 0-slack, 8-gate full-torus exact verifier for any `ConstraintOODInstance`.

    Enforces:
      - Exact DESC `LinearGrid(80, 80)` (`coil_n=200`) `[cc, cp, cv, fe]` (and exact finite-beta
        `max |B_coil_phys + B_plasma . n| / |B_eq|` when `inst.has_finite_beta` is True!)
      - All 8 hard physical gates: 7 v1.1 gates (`Lk`, `outside_plasma`, `SI`, `anti_cusp`,
        `cur_bal<=3.0 & net_eff>=0.5`, `L/a<=80`, `non_degenerate |B|`) + 8th gate `min|I_c|/I_rms >= 0.40`.
      - Exact 0-slack verification of EVERY active constraint in `inst.spec["active_mask"]`.
    """
    from desc.equilibrium import Equilibrium

    if eq is None:
        eq = Equilibrium(
            surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym),
            check_orientation=False,
            ensure_nested=False,
        )
    if ax_xyz is None:
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)

    ev = rb.evaluate_coilset_desc_full(
        eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs,
        nfp=inst.nfp, sym=inst.sym, surf_m=surf_m, surf_n=surf_n, coil_n=coil_n,
        check_linking=True, check_outside_plasma=True, check_self_intersection=True,
        axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
    )

    # 8th anti-cheating gate: min|I_c| / I_rms >= 0.40 (prevents current collapse on a single coil!)
    cur_u = np.asarray(cur, dtype=np.float64)
    i_rms = max(float(np.sqrt(np.mean(cur_u ** 2))), 1e-12)
    min_i_ratio = float(np.min(np.abs(cur_u)) / i_rms)
    min_i_floor = float(inst.spec["em_caps"][3]) if inst.spec["em_caps"][3] > 0.0 else MIN_CURRENT_RMS_RATIO_GATE
    min_i_ok = bool(min_i_ratio >= min_i_floor)
    all_8_gates = bool(ev["all_physical_gates_passed"] and min_i_ok)

    # Finite-beta exact normal field override when inst.has_finite_beta is True
    fe_vac = float(ev["max_normalized_field_error"])
    fe_eff = fe_vac
    fe_beta_rms = float(ev["bn_rms"])
    if inst.has_finite_beta and inst.fb_xyz is not None:
        from desc.grid import LinearGrid

        cs_desc = rb.build_desc_coilset(cx, cy, cz, cur, nfp=inst.nfp, sym=inst.sym)
        B_c = np.asarray(
            cs_desc.compute_magnetic_field(inst.fb_xyz, source_grid=LinearGrid(N=int(coil_n)), basis="xyz"),
            dtype=np.float64,
        )
        # Auto-align sign & optimal current magnitude against exact B_eq - B_plasma
        w = np.maximum(inst.fb_da, 1e-16)
        w = w / np.sum(w)
        B_coil_eq = inst.fb_B_eq - inst.fb_B_plasma
        dot_s = float(np.sum(w * np.sum(B_c * B_coil_eq, axis=-1)))
        s_tor = 1.0 if dot_s >= 0.0 else -1.0
        bbar_eq = float(np.sum(w * np.linalg.norm(B_coil_eq, axis=-1)))
        bbar_c = max(float(np.sum(w * np.linalg.norm(B_c, axis=-1))), 1e-12)
        B_tot = B_c * (s_tor * bbar_eq / bbar_c) + inst.fb_B_plasma
        bn_tot = np.abs(np.sum(B_tot * inst.fb_nrm, axis=-1)) / np.maximum(np.linalg.norm(inst.fb_B_eq, axis=-1), 1e-8)
        fe_eff = float(np.max(bn_tot))
        fe_beta_rms = float(np.sqrt(np.sum(w * bn_tot * bn_tot)))

    rq = np.asarray(inst.reqs, dtype=np.float64)
    cc_ok = bool(ev["min_normalized_coil_to_coil_distance"] >= rq[0])
    cp_ok = bool(ev["min_normalized_coil_to_plasma_distance"] >= rq[1])
    cv_ok = bool(ev["max_normalized_coil_curvature"] <= rq[2])
    fe_ok = bool(fe_eff <= rq[3])
    base_strict = bool(cc_ok and cp_ok and cv_ok and fe_ok)
    base_phys_strict = bool(base_strict and all_8_gates)

    # Evaluate exact active unseen constraints (strict 0-slack, high-res coil_n=200!)
    pts_u, d1_u, d2_u, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=coil_n)
    pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=inst.nfp, sym=inst.sym)
    am = np.asarray(inst.spec["active_mask"], dtype=np.float64)

    con_metrics: dict[str, float] = {}
    con_rel_viols: dict[str, float] = {}
    con_passes: dict[str, bool] = {}

    if am[0] > 0.5:
        d_port = eval_cad_keepout_np(pts_all, inst.spec["port_geom"], R0=inst.R0, minor_radius=inst.minor_radius)
        r_req = float(inst.spec["port_geom"][7])
        con_metrics["port_min_d_a"] = d_port
        con_rel_viols["port_cyl"] = max(0.0, (r_req - d_port) / max(r_req, 1e-6))
        con_passes["port_cyl"] = bool(d_port >= r_req)

    if am[1] > 0.5:
        d_div = eval_cad_keepout_np(pts_all, inst.spec["div_geom"], R0=inst.R0, minor_radius=inst.minor_radius)
        r_req = float(inst.spec["div_geom"][7])
        con_metrics["div_min_d_a"] = d_div
        con_rel_viols["div_duct"] = max(0.0, (r_req - d_div) / max(r_req, 1e-6))
        con_passes["div_duct"] = bool(d_div >= r_req)

    if am[2] > 0.5:
        cl_s = scfm.extract_surface_cloud(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym, n_th=20, n_ze=24, minor_radius=inst.minor_radius, canonical_arclength=False)
        em_m = eval_lha2023_hts_em_np(
            cx, cy, cz, cur_u,
            surf_xyz=cl_s["surf_xyz"] * inst.R0,
            surf_da=cl_s["surf_da"],
            nfp=inst.nfp, minor_radius=inst.minor_radius,
            r_wp_over_a=float(inst.spec["em_caps"][0]), sym=inst.sym, n_pts=min(coil_n, 160),
        )
        b_cap = float(inst.spec["em_caps"][1])
        f_cap = float(inst.spec["em_caps"][2])
        con_metrics["b_surf_max"] = em_m["b_surf_max"]
        con_metrics["f_lorentz_max"] = em_m["f_lorentz_max"]
        vb = max(0.0, (em_m["b_surf_max"] - b_cap) / max(b_cap, 1e-6))
        vf = max(0.0, (em_m["f_lorentz_max"] - f_cap) / max(f_cap, 1e-6))
        con_rel_viols["hts_bmax"] = vb
        con_rel_viols["hts_force"] = vf
        con_passes["hts_em"] = bool((em_m["b_surf_max"] <= b_cap) and (em_m["f_lorentz_max"] <= f_cap))

    if am[3] > 0.5:
        st_m = eval_rebco_centroid_strain_np(pts_u, d1_u, d2_u, minor_radius=inst.minor_radius)
        s_cap = float(inst.spec["mech_caps"][0])
        con_metrics["rebco_strain_max"] = st_m["max_strain"]
        con_metrics["rebco_kappa_hard_max"] = st_m["max_kappa_hard_a"]
        con_metrics["rebco_omega_t_max"] = st_m["max_omega_t_a"]
        con_rel_viols["rebco_strain"] = max(0.0, (st_m["max_strain"] - s_cap) / max(s_cap, 1e-6))
        con_passes["rebco_strain"] = bool(st_m["max_strain"] <= s_cap)

    if am[4] > 0.5:
        pl_inst = rb.coil_planarity_metrics(pts_u, minor_radius=inst.minor_radius, d1=d1_u, d2=d2_u)
        dperp = float(pl_inst["max_dperp_over_a"])
        dp_cap = float(inst.spec["mech_caps"][1])
        con_metrics["max_dperp_over_a"] = dperp
        con_metrics["max_sigma3_over_a"] = float(pl_inst["max_sigma3_over_a"])
        con_rel_viols["planar_dperp"] = max(0.0, (dperp - dp_cap) / max(dp_cap, 1e-6))
        con_passes["planar_dperp"] = bool(dperp <= dp_cap)

    if am[5] > 0.5:
        dt_p = 2.0 * math.pi / float(coil_n)
        lens_a = np.sum(np.linalg.norm(d1_u, axis=-1), axis=-1) * dt_p / max(inst.minor_radius, 1e-12)
        max_len_a = float(np.max(lens_a))
        l_cap = float(inst.spec["mech_caps"][2])
        con_metrics["max_len_over_a"] = max_len_a
        con_rel_viols["len_cap"] = max(0.0, (max_len_a - l_cap) / max(l_cap, 1e-6))
        con_passes["len_cap"] = bool(max_len_a <= l_cap)

    if inst.has_finite_beta:
        con_metrics["fe_beta_max"] = fe_eff
        con_metrics["fe_beta_rms"] = fe_beta_rms
        con_rel_viols["finite_beta_fe"] = max(0.0, (fe_eff - rq[3]) / max(rq[3], 1e-6))
        con_passes["finite_beta_fe"] = fe_ok

    con_all_ok = bool(all(con_passes.values())) if con_passes else True
    max_con_rel_viol = float(max(con_rel_viols.values())) if con_rel_viols else 0.0
    comb_strict = bool(base_phys_strict and con_all_ok)

    # Smooth continuous constrained score in [0, 1] (penalizes BOTH base and unseen constraint violations)
    base_v = (
        max(0.0, (rq[0] - ev["min_normalized_coil_to_coil_distance"]) / max(rq[0], 1e-6))
        + max(0.0, (rq[1] - ev["min_normalized_coil_to_plasma_distance"]) / max(rq[1], 1e-6))
        + max(0.0, (ev["max_normalized_coil_curvature"] - rq[2]) / max(rq[2], 1e-6))
        + max(0.0, (fe_eff - rq[3]) / max(rq[3], 1e-6))
    )
    unseen_v = float(sum(con_rel_viols.values()))
    comb_score = float(math.exp(-2.0 * (base_v + unseen_v))) if all_8_gates else float(0.25 * math.exp(-2.0 * (base_v + unseen_v)))

    return {
        "instance_id": inst.instance_id,
        "axis": inst.axis,
        "subfamily": inst.subfamily,
        "geom_split": inst.geom_split,
        "comb_strict": comb_strict,
        "con_strict": con_all_ok,
        "base_phys_strict": base_phys_strict,
        "base_strict": base_strict,
        "comb_score": comb_score,
        "base_score": float(ev["score"]),
        "max_con_rel_viol": max_con_rel_viol,
        "fe": fe_eff,
        "fe_vac": fe_vac,
        "cc": float(ev["min_normalized_coil_to_coil_distance"]),
        "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
        "cv": float(ev["max_normalized_coil_curvature"]),
        "min_i_rms_ratio": min_i_ratio,
        "all_8_gates": all_8_gates,
        "Lk": bool(ev["linking"]["linking_passed"]),
        "SI": bool(ev["physical_gates"]["no_self_intersection"]),
        "outside_plasma": bool(ev["physical_gates"]["coils_outside_plasma"]),
        "anti_cusp": bool(ev["physical_gates"]["anti_cusp_ok"]),
        "cur_bal": bool(ev["physical_gates"]["current_balance_ok"]),
        "min_i_ok": min_i_ok,
        "con_metrics": con_metrics,
        "con_rel_viols": con_rel_viols,
        "con_passes": con_passes,
        "mean_length_over_a": float(ev["planarity"]["mean_length_over_a"]),
        "max_dperp_over_a": float(ev["planarity"]["max_dperp_over_a"]),
    }


# =============================================================================
# 4. Zero-Recompile Differentiable JAX Oracle (Blackwell sm_120 NaN-Safe!)
# =============================================================================

def eval_constraint_spec_jax(
    C,
    cur,
    mask_c,
    nfp,
    a,
    surf_xyz,
    surf_da,
    cood_spec: dict[str, Any],
    B_g_j,
    dB_g_j,
    d2B_g_j,
    R_sym,
    s_sym,
    m_sym,
):
    """Evaluate all 6 Constraint-OOD-Bench v1.0 axes from a fixed-shape JAX pytree (ZERO closure recompiles!).

    Returns `(c_vec_8, w_vec_8)` matching `ORACLE_CHANNEL_NAMES`:
      `[port_cyl, div_duct, hts_bmax, hts_force, rebco_strain, planar_dperp, len_cap, min_i_floor]`.
    100% smooth, scale-invariant, full-torus (`2*nfp*nc`), Blackwell `sm_120` NaN-safe (stop_gradient argmax),
    and supports BOTH `jax.value_and_grad` AND `jax.jvp` (even on perfect circles!).
    """
    import jax
    import jax.numpy as jnp

    dt = C.dtype
    p_geom = int(B_g_j.shape[0])
    nc_cur = int(C.shape[0])
    m_f = mask_c.astype(dt)
    n_act = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, dt))

    am = jnp.asarray(cood_spec["active_mask"], dt)  # (6,)
    wt = jnp.asarray(cood_spec["weights"], dt)      # (6,)
    any_active = jnp.asarray(jnp.sum(am) > 0.5, dt)

    p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)     # (NC, P, 3)
    d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)   # (NC, P, 3)
    d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)  # (NC, P, 3)

    # Full-torus expansion (S, NC, P, 3) with exact symmetry mask w_sc
    p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g)
    w_sc = m_sym[:, None] * m_f[None, :]  # (S, NC)
    m_sc_bool = w_sc > 0.5

    def _rms_max_exc(exc_arr, valid_bool):
        vf = valid_bool.astype(dt)
        n_v = jnp.maximum(jnp.sum(vf), jnp.asarray(1.0, dt))
        rms_v = jnp.maximum(
            jnp.sqrt(jnp.sum(vf * exc_arr * exc_arr) / n_v + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt),
            jnp.asarray(0.0, dt),
        )
        flat = jnp.where(valid_bool, exc_arr, jnp.asarray(0.0, dt)).reshape(-1)
        idx_m = jax.lax.stop_gradient(jnp.argmax(flat))
        max_v = flat[idx_m]
        return jnp.asarray(0.5, dt) * (rms_v + max_v)

    # ---- Slots 0 & 1: Full-Torus 3D CAD Keep-Out Capsule / Half-Ray ----
    def _eval_cad(geom_vec):
        gv = jnp.asarray(geom_vec, dt)
        orig = gv[0:3]
        dv = gv[3:6]
        dv = dv / jnp.sqrt(jnp.sum(dv * dv) + jnp.asarray(1e-12, dt))
        l_ray = gv[6]
        r_req = jnp.maximum(gv[7], jnp.asarray(0.05, dt))
        rel = p_all - orig[None, None, None, :]
        s_raw = jnp.sum(rel * dv[None, None, None, :], axis=-1)
        s_proj = jnp.where(l_ray > jnp.asarray(1e-6, dt), jnp.clip(s_raw, jnp.asarray(0.0, dt), l_ray), jnp.maximum(s_raw, jnp.asarray(0.0, dt)))
        closest = orig[None, None, None, :] + s_proj[:, :, :, None] * dv[None, None, None, :]
        d_a = jnp.sqrt(jnp.sum((p_all - closest) ** 2, axis=-1) + (jnp.asarray(1e-4, dt) * a) ** 2) / a
        # Slight internal margin 1.03x so discrete optimization cleanly clears exact 0-slack threshold
        r_tgt = r_req * jnp.asarray(1.03, dt)
        exc = jnp.maximum(r_tgt - d_a, jnp.asarray(0.0, dt)) / r_req
        return _rms_max_exc(exc, m_sc_bool[:, :, None] & jnp.ones((1, 1, p_geom), dtype=bool))

    c_port = am[0] * _eval_cad(cood_spec["port_geom"])
    c_div = am[1] * _eval_cad(cood_spec["div_geom"])

    # ---- Slot 2 -> Channels 2 & 3: Full-Torus LHA (2023) Finite-Build HTS B_surf/B_0 & Lorentz Force ----
    em_caps = jnp.asarray(cood_spec["em_caps"], dt)
    r_wp_over_a = jnp.maximum(em_caps[0], jnp.asarray(0.01, dt))
    bmax_cap = jnp.maximum(em_caps[1], jnp.asarray(0.5, dt))
    fl_cap = jnp.maximum(em_caps[2], jnp.asarray(0.2, dt))
    min_i_req = jnp.maximum(em_caps[3], jnp.asarray(0.1, dt))

    def _eval_em_active(_args):
        p_g_in, d1_in, p_all_in, cur_in = _args
        r_wp = r_wp_over_a * a
        delta2_self = jnp.asarray(LHA_CIRC_EXP_NEG_HALF, dt) * (r_wp * r_wp)
        eps2_mut = (jnp.asarray(1e-4, dt) * a) ** 2
        dt_p = jnp.asarray(2.0 * math.pi / float(p_geom), dt)

        dl_u = d1_in * dt_p
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_u)
        I_all = (s_sym[:, None] * cur_in[None, :] * w_sc)[:, :, None, None]
        Idl_flat = (dl_all * I_all).reshape(-1, 3)
        r_flat = p_all_in.reshape(-1, 3)
        slot_flat = jnp.repeat(jnp.arange(R_sym.shape[0] * nc_cur), p_geom)

        # Area-weighted mean boundary |B_0| on surf_xyz (same mu0/(4*pi)=1 convention)
        diff_s = surf_xyz[:, None, :] - r_flat[None, :, :]
        r2_s = jnp.sum(diff_s * diff_s, axis=-1) + eps2_mut
        inv_r3_s = jax.lax.rsqrt(r2_s) / r2_s
        B_s = jnp.einsum("qm,qmj->qj", inv_r3_s, jnp.cross(Idl_flat[None, :, :], diff_s))
        w_da = jnp.maximum(surf_da, jnp.asarray(1e-12, dt))
        w_da = w_da / jnp.maximum(jnp.sum(w_da), jnp.asarray(1e-12, dt))
        B_bar_0 = jnp.maximum(jnp.sum(w_da * jnp.sqrt(jnp.sum(B_s * B_s, axis=-1) + jnp.asarray(1e-12, dt))), jnp.asarray(1e-6, dt))

        spd_u = jnp.sqrt(jnp.sum(d1_in * d1_in, axis=-1, keepdims=True) + (jnp.asarray(1e-4, dt) * a) ** 2)
        t_u = d1_in / spd_u
        I_rms = jnp.sqrt(jnp.sum(m_f * cur_in * cur_in) / n_act + jnp.asarray(1e-10, dt))

        @jax.checkpoint
        def _em_coil(ci):
            qi = p_g_in[ci]  # (P, 3)
            diff = qi[:, None, :] - r_flat[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1)
            is_self = (slot_flat == ci)[None, :]
            reg2 = jnp.where(is_self, delta2_self, eps2_mut)
            r2_r = r2 + reg2
            inv_r3 = jax.lax.rsqrt(r2_r) / r2_r
            B_reg = jnp.einsum("pm,pmj->pj", inv_r3, jnp.cross(Idl_flat[None, :, :], diff))

            b_par = jnp.sum(B_reg * t_u[ci], axis=-1, keepdims=True)
            b_perp2 = jnp.sum((B_reg - b_par * t_u[ci]) ** 2, axis=-1)
            b_perp = jnp.sqrt(b_perp2 + jnp.asarray(1e-12, dt))
            b_wire = jnp.asarray(2.0, dt) * jnp.sqrt(cur_in[ci] * cur_in[ci] + jnp.asarray(1e-10, dt)) / r_wp
            b_surf = jnp.sqrt((b_perp + b_wire) ** 2 + b_par[:, 0] ** 2 + jnp.asarray(1e-12, dt)) / B_bar_0

            f_vec = cur_in[ci] * jnp.cross(t_u[ci], B_reg)
            f_norm = jnp.sqrt(jnp.sum(f_vec * f_vec, axis=-1) + jnp.asarray(1e-12, dt)) / (I_rms * B_bar_0)
            return b_surf, f_norm

        b_surf_all, f_norm_all = jax.vmap(_em_coil)(jnp.arange(nc_cur))
        exc_b = jnp.maximum(b_surf_all - bmax_cap * jnp.asarray(0.97, dt), jnp.asarray(0.0, dt)) / bmax_cap
        exc_f = jnp.maximum(f_norm_all - fl_cap * jnp.asarray(0.97, dt), jnp.asarray(0.0, dt)) / fl_cap
        m_cp = mask_c[:, None] & jnp.ones((1, p_geom), dtype=bool)
        return _rms_max_exc(exc_b, m_cp), _rms_max_exc(exc_f, m_cp)

    def _eval_em_zero(_args):
        z = jnp.asarray(0.0, dt)
        return z, z

    c_bmax, c_force = jax.lax.cond(am[2] > jnp.asarray(0.5, dt), _eval_em_active, _eval_em_zero, (p_g, d1_g, p_all, cur))

    # ---- Slot 3 -> Channel 4: Smooth Centroid-Aligned Frame ReBCO Mechanical Strain ----
    mech_caps = jnp.asarray(cood_spec["mech_caps"], dt)
    strain_cap = jnp.maximum(mech_caps[0], jnp.asarray(0.2, dt))
    dperp_cap = jnp.maximum(mech_caps[1], jnp.asarray(0.15, dt))
    len_cap_a = jnp.maximum(mech_caps[2], jnp.asarray(5.0, dt))

    spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (jnp.asarray(1e-4, dt) * a) ** 2)
    spd_safe = jnp.maximum(spd, jnp.asarray(0.08, dt) * a)
    t_hat = d1_g / spd_safe[:, :, None]
    w_s = spd / jnp.maximum(jnp.sum(spd, axis=-1, keepdims=True), jnp.asarray(1e-6, dt) * a)
    r_bar = jnp.sum(w_s[:, :, None] * p_g, axis=1, keepdims=True)
    d_vec = p_g - r_bar

    d2_perp = d2_g - jnp.sum(d2_g * t_hat, axis=-1, keepdims=True) * t_hat
    t_s = d2_perp / (spd_safe[:, :, None] ** 2)
    dt_dot = jnp.sum(d_vec * t_hat, axis=-1, keepdims=True)
    u_perp = d_vec - dt_dot * t_hat
    u_norm = jnp.sqrt(jnp.sum(u_perp * u_perp, axis=-1, keepdims=True) + (jnp.asarray(0.05, dt) * a) ** 2)
    u_hat = u_perp / u_norm
    v_hat = jnp.cross(t_hat, u_hat)

    kappa_hard_a = jnp.sum(t_s * v_hat, axis=-1) * a
    omega_t_a = -(dt_dot[:, :, 0] / u_norm[:, :, 0]) * kappa_hard_a
    eta_strain = jnp.sqrt(kappa_hard_a * kappa_hard_a + omega_t_a * omega_t_a + jnp.asarray(1e-8, dt))
    exc_st = jnp.maximum(eta_strain - strain_cap * jnp.asarray(0.96, dt), jnp.asarray(0.0, dt)) / strain_cap
    m_cp_bool = mask_c[:, None] & jnp.ones((1, p_geom), dtype=bool)
    c_strain = am[3] * _rms_max_exc(exc_st, m_cp_bool)

    # ---- Slot 4 -> Channel 5: Smooth Max Out-of-Plane PCA Excursion d_perp/a (envelope-theorem NaN-safe!) ----
    q_c = (p_g - r_bar) / a
    cov_c = jnp.einsum("cp,cpi,cpj->cij", w_s, q_c, q_c)
    # Envelope theorem (stop_gradient on n_hat): 100% NaN-free under both grad AND jvp on perfect circles!
    _, eigvecs = jnp.linalg.eigh(cov_c + jnp.asarray(1e-7, dt) * jnp.eye(3, dtype=dt)[None, :, :])
    n_hat = jax.lax.stop_gradient(eigvecs[:, :, 0])  # (NC, 3)
    proj_n = jnp.sum(q_c * n_hat[:, None, :], axis=-1)
    dperp_pts = jnp.sqrt(proj_n * proj_n + jnp.asarray(1e-8, dt))
    exc_dp = jnp.maximum(dperp_pts - dperp_cap * jnp.asarray(0.96, dt), jnp.asarray(0.0, dt)) / dperp_cap
    c_dperp = am[4] * _rms_max_exc(exc_dp, m_cp_bool)

    # ---- Slot 5 -> Channel 6: HTS Conductor Length Cap L_c / a ----
    dt_p_l = jnp.asarray(2.0 * math.pi / float(p_geom), dt)
    len_c_a = jnp.sum(spd, axis=-1) * dt_p_l / a
    exc_len = jnp.maximum(len_c_a - len_cap_a * jnp.asarray(0.98, dt), jnp.asarray(0.0, dt)) / len_cap_a
    c_len = am[5] * _rms_max_exc(exc_len, mask_c)

    # ---- Channel 7: Anti-Collapse Coil Current Floor min|I_c| / I_rms >= min_i_req ----
    # Enforced whenever em_caps[3] > 0 (including pure finite_beta where active_mask == [0..0]!).
    min_i_active = jnp.asarray(em_caps[3] > jnp.asarray(1e-6, dt), dt)
    I_rms_g = jnp.sqrt(jnp.sum(m_f * cur * cur) / n_act + jnp.asarray(1e-10, dt))
    abs_i_rat = jnp.sqrt(cur * cur + jnp.asarray(1e-10, dt)) / I_rms_g
    exc_i = jnp.maximum(min_i_req * jnp.asarray(1.05, dt) - abs_i_rat, jnp.asarray(0.0, dt)) / min_i_req
    c_min_i = min_i_active * _rms_max_exc(exc_i, mask_c)

    c_vec_8 = jnp.stack([c_port, c_div, c_bmax, c_force, c_strain, c_dperp, c_len, c_min_i], axis=0)
    w_vec_8 = jnp.stack([wt[0], wt[1], wt[2], wt[2], wt[3], wt[4], wt[5], jnp.asarray(2.5, dt)], axis=0)
    return c_vec_8, w_vec_8


# =============================================================================
# 5. Frozen Downstream Constrained CG-GN Optimizer & Multi-Basin Evaluator
# =============================================================================

def make_frozen_constrained_f64_optimizer(
    p_bs: int = 48,
    p_geom: int = 48,
    n_inner: int = 5,
    cg_iters: int = 4,
    damping: float = 0.05,
    dtype_str: str = "float32",
):
    """Frozen downstream PHR-AL Matrix-Free CG-GN constrained optimizer (`@0 / @10 / @40`).

    Defaults to `Precision.HIGHEST` `float32` (`damping=0.05` keeps `kappa(J^T J + 0.05 I) <= 10^4 << 1/eps_fp32`)
    for 30x higher Blackwell `sm_120` throughput and hardware-fair timing alongside neural arms; set
    `dtype_str="float64"` for double precision. All returned coilsets are still verified in exact `float64` DESC 80x80!
    """
    import jax
    import jax.numpy as jnp
    from lib import ca_agla as ca

    use_f64 = str(dtype_str) == "float64"
    if use_f64:
        jax.config.update("jax_enable_x64", True)
    else:
        jax.config.update("jax_default_matmul_precision", "highest")
    dt = jnp.float64 if use_f64 else jnp.float32
    eng = ca.make_ca_physics_engine(p_bs=p_bs, p_geom=p_geom, cfg=ca.default_ca_agla_config(), dtype_str=dtype_str)
    jit_cache: dict[tuple[int, int, int], Any] = {}

    def _get_solver(nc_pad: int, n_surf: int, n_steps: int):
        kc = (int(nc_pad), int(n_surf), int(n_steps))
        if kc in jit_cache:
            return jit_cache[kc]
        if len(jit_cache) >= 24:
            jit_cache.clear()

        @jax.jit
        def _run_steps(x0, base_loc, ax_c, phi_c, mask_c, nfp, s_xyz, s_nrm, s_da, bn_tgt, a_n, req_fe, con_spec):
            x0_d = jnp.asarray(x0, dt)
            base_d = jnp.asarray(base_loc, dt)
            ax_d = jnp.asarray(ax_c, dt)
            phi_d = jnp.asarray(phi_c, dt)
            sxyz_d = jnp.asarray(s_xyz, dt)
            snrm_d = jnp.asarray(s_nrm, dt)
            sda_d = jnp.asarray(s_da, dt)
            bnt_d = jnp.asarray(bn_tgt, dt)
            a_d = jnp.asarray(a_n, dt)
            rfe_d = jnp.asarray(req_fe, dt)
            cs_d = jax.tree_util.tree_map(lambda v: jnp.asarray(v, dt), con_spec)
            m_f = mask_c.astype(dt)[:, None]

            def _iter_key(raw_fe_v, raw_con_v, fe_v):
                j_all = raw_fe_v + raw_con_v
                j_w = raw_fe_v + jnp.asarray(6.0, dt) * raw_con_v
                return jnp.where(j_all <= jnp.asarray(1e-6, dt), jnp.asarray(-1e6, dt) + fe_v, jnp.asarray(1e3, dt) * j_w + fe_v)

            def _step(carry, s_i):
                x, lam, rho, v_prev, x_best, k_best = carry
                loc0 = base_d + x
                C0, cur0, _ = eng["loc_to_C_cur"](loc0, ax_d, phi_d, mask_c, a_d)
                po0 = eng["eval_pde"](C0, cur0, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
                sq_w = jax.lax.stop_gradient(jnp.sqrt(jnp.maximum(po0["w_eff_sg"], jnp.asarray(1e-12, dt))))

                def res_fn(x_in):
                    loc = base_d + x_in
                    C, cur, a_v = eng["loc_to_C_cur"](loc, ax_d, phi_d, mask_c, a_d)
                    po = eng["eval_pde"](C, cur, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
                    co = eng["eval_constraints_and_al"](
                        C, cur, x_in, mask_c, nfp, sxyz_d, a_v, cs_d, lam, rho, phi_c=phi_d, surf_da=sda_d,
                    )
                    r_pde = sq_w * po["r_hat"]
                    n_c = co["c_vec"].shape[0]
                    r_al = jnp.sqrt(co["w_vec"] / jnp.maximum(rho, jnp.asarray(1e-4, dt))) * jnp.maximum(jnp.asarray(0.0, dt), lam[:n_c] + rho * co["c_vec"])
                    r_int = jnp.asarray([jnp.sqrt(jnp.asarray(2.0, dt) * jnp.maximum(co["j_intrinsic"], jnp.asarray(0.0, dt)) + jnp.asarray(1e-10, dt))], dt)
                    return jnp.concatenate([r_pde, r_al, r_int], axis=0)

                r0, vjp_fn = jax.vjp(res_fn, x)
                f0 = jnp.asarray(0.5, dt) * jnp.sum(r0 * r0)
                b = -vjp_fn(r0)[0] * m_f
                b = jnp.where(jnp.isfinite(b), b, jnp.asarray(0.0, dt))

                def matvec(v):
                    vm = v * m_f
                    _, jv = jax.jvp(res_fn, (x,), (vm,))
                    return vjp_fn(jv)[0] * m_f + jnp.asarray(damping, dt) * vm

                def cg_body(cc, _):
                    p, rc, dc, rr = cc
                    Ap = matvec(dc)
                    dAp = jnp.sum(dc * Ap)
                    al = jnp.where(dAp > jnp.asarray(1e-10, dt), rr / (dAp + jnp.asarray(1e-12, dt)), jnp.asarray(0.0, dt))
                    p_n = p + al * dc
                    rc_n = rc - al * Ap
                    rr_n = jnp.sum(rc_n * rc_n)
                    be = jnp.where(rr > jnp.asarray(1e-12, dt), rr_n / (rr + jnp.asarray(1e-12, dt)), jnp.asarray(0.0, dt))
                    return (p_n, rc_n, rc_n + be * dc, rr_n), None

                (step_p, _, _, _), _ = jax.lax.scan(cg_body, (jnp.zeros_like(x), b, b, jnp.sum(b * b)), jnp.arange(cg_iters))
                step_p = jnp.where(jnp.isfinite(step_p), step_p, jnp.asarray(0.0, dt)) * m_f
                pn = jnp.sqrt(jnp.sum(step_p * step_p) + jnp.asarray(1e-12, dt))
                step_p = step_p * jnp.minimum(jnp.asarray(1.0, dt), jnp.asarray(1.2, dt) / pn)

                al_grid = jnp.asarray([1.0, 0.35, 0.10], dt)
                f_cands = jax.vmap(lambda al: jnp.asarray(0.5, dt) * jnp.sum(res_fn((x + al * step_p) * m_f) ** 2))(al_grid)
                bi = jnp.argmin(f_cands)
                x_n = jnp.where(f_cands[bi] < f0, (x + al_grid[bi] * step_p) * m_f, x)

                loc_n = base_d + x_n
                Cn, curn, an = eng["loc_to_C_cur"](loc_n, ax_d, phi_d, mask_c, a_d)
                po_n = eng["eval_pde"](Cn, curn, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
                con_n = eng["eval_constraints_and_al"](
                    Cn, curn, x_n, mask_c, nfp, sxyz_d, an, cs_d, lam, rho, phi_c=phi_d, surf_da=sda_d,
                )
                k_cand = _iter_key(po_n["raw_fe_viol"], con_n["raw_con_viol"], po_n["fe_max"])
                upd_b = k_cand < k_best
                xb_n = jnp.where(upd_b, x_n, x_best)
                kb_n = jnp.where(upd_b, k_cand, k_best)

                is_outer = ((s_i + 1) % n_inner) == 0
                nc_v = con_n["c_vec"].shape[0]
                lam_c = jnp.clip(jnp.maximum(jnp.asarray(0.0, dt), lam[:nc_v] + rho * con_n["c_vec"]), jnp.asarray(0.0, dt), jnp.asarray(30.0, dt))
                lam_n = jnp.where(is_outer, lam.at[:nc_v].set(lam_c), lam)
                cm_n = con_n["c_max"]
                rho_n = jnp.where(is_outer & (cm_n > jnp.asarray(1e-4, dt)) & (cm_n > jnp.asarray(0.75, dt) * v_prev), jnp.minimum(jnp.asarray(2.0, dt) * rho, jnp.asarray(60.0, dt)), rho)
                v_n = jnp.where(is_outer, cm_n, v_prev)
                return (x_n, lam_n, rho_n, v_n, xb_n, kb_n), None

            lam0 = jnp.zeros((20,), dt)
            rho0 = jnp.asarray(8.0, dt)
            loc_i = base_d + x0_d * m_f
            Ci, curi, ai = eng["loc_to_C_cur"](loc_i, ax_d, phi_d, mask_c, a_d)
            poi = eng["eval_pde"](Ci, curi, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
            coni = eng["eval_constraints_and_al"](
                Ci, curi, x0_d * m_f, mask_c, nfp, sxyz_d, ai, cs_d, lam0, rho0, phi_c=phi_d, surf_da=sda_d,
            )
            k0 = _iter_key(poi["raw_fe_viol"], coni["raw_con_viol"], poi["fe_max"])
            fin_c, _ = jax.lax.scan(_step, (x0_d * m_f, lam0, rho0, jnp.asarray(1e6, dt), x0_d * m_f, k0), jnp.arange(n_steps))
            return (base_d + fin_c[4] * m_f)

        jit_cache[kc] = _run_steps
        return _run_steps

    def optimize(
        inst: ConstraintOODInstance,
        cx0: np.ndarray,
        cy0: np.ndarray,
        cz0: np.ndarray,
        cur0: np.ndarray,
        checkpoints: tuple[int, ...] = (0, 10, 40),
        bn_target_override: np.ndarray | None = None,
    ) -> dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Run frozen constrained CG-GN polish from `(cx0, cy0, cz0, cur0)` returning snapshots + wall ms."""
        from lib import ca_agla as ca

        n_ze = max(28, 3 * int(inst.ncoils))
        cl = scfm.extract_surface_cloud(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym, n_th=20, n_ze=n_ze, minor_radius=inst.minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils,
            axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=inst.reqs,
        )
        loc0 = scfm.coils_to_canonical_local(
            cx0, cy0, cz0, cur0, nfp=inst.nfp, ax_c=ax_c, phi_c=phi_c,
            minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], sym=inst.sym,
        ).astype(np.float64)
        base_1 = scfm.make_base_local_from_ctx_np(ctx).astype(np.float64)
        x0 = loc0 - base_1

        nc_pad = max(scfm.NC_MAX, int(inst.ncoils))
        def _pad(a_in):
            out = np.zeros((nc_pad,) + a_in.shape[1:], dtype=a_in.dtype)
            out[: inst.ncoils] = a_in
            return out

        msk_p = np.zeros((nc_pad,), dtype=bool)
        msk_p[: inst.ncoils] = True

        # Finite-beta target interpolated onto cl grid when inst.has_finite_beta
        if bn_target_override is not None:
            bn_arr = np.asarray(bn_target_override, dtype=np.float64)
        elif inst.has_finite_beta and inst.fb_xyz is not None:
            from desc.grid import LinearGrid

            cs_desc = rb.build_desc_coilset(cx0, cy0, cz0, cur0, nfp=inst.nfp, sym=inst.sym)
            B_c0 = np.asarray(cs_desc.compute_magnetic_field(inst.fb_xyz, source_grid=LinearGrid(N=128), basis="xyz"), dtype=np.float64)
            bn_ref, _, _ = ca.compute_finite_beta_bn_target_np(B_c0, inst.fb_B_eq, inst.fb_B_plasma, inst.fb_nrm, inst.fb_da)
            xyz_ref_n = inst.fb_xyz / max(inst.R0, 1e-8)
            d2 = np.sum((cl["surf_xyz"][:, None, :] - xyz_ref_n[None, :, :]) ** 2, axis=-1)
            bn_arr = np.asarray(bn_ref[np.argmin(d2, axis=-1)], dtype=np.float64)
        else:
            bn_arr = np.zeros((cl["surf_xyz"].shape[0],), dtype=np.float64)

        cs_dict = ca.make_default_con_spec_jax(inst.reqs, n_coils_pad=nc_pad, dtype=dt)
        cs_dict["cood_spec"] = constraint_spec_to_jax(inst.spec, dtype=dt)

        out: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]] = {}
        if 0 in checkpoints:
            out[0] = (cx0.copy(), cy0.copy(), cz0.copy(), cur0.copy(), 0.0)

        for st in sorted(c for c in checkpoints if c > 0):
            fn = _get_solver(nc_pad, cl["surf_xyz"].shape[0], int(st))
            t0 = time.perf_counter()
            loc_f = fn(
                jnp.asarray(_pad(x0), dt),
                jnp.asarray(_pad(base_1), dt),
                jnp.asarray(_pad(ax_c), dt),
                jnp.asarray(_pad(phi_c), dt),
                jnp.asarray(msk_p),
                jnp.int32(inst.nfp),
                jnp.asarray(cl["surf_xyz"], dt),
                jnp.asarray(cl["surf_nrm"], dt),
                jnp.asarray(cl["surf_da"], dt),
                jnp.asarray(bn_arr, dt),
                jnp.asarray(cl["minor_radius_n"], dt),
                jnp.asarray(inst.reqs[3], dt),
                cs_dict,
            )
            loc_f.block_until_ready()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            loc_np = np.asarray(loc_f, dtype=np.float64)[: inst.ncoils]
            cxf, cyf, czf, curf = scfm.local_to_desc_coils(
                loc_np, ax_c, phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=False
            )
            out[int(st)] = (cxf, cyf, czf, curf, dt_ms)
        return out

    return optimize


def eval_constrained_multibasin_diversity(
    inst: ConstraintOODInstance,
    coils_k: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    eq=None,
    ax_xyz: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute exact Constrained Pass@1/@4/@16 and gauge-invariant 3D Chamfer diversity strictly over `comb_strict=True`."""
    K = len(coils_k)
    flags = []
    feas_pts = []
    for cx, cy, cz, cur in coils_k:
        res = verify_constraint_ood_exact_np(inst, cx, cy, cz, cur, eq=eq, ax_xyz=ax_xyz)
        ok = bool(res["comb_strict"])
        flags.append(ok)
        if ok:
            pts, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
            feas_pts.append(pts)

    n_ok = int(sum(flags))
    pass_at = {}
    for kk in (1, 4, 16):
        if K >= kk:
            pass_at[f"pass@{kk}"] = float(rb.pass_at_k_unbiased(K, n_ok, kk))
        else:
            pass_at[f"pass@{kk}"] = float(1.0 if n_ok > 0 else 0.0)

    pair_dists = []
    for i in range(len(feas_pts)):
        for j in range(i + 1, len(feas_pts)):
            d = float(rb.coilset_chamfer_distance(feas_pts[i], feas_pts[j], nfp=inst.nfp, sym=inst.sym, minor_radius=inst.minor_radius, n_arclength_pts=96))
            pair_dists.append(d)

    return {
        "instance_id": inst.instance_id,
        "axis": inst.axis,
        "K": K,
        "n_comb_strict": n_ok,
        **pass_at,
        "feas_chamfer_mean_a": float(np.mean(pair_dists)) if pair_dists else 0.0,
        "feas_chamfer_max_a": float(np.max(pair_dists)) if pair_dists else 0.0,
    }
