"""CA-AGLA (AGLA-Flow v3): Constraint-Agnostic Recurrent Preconditioned Neural-Secant Flow.

Implements the Professor-approved Round 2 Locked Specification (with Nits 1-6):
  1. Frozen Stage-1 unblurred multi-basin prior (`fm_gen2_phys_align.pkl`, 6-step Heun, untouched
     `base_circ`) + strictly dead-zoned post-prior inboard bore projection `project_inboard_bore`.
  2. Scale-invariant finite-beta normal-field PDE oracle with max-normalized L_8 (zero FP32
     overflow/underflow) and fixed reference scale `fe_ref=0.02` (zero req_fe^{-2} blowup),
     plus analytic odd stellarator-symmetric (3, 5) sine synthetic b_n_target evaluator.
  3. Pure 1st-order primal-dual adjoint engine (ZERO Biot-Savart JVPs):
     - Stationary-PDE 2-loop L-BFGS (history=4, zero AL corruption, p1_qn=0 on step 0)
     - Textbook outer/inner Powell-Hestenes-Rockafellar AL (N_inner=2)
     - Strictly one-sided constraint-nullspace projection + soft-norm damped p_con
     - Pure-geometry intrinsic curve regularity (h_arc + h_self + R>=0.25a Z-axis only; zero req_cc leak)
     - Blackwell sm_120 NaN-safe stop_gradient(argmin/argmax) + take_along_axis everywhere
  4. Strictly zero-leakage recurrent 3D-biased Transformer + RMSNorm GRU (`Delta_psi` v3, ~4.2M params):
     - ZERO reqs[0..2], ZERO surf_dcp, ZERO hardcoded [cc, cp, cv] channels in signature
     - Supports `analytic_only=True` (`Arm N-0`, r_psi=0) vs full `CA-AGLA` (`Arm N`)
  5. Honest `float64` classical Gatekeeper baselines (`Arm C1` PHR-AL L-BFGS & `Arm C2-Fast` strict-SPD
     PHR-AL CG-GN with stop_gradient(w_eff)) plus disjoint meta-training & strictly unseen Constraint-OOD
     oracles (Planarity sigma_3/a, 3D Outboard Port Cylinder, B_max / Lorentz proxy).
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from eval import research_bench as rb
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm

# Exact Zero-Leakage Channel Constants
D_CA_SURF = 5       # [clip(r_n/fe_peak), asinh(r_n/0.015), log(|B|/B_bar), clip(10*b_n_tgt), clip(h_hot)]
D_CA_STEP = 35      # 8 geom + 10 primal-dual + 1 inner_phase (Nit #4) + 16 sinusoidal step_frac
D_CA_CTX_GEOM = scfm.D_COIL_CTX - 1  # 105: coil_ctx with req_cp slot (-2) dropped!
D_CA_COIL = (
    scfm.LATENT_DIM      # 46: x_std
    + D_CA_CTX_GEOM      # 105: coil_ctx_geom (no req_cp)
    + scfm.LATENT_DIM    # 46: g_pde_tilde (4-band RMS norm)
    + scfm.LATENT_DIM    # 46: g_con_tilde (4-band soft RMS norm)
    + scfm.LATENT_DIM    # 46: p1_qn (stationary-PDE L-BFGS)
    + scfm.LATENT_DIM    # 46: dx_prev
    + 14                 # 14 coil primal-dual scalars
)  # = 349 exact!

LBFGS_HIST = 6
FE_REF_ORACLE = 0.015
BN_M_MAX = 3
BN_N_HALF = 2  # n in {-2, -1, 0, 1, 2} -> (3, 5) odd sine coeff table

# Four orthogonal physical mode bands inside 46-D local coil latent
# DESC layout per axis (15 dims): [sin7..sin1 (0..6), c0 (7), cos1..cos7 (8..14)]
_BAND_MASKS_NP = np.zeros((4, scfm.LATENT_DIM), dtype=np.float32)
for _off in (0, 15, 30):
    # Band 0: k in {0, 1} -> sin1(6), c0(7), cos1(8)
    _BAND_MASKS_NP[0, _off + 6 : _off + 9] = 1.0
    # Band 1: k in {2, 3} -> sin3(4), sin2(5), cos2(9), cos3(10)
    _BAND_MASKS_NP[1, _off + 4 : _off + 6] = 1.0
    _BAND_MASKS_NP[1, _off + 9 : _off + 11] = 1.0
    # Band 2: k in {4..7} -> sin7..sin4(0..3), cos4..cos7(11..14)
    _BAND_MASKS_NP[2, _off + 0 : _off + 4] = 1.0
    _BAND_MASKS_NP[2, _off + 11 : _off + 15] = 1.0
# Band 3: current channel (45)
_BAND_MASKS_NP[3, 45] = 1.0

# Low-harmonic basin modes (k <= 2 + current) for optional proximal tether on real vacuum rows
_PROX_LOW_MASK_NP = np.zeros((scfm.LATENT_DIM,), dtype=np.float32)
for _off in (0, 15, 30):
    _PROX_LOW_MASK_NP[_off + 5 : _off + 10] = 1.0
_PROX_LOW_MASK_NP[45] = 1.0


def default_ca_agla_config() -> dict[str, Any]:
    """Locked Phase-2 CA-AGLA v3.1 architecture and optimization hyperparameters."""
    return {
        "d_fb": 256,
        "l_fb": 3,
        "h_fb": 8,
        "fb_mlp_mult": 2.5,
        "ada_rank_fb": 64,
        "p_bs": 64,
        "p_geom": 48,
        "bs_kernel": "dipole",
        "n_heun_stage1": 6,
        "m_train": 16,
        "m_test": 24,
        "bptt_window": 2,
        "lbfgs_hist": LBFGS_HIST,
        "n_inner_al": 4,
        "rho_init": 8.0,
        "rho_max": 64.0,
        "lam_max": 40.0,
        "tau_step": 0.65,
        "fe_ref_oracle": FE_REF_ORACLE,
        "margin_cc": 1.08,
        "margin_cp": 1.06,
        "margin_cv": 0.94,
        "margin_fe": 0.78,
        "d_self_target": 0.18,
        "w_sup_fe": 24.0,
        "w_sup_con": 50.0,
        "cap_fe": 30.0,
        "cap_con": 60.0,
        "mu_prox": 0.015,
        "use_bf16": False,
        "analytic_only": False,
    }


def strip_req_cp_from_ctx_np(coil_ctx: np.ndarray) -> np.ndarray:
    """Drop req_cp slot (-2) from (..., NC, 106) coil_ctx -> pure-geometry (..., NC, 105)."""
    arr = np.asarray(coil_ctx)
    return np.concatenate([arr[..., :-2], arr[..., -1:]], axis=-1)


def strip_req_cp_from_ctx_jax(coil_ctx):
    """JAX counterpart of `strip_req_cp_from_ctx_np` -> pure-geometry (..., NC, 105)."""
    import jax.numpy as jnp

    return jnp.concatenate([coil_ctx[..., :-2], coil_ctx[..., -1:]], axis=-1)


# =============================================================================
# 1. Strictly Dead-Zoned Post-Prior Inboard Bore Projection (Blocker 1 + Nit #2)
# =============================================================================

_B_G48_NP, _DB_G48_NP, _D2B_G48_NP, _ = rb.desc_fourier_basis(48, scfm.COIL_ORDER)


def project_inboard_bore_np(
    x_std: np.ndarray,
    base_loc: np.ndarray,
    mode_mean: np.ndarray,
    mode_std: np.ndarray,
    coil_ctx: np.ndarray,
    ax_c: np.ndarray,
    mask_c: np.ndarray,
    nfp: int,
    a_n: float,
    req_cc: float,
    req_cp: float,
) -> np.ndarray:
    """Strictly dead-zoned post-prior inboard bore projection Pi_bore (NumPy reference).

    Bit-exact identity (dx == 0.0) whenever min_theta U_c(theta) >= R_bore + 0.05*a.
    When violated (e.g., W7-X cp >= 1.6a or compact ITER A=2.5), shifts L_{U,DC} outward
    with Professor Nit #2 bounded overhang trim gamma_c preserving orientation (L_{U,cos1} > 0)
    and plasma-axis linking.
    """
    x_in = np.asarray(x_std, dtype=np.float64)
    loc = np.asarray(base_loc, dtype=np.float64) + x_in * np.asarray(mode_std, dtype=np.float64)[None, :] + np.asarray(mode_mean, dtype=np.float64)[None, :]
    a = max(float(a_n), 1e-4)
    nc_act = max(float(np.sum(mask_c)), 1.0)
    nf = max(float(nfp), 1.0)
    sin_half = max(math.sin(math.pi / (2.0 * nf * nc_act)), 1e-4)
    r_bore = max(0.28 * a, 1.05 * float(req_cc) * a / (2.0 * sin_half))
    r_floor = r_bore + 0.05 * a

    # Evaluate U_c(theta_p) on P_g=48 points
    U_coeff = loc[:, 0:15] * a
    U_coeff[:, scfm.COIL_ORDER] += np.asarray(ax_c[:, 0], dtype=np.float64)
    U_pts = U_coeff @ _B_G48_NP.T  # (NC, 48)
    u_min = np.min(U_pts, axis=-1)
    u_max = np.max(U_pts, axis=-1)

    delta = np.where(mask_c, np.maximum(0.0, r_floor - u_min), 0.0)
    if not np.any(delta > 0.0):
        return np.asarray(x_std, dtype=np.float32).copy()

    # Outboard plasma extent in R from coil_ctx[:, 0:16] (r_loc in units of a around ax_R)
    r_loc_max = np.max(np.asarray(coil_ctx[:, 0:16], dtype=np.float64), axis=-1)
    r_out_tgt = np.asarray(ax_c[:, 0], dtype=np.float64) + (r_loc_max + 1.15 * float(np.clip(req_cp, 0.05, 4.0))) * a
    out_overhang = np.maximum(0.0, (u_max + delta) - r_out_tgt)
    lu_cos1 = np.maximum(loc[:, scfm.COIL_ORDER + 1], 0.0)
    # Professor Nit #2 exact upper bound on gamma_c
    gamma = np.minimum(np.minimum(0.5 * delta, 0.5 * out_overhang), 0.35 * a * lu_cos1)

    loc_new = loc.copy()
    loc_new[:, scfm.COIL_ORDER] += (delta - gamma) / a
    loc_new[:, scfm.COIL_ORDER + 1] -= gamma / a

    # Residual re-check so min_p U_c >= r_floor holds strictly even with k>=2 modes
    U_coeff2 = loc_new[:, 0:15] * a
    U_coeff2[:, scfm.COIL_ORDER] += np.asarray(ax_c[:, 0], dtype=np.float64)
    u_min2 = np.min(U_coeff2 @ _B_G48_NP.T, axis=-1)
    delta2 = np.where(mask_c, np.maximum(0.0, r_floor - u_min2), 0.0)
    loc_new[:, scfm.COIL_ORDER] += delta2 / a

    x_out = np.where(
        mask_c[:, None],
        (loc_new - np.asarray(base_loc, dtype=np.float64) - np.asarray(mode_mean, dtype=np.float64)[None, :])
        / np.maximum(np.asarray(mode_std, dtype=np.float64)[None, :], 1e-8),
        0.0,
    )
    # Guarantee bit-exact preservation on unviolated coils
    x_out = np.where((delta > 0.0)[:, None], x_out, x_in)
    return x_out.astype(np.float32)


def project_inboard_bore_jax(
    x_std,
    base_loc,
    mode_mean,
    mode_std,
    coil_ctx,
    ax_c,
    mask_c,
    nfp,
    a_n,
    req_cc,
    req_cp,
):
    """Exact JAX counterpart of `project_inboard_bore_np` (bit-exact dead zone when delta == 0)."""
    import jax.numpy as jnp

    B_g48 = jnp.asarray(_B_G48_NP, jnp.float32)
    m_f = mask_c.astype(jnp.float32)
    a = jnp.maximum(jnp.asarray(a_n, jnp.float32), 1e-4)
    nc_act = jnp.maximum(jnp.sum(m_f), 1.0)
    nf = jnp.maximum(jnp.asarray(nfp, jnp.float32), 1.0)
    sin_half = jnp.maximum(jnp.sin(math.pi / (2.0 * nf * nc_act)), 1e-4)
    r_bore = jnp.maximum(0.28 * a, 1.05 * jnp.asarray(req_cc, jnp.float32) * a / (2.0 * sin_half))
    r_floor = r_bore + 0.05 * a

    loc = base_loc + x_std * mode_std[None, :] + mode_mean[None, :]
    U_coeff = (loc[:, 0:15] * a).at[:, scfm.COIL_ORDER].add(ax_c[:, 0])
    U_pts = U_coeff @ B_g48.T
    u_min = jnp.min(U_pts, axis=-1)
    u_max = jnp.max(U_pts, axis=-1)
    delta = jnp.where(mask_c, jnp.maximum(0.0, r_floor - u_min), 0.0)

    r_loc_max = jnp.max(coil_ctx[:, 0:16], axis=-1)
    r_out_tgt = ax_c[:, 0] + (r_loc_max + 1.15 * jnp.clip(jnp.asarray(req_cp, jnp.float32), 0.05, 4.0)) * a
    out_overhang = jnp.maximum(0.0, (u_max + delta) - r_out_tgt)
    lu_cos1 = jnp.maximum(loc[:, scfm.COIL_ORDER + 1], 0.0)
    gamma = jnp.minimum(jnp.minimum(0.5 * delta, 0.5 * out_overhang), 0.35 * a * lu_cos1)

    loc_new = loc.at[:, scfm.COIL_ORDER].add((delta - gamma) / a)
    loc_new = loc_new.at[:, scfm.COIL_ORDER + 1].add(-gamma / a)

    U_coeff2 = (loc_new[:, 0:15] * a).at[:, scfm.COIL_ORDER].add(ax_c[:, 0])
    u_min2 = jnp.min(U_coeff2 @ B_g48.T, axis=-1)
    delta2 = jnp.where(mask_c, jnp.maximum(0.0, r_floor - u_min2), 0.0)
    loc_new = loc_new.at[:, scfm.COIL_ORDER].add(delta2 / a)

    x_proj = ((loc_new - base_loc) - mode_mean[None, :]) / jnp.maximum(mode_std[None, :], 1e-8)
    x_out = jnp.where((delta > 0.0)[:, None], x_proj, x_std)
    return jnp.where(mask_c[:, None], x_out, 0.0)


# =============================================================================
# 2. Analytic Synthetic Finite-Beta b_n^target (Odd Sine Modes, Zero Mean, Nit #5)
# =============================================================================

_BN_M_NP = np.arange(1, BN_M_MAX + 1, dtype=np.float32)             # [1, 2, 3]
_BN_N_NP = np.arange(-BN_N_HALF, BN_N_HALF + 1, dtype=np.float32)   # [-2, -1, 0, 1, 2]
_BN_DECAY_NP = ((1.0 + _BN_M_NP[:, None] ** 2 + _BN_N_NP[None, :] ** 2) ** (-0.75)).astype(np.float32)


def eval_bn_sin_mn_np(
    bn_sin_mn: np.ndarray,
    th_1d: np.ndarray,
    ze_1d: np.ndarray,
    nfp: int,
    surf_da: np.ndarray,
) -> np.ndarray:
    """Evaluate odd stellarator-symmetric b_n^target(th, ze) = sum c_mn sin(m*th - n*nfp*ze) with 0 area mean.

    Args:
      bn_sin_mn: (3, 5) float32/64 sine mode coefficients.
      th_1d: (N_th,) poloidal angles, ze_1d: (N_ze,) toroidal angles (mesh order: (N_ze, N_th) flattened!).
      surf_da: (N_ze * N_th,) surface area weights.
    """
    th_g = np.broadcast_to(np.asarray(th_1d, dtype=np.float64)[None, :], (len(ze_1d), len(th_1d))).reshape(-1)
    ze_g = np.broadcast_to(np.asarray(ze_1d, dtype=np.float64)[:, None], (len(ze_1d), len(th_1d))).reshape(-1)
    ang = _BN_M_NP[:, None, None] * th_g[None, None, :] - (_BN_N_NP[None, :, None] * float(nfp)) * ze_g[None, None, :]
    raw = np.einsum("mn,mnp->p", np.asarray(bn_sin_mn, dtype=np.float64), np.sin(ang))
    w = np.maximum(np.asarray(surf_da, dtype=np.float64), 1e-12)
    w = w / np.sum(w)
    raw = raw - np.sum(w * raw)
    return raw.astype(np.float32)


def eval_bn_sin_mn_jax(bn_sin_mn, th_1d, ze_1d, nfp, surf_da):
    """Exact JAX counterpart of `eval_bn_sin_mn_np` -> (N_ze * N_th,) area-zero-mean b_n^target."""
    import jax.numpy as jnp

    dtype = bn_sin_mn.dtype
    m_arr = jnp.asarray(_BN_M_NP, dtype)
    n_arr = jnp.asarray(_BN_N_NP, dtype)
    n_ze = ze_1d.shape[0]
    n_th = th_1d.shape[0]
    th_g = jnp.broadcast_to(th_1d[None, :], (n_ze, n_th)).reshape(-1)
    ze_g = jnp.broadcast_to(ze_1d[:, None], (n_ze, n_th)).reshape(-1)
    nf = jnp.asarray(nfp, dtype)
    ang = m_arr[:, None, None] * th_g[None, None, :] - (n_arr[None, :, None] * nf) * ze_g[None, None, :]
    raw = jnp.einsum("mn,mnp->p", bn_sin_mn, jnp.sin(ang))
    w = jnp.maximum(surf_da, jnp.asarray(1e-12, dtype))
    w = w / jnp.sum(w)
    return raw - jnp.sum(w * raw)


def sample_synthetic_bn_sin_mn_jax(key, active_prob: float = 0.5, rms_min: float = 0.005, rms_max: float = 0.06):
    """Sample a single (3, 5) odd sine table whose theoretical RMS ~ U[rms_min, rms_max] (50% exact 0)."""
    import jax
    import jax.numpy as jnp

    k1, k2, k3 = jax.random.split(key, 3)
    active = jax.random.uniform(k1) < jnp.float32(active_prob)
    raw = jax.random.normal(k2, (BN_M_MAX, 2 * BN_N_HALF + 1), jnp.float32) * jnp.asarray(_BN_DECAY_NP, jnp.float32)
    # Exact Parseval RMS of sum c_mn sin(...) on uniform grid is sqrt(0.5 * sum c_mn^2)
    rms_now = jnp.sqrt(0.5 * jnp.sum(raw * raw) + 1e-10)
    rms_tgt = jax.random.uniform(k3, (), jnp.float32, minval=rms_min, maxval=rms_max)
    table = raw * (rms_tgt / rms_now)
    return jnp.where(active, table, jnp.zeros_like(table))


def compute_finite_beta_bn_target_np(
    B_coil_x0: np.ndarray,
    B_eq: np.ndarray,
    B_plasma_vec: np.ndarray,
    surf_nrm: np.ndarray,
    surf_da: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Professor Nit #5 sign-safe finite-beta virtual-casing target.

    Computes s_tor = sign(sum w_da * dot(B_coil(x0), B_eq)) directly from the 3D field dot product
    (100% immune to DESC coordinate-sign conventions!), exact B_bar_coil_eq = <|B_eq - B_plasma|>,
    and b_n^target = s_tor * (-B_plasma . n_hat) / B_bar_coil_eq.

    Returns: (bn_target (N_pts,), s_tor (+/-1.0), B_bar_coil_eq)
    """
    w = np.maximum(np.asarray(surf_da, dtype=np.float64), 1e-12)
    w = w / np.sum(w)
    dot_align = float(np.sum(w * np.sum(np.asarray(B_coil_x0, dtype=np.float64) * np.asarray(B_eq, dtype=np.float64), axis=-1)))
    s_tor = 1.0 if dot_align >= 0.0 else -1.0
    B_coil_eq = np.asarray(B_eq, dtype=np.float64) - np.asarray(B_plasma_vec, dtype=np.float64)
    B_bar_coil_eq = float(np.sum(w * np.linalg.norm(B_coil_eq, axis=-1)))
    B_bar_coil_eq = max(B_bar_coil_eq, 1e-8)
    bn_plasma = np.sum(np.asarray(B_plasma_vec, dtype=np.float64) * np.asarray(surf_nrm, dtype=np.float64), axis=-1)
    bn_target = s_tor * (-bn_plasma) / B_bar_coil_eq
    return bn_target.astype(np.float32), float(s_tor), float(B_bar_coil_eq)


# =============================================================================
# 3. Scale-Invariant Max-Normalized L_8 PDE Oracle & Pure-Geometry Constraints
# =============================================================================

def max_normalized_l8_np(r_hat: np.ndarray, w_da: np.ndarray) -> tuple[float, float, np.ndarray]:
    """NumPy reference for max-normalized L_8 potential (zero FP32 overflow/underflow)."""
    r_f = np.asarray(r_hat, dtype=np.float64)
    w = np.maximum(np.asarray(w_da, dtype=np.float64), 1e-12)
    w = w / np.sum(w)
    m = float(np.max(np.abs(r_f))) + 1e-8
    u = r_f / m
    u8 = float((np.sum(w * (u ** 8)) + 1e-12) ** 0.125)
    r_l8 = m * u8
    l_val = 0.5 * float(np.sum(w * (r_f ** 2))) + 0.5 * (r_l8 ** 2)
    h_hot = np.log1p((u ** 6) / (u8 ** 6 + 1e-6))
    return float(l_val), float(r_l8), h_hot


def make_ca_physics_engine(
    p_bs: int = 64,
    p_geom: int = 48,
    cfg: dict[str, Any] | None = None,
    fixed_nfp: int | None = None,
    dtype_str: str = "float32",
):
    """Build exact differentiable Biot-Savart PDE + Universal Constraint + PHR-AL engine.

    Supports both `float32` (for neural CA-AGLA training/inference) and `float64` (for honest
    classical Arm C1 / Arm C2-Fast baselines under `jax_enable_x64=True`).
    Every extremum uses `stop_gradient(argmin/argmax) + take_along_axis` (Blackwell sm_120 NaN-safe!).
    """
    import jax
    import jax.numpy as jnp

    c = default_ca_agla_config()
    if cfg:
        c.update(cfg)
    dt = jnp.float64 if dtype_str == "float64" else jnp.float32

    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(p_bs, scfm.COIL_ORDER)
    B_bs_j = jnp.asarray(B_bs, dt)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / float(p_bs)), dt)

    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(p_geom, scfm.COIL_ORDER)
    B_g_j = jnp.asarray(B_g, dt)
    dB_g_j = jnp.asarray(dB_g, dt)
    d2B_g_j = jnp.asarray(d2B_g, dt)

    R_tab_j = jnp.asarray(af._R_TAB_NP, dt)
    s_tab_j = jnp.asarray(af._S_TAB_NP, dt)
    m_tab_j = jnp.asarray(af._M_TAB_NP, dt)
    fixed_s = int(2 * fixed_nfp) if (fixed_nfp is not None and 1 <= int(fixed_nfp) <= af.NFP_MAX_AMP) else None

    idx_g = np.arange(p_geom)
    circ_diff = np.minimum(np.abs(idx_g[:, None] - idx_g[None, :]), p_geom - np.abs(idx_g[:, None] - idx_g[None, :]))
    self_far_mask = jnp.asarray(circ_diff >= max(4, p_geom // 8))

    fe_ref = jnp.asarray(float(c.get("fe_ref_oracle", FE_REF_ORACLE)), dt)
    m_cc = jnp.asarray(float(c.get("margin_cc", 1.08)), dt)
    m_cp = jnp.asarray(float(c.get("margin_cp", 1.06)), dt)
    m_cv = jnp.asarray(float(c.get("margin_cv", 0.94)), dt)
    m_fe = jnp.asarray(float(c.get("margin_fe", 0.85)), dt)
    d_self_t = jnp.asarray(float(c.get("d_self_target", 0.18)), dt)
    w_sup_fe = jnp.asarray(float(c.get("w_sup_fe", 12.0)), dt)
    w_sup_con = jnp.asarray(float(c.get("w_sup_con", 50.0)), dt)
    cap_fe = jnp.asarray(float(c.get("cap_fe", 15.0)), dt)
    cap_con = jnp.asarray(float(c.get("cap_con", 60.0)), dt)

    def _loc_to_C_cur(local_46, ax_c, phi_c, mask_c, minor_radius_n):
        a = jnp.maximum(jnp.asarray(minor_radius_n, dt), jnp.asarray(1e-4, dt))
        U = local_46[:, 0:15] * a
        V = local_46[:, 15:30] * a
        Z = local_46[:, 30:45] * a
        U = U.at[:, scfm.COIL_ORDER].add(ax_c[:, 0])
        Z = Z.at[:, scfm.COIL_ORDER].add(ax_c[:, 1])
        cp = jnp.cos(phi_c)[:, None]
        sp = jnp.sin(phi_c)[:, None]
        cx = cp * U - sp * V
        cy = sp * U + cp * V
        cz = Z
        C = jnp.stack([cx, cy, cz], axis=1)
        raw_cur = local_46[:, 45] * mask_c.astype(dt)
        n_act = jnp.maximum(jnp.sum(mask_c.astype(dt)), jnp.asarray(1.0, dt))
        mean_abs = jnp.sum(jnp.abs(raw_cur)) / n_act
        cur = raw_cur / jnp.maximum(mean_abs, jnp.asarray(1e-3, dt))
        return C, cur, a

    def _sym_slice(nfp):
        nf_i = jnp.clip(jnp.asarray(nfp, jnp.int32), 1, af.NFP_MAX_AMP)
        if fixed_s is not None:
            return nf_i, R_tab_j[nf_i, :fixed_s], s_tab_j[nf_i, :fixed_s], m_tab_j[nf_i, :fixed_s]
        return nf_i, R_tab_j[nf_i], s_tab_j[nf_i], m_tab_j[nf_i]

    def _safe_min_last(arr):
        """Blackwell sm_120 NaN-safe min over last axis via stop_gradient(argmin) + take_along_axis."""
        idx = jax.lax.stop_gradient(jnp.argmin(arr, axis=-1))
        return jnp.take_along_axis(arr, idx[..., None], axis=-1)[..., 0], idx

    def _safe_max_last(arr):
        """Blackwell sm_120 NaN-safe max over last axis via stop_gradient(argmax) + take_along_axis."""
        idx = jax.lax.stop_gradient(jnp.argmax(arr, axis=-1))
        return jnp.take_along_axis(arr, idx[..., None], axis=-1)[..., 0], idx

    def eval_pde(C, cur, mask_c, nfp, surf_xyz, surf_nrm, surf_da, bn_target, req_fe):
        """Exact scale-invariant finite-beta Biot-Savart PDE + max-normalized L_8 oracle & sup loss."""
        _, R_sym, s_sym, m_sym = _sym_slice(nfp)
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        w_sc = m_sym[:, None] * mask_c.astype(dt)[None, :]
        I_all = (s_sym[:, None] * cur[None, :] * w_sc)[:, :, None, None]
        r_flat = r_all.reshape(-1, 3)
        Idl_flat = (dl_all * I_all).reshape(-1, 3)

        n_pts_s = surf_xyz.shape[0]
        n_ch = 8 if (n_pts_s % 8 == 0) else (4 if (n_pts_s % 4 == 0) else 1)

        @jax.checkpoint
        def _chunk_dip(xs_c):
            diff = xs_c[:, None, :] - r_flat[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + jnp.asarray(1e-8, dt)
            return jnp.sum(jnp.cross(Idl_flat[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B = jax.lax.map(_chunk_dip, surf_xyz.reshape(n_ch, -1, 3)).reshape(-1, 3)
        B_mag = jnp.sqrt(jnp.sum(B * B, axis=-1) + jnp.asarray(1e-10, dt))
        da_w = jnp.maximum(surf_da, jnp.asarray(1e-12, dt))
        da_w = da_w / jnp.sum(da_w)
        B_bar = jnp.sum(da_w * B_mag) + jnp.asarray(1e-8, dt)

        # Exact scale-invariant finite-beta normal-field residual r_n (reduces identically to vacuum fe when bn_target=0)
        r_n = (jnp.sum(B * surf_nrm, axis=-1) - B_bar * bn_target) / B_mag
        r_abs = jnp.abs(r_n)
        fe_max, _ = _safe_max_last(r_abs)
        bn_rms = jnp.sqrt(jnp.sum(da_w * r_abs * r_abs) + jnp.asarray(1e-12, dt))

        # Max-normalized L_12 oracle potential at fixed fe_ref=0.015 (v3.2: 2.5x sharper hotspot minimax!)
        r_hat = r_n / fe_ref
        m_max = jax.lax.stop_gradient(jnp.max(jnp.abs(r_hat))) + jnp.asarray(1e-8, dt)
        u_p = r_hat / m_max
        u12_pow = jnp.sum(da_w * (u_p ** 12)) + jnp.asarray(1e-12, dt)
        u12 = u12_pow ** (1.0 / 12.0)
        r_l12 = m_max * u12
        l_pde_oracle = jnp.asarray(0.25, dt) * jnp.sum(da_w * r_hat * r_hat) + jnp.asarray(0.75, dt) * (r_l12 * r_l12)
        h_hot = jnp.log1p((u_p ** 10) / (u12 ** 10 + jnp.asarray(1e-6, dt)))
        # Exact strict-SPD IRLS weights matching grad(0.25*L2^2 + 0.75*L12^2) (Professor Nit #2!)
        w_eff_sg = jax.lax.stop_gradient(da_w * (jnp.asarray(0.5, dt) + jnp.asarray(1.5, dt) * (u_p ** 10) / (u12_pow ** (10.0 / 12.0) + jnp.asarray(1e-8, dt))))

        # Target-margined peak-aware supervision loss (L2 + L12 + 0.35*max^2, Professor Nit #2!)
        fe_t = jnp.maximum(m_fe * req_fe, jnp.asarray(0.0025, dt))
        fe_den = jnp.maximum(req_fe, jnp.asarray(0.005, dt))
        r_exc = jnp.maximum(r_abs - fe_t, jnp.asarray(0.0, dt)) / fe_den
        m_e = jax.lax.stop_gradient(jnp.max(r_exc)) + jnp.asarray(1e-8, dt)
        u_e = r_exc / m_e
        l12_e = m_e * ((jnp.sum(da_w * (u_e ** 12)) + jnp.asarray(1e-12, dt)) ** (1.0 / 12.0))
        r_exc_max, _ = _safe_max_last(r_exc)
        h_fe_sup = jnp.sum(da_w * r_exc * r_exc) + l12_e * l12_e + jnp.asarray(0.35, dt) * (r_exc_max * r_exc_max)
        raw_fe_viol = jnp.maximum(fe_max - req_fe, jnp.asarray(0.0, dt)) / fe_den

        return {
            "B": B,
            "B_mag": B_mag,
            "B_bar": B_bar,
            "r_n": r_n,
            "r_hat": r_hat,
            "fe_max": fe_max,
            "bn_rms": bn_rms,
            "l_pde_oracle": l_pde_oracle,
            "h_hot": h_hot,
            "w_eff_sg": w_eff_sg,
            "h_fe_sup": h_fe_sup,
            "raw_fe_viol": raw_fe_viol,
        }

    def eval_constraints_and_al(
        C,
        cur,
        x_std,
        mask_c,
        nfp,
        surf_xyz,
        a,
        con_spec: dict[str, Any],
        lam_al,
        rho_al,
        phi_c=None,
        surf_xyz_cp=None,
        extra_con_fn: Callable | None = None,
        surf_da=None,
    ):
        """Universal PHR-AL constraint oracle + pure-geometry intrinsic curve regularity (Nit #1)."""
        NC_CUR = C.shape[0]
        nf_i, R_sym, s_sym, m_sym = _sym_slice(nfp)
        m_f = mask_c.astype(dt)
        n_act = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, dt))
        w_sc = m_sym[:, None] * m_f[None, :]

        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (jnp.asarray(1e-4, dt) * a) ** 2)
        spd_safe = jnp.maximum(spd, jnp.asarray(0.08, dt) * a)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (jnp.asarray(1e-5, dt) * a * a) ** 2) / (spd_safe ** 3) * a

        # ---- 1. Pure-Geometry Intrinsic Curve Regularity (Nit #1: ZERO req_cc dependence!) ----
        # Exact tangential nullspace stiffness: Var(|r'|) / mean(|r'|)^2
        spd_mean = jnp.mean(spd, axis=-1, keepdims=True) + jnp.asarray(1e-6, dt) * a
        arc_var = jnp.mean(((spd - spd_mean) / spd_mean) ** 2, axis=-1)  # (NC,)
        c_arc = jnp.sqrt(jnp.sum(m_f * arc_var) / n_act + jnp.asarray(1e-10, dt))

        # Intra-coil self-clearance (sm_120 NaN-safe!)
        d_self2 = jnp.sum((p_g[:, :, None, :] - p_g[:, None, :, :]) ** 2, axis=-1)
        d_self2_m = jnp.where(self_far_mask[None, :, :], d_self2, jnp.asarray(1e6, dt))
        d_self2_min, _ = _safe_min_last(d_self2_m)
        d_self_pt = jnp.sqrt(jnp.maximum(d_self2_min, jnp.asarray(0.0, dt)) + (jnp.asarray(1e-4, dt) * a) ** 2) / a
        d_self_per_coil, _ = _safe_min_last(d_self_pt)
        d_self_min, _ = _safe_min_last(jnp.where(mask_c, d_self_per_coil, jnp.asarray(1e3, dt)))
        r_self_pts = jnp.maximum(d_self_t - d_self_pt, jnp.asarray(0.0, dt)) / d_self_t
        c_self = jnp.sqrt(jnp.sum(m_f[:, None] * (r_self_pts ** 2)) / (n_act * float(p_geom)) + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt)
        c_self = jnp.maximum(c_self, jnp.asarray(0.0, dt))

        # Pure Z-axis floor using signed local radial U_pts >= 0.25*a (prevents R<0 crossing on A=2.5!)
        R_pts = jnp.sqrt(p_g[:, :, 0] ** 2 + p_g[:, :, 1] ** 2 + jnp.asarray(1e-10, dt))
        if phi_c is not None:
            U_pts = p_g[:, :, 0] * jnp.cos(phi_c)[:, None] + p_g[:, :, 1] * jnp.sin(phi_c)[:, None]
        else:
            U_pts = R_pts
        r_zax_pts = jnp.maximum(jnp.asarray(0.25, dt) * a - U_pts, jnp.asarray(0.0, dt)) / a
        c_zax = jnp.sqrt(jnp.sum(m_f[:, None] * (r_zax_pts ** 2)) / (n_act * float(p_geom)) + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt)
        c_zax = jnp.maximum(c_zax, jnp.asarray(0.0, dt))

        j_intrinsic = jnp.asarray(0.25, dt) * (c_arc ** 2) + jnp.asarray(2.0, dt) * (c_self ** 2) + jnp.asarray(2.0, dt) * (c_zax ** 2)

        # ---- 2. Base Clearances (with independent active masks m_cc, m_cp, m_cv!) ----
        req_cc = jnp.asarray(con_spec["req_cc"], dt)
        req_cp = jnp.asarray(con_spec["req_cp"], dt)
        req_cv = jnp.asarray(con_spec["req_cv"], dt)
        m_cc_on = jnp.asarray(con_spec["m_cc"], dt)
        m_cp_on = jnp.asarray(con_spec["m_cp"], dt)
        m_cv_on = jnp.asarray(con_spec["m_cv"], dt)

        # Coil-to-plasma d_cp (3-half-period + opposite-period band, sm_120 NaN-safe)
        s_cp_base = surf_xyz if surf_xyz_cp is None else surf_xyz_cp
        s_band_0 = s_cp_base
        s_band_1 = s_cp_base @ R_sym[1].T
        s_band_3 = jnp.where(m_sym[3] > 0.5, s_cp_base @ R_sym[3].T, s_band_1) if R_sym.shape[0] > 3 else s_band_1
        opp_idx = jnp.clip(2 * (nf_i // 2), 0, R_sym.shape[0] - 1)
        s_band_opp = jnp.where(m_sym[opp_idx] > 0.5, s_cp_base @ R_sym[opp_idx].T, s_band_1)
        surf_band = jnp.concatenate([s_band_0, s_band_1, s_band_3, s_band_opp], axis=0)

        p_g_n2 = jnp.sum(p_g * p_g, axis=-1, keepdims=True)
        sb_n2 = jnp.sum(surf_band * surf_band, axis=-1)
        d_cp2 = jnp.maximum(p_g_n2 + sb_n2[None, None, :] - 2.0 * jnp.einsum("cpd,qd->cpq", p_g, surf_band), jnp.asarray(0.0, dt))
        d_cp2_min, _ = _safe_min_last(d_cp2)
        d_cp_pts = jnp.sqrt(d_cp2_min + (jnp.asarray(1e-4, dt) * a) ** 2) / a
        cp_per_coil, _ = _safe_min_last(d_cp_pts)
        cp_min, _ = _safe_min_last(jnp.where(mask_c, cp_per_coil, jnp.asarray(1e3, dt)))

        # Coil-to-coil d_cc (sm_120 NaN-safe)
        p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g)
        act_sc = (w_sc > 0.5).reshape(-1)
        p_all_pts = p_all.reshape(-1, 3)
        p_all_n2 = jnp.sum(p_all_pts * p_all_pts, axis=-1)
        slot_of_pt = jnp.repeat(jnp.arange(R_sym.shape[0] * NC_CUR), p_geom)
        act_pt = jnp.repeat(act_sc, p_geom)

        @jax.checkpoint
        def _cc_coil(ci):
            qi = p_g[ci]
            q_n2 = jnp.sum(qi * qi, axis=-1, keepdims=True)
            d2 = jnp.maximum(q_n2 + p_all_n2[None, :] - 2.0 * (qi @ p_all_pts.T), jnp.asarray(0.0, dt))
            ok = act_pt & (slot_of_pt != ci)
            d2_m = jnp.where(ok[None, :], d2, jnp.asarray(1e6, dt))
            dm2, _ = _safe_min_last(d2_m)
            return jnp.sqrt(jnp.maximum(dm2, jnp.asarray(0.0, dt)) + (jnp.asarray(1e-4, dt) * a) ** 2) / a

        d_cc_pts = jax.vmap(_cc_coil)(jnp.arange(NC_CUR))
        cc_per_coil, _ = _safe_min_last(d_cc_pts)
        cc_min, _ = _safe_min_last(jnp.where(mask_c, cc_per_coil, jnp.asarray(1e3, dt)))

        cv_per_coil, _ = _safe_max_last(kappa_a)
        cv_max, _ = _safe_max_last(jnp.where(mask_c, cv_per_coil, jnp.asarray(0.0, dt)))

        # Chord-based inboard bore constraint (paired strictly with m_cc_on, Nit #1!)
        sin_half = jnp.maximum(jnp.sin(math.pi / (2.0 * nf_i.astype(dt) * n_act)), jnp.asarray(1e-4, dt))
        r_bore_cc = jnp.maximum(jnp.asarray(0.28, dt) * a, jnp.asarray(1.05, dt) * req_cc * a / (2.0 * sin_half))

        # Smooth RMS-hinge + peak violation scalars (dimensionless, <=0 when satisfied with margin)
        def _pt_viol_rms_max(exc_pts, denom):
            # exc_pts: (NC, P_g), >=0
            norm_e = exc_pts / denom
            rms_v = jnp.sqrt(jnp.sum(m_f[:, None] * norm_e * norm_e) / (n_act * float(p_geom)) + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt)
            max_v, _ = _safe_max_last(jnp.where(mask_c[:, None], norm_e, jnp.asarray(0.0, dt)).reshape(-1))
            return jnp.asarray(0.5, dt) * (jnp.maximum(rms_v, jnp.asarray(0.0, dt)) + max_v)

        c_cc = m_cc_on * _pt_viol_rms_max(jnp.maximum(m_cc * req_cc - d_cc_pts, jnp.asarray(0.0, dt)), jnp.maximum(req_cc, jnp.asarray(0.1, dt)))
        c_cp = m_cp_on * _pt_viol_rms_max(jnp.maximum(m_cp * req_cp - d_cp_pts, jnp.asarray(0.0, dt)), jnp.maximum(req_cp, jnp.asarray(0.1, dt)))
        c_cv = m_cv_on * _pt_viol_rms_max(jnp.maximum(kappa_a - m_cv * req_cv, jnp.asarray(0.0, dt)), jnp.maximum(req_cv, jnp.asarray(0.5, dt)))
        c_bore = m_cc_on * _pt_viol_rms_max(jnp.maximum(r_bore_cc - U_pts, jnp.asarray(0.0, dt)), a)

        # ---- 3. Disjoint Meta-Training Auxiliary Constraints (Blocker 6: ZERO |V_c|, ZERO spheres!) ----
        # 3a. Arc-length cap L_c / a <= L_max
        len_per_coil = (jnp.asarray(2.0 * math.pi / float(p_geom), dt) * jnp.sum(spd, axis=-1)) / a  # (NC,)
        m_len = jnp.asarray(con_spec["m_aux_len"], dt)
        len_cap = jnp.asarray(con_spec["aux_len_cap"], dt)  # (NC,) or scalar
        exc_len = jnp.maximum(len_per_coil - len_cap, jnp.asarray(0.0, dt)) / jnp.maximum(len_cap, jnp.asarray(5.0, dt))
        c_aux_len = m_len * jnp.maximum(jnp.sqrt(jnp.sum(m_f * exc_len * exc_len) / n_act + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))

        # 3b. Outer cryostat envelope: R <= R_max, |Z| <= Z_max
        m_cryo = jnp.asarray(con_spec["m_aux_cryo"], dt)
        r_cap = jnp.asarray(con_spec["aux_r_max"], dt)
        z_cap = jnp.asarray(con_spec["aux_z_max"], dt)
        exc_cryo = jnp.maximum(R_pts - r_cap, jnp.asarray(0.0, dt)) / a + jnp.maximum(jnp.abs(p_g[:, :, 2]) - z_cap, jnp.asarray(0.0, dt)) / a
        c_aux_cryo = m_cryo * _pt_viol_rms_max(exc_cryo, jnp.asarray(1.0, dt))

        # 3c. Prescribed current target |I_c - I_tgt| <= 0.04
        m_cur = jnp.asarray(con_spec["m_aux_cur"], dt)
        cur_tgt = jnp.asarray(con_spec["aux_cur_tgt"], dt)  # (NC,)
        exc_cur = jnp.maximum(jnp.abs(cur - cur_tgt) - jnp.asarray(0.04, dt), jnp.asarray(0.0, dt))
        c_aux_cur = m_cur * jnp.maximum(jnp.sqrt(jnp.sum(m_f * exc_cur * exc_cur) / n_act + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))

        # 3d. Integral L_2 RMS curvature rms(kappa_a) <= k_rms_cap
        m_krms = jnp.asarray(con_spec["m_aux_krms"], dt)
        krms_cap = jnp.asarray(con_spec["aux_krms_cap"], dt)
        krms_coil = jnp.sqrt(jnp.mean(kappa_a * kappa_a, axis=-1) + jnp.asarray(1e-8, dt))
        exc_krms = jnp.maximum(krms_coil - krms_cap, jnp.asarray(0.0, dt)) / jnp.maximum(krms_cap, jnp.asarray(0.5, dt))
        c_aux_krms = m_krms * jnp.maximum(jnp.sqrt(jnp.sum(m_f * exc_krms * exc_krms) / n_act + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))

        # 3e. Abstract random smooth Fourier-mode penalty ||w * (x - x_ref)||_rms <= tau (un-guessable from geometry!)
        m_fmode = jnp.asarray(con_spec["m_aux_fmode"], dt)
        fm_w = jnp.asarray(con_spec["aux_fmode_w"], dt)        # (NC, 46) >= 0
        fm_ref = jnp.asarray(con_spec["aux_fmode_ref"], dt)    # (NC, 46)
        fm_tau = jnp.asarray(con_spec["aux_fmode_tau"], dt)    # scalar > 0
        fm_dist = jnp.sqrt(jnp.sum(m_f[:, None] * fm_w * ((x_std - fm_ref) ** 2)) / (n_act * float(scfm.LATENT_DIM)) + jnp.asarray(1e-10, dt))
        c_aux_fmode = m_fmode * jnp.maximum(fm_dist - fm_tau, jnp.asarray(0.0, dt)) / jnp.maximum(fm_tau, jnp.asarray(0.1, dt))

        # Base 9-slot constraint vector (indices 0..8) — balanced PHR-AL weights shared identically by C1/C2/N-0/N
        c_base = jnp.stack([c_cc, c_cp, c_cv, c_bore, c_aux_len, c_aux_cryo, c_aux_cur, c_aux_krms, c_aux_fmode])
        w_base = jnp.asarray([2.5, 2.5, 1.5, 2.5, 1.8, 1.8, 1.5, 1.5, 1.8], dt)

        # ---- 4. Arbitrary Test-Time Plug-and-Play Constraints (`extra_con_fn`) ----
        c_vec = c_base
        w_vec = w_base
        if extra_con_fn is not None:
            if getattr(extra_con_fn, "_uses_physical_ctx", False):
                r0_m = jnp.asarray(con_spec.get("R0_m", 1.0), dt)
                sda_u = jnp.ones((surf_xyz.shape[0],), dt) if surf_da is None else jnp.asarray(surf_da, dt)
                con_ctx = {
                    "pts_u_m": p_g * r0_m,
                    "d1_u_m": d1_g * r0_m,
                    "d2_u_m": d2_g * r0_m,
                    "pts_all_m": p_all * r0_m,
                    "cur_rel": cur,
                    "C_norm": C,
                    "x_std": x_std,
                    "mask_c": jnp.asarray(mask_c, jnp.bool_),
                    "mask_sym": (m_sym > jnp.asarray(0.5, dt)),
                    "R_sym": R_sym,
                    "s_sym": s_sym,
                    "nfp": nfp,
                    "R0_m": r0_m,
                    "a_m": a * r0_m,
                    "a_n": a,
                    "surf_xyz_m": surf_xyz * r0_m,
                    "surf_da_m2": sda_u * (r0_m * r0_m),
                }
                c_ext, w_ext = extra_con_fn(con_ctx, con_spec.get("con_params", None))
            else:
                c_ext, w_ext = extra_con_fn(C, cur, x_std, mask_c, a)
            c_vec = jnp.concatenate([c_vec, jnp.asarray(c_ext, dt)], axis=0)
            w_vec = jnp.concatenate([w_vec, jnp.asarray(w_ext, dt)], axis=0)
        if "cood_spec" in con_spec:
            from eval import constraint_ood_bench as cood

            sda_use = jnp.ones((surf_xyz.shape[0],), dt) if surf_da is None else jnp.asarray(surf_da, dt)
            c_ood, w_ood = cood.eval_constraint_spec_jax(
                C, cur, mask_c, nfp, a, surf_xyz, sda_use, con_spec["cood_spec"],
                B_g_j=B_g_j, dB_g_j=dB_g_j, d2B_g_j=d2B_g_j,
                R_sym=R_sym, s_sym=s_sym, m_sym=m_sym,
            )
            c_vec = jnp.concatenate([c_vec, jnp.asarray(c_ood, dt)], axis=0)
            w_vec = jnp.concatenate([w_vec, jnp.asarray(w_ood, dt)], axis=0)

        # Exact Powell-Hestenes-Rockafellar AL potential
        if lam_al is None:
            lam_use = jnp.zeros_like(c_vec)
        else:
            lam_arr = jnp.asarray(lam_al, dt)
            if lam_arr.shape[0] < c_vec.shape[0]:
                lam_use = jnp.pad(lam_arr, (0, c_vec.shape[0] - lam_arr.shape[0]))
            else:
                lam_use = lam_arr[: c_vec.shape[0]]
        rho_f = jnp.maximum(jnp.asarray(rho_al, dt), jnp.asarray(1e-4, dt))
        pos = jnp.maximum(jnp.asarray(0.0, dt), lam_use + rho_f * c_vec)
        phi_al = jnp.asarray(0.5, dt) / rho_f * jnp.sum(w_vec * (pos * pos - lam_use * lam_use)) + j_intrinsic

        # Direct supervision penalty (quadratic + optional textbook Exact-L1 Huber for non-vanishing grad at c -> 0+!)
        c_pos_sup = jnp.maximum(c_vec, jnp.asarray(0.0, dt))
        l1_con_w = jnp.asarray(float(c.get("exact_l1_con", 0.0)), dt)
        h_con_sup = c_pos_sup * c_pos_sup + l1_con_w * (
            jnp.sqrt(c_pos_sup * c_pos_sup + jnp.asarray(1e-6, dt)) - jnp.asarray(1e-3, dt)
        )
        j_con_sup = w_sup_con * jnp.sum(w_vec * h_con_sup) + jnp.asarray(15.0, dt) * j_intrinsic

        # Un-margined raw constraint violation across ALL active constraints + c_zax (Professor Nit #3!)
        raw_base = (
            m_cc_on * jnp.maximum(req_cc - cc_min, jnp.asarray(0.0, dt)) / jnp.maximum(req_cc, jnp.asarray(0.1, dt))
            + m_cp_on * jnp.maximum(req_cp - cp_min, jnp.asarray(0.0, dt)) / jnp.maximum(req_cp, jnp.asarray(0.1, dt))
            + m_cv_on * jnp.maximum(cv_max - req_cv, jnp.asarray(0.0, dt)) / jnp.maximum(req_cv, jnp.asarray(0.5, dt))
            + jnp.maximum(d_self_t - d_self_min, jnp.asarray(0.0, dt)) / d_self_t
            + c_zax
            + c_bore
            + jnp.sum(jnp.maximum(c_vec[4:], jnp.asarray(0.0, dt)))
        )
        c_pos = jnp.maximum(c_vec, jnp.asarray(0.0, dt))
        c_max, _ = _safe_max_last(c_pos)
        c_rms = jnp.sqrt(jnp.mean(c_pos * c_pos) + jnp.asarray(1e-12, dt))
        # Professor Fix #1: c_gate includes c_self & c_zax (excludes always-nonzero c_arc)
        c_gate = jnp.maximum(c_max, jnp.maximum(c_self, c_zax))

        return {
            "phi_al": phi_al,
            "j_con_sup": j_con_sup,
            "j_intrinsic": j_intrinsic,
            "c_vec": c_vec,
            "w_vec": w_vec,
            "c_max": c_max,
            "c_rms": c_rms,
            "c_gate": c_gate,
            "raw_con_viol": raw_base,
            "cc_min": cc_min,
            "cp_min": cp_min,
            "cv_max": cv_max,
            "d_self_min": d_self_min,
            "len_per_coil": len_per_coil,
            "p_g": p_g,
            "R_pts": R_pts,
            "kappa_a": kappa_a,
        }

    def eval_dual_oracle(
        x_std,
        base_loc,
        mode_mean,
        mode_std,
        ax_c,
        phi_c,
        mask_c,
        nfp,
        surf_xyz,
        surf_nrm,
        surf_da,
        bn_target,
        minor_radius_n,
        req_fe,
        con_spec,
        lam_al,
        rho_al,
        extra_con_fn: Callable | None = None,
    ):
        """Compute ONE Biot-Savart VJP (g_pde) + ONE Constraint VJP (g_con) — ZERO JVPs!"""
        m_f = mask_c.astype(dt)[:, None]

        def _pde_fn(x_in):
            loc = base_loc + x_in * mode_std[None, :] + mode_mean[None, :]
            C, cur, _ = _loc_to_C_cur(loc, ax_c, phi_c, mask_c, minor_radius_n)
            po = eval_pde(C, cur, mask_c, nfp, surf_xyz, surf_nrm, surf_da, bn_target, req_fe)
            return po["l_pde_oracle"], po

        def _con_fn(x_in):
            loc = base_loc + x_in * mode_std[None, :] + mode_mean[None, :]
            C, cur, a = _loc_to_C_cur(loc, ax_c, phi_c, mask_c, minor_radius_n)
            co = eval_constraints_and_al(C, cur, x_in, mask_c, nfp, surf_xyz, a, con_spec, lam_al, rho_al, phi_c=phi_c, extra_con_fn=extra_con_fn, surf_da=surf_da)
            return co["phi_al"], co

        (_, po), g_pde = jax.value_and_grad(_pde_fn, has_aux=True)(x_std)
        (_, co), g_con = jax.value_and_grad(_con_fn, has_aux=True)(x_std)
        g_pde = jnp.where(jnp.isfinite(g_pde), g_pde, jnp.asarray(0.0, dt)) * m_f
        g_con = jnp.where(jnp.isfinite(g_con), g_con, jnp.asarray(0.0, dt)) * m_f

        j_raw_all = po["raw_fe_viol"] + co["raw_con_viol"]
        return {
            "g_pde": g_pde,
            "g_con": g_con,
            "po": po,
            "co": co,
            "j_raw": j_raw_all,
            "raw_fe_viol": po["raw_fe_viol"],
            "raw_con_viol": co["raw_con_viol"],
        }

    def eval_supervision(
        x_std,
        base_loc,
        mode_mean,
        mode_std,
        ax_c,
        phi_c,
        mask_c,
        nfp,
        surf_xyz,
        surf_nrm,
        surf_da,
        bn_target,
        minor_radius_n,
        req_fe,
        con_spec,
        surf_xyz_cp=None,
        extra_con_fn: Callable | None = None,
    ):
        """Differentiable supervision loss on either 16x16 or phase-jittered 36x24 super-Nyquist grid."""
        loc = base_loc + x_std * mode_std[None, :] + mode_mean[None, :]
        C, cur, a = _loc_to_C_cur(loc, ax_c, phi_c, mask_c, minor_radius_n)
        po = eval_pde(C, cur, mask_c, nfp, surf_xyz, surf_nrm, surf_da, bn_target, req_fe)
        co = eval_constraints_and_al(
            C, cur, x_std, mask_c, nfp, surf_xyz, a, con_spec, None, jnp.asarray(1.0, dt),
            phi_c=phi_c, surf_xyz_cp=surf_xyz_cp, extra_con_fn=extra_con_fn, surf_da=surf_da,
        )
        # Decoupled separately-capped supervision loss (v3.1: zero constraint gradient crushing!)
        j_fe_raw = w_sup_fe * po["h_fe_sup"]
        j_con_raw = co["j_con_sup"]
        j_fe_cap = cap_fe * jnp.log1p(jnp.maximum(j_fe_raw, jnp.asarray(0.0, dt)) / cap_fe)
        j_con_cap = cap_con * jnp.log1p(jnp.maximum(j_con_raw, jnp.asarray(0.0, dt)) / cap_con)
        j_sup = j_fe_cap + j_con_cap
        j_raw = po["raw_fe_viol"] + co["raw_con_viol"]
        return {
            "j_sup": j_sup,
            "j_fe_cap": j_fe_cap,
            "j_con_cap": j_con_cap,
            "j_raw": j_raw,
            "raw_fe_viol": po["raw_fe_viol"],
            "raw_con_viol": co["raw_con_viol"],
            "fe_max": po["fe_max"],
            "bn_rms": po["bn_rms"],
            "cc_min": co["cc_min"],
            "cp_min": co["cp_min"],
            "cv_max": co["cv_max"],
            "c_max": co["c_max"],
        }

    return {
        "loc_to_C_cur": _loc_to_C_cur,
        "eval_pde": eval_pde,
        "eval_constraints_and_al": eval_constraints_and_al,
        "eval_dual_oracle": eval_dual_oracle,
        "eval_supervision": eval_supervision,
    }


def make_default_con_spec_jax(reqs, n_coils_pad: int = scfm.NC_MAX, dtype=None) -> dict[str, Any]:
    """Create standard active (cc, cp, cv) con_spec with all 5 training aux constraints turned OFF."""
    import jax.numpy as jnp

    dt = jnp.float32 if dtype is None else dtype
    return {
        "req_cc": jnp.asarray(reqs[0], dt),
        "req_cp": jnp.asarray(reqs[1], dt),
        "req_cv": jnp.asarray(reqs[2], dt),
        "m_cc": jnp.asarray(1.0, dt),
        "m_cp": jnp.asarray(1.0, dt),
        "m_cv": jnp.asarray(1.0, dt),
        "m_aux_len": jnp.asarray(0.0, dt),
        "aux_len_cap": jnp.full((n_coils_pad,), 40.0, dt),
        "m_aux_cryo": jnp.asarray(0.0, dt),
        "aux_r_max": jnp.asarray(10.0, dt),
        "aux_z_max": jnp.asarray(10.0, dt),
        "m_aux_cur": jnp.asarray(0.0, dt),
        "aux_cur_tgt": jnp.ones((n_coils_pad,), dt),
        "m_aux_krms": jnp.asarray(0.0, dt),
        "aux_krms_cap": jnp.asarray(10.0, dt),
        "m_aux_fmode": jnp.asarray(0.0, dt),
        "aux_fmode_w": jnp.zeros((n_coils_pad, scfm.LATENT_DIM), dt),
        "aux_fmode_ref": jnp.zeros((n_coils_pad, scfm.LATENT_DIM), dt),
        "aux_fmode_tau": jnp.asarray(1.0, dt),
    }


# =============================================================================
# 4. Strictly Unseen Test-Time Constraint-OOD Oracles (NEVER used in training!)
# =============================================================================

def make_unseen_planarity_con_fn(tau_sigma3: float = 1.0, p_geom: int = 48, weight: float = 2.0):
    """Unseen Constraint-OOD #1: PCA out-of-plane non-planarity sigma_3 / a <= tau_sigma3."""
    import jax
    import jax.numpy as jnp

    B_g, _, _, _ = rb.desc_fourier_basis(p_geom, scfm.COIL_ORDER)

    def _fn(C, cur, x_std, mask_c, a):
        dt = C.dtype
        B_j = jnp.asarray(B_g, dt)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_j)  # (NC, P, 3)
        mu = jnp.mean(p_g, axis=1, keepdims=True)
        q = (p_g - mu) / a
        cov = jnp.einsum("cpi,cpj->cij", q, q) / float(p_geom)
        # Smallest eigenvalue of 3x3 symmetric covariance = sigma_3^2 (add tiny eps for smooth grad)
        eigvals = jnp.linalg.eigvalsh(cov + jnp.asarray(1e-7, dt) * jnp.eye(3, dtype=dt)[None, :, :])
        sig3 = jnp.sqrt(jnp.maximum(eigvals[:, 0], jnp.asarray(1e-8, dt)))
        m_f = mask_c.astype(dt)
        n_act = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, dt))
        tau = jnp.asarray(tau_sigma3, dt)
        exc = jnp.maximum(sig3 - tau, jnp.asarray(0.0, dt)) / jnp.maximum(tau, jnp.asarray(0.2, dt))
        rms_v = jnp.maximum(jnp.sqrt(jnp.sum(m_f * exc * exc) / n_act + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))
        idx_m = jax.lax.stop_gradient(jnp.argmax(jnp.where(mask_c, exc, jnp.asarray(0.0, dt))))
        max_v = jnp.where(mask_c[idx_m], exc[idx_m], jnp.asarray(0.0, dt))
        c_pl = jnp.asarray(0.5, dt) * (rms_v + max_v)
        return jnp.asarray([c_pl], dt), jnp.asarray([weight], dt)

    return _fn


def make_unseen_port_cylinder_con_fn(
    port_r0: float,
    port_z0: float,
    port_phi: float,
    port_radius_a: float = 0.45,
    p_geom: int = 48,
    weight: float = 3.0,
    nfp: int = 1,
    full_torus: bool = False,
):
    """Unseen Constraint-OOD #2: 3D Outboard Maintenance Port Cylinder keep-out corridor.

    Port axis starts at (port_r0*cos(port_phi), port_r0*sin(port_phi), port_z0) and extends radially
    outward along (cos(port_phi), sin(port_phi), 0). Coils must stay >= port_radius_a * a outside.
    When `full_torus=True`, enforces clearance across ALL `2 * nfp * nc` stellarator-symmetry-expanded
    coils (including the phi=0 mirror coil and adjacent field-period coils), not just unique half-period coils.
    """
    import jax
    import jax.numpy as jnp

    B_g, _, _, _ = rb.desc_fourier_basis(p_geom, scfm.COIL_ORDER)
    nfp_c = max(1, min(int(nfp), af.NFP_MAX_AMP))
    R_sym_np = af._R_TAB_NP[nfp_c, : 2 * nfp_c] if bool(full_torus) else None

    def _fn(C, cur, x_std, mask_c, a):
        dt = C.dtype
        B_j = jnp.asarray(B_g, dt)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_j)  # (NC, P, 3)
        if R_sym_np is not None:
            R_sym_j = jnp.asarray(R_sym_np, dt)  # (2*nfp, 3, 3)
            p_eval = jnp.einsum("sij,cpj->scpi", R_sym_j, p_g).reshape(-1, p_geom, 3)  # (2*nfp*NC, P, 3)
            m_eval = jnp.tile(mask_c, (R_sym_np.shape[0],))  # (2*nfp*NC,)
        else:
            p_eval = p_g
            m_eval = mask_c
        cph = jnp.asarray(math.cos(port_phi), dt)
        sph = jnp.asarray(math.sin(port_phi), dt)
        orig = jnp.asarray([port_r0 * math.cos(port_phi), port_r0 * math.sin(port_phi), port_z0], dt)
        dir_v = jnp.asarray([cph, sph, 0.0], dt)
        rel = p_eval - orig[None, None, :]
        # Projection onto half-ray s >= 0 (outboard corridor!)
        s_proj = jnp.maximum(jnp.sum(rel * dir_v[None, None, :], axis=-1), jnp.asarray(0.0, dt))
        closest = orig[None, None, :] + s_proj[:, :, None] * dir_v[None, None, :]
        dist_a = jnp.sqrt(jnp.sum((p_eval - closest) ** 2, axis=-1) + (jnp.asarray(1e-4, dt) * a) ** 2) / a
        r_req = jnp.asarray(port_radius_a, dt)
        exc = jnp.maximum(r_req - dist_a, jnp.asarray(0.0, dt)) / jnp.maximum(r_req, jnp.asarray(0.1, dt))
        m_f = m_eval.astype(dt)
        n_act = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, dt))
        rms_v = jnp.maximum(jnp.sqrt(jnp.sum(m_f[:, None] * exc * exc) / (n_act * float(p_geom)) + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))
        flat = jnp.where(m_eval[:, None], exc, jnp.asarray(0.0, dt)).reshape(-1)
        idx_m = jax.lax.stop_gradient(jnp.argmax(flat))
        max_v = flat[idx_m]
        c_port = jnp.asarray(0.5, dt) * (rms_v + max_v)
        return jnp.asarray([c_port], dt), jnp.asarray([weight], dt)

    return _fn


def measure_port_clearance_np(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    port_r0: float,
    port_z0: float,
    port_phi: float,
    minor_radius: float,
    nfp: int = 1,
    sym: bool = True,
    n_pts: int = 128,
) -> dict[str, float]:
    """Measure exact Euclidean clearance (in units of a) to the 3D outboard port cylinder.

    Returns both unique half-period (`min_unique_a`) and full-torus `2*nfp*nc` (`min_full_torus_a`)
    clearances so mirror-coil intrusions across phi=0 are never hidden.
    """
    pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts)
    pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=int(nfp), sym=bool(sym))
    orig = np.array([port_r0 * math.cos(port_phi), port_r0 * math.sin(port_phi), port_z0], dtype=np.float64)
    dir_v = np.array([math.cos(port_phi), math.sin(port_phi), 0.0], dtype=np.float64)
    a_safe = max(float(minor_radius), 1e-8)

    def _min_d(pts_arr: np.ndarray) -> float:
        rel = pts_arr - orig[None, None, :]
        s_p = np.maximum(np.sum(rel * dir_v[None, None, :], axis=-1), 0.0)
        closest = orig[None, None, :] + s_p[:, :, None] * dir_v[None, None, :]
        return float(np.min(np.linalg.norm(pts_arr - closest, axis=-1)) / a_safe)

    return {
        "min_unique_a": _min_d(pts_u),
        "min_full_torus_a": _min_d(pts_all),
    }


def make_unseen_bmax_lorentz_con_fn(
    bmax_cap_ratio: float = 2.6,
    a_pack_over_a: float = 0.08,
    p_geom: int = 48,
    weight: float = 2.0,
):
    """Unseen Constraint-OOD #3: Coupled Multiphysics HTS Winding-Pack B_max / B_0 Proxy.

    Uses the standard finite-build circular/rectangular conductor peak-field formula combining
    self-field (I_c / a_pack * (1 + 0.5*a_pack*kappa)) with mutual-field superposition from
    neighboring coils (normalized by mean current |I|=1 -> dimensionless B_max / B_0 proxy).
    Nonlinear coupled function of BOTH geometry (kappa, pairwise 1/d) AND currents I_c!
    """
    import jax
    import jax.numpy as jnp

    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(p_geom, scfm.COIL_ORDER)

    def _fn(C, cur, x_std, mask_c, a):
        dt = C.dtype
        B_j = jnp.asarray(B_g, dt)
        dB_j = jnp.asarray(dB_g, dt)
        d2B_j = jnp.asarray(d2B_g, dt)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_j)
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (jnp.asarray(1e-4, dt) * a) ** 2)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (jnp.asarray(1e-5, dt) * a * a) ** 2) / (jnp.maximum(spd, jnp.asarray(0.08, dt) * a) ** 3) * a

        # Self peak field proxy on winding pack: |I_c| * (1 + 0.25 * kappa_a * a_pack_over_a * 4)
        ap = jnp.asarray(a_pack_over_a, dt)
        b_self = jnp.abs(cur)[:, None] * (jnp.asarray(1.0, dt) + jnp.asarray(0.8, dt) * ap * kappa_a)

        # Mutual field proxy from other half-period coils: sum_{j!=c} |I_j| * ap / d_{cj}
        NC = C.shape[0]
        m_f = mask_c.astype(dt)
        p_flat = p_g.reshape(-1, 3)
        cur_pt = jnp.repeat(jnp.abs(cur) * m_f, p_geom)
        coil_of = jnp.repeat(jnp.arange(NC), p_geom)

        def _mut_one(ci):
            qi = p_g[ci]
            d2 = jnp.sum((qi[:, None, :] - p_flat[None, :, :]) ** 2, axis=-1)
            ok = (coil_of != ci) & (cur_pt > 0.0)
            inv_d = jnp.where(ok[None, :], ap * cur_pt[None, :] / jnp.sqrt(d2 / (a * a) + ap * ap), jnp.asarray(0.0, dt))
            # Scale down by p_geom so sum approximates line-density integral
            return jnp.sum(inv_d, axis=-1) / float(p_geom) * jnp.asarray(4.0, dt)

        b_mut = jax.vmap(_mut_one)(jnp.arange(NC))
        b_tot = b_self + b_mut  # dimensionless proxy (~1.1 - 3.5)
        cap = jnp.asarray(bmax_cap_ratio, dt)
        exc = jnp.maximum(b_tot - cap, jnp.asarray(0.0, dt)) / jnp.maximum(cap, jnp.asarray(0.5, dt))
        n_act = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, dt))
        rms_v = jnp.maximum(jnp.sqrt(jnp.sum(m_f[:, None] * exc * exc) / (n_act * float(p_geom)) + jnp.asarray(1e-12, dt)) - jnp.asarray(1e-6, dt), jnp.asarray(0.0, dt))
        flat = jnp.where(mask_c[:, None], exc, jnp.asarray(0.0, dt)).reshape(-1)
        idx_m = jax.lax.stop_gradient(jnp.argmax(flat))
        max_v = flat[idx_m]
        c_bm = jnp.asarray(0.5, dt) * (rms_v + max_v)
        return jnp.asarray([c_bm], dt), jnp.asarray([weight], dt)

    return _fn


def compute_coupled_bmax_np(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    minor_radius: float,
    a_pack_over_a: float = 0.08,
    p_geom: int = 48,
) -> dict[str, float]:
    """Exact NumPy mirror of `make_unseen_bmax_lorentz_con_fn` returning coupled `b_tot = b_self + b_mut`."""
    p_g, d1_g, d2_g, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=p_geom)
    a = max(float(minor_radius), 1e-8)
    spd = np.sqrt(np.sum(d1_g * d1_g, axis=-1) + (1e-4 * a) ** 2)
    kappa_a = (
        np.sqrt(np.sum(np.cross(d1_g, d2_g) ** 2, axis=-1) + (1e-5 * a * a) ** 2)
        / (np.maximum(spd, 0.08 * a) ** 3)
        * a
    )
    abs_i = np.abs(np.asarray(cur, dtype=np.float64))
    cur_rel = abs_i / max(float(np.mean(abs_i)), 1e-8)
    ap = float(a_pack_over_a)
    b_self = cur_rel[:, None] * (1.0 + 0.8 * ap * kappa_a)

    nc = p_g.shape[0]
    p_flat = p_g.reshape(-1, 3)
    cur_pt = np.repeat(cur_rel, p_geom)
    coil_of = np.repeat(np.arange(nc), p_geom)
    b_mut = np.zeros_like(b_self)
    for ci in range(nc):
        qi = p_g[ci]
        d2 = np.sum((qi[:, None, :] - p_flat[None, :, :]) ** 2, axis=-1)
        ok = coil_of != ci
        inv_d = np.where(ok[None, :], ap * cur_pt[None, :] / np.sqrt(d2 / (a * a) + ap * ap), 0.0)
        b_mut[ci] = np.sum(inv_d, axis=-1) / float(p_geom) * 4.0

    b_tot = b_self + b_mut
    return {
        "b_self_max": float(np.max(b_self)),
        "b_mut_max": float(np.max(b_mut)),
        "b_tot_max": float(np.max(b_tot)),
        "max_cur_ratio": float(np.max(cur_rel)),
    }


# =============================================================================
# 5. Stationary-PDE 2-Loop L-BFGS, Band Normalization & One-Sided Nullspace
# =============================================================================

def _band_rms_norm_jax(g, mask_c, eps_floor: float = 1e-4):
    """4-band RMS-normalized arcsinh gradient (NC, 46) + per-coil 4-band log_rms (NC, 4)."""
    import jax.numpy as jnp

    bm = jnp.asarray(_BAND_MASKS_NP, g.dtype)  # (4, 46)
    m_f = mask_c.astype(g.dtype)[:, None]
    g_m = g * m_f
    n_act_c = jnp.maximum(jnp.sum(m_f), jnp.asarray(1.0, g.dtype))

    # Global band RMS across active coils (keeps relative coil magnitudes intact within each band!)
    b_counts = jnp.maximum(jnp.sum(bm, axis=-1), jnp.asarray(1.0, g.dtype))  # (4,)
    g_sq_b = jnp.einsum("ck,bk->b", g_m * g_m, bm) / (n_act_c * b_counts)  # (4,)
    rms_b = jnp.maximum(jnp.sqrt(g_sq_b + jnp.asarray(1e-12, g.dtype)), jnp.asarray(eps_floor, g.dtype))  # (4,)
    # Broadcast scale per mode index (46,)
    scale_k = jnp.einsum("b,bk->k", rms_b, bm)
    g_tilde = jnp.arcsinh(g_m / scale_k[None, :]) * m_f

    # Per-coil 4-band log RMS scalars (NC, 4)
    c_sq_b = jnp.einsum("ck,bk->cb", g_m * g_m, bm) / b_counts[None, :]
    log_rms_cb = jnp.log1p(jnp.sqrt(c_sq_b + jnp.asarray(1e-12, g.dtype))) * m_f
    return g_tilde, log_rms_cb


def _lbfgs_two_loop_jax(g_pde, S_hist, Y_hist, cnt, mask_c, history: int = LBFGS_HIST):
    """Exact stationary-PDE 2-loop L-BFGS descent direction p1_qn (0 on step 0, Nit #3!)."""
    import jax
    import jax.numpy as jnp

    dt = g_pde.dtype
    m_f = mask_c.astype(dt)[:, None]
    q = g_pde * m_f
    alphas = jnp.zeros((history,), dt)

    def _bwd(carry, k):
        qc, al = carry
        idx = history - 1 - k
        # Valid entries live at the tail [history - cnt, ..., history - 1] because push rolls -1 and writes [-1]!
        valid = idx >= (history - cnt)
        sk = S_hist[idx]
        yk = Y_hist[idx]
        sy = jnp.sum(sk * yk)
        sn = jnp.sqrt(jnp.sum(sk * sk) + jnp.asarray(1e-12, dt))
        yn = jnp.sqrt(jnp.sum(yk * yk) + jnp.asarray(1e-12, dt))
        ok = valid & (sy > jnp.asarray(1e-6, dt) * sn * yn)
        rho = jnp.where(ok, jnp.asarray(1.0, dt) / (sy + jnp.asarray(1e-12, dt)), jnp.asarray(0.0, dt))
        ak = rho * jnp.sum(sk * qc)
        qc = qc - ak * yk
        al = al.at[idx].set(ak)
        return (qc, al), None

    (q, alphas), _ = jax.lax.scan(_bwd, (q, alphas), jnp.arange(history))
    sl = S_hist[history - 1]
    yl = Y_hist[history - 1]
    syl = jnp.sum(sl * yl)
    yyl = jnp.sum(yl * yl)
    snl = jnp.sqrt(jnp.sum(sl * sl) + jnp.asarray(1e-12, dt))
    ynl = jnp.sqrt(yyl + jnp.asarray(1e-12, dt))
    ok_l = (cnt > 0) & (syl > jnp.asarray(1e-6, dt) * snl * ynl)
    gamma = jnp.where(ok_l, jnp.clip(syl / (yyl + jnp.asarray(1e-8, dt)), jnp.asarray(1e-3, dt), jnp.asarray(2.0, dt)), jnp.asarray(0.0, dt))
    r = gamma * q

    def _fwd(rc, k):
        valid = k >= (history - cnt)
        sk = S_hist[k]
        yk = Y_hist[k]
        sy = jnp.sum(sk * yk)
        sn = jnp.sqrt(jnp.sum(sk * sk) + jnp.asarray(1e-12, dt))
        yn = jnp.sqrt(jnp.sum(yk * yk) + jnp.asarray(1e-12, dt))
        ok = valid & (sy > jnp.asarray(1e-6, dt) * sn * yn)
        rho = jnp.where(ok, jnp.asarray(1.0, dt) / (sy + jnp.asarray(1e-12, dt)), jnp.asarray(0.0, dt))
        bk = rho * jnp.sum(yk * rc)
        rc = rc + sk * (alphas[k] - bk)
        return rc, None

    r, _ = jax.lax.scan(_fwd, r, jnp.arange(history))
    # Smooth norm clamp at 1.5; exact 0 on step 0 (cnt == 0 -> gamma == 0 -> r == 0, Nit #3!)
    p_raw = jnp.where(cnt > 0, -r * m_f, jnp.zeros_like(g_pde))
    pn = jnp.sqrt(jnp.sum(p_raw * p_raw) + jnp.asarray(1e-12, dt))
    p_clamped = p_raw * (jnp.asarray(1.5, dt) * jnp.tanh(pn / jnp.asarray(1.5, dt)) / pn)
    return jnp.where(jnp.isfinite(p_clamped), p_clamped, jnp.asarray(0.0, dt)) * m_f


def _one_sided_nullspace_proj_jax(p, g_con, mask_c):
    """Strictly one-sided projection removing ONLY the constraint-worsening component (Blocker 3)."""
    import jax.numpy as jnp

    dt = p.dtype
    m_f = mask_c.astype(dt)[:, None]
    pm = p * m_f
    gm = g_con * m_f
    dot = jnp.sum(pm * gm)
    g2 = jnp.sum(gm * gm)
    # Only project when dot > 0 AND constraint gradient is non-trivial
    coef = jnp.maximum(dot, jnp.asarray(0.0, dt)) / (g2 + jnp.asarray(1e-6, dt))
    return (pm - coef * gm) * m_f


def _sinusoidal_emb_jax(val, dim: int = 16):
    """Continuous sinusoidal embedding for arbitrary step_frac (generalizes to M=12 zero-shot!)."""
    import jax.numpy as jnp

    half = dim // 2
    freqs = jnp.exp(jnp.linspace(0.0, math.log(20.0), half, dtype=jnp.float32)) * math.pi
    ang = jnp.asarray(val, jnp.float32) * freqs
    return jnp.concatenate([jnp.sin(ang), jnp.cos(ang)], axis=-1)


def apply_ca_multiplicative_update(x_cur, dx_raw, base_loc, mode_mean, mode_std, mask_c, tau_step: float = 0.65):
    """Smooth tau*tanh(u/tau) geometric update + clean positive-current simplex (Nit #3: clip(i0, 0.25, 3.5))."""
    import jax.numpy as jnp

    dt = x_cur.dtype
    m_f = mask_c.astype(dt)[..., None]
    tau = jnp.asarray(tau_step, dt)
    dx_g = tau * jnp.tanh(dx_raw[..., :45] / tau)
    x_geom = (x_cur[..., :45] + dx_g) * m_f

    # Positive-current multiplicative simplex (Nit #3: clip(i0, 0.25, 3.5), no abs!)
    i0 = base_loc[..., 45] + x_cur[..., 45] * mode_std[45] + mode_mean[45]
    i0_pos = jnp.clip(i0, jnp.asarray(0.25, dt), jnp.asarray(3.5, dt))
    w_raw = jnp.where(mask_c, i0_pos * jnp.exp(jnp.asarray(0.5, dt) * jnp.tanh(dx_raw[..., 45])), jnp.asarray(0.0, dt))
    nc_f = jnp.maximum(jnp.sum(mask_c.astype(dt), axis=-1, keepdims=True), jnp.asarray(1.0, dt))
    i1 = nc_f * w_raw / jnp.maximum(jnp.sum(w_raw, axis=-1, keepdims=True), jnp.asarray(1e-6, dt))
    x_cur_new = jnp.where(mask_c, ((i1 - base_loc[..., 45]) - mode_mean[45]) / jnp.maximum(mode_std[45], jnp.asarray(1e-8, dt)), jnp.asarray(0.0, dt))
    return jnp.concatenate([x_geom, x_cur_new[..., None]], axis=-1) * m_f


# =============================================================================
# 6. Zero-Leakage Recurrent Neural-Secant Operator Delta_psi v3 (~4.2M params)
# =============================================================================

def init_ca_agla_params(key, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Initialize CA-AGLA v3 recurrent operator (or minimal Arm N-0 analytic-gate-only params)."""
    import jax
    import jax.numpy as jnp

    c = default_ca_agla_config()
    if cfg:
        c.update(cfg)
    df = int(c["d_fb"])
    lf = int(c["l_fb"])
    hf = int(c["h_fb"])
    dm = int(df * float(c["fb_mlp_mult"]))
    ada_r = int(c["ada_rank_fb"])
    analytic_only = bool(c.get("analytic_only", False))

    def nk(k):
        k, s = jax.random.split(k)
        return k, s

    k = key
    # Small nonnegative initial gates alpha_0..2 (~0.08 each) for (p0_perp, p1_perp, p_con) x 4 physical bands!
    gate_base_logit = jnp.full((3, 4), -2.5, dtype=jnp.float32)  # (3 dirs, 4 bands)
    if analytic_only:
        # Arm N-0: learns ONLY step/primal-dual-conditioned 3x4 analytic step gates, r_psi == 0!
        k, s1 = nk(k); k, s2 = nk(k)
        return {
            "analytic_only": jnp.asarray(1.0, jnp.float32),
            "gate_base_logit": gate_base_logit,
            "gate_mlp": {
                "w1": scfm._glorot(s1, (D_CA_STEP, 64)),
                "b1": jnp.zeros(64, jnp.float32),
                "w2": jnp.zeros((64, 12), jnp.float32),
                "b2": jnp.zeros(12, jnp.float32),
            },
        }

    k, s1 = nk(k); k, s2 = nk(k)
    cond_mlp = {
        "w1": scfm._glorot(s1, (D_CA_STEP, df)),
        "b1": jnp.zeros(df, jnp.float32),
        "w2": scfm._glorot(s2, (df, df)),
        "b2": jnp.zeros(df, jnp.float32),
    }

    k, s1 = nk(k); k, s2 = nk(k)
    surf_fb_in = {
        "w1": scfm._glorot(s1, (scfm.D_SURF + D_CA_SURF, df)),
        "b1": jnp.zeros(df, jnp.float32),
        "w2": scfm._glorot(s2, (df, df)),
        "b2": jnp.zeros(df, jnp.float32),
    }

    k, s1 = nk(k); k, s2 = nk(k)
    coil_fb_in = {
        "w1": scfm._glorot(s1, (D_CA_COIL, df)),
        "b1": jnp.zeros(df, jnp.float32),
        "w2": scfm._glorot(s2, (df, df)),
        "b2": jnp.zeros(df, jnp.float32),
    }

    blocks = []
    for _ in range(lf):
        ks = jax.random.split(k, 18)
        k = ks[0]
        blk = {
            "norm_sa": jnp.ones(df, jnp.float32),
            "sa_wq": scfm._glorot(ks[1], (df, df)),
            "sa_wk": scfm._glorot(ks[2], (df, df)),
            "sa_wv": scfm._glorot(ks[3], (df, df)),
            "sa_wo": scfm._glorot(ks[4], (df, df), scale=0.3),
            "sa_rel_w1": scfm._glorot(ks[5], (6, 32)),
            "sa_rel_b1": jnp.zeros(32, jnp.float32),
            "sa_rel_w2": scfm._glorot(ks[6], (32, hf), scale=0.2),
            "norm_ca": jnp.ones(df, jnp.float32),
            "ca_wq": scfm._glorot(ks[7], (df, df)),
            "ca_wk": scfm._glorot(ks[8], (df, df)),
            "ca_wv": scfm._glorot(ks[9], (df, df)),
            "ca_wo": scfm._glorot(ks[10], (df, df), scale=0.3),
            "ca_rel_w1": scfm._glorot(ks[11], (6, 32)),
            "ca_rel_b1": jnp.zeros(32, jnp.float32),
            "ca_rel_w2": scfm._glorot(ks[12], (32, hf), scale=0.2),
            "norm_ff": jnp.ones(df, jnp.float32),
            "w_gate": scfm._glorot(ks[13], (df, dm)),
            "w_up": scfm._glorot(ks[14], (df, dm)),
            "w_down": scfm._glorot(ks[15], (dm, df), scale=0.3),
        }
        blk.update(scfm._init_ada_proj(ks[16], df, 9 * df, ada_r))
        blocks.append(blk)

    # RMSNorm-stabilized per-coil GRU cell (2*df -> 3*df)
    k, sg1 = nk(k); k, sg2 = nk(k)
    gru = {
        "norm_u": jnp.ones(df, jnp.float32),
        "norm_h": jnp.ones(df, jnp.float32),
        "w_zr": scfm._glorot(sg1, (2 * df, 2 * df), scale=0.5),
        "b_zr": jnp.concatenate([jnp.full(df, -1.0, jnp.float32), jnp.zeros(df, jnp.float32)]),  # update gate starts conservative
        "w_cand": scfm._glorot(sg2, (2 * df, df), scale=0.5),
        "b_cand": jnp.zeros(df, jnp.float32),
        "norm_out": jnp.ones(df, jnp.float32),
    }

    # Zero-init nonlocal residual head r_psi + per-coil 3x4 analytic gate head (v3.1: 3 projected/con dirs!)
    k, s_oh = nk(k)
    out_head = {
        "norm": jnp.ones(df, jnp.float32),
        "w_res": jnp.zeros((df, scfm.LATENT_DIM), jnp.float32),
        "b_res": jnp.zeros(scfm.LATENT_DIM, jnp.float32),
        "w_gate": jnp.zeros((df, 12), jnp.float32),
        "b_gate": jnp.zeros(12, jnp.float32),
    }
    out_head.update(scfm._init_ada_proj(s_oh, df, 2 * df, ada_r))

    return {
        "gate_base_logit": gate_base_logit,
        "cond_mlp": cond_mlp,
        "surf_fb_in": surf_fb_in,
        "coil_fb_in": coil_fb_in,
        "blocks": blocks,
        "gru": gru,
        "out_head": out_head,
    }


def build_ca_step_features(
    x_std,
    oracle_out: dict[str, Any],
    bn_target,
    coil_ctx_geom,
    dx_prev,
    g_pde_prev,
    p1_qn,
    mask_c,
    nfp,
    a_n,
    elong,
    req_fe,
    rho_al,
    lam_al,
    step_idx,
    m_total: int,
    n_inner_al: int = 4,
    p_con_v35: bool = False,
    v_con_ema=None,
    p_con_v35_diag: bool = False,
):
    """Assemble strictly zero-leakage (f_surf, c_step, f_coil_uni) and 3 descent basis directions + projection ctx.

    ZERO reqs[0..2], ZERO surf_dcp, ZERO hardcoded [cc, cp, cv] channels!
    """
    import jax
    import jax.numpy as jnp

    po = oracle_out["po"]
    co = oracle_out["co"]
    g_pde = oracle_out["g_pde"]
    g_con = oracle_out["g_con"]
    m_f = mask_c.astype(jnp.float32)[:, None]
    n_act = jnp.maximum(jnp.sum(m_f), 1.0)
    n_act_dof = jnp.maximum(n_act * float(scfm.LATENT_DIM), 1.0)

    # 1. Pure-PDE f_surf (N_fb, 5) — ch0 self-normalized in [-1, 1] for razor-sharp fe<=0.01 polishing!
    fe_peak_sg = jax.lax.stop_gradient(po["fe_max"]) + jnp.float32(1e-5)
    f_surf = jnp.stack(
        [
            jnp.clip(po["r_n"] / fe_peak_sg, -1.0, 1.0),
            jnp.arcsinh(po["r_n"] / FE_REF_ORACLE),
            jnp.clip(jnp.log(po["B_mag"] / po["B_bar"] + 1e-4), -4.0, 4.0),
            jnp.clip(bn_target * 10.0, -8.0, 8.0),
            jnp.clip(po["h_hot"], 0.0, 8.0),
        ],
        axis=-1,
    )

    # 2. Band-normalized VJPs + 4-band-preconditioned p0_band & proportional p_con (Professor Fixes #1 & #3!)
    g_pde_tilde, log_pde_b = _band_rms_norm_jax(g_pde, mask_c, eps_floor=1e-5)
    g_con_tilde, log_con_b = _band_rms_norm_jax(g_con, mask_c, eps_floor=1e-3)

    # 4-band-preconditioned steepest PDE direction (capped <=8x relative inter-band boost vs band 0, damped only below fe=0.003!)
    bm = jnp.asarray(_BAND_MASKS_NP, jnp.float32)  # (4, 46)
    b_counts = jnp.maximum(jnp.sum(bm, axis=-1), 1.0)  # (4,)
    g_sq_b = jnp.einsum("ck,bk->b", (g_pde * m_f) ** 2, bm) / (n_act * b_counts)  # (4,)
    rms_b = jnp.sqrt(g_sq_b + jnp.float32(1e-8))  # (4,)
    rms_eff_b = jnp.maximum(rms_b, rms_b[0] / jnp.float32(8.0))
    scale_k = jnp.einsum("b,bk->k", rms_eff_b, bm)
    p0_raw = -(g_pde / scale_k[None, :]) * m_f
    p0_rms = jnp.sqrt(jnp.sum(p0_raw * p0_raw) / n_act_dof + jnp.float32(1e-10))
    p0_band = p0_raw / jnp.maximum(p0_rms, jnp.float32(1.0)) * jnp.tanh(po["fe_max"] / jnp.float32(0.003))

    g_con_rms = jnp.sqrt(jnp.sum(g_con * g_con) / n_act_dof + 1e-12)
    c_gate = co["c_gate"]

    # Three descent basis directions (all safe against constraint sabotage & wall chattering!)
    p0_perp = _one_sided_nullspace_proj_jax(p0_band, g_con, mask_c)
    p1_perp = _one_sided_nullspace_proj_jax(p1_qn, g_con, mask_c)
    if p_con_v35_diag:
        # v3.5-R2 Per-DOF Unit-Normalized Diagonal Constraint Curvature Preconditioner + Exact Near-Zero Squeeze
        # (100% constraint-agnostic, zero extra oracle calls, zero extra params, fixes 1-5% near-zero stall!)
        vc = jnp.ones_like(g_con) if v_con_ema is None else v_con_ema
        pc_raw = -(g_con / jnp.sqrt(jnp.maximum(vc, jnp.float32(0.0)) + jnp.float32(0.04))) * m_f
        pc_rms = jnp.sqrt(jnp.sum(pc_raw * pc_raw) / n_act_dof + jnp.float32(1e-10))
        p_con = (pc_raw / jnp.sqrt(pc_rms * pc_rms + jnp.float32(1e-4))) * jnp.tanh(c_gate / jnp.float32(0.012)) * m_f
    elif p_con_v35:
        # v3.5-R1 4-band preconditioned precision-squeeze p_con (backward compatible with ca_agla_v35_r1.pkl!)
        g_con_sq_b = jnp.einsum("ck,bk->b", (g_con * m_f) ** 2, bm) / (n_act * b_counts)  # (4,)
        rms_cb = jnp.sqrt(g_con_sq_b + jnp.float32(1e-8))
        rms_cb_max = jnp.max(rms_cb)
        rms_cb_eff = jnp.maximum(rms_cb, jnp.maximum(rms_cb_max / jnp.float32(8.0), jnp.float32(1e-3)))
        scale_ck = jnp.einsum("b,bk->k", rms_cb_eff, bm)
        pc_raw = -(g_con / scale_ck[None, :]) * m_f
        pc_rms = jnp.sqrt(jnp.sum(pc_raw * pc_raw) / n_act_dof + jnp.float32(1e-10))
        p_con = (pc_raw / jnp.sqrt(pc_rms * pc_rms + jnp.float32(0.01))) * jnp.tanh(c_gate / jnp.float32(0.025)) * m_f
    else:
        p_con = (-g_con / jnp.sqrt(g_con_rms * g_con_rms + jnp.float32(0.04))) * jnp.tanh(c_gate / jnp.float32(0.12)) * m_f

    # 3. Universal primal-dual c_step (35,)
    a_f = jnp.maximum(jnp.asarray(a_n, jnp.float32), 1e-4)
    nf_f = jnp.maximum(jnp.asarray(nfp, jnp.float32), 1.0)
    el_f = jnp.asarray(elong, jnp.float32)
    rf_safe = jnp.maximum(jnp.asarray(req_fe, jnp.float32), 0.002)

    dot_pg = jnp.sum(g_pde * g_con)
    gn_p = jnp.sqrt(jnp.sum(g_pde * g_pde) + 1e-12)
    gn_c = jnp.sqrt(jnp.sum(g_con * g_con) + 1e-12)
    cos_pg = dot_pg / (gn_p * gn_c + 1e-8)

    geom_8 = jnp.asarray(
        [
            a_f * 5.0,
            jnp.log(1.0 / a_f),
            1.0 / nf_f,
            jnp.log(nf_f),
            1.0 / n_act,
            jnp.log(n_act),
            math.pi / (nf_f * n_act),
            jnp.minimum(el_f, 15.0) / 5.0,
        ],
        jnp.float32,
    )
    pd_10 = jnp.asarray(
        [
            jnp.arcsinh(po["fe_max"] / FE_REF_ORACLE),
            jnp.arcsinh(po["bn_rms"] / FE_REF_ORACLE),
            jnp.log(rf_safe / FE_REF_ORACLE),
            jnp.arcsinh(po["fe_max"] / rf_safe),
            jnp.arcsinh(co["c_max"]),
            jnp.arcsinh(co["c_rms"]),
            jnp.log1p(jnp.maximum(co["phi_al"], 0.0)),
            jnp.log(jnp.maximum(jnp.asarray(rho_al, jnp.float32), 1e-3)),
            jnp.log1p(jnp.sum(jnp.asarray(lam_al, jnp.float32)[:co["c_vec"].shape[0]]) / jnp.float32(max(int(co["c_vec"].shape[0]), 12))),
            cos_pg,
        ],
        jnp.float32,
    )
    inner_phase = jnp.asarray([jnp.asarray(step_idx % max(int(n_inner_al), 1), jnp.float32) / float(max(int(n_inner_al) - 1, 1))], jnp.float32)
    step_frac = jnp.minimum(jnp.asarray(step_idx, jnp.float32) / jnp.maximum(jnp.asarray(m_total, jnp.float32) - jnp.float32(1.0), jnp.float32(1.0)), jnp.float32(1.0))
    step_sin = _sinusoidal_emb_jax(step_frac, 16)
    c_step = jnp.concatenate([geom_8, pd_10, inner_phase, step_sin], axis=-1)  # (35,)

    # 4. Per-coil universal primal-dual scalars (NC, 14) -> f_coil_uni (NC, 349)
    np_c = jnp.sqrt(jnp.sum(g_pde * g_pde, axis=-1) + 1e-12)
    nc_c = jnp.sqrt(jnp.sum(g_con * g_con, axis=-1) + 1e-12)
    cos_c = jnp.sum(g_pde * g_con, axis=-1) / (np_c * nc_c + 1e-8)
    log_rat_c = jnp.clip(jnp.log((nc_c + 1e-5) / (np_c + 1e-5)), -6.0, 6.0)

    dg_c = g_pde - g_pde_prev
    sy_c = jnp.sum(dx_prev * dg_c, axis=-1)
    yy_c = jnp.sum(dg_c * dg_c, axis=-1)
    ss_c = jnp.sum(dx_prev * dx_prev, axis=-1)
    bb_c = jnp.clip(jnp.log1p(jnp.maximum(sy_c, 0.0) / (yy_c + 1e-6)), 0.0, 4.0)
    scos_c = sy_c / (jnp.sqrt(ss_c * yy_c) + 1e-8)

    pd_coil_14 = jnp.concatenate(
        [
            jnp.log1p(np_c)[:, None],
            jnp.log1p(nc_c)[:, None],
            cos_c[:, None],
            log_rat_c[:, None],
            log_pde_b,  # (NC, 4)
            log_con_b,  # (NC, 4)
            bb_c[:, None],
            scos_c[:, None],
        ],
        axis=-1,
    ) * m_f  # (NC, 14)

    f_coil_uni = jnp.concatenate(
        [x_std, coil_ctx_geom, g_pde_tilde, g_con_tilde, p1_qn, dx_prev, pd_coil_14],
        axis=-1,
    ) * m_f  # (NC, 349)

    dirs = (p0_perp, p1_perp, p_con, g_con, c_gate)
    return f_surf, c_step, f_coil_uni, dirs


def apply_ca_agla_step(
    params: dict[str, Any],
    h_prev,
    f_surf,
    c_step,
    f_coil_uni,
    dirs: tuple,
    surf_feats_fb,
    surf_xyz_fb,
    surf_ze_fb,
    ax_c,
    phi_c,
    mask_c,
    nfp,
    a_n,
    cfg: dict[str, Any],
):
    """Apply ONE zero-leakage recurrent CA-AGLA step (NO reqs/glob_cond in signature!).

    Works for both single unbatched shapes `(NC, ...)` and batched `(B, NC, ...)`.
    Returns: `(dx_raw, h_new)` where `dx_raw` is passed to `apply_ca_multiplicative_update`.
    """
    import jax
    import jax.numpy as jnp

    p0_perp, p1_perp, p_con, g_con, c_gate = dirs
    bm = jnp.asarray(_BAND_MASKS_NP, jnp.float32)  # (4, 46)
    analytic_only = bool(cfg.get("analytic_only", False)) or ("analytic_only" in params)

    if analytic_only:
        gm = params["gate_mlp"]
        g_mod = jax.nn.silu(c_step @ gm["w1"] + gm["b1"]) @ gm["w2"] + gm["b2"]
        g_logits = params["gate_base_logit"] + g_mod.reshape(*c_step.shape[:-1], 3, 4)
        # Positive bounded gates in (0, 2.0)
        alphas = 2.0 * jax.nn.sigmoid(g_logits)  # (..., 3 dirs, 4 bands)
        a_k = jnp.einsum("...db,bk->...dk", alphas, bm)  # (..., 3, 46)
        dx_raw = (
            a_k[..., 0:1, :] * p0_perp
            + a_k[..., 1:2, :] * p1_perp
            + a_k[..., 2:3, :] * p_con
        )
        return jnp.where(mask_c[..., None], dx_raw, 0.0), h_prev

    df = int(cfg["d_fb"])
    hf = int(cfg["h_fb"])
    hd = df // hf
    bf16 = bool(cfg.get("use_bf16", False))

    cm = params["cond_mlp"]
    cond = scfm._mm(jax.nn.silu(scfm._mm(c_step, cm["w1"], bf16) + cm["b1"]), cm["w2"], bf16) + cm["b2"]

    sfi = params["surf_fb_in"]
    s_in = jnp.concatenate([surf_feats_fb, f_surf], axis=-1)
    sh = scfm._mm(jax.nn.silu(scfm._mm(s_in, sfi["w1"], bf16) + sfi["b1"]), sfi["w2"], bf16) + sfi["b2"]

    cfi = params["coil_fb_in"]
    h = scfm._mm(jax.nn.silu(scfm._mm(f_coil_uni, cfi["w1"], bf16) + cfi["b1"]), cfi["w2"], bf16) + cfi["b2"]

    nf_f = jnp.asarray(nfp, jnp.float32)[..., None, None]
    nc_f = jnp.maximum(jnp.sum(mask_c.astype(jnp.float32), axis=-1), 1.0)[..., None, None]
    dphi_step = math.pi / (nf_f * nc_f)

    dphi_cc = phi_c[..., :, None] - phi_c[..., None, :]
    rel_cc = jnp.stack(
        [
            jnp.sin(dphi_cc),
            jnp.cos(dphi_cc),
            jnp.sin(nf_f * dphi_cc),
            jnp.cos(nf_f * dphi_cc),
            jnp.clip(dphi_cc / (dphi_step + 1e-5), -6.0, 6.0) / 3.0,
            jnp.abs(dphi_cc) / (math.pi / nf_f + 1e-5),
        ],
        axis=-1,
    )

    dphi_cs = surf_ze_fb[..., None, :] - phi_c[..., :, None]
    ax_xyz = jnp.stack([ax_c[..., 0] * jnp.cos(phi_c), ax_c[..., 0] * jnp.sin(phi_c), ax_c[..., 1]], axis=-1)
    diff_cs = surf_xyz_fb[..., None, :, :] - ax_xyz[..., :, None, :]
    a_safe = jnp.maximum(jnp.asarray(a_n, jnp.float32)[..., None, None], 1e-4)
    r_cs = jnp.sqrt(jnp.sum(diff_cs * diff_cs, axis=-1) + (0.25 * a_safe) ** 2)
    inv_r = jnp.clip(a_safe / r_cs, 0.0, 4.0)
    rel_cs = jnp.stack(
        [
            jnp.sin(dphi_cs),
            jnp.cos(dphi_cs),
            jnp.sin(nf_f * dphi_cs),
            jnp.cos(nf_f * dphi_cs),
            inv_r,
            inv_r * inv_r,
        ],
        axis=-1,
    )
    mask_k = mask_c[..., None, None, :]

    for blk in params["blocks"]:
        ada = scfm._apply_ada_proj(cond, blk, bf16)
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = jnp.split(ada, 9, axis=-1)

        # 1. Coil-Coil Self-Attention
        h_n = scfm._rms_norm(h, blk["norm_sa"]) * (1.0 + sc1[..., None, :]) + sh1[..., None, :]
        q = scfm._mm(h_n, blk["sa_wq"], bf16).reshape(*h_n.shape[:-1], hf, hd)
        k_ = scfm._mm(h_n, blk["sa_wk"], bf16).reshape(*h_n.shape[:-1], hf, hd)
        v_ = scfm._mm(h_n, blk["sa_wv"], bf16).reshape(*h_n.shape[:-1], hf, hd)
        bias_cc = jnp.moveaxis(
            scfm._mm(jax.nn.silu(scfm._mm(rel_cc, blk["sa_rel_w1"], bf16) + blk["sa_rel_b1"]), blk["sa_rel_w2"], bf16),
            -1, -3,
        )
        logits_sa = jnp.where(mask_k, jnp.einsum("...ihd,...jhd->...hij", q, k_) / math.sqrt(float(hd)) + bias_cc, -1e9)
        out_sa = scfm._mm(jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(logits_sa, axis=-1), v_).reshape(*h_n.shape[:-1], df), blk["sa_wo"], bf16)
        h = h + g1[..., None, :] * out_sa

        # 2. 3D Green's-Biased Surface-to-Coil Cross-Attention
        h_c = scfm._rms_norm(h, blk["norm_ca"]) * (1.0 + sc2[..., None, :]) + sh2[..., None, :]
        qc = scfm._mm(h_c, blk["ca_wq"], bf16).reshape(*h_c.shape[:-1], hf, hd)
        kc = scfm._mm(sh, blk["ca_wk"], bf16).reshape(*sh.shape[:-1], hf, hd)
        vc = scfm._mm(sh, blk["ca_wv"], bf16).reshape(*sh.shape[:-1], hf, hd)
        bias_cs = jnp.moveaxis(
            scfm._mm(jax.nn.silu(scfm._mm(rel_cs, blk["ca_rel_w1"], bf16) + blk["ca_rel_b1"]), blk["ca_rel_w2"], bf16),
            -1, -3,
        )
        logits_ca = jnp.einsum("...ihd,...jhd->...hij", qc, kc) / math.sqrt(float(hd)) + bias_cs
        out_ca = scfm._mm(jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(logits_ca, axis=-1), vc).reshape(*h_c.shape[:-1], df), blk["ca_wo"], bf16)
        h = h + g2[..., None, :] * out_ca

        # 3. SwiGLU FFN
        h_f = scfm._rms_norm(h, blk["norm_ff"]) * (1.0 + sc3[..., None, :]) + sh3[..., None, :]
        ff = scfm._mm(jax.nn.silu(scfm._mm(h_f, blk["w_gate"], bf16)) * scfm._mm(h_f, blk["w_up"], bf16), blk["w_down"], bf16)
        h = h + g3[..., None, :] * ff

    # RMSNorm-stabilized per-coil GRU cell
    gru = params["gru"]
    u_n = scfm._rms_norm(h, gru["norm_u"])
    hp_n = scfm._rms_norm(h_prev, gru["norm_h"])
    zr = scfm._mm(jnp.concatenate([u_n, hp_n], axis=-1), gru["w_zr"], bf16) + gru["b_zr"]
    z_g, r_g = jnp.split(jax.nn.sigmoid(zr), 2, axis=-1)
    cand = jnp.tanh(scfm._mm(jnp.concatenate([u_n, r_g * hp_n], axis=-1), gru["w_cand"], bf16) + gru["b_cand"])
    h_new = scfm._rms_norm((1.0 - z_g) * h_prev + z_g * cand, gru["norm_out"])
    h_new = jnp.where(mask_c[..., None], h_new, 0.0)

    # Physics-anchored residual output with STRUCTURAL one-sided nullspace gate (v3.1 Professor Fix #1!)
    oh = params["out_head"]
    ada_o = scfm._apply_ada_proj(cond, oh, bf16)
    sho, sco = jnp.split(ada_o, 2, axis=-1)
    h_o = scfm._rms_norm(h_new, oh["norm"]) * (1.0 + sco[..., None, :]) + sho[..., None, :]
    r_psi = (h_o @ oh["w_res"] + oh["b_res"]) * mask_c[..., None].astype(jnp.float32)

    # Strictly one-sided projection of r_psi against g_con gated smoothly by c_gate (impossible to sabotage constraints!)
    g_cm = g_con * mask_c[..., None].astype(jnp.float32)
    dot_rg = jnp.sum(r_psi * g_cm, axis=(-2, -1), keepdims=True)
    g_c2 = jnp.sum(g_cm * g_cm, axis=(-2, -1), keepdims=True)
    proj_scale = jnp.float32(0.010 if bool(cfg.get("p_con_v35_diag", False)) else (0.015 if bool(cfg.get("p_con_v35", False)) else 0.04))
    w_proj = jnp.tanh(jnp.asarray(c_gate, jnp.float32) / proj_scale)
    w_proj = w_proj[..., None, None] if r_psi.ndim >= 2 else w_proj
    r_psi_perp = r_psi - w_proj * (jnp.maximum(dot_rg, jnp.float32(0.0)) / (g_c2 + jnp.float32(1e-6))) * g_cm

    g_mod = (h_o @ oh["w_gate"] + oh["b_gate"]).reshape(*h_o.shape[:-1], 3, 4)
    alphas = 2.0 * jax.nn.sigmoid(params["gate_base_logit"] + g_mod)  # (..., NC, 3 dirs, 4 bands)
    a_k = jnp.einsum("...cdb,bk->...cdk", alphas, bm)  # (..., NC, 3, 46)
    dx_raw = (
        a_k[..., 0, :] * p0_perp
        + a_k[..., 1, :] * p1_perp
        + a_k[..., 2, :] * p_con
        + r_psi_perp
    )
    return jnp.where(mask_c[..., None], dx_raw, 0.0), h_new


def make_ca_agla_step_fn(engine: dict[str, Any], cfg: dict[str, Any], extra_con_fn: Callable | None = None):
    """Build ONE recurrent CA-AGLA transition `step(carry, step_idx)` for `jax.lax.scan`!

    Carry tuple: `(x_cur, h_cur, S_hist, Y_hist, lbfgs_cnt, dx_prev, g_pde_prev, lam_al, rho_al, v_prev)`.
    """
    import jax
    import jax.numpy as jnp

    n_inner = int(cfg.get("n_inner_al", 2))
    rho_max = jnp.float32(cfg.get("rho_max", 20.0))
    lam_max = jnp.float32(cfg.get("lam_max", 20.0))
    tau_step = float(cfg.get("tau_step", 0.65))
    hist = int(cfg.get("lbfgs_hist", LBFGS_HIST))

    def step_once(
        params,
        carry,
        step_idx,
        m_total: int,
        base_loc,
        mode_mean,
        mode_std,
        surf_feats_fb,
        surf_xyz_fb,
        surf_nrm_fb,
        surf_da_fb,
        surf_ze_fb,
        bn_target_fb,
        coil_ctx_geom,
        ax_c,
        phi_c,
        mask_c,
        nfp,
        a_n,
        elong,
        req_fe,
        con_spec,
        stop_grad_oracle: bool = True,
    ):
        x_cur, h_cur, S_hist, Y_hist, cnt, dx_prev, g_pde_prev, lam_al, rho_al, v_prev, v_con_ema = carry
        x_for_oracle = jax.lax.stop_gradient(x_cur) if stop_grad_oracle else x_cur

        ora = engine["eval_dual_oracle"](
            x_for_oracle, base_loc, mode_mean, mode_std, ax_c, phi_c, mask_c, nfp,
            surf_xyz_fb, surf_nrm_fb, surf_da_fb, bn_target_fb, a_n, req_fe,
            con_spec, lam_al, rho_al, extra_con_fn=extra_con_fn,
        )
        g_pde = jax.lax.stop_gradient(ora["g_pde"]) if stop_grad_oracle else ora["g_pde"]
        g_con = jax.lax.stop_gradient(ora["g_con"]) if stop_grad_oracle else ora["g_con"]

        # Update unit-normalized per-DOF constraint diagonal curvature EMA (invariant to rho_al jumps!)
        m_f_c = mask_c.astype(jnp.float32)[:, None]
        n_act_dof_c = jnp.maximum(jnp.sum(m_f_c) * float(scfm.LATENT_DIM), jnp.float32(1.0))
        gc_rms = jnp.sqrt(jnp.sum(g_con * g_con) / n_act_dof_c + jnp.float32(1e-12))
        u_con = g_con / jnp.maximum(gc_rms, jnp.float32(1e-4))
        c_gate_now = jax.lax.stop_gradient(ora["co"]["c_gate"]) if stop_grad_oracle else ora["co"]["c_gate"]
        v_con_next = jnp.where(
            c_gate_now > jnp.float32(1e-4),
            jnp.float32(0.80) * v_con_ema + jnp.float32(0.20) * jnp.minimum(u_con * u_con, jnp.float32(25.0)),
            v_con_ema,
        )

        # Update stationary-PDE L-BFGS secant history from previous step (step_idx > 0)!
        s_vec = dx_prev
        y_vec = g_pde - g_pde_prev
        sy = jnp.sum(s_vec * y_vec)
        sn = jnp.sqrt(jnp.sum(s_vec * s_vec) + 1e-12)
        yn = jnp.sqrt(jnp.sum(y_vec * y_vec) + 1e-12)
        push_ok = (step_idx > 0) & (sy > 1e-6 * sn * yn)
        S_new = jnp.where(push_ok, jnp.roll(S_hist, -1, axis=0).at[-1].set(s_vec), S_hist)
        Y_new = jnp.where(push_ok, jnp.roll(Y_hist, -1, axis=0).at[-1].set(y_vec), Y_hist)
        cnt_new = jnp.where(push_ok, jnp.minimum(cnt + 1, hist), cnt)

        p1_qn = _lbfgs_two_loop_jax(g_pde, S_new, Y_new, cnt_new, mask_c, history=hist)

        ora_sg = {
            "g_pde": g_pde,
            "g_con": g_con,
            "po": jax.lax.stop_gradient(ora["po"]) if stop_grad_oracle else ora["po"],
            "co": jax.lax.stop_gradient(ora["co"]) if stop_grad_oracle else ora["co"],
            "j_raw": jax.lax.stop_gradient(ora["j_raw"]) if stop_grad_oracle else ora["j_raw"],
        }

        f_surf, c_step, f_coil_uni, dirs = build_ca_step_features(
            x_cur, ora_sg, bn_target_fb, coil_ctx_geom, dx_prev, g_pde_prev, p1_qn,
            mask_c, nfp, a_n, elong, req_fe, rho_al, lam_al, step_idx, m_total,
            n_inner_al=n_inner, p_con_v35=bool(cfg.get("p_con_v35", False)),
            v_con_ema=v_con_next, p_con_v35_diag=bool(cfg.get("p_con_v35_diag", False)),
        )
        dx_raw, h_next = apply_ca_agla_step(
            params, h_cur, f_surf, c_step, f_coil_uni, dirs,
            surf_feats_fb, surf_xyz_fb, surf_ze_fb, ax_c, phi_c, mask_c, nfp, a_n, cfg,
        )
        x_next = apply_ca_multiplicative_update(x_cur, dx_raw, base_loc, mode_mean, mode_std, mask_c, tau_step=tau_step)
        dx_actual = jax.lax.stop_gradient(x_next - x_cur) if stop_grad_oracle else (x_next - x_cur)

        # Textbook PHR outer/inner AL update every n_inner steps (Blocker 3!)
        is_outer = ((step_idx + 1) % n_inner) == 0
        c_vec = ora_sg["co"]["c_vec"]
        v_now = ora_sg["co"]["c_max"]
        n_c = min(int(c_vec.shape[0]), int(lam_al.shape[0]))
        lam_cand = jnp.clip(jnp.maximum(0.0, lam_al[:n_c] + rho_al * c_vec[:n_c]), 0.0, lam_max)
        lam_padded = lam_al.at[:n_c].set(lam_cand)
        lam_next = jnp.where(is_outer, lam_padded, lam_al)
        need_rho = is_outer & (v_now > 1e-4) & (v_now > 0.75 * v_prev)
        rho_next = jnp.where(need_rho, jnp.minimum(2.0 * rho_al, rho_max), rho_al)
        v_next = jnp.where(is_outer, v_now, v_prev)

        carry_next = (x_next, h_next, S_new, Y_new, cnt_new, dx_actual, g_pde, lam_next, rho_next, v_next, v_con_next)
        aux = {
            "dx_norm2": jnp.mean(dx_actual * dx_actual),
            "j_raw_in": ora_sg["j_raw"],
            "raw_fe_in": ora_sg["po"]["raw_fe_viol"],
            "raw_con_in": ora_sg["co"]["raw_con_viol"],
            "fe_in": ora_sg["po"]["fe_max"],
        }
        return carry_next, aux

    return step_once


def init_ca_carry(x0, cfg: dict[str, Any], n_con_slots: int = 20):
    """Initialize zero recurrent state, L-BFGS buffer, PHR-AL carry, and unit diagonal curvature EMA for `x0 (NC, 46)`."""
    import jax.numpy as jnp

    nc = x0.shape[0]
    df = int(cfg.get("d_fb", 256))
    hist = int(cfg.get("lbfgs_hist", LBFGS_HIST))
    return (
        x0,
        jnp.zeros((nc, df), jnp.float32),
        jnp.zeros((hist, nc, scfm.LATENT_DIM), jnp.float32),
        jnp.zeros((hist, nc, scfm.LATENT_DIM), jnp.float32),
        jnp.int32(0),
        jnp.zeros((nc, scfm.LATENT_DIM), jnp.float32),
        jnp.zeros((nc, scfm.LATENT_DIM), jnp.float32),
        jnp.zeros((n_con_slots,), jnp.float32),
        jnp.float32(cfg.get("rho_init", 1.0)),
        jnp.float32(1e6),
        jnp.ones((nc, scfm.LATENT_DIM), jnp.float32),
    )


# =============================================================================
# 7. Frozen Stage-1 Unblurred 6-Step Heun Sampler (Blocker 1 + 4)
# =============================================================================

def run_stage1_heun_jax(
    p_gen2: dict[str, Any],
    sf_enc,
    sze_enc,
    ctx_c,
    phi_c,
    mask_c,
    nfp,
    glob_c,
    z0,
    cfg_g2: dict[str, Any],
    n_steps: int = 6,
):
    """Integrate frozen `fm_gen2_phys_align.pkl` from t=0 -> 1.0 using exact 6-step Heun w/ cached K/V.

    Works on batched inputs `(B, ...)` where `z0` has shape `(B, NC, 46)`.
    """
    import jax
    import jax.numpy as jnp

    B = z0.shape[0]
    sh, cd = scfm.encode_surface(p_gen2, sf_enc, glob_c, cfg_g2)
    kv = scfm.precompute_ca_kv(p_gen2, sh, cfg_g2)
    dt_h = jnp.float32(1.0 / float(n_steps))
    m_f = mask_c[:, :, None].astype(jnp.float32)

    def _heun_step(x, i):
        t0 = jnp.full((B,), i * dt_h, jnp.float32)
        t1 = jnp.full((B,), (i + 1) * dt_h, jnp.float32)
        v0 = scfm.predict_velocity(p_gen2, sh, sze_enc, cd, x, t0, ctx_c, phi_c, mask_c, nfp, cfg_g2, ca_kv_cache=kv)
        x_pred = (x + dt_h * v0) * m_f
        v1 = scfm.predict_velocity(p_gen2, sh, sze_enc, cd, x_pred, t1, ctx_c, phi_c, mask_c, nfp, cfg_g2, ca_kv_cache=kv)
        x_next = (x + jnp.float32(0.5) * dt_h * (v0 + v1)) * m_f
        return x_next, None

    x1, _ = jax.lax.scan(_heun_step, z0 * m_f, jnp.arange(n_steps))
    return x1 * m_f


def run_stage1_agla_v25_jax(
    p_early_1p: dict[str, Any],
    p_late: dict[str, Any],
    sf_enc,
    sze_enc,
    ctx_c,
    phi_c,
    mask_c,
    nfp,
    glob_c,
    z0,
    cfg_v25: dict[str, Any],
):
    """Integrate OOD-trained `AGLA-Flow v2.5` shared-encoder Stage-1 prior (1-pass early + 2-step late ODE = 3 NFEs!).

    Works on batched inputs `(B, ...)` where `z0` has shape `(B, NC, 46)`.
    """
    import jax
    import jax.numpy as jnp

    B = z0.shape[0]
    t_cut = float(cfg_v25.get("t_cut", 0.60))
    n_late = int(cfg_v25.get("n_late", 2))
    m_f = mask_c[:, :, None].astype(jnp.float32)

    sh_l, cd_l = scfm.encode_surface(p_late, sf_enc, glob_c, cfg_v25)
    kv_l = scfm.precompute_ca_kv(p_late, sh_l, cfg_v25)
    z0_m = z0 * m_f
    v_e = scfm.predict_velocity(p_early_1p, sh_l, sze_enc, cd_l, z0_m, jnp.zeros((B,), jnp.float32), ctx_c, phi_c, mask_c, nfp, cfg_v25)
    x_mid = (z0_m + jnp.float32(t_cut) * v_e) * m_f

    dt_l = jnp.float32((1.0 - t_cut) / float(n_late))

    def _late_step(x, i):
        ti = jnp.full((B,), t_cut + i * dt_l, jnp.float32)
        vl = scfm.predict_velocity(p_late, sh_l, sze_enc, cd_l, x, ti, ctx_c, phi_c, mask_c, nfp, cfg_v25, ca_kv_cache=kv_l)
        return (x + dt_l * vl) * m_f, None

    x1, _ = jax.lax.scan(_late_step, x_mid, jnp.arange(n_late))
    return x1 * m_f


# =============================================================================
# 8. Honest Float64 Classical Gatekeeper Baselines (Arm C1 AL-L-BFGS & Arm C2-Fast AL-CG-GN)
# =============================================================================

def make_classical_al_lbfgs_solver(
    p_bs: int = 64,
    p_geom: int = 48,
    n_steps: int = 8,
    n_inner: int = 2,
    history: int = 5,
    cfg: dict[str, Any] | None = None,
    extra_con_fn: Callable | None = None,
):
    """Arm C1: Honest float64 Powell-Hestenes-Rockafellar AL + 2-loop L-BFGS (4-pt Armijo + outer reset)."""
    import jax
    import jax.numpy as jnp

    eng = make_ca_physics_engine(p_bs=p_bs, p_geom=p_geom, cfg=cfg, dtype_str="float64")
    c = default_ca_agla_config()
    if cfg:
        c.update(cfg)
    rho_max = jnp.float64(c.get("rho_max", 20.0))
    lam_max = jnp.float64(c.get("lam_max", 20.0))

    def solve(x0, base_loc, mode_mean, mode_std, ax_c, phi_c, mask_c, nfp, s_xyz, s_nrm, s_da, bn_tgt, a_n, req_fe, con_spec):
        x0_64 = jnp.asarray(x0, jnp.float64)
        base_64 = jnp.asarray(base_loc, jnp.float64)
        mm_64 = jnp.asarray(mode_mean, jnp.float64)
        ms_64 = jnp.asarray(mode_std, jnp.float64)
        ax_64 = jnp.asarray(ax_c, jnp.float64)
        phi_64 = jnp.asarray(phi_c, jnp.float64)
        sxyz_64 = jnp.asarray(s_xyz, jnp.float64)
        snrm_64 = jnp.asarray(s_nrm, jnp.float64)
        sda_64 = jnp.asarray(s_da, jnp.float64)
        bnt_64 = jnp.asarray(bn_tgt, jnp.float64)
        a_64 = jnp.asarray(a_n, jnp.float64)
        rfe_64 = jnp.asarray(req_fe, jnp.float64)
        cs_64 = jax.tree_util.tree_map(lambda v: jnp.asarray(v, jnp.float64), con_spec)
        m_f = mask_c.astype(jnp.float64)[:, None]

        def obj(x, lam, rho):
            loc = base_64 + x * ms_64[None, :] + mm_64[None, :]
            C, cur, a = eng["loc_to_C_cur"](loc, ax_64, phi_64, mask_c, a_64)
            po = eng["eval_pde"](C, cur, mask_c, nfp, sxyz_64, snrm_64, sda_64, bnt_64, rfe_64)
            co = eng["eval_constraints_and_al"](C, cur, x, mask_c, nfp, sxyz_64, a, cs_64, lam, rho, phi_c=phi_64, extra_con_fn=extra_con_fn, surf_da=sda_64)
            j_raw = po["raw_fe_viol"] + co["raw_con_viol"]
            return po["l_pde_oracle"] + co["phi_al"], (co["c_vec"], co["c_max"], j_raw, po["fe_max"])

        vg = jax.value_and_grad(obj, has_aux=True)

        def _iter_key(j_raw_v, fe_v):
            return jnp.where(j_raw_v <= 1e-6, -1e6 + fe_v, 1e3 * j_raw_v + fe_v)

        def _step(carry, s_i):
            x, g, f_val, S_h, Y_h, cnt, lam, rho, v_prev, x_best, k_best = carry
            # 2-loop L-BFGS
            q = g
            alphas = jnp.zeros((history,), jnp.float64)

            def _bwd(cb, k):
                qc, al = cb
                idx = history - 1 - k
                valid = idx >= (history - cnt)
                sk, yk = S_h[idx], Y_h[idx]
                sy = jnp.sum(sk * yk)
                r_k = jnp.where(valid & (sy > 1e-12), 1.0 / (sy + 1e-16), 0.0)
                ak = r_k * jnp.sum(sk * qc)
                return (qc - ak * yk, al.at[idx].set(ak)), None

            (q, alphas), _ = jax.lax.scan(_bwd, (q, alphas), jnp.arange(history))
            syl = jnp.sum(S_h[history - 1] * Y_h[history - 1])
            yyl = jnp.sum(Y_h[history - 1] * Y_h[history - 1])
            gamma = jnp.where((cnt > 0) & (syl > 1e-12) & (yyl > 1e-12), jnp.clip(syl / yyl, 1e-4, 2.0), 0.15)
            r = gamma * q

            def _fwd(rc, k):
                valid = k >= (history - cnt)
                sk, yk = S_h[k], Y_h[k]
                sy = jnp.sum(sk * yk)
                r_k = jnp.where(valid & (sy > 1e-12), 1.0 / (sy + 1e-16), 0.0)
                bk = r_k * jnp.sum(yk * rc)
                return rc + sk * (alphas[k] - bk), None

            r, _ = jax.lax.scan(_fwd, r, jnp.arange(history))
            d = -r * m_f
            d = jnp.where(jnp.isfinite(d), d, 0.0)
            dn = jnp.sqrt(jnp.sum(d * d) + 1e-16)
            d = d * jnp.minimum(1.0, 1.5 / dn)

            # 4-point backtracking line search (1.0, 0.4, 0.15, 0.05) — honest classical L-BFGS!
            steps = jnp.asarray([1.0, 0.4, 0.15, 0.05], jnp.float64)

            def _try(alpha_t):
                xc = (x + alpha_t * d) * m_f
                (fc, aux_c), gc = vg(xc, lam, rho)
                gc = jnp.where(jnp.isfinite(gc), gc, 0.0) * m_f
                return fc, xc, gc, aux_c[0], aux_c[1], aux_c[2], aux_c[3]

            f_all, x_all, g_all, cv_all, cm_all, jr_all, fe_all = jax.vmap(_try)(steps)
            bi = jnp.argmin(f_all)
            f_best, x_best_t, g_best, cv_best, cm_best, jr_best, fe_best = f_all[bi], x_all[bi], g_all[bi], cv_all[bi], cm_all[bi], jr_all[bi], fe_all[bi]
            acc = f_best < f_val
            x_n = jnp.where(acc, x_best_t, x)
            f_n = jnp.where(acc, f_best, f_val)
            g_n = jnp.where(acc, g_best, g)

            # Shared zero-cost best-iterate tracking across 0..n_steps (identical to Arm N/N-0/C2!)
            k_cand = _iter_key(jr_best, fe_best)
            upd_b = acc & (k_cand < k_best)
            xb_n = jnp.where(upd_b, x_n, x_best)
            kb_n = jnp.where(upd_b, k_cand, k_best)

            s_v = x_n - x
            y_v = g_n - g
            sy_ok = acc & (jnp.sum(s_v * y_v) > 1e-12)
            S_n = jnp.where(sy_ok, jnp.roll(S_h, -1, axis=0).at[-1].set(s_v), S_h)
            Y_n = jnp.where(sy_ok, jnp.roll(Y_h, -1, axis=0).at[-1].set(y_v), Y_h)
            cnt_n = jnp.where(sy_ok, jnp.minimum(cnt + 1, history), cnt)

            # Outer PHR-AL update every n_inner steps + L-BFGS history reset & exact gradient re-eval!
            is_outer = ((s_i + 1) % n_inner) == 0
            nc_v = cv_best.shape[0]
            lam_c = jnp.clip(jnp.maximum(0.0, lam[:nc_v] + rho * cv_best), 0.0, lam_max)
            lam_n = jnp.where(is_outer, lam.at[:nc_v].set(lam_c), lam)
            rho_n = jnp.where(is_outer & (cm_best > 1e-4) & (cm_best > 0.75 * v_prev), jnp.minimum(2.0 * rho, rho_max), rho)
            v_n = jnp.where(is_outer, cm_best, v_prev)

            # Reset L-BFGS history and re-evaluate (f, g) cleanly under new (lam_n, rho_n) on outer step
            (f_re, _), g_re = vg(x_n, lam_n, rho_n)
            g_re = jnp.where(jnp.isfinite(g_re), g_re, 0.0) * m_f
            f_out = jnp.where(is_outer, f_re, f_n)
            g_out = jnp.where(is_outer, g_re, g_n)
            cnt_out = jnp.where(is_outer, jnp.int32(0), cnt_n)
            S_out = jnp.where(is_outer, jnp.zeros_like(S_n), S_n)
            Y_out = jnp.where(is_outer, jnp.zeros_like(Y_n), Y_n)
            return (x_n, g_out, f_out, S_out, Y_out, cnt_out, lam_n, rho_n, v_n, xb_n, kb_n), None

        lam0 = jnp.zeros((20,), jnp.float64)
        rho0 = jnp.float64(c.get("rho_init", 8.0))
        (f0, aux0), g0 = vg(x0_64 * m_f, lam0, rho0)
        g0 = jnp.where(jnp.isfinite(g0), g0, 0.0) * m_f
        k0 = _iter_key(aux0[2], aux0[3])
        S0 = jnp.zeros((history,) + x0_64.shape, jnp.float64)
        Y0 = jnp.zeros((history,) + x0_64.shape, jnp.float64)
        init_c = (x0_64 * m_f, g0, f0, S0, Y0, jnp.int32(0), lam0, rho0, jnp.float64(1e6), x0_64 * m_f, k0)
        final_c, _ = jax.lax.scan(_step, init_c, jnp.arange(n_steps))
        return (final_c[9] * m_f).astype(jnp.float32)

    return solve


def make_classical_al_cggn_solver(
    p_bs: int = 64,
    p_geom: int = 48,
    n_steps: int = 8,
    cg_iters: int = 4,
    n_inner: int = 2,
    damping: float = 0.05,
    cfg: dict[str, Any] | None = None,
    extra_con_fn: Callable | None = None,
    dtype_str: str = "float64",
    con_rank_weight: float = 1.0,
    exact_l1_con: float = 0.0,
    use_current_simplex: bool = False,
    n_con_slots: int = 32,
):
    """Arm C2-Fast: Honest PHR-AL Matrix-Free CG-GN with strict-SPD stop_gradient(w_eff) (Nit #6).

    Supports `float64` (legacy Arm C2-Fast), `Precision.HIGHEST` `float32` (`arm_c2_f32`), and
    `arm_c2_f32_unhandicapped` (`rho_max=200, lam_max=80, exact_l1_con=0.50` via singularity-free
    rationalized Charbonnier residual, `use_current_simplex=True` via smooth C^inf tanh-bounded
    log-current simplex inside `res_fn`, and `n_con_slots=32`).
    """
    import jax
    import jax.numpy as jnp

    dt = jnp.float64 if str(dtype_str) == "float64" else jnp.float32
    eng = make_ca_physics_engine(p_bs=p_bs, p_geom=p_geom, cfg=cfg, dtype_str=dtype_str)
    c = default_ca_agla_config()
    if cfg:
        c.update(cfg)
    rho_max = jnp.asarray(c.get("rho_max", 20.0), dt)
    lam_max = jnp.asarray(c.get("lam_max", 20.0), dt)
    crw = jnp.asarray(float(con_rank_weight), dt)
    exact_l1_dt = jnp.asarray(float(exact_l1_con), dt)
    use_exact_l1 = float(exact_l1_con) > 0.0
    slots_n = max(20, int(n_con_slots))
    eps_small = jnp.asarray(1e-14 if dt == jnp.float64 else 1e-10, dt)
    eps_tiny = jnp.asarray(1e-16 if dt == jnp.float64 else 1e-12, dt)
    eps_l1 = jnp.asarray(1e-3, dt)  # matches lib/ca_agla.py:747 Charbonnier smoothing!

    def solve(x0, base_loc, mode_mean, mode_std, ax_c, phi_c, mask_c, nfp, s_xyz, s_nrm, s_da, bn_tgt, a_n, req_fe, con_spec):
        x0_d = jnp.asarray(x0, dt)
        base_d = jnp.asarray(base_loc, dt)
        mm_d = jnp.asarray(mode_mean, dt)
        ms_d = jnp.asarray(mode_std, dt)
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
        nc_f = jnp.maximum(jnp.sum(mask_c.astype(dt)), jnp.asarray(1.0, dt))

        def _u_to_x_loc(u_in):
            if not use_current_simplex:
                x_eff = u_in * m_f
                return x_eff, base_d + x_eff * ms_d[None, :] + mm_d[None, :]
            # Smooth C^inf tanh-bounded positive-current log-simplex strictly inside res_fn!
            # Avoids clip-at-0 gradient zeroing and keeps exp(u_bnd) in [0.135, 7.39], mean(I)=1.0.
            u_cur = u_in[:, 45]
            u_mean = jnp.sum(jnp.where(mask_c, u_cur, jnp.asarray(0.0, dt))) / nc_f
            u_bnd = jnp.asarray(2.0, dt) * jnp.tanh((u_cur - u_mean) / jnp.asarray(2.0, dt))
            w_c = jnp.where(mask_c, jnp.exp(u_bnd), jnp.asarray(0.0, dt))
            i_sim = nc_f * w_c / jnp.maximum(jnp.sum(w_c), eps_tiny)
            x45 = jnp.where(
                mask_c,
                ((i_sim - base_d[:, 45]) - mm_d[45]) / jnp.maximum(ms_d[45], jnp.asarray(1e-8, dt)),
                jnp.asarray(0.0, dt),
            )
            x_eff = jnp.concatenate([u_in[:, :45], x45[:, None]], axis=-1) * m_f
            return x_eff, base_d + x_eff * ms_d[None, :] + mm_d[None, :]

        def _recenter_u(u_in):
            if not use_current_simplex:
                return u_in * m_f
            u_cur = u_in[:, 45]
            u_mean = jnp.sum(jnp.where(mask_c, u_cur, jnp.asarray(0.0, dt))) / nc_f
            return u_in.at[:, 45].set(jnp.where(mask_c, u_cur - u_mean, jnp.asarray(0.0, dt))) * m_f

        def _iter_key(raw_fe_v, raw_con_v, fe_v):
            j_all = raw_fe_v + raw_con_v
            j_w = raw_fe_v + crw * raw_con_v
            return jnp.where(j_all <= jnp.asarray(1e-6, dt), jnp.asarray(-1e6, dt) + fe_v, jnp.asarray(1e3, dt) * j_w + fe_v)

        def _gn_step(carry, s_i):
            u, lam, rho, v_prev, u_best, k_best = carry
            # Freeze IRLS weight w_eff at current iterate u so J^T J + damp*I is strictly SPD! (Nit #6)
            _, loc0 = _u_to_x_loc(u)
            C0, cur0, _ = eng["loc_to_C_cur"](loc0, ax_d, phi_d, mask_c, a_d)
            po0 = eng["eval_pde"](C0, cur0, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
            sq_w_eff = jax.lax.stop_gradient(jnp.sqrt(jnp.maximum(po0["w_eff_sg"], eps_tiny)))

            def res_fn(u_in):
                x_eff, loc = _u_to_x_loc(u_in)
                C, cur, a = eng["loc_to_C_cur"](loc, ax_d, phi_d, mask_c, a_d)
                po = eng["eval_pde"](C, cur, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
                co = eng["eval_constraints_and_al"](C, cur, x_eff, mask_c, nfp, sxyz_d, a, cs_d, lam, rho, phi_c=phi_d, extra_con_fn=extra_con_fn, surf_da=sda_d)
                r_pde = sq_w_eff * po["r_hat"]
                n_c = int(co["c_vec"].shape[0])
                lam_c = lam[:n_c] if n_c <= int(lam.shape[0]) else jnp.pad(lam, (0, n_c - int(lam.shape[0])))
                w_safe = jax.lax.stop_gradient(jnp.maximum(co["w_vec"], jnp.asarray(0.0, dt)))
                r_al = jnp.sqrt(w_safe / jnp.maximum(rho, jnp.asarray(1e-4, dt))) * jnp.maximum(jnp.asarray(0.0, dt), lam_c + rho * co["c_vec"])
                r_int = jnp.asarray([jnp.sqrt(jnp.asarray(2.0, dt) * jnp.maximum(co["j_intrinsic"], jnp.asarray(0.0, dt)) + eps_small)], dt)
                parts = [r_pde, r_al, r_int]
                if use_exact_l1:
                    # Rationalized Charbonnier Exact-L1 residual: 0.5*r_l1^2 == w*alpha*(sqrt(c_+^2+eps^2)-eps),
                    # strictly finite derivative at c_+=0+ (ZERO sqrt(0) NaN in jax.jvp/jax.vjp!).
                    c_pos = jnp.maximum(co["c_vec"], jnp.asarray(0.0, dt))
                    s_l1 = jnp.sqrt(c_pos * c_pos + eps_l1 * eps_l1)
                    r_l1 = jnp.sqrt(jnp.asarray(2.0, dt) * w_safe * exact_l1_dt) * (c_pos / jnp.sqrt(s_l1 + eps_l1))
                    parts.append(r_l1)
                return jnp.concatenate(parts, axis=0)

            r0, vjp_fn = jax.vjp(res_fn, u)
            f0 = jnp.asarray(0.5, dt) * jnp.sum(r0 * r0)
            b = -vjp_fn(r0)[0] * m_f
            b = jnp.where(jnp.isfinite(b), b, jnp.asarray(0.0, dt))

            def matvec(v):
                vm = v * m_f
                _, jv = jax.jvp(res_fn, (u,), (vm,))
                return vjp_fn(jv)[0] * m_f + jnp.asarray(damping, dt) * vm

            def cg_body(cc, _):
                p, rc, dc, rr = cc
                Ap = matvec(dc)
                dAp = jnp.sum(dc * Ap)
                al = jnp.where(dAp > eps_small, rr / (dAp + eps_tiny), jnp.asarray(0.0, dt))
                p_n = p + al * dc
                rc_n = rc - al * Ap
                rr_n = jnp.sum(rc_n * rc_n)
                be = jnp.where(rr > eps_tiny, rr_n / (rr + eps_tiny), jnp.asarray(0.0, dt))
                return (p_n, rc_n, rc_n + be * dc, rr_n), None

            (step_p, _, _, _), _ = jax.lax.scan(cg_body, (jnp.zeros_like(u), b, b, jnp.sum(b * b)), jnp.arange(cg_iters))
            step_p = jnp.where(jnp.isfinite(step_p), step_p, jnp.asarray(0.0, dt)) * m_f
            pn = jnp.sqrt(jnp.sum(step_p * step_p) + eps_tiny)
            step_p = step_p * jnp.minimum(jnp.asarray(1.0, dt), jnp.asarray(1.5, dt) / pn)

            # 3-point acceptance check (1.0, 0.4, 0.15)
            al_grid = jnp.asarray([1.0, 0.4, 0.15], dt)
            f_cands = jax.vmap(lambda al: jnp.asarray(0.5, dt) * jnp.sum(res_fn((u + al * step_p) * m_f) ** 2))(al_grid)
            bi = jnp.argmin(f_cands)
            u_n = _recenter_u(jnp.where(f_cands[bi] < f0, (u + al_grid[bi] * step_p) * m_f, u))

            # Evaluate constraints + PDE at u_n for PHR-AL outer update & shared best-iterate tracking
            x_n, loc_n = _u_to_x_loc(u_n)
            Cn, curn, an = eng["loc_to_C_cur"](loc_n, ax_d, phi_d, mask_c, a_d)
            po_n = eng["eval_pde"](Cn, curn, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
            con_n = eng["eval_constraints_and_al"](Cn, curn, x_n, mask_c, nfp, sxyz_d, an, cs_d, lam, rho, phi_c=phi_d, extra_con_fn=extra_con_fn, surf_da=sda_d)
            k_cand = _iter_key(po_n["raw_fe_viol"], con_n["raw_con_viol"], po_n["fe_max"])
            upd_b = k_cand < k_best
            ub_n = jnp.where(upd_b, u_n, u_best)
            kb_n = jnp.where(upd_b, k_cand, k_best)

            is_outer = ((s_i + 1) % n_inner) == 0
            nc_v = min(int(con_n["c_vec"].shape[0]), slots_n)
            lam_c = jnp.clip(jnp.maximum(jnp.asarray(0.0, dt), lam[:nc_v] + rho * con_n["c_vec"][:nc_v]), jnp.asarray(0.0, dt), lam_max)
            lam_n = jnp.where(is_outer, lam.at[:nc_v].set(lam_c), lam)
            cm_n = con_n["c_max"]
            rho_n = jnp.where(is_outer & (cm_n > jnp.asarray(1e-4, dt)) & (cm_n > jnp.asarray(0.75, dt) * v_prev), jnp.minimum(jnp.asarray(2.0, dt) * rho, rho_max), rho)
            v_n = jnp.where(is_outer, cm_n, v_prev)
            return (u_n, lam_n, rho_n, v_n, ub_n, kb_n), None

        # Initialize u0 from x0 (geometric-mean centered log-weights when use_current_simplex=True -> zero step-0 shift!)
        if use_current_simplex:
            loc_raw0 = base_d + (x0_d * m_f) * ms_d[None, :] + mm_d[None, :]
            i0 = jnp.clip(loc_raw0[:, 45], jnp.asarray(0.25, dt), jnp.asarray(3.5, dt))
            log_i0_raw = jnp.log(jnp.maximum(i0, jnp.asarray(0.15, dt)))
            log_i0_mean = jnp.sum(jnp.where(mask_c, log_i0_raw, jnp.asarray(0.0, dt))) / nc_f
            log_i0 = jnp.where(mask_c, log_i0_raw - log_i0_mean, jnp.asarray(0.0, dt))
            # Invert 2*tanh(z/2) safely (clip inside (-1.84, 1.84))
            z0_cur = jnp.asarray(2.0, dt) * jnp.arctanh(jnp.clip(log_i0 / jnp.asarray(2.0, dt), jnp.asarray(-0.92, dt), jnp.asarray(0.92, dt)))
            u0 = _recenter_u(x0_d.at[:, 45].set(jnp.where(mask_c, z0_cur, jnp.asarray(0.0, dt))))
        else:
            u0 = x0_d * m_f

        lam0 = jnp.zeros((slots_n,), dt)
        rho0 = jnp.asarray(c.get("rho_init", 8.0), dt)
        x_init, loc_init = _u_to_x_loc(u0)
        Ci, curi, ai = eng["loc_to_C_cur"](loc_init, ax_d, phi_d, mask_c, a_d)
        poi = eng["eval_pde"](Ci, curi, mask_c, nfp, sxyz_d, snrm_d, sda_d, bnt_d, rfe_d)
        coni = eng["eval_constraints_and_al"](Ci, curi, x_init, mask_c, nfp, sxyz_d, ai, cs_d, lam0, rho0, phi_c=phi_d, extra_con_fn=extra_con_fn, surf_da=sda_d)
        k0 = _iter_key(poi["raw_fe_viol"], coni["raw_con_viol"], poi["fe_max"])
        final_c, _ = jax.lax.scan(_gn_step, (u0, lam0, rho0, jnp.asarray(1e6, dt), u0, k0), jnp.arange(n_steps))
        x_best_fin, _ = _u_to_x_loc(final_c[4])
        return (x_best_fin * m_f).astype(jnp.float32)

    return solve


# =============================================================================
# 9. Compute-Scaled Multi-Modal Selection: Farthest-Point Repulsive Boltzmann
# =============================================================================

def select_repulsive_boltzmann_np(
    loc_candidates: np.ndarray,
    energies: np.ndarray,
    k_keep: int = 16,
    beta_div: float = 1.5,
    raw_viols: np.ndarray | None = None,
) -> np.ndarray:
    """Scale-matched Farthest-Point Repulsive Selection (v3.1 Fix #5): drops worst 25% tail, ranks U in [0,1].

    Args:
      loc_candidates: (K_draw, nc, 46) local-frame coils (already a-normalized!).
      energies: (K_draw,) scalar energy U_k (lower is better).
      k_keep: number of basins to keep.
      beta_div: repulsion weight on min k<=2 distance normalized by median pairwise distance.
      raw_viols: optional (K_draw,) raw constraint+fe violation for tail pruning before selection.
    Returns:
      idx_selected: (k_keep,) integer indices.
    """
    K_draw = int(loc_candidates.shape[0])
    k_keep = min(int(k_keep), K_draw)
    low_idx = []
    for off in (0, 15, 30):
        low_idx.extend(range(off + 5, off + 10))
    feats = np.asarray(loc_candidates[:, :, low_idx], dtype=np.float64).reshape(K_draw, -1)
    n_d = max(float(feats.shape[1]), 1.0)
    dmat = np.sqrt(np.maximum(np.sum((feats[:, None, :] - feats[None, :, :]) ** 2, axis=-1) / n_d, 0.0))
    tri = dmat[np.triu_indices(K_draw, k=1)]
    med_d = max(float(np.median(tri)) if tri.size > 0 else 1.0, 1e-4)

    U = np.asarray(energies, dtype=np.float64).copy()
    # Optional tail filter: exclude worst 25% raw violations (while always keeping >= k_keep candidates)
    eligible = np.ones(K_draw, dtype=bool)
    if raw_viols is not None and K_draw > k_keep:
        n_pool = max(k_keep, int(math.ceil(0.75 * K_draw)))
        rv = np.asarray(raw_viols, dtype=np.float64)
        order_rv = np.argsort(rv + 1e-4 * U)
        eligible[:] = False
        eligible[order_rv[:n_pool]] = True

    # Rank-normalize energy in [0, 1] across eligible pool (scale-matched with min_d / med_d!)
    elig_idx = np.where(eligible)[0]
    u_rank = np.full(K_draw, 2.0, dtype=np.float64)
    ord_u = elig_idx[np.argsort(U[elig_idx])]
    u_rank[ord_u] = np.linspace(0.0, 1.0, len(ord_u)) if len(ord_u) > 1 else 0.0

    selected: list[int] = [int(ord_u[0])]
    used = np.zeros(K_draw, dtype=bool)
    used[selected[0]] = True
    for _ in range(1, k_keep):
        min_d = np.min(dmat[:, selected], axis=1) / med_d
        score = u_rank - float(beta_div) * min_d
        score[used | (~eligible)] = 1e18
        nxt = int(np.argmin(score))
        selected.append(nxt)
        used[nxt] = True
    return np.asarray(selected, dtype=np.int64)
