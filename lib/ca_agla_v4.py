"""CA-AGLA v4: Minimal 3-Equation Constraint-Agnostic Adjoint-Guided Flow.

Radically simplified successor to CA-AGLA v3.5 (~466-line Stage-2 core, 1.52-1.75M Stage-2
params vs 4.31M in v3.5, reusing lib/ca_agla.py's shared physics engine) with ZERO 2-loop
L-BFGS ring buffers, ZERO hardcoded 4-band frequency masks, ZERO 12-entry band gates, and
ZERO 349-D feature soup.

The entire Stage-2 operator fits in 3 whiteboard equations per step s = 0..M-1:
  1. Symmetric Per-DOF Diagonal Preconditioning (100% constraint-agnostic & scale-invariant):
       u = g / max(rms(g), 1e-4)
       v_next = 0.80 * v + 0.20 * min(u^2, 25)
       d_pde = -g_pde / sqrt(v_pde + 0.04)  (unit-RMS, damped below fe = 0.003)
       d_con = -g_con / sqrt(v_con + 0.04)  (unit-RMS, damped below c_gate = 0.012)
  2. One-Sided Constraint-Safe Update (suppresses uphill constraint components):
       dx = alpha_pde * Pi_{g_con <= 0}(d_pde) + alpha_con * d_con + Pi_{g_con <= 0}(r_psi)
     where a compact 2-layer Coil<->Surface Transformer predicts (alpha_pde, alpha_con, r_psi)
     solely from clean universal primal-dual inputs (x, d_pde, d_con, dx_prev, r_n).
  3. Textbook PHR Augmented Lagrangian + Exact-L1 Huber supervision (reusing `lib.ca_agla`'s
     verified Biot-Savart / constraint physics engine with zero code duplication).
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval import research_bench as rb
from lib import agla_infer as ai
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm

D_V4_COIL = 4 * scfm.LATENT_DIM + 4  # 188: [x(46), d_pde(46), d_con(46), dx_prev(46), 4 coil scalars]
D_V4_STEP = 12                       # 12 clean global primal-dual + geometry scalars
D_V4_SURF = 3                        # 3 clean PDE surface residual channels [r_n/fe_max, asinh(r_n/0.02), bn_t]


def default_ca_agla_v4_config(use_gru: bool = False) -> dict[str, Any]:
    """Compact hyperparameter table for CA-AGLA v4 (all proven v3.5 physics laws intact)."""
    return {
        "model_version": "ca_agla_v4",
        "stage1_type": "agla_v25",
        "use_gru": bool(use_gru),
        # Compact 2-layer Coil<->Surface Transformer (~1.5M pure EMA / ~1.8M +GRU)
        "d_model": 192,
        "n_layers": 2,
        "n_heads": 6,
        "mlp_mult": 2.5,
        "ada_rank": 48,
        "use_bf16": False,
        # Matched unroll & physics grid
        "p_bs": 64,
        "p_geom": 48,
        "m_train": 24,
        "bptt_window": 2,
        "tau_step": 0.65,
        # Textbook PHR Augmented Lagrangian + Exact-L1 supervision (proven in v3.5)
        "n_inner_al": 4,
        "rho_init": 8.0,
        "rho_max": 200.0,
        "lam_max": 80.0,
        "w_sup_fe": 36.0,
        "w_sup_con": 200.0,
        "exact_l1_con": 0.45,
        "cap_fe": 30.0,
        "cap_con": 60.0,
        "mu_prox": 0.008,
    }


# =============================================================================
# 1. Equation 1: Symmetric Per-DOF Diagonal Preconditioning (PDE & Constraints)
# =============================================================================

def _update_unit_ema_jax(g, v_ema, active_flag, mask_c):
    """Update unit-normalized per-DOF gradient-squared EMA (invariant to rho_al & scale jumps)."""
    import jax.numpy as jnp

    m_f = mask_c.astype(jnp.float32)[:, None]
    n_act_dof = jnp.maximum(jnp.sum(m_f) * float(scfm.LATENT_DIM), jnp.float32(1.0))
    g_rms = jnp.sqrt(jnp.sum((g * m_f) ** 2) / n_act_dof + jnp.float32(1e-12))
    u = (g * m_f) / jnp.maximum(g_rms, jnp.float32(1e-4))
    v_cand = jnp.float32(0.80) * v_ema + jnp.float32(0.20) * jnp.minimum(u * u, jnp.float32(25.0))
    return jnp.where(active_flag, v_cand, v_ema)


def _diag_precond_dir_jax(g, v_ema, metric_val, tau_damp: float, eps_rms: float, mask_c):
    """Compute unit-RMS diagonally preconditioned descent direction damped smoothly near 0."""
    import jax.numpy as jnp

    m_f = mask_c.astype(jnp.float32)[:, None]
    n_act_dof = jnp.maximum(jnp.sum(m_f) * float(scfm.LATENT_DIM), jnp.float32(1.0))
    d_raw = -(g / jnp.sqrt(jnp.maximum(v_ema, jnp.float32(0.0)) + jnp.float32(0.04))) * m_f
    d_rms = jnp.sqrt(jnp.sum(d_raw * d_raw) / n_act_dof + jnp.float32(1e-10))
    d_unit = d_raw / jnp.sqrt(d_rms * d_rms + jnp.float32(eps_rms))
    return d_unit * jnp.tanh(jnp.asarray(metric_val, jnp.float32) / jnp.float32(tau_damp)) * m_f


def build_v4_step_inputs(
    x_std,
    ora_sg: dict[str, Any],
    bn_target,
    dx_prev,
    v_pde,
    v_con,
    mask_c,
    nfp,
    a_n,
    req_fe,
    rho_al,
    step_idx,
    m_total: int,
):
    """Build strictly zero-leakage minimal inputs (f_surf[3], c_step[12], f_coil[188]) & directions."""
    import jax
    import jax.numpy as jnp

    po, co = ora_sg["po"], ora_sg["co"]
    g_pde, g_con = ora_sg["g_pde"], ora_sg["g_con"]
    m_f = mask_c.astype(jnp.float32)[:, None]
    n_act = jnp.maximum(jnp.sum(m_f), jnp.float32(1.0))

    # 1. Surface PDE residual (N_fb, 3)
    fe_peak = jax.lax.stop_gradient(po["fe_max"]) + jnp.float32(1e-5)
    f_surf = jnp.stack(
        [
            jnp.clip(po["r_n"] / fe_peak, -1.0, 1.0),
            jnp.arcsinh(po["r_n"] / ca.FE_REF_ORACLE),
            jnp.clip(bn_target * jnp.float32(10.0), -8.0, 8.0),
        ],
        axis=-1,
    )

    # 2. Symmetric preconditioned directions (identical 3-line formula for PDE and Constraints!)
    d_pde = _diag_precond_dir_jax(g_pde, v_pde, po["fe_max"], tau_damp=0.003, eps_rms=1e-4, mask_c=mask_c)
    d_con = _diag_precond_dir_jax(g_con, v_con, co["c_gate"], tau_damp=0.012, eps_rms=1e-4, mask_c=mask_c)
    d_pde_perp = ca._one_sided_nullspace_proj_jax(d_pde, g_con, mask_c)

    # 3. Clean 12-D global primal-dual context (ZERO reqs[0..2], ZERO constraint identities!)
    gn_p = jnp.sqrt(jnp.sum((g_pde * m_f) ** 2) + jnp.float32(1e-12))
    gn_c = jnp.sqrt(jnp.sum((g_con * m_f) ** 2) + jnp.float32(1e-12))
    cos_pg = jnp.sum((g_pde * m_f) * (g_con * m_f)) / (gn_p * gn_c + jnp.float32(1e-8))
    rf_safe = jnp.maximum(jnp.asarray(req_fe, jnp.float32), jnp.float32(0.002))
    step_frac = jnp.minimum(
        jnp.asarray(step_idx, jnp.float32) / jnp.maximum(jnp.asarray(m_total, jnp.float32) - jnp.float32(1.0), jnp.float32(1.0)),
        jnp.float32(1.0),
    )
    c_step = jnp.asarray(
        [
            jnp.arcsinh(po["fe_max"] / ca.FE_REF_ORACLE),
            jnp.arcsinh(po["fe_max"] / rf_safe),
            jnp.log(rf_safe / ca.FE_REF_ORACLE),
            jnp.arcsinh(co["c_max"]),
            jnp.arcsinh(co["c_rms"]),
            jnp.log(jnp.maximum(jnp.asarray(rho_al, jnp.float32), jnp.float32(1e-3))),
            cos_pg,
            step_frac,
            jnp.sin(math.pi * step_frac),
            jnp.maximum(jnp.asarray(a_n, jnp.float32), jnp.float32(1e-4)) * jnp.float32(5.0),
            jnp.float32(1.0) / jnp.maximum(jnp.asarray(nfp, jnp.float32), jnp.float32(1.0)),
            jnp.float32(1.0) / n_act,
        ],
        jnp.float32,
    )

    # 4. Clean 188-D per-coil features: [x, d_pde, d_con, dx_prev, 4 primal-dual coil scalars]
    np_c = jnp.sqrt(jnp.sum(g_pde * g_pde, axis=-1) + jnp.float32(1e-12))
    nc_c = jnp.sqrt(jnp.sum(g_con * g_con, axis=-1) + jnp.float32(1e-12))
    cos_c = jnp.sum(g_pde * g_con, axis=-1) / (np_c * nc_c + jnp.float32(1e-8))
    log_rat_c = jnp.clip(jnp.log((nc_c + jnp.float32(1e-5)) / (np_c + jnp.float32(1e-5))), -6.0, 6.0)
    coil_sc = jnp.stack([jnp.log1p(np_c), jnp.log1p(nc_c), cos_c, log_rat_c], axis=-1) * m_f
    f_coil = jnp.concatenate([x_std, d_pde, d_con, dx_prev, coil_sc], axis=-1) * m_f

    dirs = (d_pde_perp, d_con, g_con, co["c_gate"])
    return f_surf, c_step, f_coil, dirs


# =============================================================================
# 2. Equation 2: Compact 2-Layer Nonlocal Coil<->Surface Operator (~1.5-1.8M)
# =============================================================================

def init_ca_agla_v4_params(key, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Initialize CA-AGLA v4 parameters (pure Diag-EMA when use_gru=False, or +1 per-coil GRU)."""
    import jax
    import jax.numpy as jnp

    c = default_ca_agla_v4_config()
    if cfg:
        c.update(cfg)
    dm = int(c["d_model"])
    nl = int(c["n_layers"])
    nh = int(c["n_heads"])
    dff = int(dm * float(c["mlp_mult"]))
    ada_r = int(c["ada_rank"])
    use_gru = bool(c.get("use_gru", False))

    def nk(k):
        k, s = jax.random.split(k)
        return k, s

    k = key
    k, s1 = nk(k); k, s2 = nk(k)
    cond_mlp = {
        "w1": scfm._glorot(s1, (D_V4_STEP, dm)), "b1": jnp.zeros(dm, jnp.float32),
        "w2": scfm._glorot(s2, (dm, dm)), "b2": jnp.zeros(dm, jnp.float32),
    }
    k, s1 = nk(k); k, s2 = nk(k)
    surf_in = {
        "w1": scfm._glorot(s1, (scfm.D_SURF + D_V4_SURF, dm)), "b1": jnp.zeros(dm, jnp.float32),
        "w2": scfm._glorot(s2, (dm, dm)), "b2": jnp.zeros(dm, jnp.float32),
    }
    k, s1 = nk(k); k, s2 = nk(k)
    coil_in = {
        "w1": scfm._glorot(s1, (D_V4_COIL, dm)), "b1": jnp.zeros(dm, jnp.float32),
        "w2": scfm._glorot(s2, (dm, dm)), "b2": jnp.zeros(dm, jnp.float32),
    }

    blocks = []
    for _ in range(nl):
        ks = jax.random.split(k, 17)
        k = ks[0]
        blk = {
            "norm_sa": jnp.ones(dm, jnp.float32),
            "sa_wq": scfm._glorot(ks[1], (dm, dm)), "sa_wk": scfm._glorot(ks[2], (dm, dm)),
            "sa_wv": scfm._glorot(ks[3], (dm, dm)), "sa_wo": scfm._glorot(ks[4], (dm, dm), scale=0.3),
            "sa_rel_w1": scfm._glorot(ks[5], (4, 24)), "sa_rel_b1": jnp.zeros(24, jnp.float32),
            "sa_rel_w2": scfm._glorot(ks[6], (24, nh), scale=0.2),
            "norm_ca": jnp.ones(dm, jnp.float32),
            "ca_wq": scfm._glorot(ks[7], (dm, dm)), "ca_wk": scfm._glorot(ks[8], (dm, dm)),
            "ca_wv": scfm._glorot(ks[9], (dm, dm)), "ca_wo": scfm._glorot(ks[10], (dm, dm), scale=0.3),
            "ca_rel_w1": scfm._glorot(ks[11], (5, 24)), "ca_rel_b1": jnp.zeros(24, jnp.float32),
            "ca_rel_w2": scfm._glorot(ks[12], (24, nh), scale=0.2),
            "norm_ff": jnp.ones(dm, jnp.float32),
            "w_gate": scfm._glorot(ks[13], (dm, dff)), "w_up": scfm._glorot(ks[14], (dm, dff)),
            "w_down": scfm._glorot(ks[15], (dff, dm), scale=0.3),
        }
        blk.update(scfm._init_ada_proj(ks[16], dm, 9 * dm, ada_r))
        blocks.append(blk)

    k, s_oh = nk(k)
    out_head = {
        "norm": jnp.ones(dm, jnp.float32),
        "w_res": jnp.zeros((dm, scfm.LATENT_DIM), jnp.float32),
        "b_res": jnp.zeros(scfm.LATENT_DIM, jnp.float32),
        # Only 2 scalar step sizes (alpha_pde, alpha_con) per coil!
        "w_alpha": jnp.zeros((dm, 2), jnp.float32),
        "b_alpha": jnp.full((2,), -2.2, jnp.float32),
    }
    out_head.update(scfm._init_ada_proj(s_oh, dm, 2 * dm, ada_r))

    params: dict[str, Any] = {
        "cond_mlp": cond_mlp,
        "surf_in": surf_in,
        "coil_in": coil_in,
        "blocks": blocks,
        "out_head": out_head,
    }
    if use_gru:
        k, sg1 = nk(k); k, sg2 = nk(k)
        params["gru"] = {
            "norm_u": jnp.ones(dm, jnp.float32),
            "norm_h": jnp.ones(dm, jnp.float32),
            "w_zr": scfm._glorot(sg1, (2 * dm, 2 * dm), scale=0.5),
            "b_zr": jnp.concatenate([jnp.full(dm, -1.0, jnp.float32), jnp.zeros(dm, jnp.float32)]),
            "w_cand": scfm._glorot(sg2, (2 * dm, dm), scale=0.5),
            "b_cand": jnp.zeros(dm, jnp.float32),
            "norm_out": jnp.ones(dm, jnp.float32),
        }
    return params


def apply_ca_agla_v4_step(
    params: dict[str, Any],
    h_prev,
    f_surf,
    c_step,
    f_coil,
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
    """Apply ONE minimal CA-AGLA v4 step -> `(dx_raw, h_new)`."""
    import jax
    import jax.numpy as jnp

    d_pde_perp, d_con, g_con, c_gate = dirs
    dm = int(cfg["d_model"])
    nh = int(cfg["n_heads"])
    hd = dm // nh
    bf16 = bool(cfg.get("use_bf16", False))
    use_gru = bool(cfg.get("use_gru", False))

    cm = params["cond_mlp"]
    cond = scfm._mm(jax.nn.silu(scfm._mm(c_step, cm["w1"], bf16) + cm["b1"]), cm["w2"], bf16) + cm["b2"]

    si = params["surf_in"]
    sh = scfm._mm(jax.nn.silu(scfm._mm(jnp.concatenate([surf_feats_fb, f_surf], axis=-1), si["w1"], bf16) + si["b1"]), si["w2"], bf16) + si["b2"]

    ci = params["coil_in"]
    h = scfm._mm(jax.nn.silu(scfm._mm(f_coil, ci["w1"], bf16) + ci["b1"]), ci["w2"], bf16) + ci["b2"]

    # Clean toroidal + 3D inverse-distance relative geometry biases
    nf_f = jnp.asarray(nfp, jnp.float32)[..., None, None]
    dphi_cc = phi_c[..., :, None] - phi_c[..., None, :]
    rel_cc = jnp.stack([jnp.sin(dphi_cc), jnp.cos(dphi_cc), jnp.sin(nf_f * dphi_cc), jnp.cos(nf_f * dphi_cc)], axis=-1)

    dphi_cs = surf_ze_fb[..., None, :] - phi_c[..., :, None]
    ax_xyz = jnp.stack([ax_c[..., 0] * jnp.cos(phi_c), ax_c[..., 0] * jnp.sin(phi_c), ax_c[..., 1]], axis=-1)
    diff_cs = surf_xyz_fb[..., None, :, :] - ax_xyz[..., :, None, :]
    a_safe = jnp.maximum(jnp.asarray(a_n, jnp.float32)[..., None, None], jnp.float32(1e-4))
    inv_r = jnp.clip(a_safe / jnp.sqrt(jnp.sum(diff_cs * diff_cs, axis=-1) + (0.25 * a_safe) ** 2), 0.0, 4.0)
    rel_cs = jnp.stack([jnp.sin(dphi_cs), jnp.cos(dphi_cs), jnp.sin(nf_f * dphi_cs), jnp.cos(nf_f * dphi_cs), inv_r], axis=-1)
    mask_k = mask_c[..., None, None, :]

    for blk in params["blocks"]:
        sh1, sc1, g1, sh2, sc2, g2, sh3, sc3, g3 = jnp.split(scfm._apply_ada_proj(cond, blk, bf16), 9, axis=-1)

        # Coil-Coil self-attention
        hn = scfm._rms_norm(h, blk["norm_sa"]) * (1.0 + sc1[..., None, :]) + sh1[..., None, :]
        q = scfm._mm(hn, blk["sa_wq"], bf16).reshape(*hn.shape[:-1], nh, hd)
        k_ = scfm._mm(hn, blk["sa_wk"], bf16).reshape(*hn.shape[:-1], nh, hd)
        v_ = scfm._mm(hn, blk["sa_wv"], bf16).reshape(*hn.shape[:-1], nh, hd)
        b_cc = jnp.moveaxis(scfm._mm(jax.nn.silu(scfm._mm(rel_cc, blk["sa_rel_w1"], bf16) + blk["sa_rel_b1"]), blk["sa_rel_w2"], bf16), -1, -3)
        l_sa = jnp.where(mask_k, jnp.einsum("...ihd,...jhd->...hij", q, k_) / math.sqrt(float(hd)) + b_cc, -1e9)
        h = h + g1[..., None, :] * scfm._mm(jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(l_sa, axis=-1), v_).reshape(*hn.shape[:-1], dm), blk["sa_wo"], bf16)

        # Surface-to-Coil 3D cross-attention
        hc = scfm._rms_norm(h, blk["norm_ca"]) * (1.0 + sc2[..., None, :]) + sh2[..., None, :]
        qc = scfm._mm(hc, blk["ca_wq"], bf16).reshape(*hc.shape[:-1], nh, hd)
        kc = scfm._mm(sh, blk["ca_wk"], bf16).reshape(*sh.shape[:-1], nh, hd)
        vc = scfm._mm(sh, blk["ca_wv"], bf16).reshape(*sh.shape[:-1], nh, hd)
        b_cs = jnp.moveaxis(scfm._mm(jax.nn.silu(scfm._mm(rel_cs, blk["ca_rel_w1"], bf16) + blk["ca_rel_b1"]), blk["ca_rel_w2"], bf16), -1, -3)
        l_ca = jnp.einsum("...ihd,...jhd->...hij", qc, kc) / math.sqrt(float(hd)) + b_cs
        h = h + g2[..., None, :] * scfm._mm(jnp.einsum("...hij,...jhd->...ihd", jax.nn.softmax(l_ca, axis=-1), vc).reshape(*hc.shape[:-1], dm), blk["ca_wo"], bf16)

        # SwiGLU FFN
        hf = scfm._rms_norm(h, blk["norm_ff"]) * (1.0 + sc3[..., None, :]) + sh3[..., None, :]
        h = h + g3[..., None, :] * scfm._mm(jax.nn.silu(scfm._mm(hf, blk["w_gate"], bf16)) * scfm._mm(hf, blk["w_up"], bf16), blk["w_down"], bf16)

    if use_gru:
        gru = params["gru"]
        un, hpn = scfm._rms_norm(h, gru["norm_u"]), scfm._rms_norm(h_prev, gru["norm_h"])
        zg, rg = jnp.split(jax.nn.sigmoid(scfm._mm(jnp.concatenate([un, hpn], axis=-1), gru["w_zr"], bf16) + gru["b_zr"]), 2, axis=-1)
        cand = jnp.tanh(scfm._mm(jnp.concatenate([un, rg * hpn], axis=-1), gru["w_cand"], bf16) + gru["b_cand"])
        h_new = jnp.where(mask_c[..., None], scfm._rms_norm((1.0 - zg) * h_prev + zg * cand, gru["norm_out"]), 0.0)
    else:
        h_new = jnp.where(mask_c[..., None], h, 0.0)

    # Output: 2 scalar step sizes (alpha_pde, alpha_con) + one-sided nullspace-projected residual r_psi
    oh = params["out_head"]
    sho, sco = jnp.split(scfm._apply_ada_proj(cond, oh, bf16), 2, axis=-1)
    ho = scfm._rms_norm(h_new, oh["norm"]) * (1.0 + sco[..., None, :]) + sho[..., None, :]
    m_f = mask_c[..., None].astype(jnp.float32)

    r_psi = (ho @ oh["w_res"] + oh["b_res"]) * m_f
    g_cm = g_con * m_f
    dot_rg = jnp.sum(r_psi * g_cm, axis=(-2, -1), keepdims=True)
    g_c2 = jnp.sum(g_cm * g_cm, axis=(-2, -1), keepdims=True)
    w_proj = jnp.tanh(jnp.asarray(c_gate, jnp.float32) / jnp.float32(0.010))
    w_proj = w_proj[..., None, None] if r_psi.ndim >= 2 else w_proj
    r_psi_perp = r_psi - w_proj * (jnp.maximum(dot_rg, jnp.float32(0.0)) / (g_c2 + jnp.float32(1e-6))) * g_cm

    alphas = jnp.float32(2.0) * jax.nn.sigmoid(ho @ oh["w_alpha"] + oh["b_alpha"])  # (..., NC, 2)
    dx_raw = alphas[..., 0:1] * d_pde_perp + alphas[..., 1:2] * d_con + r_psi_perp
    return jnp.where(mask_c[..., None], dx_raw, 0.0), (h_new if use_gru else h_prev)


# =============================================================================
# 3. Equation 3: Clean Carry + PHR-AL Step Function + Safe Predictor Factory
# =============================================================================

def init_ca_v4_carry(x0, cfg: dict[str, Any], n_con_slots: int = 32):
    """Initialize minimal v4 carry `(x, dx_prev, v_pde, v_con, lam_al, rho_al, v_prev, h_gru)`."""
    import jax.numpy as jnp

    nc = x0.shape[0]
    dm = int(cfg["d_model"]) if bool(cfg.get("use_gru", False)) else 1
    return (
        x0,
        jnp.zeros_like(x0),
        jnp.ones_like(x0),
        jnp.ones_like(x0),
        jnp.zeros((int(n_con_slots),), jnp.float32),
        jnp.float32(cfg.get("rho_init", 8.0)),
        jnp.float32(1e6),
        jnp.zeros((nc, dm), jnp.float32),
    )


def make_ca_agla_v4_step_fn(engine: dict[str, Any], cfg: dict[str, Any], extra_con_fn: Callable | None = None):
    """Build single-step PHR-AL + CA-AGLA v4 transition function."""
    import jax
    import jax.numpy as jnp

    n_inner = int(cfg.get("n_inner_al", 4))
    rho_max = float(cfg.get("rho_max", 200.0))
    lam_max = float(cfg.get("lam_max", 80.0))
    tau_step = float(cfg.get("tau_step", 0.65))

    def step_once(
        params, carry, step_idx, m_total: int, base_loc, mode_mean, mode_std,
        surf_feats_fb, surf_xyz_fb, surf_nrm_fb, surf_da_fb, surf_ze_fb, bn_target_fb,
        ax_c, phi_c, mask_c, nfp, a_n, req_fe, con_spec, stop_grad_oracle: bool = True,
    ):
        x_cur, dx_prev, v_pde, v_con, lam_al, rho_al, v_prev, h_cur = carry
        x_ora = jax.lax.stop_gradient(x_cur) if stop_grad_oracle else x_cur

        ora = engine["eval_dual_oracle"](
            x_ora, base_loc, mode_mean, mode_std, ax_c, phi_c, mask_c, nfp,
            surf_xyz_fb, surf_nrm_fb, surf_da_fb, bn_target_fb, a_n, req_fe,
            con_spec, lam_al, rho_al, extra_con_fn=extra_con_fn,
        )
        g_pde = jax.lax.stop_gradient(ora["g_pde"]) if stop_grad_oracle else ora["g_pde"]
        g_con = jax.lax.stop_gradient(ora["g_con"]) if stop_grad_oracle else ora["g_con"]
        ora_sg = {
            "g_pde": g_pde,
            "g_con": g_con,
            "po": jax.lax.stop_gradient(ora["po"]) if stop_grad_oracle else ora["po"],
            "co": jax.lax.stop_gradient(ora["co"]) if stop_grad_oracle else ora["co"],
            "j_raw": jax.lax.stop_gradient(ora["j_raw"]) if stop_grad_oracle else ora["j_raw"],
        }

        v_pde_next = _update_unit_ema_jax(g_pde, v_pde, ora_sg["po"]["fe_max"] > jnp.float32(1e-4), mask_c)
        v_con_next = _update_unit_ema_jax(g_con, v_con, ora_sg["co"]["c_gate"] > jnp.float32(1e-4), mask_c)

        f_surf, c_step, f_coil, dirs = build_v4_step_inputs(
            x_cur, ora_sg, bn_target_fb, dx_prev, v_pde_next, v_con_next,
            mask_c, nfp, a_n, req_fe, rho_al, step_idx, m_total,
        )
        dx_raw, h_next = apply_ca_agla_v4_step(
            params, h_cur, f_surf, c_step, f_coil, dirs,
            surf_feats_fb, surf_xyz_fb, surf_ze_fb, ax_c, phi_c, mask_c, nfp, a_n, cfg,
        )
        x_next = ca.apply_ca_multiplicative_update(x_cur, dx_raw, base_loc, mode_mean, mode_std, mask_c, tau_step=tau_step)
        dx_actual = jax.lax.stop_gradient(x_next - x_cur) if stop_grad_oracle else (x_next - x_cur)

        # Standard PHR Augmented Lagrangian outer update every n_inner steps
        is_outer = ((step_idx + 1) % n_inner) == 0
        c_vec = ora_sg["co"]["c_vec"]
        v_now = ora_sg["co"]["c_max"]
        n_c = min(int(c_vec.shape[0]), int(lam_al.shape[0]))
        lam_cand = jnp.clip(jnp.maximum(0.0, lam_al[:n_c] + rho_al * c_vec[:n_c]), 0.0, lam_max)
        lam_next = jnp.where(is_outer, lam_al.at[:n_c].set(lam_cand), lam_al)
        need_rho = is_outer & (v_now > 1e-4) & (v_now > 0.75 * v_prev)
        rho_next = jnp.where(need_rho, jnp.minimum(2.0 * rho_al, rho_max), rho_al)
        v_next = jnp.where(is_outer, v_now, v_prev)

        carry_next = (x_next, dx_actual, v_pde_next, v_con_next, lam_next, rho_next, v_next, h_next)
        aux = {
            "fe_in": ora_sg["po"]["fe_max"],
            "c_max_in": v_now,
            "raw_fe_in": ora_sg["po"]["raw_fe_viol"],
            "raw_con_in": ora_sg["co"]["raw_con_viol"],
        }
        return carry_next, aux

    return step_once


def run_stage1_det_1pass_jax(p_det, sf_enc, sze_enc, ctx_c, phi_c, mask_c, nfp, glob_c, cfg_det):
    """Single-pass deterministic 3D Surface-Cloud Stage-1 predictor (ZERO Flow Matching, ZERO z0)."""
    import jax.numpy as jnp

    B = sf_enc.shape[0]
    sh, cd = scfm.encode_surface(p_det, sf_enc, glob_c, cfg_det)
    x_zero = jnp.zeros((B, ctx_c.shape[1], scfm.LATENT_DIM), jnp.float32)
    t_zero = jnp.zeros((B,), jnp.float32)
    x1 = scfm.predict_velocity(p_det, sh, sze_enc, cd, x_zero, t_zero, ctx_c, phi_c, mask_c, nfp, cfg_det)
    return x1 * mask_c[:, :, None].astype(jnp.float32)


def make_ca_agla_v4_predictor(
    ckpt_path: Path | None,
    m_steps: int = 24,
    k_draw: int = 1,
    k_keep: int = 1,
    temp_z0: float = 1.0,
    tighten_loose_reqs: bool = True,
    extra_con_fn: Callable | None = None,
    con_rank_weight: float = 10.0,
    enforce_topology_guard: bool = False,
    ckpt_dict: dict[str, Any] | None = None,
    n_con_slots: int = 32,
    verbose_compile: bool = False,
    z0_zero: bool = False,
    x0_jitter_sigma: float = 0.0,
    include_z0_zero: bool = False,
):
    """Side-effect-free JIT predictor for CA-AGLA v4 (supports safe .npz, @physical_constraint, cood_spec, & all Stage-1 types)."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", "highest")
    ck = ckpt_dict if ckpt_dict is not None else ai.load_checkpoint(ckpt_path)
    cfg = dict(ck["cfg"])
    cfg["use_bf16"] = False
    stage1_type = str(ck.get("stage1_type", cfg.get("stage1_type", "agla_v25")))
    cfg_s1 = dict(ck.get("cfg_stage1") or {})
    cfg_s1["use_bf16"] = False
    p_s1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_stage1"]) if ck.get("params_stage1") is not None else None
    p_v4 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_v4"])
    mode_mean = jnp.asarray(ck["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ck["mode_std"], jnp.float32)
    low_k_mask_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)

    slots_use = max(20, int(n_con_slots))
    eng32 = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = make_ca_agla_v4_step_fn(eng32, cfg, extra_con_fn=extra_con_fn)
    jit_s1: dict[tuple[int, int], Any] = {}
    jit_ref: dict[tuple[Any, ...], Any] = {}

    def _get_s1(K: int, nc_pad: int):
        kc = (int(K), int(nc_pad))
        if kc not in jit_s1:
            if len(jit_s1) >= 32:
                jit_s1.clear()
            @jax.jit
            def _s1(sf_enc, sze_enc, ctx_c, phi, axc, msk, nfp_i, a_n, glob_c, base_1, req_cc, req_cp, z0, eps_x0, sig_x0):
                sf_k = jnp.broadcast_to(sf_enc[None], (K,) + sf_enc.shape)
                sze_k = jnp.broadcast_to(sze_enc[None], (K,) + sze_enc.shape)
                ctx_k = jnp.broadcast_to(ctx_c[None], (K,) + ctx_c.shape)
                phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
                msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
                nfp_k = jnp.full((K,), nfp_i, jnp.int32)
                glob_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)
                m_f = msk_k[:, :, None].astype(jnp.float32)
                if stage1_type == "zero":
                    # Exact analytic circular offset (loc = base_1 + 0), zero Stage-1 neural weights!
                    x_raw = jnp.broadcast_to((-mode_mean / jnp.maximum(mode_std, jnp.float32(1e-6)))[None, None, :], (K, nc_pad, scfm.LATENT_DIM)) * m_f
                elif stage1_type == "det_1pass":
                    x_raw = run_stage1_det_1pass_jax(p_s1, sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, cfg_s1)
                elif stage1_type == "gen2_heun6":
                    x_raw = ca.run_stage1_heun_jax(p_s1, sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_s1, n_steps=int(cfg_s1.get("n_heun_stage1", 6)))
                else:
                    x_raw = ca.run_stage1_agla_v25_jax(
                        p_s1["params_early_1pass"], p_s1["params_late"], sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_s1
                    )
                x_raw = (x_raw + sig_x0 * eps_x0 * low_k_mask_j[None, None, :]) * m_f
                x0_proj = jax.vmap(lambda xr: ca.project_inboard_bore_jax(xr, base_1, mode_mean, mode_std, ctx_c, axc, msk, nfp_i, a_n, req_cc, req_cp))(x_raw)
                loc0_k = base_1[None] + x0_proj * mode_std[None, None] + mode_mean[None, None]
                return x0_proj, loc0_k
            jit_s1[kc] = _s1
        return jit_s1[kc]

    def _get_ref(K: int, nc_pad: int, n_fb: int, has_cs: bool, has_cp: bool):
        kc = (int(K), int(nc_pad), int(n_fb), bool(has_cs), bool(has_cp))
        if kc not in jit_ref:
            if len(jit_ref) >= 48:
                jit_ref.clear()
            if verbose_compile:
                print(
                    f"[LearnedRegcoil] Compiling XLA graph (mode=constraint_v4, K={K}, nc_pad={nc_pad}, M={m_steps}); "
                    "set JAX_COMPILATION_CACHE_DIR to persist across sessions.",
                    flush=True,
                )
            @jax.jit
            def _ref(x0_k, base_1, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, axc, phi, msk, nfp_i, a_n, r0_m, reqs_j, cood_j, cp_j):
                cs = ca.make_default_con_spec_jax(reqs_j, n_coils_pad=nc_pad, dtype=jnp.float32)
                cs["R0_m"] = r0_m
                if has_cp:
                    cs["con_params"] = cp_j
                if has_cs:
                    cs["cood_spec"] = cood_j

                def _key(r_fe, r_con, fe_v):
                    j_all = r_fe + r_con
                    return jnp.where(j_all <= 1e-6, jnp.float32(-1e6) + fe_v, jnp.float32(1e3) * (r_fe + jnp.float32(con_rank_weight) * r_con) + fe_v)

                def _one(x0_i):
                    c0 = init_ca_v4_carry(x0_i, cfg, n_con_slots=slots_use)
                    def _body(st, s_i):
                        c_in, xb, kb = st
                        c_n, aux = step_once(
                            p_v4, c_in, s_i, m_steps, base_1, mode_mean, mode_std,
                            sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, axc, phi, msk, nfp_i, a_n, reqs_j[3], cs, True
                        )
                        kc_s = _key(aux["raw_fe_in"], aux["raw_con_in"], aux["fe_in"])
                        upd = kc_s < kb
                        return (c_n, jnp.where(upd, c_in[0], xb), jnp.where(upd, kc_s, kb)), None

                    (c_fin, xb_s, kb_s), _ = jax.lax.scan(_body, (c0, x0_i, jnp.float32(1e12)), jnp.arange(m_steps, dtype=jnp.int32))
                    sup_m = eng32["eval_supervision"](c_fin[0], base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                    km = _key(sup_m["raw_fe_viol"], sup_m["raw_con_viol"], sup_m["fe_max"])
                    x_fin = jnp.where(km <= kb_s, c_fin[0], xb_s)
                    sup_b = eng32["eval_supervision"](x_fin, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                    return x_fin, sup_b["j_sup"], sup_b["j_raw"], sup_b["raw_fe_viol"], sup_b["raw_con_viol"], sup_b["fe_max"]

                x_k, j_sup_k, j_raw_k, r_fe_k, r_con_k, fe_k = jax.vmap(_one)(x0_k)
                loc_k = base_1[None] + x_k * mode_std[None, None] + mode_mean[None, None]
                return loc_k, j_sup_k, j_raw_k, r_fe_k, r_con_k, fe_k
            jit_ref[kc] = _ref
        return jit_ref[kc]

    def sample_coilsets(
        r_cos, z_sin, reqs, nfp: int, ncoils: int, K: int = 1, seed: int = 0,
        minor_radius: float | None = None, bn_target_fn: Callable | None = None,
        k_draw_override: int | None = None, beta_div: float = 1.5,
        cood_spec: dict[str, np.ndarray] | None = None, con_params: Any = None,
        temp_z0_override: float | None = None,
    ):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        rq_c = rq.copy()
        if tighten_loose_reqs and cood_spec is None:
            rq_c[0] = max(rq_c[0], 0.25); rq_c[1] = max(rq_c[1], 0.42); rq_c[2] = min(rq_c[2], 6.0); rq_c[3] = min(rq_c[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
        n_ze_fb, n_th_fb = max(28, 3 * int(ncoils)), 20
        cl_fb = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=n_th_fb, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_c)
        a_n, R0, elong = float(cl["minor_radius_n"]), float(cl["R0"]), float(cl["max_elong"])

        if bn_target_fn is not None:
            th_fb = np.arange(n_th_fb, dtype=np.float64) * (2.0 * math.pi / float(n_th_fb))
            ze_fb = (np.arange(n_ze_fb, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * float(n_ze_fb)))
            bn_fb_np = np.asarray(bn_target_fn(th_fb, ze_fb, cl_fb["surf_xyz"], cl_fb["surf_nrm"], cl_fb["surf_da"]), dtype=np.float32)
        else:
            bn_fb_np = np.zeros((cl_fb["surf_xyz"].shape[0],), dtype=np.float32)

        nc_pad = max(scfm.NC_MAX, int(ncoils)) if jax.default_backend() != "cpu" else int(ncoils)
        ctx_p = np.zeros((nc_pad, scfm.D_COIL_CTX), dtype=np.float32); ctx_p[:ncoils] = ctx
        phi_p = np.zeros((nc_pad,), dtype=np.float32); phi_p[:ncoils] = phi_c
        ax_p = np.zeros((nc_pad, 2), dtype=np.float32); ax_p[:ncoils] = ax_c
        msk_p = np.zeros((nc_pad,), dtype=bool); msk_p[:ncoils] = True
        glob_c = scfm.make_global_cond(rq_c, a_n, int(nfp), int(ncoils), elong)
        base_1 = scfm.make_base_local_from_ctx_np(ctx_p)

        kd = max(int(K), int(k_draw_override)) if k_draw_override is not None else max(int(K), int(k_draw))
        tz = float(temp_z0 if temp_z0_override is None else temp_z0_override)
        rng = np.random.default_rng(int(seed))
        if kd >= 2:
            half = (kd + 1) // 2
            zh = rng.normal(0.0, tz, size=(half, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
            z0 = np.concatenate([zh, -zh], axis=0)[:kd]
            eh = rng.normal(0.0, 1.0, size=(half, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
            eps_x0 = np.concatenate([eh, -eh], axis=0)[:kd]
        else:
            z0 = rng.normal(0.0, tz, size=(kd, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
            eps_x0 = rng.normal(0.0, 1.0, size=(kd, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
        if z0_zero:
            z0 = np.zeros_like(z0)
        elif include_z0_zero and kd >= 1:
            z0[0] = 0.0
            eps_x0[0] = 0.0
        z0[:, ncoils:, :] = 0.0
        eps_x0[:, ncoils:, :] = 0.0

        x0_k, loc0_k = _get_s1(kd, nc_pad)(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx_p), jnp.asarray(phi_p),
            jnp.asarray(ax_p), jnp.asarray(msk_p), jnp.int32(nfp), jnp.float32(a_n), jnp.asarray(glob_c),
            jnp.asarray(base_1), jnp.float32(rq[0]), jnp.float32(rq[1]),
            jnp.asarray(z0), jnp.asarray(eps_x0), jnp.float32(x0_jitter_sigma),
        )
        has_cs = cood_spec is not None
        if has_cs:
            from eval import constraint_ood_bench as cood
            cood_j = cood.constraint_spec_to_jax(cood_spec, dtype=jnp.float32)
        else:
            cood_j = jnp.float32(0.0)
        has_cp = con_params is not None
        cp_j = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), con_params) if has_cp else jnp.float32(0.0)

        loc_k, j_sup_k, j_raw_k, r_fe_k, r_con_k, fe_k = _get_ref(kd, nc_pad, cl_fb["surf_xyz"].shape[0], has_cs, has_cp)(
            x0_k, jnp.asarray(base_1), jnp.asarray(cl_fb["surf_feats"]), jnp.asarray(cl_fb["surf_xyz"]),
            jnp.asarray(cl_fb["surf_nrm"]), jnp.asarray(cl_fb["surf_da"]), jnp.asarray(cl_fb["surf_ze"]),
            jnp.asarray(bn_fb_np), jnp.asarray(ax_p), jnp.asarray(phi_p), jnp.asarray(msk_p),
            jnp.int32(nfp), jnp.float32(a_n), jnp.float32(R0), jnp.asarray(rq, jnp.float32), cood_j, cp_j,
        )
        loc_k.block_until_ready()
        ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        loc0_np = np.asarray(loc0_k, dtype=np.float64)
        j_sup_np = np.asarray(j_sup_k, dtype=np.float64)
        j_raw_np = np.asarray(j_raw_k, dtype=np.float64)
        r_fe_np = np.asarray(r_fe_k, dtype=np.float64)
        r_con_np = np.asarray(r_con_k, dtype=np.float64)
        fe_np = np.asarray(fe_k, dtype=np.float64)
        if kd > int(K):
            sel = ca.select_repulsive_boltzmann_np(loc_np[:, :ncoils, :], j_sup_np, k_keep=int(K), beta_div=beta_div, raw_viols=j_raw_np)
            loc_np, loc0_np, j_sup_np, j_raw_np, r_fe_np, r_con_np, fe_np = (
                loc_np[sel], loc0_np[sel], j_sup_np[sel], j_raw_np[sel], r_fe_np[sel], r_con_np[sel], fe_np[sel]
            )
        coils = [scfm.local_to_desc_coils(loc_np[j, :ncoils], ax_c, phi_c, minor_radius_n=a_n, R0=R0, use_current_simplex=False) for j in range(int(K))]
        coils_x0 = [scfm.local_to_desc_coils(loc0_np[j, :ncoils], ax_c, phi_c, minor_radius_n=a_n, R0=R0, use_current_simplex=False) for j in range(int(K))]
        return coils, {
            "j_sup": j_sup_np, "j_raw": j_raw_np,
            "raw_fe": r_fe_np, "raw_con": r_con_np,
            "fe_fb": fe_np, "init_ms": ms, "coils_x0": coils_x0,
            "a_phys_m": float(a_n * R0),
        }

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None, bn_target_fn: Callable | None = None, cood_spec: dict[str, np.ndarray] | None = None, con_params: Any = None):
        K_use = max(1, int(k_keep), int(k_draw))
        coils_list, info = sample_coilsets(r_cos, z_sin, reqs, nfp, ncoils, K=K_use, seed=seed, minor_radius=minor_radius, bn_target_fn=bn_target_fn, cood_spec=cood_spec, con_params=con_params)
        rank_score = (
            info["j_sup"]
            + 1e3 * (info["j_raw"] > 1e-6).astype(np.float64)
            + 1e4 * (info["raw_con"] > 1e-6).astype(np.float64)
            + 1e3 * (float(con_rank_weight) * info["raw_con"] + info["raw_fe"])
        )
        bi = int(np.argmin(rank_score))
        if enforce_topology_guard and len(coils_list) > 1:
            from lib import learned_regcoil as lrc
            if minor_radius is not None and float(minor_radius) > 1e-8:
                a_phys = float(minor_radius)
            elif float(info.get("a_phys_m", 0.0)) > 1e-8:
                a_phys = float(info["a_phys_m"])
            else:
                _, a_phys, _ = scfm.compute_minor_radius_from_rz(r_cos, z_sin, int(nfp))
            ax_xyz = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=int(nfp), sym=True, n_pts_per_fp=32, n_th=96)
            for ci_s in np.argsort(rank_score):
                cx_i, cy_i, cz_i, cur_i = coils_list[int(ci_s)]
                if lrc.check_candidate_topology(cx_i, cy_i, cz_i, cur_i, r_cos, z_sin, ax_xyz, nfp=int(nfp), minor_radius=a_phys, sym=True, include_planarity=False)["topo_ok"]:
                    bi = int(ci_s)
                    break
        return coils_list[bi], {
            "init_ms": float(info["init_ms"]), "best_k": bi,
            "fe_fb": float(info["fe_fb"][bi]), "raw_con": float(info["raw_con"][bi]),
            "raw_fe": float(info["raw_fe"][bi]), "j_raw": float(info["j_raw"][bi]), "j_sup": float(info["j_sup"][bi]),
        }

    return predict_best, sample_coilsets
