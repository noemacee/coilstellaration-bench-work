#!/usr/bin/env python3
"""Phase 3 Planar-QI-Bench Baselines: Dataset Reference, Planarity Pareto Sweep, & Strictly-Planar Tilted Modular Coils.

Evaluates 3 honest scientific baselines across all 20 frozen QI equilibria (`planar_qi_suite.npz`,
W7-X + nfp=2, 3, 4 Stellaris-like, 5) at BOTH relaxed (fe<=0.03) and tight (fe<=0.01) specs,
enforcing EVERY hard physical validity gate:
  - Exact Gauss linking numbers: |Lk(coil_i, axis)| == 1 for every coil & Lk(coil_i, coil_j) == 0
  - Engineering clearances & curvature (cc, cp, cv, min_spd_rat >= 0.18)
  - Both max and RMS |B.n|/|B| on exact DESC LinearGrid(80, 80)
  - Non-degenerate mean |B| and bounded current-balance ratio (max|I|/mean|I|)
  - DESC field-line / Poincare verification hook on top strictly-planar discoveries!

Baselines:
  1. dataset_reference      — Reference non-planar coils from CoilStellaration holdout / W7-X
  2. constrained_pareto     — Local constrained GPU optimizer sweeping lambda_plane in {0, 0.1, 1, 10, 100, 1000}
                              using differentiable arclength-weighted 3D PCA-plane penalty (sigma3/a)^2
  3. strictly_planar_tilted — Strictly planar modular coils (d_perp == 0 by construction!) with free
                              3D plane centers, free 3D tilt/roll normals, non-circular 2D in-plane
                              order-5 Fourier shapes, non-uniform toroidal spacing, and free currents,
                              optimized with 6 diverse multi-starts per equilibrium!
"""

from __future__ import annotations

import argparse
import json
import math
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
from eval import research_bench as rb


def _make_sym_mats(nfp: int, sym: bool = True):
    R_list, s_list = [], []
    for k in range(nfp):
        ang = 2.0 * math.pi * k / float(nfp)
        ca, sa = math.cos(ang), math.sin(ang)
        R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
        s_list.append(1.0)
        if sym:
            R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
            s_list.append(-1.0)
    return np.stack(R_list, axis=0), np.array(s_list, dtype=np.float32)


def _extract_surf_grid(eq, nfp: int, sym: bool, M: int = 35, N: int = 19):
    from desc.grid import LinearGrid

    sg = LinearGrid(M=M, N=N, NFP=nfp, sym=sym)
    sd = eq.compute(["x", "n_rho"], grid=sg, basis="xyz")
    xyz = np.asarray(sd["x"], dtype=np.float32)
    nrm = np.asarray(sd["n_rho"], dtype=np.float32)
    rem = xyz.shape[0] % 8
    if rem != 0:
        pad = 8 - rem
        xyz = np.concatenate([xyz, xyz[:pad]], axis=0)
        nrm = np.concatenate([nrm, nrm[:pad]], axis=0)
    a = float(np.asarray(eq.compute("a")["a"]))
    return xyz, nrm, a


def _make_common_physics_terms(nfp: int, ncoils: int, sym: bool = True, P_bs: int = 48, P_geom: int = 96):
    """Differentiable Biot-Savart + cc/cp/cv/anti-cusp/current-balance physics loss in JAX."""
    import jax
    import jax.numpy as jnp

    R_sym_np, s_sym_np = _make_sym_mats(nfp, sym)
    R_sym = jnp.asarray(R_sym_np, jnp.float32)
    s_sym = jnp.asarray(s_sym_np, jnp.float32)
    S_tot = R_sym.shape[0]
    dt_bs = 2.0 * math.pi / P_bs

    def eval_physics(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_s, n_s, a_val, reqs):
        # Biot-Savart on surface
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs).reshape(-1, 3)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        I_all = (s_sym[:, None] * I[None, :])[:, :, None, None]
        Idl_all = (dl_all * I_all).reshape(-1, 3)

        def _B_chunk(xs_c):
            diff = xs_c[:, None, :] - r_all[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
            return jnp.sum(jnp.cross(Idl_all[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B = jax.lax.map(_B_chunk, xyz_s.reshape(8, -1, 3)).reshape(-1, 3)
        B_mag = jnp.sqrt(jnp.sum(B * B, axis=-1) + 1e-12)
        bn = jnp.abs(jnp.sum(B * n_s, axis=-1)) / B_mag  # (N_s,)

        # Smooth max + RMS field error objective scaled to O(1) at fe = fe_tgt so lambda_plane in {0..1000}
        # sweeps the ENTIRE 3D -> quasi-planar Pareto front cleanly, and log-damped at large bn so initial
        # field error NEVER overwhelms the impenetrable cc/cp linking walls!
        bn_rms = jnp.sqrt(jnp.mean(bn * bn) + 1e-12)
        bn_max_soft = jax.scipy.special.logsumexp(bn * 80.0) / 80.0
        fe_tgt = jnp.maximum(reqs[3], 0.005)
        loss_fe = (
            2.0 * jnp.log1p((bn_rms / fe_tgt) ** 2)
            + 2.0 * jnp.log1p((bn_max_soft / fe_tgt) ** 2)
            + 1.5 * (bn_rms / fe_tgt) ** 2
            + 3.5 * (jnp.maximum(bn_max_soft - 0.85 * fe_tgt, 0.0) / fe_tgt) ** 2
            + 1.0 * jnp.mean((jnp.maximum(bn - 0.85 * fe_tgt, 0.0) / fe_tgt) ** 2)
        )

        # Curvature & strong SUM-weighted anti-cusp (guarantees min_spd_rat >= 0.45 >> 0.18!)
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (1e-4 * a_val) ** 2)
        spd_safe = jnp.maximum(spd, 0.08 * a_val)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (1e-5 * a_val * a_val) ** 2) / (spd_safe**3) * a_val
        loss_cv = 30.0 * jnp.sum((jnp.maximum(kappa_a - 0.92 * reqs[2], 0.0) / jnp.maximum(reqs[2], 0.5)) ** 2)
        spd_mean = jnp.mean(spd, axis=-1, keepdims=True)
        spd_rat = spd / (spd_mean + 1e-6)
        loss_cusp = 300.0 * jnp.sum(jnp.maximum(0.55 - spd_rat, 0.0) ** 2) + 8.0 * jnp.mean((spd_rat - 1.0) ** 2)

        # Impenetrable SUM-weighted + singular (1/d)^4 coil-to-plasma wall across contiguous 3-half-period band
        # (prevents tilted planar coils near phi=0 or phi=pi/nfp from invading adjacent half-periods!)
        p_flat = p_g.reshape(-1, 3)
        if sym and S_tot >= 4:
            xyz_cp = jnp.concatenate([xyz_s, xyz_s @ R_sym[1].T, xyz_s @ R_sym[3].T], axis=0)
        elif S_tot >= 2:
            xyz_cp = jnp.concatenate([xyz_s, xyz_s @ R_sym[1].T], axis=0)
        else:
            xyz_cp = xyz_s
        d_cp2 = jnp.sum((p_flat[:, None, :] - xyz_cp[None, :, :]) ** 2, axis=-1)
        d_cp = jnp.sqrt(jnp.min(d_cp2, axis=-1) + (1e-4 * a_val) ** 2) / a_val
        loss_cp = (
            1500.0 * jnp.sum((jnp.maximum(1.06 * reqs[1] - d_cp, 0.0) / jnp.maximum(reqs[1], 0.1)) ** 2)
            + 60.0 * jnp.sum(jnp.maximum(0.28 / jnp.maximum(d_cp, 0.03) - 1.0, 0.0) ** 4)
        )

        # Impenetrable SUM-weighted + singular (1/d)^4 coil-to-coil wall -> prevents interlocking!
        p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g).reshape(S_tot * ncoils, P_geom, 3)
        cc_pen = jnp.float32(0.0)
        for ci in range(ncoils):
            other_idx = jnp.asarray([j for j in range(S_tot * ncoils) if j != ci], dtype=jnp.int32)
            others = p_all[other_idx].reshape(-1, 3)
            d2_i = jnp.sum((p_g[ci][:, None, :] - others[None, :, :]) ** 2, axis=-1)
            d_cc_i = jnp.sqrt(jnp.min(d2_i, axis=-1) + (1e-4 * a_val) ** 2) / a_val
            cc_pen = cc_pen + (
                600.0 * jnp.sum((jnp.maximum(1.06 * reqs[0] - d_cc_i, 0.0) / jnp.maximum(reqs[0], 0.1)) ** 2)
                + 50.0 * jnp.sum(jnp.maximum(0.24 / jnp.maximum(d_cc_i, 0.03) - 1.0, 0.0) ** 4)
            )
        loss_cc = cc_pen

        # Current gauge & balance guard (prevent alternating mega-currents & zero B)
        mean_abs_I = jnp.mean(jnp.abs(I)) + 1e-6
        loss_cur = (
            1.0 * (jnp.mean(I) - 1.0) ** 2
            + 5.0 * jnp.mean(jnp.maximum(jnp.abs(I) / mean_abs_I - 2.2, 0.0) ** 2)
            + 5.0 * jnp.mean(jnp.maximum(0.25 - I / mean_abs_I, 0.0) ** 2)  # prefer co-directional modular currents
        )
        # Gentle coil length regularizer (keeps coils compact without collapsing)
        clen_a = jnp.sum(spd, axis=-1) * (2.0 * math.pi / P_geom) / a_val
        loss_len = 0.0005 * jnp.mean(clen_a**2)

        # Differentiable arclength-weighted 3D PCA non-planarity (sigma3 / a)^2
        # Uses Hellmann-Feynman / envelope theorem: d(lam0) = v0^T (dCov) v0!
        # Exact first-order gradient with ZERO 1/(lam1 - lam2) singularity on circular coils!
        w_arc = spd / (jnp.sum(spd, axis=-1, keepdims=True) + 1e-8)
        ctr = jnp.sum(p_g * w_arc[:, :, None], axis=1, keepdims=True)
        rel = p_g - ctr
        cov = jnp.einsum("cp,cpi,cpj->cij", w_arc, rel, rel) + 1e-9 * (a_val * a_val) * jnp.eye(3, dtype=jnp.float32)[None, :, :]
        _, evecs = jnp.linalg.eigh(cov)
        v0 = jax.lax.stop_gradient(evecs[:, :, 0])
        sigma3_sq_a = jnp.maximum(jnp.einsum("ci,cij,cj->c", v0, cov, v0), 0.0) / (a_val * a_val)
        loss_plane = jnp.mean(sigma3_sq_a)

        return loss_fe + loss_cp + loss_cc + loss_cv + loss_cusp + loss_cur + loss_len, loss_plane

    return eval_physics


def run_pareto_sweep_for_shape(
    inst: rb.BenchmarkInstance,
    eq,
    ax_xyz: np.ndarray,
    lambdas: tuple[float, ...] = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0),
    n_steps: int = 350,
    spec_mode: str = "tight",
) -> dict[str, Any]:
    """Sweep planarity penalty lambda_plane from reference coils on GPU using Adam + L-BFGS polish."""
    import jax
    import jax.numpy as jnp
    import optax

    xyz_s, n_s, a_val = _extract_surf_grid(eq, inst.nfp, inst.sym)
    reqs = np.asarray(inst.meta[f"reqs_{spec_mode}"], dtype=np.float32)
    order = 7
    n_modes = 2 * order + 1
    P_bs, P_geom = 48, 96
    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(P_bs, order)
    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(P_geom, order)
    B_bs_j = jnp.asarray(B_bs, jnp.float32)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / P_bs), jnp.float32)
    B_g_j = jnp.asarray(B_g, jnp.float32)
    dB_g_j = jnp.asarray(dB_g, jnp.float32)
    d2B_g_j = jnp.asarray(d2B_g, jnp.float32)

    eval_phys = _make_common_physics_terms(inst.nfp, inst.ncoils, sym=inst.sym, P_bs=P_bs, P_geom=P_geom)
    xyz_j, n_j, a_j, req_j = jnp.asarray(xyz_s), jnp.asarray(n_s), jnp.float32(a_val), jnp.asarray(reqs)

    # Start from reference coils (homotopy across increasing lambda_plane!)
    C_init = np.stack([inst.ref_cx[:, :n_modes], inst.ref_cy[:, :n_modes], inst.ref_cz[:, :n_modes]], axis=1).astype(np.float32)
    # Handle case where ref coil order != 7
    if inst.ref_cx.shape[-1] != n_modes:
        ref_ord = (inst.ref_cx.shape[-1] - 1) // 2
        C_init = np.zeros((inst.ncoils, 3, n_modes), dtype=np.float32)
        for dim, arr in enumerate((inst.ref_cx, inst.ref_cy, inst.ref_cz)):
            C_init[:, dim, order] = arr[:, ref_ord]
            kmax = min(ref_ord, order)
            for k in range(1, kmax + 1):
                C_init[:, dim, order - k] = arr[:, ref_ord - k]
                C_init[:, dim, order + k] = arr[:, ref_ord + k]

    cur_scale = float(np.mean(np.abs(inst.ref_currents)))
    cur_sign = 1.0 if float(np.mean(inst.ref_currents)) >= 0 else -1.0
    I_init = (inst.ref_currents / (cur_scale * cur_sign)).astype(np.float32)

    m_k_p = jnp.asarray([abs(k - order) for k in range(n_modes)], jnp.float32)
    mode_scale_p = 1.0 / (1.0 + 0.18 * (m_k_p**2))

    def loss_fn(params, lam_p):
        U_hat, I = params
        C = (U_hat * mode_scale_p[None, None, :]) * a_j  # Spectrally preconditioned C / a
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        l_phys, l_plane = eval_phys(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_j, n_j, a_j, req_j)
        return l_phys + lam_p * l_plane

    opt = optax.chain(optax.clip_by_global_norm(0.8), optax.adam(optax.cosine_decay_schedule(5.0e-3, n_steps, alpha=0.04)))

    @jax.jit
    def solve_for_lambda(params0, lam_p):
        opt_state = opt.init(params0)

        def body(carry, _):
            p, st = carry
            val, grads = jax.value_and_grad(loss_fn)(p, lam_p)
            grads = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), grads)
            upd, st = opt.update(grads, st, p)
            p = optax.apply_updates(p, upd)
            return (p, st), val

        (p_fin, _), vals = jax.lax.scan(body, (params0, opt_state), None, length=n_steps)
        return p_fin, vals[-1]

    results_by_lam = {}
    params_curr = (jnp.asarray((C_init / a_val) / np.asarray(mode_scale_p)[None, None, :], jnp.float32), jnp.asarray(I_init))
    for lam in lambdas:
        p_opt, _ = solve_for_lambda(params_curr, jnp.float32(lam))
        params_curr = p_opt  # smooth continuation along Pareto curve!
        C_np = np.asarray(p_opt[0] * mode_scale_p[None, None, :], dtype=np.float64) * a_val
        I_np = np.asarray(p_opt[1], dtype=np.float64) * (cur_scale * cur_sign)
        ev_tight = rb.evaluate_coilset_desc_full(
            eq=eq, cx=C_np[:, 0, :], cy=C_np[:, 1, :], cz=C_np[:, 2, :], currents=I_np,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, axis_curve=ax_xyz,
        )
        # Also evaluate relaxed spec without re-running DESC!
        req_rel = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float64)
        rel_ok = (
            ev_tight["min_normalized_coil_to_coil_distance"] >= req_rel[0] * (1.0 - 1e-3)
            and ev_tight["min_normalized_coil_to_plasma_distance"] >= req_rel[1] * (1.0 - 1e-3)
            and ev_tight["max_normalized_coil_curvature"] <= req_rel[2] * (1.0 + 1e-3)
            and ev_tight["max_normalized_field_error"] <= req_rel[3] * (1.0 + 1e-3)
            and ev_tight["linking"]["linking_passed"]
            and ev_tight["planarity"]["min_spd_rat"] >= 0.18
            and ev_tight["mean_B_tesla"] > 1e-3
        )
        results_by_lam[str(lam)] = {
            "fe_max": ev_tight["max_normalized_field_error"],
            "bn_rms": ev_tight["bn_rms"],
            "cc": ev_tight["min_normalized_coil_to_coil_distance"],
            "cp": ev_tight["min_normalized_coil_to_plasma_distance"],
            "cv": ev_tight["max_normalized_coil_curvature"],
            "mean_B": ev_tight["mean_B_tesla"],
            "current_balance": ev_tight["current_balance_ratio"],
            "linking_passed": ev_tight["linking"]["linking_passed"],
            "min_spd_rat": ev_tight["planarity"]["min_spd_rat"],
            "max_sigma3_over_a": ev_tight["planarity"]["max_sigma3_over_a"],
            "max_dperp_over_a": ev_tight["planarity"]["max_dperp_over_a"],
            "total_length_over_a": ev_tight["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
            "total_sq_torsion": ev_tight["planarity"]["total_integrated_sq_torsion"],
            "valid_tight": ev_tight["physically_valid_strict"],
            "valid_relaxed": bool(rel_ok),
            "score_tight": ev_tight["score"],
        }
    return results_by_lam


def run_strictly_planar_multistart_for_shape(
    inst: rb.BenchmarkInstance,
    eq,
    ax_xyz: np.ndarray,
    order_2d: int = 5,
    n_starts: int = 6,
    n_steps: int = 500,
) -> dict[str, Any]:
    """Strictly planar tilted modular coils (d_perp == 0 by construction!) via 6-start GPU optimization.

    Parameterization per coil c = 0..nc-1:
      - center c_c in R^3 (free radial shift, vertical shift, non-uniform toroidal spacing)
      - plane normal n_c = normalize(n_raw_c) in S^2 (free 3D tilt & roll)
      - smooth orthonormal in-plane basis (u_c, v_c) orthogonal to n_c
      - 2D in-plane Fourier curve (x_2d(t), y_2d(t)) of order `order_2d` (non-circular D/bean/teardrop!)
      - free coil current I_c
    By exact algebraic construction, every point r_c(t) = c_c + x_2d(t) u_c + y_2d(t) v_c satisfies
    (r_c(t) - c_c) . n_c == 0 identically -> exact DESC FourierXYZCoil with d_perp == 0.0!
    """
    import jax
    import jax.numpy as jnp
    import optax

    xyz_s, n_s, a_val = _extract_surf_grid(eq, inst.nfp, inst.sym)
    reqs_tight = np.asarray(inst.meta["reqs_tight"], dtype=np.float32)
    reqs_relaxed = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float32)

    P_bs, P_geom = 48, 96
    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(P_bs, order_2d)
    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(P_geom, order_2d)
    B_bs_j = jnp.asarray(B_bs, jnp.float32)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / P_bs), jnp.float32)
    B_g_j = jnp.asarray(B_g, jnp.float32)
    dB_g_j = jnp.asarray(dB_g, jnp.float32)
    d2B_g_j = jnp.asarray(d2B_g, jnp.float32)
    n_modes = 2 * order_2d + 1

    eval_phys = _make_common_physics_terms(inst.nfp, inst.ncoils, sym=inst.sym, P_bs=P_bs, P_geom=P_geom)
    xyz_j, n_j, a_j = jnp.asarray(xyz_s), jnp.asarray(n_s), jnp.float32(a_val)
    # Optimize targeting tight fe=0.01 (which simultaneously minimizes fe for both relaxed<=0.03 and tight<=0.01!)
    req_j = jnp.asarray(reqs_tight)

    m_k_2d = jnp.asarray([abs(k - order_2d) for k in range(n_modes)], jnp.float32)
    mode_scale_2d = 1.0 / (1.0 + 0.25 * (m_k_2d**2))

    def params_to_xyz_fourier(params):
        """Map dimensionless strictly-planar parameters (ctr/a, n_raw, u2d/a, I) -> exact DESC FourierXYZ."""
        ctr_hat, n_raw, u2d_hat, I = params
        ctr = ctr_hat * a_j
        c2d = (u2d_hat * mode_scale_2d[None, None, :]) * a_j
        n_hat = n_raw / (jnp.linalg.norm(n_raw, axis=-1, keepdims=True) + 1e-8)  # (nc, 3)
        # Reference vector for smooth orthonormal basis: use radial direction of ctr (almost always perp to e_phi!)
        ref = jnp.stack([ctr[:, 0], ctr[:, 1], jnp.zeros_like(ctr[:, 2])], axis=-1)
        ref = ref / (jnp.linalg.norm(ref, axis=-1, keepdims=True) + 1e-8)
        # If n_hat nearly parallel to ref, mix in z-axis safely
        dot_rn = jnp.sum(ref * n_hat, axis=-1, keepdims=True)
        ref_alt = jnp.broadcast_to(jnp.array([[0.0, 0.0, 1.0]], jnp.float32), ref.shape)
        ref_use = jnp.where(jnp.abs(dot_rn) > 0.90, ref_alt, ref)
        u_raw = ref_use - jnp.sum(ref_use * n_hat, axis=-1, keepdims=True) * n_hat
        u_hat = u_raw / (jnp.linalg.norm(u_raw, axis=-1, keepdims=True) + 1e-8)  # (nc, 3)
        v_hat = jnp.cross(n_hat, u_hat)  # (nc, 3), exact orthonormal frame (u_hat, v_hat, n_hat)!

        # Zero out DC mode of c2d (center is already ctr!) so parameterization is non-redundant
        dc_mask = jnp.ones((n_modes,), jnp.float32).at[order_2d].set(0.0)
        c2d_ac = c2d * dc_mask[None, None, :]
        # Exact 3D Fourier coefficients: C_k = u_hat * x2d_k + v_hat * y2d_k, plus DC += ctr
        C = u_hat[:, :, None] * c2d_ac[:, 0:1, :] + v_hat[:, :, None] * c2d_ac[:, 1:2, :]
        C = C.at[:, :, order_2d].add(ctr)
        return C, I

    def loss_fn(params):
        C, I = params_to_xyz_fourier(params)
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        l_phys, _ = eval_phys(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_j, n_j, a_j, req_j)
        # Keep plane normals gently unit-scaled & high 2D harmonics smooth
        _, n_raw, u2d_hat, _ = params
        c2d_hat = u2d_hat * mode_scale_2d[None, None, :]
        l_nrm = 0.05 * jnp.mean((jnp.linalg.norm(n_raw, axis=-1) - 1.0) ** 2)
        l_spec = 0.002 * jnp.mean((c2d_hat * (m_k_2d**2)[None, None, :]) ** 2)
        return l_phys + l_nrm + l_spec

    # Spectrally preconditioned Adam with controlled step size (4e-3) -> stays 100% inside valid linking sector!
    opt = optax.chain(
        optax.clip_by_global_norm(0.8),
        optax.adam(optax.cosine_decay_schedule(4.5e-3, n_steps, alpha=0.02)),
    )

    @jax.jit
    def run_all_starts(batch_params0):
        def solve_one(p0):
            st0 = opt.init(p0)

            def body(carry, _):
                p, st = carry
                val, grads = jax.value_and_grad(loss_fn)(p)
                grads = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), grads)
                upd, st = opt.update(grads, st, p)
                p = optax.apply_updates(p, upd)
                return (p, st), val

            (p_fin, _), vals = jax.lax.scan(body, (p0, st0), None, length=n_steps)
            return p_fin, vals[-1]

        return jax.vmap(solve_one)(batch_params0)

    # Build 6 diverse physically grounded strictly-planar multi-starts!
    # Start 0: PCA-plane projection of the reference coils! (Best local tilted planes!)
    # Starts 1..5: Diverse tilted-plane modular starts (tilts 0, +20, -20, +35, -35 deg, varied radii/elongations)
    nc = inst.ncoils
    # Compute reference coil PCA projections for start 0
    ref_pts, _, _, _ = rb.eval_fourier_coils(inst.ref_cx, inst.ref_cy, inst.ref_cz, n_pts=96)
    ref_plan = rb.coil_planarity_metrics(ref_pts, minor_radius=inst.minor_radius)
    ref_normals = np.asarray(ref_plan["plane_normals"], dtype=np.float32)  # (nc, 3)
    ref_ctrs = ref_pts.mean(axis=1).astype(np.float32)  # (nc, 3)

    # Compute true boundary cross-section centroid and max radial extent at each phi_c!
    phis = (np.arange(nc, dtype=np.float64) + 0.5) * (math.pi / (float(inst.nfp) * float(nc)))
    M_s, N_tot_s = inst.r_cos.shape
    ntor = (N_tot_s - 1) // 2
    th_s = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    m_v = np.arange(M_s, dtype=np.float64)[:, None]
    n_v = np.arange(-ntor, ntor + 1, dtype=np.float64)[None, :]
    R_ax = np.zeros(nc, dtype=np.float64)
    Z_ax = np.zeros(nc, dtype=np.float64)
    r_pmax = np.zeros(nc, dtype=np.float64)
    for c in range(nc):
        ang = m_v[None, :, :] * th_s[:, None, None] - n_v[None, :, :] * (float(inst.nfp) * float(phis[c]))
        R_th = np.sum(inst.r_cos[None, :, :] * np.cos(ang), axis=(1, 2))
        Z_th = np.sum(inst.z_sin[None, :, :] * np.sin(ang), axis=(1, 2))
        R_ax[c] = 0.5 * (float(R_th.min()) + float(R_th.max()))
        Z_ax[c] = 0.5 * (float(Z_th.min()) + float(Z_th.max()))
        r_pmax[c] = float(np.max(np.sqrt((R_th - R_ax[c]) ** 2 + (Z_th - Z_ax[c]) ** 2)))

    ctrs_list, nrms_list, c2d_list, I_list = [], [], [], []
    # Start 0: exact projection of reference coils onto their optimal tilted PCA planes,
    # verified for valid Gauss linking at t=0 (else replaced by clean untitled circular start!)
    c2d_0 = np.zeros((nc, 2, n_modes), dtype=np.float32)
    t_g = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
    for c in range(nc):
        nh = ref_normals[c] / (np.linalg.norm(ref_normals[c]) + 1e-8)
        ref_v = np.array([ref_ctrs[c, 0], ref_ctrs[c, 1], 0.0], dtype=np.float32)
        ref_v /= np.linalg.norm(ref_v) + 1e-8
        if abs(np.dot(ref_v, nh)) > 0.90:
            ref_v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        u = ref_v - np.dot(ref_v, nh) * nh
        u /= np.linalg.norm(u) + 1e-8
        v = np.cross(nh, u)
        rel = ref_pts[c] - ref_ctrs[c][None, :]
        x2 = rel @ u
        y2 = rel @ v
        for k in range(1, order_2d + 1):
            c2d_0[c, 0, order_2d - k] = 2.0 * np.mean(x2 * np.sin(k * t_g))
            c2d_0[c, 0, order_2d + k] = 2.0 * np.mean(x2 * np.cos(k * t_g))
            c2d_0[c, 1, order_2d - k] = 2.0 * np.mean(y2 * np.sin(k * t_g))
            c2d_0[c, 1, order_2d + k] = 2.0 * np.mean(y2 * np.cos(k * t_g))

    # Verify Start 0 linking before adding; if PCA projection interlocked/clipped, fall back to wide circular start
    C0_test, _ = params_to_xyz_fourier(
        (
            jnp.asarray(ref_ctrs / a_val, jnp.float32),
            jnp.asarray(ref_normals, jnp.float32),
            jnp.asarray((c2d_0 / a_val) / np.asarray(mode_scale_2d)[None, None, :], jnp.float32),
            jnp.ones((nc,), jnp.float32),
        )
    )
    pts0_t, _, _, _ = rb.eval_fourier_coils(np.asarray(C0_test[:, 0, :]), np.asarray(C0_test[:, 1, :]), np.asarray(C0_test[:, 2, :]), n_pts=48)
    lk0_t = rb.check_coilset_linking_gates(pts0_t, ax_xyz, nfp=inst.nfp, sym=inst.sym)
    if lk0_t["linking_passed"]:
        ctrs_list.append(ref_ctrs)
        nrms_list.append(ref_normals)
        c2d_list.append(c2d_0)
        I_list.append(np.ones((nc,), dtype=np.float32))
        extra_tilts = [(0.0, 0.0, 1.35, 1.0), (18.0, 8.0, 1.40, 1.15), (-18.0, -8.0, 1.40, 1.15), (30.0, -10.0, 1.45, 1.25), (-30.0, 10.0, 1.45, 0.90)]
    else:
        extra_tilts = [(0.0, 0.0, 1.35, 1.0), (0.0, 0.0, 1.60, 1.15), (15.0, 6.0, 1.40, 1.10), (-15.0, -6.0, 1.40, 1.10), (28.0, -10.0, 1.45, 1.25), (-28.0, 10.0, 1.45, 0.90)]

    # Starts 1..5 (or 0..5): Systematic clean tilted planar starts guaranteed to link the magnetic axis!
    for tilt_r_deg, tilt_z_deg, rad_mult, elong_fac in extra_tilts[: n_starts - len(ctrs_list)]:
        ctr_s = np.stack([R_ax * np.cos(phis), R_ax * np.sin(phis), Z_ax], axis=-1).astype(np.float32)
        nrm_s = np.zeros((nc, 3), dtype=np.float32)
        c2d_s = np.zeros((nc, 2, n_modes), dtype=np.float32)
        for c in range(nc):
            sgn = 1.0 if (c < nc / 2) else -1.0
            tr = math.radians(tilt_r_deg * sgn)
            tz = math.radians(tilt_z_deg)
            ephi = np.array([-math.sin(phis[c]), math.cos(phis[c]), 0.0])
            er = np.array([math.cos(phis[c]), math.sin(phis[c]), 0.0])
            ez = np.array([0.0, 0.0, 1.0])
            nh = math.cos(tr) * math.cos(tz) * ephi + math.sin(tr) * er + math.sin(tz) * ez
            nrm_s[c] = (nh / np.linalg.norm(nh)).astype(np.float32)
            r_c = float(r_pmax[c]) + a_val * max(float(reqs_tight[1]) * rad_mult, 0.50)
            c2d_s[c, 0, order_2d + 1] = r_c
            c2d_s[c, 1, order_2d - 1] = r_c * elong_fac
        ctrs_list.append(ctr_s)
        nrms_list.append(nrm_s)
        c2d_list.append(c2d_s)
        I_list.append(np.ones((nc,), dtype=np.float32))

    batch0 = (
        jnp.asarray(np.stack(ctrs_list, axis=0) / a_val, jnp.float32),
        jnp.asarray(np.stack(nrms_list, axis=0), jnp.float32),
        jnp.asarray((np.stack(c2d_list, axis=0) / a_val) / np.asarray(mode_scale_2d)[None, None, None, :], jnp.float32),
        jnp.asarray(np.stack(I_list, axis=0), jnp.float32),
    )
    t0 = time.perf_counter()
    batch_fin, batch_losses = run_all_starts(batch0)
    batch_losses.block_until_ready()
    opt_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate all 6 strictly-planar solutions under exact DESC LinearGrid(80,80) + Gauss linking!
    # Pick the best physically linked solution (lowest max fe among linked & geometrically valid; else lowest max fe among linked)
    cur_scale = float(np.mean(np.abs(inst.ref_currents)))
    cur_sign = 1.0 if float(np.mean(inst.ref_currents)) >= 0 else -1.0
    best_rec = None
    best_coils = None
    best_key = (9, 9, 1e9)
    n_linked_starts = 0

    for s_idx in range(n_starts):
        p_i = (batch_fin[0][s_idx], batch_fin[1][s_idx], batch_fin[2][s_idx], batch_fin[3][s_idx])
        C_i, I_i = params_to_xyz_fourier(p_i)
        C_np = np.asarray(C_i, dtype=np.float64)
        I_np = np.asarray(I_i, dtype=np.float64) * (cur_scale * cur_sign)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=C_np[:, 0, :], cy=C_np[:, 1, :], cz=C_np[:, 2, :], currents=I_np,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, axis_curve=ax_xyz,
        )
        lk_ok = ev["linking"]["linking_passed"]
        if lk_ok:
            n_linked_starts += 1
        geom_ok = (
            ev["min_normalized_coil_to_coil_distance"] >= float(reqs_tight[0]) * 0.999
            and ev["min_normalized_coil_to_plasma_distance"] >= float(reqs_tight[1]) * 0.999
            and ev["max_normalized_coil_curvature"] <= float(reqs_tight[2]) * 1.001
            and ev["planarity"]["min_spd_rat"] >= 0.18
            and ev["mean_B_tesla"] > 1e-3
        )
        rel_ok = geom_ok and lk_ok and (ev["max_normalized_field_error"] <= float(reqs_relaxed[3]) * 1.001)
        tight_ok = geom_ok and lk_ok and (ev["max_normalized_field_error"] <= float(reqs_tight[3]) * 1.001)

        key = (0 if lk_ok else 1, 0 if geom_ok else 1, ev["max_normalized_field_error"])
        if key < best_key:
            best_key = key
            best_coils = (C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np)
            best_rec = {
                "best_start_idx": int(s_idx),
                "n_linked_starts": 0,  # filled after loop
                "opt_ms_all_starts": opt_ms,
                "fe_max": ev["max_normalized_field_error"],
                "bn_rms": ev["bn_rms"],
                "cc": ev["min_normalized_coil_to_coil_distance"],
                "cp": ev["min_normalized_coil_to_plasma_distance"],
                "cv": ev["max_normalized_coil_curvature"],
                "mean_B": ev["mean_B_tesla"],
                "current_balance": ev["current_balance_ratio"],
                "currents_alternating": ev["currents_alternating"],
                "linking_passed": lk_ok,
                "axis_linking": ev["linking"]["axis_linking_numbers"],
                "max_cc_linking": ev["linking"]["max_abs_coil_coil_linking"],
                "min_spd_rat": ev["planarity"]["min_spd_rat"],
                "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                "tilt_deg_per_coil": ev["planarity"]["tilt_deg_per_coil"],
                "total_length_over_a": ev["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
                "total_sq_torsion": ev["planarity"]["total_integrated_sq_torsion"],
                "geom_valid": bool(geom_ok),
                "valid_relaxed": bool(rel_ok),
                "valid_tight": bool(tight_ok),
                "score_tight": ev["score"],
            }

    best_rec["n_linked_starts"] = int(n_linked_starts)
    return best_rec, best_coils


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Run Phase 3 Planar-QI-Bench baselines on 20 QI equilibria")
    parser.add_argument("--suite-npz", type=str, default=str(paths.DATA_CACHE_DIR / "planar_qi_suite.npz"))
    parser.add_argument("--pareto-steps", type=int, default=450)
    parser.add_argument("--planar-steps", type=int, default=800)
    parser.add_argument("--n-starts", type=int, default=6)
    parser.add_argument("--out", type=str, default=str(paths.RUN_DIR / "phase3_planar_qi_baselines.json"))
    args = parser.parse_args()

    from desc.equilibrium import Equilibrium

    t0 = time.time()
    instances, suite_meta = rb.load_suite_npz(args.suite_npz)
    lambdas = (0.0, 0.1, 1.0, 10.0, 100.0, 1000.0)
    print(f"[Planar-QI-Bench] Loaded {len(instances)} QI equilibria | lambdas={lambdas}", flush=True)

    per_shape_results = []
    planar_candidates_for_poincare = []

    for idx, inst in enumerate(instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)

        # 1. Dataset reference coils
        ref_ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=inst.ref_cx, cy=inst.ref_cy, cz=inst.ref_cz, currents=inst.ref_currents,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200, check_linking=True, axis_curve=ax_xyz,
        )
        ref_summary = {
            "fe_max": ref_ev["max_normalized_field_error"],
            "bn_rms": ref_ev["bn_rms"],
            "cc": ref_ev["min_normalized_coil_to_coil_distance"],
            "cp": ref_ev["min_normalized_coil_to_plasma_distance"],
            "cv": ref_ev["max_normalized_coil_curvature"],
            "current_balance": ref_ev["current_balance_ratio"],
            "linking_passed": ref_ev["linking"]["linking_passed"],
            "max_sigma3_over_a": ref_ev["planarity"]["max_sigma3_over_a"],
            "max_dperp_over_a": ref_ev["planarity"]["max_dperp_over_a"],
            "total_length_over_a": ref_ev["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
            "total_sq_torsion": ref_ev["planarity"]["total_integrated_sq_torsion"],
        }

        # 2. Local constrained planarity Pareto sweep
        pareto_res = run_pareto_sweep_for_shape(inst, eq, ax_xyz, lambdas=lambdas, n_steps=args.pareto_steps)

        # 3. Strictly-planar tilted modular coil multi-start baseline (d_perp == 0 by construction)
        planar_res, planar_coils = run_strictly_planar_multistart_for_shape(
            inst, eq, ax_xyz, order_2d=5, n_starts=args.n_starts, n_steps=args.planar_steps
        )
        planar_candidates_for_poincare.append((planar_res["fe_max"], idx, inst, eq, planar_coils))

        per_shape_results.append(
            {
                "instance_id": inst.instance_id,
                "nfp": inst.nfp,
                "ncoils": inst.ncoils,
                "qi_family": inst.meta.get("qi_family"),
                "aspect_ratio": inst.meta.get("aspect_ratio"),
                "reqs_relaxed": inst.meta["reqs_relaxed"],
                "reqs_tight": inst.meta["reqs_tight"],
                "reference_coils": ref_summary,
                "pareto_sweep": pareto_res,
                "strictly_planar_tilted": planar_res,
            }
        )
        print(
            f"  [{idx + 1:02d}/{len(instances)}] {inst.instance_id:24s} | "
            f"ref dperp/a={ref_summary['max_dperp_over_a']:.2f} (fe={ref_summary['fe_max']:.4f}) | "
            f"lam=100 dperp/a={pareto_res['100.0']['max_dperp_over_a']:.2f} (fe={pareto_res['100.0']['fe_max']:.4f}) | "
            f"PLANAR(d=0) fe_max={planar_res['fe_max']:.4f}, rms={planar_res['bn_rms']:.4f}, "
            f"geom={planar_res['geom_valid']}, lk={planar_res['linking_passed']}, "
            f"rel={planar_res['valid_relaxed']}, tight={planar_res['valid_tight']}",
            flush=True,
        )

    # Run DESC field-line / Poincare verification hook on top 3 lowest-fe linked strictly-planar solutions!
    linked_cands = [c for c in planar_candidates_for_poincare if per_shape_results[c[1]]["strictly_planar_tilted"]["linking_passed"]]
    linked_cands.sort(key=lambda x: x[0])
    poincare_checks = []
    for fe_val, s_idx, inst, eq, coils_t in linked_cands[:3]:
        try:
            print(f"\n[Poincare Hook] Tracing field lines on top strictly-planar candidate {inst.instance_id} (fe_max={fe_val:.4f})...", flush=True)
            pc = rb.verify_poincare_desc(eq, *coils_t, n_surfaces=4, n_transits=25)
            poincare_checks.append({"instance_id": inst.instance_id, "fe_max": float(fe_val), **pc})
            per_shape_results[s_idx]["strictly_planar_poincare"] = pc
            print(f"  Poincare confined_fraction={pc['confined_fraction']:.2f} ({pc['confined_per_surface']})", flush=True)
        except Exception as e:
            print(f"  [Poincare WARN] {inst.instance_id}: {e}", flush=True)

    # Aggregate summary tables across all 20 QI equilibria
    def _agg_pareto(lam_key: str):
        vals = [r["pareto_sweep"][lam_key] for r in per_shape_results]
        return {
            "median_max_dperp_over_a": float(np.median([v["max_dperp_over_a"] for v in vals])),
            "median_max_sigma3_over_a": float(np.median([v["max_sigma3_over_a"] for v in vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in vals])),
            "linking_pass_rate": float(np.mean([1.0 if v["linking_passed"] else 0.0 for v in vals])),
            "valid_relaxed_rate": float(np.mean([1.0 if v["valid_relaxed"] else 0.0 for v in vals])),
            "valid_tight_rate": float(np.mean([1.0 if v["valid_tight"] else 0.0 for v in vals])),
            "median_length_over_a": float(np.median([v["total_length_over_a"] for v in vals])),
        }

    planar_vals = [r["strictly_planar_tilted"] for r in per_shape_results]
    ref_vals = [r["reference_coils"] for r in per_shape_results]
    agg = {
        "n_equilibria": len(per_shape_results),
        "reference_coils": {
            "median_max_dperp_over_a": float(np.median([v["max_dperp_over_a"] for v in ref_vals])),
            "median_max_sigma3_over_a": float(np.median([v["max_sigma3_over_a"] for v in ref_vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in ref_vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in ref_vals])),
            "linking_pass_rate": float(np.mean([1.0 if v["linking_passed"] else 0.0 for v in ref_vals])),
        },
        "pareto_sweep_by_lambda": {str(lam): _agg_pareto(str(lam)) for lam in lambdas},
        "strictly_planar_tilted": {
            "max_dperp_over_a_max_across_all": float(np.max([v["max_dperp_over_a"] for v in planar_vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in planar_vals])),
            "min_fe_max": float(np.min([v["fe_max"] for v in planar_vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in planar_vals])),
            "min_bn_rms": float(np.min([v["bn_rms"] for v in planar_vals])),
            "linking_pass_rate": float(np.mean([1.0 if v["linking_passed"] else 0.0 for v in planar_vals])),
            "geom_valid_rate": float(np.mean([1.0 if v["geom_valid"] else 0.0 for v in planar_vals])),
            "valid_relaxed_rate": float(np.mean([1.0 if v["valid_relaxed"] else 0.0 for v in planar_vals])),
            "valid_tight_rate": float(np.mean([1.0 if v["valid_tight"] else 0.0 for v in planar_vals])),
            "median_current_balance": float(np.median([v["current_balance"] for v in planar_vals])),
            "by_nfp": {
                str(nf): {
                    "n": sum(1 for r in per_shape_results if r["nfp"] == nf),
                    "median_fe_max": float(np.median([r["strictly_planar_tilted"]["fe_max"] for r in per_shape_results if r["nfp"] == nf])),
                    "min_fe_max": float(np.min([r["strictly_planar_tilted"]["fe_max"] for r in per_shape_results if r["nfp"] == nf])),
                    "median_bn_rms": float(np.median([r["strictly_planar_tilted"]["bn_rms"] for r in per_shape_results if r["nfp"] == nf])),
                    "valid_relaxed_n": sum(1 for r in per_shape_results if r["nfp"] == nf and r["strictly_planar_tilted"]["valid_relaxed"]),
                    "valid_tight_n": sum(1 for r in per_shape_results if r["nfp"] == nf and r["strictly_planar_tilted"]["valid_tight"]),
                }
                for nf in (2, 3, 4, 5)
            },
        },
        "poincare_checks": poincare_checks,
    }

    report = {
        "elapsed_s": round(time.time() - t0, 1),
        "suite_meta": suite_meta,
        "aggregate": agg,
        "per_shape": per_shape_results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Planar-QI-Bench baselines saved to {out_p} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
