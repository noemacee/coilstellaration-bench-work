#!/usr/bin/env python3
"""Phase 3 Planar-QI-Bench v1.1 Baselines: Track 4A (Fixed-Boundary Unlocked DoFs) & Track 4B (Free-Boundary QI Oracle).

Evaluates comprehensive, unbiased baselines across all 20 high-quality QI equilibria (`planar_qi_suite.npz` v1.1,
W7-X + 19 lowest-QI-error holdout shapes with 100% ref_fe < 0.01) under universal reactor engineering clearance floors
(`cc >= 0.25 a`, `cp >= 0.50 a`, `cv <= 5.0`) and ALL 7 v1.1 physical validity gates:
  - Exact Gauss linking against guaranteed strictly-interior axis (|Lk_ax|==1, Lk_ij==0)
  - Coil-outside-plasma winding-number gate (0 coil points inside plasma)
  - Exact segment-to-segment no-self-intersection gate
  - Anti-cusp speed ratio (min_spd_rat >= 0.18), non-degenerate |B|, current balance & length bounds

Track 4A (Fixed-Boundary Baselines):
  1. dataset_reference             — 3D non-planar reference coils (100% verified ref_fe < 0.01)
  2. constrained_pareto            — GPU Adam + L-BFGS-B polish sweeping lambda_plane in {0, 10, 100, 300, 1000}
  3. strictly_planar_fixed_nc_codir — Strictly planar (d_perp==0, order_2d=6, 6 multi-starts, Adam + L-BFGS-B), co-directional I
  4. strictly_planar_fixed_nc_freeI — Strictly planar (d_perp==0, order_2d=6, 6 multi-starts, Adam + L-BFGS-B), UNCONSTRAINED current signs!
  5. strictly_planar_unlocked_nc8  — Unlocked coil count (nc=8 planar modular coils/hp, still |Lk|==1!) on 8-shape stratified subset
  6. strictly_planar_plus_2pf      — Planar modular coils + 2 global axisymmetric horizontal PF rings on same 8-shape subset

Track 4B (True Physics Oracle — Free-Boundary QI + 150-Transit True-Axis Poincare):
  - Runs 150-field-period true-axis Poincare tracing AND fits the free-boundary vacuum surface `S_free`
    scored by Proxima's official `constellaration.forward_model` (VMEC++ + Boozer + QI residual) on
    top strictly-planar & quasi-planar candidates (W7-X, best Stellaris-like nfp=4, lowest-fe overall).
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
    a = abs(float(np.asarray(eq.compute("a")["a"])))
    return xyz, nrm, a


def _make_common_physics_terms(
    nfp: int,
    ncoils: int,
    sym: bool = True,
    P_bs: int = 48,
    P_geom: int = 96,
    allow_alternating_currents: bool = False,
):
    """Differentiable Biot-Savart + impenetrable cc/cp/cv/anti-cusp/current-balance physics loss in JAX."""
    import jax
    import jax.numpy as jnp

    R_sym_np, s_sym_np = _make_sym_mats(nfp, sym)
    R_sym = jnp.asarray(R_sym_np, jnp.float32)
    s_sym = jnp.asarray(s_sym_np, jnp.float32)
    S_tot = R_sym.shape[0]

    def eval_physics(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_s, n_s, a_val, reqs, extra_B=None):
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs).reshape(-1, 3)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        I_all = (s_sym[:, None] * I[None, :])[:, :, None, None]
        Idl_all = (dl_all * I_all).reshape(-1, 3)

        def _B_chunk(xs_c):
            diff = xs_c[:, None, :] - r_all[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
            return jnp.sum(jnp.cross(Idl_all[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B = jax.lax.map(_B_chunk, xyz_s.reshape(8, -1, 3)).reshape(-1, 3)
        if extra_B is not None:
            B = B + extra_B
        B_mag = jnp.sqrt(jnp.sum(B * B, axis=-1) + 1e-12)
        bn = jnp.abs(jnp.sum(B * n_s, axis=-1)) / B_mag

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

        # Curvature & strong anti-cusp
        spd = jnp.sqrt(jnp.sum(d1_g * d1_g, axis=-1) + (1e-4 * a_val) ** 2)
        spd_safe = jnp.maximum(spd, 0.08 * a_val)
        kappa_a = jnp.sqrt(jnp.sum(jnp.cross(d1_g, d2_g) ** 2, axis=-1) + (1e-5 * a_val * a_val) ** 2) / (spd_safe**3) * a_val
        loss_cv = 30.0 * jnp.sum((jnp.maximum(kappa_a - 0.92 * reqs[2], 0.0) / jnp.maximum(reqs[2], 0.5)) ** 2)
        spd_mean = jnp.mean(spd, axis=-1, keepdims=True)
        spd_rat = spd / (spd_mean + 1e-6)
        loss_cusp = 300.0 * jnp.sum(jnp.maximum(0.55 - spd_rat, 0.0) ** 2) + 8.0 * jnp.mean((spd_rat - 1.0) ** 2)

        # Impenetrable 3-half-period coil-to-plasma wall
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

        # Impenetrable coil-to-coil wall
        p_all = jnp.einsum("sij,cpj->scpi", R_sym, p_g).reshape(S_tot * ncoils, P_geom, 3)
        cc_pen = jnp.float32(0.0)
        for ci in range(ncoils):
            other_idx = jnp.asarray([j for j in range(S_tot * ncoils) if j != ci], dtype=jnp.int32)
            others = p_all[other_idx].reshape(-1, 3)
            d2_i = jnp.sum((p_g[ci][:, None, :] - others[None, :, :]) ** 2, axis=-1)
            d_cc_i = jnp.sqrt(jnp.min(d2_i, axis=-1) + (1e-4 * a_val) ** 2) / a_val
            cc_pen = cc_pen + (
                800.0 * jnp.sum((jnp.maximum(1.06 * reqs[0] - d_cc_i, 0.0) / jnp.maximum(reqs[0], 0.1)) ** 2)
                + 60.0 * jnp.sum(jnp.maximum(0.22 / jnp.maximum(d_cc_i, 0.03) - 1.0, 0.0) ** 4)
            )
        loss_cc = cc_pen

        # Current gauge & balance guard
        mean_abs_I = jnp.mean(jnp.abs(I)) + 1e-6
        if allow_alternating_currents:
            # Allow unconstrained signs & amplitudes up to I_bal <= 4.5 while preventing zero net toroidal field!
            loss_cur = (
                2.0 * (mean_abs_I - 1.0) ** 2
                + 5.0 * jnp.mean(jnp.maximum(jnp.abs(I) / mean_abs_I - 4.5, 0.0) ** 2)
                + 5.0 * jnp.maximum(0.20 - jnp.abs(jnp.mean(I)) / mean_abs_I, 0.0) ** 2
            )
        else:
            loss_cur = (
                1.0 * (jnp.mean(I) - 1.0) ** 2
                + 5.0 * jnp.mean(jnp.maximum(jnp.abs(I) / mean_abs_I - 2.5, 0.0) ** 2)
                + 5.0 * jnp.mean(jnp.maximum(0.25 - I / mean_abs_I, 0.0) ** 2)
            )

        clen_a = jnp.sum(spd, axis=-1) * (2.0 * math.pi / P_geom) / a_val
        loss_len = 0.0005 * jnp.mean(clen_a**2) + 10.0 * jnp.mean(jnp.maximum(clen_a - 65.0, 0.0) ** 2)

        # Differentiable Hellmann-Feynman arclength-weighted 3D PCA non-planarity (sigma3 / a)^2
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


def _lbfgs_polish_pytree(loss_fn, params_init, maxiter: int = 120):
    """Exact scipy L-BFGS-B polish atop a JAX pytree (far tighter convergence than first-order Adam alone!)."""
    import jax
    import jax.numpy as jnp
    from scipy.optimize import minimize

    leaves, treedef = jax.tree_util.tree_flatten(params_init)
    shapes = [x.shape for x in leaves]
    sizes = [int(np.prod(s)) for s in shapes]
    offsets = np.cumsum([0] + sizes)

    def pack(pytree):
        ls, _ = jax.tree_util.tree_flatten(pytree)
        return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in ls])

    def unpack_jnp(vec):
        parts = [jnp.asarray(vec[offsets[i] : offsets[i + 1]].reshape(shapes[i]), jnp.float32) for i in range(len(shapes))]
        return jax.tree_util.tree_unflatten(treedef, parts)

    val_and_grad = jax.jit(jax.value_and_grad(loss_fn))

    def fun(vec):
        p = unpack_jnp(vec)
        v, g = val_and_grad(p)
        vf = float(v)
        g_vec = pack(g)
        if not (np.isfinite(vf) and np.all(np.isfinite(g_vec))):
            return 1e12, np.zeros_like(vec)
        return vf, g_vec

    x0 = pack(params_init)
    res = minimize(fun, x0, jac=True, method="L-BFGS-B", options={"maxiter": int(maxiter), "maxcor": 20})
    return unpack_jnp(res.x)


def run_pareto_sweep_for_shape(
    inst: rb.BenchmarkInstance,
    eq,
    ax_xyz: np.ndarray,
    lambdas: tuple[float, ...] = (0.0, 10.0, 100.0, 300.0, 1000.0),
    n_steps: int = 400,
    lbfgs_iters: int = 120,
) -> tuple[dict[str, Any], dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]:
    """Sweep planarity penalty lambda_plane with universal clearance floors + Adam + L-BFGS-B polish."""
    import jax
    import jax.numpy as jnp
    import optax

    xyz_s, n_s, a_val = _extract_surf_grid(eq, inst.nfp, inst.sym)
    reqs = np.asarray(inst.meta["reqs_tight"], dtype=np.float32)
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

    C_init = np.zeros((inst.ncoils, 3, n_modes), dtype=np.float32)
    ref_ord = (inst.ref_cx.shape[-1] - 1) // 2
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
        C = (U_hat * mode_scale_p[None, None, :]) * a_j
        r_bs = jnp.einsum("cdk,pk->cpd", C, B_bs_j)
        dl_bs = jnp.einsum("cdk,pk->cpd", C, dB_bs_dt_j)
        p_g = jnp.einsum("cdk,pk->cpd", C, B_g_j)
        d1_g = jnp.einsum("cdk,pk->cpd", C, dB_g_j)
        d2_g = jnp.einsum("cdk,pk->cpd", C, d2B_g_j)
        l_phys, l_plane = eval_phys(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_j, n_j, a_j, req_j)
        return l_phys + lam_p * l_plane

    opt = optax.chain(optax.clip_by_global_norm(0.8), optax.adam(optax.cosine_decay_schedule(4.5e-3, n_steps, alpha=0.04)))

    @jax.jit
    def solve_adam(params0, lam_p):
        opt_state = opt.init(params0)

        def body(carry, _):
            p, st = carry
            val, grads = jax.value_and_grad(loss_fn)(p, lam_p)
            grads = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), grads)
            upd, st = opt.update(grads, st, p)
            return (optax.apply_updates(p, upd), st), val

        (p_fin, _), vals = jax.lax.scan(body, (params0, opt_state), None, length=n_steps)
        return p_fin, vals[-1]

    results_by_lam: dict[str, Any] = {}
    coils_by_lam: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    params_curr = (jnp.asarray((C_init / a_val) / np.asarray(mode_scale_p)[None, None, :], jnp.float32), jnp.asarray(I_init))
    for lam in lambdas:
        p_adam, _ = solve_adam(params_curr, jnp.float32(lam))
        p_opt = _lbfgs_polish_pytree(lambda p, lp=jnp.float32(lam): loss_fn(p, lp), p_adam, maxiter=lbfgs_iters)
        params_curr = p_opt
        C_np = np.asarray(p_opt[0] * mode_scale_p[None, None, :], dtype=np.float64) * a_val
        I_np = np.asarray(p_opt[1], dtype=np.float64) * (cur_scale * cur_sign)
        ev_tight = rb.evaluate_coilset_desc_full(
            eq=eq, cx=C_np[:, 0, :], cy=C_np[:, 1, :], cz=C_np[:, 2, :], currents=I_np,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200,
            check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        req_rel = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float64)
        rel_ok = (
            ev_tight["min_normalized_coil_to_coil_distance"] >= req_rel[0] * (1.0 - 1e-3)
            and ev_tight["min_normalized_coil_to_plasma_distance"] >= req_rel[1] * (1.0 - 1e-3)
            and ev_tight["max_normalized_coil_curvature"] <= req_rel[2] * (1.0 + 1e-3)
            and ev_tight["max_normalized_field_error"] <= req_rel[3] * (1.0 + 1e-3)
            and ev_tight["all_physical_gates_passed"]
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
            "all_physical_gates_passed": ev_tight["all_physical_gates_passed"],
            "physical_gates": ev_tight["physical_gates"],
            "min_spd_rat": ev_tight["planarity"]["min_spd_rat"],
            "max_sigma3_over_a": ev_tight["planarity"]["max_sigma3_over_a"],
            "max_dperp_over_a": ev_tight["planarity"]["max_dperp_over_a"],
            "total_length_over_a": ev_tight["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
            "total_sq_torsion": ev_tight["planarity"]["total_integrated_sq_torsion"],
            "valid_tight": ev_tight["physically_valid_strict"],
            "valid_relaxed": bool(rel_ok),
            "score_tight": ev_tight["score"],
        }
        coils_by_lam[str(lam)] = (C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np)
    return results_by_lam, coils_by_lam


def run_strictly_planar_multistart_for_shape(
    inst: rb.BenchmarkInstance,
    eq,
    ax_xyz: np.ndarray,
    ncoils_override: int | None = None,
    order_2d: int = 6,
    n_starts: int = 6,
    n_steps: int = 600,
    lbfgs_iters: int = 150,
    allow_alternating_currents: bool = False,
    with_2pf: bool = False,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Strictly planar tilted modular coils (d_perp==0) with Adam + L-BFGS-B polish & optional free currents / nc / 2 PF rings."""
    import jax
    import jax.numpy as jnp
    import optax

    xyz_s, n_s, a_val = _extract_surf_grid(eq, inst.nfp, inst.sym)
    reqs_tight = np.asarray(inst.meta["reqs_tight"], dtype=np.float32)
    reqs_relaxed = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float32)
    nc = int(inst.ncoils if ncoils_override is None else ncoils_override)
    R0 = abs(float(np.asarray(eq.surface.compute("R0")["R0"])))

    P_bs, P_geom = 48, 96
    B_bs, dB_bs, _, _ = rb.desc_fourier_basis(P_bs, order_2d)
    B_g, dB_g, d2B_g, _ = rb.desc_fourier_basis(P_geom, order_2d)
    B_bs_j = jnp.asarray(B_bs, jnp.float32)
    dB_bs_dt_j = jnp.asarray(dB_bs * (2.0 * math.pi / P_bs), jnp.float32)
    B_g_j = jnp.asarray(B_g, jnp.float32)
    dB_g_j = jnp.asarray(dB_g, jnp.float32)
    d2B_g_j = jnp.asarray(d2B_g, jnp.float32)
    n_modes = 2 * order_2d + 1

    eval_phys = _make_common_physics_terms(
        inst.nfp, nc, sym=inst.sym, P_bs=P_bs, P_geom=P_geom,
        allow_alternating_currents=allow_alternating_currents,
    )
    xyz_j, n_j, a_j = jnp.asarray(xyz_s), jnp.asarray(n_s), jnp.float32(a_val)
    req_j = jnp.asarray(reqs_tight)
    m_k_2d = jnp.asarray([abs(k - order_2d) for k in range(n_modes)], jnp.float32)
    mode_scale_2d = 1.0 / (1.0 + 0.25 * (m_k_2d**2))

    # Optional 2 global axisymmetric horizontal planar PF rings at (R_pf, +-Z_pf)
    P_pf = 96
    th_pf = np.linspace(0.0, 2.0 * math.pi, P_pf, endpoint=False, dtype=np.float32)
    c_pf_j = jnp.asarray(np.cos(th_pf))
    s_pf_j = jnp.asarray(np.sin(th_pf))
    dth_pf = jnp.float32(2.0 * math.pi / float(P_pf))

    z_plasma_max = float(np.max(np.abs(xyz_s[:, 2])))
    z_pf_min_m = max(1.2 * a_val, z_plasma_max + 1.2 * float(reqs_tight[1]) * a_val)
    z_pf_init_hat = max(3.5, (z_pf_min_m + 0.5 * a_val) / a_val)

    def _eval_pf_B_and_pen(pf_params, mod_pts_g):
        # pf_params = (R_pf_hat, Z_pf_hat, I_pf) -> symmetric pair at (R_pf, +Z_pf) and (R_pf, -Z_pf)
        R_pf = jnp.clip(pf_params[0] * a_j, 0.25 * R0, 2.5 * R0)
        Z_pf = jnp.clip(jnp.abs(pf_params[1]) * a_j, jnp.float32(z_pf_min_m), max(1.5 * R0, z_pf_min_m * 2.0))
        I_pf = pf_params[2]
        # Two rings: (2, P_pf, 3)
        r_up = jnp.stack([R_pf * c_pf_j, R_pf * s_pf_j, jnp.full_like(c_pf_j, Z_pf)], axis=-1)
        r_dn = jnp.stack([R_pf * c_pf_j, R_pf * s_pf_j, jnp.full_like(c_pf_j, -Z_pf)], axis=-1)
        dl_ring = jnp.stack([-R_pf * s_pf_j * dth_pf, R_pf * c_pf_j * dth_pf, jnp.zeros_like(c_pf_j)], axis=-1)
        r_pf_all = jnp.concatenate([r_up, r_dn], axis=0)          # (2*P_pf, 3)
        Idl_pf = jnp.concatenate([dl_ring * I_pf, dl_ring * I_pf], axis=0)

        def _B_pf_c(xs_c):
            diff = xs_c[:, None, :] - r_pf_all[None, :, :]
            r2 = jnp.sum(diff * diff, axis=-1, keepdims=True) + 1e-8
            return jnp.sum(jnp.cross(Idl_pf[None, :, :], diff) * (r2 ** (-1.5)), axis=1)

        B_pf = jax.lax.map(_B_pf_c, xyz_j.reshape(8, -1, 3)).reshape(-1, 3)
        # Keep PF rings well outside both plasma and modular coils!
        d_pf_p = jnp.sqrt(jnp.min(jnp.sum((r_pf_all[:, None, :] - xyz_j[None, :, :]) ** 2, axis=-1)) + 1e-8) / a_j
        d_pf_c = jnp.sqrt(jnp.min(jnp.sum((r_pf_all[:, None, :] - mod_pts_g.reshape(-1, 3)[None, :, :]) ** 2, axis=-1)) + 1e-8) / a_j
        l_pf = (
            1200.0 * jnp.maximum(1.2 * req_j[1] - d_pf_p, 0.0) ** 2
            + 1200.0 * jnp.maximum(1.2 * req_j[0] - d_pf_c, 0.0) ** 2
            + 0.2 * (I_pf**2)
        )
        return B_pf, l_pf

    def params_to_xyz_fourier(params):
        ctr_hat, n_raw, u2d_hat, I = params[:4]
        ctr = ctr_hat * a_j
        c2d = (u2d_hat * mode_scale_2d[None, None, :]) * a_j
        n_hat = n_raw / (jnp.linalg.norm(n_raw, axis=-1, keepdims=True) + 1e-8)
        ref = jnp.stack([ctr[:, 0], ctr[:, 1], jnp.zeros_like(ctr[:, 2])], axis=-1)
        ref = ref / (jnp.linalg.norm(ref, axis=-1, keepdims=True) + 1e-8)
        dot_rn = jnp.sum(ref * n_hat, axis=-1, keepdims=True)
        ref_alt = jnp.broadcast_to(jnp.array([[0.0, 0.0, 1.0]], jnp.float32), ref.shape)
        ref_use = jnp.where(jnp.abs(dot_rn) > 0.90, ref_alt, ref)
        u_raw = ref_use - jnp.sum(ref_use * n_hat, axis=-1, keepdims=True) * n_hat
        u_hat = u_raw / (jnp.linalg.norm(u_raw, axis=-1, keepdims=True) + 1e-8)
        v_hat = jnp.cross(n_hat, u_hat)

        dc_mask = jnp.ones((n_modes,), jnp.float32).at[order_2d].set(0.0)
        c2d_ac = c2d * dc_mask[None, None, :]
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
        extra_B = None
        l_pf = jnp.float32(0.0)
        if with_2pf:
            extra_B, l_pf = _eval_pf_B_and_pen(params[4], p_g)
        l_phys, _ = eval_phys(r_bs, dl_bs, p_g, d1_g, d2_g, I, xyz_j, n_j, a_j, req_j, extra_B=extra_B)
        _, n_raw, u2d_hat, _ = params[:4]
        c2d_hat = u2d_hat * mode_scale_2d[None, None, :]
        l_nrm = 0.05 * jnp.mean((jnp.linalg.norm(n_raw, axis=-1) - 1.0) ** 2)
        l_spec = 0.002 * jnp.mean((c2d_hat * (m_k_2d**2)[None, None, :]) ** 2)
        return l_phys + l_pf + l_nrm + l_spec

    opt = optax.chain(
        optax.clip_by_global_norm(0.8),
        optax.adam(optax.cosine_decay_schedule(4.5e-3, n_steps, alpha=0.02)),
    )

    @jax.jit
    def run_all_starts_adam(batch_params0):
        def solve_one(p0):
            st0 = opt.init(p0)

            def body(carry, _):
                p, st = carry
                val, grads = jax.value_and_grad(loss_fn)(p)
                grads = jax.tree_util.tree_map(lambda x: jnp.where(jnp.isfinite(x), x, jnp.zeros_like(x)), grads)
                upd, st = opt.update(grads, st, p)
                return (optax.apply_updates(p, upd), st), val

            (p_fin, _), vals = jax.lax.scan(body, (p0, st0), None, length=n_steps)
            return p_fin, vals[-1]

        return jax.vmap(solve_one)(batch_params0)

    # Build 6 diverse strictly-planar starts
    phis = (np.arange(nc, dtype=np.float64) + 0.5) * (math.pi / (float(inst.nfp) * float(nc)))
    R_slices, Z_slices = rb._eval_rz_at_phis(inst.r_cos, inst.z_sin, inst.nfp, phis, n_th=64)
    R_ax = 0.5 * (R_slices.min(axis=1) + R_slices.max(axis=1))
    Z_ax = 0.5 * (Z_slices.min(axis=1) + Z_slices.max(axis=1))
    r_pmax = np.max(np.hypot(R_slices - R_ax[:, None], Z_slices - Z_ax[:, None]), axis=1)

    ctrs_list, nrms_list, c2d_list, I_list, pf_list = [], [], [], [], []
    # Start 0: PCA projection of reference coils when nc matches
    if nc == inst.ncoils:
        ref_pts, _, _, _ = rb.eval_fourier_coils(inst.ref_cx, inst.ref_cy, inst.ref_cz, n_pts=96)
        ref_plan = rb.coil_planarity_metrics(ref_pts, minor_radius=inst.minor_radius)
        ref_normals = np.asarray(ref_plan["plane_normals"], dtype=np.float32)
        ref_ctrs = ref_pts.mean(axis=1).astype(np.float32)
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
            x2, y2 = rel @ u, rel @ v
            for k in range(1, order_2d + 1):
                c2d_0[c, 0, order_2d - k] = 2.0 * np.mean(x2 * np.sin(k * t_g))
                c2d_0[c, 0, order_2d + k] = 2.0 * np.mean(x2 * np.cos(k * t_g))
                c2d_0[c, 1, order_2d - k] = 2.0 * np.mean(y2 * np.sin(k * t_g))
                c2d_0[c, 1, order_2d + k] = 2.0 * np.mean(y2 * np.cos(k * t_g))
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
        out0_t = rb.check_coils_outside_plasma(pts0_t, inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        if lk0_t["linking_passed"] and out0_t["coils_outside_plasma"]:
            ctrs_list.append(ref_ctrs)
            nrms_list.append(ref_normals)
            c2d_list.append(c2d_0)
            I_list.append(np.ones((nc,), dtype=np.float32))
            pf_list.append(np.array([R0 / a_val * 1.15, z_pf_init_hat, 0.2], dtype=np.float32))

    extra_tilts = [
        (0.0, 0.0, 1.35, 1.0, 1.0),
        (18.0, 8.0, 1.40, 1.15, 1.0),
        (-18.0, -8.0, 1.40, 1.15, 1.0),
        (32.0, -10.0, 1.45, 1.25, 1.0),
        (-32.0, 10.0, 1.45, 0.90, -0.4 if allow_alternating_currents else 1.0),
        (0.0, 0.0, 1.60, 1.15, 0.5 if allow_alternating_currents else 1.0),
    ]
    for tilt_r_deg, tilt_z_deg, rad_mult, elong_fac, alt_seed in extra_tilts[: n_starts - len(ctrs_list)]:
        ctr_s = np.stack([R_ax * np.cos(phis), R_ax * np.sin(phis), Z_ax], axis=-1).astype(np.float32)
        nrm_s = np.zeros((nc, 3), dtype=np.float32)
        c2d_s = np.zeros((nc, 2, n_modes), dtype=np.float32)
        I_s = np.ones((nc,), dtype=np.float32)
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
            if c % 2 == 1 and alt_seed < 0:
                I_s[c] = float(alt_seed)
        ctrs_list.append(ctr_s)
        nrms_list.append(nrm_s)
        c2d_list.append(c2d_s)
        I_list.append(I_s)
        pf_list.append(np.array([R0 / a_val * 1.15, z_pf_init_hat, 0.15 if len(pf_list) % 2 == 0 else -0.15], dtype=np.float32))

    base_tuple = (
        jnp.asarray(np.stack(ctrs_list, axis=0) / a_val, jnp.float32),
        jnp.asarray(np.stack(nrms_list, axis=0), jnp.float32),
        jnp.asarray((np.stack(c2d_list, axis=0) / a_val) / np.asarray(mode_scale_2d)[None, None, None, :], jnp.float32),
        jnp.asarray(np.stack(I_list, axis=0), jnp.float32),
    )
    batch0 = base_tuple + (jnp.asarray(np.stack(pf_list, axis=0), jnp.float32),) if with_2pf else base_tuple

    t0 = time.perf_counter()
    batch_fin, batch_losses = run_all_starts_adam(batch0)
    batch_losses.block_until_ready()
    # L-BFGS-B polish the top-2 lowest-loss Adam starts (tight second-order convergence!)
    order_starts = np.argsort(np.asarray(batch_losses))
    polished_starts: dict[int, Any] = {}
    for s_idx in order_starts[:2]:
        p_s = tuple(arr[int(s_idx)] for arr in batch_fin)
        polished_starts[int(s_idx)] = _lbfgs_polish_pytree(loss_fn, p_s, maxiter=lbfgs_iters)
    opt_ms = (time.perf_counter() - t0) * 1000.0

    # Evaluate all 6 starts under exact DESC LinearGrid(80,80) + all 7 v1.1 physical gates!
    cur_scale = float(np.mean(np.abs(inst.ref_currents))) * (float(inst.ncoils) / float(nc))
    cur_sign = 1.0 if float(np.mean(inst.ref_currents)) >= 0 else -1.0
    max_ibal = 5.0 if allow_alternating_currents else 3.0
    min_neff = 0.0 if allow_alternating_currents else 0.5

    best_rec = None
    best_coils = None
    best_key = (9, 9, 1e9)
    n_phys_starts = 0

    for s_idx in range(n_starts):
        p_i = polished_starts[s_idx] if s_idx in polished_starts else tuple(arr[s_idx] for arr in batch_fin)
        C_i, I_i = params_to_xyz_fourier(p_i)
        C_np = np.asarray(C_i, dtype=np.float64)
        I_np = np.asarray(I_i, dtype=np.float64) * (cur_scale * cur_sign)

        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=C_np[:, 0, :], cy=C_np[:, 1, :], cz=C_np[:, 2, :], currents=I_np,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200,
            check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            max_current_balance=max_ibal, min_net_current_eff=min_neff,
        )
        fe_max_eval = ev["max_normalized_field_error"]
        bn_rms_eval = ev["bn_rms"]
        pf_info = None
        pf_outside_ok = True
        if with_2pf:
            # Exact Biot-Savart superposition of modular CoilSet + 2 horizontal planar PF rings on DESC LinearGrid(80,80)!
            from desc.coils import CoilSet, FourierXYZCoil
            from desc.grid import LinearGrid

            pf_p = np.asarray(p_i[4], dtype=np.float64)
            R_pf = float(np.clip(pf_p[0] * a_val, 0.25 * R0, 2.5 * R0))
            Z_pf = float(np.clip(abs(pf_p[1]) * a_val, z_pf_min_m, max(1.5 * R0, z_pf_min_m * 2.0)))
            I_pf = float(pf_p[2] * (cur_scale * cur_sign))
            # Verify both horizontal PF rings lie strictly outside the plasma boundary!
            th_chk = np.linspace(0.0, 2.0 * math.pi, 96, endpoint=False)
            pf_pts = np.stack(
                [
                    np.stack([R_pf * np.cos(th_chk), R_pf * np.sin(th_chk), np.full_like(th_chk, Z_pf)], axis=-1),
                    np.stack([R_pf * np.cos(th_chk), R_pf * np.sin(th_chk), np.full_like(th_chk, -Z_pf)], axis=-1),
                ],
                axis=0,
            )
            pf_out_chk = rb.check_coils_outside_plasma(pf_pts, inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
            pf_outside_ok = bool(pf_out_chk["coils_outside_plasma"])
            # Build exact order-1 FourierXYZCoil PF rings (strictly horizontal planar!)
            pf_u = FourierXYZCoil(current=I_pf, X_n=[0.0, 0.0, R_pf], Y_n=[R_pf, 0.0, 0.0], Z_n=[0.0, Z_pf, 0.0])
            pf_d = FourierXYZCoil(current=I_pf, X_n=[0.0, 0.0, R_pf], Y_n=[R_pf, 0.0, 0.0], Z_n=[0.0, -Z_pf, 0.0])
            pf_cs = CoilSet(pf_u, pf_d, NFP=1, sym=False, check_intersection=False)
            mod_cs = rb.build_desc_coilset(C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np, nfp=inst.nfp, sym=inst.sym)
            g80 = LinearGrid(M=80, N=80, NFP=inst.nfp, sym=inst.sym)
            sdat = eq.compute(["x", "n_rho"], grid=g80, basis="xyz")
            xs80 = np.asarray(sdat["x"], dtype=np.float64)
            ns80 = np.asarray(sdat["n_rho"], dtype=np.float64)
            B_tot = (
                np.asarray(mod_cs.compute_magnetic_field(xs80, basis="xyz", source_grid=LinearGrid(N=200)), dtype=np.float64)
                + np.asarray(pf_cs.compute_magnetic_field(xs80, basis="xyz", source_grid=LinearGrid(N=200)), dtype=np.float64)
            )
            nfe80 = np.abs(np.sum(B_tot * ns80, axis=-1)) / np.maximum(np.linalg.norm(B_tot, axis=-1), 1e-12)
            fe_max_eval = float(np.max(nfe80))
            bn_rms_eval = float(np.sqrt(np.mean(nfe80**2)))
            pf_info = {
                "R_pf_over_a": R_pf / a_val, "Z_pf_over_a": Z_pf / a_val,
                "I_pf_over_I_mod": I_pf / max(float(np.mean(np.abs(I_np))), 1e-6),
                "pf_outside_plasma": pf_outside_ok,
            }

        phys_ok = bool(ev["all_physical_gates_passed"] and pf_outside_ok)
        if phys_ok:
            n_phys_starts += 1
        geom_ok = (
            ev["min_normalized_coil_to_coil_distance"] >= float(reqs_tight[0]) * 0.999
            and ev["min_normalized_coil_to_plasma_distance"] >= float(reqs_tight[1]) * 0.999
            and ev["max_normalized_coil_curvature"] <= float(reqs_tight[2]) * 1.001
            and phys_ok
        )
        rel_ok = geom_ok and (fe_max_eval <= float(reqs_relaxed[3]) * 1.001)
        tight_ok = geom_ok and (fe_max_eval <= float(reqs_tight[3]) * 1.001)

        key = (0 if phys_ok else 1, 0 if geom_ok else 1, fe_max_eval)
        if key < best_key:
            best_key = key
            best_coils = (C_np[:, 0, :], C_np[:, 1, :], C_np[:, 2, :], I_np)
            best_rec = {
                "best_start_idx": int(s_idx),
                "ncoils_used": int(nc),
                "allow_alternating_currents": bool(allow_alternating_currents),
                "with_2pf": bool(with_2pf),
                "pf_info": pf_info,
                "n_phys_valid_starts": 0,
                "opt_ms_all_starts": opt_ms,
                "fe_max": fe_max_eval,
                "bn_rms": bn_rms_eval,
                "cc": ev["min_normalized_coil_to_coil_distance"],
                "cp": ev["min_normalized_coil_to_plasma_distance"],
                "cv": ev["max_normalized_coil_curvature"],
                "mean_B": ev["mean_B_tesla"],
                "current_balance": ev["current_balance_ratio"],
                "net_current_efficiency": ev["net_current_efficiency"],
                "currents_alternating": ev["currents_alternating"],
                "linking_passed": ev["linking"]["linking_passed"],
                "all_physical_gates_passed": phys_ok,
                "physical_gates": ev["physical_gates"],
                "min_spd_rat": ev["planarity"]["min_spd_rat"],
                "max_sigma3_over_a": ev["planarity"]["max_sigma3_over_a"],
                "max_dperp_over_a": ev["planarity"]["max_dperp_over_a"],
                "tilt_deg_per_coil": ev["planarity"]["tilt_deg_per_coil"],
                "total_length_over_a": ev["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
                "geom_valid": bool(geom_ok),
                "valid_relaxed": bool(rel_ok),
                "valid_tight": bool(tight_ok),
            }

    best_rec["n_phys_valid_starts"] = int(n_phys_starts)
    return best_rec, best_coils


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Run Phase 3 Planar-QI-Bench v1.1 Track 4A + Track 4B baselines")
    parser.add_argument("--suite-npz", type=str, default=str(paths.DATA_CACHE_DIR / "planar_qi_suite.npz"))
    parser.add_argument("--pareto-steps", type=int, default=400)
    parser.add_argument("--planar-steps", type=int, default=600)
    parser.add_argument("--n-starts", type=int, default=6)
    parser.add_argument("--out", type=str, default=str(paths.RUN_DIR / "phase3_planar_qi_baselines.json"))
    args = parser.parse_args()

    from desc.equilibrium import Equilibrium

    t0 = time.time()
    instances, suite_meta = rb.load_suite_npz(args.suite_npz)
    lambdas = (0.0, 10.0, 100.0, 300.0, 1000.0)
    print(f"[Planar-QI-Bench v1.1] Loaded {len(instances)} high-quality QI equilibria | lambdas={lambdas}", flush=True)

    # Pick stratified 8-shape subset for Track 4A unlocked-nc (nc=8) & +2PF ablations:
    # W7-X + 1 nfp=2 + 2 nfp=3 + 3 Stellaris-like nfp=4 + 1 nfp=5 = 8 shapes
    ablation_ids: set[str] = set()
    w7x_id = next((x.instance_id for x in instances if "w7_x" in x.instance_id), None)
    if w7x_id:
        ablation_ids.add(w7x_id)
    for nf_a, k_a in [(2, 1), (3, 2), (4, 3), (5, 1)]:
        for x in instances:
            if x.nfp == nf_a and x.instance_id not in ablation_ids:
                ablation_ids.add(x.instance_id)
                k_a -= 1
                if k_a <= 0:
                    break

    per_shape_results = []
    track4b_planar_pool = []
    track4b_quasi_pool = []

    for idx, inst in enumerate(instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)

        # 1. Reference coils
        ref_ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=inst.ref_cx, cy=inst.ref_cy, cz=inst.ref_cz, currents=inst.ref_currents,
            reqs=np.asarray(inst.meta["reqs_tight"]), nfp=inst.nfp, sym=inst.sym,
            surf_m=80, surf_n=80, coil_n=200,
            check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        req_rel_ref = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float64)
        ref_rel_ok = (
            ref_ev["min_normalized_coil_to_coil_distance"] >= req_rel_ref[0] * (1.0 - 1e-3)
            and ref_ev["min_normalized_coil_to_plasma_distance"] >= req_rel_ref[1] * (1.0 - 1e-3)
            and ref_ev["max_normalized_coil_curvature"] <= req_rel_ref[2] * (1.0 + 1e-3)
            and ref_ev["max_normalized_field_error"] <= req_rel_ref[3] * (1.0 + 1e-3)
            and ref_ev["all_physical_gates_passed"]
        )
        ref_summary = {
            "fe_max": ref_ev["max_normalized_field_error"],
            "bn_rms": ref_ev["bn_rms"],
            "cc": ref_ev["min_normalized_coil_to_coil_distance"],
            "cp": ref_ev["min_normalized_coil_to_plasma_distance"],
            "cv": ref_ev["max_normalized_coil_curvature"],
            "all_physical_gates_passed": ref_ev["all_physical_gates_passed"],
            "max_sigma3_over_a": ref_ev["planarity"]["max_sigma3_over_a"],
            "max_dperp_over_a": ref_ev["planarity"]["max_dperp_over_a"],
            "total_length_over_a": ref_ev["planarity"]["sum_unique_length_over_a"] * 2 * inst.nfp,
            "valid_tight": ref_ev["physically_valid_strict"],
            "valid_relaxed": bool(ref_rel_ok),
        }

        # 2. Quasi-planar Pareto sweep (Adam + L-BFGS-B polish, universal floors!)
        pareto_res, pareto_coils = run_pareto_sweep_for_shape(inst, eq, ax_xyz, lambdas=lambdas, n_steps=args.pareto_steps)

        # 3. Strictly-planar fixed-nc (co-directional currents)
        planar_codir, coils_codir = run_strictly_planar_multistart_for_shape(
            inst, eq, ax_xyz, order_2d=6, n_starts=args.n_starts, n_steps=args.planar_steps,
            allow_alternating_currents=False, with_2pf=False,
        )

        # 4. Strictly-planar fixed-nc (UNCONSTRAINED current signs & amplitudes!)
        planar_freeI, coils_freeI = run_strictly_planar_multistart_for_shape(
            inst, eq, ax_xyz, order_2d=6, n_starts=args.n_starts, n_steps=args.planar_steps,
            allow_alternating_currents=True, with_2pf=False,
        )

        # 5 & 6. Unlocked nc=8 & Modular Planar + 2 Global PF rings on stratified 8-shape subset
        planar_nc8, coils_nc8 = None, None
        planar_2pf = None
        if inst.instance_id in ablation_ids:
            planar_nc8, coils_nc8 = run_strictly_planar_multistart_for_shape(
                inst, eq, ax_xyz, ncoils_override=8, order_2d=6, n_starts=args.n_starts,
                n_steps=args.planar_steps, allow_alternating_currents=True, with_2pf=False,
            )
            planar_2pf, _ = run_strictly_planar_multistart_for_shape(
                inst, eq, ax_xyz, ncoils_override=inst.ncoils, order_2d=6, n_starts=args.n_starts,
                n_steps=args.planar_steps, allow_alternating_currents=False, with_2pf=True,
            )

        # Collect candidates for Track 4B (always prioritize physically valid candidates over invalid ones!)
        planar_cands = [
            (planar_codir, coils_codir, "fixed_nc_codir"),
            (planar_freeI, coils_freeI, "fixed_nc_freeI"),
        ]
        if planar_nc8 is not None:
            planar_cands.append((planar_nc8, coils_nc8, "unlocked_nc8"))
        valid_planar_cands = [c for c in planar_cands if c[0]["all_physical_gates_passed"]]
        if valid_planar_cands:
            best_p_rec, best_p_coils, best_p_tag = min(valid_planar_cands, key=lambda c: c[0]["fe_max"])
            track4b_planar_pool.append((best_p_rec["fe_max"], idx, inst, eq, best_p_coils, best_p_tag))

        if pareto_res["100.0"]["valid_relaxed"]:
            track4b_quasi_pool.append((pareto_res["100.0"]["max_dperp_over_a"], idx, inst, eq, pareto_coils["100.0"], "pareto_lam100"))
        if pareto_res["300.0"]["valid_relaxed"]:
            track4b_quasi_pool.append((pareto_res["300.0"]["max_dperp_over_a"], idx, inst, eq, pareto_coils["300.0"], "pareto_lam300"))

        tp_clean = dict(inst.meta.get("target_physics") or {})
        if tp_clean.get("qi") is not None and float(tp_clean["qi"]) >= 1e8:
            tp_clean["qi"] = None
        per_shape_results.append(
            {
                "instance_id": inst.instance_id,
                "nfp": inst.nfp,
                "ncoils": inst.ncoils,
                "qi_family": inst.meta.get("qi_family"),
                "aspect_ratio": inst.meta.get("aspect_ratio"),
                "target_physics": tp_clean,
                "reqs_relaxed": inst.meta["reqs_relaxed"],
                "reqs_tight": inst.meta["reqs_tight"],
                "reference_coils": ref_summary,
                "pareto_sweep": pareto_res,
                "strictly_planar_codir": planar_codir,
                "strictly_planar_freeI": planar_freeI,
                "strictly_planar_nc8": planar_nc8,
                "strictly_planar_2pf": planar_2pf,
            }
        )
        print(
            f"  [{idx + 1:02d}/{len(instances)}] {inst.instance_id:24s} | "
            f"ref_fe={ref_summary['fe_max']:.4f} dperp={ref_summary['max_dperp_over_a']:.2f} | "
            f"lam100={pareto_res['100.0']['max_dperp_over_a']:.2f}(fe={pareto_res['100.0']['fe_max']:.4f},rel={pareto_res['100.0']['valid_relaxed']}) | "
            f"codir={planar_codir['fe_max']:.4f} freeI={planar_freeI['fe_max']:.4f}(alt={planar_freeI['currents_alternating']})"
            + (f" nc8={planar_nc8['fe_max']:.4f} 2pf={planar_2pf['fe_max']:.4f}" if planar_nc8 is not None else ""),
            flush=True,
        )

    # Save Track 4A checkpoint before running Track 4B Poincare + VMEC++
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(
        json.dumps({"version": "1.1", "status": "track4a_complete", "elapsed_s": round(time.time() - t0, 1), "suite_meta": suite_meta, "per_shape": per_shape_results}, indent=2),
        encoding="utf-8",
    )

    # ---- Track 4B: True-Axis 150-Transit Poincare + Free-Boundary constellaration QI Verification! ----
    print("\n================ TRACK 4B: TRUE-AXIS 150-TRANSIT POINCARE + FREE-BOUNDARY QI ================", flush=True)
    track4b_checks = []
    # Pick W7-X + best Stellaris-like nfp=4 + best overall for strictly-planar AND quasi-planar
    def _pick_track4b(pool, limit=3):
        picked = []
        used = set()
        for pred in (
            lambda x: "w7_x" in x[2].instance_id,
            lambda x: x[2].nfp == 4,
            lambda x: True,
        ):
            cands = sorted([x for x in pool if pred(x) and (x[2].instance_id, x[5]) not in used], key=lambda x: x[0])
            if cands and len(picked) < limit:
                picked.append(cands[0])
                used.add((cands[0][2].instance_id, cands[0][5]))
        return picked

    for label, pool in (("strictly_planar", track4b_planar_pool), ("quasi_planar", track4b_quasi_pool)):
        for metric_v, s_idx, inst, eq, coils_t, tag in _pick_track4b(pool, limit=3):
            print(f"\n  [Track 4B - {label}/{tag}] {inst.instance_id} (key={metric_v:.4f})...", flush=True)
            tp_b = dict(inst.meta.get("target_physics") or {})
            if tp_b.get("qi") is not None and float(tp_b["qi"]) >= 1e8:
                tp_b["qi"] = None
            entry: dict[str, Any] = {
                "group": label, "tag": tag, "instance_id": inst.instance_id,
                "nfp": inst.nfp, "ncoils": int(coils_t[0].shape[0]),
                "target_physics": tp_b,
            }
            try:
                pc = rb.verify_poincare_desc(eq, *coils_t, n_surfaces=5, n_transits=150)
                entry["poincare_150fp"] = pc
                print(f"    Poincare(150fp): confined={pc['confined_fraction']:.2f} ({pc['confined_per_surface']}), iota={[round(x,3) if x is not None else None for x in pc['iota_est_per_surface']]}", flush=True)
            except Exception as e:
                entry["poincare_error"] = str(e)[:160]
                print(f"    Poincare ERR: {e}", flush=True)
            try:
                fb = rb.verify_free_boundary_qi(
                    inst.r_cos, inst.z_sin, inst.nfp, inst.sym, *coils_t, n_steps=350, run_constellaration_qi=True
                )
                entry["free_boundary_qi"] = fb
                tgt_qi_raw = (inst.meta.get("target_physics") or {}).get("qi")
                tgt_qi = None if (tgt_qi_raw is None or float(tgt_qi_raw) >= 1e8) else float(tgt_qi_raw)
                print(
                    f"    FreeBdy QI: fe_free={fb['fe_free_max']:.4f}, shift={fb['boundary_shift_rms_over_a']:.3f}a, "
                    f"vmec={fb['vmec_converged']}, qi_tgt={tgt_qi} -> qi_free={fb['qi_free']}, iota_free={fb['iota_edge_free']}",
                    flush=True,
                )
            except Exception as e:
                entry["free_boundary_error"] = str(e)[:160]
                print(f"    FreeBdy ERR: {e}", flush=True)
            track4b_checks.append(entry)

    # Aggregate summaries
    def _agg_pareto(lam_key: str):
        vals = [r["pareto_sweep"][lam_key] for r in per_shape_results]
        return {
            "median_max_dperp_over_a": float(np.median([v["max_dperp_over_a"] for v in vals])),
            "median_max_sigma3_over_a": float(np.median([v["max_sigma3_over_a"] for v in vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in vals])),
            "all_gates_pass_rate": float(np.mean([1.0 if v["all_physical_gates_passed"] else 0.0 for v in vals])),
            "valid_relaxed_rate": float(np.mean([1.0 if v["valid_relaxed"] else 0.0 for v in vals])),
            "valid_tight_rate": float(np.mean([1.0 if v["valid_tight"] else 0.0 for v in vals])),
            "median_length_over_a": float(np.median([v["total_length_over_a"] for v in vals])),
        }

    def _agg_planar(field: str):
        vals = [r[field] for r in per_shape_results if r.get(field) is not None]
        if not vals:
            return {}
        return {
            "n": len(vals),
            "max_dperp_over_a_max": float(np.max([v["max_dperp_over_a"] for v in vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in vals])),
            "min_fe_max": float(np.min([v["fe_max"] for v in vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in vals])),
            "min_bn_rms": float(np.min([v["bn_rms"] for v in vals])),
            "all_gates_pass_rate": float(np.mean([1.0 if v["all_physical_gates_passed"] else 0.0 for v in vals])),
            "geom_valid_rate": float(np.mean([1.0 if v["geom_valid"] else 0.0 for v in vals])),
            "valid_relaxed_rate": float(np.mean([1.0 if v["valid_relaxed"] else 0.0 for v in vals])),
            "valid_tight_rate": float(np.mean([1.0 if v["valid_tight"] else 0.0 for v in vals])),
            "median_current_balance": float(np.median([v["current_balance"] for v in vals])),
            "alternating_rate": float(np.mean([1.0 if v["currents_alternating"] else 0.0 for v in vals])),
        }

    ref_vals = [r["reference_coils"] for r in per_shape_results]
    agg = {
        "version": "1.1",
        "n_equilibria": len(per_shape_results),
        "reference_coils": {
            "median_max_dperp_over_a": float(np.median([v["max_dperp_over_a"] for v in ref_vals])),
            "median_max_sigma3_over_a": float(np.median([v["max_sigma3_over_a"] for v in ref_vals])),
            "median_fe_max": float(np.median([v["fe_max"] for v in ref_vals])),
            "median_bn_rms": float(np.median([v["bn_rms"] for v in ref_vals])),
            "all_gates_pass_rate": float(np.mean([1.0 if v["all_physical_gates_passed"] else 0.0 for v in ref_vals])),
            "valid_tight_rate": float(np.mean([1.0 if v["valid_tight"] else 0.0 for v in ref_vals])),
            "valid_relaxed_rate": float(np.mean([1.0 if v["valid_relaxed"] else 0.0 for v in ref_vals])),
        },
        "pareto_sweep_by_lambda": {str(lam): _agg_pareto(str(lam)) for lam in lambdas},
        "strictly_planar_codir": _agg_planar("strictly_planar_codir"),
        "strictly_planar_freeI": _agg_planar("strictly_planar_freeI"),
        "strictly_planar_nc8_subset8": _agg_planar("strictly_planar_nc8"),
        "strictly_planar_2pf_subset8": _agg_planar("strictly_planar_2pf"),
        "track4b_free_boundary_and_poincare": track4b_checks,
    }

    report = {
        "version": "1.1",
        "elapsed_s": round(time.time() - t0, 1),
        "suite_meta": suite_meta,
        "aggregate": agg,
        "per_shape": per_shape_results,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Planar-QI-Bench v1.1 baselines saved to {out_p} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
