#!/usr/bin/env python3
"""Skeptic-Killer Novelty Validation & Publication Figure Suite for Learned REGCOIL FM.

Runs all 4 independent validations against our frozen v1.1 benchmarks & audited physics oracles:
  1. External Non-QUASR DESC Built-ins (7 canonical stellarators absent from all training)
     - Extracts exact Flow vs REGCOIL `s40` coilsets on HSX, precise_QA, precise_QH.
  2. Compute-Matched Ablation (OOD-Bench v1.1, all 64 equilibria) + Honest 1-Core CPU Timing:
     - Runs the EXACT same K=8, 28-step Preconditioned Latent-Space Adam (`lr=0.06`, identical
       `_pot_x`, `eval_phys_one`, `mode_mean/std`, `residual_base`, `tighten_loose_reqs`) on:
         (a) `circular_offset` + K=8 28-step Latent-Adam
         (b) `regcoil_sweep`   + K=8 28-step Latent-Adam
       vs our already-verified `Flow (Gen-2) + K=8 28-step Latent-Adam` (`OOD s40 phys=0.688`).
     - Spawns a strictly 1-core pinned CPU subprocess (`JAX_PLATFORMS=cpu`, `OMP_NUM_THREADS=1`,
       `os.sched_setaffinity(0, {0})`) to time pure unsteered `Gen-3` (FP32 CPU) at 12 Heun /
       6 Heun / 8 Euler steps vs 1-core CPU `regcoil_sweep` (1,391 ms).
  3. Real Free-Boundary Physics Verification (150-Transit True-Axis Poincare + Official
     `constellaration.forward_model` Free-Boundary VMEC++/Boozer/QI via unmodified
     `rb.verify_poincare_desc` & `rb.verify_free_boundary_qi`):
     - `desc_hsx_qa_qh` (Flow M3+40LM vs REGCOIL+40LM)
     - `desc_precise_qa_qa_qh` (Pure Unsteered Gen-3+40LM vs REGCOIL+40LM)
     - `desc_precise_qh_qa_qh` (Flow M3+40LM vs REGCOIL+40LM)
     - `qi_nfp5_nc6_ho97119` (0.27s Zero-Retraining Planarity-Steered Flow, ZERO optimizer!)
     - `desc_w7_x_planar_qi` (0.27s Zero-Retraining Planarity-Steered Flow, ZERO optimizer!)
     - Unseen `id_holdout_multibasin` QI boundary: TWO geometrically distinct 7-gate-valid
       Flow basins (Basin A & Basin B, ZERO optimizer!) for the EXACT same unseen QI plasma!
  4. Publication-Grade 3D Coil + Poincare Figures saved to `$HQ_ARTIFACTS_DIR/figures/`:
     - `fig1_external_desc_coils.png`
     - `fig2_multibasin_diversity.png`
     - `fig3_planar_qi_027s.png`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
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
from lib import surface_cloud_fm as scfm
from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a, make_fm_predictor
from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm


# =============================================================================
# 1. Strictly 1-Core Pinned CPU Timing Worker (Check 2B)
# =============================================================================


def run_cpu_bench_worker(ckpt_path: Path, out_json: Path) -> int:
    """Time pure unsteered Gen-3 Flow on STRICTLY 1 CPU core (FP32, kernel-pinned)."""
    # Kernel-level 1-core pinning on Linux (100% immune to thread oversubscription)
    pinned_cores = None
    if hasattr(os, "sched_setaffinity"):
        try:
            os.sched_setaffinity(0, {0})
            pinned_cores = sorted(os.sched_getaffinity(0))
        except Exception:
            pinned_cores = None

    import jax
    import jax.numpy as jnp

    devs = [str(d) for d in jax.devices()]
    print(f"[CPU-Worker] JAX devices={devs}, pinned_cores={pinned_cores}", flush=True)

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg_fp32 = dict(ckpt["cfg"])
    cfg_fp32["use_bf16"] = False  # Native FP32 on CPU (avoids slow software bf16 emulation)
    raw_p = ckpt["params_ema_final"] if "params_ema_final" in ckpt else ckpt["params_ema"]
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    # Pick 12 balanced shapes across all 4 OOD axes (3 per axis)
    picked: list[rb.BenchmarkInstance] = []
    for cat in ("qa_qh", "unseen_topology", "high_order", "extreme_geom"):
        picked.extend([x for x in ood_instances if x.category == cat][:3])

    def _pad_nc(arr: np.ndarray, nc: int) -> np.ndarray:
        out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
        out[:nc] = arr[:nc]
        return out

    configs = [
        {"name": "heun_12_nfe24_champion", "n_steps": 12, "method": "heun"},
        {"name": "heun_6_nfe12_fast", "n_steps": 6, "method": "heun"},
        {"name": "euler_8_nfe8_ultrafast", "n_steps": 8, "method": "euler"},
    ]

    results: dict[str, Any] = {
        "devices": devs,
        "pinned_cores": pinned_cores,
        "fp32_cpu": True,
        "n_shapes": len(picked),
        "shape_ids": [x.instance_id for x in picked],
        "configs": {},
    }

    for c_spec in configs:
        ns = int(c_spec["n_steps"])
        meth = str(c_spec["method"])

        @jax.jit
        def _sample_1(sf, sze, ctx, phi, msk, nfp_i, glob_c, z0):
            base_1 = (
                scfm.make_base_local_from_ctx_jax(ctx)
                if cfg_fp32.get("residual_base", False)
                else jnp.zeros((scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
            )
            x_std = scfm.sample_flow_ode(
                params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0,
                cfg=cfg_fp32, n_steps=ns, method=meth, cfg_scale=1.0, glob_uncond=None,
            )
            return base_1[None, :, :] + x_std * mode_std[None, None, :] + mode_mean[None, None, :]

        # Warm-up XLA compilation outside timer
        z_w = jnp.zeros((1, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        w = _sample_1(
            jnp.zeros((scfm.N_SURF, scfm.D_SURF), jnp.float32),
            jnp.zeros((scfm.N_SURF,), jnp.float32),
            jnp.zeros((scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32),
            jnp.zeros((scfm.NC_MAX,), jnp.float32),
            jnp.ones((scfm.NC_MAX,), jnp.bool_),
            jnp.int32(3),
            jnp.zeros((scfm.D_GLOB,), jnp.float32),
            z_w,
        )
        w.block_until_ready()

        # Run 3 repeats per shape and take median per shape (eliminates OS jitter)
        tot_ms_list, feat_ms_list, nn_ms_list = [], [], []
        for i_idx, inst in enumerate(picked):
            rep_tot, rep_feat, rep_nn = [], [], []
            for rep in range(3):
                t0 = time.perf_counter()
                rq_cond = np.asarray(inst.reqs, dtype=np.float64).copy()
                rq_cond[0] = max(rq_cond[0], 0.28)
                rq_cond[1] = max(rq_cond[1], 0.45)
                rq_cond[2] = min(rq_cond[2], 6.0)
                rq_cond[3] = min(rq_cond[3], 0.06)
                cl = scfm.extract_surface_cloud(
                    inst.r_cos, inst.z_sin, nfp=int(inst.nfp), sym=True, minor_radius=inst.minor_radius
                )
                ctx, phi_c, ax_c = scfm.extract_coil_local_context(
                    inst.r_cos, inst.z_sin, nfp=int(inst.nfp), ncoils=int(inst.ncoils),
                    axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond,
                )
                glob_c = scfm.make_global_cond(
                    rq_cond, cl["minor_radius_n"], int(inst.nfp), int(inst.ncoils), cl["max_elong"]
                )
                ctx_p = _pad_nc(ctx, inst.ncoils)
                phi_p = _pad_nc(phi_c, inst.ncoils)
                msk = np.arange(scfm.NC_MAX) < int(inst.ncoils)
                t_feat = time.perf_counter()

                z0 = jax.random.normal(
                    jax.random.PRNGKey(1000 + i_idx + rep * 100), (1, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32
                )
                loc = _sample_1(
                    jnp.asarray(cl["surf_feats"]),
                    jnp.asarray(cl["surf_ze"]),
                    jnp.asarray(ctx_p),
                    jnp.asarray(phi_p),
                    jnp.asarray(msk),
                    jnp.int32(inst.nfp),
                    jnp.asarray(glob_c),
                    z0,
                )
                loc.block_until_ready()
                loc_np = np.asarray(loc, dtype=np.float64)
                _ = scfm.local_to_desc_coils(
                    loc_np[0, : inst.ncoils], ax_c=ax_c, phi_c=phi_c,
                    minor_radius_n=cl["minor_radius_n"], R0=cl["R0"],
                )
                t_end = time.perf_counter()
                rep_feat.append((t_feat - t0) * 1000.0)
                rep_nn.append((t_end - t_feat) * 1000.0)
                rep_tot.append((t_end - t0) * 1000.0)

            feat_ms_list.append(float(np.median(rep_feat)))
            nn_ms_list.append(float(np.median(rep_nn)))
            tot_ms_list.append(float(np.median(rep_tot)))

        results["configs"][c_spec["name"]] = {
            "n_steps": ns,
            "method": meth,
            "nfe": ns * (2 if meth == "heun" else 1),
            "total_ms_median": float(np.median(tot_ms_list)),
            "total_ms_mean": float(np.mean(tot_ms_list)),
            "total_ms_p90": float(np.percentile(tot_ms_list, 90)),
            "feature_extract_ms_median": float(np.median(feat_ms_list)),
            "neural_ode_ms_median": float(np.median(nn_ms_list)),
            "speedup_vs_regcoil_1391ms": float(1391.0 / max(float(np.median(tot_ms_list)), 1e-3)),
            "per_shape_ms": tot_ms_list,
        }
        r_c = results["configs"][c_spec["name"]]
        print(
            f"  [CPU 1-core] {c_spec['name']}: median={r_c['total_ms_median']:.1f} ms "
            f"(feat={r_c['feature_extract_ms_median']:.1f} ms + ode={r_c['neural_ode_ms_median']:.1f} ms) | "
            f"{r_c['speedup_vs_regcoil_1391ms']:.1f}x faster than REGCOIL (1391 ms)",
            flush=True,
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


# =============================================================================
# 2. Compute-Matched Ablation: Identical K=8 28-step Latent-Adam on Classical Inits
# =============================================================================


def make_compute_matched_classical_predictor(
    ckpt_path: Path,
    base_init_kind: str,
    k_select: int = 8,
    steer_steps: int = 28,
    steer_lr: float = 0.06,
    pert_sigma: float = 0.20,
    tighten_loose_reqs: bool = True,
):
    """Wrap `circular_offset` or `regcoil_sweep` with the EXACT same K=8 28-step Preconditioned
    Latent-Space Adam (`eval_phys_one`, `_pot_x`, `mode_mean/std`, `residual_base`, cosine LR)
    used in `fm_gen2_m3_steer`!

    Particle 0 starts at the exact unperturbed classical baseline coilset; particles 1..K-1 add
    `pert_sigma * N(0, I)` in `x_std` so classical baselines receive the FULL K=8 parallel
    exploration + 28-step Latent-Adam budget of M3-steered Flow.
    """
    import jax
    import jax.numpy as jnp
    from desc.equilibrium import Equilibrium

    assert base_init_kind in ("circular_offset", "regcoil_sweep")
    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)
    mode_mean_np = np.asarray(ckpt["mode_mean"], dtype=np.float64)
    mode_std_np = np.asarray(ckpt["mode_std"], dtype=np.float64)
    use_res_base = bool(cfg.get("residual_base", False))

    eval_phys_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48)

    def _pad_nc(arr: np.ndarray, nc: int) -> np.ndarray:
        out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
        out[:nc] = arr[:nc]
        return out

    @jax.jit
    def _polish_k(x_init_k, ctx, phi, msk, nfp_i, ax_c, s_xyz, s_nrm, a_n, reqs_j):
        base_1 = (
            scfm.make_base_local_from_ctx_jax(ctx)
            if use_res_base
            else jnp.zeros((scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        )

        def _pot_x(x_1):
            loc_1 = base_1 + x_1 * mode_std[None, :] + mode_mean[None, :]
            r = eval_phys_one(loc_1, ax_c, phi, msk, nfp_i, s_xyz, s_nrm, a_n, reqs_j)
            return (
                1.2 * r["loss_fe"]
                + 3.5 * r["loss_cp"]
                + 3.5 * r["loss_cc"]
                + 1.8 * r["loss_cv"]
                + 8.0 * r["loss_self"]
                + 2.0 * r["loss_cusp"]
            )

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

        z_zero = jnp.zeros_like(x_init_k)
        (x_fin, _, _), _ = jax.lax.scan(_step, (x_init_k * msk[None, :, None], z_zero, z_zero), jnp.arange(steer_steps))
        loc = base_1[None, :, :] + x_fin * mode_std[None, None, :] + mode_mean[None, None, :]
        scores = jax.vmap(_pot_x)(x_fin)
        return loc, scores

    # Warm-up JIT compilation outside timer
    w_loc, _ = _polish_k(
        jnp.zeros((k_select, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32),
        jnp.zeros((scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32),
        jnp.zeros((scfm.NC_MAX,), jnp.float32),
        jnp.ones((scfm.NC_MAX,), jnp.bool_),
        jnp.int32(3),
        jnp.ones((scfm.NC_MAX, 2), jnp.float32),
        jnp.ones((scfm.N_SURF, 3), jnp.float32),
        jnp.ones((scfm.N_SURF, 3), jnp.float32),
        jnp.float32(0.15),
        jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32),
    )
    w_loc.block_until_ready()

    roundtrip_fe_diffs: list[float] = []
    base_ms_list: list[float] = []
    adam_ms_list: list[float] = []

    def predict_best(r_cos, z_sin, reqs, nfp, ncoils, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        if base_init_kind == "circular_offset":
            cx0, cy0, cz0, cur0 = rb.circular_offset_init(
                r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils),
                req_cp=float(reqs[1]), minor_radius=float(minor_radius), coil_order=7,
            )
            t_base = (time.perf_counter() - t0) * 1000.0
        else:
            dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=int(nfp), sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            cx0, cy0, cz0, cur0, rc_info = rb.regcoil_lambda_sweep_init(
                eq, ncoils=int(ncoils), reqs=reqs, coil_order=7
            )
            t_base = float(rc_info["init_ms"])

        t_adam_0 = time.perf_counter()
        rq_cond = np.asarray(reqs, dtype=np.float64).copy()
        if tighten_loose_reqs:
            rq_cond[0] = max(rq_cond[0], 0.28)
            rq_cond[1] = max(rq_cond[1], 0.45)
            rq_cond[2] = min(rq_cond[2], 6.0)
            rq_cond[3] = min(rq_cond[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, minor_radius=minor_radius)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils),
            axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond,
        )
        loc0 = scfm.coils_to_canonical_local(
            cx0, cy0, cz0, cur0, nfp=int(nfp), ax_c=ax_c, phi_c=phi_c,
            minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], sym=True,
        ).astype(np.float64)
        base_np = (
            scfm.make_base_local_from_ctx_np(ctx).astype(np.float64)
            if use_res_base
            else np.zeros((int(ncoils), scfm.LATENT_DIM), dtype=np.float64)
        )
        x_std_0 = (loc0 - base_np - mode_mean_np[None, :]) / mode_std_np[None, :]

        # Audit round-trip fidelity on first 5 calls (proves exact zero-loss latent embedding)
        if len(roundtrip_fe_diffs) < 5:
            loc_rec = base_np + x_std_0 * mode_std_np[None, :] + mode_mean_np[None, :]
            cx_r, cy_r, cz_r, cur_r = scfm.local_to_desc_coils(
                loc_rec, ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            pts_a, _, _, _ = rb.eval_fourier_coils(cx0, cy0, cz0, n_pts=48)
            pts_b, _, _, _ = rb.eval_fourier_coils(cx_r, cy_r, cz_r, n_pts=48)
            ch_rt = rb.coilset_chamfer_distance(
                pts_a, pts_b, nfp=int(nfp), sym=True, n_arclength_pts=64, minor_radius=float(minor_radius or 1.0)
            )
            roundtrip_fe_diffs.append(float(ch_rt))

        x_std_p = _pad_nc(x_std_0.astype(np.float32), int(ncoils))
        rng = np.random.default_rng(int(seed))
        x_init_k = np.repeat(x_std_p[None, :, :], k_select, axis=0)
        if k_select > 1 and pert_sigma > 0.0:
            noise = rng.normal(0.0, pert_sigma, size=(k_select - 1, scfm.NC_MAX, scfm.LATENT_DIM)).astype(np.float32)
            x_init_k[1:] += noise

        ctx_p = _pad_nc(ctx, int(ncoils))
        phi_p = _pad_nc(phi_c, int(ncoils))
        ax_p = _pad_nc(ax_c, int(ncoils))
        msk = np.arange(scfm.NC_MAX) < int(ncoils)

        loc_k, sc_k = _polish_k(
            jnp.asarray(x_init_k),
            jnp.asarray(ctx_p),
            jnp.asarray(phi_p),
            jnp.asarray(msk),
            jnp.int32(nfp),
            jnp.asarray(ax_p),
            jnp.asarray(cl["surf_xyz"]),
            jnp.asarray(cl["surf_nrm"]),
            jnp.float32(cl["minor_radius_n"]),
            jnp.asarray(rq_cond, jnp.float32),
        )
        loc_k.block_until_ready()
        t_adam = (time.perf_counter() - t_adam_0) * 1000.0
        base_ms_list.append(t_base)
        adam_ms_list.append(t_adam)

        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        best_j = int(np.argmin(sc_np))
        cx_f, cy_f, cz_f, cur_f = scfm.local_to_desc_coils(
            loc_np[best_j, : int(ncoils)], ax_c=ax_c, phi_c=phi_c,
            minor_radius_n=cl["minor_radius_n"], R0=cl["R0"],
        )
        return (cx_f, cy_f, cz_f, cur_f), {
            "supported": True,
            "init_ms": t_base + t_adam,
            "base_ms": t_base,
            "adam_ms": t_adam,
        }

    stats_ref = {
        "roundtrip_chamfer_over_a_samples": roundtrip_fe_diffs,
        "base_ms_list": base_ms_list,
        "adam_ms_list": adam_ms_list,
    }
    return predict_best, stats_ref


# =============================================================================
# 3. Real Free-Boundary Physics Verification + Poincare Plot Tracer (Check 3)
# =============================================================================


def _eval_target_constellaration(r_cos: np.ndarray, z_sin: np.ndarray, nfp: int, sym: bool = True) -> dict[str, Any]:
    """Evaluate official `constellaration.forward_model` on a target boundary for apples-to-apples comparison."""
    from constellaration import forward_model as fm
    from constellaration.geometry import surface_rz_fourier

    try:
        s_model = surface_rz_fourier.SurfaceRZFourier(
            r_cos=np.asarray(r_cos, dtype=np.float64),
            z_sin=np.asarray(z_sin, dtype=np.float64),
            n_field_periods=int(nfp),
            is_stellarator_symmetric=bool(sym),
        )
        try:
            m, _ = fm.forward_model(s_model, settings=fm.ConstellarationSettings(turbulent_settings=None))
        except Exception as e1:
            if "Minimum of B" in str(e1):
                m, _ = fm.forward_model(
                    s_model, settings=fm.ConstellarationSettings(qi_settings=None, turbulent_settings=None)
                )
            else:
                raise
        return {
            "vmec_converged": True,
            "qi": float(m.qi) if m.qi is not None else None,
            "iota_edge": float(m.edge_rotational_transform_over_n_field_periods * nfp),
            "mirror_edge": float(m.edge_magnetic_mirror_ratio),
            "vacuum_well": float(m.vacuum_well),
            "aspect_ratio": float(m.aspect_ratio),
            "max_elongation": float(m.max_elongation),
        }
    except Exception as e:
        return {"vmec_converged": False, "error": str(e)[:180]}


def _trace_poincare_plot_data(
    eq,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    currents: np.ndarray,
    true_axis_phi0: list[float],
    n_surfaces: int = 5,
    n_transits: int = 100,
) -> dict[str, Any]:
    """Trace phi=0 Poincare punctures from `true_axis_phi0` for crisp publication scatter plots."""
    from desc.grid import LinearGrid
    from desc.magnetic_fields import field_line_integrate

    nfp = int(eq.NFP)
    sym = bool(eq.sym)
    cs = rb.build_desc_coilset(cx, cy, cz, currents, nfp=nfp, sym=sym)
    Rb_all, Zb_all = rb._eval_rz_at_phis(r_cos, z_sin, nfp, np.array([0.0]), n_th=160)
    Rb, Zb = Rb_all[0], Zb_all[0]
    R_ax, Z_ax = float(true_axis_phi0[0]), float(true_axis_phi0[1])

    idx_out = int(np.argmax(Rb - 2.0 * np.abs(Zb - Z_ax)))
    R_edge, Z_edge = float(Rb[idx_out]), float(Zb[idx_out])
    rhos = np.linspace(0.15, 0.86, n_surfaces)
    r0 = R_ax + rhos * (R_edge - R_ax)
    z0 = Z_ax + rhos * (Z_edge - Z_ax)

    phis = np.linspace(0.0, 2.0 * math.pi * n_transits / float(nfp), n_transits + 1)
    r_tr, z_tr = field_line_integrate(
        r0, z0, phis, field=cs, source_grid=LinearGrid(N=64), max_steps=max(30000, n_transits * 220)
    )
    return {
        "Rb": np.asarray(Rb, dtype=np.float64),
        "Zb": np.asarray(Zb, dtype=np.float64),
        "R_ax": R_ax,
        "Z_ax": Z_ax,
        "r_tr": np.asarray(r_tr, dtype=np.float64),
        "z_tr": np.asarray(z_tr, dtype=np.float64),
    }


def run_full_physics_verification(
    label: str,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    sym: bool,
    reqs: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    run_vmec: bool = True,
    n_transits: int = 150,
    need_plot: bool = True,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Run audited DESC 7-gate eval + 150-transit Poincare + Free-Boundary VMEC++/QI."""
    from desc.equilibrium import Equilibrium

    t0 = time.perf_counter()
    dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=nfp, sym=sym)
    eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
    ax_xyz = rb.extract_magnetic_axis_xyz(eq)

    ev = rb.evaluate_coilset_desc_full(
        eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=reqs,
        nfp=nfp, sym=sym, surf_m=80, surf_n=80, coil_n=200,
        check_linking=True, check_outside_plasma=True, check_self_intersection=True,
        axis_curve=ax_xyz, r_cos=r_cos, z_sin=z_sin,
    )
    poinc = rb.verify_poincare_desc(eq, cx, cy, cz, cur, n_surfaces=5, n_transits=n_transits)
    plot_poinc = (
        _trace_poincare_plot_data(
            eq, r_cos, z_sin, cx, cy, cz, cur, poinc["true_vacuum_axis_phi0"], n_surfaces=5, n_transits=100
        )
        if need_plot
        else None
    )
    fb_qi = (
        rb.verify_free_boundary_qi(r_cos, z_sin, nfp=nfp, sym=sym, cx=cx, cy=cy, cz=cz, currents=cur, n_steps=350, run_constellaration_qi=True)
        if run_vmec
        else None
    )
    dt_s = time.perf_counter() - t0

    summary = {
        "label": label,
        "nfp": int(nfp),
        "ncoils": int(cx.shape[0]),
        "score": float(ev["score"]),
        "strict": bool(ev["strict"]),
        "physically_valid_strict": bool(ev["physically_valid_strict"]),
        "all_physical_gates_passed": bool(ev["all_physical_gates_passed"]),
        "fe_max": float(ev["max_normalized_field_error"]),
        "bn_rms": float(ev["bn_rms"]),
        "cc": float(ev["min_normalized_coil_to_coil_distance"]),
        "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
        "cv": float(ev["max_normalized_coil_curvature"]),
        "max_dperp_over_a": float(ev["planarity"]["max_dperp_over_a"]),
        "max_sigma3_over_a": float(ev["planarity"]["max_sigma3_over_a"]),
        "physical_gates": ev["physical_gates"],
        "poincare": poinc,
        "free_boundary_vmec": fb_qi,
        "verify_s": round(dt_s, 1),
    }
    qi_str = f"{fb_qi['qi_free']:.4f}" if (fb_qi and fb_qi.get("qi_free") is not None) else "N/A"
    iota_str = f"{fb_qi['iota_edge_free']:.3f}" if (fb_qi and fb_qi.get("iota_edge_free") is not None) else "N/A"
    fe_fb = f"{fb_qi['fe_free_max']:.4f}" if fb_qi else "N/A"
    print(
        f"  [Physics] {label}: score={summary['score']:.3f} phys={summary['physically_valid_strict']} "
        f"fe={summary['fe_max']:.4f} d_perp={summary['max_dperp_over_a']:.3f}a | "
        f"Poincare={poinc['confined_fraction']*100:.0f}% (ax_err={poinc['axis_return_err']:.2e}) | "
        f"VMEC={fb_qi['vmec_converged'] if fb_qi else None} fe_free={fe_fb} iota={iota_str} QI={qi_str} ({dt_s:.1f}s)",
        flush=True,
    )
    return summary, plot_poinc


# =============================================================================
# 4. Publication-Grade 3D Coil + Poincare Rendering (Check 4)
# =============================================================================


def _eval_full_torus_surface_mesh(r_cos: np.ndarray, z_sin: np.ndarray, nfp: int, n_th: int = 36, n_ze: int = 120):
    """Evaluate closed 3D plasma boundary mesh (X, Y, Z) over full torus [0, 2*pi]."""
    th = np.linspace(0.0, 2.0 * math.pi, n_th, endpoint=True)
    ze = np.linspace(0.0, 2.0 * math.pi, n_ze, endpoint=True)
    R, Z, _, _, _, _ = scfm.eval_surface_rz_and_derivs(r_cos, z_sin, int(nfp), th, ze)
    cze = np.cos(ze)[:, None]
    sze = np.sin(ze)[:, None]
    return R * cze, R * sze, Z


def _plot_3d_coilset_on_ax(
    ax,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    nfp: int,
    sym: bool = True,
    elev: float = 28.0,
    azim: float = 35.0,
    highlight_half_period: bool = True,
    single_color: str | None = None,
    title: str = "",
    subtitle: str = "",
):
    """Render clean full-torus 3D coils + translucent golden plasma surface with exact equal aspect."""
    Xs, Ys, Zs = _eval_full_torus_surface_mesh(r_cos, z_sin, nfp, n_th=28, n_ze=100)
    ax.plot_surface(
        Xs, Ys, Zs, color="#F4B942", alpha=0.38, linewidth=0.0, shade=True, antialiased=True, rstride=2, cstride=2
    )

    pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
    pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=nfp, sym=sym)  # (S*nc, 96, 3)
    nc = pts_u.shape[0]

    # Symmetry-expanded coils in crisp translucent slate-blue
    for j in range(nc, pts_all.shape[0]):
        c = np.vstack([pts_all[j], pts_all[j, :1]])
        col = single_color if single_color else "#5B7C99"
        ax.plot(c[:, 0], c[:, 1], c[:, 2], color=col, linewidth=0.9, alpha=0.45)

    # Highlight unique half-period coils in bold distinct colors
    palette = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD", "#FF7F0E", "#17BECF", "#E377C2", "#8C564B"]
    for i in range(nc):
        c = np.vstack([pts_u[i], pts_u[i, :1]])
        col = single_color if (single_color and not highlight_half_period) else palette[i % len(palette)]
        lw = 2.3 if highlight_half_period else 1.6
        ax.plot(c[:, 0], c[:, 1], c[:, 2], color=col, linewidth=lw, alpha=0.96)

    # Strict equal 3D bounding box so stellarator aspect ratio is never distorted!
    all_pts = pts_all.reshape(-1, 3)
    mins = all_pts.min(axis=0)
    maxs = all_pts.max(axis=0)
    ctr = 0.5 * (mins + maxs)
    rad = 0.52 * float(np.max(maxs - mins))
    ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
    ax.set_ylim(ctr[1] - rad, ctr[1] + rad)
    ax.set_zlim(ctr[2] - 0.65 * rad, ctr[2] + 0.65 * rad)
    ax.set_box_aspect((1.0, 1.0, 0.65))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=11, fontweight="bold", pad=2)
    if subtitle:
        ax.text2D(
            0.5, 0.02, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8.5, bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CCCCCC", alpha=0.92),
        )


def _plot_poincare_on_ax(ax, plot_poinc: dict[str, Any], title: str, badge: str):
    """Render crisp phi=0 Poincare cross-section overlaid on target plasma boundary."""
    Rb = plot_poinc["Rb"]
    Zb = plot_poinc["Zb"]
    ax.plot(np.append(Rb, Rb[0]), np.append(Zb, Zb[0]), "k--", linewidth=1.6, label="Target LCFS", zorder=5)

    r_tr = plot_poinc["r_tr"]
    z_tr = plot_poinc["z_tr"]
    colors = ["#0B3C5D", "#1F77B4", "#17BECF", "#2CA02C", "#FF7F0E", "#D62728"]
    for j in range(r_tr.shape[1]):
        rj, zj = r_tr[:, j], z_tr[:, j]
        ok = np.isfinite(rj) & np.isfinite(zj)
        if np.any(ok):
            ax.scatter(rj[ok], zj[ok], s=6.0, color=colors[j % len(colors)], alpha=0.88, linewidths=0.0, zorder=4)

    ax.scatter([plot_poinc["R_ax"]], [plot_poinc["Z_ax"]], marker="*", s=110, color="#D62728", edgecolor="black", linewidth=0.5, zorder=6, label="Vac. Axis")
    # Expand top y-limit so the white metrics badge sits strictly above the plasma LCFS with zero overlap!
    z_min, z_max = float(np.min(Zb)), float(np.max(Zb))
    z_span = max(z_max - z_min, 1e-4)
    r_min, r_max = float(np.min(Rb)), float(np.max(Rb))
    r_pad = max(0.10 * (r_max - r_min), 0.015)
    ax.set_xlim(r_min - r_pad, r_max + r_pad)
    ax.set_ylim(z_min - 0.10 * z_span, z_max + 0.42 * z_span)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("R [m]", fontsize=9)
    ax.set_ylabel("Z [m]", fontsize=9)
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.set_title(title, fontsize=10.5, fontweight="bold")
    ax.text(
        0.03, 0.97, badge, transform=ax.transAxes, ha="left", va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#BBBBBB", alpha=0.95),
        zorder=10,
    )


def render_all_figures(fig_dir: Path, fig1_data: list[dict], fig2_data: dict, fig3_data: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # -------------------------------------------------------------------------
    # Figure 1: External Non-QUASR DESC Built-ins (HSX, Precise QA, Precise QH)
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(18.5, 10.8), facecolor="white")
    fig.suptitle(
        "External Non-QUASR Stellarators (Zero Training Overlap): Learned REGCOIL Flow + 40-Step LM vs. Classical REGCOIL",
        fontsize=14, fontweight="bold", y=0.98,
    )
    for col, item in enumerate(fig1_data):
        ax3d = fig.add_subplot(2, 3, col + 1, projection="3d")
        fm_s = item["flow_summary"]
        rc_s = item["regcoil_summary"]
        g_fm = fm_s.get("physical_gates") or {}
        g_fm_str = f"{sum(bool(v) for v in g_fm.values())}/{len(g_fm)} gates" if g_fm else ("ALL gates" if fm_s.get("all_physical_gates_passed") else "GATE FAIL")
        _plot_3d_coilset_on_ax(
            ax3d, item["r_cos"], item["z_sin"], item["flow_coils"][0], item["flow_coils"][1], item["flow_coils"][2],
            nfp=item["nfp"], sym=True, elev=26, azim=35,
            title=f"{item['pretty_name']} (nfp={item['nfp']}, nc={item['ncoils']})",
            subtitle=(
                f"{item['flow_tag']}: score={fm_s['score']:.3f} ({'PHYS' if fm_s['physically_valid_strict'] else 'FAIL'}), "
                f"fe={fm_s['fe_max']:.4f}, {g_fm_str}\n"
                f"REGCOIL+40LM: score={rc_s['score']:.3f} ({'PHYS' if rc_s['physically_valid_strict'] else 'FAIL'}), "
                f"fe={rc_s['fe_max']:.4f}"
            ),
        )
        ax2d = fig.add_subplot(2, 3, 3 + col + 1)
        p_fm = fm_s["poincare"]
        fb = fm_s["free_boundary_vmec"] or {}
        iotas = [x for x in p_fm["iota_est_per_surface"] if x is not None]
        iota_med = f"{np.median(iotas):.3f}" if iotas else "N/A"
        fe_fb = f"{fb['fe_free_max']:.4f}" if fb.get("fe_free_max") is not None else "N/A"
        badge = (
            f"150-Transit Poincare (Flow)\n"
            f"Confined: {sum(p_fm['confined_per_surface'])}/{p_fm['n_surfaces']} ({p_fm['confined_fraction']*100:.0f}%)\n"
            f"Median iota: {iota_med}\n"
            f"Free-Bdry VMEC: {'OK' if fb.get('vmec_converged') else 'N/A'} (fe_free={fe_fb})\n"
            f"REGCOIL Poincare: {sum(rc_s['poincare']['confined_per_surface'])}/{rc_s['poincare']['n_surfaces']}"
        )
        _plot_poincare_on_ax(ax2d, item["flow_poinc_plot"], f"{item['pretty_name']} — phi=0 Poincare", badge)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    p1 = fig_dir / "fig1_external_desc_coils.png"
    fig.savefig(p1, dpi=220)
    plt.close(fig)
    saved.append(str(p1))

    # -------------------------------------------------------------------------
    # Figure 2: Multi-Basin Generative Diversity on Same Unseen Holdout QI Plasma
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(20.5, 10.2), facecolor="white")
    fig.suptitle(
        f"True Multi-Basin Generative Diversity (ZERO Downstream Optimizer) — Unseen Holdout QI Plasma {fig2_data['shape_id']} "
        f"(nfp={fig2_data['nfp']}, nc={fig2_data['ncoils']})",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    basins = fig2_data["basins"]  # 4 distinct 7-gate-valid basins
    ch_mat = np.asarray(fig2_data["chamfer_matrix_over_a"], dtype=np.float64)
    labels_b = ["Basin A", "Basin B", "Basin C", "Basin D"]
    b_colors = ["#D62728", "#1F77B4", "#2CA02C", "#9467BD"]

    for col in range(len(basins)):
        ax3d = fig.add_subplot(2, 4, col + 1, projection="3d")
        b = basins[col]
        ch_to_a = ch_mat[0, col]
        _plot_3d_coilset_on_ax(
            ax3d, fig2_data["r_cos"], fig2_data["z_sin"], b["cx"], b["cy"], b["cz"],
            nfp=fig2_data["nfp"], sym=True, elev=28, azim=38,
            title=f"{labels_b[col]} (7/7 Gates, 0-Step Flow)",
            subtitle=(
                f"fe={b['fe_max']:.4f}, cc={b['cc']:.2f}a, cp={b['cp']:.2f}a\n"
                f"d_perp={b['max_dperp_over_a']:.2f}a | Chamfer to A: {ch_to_a:.2f} a"
            ),
        )

    # Row 2 Col 1: Direct overlay of unique half-period coils from all 4 basins!
    ax_ov = fig.add_subplot(2, 4, 5, projection="3d")
    all_ov = []
    for col, b in enumerate(basins):
        pts_u, _, _, _ = rb.eval_fourier_coils(b["cx"], b["cy"], b["cz"], n_pts=96)
        all_ov.append(pts_u.reshape(-1, 3))
        for ci in range(pts_u.shape[0]):
            c = np.vstack([pts_u[ci], pts_u[ci, :1]])
            lbl = labels_b[col] if ci == 0 else None
            ax_ov.plot(c[:, 0], c[:, 1], c[:, 2], color=b_colors[col], linewidth=1.8, alpha=0.88, label=lbl)
    ov_cat = np.vstack(all_ov)
    ctr = 0.5 * (ov_cat.min(axis=0) + ov_cat.max(axis=0))
    rad = 0.55 * float(np.max(ov_cat.max(axis=0) - ov_cat.min(axis=0)))
    ax_ov.set_xlim(ctr[0] - rad, ctr[0] + rad)
    ax_ov.set_ylim(ctr[1] - rad, ctr[1] + rad)
    ax_ov.set_zlim(ctr[2] - rad, ctr[2] + rad)
    ax_ov.set_box_aspect((1.0, 1.0, 1.0))
    ax_ov.view_init(elev=22, azim=42)
    ax_ov.set_axis_off()
    ax_ov.legend(loc="upper right", fontsize=8.0, frameon=True)
    ax_ov.set_title("Half-Period Overlay (A vs B vs C vs D)", fontsize=10.5, fontweight="bold")

    # Row 2 Col 2: Pairwise 3D Symmetric Chamfer Matrix Heatmap
    ax_hm = fig.add_subplot(2, 4, 6)
    im = ax_hm.imshow(ch_mat, cmap="YlOrRd", vmin=0.0, vmax=max(0.8, float(ch_mat.max())))
    ax_hm.set_xticks(range(len(basins)))
    ax_hm.set_yticks(range(len(basins)))
    ax_hm.set_xticklabels(labels_b[: len(basins)], fontsize=9)
    ax_hm.set_yticklabels(labels_b[: len(basins)], fontsize=9)
    for r_i in range(len(basins)):
        for c_i in range(len(basins)):
            val = ch_mat[r_i, c_i]
            ax_hm.text(
                c_i, r_i, f"{val:.2f}a", ha="center", va="center",
                color="white" if val > 0.55 * max(0.8, float(ch_mat.max())) else "black",
                fontsize=9.5, fontweight="bold",
            )
    ax_hm.set_title("Gauge-Invariant 3D Chamfer [a]", fontsize=10.5, fontweight="bold")
    fig.colorbar(im, ax=ax_hm, fraction=0.046, pad=0.04)

    # Row 2 Col 3 & 4: 150-Transit Poincare + Free-Boundary VMEC++/QI for Basin A & Basin B
    tgt_qi = fig2_data["target_constellaration"].get("qi")
    tgt_qi_s = f"{tgt_qi:.4f}" if tgt_qi is not None else "N/A"
    for k_p, (slot, b_key, b_title) in enumerate([(7, "basin_a", "Basin A — phi=0 Poincare"), (8, "basin_b", "Basin B — phi=0 Poincare")]):
        ax_p = fig.add_subplot(2, 4, slot)
        s_p = fig2_data[f"{b_key}_physics"]
        p_d = s_p["poincare"]
        fb = s_p["free_boundary_vmec"] or {}
        qi_s = f"{fb['qi_free']:.4f}" if fb.get("qi_free") is not None else "N/A"
        iot_s = f"{fb['iota_edge_free']:.3f}" if fb.get("iota_edge_free") is not None else "N/A"
        fe_s = f"{fb['fe_free_max']:.4f}" if fb.get("fe_free_max") is not None else "N/A"
        badge = (
            f"150-Transit Poincare (0-Step Flow)\n"
            f"Confined: {sum(p_d['confined_per_surface'])}/{p_d['n_surfaces']} ({p_d['confined_fraction']*100:.0f}%)\n"
            f"VMEC++: {'OK' if fb.get('vmec_converged') else 'N/A'} | fe_free={fe_s}\n"
            f"iota_edge={iot_s} | QI_free={qi_s}\n"
            f"(Target QI={tgt_qi_s})"
        )
        _plot_poincare_on_ax(ax_p, fig2_data[f"{b_key}_poinc_plot"], b_title, badge)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    p2 = fig_dir / "fig2_multibasin_diversity.png"
    fig.savefig(p2, dpi=220)
    plt.close(fig)
    saved.append(str(p2))

    # -------------------------------------------------------------------------
    # Figure 3: 0.27s Zero-Retraining Planarity-Steered Flow on Unseen QI Plasmas
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(18.5, 10.6), facecolor="white")
    fig.suptitle(
        "Zero-Retraining Planarity-Steered Flow Matching (0.27 s, ZERO Downstream Optimizer) on Unseen QI Plasmas",
        fontsize=14, fontweight="bold", y=0.98,
    )
    for row, item in enumerate(fig3_data):
        ref_dperp = item["ref_dperp_over_a"]
        fl_s = item["flow_summary"]
        delta_pct = 100.0 * (fl_s["max_dperp_over_a"] / max(ref_dperp, 1e-6) - 1.0)

        ax_r = fig.add_subplot(2, 3, row * 3 + 1, projection="3d")
        _plot_3d_coilset_on_ax(
            ax_r, item["r_cos"], item["z_sin"], item["ref_coils"][0], item["ref_coils"][1], item["ref_coils"][2],
            nfp=item["nfp"], sym=True, elev=26, azim=35,
            title=f"{item['pretty_name']} — Reference 3D Coils",
            subtitle=f"max d_perp = {ref_dperp:.3f} a | sigma_3 = {item['ref_sigma3_over_a']:.3f} a",
        )

        ax_f = fig.add_subplot(2, 3, row * 3 + 2, projection="3d")
        g_pl = fl_s.get("physical_gates") or {}
        g_pl_str = f"{sum(bool(v) for v in g_pl.values())}/{len(g_pl)} Gates" if g_pl else "Gates?"
        _plot_3d_coilset_on_ax(
            ax_f, item["r_cos"], item["z_sin"], item["flow_coils"][0], item["flow_coils"][1], item["flow_coils"][2],
            nfp=item["nfp"], sym=True, elev=26, azim=35,
            title=f"0.27 s Planarity-Steered Flow (w_planar=10)",
            subtitle=(
                f"max d_perp = {fl_s['max_dperp_over_a']:.3f} a ({delta_pct:+.0f}% vs ref), sigma_3 = {fl_s['max_sigma3_over_a']:.3f} a\n"
                f"fe = {fl_s['fe_max']:.4f}, {g_pl_str}, {item['dt_ms']:.0f} ms (ZERO LM/DESC)"
            ),
        )

        ax_p = fig.add_subplot(2, 3, row * 3 + 3)
        p_d = fl_s["poincare"]
        fb = fl_s["free_boundary_vmec"] or {}
        qi_s = f"{fb['qi_free']:.4f}" if fb.get("qi_free") is not None else "N/A"
        iot_s = f"{fb['iota_edge_free']:.3f}" if fb.get("iota_edge_free") is not None else "N/A"
        fe_s = f"{fb['fe_free_max']:.4f}" if fb.get("fe_free_max") is not None else "N/A"
        tgt_p = item.get("target_physics") or {}
        tgt_qi_s = f"{tgt_p['qi']:.4f}" if (tgt_p.get("qi") is not None and tgt_p["qi"] < 1e5) else "N/A"
        badge = (
            f"150-Transit Poincare (0.27s Steered Flow)\n"
            f"Confined: {sum(p_d['confined_per_surface'])}/{p_d['n_surfaces']} ({p_d['confined_fraction']*100:.0f}%)\n"
            f"VMEC++: {'OK' if fb.get('vmec_converged') else 'N/A'} | fe_free={fe_s}\n"
            f"iota_edge={iot_s} | QI_free={qi_s}\n"
            f"(Target iota={tgt_p.get('iota_edge', 0):.3f}, QI={tgt_qi_s})"
        )
        _plot_poincare_on_ax(ax_p, item["flow_poinc_plot"], f"{item['pretty_name']} — phi=0 Poincare", badge)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.95])
    p3 = fig_dir / "fig3_planar_qi_027s.png"
    fig.savefig(p3, dpi=220)
    plt.close(fig)
    saved.append(str(p3))

    return saved


# =============================================================================
# Main Driver
# =============================================================================


def main() -> int:
    parser = argparse.ArgumentParser(description="Skeptic-Killer Novelty Validation & Visualization Suite")
    parser.add_argument("--cpu-bench-worker", action="store_true", help="Internal worker flag for 1-core CPU timing")
    parser.add_argument("--gen2-ckpt", type=str, default=str(paths.ARTIFACTS_DIR / "checkpoints" / "fm_gen2_phys_align.pkl"))
    parser.add_argument("--gen3-ckpt", type=str, default=str(paths.ARTIFACTS_DIR / "checkpoints" / "fm_gen3_maxmargin_hit.pkl"))
    parser.add_argument("--out", type=str, default=str(paths.ARTIFACTS_DIR / "eval_runs" / "fm_novelty_validation.json"))
    parser.add_argument("--fig-dir", type=str, default=str(paths.ARTIFACTS_DIR / "figures"))
    parser.add_argument("--cpu-out", type=str, default=str(paths.ARTIFACTS_DIR / "eval_runs" / "_cpu_bench_tmp.json"))
    parser.add_argument("--resume", action="store_true", help="Reuse completed stage JSON caches if present")
    args = parser.parse_args()

    if args.cpu_bench_worker:
        return run_cpu_bench_worker(Path(args.gen3_ckpt), Path(args.cpu_out))

    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    from desc.equilibrium import Equilibrium

    t_all = time.time()
    print(f"[Validate] JAX devices: {jax.devices()}", flush=True)
    gen2_ckpt = Path(args.gen2_ckpt)
    gen3_ckpt = Path(args.gen3_ckpt)
    stage_dir = paths.ARTIFACTS_DIR / "eval_runs" / "_val_stages"
    stage_dir.mkdir(parents=True, exist_ok=True)
    ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    planar_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    jax_lm_getter = rb.make_frozen_jax_lm_optimizer()

    # =========================================================================
    # CHECK 2B: Honest 1-Core CPU Timing Benchmark (clean isolated subprocess!)
    # =========================================================================
    st_2b = stage_dir / "stage_2b_cpu.json"
    if args.resume and st_2b.exists():
        print("\n================ [CHECK 2B] Loaded cached 1-Core CPU Timing ================", flush=True)
        cpu_bench_res = json.loads(st_2b.read_text(encoding="utf-8"))
    else:
        print("\n================ [CHECK 2B] 1-Core CPU Latency Benchmark ================", flush=True)
        cpu_tmp = Path(args.cpu_out)
        env_cpu = dict(os.environ)
        env_cpu["JAX_PLATFORMS"] = "cpu"
        env_cpu["CUDA_VISIBLE_DEVICES"] = ""
        env_cpu["OMP_NUM_THREADS"] = "1"
        env_cpu["OPENBLAS_NUM_THREADS"] = "1"
        env_cpu["MKL_NUM_THREADS"] = "1"
        env_cpu["NUMEXPR_NUM_THREADS"] = "1"
        cmd_cpu = [
            sys.executable, str(Path(__file__).resolve()),
            "--cpu-bench-worker", "--gen3-ckpt", str(gen3_ckpt), "--cpu-out", str(cpu_tmp),
        ]
        proc = subprocess.run(cmd_cpu, env=env_cpu, check=True)
        assert proc.returncode == 0 and cpu_tmp.exists()
        cpu_bench_res = json.loads(cpu_tmp.read_text(encoding="utf-8"))
        cpu_tmp.unlink(missing_ok=True)
        st_2b.write_text(json.dumps(cpu_bench_res, indent=2), encoding="utf-8")

    # =========================================================================
    # CHECK 2A: Compute-Matched Ablation on ALL 64 OOD-Bench v1.1 Equilibria
    # =========================================================================
    print("\n================ [CHECK 2A] Compute-Matched Ablation (OOD-Bench 64) ================", flush=True)
    st_2a_circ = stage_dir / "stage_2a_circ.json"
    if args.resume and st_2a_circ.exists():
        print("  [Resume] Loaded cached OOD-Circ+28Adam results.", flush=True)
        circ_adam_res = json.loads(st_2a_circ.read_text(encoding="utf-8"))
    else:
        pred_circ_adam, circ_stats = make_compute_matched_classical_predictor(
            gen2_ckpt, "circular_offset", k_select=8, steer_steps=28, steer_lr=0.06, pert_sigma=0.20, tighten_loose_reqs=True
        )
        print("\n--- [2A.1] circular_offset + K=8 28-step Preconditioned Latent-Adam (OOD 64) ---", flush=True)
        circ_adam_res, _ = eval_suite_tier_a(ood_instances, "OOD-Circ+28Adam", pred_circ_adam, jax_lm_getter)
        circ_adam_res["roundtrip_chamfer_over_a_samples"] = circ_stats["roundtrip_chamfer_over_a_samples"]
        circ_adam_res["base_ms_median"] = float(np.median(circ_stats["base_ms_list"]))
        circ_adam_res["adam_ms_median"] = float(np.median(circ_stats["adam_ms_list"]))
        st_2a_circ.write_text(json.dumps(circ_adam_res, indent=2), encoding="utf-8")
        print(
            f"  [SUMMARY Circ+28Adam] s0 phys={circ_adam_res['by_step']['step_0']['overall']['physically_valid_strict']:.3f} "
            f"| s40 phys={circ_adam_res['by_step']['step_40']['overall']['physically_valid_strict']:.3f} "
            f"mean={circ_adam_res['by_step']['step_40']['overall']['mean_score']:.3f} "
            f"Lk={circ_adam_res['by_step']['step_40']['overall']['linking_pass_rate']:.3f} "
            f"(rt_chamfer={np.max(circ_stats['roundtrip_chamfer_over_a_samples']):.2e}a)",
            flush=True,
        )

    st_2a_reg = stage_dir / "stage_2a_reg.json"
    if args.resume and st_2a_reg.exists():
        print("  [Resume] Loaded cached OOD-REGCOIL+28Adam results.", flush=True)
        reg_adam_res = json.loads(st_2a_reg.read_text(encoding="utf-8"))
    else:
        pred_reg_adam, reg_stats = make_compute_matched_classical_predictor(
            gen2_ckpt, "regcoil_sweep", k_select=8, steer_steps=28, steer_lr=0.06, pert_sigma=0.20, tighten_loose_reqs=True
        )
        print("\n--- [2A.2] regcoil_sweep + K=8 28-step Preconditioned Latent-Adam (OOD 64) ---", flush=True)
        reg_adam_res, _ = eval_suite_tier_a(ood_instances, "OOD-REGCOIL+28Adam", pred_reg_adam, jax_lm_getter)
        reg_adam_res["roundtrip_chamfer_over_a_samples"] = reg_stats["roundtrip_chamfer_over_a_samples"]
        reg_adam_res["base_ms_median"] = float(np.median(reg_stats["base_ms_list"]))
        reg_adam_res["adam_ms_median"] = float(np.median(reg_stats["adam_ms_list"]))
        st_2a_reg.write_text(json.dumps(reg_adam_res, indent=2), encoding="utf-8")
        print(
            f"  [SUMMARY REGCOIL+28Adam] s0 phys={reg_adam_res['by_step']['step_0']['overall']['physically_valid_strict']:.3f} "
            f"| s40 phys={reg_adam_res['by_step']['step_40']['overall']['physically_valid_strict']:.3f} "
            f"mean={reg_adam_res['by_step']['step_40']['overall']['mean_score']:.3f} "
            f"Lk={reg_adam_res['by_step']['step_40']['overall']['linking_pass_rate']:.3f} "
            f"(rt_chamfer={np.max(reg_stats['roundtrip_chamfer_over_a_samples']):.2e}a)",
            flush=True,
        )

    # =========================================================================
    # CHECK 3: Real Free-Boundary Physics (150-Transit Poincare + VMEC++/QI)
    # =========================================================================
    print("\n================ [CHECK 3] Real Free-Boundary Physics Verification ================", flush=True)
    pred_gen3_unsteered, _, _ = make_fm_predictor(
        gen3_ckpt, n_steps=12, method="heun", k_select=1, steer_steps=0, use_final_ema=True, tighten_loose_reqs=True
    )
    pred_gen2_m3, sample_gen2_m3, _ = make_fm_predictor(
        gen2_ckpt, n_steps=12, method="heun", k_select=8, steer_steps=28, steer_lr=0.06, use_final_ema=True, tighten_loose_reqs=True
    )

    ood_by_id = {inst.instance_id: (i, inst) for i, inst in enumerate(ood_instances)}
    physics_verifications: dict[str, Any] = {}
    fig1_data: list[dict[str, Any]] = []

    # 3.1 External Non-QUASR DESC Built-ins: HSX, Precise QA, Precise QH
    st_3_ext = stage_dir / "stage_3_ext.pkl"
    if args.resume and st_3_ext.exists():
        print("  [Resume] Loaded cached Check 3.1 External DESC Built-ins.", flush=True)
        with st_3_ext.open("rb") as f:
            c31 = pickle.load(f)
        physics_verifications.update(c31["physics_verifications"])
        fig1_data = c31["fig1_data"]
    else:
        ext_specs = [
            ("desc_hsx_qa_qh", "HSX (QH)", "m3", "Flow M3+40LM"),
            ("desc_precise_qa_qa_qh", "Precise QA", "unsteered", "Pure Flow (13ms)+40LM"),
            ("desc_precise_qh_qa_qh", "Precise QH", "m3", "Flow M3+40LM"),
        ]
        ext_pv: dict[str, Any] = {}
        for inst_id, pretty, mode_fl, flow_tag in ext_specs:
            i_idx, inst = ood_by_id[inst_id]
            dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, inst.nfp, inst.sym)
            runner = jax_lm_getter(inst.nfp, inst.ncoils, coil_order=7, sym=inst.sym)

            # Flow init (exact same deterministic seed `1000 + i_idx` as OOD-Bench!) + 40-step LM
            pred_fn = pred_gen3_unsteered if mode_fl == "unsteered" else pred_gen2_m3
            (cx0, cy0, cz0, cur0), _ = pred_fn(
                inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + i_idx, minor_radius=inst.minor_radius
            )
            cxs, cys, czs, curs, _ = runner(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, inst.reqs, checkpoints=(0, 5, 15, 40))[40]
            fl_sum, fl_poinc_plot = run_full_physics_verification(
                f"{inst_id}__{flow_tag}", inst.r_cos, inst.z_sin, inst.nfp, inst.sym, inst.reqs,
                cxs, cys, czs, curs, run_vmec=True, n_transits=150, need_plot=True,
            )

            # Classical REGCOIL init + 40-step LM for direct side-by-side comparison (no scatter plot needed)
            rcx0, rcy0, rcz0, rcur0, _ = rb.regcoil_lambda_sweep_init(eq, ncoils=inst.ncoils, reqs=inst.reqs, coil_order=7)
            rcxs, rcys, rczs, rcurs, _ = runner(rcx0, rcy0, rcz0, rcur0, xyz_lm, n_lm, a_lm, inst.reqs, checkpoints=(0, 5, 15, 40))[40]
            rc_sum, _ = run_full_physics_verification(
                f"{inst_id}__REGCOIL+40LM", inst.r_cos, inst.z_sin, inst.nfp, inst.sym, inst.reqs,
                rcxs, rcys, rczs, rcurs, run_vmec=True, n_transits=150, need_plot=False,
            )
            tgt_c = _eval_target_constellaration(inst.r_cos, inst.z_sin, inst.nfp, inst.sym)
            ext_pv[inst_id] = {
                "target_constellaration": tgt_c,
                "flow": fl_sum,
                "regcoil": rc_sum,
            }
            fig1_data.append(
                {
                    "instance_id": inst_id,
                    "pretty_name": pretty,
                    "flow_tag": flow_tag,
                    "nfp": inst.nfp,
                    "ncoils": inst.ncoils,
                    "r_cos": inst.r_cos,
                    "z_sin": inst.z_sin,
                    "flow_coils": (cxs, cys, czs, curs),
                    "flow_summary": fl_sum,
                    "flow_poinc_plot": fl_poinc_plot,
                    "regcoil_summary": rc_sum,
                }
            )
        physics_verifications.update(ext_pv)
        with st_3_ext.open("wb") as f:
            pickle.dump({"physics_verifications": ext_pv, "fig1_data": fig1_data}, f)

    # 3.2 Zero-Retraining Planarity-Steered Flow (0.27 s, ZERO downstream optimizer!) on ho97119 & W7-X
    st_3_planar = stage_dir / "stage_3_planar.pkl"
    fig3_data: list[dict[str, Any]] = []
    if args.resume and st_3_planar.exists():
        print("  [Resume] Loaded cached Check 3.2 Planar-QI Steered Flow.", flush=True)
        with st_3_planar.open("rb") as f:
            c32 = pickle.load(f)
        physics_verifications.update(c32["physics_verifications"])
        fig3_data = c32["fig3_data"]
    else:
        print("\n--- [3.2] 0.27 s Zero-Retraining Planarity-Steered Flow (w_planar=10, ZERO LM/DESC) ---", flush=True)
        pred_planar, _, _ = make_fm_predictor(
            gen2_ckpt, n_steps=12, method="heun", k_select=16, steer_steps=40, steer_lr=0.06,
            w_planar=10.0, use_final_ema=True, tighten_loose_reqs=True,
        )
        planar_by_id = {inst.instance_id: inst for inst in planar_instances}
        pl_pv: dict[str, Any] = {}
        for p_id, pretty in [("qi_nfp5_nc6_ho97119", "QI nfp=5 (ho97119)"), ("desc_w7_x_planar_qi", "W7-X (nfp=5)")]:
            inst = planar_by_id[p_id]
            reqs_rel = np.asarray(inst.meta["reqs_relaxed"], dtype=np.float64)
            (cxp, cyp, czp, curp), pinfo = pred_planar(
                inst.r_cos, inst.z_sin, reqs_rel, inst.nfp, inst.ncoils, seed=2026, minor_radius=inst.minor_radius
            )
            fl_sum, fl_poinc_plot = run_full_physics_verification(
                f"{p_id}__PlanarFlow_027s", inst.r_cos, inst.z_sin, inst.nfp, inst.sym, reqs_rel,
                cxp, cyp, czp, curp, run_vmec=True, n_transits=150, need_plot=True,
            )
            ref_m = inst.meta["sanity_ref_metrics"]
            pl_pv[p_id] = {
                "target_physics": inst.meta.get("target_physics"),
                "ref_dperp_over_a": float(ref_m["max_dperp_over_a"]),
                "ref_sigma3_over_a": float(ref_m["max_sigma3_over_a"]),
                "dt_ms": float(pinfo["init_ms"]),
                "flow_planar_027s": fl_sum,
            }
            fig3_data.append(
                {
                    "instance_id": p_id,
                    "pretty_name": pretty,
                    "nfp": inst.nfp,
                    "ncoils": inst.ncoils,
                    "r_cos": inst.r_cos,
                    "z_sin": inst.z_sin,
                    "ref_coils": (inst.ref_cx, inst.ref_cy, inst.ref_cz, inst.ref_currents),
                    "ref_dperp_over_a": float(ref_m["max_dperp_over_a"]),
                    "ref_sigma3_over_a": float(ref_m["max_sigma3_over_a"]),
                    "target_physics": inst.meta.get("target_physics"),
                    "flow_coils": (cxp, cyp, czp, curp),
                    "flow_summary": fl_sum,
                    "flow_poinc_plot": fl_poinc_plot,
                    "dt_ms": float(pinfo["init_ms"]),
                }
            )
        physics_verifications.update(pl_pv)
        with st_3_planar.open("wb") as f:
            pickle.dump({"physics_verifications": pl_pv, "fig3_data": fig3_data}, f)

    # 3.3 Multi-Basin Generative Diversity on an Unseen Holdout QI Plasma (ZERO downstream optimizer!)
    print("\n--- [3.3] Multi-Basin Unseen Holdout QI Discovery (Basin A vs Basin B, ZERO optimizer!) ---", flush=True)
    mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))

    mb_candidates: list[tuple[float, dict[str, Any]]] = []
    for i_idx, rec in enumerate(mb_idx):
        p = f"mb_{rec['idx']:03d}"
        r_c = np.array(mb_d[f"{p}_r_cos"], dtype=np.float64)
        z_s = np.array(mb_d[f"{p}_z_sin"], dtype=np.float64)
        reqs_mb = np.array(mb_d[f"{p}_reqs"], dtype=np.float64)
        nf, nc, a_mb = int(rec["nfp"]), int(rec["ncoils"]), float(rec["minor_radius"])
        dsurf = rb.build_desc_surface(r_c, z_s, nfp=nf, sym=True)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)

        coils_k, _, _ = sample_gen2_m3(r_c, z_s, reqs_mb, nf, nc, K=16, seed=9000 + i_idx, minor_radius=a_mb)
        valids = []
        for k_j, (cx_k, cy_k, cz_k, cur_k) in enumerate(coils_k):
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=reqs_mb,
                nfp=nf, sym=True, surf_m=80, surf_n=80, coil_n=200,
                check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                axis_curve=ax_xyz, r_cos=r_c, z_sin=z_s,
            )
            if not (ev["strict"] and ev["all_physical_gates_passed"]):
                continue
            pts_u, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
            pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
            lk_ok = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nf, sym=True)["linking_passed"]
            out_ok = rb.check_coils_outside_plasma(pts_u, r_c, z_s, nfp=nf, sym=True)["coils_outside_plasma"]
            si_ok = rb.check_coil_self_intersection(pts_u, minor_radius=ev["minor_radius"])["no_self_intersection"]
            if lk_ok and out_ok and si_ok:
                valids.append(
                    {
                        "sample_idx": k_j, "cx": cx_k, "cy": cy_k, "cz": cz_k, "cur": cur_k, "pts_u": pts_u,
                        "fe_max": float(ev["max_normalized_field_error"]),
                        "cc": float(ev["min_normalized_coil_to_coil_distance"]),
                        "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
                        "cv": float(ev["max_normalized_coil_curvature"]),
                        "max_dperp_over_a": float(ev["planarity"]["max_dperp_over_a"]),
                    }
                )
        if len(valids) < 4:
            continue
        nv = len(valids)
        D = np.zeros((nv, nv), dtype=np.float64)
        for a_i in range(nv):
            for b_i in range(a_i + 1, nv):
                d_ab = rb.coilset_chamfer_distance(
                    valids[a_i]["pts_u"], valids[b_i]["pts_u"], nfp=nf, sym=True, n_arclength_pts=96, minor_radius=a_mb
                )
                D[a_i, b_i] = D[b_i, a_i] = d_ab

        # Pick best pair (Basin A, Basin B) balancing large 3D Chamfer separation AND tight actual field error (clean flux surfaces!)
        best_pair = (0, 1)
        best_pair_sc = -1.0
        for a_i in range(nv):
            for b_i in range(a_i + 1, nv):
                fe_pair = max(valids[a_i]["fe_max"], valids[b_i]["fe_max"])
                # Strongly favor pairs with crisp fe_max <= 0.035 AND Chamfer >= 0.45 a
                sc_p = D[a_i, b_i] / (0.025 + fe_pair)
                if sc_p > best_pair_sc:
                    best_pair_sc = sc_p
                    best_pair = (a_i, b_i)

        sel = [best_pair[0], best_pair[1]]
        while len(sel) < 4:
            rem = [u for u in range(nv) if u not in sel]
            nxt = max(rem, key=lambda u: min(D[u, s] for s in sel))
            sel.append(nxt)
        sub_D = D[np.ix_(sel, sel)]
        max_ab = float(sub_D[0, 1])
        min_pair = float(np.min(sub_D + np.eye(4) * 1e9))
        fe_ab = max(valids[sel[0]]["fe_max"], valids[sel[1]]["fe_max"])
        # Rank candidates for crisp physics demonstration: low actual fe_max + huge Chamfer + nfp >= 3 (faster/cleaner Poincare)
        cand_score = (max_ab + 0.4 * min_pair) / (0.02 + fe_ab) * (1.15 if nf >= 3 else 0.70)
        print(
            f"  [Scan MB #{i_idx:02d} {p}] nfp={nf} nc={nc} n_valid={nv}/16 "
            f"fe(A,B)=({valids[sel[0]]['fe_max']:.3f},{valids[sel[1]]['fe_max']:.3f}) "
            f"Ch(A,B)={max_ab:.3f}a min4={min_pair:.3f}a rank_score={cand_score:.2f}",
            flush=True,
        )
        mb_candidates.append(
            (
                cand_score,
                {
                    "shape_id": p, "rec": rec, "r_cos": r_c, "z_sin": z_s, "reqs": reqs_mb,
                    "nfp": nf, "ncoils": nc, "minor_radius": a_mb, "n_valid_out_of_16": nv,
                    "basins": [valids[s] for s in sel], "chamfer_matrix_over_a": sub_D.tolist(),
                },
            )
        )

    mb_candidates.sort(key=lambda x: x[0], reverse=True)
    assert len(mb_candidates) > 0, "Expected at least one Holdout Multi-Basin boundary with >=4 valid basins!"

    mb_c = None
    for rank_i, (r_sc, cand) in enumerate(mb_candidates[:6]):
        ba, bb = cand["basins"][0], cand["basins"][1]
        print(
            f"\n  [TRY MULTI-BASIN #{rank_i+1}] {cand['shape_id']} (nfp={cand['nfp']}, nc={cand['ncoils']}, "
            f"{cand['n_valid_out_of_16']}/16 valid, fe=({ba['fe_max']:.4f}, {bb['fe_max']:.4f}), "
            f"Chamfer(A,B)={cand['chamfer_matrix_over_a'][0][1]:.3f} a)",
            flush=True,
        )
        try:
            ba_sum, ba_plot = run_full_physics_verification(
                f"{cand['shape_id']}__BasinA_0StepFlow", cand["r_cos"], cand["z_sin"], cand["nfp"], True, cand["reqs"],
                ba["cx"], ba["cy"], ba["cz"], ba["cur"], run_vmec=True, n_transits=150, need_plot=True,
            )
            bb_sum, bb_plot = run_full_physics_verification(
                f"{cand['shape_id']}__BasinB_0StepFlow", cand["r_cos"], cand["z_sin"], cand["nfp"], True, cand["reqs"],
                bb["cx"], bb["cy"], bb["cz"], bb["cur"], run_vmec=True, n_transits=150, need_plot=True,
            )
            if ba_sum["poincare"]["confined_fraction"] >= 0.6 and bb_sum["poincare"]["confined_fraction"] >= 0.6:
                cand["target_constellaration"] = _eval_target_constellaration(cand["r_cos"], cand["z_sin"], cand["nfp"], True)
                cand["basin_a_physics"] = ba_sum
                cand["basin_a_poinc_plot"] = ba_plot
                cand["basin_b_physics"] = bb_sum
                cand["basin_b_poinc_plot"] = bb_plot
                mb_c = cand
                break
            else:
                print(f"    -> Skipping {cand['shape_id']} (confined_frac < 0.6 on one basin), trying next candidate...", flush=True)
        except Exception as e_mb:
            print(f"    -> Poincare/VMEC exception on {cand['shape_id']}: {str(e_mb)[:160]} — trying next candidate...", flush=True)
            continue

    assert mb_c is not None, "Failed to verify any top Multi-Basin candidate with >=60% Poincare confinement on both basins!"

    physics_verifications["holdout_multibasin_showcase"] = {
        "shape_id": mb_c["shape_id"],
        "nfp": mb_c["nfp"],
        "ncoils": mb_c["ncoils"],
        "reqs": mb_c["reqs"].tolist(),
        "n_valid_out_of_16": mb_c["n_valid_out_of_16"],
        "chamfer_matrix_over_a": mb_c["chamfer_matrix_over_a"],
        "target_constellaration": mb_c["target_constellaration"],
        "basin_a": ba_sum,
        "basin_b": bb_sum,
        "all_4_basins_brief": [
            {k: b[k] for k in ("sample_idx", "fe_max", "cc", "cp", "cv", "max_dperp_over_a")} for b in mb_c["basins"]
        ],
    }

    # =========================================================================
    # CHECK 4: Render 3 Publication-Grade 3D Coil + Poincare PNGs
    # =========================================================================
    print("\n================ [CHECK 4] Rendering Publication-Grade Figures ================", flush=True)
    saved_figs = render_all_figures(Path(args.fig_dir), fig1_data, mb_c, fig3_data)
    for fp in saved_figs:
        print(f"  [Figure] Saved {fp}", flush=True)

    report = {
        "elapsed_s": round(time.time() - t_all, 1),
        "check_2b_cpu_1core_timing": cpu_bench_res,
        "check_2a_compute_matched_ablation_ood64": {
            "circular_offset_plus_k8_28adam": circ_adam_res,
            "regcoil_sweep_plus_k8_28adam": reg_adam_res,
        },
        "check_3_real_free_boundary_physics": physics_verifications,
        "check_4_figures": saved_figs,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved full novelty validation report to {out_p} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
