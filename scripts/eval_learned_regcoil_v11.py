#!/usr/bin/env python3
"""Evaluate any trained 3D Surface-Cloud Flow-Matching checkpoint on ALL frozen v1.1 Benchmark Suites.

Evaluates strictly against the EXACT same frozen v1.1 suites & evaluation functions as
`run_phase3_id_ood_init_baselines.py` (apples-to-apples with BASELINE_SCOREBOARD.md):
  1. ID-Bench v1.1 (60 unique boundaries): 0, 5, 15, 40-step Tier-A JAX LM + all 7 physical gates
  2. ID-Bench v1.1 Pass@K (K=16): strict & physically_valid Pass@1/4/16 + stratum & unconditional Chamfer
  3. ID-Holdout-MultiBasin (30 unseen boundaries): K=16 Mode Recall, Precision & Basin Coverage @0.25/0.35/0.50a
  4. OOD-Bench v1.1 (64 de-confounded equilibria): 100% support across all 4 axes + Tier-A JAX LM + 7 gates
  5. Optional (--with-simsopt): Init-Bench Tier B1 real SIMSOPT L-BFGS on exact 20-shape subset
  6. Optional (--with-desc): Init-Bench Tier B2 real DESC ESS (maxiter=400) on exact 20-shape subset

Supports both pure unsteered ODE sampling (`--k-select 1`) AND M3 inference-time physics steering /
best-of-K selection (`--k-select 8/16`, `--steer-steps`, `--steer-lr`, `--cfg-scale`, `--temp`).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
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
from scripts.run_phase3_id_ood_init_baselines import (
    _extract_surf_points_for_lm,
    _spearman_tier_correlation,
    _summarize_eval_records,
    load_id_eval_instances,
)


def make_fm_predictor(
    ckpt_path: Path,
    n_steps: int = 12,
    method: str = "heun",
    cfg_scale: float = 1.0,
    temp: float = 1.0,
    k_select: int = 1,
    steer_steps: int = 0,
    steer_lr: float = 0.04,
    guide_scale: float = 0.0,
    fk_beta: float = 0.0,
    fk_churn: float = 0.08,
    w_planar: float = 0.0,
    use_final_ema: bool = False,
    tighten_loose_reqs: bool = True,
):
    """Load trained Surface-Cloud FM checkpoint and build fast JIT sampler (+ optional M3 physics steering)."""
    import jax
    import jax.numpy as jnp

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    raw_p = ckpt["params_ema_final"] if (use_final_ema and "params_ema_final" in ckpt) else ckpt["params_ema"]
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)
    neutral_req = np.array([0.45, 0.75, 4.0, 0.02], dtype=np.float32)

    need_phys = (k_select > 1 or steer_steps > 0 or guide_scale > 0.0 or fk_beta > 0.0)
    eval_phys_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48) if need_phys else None

    def _pad_nc(arr: np.ndarray, nc: int) -> np.ndarray:
        out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
        out[:nc] = arr[:nc]
        return out

    # Cache JIT sampler by (K, n_steps, method, do_steer)
    sampler_cache: dict[tuple[int, int, str, bool], Any] = {}

    def _get_sampler(K: int, do_steer: bool):
        key_c = (int(K), int(n_steps), str(method), bool(do_steer))
        if key_c in sampler_cache:
            return sampler_cache[key_c]

        @jax.jit
        def _sample_k(sf, sze, ctx, phi, msk, nfp_i, glob_c, glob_u, z0, ax_c, s_xyz, s_nrm, a_n, reqs_j, rng_k):
            base_1 = scfm.make_base_local_from_ctx_jax(ctx) if cfg.get("residual_base", False) else jnp.zeros((scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)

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

            if (guide_scale > 0.0 or fk_beta > 0.0) and eval_phys_one is not None:
                x_std = scfm.sample_flow_ode_guided(
                    params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0 * jnp.float32(temp),
                    cfg=cfg, potential_x_fn=_pot_x, n_steps=n_steps, method=method, cfg_scale=cfg_scale,
                    glob_uncond=glob_u if cfg_scale != 1.0 else None,
                    guide_scale=guide_scale, fk_beta=fk_beta, fk_churn=fk_churn, rng_key=rng_k,
                )
            else:
                x_std = scfm.sample_flow_ode(
                    params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0 * jnp.float32(temp),
                    cfg=cfg, n_steps=n_steps, method=method, cfg_scale=cfg_scale,
                    glob_uncond=glob_u if cfg_scale != 1.0 else None,
                )

            if do_steer and steer_steps > 0 and eval_phys_one is not None:
                # Preconditioned Adam with cosine LR in standardized `x_std` space (glides down Biot-Savart valley!)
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
            if eval_phys_one is not None:
                scores = jax.vmap(_pot_x)(x_std)
            else:
                scores = jnp.zeros((K,), jnp.float32)
            return loc, scores

        sampler_cache[key_c] = _sample_k
        return _sample_k

    # Warm-up compile for K=k_select and K=16 so inference latency is warm & fair!
    for k_warm in sorted(set([max(1, k_select), 16])):
        fn = _get_sampler(k_warm, steer_steps > 0)
        z_w = jnp.zeros((k_warm, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        out_w, _ = fn(
            jnp.zeros((scfm.N_SURF, scfm.D_SURF), jnp.float32),
            jnp.zeros((scfm.N_SURF,), jnp.float32),
            jnp.zeros((scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32),
            jnp.zeros((scfm.NC_MAX,), jnp.float32),
            jnp.ones((scfm.NC_MAX,), jnp.bool_),
            jnp.int32(3),
            jnp.zeros((scfm.D_GLOB,), jnp.float32),
            jnp.zeros((scfm.D_GLOB,), jnp.float32),
            z_w,
            jnp.ones((scfm.NC_MAX, 2), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.float32(0.15),
            jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32),
            jax.random.PRNGKey(0),
        )
        out_w.block_until_ready()

    def sample_coilsets(
        r_cos: np.ndarray,
        z_sin: np.ndarray,
        reqs: np.ndarray,
        nfp: int,
        ncoils: int,
        K: int = 1,
        seed: int = 0,
        minor_radius: float | None = None,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray, float]:
        """Generate K coilsets for ANY (M, N) boundary, ANY nfp >= 1, and ANY 2 <= nc <= 12."""
        t0 = time.perf_counter()
        # Physically clean conditioning floor: when a target is ultra-loose (e.g. req_cc=0.05, req_fe=1.0),
        # requesting clean well-separated low-fe coils ALWAYS satisfies the looser spec with margin!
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
        glob_c = scfm.make_global_cond(rq_cond, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])
        glob_u = scfm.make_global_cond(neutral_req, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])
        ctx_p = _pad_nc(ctx, ncoils)
        phi_p = _pad_nc(phi_c, ncoils)
        ax_p = _pad_nc(ax_c, ncoils)
        msk = np.arange(scfm.NC_MAX) < int(ncoils)

        fn = _get_sampler(int(K), steer_steps > 0)
        k_z, k_fk = jax.random.split(jax.random.PRNGKey(int(seed)))
        z0 = jax.random.normal(k_z, (int(K), scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        loc_k, sc_k = fn(
            jnp.asarray(cl["surf_feats"]),
            jnp.asarray(cl["surf_ze"]),
            jnp.asarray(ctx_p),
            jnp.asarray(phi_p),
            jnp.asarray(msk),
            jnp.int32(nfp),
            jnp.asarray(glob_c),
            jnp.asarray(glob_u),
            z0,
            jnp.asarray(ax_p),
            jnp.asarray(cl["surf_xyz"]),
            jnp.asarray(cl["surf_nrm"]),
            jnp.float32(cl["minor_radius_n"]),
            jnp.asarray(rq_cond, jnp.float32),
            k_fk,
        )
        loc_k.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        coils_list = [
            scfm.local_to_desc_coils(
                loc_np[j, :ncoils], ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            for j in range(int(K))
        ]
        return coils_list, sc_np, dt_ms

    def predict_best(r_cos, z_sin, reqs, nfp, ncoils, seed: int = 0, minor_radius: float | None = None):
        coils_k, sc_k, dt_ms = sample_coilsets(
            r_cos, z_sin, reqs, nfp, ncoils, K=max(1, k_select), seed=seed, minor_radius=minor_radius
        )
        best_j = int(np.argmin(sc_k)) if len(sc_k) > 1 else 0
        return coils_k[best_j], {"supported": True, "init_ms": dt_ms, "k_select": k_select}

    return predict_best, sample_coilsets, cfg


def eval_suite_tier_a(
    instances: list[rb.BenchmarkInstance],
    suite_name: str,
    predict_best,
    jax_lm_getter,
    checkpoints: tuple[int, ...] = (0, 5, 15, 40),
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    from desc.equilibrium import Equilibrium

    step_records: dict[int, list[dict[str, Any]]] = {s: [] for s in checkpoints}
    init_cache: dict[str, dict[str, Any]] = {}
    steps_to_feas: list[int] = []
    wall_to_feas: list[float] = []

    for i_idx, inst in enumerate(instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, inst.nfp, inst.sym)

        (cx0, cy0, cz0, cur0), info = predict_best(
            inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + i_idx, minor_radius=inst.minor_radius
        )
        init_ms = float(info["init_ms"])
        init_cache[inst.instance_id] = {"cx": cx0, "cy": cy0, "cz": cz0, "cur": cur0, "init_ms": init_ms}

        runner = jax_lm_getter(inst.nfp, inst.ncoils, coil_order=7, sym=inst.sym)
        snaps = runner(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, inst.reqs, checkpoints=checkpoints)

        first_s = None
        first_w = None
        for s in checkpoints:
            cxs, cys, czs, curs, opt_ms = snaps[s]
            full_g = s in (0, checkpoints[-1])
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs, reqs=inst.reqs,
                nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                check_linking=full_g, check_outside_plasma=full_g, check_self_intersection=full_g,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            step_records[s].append(
                {
                    "instance_id": inst.instance_id,
                    "category": inst.category,
                    "supported": True,
                    "strict": ev["strict"],
                    "physically_valid_strict": ev["physically_valid_strict"] if full_g else None,
                    "soft09": ev["soft09"],
                    "score": ev["score"],
                    "fe": ev["max_normalized_field_error"],
                    "bn_rms": ev["bn_rms"],
                    "violations": ev["violations"],
                    "linking_passed": ev["linking"]["linking_passed"] if (full_g and ev["linking"]) else None,
                    "physical_gates": ev["physical_gates"] if full_g else {},
                    "init_ms": init_ms,
                    "opt_ms": opt_ms,
                    "total_ms": init_ms + opt_ms,
                }
            )
            if ev["strict"] and first_s is None:
                first_s = s
                first_w = init_ms + opt_ms
        if first_s is not None:
            steps_to_feas.append(first_s)
            wall_to_feas.append(first_w)

        if (i_idx + 1) % 20 == 0 or (i_idx + 1) == len(instances):
            s0_r = step_records[0]
            s40_r = step_records[checkpoints[-1]]
            print(
                f"  [{suite_name}] {i_idx+1}/{len(instances)} | "
                f"s0 strict={np.mean([r['strict'] for r in s0_r]):.3f} phys={np.mean([r['physically_valid_strict'] for r in s0_r]):.3f} "
                f"SI={np.mean([r['physical_gates']['no_self_intersection'] for r in s0_r]):.3f} Lk={np.mean([r['physical_gates']['linking_passed'] for r in s0_r]):.3f} | "
                f"s40 strict={np.mean([r['strict'] for r in s40_r]):.3f} phys={np.mean([r['physically_valid_strict'] for r in s40_r]):.3f} "
                f"mean={np.mean([r['score'] for r in s40_r]):.3f}",
                flush=True,
            )

    cats = sorted({inst.category for inst in instances})
    by_step = {}
    for s in checkpoints:
        recs = step_records[s]
        by_step[f"step_{s}"] = {
            "overall": _summarize_eval_records(recs),
            "by_category": {cat: _summarize_eval_records([r for r in recs if r["category"] == cat]) for cat in cats},
        }
    max_s = checkpoints[-1]
    return {
        "by_step": by_step,
        "trapped_basin_failure_rate_at_max_step": float(np.mean([0.0 if r["strict"] else 1.0 for r in step_records[max_s]])),
        "median_steps_to_strict_when_solved": float(np.median(steps_to_feas)) if steps_to_feas else None,
        "median_wall_ms_to_strict_when_solved": float(np.median(wall_to_feas)) if wall_to_feas else None,
        "step_max_per_instance": [
            {
                "instance_id": r["instance_id"], "supported": True,
                "score": r["score"], "fe": r["fe"],
                "strict": r["strict"], "physically_valid_strict": r["physically_valid_strict"],
            }
            for r in step_records[max_s]
        ],
    }, init_cache


def eval_pass_at_k_and_multibasin(
    id_instances: list[rb.BenchmarkInstance],
    sample_coilsets,
    multibasin_npz: Path,
    K: int = 16,
) -> tuple[dict[str, Any], dict[str, Any]]:
    from desc.equilibrium import Equilibrium

    # 1. ID-Bench K=16 Pass@K & Stratum/Unconditional Chamfer Diversity
    print(f"\n[ID-Bench v1.1 Pass@K] Evaluating K={K} Flow samples on 60 unique boundaries...", flush=True)
    samples_per_shape = []
    for i_idx, inst in enumerate(id_instances):
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        coils_k, _, _ = sample_coilsets(
            inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=K, seed=5000 + i_idx, minor_radius=inst.minor_radius
        )
        shape_s = []
        for cx, cy, cz, cur in coils_k:
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs,
                nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
            phys_ok = False
            if ev["strict"] and ev["all_physical_gates_passed"]:
                pts_lk, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
                lk_ok = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=inst.nfp, sym=inst.sym)["linking_passed"]
                out_ok = rb.check_coils_outside_plasma(pts_u, inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)["coils_outside_plasma"]
                si_ok = rb.check_coil_self_intersection(pts_u, minor_radius=ev["minor_radius"])["no_self_intersection"]
                phys_ok = bool(lk_ok and out_ok and si_ok)
            shape_s.append(
                {
                    "category": inst.category, "strict": ev["strict"], "physically_valid_strict": phys_ok,
                    "soft09": ev["soft09"], "score": ev["score"],
                    "mean_length_over_a": ev["planarity"]["mean_length_over_a"],
                    "pts_unique": pts_u, "nfp": inst.nfp, "sym": inst.sym, "minor_radius": inst.minor_radius,
                }
            )
        samples_per_shape.append(shape_s)
    pass_at_k = rb.compute_pass_at_k_and_diversity(samples_per_shape, ks=(1, 4, 16), n_arclength_pts=96)
    print(f"  ID Pass@K: strict={pass_at_k['strict_pass_at_k']} phys={pass_at_k['physically_valid_pass_at_k']} uncond_div={pass_at_k['unconditional_chamfer_diversity_over_a_mean']:.4f}a", flush=True)

    # 2. Holdout Multi-Basin Mode Recall / Precision / Basin Coverage (30 unseen boundaries)
    print(f"\n[ID-Holdout-MultiBasin] Evaluating K={K} Flow samples on 30 unseen multi-basin boundaries...", flush=True)
    mb_d = np.load(multibasin_npz, allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))
    mb_gens, mb_refs, mb_nfps, mb_as = [], [], [], []
    for i_idx, rec in enumerate(mb_idx):
        p = f"mb_{rec['idx']:03d}"
        r_c = np.array(mb_d[f"{p}_r_cos"], dtype=np.float64)
        z_s = np.array(mb_d[f"{p}_z_sin"], dtype=np.float64)
        reqs_mb = np.array(mb_d[f"{p}_reqs"], dtype=np.float64)
        rcx, rcy, rcz = np.array(mb_d[f"{p}_ref_cx"], np.float64), np.array(mb_d[f"{p}_ref_cy"], np.float64), np.array(mb_d[f"{p}_ref_cz"], np.float64)
        nf, nc, a_mb = int(rec["nfp"]), int(rec["ncoils"]), float(rec["minor_radius"])
        dsurf = rb.build_desc_surface(r_c, z_s, nfp=nf, sym=True)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        refs_i = [rb.eval_fourier_coils(rcx[m], rcy[m], rcz[m], n_pts=96)[0] for m in range(rcx.shape[0])]
        coils_k, _, _ = sample_coilsets(r_c, z_s, reqs_mb, nf, nc, K=K, seed=9000 + i_idx, minor_radius=a_mb)
        gens_i = []
        for cx_k, cy_k, cz_k, cur_k in coils_k:
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=reqs_mb,
                nfp=nf, sym=True, surf_m=80, surf_n=80, coil_n=200,
                check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                axis_curve=ax_xyz, r_cos=r_c, z_sin=z_s,
            )
            pts_k, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
            phys_ok = False
            if ev["strict"] and ev["all_physical_gates_passed"]:
                pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
                lk_ok = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nf, sym=True)["linking_passed"]
                out_ok = rb.check_coils_outside_plasma(pts_k, r_c, z_s, nfp=nf, sym=True)["coils_outside_plasma"]
                si_ok = rb.check_coil_self_intersection(pts_k, minor_radius=ev["minor_radius"])["no_self_intersection"]
                phys_ok = bool(lk_ok and out_ok and si_ok)
            gens_i.append({"strict": ev["strict"], "physically_valid_strict": phys_ok, "pts_unique": pts_k})
        mb_gens.append(gens_i)
        mb_refs.append(refs_i)
        mb_nfps.append(nf)
        mb_as.append(a_mb)
    mode_recall = rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
    print(f"  Holdout Mode Recall: {mode_recall}", flush=True)
    return pass_at_k, mode_recall


def eval_tier_b_single_method(
    subset_instances: list[rb.BenchmarkInstance],
    init_cache: dict[str, dict[str, Any]],
    do_simsopt: bool,
    do_desc: bool,
    desc_maxiter: int = 400,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    from desc.equilibrium import Equilibrium

    sims_out = None
    if do_simsopt:
        ckpts = (50, 150, 400)
        recs_by_ck: dict[int, list[dict[str, Any]]] = {c: [] for c in ckpts}
        print(f"\n[Init-Bench Tier B1 SIMSOPT] Evaluating {len(subset_instances)} shapes...", flush=True)
        for idx, inst in enumerate(subset_instances):
            dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            dom = "ID" if inst.source == "coilstellaration_eval" else "OOD"
            ic = init_cache[inst.instance_id]
            try:
                snaps = rb.run_frozen_simsopt_coil_opt(
                    inst.r_cos, inst.z_sin, inst.nfp, inst.sym, inst.minor_radius,
                    ic["cx"], ic["cy"], ic["cz"], ic["cur"], reqs=inst.reqs, checkpoints=ckpts,
                )
                for ck in ckpts:
                    cxs, cys, czs, curs, opt_ms = snaps[ck]
                    full_g = ck == ckpts[-1]
                    ev = rb.evaluate_coilset_desc_full(
                        eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs, reqs=inst.reqs,
                        nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                        check_linking=full_g, check_outside_plasma=full_g, check_self_intersection=full_g,
                        axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                    )
                    recs_by_ck[ck].append(
                        {
                            "instance_id": inst.instance_id, "domain": dom, "category": inst.category, "supported": True,
                            "strict": ev["strict"], "physically_valid_strict": ev["physically_valid_strict"] if full_g else None,
                            "soft09": ev["soft09"], "score": ev["score"], "fe": ev["max_normalized_field_error"],
                            "violations": ev["violations"],
                            "linking_passed": ev["linking"]["linking_passed"] if (full_g and ev["linking"]) else None,
                            "physical_gates": ev["physical_gates"] if full_g else {},
                            "init_ms": ic["init_ms"], "opt_ms": opt_ms, "total_ms": ic["init_ms"] + opt_ms,
                        }
                    )
            except Exception as e:
                for ck in ckpts:
                    recs_by_ck[ck].append(
                        {"instance_id": inst.instance_id, "domain": dom, "category": inst.category, "supported": True,
                         "strict": False, "physically_valid_strict": False if ck == ckpts[-1] else None, "soft09": False, "score": 0.0, "error": str(e)[:120]}
                    )
        by_it = {}
        for ck in ckpts:
            rs = recs_by_ck[ck]
            ot = [r["opt_ms"] for r in rs if r.get("opt_ms") is not None]
            by_it[f"iter_{ck}"] = {
                "overall": _summarize_eval_records(rs),
                "id_10": _summarize_eval_records([r for r in rs if r["domain"] == "ID"]),
                "ood_10": _summarize_eval_records([r for r in rs if r["domain"] == "OOD"]),
                "opt_ms_median": float(np.median(ot)) if ot else None,
            }
        sims_out = {"by_iter": by_it, "per_instance_final": recs_by_ck[ckpts[-1]]}
        print(f"  SIMSOPT iter_150 mean={by_it['iter_150']['overall']['mean_score']:.3f} | iter_400 strict={by_it['iter_400']['overall']['strict']:.3f} phys={by_it['iter_400']['overall']['physically_valid_strict']:.3f} mean={by_it['iter_400']['overall']['mean_score']:.3f}", flush=True)

    desc_out = None
    if do_desc:
        recs_d = []
        print(f"\n[Init-Bench Tier B2 DESC maxiter={desc_maxiter}] Evaluating {len(subset_instances)} shapes...", flush=True)
        for idx, inst in enumerate(subset_instances):
            dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            dom = "ID" if inst.source == "coilstellaration_eval" else "OOD"
            ic = init_cache[inst.instance_id]
            try:
                cx_f, cy_f, cz_f, cur_f, opt_ms = rb.run_frozen_desc_coil_opt(
                    eq, ic["cx"], ic["cy"], ic["cz"], ic["cur"], reqs=inst.reqs, maxiter=desc_maxiter
                )
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_f, cy=cy_f, cz=cz_f, currents=cur_f, reqs=inst.reqs,
                    nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
                    check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                )
                recs_d.append(
                    {
                        "instance_id": inst.instance_id, "domain": dom, "category": inst.category, "supported": True,
                        "strict": ev["strict"], "physically_valid_strict": ev["physically_valid_strict"],
                        "soft09": ev["soft09"], "score": ev["score"], "fe": ev["max_normalized_field_error"],
                        "violations": ev["violations"], "linking_passed": ev["linking"]["linking_passed"],
                        "physical_gates": ev["physical_gates"],
                        "init_ms": ic["init_ms"], "desc_opt_ms": opt_ms, "total_ms": ic["init_ms"] + opt_ms,
                    }
                )
            except Exception as e:
                recs_d.append(
                    {"instance_id": inst.instance_id, "domain": dom, "category": inst.category, "supported": True,
                     "strict": False, "physically_valid_strict": False, "soft09": False, "score": 0.0, "error": str(e)[:120]}
                )
            print(f"  [DESC] {idx+1}/{len(subset_instances)} ({inst.instance_id}) done", flush=True)
        ot = [r["desc_opt_ms"] for r in recs_d if r.get("desc_opt_ms") is not None]
        desc_out = {
            "maxiter": desc_maxiter,
            "overall": _summarize_eval_records(recs_d),
            "id_10": _summarize_eval_records([r for r in recs_d if r["domain"] == "ID"]),
            "ood_10": _summarize_eval_records([r for r in recs_d if r["domain"] == "OOD"]),
            "desc_opt_ms_median": float(np.median(ot)) if ot else None,
            "per_instance": recs_d,
        }
        print(f"  DESC maxiter={desc_maxiter}: ALL strict={desc_out['overall']['strict']:.3f} mean={desc_out['overall']['mean_score']:.3f} | ID10 mean={desc_out['id_10']['mean_score']:.3f} | OOD10 mean={desc_out['ood_10']['mean_score']:.3f}", flush=True)

    return sims_out, desc_out


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax
    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Evaluate Surface-Cloud FM checkpoint on frozen v1.1 suites")
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--out", type=str, required=True)
    parser.add_argument("--n-steps", type=int, default=12)
    parser.add_argument("--method", type=str, default="heun", choices=("heun", "euler"))
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--temp", type=float, default=1.0)
    parser.add_argument("--k-select", type=int, default=1, help="Best-of-K physics selection for Init/Tier-A (1=unsteered)")
    parser.add_argument("--steer-steps", type=int, default=0, help="M3 preconditioned latent-space endpoint polish steps")
    parser.add_argument("--steer-lr", type=float, default=0.05)
    parser.add_argument("--guide-scale", type=float, default=0.0, help="M3 mid-trajectory Tweedie physics guidance scale")
    parser.add_argument("--fk-beta", type=float, default=0.0, help="M3 tempered Feynman-Kac SMC resampling inverse temp")
    parser.add_argument("--fk-churn", type=float, default=0.08, help="M3 FK post-resampling diversity churn")
    parser.add_argument("--w-planar", type=float, default=0.0, help="Optional planarity steering weight")
    parser.add_argument("--use-final-ema", action="store_true")
    parser.add_argument("--no-tighten-loose", action="store_true", help="Disable physical floor on ultra-loose reqs")
    parser.add_argument("--skip-multibasin", action="store_true", help="Fast ID+OOD Tier-A screen only (skips K=16 Pass@K & Holdout)")
    parser.add_argument("--tier-b-only", action="store_true", help="Run ONLY Init-Bench Tier B1 (SIMSOPT) / B2 (DESC) on the exact 20-shape subset")
    parser.add_argument("--with-simsopt", action="store_true")
    parser.add_argument("--with-desc", action="store_true")
    parser.add_argument("--desc-maxiter", type=int, default=400)
    args = parser.parse_args()

    t0 = time.time()
    id_instances = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
    ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    predict_best, sample_coilsets, cfg = make_fm_predictor(
        Path(args.ckpt), n_steps=args.n_steps, method=args.method,
        cfg_scale=args.cfg_scale, temp=args.temp, k_select=args.k_select,
        steer_steps=args.steer_steps, steer_lr=args.steer_lr,
        guide_scale=args.guide_scale, fk_beta=args.fk_beta, fk_churn=args.fk_churn, w_planar=args.w_planar,
        use_final_ema=args.use_final_ema,
        tighten_loose_reqs=(not args.no_tighten_loose),
    )
    if args.tier_b_only:
        id_res, pass_at_k, mode_recall, ood_res = None, None, None, None
        id_cache, ood_cache = {}, {}
    else:
        jax_lm_getter = rb.make_frozen_jax_lm_optimizer()
        print("\n[1/4] Running ID-Bench v1.1 (60 unique boundaries, Tier A)...", flush=True)
        id_res, id_cache = eval_suite_tier_a(id_instances, "ID-Bench", predict_best, jax_lm_getter)

        if args.skip_multibasin:
            pass_at_k, mode_recall = None, None
        else:
            print("\n[2/4] Running ID-Bench K=16 Pass@K & Holdout Multi-Basin (30 unseen boundaries)...", flush=True)
            pass_at_k, mode_recall = eval_pass_at_k_and_multibasin(
                id_instances, sample_coilsets, paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", K=16
            )

        print("\n[3/4] Running OOD-Bench v1.1 (64 de-confounded equilibria, Tier A)...", flush=True)
        ood_res, ood_cache = eval_suite_tier_a(ood_instances, "OOD-Bench", predict_best, jax_lm_getter)

    sims_out, desc_out = None, None
    if args.with_simsopt or args.with_desc:
        tier_b_id = []
        for strat, k_pick in [("loose", 3), ("medium", 3), ("tight", 4)]:
            tier_b_id.extend([x for x in id_instances if x.category == strat][:k_pick])
        tier_b_ood = []
        desc_qa = [x for x in ood_instances if x.category == "qa_qh" and x.source == "desc_builtin"]
        quasr_qa = [x for x in ood_instances if x.category == "qa_qh" and x.source == "quasr"]
        tier_b_ood.extend(desc_qa[:2] + quasr_qa[:2])
        tier_b_ood.extend([x for x in ood_instances if x.category == "unseen_topology"][:2])
        desc_ho = [x for x in ood_instances if x.category == "high_order" and x.source == "desc_builtin"]
        quasr_ho = [x for x in ood_instances if x.category == "high_order" and x.source == "quasr"]
        tier_b_ood.extend((desc_ho[:1] + quasr_ho[:2])[:2])
        tier_b_ood.extend([x for x in ood_instances if x.category == "extreme_geom"][:2])
        subset = tier_b_id + tier_b_ood
        merged = {**id_cache, **ood_cache}
        if args.tier_b_only:
            # Generate the EXACT same deterministic seeds as eval_suite_tier_a (1000 + suite_idx)!
            id_idx_map = {x.instance_id: i for i, x in enumerate(id_instances)}
            ood_idx_map = {x.instance_id: i for i, x in enumerate(ood_instances)}
            for inst in subset:
                s_idx = id_idx_map[inst.instance_id] if inst.instance_id in id_idx_map else ood_idx_map[inst.instance_id]
                (cx0, cy0, cz0, cur0), info = predict_best(
                    inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius
                )
                merged[inst.instance_id] = {"cx": cx0, "cy": cy0, "cz": cz0, "cur": cur0, "init_ms": float(info["init_ms"])}
        sims_out, desc_out = eval_tier_b_single_method(subset, merged, args.with_simsopt, args.with_desc, args.desc_maxiter)

    report = {
        "ckpt": args.ckpt,
        "eval_args": vars(args),
        "model_cfg": cfg,
        "elapsed_s": round(time.time() - t0, 1),
        "id_bench_tier_a": id_res,
        "id_bench_pass_at_k": pass_at_k,
        "id_holdout_mode_recall": mode_recall,
        "ood_bench_tier_a": ood_res,
        "init_bench_tier_b1_simsopt": sims_out,
        "init_bench_tier_b2_desc": desc_out,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved evaluation report to {out_p} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
