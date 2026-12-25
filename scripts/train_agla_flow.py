#!/usr/bin/env python3
"""Phase 2 Breakthrough: Adjoint-Guided Late-Activation Flow (`AGLA-Flow`).

Synthesizes the Phase 1 4-Bet Tournament winner (Bet C Late-Activation, 7.3x OOD gain over Bet A)
with Professor-approved 2nd/3rd-gen innovations:
  1. Warm-start from 13M `fm_gen2_phys_align.pkl` (smooth circular anchor, zero cv=217 cusps,
     Holdout-30 cov@0.50a=0.62) in exact `canonical_arclength=False` frame with cached `ca_kv`.
  2. Freeze early multi-basin branching (`t < 0.60`, 4 Euler steps -> or 1-pass Bet-D distilled in Iter 2!)
     while jointly aligning late refinement (`t >= 0.60`, 2 Euler steps) + Dual-Adjoint `Delta_psi`.
  3. Dual 1-Shot Adjoint VJP (`[g_fe_raw, g_geom]`, 92 exact mode sensitivities):
     - ONE Biot-Savart VJP on UN-DEAD-ZONED smooth L_8 `L_fe_raw` (ALWAYS nonzero -> exposes exact
       k=0..7 Biot-Savart tangent space even inside the dead zone!)
     - ONE cheap (<0.5 ms) geometry VJP on `J_geom` (`cc+cp+cv+self+cusp+bore`)
     -> `Delta_psi` (~2.1M) learns the exact nonlocal inverse Hessian H^{-1} g resolving fe vs cc/cp/cv in 1 shot!
  4. Multiplicative positive-current simplex update in `Delta_psi` (100% compatible with Gen-2 raw currents).
  5. Tight actual `reqs` on real rows (fixing Bet C's 1.35x req_fe inflation!) + 35-40% dual-certified
     (>=0.12 anti-leakage) REGCOIL OOD pool re-extracted in exact `canonical_arclength=False` frame.
  6. Iter 2: Early-Flow 1-Pass Distillation (`z0 -> x_{0.60}` in 1 NFE, slashing 6 -> 3 NFEs!) + Hard-Tail Polish!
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
from concurrent.futures import ProcessPoolExecutor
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

from eval import eval_oracle
from eval import research_bench as rb
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm
from scripts.train_amp_flow import _build_alien_triad, _eval_step0_suite
from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax, _compute_quasr_sampling_probs


# =============================================================================
# 1. Re-extract Certified OOD Pool in Exact Gen-2 Frame (canonical_arclength=False)
# =============================================================================


def _ood_gen2_worker(task):
    idx, rc, zs, nf, a_n = task
    cl = scfm.extract_surface_cloud(rc, zs, nfp=int(nf), sym=True, n_th=16, n_ze=16, minor_radius=float(a_n), canonical_arclength=False)
    return idx, cl["surf_feats"], cl["surf_xyz"], cl["surf_nrm"], cl["surf_da"], cl["surf_ze"]


def build_ood_gen2_frame(args) -> int:
    t0 = time.time()
    src_p = Path(args.ood_cert_npz)
    out_p = Path(args.ood_gen2_npz)
    if out_p.exists() and out_p.stat().st_size > 1024 and not args.force:
        print(f"[OOD-Gen2] Reusing existing {out_p}", flush=True)
        return 0
    od = dict(np.load(src_p, allow_pickle=False))
    M = int(od["bdy_rc"].shape[0])
    tasks = [(i, od["bdy_rc"][i], od["bdy_zs"][i], int(od["nfp_all"][i]), float(od["a_n_all"][i])) for i in range(M)]
    sf = np.zeros_like(od["surf_feats"])
    sxyz = np.zeros_like(od["surf_xyz"])
    snrm = np.zeros_like(od["surf_nrm"])
    sda = np.zeros_like(od["surf_da"])
    sze = np.zeros_like(od["surf_ze"])
    with ProcessPoolExecutor(max_workers=min(32, os.cpu_count() or 8)) as ex:
        for idx, f_i, x_i, n_i, d_i, z_i in ex.map(_ood_gen2_worker, tasks, chunksize=64):
            sf[idx], sxyz[idx], snrm[idx], sda[idx], sze[idx] = f_i, x_i, n_i, d_i, z_i
    od["surf_feats"], od["surf_xyz"], od["surf_nrm"], od["surf_da"], od["surf_ze"] = sf, sxyz, snrm, sda, sze
    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_p, **od)
    print(f"[OOD-Gen2 DONE] Re-extracted {M} certified OOD shapes (canonical_arclength=False) -> {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


# =============================================================================
# 2. AGLA-Flow Predictor Factory (Supports 4-step Early OR 1-Pass Distilled Early!)
# =============================================================================


def make_agla_predictor(
    ckpt_path: Path,
    fb_steps: int = 1,
    skip_if_feasible: bool = True,
    tighten_loose_reqs: bool = True,
    use_early_1pass: bool | None = None,
    k_select: int = 1,
    temp_z0: float = 1.0,
    fp32_exact: bool = True,
):
    """Build exact JIT predictor for AGLA-Flow (supports v1/v2 dual-encoder AND v2.5 shared single surface encoder!)."""
    import jax
    import jax.numpy as jnp

    if fp32_exact:
        jax.config.update("jax_default_matmul_precision", "highest")

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = False
    t_cut = float(cfg.get("t_cut", 0.60))
    n_early = int(cfg.get("n_early", 4))
    n_late = int(cfg.get("n_late", 2))
    has_1p = ("params_early_1pass" in ckpt) and (ckpt["params_early_1pass"] is not None)
    do_1p = has_1p if use_early_1pass is None else bool(use_early_1pass and has_1p)
    shared_enc = bool(cfg.get("shared_surf_encoder", False)) and do_1p

    p_early = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_early"]) if (not do_1p) else None
    p_early_1p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_early_1pass"]) if do_1p else None
    p_late = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_late"])
    p_fb = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_fb"])
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    use_active_slice = (jax.default_backend() == "cpu")
    jit_cache: dict[tuple[int, int, int, int], Any] = {}

    def _get_fn(K: int, nfp_val: int, nc_val: int, n_fb_pts: int):
        kc = (int(K), int(nfp_val) if use_active_slice else 0, int(nc_val), int(n_fb_pts))
        if kc in jit_cache:
            return jit_cache[kc]
        if len(jit_cache) >= 64:
            jit_cache.clear()
        eval_loss_fn, eval_adj_fn = af.make_agla_physics_and_adjoint_engine(
            p_bs=int(cfg.get("p_bs", 64)),
            p_geom=int(cfg.get("p_geom", 48)),
            kernel=str(cfg.get("bs_kernel", "dipole")),
            cfg=cfg,
            fixed_nfp=int(nfp_val) if use_active_slice else None,
        )

        @jax.jit
        def _run(sf_enc, sze_enc, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, ctx, phi, axc, msk, nfp_i, a_n, glob_c, base_1, reqs_j, z0):
            sze_k = jnp.broadcast_to(sze_enc[None], (K,) + sze_enc.shape)
            ctx_k = jnp.broadcast_to(ctx[None], (K,) + ctx.shape)
            phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
            msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
            nfp_k = jnp.full((K,), nfp_i, jnp.int32)

            # Encode late surface ONCE (shared by early 1-pass in v2.5, late ODE, and Delta_psi!)
            sh_l1, cd_l1 = scfm.encode_surface(p_late, sf_enc, glob_c, cfg)
            kv_l1 = scfm.precompute_ca_kv(p_late, sh_l1, cfg)
            kv_l = [(jnp.broadcast_to(kc_[None], (K,) + kc_.shape), jnp.broadcast_to(vc_[None], (K,) + vc_.shape)) for kc_, vc_ in kv_l1]
            sh_l = jnp.broadcast_to(sh_l1[None], (K,) + sh_l1.shape)
            cd_l = jnp.broadcast_to(cd_l1[None], (K,) + cd_l1.shape)

            # 1. Early multi-basin trajectory: t = 0 -> t_cut (1-pass shared-encoder / standalone OR 4 frozen Euler steps!)
            if do_1p:
                if shared_enc:
                    sh_e, cd_e = sh_l, cd_l
                else:
                    sh_e1, cd_e1 = scfm.encode_surface(p_early_1p, sf_enc, glob_c, cfg)
                    sh_e = jnp.broadcast_to(sh_e1[None], (K,) + sh_e1.shape)
                    cd_e = jnp.broadcast_to(cd_e1[None], (K,) + cd_e1.shape)
                z0_m = z0 * msk_k[:, :, None]
                v_e = scfm.predict_velocity(p_early_1p, sh_e, sze_k, cd_e, z0_m, jnp.zeros((K,), jnp.float32), ctx_k, phi_k, msk_k, nfp_k, cfg)
                x_mid = (z0_m + jnp.float32(t_cut) * v_e) * msk_k[:, :, None]
            else:
                sh_e1, cd_e1 = scfm.encode_surface(p_early, sf_enc, glob_c, cfg)
                kv_e1 = scfm.precompute_ca_kv(p_early, sh_e1, cfg)
                kv_e = [(jnp.broadcast_to(kc_[None], (K,) + kc_.shape), jnp.broadcast_to(vc_[None], (K,) + vc_.shape)) for kc_, vc_ in kv_e1]
                sh_e = jnp.broadcast_to(sh_e1[None], (K,) + sh_e1.shape)
                cd_e = jnp.broadcast_to(cd_e1[None], (K,) + cd_e1.shape)
                dt_e = jnp.float32(t_cut / float(n_early))
                x_mid, _ = jax.lax.scan(
                    lambda x, i: ((x + dt_e * scfm.predict_velocity(p_early, sh_e, sze_k, cd_e, x, jnp.full((K,), i * dt_e), ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=kv_e)) * msk_k[:, :, None], None),
                    z0 * msk_k[:, :, None], jnp.arange(n_early),
                )

            # 2. Physics-aligned late ODE: t = t_cut -> 1.0 (2 Euler steps with cached K/V!)
            dt_l = jnp.float32((1.0 - t_cut) / float(n_late))
            x_cur, _ = jax.lax.scan(
                lambda x, i: ((x + dt_l * scfm.predict_velocity(p_late, sh_l, sze_k, cd_l, x, jnp.full((K,), t_cut + i * dt_l), ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=kv_l)) * msk_k[:, :, None], None),
                x_mid, jnp.arange(n_late),
            )

            # 3. Dual-Adjoint 1-Shot Nonlocal Inverse-Hessian Feedback Delta_psi (M=1 or M=2)
            sf_fb_k = jnp.broadcast_to(sf_fb[None], (K,) + sf_fb.shape)
            sxyz_k = jnp.broadcast_to(sxyz_fb[None], (K,) + sxyz_fb.shape)
            sze_fb_k = jnp.broadcast_to(sze_fb[None], (K,) + sze_fb.shape)
            axc_k = jnp.broadcast_to(axc[None], (K,) + axc.shape)
            a_k = jnp.full((K,), a_n, jnp.float32)
            g_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)
            # Fix nc >= 7 surf_h_enc drop: linearly interpolate sh_l along toroidal ze axis from 16 -> n_ze_fb!
            if n_fb_pts == scfm.N_SURF:
                sh_b = sh_l
            else:
                n_ze_fb_i = n_fb_pts // 16
                sh_grid = sh_l.reshape(K, 16, 16, sh_l.shape[-1])
                sh_b = jax.image.resize(sh_grid, (K, n_ze_fb_i, 16, sh_l.shape[-1]), method="linear").reshape(K, n_fb_pts, sh_l.shape[-1])

            fe_last = jnp.zeros((K,), jnp.float32)
            if K == 1 and skip_if_feasible and fb_steps >= 2:
                # True jax.lax.cond early-exit: skip remaining adjoint+Delta_psi passes on CPU when already feasible!
                ev0 = jax.vmap(lambda x1: eval_adj_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x_cur)

                def _do_fb_chain(xc_in):
                    dx0 = af.apply_amp_feedback_step(
                        p_fb, xc_in, ev0["f_surf"], ev0["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                        ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 0, cfg, surf_h_enc=sh_b,
                    )
                    x1 = af.apply_agla_multiplicative_update(xc_in, dx0, base_1[None], mode_mean, mode_std, msk_k)
                    ev1 = jax.vmap(lambda x1_: eval_adj_fn(x1_, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x1)

                    def _do_step1(x1_in):
                        dx1 = af.apply_amp_feedback_step(
                            p_fb, x1_in, ev1["f_surf"], ev1["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                            ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 1, cfg, surf_h_enc=sh_b,
                        )
                        return af.apply_agla_multiplicative_update(x1_in, dx1, base_1[None], mode_mean, mode_std, msk_k), ev1["fe_max"]

                    return jax.lax.cond(ev1["j_raw"][0] > 1e-6, _do_step1, lambda z: (z, ev1["fe_max"]), x1)

                x_cur, fe_last = jax.lax.cond(ev0["j_raw"][0] > 1e-6, _do_fb_chain, lambda z: (z, ev0["fe_max"]), x_cur)
            else:
                for s_i in range(fb_steps):
                    ev = jax.vmap(lambda x1: eval_adj_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x_cur)
                    fe_last = ev["fe_max"]
                    dx = af.apply_amp_feedback_step(
                        p_fb, x_cur, ev["f_surf"], ev["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                        ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, s_i, cfg, surf_h_enc=sh_b,
                    )
                    x_cand = af.apply_agla_multiplicative_update(x_cur, dx, base_1[None], mode_mean, mode_std, msk_k)
                    if skip_if_feasible:
                        x_cur = jnp.where((ev["j_raw"] > 1e-6)[:, None, None], x_cand, x_cur)
                    else:
                        x_cur = x_cand

            loc = base_1[None] + x_cur * mode_std[None, None] + mode_mean[None, None]
            # Drop redundant final ev_f when K==1 (saves ~12 ms 1c CPU!); only score when K > 1 for best-of-K!
            if K > 1 and k_select > 1:
                ev_s = jax.vmap(lambda lc: eval_loss_fn(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
                scores_k = ev_s["j_hinge"]
            else:
                scores_k = fe_last
            return loc, scores_k

        jit_cache[kc] = _run
        return _run

    def sample_coilsets(r_cos, z_sin, reqs, nfp: int, ncoils: int, K: int = 1, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        if tighten_loose_reqs:
            rq[0] = max(rq[0], 0.25); rq[1] = max(rq[1], 0.42); rq[2] = min(rq[2], 6.0); rq[3] = min(rq[3], 0.06)
        # EXACT Gen-2 surface cloud frame (canonical_arclength=False)!
        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
        if use_active_slice:
            n_ze_fb = max(16, 2 * int(ncoils) + 4)
        else:
            n_ze_fb = 16 if int(ncoils) <= 6 else (28 if int(ncoils) <= scfm.NC_MAX else 2 * int(ncoils) + 4)
        cl_fb = cl if n_ze_fb == 16 else scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq)
        nc_buf = int(ncoils) if use_active_slice else max(scfm.NC_MAX, int(ncoils))
        ctx_b = np.zeros((nc_buf, ctx.shape[1]), dtype=np.float32); ctx_b[:ncoils] = ctx
        phi_b = np.zeros((nc_buf,), dtype=np.float32); phi_b[:ncoils] = phi_c
        ax_b = np.zeros((nc_buf, 2), dtype=np.float32); ax_b[:ncoils] = ax_c
        msk_b = np.zeros((nc_buf,), dtype=bool); msk_b[:ncoils] = True
        base_b = scfm.make_base_local_from_ctx_jax(jnp.asarray(ctx_b))
        glob_c = scfm.make_global_cond(rq, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])

        fn = _get_fn(int(K), int(nfp), nc_buf, int(cl_fb["surf_xyz"].shape[0]))
        z0_act = jnp.float32(temp_z0) * jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), int(ncoils), scfm.LATENT_DIM), jnp.float32)
        z0 = z0_act if nc_buf == int(ncoils) else jnp.zeros((int(K), nc_buf, scfm.LATENT_DIM), jnp.float32).at[:, :ncoils, :].set(z0_act)
        loc_k, sc_k = fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
            jnp.asarray(cl_fb["surf_feats"]), jnp.asarray(cl_fb["surf_xyz"]), jnp.asarray(cl_fb["surf_nrm"]), jnp.asarray(cl_fb["surf_da"]), jnp.asarray(cl_fb["surf_ze"]),
            jnp.asarray(ctx_b), jnp.asarray(phi_b), jnp.asarray(ax_b), jnp.asarray(msk_b),
            jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]), jnp.asarray(glob_c), base_b, jnp.asarray(rq, jnp.float32), z0,
        )
        loc_k.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        coils = [scfm.local_to_desc_coils(loc_np[j, :ncoils], ax_c, phi_c, cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=False) for j in range(int(K))]
        return coils, sc_np, dt_ms

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None):
        K_use = max(1, int(k_select))
        coils, scs, dt_ms = sample_coilsets(r_cos, z_sin, reqs, nfp, ncoils, K=K_use, seed=seed, minor_radius=minor_radius)
        bj = int(np.argmin(scs)) if K_use > 1 else 0
        return coils[bj], {"supported": True, "init_ms": dt_ms, "fe_fb": float(scs[bj]) if K_use == 1 else 0.0}

    return predict_best, sample_coilsets, cfg


# =============================================================================
# 3. Professor Mandatory 1-Core CPU Speed Benchmark BEFORE Training!
# =============================================================================


def _time_agla_1core_cpu(ckpt_path: Path, fb_steps: int = 1, use_early_1pass: bool | None = None) -> float:
    code = f"""
import os, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
import sys; sys.path.insert(0, {str(REPO_DIR)!r})
import paths; paths.ensure_lib_on_path()
from eval import eval_oracle
from scripts.train_agla_flow import make_agla_predictor
from pathlib import Path
rc = np.zeros((5, 9)); zs = np.zeros((5, 9))
rc[0, 4] = 1.0; rc[1, 4] = 0.14; zs[1, 4] = 0.22; rc[1, 5] = 0.03
reqs = np.array([0.35, 0.70, 3.5, 0.015], dtype=np.float64)
with eval_oracle.dedicated_cpu_lease(1):
    pred, _, _ = make_agla_predictor(Path({str(ckpt_path)!r}), fb_steps={int(fb_steps)}, skip_if_feasible=False, use_early_1pass={use_early_1pass!r})
    for _ in range(2):
        pred(rc, zs, reqs, 4, 6, seed=0)
    ts = [pred(rc, zs, reqs, 4, 6, seed=k + 1)[1]['init_ms'] for k in range(7)]
print(f'CPU_MS={{float(np.median(ts)):.3f}}')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    for line in proc.stdout.splitlines():
        if line.startswith("CPU_MS="):
            return float(line.split("=", 1)[1])
    print("CPU timing stderr:", proc.stderr[-500:], flush=True)
    return -1.0


def bench_cpu(args) -> int:
    """Measure exact 1-core pinned CPU ms of 13M Gen-2 AGLA-Flow (both 4+2 early and 1+2 distilled early!)."""
    import jax
    import jax.numpy as jnp

    with Path(args.gen2_ckpt).open("rb") as f:
        g2 = pickle.load(f)
    cfg = dict(g2["cfg"])
    cfg.update({"d_fb": 224, "l_fb": 2, "h_fb": 8, "fb_mlp_mult": 2.5, "ada_rank_fb": 64, "p_bs": 64, "p_geom": 48, "bs_kernel": "dipole", "t_cut": 0.60, "n_early": 4, "n_late": 2})
    p_fb = af.init_agla_feedback_params(jax.random.PRNGKey(0), cfg)
    tmp_p = Path("/tmp/agla_cpu_bench_tmp.pkl")
    payload = {
        "cfg": cfg,
        "params_early": g2["params_ema"],
        "params_early_1pass": g2["params_ema"],
        "params_late": g2["params_ema"],
        "params_fb": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_fb),
        "mode_mean": g2["mode_mean"],
        "mode_std": g2["mode_std"],
    }
    with tmp_p.open("wb") as f:
        pickle.dump(payload, f)
    ms_6_m1 = _time_agla_1core_cpu(tmp_p, fb_steps=1, use_early_1pass=False)
    ms_3_m1 = _time_agla_1core_cpu(tmp_p, fb_steps=1, use_early_1pass=True)
    ms_3_m2 = _time_agla_1core_cpu(tmp_p, fb_steps=2, use_early_1pass=True)
    tmp_p.unlink(missing_ok=True)
    print(f"[AGLA 1-Core CPU Reality Check] 4+2 Euler + M=1 Adj: {ms_6_m1:.1f} ms | 1+2 Distilled + M=1 Adj: {ms_3_m1:.1f} ms | 1+2 + M=2 Adj: {ms_3_m2:.1f} ms", flush=True)
    return 0


# =============================================================================
# 4. Training Data Loader (Gen-2 Exact Frame + Certified OOD Gen-2 Frame!)
# =============================================================================


def _load_agla_data(joint_path: str, sidecar_path: str, ood_gen2_path: str):
    import jax
    import jax.numpy as jnp

    jd = np.load(joint_path, allow_pickle=False)
    sd = np.load(sidecar_path, allow_pickle=False)
    src_np = np.asarray(jd["src_all"], dtype=np.int8)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    nfp_np = np.asarray(jd["nfp_all"], dtype=np.int32)
    nc_np = np.asarray(jd["nc_all"], dtype=np.int32)
    ach_np = np.asarray(jd["ach_reqs"], dtype=np.float32)

    cs_tr = np.nonzero((src_np == 0) & (~val_np))[0].astype(np.int32)
    q_tr = np.nonzero((src_np == 1) & (~val_np))[0].astype(np.int32)
    tight_tr = np.nonzero((~val_np) & (ach_np[:, 3] <= 0.018))[0].astype(np.int32)
    q_probs = _compute_quasr_sampling_probs(nfp_np[q_tr], nc_np[q_tr], power=0.65) if len(q_tr) else None

    # Compute exact area weights surf_da_u for joint_cs_quasr_train's canonical_arclength=False grid on GPU (~0.5s)!
    brc_u = jnp.asarray(sd["bdy_rc_u"], jnp.float32)
    bzs_u = jnp.asarray(sd["bdy_zs_u"], jnp.float32)
    bnfp_u = jnp.asarray(sd["bdy_nfp_u"], jnp.int32)
    th16 = jnp.linspace(0.0, 2.0 * math.pi, 16, endpoint=False, dtype=jnp.float32)

    @jax.jit
    def _da_batch(rc_b, zs_b, nf_b):
        def _one(rc, zs, nf):
            ze16 = (jnp.arange(16, dtype=jnp.float32) + 0.5) * (math.pi / (jnp.maximum(nf.astype(jnp.float32), 1.0) * 16.0))
            _, _, da, _ = af.eval_surface_grid_jax(rc, zs, nf, th16, ze16)
            return da
        return jax.vmap(_one)(rc_b, zs_b, nf_b)

    n_u = int(brc_u.shape[0])
    da_chunks = []
    for i0 in range(0, n_u, 1024):
        da_chunks.append(np.asarray(_da_batch(brc_u[i0 : i0 + 1024], bzs_u[i0 : i0 + 1024], bnfp_u[i0 : i0 + 1024]), dtype=np.float32))
    surf_da_u = jnp.asarray(np.concatenate(da_chunks, axis=0), jnp.float32)

    out = {
        "surf_feats_u": jnp.asarray(jd["surf_feats_u"], jnp.float32),
        "surf_xyz_u": jnp.asarray(jd["surf_xyz_u"], jnp.float32),
        "surf_nrm_u": jnp.asarray(jd["surf_nrm_u"], jnp.float32),
        "surf_da_u": surf_da_u,
        "surf_ze_u": jnp.asarray(jd["surf_ze_u"], jnp.float32),
        "bdy_rc_u": brc_u,
        "bdy_zs_u": bzs_u,
        "a_n_u": jnp.asarray(jd["a_n_u"], jnp.float32),
        "elong_u": jnp.asarray(jd["elong_u"], jnp.float32),
        "ctx_all": jnp.asarray(jd["ctx_all"], jnp.float32),
        "phi_all": jnp.asarray(jd["phi_all"], jnp.float32),
        "axc_all": jnp.asarray(jd["axc_all"], jnp.float32),
        "nfp_all": jnp.asarray(jd["nfp_all"], jnp.int32),
        "nc_all": jnp.asarray(jd["nc_all"], jnp.int32),
        "bdy_all": jnp.asarray(jd["bdy_all"], jnp.int32),
        "ach_reqs": jnp.asarray(jd["ach_reqs"], jnp.float32),
        "cs_tr": cs_tr,
        "q_tr": q_tr,
        "tight_tr": tight_tr,
        "q_probs": q_probs,
    }
    od = np.load(ood_gen2_path, allow_pickle=False)
    o_reqs = np.asarray(od["reqs_all"], dtype=np.float32)
    o_nc = np.asarray(od["nc_all"], dtype=np.int32)
    o_nfp = np.asarray(od["nfp_all"], dtype=np.int32)
    # Upweight extreme thick-blanket (cp>=1.1a), dense-coil (nc>=9), and low-nfp (nfp==1) OOD tuples!
    o_w = np.ones(len(o_reqs), dtype=np.float64)
    o_w = np.where(o_reqs[:, 1] >= 1.10, o_w * 2.0, o_w)
    o_w = np.where(o_nc >= 9, o_w * 2.0, o_w)
    o_w = np.where(o_nfp == 1, o_w * 2.0, o_w)
    o_probs = o_w / np.sum(o_w)
    out.update({
        "o_sf": jnp.asarray(od["surf_feats"], jnp.float32),
        "o_sxyz": jnp.asarray(od["surf_xyz"], jnp.float32),
        "o_snrm": jnp.asarray(od["surf_nrm"], jnp.float32),
        "o_sda": jnp.asarray(od["surf_da"], jnp.float32),
        "o_sze": jnp.asarray(od["surf_ze"], jnp.float32),
        "o_rc": jnp.asarray(od["bdy_rc"], jnp.float32),
        "o_zs": jnp.asarray(od["bdy_zs"], jnp.float32),
        "o_ctx": jnp.asarray(od["ctx_all"], jnp.float32),
        "o_phi": jnp.asarray(od["phi_all"], jnp.float32),
        "o_axc": jnp.asarray(od["axc_all"], jnp.float32),
        "o_nfp": jnp.asarray(od["nfp_all"], jnp.int32),
        "o_nc": jnp.asarray(od["nc_all"], jnp.int32),
        "o_a": jnp.asarray(od["a_n_all"], jnp.float32),
        "o_el": jnp.asarray(od["elong_all"], jnp.float32),
        "o_reqs": jnp.asarray(od["reqs_all"], jnp.float32),
        "o_n": int(od["bdy_rc"].shape[0]),
        "o_probs": o_probs,
    })
    return out


# =============================================================================
# 5. Iter 1: Train AGLA-Flow v1 (13M Gen-2 Frozen t<0.60 + Aligned t>=0.60 + Dual-Adjoint Delta_psi)
# =============================================================================


def train_agla(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    is_hardtail = (args.mode in ("train_iter2_fast", "train_v25_cleanup"))
    is_v25 = (args.mode == "train_v25_cleanup")
    SURF_ENC_KEYS = ("glob_enc", "glob_dec", "surf_in", "surf_blocks", "surf_to_coil")
    COIL_DEC_KEYS = ("time_mlp", "coil_in", "coil_blocks", "out_head")
    print(f"[AGLA-Flow] Mode={args.mode} | steps={args.steps} batch={args.batch_size} ood_frac={args.ood_frac} mu_prox={args.mu_prox}", flush=True)

    p_late_surf_frozen = None
    if args.init_agla_ckpt and Path(args.init_agla_ckpt).exists():
        with Path(args.init_agla_ckpt).open("rb") as f:
            prev = pickle.load(f)
        cfg = dict(prev["cfg"])
        p_early = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_early"])
        p_late_full = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_late"])
        if is_v25:
            # Freeze p_late's single surface encoder so shared 1-pass early & late decoders stay 100% aligned!
            p_late_surf_frozen = {k: p_late_full[k] for k in SURF_ENC_KEYS}
            p_train = {
                "late": {k: p_late_full[k] for k in COIL_DEC_KEYS},
                "fb": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_fb"]),
            }
            cfg["shared_surf_encoder"] = True
            cfg["w_hinge_fe"] = 12.0  # Relaxed from 16 -> 12 to recover multi-basin spread while keeping sharp fe!
            cfg["w_hinge_cc"] = 10.0
            cfg["w_hinge_cp"] = 10.0
            cfg["w_hinge_cv"] = 8.0
            cfg["margin_fe"] = 0.80
            cfg["mu_prox"] = float(args.mu_prox)
        else:
            p_train = {
                "late": p_late_full,
                "fb": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_fb"]),
            }
            if is_hardtail:
                # Professor + Postdoc Round 2 surgical fe-wall weights (preserving cc/cp/cv & multi-basin diversity!)
                cfg["w_hinge_fe"] = 16.0
                cfg["w_hinge_cc"] = 10.0
                cfg["w_hinge_cp"] = 10.0
                cfg["w_hinge_cv"] = 8.0
                cfg["margin_fe"] = 0.80
                cfg["mu_prox"] = float(args.mu_prox)
        mode_mean = jnp.asarray(prev["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(prev["mode_std"], jnp.float32)
        print(f"  Warm-started AGLA from {args.init_agla_ckpt} (v25_shared={is_v25}, w_fe={cfg['w_hinge_fe']}, m_fe={cfg['margin_fe']}, mu_prox={args.mu_prox})", flush=True)
    else:
        with Path(args.gen2_ckpt).open("rb") as f:
            g2 = pickle.load(f)
        cfg = dict(g2["cfg"])
        cfg.update({
            "d_fb": 224, "l_fb": 2, "h_fb": 8, "fb_mlp_mult": 2.5, "ada_rank_fb": 64,
            "p_bs": 64, "p_geom": 48, "bs_kernel": "dipole",
            "t_cut": 0.60, "n_early": 4, "n_late": 2,
            "mu_prox": float(args.mu_prox),
            "margin_cc": 1.10, "margin_cp": 1.06, "margin_cv": 0.94, "margin_fe": 0.85,
            "d_self_target": 0.18,
            "w_hinge_fe": 8.0, "w_hinge_cp": 10.0, "w_hinge_cc": 10.0, "w_hinge_cv": 6.0,
            "w_hinge_self": 12.0, "w_hinge_cusp": 4.0, "w_hinge_bore": 12.0,
        })
        p_early = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_ema"])
        p_fb0 = af.init_agla_feedback_params(jax.random.PRNGKey(args.seed + 500), cfg)
        p_train = {
            "late": jax.tree_util.tree_map(lambda x: x.copy(), p_early),
            "fb": p_fb0,
        }
        mode_mean = jnp.asarray(g2["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(g2["mode_std"], jnp.float32)
        print(f"  Initialized AGLA from 13M Gen-2 + Dual-Adjoint Delta_psi ({scfm.count_params(p_fb0):,} params)", flush=True)

    cfg["use_bf16"] = bool(args.use_bf16)
    t_cut = float(cfg["t_cut"])
    n_early = int(cfg["n_early"])
    n_late = int(cfg["n_late"])
    fb_steps = int(args.fb_steps)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    # ---- Optional Iter 2 / v2.5 Stage A: Early-Flow 1-Pass Distillation (z0 -> x_{0.60} in 1 NFE!) ----
    p_early_1p_ema = None
    if is_hardtail and int(args.distill_steps) > 0:
        d_steps = int(args.distill_steps)
        print(f"  [Stage A] Distilling 4-step frozen early ODE (t=0->{t_cut}) into 1 PASS ({d_steps} steps, batch=256, shared_enc={is_v25})...", flush=True)
        if is_v25:
            p_e1 = jax.tree_util.tree_map(lambda x: x.copy(), {k: p_early[k] for k in COIL_DEC_KEYS})
            p_e1_ema = jax.tree_util.tree_map(lambda x: x.copy(), {k: p_early[k] for k in COIL_DEC_KEYS})
        else:
            p_e1 = jax.tree_util.tree_map(lambda x: x.copy(), p_early)
            p_e1_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_early)
        sc_d = optax.warmup_cosine_decay_schedule(4e-5, 2.5e-4, min(300, d_steps // 10), d_steps, 2e-5)
        opt_d = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sc_d, weight_decay=1e-4))
        st_d = opt_d.init(p_e1)

        @jax.jit
        def _distill_step(pp, ema, st, r_idx, o_idx, sk):
            k_z = sk
            # Mix real + OOD boundaries so 1-pass early net generalizes to OOD too!
            br = data["bdy_all"][r_idx]
            sf = jnp.concatenate([data["surf_feats_u"][br], data["o_sf"][o_idx]], axis=0)
            sze = jnp.concatenate([data["surf_ze_u"][br], data["o_sze"][o_idx]], axis=0)
            ctx = jnp.concatenate([data["ctx_all"][r_idx], data["o_ctx"][o_idx]], axis=0)
            phi = jnp.concatenate([data["phi_all"][r_idx], data["o_phi"][o_idx]], axis=0)
            nfp = jnp.concatenate([data["nfp_all"][r_idx], data["o_nfp"][o_idx]], axis=0)
            nc = jnp.concatenate([data["nc_all"][r_idx], data["o_nc"][o_idx]], axis=0)
            a_b = jnp.concatenate([data["a_n_u"][br], data["o_a"][o_idx]], axis=0)
            el_b = jnp.concatenate([data["elong_u"][br], data["o_el"][o_idx]], axis=0)
            reqs = jnp.concatenate([data["ach_reqs"][r_idx], data["o_reqs"][o_idx]], axis=0)
            B = sf.shape[0]
            msk = idx_nc_j < nc[:, None]
            ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs[:, 1:2])
            glob_b = _build_global_cond_batch_jax(reqs, a_b, nfp, nc, el_b)
            z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

            sh_t, cd_t = scfm.encode_surface(p_early, sf, glob_b, cfg)
            kv_t = scfm.precompute_ca_kv(p_early, sh_t, cfg)
            dt_e = jnp.float32(t_cut / float(n_early))
            x_mid_t, _ = jax.lax.scan(
                lambda x, i: ((x + dt_e * scfm.predict_velocity(p_early, sh_t, sze, cd_t, x, jnp.full((B,), i * dt_e), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_t)) * msk[:, :, None], None),
                z0, jnp.arange(n_early),
            )
            x_mid_t = jax.lax.stop_gradient(x_mid_t)
            if is_v25:
                sh_shared, cd_shared = scfm.encode_surface(p_late_surf_frozen, sf, glob_b, cfg)
                sh_shared = jax.lax.stop_gradient(sh_shared)
                cd_shared = jax.lax.stop_gradient(cd_shared)

            def _ld(p1):
                if is_v25:
                    sh1, cd1 = sh_shared, cd_shared
                else:
                    sh1, cd1 = scfm.encode_surface(p1, sf, glob_b, cfg)
                v0 = scfm.predict_velocity(p1, sh1, sze, cd1, z0, jnp.zeros((B,), jnp.float32), ctx_c, phi, msk, nfp, cfg)
                x_hat = (z0 + jnp.float32(t_cut) * v0) * msk[:, :, None]
                den = jnp.maximum(jnp.sum(msk.astype(jnp.float32)) * float(scfm.LATENT_DIM), 1.0)
                return jnp.sum(jnp.where(msk[:, :, None], (x_hat - x_mid_t) ** 2, 0.0)) / den

            loss, grads = jax.value_and_grad(_ld)(pp)
            grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads)
            ups, st_n = opt_d.update(grads, st, pp)
            p_n = optax.apply_updates(pp, ups)
            ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema, p_n)
            return p_n, ema_n, st_n, loss

        rng_d = np.random.default_rng(args.seed + 701)
        kd = jax.random.PRNGKey(args.seed + 702)
        t_d = time.time()
        n_o_d = 64
        n_r_d = 192
        for st_i in range(1, d_steps + 1):
            n_q_d = 56
            r_b = np.concatenate([rng_d.choice(data["cs_tr"], n_r_d - n_q_d, replace=False), rng_d.choice(data["q_tr"], n_q_d, replace=False, p=data["q_probs"])])
            o_b = rng_d.choice(data["o_n"], n_o_d, replace=False, p=data["o_probs"])
            kd, sk = jax.random.split(kd)
            p_e1, p_e1_ema, st_d, dl = _distill_step(p_e1, p_e1_ema, st_d, jnp.asarray(r_b), jnp.asarray(o_b), sk)
            if st_i % 1000 == 0 or st_i == 1:
                print(f"    [Distill 0->{t_cut}] step {st_i:5d}/{d_steps} ({st_i/max(time.time()-t_d,1e-6):.1f} it/s) | mse={float(dl):.5f}", flush=True)
        p_early_1p_ema = p_e1_ema

    # ---- Main Stage: Joint Late-ODE (t >= 0.60) + Dual-Adjoint Delta_psi Training ----
    eval_loss_fn, eval_adj_fn = af.make_agla_physics_and_adjoint_engine(
        p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), kernel=str(cfg["bs_kernel"]), cfg=cfg
    )
    eval_loss_ckpt = jax.checkpoint(eval_loss_fn)
    eval_adj_ckpt = jax.checkpoint(eval_adj_fn)
    mu_prox = jnp.float32(args.mu_prox)
    # Postdoc Round 2 physics insight: lock basin-defining low harmonics (c0, k<=2, current) via mu_prox,
    # while freeing k=3..7 harmonics (indices 0..4, 10..14 per axis) to cancel high-order Biot-Savart fe!
    if is_hardtail:
        pm_np = np.zeros((scfm.LATENT_DIM,), dtype=np.float32)
        for ax_off in (0, 15, 30):
            pm_np[ax_off + 5 : ax_off + 10] = 1.0  # sin2, sin1, c0, cos1, cos2
        pm_np[45] = 1.0  # current channel
        prox_mode_w = jnp.asarray(pm_np, jnp.float32)[None, None, :]
    else:
        prox_mode_w = jnp.ones((1, 1, scfm.LATENT_DIM), jnp.float32)
    n_ze_loss, n_th_loss = 36, 24

    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_train)
    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(400, args.steps // 10), args.steps, args.lr * 0.05)
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {"late": optax.adamw(lambda s: 0.25 * sched(s), weight_decay=1e-4), "fb": optax.adamw(sched, weight_decay=1e-4)},
            {"late": "late", "fb": "fb"},
        ),
    )
    opt_state = opt.init(p_train)

    def _mb_loss(pt, r_idx, o_idx, sk):
        k_z, k_jit, k_req = jax.random.split(sk, 3)
        br = data["bdy_all"][r_idx]
        # Concatenate real + certified OOD into unified microbatch!
        sf = jnp.concatenate([data["surf_feats_u"][br], data["o_sf"][o_idx]], axis=0)
        sxyz = jnp.concatenate([data["surf_xyz_u"][br], data["o_sxyz"][o_idx]], axis=0)
        snrm = jnp.concatenate([data["surf_nrm_u"][br], data["o_snrm"][o_idx]], axis=0)
        sda = jnp.concatenate([data["surf_da_u"][br], data["o_sda"][o_idx]], axis=0)
        sze = jnp.concatenate([data["surf_ze_u"][br], data["o_sze"][o_idx]], axis=0)
        brc = jnp.concatenate([data["bdy_rc_u"][br], data["o_rc"][o_idx]], axis=0)
        bzs = jnp.concatenate([data["bdy_zs_u"][br], data["o_zs"][o_idx]], axis=0)
        ctx = jnp.concatenate([data["ctx_all"][r_idx], data["o_ctx"][o_idx]], axis=0)
        phi = jnp.concatenate([data["phi_all"][r_idx], data["o_phi"][o_idx]], axis=0)
        axc = jnp.concatenate([data["axc_all"][r_idx], data["o_axc"][o_idx]], axis=0)
        nfp = jnp.concatenate([data["nfp_all"][r_idx], data["o_nfp"][o_idx]], axis=0)
        nc = jnp.concatenate([data["nc_all"][r_idx], data["o_nc"][o_idx]], axis=0)
        a_b = jnp.concatenate([data["a_n_u"][br], data["o_a"][o_idx]], axis=0)
        el_b = jnp.concatenate([data["elong_u"][br], data["o_el"][o_idx]], axis=0)
        # Tight actual reqs (NO 1.35x req_fe inflation!) with tiny jitter [0.95..1.05] on real rows!
        r_req_raw = data["ach_reqs"][r_idx]
        kr1, kr2 = jax.random.split(k_req)
        r_req = r_req_raw.at[:, 3].set(jnp.clip(r_req_raw[:, 3] * jax.random.uniform(kr1, (r_idx.shape[0],), minval=0.90, maxval=1.08), 0.004, 0.25))
        reqs_b = jnp.concatenate([r_req, data["o_reqs"][o_idx]], axis=0)

        B = sf.shape[0]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        # Frozen early trajectory (either 1-pass distilled in Iter 2 / v2.5 OR 4 frozen Euler steps in Iter 1)
        dt_l = jnp.float32((1.0 - t_cut) / float(n_late))
        if is_v25:
            sh_l, cd_l = scfm.encode_surface(p_late_surf_frozen, sf, glob_b, cfg)
            sh_l = jax.lax.stop_gradient(sh_l)
            cd_l = jax.lax.stop_gradient(cd_l)
            x_mid = (z0 + jnp.float32(t_cut) * scfm.predict_velocity(p_early_1p_ema, sh_l, sze, cd_l, z0, jnp.zeros((B,), jnp.float32), ctx_c, phi, msk, nfp, cfg)) * msk[:, :, None]
            sh_r, cd_r = scfm.encode_surface(p_early, sf, glob_b, cfg)
            kv_r = scfm.precompute_ca_kv(p_early, sh_r, cfg)
            x_ref, _ = jax.lax.scan(
                lambda x, i: ((x + dt_l * scfm.predict_velocity(p_early, sh_r, sze, cd_r, x, jnp.full((B,), t_cut + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_r)) * msk[:, :, None], None),
                x_mid, jnp.arange(n_late),
            )
            x_mid = jax.lax.stop_gradient(x_mid)
            x_ref = jax.lax.stop_gradient(x_ref)
            kv_l = scfm.precompute_ca_kv(pt["late"], sh_l, cfg)
        else:
            if p_early_1p_ema is not None:
                sh_e, cd_e = scfm.encode_surface(p_early_1p_ema, sf, glob_b, cfg)
                x_mid = (z0 + jnp.float32(t_cut) * scfm.predict_velocity(p_early_1p_ema, sh_e, sze, cd_e, z0, jnp.zeros((B,), jnp.float32), ctx_c, phi, msk, nfp, cfg)) * msk[:, :, None]
                # Frozen reference endpoint x_ref for multi-basin proximal tether!
                sh_r, cd_r = scfm.encode_surface(p_early, sf, glob_b, cfg)
                kv_r = scfm.precompute_ca_kv(p_early, sh_r, cfg)
                x_ref, _ = jax.lax.scan(
                    lambda x, i: ((x + dt_l * scfm.predict_velocity(p_early, sh_r, sze, cd_r, x, jnp.full((B,), t_cut + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_r)) * msk[:, :, None], None),
                    x_mid, jnp.arange(n_late),
                )
            else:
                sh_e, cd_e = scfm.encode_surface(p_early, sf, glob_b, cfg)
                kv_e = scfm.precompute_ca_kv(p_early, sh_e, cfg)
                dt_e = jnp.float32(t_cut / float(n_early))
                x_mid, _ = jax.lax.scan(
                    lambda x, i: ((x + dt_e * scfm.predict_velocity(p_early, sh_e, sze, cd_e, x, jnp.full((B,), i * dt_e), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_e)) * msk[:, :, None], None),
                    z0, jnp.arange(n_early),
                )
                # Reuse sh_e, cd_e, kv_e directly for x_ref (saves an entire 13M surface encode pass per microbatch!)
                x_ref, _ = jax.lax.scan(
                    lambda x, i: ((x + dt_l * scfm.predict_velocity(p_early, sh_e, sze, cd_e, x, jnp.full((B,), t_cut + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_e)) * msk[:, :, None], None),
                    x_mid, jnp.arange(n_late),
                )
            x_mid = jax.lax.stop_gradient(x_mid)
            x_ref = jax.lax.stop_gradient(x_ref)
            # Trainable late ODE (t_cut -> 1.0, 2 Euler steps)
            sh_l, cd_l = scfm.encode_surface(pt["late"], sf, glob_b, cfg)
            kv_l = scfm.precompute_ca_kv(pt["late"], sh_l, cfg)
        x_late, _ = jax.lax.scan(
            lambda x, i: ((x + dt_l * scfm.predict_velocity(pt["late"], sh_l, sze, cd_l, x, jnp.full((B,), t_cut + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_l)) * msk[:, :, None], None),
            x_mid, jnp.arange(n_late),
        )

        # Super-Nyquist 36x24 phase-jittered loss grid!
        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0)
        u_th = jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)
        l_xyz, l_nrm, l_da, _ = jax.vmap(
            lambda rc_i, zs_i, nf_i, uz, ut: af.eval_surface_grid_jax(
                rc_i, zs_i, nf_i,
                (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss)),
                (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss))),
            )
        )(brc, bzs, nfp, u_ze, u_th)

        loc_l = base_b + x_late * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_l_loss = jax.vmap(eval_loss_ckpt)(loc_l, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)

        # Dual-Adjoint feedback steps (M=1 or M=2) with stop_gradient on dual VJP features
        # + Professor's intermediate supervision 0.5*J(C^(1)) when M>=2 so BOTH M=1 and M=2 stay sharp!
        cap = lambda z: 30.0 * jnp.log1p(jnp.maximum(z, 0.0) / 30.0)
        x_cur = x_late
        j_mid = jnp.float32(0.0)
        for s_i in range(fb_steps):
            ev_adj = jax.vmap(eval_adj_ckpt, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0, 0, 0))(
                jax.lax.stop_gradient(x_cur), base_b, mode_mean, mode_std, axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b
            )
            dx = af.apply_amp_feedback_step(
                pt["fb"], x_cur, ev_adj["f_surf"], ev_adj["f_coil_agla"],
                sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, s_i, cfg, surf_h_enc=sh_l,
            )
            x_cur = af.apply_agla_multiplicative_update(x_cur, dx, base_b, mode_mean, mode_std, msk)
            if fb_steps > 1 and s_i == 0:
                loc_m1 = base_b + x_cur * mode_std[None, None, :] + mode_mean[None, None, :]
                ev_m1 = jax.vmap(eval_loss_ckpt)(loc_m1, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)
                j_mid = jnp.mean(cap(ev_m1["j_hinge"]))

        loc_f = base_b + x_cur * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_f_loss = jax.vmap(eval_loss_ckpt)(loc_f, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)

        j_f = jnp.mean(cap(ev_f_loss["j_hinge"]))
        j_l = jnp.mean(cap(ev_l_loss["j_hinge"]))
        # Apply proximal tether ONLY to real rows (and only k<=2 basin modes in Iter 2!)
        n_r = r_idx.shape[0]
        is_real = (jnp.arange(B) < n_r).astype(jnp.float32)[:, None, None]
        prox = 0.5 * mu_prox * jnp.sum(is_real * msk[:, :, None] * prox_mode_w * (x_cur - x_ref) ** 2) / jnp.maximum(jnp.sum(is_real), 1.0)
        tot = j_f + (0.50 * j_mid if fb_steps > 1 else 0.0) + 0.25 * j_l + prox
        return tot, (j_f, j_l, prox, jnp.mean(ev_l_loss["fe_max"]), jnp.mean(ev_f_loss["fe_max"]), jnp.mean((ev_f_loss["j_raw"] <= 1e-6).astype(jnp.float32)))

    @jax.jit
    def train_step(pt, ema_t, st, r_idx, o_idx, sk):
        n_mb = 4
        rmb = r_idx.shape[0] // n_mb
        omb = o_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss, has_aux=True)

        def _acc(carry, mi):
            ta, aa, ga = carry
            sr = jax.lax.dynamic_slice_in_dim(r_idx, mi * rmb, rmb, axis=0)
            so = jax.lax.dynamic_slice_in_dim(o_idx, mi * omb, omb, axis=0)
            (ti, ai), gi = vg(pt, sr, so, jax.random.fold_in(sk, mi))
            return (ta + ti, tuple(x + y for x, y in zip(aa, ai)), jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, pt)
        (ts, axs, gs), _ = jax.lax.scan(_acc, (jnp.float32(0.0), tuple(jnp.float32(0.0) for _ in range(6)), z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, jnp.zeros_like(g)), gs)
        ups, st_n = opt.update(grads, st, pt)
        pt_n = optax.apply_updates(pt, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema_t, pt_n)
        return pt_n, ema_n, st_n, ts * inv, tuple(x * inv for x in axs)

    # Batch split divisible by 4 microbatches!
    n_o = int(round(args.batch_size * float(args.ood_frac) / 4.0)) * 4
    n_o = max(4, min(args.batch_size - 4, n_o))
    n_r = args.batch_size - n_o
    n_q = int(round(n_r * 0.28))
    n_cs = n_r - n_q
    print(f"  Batch={args.batch_size}: real={n_r} (CS={n_cs}, QUASR={n_q}) + OOD-cert={n_o} ({100.0*n_o/args.batch_size:.0f}%) | fb_steps={fb_steps}", flush=True)

    rng_np = np.random.default_rng(args.seed + 801)
    key = jax.random.PRNGKey(args.seed + 802)
    accs = np.zeros(6, dtype=np.float64); cnt = 0; t_tr = time.time()
    for step in range(1, args.steps + 1):
        if is_hardtail:
            # Professor Round 2 balanced mix: ~35% tight real + ~27% broad/loose-medium real + ~38% OOD-cert!
            n_t = int(round(n_r * 0.55))
            n_reg = n_r - n_t
            n_qr = int(round(n_reg * 0.30))
            r_b = np.concatenate([
                rng_np.choice(data["tight_tr"], n_t, replace=False),
                rng_np.choice(data["cs_tr"], n_reg - n_qr, replace=False),
                rng_np.choice(data["q_tr"], n_qr, replace=False, p=data["q_probs"]),
            ])
        else:
            r_b = np.concatenate([
                rng_np.choice(data["cs_tr"], n_cs, replace=False),
                rng_np.choice(data["q_tr"], n_q, replace=False, p=data["q_probs"]),
            ])
        o_b = rng_np.choice(data["o_n"], n_o, replace=False, p=data["o_probs"])
        key, sk = jax.random.split(key)
        p_train, p_ema, opt_state, _, aux = train_step(p_train, p_ema, opt_state, jnp.asarray(r_b), jnp.asarray(o_b), sk)
        accs += np.array([float(x) for x in aux]); cnt += 1
        if step % args.log_every == 0 or step == 1:
            m = accs / max(cnt, 1)
            print(f"  [AGLA] step {step:5d}/{args.steps} ({step/max(time.time()-t_tr,1e-6):.2f} it/s) | Jf={m[0]:.3f} Jl={m[1]:.3f} prox={m[2]:.3f} | fe_l={m[3]:.3f}->fe_f={m[4]:.3f} raw_pass={m[5]:.3f}", flush=True)
            accs[:] = 0.0; cnt = 0

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    p_late_save = {**p_late_surf_frozen, **p_ema["late"]} if is_v25 else p_ema["late"]
    payload = {
        "stage": args.mode,
        "cfg": cfg,
        "params_early": None if is_v25 else jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_early),
        "params_early_1pass": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_early_1p_ema) if p_early_1p_ema is not None else None,
        "params_late": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_late_save),
        "params_fb": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema["fb"]),
        "mode_mean": np.asarray(mode_mean, dtype=np.float32),
        "mode_std": np.asarray(mode_std, dtype=np.float32),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[AGLA DONE] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# 6. Subprocess-Isolated Fast Screen & Full Phase 3 Champion Verification
# =============================================================================


def _eval_agla_suite_proc(args) -> int:
    from desc.equilibrium import Equilibrium
    from scripts.run_phase3_id_ood_init_baselines import load_id_eval_instances

    use_1p = True if args.use_early_1pass else (False if args.no_early_1pass else None)
    pred_fn, samp_fn, _ = make_agla_predictor(
        Path(args.ckpt), fb_steps=args.fb_steps, use_early_1pass=use_1p, k_select=args.k_select,
        temp_z0=float(args.temp_z0), fp32_exact=True,
    )
    sk = args.single_suite
    if sk == "id_60":
        res = _eval_step0_suite(load_id_eval_instances(n_per_stratum=20, unique_boundaries=True), pred_fn, f"{args.tag}/ID-60")
    elif sk.startswith("ood_q"):
        qi = int(sk[-1])
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ood_ord = sorted(range(len(ood_insts)), key=lambda idx: (ood_insts[idx].r_cos.shape, int(ood_insts[idx].nfp), int(ood_insts[idx].ncoils)))
        sub_idx = ood_ord[qi * 16 : (qi + 1) * 16]
        res = _eval_step0_suite([ood_insts[k] for k in sub_idx], pred_fn, f"{args.tag}/OOD-q{qi}", orig_indices=sub_idx)
    elif sk == "alien_3":
        res = _eval_step0_suite(_build_alien_triad(), pred_fn, f"{args.tag}/Alien-3")
    elif sk == "holdout_30":
        mb_npz = paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz"
        mb_d = np.load(mb_npz, allow_pickle=False)
        mb_idx = json.loads(str(mb_d["__index_json__"]))
        mb_order = sorted(range(len(mb_idx)), key=lambda idx: (int(mb_idx[idx]["nfp"]), int(mb_idx[idx]["ncoils"])))
        mb_gens: list[Any] = [None] * len(mb_idx)
        mb_refs: list[Any] = [None] * len(mb_idx)
        mb_nfps: list[int] = [0] * len(mb_idx)
        mb_as: list[float] = [0.0] * len(mb_idx)
        for i_idx in mb_order:
            rec = mb_idx[i_idx]
            nf, nc, a_mb = int(rec["nfp"]), int(rec["ncoils"]), float(rec["minor_radius"])
            p_ = f"mb_{rec['idx']:03d}"
            r_c, z_s = np.array(mb_d[f"{p_}_r_cos"], np.float64), np.array(mb_d[f"{p_}_z_sin"], np.float64)
            reqs_mb = np.array(mb_d[f"{p_}_reqs"], np.float64)
            rcx, rcy, rcz = np.array(mb_d[f"{p_}_ref_cx"], np.float64), np.array(mb_d[f"{p_}_ref_cy"], np.float64), np.array(mb_d[f"{p_}_ref_cz"], np.float64)
            eq = Equilibrium(surface=rb.build_desc_surface(r_c, z_s, nfp=nf, sym=True), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            refs_i = [rb.eval_fourier_coils(rcx[m], rcy[m], rcz[m], n_pts=96)[0] for m in range(rcx.shape[0])]
            coils_k, _, _ = samp_fn(r_c, z_s, reqs_mb, nf, nc, K=16, seed=9000 + i_idx, minor_radius=a_mb)
            gens_i = []
            for cx_k, cy_k, cz_k, cur_k in coils_k:
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=reqs_mb, nfp=nf, sym=True,
                    surf_m=80, surf_n=80, coil_n=200, check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                    axis_curve=ax_xyz, r_cos=r_c, z_sin=z_s,
                )
                pts_k, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
                phys_ok = False
                if ev["strict"] and ev["all_physical_gates_passed"]:
                    pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
                    phys_ok = bool(
                        rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nf, sym=True)["linking_passed"]
                        and rb.check_coils_outside_plasma(pts_k, r_c, z_s, nfp=nf, sym=True)["coils_outside_plasma"]
                        and rb.check_coil_self_intersection(pts_k, minor_radius=ev["minor_radius"])["no_self_intersection"]
                    )
                gens_i.append({"strict": ev["strict"], "physically_valid_strict": phys_ok, "pts_unique": pts_k})
            mb_gens[i_idx] = gens_i; mb_refs[i_idx] = refs_i; mb_nfps[i_idx] = nf; mb_as[i_idx] = a_mb
        res = rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
    elif sk == "id_tier_a":
        from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a
        res, _ = eval_suite_tier_a(load_id_eval_instances(n_per_stratum=20, unique_boundaries=True), "ID-Bench", pred_fn, rb.make_frozen_jax_lm_optimizer())
    elif sk.startswith("ood_tier_a_q"):
        from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a
        qi = int(sk[-1])
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ood_ord = sorted(range(len(ood_insts)), key=lambda idx: (ood_insts[idx].r_cos.shape, int(ood_insts[idx].nfp), int(ood_insts[idx].ncoils)))
        sub_orig = ood_ord[qi * 16 : (qi + 1) * 16]
        sub = [ood_insts[k] for k in sub_orig]

        # Exact orig_i seed mapping (eliminates chunk-local seed=1000..1015 reuse!)
        def _pred_with_orig_seed(rc_, zs_, rq_, nf_, nc_, seed: int = 0, minor_radius: float | None = None):
            loc_i = int(seed) - 1000
            true_seed = (1000 + int(sub_orig[loc_i])) if (0 <= loc_i < len(sub_orig)) else int(seed)
            return pred_fn(rc_, zs_, rq_, nf_, nc_, seed=true_seed, minor_radius=minor_radius)

        res, _ = eval_suite_tier_a(sub, f"OOD-TierA-q{qi}", _pred_with_orig_seed, rb.make_frozen_jax_lm_optimizer())
    elif sk == "tier_b":
        from scripts.eval_learned_regcoil_v11 import eval_tier_b_single_method
        id_instances = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        tier_b_id = []
        for strat, k_pick in [("loose", 3), ("medium", 3), ("tight", 4)]:
            tier_b_id.extend([x for x in id_instances if x.category == strat][:k_pick])
        tier_b_ood = []
        tier_b_ood.extend([x for x in ood_instances if x.category == "qa_qh" and x.source == "desc_builtin"][:2])
        tier_b_ood.extend([x for x in ood_instances if x.category == "qa_qh" and x.source == "quasr"][:2])
        tier_b_ood.extend([x for x in ood_instances if x.category == "unseen_topology"][:2])
        tier_b_ood.extend(([x for x in ood_instances if x.category == "high_order" and x.source == "desc_builtin"][:1] + [x for x in ood_instances if x.category == "high_order" and x.source == "quasr"][:2])[:2])
        tier_b_ood.extend([x for x in ood_instances if x.category == "extreme_geom"][:2])
        subset = tier_b_id + tier_b_ood
        id_map = {x.instance_id: i for i, x in enumerate(id_instances)}
        ood_map = {x.instance_id: i for i, x in enumerate(ood_instances)}
        merged = {}
        for inst in subset:
            s_idx = id_map[inst.instance_id] if inst.instance_id in id_map else ood_map[inst.instance_id]
            (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius)
            merged[inst.instance_id] = {"cx": cx0, "cy": cy0, "cz": cz0, "cur": cur0, "init_ms": float(info["init_ms"])}
        sims_out, desc_out = eval_tier_b_single_method(subset, merged, do_simsopt=True, do_desc=bool(args.with_desc), desc_maxiter=int(args.desc_maxiter))
        res = {"init_bench_tier_b1_simsopt": sims_out, "init_bench_tier_b2_desc": desc_out}
    elif sk == "id_pass_k":
        id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        id_ord = sorted(range(len(id_insts)), key=lambda idx: (int(id_insts[idx].nfp), int(id_insts[idx].ncoils)))
        all_evals: list[Any] = [None] * len(id_insts)
        for i_idx in id_ord:
            inst = id_insts[i_idx]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            coils_k, _, _ = samp_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=16, seed=7000 + i_idx, minor_radius=inst.minor_radius)
            ev_list = []
            for cx_k, cy_k, cz_k, cur_k in coils_k:
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=inst.reqs, nfp=inst.nfp, sym=True,
                    surf_m=80, surf_n=80, coil_n=200, check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                    axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                )
                pts_k, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
                phys_ok = False
                if ev["strict"] and ev["all_physical_gates_passed"]:
                    pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
                    phys_ok = bool(
                        rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=inst.nfp, sym=True)["linking_passed"]
                        and rb.check_coils_outside_plasma(pts_k, inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True)["coils_outside_plasma"]
                        and rb.check_coil_self_intersection(pts_k, minor_radius=ev["minor_radius"])["no_self_intersection"]
                    )
                ev_list.append({
                    "strict": bool(ev["strict"]),
                    "physically_valid_strict": bool(phys_ok),
                    "soft09": bool(ev["soft09"]),
                    "pts_unique": pts_k,
                    "nfp": int(inst.nfp),
                    "sym": True,
                    "minor_radius": float(ev["minor_radius"]),
                    "category": str(inst.category),
                    "mean_length_over_a": ev.get("planarity", {}).get("mean_length_over_a"),
                })
            all_evals[i_idx] = ev_list
        res = rb.compute_pass_at_k_and_diversity(all_evals)
    elif sk in ("envelope_36", "envelope_q0", "envelope_q1"):
        from scripts.probe_envelope_limits import _make_iter_like_tokamak, _make_rotating_ellipse_stellarator
        from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm
        pred_raw, _, _ = make_agla_predictor(
            Path(args.ckpt), fb_steps=args.fb_steps, use_early_1pass=use_1p, k_select=args.k_select, tighten_loose_reqs=False
        )
        ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
        w7x = [x for x in pl_i if x.instance_id == "desc_w7_x_planar_qi"][0]
        hsx = [x for x in ood_i if x.instance_id == "desc_hsx_qa_qh"][0]
        specs: list[tuple[str, str, np.ndarray, np.ndarray, int, int, np.ndarray]] = []
        for nc in (5, 7, 8, 9, 10, 12, 14, 16):
            specs.append((f"W7X_nc{nc}", "A1_nc", w7x.r_cos, w7x.z_sin, 5, nc, np.array([min(0.35, 1.5 / nc), 0.70, 3.5, 0.015])))
        for nc in (6, 8, 10, 12):
            specs.append((f"HSX_nc{nc}", "A1_nc", hsx.r_cos, hsx.z_sin, 4, nc, np.array([min(0.32, 1.6 / nc), 0.70, 3.5, 0.015])))
        for nf_t, ar_t, nc_t in [(6, 11.0, 4), (7, 12.5, 4), (8, 14.0, 4), (10, 16.0, 3)]:
            rc_s, zs_s = _make_rotating_ellipse_stellarator(nf_t, ar_t, 1.65, 0.025)
            specs.append((f"RotEll_nfp{nf_t}_nc{nc_t}", "A2_nfp", rc_s, zs_s, nf_t, nc_t, np.array([0.30, 0.70, 3.5, 0.015])))
        for cp_t in (0.7, 1.2, 1.6, 2.2, 3.0):
            specs.append((f"W7X_cp_{cp_t:.1f}a", "A3_req_cp", w7x.r_cos, w7x.z_sin, 5, 5, np.array([0.30, cp_t, 3.5, 0.02])))
        for cv_t in (3.5, 2.0, 1.5, 1.2):
            specs.append((f"W7X_cv_{cv_t:.1f}", "A3_req_cv", w7x.r_cos, w7x.z_sin, 5, 5, np.array([0.30, 0.75, cv_t, 0.02])))
        for fe_t in (0.01, 0.005, 0.002):
            specs.append((f"W7X_fe_{fe_t:.3f}", "A3_req_fe", w7x.r_cos, w7x.z_sin, 5, 5, np.array([0.30, 0.70, 3.5, fe_t])))
        for cc_t in (0.35, 0.60, 0.85):
            specs.append((f"W7X_cc_{cc_t:.2f}a", "A3_req_cc", w7x.r_cos, w7x.z_sin, 5, 5, np.array([cc_t, 0.75, 3.5, 0.02])))
        for ar_t, nf_t, nc_t in [(2.5, 2, 4), (25.0, 5, 5)]:
            rc_a, zs_a = _make_rotating_ellipse_stellarator(nf_t, ar_t, 1.45, 0.015)
            specs.append((f"RotEll_A{ar_t}_nfp{nf_t}_nc{nc_t}", "A4_aspect", rc_a, zs_a, nf_t, nc_t, np.array([0.25, 0.60, 3.5, 0.015])))
        rc_tok, zs_tok = _make_iter_like_tokamak(3.1, 1.70, 0.33)
        for nc_tok in (6, 9):
            specs.append((f"ITER_Tokamak_nc{nc_tok}", "A5_alien", rc_tok, zs_tok, 1, nc_tok, np.array([0.20, 0.55, 3.5, 0.01])))
        rc_16 = np.zeros((17, 33)); zs_16 = np.zeros((17, 33))
        ms_w, ns_tot = w7x.r_cos.shape; ns_w = (ns_tot - 1) // 2
        rc_16[:ms_w, 16 - ns_w : 16 + ns_w + 1] = w7x.r_cos; zs_16[:ms_w, 16 - ns_w : 16 + ns_w + 1] = w7x.z_sin
        rc_16[8, 22] = 1.5e-4; zs_16[8, 22] = -1.5e-4
        specs.append(("W7X_M16_N16_highorder", "A5_alien", rc_16, zs_16, 5, 5, np.array([0.30, 0.70, 3.5, 0.015])))
        if sk == "envelope_q0":
            specs = specs[:18]
        elif sk == "envelope_q1":
            specs = specs[18:]

        jax_lm = rb.make_frozen_jax_lm_optimizer()
        recs = []
        for idx_c, (cname, axis_n, rc_c, zs_c, nf_c, nc_c, rq_c) in enumerate(specs):
            dsurf = rb.build_desc_surface(rc_c, zs_c, nfp=nf_c, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, nf_c, True)
            (cx0, cy0, cz0, cur0), info = pred_raw(rc_c, zs_c, rq_c, nf_c, nc_c, seed=42, minor_radius=a_val)
            snaps = jax_lm(nf_c, nc_c, coil_order=7, sym=True)(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, rq_c, checkpoints=(0, 40))
            rec = {"tag": cname, "axis": axis_n, "nfp": nf_c, "ncoils": nc_c, "reqs": [float(x) for x in rq_c]}
            for st in (0, 40):
                cxs, cys, czs, curs, _ = snaps[st]
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs, reqs=rq_c, nfp=nf_c, sym=True,
                    surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    axis_curve=ax_xyz, r_cos=rc_c, z_sin=zs_c,
                )
                rec[f"s{st}"] = {
                    "score": float(ev["score"]), "strict": bool(ev["strict"]), "phys": bool(ev["physically_valid_strict"]),
                    "fe": float(ev["max_normalized_field_error"]), "cc": float(ev["min_normalized_coil_to_coil_distance"]),
                    "cp": float(ev["min_normalized_coil_to_plasma_distance"]), "cv": float(ev["max_normalized_coil_curvature"]),
                    "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
                }
            recs.append(rec)
            print(f"  [ENV {idx_c+1:2d}/{len(specs)}] {cname:24s} | s0(sc={rec['s0']['score']:.3f},fe={rec['s0']['fe']:.3f},cp={rec['s0']['cp']:.2f},Lk={int(rec['s0']['Lk'])}) -> s40(sc={rec['s40']['score']:.3f},p={int(rec['s40']['phys'])},fe={rec['s40']['fe']:.4f},Lk={int(rec['s40']['Lk'])})", flush=True)
        res = {
            "n_cases": len(recs),
            "s0_phys_rate": float(np.mean([r["s0"]["phys"] for r in recs])),
            "s40_phys_rate": float(np.mean([r["s40"]["phys"] for r in recs])),
            "s0_lk_rate": float(np.mean([r["s0"]["Lk"] for r in recs])),
            "s40_lk_rate": float(np.mean([r["s40"]["Lk"] for r in recs])),
            "s0_mean": float(np.mean([r["s0"]["score"] for r in recs])),
            "s40_mean": float(np.mean([r["s40"]["score"] for r in recs])),
            "cases": recs,
        }
    else:
        raise ValueError(f"Unknown single_suite={sk}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return 0


def eval_agla_orchestrator(args) -> int:
    if args.single_suite:
        return _eval_agla_suite_proc(args)
    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    use_1p = True if args.use_early_1pass else (False if args.no_early_1pass else None)
    cpu_ms = _time_agla_1core_cpu(Path(args.ckpt), fb_steps=args.fb_steps, use_early_1pass=use_1p)
    print(f"[AGLA EVAL {args.tag}] 1-core pinned CPU = {cpu_ms:.2f} ms", flush=True)

    suites = ["holdout_30", "id_60", "ood_q0", "ood_q3", "ood_q2", "ood_q1", "alien_3"]
    solo_suites: list[str] = []
    if args.mode == "eval_full_v11":
        suites = ["id_pass_k", "holdout_30", "id_tier_a", "ood_tier_a_q0", "ood_tier_a_q1", "ood_tier_a_q2", "ood_tier_a_q3", "envelope_q0", "envelope_q1", "id_60", "ood_q0", "ood_q3", "ood_q2", "ood_q1", "alien_3"]
        solo_suites = ["tier_b"]

    parts: dict[str, Any] = {}
    pending: list[tuple[str, Path, list[str]]] = []
    for sk in suites + solo_suites:
        sp = out_p.parent / f"{args.tag}_{sk}.json"
        if args.resume and sp.exists() and sp.stat().st_size > 64:
            print(f"  [RESUME] Reusing {sp}", flush=True)
            parts[sk] = json.loads(sp.read_text(encoding="utf-8"))
            continue
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--mode", args.mode, "--ckpt", str(args.ckpt), "--tag", str(args.tag),
            "--fb-steps", str(args.fb_steps), "--k-select", str(args.k_select),
            "--temp-z0", str(args.temp_z0),
            "--single-suite", sk, "--out", str(sp), "--desc-maxiter", str(args.desc_maxiter),
        ]
        if args.use_early_1pass:
            cmd.append("--use-early-1pass")
        if args.no_early_1pass:
            cmd.append("--no-early-1pass")
        if args.with_desc:
            cmd.append("--with-desc")
        pending.append((sk, sp, cmd))

    par_pending = [x for x in pending if x[0] not in solo_suites]
    solo_pending = [x for x in pending if x[0] in solo_suites]
    max_par = max(1, int(args.max_parallel))
    if par_pending:
        # Run accuracy-only subprocesses in parallel (XLA_PYTHON_CLIENT_PREALLOCATE=false avoids VRAM reservation conflicts!)
        sub_env = os.environ.copy()
        if max_par > 1:
            sub_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
        active: list[tuple[str, Path, subprocess.Popen]] = []
        queue = list(par_pending)
        while queue or active:
            while queue and len(active) < max_par:
                sk, sp, cmd = queue.pop(0)
                print(f"  [SPAWN {sk}] launching (active={len(active)+1}/{max_par})", flush=True)
                active.append((sk, sp, subprocess.Popen(cmd, cwd=str(REPO_DIR), env=sub_env)))
            still = []
            for sk, sp, proc in active:
                rc = proc.poll()
                if rc is None:
                    still.append((sk, sp, proc))
                else:
                    if rc != 0 or not sp.exists():
                        for _, _, p_rem in still:
                            p_rem.terminate()
                        raise RuntimeError(f"AGLA eval failed on {sk} (rc={rc})")
                    parts[sk] = json.loads(sp.read_text(encoding="utf-8"))
                    print(f"  [DONE {sk}] -> {sp.name}", flush=True)
            active = still
            if active:
                time.sleep(1.0)
    for sk, sp, cmd in solo_pending:
        print(f"  [SOLO {sk}] running uncontested for clean optimizer timing...", flush=True)
        proc = subprocess.run(cmd, cwd=str(REPO_DIR))
        if proc.returncode != 0 or not sp.exists():
            raise RuntimeError(f"AGLA eval failed on {sk} (rc={proc.returncode})")
        parts[sk] = json.loads(sp.read_text(encoding="utf-8"))

    # Merge 4x16 OOD chunks
    qs = [parts.pop(f"ood_q{qi}") for qi in range(4)]
    recs_ood = sorted([r for q in qs for r in q["per_instance"]], key=lambda r: int(r.get("orig_i", 0)))
    ood_64 = {
        "n": len(recs_ood),
        "strict": float(np.mean([r["strict"] for r in recs_ood])),
        "phys": float(np.mean([r["phys"] for r in recs_ood])),
        "mean_score": float(np.mean([r["score"] for r in recs_ood])),
        "fe_median": float(np.median([r["fe"] for r in recs_ood])),
        "si_rate": float(np.mean([r["si"] for r in recs_ood])),
        "lk_rate": float(np.mean([r["lk"] for r in recs_ood])),
        "init_ms_median": float(np.median([r["init_ms"] for r in recs_ood])),
        "per_instance": recs_ood,
    }
    report: dict[str, Any] = {
        "tag": args.tag,
        "ckpt": str(args.ckpt),
        "fb_steps": int(args.fb_steps),
        "k_select": int(args.k_select),
        "use_early_1pass": use_1p,
        "cpu_1core_ms": round(cpu_ms, 2),
        "id_60": parts["id_60"],
        "ood_64": ood_64,
        "alien_3": parts["alien_3"],
        "holdout_30": parts["holdout_30"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    if args.mode == "eval_full_v11":
        # Merge OOD Tier A chunks cleanly!
        report["id_pass_k"] = parts["id_pass_k"]
        report["id_tier_a"] = parts["id_tier_a"]
        report["ood_tier_a_chunks"] = [parts[f"ood_tier_a_q{qi}"] for qi in range(4)]
        # Compute exact weighted OOD Tier A overall for step_0 and step_40!
        ood_ta_overall = {}
        for sk_step in ("step_0", "step_5", "step_15", "step_40"):
            ws = [parts[f"ood_tier_a_q{qi}"]["by_step"][sk_step]["overall"] for qi in range(4)]
            ood_ta_overall[sk_step] = {
                "strict": float(np.mean([w["strict"] for w in ws])),
                "mean_score": float(np.mean([w["mean_score"] for w in ws])),
                "physically_valid_strict": float(np.mean([w["physically_valid_strict"] for w in ws])) if ws[0].get("physically_valid_strict") is not None else None,
            }
        report["ood_tier_a_overall"] = ood_ta_overall
        report["tier_b"] = parts["tier_b"]
        env_cases = parts["envelope_q0"]["cases"] + parts["envelope_q1"]["cases"]
        report["envelope_36"] = {
            "n_cases": len(env_cases),
            "s0_phys_rate": float(np.mean([r["s0"]["phys"] for r in env_cases])),
            "s40_phys_rate": float(np.mean([r["s40"]["phys"] for r in env_cases])),
            "s0_lk_rate": float(np.mean([r["s0"]["Lk"] for r in env_cases])),
            "s40_lk_rate": float(np.mean([r["s40"]["Lk"] for r in env_cases])),
            "s0_mean": float(np.mean([r["s0"]["score"] for r in env_cases])),
            "s40_mean": float(np.mean([r["s40"]["score"] for r in env_cases])),
            "cases": env_cases,
        }

    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    r_id, r_al, mb = report["id_60"], report["alien_3"], report["holdout_30"]
    c35 = float(mb["basin_coverage_unconditional"].get("cov@0.35a", 0.0))
    c50 = float(mb["basin_coverage_unconditional"].get("cov@0.50a", 0.0))
    print(
        f"\n[AGLA SUMMARY {args.tag}] 1c_CPU={cpu_ms:.1f}ms | ID phys0={r_id['phys']:.3f} mean0={r_id['mean_score']:.3f} fe={r_id['fe_median']:.4f} (SI={r_id['si_rate']:.3f},Lk={r_id['lk_rate']:.3f}) | "
        f"OOD phys0={ood_64['phys']:.3f} mean0={ood_64['mean_score']:.3f} fe={ood_64['fe_median']:.4f} (SI={ood_64['si_rate']:.3f},Lk={ood_64['lk_rate']:.3f}) | "
        f"Alien mean0={r_al['mean_score']:.3f} Lk={r_al['lk_rate']:.3f} | HO cov35={c35:.3f} cov50={c50:.3f} val={mb['n_shapes_with_ge1_valid']}/30",
        flush=True,
    )
    return 0


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="AGLA-Flow (Adjoint-Guided Late-Activation Flow) Phase 2 & 3 Pipeline")
    parser.add_argument("--mode", choices=("build_ood_gen2", "bench_cpu", "train_iter1", "train_iter2_fast", "train_v25_cleanup", "eval_screen", "eval_full_v11"), required=True)
    parser.add_argument("--joint-dataset", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    parser.add_argument("--sidecar", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    parser.add_argument("--ood-cert-npz", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert.npz"))
    parser.add_argument("--ood-gen2-npz", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert_gen2frame.npz"))
    parser.add_argument("--gen2-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"))
    parser.add_argument("--init-agla-ckpt", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--out-ckpt", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--tag", type=str, default="agla_v1")
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--distill-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ood-frac", type=float, default=0.35)
    parser.add_argument("--mu-prox", type=float, default=0.015)
    parser.add_argument("--fb-steps", type=int, default=1)
    parser.add_argument("--k-select", type=int, default=1)
    parser.add_argument("--temp-z0", type=float, default=1.0)
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--use-early-1pass", action="store_true")
    parser.add_argument("--no-early-1pass", action="store_true")
    parser.add_argument("--with-desc", action="store_true")
    parser.add_argument("--desc-maxiter", type=int, default=400)
    parser.add_argument("--max-parallel", type=int, default=4)
    parser.add_argument("--single-suite", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.mode == "build_ood_gen2":
        return build_ood_gen2_frame(args)
    if args.mode == "bench_cpu":
        return bench_cpu(args)
    if args.mode in ("train_iter1", "train_iter2_fast", "train_v25_cleanup"):
        return train_agla(args)
    return eval_agla_orchestrator(args)


if __name__ == "__main__":
    raise SystemExit(main())
