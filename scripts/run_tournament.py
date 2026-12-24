#!/usr/bin/env python3
"""Phase 1 4-Bet Tournament Trainer & Apples-to-Apples Evaluator (Bets A, B, C, D).

Trains and screens all 4 distinct architectures on the EXACT same frozen Phase I prior,
arclength-canonical sidecar, locked `dipole P_bs=64` kernel, and identical `z_0` seeds:
  - Bet A (`AMP-Flow v3`):     Frozen Phase I (6 Euler) + M=2 dead-zone hinge `Delta_psi`
  - Bet B (`Physics Hybrid`):  B1 = Phase I + M=1 `Delta_psi` + 1-step Learned PCG-GN;
                               B2 = Phase I + 1-step Learned PCG-GN (0 neural `Delta_psi`)
  - Bet C (`Late-Activation`): Freeze Phase I early (`t < 0.65`), physics-align late (`t >= 0.65`) + M=1 `Delta_psi`
  - Bet D (`3D MM CoilTok-M`): 1-pass `z_0`-bijection-distilled Surface-Cloud generator (1 NFE!) + 1 lookback `Delta_psi`

Evaluates every bet strictly on: `ID-60`, `OOD-64`, `Holdout-30` (`K=16`), `Alien-3` (`ITER_nc9`, `HSX_nc12`,
`W7X_cp=1.2a`), and honest 1-core pinned CPU ms -> writes `tournament_4bet_scoreboard.json`.
"""

from __future__ import annotations

import argparse
import gc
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
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm
from scripts.train_amp_flow import _build_alien_triad, _eval_step0_suite, make_amp_flow_predictor
from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax, _compute_quasr_sampling_probs


def _load_training_arrays(joint_path: str, sidecar_path: str):
    import jax.numpy as jnp

    jd = np.load(joint_path, allow_pickle=False)
    sd = np.load(sidecar_path, allow_pickle=False)
    src_np = np.asarray(jd["src_all"], dtype=np.int8)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    nfp_np = np.asarray(jd["nfp_all"], dtype=np.int32)
    nc_np = np.asarray(jd["nc_all"], dtype=np.int32)
    cs_tr = np.nonzero((src_np == 0) & (~val_np))[0].astype(np.int32)
    q_tr = np.nonzero((src_np == 1) & (~val_np))[0].astype(np.int32)
    q_probs = _compute_quasr_sampling_probs(nfp_np[q_tr], nc_np[q_tr], power=0.65) if len(q_tr) else None
    return {
        "surf_feats_u": jnp.asarray(sd["surf_feats_u"], jnp.float32),
        "surf_xyz_u": jnp.asarray(sd["surf_xyz_u"], jnp.float32),
        "surf_nrm_u": jnp.asarray(sd["surf_nrm_u"], jnp.float32),
        "surf_da_u": jnp.asarray(sd["surf_da_u"], jnp.float32),
        "surf_ze_u": jnp.asarray(sd["surf_ze_u"], jnp.float32),
        "bdy_rc_u": jnp.asarray(sd["bdy_rc_u"], jnp.float32),
        "bdy_zs_u": jnp.asarray(sd["bdy_zs_u"], jnp.float32),
        "a_n_u": jnp.asarray(jd["a_n_u"], jnp.float32),
        "elong_u": jnp.asarray(jd["elong_u"], jnp.float32),
        "loc_all": jnp.asarray(jd["loc_all"], jnp.float32),
        "ctx_all": jnp.asarray(jd["ctx_all"], jnp.float32),
        "phi_all": jnp.asarray(jd["phi_all"], jnp.float32),
        "axc_all": jnp.asarray(jd["axc_all"], jnp.float32),
        "nfp_all": jnp.asarray(jd["nfp_all"], jnp.int32),
        "nc_all": jnp.asarray(jd["nc_all"], jnp.int32),
        "bdy_all": jnp.asarray(jd["bdy_all"], jnp.int32),
        "ach_reqs": jnp.asarray(jd["ach_reqs"], jnp.float32),
        "cs_tr": cs_tr,
        "q_tr": q_tr,
        "q_probs": q_probs,
    }


def _relax_gt_reqs_jax(ach_b, k_r, cfg):
    import jax
    import jax.numpy as jnp

    k1, k2, k3, k4 = jax.random.split(k_r, 4)
    B = ach_b.shape[0]
    r_cc = jnp.clip((ach_b[:, 0] / jnp.float32(cfg["margin_cc"])) * jax.random.uniform(k1, (B,), minval=0.80, maxval=0.98), 0.05, 4.0)
    r_cp = jnp.clip((ach_b[:, 1] / jnp.float32(cfg["margin_cp"])) * jax.random.uniform(k2, (B,), minval=0.82, maxval=0.98), 0.10, 4.0)
    r_cv = jnp.clip((ach_b[:, 2] / jnp.float32(cfg["margin_cv"])) * jax.random.uniform(k3, (B,), minval=1.02, maxval=1.25), 0.40, 15.0)
    r_fe = jnp.clip((ach_b[:, 3] / jnp.float32(cfg["margin_fe"])) * jax.random.uniform(k4, (B,), minval=1.02, maxval=1.35), 0.005, 0.25)
    return jnp.stack([r_cc, r_cp, r_cv, r_fe], axis=-1)


def _sample_batch_idx(rng_np, data, batch_size: int) -> np.ndarray:
    n_q = int(round(batch_size * 0.30)) if len(data["q_tr"]) else 0
    n_cs = batch_size - n_q
    cs_b = rng_np.choice(data["cs_tr"], size=n_cs, replace=False)
    if n_q > 0:
        q_b = rng_np.choice(data["q_tr"], size=n_q, replace=(len(data["q_tr"]) < n_q), p=data["q_probs"])
        return np.concatenate([cs_b, q_b], axis=0)
    return cs_b


# =============================================================================
# 1. Bet B Trainer: Learned Diagonal-Preconditioned Matrix-Free CG-GN
# =============================================================================


def train_bet_b(args) -> int:
    """Train lightweight (~0.05M) diagonal metric preconditioner for matrix-free PCG-GN (Bet B1 & B2)."""
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Bet B] Training Learned PCG-GN preconditioner from {args.bet0_ckpt}...", flush=True)
    with Path(args.bet0_ckpt).open("rb") as f:
        b0 = pickle.load(f)
    cfg = dict(b0["cfg"])
    cfg["use_bf16"] = False  # exact fp32 JVP/VJP for PCG-GN
    params_gen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_gen"])
    params_fb = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_fb"])
    mode_mean = jnp.asarray(b0["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(b0["mode_std"], jnp.float32)

    data = _load_training_arrays(args.joint_dataset, args.sidecar)
    phys_eval = af.make_amp_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), kernel=str(cfg["bs_kernel"]), cfg=cfg)
    pcggn_train = af.make_learned_pcggn_solver(phys_eval, mu_prox=float(cfg["mu_prox"]), n_gn_steps=1, cg_iters=3)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    key = jax.random.PRNGKey(args.seed + 201)
    key, k_p = jax.random.split(key)
    pcg_params = af.init_pcggn_precond_params(k_p, d_hid=128)
    pcg_ema = jax.tree_util.tree_map(lambda x: x.copy(), pcg_params)
    print(f"  Bet B preconditioner params: {scfm.count_params(pcg_params):,}", flush=True)

    sched = optax.warmup_cosine_decay_schedule(1e-4, 1e-3, 60, args.steps, 5e-5)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(pcg_params)

    @jax.jit
    def step_fn(p_pcg, ema_p, st, b_idx, sk):
        k_req, k_z, k_br = jax.random.split(sk, 3)
        bi = data["bdy_all"][b_idx]
        sf, sxyz, snrm, sda, sze = data["surf_feats_u"][bi], data["surf_xyz_u"][bi], data["surf_nrm_u"][bi], data["surf_da_u"][bi], data["surf_ze_u"][bi]
        brc, bzs = data["bdy_rc_u"][bi], data["bdy_zs_u"][bi]
        ctx, phi, axc, nfp, nc = data["ctx_all"][b_idx], data["phi_all"][b_idx], data["axc_all"][b_idx], data["nfp_all"][b_idx], data["nc_all"][b_idx]
        a_b, el_b = data["a_n_u"][bi], data["elong_u"][bi]
        msk = idx_nc_j < nc[:, None]
        reqs_b = _relax_gt_reqs_jax(data["ach_reqs"][b_idx], k_req, cfg)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(brc, bzs, axc, phi, msk, reqs_b[:, 0], reqs_b[:, 1], nfp, a_b)

        # Generate Phase I start (6-step Euler) + half batch also gets M=1 Delta_psi so PCG works for BOTH B1 & B2!
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (b_idx.shape[0], scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)
        sh, cd = scfm.encode_surface(params_gen, sf, glob_b, cfg)
        kv = scfm.precompute_ca_kv(params_gen, sh, cfg)
        dt = jnp.float32(1.0 / 6.0)
        x_p1, _ = jax.lax.scan(
            lambda x, i: ((x + dt * scfm.predict_velocity(params_gen, sh, sze, cd, x, jnp.full((x.shape[0],), i * dt), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv)) * msk[:, :, None], None),
            z0, jnp.arange(6),
        )
        loc_p1 = base_b + x_p1 * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_p1 = jax.vmap(phys_eval)(loc_p1, axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b)
        dx1 = af.apply_amp_feedback_step(params_fb, x_p1, ev_p1["f_surf"], ev_p1["f_coil"], sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, 0, cfg, surf_h_enc=sh)
        x_m1 = (x_p1 + dx1) * msk[:, :, None]
        use_m1 = jax.random.uniform(k_br, (b_idx.shape[0],)) < 0.50
        x_start = jax.lax.stop_gradient(jnp.where(use_m1[:, None, None], x_m1, x_p1))

        def _loss_mb(pp, x_s, b_s, ctx_s, ax_s, ph_s, mk_s, nf_s, sx_s, sn_s, sd_s, a_s, gl_s, rq_s):
            def _one(x0_i, b_i, ctx_i, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, a_i, gl_i, rq_i):
                x_new = jax.checkpoint(pcggn_train)(pp, x0_i, b_i, mode_mean, mode_std, ctx_i, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, a_i, gl_i, rq_i)
                loc_n = b_i + x_new * mode_std[None, :] + mode_mean[None, :]
                ev_n = phys_eval(loc_n, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, a_i, rq_i)
                return 25.0 * jnp.log1p(jnp.maximum(ev_n["j_hinge"], 0.0) / 25.0), ev_n["fe_max"]

            ls, fes = jax.vmap(_one)(x_s, b_s, ctx_s, ax_s, ph_s, mk_s, nf_s, sx_s, sn_s, sd_s, a_s, gl_s, rq_s)
            return jnp.mean(ls), jnp.mean(fes)

        n_mb = max(1, b_idx.shape[0] // 8)
        mb_sz = b_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_loss_mb, has_aux=True)

        def _acc_b(carry, mi):
            la, fa, ga = carry
            sl = lambda arr: jax.lax.dynamic_slice_in_dim(arr, mi * mb_sz, mb_sz, axis=0)
            (li, fi), gi = vg(
                p_pcg, sl(x_start), sl(base_b), sl(ctx_c), sl(axc), sl(phi), sl(msk), sl(nfp),
                sl(sxyz), sl(snrm), sl(sda), sl(a_b), sl(glob_b), sl(reqs_b),
            )
            return (la + li, fa + fi, jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, p_pcg)
        (ls_s, fe_s, gs), _ = jax.lax.scan(_acc_b, (jnp.float32(0.0), jnp.float32(0.0), z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        loss = ls_s * inv
        fe_after = fe_s * inv
        fe_before = jnp.mean(ev_p1["fe_max"])
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, jnp.zeros_like(g)), gs)
        ups, st_n = opt.update(grads, st, p_pcg)
        p_n = optax.apply_updates(p_pcg, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.99 * e + 0.01 * x, ema_p, p_n)
        return p_n, ema_n, st_n, loss, fe_before, fe_after

    rng_np = np.random.default_rng(args.seed + 202)
    t_tr = time.time()
    for step in range(1, args.steps + 1):
        b_idx = _sample_batch_idx(rng_np, data, args.batch_size)
        key, sk = jax.random.split(key)
        pcg_params, pcg_ema, opt_state, loss, fb_, fa_ = step_fn(pcg_params, pcg_ema, opt_state, jnp.asarray(b_idx), sk)
        if step % args.log_every == 0 or step == 1:
            print(f"  [Bet B PCG-GN] step {step:4d}/{args.steps} ({step/max(time.time()-t_tr,1e-6):.2f} it/s) | J={float(loss):.4f} | fe_p1={float(fb_):.3f}->fe_pcg={float(fa_):.3f}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(b0)
    payload["stage"] = "bet_b_pcggn"
    payload["params_pcg"] = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), pcg_ema)
    payload["elapsed_s"] = round(time.time() - t0, 1)
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[Bet B DONE] Saved {out_p} in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# 2. Bet C Trainer: Late-Activation Flow (Freeze t < 0.65, Align t >= 0.65 + M=1)
# =============================================================================


def train_bet_c(args) -> int:
    """Bet C: Freeze Phase I early layout (t < 0.65), physics-align late steps (t >= 0.65) + M=1 Delta_psi."""
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Bet C] Training Late-Activation Flow (t_cut=0.65 + M=1 feedback) from {args.bet0_ckpt}...", flush=True)
    with Path(args.bet0_ckpt).open("rb") as f:
        b0 = pickle.load(f)
    cfg = dict(b0["cfg"])
    cfg["use_bf16"] = bool(args.use_bf16)
    cfg["t_cut"] = 0.65
    cfg["n_early"] = 4
    cfg["n_late"] = 2

    p_early = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_gen"])
    p_train = {
        "late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_gen"]),
        "fb": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_fb"]),
    }
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_train)
    mode_mean = jnp.asarray(b0["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(b0["mode_std"], jnp.float32)

    data = _load_training_arrays(args.joint_dataset, args.sidecar)
    phys_eval = af.make_amp_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), kernel=str(cfg["bs_kernel"]), cfg=cfg)
    phys_ckpt = jax.checkpoint(phys_eval)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    mu_prox = jnp.float32(cfg["mu_prox"])
    n_ze_loss, n_th_loss = 36, 24

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(300, args.steps // 10), args.steps, args.lr * 0.05)
    # Use 0.35x LR on late velocity net vs 1.0x LR on M=1 feedback so early geometry stays rock-stable!
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {"late": optax.adamw(lambda s: 0.35 * sched(s), weight_decay=1e-4), "fb": optax.adamw(sched, weight_decay=1e-4)},
            {"late": "late", "fb": "fb"},
        ),
    )
    opt_state = opt.init(p_train)

    def _mb_loss(pt, b_idx, sk):
        k_req, k_z, k_jit = jax.random.split(sk, 3)
        B = b_idx.shape[0]
        bi = data["bdy_all"][b_idx]
        sf, sxyz, snrm, sda, sze = data["surf_feats_u"][bi], data["surf_xyz_u"][bi], data["surf_nrm_u"][bi], data["surf_da_u"][bi], data["surf_ze_u"][bi]
        brc, bzs = data["bdy_rc_u"][bi], data["bdy_zs_u"][bi]
        ctx, phi, axc, nfp, nc = data["ctx_all"][b_idx], data["phi_all"][b_idx], data["axc_all"][b_idx], data["nfp_all"][b_idx], data["nc_all"][b_idx]
        a_b, el_b = data["a_n_u"][bi], data["elong_u"][bi]
        msk = idx_nc_j < nc[:, None]
        reqs_b = _relax_gt_reqs_jax(data["ach_reqs"][b_idx], k_req, cfg)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(brc, bzs, axc, phi, msk, reqs_b[:, 0], reqs_b[:, 1], nfp, a_b)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        # Frozen Phase I reference trajectory: 0 -> 0.65 (4 steps) -> 1.0 (2 steps)
        sh_e, cd_e = scfm.encode_surface(p_early, sf, glob_b, cfg)
        kv_e = scfm.precompute_ca_kv(p_early, sh_e, cfg)
        dt_e = jnp.float32(0.65 / 4.0)
        x_mid, _ = jax.lax.scan(
            lambda x, i: ((x + dt_e * scfm.predict_velocity(p_early, sh_e, sze, cd_e, x, jnp.full((B,), i * dt_e), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_e)) * msk[:, :, None], None),
            z0, jnp.arange(4),
        )
        dt_l = jnp.float32(0.35 / 2.0)
        x_ref, _ = jax.lax.scan(
            lambda x, i: ((x + dt_l * scfm.predict_velocity(p_early, sh_e, sze, cd_e, x, jnp.full((B,), 0.65 + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_e)) * msk[:, :, None], None),
            x_mid, jnp.arange(2),
        )
        x_mid = jax.lax.stop_gradient(x_mid)
        x_ref = jax.lax.stop_gradient(x_ref)

        # Trainable late ODE (t = 0.65 -> 1.0, 2 Euler steps)
        sh_l, cd_l = scfm.encode_surface(pt["late"], sf, glob_b, cfg)
        kv_l = scfm.precompute_ca_kv(pt["late"], sh_l, cfg)
        x_late, _ = jax.lax.scan(
            lambda x, i: ((x + dt_l * scfm.predict_velocity(pt["late"], sh_l, sze, cd_l, x, jnp.full((B,), 0.65 + i * dt_l), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_l)) * msk[:, :, None], None),
            x_mid, jnp.arange(2),
        )

        # Genuine super-Nyquist 36x24 phase-jittered loss grid!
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
        ev_l_loss = jax.vmap(phys_ckpt)(loc_l, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)
        ev_l_fb = jax.vmap(phys_ckpt)(jax.lax.stop_gradient(loc_l), axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b)
        dx1 = af.apply_amp_feedback_step(
            pt["fb"], x_late, jax.lax.stop_gradient(ev_l_fb["f_surf"]), jax.lax.stop_gradient(ev_l_fb["f_coil"]),
            sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, 0, cfg, surf_h_enc=sh_l,
        )
        x_fin = (x_late + dx1) * msk[:, :, None]
        loc_f = base_b + x_fin * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_f_loss = jax.vmap(phys_ckpt)(loc_f, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)

        cap = lambda z: 25.0 * jnp.log1p(jnp.maximum(z, 0.0) / 25.0)
        j_f = jnp.mean(cap(ev_f_loss["j_hinge"]))
        j_l = jnp.mean(cap(ev_l_loss["j_hinge"]))
        prox = 0.5 * mu_prox * jnp.mean(jnp.sum(msk[:, :, None] * (x_fin - x_ref) ** 2, axis=(1, 2)))
        return j_f + 0.35 * j_l + prox, (j_f, j_l, prox, jnp.mean(ev_l_loss["fe_max"]), jnp.mean(ev_f_loss["fe_max"]), jnp.mean((ev_f_loss["j_raw"] <= 1e-6).astype(jnp.float32)))

    @jax.jit
    def train_step(pt, ema_t, st, b_idx, sk):
        n_mb = 4
        mb_sz = b_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss, has_aux=True)

        def _acc(carry, mi):
            ta, aa, ga = carry
            sub = jax.lax.dynamic_slice_in_dim(b_idx, mi * mb_sz, mb_sz, axis=0)
            (ti, ai), gi = vg(pt, sub, jax.random.fold_in(sk, mi))
            return (ta + ti, tuple(x + y for x, y in zip(aa, ai)), jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, pt)
        (ts, axs, gs), _ = jax.lax.scan(_acc, (jnp.float32(0.0), tuple(jnp.float32(0.0) for _ in range(6)), z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, jnp.zeros_like(g)), gs)
        ups, st_n = opt.update(grads, st, pt)
        pt_n = optax.apply_updates(pt, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema_t, pt_n)
        return pt_n, ema_n, st_n, ts * inv, tuple(x * inv for x in axs)

    rng_np = np.random.default_rng(args.seed + 301)
    key = jax.random.PRNGKey(args.seed + 302)
    accs = np.zeros(6, dtype=np.float64); cnt = 0; t_tr = time.time()
    for step in range(1, args.steps + 1):
        b_idx = _sample_batch_idx(rng_np, data, args.batch_size)
        key, sk = jax.random.split(key)
        p_train, p_ema, opt_state, _, aux = train_step(p_train, p_ema, opt_state, jnp.asarray(b_idx), sk)
        accs += np.array([float(x) for x in aux]); cnt += 1
        if step % args.log_every == 0 or step == 1:
            m = accs / max(cnt, 1)
            print(f"  [Bet C Late-Act] step {step:5d}/{args.steps} ({step/max(time.time()-t_tr,1e-6):.2f} it/s) | Jf={m[0]:.3f} Jl={m[1]:.3f} prox={m[2]:.3f} | fe_late={m[3]:.3f}->fe_fin={m[4]:.3f} raw_pass={m[5]:.3f}", flush=True)
            accs[:] = 0.0; cnt = 0

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "bet_c_late_activation",
        "cfg": cfg,
        "params_gen": b0["params_gen"],  # early frozen
        "params_gen_late": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema["late"]),
        "params_fb": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema["fb"]),
        "mode_mean": b0["mode_mean"],
        "mode_std": b0["mode_std"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[Bet C DONE] Saved {out_p} in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# 3. Bet D Trainer: 3D Multi-Modal CoilTok-M (1-Pass Bijection + 1 Lookback)
# =============================================================================


def train_bet_d(args) -> int:
    """Bet D: Stage D1 (1-step z0->x1 bijection distillation) + Stage D2 (joint 1-pass + 1 lookback hinge)."""
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Bet D] Training 3D Multi-Modal CoilTok-M (1-Pass + 1 Lookback) from {args.bet0_ckpt}...", flush=True)
    with Path(args.bet0_ckpt).open("rb") as f:
        b0 = pickle.load(f)
    cfg = dict(b0["cfg"])
    cfg["use_bf16"] = bool(args.use_bf16)

    p_teach = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_gen"])
    p_1pass = jax.tree_util.tree_map(lambda x: x.copy(), p_teach)
    p_1pass_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_teach)
    mode_mean = jnp.asarray(b0["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(b0["mode_std"], jnp.float32)

    data = _load_training_arrays(args.joint_dataset, args.sidecar)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    # ---- Stage D1: Deterministic per-seed bijection distillation (z0 -> x1_PhaseI(z0)) ----
    d1_steps = int(args.d1_steps)
    sched_d1 = optax.warmup_cosine_decay_schedule(5e-5, 3e-4, min(300, d1_steps // 10), d1_steps, 3e-5)
    opt_d1 = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched_d1, weight_decay=1e-4))
    st_d1 = opt_d1.init(p_1pass)

    @jax.jit
    def d1_step(p1, ema1, st, b_idx, sk):
        k_req, k_z = jax.random.split(sk, 2)
        B = b_idx.shape[0]
        bi = data["bdy_all"][b_idx]
        sf, sze, a_b, el_b = data["surf_feats_u"][bi], data["surf_ze_u"][bi], data["a_n_u"][bi], data["elong_u"][bi]
        ctx, phi, nfp, nc = data["ctx_all"][b_idx], data["phi_all"][b_idx], data["nfp_all"][b_idx], data["nc_all"][b_idx]
        msk = idx_nc_j < nc[:, None]
        reqs_b = _relax_gt_reqs_jax(data["ach_reqs"][b_idx], k_req, cfg)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        # Frozen 6-step Euler Phase I teacher (exact deterministic map z0 -> x1_teach!)
        sh_t, cd_t = scfm.encode_surface(p_teach, sf, glob_b, cfg)
        kv_t = scfm.precompute_ca_kv(p_teach, sh_t, cfg)
        dt = jnp.float32(1.0 / 6.0)
        x1_t, _ = jax.lax.scan(
            lambda x, i: ((x + dt * scfm.predict_velocity(p_teach, sh_t, sze, cd_t, x, jnp.full((B,), i * dt), ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_t)) * msk[:, :, None], None),
            z0, jnp.arange(6),
        )
        x1_t = jax.lax.stop_gradient(x1_t)

        def _l(pp):
            sh, cd = scfm.encode_surface(pp, sf, glob_b, cfg)
            v0 = scfm.predict_velocity(pp, sh, sze, cd, z0, jnp.zeros((B,), jnp.float32), ctx_c, phi, msk, nfp, cfg)
            x_hat = (z0 + v0) * msk[:, :, None]
            denom = jnp.maximum(jnp.sum(msk.astype(jnp.float32)) * float(scfm.LATENT_DIM), 1.0)
            return jnp.sum(jnp.where(msk[:, :, None], (x_hat - x1_t) ** 2, 0.0)) / denom

        loss, grads = jax.value_and_grad(_l)(p1)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads)
        ups, st_n = opt_d1.update(grads, st, p1)
        p_n = optax.apply_updates(p1, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema1, p_n)
        return p_n, ema_n, st_n, loss

    rng_np = np.random.default_rng(args.seed + 401)
    key = jax.random.PRNGKey(args.seed + 402)
    t_d1 = time.time()
    print(f"  [Bet D Stage D1] 1-pass z0 bijection distillation ({d1_steps} steps, batch=256)...", flush=True)
    for step in range(1, d1_steps + 1):
        b_idx = _sample_batch_idx(rng_np, data, 256)
        key, sk = jax.random.split(key)
        p_1pass, p_1pass_ema, st_d1, loss = d1_step(p_1pass, p_1pass_ema, st_d1, jnp.asarray(b_idx), sk)
        if step % 1000 == 0 or step == 1:
            print(f"    [D1] step {step:5d}/{d1_steps} ({step/max(time.time()-t_d1,1e-6):.1f} it/s) | distill_mse={float(loss):.4f}", flush=True)

    # ---- Stage D2: Joint 1-pass + 1 Biot-Savart Lookback under dead-zone hinge-proximal tether! ----
    p_train = {
        "gen1": jax.tree_util.tree_map(lambda x: x.copy(), p_1pass_ema),
        "fb": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), b0["params_fb"]),
    }
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_train)
    p_d1_anchor = jax.tree_util.tree_map(lambda x: x.copy(), p_1pass_ema)  # Frozen 1-pass basin anchor!

    phys_eval = af.make_amp_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), kernel=str(cfg["bs_kernel"]), cfg=cfg)
    phys_ckpt = jax.checkpoint(phys_eval)
    mu_prox = jnp.float32(cfg["mu_prox"])
    n_ze_loss, n_th_loss = 36, 24

    sched_d2 = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(300, args.steps // 10), args.steps, args.lr * 0.05)
    opt_d2 = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(
            {"gen1": optax.adamw(lambda s: 0.30 * sched_d2(s), weight_decay=1e-4), "fb": optax.adamw(sched_d2, weight_decay=1e-4)},
            {"gen1": "gen1", "fb": "fb"},
        ),
    )
    st_d2 = opt_d2.init(p_train)

    def _mb_loss_d2(pt, b_idx, sk):
        k_req, k_z, k_jit = jax.random.split(sk, 3)
        B = b_idx.shape[0]
        bi = data["bdy_all"][b_idx]
        sf, sxyz, snrm, sda, sze = data["surf_feats_u"][bi], data["surf_xyz_u"][bi], data["surf_nrm_u"][bi], data["surf_da_u"][bi], data["surf_ze_u"][bi]
        brc, bzs = data["bdy_rc_u"][bi], data["bdy_zs_u"][bi]
        ctx, phi, axc, nfp, nc = data["ctx_all"][b_idx], data["phi_all"][b_idx], data["axc_all"][b_idx], data["nfp_all"][b_idx], data["nc_all"][b_idx]
        a_b, el_b = data["a_n_u"][bi], data["elong_u"][bi]
        msk = idx_nc_j < nc[:, None]
        reqs_b = _relax_gt_reqs_jax(data["ach_reqs"][b_idx], k_req, cfg)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(brc, bzs, axc, phi, msk, reqs_b[:, 0], reqs_b[:, 1], nfp, a_b)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)
        t0_v = jnp.zeros((B,), jnp.float32)

        # Frozen D1 multi-basin anchor x_anc(z0)
        sh_a, cd_a = scfm.encode_surface(p_d1_anchor, sf, glob_b, cfg)
        x_anc = jax.lax.stop_gradient((z0 + scfm.predict_velocity(p_d1_anchor, sh_a, sze, cd_a, z0, t0_v, ctx_c, phi, msk, nfp, cfg)) * msk[:, :, None])

        # Trainable 1-pass generator + 1 Biot-Savart lookback!
        sh1, cd1 = scfm.encode_surface(pt["gen1"], sf, glob_b, cfg)
        x_1p = (z0 + scfm.predict_velocity(pt["gen1"], sh1, sze, cd1, z0, t0_v, ctx_c, phi, msk, nfp, cfg)) * msk[:, :, None]

        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze, u_th = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0), jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)
        l_xyz, l_nrm, l_da, _ = jax.vmap(
            lambda rc_i, zs_i, nf_i, uz, ut: af.eval_surface_grid_jax(
                rc_i, zs_i, nf_i,
                (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss)),
                (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss))),
            )
        )(brc, bzs, nfp, u_ze, u_th)

        loc_1p = base_b + x_1p * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_1p_loss = jax.vmap(phys_ckpt)(loc_1p, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)
        ev_1p_fb = jax.vmap(phys_ckpt)(jax.lax.stop_gradient(loc_1p), axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b)
        dx1 = af.apply_amp_feedback_step(
            pt["fb"], x_1p, jax.lax.stop_gradient(ev_1p_fb["f_surf"]), jax.lax.stop_gradient(ev_1p_fb["f_coil"]),
            sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, 0, cfg, surf_h_enc=sh1,
        )
        x_fin = (x_1p + dx1) * msk[:, :, None]
        loc_f = base_b + x_fin * mode_std[None, None, :] + mode_mean[None, None, :]
        ev_f_loss = jax.vmap(phys_ckpt)(loc_f, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)

        cap = lambda z: 25.0 * jnp.log1p(jnp.maximum(z, 0.0) / 25.0)
        j_f = jnp.mean(cap(ev_f_loss["j_hinge"]))
        j_1 = jnp.mean(cap(ev_1p_loss["j_hinge"]))
        prox = 0.5 * mu_prox * jnp.mean(jnp.sum(msk[:, :, None] * (x_fin - x_anc) ** 2, axis=(1, 2)))
        return j_f + 0.40 * j_1 + prox, (j_f, j_1, prox, jnp.mean(ev_1p_loss["fe_max"]), jnp.mean(ev_f_loss["fe_max"]), jnp.mean((ev_f_loss["j_raw"] <= 1e-6).astype(jnp.float32)))

    @jax.jit
    def d2_step(pt, ema_t, st, b_idx, sk):
        n_mb = 4
        mb_sz = b_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss_d2, has_aux=True)

        def _acc(carry, mi):
            ta, aa, ga = carry
            sub = jax.lax.dynamic_slice_in_dim(b_idx, mi * mb_sz, mb_sz, axis=0)
            (ti, ai), gi = vg(pt, sub, jax.random.fold_in(sk, mi))
            return (ta + ti, tuple(x + y for x, y in zip(aa, ai)), jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, pt)
        (ts, axs, gs), _ = jax.lax.scan(_acc, (jnp.float32(0.0), tuple(jnp.float32(0.0) for _ in range(6)), z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, jnp.zeros_like(g)), gs)
        ups, st_n = opt_d2.update(grads, st, pt)
        pt_n = optax.apply_updates(pt, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema_t, pt_n)
        return pt_n, ema_n, st_n, ts * inv, tuple(x * inv for x in axs)

    print(f"  [Bet D Stage D2] Joint 1-pass + 1 lookback hinge ({args.steps} steps, batch={args.batch_size})...", flush=True)
    accs = np.zeros(6, dtype=np.float64); cnt = 0; t_d2 = time.time()
    for step in range(1, args.steps + 1):
        b_idx = _sample_batch_idx(rng_np, data, args.batch_size)
        key, sk = jax.random.split(key)
        p_train, p_ema, st_d2, _, aux = d2_step(p_train, p_ema, st_d2, jnp.asarray(b_idx), sk)
        accs += np.array([float(x) for x in aux]); cnt += 1
        if step % args.log_every == 0 or step == 1:
            m = accs / max(cnt, 1)
            print(f"    [D2] step {step:5d}/{args.steps} ({step/max(time.time()-t_d2,1e-6):.2f} it/s) | Jf={m[0]:.3f} J1p={m[1]:.3f} prox={m[2]:.3f} | fe_1p={m[3]:.3f}->fe_fin={m[4]:.3f} raw_pass={m[5]:.3f}", flush=True)
            accs[:] = 0.0; cnt = 0

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "bet_d_mm_coiltok_m",
        "cfg": cfg,
        "params_gen_1pass": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema["gen1"]),
        "params_fb": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema["fb"]),
        "mode_mean": b0["mode_mean"],
        "mode_std": b0["mode_std"],
        "elapsed_s": round(time.time() - t0, 1),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[Bet D DONE] Saved {out_p} in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# 4. Unified Predictor & Strict Apples-to-Apples 4-Bet Tournament Evaluator
# =============================================================================


def make_tournament_predictor(bet_name: str, ckpt_path: Path):
    """Build exact JIT predictor for Bet A, Bet B1, Bet B2, Bet C, or Bet D."""
    import jax
    import jax.numpy as jnp

    if bet_name == "bet_a_amp_m2":
        return make_amp_flow_predictor(ckpt_path, n_steps=6, method="euler", fb_steps=2, arm="amp")

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = False
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    p_gen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_gen"]) if "params_gen" in ckpt else None
    p_late = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_gen_late"]) if "params_gen_late" in ckpt else None
    p_1p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_gen_1pass"]) if "params_gen_1pass" in ckpt else None
    p_fb = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_fb"]) if "params_fb" in ckpt else None
    p_pcg = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_pcg"]) if "params_pcg" in ckpt else None

    use_active_slice = (jax.default_backend() == "cpu")
    jit_cache: dict[tuple[int, int, int, int], Any] = {}

    def _get_fn(K: int, nfp_val: int, nc_val: int, n_fb_pts: int):
        kc = (int(K), int(nfp_val) if use_active_slice else 0, int(nc_val), int(n_fb_pts))
        if kc in jit_cache:
            return jit_cache[kc]
        if len(jit_cache) >= 64:
            jit_cache.clear()
        phys_eval = af.make_amp_physics_engine(
            p_bs=int(cfg["p_bs"]),
            p_geom=int(cfg["p_geom"]),
            kernel=str(cfg["bs_kernel"]),
            cfg=cfg,
            fixed_nfp=int(nfp_val) if use_active_slice else None,
        )
        pcg_fn = af.make_learned_pcggn_solver(phys_eval, mu_prox=float(cfg["mu_prox"]), n_gn_steps=1, cg_iters=4) if bet_name.startswith("bet_b") else None

        @jax.jit
        def _run(sf_enc, sze_enc, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, ctx, phi, axc, msk, nfp_i, a_n, glob_c, base_1, reqs_j, z0):
            sf_fb_k = jnp.broadcast_to(sf_fb[None], (K,) + sf_fb.shape)
            sxyz_k = jnp.broadcast_to(sxyz_fb[None], (K,) + sxyz_fb.shape)
            sze_k = jnp.broadcast_to(sze_fb[None], (K,) + sze_fb.shape)
            ctx_k = jnp.broadcast_to(ctx[None], (K,) + ctx.shape)
            axc_k = jnp.broadcast_to(axc[None], (K,) + axc.shape)
            phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
            msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
            nfp_k = jnp.full((K,), nfp_i, jnp.int32)
            a_k = jnp.full((K,), a_n, jnp.float32)
            g_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)

            if bet_name in ("bet_b1_m1_pcg", "bet_b2_pcg_only"):
                x_cur = scfm.sample_flow_ode(p_gen, sf_enc, sze_enc, ctx, phi, msk, nfp_i, glob_c, z0, cfg=cfg, n_steps=6, method="euler")
                if bet_name == "bet_b1_m1_pcg":
                    sh_1, _ = scfm.encode_surface(p_gen, sf_enc, glob_c, cfg)
                    sh_b = jnp.broadcast_to(sh_1[None], (K,) + sh_1.shape) if n_fb_pts == scfm.N_SURF else None
                    loc_c = base_1[None] + x_cur * mode_std[None, None] + mode_mean[None, None]
                    ev = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc_c)
                    dx = af.apply_amp_feedback_step(p_fb, x_cur, ev["f_surf"], ev["f_coil"], sf_fb_k, sxyz_k, sze_k, ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 0, cfg, surf_h_enc=sh_b)
                    need = (ev["j_raw"] > 1e-6).astype(jnp.float32)[:, None, None]
                    x_cur = (x_cur + dx * need) * msk_k[:, :, None]
                # 1-step Learned PCG-GN (skip if already feasible!)
                loc_c = base_1[None] + x_cur * mode_std[None, None] + mode_mean[None, None]
                ev0 = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc_c)
                x_pcg = jax.vmap(lambda x1: pcg_fn(p_pcg, x1, base_1, mode_mean, mode_std, ctx, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, glob_c, reqs_j))(x_cur)
                x_fin = jnp.where((ev0["j_raw"] > 1e-6)[:, None, None], x_pcg, x_cur)

            elif bet_name == "bet_c_late_act":
                x_late, sh_l1 = af.sample_late_activation_ode(p_gen, p_late, sf_enc, sze_enc, ctx, phi, msk, nfp_i, glob_c, z0, cfg, t_cut=0.65, n_early=4, n_late=2)
                sh_b = jnp.broadcast_to(sh_l1[None], (K,) + sh_l1.shape) if n_fb_pts == scfm.N_SURF else None
                loc_l = base_1[None] + x_late * mode_std[None, None] + mode_mean[None, None]
                ev = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc_l)
                dx = af.apply_amp_feedback_step(p_fb, x_late, ev["f_surf"], ev["f_coil"], sf_fb_k, sxyz_k, sze_k, ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 0, cfg, surf_h_enc=sh_b)
                need = (ev["j_raw"] > 1e-6).astype(jnp.float32)[:, None, None]
                x_fin = (x_late + dx * need) * msk_k[:, :, None]

            elif bet_name == "bet_d_mm_coiltok_m":
                x_1p, sh_1 = af.predict_1pass_multimodal_gen(p_1p, sf_enc, sze_enc, ctx, phi, msk, nfp_i, glob_c, z0, cfg)
                sh_b = jnp.broadcast_to(sh_1[None], (K,) + sh_1.shape) if n_fb_pts == scfm.N_SURF else None
                loc_1 = base_1[None] + x_1p * mode_std[None, None] + mode_mean[None, None]
                ev = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc_1)
                dx = af.apply_amp_feedback_step(p_fb, x_1p, ev["f_surf"], ev["f_coil"], sf_fb_k, sxyz_k, sze_k, ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 0, cfg, surf_h_enc=sh_b)
                need = (ev["j_raw"] > 1e-6).astype(jnp.float32)[:, None, None]
                x_fin = (x_1p + dx * need) * msk_k[:, :, None]
            else:
                raise ValueError(f"Unknown bet_name={bet_name}")

            loc = base_1[None] + x_fin * mode_std[None, None] + mode_mean[None, None]
            ev_f = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
            return loc, ev_f["fe_max"]

        jit_cache[kc] = _run
        return _run

    @jax.jit
    def _anchor(rc_p, zs_p, ax_a, phi_a, msk_a, r_cc, r_cp, nfp_i, a_n):
        return af.make_cinf_anchor_from_fourier_jax(rc_p, zs_p, ax_a, phi_a, msk_a, r_cc, r_cp, nfp_i, a_n)

    def sample_coilsets(r_cos, z_sin, reqs, nfp: int, ncoils: int, K: int = 1, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        rq[0] = max(rq[0], 0.25); rq[1] = max(rq[1], 0.42); rq[2] = min(rq[2], 6.0); rq[3] = min(rq[3], 0.06)
        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=True)
        if use_active_slice:
            n_ze_fb = max(16, 2 * int(ncoils) + 4)
        else:
            n_ze_fb = 16 if int(ncoils) <= 6 else (28 if int(ncoils) <= scfm.NC_MAX else 2 * int(ncoils) + 4)
        cl_fb = cl if n_ze_fb == 16 else scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=True)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq)
        rc_p, zs_p = af.pad_boundary_fourier(r_cos, z_sin, R0=cl["R0"])
        nc_buf = int(ncoils) if use_active_slice else max(scfm.NC_MAX, int(ncoils))
        ctx_b = np.zeros((nc_buf, ctx.shape[1]), dtype=np.float32); ctx_b[:ncoils] = ctx
        phi_b = np.zeros((nc_buf,), dtype=np.float32); phi_b[:ncoils] = phi_c
        ax_b = np.zeros((nc_buf, 2), dtype=np.float32); ax_b[:ncoils] = ax_c
        msk_b = np.zeros((nc_buf,), dtype=bool); msk_b[:ncoils] = True
        base_b = _anchor(jnp.asarray(rc_p), jnp.asarray(zs_p), jnp.asarray(ax_b), jnp.asarray(phi_b), jnp.asarray(msk_b), jnp.float32(rq[0]), jnp.float32(rq[1]), jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]))
        glob_c = scfm.make_global_cond(rq, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])

        fn = _get_fn(int(K), int(nfp), nc_buf, int(cl_fb["surf_xyz"].shape[0]))
        z0_act = jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), int(ncoils), scfm.LATENT_DIM), jnp.float32)
        z0 = z0_act if nc_buf == int(ncoils) else jnp.zeros((int(K), nc_buf, scfm.LATENT_DIM), jnp.float32).at[:, :ncoils, :].set(z0_act)
        loc_k, fe_k = fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
            jnp.asarray(cl_fb["surf_feats"]), jnp.asarray(cl_fb["surf_xyz"]), jnp.asarray(cl_fb["surf_nrm"]), jnp.asarray(cl_fb["surf_da"]), jnp.asarray(cl_fb["surf_ze"]),
            jnp.asarray(ctx_b), jnp.asarray(phi_b), jnp.asarray(ax_b), jnp.asarray(msk_b),
            jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]), jnp.asarray(glob_c), base_b, jnp.asarray(rq, jnp.float32), z0,
        )
        loc_k.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        fe_np = np.asarray(fe_k, dtype=np.float64)
        coils = [scfm.local_to_desc_coils(loc_np[j, :ncoils], ax_c, phi_c, cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=True) for j in range(int(K))]
        return coils, fe_np, dt_ms

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None):
        coils, fes, dt_ms = sample_coilsets(r_cos, z_sin, reqs, nfp, ncoils, K=1, seed=seed, minor_radius=minor_radius)
        return coils[0], {"supported": True, "init_ms": dt_ms, "fe_fb": float(fes[0])}

    return predict_best, sample_coilsets, cfg


def _time_bet_1core_cpu(bet_name: str, ckpt_path: Path) -> float:
    code = f"""
import os, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
import sys; sys.path.insert(0, {str(REPO_DIR)!r})
import paths; paths.ensure_lib_on_path()
from eval import eval_oracle
from scripts.run_tournament import make_tournament_predictor
from pathlib import Path
rc = np.zeros((5, 9)); zs = np.zeros((5, 9))
rc[0, 4] = 1.0; rc[1, 4] = 0.14; zs[1, 4] = 0.22; rc[1, 5] = 0.03
reqs = np.array([0.35, 0.70, 3.5, 0.015], dtype=np.float64)
with eval_oracle.dedicated_cpu_lease(1):
    pred, _, _ = make_tournament_predictor({bet_name!r}, Path({str(ckpt_path)!r}))
    for _ in range(2):
        pred(rc, zs, reqs, 4, 6, seed=0)
    ts = [pred(rc, zs, reqs, 4, 6, seed=k + 1)[1]['init_ms'] for k in range(7)]
print(f'CPU_MS={{float(np.median(ts)):.3f}}')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    for line in proc.stdout.splitlines():
        if line.startswith("CPU_MS="):
            return float(line.split("=", 1)[1])
    return -1.0


def _eval_one_bet_suite(bname: str, bckpt: Path, suite_key: str) -> Any:
    from desc.equilibrium import Equilibrium
    from scripts.run_phase3_id_ood_init_baselines import load_id_eval_instances

    pred_fn, samp_fn, _ = make_tournament_predictor(bname, bckpt)
    if suite_key == "id_60":
        id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        return _eval_step0_suite(id_insts, pred_fn, f"{bname}/ID-60")
    if suite_key == "ood_64":
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        return _eval_step0_suite(ood_insts, pred_fn, f"{bname}/OOD-64")
    if suite_key.startswith("ood_q"):
        qi = int(suite_key[-1])
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ood_ord = sorted(range(len(ood_insts)), key=lambda idx: (ood_insts[idx].r_cos.shape, int(ood_insts[idx].nfp), int(ood_insts[idx].ncoils)))
        sub_idx = ood_ord[qi * 16 : (qi + 1) * 16]
        return _eval_step0_suite([ood_insts[k] for k in sub_idx], pred_fn, f"{bname}/OOD-q{qi}", orig_indices=sub_idx)
    if suite_key == "alien_3":
        alien_insts = _build_alien_triad()
        return _eval_step0_suite(alien_insts, pred_fn, f"{bname}/Alien-3")
    if suite_key == "holdout_30":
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
        return rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
    raise ValueError(f"Unknown suite_key={suite_key}")


def eval_tournament(args) -> int:
    """Strict apples-to-apples 4-Bet Tournament with clean subprocess isolation per (bet, suite)."""
    t0 = time.time()
    bets = [
        ("bet_a_amp_m2", Path(args.bet_a_ckpt)),
        ("bet_b1_m1_pcg", Path(args.bet_b_ckpt)),
        ("bet_b2_pcg_only", Path(args.bet_b_ckpt)),
        ("bet_c_late_act", Path(args.bet_c_ckpt)),
        ("bet_d_mm_coiltok_m", Path(args.bet_d_ckpt)),
    ]
    bet_map = dict(bets)
    if args.single_bet:
        bckpt = bet_map[args.single_bet]
        res = _eval_one_bet_suite(args.single_bet, bckpt, args.single_suite)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return 0

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    board: dict[str, Any] = {}
    for bname, bckpt in bets:
        if not bckpt.exists():
            print(f"[SKIP {bname}] missing {bckpt}", flush=True)
            continue
        sub_out = out_p.parent / f"tournament_{bname}.json"
        if args.resume and sub_out.exists() and sub_out.stat().st_size > 128:
            print(f"[RESUME {bname}] Reusing {sub_out}", flush=True)
            board[bname] = json.loads(sub_out.read_text(encoding="utf-8"))
            continue
        # Reuse identical Bet A (arm_C_amp_m2) from bet0_gatekeeper if already computed on exact same ckpt!
        if bname == "bet_a_amp_m2" and (out_p.parent / "bet0_arm_arm_C_amp_m2.json").exists():
            print(f"[REUSE {bname}] Reusing identical arm_C_amp_m2 from bet0_gatekeeper!", flush=True)
            c2 = json.loads((out_p.parent / "bet0_arm_arm_C_amp_m2.json").read_text(encoding="utf-8"))
            cpu_ms = _time_bet_1core_cpu(bname, bckpt)
            res_b = {"cpu_1core_ms": round(cpu_ms, 2), **c2}
            sub_out.write_text(json.dumps(res_b, indent=2), encoding="utf-8")
            board[bname] = res_b
            continue
        print(f"\n================ TOURNAMENT: {bname} ================", flush=True)
        cpu_ms = _time_bet_1core_cpu(bname, bckpt)
        res_b: dict[str, Any] = {"cpu_1core_ms": round(cpu_ms, 2)}
        for sk in ("id_60", "ood_q0", "ood_q1", "ood_q2", "ood_q3", "alien_3", "holdout_30"):
            sp = out_p.parent / f"tournament_{bname}_{sk}.json"
            if args.resume and sp.exists() and sp.stat().st_size > 64:
                res_b[sk] = json.loads(sp.read_text(encoding="utf-8"))
                continue
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--mode", "eval_tournament", "--single-bet", bname, "--single-suite", sk,
                "--bet-a-ckpt", str(args.bet_a_ckpt),
                "--bet-b-ckpt", str(args.bet_b_ckpt),
                "--bet-c-ckpt", str(args.bet_c_ckpt),
                "--bet-d-ckpt", str(args.bet_d_ckpt),
                "--out", str(sp),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_DIR))
            if proc.returncode != 0 or not sp.exists():
                raise RuntimeError(f"Tournament eval failed for {bname}/{sk} (rc={proc.returncode})")
            res_b[sk] = json.loads(sp.read_text(encoding="utf-8"))
        qs = [res_b.pop(f"ood_q{qi}") for qi in range(4)]
        recs_ood = sorted([r for q in qs for r in q["per_instance"]], key=lambda r: int(r.get("orig_i", 0)))
        res_b["ood_64"] = {
            "n": len(recs_ood),
            "strict": float(np.mean([r["strict"] for r in recs_ood])),
            "phys": float(np.mean([r["phys"] for r in recs_ood])),
            "mean_score": float(np.mean([r["score"] for r in recs_ood])),
            "fe_median": float(np.median([r["fe"] for r in recs_ood])),
            "si_rate": float(np.mean([r["si"] for r in recs_ood])),
            "lk_rate": float(np.mean([r["lk"] for r in recs_ood])),
            "init_ms_median": float(np.median([r["init_ms"] for r in recs_ood])),
            "fe_80x80_over_fb_median": qs[0].get("fe_80x80_over_fb_median"),
            "per_instance": recs_ood,
        }
        r_id, r_ood, r_al, mb_res = res_b["id_60"], res_b["ood_64"], res_b["alien_3"], res_b["holdout_30"]
        cov35 = float(mb_res["basin_coverage_unconditional"].get("cov@0.35a", 0.0))
        cov50 = float(mb_res["basin_coverage_unconditional"].get("cov@0.50a", 0.0))
        print(
            f"  [SUMMARY {bname}] 1c_CPU={cpu_ms:.1f}ms | ID phys0={r_id['phys']:.3f} mean0={r_id['mean_score']:.3f} (SI={r_id['si_rate']:.3f},Lk={r_id['lk_rate']:.3f}) | "
            f"OOD phys0={r_ood['phys']:.3f} mean0={r_ood['mean_score']:.3f} (SI={r_ood['si_rate']:.3f},Lk={r_ood['lk_rate']:.3f}) | Alien mean0={r_al['mean_score']:.3f} | "
            f"Holdout cov35={cov35:.3f} cov50={cov50:.3f} valid={mb_res['n_shapes_with_ge1_valid']}/30",
            flush=True,
        )
        sub_out.write_text(json.dumps(res_b, indent=2), encoding="utf-8")
        board[bname] = res_b

    out_p.write_text(json.dumps({"bets": board, "elapsed_s": round(time.time() - t0, 1)}, indent=2), encoding="utf-8")
    print(f"\n[TOURNAMENT DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="4-Bet Tournament Trainer & Evaluator")
    parser.add_argument("--mode", choices=("train_b", "train_c", "train_d", "eval_tournament"), required=True)
    parser.add_argument("--joint-dataset", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    parser.add_argument("--sidecar", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    parser.add_argument("--bet0-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "amp_flow_v3_bet0.pkl"))
    parser.add_argument("--bet-a-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "amp_flow_v3_bet0.pkl"))
    parser.add_argument("--bet-b-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "amp_flow_v3_bet_b.pkl"))
    parser.add_argument("--bet-c-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "amp_flow_v3_bet_c.pkl"))
    parser.add_argument("--bet-d-ckpt", type=str, default=str(paths.CHECKPOINTS_DIR / "amp_flow_v3_bet_d.pkl"))
    parser.add_argument("--out-ckpt", type=str, default="")
    parser.add_argument("--out", type=str, default=str(paths.ARTIFACTS_DIR / "eval_runs" / "tournament_4bet_scoreboard.json"))
    parser.add_argument("--steps", type=int, default=4500)
    parser.add_argument("--d1-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-bet", type=str, default="")
    parser.add_argument("--single-suite", type=str, default="")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.mode == "train_b":
        return train_bet_b(args)
    if args.mode == "train_c":
        return train_bet_c(args)
    if args.mode == "train_d":
        return train_bet_d(args)
    return eval_tournament(args)


if __name__ == "__main__":
    raise SystemExit(main())
