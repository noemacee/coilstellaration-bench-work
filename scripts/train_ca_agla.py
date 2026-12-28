#!/usr/bin/env python3
"""Training, Gatekeeper Classical Ablation, and Full Evaluation Driver for CA-AGLA (AGLA-Flow v3).

Modes:
  - build_finite_beta_probe : Solve & cache 4-5 real finite-beta DESC equilibria + virtual-casing B_plasma
  - train                   : Train CA-AGLA (Arm N) or analytic-gate-only Arm N-0 with frozen 6-Heun Stage-1
                              prior, static 4-step lax.scan prefix + W=2 active BPTT window, disjoint aux
                              constraints, and 50% odd-sine synthetic b_n^target
  - eval_arm                : Evaluate Arm N, Arm N-0, or float64 classical Arm C1 / C2-Fast on frozen v1.1
                              suites (ID-60, OOD-64, Holdout-30, Envelope-36) + Zero-Shot Constraint-OOD
                              (Planarity, 3D Outboard Port Cylinder, B_max/Lorentz) + Real Finite-Beta PDE-OOD
  - eval_full_v11           : Full multi-subprocess v1.1 + Tier B SIMSOPT/DESC + VMEC++/Poincare verification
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
from lib import amp_flow as af
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm
from scripts.train_agla_flow import _load_agla_data
from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax


# =============================================================================
# 1. Stage-1 Frozen Prior Rollout & Disjoint Meta-Training Constraint Sampler
# =============================================================================

def _sample_meta_con_spec_jax(key, reqs_b, x0_b, base_b, mm, ms, axc, phi, msk, nfp, sxyz, a_b, eng, meta_mode: str = "full"):
    """Sample strictly disjoint meta-training constraints per batch item (Blocker 6: ZERO |V_c|, ZERO spheres!)."""
    import jax
    import jax.numpy as jnp

    B = reqs_b.shape[0]
    ks = jax.random.split(key, 12)

    # Base constraint dropout (30% drop cc or cv independently; keep cp=1 so coils remain outside plasma!)
    if meta_mode == "base_only":
        m_cc = jnp.ones((B,), jnp.float32)
        m_cp = jnp.ones((B,), jnp.float32)
        m_cv = jnp.ones((B,), jnp.float32)
    else:
        u_drop = jax.random.uniform(ks[0], (B,))
        drop_cc = (u_drop < 0.15).astype(jnp.float32)
        drop_cv = ((u_drop >= 0.15) & (u_drop < 0.30)).astype(jnp.float32)
        m_cc = 1.0 - drop_cc
        m_cp = jnp.ones((B,), jnp.float32)
        m_cv = 1.0 - drop_cv

    # Compute starting coil properties at x0_b (under stop_gradient) to calibrate feasible aux thresholds!
    def _init_stats(x0_i, b_i, ax_i, ph_i, mk_i, nf_i, sx_i, a_i):
        loc0 = b_i + x0_i * ms[None, :] + mm[None, :]
        C0, cur0, a0 = eng["loc_to_C_cur"](loc0, ax_i, ph_i, mk_i, a_i)
        cs0 = ca.make_default_con_spec_jax([0.25, 0.5, 4.0, 0.02], n_coils_pad=scfm.NC_MAX)
        co0 = eng["eval_constraints_and_al"](C0, cur0, x0_i, mk_i, nf_i, sx_i, a0, cs0, jnp.zeros((9,), jnp.float32), jnp.float32(1.0))
        R_max_0 = jnp.max(jnp.where(mk_i[:, None], co0["R_pts"], 0.0))
        Z_max_0 = jnp.max(jnp.where(mk_i[:, None], jnp.abs(co0["p_g"][:, :, 2]), 0.0))
        krms_0 = jnp.mean(jnp.where(mk_i, jnp.sqrt(jnp.mean(co0["kappa_a"] ** 2, axis=-1) + 1e-8), 0.0)) / jnp.maximum(jnp.mean(mk_i.astype(jnp.float32)), 1e-4)
        return co0["len_per_coil"], R_max_0, Z_max_0, cur0, krms_0

    len0, rmax0, zmax0, cur0, krms0 = jax.lax.stop_gradient(
        jax.vmap(_init_stats)(x0_b, base_b, axc, phi, msk, nfp, sxyz, a_b)
    )

    if meta_mode == "base_only":
        aux_active = jnp.zeros((B,), jnp.float32)
        m_len = m_cryo = m_cur = m_krms = m_fmode = jnp.zeros((B,), jnp.float32)
    elif meta_mode == "multi_v35":
        # Strictly ALLOWED_TRAIN_AUX_CONSTRAINTS ONLY (zero test-constraint leakage!):
        # 70% active with 1-3 simultaneous allowed aux constraints (40% 1-aux, 35% 2-aux, 25% 3-aux)!
        aux_on = jax.random.uniform(ks[1], (B,)) < 0.70
        pick1 = jax.random.randint(ks[2], (B,), 0, 5)
        pick2 = jax.random.randint(ks[3], (B,), 0, 5)
        pick3 = jax.random.randint(ks[10], (B,), 0, 5)
        u_multi = jax.random.uniform(ks[4], (B,))
        two_on = (u_multi >= 0.40).astype(jnp.float32)
        three_on = (u_multi >= 0.75).astype(jnp.float32)
        oh1 = jax.nn.one_hot(pick1, 5, dtype=jnp.float32)
        oh2 = jax.nn.one_hot(pick2, 5, dtype=jnp.float32) * two_on[:, None]
        oh3 = jax.nn.one_hot(pick3, 5, dtype=jnp.float32) * three_on[:, None]
        aux_m = jnp.minimum(oh1 + oh2 + oh3, 1.0) * aux_on[:, None].astype(jnp.float32)
        m_len, m_cryo, m_cur, m_krms, m_fmode = aux_m[:, 0], aux_m[:, 1], aux_m[:, 2], aux_m[:, 3], aux_m[:, 4]
        aux_active = aux_on.astype(jnp.float32)
    else:
        # Activate 1-2 disjoint aux constraints on 45% of samples!
        aux_on = jax.random.uniform(ks[1], (B,)) < 0.45
        pick1 = jax.random.randint(ks[2], (B,), 0, 5)
        pick2 = jax.random.randint(ks[3], (B,), 0, 5)
        two_on = jax.random.uniform(ks[4], (B,)) < 0.35
        oh1 = jax.nn.one_hot(pick1, 5, dtype=jnp.float32)
        oh2 = jax.nn.one_hot(pick2, 5, dtype=jnp.float32) * two_on[:, None].astype(jnp.float32)
        aux_m = jnp.minimum(oh1 + oh2, 1.0) * aux_on[:, None].astype(jnp.float32)
        m_len, m_cryo, m_cur, m_krms, m_fmode = aux_m[:, 0], aux_m[:, 1], aux_m[:, 2], aux_m[:, 3], aux_m[:, 4]
        aux_active = aux_on.astype(jnp.float32)

    # Calibrated feasible aux targets
    len_lo = 0.82 if meta_mode == "multi_v35" else 0.84
    len_hi = 0.95 if meta_mode == "multi_v35" else 0.96
    len_fac = jax.random.uniform(ks[5], (B, 1), minval=len_lo, maxval=len_hi)
    aux_len_cap = jnp.maximum(len0 * len_fac, 10.0)

    cryo_fac_r = jax.random.uniform(ks[6], (B,), minval=0.89 if meta_mode == "multi_v35" else 0.90, maxval=0.98)
    cryo_fac_z = jax.random.uniform(ks[7], (B,), minval=0.86 if meta_mode == "multi_v35" else 0.88, maxval=0.97)
    aux_r_max = jnp.maximum(rmax0 * cryo_fac_r, 0.5)
    aux_z_max = jnp.maximum(zmax0 * cryo_fac_z, 0.2)

    # Prescribed current target near 1.0 with smooth coil-to-coil variation, normalized to mean=1
    cur_sig = 0.28 if meta_mode == "multi_v35" else 0.18
    cur_lo = 0.55 if meta_mode == "multi_v35" else 0.70
    cur_hi = 1.50 if meta_mode == "multi_v35" else 1.35
    cur_pert = jnp.clip(1.0 + cur_sig * jax.random.normal(ks[8], (B, scfm.NC_MAX)), cur_lo, cur_hi) * msk.astype(jnp.float32)
    cur_mean = jnp.sum(cur_pert, axis=-1, keepdims=True) / jnp.maximum(jnp.sum(msk.astype(jnp.float32), axis=-1, keepdims=True), 1.0)
    aux_cur_tgt = cur_pert / jnp.maximum(cur_mean, 1e-4)

    krms_lo = 0.68 if meta_mode == "multi_v35" else 0.72
    krms_hi = 0.90 if meta_mode == "multi_v35" else 0.92
    krms_fac = jax.random.uniform(ks[9], (B,), minval=krms_lo, maxval=krms_hi)
    aux_krms_cap = jnp.maximum(krms0 * krms_fac, 0.6)

    # Random smooth Fourier-mode penalty (strictly un-guessable from geometry!)
    kf1, kf2, kf3 = jax.random.split(ks[11], 3)
    fm_w = jax.nn.softplus(jax.random.normal(kf1, (B, scfm.NC_MAX, scfm.LATENT_DIM))) * msk[:, :, None].astype(jnp.float32)
    fm_ref = x0_b + 0.35 * jax.random.normal(kf2, (B, scfm.NC_MAX, scfm.LATENT_DIM)) * msk[:, :, None].astype(jnp.float32)
    fm_tau = jax.random.uniform(kf3, (B,), minval=0.18, maxval=0.35)

    con_spec = {
        "req_cc": reqs_b[:, 0],
        "req_cp": reqs_b[:, 1],
        "req_cv": reqs_b[:, 2],
        "m_cc": m_cc,
        "m_cp": m_cp,
        "m_cv": m_cv,
        "m_aux_len": m_len,
        "aux_len_cap": aux_len_cap,
        "m_aux_cryo": m_cryo,
        "aux_r_max": aux_r_max,
        "aux_z_max": aux_z_max,
        "m_aux_cur": m_cur,
        "aux_cur_tgt": aux_cur_tgt,
        "m_aux_krms": m_krms,
        "aux_krms_cap": aux_krms_cap,
        "m_aux_fmode": m_fmode,
        "aux_fmode_w": fm_w,
        "aux_fmode_ref": fm_ref,
        "aux_fmode_tau": fm_tau,
    }
    return con_spec, aux_active


# =============================================================================
# 2. Training Loop: Frozen 6-Heun Stage 1 + Static 4-Step Prefix + W=2 BPTT
# =============================================================================

def train_ca_agla(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[CA-AGLA TRAIN] steps={args.steps} batch={args.batch_size} lr={args.lr} analytic_only={args.analytic_only} meta_mode={args.meta_mode} bn_prob={args.bn_prob}", flush=True)

    use_v25_stage1 = bool(getattr(args, "stage1_v25_ckpt", "")) and Path(str(args.stage1_v25_ckpt)).exists()
    if use_v25_stage1:
        with Path(args.stage1_v25_ckpt).open("rb") as f:
            v25 = pickle.load(f)
        stage1_type = "agla_v25"
        cfg_g2 = dict(v25["cfg"])
        cfg_g2["use_bf16"] = False
        p_gen2 = {
            "params_early_1pass": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v25["params_early_1pass"]),
            "params_late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v25["params_late"]),
        }
        mode_mean = jnp.asarray(v25["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(v25["mode_std"], jnp.float32)
        stage1_ref = str(args.stage1_v25_ckpt)
        print(f"  [STAGE-1] Upgraded to OOD-trained AGLA-Flow v2.5 shared-encoder prior ({stage1_ref})", flush=True)
    else:
        with Path(args.gen2_ckpt).open("rb") as f:
            g2 = pickle.load(f)
        stage1_type = "gen2"
        cfg_g2 = dict(g2["cfg"])
        cfg_g2["use_bf16"] = False
        p_gen2 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_ema"])
        mode_mean = jnp.asarray(g2["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(g2["mode_std"], jnp.float32)
        stage1_ref = str(args.gen2_ckpt)

    cfg = ca.default_ca_agla_config()
    cfg["analytic_only"] = bool(args.analytic_only)
    cfg["use_bf16"] = bool(args.use_bf16)
    cfg["m_train"] = int(args.m_train)
    cfg["bptt_window"] = int(getattr(args, "bptt_window", 2))
    cfg["w_sup_fe"] = float(args.w_sup_fe)
    cfg["w_sup_con"] = float(args.w_sup_con)
    cfg["mu_prox"] = float(args.mu_prox)
    cfg["p_con_v35"] = bool(getattr(args, "p_con_v35", False))
    cfg["p_con_v35_diag"] = bool(getattr(args, "p_con_v35_diag", False))
    cfg["exact_l1_con"] = float(getattr(args, "exact_l1_con", 0.0))
    cfg["n_inner_al"] = int(getattr(args, "n_inner_al", cfg["n_inner_al"]))
    cfg["rho_init"] = float(getattr(args, "rho_init", cfg["rho_init"]))
    cfg["rho_max"] = float(getattr(args, "rho_max", cfg["rho_max"]))
    cfg["lam_max"] = float(getattr(args, "lam_max", cfg["lam_max"]))
    cfg["cap_con"] = float(getattr(args, "cap_con", cfg["cap_con"]))
    cfg["stage1_type"] = stage1_type

    if args.init_ckpt and Path(args.init_ckpt).exists():
        with Path(args.init_ckpt).open("rb") as f:
            prev = pickle.load(f)
        p_ca = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_ca"])
        print(f"  Warm-started CA-AGLA from {args.init_ckpt} ({scfm.count_params(p_ca):,} params)", flush=True)
    else:
        p_ca = ca.init_ca_agla_params(jax.random.PRNGKey(args.seed + 100), cfg)
        print(f"  Initialized fresh CA-AGLA ({scfm.count_params(p_ca):,} params, analytic_only={cfg['analytic_only']})", flush=True)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    prox_w_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)[None, None, :]

    eng = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = ca.make_ca_agla_step_fn(eng, cfg)
    step_once_ckpt = jax.checkpoint(step_once, static_argnums=(22,))
    eval_sup_ckpt = jax.checkpoint(eng["eval_supervision"])

    m_train = int(cfg["m_train"])
    w_bptt = int(cfg["bptt_window"])  # 2
    max_prefix = m_train - w_bptt     # 14 for M_train=16
    n_ze_roll, n_th_roll = 24, 16
    n_ze_loss, n_th_loss = 36, 24
    th_16 = jnp.arange(n_th_roll, dtype=jnp.float32) * (2.0 * math.pi / float(n_th_roll))
    mu_prox = jnp.float32(cfg["mu_prox"])
    bn_prob = float(args.bn_prob)

    def _interp_sf_ze_jax(sf_256):
        """Linear toroidal interpolation (16, 16, 16) -> (n_ze_roll, 16, 16) -> (384, 16)."""
        sf_3d = sf_256.reshape(16, 16, -1)
        pos = (jnp.arange(n_ze_roll, dtype=jnp.float32) + 0.5) * (16.0 / float(n_ze_roll)) - 0.5
        pos = jnp.clip(pos, 0.0, 15.0)
        i0 = jnp.floor(pos).astype(jnp.int32)
        i1 = jnp.minimum(i0 + 1, 15)
        w = (pos - i0.astype(jnp.float32))[:, None, None]
        return ((1.0 - w) * sf_3d[i0] + w * sf_3d[i1]).reshape(n_ze_roll * 16, -1)

    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_ca)
    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(250, max(50, args.steps // 10)), args.steps, args.lr * 0.06)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(p_ca)

    # Late-biased window start probs over s0 in {0..max_prefix} (v3.2: exposes fe<=0.012 fine polishing!)
    s0_idx_arr = jnp.arange(max_prefix + 1, dtype=jnp.float32)
    s0_probs = 1.0 + 0.15 * s0_idx_arr
    s0_probs = s0_probs / jnp.sum(s0_probs)
    m_emb_choices = jnp.asarray([12, 16, 20, 24], dtype=jnp.int32)

    def _mb_loss(params, r_idx, o_idx, sk):
        k_z, k_jit, k_req, k_bn, k_con, k_s0, k_tb, k_me = jax.random.split(sk, 8)
        br = data["bdy_all"][r_idx]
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

        r_req_raw = data["ach_reqs"][r_idx]
        r_req = r_req_raw.at[:, 3].set(jnp.clip(r_req_raw[:, 3] * jax.random.uniform(k_req, (r_idx.shape[0],), minval=0.75, maxval=1.00), 0.005, 0.25))
        o_req = data["o_reqs"][o_idx]
        # 20% thick-blanket OOD boost (req_cp in [1.4, 2.2]a -> triggers Pi_bore & AL bore!)
        ktb1, ktb2 = jax.random.split(k_tb, 2)
        tb_mask = jax.random.uniform(ktb1, (o_idx.shape[0],)) < 0.20
        tb_cp = jax.random.uniform(ktb2, (o_idx.shape[0],), minval=1.40, maxval=2.20)
        o_req = o_req.at[:, 1].set(jnp.where(tb_mask, jnp.maximum(o_req[:, 1], tb_cp), o_req[:, 1]))
        reqs_b = jnp.concatenate([r_req, o_req], axis=0)

        B = sf.shape[0]
        n_r = r_idx.shape[0]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        ctx_geom = ca.strip_req_cp_from_ctx_jax(ctx_c)  # (B, NC_MAX, 105) — ZERO req_cp!
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        # 1. Frozen Stage-1 Prior (OOD-trained AGLA v2.5 3-NFE OR legacy fm_gen2 6-Heun) + Dead-Zoned Pi_bore
        if stage1_type == "agla_v25":
            x_raw0 = jax.lax.stop_gradient(
                ca.run_stage1_agla_v25_jax(p_gen2["params_early_1pass"], p_gen2["params_late"], sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_g2)
            )
        else:
            x_raw0 = jax.lax.stop_gradient(ca.run_stage1_heun_jax(p_gen2, sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_g2, n_steps=int(cfg["n_heun_stage1"])))
        x0 = jax.lax.stop_gradient(
            jax.vmap(ca.project_inboard_bore_jax, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0))(
                x_raw0, base_b, mode_mean, mode_std, ctx_c, axc, msk, nfp, a_b, reqs_b[:, 0], reqs_b[:, 1]
            )
        )

        # 2. Sample compact (3,5) odd-sine synthetic b_n^target + evaluate on BOTH anti-aliased 24x16 rollout and 36x24 sup!
        bn_keys = jax.random.split(k_bn, B)
        bn_tbl = jax.vmap(lambda kk: ca.sample_synthetic_bn_sin_mn_jax(kk, active_prob=bn_prob))(bn_keys)
        bn_active = (jnp.sum(bn_tbl * bn_tbl, axis=(1, 2)) > 1e-10).astype(jnp.float32)

        def _make_roll_grid(rc_i, zs_i, nf_i, sf_i, tbl):
            ze_r = (jnp.arange(n_ze_roll, dtype=jnp.float32) + 0.5) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_roll)))
            xyz_r, nrm_r, da_r, ze_pts_r = af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_16, ze_r)
            bn_r = ca.eval_bn_sin_mn_jax(tbl, th_16, ze_r, nf_i, da_r)
            sf_r = _interp_sf_ze_jax(sf_i)
            return sf_r, xyz_r, nrm_r, da_r, ze_pts_r, bn_r

        sf_24, sxyz_24, snrm_24, sda_24, sze_24, bn_24 = jax.vmap(_make_roll_grid)(brc, bzs, nfp, sf, bn_tbl)

        # Phase-jittered 36x24 super-Nyquist grid
        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0)
        u_th = jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)

        def _make_sup_grid(rc_i, zs_i, nf_i, uz, ut, tbl):
            th_s = (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss))
            ze_s = (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss)))
            xyz_s, nrm_s, da_s, _ = af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_s, ze_s)
            bn_s = ca.eval_bn_sin_mn_jax(tbl, th_s, ze_s, nf_i, da_s)
            return xyz_s, nrm_s, da_s, bn_s

        l_xyz, l_nrm, l_da, bn_36 = jax.vmap(_make_sup_grid)(brc, bzs, nfp, u_ze, u_th, bn_tbl)

        # 3. Sample disjoint meta-training constraints
        con_spec, aux_active = _sample_meta_con_spec_jax(k_con, reqs_b, x0, base_b, mode_mean, mode_std, axc, phi, msk, nfp, sxyz_24, a_b, eng, meta_mode=args.meta_mode)

        # 4. Random BPTT window start s0 in {0..max_prefix} + horizon randomization m_emb ~ Uniform{12,16,20,24}
        s0 = jax.random.choice(k_s0, jnp.arange(max_prefix + 1, dtype=jnp.int32), p=s0_probs)
        m_emb_b = m_emb_choices[jax.random.randint(k_me, (B,), 0, 4)]

        def _run_one_sample(
            x0_i, b_i, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, cg_i, ax_i, ph_i, mk_i, nf_i, a_i, el_i, rfe_i, cs_i,
            lx_i, ln_i, ld_i, bn36_i, is_real_no_aux, m_emb_i,
        ):
            carry0 = ca.init_ca_carry(x0_i, cfg, n_con_slots=20)

            # Static prefix scan (max_prefix steps, stop_gradient, NO redundant jax.checkpoint!)
            def _pref_body(c_in, i_step):
                def _do(cc):
                    cn, _ = step_once(
                        params, cc, i_step, m_emb_i, b_i, mode_mean, mode_std,
                        sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, cg_i, ax_i, ph_i, mk_i, nf_i, a_i, el_i, rfe_i, cs_i, True
                    )
                    return cn
                c_out = jax.lax.cond(i_step < s0, _do, lambda cc: cc, c_in)
                return jax.lax.stop_gradient(c_out), None

            carry_p, _ = jax.lax.scan(_pref_body, carry0, jnp.arange(max_prefix, dtype=jnp.int32))
            carry_p = jax.lax.stop_gradient(carry_p)

            # Active W=2 BPTT window: supervise BOTH s0+1 (24x16) and s0+2 (36x24 super-Nyquist!) with DECOUPLED cap_30/cap_60!
            c1, aux1 = step_once_ckpt(
                params, carry_p, s0, m_emb_i, b_i, mode_mean, mode_std,
                sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, cg_i, ax_i, ph_i, mk_i, nf_i, a_i, el_i, rfe_i, cs_i, True
            )
            sup1 = eval_sup_ckpt(c1[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn24_i, a_i, rfe_i, cs_i)

            c2, aux2 = step_once_ckpt(
                params, c1, s0 + 1, m_emb_i, b_i, mode_mean, mode_std,
                sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, cg_i, ax_i, ph_i, mk_i, nf_i, a_i, el_i, rfe_i, cs_i, True
            )
            sup2 = eval_sup_ckpt(c2[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, lx_i, ln_i, ld_i, bn36_i, a_i, rfe_i, cs_i, surf_xyz_cp=sx_i)

            l_sup1 = sup1["j_sup"]
            l_sup2 = sup2["j_sup"]

            # Multi-basin low-harmonic proximal tether ONLY on real vacuum rows with zero aux constraints (Nit #4!)
            prox = 0.5 * mu_prox * is_real_no_aux * jnp.sum(mk_i[:, None].astype(jnp.float32) * prox_w_j[0] * ((c2[0] - x0_i) ** 2))
            # Fixed-point stability (v3.2: 0.15 lock once strictly feasible across ALL active constraints!)
            fp_stab = 0.15 * (
                (aux1["j_raw_in"] <= 1e-6).astype(jnp.float32) * aux1["dx_norm2"]
                + (aux2["j_raw_in"] <= 1e-6).astype(jnp.float32) * aux2["dx_norm2"]
            )
            tot_i = 0.35 * l_sup1 + 1.0 * l_sup2 + prox + fp_stab
            return tot_i, sup2["j_fe_cap"], sup2["j_con_cap"], aux1["fe_in"], sup2["fe_max"], (sup2["j_raw"] <= 1e-6).astype(jnp.float32)

        is_real = (jnp.arange(B) < n_r).astype(jnp.float32)
        is_real_no_aux = is_real * (1.0 - aux_active) * (1.0 - bn_active)
        tot_b, lfe_b, lcon_b, fe_in_b, fe_out_b, pass_b = jax.vmap(_run_one_sample)(
            x0, base_b, sf_24, sxyz_24, snrm_24, sda_24, sze_24, bn_24, ctx_geom, axc, phi, msk, nfp, a_b, el_b, reqs_b[:, 3], con_spec,
            l_xyz, l_nrm, l_da, bn_36, is_real_no_aux, m_emb_b,
        )
        return jnp.mean(tot_b), (jnp.mean(lfe_b), jnp.mean(lcon_b), jnp.mean(fe_in_b), jnp.mean(fe_out_b), jnp.mean(pass_b))

    @jax.jit
    def train_step(params, ema_p, st, r_idx, o_idx, sk):
        n_mb = int(args.microbatches)
        rmb = r_idx.shape[0] // n_mb
        omb = o_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss, has_aux=True)

        def _acc(carry, mi):
            ta, aa, ga = carry
            sr = jax.lax.dynamic_slice_in_dim(r_idx, mi * rmb, rmb, axis=0)
            so = jax.lax.dynamic_slice_in_dim(o_idx, mi * omb, omb, axis=0)
            (ti, ai), gi = vg(params, sr, so, jax.random.fold_in(sk, mi))
            return (ta + ti, tuple(x + y for x, y in zip(aa, ai)), jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, params)
        (ts, axs, gs), _ = jax.lax.scan(_acc, (jnp.float32(0.0), tuple(jnp.float32(0.0) for _ in range(5)), z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, jnp.zeros_like(g)), gs)
        ups, st_n = opt.update(grads, st, params)
        p_n = optax.apply_updates(params, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.997 * e + 0.003 * x, ema_p, p_n)
        return p_n, ema_n, st_n, ts * inv, tuple(x * inv for x in axs)

    # Batch split divisible by microbatches
    n_mb = int(args.microbatches)
    n_o = int(round(args.batch_size * float(args.ood_frac) / float(n_mb))) * n_mb
    n_o = max(n_mb, min(args.batch_size - n_mb, n_o))
    n_r = args.batch_size - n_o
    print(f"  Batch={args.batch_size} ({n_mb}x{args.batch_size//n_mb}): real={n_r}, OOD-cert={n_o} ({100.0*n_o/args.batch_size:.0f}%) | M_train={m_train} W={w_bptt}", flush=True)

    rng_np = np.random.default_rng(args.seed + 901)
    key = jax.random.PRNGKey(args.seed + 902)
    accs = np.zeros(5, dtype=np.float64); cnt = 0; t_tr = time.time()
    for step in range(1, args.steps + 1):
        n_t = int(round(n_r * 0.65))
        n_reg = n_r - n_t
        n_qr = int(round(n_reg * 0.32))
        r_b = np.concatenate([
            rng_np.choice(data["tight_tr"], n_t, replace=False),
            rng_np.choice(data["cs_tr"], n_reg - n_qr, replace=False),
            rng_np.choice(data["q_tr"], n_qr, replace=False, p=data["q_probs"]),
        ])
        o_b = rng_np.choice(data["o_n"], n_o, replace=False, p=data["o_probs"])
        key, sk = jax.random.split(key)
        p_ca, p_ema, opt_state, _, aux = train_step(p_ca, p_ema, opt_state, jnp.asarray(r_b), jnp.asarray(o_b), sk)
        accs += np.array([float(x) for x in aux]); cnt += 1
        if step % args.log_every == 0 or step == 1:
            m = accs / max(cnt, 1)
            print(f"  [CA-AGLA] step {step:5d}/{args.steps} ({step/max(time.time()-t_tr,1e-6):.2f} it/s) | L_fe={m[0]:.3f} L_con={m[1]:.3f} | fe={m[2]:.4f}->{m[3]:.4f} raw_pass={m[4]:.3f}", flush=True)
            accs[:] = 0.0; cnt = 0
        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
            _save_ca_ckpt(Path(args.out_ckpt), cfg, cfg_g2, p_ema, p_gen2, mode_mean, mode_std, stage1_ref, step, stage1_type=stage1_type)
        if args.max_wall_s > 0 and (time.time() - t0) >= float(args.max_wall_s):
            print(f"  [WALL CAP] Reached {args.max_wall_s}s at step {step}/{args.steps}; saving checkpoint cleanly.", flush=True)
            _save_ca_ckpt(Path(args.out_ckpt), cfg, cfg_g2, p_ema, p_gen2, mode_mean, mode_std, stage1_ref, step, stage1_type=stage1_type)
            print(f"[CA-AGLA TRAIN DONE] Saved {args.out_ckpt} in {(time.time()-t0)/60.0:.1f} min", flush=True)
            return 0

    _save_ca_ckpt(Path(args.out_ckpt), cfg, cfg_g2, p_ema, p_gen2, mode_mean, mode_std, stage1_ref, args.steps, stage1_type=stage1_type)
    print(f"[CA-AGLA TRAIN DONE] Saved {args.out_ckpt} in {(time.time()-t0)/60.0:.1f} min", flush=True)
    return 0


def _save_ca_ckpt(out_p: Path, cfg, cfg_g2, p_ema, p_gen2, mode_mean, mode_std, gen2_path: str, step: int, stage1_type: str = "gen2") -> None:
    import jax
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "ca_agla_v35" if stage1_type == "agla_v25" else "ca_agla_v3",
        "stage1_type": str(stage1_type),
        "step": int(step),
        "cfg": cfg,
        "cfg_g2": cfg_g2,
        "gen2_ckpt_ref": str(gen2_path),
        "params_ca": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema),
        "params_gen2": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_gen2),
        "mode_mean": np.asarray(mode_mean, dtype=np.float32),
        "mode_std": np.asarray(mode_std, dtype=np.float32),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)


# =============================================================================
# 3. Unified Predictor Factory (Arm N, Arm N-0, Classical Arm C1, Arm C2-Fast)
# =============================================================================

def make_ca_agla_predictor(
    ckpt_path: Path | None,
    gen2_ckpt_path: Path,
    arm: str = "ca_agla",
    m_steps: int = 8,
    cg_iters: int = 4,
    k_draw: int = 1,
    k_keep: int = 1,
    temp_z0: float = 1.0,
    tighten_loose_reqs: bool = True,
    extra_con_fn: Callable | None = None,
    use_super_nyquist_fb: bool = True,
    con_rank_weight: float = 1.0,
    enforce_topology_guard: bool = False,
):
    """Build unified predictor for Arm N (`ca_agla`), Arm N-0 (`arm_n0`), Arm C1 (`arm_c1`), Arm C2 (`arm_c2`).

    ALL arms start from BIT-EXACT IDENTICAL Stage-1 frozen 6-Heun + Pi_bore starting coils x0!
    """
    import jax
    import jax.numpy as jnp

    if arm in ("arm_c1", "arm_c2"):
        jax.config.update("jax_enable_x64", True)
    else:
        jax.config.update("jax_default_matmul_precision", "highest")

    if ckpt_path is not None and ckpt_path.exists():
        with ckpt_path.open("rb") as f:
            ck = pickle.load(f)
        stage1_type = str(ck.get("stage1_type", ck.get("cfg", {}).get("stage1_type", "gen2")))
        cfg = dict(ck["cfg"])
        cfg["use_bf16"] = False
        cfg_g2 = dict(ck["cfg_g2"])
        cfg_g2["use_bf16"] = False
        p_gen2 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_gen2"])
        p_ca = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_ca"])
        mode_mean = jnp.asarray(ck["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(ck["mode_std"], jnp.float32)
    else:
        with gen2_ckpt_path.open("rb") as f:
            g2 = pickle.load(f)
        cfg = ca.default_ca_agla_config()
        if "params_early_1pass" in g2 and "params_late" in g2:
            stage1_type = "agla_v25"
            cfg_g2 = dict(g2["cfg"])
            cfg_g2["use_bf16"] = False
            p_gen2 = {
                "params_early_1pass": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_early_1pass"]),
                "params_late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_late"]),
            }
        else:
            stage1_type = "gen2"
            cfg_g2 = dict(g2["cfg"])
            cfg_g2["use_bf16"] = False
            p_gen2 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_ema"])
        p_ca = None
        mode_mean = jnp.asarray(g2["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(g2["mode_std"], jnp.float32)

    n_in_al = int(cfg.get("n_inner_al", 4))
    hist_al = int(cfg.get("lbfgs_hist", ca.LBFGS_HIST))
    eng32 = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = ca.make_ca_agla_step_fn(eng32, cfg, extra_con_fn=extra_con_fn) if p_ca is not None else None
    c1_solver = ca.make_classical_al_lbfgs_solver(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), n_steps=m_steps, n_inner=n_in_al, history=hist_al, cfg=cfg, extra_con_fn=extra_con_fn) if arm == "arm_c1" else None
    c2_solver = (
        ca.make_classical_al_cggn_solver(
            p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), n_steps=m_steps, cg_iters=cg_iters, n_inner=n_in_al,
            cfg=cfg, extra_con_fn=extra_con_fn,
            dtype_str="float32" if arm == "arm_c2_f32" else "float64",
            con_rank_weight=con_rank_weight,
        )
        if arm in ("arm_c2", "arm_c2_f32")
        else None
    )

    jit_stage1: dict[tuple[int, int], Any] = {}
    jit_refine: dict[tuple[int, int, int, int, int], Any] = {}

    def _get_stage1(K: int, nc_pad: int):
        kc = (int(K), int(nc_pad))
        if kc in jit_stage1:
            return jit_stage1[kc]
        if len(jit_stage1) >= 32:
            jit_stage1.clear()

        @jax.jit
        def _s1(sf_enc, sze_enc, ctx_c, phi, axc, msk, nfp_i, a_n, glob_c, base_1, req_cc, req_cp, z0):
            sf_k = jnp.broadcast_to(sf_enc[None], (K,) + sf_enc.shape)
            sze_k = jnp.broadcast_to(sze_enc[None], (K,) + sze_enc.shape)
            ctx_k = jnp.broadcast_to(ctx_c[None], (K,) + ctx_c.shape)
            phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
            msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
            nfp_k = jnp.full((K,), nfp_i, jnp.int32)
            glob_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)
            if stage1_type == "agla_v25":
                x_raw = ca.run_stage1_agla_v25_jax(
                    p_gen2["params_early_1pass"], p_gen2["params_late"], sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_g2,
                )
            else:
                x_raw = ca.run_stage1_heun_jax(p_gen2, sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_g2, n_steps=int(cfg["n_heun_stage1"]))
            x0 = jax.vmap(lambda xr: ca.project_inboard_bore_jax(xr, base_1, mode_mean, mode_std, ctx_c, axc, msk, nfp_i, a_n, req_cc, req_cp))(x_raw)
            loc0 = base_1[None] + x0 * mode_std[None, None] + mode_mean[None, None]
            return x0, loc0

        jit_stage1[kc] = _s1
        return _s1

    def _get_refine_range(K: int, nc_pad: int, n_fb: int, s_start: int, s_end: int, has_cood_spec: bool = False):
        kc = (int(K), int(nc_pad), int(n_fb), int(s_start), int(s_end), bool(has_cood_spec))
        if kc in jit_refine:
            return jit_refine[kc]
        if len(jit_refine) >= 48:
            jit_refine.clear()

        @jax.jit
        def _ref(x_or_carry_k, base_1, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, ctx_geom, axc, phi, msk, nfp_i, a_n, elong, reqs_j, cood_spec_j):
            cs = ca.make_default_con_spec_jax(reqs_j, n_coils_pad=nc_pad, dtype=jnp.float32)
            if has_cood_spec:
                cs["cood_spec"] = cood_spec_j

            def _iter_key(raw_fe_v, raw_con_v, fe_v):
                j_all = raw_fe_v + raw_con_v
                j_w = raw_fe_v + jnp.float32(con_rank_weight) * raw_con_v
                return jnp.where(j_all <= jnp.float32(1e-6), jnp.float32(-1e6) + fe_v, jnp.float32(1e3) * j_w + fe_v)

            def _one(inp_i):
                if arm in ("ca_agla", "arm_n0"):
                    carry0 = ca.init_ca_carry(inp_i, cfg, n_con_slots=20) if s_start == 0 else inp_i
                    x_init_i = carry0[0]

                    def _body(state_in, s_i):
                        c_in, xb_in, kb_in = state_in
                        c_n, aux_s = step_once(
                            p_ca, c_in, s_i, m_steps, base_1, mode_mean, mode_std,
                            sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, ctx_geom, axc, phi, msk, nfp_i, a_n, elong, reqs_j[3], cs, True
                        )
                        k_cur = _iter_key(aux_s["raw_fe_in"], aux_s["raw_con_in"], aux_s["fe_in"])
                        upd = k_cur < kb_in
                        xb_out = jnp.where(upd, c_in[0], xb_in)
                        kb_out = jnp.where(upd, k_cur, kb_in)
                        return (c_n, xb_out, kb_out), None

                    (c_fin, x_best_scan, k_best_scan), _ = jax.lax.scan(
                        _body, (carry0, x_init_i, jnp.float32(1e12)), jnp.arange(s_start, s_end, dtype=jnp.int32)
                    )
                    # Professor Nit #1: ALWAYS include final iterate x_M in best-iterate selection (inference-only)!
                    sup_m = eng32["eval_supervision"](c_fin[0], base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                    k_m = _iter_key(sup_m["raw_fe_viol"], sup_m["raw_con_viol"], sup_m["fe_max"])
                    use_m = k_m <= k_best_scan
                    x_fin = jnp.where(use_m, c_fin[0], x_best_scan)
                    carry_out = c_fin
                    if s_end == m_steps:
                        sup_b = eng32["eval_supervision"](x_fin, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                        return carry_out, x_fin, sup_b["j_sup"], sup_b["j_raw"], sup_b["raw_fe_viol"], sup_b["raw_con_viol"], sup_b["fe_max"]
                    return carry_out, c_fin[0], sup_m["j_sup"], sup_m["j_raw"], sup_m["raw_fe_viol"], sup_m["raw_con_viol"], sup_m["fe_max"]
                elif arm == "arm_c1":
                    x_fin = c1_solver(inp_i, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs)
                    carry_out = x_fin
                elif arm in ("arm_c2", "arm_c2_f32"):
                    x_fin = c2_solver(inp_i, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs)
                    carry_out = x_fin
                else:
                    x_fin = inp_i
                    carry_out = x_fin

                sup = eng32["eval_supervision"](x_fin, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                return carry_out, x_fin, sup["j_sup"], sup["j_raw"], sup["raw_fe_viol"], sup["raw_con_viol"], sup["fe_max"]

            carry_k, x_fin_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = jax.vmap(_one)(x_or_carry_k)
            loc_k = base_1[None] + x_fin_k * mode_std[None, None] + mode_mean[None, None]
            return carry_k, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k

        jit_refine[kc] = _ref
        return _ref

    @jax.jit
    def _score_stage1(x0_k, base_1, sxyz_fb, snrm_fb, sda_fb, bn_fb, axc, phi, msk, nfp_i, a_n, reqs_j):
        cs = ca.make_default_con_spec_jax(reqs_j, n_coils_pad=x0_k.shape[1], dtype=jnp.float32)
        def _sc(x1):
            sup = eng32["eval_supervision"](x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
            return sup["j_sup"], sup["j_raw"]
        return jax.vmap(_sc)(x0_k)

    def sample_coilsets(
        r_cos,
        z_sin,
        reqs,
        nfp: int,
        ncoils: int,
        K: int = 1,
        seed: int = 0,
        minor_radius: float | None = None,
        bn_target_fn: Callable | None = None,
        k_draw_override: int | None = None,
        beta_div: float = 1.5,
        cood_spec: dict[str, np.ndarray] | None = None,
    ):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        rq_cond = rq.copy()
        if tighten_loose_reqs and cood_spec is None:
            rq_cond[0] = max(rq_cond[0], 0.25)
            rq_cond[1] = max(rq_cond[1], 0.42)
            rq_cond[2] = min(rq_cond[2], 6.0)
            rq_cond[3] = min(rq_cond[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
        n_ze_fb = max(28 if use_super_nyquist_fb else 16, 3 * int(ncoils))
        n_th_fb = 20 if use_super_nyquist_fb else 16
        cl_fb = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=n_th_fb, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond)
        a_n = float(cl["minor_radius_n"])
        R0 = float(cl["R0"])
        elong = float(cl["max_elong"])

        # Evaluate optional finite-beta b_n^target on cl_fb grid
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

        glob_c = scfm.make_global_cond(rq_cond, a_n, int(nfp), int(ncoils), elong)
        base_1 = scfm.make_base_local_from_ctx_np(ctx_p)
        ctx_geom_p = ca.strip_req_cp_from_ctx_np(ctx_p)

        kd = int(k_draw_override) if k_draw_override is not None else max(int(K), int(k_draw))
        rng = np.random.default_rng(int(seed))
        # Antithetic / stratified Gaussian seeds when kd >= 2
        if kd >= 2:
            half = (kd + 1) // 2
            z_half = rng.normal(0.0, float(temp_z0), size=(half, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
            z0 = np.concatenate([z_half, -z_half], axis=0)[:kd]
        else:
            z0 = rng.normal(0.0, float(temp_z0), size=(kd, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
        z0[:, ncoils:, :] = 0.0

        s1_fn = _get_stage1(kd, nc_pad)
        x0_k, loc0_k = s1_fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx_p), jnp.asarray(phi_p),
            jnp.asarray(ax_p), jnp.asarray(msk_p), jnp.int32(nfp), jnp.float32(a_n), jnp.asarray(glob_c),
            jnp.asarray(base_1), jnp.float32(rq[0]), jnp.float32(rq[1]), jnp.asarray(z0),
        )

        # Compute-scaled multi-modal selection (Fix #5): 4 coarse CA-AGLA steps on K_draw -> drop worst 25% -> scale-matched FP -> finish 4->m_steps!
        sf_fb_j = jnp.asarray(cl_fb["surf_feats"])
        sxyz_fb_j = jnp.asarray(cl_fb["surf_xyz"])
        snrm_fb_j = jnp.asarray(cl_fb["surf_nrm"])
        sda_fb_j = jnp.asarray(cl_fb["surf_da"])
        sze_fb_j = jnp.asarray(cl_fb["surf_ze"])
        bn_fb_j = jnp.asarray(bn_fb_np)
        base_1_j = jnp.asarray(base_1)
        ctx_geom_j = jnp.asarray(ctx_geom_p)
        ax_p_j = jnp.asarray(ax_p)
        phi_p_j = jnp.asarray(phi_p)
        msk_p_j = jnp.asarray(msk_p)
        nfp_j = jnp.int32(nfp)
        a_n_j = jnp.float32(a_n)
        elong_j = jnp.float32(elong)
        rq_j = jnp.asarray(rq, jnp.float32)

        n_fb_pts = cl_fb["surf_xyz"].shape[0]
        has_cs = cood_spec is not None
        if has_cs:
            from eval import constraint_ood_bench as cood
            cood_j = cood.constraint_spec_to_jax(cood_spec, dtype=jnp.float32)
        else:
            cood_j = jnp.float32(0.0)
        if kd > K and arm in ("ca_agla", "arm_n0") and m_steps > 4:
            ref_coarse = _get_refine_range(kd, nc_pad, n_fb_pts, 0, 4, has_cood_spec=has_cs)
            carry_c, loc_c, j_sup_c, j_raw_c, _, _, _ = ref_coarse(
                x0_k, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, elong_j, rq_j, cood_j,
            )
            sel = ca.select_repulsive_boltzmann_np(
                np.asarray(loc_c)[:, :ncoils, :], np.asarray(j_sup_c), k_keep=int(K),
                beta_div=beta_div, raw_viols=np.asarray(j_raw_c),
            )
            sel_j = jnp.asarray(sel)
            carry_sel = jax.tree_util.tree_map(lambda arr: arr[sel_j], carry_c)
            ref_tail = _get_refine_range(int(K), nc_pad, n_fb_pts, 4, m_steps, has_cood_spec=has_cs)
            _, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = ref_tail(
                carry_sel, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, elong_j, rq_j, cood_j,
            )
        else:
            if kd > K:
                en0, rv0 = _score_stage1(
                    x0_k, base_1_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, bn_fb_j,
                    ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, rq_j,
                )
                sel = ca.select_repulsive_boltzmann_np(
                    np.asarray(loc0_k)[:, :ncoils, :], np.asarray(en0), k_keep=int(K),
                    beta_div=beta_div, raw_viols=np.asarray(rv0),
                )
                x0_k = x0_k[jnp.asarray(sel)]
            ref_fn = _get_refine_range(int(K), nc_pad, n_fb_pts, 0, m_steps, has_cood_spec=has_cs)
            _, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = ref_fn(
                x0_k, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, elong_j, rq_j, cood_j,
            )
        loc_np = np.asarray(loc_k, dtype=np.float64)
        j_sup_np = np.asarray(j_sup_k, dtype=np.float64)
        j_raw_np = np.asarray(j_raw_k, dtype=np.float64)
        raw_fe_np = np.asarray(raw_fe_k, dtype=np.float64)
        raw_con_np = np.asarray(raw_con_k, dtype=np.float64)
        fe_np = np.asarray(fe_k, dtype=np.float64)
        ms = (time.perf_counter() - t0) * 1000.0

        coils_list = []
        for ki in range(int(K)):
            cx, cy, cz, cur = scfm.local_to_desc_coils(loc_np[ki, :ncoils], ax_c, phi_c, minor_radius_n=a_n, R0=R0, use_current_simplex=False)
            coils_list.append((cx, cy, cz, cur))
        return coils_list, {
            "j_sup": j_sup_np,
            "j_raw": j_raw_np,
            "raw_fe": raw_fe_np,
            "raw_con": raw_con_np,
            "fe_fb": fe_np,
            "init_ms": ms,
        }

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None, bn_target_fn: Callable | None = None, cood_spec: dict[str, np.ndarray] | None = None):
        K_use = max(1, int(k_keep))
        coils_list, info = sample_coilsets(
            r_cos, z_sin, reqs, nfp, ncoils, K=K_use, seed=seed, minor_radius=minor_radius,
            bn_target_fn=bn_target_fn, k_draw_override=max(K_use, int(k_draw)),
            cood_spec=cood_spec,
        )
        if float(con_rank_weight) > 1.0:
            # Geometry-margin-first ranking: prefer fully feasible (j_raw <= 1e-6),
            # then geometry-feasible (raw_con <= 1e-6), else geometry-weighted residual.
            rank_score = (
                info["j_sup"]
                + 1e3 * (info["j_raw"] > 1e-6).astype(np.float64)
                + 1e4 * (info["raw_con"] > 1e-6).astype(np.float64)
                + 1e3 * (float(con_rank_weight) * info["raw_con"] + info["raw_fe"])
            )
        else:
            # Original 1:1 ranking: prefer raw feasible (j_raw == 0), else lowest j_sup
            rank_score = info["j_sup"] + 1e3 * (info["j_raw"] > 1e-6).astype(np.float64)

        bi = int(np.argmin(rank_score))
        if enforce_topology_guard and len(coils_list) > 1:
            from lib import learned_regcoil as lrc

            a_phys = float(minor_radius) if (minor_radius is not None and minor_radius > 1e-8) else 0.15
            ax_xyz = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=int(nfp), sym=True, n_pts_per_fp=32, n_th=96)
            for cand_i in np.argsort(rank_score):
                cx_i, cy_i, cz_i, cur_i = coils_list[int(cand_i)]
                rep_i = lrc.check_candidate_topology(
                    cx_i, cy_i, cz_i, cur_i, r_cos, z_sin, ax_xyz, nfp=int(nfp), minor_radius=a_phys,
                    sym=True, include_planarity=False,
                )
                if rep_i["topo_ok"]:
                    bi = int(cand_i)
                    break
        return coils_list[bi], {
            "init_ms": float(info["init_ms"]),
            "best_k": bi,
            "fe_fb": float(info["fe_fb"][bi]),
            "raw_con": float(info["raw_con"][bi]),
            "raw_fe": float(info["raw_fe"][bi]),
        }

    return predict_best, sample_coilsets


# =============================================================================
# 4. Build Real Finite-Beta DESC Virtual-Casing Probe (4-5 Equilibria, Blocker 5)
# =============================================================================

def _desc_surface_to_rz_tables(surf) -> tuple[np.ndarray, np.ndarray]:
    """Convert a stellarator-symmetric DESC FourierRZToroidalSurface into exact constellaration (r_cos, z_sin) tables."""
    from constellaration.geometry import surface_utils_desc

    sm = surface_utils_desc.from_desc_fourier_rz_toroidal_surface(surf)
    return np.asarray(sm.r_cos, dtype=np.float64), np.asarray(sm.z_sin, dtype=np.float64)


def _biot_savart_on_points(cx, cy, cz, cur, xyz_pts: np.ndarray, nfp: int, sym: bool = True, coil_n: int = 160) -> np.ndarray:
    """Compute exact Cartesian Biot-Savart magnetic field B(xyz_pts) using DESC's native CoilSet."""
    from desc.grid import LinearGrid
    cs = rb.build_desc_coilset(cx, cy, cz, cur, nfp=int(nfp), sym=bool(sym))
    # DESC compute_magnetic_field expects coords in cylindrical (R, phi, Z) or xyz depending on basis="xyz"
    B_xyz = np.asarray(cs.compute_magnetic_field(np.asarray(xyz_pts, dtype=np.float64), source_grid=LinearGrid(N=int(coil_n)), basis="xyz"), dtype=np.float64)
    return B_xyz


def build_finite_beta_probe(args) -> int:
    """Solve 4 real finite-beta (2-4%) DESC equilibria and cache exact virtual-casing B_plasma on half-period grid."""
    import jax  # Initialize CUDA GPU backend before importing DESC!
    _ = jax.devices()
    from desc.equilibrium import Equilibrium
    from desc.examples import get as desc_get
    from desc.grid import LinearGrid
    from desc.integrals import compute_B_plasma
    from desc.profiles import PowerSeriesProfile

    out_p = Path(args.finite_beta_npz)
    if out_p.exists() and out_p.stat().st_size > 1024 and not args.force:
        print(f"[FINITE-BETA] Reusing existing {out_p}", flush=True)
        return 0

    t0 = time.time()
    specs = [
        ("W7X_beta2.5", "W7-X", 5, 5, 0.025, np.array([0.30, 0.70, 3.5, 0.02])),
        ("NCSX_beta3.5", "NCSX", 3, 6, 0.035, np.array([0.25, 0.65, 4.0, 0.02])),
        ("precise_QA_beta2.5", "precise_QA", 2, 4, 0.025, np.array([0.30, 0.75, 3.5, 0.015])),
        ("HSX_beta2.0", "HSX", 4, 6, 0.020, np.array([0.25, 0.65, 3.5, 0.015])),
    ]
    records = []
    for name, ex_name, nfp, nc, target_beta, reqs in specs:
        try:
            eq0 = desc_get(ex_name)
            eq = eq0.copy()
            # Compute exact parabolic peak pressure p0 for target volume-averaged <beta> ~ target_beta!
            # Keep eq0's already-nested interior flux surfaces (prevents unnested-surface singularity on NCSX!)
            B_mag0 = np.asarray(eq0.compute("|B|")["|B|"], dtype=np.float64)
            p_mag = float(np.mean(B_mag0 * B_mag0)) / (2.0 * 4.0e-7 * math.pi)
            beta0 = float(np.asarray(eq0.compute("<beta>_vol")["<beta>_vol"]))
            if beta0 < 0.75 * float(target_beta) or beta0 > 1.5 * float(target_beta):
                p0 = 2.0 * float(target_beta) * p_mag
                eq.pressure = PowerSeriesProfile([p0, 0.0, -p0])
                eq.solve(verbose=0, maxiter=80)
            beta_avg = float(np.asarray(eq.compute("<beta>_vol")["<beta>_vol"]))
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            r_cos, z_sin = _desc_surface_to_rz_tables(eq.surface)

            # Full-period uniform grid required by DESC's FFT singular virtual-casing integral (zero seam aliasing!)
            grid_eval = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=int(nfp), sym=False)
            grid_src = LinearGrid(rho=np.array([1.0]), M=24, N=24, NFP=int(nfp), sym=False)
            dat_e = eq.compute(["R", "phi", "Z", "B", "n_rho", "|e_theta x e_zeta|"], grid=grid_eval)
            R_e, phi_e, Z_e = np.asarray(dat_e["R"]), np.asarray(dat_e["phi"]), np.asarray(dat_e["Z"])
            xyz_e = np.stack([R_e * np.cos(phi_e), R_e * np.sin(phi_e), Z_e], axis=-1)
            cph, sph = np.cos(phi_e), np.sin(phi_e)
            B_cyl = np.asarray(dat_e["B"])
            B_eq_xyz = np.stack([B_cyl[:, 0] * cph - B_cyl[:, 1] * sph, B_cyl[:, 0] * sph + B_cyl[:, 1] * cph, B_cyl[:, 2]], axis=-1)
            n_cyl = np.asarray(dat_e["n_rho"])
            n_xyz = np.stack([n_cyl[:, 0] * cph - n_cyl[:, 1] * sph, n_cyl[:, 0] * sph + n_cyl[:, 1] * cph, n_cyl[:, 2]], axis=-1)
            n_xyz = n_xyz / np.maximum(np.linalg.norm(n_xyz, axis=-1, keepdims=True), 1e-12)
            da_e = np.asarray(dat_e["|e_theta x e_zeta|"])

            Bp_cyl = np.asarray(compute_B_plasma(eq, eval_grid=grid_eval, source_grid=grid_src))
            Bp_xyz = np.stack([Bp_cyl[:, 0] * cph - Bp_cyl[:, 1] * sph, Bp_cyl[:, 0] * sph + Bp_cyl[:, 1] * cph, Bp_cyl[:, 2]], axis=-1)
            bn_pl_arr = np.abs(np.sum(Bp_xyz * n_xyz, axis=-1)) / np.maximum(np.linalg.norm(B_eq_xyz, axis=-1), 1e-8)
            bn_pl_rms = float(np.sqrt(np.mean(bn_pl_arr ** 2)))
            bn_pl_max = float(np.max(bn_pl_arr))
            print(f"  [FB] {name:20s} | <beta>={100*beta_avg:.2f}% | a={a_val:.4f} | rms(B_pl.n/|B|)={bn_pl_rms:.4f} max={bn_pl_max:.4f}", flush=True)
            records.append({
                "name": name, "nfp": int(nfp), "ncoils": int(nc), "beta_avg": beta_avg, "minor_radius": a_val,
                "r_cos": r_cos, "z_sin": z_sin, "reqs": reqs,
                "xyz": xyz_e, "nrm": n_xyz, "da": da_e, "B_eq": B_eq_xyz, "B_plasma": Bp_xyz,
            })
        except Exception as exc:
            print(f"  [FB WARN] {name} failed: {exc}", flush=True)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("wb") as f:
        pickle.dump(records, f)
    print(f"[FINITE-BETA DONE] Cached {len(records)} real finite-beta equilibria -> {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


# =============================================================================
# 5. Evaluation Suites (v1.1 + Envelope-36 + Unseen Constraint-OOD + Finite-Beta)
# =============================================================================

def _eval_unseen_planarity_probe(pred_fn, n_shapes: int = 20, tau_sigma3: float = 1.0) -> dict[str, Any]:
    """Strictly unseen Constraint-OOD #1: Planarity sigma_3/a <= tau_sigma3 on 20 QI+OOD shapes."""
    from desc.equilibrium import Equilibrium

    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    subset = (pl_i[:10] + ood_i[:10])[:n_shapes]
    recs = []
    for idx, inst in enumerate(subset):
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)  # relaxed engineering fe_max <= 0.025 for quasi-planar tradeoff
        (cx, cy, cz, cur), info = pred_fn(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=3000 + idx, minor_radius=inst.minor_radius)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
            surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        pl_m = ev.get("planarity", {})
        sig3 = float(pl_m.get("max_sigma3_over_a", 99.0))
        dperp = float(pl_m.get("max_dperp_over_a", 99.0))
        comb_ok = bool(ev["physically_valid_strict"] and sig3 <= tau_sigma3 * 1.05)
        recs.append({
            "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
            "fe": float(ev["max_normalized_field_error"]), "sig3": sig3, "dperp": dperp,
            "comb_ok": comb_ok, "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
            "ms": float(info["init_ms"]),
        })
    return {
        "n": len(recs),
        "tau_sigma3": float(tau_sigma3),
        "mean_dperp": float(np.mean([r["dperp"] for r in recs])),
        "median_dperp": float(np.median([r["dperp"] for r in recs])),
        "mean_sig3": float(np.mean([r["sig3"] for r in recs])),
        "phys_rate": float(np.mean([r["phys"] for r in recs])),
        "comb_ok_rate": float(np.mean([r["comb_ok"] for r in recs])),
        "mean_score": float(np.mean([r["score"] for r in recs])),
        "med_fe": float(np.median([r["fe"] for r in recs])),
        "lk_rate": float(np.mean([r["Lk"] for r in recs])),
        "si_rate": float(np.mean([r["SI"] for r in recs])),
        "med_ms": float(np.median([r["ms"] for r in recs])),
        "records": recs,
    }


def _eval_unseen_port_probe(ckpt_path: Path | None, gen2_path: Path, arm: str, m_steps: int, cg_iters: int, k_draw: int, k_keep: int) -> dict[str, Any]:
    """Strictly unseen Constraint-OOD #2: 3D Outboard Maintenance Port Cylinder on 8 equilibria."""
    from desc.equilibrium import Equilibrium

    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    subset = [pl_i[0], ood_i[0], ood_i[1], ood_i[2], ood_i[3], pl_i[2], ood_i[6], ood_i[10]]
    recs = []
    for idx, inst in enumerate(subset):
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
        # Place outboard equatorial port directly at toroidal angle phi_port = 0.5 * pi / (nfp * nc) (dead-center on coil 0!)
        phi_port = 0.5 * math.pi / (float(inst.nfp) * float(inst.ncoils))
        port_r0 = R0 + 0.8 * a_val
        port_rad = 0.40
        port_fn = ca.make_unseen_port_cylinder_con_fn(port_r0 / R0, 0.0, phi_port, port_radius_a=port_rad)
        pred_p, _ = make_ca_agla_predictor(
            ckpt_path, gen2_path, arm=arm, m_steps=m_steps, cg_iters=cg_iters,
            k_draw=k_draw, k_keep=k_keep, tighten_loose_reqs=False, extra_con_fn=port_fn,
        )
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        (cx, cy, cz, cur), info = pred_p(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=4000 + idx, minor_radius=a_val)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
            surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        # Measure exact Euclidean clearance to the 3D port cylinder
        pts, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=128)
        orig = np.array([port_r0 * math.cos(phi_port), port_r0 * math.sin(phi_port), 0.0])
        dir_v = np.array([math.cos(phi_port), math.sin(phi_port), 0.0])
        rel = pts - orig[None, None, :]
        s_p = np.maximum(np.sum(rel * dir_v[None, None, :], axis=-1), 0.0)
        closest = orig[None, None, :] + s_p[:, :, None] * dir_v[None, None, :]
        min_port_d_a = float(np.min(np.linalg.norm(pts - closest, axis=-1)) / a_val)
        port_ok = min_port_d_a >= port_rad - 0.02
        recs.append({
            "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
            "fe": float(ev["max_normalized_field_error"]), "min_port_d_a": min_port_d_a, "port_ok": bool(port_ok),
            "comb_ok": bool(ev["physically_valid_strict"] and port_ok),
            "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
        })
    return {
        "n": len(recs),
        "port_ok_rate": float(np.mean([r["port_ok"] for r in recs])),
        "comb_ok_rate": float(np.mean([r["comb_ok"] for r in recs])),
        "min_port_d_med": float(np.median([r["min_port_d_a"] for r in recs])),
        "mean_score": float(np.mean([r["score"] for r in recs])),
        "lk_rate": float(np.mean([r["Lk"] for r in recs])),
        "records": recs,
    }


def _eval_unseen_bmax_probe(pred_fn, bmax_cap: float = 2.0) -> dict[str, Any]:
    """Strictly unseen Constraint-OOD #3: Coupled Multiphysics HTS B_max / B_0 Proxy on 8 equilibria."""
    from desc.equilibrium import Equilibrium

    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    subset = [pl_i[0], ood_i[0], ood_i[1], ood_i[2], ood_i[3], pl_i[2], ood_i[6], ood_i[10]]
    recs = []
    for idx, inst in enumerate(subset):
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        (cx, cy, cz, cur), info = pred_fn(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=5000 + idx, minor_radius=a_val)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=inst.nfp, sym=True,
            surf_m=64, surf_n=64, coil_n=160, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        # Recompute exact B_max proxy in NumPy
        cur_rel = np.abs(cur) / max(float(np.mean(np.abs(cur))), 1e-8)
        max_cur_ratio = float(np.max(cur_rel))
        b_self_max = float(np.max(cur_rel) * (1.0 + 0.8 * 0.08 * float(ev["max_normalized_coil_curvature"])))
        recs.append({
            "id": inst.instance_id, "score": float(ev["score"]), "phys": bool(ev["physically_valid_strict"]),
            "fe": float(ev["max_normalized_field_error"]), "b_self_max": b_self_max, "max_cur_ratio": max_cur_ratio,
            "bmax_ok": bool(b_self_max <= bmax_cap + 0.1),
            "comb_ok": bool(ev["physically_valid_strict"] and b_self_max <= bmax_cap + 0.1),
            "Lk": bool(ev["linking"]["linking_passed"]),
        })
    return {
        "n": len(recs),
        "bmax_cap": float(bmax_cap),
        "bmax_ok_rate": float(np.mean([r["bmax_ok"] for r in recs])),
        "comb_ok_rate": float(np.mean([r["comb_ok"] for r in recs])),
        "med_b_self": float(np.median([r["b_self_max"] for r in recs])),
        "mean_score": float(np.mean([r["score"] for r in recs])),
        "records": recs,
    }


def _eval_finite_beta_probe(pred_fn, fb_probe_path: Path) -> dict[str, Any]:
    """Synthetic-to-Real PDE OOD: evaluate on cached real finite-beta DESC equilibria (Nit #5 exact sign!)."""
    if not fb_probe_path.exists():
        return {"error": f"missing {fb_probe_path}"}
    with fb_probe_path.open("rb") as f:
        records = pickle.load(f)
    from desc.equilibrium import Equilibrium

    out_recs = []
    for idx, rec in enumerate(records):
        rc, zs = rec["r_cos"], rec["z_sin"]
        nfp, nc = int(rec["nfp"]), int(rec["ncoils"])
        reqs = np.asarray(rec["reqs"], dtype=np.float64)
        a_val = float(rec["minor_radius"])
        R0 = abs(float(rc[0, (rc.shape[1] - 1) // 2]))
        xyz_ref = rec["xyz"]  # (48*32, 3) in physical R0 scale
        B_eq_ref = rec["B_eq"]
        Bp_ref = rec["B_plasma"]
        nrm_ref = rec["nrm"]
        da_ref = rec["da"]

        # First evaluate vacuum seed x0 to auto-detect exact toroidal sign s_tor (Nit #5!)
        (cx0, cy0, cz0, cur0), _ = pred_fn(rc, zs, reqs, nfp, nc, seed=6000 + idx, minor_radius=a_val)
        B_c0 = _biot_savart_on_points(cx0, cy0, cz0, cur0, xyz_ref, nfp=nfp, sym=True, coil_n=128)
        bn_ref, s_tor, bbar_coil_eq = ca.compute_finite_beta_bn_target_np(B_c0, B_eq_ref, Bp_ref, nrm_ref, da_ref)

        # Nearest-neighbor interpolation of bn_ref onto any cl_fb surface grid (normalized by R0)
        xyz_ref_n = xyz_ref / max(R0, 1e-8)

        def _bn_fn(th_fb, ze_fb, s_xyz_n, s_nrm, s_da):
            d2 = np.sum((s_xyz_n[:, None, :] - xyz_ref_n[None, :, :]) ** 2, axis=-1)
            nn = np.argmin(d2, axis=-1)
            return bn_ref[nn]

        (cx, cy, cz, cur), info = pred_fn(rc, zs, reqs, nfp, nc, seed=6000 + idx, minor_radius=a_val, bn_target_fn=_bn_fn)
        # Rescale physical currents by exact s_tor * B_bar_coil_eq / B_bar_coil(x) (Blocker 5!)
        B_c = _biot_savart_on_points(cx, cy, cz, cur, xyz_ref, nfp=nfp, sym=True, coil_n=160)
        w = da_ref / np.sum(da_ref)
        bbar_c = float(np.sum(w * np.linalg.norm(B_c, axis=-1)))
        scale_I = s_tor * bbar_coil_eq / max(bbar_c, 1e-12)
        cur_phys = cur * scale_I
        B_c_phys = B_c * scale_I
        B_tot = B_c_phys + Bp_ref
        bn_tot = np.abs(np.sum(B_tot * nrm_ref, axis=-1)) / np.maximum(np.linalg.norm(B_eq_ref, axis=-1), 1e-8)
        fe_beta_max = float(np.max(bn_tot))
        fe_beta_rms = float(np.sqrt(np.sum(w * bn_tot * bn_tot)))
        # Also compare against vacuum coil (cur0 rescaled) to prove finite-beta cancellation actually helped!
        bbar_c0 = float(np.sum(w * np.linalg.norm(B_c0, axis=-1)))
        B_tot0 = B_c0 * (s_tor * bbar_coil_eq / max(bbar_c0, 1e-12)) + Bp_ref
        fe_vac_on_beta = float(np.max(np.abs(np.sum(B_tot0 * nrm_ref, axis=-1)) / np.maximum(np.linalg.norm(B_eq_ref, axis=-1), 1e-8)))

        eq = Equilibrium(surface=rb.build_desc_surface(rc, zs, nfp=nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        pts_lk, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
        pts_si, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
        lk_ok = bool(rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nfp, sym=True)["linking_passed"])
        si_ok = bool(rb.check_coil_self_intersection(pts_si, minor_radius=a_val)["no_self_intersection"])
        out_recs.append({
            "name": rec["name"], "beta_pct": 100.0 * float(rec["beta_avg"]),
            "fe_beta_max": fe_beta_max, "fe_beta_rms": fe_beta_rms, "fe_vac_on_beta": fe_vac_on_beta,
            "Lk": lk_ok, "SI": si_ok, "ms": float(info["init_ms"]),
        })
    return {
        "n": len(out_recs),
        "med_fe_beta_max": float(np.median([r["fe_beta_max"] for r in out_recs])) if out_recs else 1.0,
        "med_fe_beta_rms": float(np.median([r["fe_beta_rms"] for r in out_recs])) if out_recs else 1.0,
        "med_fe_vac_on_beta": float(np.median([r["fe_vac_on_beta"] for r in out_recs])) if out_recs else 1.0,
        "lk_rate": float(np.mean([r["Lk"] for r in out_recs])) if out_recs else 0.0,
        "records": out_recs,
    }


def eval_single_suite(args) -> int:
    """Run one isolated evaluation slice (prevents DESC LLVM vm.max_map_count exhaustion)."""
    from desc.equilibrium import Equilibrium
    from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a, load_id_eval_instances
    from scripts.train_amp_flow import _eval_step0_suite

    sk = str(args.single_suite)
    ckpt_p = Path(args.ckpt) if args.ckpt else None
    gen2_p = Path(args.gen2_ckpt)

    extra_fn = None
    if sk == "unseen_planarity":
        extra_fn = ca.make_unseen_planarity_con_fn(tau_sigma3=1.0)
    elif sk == "unseen_bmax":
        extra_fn = ca.make_unseen_bmax_lorentz_con_fn(bmax_cap_ratio=2.0)

    pred_fn, samp_fn = make_ca_agla_predictor(
        ckpt_p, gen2_p, arm=args.arm, m_steps=args.m_steps, cg_iters=args.cg_iters,
        k_draw=args.k_draw, k_keep=args.k_keep, temp_z0=args.temp_z0,
        tighten_loose_reqs=(sk not in ("envelope_q0", "envelope_q1", "unseen_planarity", "unseen_bmax", "finite_beta")),
        extra_con_fn=extra_fn,
        con_rank_weight=float(getattr(args, "con_rank_weight", 1.0)),
        enforce_topology_guard=bool(getattr(args, "enforce_topo_guard", False)),
    )

    if sk == "id_60":
        id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        ord_idx = sorted(range(len(id_insts)), key=lambda i: (id_insts[i].r_cos.shape, int(id_insts[i].nfp), int(id_insts[i].ncoils)))
        recs_id: list[dict[str, Any] | None] = [None] * len(id_insts)
        for loc_i in ord_idx:
            inst = id_insts[loc_i]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            (cx, cy, cz, cur), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + loc_i, minor_radius=inst.minor_radius)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs, nfp=inst.nfp, sym=True,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            rq = np.asarray(inst.reqs, dtype=np.float64)
            recs_id[loc_i] = {
                "orig_i": int(loc_i), "id": inst.instance_id, "category": inst.category,
                "strict": bool(ev["strict"]), "phys": bool(ev["physically_valid_strict"]),
                "score": float(ev["score"]),
                "fe": float(ev["max_normalized_field_error"]),
                "cc": float(ev["min_normalized_coil_to_coil_distance"]),
                "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
                "cv": float(ev["max_normalized_coil_curvature"]),
                "cc_ok": bool(ev["min_normalized_coil_to_coil_distance"] >= rq[0]),
                "cp_ok": bool(ev["min_normalized_coil_to_plasma_distance"] >= rq[1]),
                "cv_ok": bool(ev["max_normalized_coil_curvature"] <= rq[2]),
                "fe_ok": bool(ev["max_normalized_field_error"] <= rq[3]),
                "Lk": bool(ev["linking"]["linking_passed"]),
                "SI": bool(ev["physical_gates"]["no_self_intersection"]),
                "out": bool(ev["physical_gates"]["coils_outside_plasma"]),
                "ms": float(info["init_ms"]),
                "len_a": float(ev.get("planarity", {}).get("mean_length_over_a", 0.0)),
                "dperp_a": float(ev.get("planarity", {}).get("max_dperp_over_a", 0.0)),
            }
        recs_f = [r for r in recs_id if r is not None]
        res = {
            "n": len(recs_f),
            "strict": float(np.mean([r["strict"] for r in recs_f])),
            "phys": float(np.mean([r["phys"] for r in recs_f])),
            "mean": float(np.mean([r["score"] for r in recs_f])),
            "fe_med": float(np.median([r["fe"] for r in recs_f])),
            "cc_ok": float(np.mean([r["cc_ok"] for r in recs_f])),
            "cp_ok": float(np.mean([r["cp_ok"] for r in recs_f])),
            "cv_ok": float(np.mean([r["cv_ok"] for r in recs_f])),
            "fe_ok": float(np.mean([r["fe_ok"] for r in recs_f])),
            "lk": float(np.mean([r["Lk"] for r in recs_f])),
            "si": float(np.mean([r["SI"] for r in recs_f])),
            "ms_med": float(np.median([r["ms"] for r in recs_f])),
            "records": recs_f,
        }
        print(
            f"  [{args.tag}/ID-60] phys={res['phys']:.3f} str={res['strict']:.3f} mean={res['mean']:.3f} "
            f"cc={res['cc_ok']:.3f} cp={res['cp_ok']:.3f} cv={res['cv_ok']:.3f} fe={res['fe_ok']:.3f} "
            f"fe_med={res['fe_med']:.4f} Lk={res['lk']:.3f} SI={res['si']:.3f} ms={res['ms_med']:.1f}",
            flush=True,
        )
    elif sk.startswith("ood_q"):
        qi = int(sk[-1])
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ord_idx = sorted(range(len(ood_insts)), key=lambda i: (ood_insts[i].r_cos.shape, int(ood_insts[i].nfp), int(ood_insts[i].ncoils)))
        sub_idx = ord_idx[qi * 16 : (qi + 1) * 16]
        sub = [ood_insts[i] for i in sub_idx]
        idx_map = {ood_insts[i].instance_id: i for i in sub_idx}
        # Preserve exact seed=1000+orig_idx
        def _pred_orig(r_cos, z_sin, reqs, nfp, ncoils, seed=0, minor_radius=None):
            return pred_fn(r_cos, z_sin, reqs, nfp, ncoils, seed=seed, minor_radius=minor_radius)
        # Call _eval_step0_suite with per-instance exact seed override via wrapper
        recs = []
        for inst in sub:
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            (cx, cy, cz, cur), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + idx_map[inst.instance_id], minor_radius=inst.minor_radius)
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs, nfp=inst.nfp, sym=True,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            rq = np.asarray(inst.reqs, dtype=np.float64)
            recs.append({
                "id": inst.instance_id, "category": inst.category,
                "strict": bool(ev["strict"]), "phys": bool(ev["physically_valid_strict"]),
                "score": float(ev["score"]), "fe": float(ev["max_normalized_field_error"]),
                "cc": float(ev["min_normalized_coil_to_coil_distance"]), "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
                "cv": float(ev["max_normalized_coil_curvature"]),
                "cc_ok": bool(ev["min_normalized_coil_to_coil_distance"] >= rq[0]),
                "cp_ok": bool(ev["min_normalized_coil_to_plasma_distance"] >= rq[1]),
                "cv_ok": bool(ev["max_normalized_coil_curvature"] <= rq[2]),
                "fe_ok": bool(ev["max_normalized_field_error"] <= rq[3]),
                "Lk": bool(ev["linking"]["linking_passed"]), "SI": bool(ev["physical_gates"]["no_self_intersection"]),
                "out": bool(ev["physical_gates"]["coils_outside_plasma"]),
                "ms": float(info["init_ms"]),
                "len_a": float(ev.get("planarity", {}).get("mean_length_over_a", 0.0)),
                "dperp_a": float(ev.get("planarity", {}).get("max_dperp_over_a", 0.0)),
            })
        res = {
            "n": len(recs),
            "strict": float(np.mean([r["strict"] for r in recs])),
            "phys": float(np.mean([r["phys"] for r in recs])),
            "mean": float(np.mean([r["score"] for r in recs])),
            "fe_med": float(np.median([r["fe"] for r in recs])),
            "lk": float(np.mean([r["Lk"] for r in recs])),
            "si": float(np.mean([r["SI"] for r in recs])),
            "ms_med": float(np.median([r["ms"] for r in recs])),
            "records": recs,
        }
    elif sk == "id_tier_a":
        id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        res, _ = eval_suite_tier_a(id_insts, f"{args.tag}-ID-TA", pred_fn, rb.make_frozen_jax_lm_optimizer())
    elif sk.startswith("ood_tier_a_q"):
        qi = int(sk[-1])
        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ord_idx = sorted(range(len(ood_insts)), key=lambda i: (ood_insts[i].r_cos.shape, int(ood_insts[i].nfp), int(ood_insts[i].ncoils)))
        sub_orig_idx = ord_idx[qi * 16 : (qi + 1) * 16]
        sub = [ood_insts[i] for i in sub_orig_idx]
        # Preserve exact global seed = 1000 + orig_i (fixes shard-local seed nit!)
        def _pred_global_seed(r_cos, z_sin, reqs, nfp, ncoils, seed=0, minor_radius=None):
            loc_i = int(seed) - 1000
            g_seed = 1000 + int(sub_orig_idx[loc_i]) if (0 <= loc_i < len(sub_orig_idx)) else int(seed)
            return pred_fn(r_cos, z_sin, reqs, nfp, ncoils, seed=g_seed, minor_radius=minor_radius)

        res, _ = eval_suite_tier_a(sub, f"{args.tag}-OOD-TA-q{qi}", _pred_global_seed, rb.make_frozen_jax_lm_optimizer())
    elif sk in ("holdout_30", "holdout_30_scaled"):
        mb_npz = paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz"
        mb_d = np.load(mb_npz, allow_pickle=False)
        mb_idx = json.loads(str(mb_d["__index_json__"]))
        mb_order = sorted(range(len(mb_idx)), key=lambda idx: (int(mb_idx[idx]["nfp"]), int(mb_idx[idx]["ncoils"])))
        k_draw_ho = 32 if sk == "holdout_30_scaled" else 16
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
            coils_k, _ = samp_fn(r_c, z_s, reqs_mb, nf, nc, K=16, seed=9000 + i_idx, minor_radius=a_mb, k_draw_override=k_draw_ho)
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
        res["k_draw"] = k_draw_ho
    elif sk in ("envelope_q0", "envelope_q1"):
        from scripts.probe_envelope_limits import _make_iter_like_tokamak, _make_rotating_ellipse_stellarator
        from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm
        ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
        w7x = [x for x in pl_i if x.instance_id == "desc_w7_x_planar_qi"][0]
        hsx = [x for x in ood_i if x.instance_id == "desc_hsx_qa_qh"][0]
        specs = []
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
        specs = specs[:18] if sk == "envelope_q0" else specs[18:]

        jax_lm = rb.make_frozen_jax_lm_optimizer() if args.with_lm else None
        recs = []
        for idx_c, (cname, axis_n, rc_c, zs_c, nf_c, nc_c, rq_c) in enumerate(specs):
            dsurf = rb.build_desc_surface(rc_c, zs_c, nfp=nf_c, sym=True)
            eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            (cx0, cy0, cz0, cur0), info = pred_fn(rc_c, zs_c, rq_c, nf_c, nc_c, seed=42, minor_radius=a_val)
            rec = {"tag": cname, "axis": axis_n, "nfp": nf_c, "ncoils": nc_c, "reqs": [float(x) for x in rq_c], "ms": float(info["init_ms"])}
            eval_map = {0: (cx0, cy0, cz0, cur0)}
            if jax_lm is not None:
                xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, nf_c, True)
                snaps = jax_lm(nf_c, nc_c, coil_order=7, sym=True)(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, rq_c, checkpoints=(0, 40))
                eval_map[40] = snaps[40][:4]
            for st, (cxs, cys, czs, curs) in eval_map.items():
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
        res = {
            "n_cases": len(recs),
            "s0_phys_rate": float(np.mean([r["s0"]["phys"] for r in recs])),
            "s0_lk_rate": float(np.mean([r["s0"]["Lk"] for r in recs])),
            "s0_si_rate": float(np.mean([r["s0"]["SI"] for r in recs])),
            "s0_mean": float(np.mean([r["s0"]["score"] for r in recs])),
            "cases": recs,
        }
        if args.with_lm:
            res["s40_phys_rate"] = float(np.mean([r["s40"]["phys"] for r in recs]))
            res["s40_lk_rate"] = float(np.mean([r["s40"]["Lk"] for r in recs]))
            res["s40_mean"] = float(np.mean([r["s40"]["score"] for r in recs]))
    elif sk == "unseen_planarity":
        res = _eval_unseen_planarity_probe(pred_fn, n_shapes=20, tau_sigma3=1.0)
    elif sk == "unseen_port":
        res = _eval_unseen_port_probe(ckpt_p, gen2_p, args.arm, args.m_steps, args.cg_iters, args.k_draw, args.k_keep)
    elif sk == "unseen_bmax":
        res = _eval_unseen_bmax_probe(pred_fn, bmax_cap=2.0)
    elif sk == "finite_beta":
        res = _eval_finite_beta_probe(pred_fn, Path(args.finite_beta_npz))
    elif sk == "tier_b":
        from scripts.eval_learned_regcoil_v11 import eval_tier_b_single_method, load_id_eval_instances
        id_instances = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        tier_b_id = []
        for strat, k_pick in [("loose", 3), ("medium", 3), ("tight", 4)]:
            tier_b_id.extend([x for x in id_instances if x.category == strat][:k_pick])
        tier_b_ood = (
            [x for x in ood_instances if x.category == "qa_qh" and x.source == "desc_builtin"][:2]
            + [x for x in ood_instances if x.category == "qa_qh" and x.source == "quasr"][:2]
            + [x for x in ood_instances if x.category == "unseen_topology"][:2]
            + ([x for x in ood_instances if x.category == "high_order" and x.source == "desc_builtin"][:1] + [x for x in ood_instances if x.category == "high_order" and x.source == "quasr"][:2])[:2]
            + [x for x in ood_instances if x.category == "extreme_geom"][:2]
        )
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
    elif sk == "desc_1000":
        from scripts.run_phase3_id_ood_init_baselines import _summarize_eval_records
        id_instances = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        id_idx_map = {x.instance_id: i for i, x in enumerate(id_instances)}
        ood_idx_map = {x.instance_id: i for i, x in enumerate(ood_instances)}
        all_by_id = {x.instance_id: x for x in (id_instances + ood_instances)}
        killer_ids = [
            "id_tight_000_DgZP2eDLWaMnyoMSYfteXrL",
            "id_tight_001_DFkBNpwtWCrf4mxBXUA5eN2",
            "desc_hsx_qa_qh",
            "desc_ncsx_qa_qh",
            "desc_aries_cs_high_order",
            "quasr_0112731_unseen_topology",
        ]
        recs_d: dict[str, list[dict[str, Any]]] = {"iter_0": [], "iter_400": [], "iter_1000": []}
        for kid in killer_ids:
            inst = all_by_id[kid]
            s_idx = id_idx_map[kid] if kid in id_idx_map else ood_idx_map[kid]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius)
            ev0 = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx0, cy=cy0, cz=cz0, currents=cur0, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
            )
            recs_d["iter_0"].append({
                "instance_id": kid, "supported": True, "strict": ev0["strict"], "physically_valid_strict": ev0["physically_valid_strict"],
                "soft09": ev0["soft09"], "score": ev0["score"], "fe": ev0["max_normalized_field_error"],
                "violations": ev0["violations"], "linking_passed": ev0["linking"]["linking_passed"],
                "physical_gates": ev0["physical_gates"], "init_ms": float(info["init_ms"]), "opt_ms": 0.0,
                "mean_length_over_a": float(ev0["planarity"]["mean_length_over_a"]),
            })
            for maxit in (400, 1000):
                cxf, cyf, czf, curf, oms = rb.run_frozen_desc_coil_opt(eq, cx0, cy0, cz0, cur0, reqs=inst.reqs, maxiter=maxit)
                evf = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cxf, cy=cyf, cz=czf, currents=curf, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym,
                    surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
                )
                recs_d[f"iter_{maxit}"].append({
                    "instance_id": kid, "supported": True, "strict": evf["strict"], "physically_valid_strict": evf["physically_valid_strict"],
                    "soft09": evf["soft09"], "score": evf["score"], "fe": evf["max_normalized_field_error"],
                    "violations": evf["violations"], "linking_passed": evf["linking"]["linking_passed"],
                    "physical_gates": evf["physical_gates"], "init_ms": float(info["init_ms"]), "opt_ms": oms,
                    "mean_length_over_a": float(evf["planarity"]["mean_length_over_a"]),
                })
            r4, r1 = recs_d["iter_400"][-1], recs_d["iter_1000"][-1]
            print(f"  [DESC-1000 {kid:30s}] it0={ev0['score']:.3f}(fe={ev0['max_normalized_field_error']:.4f}) -> it400={r4['score']:.3f}(fe={r4['fe']:.4f}) -> it1000={r1['score']:.3f}(phys={r1['physically_valid_strict']},fe={r1['fe']:.4f},Lk={r1['linking_passed']})", flush=True)
        res = {"killer_ids": killer_ids, "summary": {st: _summarize_eval_records(rs) for st, rs in recs_d.items()}, "records": recs_d}
    elif sk == "vmec_poincare_all":
        from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm
        from scripts.validate_learned_regcoil_novelty import run_full_physics_verification

        ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        pl_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
        ood_by_id = {x.instance_id: (i, x) for i, x in enumerate(ood_insts)}
        w7x = [x for x in pl_insts if x.instance_id == "desc_w7_x_planar_qi"][0]
        jax_lm = rb.make_frozen_jax_lm_optimizer()

        out_vp: dict[str, Any] = {"external_cases": [], "unseen_constraint_s0_cases": [], "multibasin_s0_mb015": []}

        # 1. Geometry-OOD canonical stellarators (Precise QA pure Step-0 + W7-X/NCSX/HSX +LM)
        ext_specs = [
            ("Precise QA (Pure Step-0 ZERO solver)", ood_by_id["desc_precise_qa_qa_qh"][1], 1000 + ood_by_id["desc_precise_qa_qa_qh"][0], 0, None),
            ("W7-X (Helias/QI, +40 LM)", w7x, 42, 40, np.array([0.30, 0.70, 3.5, 0.015])),
            ("NCSX (Compact QA, +40 LM)", ood_by_id["desc_ncsx_qa_qh"][1], 1000 + ood_by_id["desc_ncsx_qa_qh"][0], 40, None),
            ("HSX (QH, +40 LM)", ood_by_id["desc_hsx_qa_qh"][1], 1000 + ood_by_id["desc_hsx_qa_qh"][0], 40, None),
        ]
        def _safe_verify(*vargs, **vkwargs):
            try:
                return run_full_physics_verification(*vargs, **vkwargs), None
            except Exception as exc:
                print(f"  [Physics WARN] {vargs[0]}: {type(exc).__name__}: {exc}", flush=True)
                return None, f"{type(exc).__name__}: {exc}"

        for label, inst, seed_i, lm_st, rq_ov in ext_specs:
            rq = inst.reqs if rq_ov is None else rq_ov
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=seed_i, minor_radius=inst.minor_radius)
            if lm_st > 0:
                xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, inst.nfp, inst.sym)
                cxs, cys, czs, curs, _ = jax_lm(inst.nfp, inst.ncoils, coil_order=7, sym=inst.sym)(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, rq, checkpoints=(0, lm_st))[lm_st]
            else:
                cxs, cys, czs, curs = cx0, cy0, cz0, cur0
            res_v, err_v = _safe_verify(label, inst.r_cos, inst.z_sin, inst.nfp, inst.sym, rq, cxs, cys, czs, curs, run_vmec=True, n_transits=150, need_plot=False)
            summ = res_v[0] if res_v is not None else {"error": err_v}
            out_vp["external_cases"].append({"label": label, "instance_id": inst.instance_id, "lm_steps": lm_st, "init_ms": float(info["init_ms"]), "summary": summ})

        # 2. Strictly ZERO-SHOT UNSEEN CONSTRAINT-OOD solutions (PURE STEP-0, ZERO OUTER SOLVER!)
        # 2a. 3D Outboard Maintenance Port Cylinder on W7-X (QI) & QUASR 0198102 (QA/QH) — exact comb_ok=True probe cases
        port_vp_specs = [
            ("desc_w7_x_planar_qi", w7x, 4000),
            ("quasr_0198102_qa_qh", ood_by_id["quasr_0198102_qa_qh"][1], 4006),
        ]
        for p_id, inst, seed_p in port_vp_specs:
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=True), check_orientation=False, ensure_nested=False)
            a_val = abs(float(np.asarray(eq.compute("a")["a"])))
            R0 = abs(float(inst.r_cos[0, (inst.r_cos.shape[1] - 1) // 2]))
            phi_port = 0.5 * math.pi / (float(inst.nfp) * float(inst.ncoils))
            port_r0 = R0 + 0.8 * a_val
            port_rad = 0.40
            port_fn = ca.make_unseen_port_cylinder_con_fn(port_r0 / R0, 0.0, phi_port, port_radius_a=port_rad)
            pred_p, _ = make_ca_agla_predictor(ckpt_p, gen2_p, arm=args.arm, m_steps=args.m_steps, cg_iters=args.cg_iters, k_draw=args.k_draw, k_keep=args.k_keep, tighten_loose_reqs=False, extra_con_fn=port_fn)
            rq = np.asarray(inst.reqs, dtype=np.float64).copy(); rq[3] = max(rq[3], 0.025)
            (cxp, cyp, czp, curp), info_p = pred_p(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=seed_p, minor_radius=a_val)
            pts, _, _, _ = rb.eval_fourier_coils(cxp, cyp, czp, n_pts=128)
            orig = np.array([port_r0 * math.cos(phi_port), port_r0 * math.sin(phi_port), 0.0])
            dir_v = np.array([math.cos(phi_port), math.sin(phi_port), 0.0])
            rel = pts - orig[None, None, :]
            s_pr = np.maximum(np.sum(rel * dir_v[None, None, :], axis=-1), 0.0)
            min_port_d = float(np.min(np.linalg.norm(pts - (orig[None, None, :] + s_pr[:, :, None] * dir_v[None, None, :]), axis=-1)) / a_val)
            res_p, err_p = _safe_verify(f"ZeroShot-Port-{p_id}", inst.r_cos, inst.z_sin, inst.nfp, True, rq, cxp, cyp, czp, curp, run_vmec=True, n_transits=150, need_plot=False)
            summ_p = res_p[0] if res_p is not None else {"error": err_p}
            out_vp["unseen_constraint_s0_cases"].append({"constraint": "3D_outboard_port", "instance_id": p_id, "min_port_d_a": min_port_d, "port_cap_a": port_rad, "init_ms": float(info_p["init_ms"]), "summary": summ_p})

        # 2b. Zero-Shot Quasi-Planar (sigma_3/a <= 1.0) on Precise QA & W7-X (PURE STEP-0!)
        plan_fn = ca.make_unseen_planarity_con_fn(tau_sigma3=1.0)
        pred_pl, _ = make_ca_agla_predictor(ckpt_p, gen2_p, arm=args.arm, m_steps=args.m_steps, cg_iters=args.cg_iters, k_draw=args.k_draw, k_keep=args.k_keep, tighten_loose_reqs=False, extra_con_fn=plan_fn)
        for p_lbl, inst, seed_pl in [("QuasiPlanar-W7X", w7x, 3000), ("QuasiPlanar-PreciseQA", ood_by_id["desc_precise_qa_qa_qh"][1], 3012)]:
            rq = np.asarray(inst.reqs, dtype=np.float64).copy(); rq[3] = max(rq[3], 0.025)
            (cxpl, cypl, czpl, curpl), info_pl = pred_pl(inst.r_cos, inst.z_sin, rq, inst.nfp, inst.ncoils, seed=seed_pl, minor_radius=inst.minor_radius)
            res_pl, err_pl = _safe_verify(p_lbl, inst.r_cos, inst.z_sin, inst.nfp, True, rq, cxpl, cypl, czpl, curpl, run_vmec=True, n_transits=150, need_plot=False)
            summ_pl = res_pl[0] if res_pl is not None else {"error": err_pl}
            out_vp["unseen_constraint_s0_cases"].append({"constraint": "planarity_sigma3_le_1.0", "instance_id": inst.instance_id, "label": p_lbl, "init_ms": float(info_pl["init_ms"]), "summary": summ_pl})

        # 3. Unseen Holdout QI mb_015: 2 distinct Step-0 ZERO-SOLVER basins!
        mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
        mb_idx = json.loads(str(mb_d["__index_json__"]))
        rec15 = mb_idx[15]
        p15 = f"mb_{rec15['idx']:03d}"
        rc15, zs15 = np.array(mb_d[f"{p15}_r_cos"], np.float64), np.array(mb_d[f"{p15}_z_sin"], np.float64)
        rq15 = np.array(mb_d[f"{p15}_reqs"], np.float64)
        nf15, nc15, a15 = int(rec15["nfp"]), int(rec15["ncoils"]), float(rec15["minor_radius"])
        coils_16, _ = samp_fn(rc15, zs15, rq15, nf15, nc15, K=16, seed=9015, minor_radius=a15, k_draw_override=32)
        eq15 = Equilibrium(surface=rb.build_desc_surface(rc15, zs15, nfp=nf15, sym=True), check_orientation=False, ensure_nested=False)
        ax15 = rb.extract_magnetic_axis_xyz(eq15)
        valid_pool = []
        for k_i, (cxk, cyk, czk, curk) in enumerate(coils_16):
            evk = rb.evaluate_coilset_desc_full(eq=eq15, cx=cxk, cy=cyk, cz=czk, currents=curk, reqs=rq15, nfp=nf15, sym=True, surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True, axis_curve=ax15, r_cos=rc15, z_sin=zs15)
            if evk["physically_valid_strict"]:
                ptsk, _, _, _ = rb.eval_fourier_coils(cxk, cyk, czk, n_pts=96)
                valid_pool.append((k_i, evk, (cxk, cyk, czk, curk), ptsk))
        pairs_sorted = []
        for i in range(len(valid_pool)):
            for j in range(i + 1, len(valid_pool)):
                d_ij = float(rb.coilset_chamfer_distance(valid_pool[i][3], valid_pool[j][3], nfp=nf15, sym=True, minor_radius=a15, n_arclength_pts=96))
                pairs_sorted.append((d_ij, i, j))
        pairs_sorted.sort(key=lambda t: t[0], reverse=True)
        best_dist = pairs_sorted[0][0] if pairs_sorted else 0.0
        verified_cache: dict[int, tuple[dict[str, Any] | None, str | None]] = {}
        out_vp["mb015_skipped_poincare_errors"] = []
        chosen_pair = None
        for d_ij, ii, jj in pairs_sorted[:8]:
            ok_both = True
            for idx_p in (ii, jj):
                if idx_p not in verified_cache:
                    cxk, cyk, czk, curk = valid_pool[idx_p][2]
                    res_b, err_b = _safe_verify(f"mb_015_k{valid_pool[idx_p][0]}", rc15, zs15, nf15, True, rq15, cxk, cyk, czk, curk, run_vmec=True, n_transits=150, need_plot=False)
                    verified_cache[idx_p] = (res_b[0] if res_b is not None else None, err_b)
                    if err_b is not None:
                        out_vp["mb015_skipped_poincare_errors"].append({"sample_idx": int(valid_pool[idx_p][0]), "error": err_b})
                if verified_cache[idx_p][0] is None:
                    ok_both = False
            if ok_both:
                chosen_pair = (d_ij, ii, jj)
                break
        if chosen_pair is not None:
            d_ij, ii, jj = chosen_pair
            for b_tag, idx_p in [("Basin A (s0 ZERO solver)", ii), ("Basin B (s0 ZERO solver)", jj)]:
                out_vp["multibasin_s0_mb015"].append({"tag": b_tag, "sample_idx": int(valid_pool[idx_p][0]), "pair_chamfer_over_a": float(d_ij), "summary": verified_cache[idx_p][0]})
        out_vp["mb015_n_valid_s0"] = len(valid_pool)
        out_vp["mb015_max_pair_chamfer_over_a"] = float(best_dist)
        out_vp["mb015_verified_pair_chamfer_over_a"] = float(chosen_pair[0]) if chosen_pair is not None else 0.0
        res = out_vp
    else:
        raise ValueError(f"Unknown single_suite={sk}")

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"  [DONE {args.tag}:{sk}] -> {out_p}", flush=True)
    return 0


def eval_orchestrator(args) -> int:
    if args.single_suite:
        return eval_single_suite(args)
    t0 = time.time()
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    parts: dict[str, Any] = {}
    pending = []
    for sk in suites:
        sp = out_p.parent / f"{args.tag}_{sk}.json"
        if args.resume and sp.exists() and sp.stat().st_size > 64:
            print(f"  [RESUME] Reusing {sp}", flush=True)
            parts[sk] = json.loads(sp.read_text(encoding="utf-8"))
            continue
        cmd = [
            sys.executable, "-u", str(Path(__file__).resolve()),
            "--mode", args.mode, "--arm", args.arm, "--tag", args.tag,
            "--gen2-ckpt", str(args.gen2_ckpt), "--finite-beta-npz", str(args.finite_beta_npz),
            "--m-steps", str(args.m_steps), "--cg-iters", str(args.cg_iters),
            "--k-draw", str(args.k_draw), "--k-keep", str(args.k_keep), "--temp-z0", str(args.temp_z0),
            "--single-suite", sk, "--out", str(sp), "--desc-maxiter", str(args.desc_maxiter),
        ]
        if args.ckpt:
            cmd.extend(["--ckpt", str(args.ckpt)])
        if args.with_lm:
            cmd.append("--with-lm")
        if args.with_desc:
            cmd.append("--with-desc")
        pending.append((sk, sp, cmd))

    max_par = max(1, int(args.max_parallel))
    sub_env = os.environ.copy()
    sub_env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    active: list[tuple[str, Path, subprocess.Popen]] = []
    queue = list(pending)
    while queue or active:
        while queue and len(active) < max_par:
            sk, sp, cmd = queue.pop(0)
            p = subprocess.Popen(cmd, env=sub_env)
            active.append((sk, sp, p))
        time.sleep(1.0)
        still = []
        for sk, sp, p in active:
            rc = p.poll()
            if rc is None:
                still.append((sk, sp, p))
            else:
                if rc != 0:
                    raise RuntimeError(f"Subprocess {args.tag}:{sk} failed with rc={rc}")
                parts[sk] = json.loads(sp.read_text(encoding="utf-8"))
        active = still

    # Aggregate OOD-64 & Envelope-36 if all shards present
    agg: dict[str, Any] = {"tag": args.tag, "arm": args.arm, "m_steps": args.m_steps, "k_draw": args.k_draw, "k_keep": args.k_keep, "elapsed_s": time.time() - t0, "parts": parts}
    if all(f"ood_q{i}" in parts for i in range(4)):
        recs = [r for i in range(4) for r in parts[f"ood_q{i}"]["records"]]
        by_cat: dict[str, Any] = {}
        for cat in sorted(set(r["category"] for r in recs)):
            cr = [r for r in recs if r["category"] == cat]
            by_cat[cat] = {"n": len(cr), "strict": float(np.mean([r["strict"] for r in cr])), "phys": float(np.mean([r["phys"] for r in cr])), "mean": float(np.mean([r["score"] for r in cr])), "lk": float(np.mean([r["Lk"] for r in cr]))}
        agg["ood_64"] = {
            "n": len(recs), "strict": float(np.mean([r["strict"] for r in recs])),
            "phys": float(np.mean([r["phys"] for r in recs])), "mean": float(np.mean([r["score"] for r in recs])),
            "fe_med": float(np.median([r["fe"] for r in recs])),
            "cc_ok": float(np.mean([r.get("cc_ok", False) for r in recs])),
            "cp_ok": float(np.mean([r.get("cp_ok", False) for r in recs])),
            "cv_ok": float(np.mean([r.get("cv_ok", False) for r in recs])),
            "fe_ok": float(np.mean([r.get("fe_ok", False) for r in recs])),
            "lk": float(np.mean([r["Lk"] for r in recs])),
            "si": float(np.mean([r["SI"] for r in recs])), "ms_med": float(np.median([r["ms"] for r in recs])),
            "by_cat": by_cat,
        }
    if "envelope_q0" in parts and "envelope_q1" in parts:
        cases = parts["envelope_q0"]["cases"] + parts["envelope_q1"]["cases"]
        env_d = {
            "n_cases": len(cases),
            "s0_phys_rate": float(np.mean([c["s0"]["phys"] for c in cases])),
            "s0_lk_rate": float(np.mean([c["s0"]["Lk"] for c in cases])),
            "s0_si_rate": float(np.mean([c["s0"]["SI"] for c in cases])),
            "s0_mean": float(np.mean([c["s0"]["score"] for c in cases])),
            "cases": cases,
        }
        if all("s40" in c for c in cases):
            env_d["s40_phys_rate"] = float(np.mean([c["s40"]["phys"] for c in cases]))
            env_d["s40_lk_rate"] = float(np.mean([c["s40"]["Lk"] for c in cases]))
            env_d["s40_mean"] = float(np.mean([c["s40"]["score"] for c in cases]))
        agg["envelope_36"] = env_d
    if all(f"ood_tier_a_q{i}" in parts for i in range(4)):
        ta_ov = {}
        for st in ("step_0", "step_5", "step_15", "step_40"):
            n_tot = sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4))
            ta_ov[st] = {
                "strict": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["strict"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot),
                "mean_score": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["mean_score"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot),
                "physically_valid_strict": float(sum(parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["physically_valid_strict"] * parts[f"ood_tier_a_q{i}"]["by_step"][st]["overall"]["n"] for i in range(4)) / n_tot) if parts["ood_tier_a_q0"]["by_step"][st]["overall"]["physically_valid_strict"] is not None else None,
            }
        agg["ood_tier_a_overall"] = ta_ov

    out_p.write_text(json.dumps(agg, indent=2), encoding="utf-8")
    print(f"[EVAL DONE {args.tag}] ({agg['elapsed_s']:.1f}s) -> {out_p}", flush=True)
    if "ood_64" in agg:
        o = agg["ood_64"]
        print(f"  OOD-64 s0: phys={o['phys']:.3f} str={o['strict']:.3f} mean={o['mean']:.3f} cc={o['cc_ok']:.3f} cp={o['cp_ok']:.3f} cv={o['cv_ok']:.3f} fe={o['fe_ok']:.3f} fe_med={o['fe_med']:.4f} Lk={o['lk']:.3f} SI={o['si']:.3f} ({o['ms_med']:.1f} ms)", flush=True)
    if "id_60" in parts:
        i0 = parts["id_60"]
        print(f"  ID-60  s0: phys={i0['phys']:.3f} str={i0['strict']:.3f} mean={i0['mean']:.3f} cc={i0['cc_ok']:.3f} cp={i0['cp_ok']:.3f} cv={i0['cv_ok']:.3f} fe={i0['fe_ok']:.3f} fe_med={i0['fe_med']:.4f} Lk={i0['lk']:.3f} SI={i0['si']:.3f} ({i0['ms_med']:.1f} ms)", flush=True)
    if "envelope_36" in agg:
        e = agg["envelope_36"]
        print(f"  ENV-36 s0: phys={e['s0_phys_rate']:.3f} mean={e['s0_mean']:.3f} Lk={e['s0_lk_rate']:.3f} SI={e['s0_si_rate']:.3f}", flush=True)
    if "unseen_planarity" in parts:
        up = parts["unseen_planarity"]
        print(f"  UNSEEN PLANARITY: comb={up['comb_ok_rate']:.3f} phys={up['phys_rate']:.3f} med_dperp={up['median_dperp']:.3f}a sig3={up['mean_sig3']:.3f}a fe={up['med_fe']:.4f}", flush=True)
    if "finite_beta" in parts and "med_fe_beta_max" in parts["finite_beta"]:
        fb = parts["finite_beta"]
        print(f"  FINITE-BETA PDE-OOD: fe_beta_max={fb['med_fe_beta_max']:.4f} (vs vac_on_beta={fb['med_fe_vac_on_beta']:.4f}) Lk={fb['lk_rate']:.3f}", flush=True)
    return 0


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["build_finite_beta_probe", "train", "eval_arm"], required=True)
    ap.add_argument("--gen2-ckpt", default=str(paths.CHECKPOINTS_DIR / "fm_gen2_phys_align.pkl"))
    ap.add_argument("--stage1-v25-ckpt", default="")
    ap.add_argument("--joint-dataset", default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    ap.add_argument("--sidecar", default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    ap.add_argument("--ood-gen2-npz", default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert_gen2frame.npz"))
    ap.add_argument("--finite-beta-npz", default=str(paths.DATA_CACHE_DIR / "finite_beta_probe.pkl"))
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-ckpt", default=str(paths.CHECKPOINTS_DIR / "ca_agla_v3_gk.pkl"))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--arm", choices=["ca_agla", "arm_n0", "arm_c1", "arm_c2", "stage1_only"], default="ca_agla")
    ap.add_argument("--tag", default="ca_agla_v3")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--microbatches", type=int, default=4)
    ap.add_argument("--ood-frac", type=float, default=0.38)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--m-train", type=int, default=16)
    ap.add_argument("--m-steps", type=int, default=24)
    ap.add_argument("--cg-iters", type=int, default=4)
    ap.add_argument("--k-draw", type=int, default=1)
    ap.add_argument("--k-keep", type=int, default=1)
    ap.add_argument("--temp-z0", type=float, default=1.0)
    ap.add_argument("--w-sup-fe", type=float, default=24.0)
    ap.add_argument("--w-sup-con", type=float, default=50.0)
    ap.add_argument("--mu-prox", type=float, default=0.015)
    ap.add_argument("--bn-prob", type=float, default=0.50)
    ap.add_argument("--meta-mode", choices=["full", "base_only", "multi_v35"], default="full")
    ap.add_argument("--p-con-v35", action="store_true")
    ap.add_argument("--p-con-v35-diag", action="store_true")
    ap.add_argument("--exact-l1-con", type=float, default=0.0)
    ap.add_argument("--n-inner-al", type=int, default=4)
    ap.add_argument("--rho-init", type=float, default=8.0)
    ap.add_argument("--rho-max", type=float, default=64.0)
    ap.add_argument("--lam-max", type=float, default=40.0)
    ap.add_argument("--cap-con", type=float, default=60.0)
    ap.add_argument("--bptt-window", type=int, default=2)
    ap.add_argument("--analytic-only", action="store_true")
    ap.add_argument("--use-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    ap.add_argument("--max-wall-s", type=int, default=0)
    ap.add_argument("--suites", default="id_60,ood_q0,ood_q1,ood_q2,ood_q3,envelope_q0,envelope_q1,unseen_planarity,finite_beta")
    ap.add_argument("--single-suite", default="")
    ap.add_argument("--max-parallel", type=int, default=2)
    ap.add_argument("--with-lm", action="store_true")
    ap.add_argument("--with-desc", action="store_true")
    ap.add_argument("--desc-maxiter", type=int, default=400)
    ap.add_argument("--con-rank-weight", type=float, default=1.0)
    ap.add_argument("--enforce-topo-guard", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--out", default=str(paths.ARTIFACTS_DIR / "eval_runs" / "ca_agla_v3_eval.json"))
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    # Initialize JAX GPU backend (and true float64 for classical Gatekeeper arms) BEFORE any DESC import!
    try:
        import jax
        if args.arm in ("arm_c1", "arm_c2"):
            jax.config.update("jax_enable_x64", True)
        _ = jax.devices()
    except Exception:
        pass
    if args.mode == "build_finite_beta_probe":
        return build_finite_beta_probe(args)
    if args.mode == "train":
        return train_ca_agla(args)
    if args.mode == "eval_arm":
        return eval_orchestrator(args)
    raise ValueError(f"Unknown mode={args.mode}")


if __name__ == "__main__":
    raise SystemExit(main())
