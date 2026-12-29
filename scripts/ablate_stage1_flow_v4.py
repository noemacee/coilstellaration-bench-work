#!/usr/bin/env python3
"""Controlled 4-Arm Stage-1 Flow Value Ablation for CA-AGLA v4.

Directly tests whether the 36M Stage-1 Flow Matching prior adds real scientific/engineering
value over Zero Stage-1 or a Matched Deterministic 1-Pass 3D Surface-Cloud Stage-1, and
whether un-distilled 6-Heun Flow recovers true disjoint-basin topological barrier crossing.

Arms (all share identical 1.75M CA-AGLA v4-GRU Stage-2, 5k steps, ALLOWED constraints only):
  - Probe 0: Frozen ca_agla_v4.npz with z0=0 + swept low-mode Gaussian jitter sigma
  - Arm A (`zero`):       0 Stage-1 params (`x0 = Pi_bore(base_loc + sigma*eps)`, mu_prox=0)
  - Arm B (`det_1pass`):  ~8M 1-pass deterministic 3D Surface-Cloud Stage-1 (pure physics loss,
                          ZERO MSE mode-averaging, ZERO Flow Matching)
  - Arm C (`agla_v25`):   36M 3-NFE distilled Flow (`ca_agla_v4_gru_5k.npz` / `ca_agla_v4.npz`)
  - Arm D (`gen2_heun6`): 20.5M un-distilled 6-Heun Flow (`fm_gen2_phys_align.pkl`)

Modes:
  --mode train_det_s1 : Train Arm B's 1-pass deterministic physics-trained 3D cloud Stage-1
  --mode train_s2_arm : Train 1.75M v4-GRU Stage-2 (5k steps) on any Stage-1 type
  --mode eval_cood    : Frozen Constraint-OOD-Bench v1.0 (K=1/16) + x0 & x_final feas_chamfer
  --mode eval_homotopy: Centered-Port Homotopy Barrier-Crossing Probe (n=8: 4 G-ID + 4 G-OOD)
  --mode eval_geom    : Frozen Geometry-OOD v1.1 (ID-60, OOD-64 q0..3, Holdout-30)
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

paths.ensure_lib_on_path()

from eval import research_bench as rb
from lib import agla_infer as ai
from lib import amp_flow as af
from lib import ca_agla as ca
from lib import ca_agla_v4 as v4
from lib import surface_cloud_fm as scfm


def default_det_1pass_config() -> dict[str, Any]:
    """Compact (~8M param) 1-pass deterministic 3D Surface-Cloud backbone (same scfm layers)."""
    return {
        "d_surf": 256,
        "l_surf": 3,
        "n_slices": 32,
        "h_surf": 8,
        "d_coil": 256,
        "l_coil": 4,
        "h_coil": 8,
        "mlp_mult": 2.5,
        "ada_rank": 64,
        "nc_max": scfm.NC_MAX,
        "n_surf": scfm.N_SURF,
        "d_surf_in": scfm.D_SURF,
        "d_coil_ctx": scfm.D_COIL_CTX,
        "d_glob": scfm.D_GLOB,
        "latent_dim": scfm.LATENT_DIM,
        "residual_base": True,
        "use_bf16": False,
    }


# =============================================================================
# 1. Exact Geometric Homotopy Barrier-Crossing Certificate (Pure NumPy!)
# =============================================================================

def _min_dist_curves_to_port_ray_np(
    pts_u: np.ndarray, port_orig: np.ndarray, port_dir: np.ndarray, nfp: int, sym: bool = True
) -> float:
    """Exact minimum 3D Euclidean distance (meters) from full-torus coils to cylindrical port ray."""
    pts_all = rb.expand_stellarator_symmetry(pts_u, nfp=int(nfp), sym=bool(sym))  # (N_all, P, 3)
    rel = pts_all - port_orig[None, None, :]
    proj = np.maximum(np.sum(rel * port_dir[None, None, :], axis=-1), 0.0)
    perp = rel - proj[:, :, None] * port_dir[None, None, :]
    return float(np.min(np.linalg.norm(perp, axis=-1)))


def _align_coil_curves_to_ref_np(pts_a: np.ndarray, pts_b: np.ndarray) -> np.ndarray:
    """Align each coil in `pts_b` (NC, P, 3) to `pts_a` over circular poloidal shift + reversal."""
    nc, n_p, _ = pts_a.shape
    out = np.empty_like(pts_b)
    for c in range(nc):
        a_c = pts_a[c]
        best_d2 = float("inf")
        best_curve = pts_b[c]
        for rev in (False, True):
            cand = pts_b[c][::-1] if rev else pts_b[c]
            # Fast FFT cross-correlation to find exact L2-optimal circular shift
            a_fft = np.fft.rfft(a_c, axis=0)
            b_fft = np.fft.rfft(cand, axis=0)
            corr = np.fft.irfft(np.sum(np.conj(a_fft) * b_fft, axis=-1), n=n_p)
            sh = int(np.argmax(corr))
            rolled = np.roll(cand, -sh, axis=0)
            d2 = float(np.mean(np.sum((a_c - rolled) ** 2, axis=-1)))
            if d2 < best_d2:
                best_d2 = d2
                best_curve = rolled
        out[c] = best_curve
    return out


def check_port_homotopy_pair_np(
    pts_a: np.ndarray,
    pts_b: np.ndarray,
    port_orig: np.ndarray,
    port_dir: np.ndarray,
    port_radius_m: float,
    nfp: int,
    sym: bool = True,
    pierce_frac: float = 0.85,
) -> dict[str, Any]:
    """Test whether two port-clearing coilsets sit in disconnected homotopy basins across a 3D port.

    Aligns `pts_b` to `pts_a` over circular poloidal shift + reversal, then checks 5 interior points
    along the straight-line homotopy `(1 - t) * pts_a + t * pts_b_aligned` for `t in {0.20, 0.35, 0.50, 0.65, 0.80}`.
    If `d_port(A) >= r` AND `d_port(B) >= r` AND `d_min_seg < pierce_frac * r`, then A and B
    cannot be connected by a straight-line homotopy without piercing the keep-out port!
    """
    d_a = _min_dist_curves_to_port_ray_np(pts_a, port_orig, port_dir, nfp=nfp, sym=sym)
    d_b = _min_dist_curves_to_port_ray_np(pts_b, port_orig, port_dir, nfp=nfp, sym=sym)
    pts_b_al = _align_coil_curves_to_ref_np(pts_a, pts_b)
    pts_mid = 0.5 * (pts_a + pts_b_al)
    d_mid = _min_dist_curves_to_port_ray_np(pts_mid, port_orig, port_dir, nfp=nfp, sym=sym)
    # Also test 5 interior points along t in {0.2, 0.35, 0.5, 0.65, 0.8} to capture off-center crossings
    d_min_seg = min(
        _min_dist_curves_to_port_ray_np((1.0 - t) * pts_a + t * pts_b_al, port_orig, port_dir, nfp=nfp, sym=sym)
        for t in (0.20, 0.35, 0.50, 0.65, 0.80)
    )
    both_clear = bool(d_a >= port_radius_m - 1e-6 and d_b >= port_radius_m - 1e-6)
    mid_pierces = bool(d_min_seg < pierce_frac * port_radius_m)
    return {
        "d_a_m": d_a,
        "d_b_m": d_b,
        "d_mid_m": d_mid,
        "d_min_seg_m": d_min_seg,
        "port_radius_m": float(port_radius_m),
        "both_clear": both_clear,
        "barrier_crossed": bool(both_clear and mid_pierces),
    }


# =============================================================================
# 2. Mode 1: Train Arm B's Matched Deterministic 1-Pass 3D Surface-Cloud Stage-1
# =============================================================================

def train_det_1pass_s1(args) -> int:
    """Train Arm B's matched deterministic 1-pass 3D Surface-Cloud Stage-1 with PURE PHYSICS LOSS."""
    import jax
    import jax.numpy as jnp
    import optax

    from scripts.train_agla_flow import _load_agla_data
    from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax

    t0 = time.time()
    ref_ck = ai.load_checkpoint(args.ref_v25_ckpt)
    mode_mean = jnp.asarray(ref_ck["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ref_ck["mode_std"], jnp.float32)

    cfg_det = default_det_1pass_config()
    cfg_det["use_bf16"] = bool(args.use_bf16)
    params = scfm.init_fm_params(jax.random.PRNGKey(args.seed + 101), cfg_det)
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), params)
    print(f"[Arm B Det-1Pass S1] Fresh init: {scfm.count_params(params):,} params (pure physics loss, ZERO MSE, ZERO Flow)", flush=True)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    cfg_phys = v4.default_ca_agla_v4_config(use_gru=True)
    eng = ca.make_ca_physics_engine(p_bs=64, p_geom=48, cfg=cfg_phys, dtype_str="float32")
    n_ze_loss, n_th_loss = 28, 20

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(250, args.steps // 10), args.steps, args.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def _mb_loss(p_in, r_idx, o_idx, sk):
        k_req, k_tb, k_jit = jax.random.split(sk, 3)
        br = data["bdy_all"][r_idx]
        sf = jnp.concatenate([data["surf_feats_u"][br], data["o_sf"][o_idx]], axis=0)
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
        r_req = r_req_raw.at[:, 3].set(jnp.clip(r_req_raw[:, 3] * jax.random.uniform(k_req, (r_idx.shape[0],), minval=0.80, maxval=1.00), 0.006, 0.25))
        o_req = data["o_reqs"][o_idx]
        ktb1, ktb2 = jax.random.split(k_tb, 2)
        tb_mask = jax.random.uniform(ktb1, (o_idx.shape[0],)) < 0.15
        tb_cp = jax.random.uniform(ktb2, (o_idx.shape[0],), minval=1.35, maxval=2.00)
        o_req = o_req.at[:, 1].set(jnp.where(tb_mask, jnp.maximum(o_req[:, 1], tb_cp), o_req[:, 1]))
        reqs_b = jnp.concatenate([r_req, o_req], axis=0)

        B = sf.shape[0]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)

        # Deterministic 1-pass forward (ZERO noise, ZERO ODE, ZERO MSE!)
        x_raw = v4.run_stage1_det_1pass_jax(p_in, sf, sze, ctx_c, phi, msk, nfp, glob_b, cfg_det)
        x_pred = jax.vmap(ca.project_inboard_bore_jax, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0))(
            x_raw, base_b, mode_mean, mode_std, ctx_c, axc, msk, nfp, a_b, reqs_b[:, 0], reqs_b[:, 1]
        )

        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0)
        u_th = jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)

        def _make_surf(rc_i, zs_i, nf_i, uz, ut):
            th_s = (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss))
            ze_s = (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss)))
            xyz_s, nrm_s, da_s, _ = af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_s, ze_s)
            return xyz_s, nrm_s, da_s

        s_xyz, s_nrm, s_da = jax.vmap(_make_surf)(brc, bzs, nfp, u_ze, u_th)
        bn_z = jnp.zeros((B, n_ze_loss * n_th_loss), jnp.float32)

        def _eval_one(xp_i, b_i, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn_i, a_i, rq_i):
            cs = ca.make_default_con_spec_jax(rq_i, n_coils_pad=scfm.NC_MAX, dtype=jnp.float32)
            sup = eng["eval_supervision"](xp_i, b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn_i, a_i, rq_i[3], cs)
            mf = mk_i.astype(jnp.float32)[:, None]
            # Mild spectral/magnitude anchor to prevent runaway harmonics at step 0
            l_reg = jnp.float32(0.015) * jnp.sum((xp_i ** 2) * mf) / (jnp.maximum(jnp.sum(mf), 1.0) * float(scfm.LATENT_DIM))
            return sup["j_sup"] + l_reg, (sup["fe_max"], sup["c_max"], sup["j_raw"])

        lt, (fe_b, cm_b, jr_b) = jax.vmap(_eval_one)(x_pred, base_b, axc, phi, msk, nfp, s_xyz, s_nrm, s_da, bn_z, a_b, reqs_b)
        return jnp.mean(lt), {"loss": jnp.mean(lt), "fe": jnp.mean(fe_b), "c_max": jnp.mean(cm_b), "feas": jnp.mean((jr_b <= 1e-6).astype(jnp.float32))}

    @jax.jit
    def _step(p_in, p_em, st, r_idx, o_idx, sk):
        (lv, met), gr = jax.value_and_grad(_mb_loss, has_aux=True)(p_in, r_idx, o_idx, sk)
        gr = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), gr)
        ups, st = opt.update(gr, st, p_in)
        p_out = optax.apply_updates(p_in, ups)
        p_em_out = jax.tree_util.tree_map(lambda e, p: 0.997 * e + 0.003 * p, p_em, p_out)
        return p_out, p_em_out, st, met

    n_o = int(round(args.batch_size * float(args.ood_frac)))
    n_r = args.batch_size - n_o
    rng = np.random.default_rng(args.seed + 13)
    key = jax.random.PRNGKey(args.seed + 29)
    hist_l, hist_fe, hist_cm, hist_fs = [], [], [], []
    for step in range(1, args.steps + 1):
        n_t = int(round(n_r * 0.65))
        n_reg = n_r - n_t
        n_qr = int(round(n_reg * 0.32))
        r_idx = jnp.asarray(np.concatenate([
            rng.choice(data["tight_tr"], n_t, replace=False),
            rng.choice(data["cs_tr"], n_reg - n_qr, replace=False),
            rng.choice(data["q_tr"], n_qr, replace=False, p=data["q_probs"]),
        ]), dtype=jnp.int32)
        o_idx = jnp.asarray(rng.choice(data["o_n"], n_o, replace=False, p=data["o_probs"]), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        params, p_ema, opt_state, met = _step(params, p_ema, opt_state, r_idx, o_idx, sk)
        hist_l.append(float(met["loss"])); hist_fe.append(float(met["fe"]))
        hist_cm.append(float(met["c_max"])); hist_fs.append(float(met["feas"]))
        if step == 1 or step % 250 == 0 or step == args.steps:
            k_a = min(len(hist_l), 250)
            print(f"  [Det-S1] step {step:4d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | loss={np.mean(hist_l[-k_a:]):.2f} fe={np.mean(hist_fe[-k_a:]):.4f} c_max={np.mean(hist_cm[-k_a:]):.3f} feas={100*np.mean(hist_fs[-k_a:]):.1f}% | {(time.time()-t0)/60:.1f}m", flush=True)

    out_p = Path(args.out_ckpt)
    info = ai.save_safe_checkpoint({
        "model_version": "det_1pass_s1",
        "stage1_type": "det_1pass",
        "cfg_stage1": cfg_det,
        "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema),
        "mode_mean": np.asarray(mode_mean, dtype=np.float32),
        "mode_std": np.asarray(mode_std, dtype=np.float32),
    }, out_p)
    print(f"[Arm B Det-S1 DONE] Saved {out_p} ({info['size_bytes']/1048576:.2f} MiB, sha256={info['sha256'][:16]}...) in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0


# =============================================================================
# 3. Mode 2: Train Identical 1.75M v4-GRU Stage-2 (5k steps) on Any Stage-1 Arm
# =============================================================================

def train_s2_arm(args) -> int:
    """Train identical 1.75M CA-AGLA v4-GRU Stage-2 on top of Stage-1 type {zero, det_1pass, gen2_heun6}."""
    import jax
    import jax.numpy as jnp
    import optax

    from scripts.train_agla_flow import _load_agla_data
    from scripts.train_ca_agla import _sample_meta_con_spec_jax
    from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax

    t0 = time.time()
    s1_type = str(args.stage1_type)
    ref_ck = ai.load_checkpoint(args.ref_v25_ckpt)
    mode_mean = jnp.asarray(ref_ck["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ref_ck["mode_std"], jnp.float32)
    low_k_mask_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)

    if s1_type == "zero":
        p_s1, cfg_s1 = None, {}
        n_s1_params = 0
    elif s1_type == "det_1pass":
        det_ck = ai.load_checkpoint(args.stage1_ckpt)
        cfg_s1 = dict(det_ck["cfg_stage1"]); cfg_s1["use_bf16"] = False
        p_s1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), det_ck["params_stage1"])
        n_s1_params = scfm.count_params(p_s1)
    elif s1_type == "gen2_heun6":
        g2_ck = ai.load_checkpoint(args.stage1_ckpt)
        cfg_s1 = dict(g2_ck["cfg"]); cfg_s1["use_bf16"] = False; cfg_s1["n_heun_stage1"] = 6
        p_s1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2_ck["params_ema"])
        mode_mean = jnp.asarray(g2_ck["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(g2_ck["mode_std"], jnp.float32)
        n_s1_params = scfm.count_params(p_s1)
    else:
        raise ValueError(f"Unsupported stage1_type={s1_type!r}")

    cfg = v4.default_ca_agla_v4_config(use_gru=True)
    cfg["stage1_type"] = s1_type
    cfg["mu_prox"] = 0.0 if s1_type == "zero" else float(args.mu_prox)
    cfg["use_bf16"] = bool(args.use_bf16)
    p_v4 = v4.init_ca_agla_v4_params(jax.random.PRNGKey(args.seed + 400), cfg)
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_v4)
    print(f"[Arm {s1_type}] S1={n_s1_params:,} params, S2={scfm.count_params(p_v4):,} params | mu_prox={cfg['mu_prox']} jitter_max={args.train_jitter_max}", flush=True)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    prox_w_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)[None, None, :]

    eng = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = v4.make_ca_agla_v4_step_fn(eng, cfg)
    step_once_ckpt = jax.checkpoint(step_once, static_argnums=(20,))
    eval_sup_ckpt = jax.checkpoint(eng["eval_supervision"])

    m_train, w_bptt = int(cfg["m_train"]), int(cfg["bptt_window"])
    max_prefix = m_train - w_bptt
    n_ze_roll, n_th_roll, n_ze_loss, n_th_loss = 24, 16, 36, 24
    th_16 = jnp.arange(n_th_roll, dtype=jnp.float32) * (2.0 * math.pi / float(n_th_roll))
    mu_prox = jnp.float32(cfg["mu_prox"])
    bn_prob = float(args.bn_prob)
    j_max = float(args.train_jitter_max)

    def _interp_sf_ze(sf_256):
        sf_3d = sf_256.reshape(16, 16, -1)
        pos = jnp.clip((jnp.arange(n_ze_roll, dtype=jnp.float32) + 0.5) * (16.0 / float(n_ze_roll)) - 0.5, 0.0, 15.0)
        i0 = jnp.floor(pos).astype(jnp.int32)
        i1 = jnp.minimum(i0 + 1, 15)
        w = (pos - i0.astype(jnp.float32))[:, None, None]
        return ((1.0 - w) * sf_3d[i0] + w * sf_3d[i1]).reshape(n_ze_roll * 16, -1)

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(250, max(50, args.steps // 10)), args.steps, args.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(p_v4)

    s0_idx_arr = jnp.arange(max_prefix + 1, dtype=jnp.float32)
    s0_probs = (1.0 + 0.15 * s0_idx_arr) / jnp.sum(1.0 + 0.15 * s0_idx_arr)
    m_emb_choices = jnp.asarray([12, 16, 20, 24], dtype=jnp.int32)

    def _mb_loss(params, r_idx, o_idx, sk):
        k_z, k_tz, k_jit, k_req, k_bn, k_con, k_s0, k_tb, k_me = jax.random.split(sk, 9)
        br = data["bdy_all"][r_idx]
        sf = jnp.concatenate([data["surf_feats_u"][br], data["o_sf"][o_idx]], axis=0)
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
        ktb1, ktb2 = jax.random.split(k_tb, 2)
        tb_mask = jax.random.uniform(ktb1, (o_idx.shape[0],)) < 0.20
        tb_cp = jax.random.uniform(ktb2, (o_idx.shape[0],), minval=1.40, maxval=2.20)
        o_req = o_req.at[:, 1].set(jnp.where(tb_mask, jnp.maximum(o_req[:, 1], tb_cp), o_req[:, 1]))
        reqs_b = jnp.concatenate([r_req, o_req], axis=0)

        B, n_r = sf.shape[0], r_idx.shape[0]
        msk = idx_nc_j < nc[:, None]
        m_f = msk[:, :, None].astype(jnp.float32)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)

        if s1_type == "zero":
            sig_b = jax.random.uniform(k_tz, (B, 1, 1), minval=0.0, maxval=j_max)
            eps_b = jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)) * low_k_mask_j[None, None, :]
            x_raw0 = ((-mode_mean / jnp.maximum(mode_std, jnp.float32(1e-6)))[None, None, :] + sig_b * eps_b) * m_f
        elif s1_type == "det_1pass":
            sig_b = jax.random.uniform(k_tz, (B, 1, 1), minval=0.0, maxval=j_max)
            eps_b = jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)) * low_k_mask_j[None, None, :]
            x_det = jax.lax.stop_gradient(v4.run_stage1_det_1pass_jax(p_s1, sf, sze, ctx_c, phi, msk, nfp, glob_b, cfg_s1))
            x_raw0 = (x_det + sig_b * eps_b) * m_f
        else:  # gen2_heun6
            tz_b = jax.random.uniform(k_tz, (B, 1, 1), minval=0.8, maxval=1.2)
            z0 = jnp.where(msk[:, :, None], tz_b * jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)
            x_raw0 = jax.lax.stop_gradient(ca.run_stage1_heun_jax(p_s1, sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_s1, n_steps=6))

        x0 = jax.lax.stop_gradient(
            jax.vmap(ca.project_inboard_bore_jax, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0))(
                x_raw0, base_b, mode_mean, mode_std, ctx_c, axc, msk, nfp, a_b, reqs_b[:, 0], reqs_b[:, 1]
            )
        )

        bn_keys = jax.random.split(k_bn, B)
        bn_tbl = jax.vmap(lambda kk: ca.sample_synthetic_bn_sin_mn_jax(kk, active_prob=bn_prob))(bn_keys)

        def _make_roll(rc_i, zs_i, nf_i, sf_i, tbl):
            ze_r = (jnp.arange(n_ze_roll, dtype=jnp.float32) + 0.5) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_roll)))
            xyz_r, nrm_r, da_r, ze_pts_r = af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_16, ze_r)
            bn_r = ca.eval_bn_sin_mn_jax(tbl, th_16, ze_r, nf_i, da_r)
            return _interp_sf_ze(sf_i), xyz_r, nrm_r, da_r, ze_pts_r, bn_r

        sf_24, sxyz_24, snrm_24, sda_24, sze_24, bn_24 = jax.vmap(_make_roll)(brc, bzs, nfp, sf, bn_tbl)
        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0)
        u_th = jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)

        def _make_sup(rc_i, zs_i, nf_i, uz, ut, tbl):
            th_s = (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss))
            ze_s = (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss)))
            xyz_s, nrm_s, da_s, _ = af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_s, ze_s)
            return xyz_s, nrm_s, da_s, ca.eval_bn_sin_mn_jax(tbl, th_s, ze_s, nf_i, da_s)

        l_xyz, l_nrm, l_da, bn_36 = jax.vmap(_make_sup)(brc, bzs, nfp, u_ze, u_th, bn_tbl)
        con_spec, aux_active = _sample_meta_con_spec_jax(k_con, reqs_b, x0, base_b, mode_mean, mode_std, axc, phi, msk, nfp, sxyz_24, a_b, eng, meta_mode="multi_v35")
        s0 = jax.random.choice(k_s0, jnp.arange(max_prefix + 1, dtype=jnp.int32), p=s0_probs)
        m_emb_b = m_emb_choices[jax.random.randint(k_me, (B,), 0, 4)]

        def _run_one(x0_i, b_i, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, lx_i, ln_i, ld_i, bn36_i, is_real_no_aux, m_emb_i):
            c0 = v4.init_ca_v4_carry(x0_i, cfg, n_con_slots=20)
            def _pref(c_in, i_step):
                c_out = jax.lax.cond(
                    i_step < s0,
                    lambda cc: step_once(params, cc, i_step, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)[0],
                    lambda cc: cc, c_in,
                )
                return jax.lax.stop_gradient(c_out), None
            cp, _ = jax.lax.scan(_pref, c0, jnp.arange(max_prefix, dtype=jnp.int32))
            cp = jax.lax.stop_gradient(cp)
            c1, _ = step_once_ckpt(params, cp, s0, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)
            sup1 = eval_sup_ckpt(c1[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn24_i, a_i, rfe_i, cs_i)
            c2, _ = step_once_ckpt(params, c1, s0 + 1, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)
            sup2 = eval_sup_ckpt(c2[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, lx_i, ln_i, ld_i, bn36_i, a_i, rfe_i, cs_i, surf_xyz_cp=sx_i)
            mf = mk_i.astype(jnp.float32)[:, None]
            l_prox = is_real_no_aux * mu_prox * jnp.sum(((c2[0] - x0_i) ** 2) * prox_w_j[0] * mf) / (jnp.maximum(jnp.sum(mf), 1.0) * 18.0)
            return 0.35 * sup1["j_sup"] + 0.65 * sup2["j_sup"] + l_prox, (sup2["fe_max"], sup2["c_max"], sup2["j_raw"])

        is_real = (jnp.arange(B) < n_r).astype(jnp.float32) * (1.0 - aux_active)
        lt_b, (fe_b, cm_b, jr_b) = jax.vmap(_run_one)(
            x0, base_b, sf_24, sxyz_24, snrm_24, sda_24, sze_24, bn_24, axc, phi, msk, nfp, a_b, reqs_b[:, 3], con_spec,
            l_xyz, l_nrm, l_da, bn_36, is_real, m_emb_b,
        )
        return jnp.mean(lt_b), {"loss": jnp.mean(lt_b), "fe": jnp.mean(fe_b), "c_max": jnp.mean(cm_b), "feas": jnp.mean((jr_b <= 1e-6).astype(jnp.float32))}

    @jax.jit
    def _train_step(params, p_ema_in, opt_st, r_idx, o_idx, sk):
        n_mb = int(args.microbatches)
        rmb, omb = r_idx.shape[0] // n_mb, o_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss, has_aux=True)
        def _acc(carry, mi):
            la, ma, ga = carry
            sr = jax.lax.dynamic_slice_in_dim(r_idx, mi * rmb, rmb, axis=0)
            so = jax.lax.dynamic_slice_in_dim(o_idx, mi * omb, omb, axis=0)
            (li, md), gi = vg(params, sr, so, jax.random.fold_in(sk, mi))
            return (la + li, {k: ma[k] + md[k] for k in ma}, jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)), None
        z_g = jax.tree_util.tree_map(jnp.zeros_like, params)
        z_m = {k: jnp.float32(0.0) for k in ("loss", "fe", "c_max", "feas")}
        (_, ms_, gs_), _ = jax.lax.scan(_acc, (jnp.float32(0.0), z_m, z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, 0.0), gs_)
        ups, opt_st = opt.update(grads, opt_st, params)
        params = optax.apply_updates(params, ups)
        return params, jax.tree_util.tree_map(lambda e, p: 0.997 * e + 0.003 * p, p_ema_in, params), opt_st, {k: v * inv for k, v in ms_.items()}

    n_mb = int(args.microbatches)
    n_o = max(n_mb, min(args.batch_size - n_mb, int(round(args.batch_size * float(args.ood_frac) / float(n_mb))) * n_mb))
    n_r = args.batch_size - n_o
    rng = np.random.default_rng(args.seed + 77)
    key = jax.random.PRNGKey(args.seed + 99)
    hist_l, hist_fe, hist_cm, hist_fs = [], [], [], []
    for step in range(1, args.steps + 1):
        n_t = int(round(n_r * 0.65)); n_reg = n_r - n_t; n_qr = int(round(n_reg * 0.32))
        r_idx = jnp.asarray(np.concatenate([
            rng.choice(data["tight_tr"], n_t, replace=False),
            rng.choice(data["cs_tr"], n_reg - n_qr, replace=False),
            rng.choice(data["q_tr"], n_qr, replace=False, p=data["q_probs"]),
        ]), dtype=jnp.int32)
        o_idx = jnp.asarray(rng.choice(data["o_n"], n_o, replace=False, p=data["o_probs"]), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        p_v4, p_ema, opt_state, met = _train_step(p_v4, p_ema, opt_state, r_idx, o_idx, sk)
        hist_l.append(float(met["loss"])); hist_fe.append(float(met["fe"]))
        hist_cm.append(float(met["c_max"])); hist_fs.append(float(met["feas"]))
        if step == 1 or step % 500 == 0 or step == args.steps:
            ka = min(len(hist_l), 500)
            print(f"  [Arm {s1_type}] step {step:4d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | loss={np.mean(hist_l[-ka:]):.2f} fe={np.mean(hist_fe[-ka:]):.4f} c_max={np.mean(hist_cm[-ka:]):.3f} feas={100*np.mean(hist_fs[-ka:]):.1f}% | {(time.time()-t0)/60:.1f}m", flush=True)

    payload = {
        "model_version": "ca_agla_v4",
        "stage1_type": s1_type,
        "cfg": dict(cfg),
        "cfg_stage1": dict(cfg_s1),
        "params_v4": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_ema),
        "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_s1) if p_s1 is not None else None,
        "mode_mean": np.asarray(mode_mean, dtype=np.float32),
        "mode_std": np.asarray(mode_std, dtype=np.float32),
    }
    info = ai.save_safe_checkpoint(payload, Path(args.out_ckpt))
    print(f"[Arm {s1_type} DONE] Saved {args.out_ckpt} ({info['size_bytes']/1048576:.2f} MiB, sha256={info['sha256'][:16]}...) in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0


# =============================================================================
# 4. Mode 3: COOD Eval + x0 & x_final Diversity + Probe 0 Support
# =============================================================================

def eval_cood_ablation(args) -> int:
    """Evaluate any Stage-1 arm on frozen COOD v1.0 (N=66) + x0 & x_final multi-basin Chamfer."""
    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    _ = jax.devices()
    from desc.equilibrium import Equilibrium
    from eval import constraint_ood_bench as cood
    from scripts.build_and_eval_constraint_ood_bench import _make_bn_target_fn_for_inst, _summarize_cood_records

    insts, _ = cood.load_constraint_ood_suite_npz(Path(args.cood_suite))
    order = sorted(range(len(insts)), key=lambda i: (insts[i].ncoils, insts[i].nfp))
    k_eval = int(args.k_eval)
    pred_fn, samp_fn = v4.make_ca_agla_v4_predictor(
        Path(args.ckpt),
        m_steps=int(args.m_steps),
        k_draw=k_eval,
        k_keep=k_eval,
        temp_z0=float(args.temp_z0),
        tighten_loose_reqs=False,
        con_rank_weight=10.0,
        enforce_topology_guard=(k_eval > 1),
        z0_zero=bool(args.z0_zero),
        x0_jitter_sigma=float(args.x0_jitter_sigma),
    )

    recs = []
    t_all = time.time()
    for pos, idx in enumerate(order):
        inst = insts[idx]
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        bn_fn = None
        if inst.has_finite_beta:
            cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
            bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
        (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=2000 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec)
        ev = cood.verify_constraint_ood_exact_np(inst, cx0, cy0, cz0, cur0, eq=eq, ax_xyz=ax_xyz)
        ev["init_ms"] = float(info["init_ms"])
        ev["opt_ms"] = 0.0
        recs.append(ev)

    summ = _summarize_cood_records(recs)
    res: dict[str, Any] = {
        "label": str(args.label),
        "ckpt": str(args.ckpt),
        "k_eval": k_eval,
        "z0_zero": bool(args.z0_zero),
        "x0_jitter_sigma": float(args.x0_jitter_sigma),
        "temp_z0": float(args.temp_z0),
        "elapsed_s": round(time.time() - t_all, 1),
        "summary": summ,
        "records": recs,
    }

    if args.with_multibasin:
        mb_picked = []
        for ax in cood.COOD_AXES:
            mb_picked.extend([i for i, x in enumerate(insts) if x.axis == ax][:2])
        mb_pass = {1: [], 4: [], 16: []}
        ch_fin, ch_x0_feas, ch_x0_all = [], [], []
        n_any, n_multi = 0, 0
        for idx in mb_picked:
            inst = insts[idx]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            bn_fn = None
            if inst.has_finite_beta:
                cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
                bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
            coils_k, info_k = samp_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=16, seed=5500 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec)
            coils_x0 = info_k["coils_x0"]
            all_x0_pts = [rb.eval_fourier_coils(c[0], c[1], c[2], n_pts=64)[0] for c in coils_x0]
            ds_x0_all = [rb.coilset_chamfer_distance(all_x0_pts[a], all_x0_pts[b], nfp=inst.nfp, sym=True, minor_radius=inst.minor_radius, n_arclength_pts=64) for a in range(0, 16, 2) for b in range(a + 2, 16, 2)]
            ch_x0_all.append(float(np.mean(ds_x0_all)))
            feas_pts, feas_x0 = [], []
            for j, (cx_j, cy_j, cz_j, cur_j) in enumerate(coils_k):
                ev_j = cood.verify_constraint_ood_exact_np(inst, cx_j, cy_j, cz_j, cur_j, eq=eq, ax_xyz=ax_xyz)
                if ev_j["comb_strict"]:
                    feas_pts.append(rb.eval_fourier_coils(cx_j, cy_j, cz_j, n_pts=96)[0])
                    feas_x0.append(all_x0_pts[j])
            c_ok = len(feas_pts)
            for kv in (1, 4, 16):
                mb_pass[kv].append(rb.pass_at_k_unbiased(16, c_ok, kv))
            if c_ok >= 1: n_any += 1
            if c_ok >= 2:
                n_multi += 1
                ch_fin.append(float(np.mean([rb.coilset_chamfer_distance(feas_pts[a], feas_pts[b], nfp=inst.nfp, sym=True, minor_radius=inst.minor_radius, n_arclength_pts=96) for a in range(c_ok) for b in range(a + 1, c_ok)])))
                ch_x0_feas.append(float(np.mean([rb.coilset_chamfer_distance(feas_x0[a], feas_x0[b], nfp=inst.nfp, sym=True, minor_radius=inst.minor_radius, n_arclength_pts=64) for a in range(c_ok) for b in range(a + 1, c_ok)])))
        res["multibasin"] = {
            "n_tasks": len(mb_picked),
            "pass_at_1": float(np.mean(mb_pass[1])),
            "pass_at_4": float(np.mean(mb_pass[4])),
            "pass_at_16": float(np.mean(mb_pass[16])),
            "n_any_valid": n_any,
            "n_multi_valid": n_multi,
            "x0_all_chamfer_mean_a": float(np.mean(ch_x0_all)) if ch_x0_all else 0.0,
            "x0_feas_chamfer_mean_a": float(np.mean(ch_x0_feas)) if ch_x0_feas else 0.0,
            "final_feas_chamfer_mean_a": float(np.mean(ch_fin)) if ch_fin else 0.0,
            "final_feas_chamfer_max_a": float(np.max(ch_fin)) if ch_fin else 0.0,
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    o = summ["overall"]
    by_ax = summ["by_axis"]
    by_sp = summ["by_split"]
    print(
        f"[{args.label:22s}] comb={100*o['comb_strict']:.1f}% ({round(o['comb_strict']*o['n'])}/{o['n']}) "
        f"con={100*o['con_strict']:.1f}% base={100*o['base_phys_strict']:.1f}% sc={o['comb_score']:.3f} 8g={100*o['all_8_gates']:.1f}% ms={o['init_ms_med']:.1f} | "
        f"G-ID={100*by_sp['G-ID']['comb_strict']:.1f}% G-OOD={100*by_sp['G-OOD']['comb_strict']:.1f}% | "
        + " ".join(f"{k[:4]}:{100*v['comb_strict']:.0f}%" for k, v in by_ax.items()),
        flush=True,
    )
    if "multibasin" in res:
        mb = res["multibasin"]
        print(f"  MB(n=12): Pass@1/4/16={100*mb['pass_at_1']:.1f}/{100*mb['pass_at_4']:.1f}/{100*mb['pass_at_16']:.1f}% | x0_all={mb['x0_all_chamfer_mean_a']:.3f}a x0_feas={mb['x0_feas_chamfer_mean_a']:.3f}a fin_feas={mb['final_feas_chamfer_mean_a']:.3f}a (max {mb['final_feas_chamfer_max_a']:.3f}a)", flush=True)
    return 0


# =============================================================================
# 5. Mode 4: Centered-Port Homotopy Barrier-Crossing Probe (n=8: 4 G-ID + 4 G-OOD)
# =============================================================================

def eval_centered_port_homotopy(args) -> int:
    """Test whether K=16 feasible coils route on OPPOSITE SIDES of a centered 3D keep-out cylinder."""
    import jax
    import jax.numpy as jnp

    jax.config.update("jax_default_matmul_precision", "highest")
    _ = jax.devices()
    from desc.equilibrium import Equilibrium
    from lib.agla_infer import physical_constraint

    # Build 8 canonical test shapes: 4 G-ID unseen holdout QI + 4 G-OOD (W7-X, NCSX, HSX, Precise QA)
    pl_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    ood_i, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
    mb_idx = json.loads(str(mb_d["__index_json__"]))

    shapes: list[dict[str, Any]] = []
    for k_i in (0, 5, 10, 15):
        rec = mb_idx[k_i]
        p_ = f"mb_{rec['idx']:03d}"
        rc = np.array(mb_d[f"{p_}_r_cos"], np.float64)
        zs = np.array(mb_d[f"{p_}_z_sin"], np.float64)
        rq = np.array(mb_d[f"{p_}_reqs"], np.float64)
        rq[3] = max(rq[3], 0.03)
        shapes.append({"id": f"G-ID_{p_}", "split": "G-ID", "r_cos": rc, "z_sin": zs, "reqs": rq, "nfp": int(rec["nfp"]), "ncoils": int(rec["ncoils"]), "minor_radius": float(rec["minor_radius"])})
    w7x = [x for x in pl_i if "w7_x" in x.instance_id.lower()][0]
    ood_by_id = {x.instance_id: x for x in ood_i}
    for sid, inst in [("G-OOD_W7X", w7x), ("G-OOD_NCSX", ood_by_id["desc_ncsx_qa_qh"]), ("G-OOD_HSX", ood_by_id["desc_hsx_qa_qh"]), ("G-OOD_PreciseQA", ood_by_id["desc_precise_qa_qa_qh"])]:
        rq = np.asarray(inst.reqs, dtype=np.float64).copy()
        rq[3] = max(rq[3], 0.025)
        shapes.append({"id": sid, "split": "G-OOD", "r_cos": inst.r_cos, "z_sin": inst.z_sin, "reqs": rq, "nfp": int(inst.nfp), "ncoils": int(inst.ncoils), "minor_radius": float(inst.minor_radius)})

    @physical_constraint
    def centered_port_con(ctx, params):
        pts = ctx["pts_all_m"]
        valid = (ctx["mask_sym"][:, None] & ctx["mask_c"][None, :])[:, :, None]
        cph, sph = jnp.cos(params["phi_rad"]), jnp.sin(params["phi_rad"])
        orig = jnp.array([params["r_cyl_m"] * cph, params["r_cyl_m"] * sph, params["z_m"]], dtype=pts.dtype)
        axis = jnp.array([cph, sph, 0.0], dtype=pts.dtype)
        rel = pts - orig[None, None, None, :]
        proj = jnp.maximum(jnp.sum(rel * axis[None, None, None, :], axis=-1), 0.0)
        perp = rel - proj[..., None] * axis[None, None, None, :]
        dist = jnp.where(valid, jnp.sqrt(jnp.sum(perp * perp, axis=-1) + 1e-8), 1e6)
        d_min = jnp.min(dist)
        return jnp.array([(params["radius_m"] - d_min) / jnp.maximum(params["radius_m"], 1e-3)], dtype=pts.dtype), jnp.array([1.0], dtype=pts.dtype)

    _, samp_fn = v4.make_ca_agla_v4_predictor(
        Path(args.ckpt),
        m_steps=int(args.m_steps),
        k_draw=16,
        k_keep=16,
        temp_z0=float(args.temp_z0),
        tighten_loose_reqs=False,
        extra_con_fn=centered_port_con,
        con_rank_weight=10.0,
        z0_zero=bool(args.z0_zero),
        x0_jitter_sigma=float(args.x0_jitter_sigma),
    )

    per_shape = []
    n_any_feas, n_multi_feas, n_barrier_shapes = 0, 0, 0
    all_max_ch = []
    for i_s, sh in enumerate(shapes):
        rc, zs, rq, nfp, nc, a_m = sh["r_cos"], sh["z_sin"], sh["reqs"], sh["nfp"], sh["ncoils"], sh["minor_radius"]
        eq = Equilibrium(surface=rb.build_desc_surface(rc, zs, nfp=nfp, sym=True), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        # Place port DEAD-CENTER on Coil 0's equatorial outboard crossing (phi_0 = 0.5*pi/(nfp*nc))!
        phi_0 = 0.5 * math.pi / float(nfp * nc)
        th_0 = np.array([0.0], dtype=np.float64)
        R_out, _, _, _, _, _ = scfm.eval_surface_rz_and_derivs(rc, zs, nfp, th_0, np.array([phi_0]))
        r_cyl_m = float(R_out[0, 0]) + 0.30 * a_m
        port_rad_m = 0.42 * a_m
        port_orig = np.array([r_cyl_m * math.cos(phi_0), r_cyl_m * math.sin(phi_0), 0.0], dtype=np.float64)
        port_dir = np.array([math.cos(phi_0), math.sin(phi_0), 0.0], dtype=np.float64)
        cp_d = {"r_cyl_m": r_cyl_m, "z_m": 0.0, "phi_rad": phi_0, "radius_m": port_rad_m}

        coils_k, _ = samp_fn(rc, zs, rq, nfp, nc, K=16, seed=7700 + i_s, minor_radius=a_m, con_params=cp_d)
        feas_pts = []
        for cx, cy, cz, cur in coils_k:
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=96)
            d_p = _min_dist_curves_to_port_ray_np(pts_u, port_orig, port_dir, nfp=nfp, sym=True)
            if d_p < port_rad_m - 1e-6:
                continue
            ev = rb.evaluate_coilset_desc_full(
                eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=rq, nfp=nfp, sym=True,
                surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                axis_curve=ax_xyz, r_cos=rc, z_sin=zs,
            )
            if ev["physically_valid_strict"]:
                feas_pts.append(pts_u)

        n_ok = len(feas_pts)
        if n_ok >= 1: n_any_feas += 1
        if n_ok >= 2: n_multi_feas += 1
        n_crossed, max_ch, min_mid_rat = 0, 0.0, 10.0
        for a_i in range(n_ok):
            for b_i in range(a_i + 1, n_ok):
                ch_ab = float(rb.coilset_chamfer_distance(feas_pts[a_i], feas_pts[b_i], nfp=nfp, sym=True, minor_radius=a_m, n_arclength_pts=96))
                max_ch = max(max_ch, ch_ab)
                h_res = check_port_homotopy_pair_np(feas_pts[a_i], feas_pts[b_i], port_orig, port_dir, port_rad_m, nfp=nfp, sym=True, pierce_frac=0.85)
                min_mid_rat = min(min_mid_rat, h_res["d_min_seg_m"] / max(port_rad_m, 1e-6))
                if h_res["barrier_crossed"]:
                    n_crossed += 1
        if n_crossed > 0: n_barrier_shapes += 1
        if n_ok >= 2: all_max_ch.append(max_ch)
        per_shape.append({
            "id": sh["id"], "split": sh["split"], "n_feas_of_16": n_ok,
            "n_barrier_crossed_pairs": n_crossed, "max_feas_chamfer_a": round(max_ch, 4),
            "min_seg_dist_over_r_port": round(min_mid_rat, 4) if n_ok >= 2 else None,
        })
        print(f"  [Homotopy {args.label:18s} {sh['id']:16s}] feas={n_ok:2d}/16 | barrier_pairs={n_crossed:2d} | max_ch={max_ch:.3f}a | min_mid/r={min_mid_rat if n_ok>=2 else -1:.2f}", flush=True)

    out = {
        "label": str(args.label), "ckpt": str(args.ckpt),
        "z0_zero": bool(args.z0_zero), "x0_jitter_sigma": float(args.x0_jitter_sigma), "temp_z0": float(args.temp_z0),
        "n_shapes": len(shapes), "n_any_feas": n_any_feas, "n_multi_feas": n_multi_feas,
        "n_barrier_crossed_shapes": n_barrier_shapes,
        "mean_max_feas_chamfer_a": float(np.mean(all_max_ch)) if all_max_ch else 0.0,
        "per_shape": per_shape,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Homotopy SUMMARY {args.label}] any={n_any_feas}/8 multi={n_multi_feas}/8 BARRIER_CROSSED={n_barrier_shapes}/8 mean_max_ch={out['mean_max_feas_chamfer_a']:.3f}a", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled 4-Arm Stage-1 Flow Value Ablation for CA-AGLA v4")
    ap.add_argument("--mode", choices=("train_det_s1", "train_s2_arm", "eval_cood", "eval_homotopy", "eval_geom"), required=True)
    ap.add_argument("--stage1-type", choices=("zero", "det_1pass", "gen2_heun6", "agla_v25"), default="zero")
    ap.add_argument("--ref-v25-ckpt", default=str(paths.CHECKPOINTS_DIR / "agla_flow_v25.pkl"))
    ap.add_argument("--stage1-ckpt", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out-ckpt", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--joint-dataset", default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    ap.add_argument("--sidecar", default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    ap.add_argument("--ood-gen2-npz", default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert_gen2frame.npz"))
    ap.add_argument("--cood-suite", default=str(paths.DATA_CACHE_DIR / "constraint_ood_suite_v1.npz"))
    ap.add_argument("--label", default="arm")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--microbatches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ood-frac", type=float, default=0.38)
    ap.add_argument("--mu-prox", type=float, default=0.008)
    ap.add_argument("--bn-prob", type=float, default=0.55)
    ap.add_argument("--train-jitter-max", type=float, default=0.25)
    ap.add_argument("--use-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--m-steps", type=int, default=24)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--temp-z0", type=float, default=1.0)
    ap.add_argument("--z0-zero", action="store_true")
    ap.add_argument("--x0-jitter-sigma", type=float, default=0.0)
    ap.add_argument("--with-multibasin", action="store_true")
    ap.add_argument("--geom-slice", default="id60")
    args = ap.parse_args()

    if args.mode == "train_det_s1":
        return train_det_1pass_s1(args)
    if args.mode == "train_s2_arm":
        return train_s2_arm(args)
    if args.mode == "eval_cood":
        return eval_cood_ablation(args)
    if args.mode == "eval_homotopy":
        return eval_centered_port_homotopy(args)
    # Reuse exact v1.1 geom evaluator with x0_jitter_sigma support!
    from scripts.train_ca_agla_v4 import eval_geom_v11_v4
    args.con_rank_weight = 10.0
    return eval_geom_v11_v4(args)


if __name__ == "__main__":
    raise SystemExit(main())
