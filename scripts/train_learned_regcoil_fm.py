#!/usr/bin/env python3
"""Train 3D Surface-Cloud Conditional Rectified Flow-Matching ("Learned REGCOIL") on Blackwell GPU.

Canonical parameterized trainer (no script cloning!). Supports every Phase 1 & Phase 2 lever via CLI:
  - Joint CoilStellaration (~is_holdout) + leakage-filtered QUASR with configurable `--quasr-prob`
  - Achieved-requirement hindsight relabeling + loose-inequality augmentation + CFG dropout
  - Logit-normal Rectified Flow velocity matching + optional mini-batch noise-target OT coupling
  - Optional differentiable endpoint Biot-Savart + (1/d)^4 cc/cp + intra-coil self-clearance (`d_self>=0.18a`)
  - EMA weights (decay=0.999), cosine LR schedule with warmup, gradient clipping, periodic internal val loss
"""

from __future__ import annotations

import argparse
import json
import math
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

from lib import surface_cloud_fm as scfm


def _build_global_cond_batch_jax(reqs, a_n, nfp, nc, elong):
    import jax.numpy as jnp

    rq_c = jnp.stack(
        [
            jnp.clip(reqs[:, 0], 0.02, 5.0),
            jnp.clip(reqs[:, 1], 0.02, 5.0),
            jnp.clip(reqs[:, 2], 0.20, 20.0),
            jnp.clip(reqs[:, 3], 1e-4, 1.0),
        ],
        axis=-1,
    )
    a_safe = jnp.maximum(a_n, 1e-4)
    A = 1.0 / a_safe
    nf = nfp.astype(jnp.float32)
    nc_f = nc.astype(jnp.float32)
    return jnp.stack(
        [
            rq_c[:, 0],
            rq_c[:, 1],
            rq_c[:, 2] / 5.0,
            rq_c[:, 3] * 10.0,
            jnp.log(rq_c[:, 0]),
            jnp.log(rq_c[:, 1]),
            jnp.log(rq_c[:, 2]),
            jnp.log(rq_c[:, 3]),
            a_safe * 5.0,
            jnp.log(A),
            1.0 / nf,
            jnp.log(nf),
            1.0 / nc_f,
            jnp.log(nc_f),
            math.pi / (nf * nc_f),
            jnp.minimum(elong, 15.0) / 5.0,
        ],
        axis=-1,
    )


def _compute_quasr_sampling_probs(nfp_q: np.ndarray, nc_q: np.ndarray, power: float = 0.65) -> np.ndarray:
    """Inverse-frequency stratified weights across (nfp, nc) so rare OOD topologies (nfp=1,6; nc=2,9..12) shine!"""
    counts: dict[tuple[int, int], int] = {}
    pairs = list(zip(nfp_q.tolist(), nc_q.tolist()))
    for p in pairs:
        counts[p] = counts.get(p, 0) + 1
    w = np.array([(1.0 / float(counts[p])) ** power for p in pairs], dtype=np.float64)
    w /= np.sum(w)
    return w


def main() -> int:
    import jax
    import jax.numpy as jnp
    import optax

    print(f"[Device] JAX devices: {jax.devices()}", flush=True)

    parser = argparse.ArgumentParser(description="Train Surface-Cloud Conditional Flow-Matching Learned REGCOIL")
    parser.add_argument("--dataset", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    parser.add_argument("--out-ckpt", type=str, required=True)
    parser.add_argument("--init-ckpt", type=str, default="", help="Optional warm-start checkpoint for Phase 2 fine-tuning")
    parser.add_argument("--init-use-final-ema", action="store_true", help="Load params_ema_final instead of params_ema when warm-starting")
    parser.add_argument("--steps", type=int, default=40000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--min-lr-mult", type=float, default=0.05)
    parser.add_argument("--warmup-steps", type=int, default=1500)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--ema-decay", type=float, default=0.999)
    parser.add_argument("--seed", type=int, default=42)
    # Architecture
    parser.add_argument("--d-surf", type=int, default=256)
    parser.add_argument("--l-surf", type=int, default=4)
    parser.add_argument("--n-slices", type=int, default=32)
    parser.add_argument("--h-surf", type=int, default=8)
    parser.add_argument("--d-coil", type=int, default=384)
    parser.add_argument("--l-coil", type=int, default=6)
    parser.add_argument("--h-coil", type=int, default=8)
    parser.add_argument("--mlp-mult", type=float, default=2.5)
    parser.add_argument("--residual-base", action="store_true", help="Center Flow latent on analytic circular-offset coil r_max + 1.12*req_cp")
    parser.add_argument("--use-bf16", action="store_true", help="Use bfloat16 Tensor Core matmuls (FP32 params/norms/ODE)")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--surf-noise", type=float, default=0.015, help="Gaussian surface-feature jitter during training")
    parser.add_argument("--huber-delta", type=float, default=0.0, help="If >0, use smooth Huber velocity loss to resist extreme outliers")
    # Sampling, Hindsight Conditioning & Flow Matching options
    parser.add_argument("--quasr-prob", type=float, default=0.30, help="Fraction of batch drawn from stratified QUASR")
    parser.add_argument("--quasr-topo-power", type=float, default=0.65, help="Inverse-freq topology balancing exponent")
    parser.add_argument("--cfg-drop-prob", type=float, default=0.10, help="Requirement dropout prob for CFG")
    parser.add_argument("--time-dist", type=str, default="logit_normal", choices=("logit_normal", "uniform"))
    parser.add_argument("--time-mean", type=float, default=0.0, help="Mean of logit-normal t (>0 focuses more steps near clean t->1)")
    parser.add_argument("--time-std", type=float, default=1.0)
    parser.add_argument("--low-mode-boost", type=float, default=1.5, help="Extra velocity loss weight on k<=2 & current")
    parser.add_argument("--use-ot", action="store_true", help="Greedy mini-batch noise-target pairing to straighten ODE paths")
    # Differentiable Endpoint Physics & Self-Clearance Loss (applied on high-t subset)
    parser.add_argument("--phys-subbatch", type=int, default=32, help="Number of samples per step with endpoint physics loss")
    parser.add_argument("--w-phys-fe", type=float, default=0.0)
    parser.add_argument("--w-phys-cc", type=float, default=0.0)
    parser.add_argument("--w-phys-cp", type=float, default=0.0)
    parser.add_argument("--w-phys-cv", type=float, default=0.0)
    parser.add_argument("--w-phys-self", type=float, default=0.0)
    parser.add_argument("--w-phys-cusp", type=float, default=0.0)
    parser.add_argument("--phys-t-min", type=float, default=0.55)
    parser.add_argument("--phys-ramp-steps", type=int, default=0, help="Linearly ramp physics loss weight over first N steps")
    parser.add_argument("--log-every", type=int, default=1000)
    parser.add_argument("--val-every", type=int, default=4000)
    args = parser.parse_args()

    t0 = time.time()
    print(f"[1/3] Loading {args.dataset} into GPU VRAM...", flush=True)
    d = np.load(args.dataset, allow_pickle=False)
    surf_feats_u = jnp.asarray(d["surf_feats_u"], jnp.float32)
    surf_xyz_u = jnp.asarray(d["surf_xyz_u"], jnp.float32)
    surf_nrm_u = jnp.asarray(d["surf_nrm_u"], jnp.float32)
    surf_ze_u = jnp.asarray(d["surf_ze_u"], jnp.float32)
    a_n_u = jnp.asarray(d["a_n_u"], jnp.float32)
    elong_u = jnp.asarray(d["elong_u"], jnp.float32)

    loc_all = jnp.asarray(d["loc_all"], jnp.float32)
    ctx_all = jnp.asarray(d["ctx_all"], jnp.float32)
    phi_all = jnp.asarray(d["phi_all"], jnp.float32)
    axc_all = jnp.asarray(d["axc_all"], jnp.float32)
    nfp_all = jnp.asarray(d["nfp_all"], jnp.int32)
    nc_all = jnp.asarray(d["nc_all"], jnp.int32)
    bdy_all = jnp.asarray(d["bdy_all"], jnp.int32)
    ach_reqs = jnp.asarray(d["ach_reqs"], jnp.float32)
    src_np = np.asarray(d["src_all"], dtype=np.int8)
    val_np = np.asarray(d["row_is_val"], dtype=bool)
    nfp_np = np.asarray(d["nfp_all"], dtype=np.int32)
    nc_np = np.asarray(d["nc_all"], dtype=np.int32)

    mode_mean_np = np.asarray(d["mode_mean"], dtype=np.float32)
    mode_std_np = np.asarray(d["mode_std"], dtype=np.float32)
    mode_mean = jnp.asarray(mode_mean_np)
    mode_std = jnp.asarray(mode_std_np)

    cs_tr_idx = np.nonzero((src_np == 0) & (~val_np))[0].astype(np.int32)
    q_tr_idx = np.nonzero((src_np == 1) & (~val_np))[0].astype(np.int32)
    cs_val_idx = np.nonzero((src_np == 0) & val_np)[0].astype(np.int32)
    q_val_idx = np.nonzero((src_np == 1) & val_np)[0].astype(np.int32)
    q_tr_probs = _compute_quasr_sampling_probs(nfp_np[q_tr_idx], nc_np[q_tr_idx], power=args.quasr_topo_power) if len(q_tr_idx) else None
    print(
        f"  Loaded! CS train={len(cs_tr_idx)}, QUASR train={len(q_tr_idx)} | "
        f"internal val: CS={len(cs_val_idx)}, QUASR={len(q_val_idx)} | load={time.time()-t0:.1f}s",
        flush=True,
    )

    # Model config & initialization (or warm-start from Phase 2 parent checkpoint)
    cfg = scfm.default_model_config()
    cfg.update(
        {
            "d_surf": args.d_surf,
            "l_surf": args.l_surf,
            "n_slices": args.n_slices,
            "h_surf": args.h_surf,
            "d_coil": args.d_coil,
            "l_coil": args.l_coil,
            "h_coil": args.h_coil,
            "mlp_mult": args.mlp_mult,
            "residual_base": bool(args.residual_base),
            "use_bf16": bool(args.use_bf16),
        }
    )
    if args.residual_base and not args.init_ckpt:
        if "res_mode_mean" in d and "res_mode_std" in d:
            mode_mean_np = np.asarray(d["res_mode_mean"], dtype=np.float32)
            mode_std_np = np.maximum(np.asarray(d["res_mode_std"], dtype=np.float32), 0.025)
        else:
            # Compute exact residual-frame empirical stats over ALL training active coils (with achieved req_cp)!
            loc_np = np.asarray(d["loc_all"], dtype=np.float32)
            ctx_np = np.asarray(d["ctx_all"], dtype=np.float32)
            ach_np = np.asarray(d["ach_reqs"], dtype=np.float32)
            tr_rows = np.nonzero(~val_np)[0]
            res_list = []
            for k in tr_rows:
                nc_k = int(nc_np[k])
                ctx_k = ctx_np[k, :nc_k].copy()
                ctx_k[:, -2] = ctx_k[:, -3] + ach_np[k, 1]
                base_k = scfm.make_base_local_from_ctx_np(ctx_k)
                res_list.append(loc_np[k, :nc_k] - base_k)
            res_cat = np.concatenate(res_list, axis=0).astype(np.float64)
            mode_mean_np = np.mean(res_cat, axis=0).astype(np.float32)
            mode_std_np = np.maximum(np.std(res_cat, axis=0), 0.025).astype(np.float32)
        mode_mean = jnp.asarray(mode_mean_np)
        mode_std = jnp.asarray(mode_std_np)
        print(f"  Residual-base mode_std min/med/max: {mode_std_np.min():.3f}/{np.median(mode_std_np):.3f}/{mode_std_np.max():.3f}", flush=True)
    key = jax.random.PRNGKey(args.seed)
    if args.init_ckpt:
        from lib import agla_infer as ai
        prev = ai.load_checkpoint(args.init_ckpt)
        cfg = dict(prev.get("cfg", prev.get("cfg_stage1")))
        cfg["use_bf16"] = bool(args.use_bf16)
        raw_p = prev["params_ema_final"] if (args.init_use_final_ema and "params_ema_final" in prev) else prev.get("params_ema", prev.get("params_stage1", prev.get("params")))
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
        ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
        mode_mean = jnp.asarray(prev["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(prev["mode_std"], jnp.float32)
        mode_mean_np = np.asarray(prev["mode_mean"], dtype=np.float32)
        mode_std_np = np.asarray(prev["mode_std"], dtype=np.float32)
        print(f"  Warm-started from {args.init_ckpt} (final_ema={args.init_use_final_ema}, {scfm.count_params(params):,} params)", flush=True)
    else:
        key, init_k = jax.random.split(key)
        params = scfm.init_fm_params(init_k, cfg)
        ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
        print(f"  Initialized fresh Surface-Cloud FM model ({scfm.count_params(params):,} params) | cfg={cfg}", flush=True)

    # Latent mode weight vector (boost low geometric modes k<=2 + current so coarse shape & flux lock tightly)
    ks = np.array([abs(i - scfm.COIL_ORDER) for i in range(scfm.N_MODES)], dtype=np.float32)
    w_k = np.where(ks <= 2, args.low_mode_boost, 1.0).astype(np.float32)
    latent_w = jnp.asarray(np.concatenate([w_k, w_k, w_k, np.array([args.low_mode_boost], np.float32)]), jnp.float32)
    latent_w = latent_w / jnp.mean(latent_w)

    use_phys = (args.w_phys_fe + args.w_phys_cc + args.w_phys_cp + args.w_phys_cv + args.w_phys_self + args.w_phys_cusp) > 0.0
    eval_phys_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48) if use_phys else None
    neutral_req = jnp.array([0.45, 0.75, 4.0, 0.02], jnp.float32)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    # Optimizer: AdamW with warmup + cosine decay
    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.05,
        peak_value=args.lr,
        warmup_steps=min(args.warmup_steps, max(args.steps // 5, 100)),
        decay_steps=args.steps,
        end_value=args.lr * args.min_lr_mult,
    )
    opt = optax.chain(
        optax.clip_by_global_norm(args.grad_clip),
        optax.adamw(learning_rate=sched, weight_decay=args.weight_decay),
    )
    opt_state = opt.init(params)

    # Hindsight requirement floors keep loose-stratum targets physically well-separated & linked
    def _sample_hindsight_reqs(rng_k, ach_b):
        """Sample valid inequality targets satisfied by `ach_b` + CFG dropout."""
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng_k, 6)
        B = ach_b.shape[0]
        # 75% tight hindsight, 25% moderate loose/medium hindsight
        is_broad = jax.random.uniform(k1, (B,)) < 0.25
        m_cc = jnp.where(is_broad, jax.random.uniform(k2, (B,), minval=0.55, maxval=0.98), jax.random.uniform(k2, (B,), minval=0.88, maxval=1.00))
        m_cp = jnp.where(is_broad, jax.random.uniform(k3, (B,), minval=0.60, maxval=0.98), jax.random.uniform(k3, (B,), minval=0.90, maxval=1.00))
        m_cv = jnp.where(is_broad, jax.random.uniform(k4, (B,), minval=1.00, maxval=2.00), jax.random.uniform(k4, (B,), minval=1.00, maxval=1.18))
        m_fe = jnp.where(is_broad, jnp.exp(jax.random.uniform(k5, (B,), minval=0.0, maxval=1.5)), jax.random.uniform(k5, (B,), minval=1.00, maxval=1.30))
        rq = jnp.stack(
            [
                jnp.clip(ach_b[:, 0] * m_cc, 0.05, 4.0),
                jnp.clip(ach_b[:, 1] * m_cp, 0.10, 4.0),
                jnp.clip(ach_b[:, 2] * m_cv, 0.30, 15.0),
                jnp.clip(ach_b[:, 3] * m_fe, 0.001, 0.50),
            ],
            axis=-1,
        )
        drop = jax.random.uniform(k6, (B,)) < args.cfg_drop_prob
        rq_glob = jnp.where(drop[:, None], neutral_req[None, :], rq)
        return rq, rq_glob

    def _soft_cap(x, c: float = 8.0):
        return jnp.float32(c) * jnp.log1p(jnp.maximum(x, 0.0) / jnp.float32(c))

    def _loss_on_batch(p, batch_idx, step_key, eval_mode: bool = False, phys_scale=1.0):
        k_req, k_t, k_z, k_sn, k_de, k_dd = jax.random.split(step_key, 6)
        bi = bdy_all[batch_idx]
        sf = surf_feats_u[bi]
        if (not eval_mode) and args.surf_noise > 0.0:
            sf = sf + jax.random.normal(k_sn, sf.shape, dtype=jnp.float32) * jnp.float32(args.surf_noise)
        sze = surf_ze_u[bi]
        a_b = a_n_u[bi]
        el_b = elong_u[bi]

        loc_b = loc_all[batch_idx]
        ctx_b = ctx_all[batch_idx]
        phi_b = phi_all[batch_idx]
        axc_b = axc_all[batch_idx]
        nfp_b = nfp_all[batch_idx]
        nc_b = nc_all[batch_idx]
        ach_b = ach_reqs[batch_idx]
        mask_b = idx_nc_j < nc_b[:, None]

        if eval_mode:
            reqs_anchor, reqs_glob = ach_b, ach_b
        else:
            reqs_anchor, reqs_glob = _sample_hindsight_reqs(k_req, ach_b)
        # Keep ctx[:, :, -2] = r_max_a + req_cp anchored to pre-drop req_cp so v_cond & v_uncond share the EXACT residual frame!
        ctx_b = ctx_b.at[:, :, -2].set(ctx_b[:, :, -3] + reqs_anchor[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_glob, a_b, nfp_b, nc_b, el_b)

        # Standardize targets x_1 (optionally centered on analytic circular-offset base!)
        base_b = scfm.make_base_local_from_ctx_jax(ctx_b) if cfg.get("residual_base", False) else jnp.zeros_like(loc_b)
        x1 = ((loc_b - base_b) - mode_mean[None, None, :]) / mode_std[None, None, :]
        x1 = jnp.where(mask_b[:, :, None], x1, 0.0)
        z0 = jax.random.normal(k_z, x1.shape, dtype=jnp.float32)
        z0 = jnp.where(mask_b[:, :, None], z0, 0.0)

        if args.use_ot and (not eval_mode):
            # Strictly bijective 8-pass random-pair swap OT approximation (preserves exact N(0,I) prior!)
            B = x1.shape[0]
            x1_f = x1.reshape(B, -1)

            def _swap_pass(z_cur, sub_k):
                perm = jax.random.permutation(sub_k, B)
                # Compare total cost of (i->i, p->p) vs (i->p, p->i) on disjoint pairs (2k, 2k+1)
                idx_a = perm[0::2]
                idx_b = perm[1::2]
                xa, xb = x1_f[idx_a], x1_f[idx_b]
                za, zb = z_cur[idx_a].reshape(-1, x1_f.shape[1]), z_cur[idx_b].reshape(-1, x1_f.shape[1])
                c_keep = jnp.sum((xa - za) ** 2 + (xb - zb) ** 2, axis=-1)
                c_swap = jnp.sum((xa - zb) ** 2 + (xb - za) ** 2, axis=-1)
                do_sw = (c_swap < c_keep)[:, None, None]
                za_new = jnp.where(do_sw, z_cur[idx_b], z_cur[idx_a])
                zb_new = jnp.where(do_sw, z_cur[idx_a], z_cur[idx_b])
                return z_cur.at[idx_a].set(za_new).at[idx_b].set(zb_new), None

            z0, _ = jax.lax.scan(_swap_pass, z0, jax.random.split(k_z, 8))
            z0 = jnp.where(mask_b[:, :, None], z0, 0.0)

        if args.time_dist == "logit_normal" and (not eval_mode):
            u_t = jax.random.normal(k_t, (x1.shape[0],), dtype=jnp.float32) * args.time_std + args.time_mean
            t = jnp.clip(jax.nn.sigmoid(u_t), 1e-3, 1.0 - 1e-3)
        else:
            t = jax.random.uniform(k_t, (x1.shape[0],), minval=1e-3, maxval=1.0 - 1e-3)

        x_t = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * x1
        v_tgt = x1 - z0

        dr = 0.0 if eval_mode else float(args.dropout)
        surf_h, c_dec = scfm.encode_surface(p, sf, glob_b, cfg, drop_rate=dr, drop_key=k_de)
        v_hat = scfm.predict_velocity(p, surf_h, sze, c_dec, x_t, t, ctx_b, phi_b, mask_b, nfp_b, cfg, drop_rate=dr, drop_key=k_dd)

        diff_v = v_hat - v_tgt
        if args.huber_delta > 0.0:
            ad = jnp.abs(diff_v)
            d_h = jnp.float32(args.huber_delta)
            elem_err = jnp.where(ad <= d_h, 0.5 * diff_v * diff_v, d_h * (ad - 0.5 * d_h)) * 2.0
        else:
            elem_err = diff_v * diff_v
        sq_err = elem_err * latent_w[None, None, :]
        denom = jnp.maximum(jnp.sum(mask_b.astype(jnp.float32)) * float(scfm.LATENT_DIM), 1.0)
        loss_fm = jnp.sum(jnp.where(mask_b[:, :, None], sq_err, 0.0)) / denom

        loss_phys = jnp.float32(0.0)
        aux_phys = (jnp.float32(0.0), jnp.float32(0.0), jnp.float32(0.0))
        if use_phys and (not eval_mode):
            # Evaluate differentiable physics + self-clearance on top-t sub-batch (cleanest endpoint predictions!)
            ps = min(args.phys_subbatch, x1.shape[0])
            top_idx = jnp.argsort(-t)[:ps]
            t_p = t[top_idx]
            x1_hat_p = x_t[top_idx] + (1.0 - t_p[:, None, None]) * v_hat[top_idx]
            loc_hat_p = base_b[top_idx] + x1_hat_p * mode_std[None, None, :] + mode_mean[None, None, :]
            bi_p = bi[top_idx]

            def _ev_p(loc_i, ax_i, ph_i, mk_i, nf_i, xy_i, nr_i, a_i, rq_i):
                return eval_phys_one(loc_i, ax_i, ph_i, mk_i, nf_i, xy_i, nr_i, a_i, rq_i)

            pr = jax.vmap(_ev_p)(
                loc_hat_p, axc_b[top_idx], phi_b[top_idx], mask_b[top_idx], nfp_b[top_idx],
                surf_xyz_u[bi_p], surf_nrm_u[bi_p], a_b[top_idx], ach_b[top_idx],
            )
            # Gate smoothly by t >= phys_t_min (squared ramp so high-noise samples never get noisy Biot-Savart grads!)
            wt = jnp.where(t_p >= args.phys_t_min, ((t_p - args.phys_t_min) / (1.0 - args.phys_t_min + 1e-4)) ** 2, 0.0)
            wt_sum = jnp.maximum(jnp.sum(wt), 1e-4)
            l_fe = jnp.sum(wt * _soft_cap(pr["loss_fe"], 8.0)) / wt_sum
            l_cc = jnp.sum(wt * _soft_cap(pr["loss_cc"], 6.0)) / wt_sum
            l_cp = jnp.sum(wt * _soft_cap(pr["loss_cp"], 6.0)) / wt_sum
            l_cv = jnp.sum(wt * _soft_cap(pr["loss_cv"], 6.0)) / wt_sum
            l_self = jnp.sum(wt * _soft_cap(pr["loss_self"], 4.0)) / wt_sum
            l_cusp = jnp.sum(wt * _soft_cap(pr["loss_cusp"], 4.0)) / wt_sum
            loss_phys = jnp.float32(phys_scale) * (
                args.w_phys_fe * l_fe
                + args.w_phys_cc * l_cc
                + args.w_phys_cp * l_cp
                + args.w_phys_cv * l_cv
                + args.w_phys_self * l_self
                + args.w_phys_cusp * l_cusp
            )
            aux_phys = (l_fe, l_cc, l_self)

        return loss_fm + loss_phys, (loss_fm, loss_phys, aux_phys)

    @jax.jit
    def train_step(p, ema_p, st, batch_idx, step_key, phys_scale):
        (tot_l, aux), grads = jax.value_and_grad(_loss_on_batch, has_aux=True)(p, batch_idx, step_key, False, phys_scale)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads)
        updates, st_new = opt.update(grads, st, p)
        p_new = optax.apply_updates(p, updates)
        d_ema = jnp.float32(args.ema_decay)
        ema_new = jax.tree_util.tree_map(lambda e, x: d_ema * e + (1.0 - d_ema) * x, ema_p, p_new)
        return p_new, ema_new, st_new, tot_l, aux

    @jax.jit
    def eval_val_step(p, batch_idx, step_key):
        tot_l, (l_fm, _, _) = _loss_on_batch(p, batch_idx, step_key, True, 0.0)
        return l_fm

    # Pre-build fixed validation batches (deterministic across checkpoints!)
    rng_np = np.random.default_rng(args.seed + 999)
    n_q_batch = int(round(args.batch_size * args.quasr_prob)) if len(q_tr_idx) else 0
    n_cs_batch = args.batch_size - n_q_batch
    val_cs_batches = [
        jnp.asarray(rng_np.choice(cs_val_idx, size=args.batch_size, replace=(len(cs_val_idx) < args.batch_size)))
        for _ in range(8)
    ]
    val_q_batches = [
        jnp.asarray(rng_np.choice(q_val_idx, size=min(args.batch_size, len(q_val_idx)), replace=False))
        for _ in range(4)
    ] if len(q_val_idx) >= 16 else []

    print(
        f"\n[2/3] Training for {args.steps} steps (batch={args.batch_size}: {n_cs_batch} CS + {n_q_batch} QUASR, "
        f"lr={args.lr}, use_phys={use_phys}, use_ot={args.use_ot})...",
        flush=True,
    )
    t_tr = time.time()
    best_val = 1e9
    best_ema = None
    hist = []
    fm_acc = 0.0
    ph_acc = 0.0
    fe_acc = 0.0
    cc_acc = 0.0
    sf_acc = 0.0
    cnt_acc = 0

    for step in range(1, args.steps + 1):
        cs_b = rng_np.choice(cs_tr_idx, size=n_cs_batch, replace=False)
        if n_q_batch > 0:
            q_b = rng_np.choice(q_tr_idx, size=n_q_batch, replace=(len(q_tr_idx) < n_q_batch), p=q_tr_probs)
            b_idx = np.concatenate([cs_b, q_b], axis=0)
        else:
            b_idx = cs_b
        key, sk = jax.random.split(key)
        p_sc = min(1.0, float(step) / float(args.phys_ramp_steps)) if args.phys_ramp_steps > 0 else 1.0
        params, ema_params, opt_state, tot_l, (l_fm, l_ph, (l_fe, l_cc, l_sf)) = train_step(
            params, ema_params, opt_state, jnp.asarray(b_idx), sk, jnp.float32(p_sc)
        )
        fm_acc += float(l_fm)
        ph_acc += float(l_ph)
        fe_acc += float(l_fe)
        cc_acc += float(l_cc)
        sf_acc += float(l_sf)
        cnt_acc += 1

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_tr
            sps = step / max(dt, 1e-6)
            print(
                f"  step {step:6d}/{args.steps} ({sps:5.1f} it/s, {dt:5.0f}s) | "
                f"fm={fm_acc/cnt_acc:.4f} phys={ph_acc/cnt_acc:.4f} (fe={fe_acc/cnt_acc:.3f}, cc={cc_acc/cnt_acc:.3f}, self={sf_acc/cnt_acc:.4f})",
                flush=True,
            )
            fm_acc = ph_acc = fe_acc = cc_acc = sf_acc = 0.0
            cnt_acc = 0

        if step % args.val_every == 0 or step == args.steps:
            vk = jax.random.PRNGKey(777)
            v_cs = float(np.mean([float(eval_val_step(ema_params, vb, jax.random.fold_in(vk, i))) for i, vb in enumerate(val_cs_batches)]))
            v_q = (
                float(np.mean([float(eval_val_step(ema_params, vb, jax.random.fold_in(vk, 100 + i))) for i, vb in enumerate(val_q_batches)]))
                if val_q_batches
                else v_cs
            )
            v_comb = 0.55 * v_cs + 0.45 * v_q
            hist.append({"step": step, "val_cs_fm": v_cs, "val_quasr_fm": v_q, "val_comb": v_comb})
            tag = ""
            if v_comb < best_val:
                best_val = v_comb
                best_ema = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), ema_params)
                tag = " *BEST*"
            print(f"    [VAL step {step}] cs_fm={v_cs:.4f} quasr_fm={v_q:.4f} comb={v_comb:.4f}{tag}", flush=True)

    # Save checkpoint (both final EMA and best-val EMA; sanitize use_bf16=False for FP32 inference)
    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    final_ema = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), ema_params)
    cfg_save = dict(cfg)
    cfg_save["use_bf16"] = False
    payload = {
        "cfg": cfg_save,
        "params_ema": best_ema if best_ema is not None else final_ema,
        "params_ema_final": final_ema,
        "mode_mean": mode_mean_np,
        "mode_std": mode_std_np,
        "train_args": vars(args),
        "val_history": hist,
        "best_val_comb": float(best_val),
        "elapsed_s": round(time.time() - t0, 1),
    }
    if out_p.suffix.lower() == ".npz":
        from lib import agla_infer as ai
        info = ai.save_safe_checkpoint(payload, out_p)
        print(f"\n[3/3] Saved safe .npz checkpoint to {out_p} ({info['size_bytes']/1048576:.2f} MiB, sha256={info['sha256'][:16]}...) in {payload['elapsed_s']}s", flush=True)
    else:
        with out_p.open("wb") as f:
            pickle.dump(payload, f)
        print(f"\n[3/3] Saved checkpoint to {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {payload['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
