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


def large_det_1pass_config() -> dict[str, Any]:
    """Capacity-matched (20,470,894 params, exact fm_gen2 dims) 1-pass deterministic 3D Surface-Cloud Stage-1."""
    return {
        "d_surf": 256,
        "l_surf": 4,
        "n_slices": 32,
        "h_surf": 8,
        "d_coil": 320,
        "l_coil": 6,
        "h_coil": 8,
        "mlp_mult": 2.5,
        "ada_rank": 0,
        "nc_max": scfm.NC_MAX,
        "n_surf": scfm.N_SURF,
        "d_surf_in": scfm.D_SURF,
        "d_coil_ctx": scfm.D_COIL_CTX,
        "d_glob": scfm.D_GLOB,
        "latent_dim": scfm.LATENT_DIM,
        "residual_base": True,
        "use_bf16": False,
    }


def make_symmetric_latent_weights(low_mode_boost: float = 1.5) -> np.ndarray:
    """Exact symmetric (46,) latent loss weight matching `train_learned_regcoil_fm.py`.

    Boosts low geometric modes `k <= 2` (`|i - COIL_ORDER| <= 2`) symmetrically across
    `(U[0:15], V[15:30], Z[30:45])` plus relative coil current (index 45), normalized so `mean == 1.0`.
    """
    ks = np.array([abs(i - scfm.COIL_ORDER) for i in range(scfm.N_MODES)], dtype=np.float32)
    w_k = np.where(ks <= 2, float(low_mode_boost), 1.0).astype(np.float32)
    w = np.concatenate([w_k, w_k, w_k, np.array([float(low_mode_boost)], dtype=np.float32)])
    return (w / float(np.mean(w))).astype(np.float32)


def _split_ood_train_val_indices(n_ood: int, n_val: int = 64, seed: int = 20261229) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic held-out OOD-cert split so Gatekeeper 1A/1B never peeks at training OOD rows or frozen test suites."""
    n_ood = int(n_ood)
    n_v = min(int(n_val), max(1, n_ood // 8)) if n_ood >= 16 else max(1, n_ood // 4)
    rng = np.random.default_rng(int(seed))
    perm = rng.permutation(n_ood).astype(np.int32)
    val_idx = np.sort(perm[:n_v])
    tr_idx = np.sort(perm[n_v:])
    return tr_idx, val_idx


def _load_residual_mode_stats(joint_dataset_path: str, stats_ckpt: str = "") -> tuple[np.ndarray, np.ndarray]:
    """Load clean residual-frame `(mode_mean, mode_std)` without any legacy `agla_flow_v25.pkl` dependency."""
    if stats_ckpt and Path(stats_ckpt).exists():
        ck = ai.load_checkpoint(stats_ckpt)
        return np.asarray(ck["mode_mean"], dtype=np.float32), np.asarray(ck["mode_std"], dtype=np.float32)
    with np.load(joint_dataset_path, allow_pickle=False) as d:
        if "res_mode_mean" in d and "res_mode_std" in d:
            mm = np.asarray(d["res_mode_mean"], dtype=np.float32)
            ms = np.maximum(np.asarray(d["res_mode_std"], dtype=np.float32), np.float32(0.025))
            return mm, ms
        loc_np = np.asarray(d["loc_all"], dtype=np.float32)
        ctx_np = np.asarray(d["ctx_all"], dtype=np.float32)
        ach_np = np.asarray(d["ach_reqs"], dtype=np.float32)
        nc_np = np.asarray(d["nc_all"], dtype=np.int32)
        val_np = np.asarray(d["row_is_val"], dtype=bool)
        tr_rows = np.nonzero(~val_np)[0]
        res_list = []
        for k in tr_rows:
            nc_k = int(nc_np[k])
            ctx_k = ctx_np[k, :nc_k].copy()
            ctx_k[:, -2] = ctx_k[:, -3] + ach_np[k, 1]
            base_k = scfm.make_base_local_from_ctx_np(ctx_k)
            res_list.append(loc_np[k, :nc_k] - base_k)
        res_cat = np.concatenate(res_list, axis=0).astype(np.float64)
        mm = np.mean(res_cat, axis=0).astype(np.float32)
        ms = np.maximum(np.std(res_cat, axis=0), 0.025).astype(np.float32)
        return mm, ms


def _sample_balanced_real_indices(
    rng: np.random.Generator,
    data: dict[str, Any],
    n_r: int,
    tight_frac: float = 0.30,
    quasr_share_of_reg: float = 0.4286,
) -> np.ndarray:
    """Draw balanced real batch indices (`tight_tr`, `cs_tr`, topology-stratified `q_tr`).

    Default `tight_frac=0.30, quasr_share_of_reg=3/7` gives exact `30% tight / 40% CS / 30% QUASR`.
    """
    n_t = int(round(n_r * float(tight_frac)))
    n_reg = max(0, n_r - n_t)
    n_qr = int(round(n_reg * float(quasr_share_of_reg))) if len(data["q_tr"]) > 0 else 0
    n_cs = max(0, n_reg - n_qr)
    parts = []
    if n_t > 0 and len(data["tight_tr"]) > 0:
        parts.append(rng.choice(data["tight_tr"], n_t, replace=(len(data["tight_tr"]) < n_t)))
    if n_cs > 0 and len(data["cs_tr"]) > 0:
        parts.append(rng.choice(data["cs_tr"], n_cs, replace=(len(data["cs_tr"]) < n_cs)))
    if n_qr > 0 and len(data["q_tr"]) > 0:
        parts.append(rng.choice(data["q_tr"], n_qr, replace=(len(data["q_tr"]) < n_qr), p=data["q_probs"]))
    out = np.concatenate(parts, axis=0).astype(np.int32)
    if len(out) < n_r:
        extra = rng.choice(data["cs_tr"], n_r - len(out), replace=True).astype(np.int32)
        out = np.concatenate([out, extra], axis=0)
    return out[:n_r]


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
    mm_np, ms_np = _load_residual_mode_stats(args.joint_dataset, getattr(args, "stats_ckpt", ""))
    mode_mean = jnp.asarray(mm_np, jnp.float32)
    mode_std = jnp.asarray(ms_np, jnp.float32)

    det_size = str(getattr(args, "det_size", "small"))
    cfg_det = large_det_1pass_config() if det_size == "large" else default_det_1pass_config()
    cfg_det["use_bf16"] = bool(args.use_bf16)
    params = scfm.init_fm_params(jax.random.PRNGKey(args.seed + 101), cfg_det)
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), params)
    print(f"[Arm B Det-1Pass S1 ({det_size})] Fresh init: {scfm.count_params(params):,} params (pure physics loss, ZERO MSE, ZERO Flow)", flush=True)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    o_tr_idx, _ = _split_ood_train_val_indices(int(data["o_n"]))
    o_tr_probs = data["o_probs"][o_tr_idx].astype(np.float64)
    o_tr_probs = o_tr_probs / np.sum(o_tr_probs)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    cfg_phys = v4.default_ca_agla_v4_config(use_gru=True)
    eng = ca.make_ca_physics_engine(p_bs=64, p_geom=48, cfg=cfg_phys, dtype_str="float32")
    n_ze_loss, n_th_loss = 28, 20

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(250, max(1, args.steps // 10)), args.steps, args.lr * 0.05)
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
    save_every = int(getattr(args, "save_every", 0))
    out_p = Path(args.out_ckpt)

    def _save_det(p_em_cur):
        cfg_save = dict(cfg_det)
        cfg_save["use_bf16"] = False
        return ai.save_safe_checkpoint({
            "model_version": "det_1pass_s1",
            "stage1_type": "det_1pass",
            "cfg_stage1": cfg_save,
            "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_em_cur),
            "mode_mean": np.asarray(mode_mean, dtype=np.float32),
            "mode_std": np.asarray(mode_std, dtype=np.float32),
        }, out_p)

    det_tight_frac = float(getattr(args, "tight_frac", -1.0))
    if det_tight_frac < 0.0:
        det_tight_frac = 0.30
    for step in range(1, args.steps + 1):
        r_idx = jnp.asarray(_sample_balanced_real_indices(rng, data, n_r, tight_frac=det_tight_frac), dtype=jnp.int32)
        o_idx = jnp.asarray(rng.choice(o_tr_idx, n_o, replace=(len(o_tr_idx) < n_o), p=o_tr_probs), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        params, p_ema, opt_state, met = _step(params, p_ema, opt_state, r_idx, o_idx, sk)
        hist_l.append(float(met["loss"])); hist_fe.append(float(met["fe"]))
        hist_cm.append(float(met["c_max"])); hist_fs.append(float(met["feas"]))
        if step == 1 or step % 250 == 0 or step == args.steps:
            k_a = min(len(hist_l), 250)
            print(f"  [Det-S1] step {step:5d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | loss={np.mean(hist_l[-k_a:]):.2f} fe={np.mean(hist_fe[-k_a:]):.4f} c_max={np.mean(hist_cm[-k_a:]):.3f} feas={100*np.mean(hist_fs[-k_a:]):.1f}% | {(time.time()-t0)/60:.1f}m", flush=True)
        if save_every > 0 and step % save_every == 0 and step < args.steps:
            _save_det(p_ema)

    info = _save_det(p_ema)
    print(f"[Arm B Det-S1 DONE] Saved {out_p} ({info['size_bytes']/1048576:.2f} MiB, sha256={info['sha256'][:16]}...) in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0


# =============================================================================
# 2B. Clean Internal-Val Gatekeeper + Stage 1B Self-Teacher Late OOD Flow Align
# =============================================================================

def _extract_flow_s1_from_ckpt(ck: dict[str, Any], use_final_ema: bool = False) -> tuple[dict[str, Any], dict[str, Any], np.ndarray, np.ndarray]:
    """Extract `(cfg_s1, params_s1, mode_mean, mode_std)` cleanly from any Stage 1A or Stage 1B checkpoint."""
    cfg_raw = ck.get("cfg_stage1") if ck.get("cfg_stage1") is not None else ck.get("cfg")
    if cfg_raw is None:
        raise ValueError("Stage-1 checkpoint missing both 'cfg_stage1' and 'cfg'.")
    cfg_s1 = dict(cfg_raw)
    cfg_s1["use_bf16"] = False
    if ck.get("params_stage1") is not None:
        p_raw = ck["params_stage1"]
    elif use_final_ema and ck.get("params_ema_final") is not None:
        p_raw = ck["params_ema_final"]
    elif ck.get("params_ema") is not None:
        p_raw = ck["params_ema"]
    elif ck.get("params_ema_final") is not None:
        p_raw = ck["params_ema_final"]
    else:
        raise ValueError("Stage-1 checkpoint missing params ('params_stage1'/'params_ema_final'/'params_ema').")
    mm = np.asarray(ck["mode_mean"], dtype=np.float32)
    ms = np.asarray(ck["mode_std"], dtype=np.float32)
    return cfg_s1, p_raw, mm, ms


def _eval_internal_val_gatekeeper(
    p_s1,
    cfg_s1: dict[str, Any],
    mode_mean,
    mode_std,
    joint_dataset_path: str,
    sidecar_path: str,
    ood_gen2_path: str,
    n_per_group: int = 16,
    k_stoch: int = 8,
    n_heun: int = 6,
    seed: int = 20261229,
) -> dict[str, Any]:
    """Evaluate a Flow Stage-1 checkpoint strictly on CLEAN INTERNAL VAL + HELD-OUT OOD-CERT VAL.

    ZERO touch of any frozen eval suite (`OOD-64`, `ID-60`, `Holdout-30`, `COOD-66`, `Planar-QI-20`).
    Checks both `K=k_stoch` stochastic (`temp_z0=1.0`) diversity/physics AND `K=1 (z0=0)` deterministic mode.
    """
    import jax
    import jax.numpy as jnp
    from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax

    cfg_eval = dict(cfg_s1)
    cfg_eval["use_bf16"] = False
    cfg_eval["n_heun_stage1"] = int(n_heun)
    p_f32 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p_s1)
    mm_j = jnp.asarray(mode_mean, jnp.float32)
    ms_j = jnp.asarray(mode_std, jnp.float32)

    jd = np.load(joint_dataset_path, allow_pickle=False)
    sd = np.load(sidecar_path, allow_pickle=False)
    od = np.load(ood_gen2_path, allow_pickle=False)
    _, o_val_idx = _split_ood_train_val_indices(int(od["bdy_rc"].shape[0]))

    src_np = np.asarray(jd["src_all"], dtype=np.int8)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    rng = np.random.default_rng(int(seed))

    cs_val_rows = np.nonzero((src_np == 0) & val_np)[0]
    q_val_rows = np.nonzero((src_np == 1) & val_np)[0]
    cs_pick = np.sort(rng.choice(cs_val_rows, size=min(int(n_per_group), len(cs_val_rows)), replace=False)) if len(cs_val_rows) else np.array([], dtype=np.int32)
    q_pick = np.sort(rng.choice(q_val_rows, size=min(int(n_per_group), len(q_val_rows)), replace=False)) if len(q_val_rows) else np.array([], dtype=np.int32)
    o_pick = o_val_idx[: min(int(n_per_group), len(o_val_idx))]

    tasks: list[dict[str, Any]] = []
    for grp, r_list in (("cs_val", cs_pick), ("quasr_val", q_pick)):
        for r_i in r_list:
            b_i = int(jd["bdy_all"][r_i])
            nc_i = int(jd["nc_all"][r_i])
            nf_i = int(jd["nfp_all"][r_i])
            rq_i = np.asarray(jd["ach_reqs"][r_i], dtype=np.float32).copy()
            ctx_i = np.asarray(jd["ctx_all"][r_i], dtype=np.float32).copy()
            ctx_i[:, -2] = ctx_i[:, -3] + rq_i[1]
            tasks.append({
                "group": grp,
                "sf": np.asarray(jd["surf_feats_u"][b_i], dtype=np.float32),
                "sze": np.asarray(jd["surf_ze_u"][b_i], dtype=np.float32),
                "rc": np.asarray(sd["bdy_rc_u"][b_i], dtype=np.float64),
                "zs": np.asarray(sd["bdy_zs_u"][b_i], dtype=np.float64),
                "ctx": ctx_i,
                "phi": np.asarray(jd["phi_all"][r_i], dtype=np.float32),
                "axc": np.asarray(jd["axc_all"][r_i], dtype=np.float32),
                "nfp": nf_i,
                "nc": nc_i,
                "a_n": float(jd["a_n_u"][b_i]),
                "elong": float(jd["elong_u"][b_i]),
                "reqs": rq_i,
            })
    for o_i in o_pick:
        rq_i = np.asarray(od["reqs_all"][o_i], dtype=np.float32).copy()
        ctx_i = np.asarray(od["ctx_all"][o_i], dtype=np.float32).copy()
        ctx_i[:, -2] = ctx_i[:, -3] + rq_i[1]
        tasks.append({
            "group": "ood_val",
            "sf": np.asarray(od["surf_feats"][o_i], dtype=np.float32),
            "sze": np.asarray(od["surf_ze"][o_i], dtype=np.float32),
            "rc": np.asarray(od["bdy_rc"][o_i], dtype=np.float64),
            "zs": np.asarray(od["bdy_zs"][o_i], dtype=np.float64),
            "ctx": ctx_i,
            "phi": np.asarray(od["phi_all"][o_i], dtype=np.float32),
            "axc": np.asarray(od["axc_all"][o_i], dtype=np.float32),
            "nfp": int(od["nfp_all"][o_i]),
            "nc": int(od["nc_all"][o_i]),
            "a_n": float(od["a_n_all"][o_i]),
            "elong": float(od["elong_all"][o_i]),
            "reqs": rq_i,
        })

    cfg_phys = {**v4.default_ca_agla_v4_config(use_gru=True), "exact_l1_con": 0.0}
    eng = ca.make_ca_physics_engine(p_bs=64, p_geom=48, cfg=cfg_phys, dtype_str="float32")
    K_tot = int(k_stoch) + 1  # slot 0 = z0=0 deterministic, slots 1..K = antithetic stochastic

    @jax.jit
    def _sample_one(sf, sze, ctx, phi, axc, msk, nfp_i, a_n_i, elong_i, rq, brc, bzs, z0_k):
        K = z0_k.shape[0]
        sf_k = jnp.broadcast_to(sf[None], (K,) + sf.shape)
        sze_k = jnp.broadcast_to(sze[None], (K,) + sze.shape)
        ctx_k = jnp.broadcast_to(ctx[None], (K,) + ctx.shape)
        phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
        msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
        nfp_k = jnp.full((K,), nfp_i, jnp.int32)
        glob_1 = _build_global_cond_batch_jax(rq[None], jnp.array([a_n_i], jnp.float32), jnp.array([nfp_i], jnp.int32), jnp.array([jnp.sum(msk)], jnp.int32), jnp.array([elong_i], jnp.float32))[0]
        glob_k = jnp.broadcast_to(glob_1[None], (K,) + glob_1.shape)
        base_1 = scfm.make_base_local_from_ctx_jax(ctx)
        x_raw = ca.run_stage1_heun_jax(p_f32, sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0_k, cfg_eval, n_steps=int(n_heun))
        x_proj = jax.vmap(lambda xr: ca.project_inboard_bore_jax(xr, base_1, mm_j, ms_j, ctx, axc, msk, nfp_i, a_n_i, rq[0], rq[1]))(x_raw)
        loc_k = base_1[None] + x_proj * ms_j[None, None] + mm_j[None, None]

        th_s = jnp.arange(20, dtype=jnp.float32) * (2.0 * math.pi / 20.0)
        ze_s = (jnp.arange(28, dtype=jnp.float32) + 0.5) * (math.pi / (jnp.maximum(nfp_i.astype(jnp.float32), 1.0) * 28.0))
        sxyz, snrm, sda, _ = af.eval_surface_grid_jax(brc, bzs, nfp_i, th_s, ze_s)
        bn_z = jnp.zeros((28 * 20,), jnp.float32)
        cs = ca.make_default_con_spec_jax(rq, n_coils_pad=scfm.NC_MAX, dtype=jnp.float32)

        def _ev(x1):
            sup = eng["eval_supervision"](x1, base_1, mm_j, ms_j, axc, phi, msk, nfp_i, sxyz, snrm, sda, bn_z, a_n_i, rq[3], cs)
            return sup["fe_max"], sup["c_max"], sup["j_raw"]

        fe_k, cm_k, jr_k = jax.vmap(_ev)(x_proj)
        return loc_k, fe_k, cm_k, jr_k

    by_grp: dict[str, dict[str, list[float]]] = {
        g: {"x0_all": [], "fe_stoch": [], "fe_z0": [], "lk_stoch": [], "si_stoch": [], "outp_stoch": [], "lk_z0": [], "si_z0": [], "outp_z0": []}
        for g in ("cs_val", "quasr_val", "ood_val")
    }
    for i_t, tk in enumerate(tasks):
        nc_i, nf_i, a_n_i = tk["nc"], tk["nfp"], tk["a_n"]
        msk = np.zeros((scfm.NC_MAX,), dtype=bool); msk[:nc_i] = True
        rng_i = np.random.default_rng(int(seed) + 1000 + i_t)
        half = (int(k_stoch) + 1) // 2
        zh = rng_i.normal(0.0, 1.0, size=(half, scfm.NC_MAX, scfm.LATENT_DIM)).astype(np.float32)
        z_st = np.concatenate([zh, -zh], axis=0)[: int(k_stoch)]
        z_all = np.concatenate([np.zeros((1, scfm.NC_MAX, scfm.LATENT_DIM), dtype=np.float32), z_st], axis=0)
        z_all[:, nc_i:, :] = 0.0

        loc_k, fe_k, _, _ = _sample_one(
            jnp.asarray(tk["sf"]), jnp.asarray(tk["sze"]), jnp.asarray(tk["ctx"]), jnp.asarray(tk["phi"]),
            jnp.asarray(tk["axc"]), jnp.asarray(msk), jnp.int32(nf_i), jnp.float32(a_n_i), jnp.float32(tk["elong"]),
            jnp.asarray(tk["reqs"]), jnp.asarray(tk["rc"], jnp.float32), jnp.asarray(tk["zs"], jnp.float32), jnp.asarray(z_all),
        )
        loc_np = np.asarray(loc_k, dtype=np.float64)
        fe_np = np.asarray(fe_k, dtype=np.float64)
        ax_xyz = rb.extract_interior_axis_xyz(tk["rc"], tk["zs"], nfp=nf_i, sym=True, n_pts_per_fp=24, n_th=64)

        ntor_tk = (tk["rc"].shape[1] - 1) // 2
        r0_tk = float(abs(tk["rc"][0, ntor_tk]))
        if r0_tk <= 1e-8:
            r0_tk = 1.0
        a_phys_tk = float(a_n_i * r0_tk)
        pts_list = []
        lk_list, si_list, outp_list = [], [], []
        for j in range(K_tot):
            # Explicit keyword args `minor_radius_n` & `R0` (matches tk["rc"]/tk["zs"] scale)!
            cx, cy, cz, _ = scfm.local_to_desc_coils(
                loc_np[j, :nc_i], tk["axc"][:nc_i], tk["phi"][:nc_i],
                minor_radius_n=float(a_n_i), R0=r0_tk, use_current_simplex=False,
            )
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
            pts_list.append(pts_u)
            lk_ok = bool(rb.check_coilset_linking_gates(pts_u, ax_xyz, nfp=nf_i, sym=True)["linking_passed"])
            si_ok = bool(rb.check_coil_self_intersection(pts_u, minor_radius=a_phys_tk)["no_self_intersection"])
            op_ok = bool(rb.check_coils_outside_plasma(pts_u, tk["rc"], tk["zs"], nfp=nf_i, sym=True)["coils_outside_plasma"])
            lk_list.append(float(lk_ok)); si_list.append(float(si_ok)); outp_list.append(float(op_ok))

        # Exact arclength Chamfer across stochastic draws 1..K_tot-1 (in units of minor_radius a_phys_tk)
        ds = [
            float(rb.coilset_chamfer_distance(pts_list[a], pts_list[b], nfp=nf_i, sym=True, minor_radius=a_phys_tk, n_arclength_pts=64))
            for a in range(1, K_tot) for b in range(a + 1, K_tot)
        ]
        g = by_grp[tk["group"]]
        g["x0_all"].append(float(np.mean(ds)) if ds else 0.0)
        g["fe_z0"].append(float(fe_np[0]))
        g["fe_stoch"].append(float(np.median(fe_np[1:])))
        g["lk_z0"].append(lk_list[0]); g["si_z0"].append(si_list[0]); g["outp_z0"].append(outp_list[0])
        g["lk_stoch"].append(float(np.mean(lk_list[1:])))
        g["si_stoch"].append(float(np.mean(si_list[1:])))
        g["outp_stoch"].append(float(np.mean(outp_list[1:])))

    def _agg(d_in: dict[str, list[float]]) -> dict[str, float]:
        if not d_in["x0_all"]:
            return {"n": 0}
        return {
            "n": len(d_in["x0_all"]),
            "x0_all_chamfer_a": float(np.mean(d_in["x0_all"])),
            "fe_med_stoch": float(np.median(d_in["fe_stoch"])),
            "fe_med_z0": float(np.median(d_in["fe_z0"])),
            "lk_stoch": float(np.mean(d_in["lk_stoch"])),
            "si_stoch": float(np.mean(d_in["si_stoch"])),
            "outp_stoch": float(np.mean(d_in["outp_stoch"])),
            "lk_z0": float(np.mean(d_in["lk_z0"])),
            "si_z0": float(np.mean(d_in["si_z0"])),
            "outp_z0": float(np.mean(d_in["outp_z0"])),
        }

    all_merged = {k: sum((by_grp[g][k] for g in by_grp), []) for k in by_grp["cs_val"]}
    return {
        "n_heun": int(n_heun),
        "k_stoch": int(k_stoch),
        "overall": _agg(all_merged),
        "by_group": {g: _agg(by_grp[g]) for g in by_grp},
    }


def gatekeeper_s1(args) -> int:
    """Standalone clean internal-val Gatekeeper for Stage 1A or Stage 1B (zero frozen test-set peeking)."""
    import jax
    jax.config.update("jax_default_matmul_precision", "highest")
    ck = ai.load_checkpoint(args.stage1_ckpt)
    cfg_s1, p_s1, mm, ms = _extract_flow_s1_from_ckpt(ck, use_final_ema=bool(getattr(args, "init_use_final_ema", False)))
    n_h_arg = int(getattr(args, "n_heun_stage1", 0))
    n_heun = n_h_arg if n_h_arg > 0 else int(cfg_s1.get("n_heun_stage1", 6))
    rep = _eval_internal_val_gatekeeper(
        p_s1, cfg_s1, mm, ms, args.joint_dataset, args.sidecar, args.ood_gen2_npz,
        n_per_group=int(getattr(args, "gatekeeper_n", 16)), k_stoch=int(getattr(args, "gatekeeper_k", 8)), n_heun=n_heun,
    )
    o = rep["overall"]
    cs = rep["by_group"]["cs_val"]
    oo = rep["by_group"]["ood_val"]
    print(
        f"[Gatekeeper S1 ({Path(args.stage1_ckpt).name})] overall x0_all={o['x0_all_chamfer_a']:.3f}a (CS={cs.get('x0_all_chamfer_a',0):.3f}a) | "
        f"fe_med stoch={o['fe_med_stoch']:.4f} (OOD={oo.get('fe_med_stoch',0):.4f}) z0={o['fe_med_z0']:.4f} | "
        f"Lk={100*o['lk_stoch']:.1f}% SI={100*o['si_stoch']:.1f}% outP={100*o['outp_stoch']:.1f}% | "
        f"z0 Lk={100*o['lk_z0']:.1f}% SI={100*o['si_z0']:.1f}%",
        flush=True,
    )
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    return 0


def train_v45_flow_s1(args) -> int:
    """Stage 1B: Clean Self-Teacher Late-Time OOD Alignment for Un-distilled 6-Heun Flow Stage-1.

    Freezes clean Stage 1A EMA strictly in FP32 (`p_teacher_clean`), anchors ALL `2 * n_anchor`
    (8 of 12) early Heun predictor + corrector substeps (`t in [0, 4/6]`), preserves real CS+QUASR
    late manifold (`0.50 * l_real_late_fm` + `0.015 * l_real_phys` on `t >= 0.70`), and aligns late
    clean OOD trajectories with smooth quadratic physics ONLY (`exact_l1_con=0.0`, ramped `0.018 * l_ood_phys`)
    plus a `5x` stronger low-mode (`k <= 2`) basin lock (`0.25 * l_ood_basin`).
    """
    import jax
    import jax.numpy as jnp
    import optax

    from scripts.train_agla_flow import _load_agla_data
    from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax

    t0 = time.time()
    t_ck = ai.load_checkpoint(args.stage1_ckpt)
    cfg_base, p_raw, mm_np, ms_np = _extract_flow_s1_from_ckpt(t_ck, use_final_ema=bool(getattr(args, "init_use_final_ema", False)))
    n_h_arg = int(getattr(args, "n_heun_stage1", 0))
    n_heun = n_h_arg if n_h_arg > 0 else int(cfg_base.get("n_heun_stage1", 6))
    n_anchor = max(1, (2 * n_heun) // 3)  # 4 of 6 Heun steps = 8 predictor+corrector substeps (t in [0, 4/6])

    cfg_teacher = dict(cfg_base)
    cfg_teacher["use_bf16"] = False
    cfg_teacher["n_heun_stage1"] = n_heun

    cfg_student = dict(cfg_base)
    cfg_student["use_bf16"] = bool(args.use_bf16)
    cfg_student["n_heun_stage1"] = n_heun

    p_teacher = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p_raw)
    params = jax.tree_util.tree_map(lambda x: x.copy(), p_teacher)
    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_teacher)
    mode_mean = jnp.asarray(mm_np, jnp.float32)
    mode_std = jnp.asarray(ms_np, jnp.float32)
    latent_w = jnp.asarray(make_symmetric_latent_weights(1.5), jnp.float32)
    prox_w_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)[None, None, :]

    print(
        f"[Stage 1B v4.5 Clean Flow S1] Teacher={Path(args.stage1_ckpt).name} ({scfm.count_params(params):,} params, FP32 teacher) | "
        f"n_heun={n_heun} (anchor={n_anchor} steps = {2*n_anchor} substeps) | steps={args.steps} B={args.batch_size} bf16={args.use_bf16}",
        flush=True,
    )

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    with np.load(args.joint_dataset, allow_pickle=False) as jd_loc:
        loc_all_j = jnp.asarray(jd_loc["loc_all"], jnp.float32)
    o_tr_idx, _ = _split_ood_train_val_indices(int(data["o_n"]))
    o_tr_probs = data["o_probs"][o_tr_idx].astype(np.float64)
    o_tr_probs = o_tr_probs / np.sum(o_tr_probs)

    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    # Smooth quadratic physics ONLY (zero stiff Exact-L1 kink in generative Stage 1B!)
    cfg_phys = {
        **v4.default_ca_agla_v4_config(use_gru=True),
        "exact_l1_con": 0.0,
        "w_sup_fe": float(getattr(args, "s1b_w_fe", 20.0)),
        "w_sup_con": float(getattr(args, "s1b_w_con", 60.0)),
        "cap_fe": 20.0,
        "cap_con": 40.0,
    }
    eng = ca.make_ca_physics_engine(p_bs=64, p_geom=48, cfg=cfg_phys, dtype_str="float32")
    n_ze_loss, n_th_loss = 28, 20
    dt_h = jnp.float32(1.0 / float(n_heun))
    ramp_steps = float(max(1, min(int(getattr(args, "s1b_ramp_steps", 500)), max(1, args.steps // 4))))

    sched = optax.warmup_cosine_decay_schedule(
        args.lr * 0.05, args.lr, min(200, max(10, args.steps // 10)), args.steps, args.lr * 0.05
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def _heun_step_student(p_in, sh_s, sze_s, cd_s, kv_s, x, i_step, ctx_s, phi_s, msk_s, nfp_s):
        m_f = msk_s[:, :, None].astype(jnp.float32)
        t0_v = jnp.full((x.shape[0],), i_step * dt_h, jnp.float32)
        t1_v = jnp.full((x.shape[0],), (i_step + 1) * dt_h, jnp.float32)
        v0 = scfm.predict_velocity(p_in, sh_s, sze_s, cd_s, x, t0_v, ctx_s, phi_s, msk_s, nfp_s, cfg_student, ca_kv_cache=kv_s)
        x_pr = (x + dt_h * v0) * m_f
        v1 = scfm.predict_velocity(p_in, sh_s, sze_s, cd_s, x_pr, t1_v, ctx_s, phi_s, msk_s, nfp_s, cfg_student, ca_kv_cache=kv_s)
        return (x + jnp.float32(0.5) * dt_h * (v0 + v1)) * m_f

    _heun_step_ckpt = jax.checkpoint(_heun_step_student)

    def _mb_loss(p_in, r_idx, o_idx, sk, phys_ramp):
        k_z, k_tz, k_z0, k_tb, k_tl, k_zl, k_jit = jax.random.split(sk, 7)
        n_r = r_idx.shape[0]
        n_o = o_idx.shape[0]
        B = n_r + n_o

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

        # True achieved reqs on real rows (never artificially tightened!) + thick-blanket OOD mix
        r_req = data["ach_reqs"][r_idx]
        o_req = data["o_reqs"][o_idx]
        ktb1, ktb2 = jax.random.split(k_tb, 2)
        tb_mask = jax.random.uniform(ktb1, (n_o,)) < 0.15
        tb_cp = jax.random.uniform(ktb2, (n_o,), minval=1.35, maxval=2.00)
        o_req = o_req.at[:, 1].set(jnp.where(tb_mask, jnp.maximum(o_req[:, 1], tb_cp), o_req[:, 1]))
        reqs_b = jnp.concatenate([r_req, o_req], axis=0)

        msk = idx_nc_j < nc[:, None]
        m_f = msk[:, :, None].astype(jnp.float32)
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)

        # Draw z0 (15% z0=0 deterministic mode, 85% temp_z0 ~ U[0.8, 1.3])
        tz_b = jax.random.uniform(k_tz, (B, 1, 1), minval=0.8, maxval=1.3)
        is_z0_zero = (jax.random.uniform(k_z0, (B, 1, 1)) < jnp.float32(0.15))
        z0_all = jnp.where(is_z0_zero, jnp.float32(0.0), tz_b * jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM))) * m_f

        # 1. Frozen FP32 Teacher rollout (zero grad!): record ALL 2*n_anchor early substeps + OOD x1_teacher
        sh_t, cd_t = scfm.encode_surface(p_teacher, sf, glob_b, cfg_teacher)
        kv_t = scfm.precompute_ca_kv(p_teacher, sh_t, cfg_teacher)

        def _teacher_step(x, i_s):
            t0_v = jnp.full((B,), i_s * dt_h, jnp.float32)
            t1_v = jnp.full((B,), (i_s + 1) * dt_h, jnp.float32)
            v0 = scfm.predict_velocity(p_teacher, sh_t, sze, cd_t, x, t0_v, ctx_c, phi, msk, nfp, cfg_teacher, ca_kv_cache=kv_t)
            x_pr = (x + dt_h * v0) * m_f
            v1 = scfm.predict_velocity(p_teacher, sh_t, sze, cd_t, x_pr, t1_v, ctx_c, phi, msk, nfp, cfg_teacher, ca_kv_cache=kv_t)
            x_n = (x + jnp.float32(0.5) * dt_h * (v0 + v1)) * m_f
            return x_n, (x, x_pr, v0, v1)

        x1_t_all, (xt_seq, xpr_seq, v0t_seq, v1t_seq) = jax.lax.scan(_teacher_step, z0_all, jnp.arange(n_heun))
        xt_seq = jax.lax.stop_gradient(xt_seq[:n_anchor])
        xpr_seq = jax.lax.stop_gradient(xpr_seq[:n_anchor])
        v0t_seq = jax.lax.stop_gradient(v0t_seq[:n_anchor])
        v1t_seq = jax.lax.stop_gradient(v1t_seq[:n_anchor])
        x1_t_ood = jax.lax.stop_gradient(x1_t_all[n_r:])

        # 2. Student shared surface encoding (computed ONCE per batch!)
        sh_s, cd_s = scfm.encode_surface(p_in, sf, glob_b, cfg_student)
        kv_s = scfm.precompute_ca_kv(p_in, sh_s, cfg_student)

        # 2a. Full Predictor + Corrector Early Heun Anchor (all 2*n_anchor = 8 substeps, t in [0, 4/6], checkpointed)
        denom_all = jnp.maximum(jnp.sum(m_f) * float(scfm.LATENT_DIM), jnp.float32(1.0))

        def _anc_substep(acc, i_s):
            t0_v = jnp.full((B,), i_s * dt_h, jnp.float32)
            t1_v = jnp.full((B,), (i_s + 1) * dt_h, jnp.float32)
            v0_s = scfm.predict_velocity(p_in, sh_s, sze, cd_s, xt_seq[i_s], t0_v, ctx_c, phi, msk, nfp, cfg_student, ca_kv_cache=kv_s)
            v1_s = scfm.predict_velocity(p_in, sh_s, sze, cd_s, xpr_seq[i_s], t1_v, ctx_c, phi, msk, nfp, cfg_student, ca_kv_cache=kv_s)
            e0 = jnp.sum(((v0_s - v0t_seq[i_s]) ** 2) * latent_w[None, None, :] * m_f) / denom_all
            e1 = jnp.sum(((v1_s - v1t_seq[i_s]) ** 2) * latent_w[None, None, :] * m_f) / denom_all
            return acc + jnp.float32(0.5) * (e0 + e1), None

        l_early_anc, _ = jax.lax.scan(jax.checkpoint(_anc_substep), jnp.float32(0.0), jnp.arange(n_anchor, dtype=jnp.int32))
        l_early_anc = l_early_anc / jnp.float32(n_anchor)

        # 2b. Real rows late Rectified Flow matching (Huber delta=1.5 matching Stage 1A, t ~ U[0.60, 0.99]) + gentle real physics (t >= 0.70)
        loc_r = loc_all_j[r_idx]
        m_r = m_f[:n_r]
        msk_r = msk[:n_r]
        x1_gt_r = ((loc_r - base_b[:n_r]) - mode_mean[None, None, :]) / mode_std[None, None, :]
        x1_gt_r = x1_gt_r * m_r
        z_l = jax.random.normal(k_zl, x1_gt_r.shape, jnp.float32) * m_r
        t_l = jax.random.uniform(k_tl, (n_r,), minval=0.60, maxval=0.99, dtype=jnp.float32)
        x_tl = (1.0 - t_l[:, None, None]) * z_l + t_l[:, None, None] * x1_gt_r
        v_tgt_r = x1_gt_r - z_l
        kv_r = [(kc[:n_r], vc[:n_r]) for kc, vc in kv_s]
        v_hat_r = scfm.predict_velocity(
            p_in, sh_s[:n_r], sze[:n_r], cd_s[:n_r], x_tl, t_l, ctx_c[:n_r], phi[:n_r], msk_r, nfp[:n_r], cfg_student, ca_kv_cache=kv_r
        )
        denom_r = jnp.maximum(jnp.sum(m_r) * float(scfm.LATENT_DIM), jnp.float32(1.0))
        diff_vr = v_hat_r - v_tgt_r
        ad_vr = jnp.abs(diff_vr)
        d_hub = jnp.float32(1.5)
        huber_vr = jnp.where(ad_vr <= d_hub, 0.5 * diff_vr * diff_vr, d_hub * (ad_vr - 0.5 * d_hub)) * jnp.float32(2.0)
        l_real_fm = jnp.sum(huber_vr * latent_w[None, None, :] * m_r) / denom_r

        x1_hat_r = (x_tl + (1.0 - t_l[:, None, None]) * v_hat_r) * m_r
        x_proj_r = jax.vmap(ca.project_inboard_bore_jax, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0))(
            x1_hat_r, base_b[:n_r], mode_mean, mode_std, ctx_c[:n_r], axc[:n_r], msk_r, nfp[:n_r], a_b[:n_r], r_req[:, 0], r_req[:, 1]
        )

        # 2c. OOD rows split-scan Heun rollout: stop_gradient after n_anchor-1 so physics grads NEVER fight l_early_anc!
        kv_o = [(kc[n_r:], vc[n_r:]) for kc, vc in kv_s]
        sh_o, sze_o, cd_o = sh_s[n_r:], sze[n_r:], cd_s[n_r:]
        ctx_o, phi_o, msk_o, nfp_o = ctx_c[n_r:], phi[n_r:], msk[n_r:], nfp[n_r:]

        def _ood_scan_step(x_cur, i_s):
            return _heun_step_ckpt(p_in, sh_o, sze_o, cd_o, kv_o, x_cur, i_s, ctx_o, phi_o, msk_o, nfp_o), None

        x_o_mid, _ = jax.lax.scan(_ood_scan_step, z0_all[n_r:], jnp.arange(0, n_anchor, dtype=jnp.int32))
        x_o_mid = jax.lax.stop_gradient(x_o_mid)
        x_o, _ = jax.lax.scan(_ood_scan_step, x_o_mid, jnp.arange(n_anchor, n_heun, dtype=jnp.int32))
        m_o = m_f[n_r:]
        denom_o_low = jnp.maximum(jnp.sum(m_o) * jnp.float32(18.0), jnp.float32(1.0))
        l_ood_basin = jnp.sum(((x_o - x1_t_ood) ** 2) * prox_w_j * m_o) / denom_o_low
        x_proj_o = jax.vmap(ca.project_inboard_bore_jax, in_axes=(0, 0, None, None, 0, 0, 0, 0, 0, 0, 0))(
            x_o, base_b[n_r:], mode_mean, mode_std, ctx_c[n_r:], axc[n_r:], msk[n_r:], nfp[n_r:], a_b[n_r:], o_req[:, 0], o_req[:, 1]
        )

        # Shared phase-jittered 28x20 surface grid for real (t >= 0.70) + OOD smooth quadratic physics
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
        x_proj_all = jnp.concatenate([x_proj_r, x_proj_o], axis=0)

        def _eval_one(xp_i, b_i, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn_i, a_i, rq_i):
            cs = ca.make_default_con_spec_jax(rq_i, n_coils_pad=scfm.NC_MAX, dtype=jnp.float32)
            sup = eng["eval_supervision"](xp_i, b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn_i, a_i, rq_i[3], cs)
            return sup["j_sup"], sup["fe_max"], sup["c_max"]

        jsup_b, fe_b, cm_b = jax.vmap(_eval_one)(x_proj_all, base_b, axc, phi, msk, nfp, s_xyz, s_nrm, s_da, bn_z, a_b, reqs_b)
        wt_r = jnp.where(t_l >= jnp.float32(0.70), ((t_l - jnp.float32(0.70)) / jnp.float32(0.30)) ** 2, jnp.float32(0.0))
        l_real_phys = jnp.sum(wt_r * jsup_b[:n_r]) / jnp.maximum(jnp.sum(wt_r), jnp.float32(1e-4))
        l_ood_phys = jnp.mean(jsup_b[n_r:])

        w_anc = jnp.float32(getattr(args, "s1b_w_anc", 2.5))
        w_bas = jnp.float32(getattr(args, "s1b_w_basin", 0.25))
        w_r_fm = jnp.float32(getattr(args, "s1b_w_real_fm", 0.50))
        w_r_ph = jnp.float32(getattr(args, "s1b_w_real_phys", 0.015)) * phys_ramp
        w_o_ph = jnp.float32(getattr(args, "s1b_w_ood_phys", 0.018)) * phys_ramp
        tot = w_anc * l_early_anc + w_r_fm * l_real_fm + w_bas * l_ood_basin + w_r_ph * l_real_phys + w_o_ph * l_ood_phys
        return tot, {
            "loss": tot, "e_anc": l_early_anc, "r_fm": l_real_fm, "o_bas": l_ood_basin,
            "o_phys": l_ood_phys, "o_fe": jnp.mean(fe_b[n_r:]), "o_cm": jnp.mean(cm_b[n_r:]),
        }

    @jax.jit
    def _step(p_in, p_em, st, r_idx, o_idx, sk, p_ramp):
        (lv, met), gr = jax.value_and_grad(_mb_loss, has_aux=True)(p_in, r_idx, o_idx, sk, p_ramp)
        gr = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, 0.0), gr)
        ups, st = opt.update(gr, st, p_in)
        p_out = optax.apply_updates(p_in, ups)
        p_em_out = jax.tree_util.tree_map(lambda e, p: 0.997 * e + 0.003 * p, p_em, p_out)
        return p_out, p_em_out, st, met

    n_o = max(2, int(round(args.batch_size * float(args.ood_frac))))
    n_r = args.batch_size - n_o
    rng = np.random.default_rng(args.seed + 51)
    key = jax.random.PRNGKey(args.seed + 53)
    out_p = Path(args.out_ckpt)
    save_every = int(getattr(args, "save_every", 0))

    def _save_s1b(p_em_cur):
        cfg_save = dict(cfg_student)
        cfg_save["use_bf16"] = False
        return ai.save_safe_checkpoint({
            "model_version": "v45_flow_s1",
            "stage1_type": "gen2_heun6",
            "cfg_stage1": cfg_save,
            "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_em_cur),
            "mode_mean": mm_np,
            "mode_std": ms_np,
        }, out_p)

    s1b_tight_frac = float(getattr(args, "tight_frac", -1.0))
    if s1b_tight_frac < 0.0:
        s1b_tight_frac = 0.30
    hist = {k: [] for k in ("loss", "e_anc", "r_fm", "o_bas", "o_fe", "o_cm")}
    for step in range(1, args.steps + 1):
        r_idx = jnp.asarray(_sample_balanced_real_indices(rng, data, n_r, tight_frac=s1b_tight_frac), dtype=jnp.int32)
        o_idx = jnp.asarray(rng.choice(o_tr_idx, n_o, replace=(len(o_tr_idx) < n_o), p=o_tr_probs), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        p_ramp = jnp.float32(min(1.0, float(step) / ramp_steps))
        params, p_ema, opt_state, met = _step(params, p_ema, opt_state, r_idx, o_idx, sk, p_ramp)
        for k in hist:
            hist[k].append(float(met[k]))
        if step == 1 or step % 250 == 0 or step == args.steps:
            ka = min(len(hist["loss"]), 250)
            print(
                f"  [S1B v4.5] step {step:4d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | "
                f"loss={np.mean(hist['loss'][-ka:]):.3f} anc={np.mean(hist['e_anc'][-ka:]):.4f} r_fm={np.mean(hist['r_fm'][-ka:]):.3f} "
                f"bas={np.mean(hist['o_bas'][-ka:]):.3f} o_fe={np.mean(hist['o_fe'][-ka:]):.4f} o_cm={np.mean(hist['o_cm'][-ka:]):.3f} | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )
        if save_every > 0 and step % save_every == 0 and step < args.steps:
            _save_s1b(p_ema)

    info = _save_s1b(p_ema)
    print(f"[Stage 1B DONE] Saved {out_p} ({info['size_bytes']/1048576:.2f} MiB, sha256={info['sha256'][:16]}...) in {(time.time()-t0)/60:.1f}m", flush=True)

    # Mandatory Clean Internal-Val Gatekeeper 1A vs 1B (zero frozen test-suite peeking!)
    if not bool(getattr(args, "skip_gatekeeper", False)):
        gk_n = int(getattr(args, "gatekeeper_n", 16))
        gk_k = int(getattr(args, "gatekeeper_k", 8))
        gk_1a = _eval_internal_val_gatekeeper(p_teacher, cfg_teacher, mm_np, ms_np, args.joint_dataset, args.sidecar, args.ood_gen2_npz, n_per_group=gk_n, k_stoch=gk_k, n_heun=n_heun)
        gk_1b = _eval_internal_val_gatekeeper(p_ema, cfg_teacher, mm_np, ms_np, args.joint_dataset, args.sidecar, args.ood_gen2_npz, n_per_group=gk_n, k_stoch=gk_k, n_heun=n_heun)
        x0_1a = gk_1a["overall"]["x0_all_chamfer_a"]
        x0_1b = gk_1b["overall"]["x0_all_chamfer_a"]
        x0_rat = x0_1b / max(x0_1a, 1e-6)
        ood_fe_1a = gk_1a["by_group"]["ood_val"].get("fe_med_stoch", 0.0)
        ood_fe_1b = gk_1b["by_group"]["ood_val"].get("fe_med_stoch", 0.0)
        ood_drop_pct = 100.0 * (1.0 - ood_fe_1b / max(ood_fe_1a, 1e-6))
        cs_x0_1b = gk_1b["by_group"]["cs_val"].get("x0_all_chamfer_a", 0.0)
        gk_summary = {
            "stage1a": gk_1a,
            "stage1b": gk_1b,
            "x0_all_ratio_1b_over_1a": float(x0_rat),
            "cs_x0_all_1b": float(cs_x0_1b),
            "ood_fe_drop_pct": float(ood_drop_pct),
            "gatekeeper_passed": bool(
                x0_rat >= 0.80
                and x0_1b >= 0.50
                and cs_x0_1b >= 0.48
                and ood_drop_pct >= 15.0
                and gk_1b["overall"]["lk_stoch"] >= 0.95
                and gk_1b["overall"]["si_stoch"] >= 0.99
            ),
        }
        print(
            f"[Gatekeeper 1B] x0_all: {x0_1a:.3f}a -> {x0_1b:.3f}a (ratio={x0_rat:.3f}) | "
            f"OOD fe_med: {ood_fe_1a:.4f} -> {ood_fe_1b:.4f} ({ood_drop_pct:+.1f}%) | "
            f"Lk: {100*gk_1a['overall']['lk_stoch']:.1f}% -> {100*gk_1b['overall']['lk_stoch']:.1f}% | "
            f"SI: {100*gk_1b['overall']['si_stoch']:.1f}% | z0 fe={gk_1b['overall']['fe_med_z0']:.4f} Lk={100*gk_1b['overall']['lk_z0']:.1f}% | "
            f"PASSED={gk_summary['gatekeeper_passed']}",
            flush=True,
        )
        if getattr(args, "gatekeeper_json", ""):
            gp = Path(args.gatekeeper_json)
            gp.parent.mkdir(parents=True, exist_ok=True)
            gp.write_text(json.dumps(gk_summary, indent=2), encoding="utf-8")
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
    low_k_mask_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)

    if s1_type == "zero":
        mm_np, ms_np = _load_residual_mode_stats(args.joint_dataset, getattr(args, "stats_ckpt", ""))
        mode_mean = jnp.asarray(mm_np, jnp.float32)
        mode_std = jnp.asarray(ms_np, jnp.float32)
        p_s1, cfg_s1 = None, {}
        n_s1_params = 0
    elif s1_type == "det_1pass":
        det_ck = ai.load_checkpoint(args.stage1_ckpt)
        cfg_s1 = dict(det_ck["cfg_stage1"]); cfg_s1["use_bf16"] = False
        p_s1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), det_ck["params_stage1"])
        mode_mean = jnp.asarray(det_ck["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(det_ck["mode_std"], jnp.float32)
        n_s1_params = scfm.count_params(p_s1)
    elif s1_type == "gen2_heun6":
        g2_ck = ai.load_checkpoint(args.stage1_ckpt)
        cfg_s1, p_raw, mm_np, ms_np = _extract_flow_s1_from_ckpt(g2_ck, use_final_ema=bool(getattr(args, "init_use_final_ema", False)))
        n_h_arg = int(getattr(args, "n_heun_stage1", 0))
        n_h_s1 = n_h_arg if n_h_arg > 0 else int(cfg_s1.get("n_heun_stage1", 6))
        cfg_s1["n_heun_stage1"] = n_h_s1
        p_s1 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p_raw)
        mode_mean = jnp.asarray(mm_np, jnp.float32)
        mode_std = jnp.asarray(ms_np, jnp.float32)
        n_s1_params = scfm.count_params(p_s1)
    elif s1_type == "agla_v25":
        v25_src = args.stage1_ckpt if args.stage1_ckpt else args.ref_v25_ckpt
        v25_ck = ai.load_checkpoint(v25_src)
        cfg_s1 = dict(v25_ck["cfg"]); cfg_s1["use_bf16"] = False
        p_s1 = {
            "params_early_1pass": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v25_ck["params_early_1pass"]),
            "params_late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), v25_ck["params_late"]),
        }
        mode_mean = jnp.asarray(v25_ck["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(v25_ck["mode_std"], jnp.float32)
        n_s1_params = scfm.count_params(p_s1["params_early_1pass"]) + scfm.count_params(p_s1["params_late"])
    else:
        raise ValueError(f"Unsupported stage1_type={s1_type!r}")

    cfg = v4.default_ca_agla_v4_config(use_gru=True)
    cfg["stage1_type"] = s1_type
    cfg["mu_prox"] = 0.0 if s1_type == "zero" else float(args.mu_prox)
    cfg["w_sup_fe"] = float(getattr(args, "w_sup_fe", 36.0))
    cfg["w_sup_con"] = float(getattr(args, "w_sup_con", 240.0))
    cfg["exact_l1_con"] = float(getattr(args, "exact_l1_con", 0.50))
    cfg["rho_max"] = float(getattr(args, "rho_max", 200.0))
    cfg["lam_max"] = float(getattr(args, "lam_max", 80.0))
    cfg["use_bf16"] = bool(args.use_bf16)

    if getattr(args, "init_ckpt", "") and Path(args.init_ckpt).exists():
        init_ck = ai.load_checkpoint(args.init_ckpt)
        p_v4 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), init_ck["params_v4"])
        p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_v4)
        print(f"[Arm {s1_type}] Warm-started S2 params_v4 from {args.init_ckpt}", flush=True)
    else:
        p_v4 = v4.init_ca_agla_v4_params(jax.random.PRNGKey(args.seed + 400), cfg)
        p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_v4)

    n_heun_s1 = int(cfg_s1.get("n_heun_stage1", 6)) if s1_type == "gen2_heun6" else 0
    temp_min = float(getattr(args, "temp_min", 0.8))
    temp_max = float(getattr(args, "temp_max", 1.4))
    z0_zero_prob = float(getattr(args, "z0_zero_prob", 0.0))
    print(
        f"[Arm {s1_type}] S1={n_s1_params:,} params (n_heun={n_heun_s1}), S2={scfm.count_params(p_v4):,} params | "
        f"w_fe={cfg['w_sup_fe']} w_con={cfg['w_sup_con']} l1={cfg['exact_l1_con']} mu_prox={cfg['mu_prox']} "
        f"temp=[{temp_min},{temp_max}] z0_zero_p={z0_zero_prob}",
        flush=True,
    )

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    o_tr_idx, _ = _split_ood_train_val_indices(int(data["o_n"]))
    o_tr_probs = data["o_probs"][o_tr_idx].astype(np.float64)
    o_tr_probs = o_tr_probs / np.sum(o_tr_probs)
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

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.05, args.lr, min(250, max(1, args.steps // 10)), args.steps, args.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(p_v4)

    s0_idx_arr = jnp.arange(max_prefix + 1, dtype=jnp.float32)
    s0_probs = (1.0 + 0.15 * s0_idx_arr) / jnp.sum(1.0 + 0.15 * s0_idx_arr)
    m_emb_choices = jnp.asarray([12, 16, 20, 24], dtype=jnp.int32)

    def _mb_loss(params, r_idx, o_idx, sk):
        k_z, k_tz, k_z0, k_jit, k_req, k_bn, k_con, k_s0, k_tb, k_me = jax.random.split(sk, 10)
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
        elif s1_type == "agla_v25":
            tz_b = jax.random.uniform(k_tz, (B, 1, 1), minval=temp_min, maxval=temp_max)
            z0 = jnp.where(msk[:, :, None], tz_b * jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)
            if z0_zero_prob > 0.0:
                is_zero = jax.random.uniform(k_z0, (B, 1, 1)) < jnp.float32(z0_zero_prob)
                z0 = jnp.where(is_zero, jnp.float32(0.0), z0)
            x_raw0 = jax.lax.stop_gradient(
                ca.run_stage1_agla_v25_jax(p_s1["params_early_1pass"], p_s1["params_late"], sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_s1)
            )
        else:  # gen2_heun6
            tz_b = jax.random.uniform(k_tz, (B, 1, 1), minval=temp_min, maxval=temp_max)
            z0 = jnp.where(msk[:, :, None], tz_b * jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)
            if z0_zero_prob > 0.0:
                is_zero = jax.random.uniform(k_z0, (B, 1, 1)) < jnp.float32(z0_zero_prob)
                z0 = jnp.where(is_zero, jnp.float32(0.0), z0)
            x_raw0 = jax.lax.stop_gradient(
                ca.run_stage1_heun_jax(p_s1, sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_s1, n_steps=n_heun_s1)
            )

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
            c0 = v4.init_ca_v4_carry(x0_i, cfg, n_con_slots=32)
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
    save_every = int(getattr(args, "save_every", 0))
    save_mid_step = int(getattr(args, "save_mid_step", 0))
    mid_ckpt_str = str(getattr(args, "mid_ckpt", ""))
    tight_frac = float(getattr(args, "tight_frac", -1.0))
    if tight_frac < 0.0:
        tight_frac = 0.45

    def _build_s2_payload(p_em_cur):
        cfg_save = dict(cfg); cfg_save["use_bf16"] = False
        cfg_s1_save = dict(cfg_s1); cfg_s1_save["use_bf16"] = False
        return {
            "model_version": "ca_agla_v4",
            "stage1_type": s1_type,
            "cfg": cfg_save,
            "cfg_stage1": cfg_s1_save,
            "params_v4": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_em_cur),
            "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_s1) if p_s1 is not None else None,
            "mode_mean": np.asarray(mode_mean, dtype=np.float32),
            "mode_std": np.asarray(mode_std, dtype=np.float32),
        }

    for step in range(1, args.steps + 1):
        r_idx = jnp.asarray(_sample_balanced_real_indices(rng, data, n_r, tight_frac=tight_frac), dtype=jnp.int32)
        o_idx = jnp.asarray(rng.choice(o_tr_idx, n_o, replace=(len(o_tr_idx) < n_o), p=o_tr_probs), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        p_v4, p_ema, opt_state, met = _train_step(p_v4, p_ema, opt_state, r_idx, o_idx, sk)
        hist_l.append(float(met["loss"])); hist_fe.append(float(met["fe"]))
        hist_cm.append(float(met["c_max"])); hist_fs.append(float(met["feas"]))
        if step == 1 or step % 500 == 0 or step == args.steps:
            ka = min(len(hist_l), 500)
            print(f"  [Arm {s1_type}] step {step:5d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | loss={np.mean(hist_l[-ka:]):.2f} fe={np.mean(hist_fe[-ka:]):.4f} c_max={np.mean(hist_cm[-ka:]):.3f} feas={100*np.mean(hist_fs[-ka:]):.1f}% | {(time.time()-t0)/60:.1f}m", flush=True)
        if save_mid_step > 0 and step == save_mid_step and mid_ckpt_str:
            m_info = ai.save_safe_checkpoint(_build_s2_payload(p_ema), Path(mid_ckpt_str))
            print(f"  [Arm {s1_type} MID step {step}] Saved {mid_ckpt_str} ({m_info['size_bytes']/1048576:.2f} MiB, sha256={m_info['sha256'][:16]}...)", flush=True)
        if save_every > 0 and step % save_every == 0 and step < args.steps:
            ai.save_safe_checkpoint(_build_s2_payload(p_ema), Path(args.out_ckpt))

    info = ai.save_safe_checkpoint(_build_s2_payload(p_ema), Path(args.out_ckpt))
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
        include_z0_zero=bool(getattr(args, "include_z0_zero", False)),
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
        "include_z0_zero": bool(getattr(args, "include_z0_zero", False)),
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
        d_min = scfm._safe_min_last(dist.reshape(-1))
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
        include_z0_zero=bool(getattr(args, "include_z0_zero", False)),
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
        "z0_zero": bool(args.z0_zero), "include_z0_zero": bool(getattr(args, "include_z0_zero", False)),
        "x0_jitter_sigma": float(args.x0_jitter_sigma), "temp_z0": float(args.temp_z0),
        "n_shapes": len(shapes), "n_any_feas": n_any_feas, "n_multi_feas": n_multi_feas,
        "n_barrier_crossed_shapes": n_barrier_shapes,
        "mean_max_feas_chamfer_a": float(np.mean(all_max_ch)) if all_max_ch else 0.0,
        "per_shape": per_shape,
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Homotopy SUMMARY {args.label}] any={n_any_feas}/8 multi={n_multi_feas}/8 BARRIER_CROSSED={n_barrier_shapes}/8 mean_max_ch={out['mean_max_feas_chamfer_a']:.3f}a", flush=True)
    return 0


def eval_cood_cggn_s1(args) -> int:
    """Evaluate equal-compute classical AL-CG-GN (`arm_c2_f32_unhandicapped` / `arm_c2_f32` / `arm_c2`) on ANY Stage-1."""
    import jax

    cggn_arm = str(getattr(args, "cggn_arm", "arm_c2_f32_unhandicapped"))
    if cggn_arm == "arm_c2":
        jax.config.update("jax_enable_x64", True)
    else:
        jax.config.update("jax_default_matmul_precision", "highest")
    _ = jax.devices()
    from desc.equilibrium import Equilibrium
    from eval import constraint_ood_bench as cood
    from scripts.build_and_eval_constraint_ood_bench import _make_bn_target_fn_for_inst, _summarize_cood_records

    insts, _ = cood.load_constraint_ood_suite_npz(Path(args.cood_suite))
    order = sorted(range(len(insts)), key=lambda i: (insts[i].ncoils, insts[i].nfp))
    max_tasks = int(getattr(args, "max_tasks", 0))
    if max_tasks > 0:
        # Stratified slice across axes when running fast calibration check
        by_ax: dict[str, list[int]] = {}
        for idx in order:
            by_ax.setdefault(insts[idx].axis, []).append(idx)
        picked = []
        r_i = 0
        while len(picked) < min(max_tasks, len(order)):
            added = False
            for ax in cood.COOD_AXES:
                lst = by_ax.get(ax, [])
                if r_i < len(lst) and len(picked) < max_tasks:
                    picked.append(lst[r_i])
                    added = True
            if not added:
                break
            r_i += 1
        order = picked

    k_eval = int(args.k_eval)
    m_steps = int(args.m_steps)
    cg_iters = int(getattr(args, "cg_iters", 4))
    pred_fn, samp_fn = ai.make_ca_agla_predictor(
        ckpt_path=None,
        gen2_ckpt_path=Path(args.stage1_ckpt),
        arm=cggn_arm,
        m_steps=m_steps,
        cg_iters=cg_iters,
        k_draw=k_eval,
        k_keep=k_eval,
        temp_z0=float(args.temp_z0),
        tighten_loose_reqs=False,
        con_rank_weight=10.0,
        enforce_topology_guard=(k_eval > 1),
        n_con_slots=32,
        z0_zero=bool(args.z0_zero),
        include_z0_zero=bool(getattr(args, "include_z0_zero", False)),
    )

    recs = []
    t_all = time.time()
    for idx in order:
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
    bs_deriv_calls = (1 + 2 * cg_iters) * m_steps * k_eval
    res: dict[str, Any] = {
        "label": str(args.label),
        "stage1_ckpt": str(args.stage1_ckpt),
        "cggn_arm": cggn_arm,
        "m_steps": m_steps,
        "cg_iters": cg_iters,
        "k_eval": k_eval,
        "z0_zero": bool(args.z0_zero),
        "include_z0_zero": bool(getattr(args, "include_z0_zero", False)),
        "temp_z0": float(args.temp_z0),
        "bs_deriv_calls_per_task": bs_deriv_calls,
        "elapsed_s": round(time.time() - t_all, 1),
        "summary": summ,
        "records": recs,
    }
    if args.with_multibasin and max_tasks == 0:
        mb_picked = []
        for ax in cood.COOD_AXES:
            mb_picked.extend([i for i, x in enumerate(insts) if x.axis == ax][:2])
        mb_pass = {1: [], 4: [], 16: []}
        ch_fin = []
        n_any, n_multi = 0, 0
        for idx in mb_picked:
            inst = insts[idx]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            bn_fn = None
            if inst.has_finite_beta:
                cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
                bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
            coils_k, _ = samp_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=16, seed=5500 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec)
            feas_pts = []
            for cx_j, cy_j, cz_j, cur_j in coils_k:
                ev_j = cood.verify_constraint_ood_exact_np(inst, cx_j, cy_j, cz_j, cur_j, eq=eq, ax_xyz=ax_xyz)
                if ev_j["comb_strict"]:
                    feas_pts.append(rb.eval_fourier_coils(cx_j, cy_j, cz_j, n_pts=96)[0])
            c_ok = len(feas_pts)
            for kv in (1, 4, 16):
                mb_pass[kv].append(rb.pass_at_k_unbiased(16, c_ok, kv))
            if c_ok >= 1: n_any += 1
            if c_ok >= 2:
                n_multi += 1
                ch_fin.append(float(np.mean([rb.coilset_chamfer_distance(feas_pts[a], feas_pts[b], nfp=inst.nfp, sym=True, minor_radius=inst.minor_radius, n_arclength_pts=96) for a in range(c_ok) for b in range(a + 1, c_ok)])))
        res["multibasin"] = {
            "n_tasks": len(mb_picked),
            "pass_at_1": float(np.mean(mb_pass[1])),
            "pass_at_4": float(np.mean(mb_pass[4])),
            "pass_at_16": float(np.mean(mb_pass[16])),
            "n_any_valid": n_any,
            "n_multi_valid": n_multi,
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
        f"[{args.label:22s}] ({cggn_arm}) comb={100*o['comb_strict']:.1f}% ({round(o['comb_strict']*o['n'])}/{o['n']}) "
        f"con={100*o['con_strict']:.1f}% base={100*o['base_phys_strict']:.1f}% sc={o['comb_score']:.3f} 8g={100*o['all_8_gates']:.1f}% "
        f"ms={o['init_ms_med']:.1f} BS_derivs={bs_deriv_calls} | "
        f"G-ID={100*by_sp.get('G-ID',{}).get('comb_strict',0):.1f}% G-OOD={100*by_sp.get('G-OOD',{}).get('comb_strict',0):.1f}% | "
        + " ".join(f"{k[:4]}:{100*v['comb_strict']:.0f}%" for k, v in by_ax.items()),
        flush=True,
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Controlled Stage-1 Flow Ablation & Clean CA-AGLA v4.5 Trainer/Evaluator")
    ap.add_argument("--mode", choices=("train_det_s1", "train_v45_flow_s1", "gatekeeper_s1", "train_s2_arm", "eval_cood", "eval_cood_cggn", "eval_homotopy", "eval_geom"), required=True)
    ap.add_argument("--stage1-type", choices=("zero", "det_1pass", "gen2_heun6", "agla_v25"), default="zero")
    ap.add_argument("--det-size", choices=("small", "large"), default="small")
    ap.add_argument("--ref-v25-ckpt", default=str(paths.CHECKPOINTS_DIR / "agla_flow_v25.pkl"))
    ap.add_argument("--stats-ckpt", default="")
    ap.add_argument("--stage1-ckpt", default="")
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--init-use-final-ema", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out-ckpt", default="")
    ap.add_argument("--mid-ckpt", default="")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--gatekeeper-json", default="")
    ap.add_argument("--joint-dataset", default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    ap.add_argument("--sidecar", default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    ap.add_argument("--ood-gen2-npz", default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert_gen2frame.npz"))
    ap.add_argument("--cood-suite", default=str(paths.DATA_CACHE_DIR / "constraint_ood_suite_v1.npz"))
    ap.add_argument("--label", default="arm")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--microbatches", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ood-frac", type=float, default=0.38)
    ap.add_argument("--tight-frac", type=float, default=-1.0, help="Real tight-row share (<0 uses 0.30 for S1/Det, 0.45 for S2)")
    ap.add_argument("--mu-prox", type=float, default=0.008)
    ap.add_argument("--bn-prob", type=float, default=0.55)
    ap.add_argument("--w-sup-fe", type=float, default=36.0)
    ap.add_argument("--w-sup-con", type=float, default=240.0)
    ap.add_argument("--exact-l1-con", type=float, default=0.50)
    ap.add_argument("--rho-max", type=float, default=200.0)
    ap.add_argument("--lam-max", type=float, default=80.0)
    ap.add_argument("--temp-min", type=float, default=0.8)
    ap.add_argument("--temp-max", type=float, default=1.4)
    ap.add_argument("--z0-zero-prob", type=float, default=0.0)
    ap.add_argument("--n-heun-stage1", type=int, default=0, help="Override Stage-1 Heun steps (0 = honor checkpoint cfg_stage1, default 6)")
    ap.add_argument("--s1b-w-anc", type=float, default=2.5)
    ap.add_argument("--s1b-w-basin", type=float, default=0.25)
    ap.add_argument("--s1b-w-real-fm", type=float, default=0.50)
    ap.add_argument("--s1b-w-real-phys", type=float, default=0.015)
    ap.add_argument("--s1b-w-ood-phys", type=float, default=0.018)
    ap.add_argument("--s1b-w-fe", type=float, default=20.0)
    ap.add_argument("--s1b-w-con", type=float, default=60.0)
    ap.add_argument("--s1b-ramp-steps", type=int, default=500)
    ap.add_argument("--gatekeeper-n", type=int, default=16)
    ap.add_argument("--gatekeeper-k", type=int, default=8)
    ap.add_argument("--skip-gatekeeper", action="store_true")
    ap.add_argument("--save-every", type=int, default=0)
    ap.add_argument("--save-mid-step", type=int, default=0)
    ap.add_argument("--train-jitter-max", type=float, default=0.25)
    ap.add_argument("--use-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--m-steps", type=int, default=24)
    ap.add_argument("--cg-iters", type=int, default=4)
    ap.add_argument("--cggn-arm", choices=("arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex", "arm_c2_f32", "arm_c2"), default="arm_c2_f32_unhandicapped")
    ap.add_argument("--max-tasks", type=int, default=0)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--temp-z0", type=float, default=1.0)
    ap.add_argument("--z0-zero", action="store_true")
    ap.add_argument("--include-z0-zero", action="store_true")
    ap.add_argument("--x0-jitter-sigma", type=float, default=0.0)
    ap.add_argument("--with-multibasin", action="store_true")
    ap.add_argument("--geom-slice", default="id60")
    args = ap.parse_args()

    if args.mode == "train_det_s1":
        return train_det_1pass_s1(args)
    if args.mode == "train_v45_flow_s1":
        return train_v45_flow_s1(args)
    if args.mode == "gatekeeper_s1":
        return gatekeeper_s1(args)
    if args.mode == "train_s2_arm":
        return train_s2_arm(args)
    if args.mode == "eval_cood":
        return eval_cood_ablation(args)
    if args.mode == "eval_cood_cggn":
        return eval_cood_cggn_s1(args)
    if args.mode == "eval_homotopy":
        return eval_centered_port_homotopy(args)
    # Reuse exact v1.1 geom evaluator with x0_jitter_sigma support!
    from scripts.train_ca_agla_v4 import eval_geom_v11_v4
    args.con_rank_weight = 10.0
    return eval_geom_v11_v4(args)


if __name__ == "__main__":
    raise SystemExit(main())
