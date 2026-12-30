#!/usr/bin/env python3
"""Training & Dual-Benchmark Evaluation Driver for Minimal CA-AGLA v4.

Strictly obeys taxonomic zero test-constraint leakage:
  - Training uses ONLY `ALLOWED_TRAIN_AUX_CONSTRAINTS` (`meta_mode="multi_v35"`) +
    synthetic odd-sine b_n^target, with widened Stage-1 temperature `temp_z0 ~ U[0.8, 1.4]`.
  - Saves safe, pickle-free `.npz` (`allow_pickle=False`) checkpoints directly.
  - Evaluates apples-to-apples against frozen `Constraint-OOD-Bench v1.0 (N=66)` and
    frozen `Geometry-OOD v1.1` (`ID-60`, `OOD-64`, `Holdout-30`, `DESC-1000`).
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
from scripts.train_agla_flow import _load_agla_data
from scripts.train_ca_agla import _sample_meta_con_spec_jax
from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax


def _save_v4_ckpt(out_p: Path, p_v4, p_s1, cfg: dict[str, Any], cfg_s1: dict[str, Any], mode_mean, mode_std) -> dict[str, Any]:
    import jax

    payload = {
        "model_version": "ca_agla_v4",
        "stage1_type": "agla_v25",
        "cfg": dict(cfg),
        "cfg_stage1": dict(cfg_s1),
        "params_v4": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_v4),
        "params_stage1": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), p_s1),
        "mode_mean": np.asarray(mode_mean, dtype=np.float32),
        "mode_std": np.asarray(mode_std, dtype=np.float32),
    }
    return ai.save_safe_checkpoint(payload, out_p)


def train_v4(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    s1_ckpt = ai.load_checkpoint(args.stage1_v25_ckpt)
    cfg_s1 = dict(s1_ckpt["cfg"])
    cfg_s1["use_bf16"] = False
    p_s1 = {
        "params_early_1pass": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), s1_ckpt["params_early_1pass"]),
        "params_late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), s1_ckpt["params_late"]),
    }
    mode_mean = jnp.asarray(s1_ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(s1_ckpt["mode_std"], jnp.float32)

    cfg = v4.default_ca_agla_v4_config(use_gru=bool(args.use_gru))
    cfg["d_model"] = int(args.d_model)
    cfg["n_layers"] = int(args.n_layers)
    cfg["n_heads"] = int(args.n_heads)
    cfg["m_train"] = int(args.m_train)
    cfg["w_sup_fe"] = float(args.w_sup_fe)
    cfg["w_sup_con"] = float(args.w_sup_con)
    cfg["exact_l1_con"] = float(args.exact_l1_con)
    cfg["rho_max"] = float(args.rho_max)
    cfg["lam_max"] = float(args.lam_max)
    cfg["mu_prox"] = float(args.mu_prox)
    cfg["use_bf16"] = bool(args.use_bf16)

    if args.init_ckpt and Path(args.init_ckpt).exists():
        prev = ai.load_checkpoint(args.init_ckpt)
        p_v4 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), prev["params_v4"])
        print(f"[CA-AGLA v4] Warm-started from {args.init_ckpt} ({scfm.count_params(p_v4):,} params, use_gru={cfg['use_gru']})", flush=True)
    else:
        p_v4 = v4.init_ca_agla_v4_params(jax.random.PRNGKey(args.seed + 400), cfg)
        print(f"[CA-AGLA v4] Fresh init ({scfm.count_params(p_v4):,} Stage-2 params, d={cfg['d_model']} L={cfg['n_layers']} use_gru={cfg['use_gru']}, temp_z0=[{args.temp_min},{args.temp_max}])", flush=True)

    data = _load_agla_data(args.joint_dataset, args.sidecar, args.ood_gen2_npz)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    prox_w_j = jnp.asarray(ca._PROX_LOW_MASK_NP, jnp.float32)[None, None, :]

    eng = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = v4.make_ca_agla_v4_step_fn(eng, cfg)
    step_once_ckpt = jax.checkpoint(step_once, static_argnums=(20,))
    eval_sup_ckpt = jax.checkpoint(eng["eval_supervision"])

    m_train = int(cfg["m_train"])
    w_bptt = int(cfg["bptt_window"])
    max_prefix = m_train - w_bptt
    n_ze_roll, n_th_roll = 24, 16
    n_ze_loss, n_th_loss = 36, 24
    th_16 = jnp.arange(n_th_roll, dtype=jnp.float32) * (2.0 * math.pi / float(n_th_roll))
    mu_prox = jnp.float32(cfg["mu_prox"])
    bn_prob = float(args.bn_prob)
    temp_min, temp_max = float(args.temp_min), float(args.temp_max)

    def _interp_sf_ze(sf_256):
        sf_3d = sf_256.reshape(16, 16, -1)
        pos = jnp.clip((jnp.arange(n_ze_roll, dtype=jnp.float32) + 0.5) * (16.0 / float(n_ze_roll)) - 0.5, 0.0, 15.0)
        i0 = jnp.floor(pos).astype(jnp.int32)
        i1 = jnp.minimum(i0 + 1, 15)
        w = (pos - i0.astype(jnp.float32))[:, None, None]
        return ((1.0 - w) * sf_3d[i0] + w * sf_3d[i1]).reshape(n_ze_roll * 16, -1)

    p_ema = jax.tree_util.tree_map(lambda x: x.copy(), p_v4)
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

        B = sf.shape[0]
        n_r = r_idx.shape[0]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)
        base_b = jax.vmap(scfm.make_base_local_from_ctx_jax)(ctx_c)

        # Widened Stage-1 training temperature temp_z0 ~ U[temp_min, temp_max] for multi-basin diversity!
        tz_b = jax.random.uniform(k_tz, (B, 1, 1), minval=temp_min, maxval=temp_max)
        z0 = jnp.where(msk[:, :, None], tz_b * jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        x_raw0 = jax.lax.stop_gradient(
            ca.run_stage1_agla_v25_jax(p_s1["params_early_1pass"], p_s1["params_late"], sf, sze, ctx_c, phi, msk, nfp, glob_b, z0, cfg_s1)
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

        # STRICTLY ALLOWED_TRAIN_AUX_CONSTRAINTS ONLY (`meta_mode="multi_v35"`)!
        con_spec, aux_active = _sample_meta_con_spec_jax(k_con, reqs_b, x0, base_b, mode_mean, mode_std, axc, phi, msk, nfp, sxyz_24, a_b, eng, meta_mode="multi_v35")
        s0 = jax.random.choice(k_s0, jnp.arange(max_prefix + 1, dtype=jnp.int32), p=s0_probs)
        m_emb_b = m_emb_choices[jax.random.randint(k_me, (B,), 0, 4)]

        def _run_one(x0_i, b_i, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, lx_i, ln_i, ld_i, bn36_i, is_real_no_aux, m_emb_i):
            c0 = v4.init_ca_v4_carry(x0_i, cfg, n_con_slots=20)

            def _pref(c_in, i_step):
                c_out = jax.lax.cond(
                    i_step < s0,
                    lambda cc: step_once(params, cc, i_step, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)[0],
                    lambda cc: cc,
                    c_in,
                )
                return jax.lax.stop_gradient(c_out), None

            cp, _ = jax.lax.scan(_pref, c0, jnp.arange(max_prefix, dtype=jnp.int32))
            cp = jax.lax.stop_gradient(cp)

            c1, _ = step_once_ckpt(params, cp, s0, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)
            sup1 = eval_sup_ckpt(c1[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, sx_i, sn_i, sd_i, bn24_i, a_i, rfe_i, cs_i)
            c2, _ = step_once_ckpt(params, c1, s0 + 1, m_emb_i, b_i, mode_mean, mode_std, sf_i, sx_i, sn_i, sd_i, sz_i, bn24_i, ax_i, ph_i, mk_i, nf_i, a_i, rfe_i, cs_i, True)
            sup2 = eval_sup_ckpt(c2[0], b_i, mode_mean, mode_std, ax_i, ph_i, mk_i, nf_i, lx_i, ln_i, ld_i, bn36_i, a_i, rfe_i, cs_i, surf_xyz_cp=sx_i)

            mf = mk_i.astype(jnp.float32)[:, None]
            n_act = jnp.maximum(jnp.sum(mf), 1.0)
            l_prox = is_real_no_aux * mu_prox * jnp.sum(((c2[0] - x0_i) ** 2) * prox_w_j[0] * mf) / (n_act * 18.0)
            l_tot = 0.35 * sup1["j_sup"] + 0.65 * sup2["j_sup"] + l_prox
            return l_tot, (sup2["fe_max"], sup2["c_max"], sup2["j_raw"], sup2["j_fe_cap"], sup2["j_con_cap"])

        is_real = (jnp.arange(B) < n_r).astype(jnp.float32) * (1.0 - aux_active)
        lt_b, (fe_b, cm_b, jr_b, jfe_b, jcon_b) = jax.vmap(_run_one)(
            x0, base_b, sf_24, sxyz_24, snrm_24, sda_24, sze_24, bn_24, axc, phi, msk, nfp, a_b, reqs_b[:, 3], con_spec,
            l_xyz, l_nrm, l_da, bn_36, is_real, m_emb_b,
        )
        return jnp.mean(lt_b), {
            "loss": jnp.mean(lt_b), "fe": jnp.mean(fe_b), "c_max": jnp.mean(cm_b),
            "j_fe": jnp.mean(jfe_b), "j_con": jnp.mean(jcon_b),
            "feas": jnp.mean((jr_b <= 1e-6).astype(jnp.float32)),
        }

    @jax.jit
    def _train_step(params, p_ema_in, opt_st, r_idx, o_idx, sk):
        n_mb = int(args.microbatches)
        rmb = r_idx.shape[0] // n_mb
        omb = o_idx.shape[0] // n_mb
        vg = jax.value_and_grad(_mb_loss, has_aux=True)

        def _acc(carry, mi):
            la, ma, ga = carry
            sr = jax.lax.dynamic_slice_in_dim(r_idx, mi * rmb, rmb, axis=0)
            so = jax.lax.dynamic_slice_in_dim(o_idx, mi * omb, omb, axis=0)
            (li, mi_d), gi = vg(params, sr, so, jax.random.fold_in(sk, mi))
            ma_n = {k: ma[k] + mi_d[k] for k in ma}
            ga_n = jax.tree_util.tree_map(lambda a, b: a + b, ga, gi)
            return (la + li, ma_n, ga_n), None

        z_g = jax.tree_util.tree_map(jnp.zeros_like, params)
        z_m = {k: jnp.float32(0.0) for k in ("loss", "fe", "c_max", "j_fe", "j_con", "feas")}
        (_, m_sum, g_sum), _ = jax.lax.scan(_acc, (jnp.float32(0.0), z_m, z_g), jnp.arange(n_mb))
        inv = jnp.float32(1.0 / float(n_mb))
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv, 0.0), g_sum)
        met = {k: v * inv for k, v in m_sum.items()}
        ups, opt_st = opt.update(grads, opt_st, params)
        params = optax.apply_updates(params, ups)
        p_ema_out = jax.tree_util.tree_map(lambda e, p: 0.997 * e + 0.003 * p, p_ema_in, params)
        return params, p_ema_out, opt_st, met

    n_mb = int(args.microbatches)
    n_o = int(round(args.batch_size * float(args.ood_frac) / float(n_mb))) * n_mb
    n_o = max(n_mb, min(args.batch_size - n_mb, n_o))
    n_r = args.batch_size - n_o
    print(f"  Batch={args.batch_size} ({n_mb}x{args.batch_size//n_mb}): real={n_r}, OOD-cert={n_o} ({100.0*n_o/args.batch_size:.0f}%) | M_train={m_train} W={w_bptt}", flush=True)
    rng = np.random.default_rng(args.seed + 77)
    key = jax.random.PRNGKey(args.seed + 99)
    out_ckpt = Path(args.out_ckpt)

    hist_l, hist_fe, hist_cm, hist_fs = [], [], [], []
    for step in range(1, args.steps + 1):
        n_t = int(round(n_r * 0.65))
        n_reg = n_r - n_t
        n_qr = int(round(n_reg * 0.32))
        r_idx = jnp.asarray(
            np.concatenate([
                rng.choice(data["tight_tr"], n_t, replace=False),
                rng.choice(data["cs_tr"], n_reg - n_qr, replace=False),
                rng.choice(data["q_tr"], n_qr, replace=False, p=data["q_probs"]),
            ]),
            dtype=jnp.int32,
        )
        o_idx = jnp.asarray(rng.choice(data["o_n"], n_o, replace=False, p=data["o_probs"]), dtype=jnp.int32)
        key, sk = jax.random.split(key)
        p_v4, p_ema, opt_state, met = _train_step(p_v4, p_ema, opt_state, r_idx, o_idx, sk)
        hist_l.append(float(met["loss"])); hist_fe.append(float(met["fe"]))
        hist_cm.append(float(met["c_max"])); hist_fs.append(float(met["feas"]))
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            k_avg = min(len(hist_l), args.log_every)
            print(
                f"  step {step:5d}/{args.steps} ({step/max(time.time()-t0,1e-6):.2f} it/s) | loss={np.mean(hist_l[-k_avg:]):.2f} "
                f"(fe_c={float(met['j_fe']):.2f} con_c={float(met['j_con']):.2f}) | "
                f"fe={np.mean(hist_fe[-k_avg:]):.4f} c_max={np.mean(hist_cm[-k_avg:]):.3f} "
                f"feas={100*np.mean(hist_fs[-k_avg:]):.1f}% | {(time.time()-t0)/60:.1f}m",
                flush=True,
            )
        if args.save_every > 0 and (step % args.save_every == 0 or step == args.steps):
            info_s = _save_v4_ckpt(out_ckpt, p_ema, p_s1, cfg, cfg_s1, mode_mean, mode_std)
            if step == args.steps:
                print(f"[CA-AGLA v4 DONE] Saved {out_ckpt} ({info_s['size_bytes']/1048576:.2f} MiB, sha256={info_s['sha256'][:16]}...) in {(time.time()-t0)/60:.1f}m", flush=True)
    return 0


def eval_cood_v4(args) -> int:
    """Exact apples-to-apples evaluation of CA-AGLA v4 on frozen Constraint-OOD-Bench v1.0 (N=66)."""
    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    _ = jax.devices()
    from desc.equilibrium import Equilibrium

    from eval import constraint_ood_bench as cood
    from scripts.build_and_eval_constraint_ood_bench import _make_bn_target_fn_for_inst, _summarize_cood_records

    insts, _ = cood.load_constraint_ood_suite_npz(Path(args.cood_suite))
    order = sorted(range(len(insts)), key=lambda i: (insts[i].ncoils, insts[i].nfp))
    k_eval = int(args.k_eval)
    m_steps = int(args.m_steps)
    do_polish = bool(args.with_handoff)
    steps_keys = (0, 10, 40) if do_polish else (0,)
    opt_cgn = cood.make_frozen_constrained_f64_optimizer(p_bs=48, p_geom=48, n_inner=5, cg_iters=4, damping=0.05, dtype_str="float32") if do_polish else None

    pred_fn, samp_fn = v4.make_ca_agla_v4_predictor(
        Path(args.ckpt),
        m_steps=m_steps,
        k_draw=k_eval,
        k_keep=k_eval,
        temp_z0=float(args.temp_z0),
        tighten_loose_reqs=False,
        con_rank_weight=float(args.con_rank_weight),
        enforce_topology_guard=(k_eval > 1),
    )

    by_step_recs: dict[int, list[dict[str, Any]]] = {s: [] for s in steps_keys}
    t_all = time.time()
    for pos, idx in enumerate(order):
        inst = insts[idx]
        eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        bn_fn = None
        if inst.has_finite_beta:
            cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
            bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
        (cx0, cy0, cz0, cur0), info = pred_fn(
            inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils,
            seed=2000 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec,
        )
        init_ms = float(info["init_ms"])
        snaps = opt_cgn(inst, cx0, cy0, cz0, cur0, checkpoints=steps_keys) if (do_polish and opt_cgn is not None) else {0: (cx0, cy0, cz0, cur0, 0.0)}
        for st in steps_keys:
            cxs, cys, czs, curs, oms = snaps[st]
            ev = cood.verify_constraint_ood_exact_np(inst, cxs, cys, czs, curs, eq=eq, ax_xyz=ax_xyz)
            ev["init_ms"] = init_ms
            ev["opt_ms"] = float(oms)
            by_step_recs[st].append(ev)
        if (pos + 1) % 22 == 0 or (pos + 1) == len(order):
            s0_p = np.mean([r["comb_strict"] for r in by_step_recs[0]])
            s0_sc = np.mean([r["comb_score"] for r in by_step_recs[0]])
            print(f"  [{args.label:22s}] {pos+1:02d}/{len(order)} | s0={100*s0_p:.1f}% (sc={s0_sc:.3f}) ({time.time()-t_all:.1f}s)", flush=True)

    res: dict[str, Any] = {
        "method": str(args.label),
        "ckpt": str(args.ckpt),
        "precision": "FP32",
        "k_draw": k_eval,
        "m_steps": m_steps,
        "temp_z0": float(args.temp_z0),
        "bs_deriv_calls_step0": int(k_eval * m_steps),
        "elapsed_s": round(time.time() - t_all, 1),
        "by_step": {f"step_{s}": _summarize_cood_records(by_step_recs[s]) for s in steps_keys},
        "records": {f"step_{s}": by_step_recs[s] for s in steps_keys},
    }

    if args.with_multibasin:
        mb_picked = []
        for ax in cood.COOD_AXES:
            mb_picked.extend([i for i, x in enumerate(insts) if x.axis == ax][:2])
        mb_pass = {1: [], 4: [], 16: []}
        mb_ch = []
        n_any, n_multi = 0, 0
        for idx in mb_picked:
            inst = insts[idx]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            bn_fn = None
            if inst.has_finite_beta:
                cx_s, cy_s, cz_s, cur_s = rb.circular_offset_init(inst.r_cos, inst.z_sin, nfp=inst.nfp, ncoils=inst.ncoils, req_cp=float(inst.reqs[1]), minor_radius=inst.minor_radius, coil_order=7)
                bn_fn = _make_bn_target_fn_for_inst(inst, cx_s, cy_s, cz_s, cur_s)
            coils_k, _ = samp_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, K=16, seed=3000 + idx, minor_radius=inst.minor_radius, bn_target_fn=bn_fn, cood_spec=inst.spec)
            feas_pts = []
            for cx_j, cy_j, cz_j, cur_j in coils_k:
                ev_j = cood.verify_constraint_ood_exact_np(inst, cx_j, cy_j, cz_j, cur_j, eq=eq, ax_xyz=ax_xyz)
                if ev_j["comb_strict"]:
                    pts_u, _, _, _ = rb.eval_fourier_coils(cx_j, cy_j, cz_j, n_pts=64)
                    feas_pts.append(pts_u)
            c_ok = len(feas_pts)
            for kv in (1, 4, 16):
                mb_pass[kv].append(rb.pass_at_k_unbiased(16, c_ok, kv))
            if c_ok >= 1:
                n_any += 1
            if c_ok >= 2:
                n_multi += 1
                ds = [
                    rb.coilset_chamfer_distance(feas_pts[a], feas_pts[b], nfp=inst.nfp, sym=True, minor_radius=inst.minor_radius, n_arclength_pts=64)
                    for a in range(c_ok) for b in range(a + 1, c_ok)
                ]
                mb_ch.append(float(np.mean(ds)))
        res["constrained_multibasin"] = {
            "n_tasks": len(mb_picked),
            "pass_at_1": float(np.mean(mb_pass[1])),
            "pass_at_4": float(np.mean(mb_pass[4])),
            "pass_at_16": float(np.mean(mb_pass[16])),
            "n_any_valid": n_any,
            "n_multi_valid": n_multi,
            "feas_chamfer_mean_over_a": float(np.mean(mb_ch)) if mb_ch else 0.0,
            "feas_chamfer_max_over_a": float(np.max(mb_ch)) if mb_ch else 0.0,
        }

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    s0 = res["by_step"]["step_0"]["overall"]
    n_c0 = int(round(s0["comb_strict"] * s0["n"]))
    print(
        f"[COOD v4 {args.label}] comb_strict={100*s0['comb_strict']:.1f}% ({n_c0}/{s0['n']}) | "
        f"con={100*s0['con_strict']:.1f}% base={100*s0['base_phys_strict']:.1f}% | "
        f"score={s0['comb_score']:.3f} | 8g={100*s0['all_8_gates']:.1f}% | ms={s0['init_ms_med']:.1f}",
        flush=True,
    )
    by_ax = res["by_step"]["step_0"]["by_axis"]
    print("  by_axis: " + " | ".join(f"{k}:{100*v['comb_strict']:.1f}%" for k, v in by_ax.items()), flush=True)
    by_sp = res["by_step"]["step_0"]["by_split"]
    print("  by_split: " + " | ".join(f"{k}:{100*v['comb_strict']:.1f}%" for k, v in by_sp.items()), flush=True)
    if "step_40" in res["by_step"]:
        s40 = res["by_step"]["step_40"]["overall"]
        n_c40 = int(round(s40["comb_strict"] * s40["n"]))
        print(f"  step_40: comb={100*s40['comb_strict']:.1f}% ({n_c40}/{s40['n']}) score={s40['comb_score']:.3f} 8g={100*s40['all_8_gates']:.1f}%", flush=True)
    if "constrained_multibasin" in res:
        mb = res["constrained_multibasin"]
        print(f"  multibasin: Pass@1={100*mb['pass_at_1']:.1f}% Pass@4={100*mb['pass_at_4']:.1f}% Pass@16={100*mb['pass_at_16']:.1f}% chamfer={mb['feas_chamfer_mean_over_a']:.3f}a (max {mb['feas_chamfer_max_over_a']:.3f}a)", flush=True)
    return 0


def eval_geom_v11_v4(args) -> int:
    """Evaluate CA-AGLA v4 on frozen Geometry-OOD v1.1 (ID-60, OOD-64, Holdout-30, DESC-1000)."""
    import jax

    jax.config.update("jax_default_matmul_precision", "highest")
    _ = jax.devices()
    from desc.equilibrium import Equilibrium
    from scripts.eval_learned_regcoil_v11 import eval_suite_tier_a
    from scripts.run_phase3_id_ood_init_baselines import _summarize_eval_records, load_id_eval_instances

    pred_fn, samp_fn = v4.make_ca_agla_v4_predictor(
        Path(args.ckpt),
        m_steps=int(args.m_steps),
        k_draw=int(args.k_eval),
        k_keep=int(args.k_eval),
        temp_z0=float(args.temp_z0),
        tighten_loose_reqs=True,
        con_rank_weight=float(args.con_rank_weight),
        enforce_topology_guard=True,
        z0_zero=bool(getattr(args, "z0_zero", False)),
        x0_jitter_sigma=float(getattr(args, "x0_jitter_sigma", 0.0)),
        include_z0_zero=bool(getattr(args, "include_z0_zero", False)),
    )

    sk = str(args.geom_slice)
    res: dict[str, Any] = {
        "slice": sk,
        "ckpt": str(args.ckpt),
        "k_eval": int(args.k_eval),
        "temp_z0": float(args.temp_z0),
        "z0_zero": bool(getattr(args, "z0_zero", False)),
        "include_z0_zero": bool(getattr(args, "include_z0_zero", False)),
        "x0_jitter_sigma": float(getattr(args, "x0_jitter_sigma", 0.0)),
    }
    if sk == "id60":
        id_inst = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        res["id60"], _ = eval_suite_tier_a(id_inst, f"{args.label}-ID-TA", pred_fn, rb.make_frozen_jax_lm_optimizer(), checkpoints=(0, 5, 15, 40))
    elif sk.startswith("ood64_q"):
        qi = int(sk[-1])
        ood_inst, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        ord_idx = sorted(range(len(ood_inst)), key=lambda i: (ood_inst[i].r_cos.shape, int(ood_inst[i].nfp), int(ood_inst[i].ncoils)))
        sub_orig_idx = ord_idx[qi * 16 : (qi + 1) * 16]
        sub = [ood_inst[i] for i in sub_orig_idx]

        def _pred_global_seed(r_cos, z_sin, reqs, nfp, ncoils, seed=0, minor_radius=None):
            loc_i = int(seed) - 1000
            g_seed = 1000 + int(sub_orig_idx[loc_i]) if (0 <= loc_i < len(sub_orig_idx)) else int(seed)
            return pred_fn(r_cos, z_sin, reqs, nfp, ncoils, seed=g_seed, minor_radius=minor_radius)

        res[sk], _ = eval_suite_tier_a(sub, f"{args.label}-OOD-TA-q{qi}", _pred_global_seed, rb.make_frozen_jax_lm_optimizer(), checkpoints=(0, 5, 15, 40))
    elif sk == "holdout30":
        mb_d = np.load(paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz", allow_pickle=False)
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
            coils_k, _ = samp_fn(r_c, z_s, reqs_mb, nf, nc, K=16, seed=9000 + i_idx, minor_radius=a_mb)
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
        res["holdout30"] = rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
        print(f"  [Holdout-30 temp={args.temp_z0}] {res['holdout30']}", flush=True)
    elif sk == "desc1000":
        id_inst = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
        ood_inst, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
        id_map = {x.instance_id: i for i, x in enumerate(id_inst)}
        ood_map = {x.instance_id: i for i, x in enumerate(ood_inst)}
        all_by_id = {x.instance_id: x for x in (id_inst + ood_inst)}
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
            s_idx = id_map[kid] if kid in id_map else ood_map[kid]
            eq = Equilibrium(surface=rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym), check_orientation=False, ensure_nested=False)
            ax_xyz = rb.extract_magnetic_axis_xyz(eq)
            (cx0, cy0, cz0, cur0), info = pred_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + s_idx, minor_radius=inst.minor_radius)
            ev0 = rb.evaluate_coilset_desc_full(eq=eq, cx=cx0, cy=cy0, cz=cz0, currents=cur0, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True, axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin)
            recs_d["iter_0"].append({"instance_id": kid, "supported": True, "strict": ev0["strict"], "physically_valid_strict": ev0["physically_valid_strict"], "soft09": ev0["soft09"], "score": ev0["score"], "fe": ev0["max_normalized_field_error"], "violations": ev0["violations"], "linking_passed": ev0["linking"]["linking_passed"], "physical_gates": ev0["physical_gates"], "init_ms": float(info["init_ms"]), "opt_ms": 0.0, "mean_length_over_a": float(ev0["planarity"]["mean_length_over_a"])})
            for maxit in (400, 1000):
                cxf, cyf, czf, curf, oms = rb.run_frozen_desc_coil_opt(eq, cx0, cy0, cz0, cur0, reqs=inst.reqs, maxiter=maxit)
                evf = rb.evaluate_coilset_desc_full(eq=eq, cx=cxf, cy=cyf, cz=czf, currents=curf, reqs=inst.reqs, nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200, check_linking=True, check_outside_plasma=True, check_self_intersection=True, axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin)
                recs_d[f"iter_{maxit}"].append({"instance_id": kid, "supported": True, "strict": evf["strict"], "physically_valid_strict": evf["physically_valid_strict"], "soft09": evf["soft09"], "score": evf["score"], "fe": evf["max_normalized_field_error"], "violations": evf["violations"], "linking_passed": evf["linking"]["linking_passed"], "physical_gates": evf["physical_gates"], "init_ms": float(info["init_ms"]), "opt_ms": oms, "mean_length_over_a": float(evf["planarity"]["mean_length_over_a"])})
            r4, r1 = recs_d["iter_400"][-1], recs_d["iter_1000"][-1]
            print(f"  [DESC-1000 {kid:30s}] it0={ev0['score']:.3f}(fe={ev0['max_normalized_field_error']:.4f}) -> it400={r4['score']:.3f}(fe={r4['fe']:.4f}) -> it1000={r1['score']:.3f}(phys={r1['physically_valid_strict']},fe={r1['fe']:.4f},Lk={r1['linking_passed']})", flush=True)
        res["desc1000"] = {k: {"summary": _summarize_eval_records(v), "records": v} for k, v in recs_d.items()}
    else:
        raise ValueError(f"Unknown geom_slice={sk!r}")

    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"[GEOM v4 {sk}] Saved -> {out_p}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Train and evaluate minimal 3-equation CA-AGLA v4")
    ap.add_argument("--mode", choices=("train", "eval_cood", "eval_geom"), required=True)
    ap.add_argument("--stage1-v25-ckpt", default=str(paths.CHECKPOINTS_DIR / "agla_flow_v25.pkl"))
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--out-ckpt", default=str(paths.CHECKPOINTS_DIR / "ca_agla_v4.npz"))
    ap.add_argument("--joint-dataset", default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    ap.add_argument("--sidecar", default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    ap.add_argument("--ood-gen2-npz", default=str(paths.DATA_CACHE_DIR / "amp_flow_ood_cert_gen2frame.npz"))
    ap.add_argument("--use-gru", action="store_true")
    ap.add_argument("--d-model", type=int, default=192)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--n-heads", type=int, default=6)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--microbatches", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ood-frac", type=float, default=0.38)
    ap.add_argument("--m-train", type=int, default=24)
    ap.add_argument("--w-sup-fe", type=float, default=36.0)
    ap.add_argument("--w-sup-con", type=float, default=200.0)
    ap.add_argument("--exact-l1-con", type=float, default=0.45)
    ap.add_argument("--rho-max", type=float, default=200.0)
    ap.add_argument("--lam-max", type=float, default=80.0)
    ap.add_argument("--mu-prox", type=float, default=0.008)
    ap.add_argument("--bn-prob", type=float, default=0.55)
    ap.add_argument("--temp-min", type=float, default=0.8)
    ap.add_argument("--temp-max", type=float, default=1.4)
    ap.add_argument("--use-bf16", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=1000)
    # Eval flags
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--cood-suite", default=str(paths.DATA_CACHE_DIR / "constraint_ood_suite_v1.npz"))
    ap.add_argument("--label", default="ca_agla_v4")
    ap.add_argument("--m-steps", type=int, default=24)
    ap.add_argument("--k-eval", type=int, default=16)
    ap.add_argument("--temp-z0", type=float, default=1.0)
    ap.add_argument("--con-rank-weight", type=float, default=10.0)
    ap.add_argument("--with-handoff", action="store_true")
    ap.add_argument("--with-multibasin", action="store_true")
    ap.add_argument("--geom-slice", default="id60")
    ap.add_argument("--out-json", default=str(paths.ARTIFACTS_DIR / "eval_runs" / "ca_agla_v4_eval.json"))
    args = ap.parse_args()

    if args.mode == "train":
        return train_v4(args)
    if args.mode == "eval_cood":
        return eval_cood_v4(args)
    return eval_geom_v11_v4(args)


if __name__ == "__main__":
    raise SystemExit(main())
