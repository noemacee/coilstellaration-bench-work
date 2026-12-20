import argparse
import os
import pickle
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cuda,cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import numpy as np
import jax
import jax.numpy as jnp
import optax

import paths

paths.ensure_lib_on_path()

from train_coil_equiv_var import N_MAX, S_MAX, forward_var, init_var, make_var_tokens
from test_fresh_lm_var import coil_basis
from export_fresh_lm_var_v19 import (
    _effective_geom_reqs,
    _seg_proj_bidir_1d,
    _surf_cell_proj,
    closest_cp_cc_top2,
    eval_surf_30,
    make_metrics_checker_b,
    make_surf_geom,
    make_viol4_b,
    metrics_ok_x0_var,
    metrics_to_viol4_var,
    sym_mats_b,
)
from gen_lm_teacher_var_v2 import augment_fatness, sample_reqs_stratified


def _clamp_reqs_nn(reqs):
    return jnp.array([
        jnp.clip(reqs[0], jnp.float32(0.05), jnp.float32(2.0)),
        jnp.clip(reqs[1], jnp.float32(0.05), jnp.float32(2.5)),
        jnp.clip(reqs[2], jnp.float32(0.5), jnp.float32(12.0)),
        jnp.clip(reqs[3], jnp.float32(0.002), jnp.float32(1.0)),
    ], jnp.float32)


def _hinge_lin_quad(x, scale=0.03, cap=4.0):
    """Smooth hinge with linear slope near 0, quadratic growth, and smooth log cap for extreme outliers."""
    pos = jax.nn.softplus(x / scale) * scale
    quad = jnp.where(pos < 1.0, 0.5 * pos * pos, pos - 0.5)
    raw = 0.6 * pos + quad
    return jnp.where(raw < cap, raw, cap + jnp.log1p(jnp.maximum(raw - cap, 0.0)))


def make_var_loss_r04(n_th=24, n_ze=24, P_bs=40, P_cc=96, P_cv=192):
    """Exact half-period differentiable physics loss aligned with export_fresh_lm_var_v19's v4_30."""
    eval_surf = make_surf_geom(n_th, n_ze)
    B_bs, dB_bs, _, dt_bs = coil_basis(P_bs)
    B_cc, _, _, _ = coil_basis(P_cc)
    _, dB_cv, d2B_cv, _ = coil_basis(P_cv)
    M_tot = S_MAX * N_MAX * P_bs
    N_C0 = N_MAX * P_cc
    S_C = S_MAX * N_MAX
    c_i_idx = jnp.repeat(jnp.arange(N_MAX, dtype=jnp.int32), P_cc)
    sc_ids = jnp.arange(S_C, dtype=jnp.int32)[None, :]
    row_sc_off = jnp.arange(N_C0, dtype=jnp.int32) * S_C

    def loss_fn(cx, cy, cz, cur, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0):
        rc_n = (b_rcos / R0).reshape(45)
        zs_n = (b_zsin / R0).reshape(45)
        cm = jnp.stack([cx, cy, cz], axis=1) / R0
        ci = cur / R0

        (
            sx, sy, sz, sx1, sy1, sz1, nx, ny, nz, neg_S_pts,
            ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max,
        ) = eval_surf(rc_n, zs_n, nfp)
        R_sym, s_sign, mask_s = sym_mats_b(nfp, S_MAX)
        valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]

        req_cc, req_cp = _effective_geom_reqs(reqs)
        req_cv = jnp.maximum(reqs[2], 1e-3)
        req_fe = jnp.maximum(reqs[3], 1e-3)

        # 1. Biot-Savart field error on half-period [0, pi] surface (P_bs=40)
        c0x, c0y, c0z = cm[:, 0, :] @ B_bs, cm[:, 1, :] @ B_bs, cm[:, 2, :] @ B_bs
        dc0x, dc0y, dc0z = (
            (cm[:, 0, :] @ dB_bs) * dt_bs,
            (cm[:, 1, :] @ dB_bs) * dt_bs,
            (cm[:, 2, :] @ dB_bs) * dt_bs,
        )
        px = R_sym[:, 0, 0, None, None] * c0x + R_sym[:, 0, 1, None, None] * c0y
        py = R_sym[:, 1, 0, None, None] * c0x + R_sym[:, 1, 1, None, None] * c0y
        pz = R_sym[:, 2, 2, None, None] * c0z
        dlx = R_sym[:, 0, 0, None, None] * dc0x + R_sym[:, 0, 1, None, None] * dc0y
        dly = R_sym[:, 1, 0, None, None] * dc0x + R_sym[:, 1, 1, None, None] * dc0y
        dlz = R_sym[:, 2, 2, None, None] * dc0z
        I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

        If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, P_bs)).reshape(1, M_tot)
        udlx = dlx.reshape(1, M_tot) * If
        udly = dly.reshape(1, M_tot) * If
        udlz = dlz.reshape(1, M_tot) * If
        rx = sx - px.reshape(1, M_tot)
        ry = sy - py.reshape(1, M_tot)
        rz = sz - pz.reshape(1, M_tot)
        r2 = rx * rx + ry * ry + rz * rz + 1e-8
        r_inv = jax.lax.rsqrt(r2)
        r3_inv = r_inv * (r_inv * r_inv)
        Bx = jnp.sum((udly * rz - udlz * ry) * r3_inv, axis=1)
        By = jnp.sum((udlz * rx - udlx * rz) * r3_inv, axis=1)
        Bz = jnp.sum((udlx * ry - udly * rx) * r3_inv, axis=1)
        B_mag = jnp.sqrt(Bx * Bx + By * By + Bz * Bz + 1e-8)
        Bn_norm = (Bx * nx + By * ny + Bz * nz) / B_mag
        fe = jnp.sqrt(Bn_norm * Bn_norm + 1e-12)
        max_fe = jnp.max(fe)
        # Capped relative hinge keeps strong fe gradients on tight (0..2x) without drowning out cc/cp
        fe_pt = (fe - req_fe * 0.78) / req_fe
        fe_mx = (max_fe - req_fe * 0.81) / req_fe
        loss_fe = (
            jnp.mean(_hinge_lin_quad(fe_pt, 0.05, cap=2.5))
            + 2.5 * _hinge_lin_quad(fe_mx, 0.04, cap=3.0)
        )

        # 2. Continuous coil-to-plasma (_surf_cell_proj) & bidirectional top-2 coil-to-coil
        cc0x, cc0y, cc0z = cm[:, 0, :] @ B_cc, cm[:, 1, :] @ B_cc, cm[:, 2, :] @ B_cc
        apx = R_sym[:, 0, 0, None, None] * cc0x + R_sym[:, 0, 1, None, None] * cc0y
        apy = R_sym[:, 1, 0, None, None] * cc0x + R_sym[:, 1, 1, None, None] * cc0y
        apz = R_sym[:, 2, 2, None, None] * cc0z
        idx_cp, sc1, p1, ok1, sc2, p2, ok2, apx_1, apy_1, apz_1, c0x_1, c0y_1, c0z_1 = closest_cp_cc_top2(
            cc0x, cc0y, cc0z, apx, apy, apz, valid_sc, neg_S_pts, S_MAX, N_MAX, P_cc, c_i_idx, sc_ids, row_sc_off
        )

        cpx_v, cpy_v, cpz_v = apx_1[idx_cp], apy_1[idx_cp], apz_1[idx_cp]
        spx_v, spy_v, spz_v = _surf_cell_proj(
            sx1, sy1, sz1, ethx, ethy, ethz, ezex, ezey, ezez,
            dtx, dty, dtz, dzx, dzy, dzz, dth_max, dze_max, cpx_v, cpy_v, cpz_v
        )
        d_cp_s = jnp.sqrt((spx_v - cpx_v) ** 2 + (spy_v - cpy_v) ** 2 + (spz_v - cpz_v) ** 2 + 1e-8) / mr_unit
        min_cp = jnp.min(d_cp_s)
        loss_cp = (
            jnp.mean(_hinge_lin_quad((req_cp * 1.12 - d_cp_s) / req_cp, 0.03))
            + 2.5 * _hinge_lin_quad((req_cp * 1.12 - min_cp) / req_cp, 0.03)
        )

        v_i_flat = jnp.repeat(mask_c, P_cc)
        denom_i = jnp.maximum(jnp.sum(v_i_flat.astype(jnp.float32)), 1.0)

        dx1, dy1, dz1, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc1 * P_cc, p1, P_cc)
        act1 = v_i_flat & ok1
        d2_1 = dx1 * dx1 + dy1 * dy1 + dz1 * dz1
        d_cc1 = jnp.sqrt(jnp.where(act1, d2_1, 1e4) + 1e-8) / mr_unit
        min_cc1 = jnp.min(d_cc1)
        h_cc1 = _hinge_lin_quad((req_cc * 1.11 - d_cc1) / req_cc, 0.03)

        dx2, dy2, dz2, _, _ = _seg_proj_bidir_1d(c0x_1, c0y_1, c0z_1, apx_1, apy_1, apz_1, sc2 * P_cc, p2, P_cc)
        act2 = v_i_flat & ok2
        d2_2 = dx2 * dx2 + dy2 * dy2 + dz2 * dz2
        d_cc2 = jnp.sqrt(jnp.where(act2, d2_2, 1e4) + 1e-8) / mr_unit
        h_cc2 = _hinge_lin_quad((req_cc * 1.11 - d_cc2) / req_cc, 0.03)

        loss_cc = (
            jnp.sum(h_cc1 * act1.astype(jnp.float32)) / denom_i
            + 0.35 * (jnp.sum(h_cc2 * act2.astype(jnp.float32)) / denom_i)
            + 2.5 * _hinge_lin_quad((req_cc * 1.11 - min_cc1) / req_cc, 0.03)
        )

        # 3. High-res curvature (P_cv=192) + arclength uniformity regularization
        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        cr_norm = jnp.sqrt(cxx * cxx + cxy * cxy + cxz * cxz + 1e-8)
        cv_raw = (cr_norm / (spd2 * spd)) * mr_unit
        cv = jnp.where(mask_c[:, None], cv_raw, 0.0)
        max_cv = jnp.max(cv)
        denom_c = jnp.maximum(jnp.sum(mask_c.astype(jnp.float32)), 1.0)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        spd_rat = spd / mean_spd
        arc_pen = jnp.sum(jnp.mean((spd_rat - 1.0) ** 2, axis=-1) * mask_c.astype(jnp.float32)) / denom_c
        cusp_pen = jnp.sum(jnp.mean(jax.nn.relu(0.18 - spd_rat) ** 2, axis=-1) * mask_c.astype(jnp.float32)) / denom_c
        loss_cv = (
            jnp.sum(_hinge_lin_quad((cv - req_cv * 0.85) / req_cv, 0.03) * mask_c[:, None].astype(jnp.float32)) / (denom_c * P_cv)
            + 2.0 * _hinge_lin_quad((max_cv - req_cv * 0.87) / req_cv, 0.03)
            + 0.25 * arc_pen
            + 20.0 * cusp_pen
        )

        # Sweet-spot balanced weights: strong cc/cp for Stage 0 exits + strong fe for tight basins
        w_nfp = jnp.where(nfp == 5, 2.2, jnp.where(nfp == 4, 1.25, 1.0))
        w_tight = jnp.where(req_fe < 0.025, 1.6, 1.0)
        phys_l = (w_nfp * w_tight) * (7.0 * loss_fe + 14.0 * loss_cc + 12.0 * loss_cp + 6.0 * loss_cv)

        s0_ok = (
            (max_fe <= req_fe * 0.84)
            & (min_cc1 >= req_cc * 1.08)
            & (min_cp >= req_cp * 1.09)
            & (max_cv <= req_cv * 0.90)
        )
        return phys_l, s0_ok, max_fe

    return loss_fn


def build_balanced_groups(nfp_arr, nc_arr):
    weight_map = {
        (5, 4): 4.0,
        (4, 4): 1.6,
        (4, 5): 1.8,
        (3, 5): 1.8,
        (3, 6): 1.5,
        (4, 6): 1.4,
        (4, 7): 1.3,
        (4, 8): 1.3,
        (3, 4): 0.8,
        (5, 5): 0.8,
        (5, 6): 0.7,
        (5, 7): 0.6,
    }
    groups, weights = [], []
    for nf, nc in sorted(set(zip(nfp_arr.tolist(), nc_arr.tolist()))):
        idxs = np.where((nfp_arr == nf) & (nc_arr == nc))[0]
        if len(idxs) == 0:
            continue
        groups.append(idxs)
        weights.append(weight_map.get((int(nf), int(nc)), 0.45))
    probs = np.array(weights, dtype=np.float64)
    probs /= probs.sum()
    return groups, probs


def sample_balanced(groups, probs, rng, n):
    g_choices = rng.choice(len(groups), size=n, p=probs)
    return np.array([groups[g][rng.integers(0, len(groups[g]))] for g in g_choices], dtype=np.int64)


def filter_teacher_v4(v4_eval, brc, bzs, req, nfp, nc, cx, cy, cz, cu, chunk=512):
    """Filter teacher arrays on GPU to keep ONLY samples that strictly pass exact v4_30."""
    @jax.jit
    def check_batch(br, bz, bq, bnf, bnc, bx, by, bzz, bu):
        def one(r, z, q, nf, nc_, x, y, zz, u):
            R0 = jnp.maximum(jnp.abs(r[0, 4]), 0.1)
            rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
            _, _, _, _, mr_u, _ = make_var_tokens(r, z, q, nf, nc_)
            x0 = jnp.concatenate([(jnp.stack([x, y, zz], axis=1) / R0).reshape(N_MAX * 45), u / (1e5 * R0)])
            surf30 = eval_surf_30(rc_n, zs_n, nf)
            mask_c = jnp.arange(N_MAX, dtype=jnp.int32) < nc_
            R_sym, s_sign, mask_s = sym_mats_b(nf, S_MAX)
            valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
            return jnp.max(v4_eval(x0, q[:4], mr_u, surf30, (R_sym, s_sign, mask_s, mask_c, valid_sc)))
        return jax.vmap(one)(br, bz, bq, bnf, bnc, bx, by, bzz, bu)

    keep = np.zeros(len(req), dtype=bool)
    for start in range(0, len(req), chunk):
        end = min(start + chunk, len(req))
        bvs = np.asarray(check_batch(
            jnp.asarray(brc[start:end], jnp.float32),
            jnp.asarray(bzs[start:end], jnp.float32),
            jnp.asarray(req[start:end], jnp.float32),
            jnp.asarray(nfp[start:end], jnp.int32),
            jnp.asarray(nc[start:end], jnp.int32),
            jnp.asarray(cx[start:end], jnp.float32),
            jnp.asarray(cy[start:end], jnp.float32),
            jnp.asarray(cz[start:end], jnp.float32),
            jnp.asarray(cu[start:end], jnp.float32),
        ))
        keep[start:end] = np.isfinite(bvs) & (bvs <= 0.0)
    return keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=16000)
    ap.add_argument("--bs-teacher", type=int, default=64)
    ap.add_argument("--bs-phys", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--w-mse-c", type=float, default=120.0, help="O(1)-balanced coil Fourier MSE weight")
    ap.add_argument("--w-mse-i", type=float, default=20.0, help="O(1)-balanced coil current MSE weight")
    ap.add_argument("--w-phys", type=float, default=0.35, help="Scale on physics loss so MSE + physics are O(1) balanced")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=404)
    ap.add_argument("--teacher-new", type=str, default="")
    ap.add_argument("--pure-teacher", action="store_true", help="Use only --teacher-new (skip legacy mt/v2 teachers)")
    ap.add_argument("--init-ckpt", type=str, default="", help="Warm-start checkpoint (defaults to overnight_r04_var.pkl)")
    ap.add_argument("--hidden", type=int, default=512, help="Hidden dim (512 for warm-start; e.g. 320 with --scratch)")
    ap.add_argument("--scratch", action="store_true", help="Initialize fresh model of width --hidden instead of warm-starting")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    Path("/tmp/hq-jax-cache").mkdir(parents=True, exist_ok=True)
    jax.config.update("jax_compilation_cache_dir", "/tmp/hq-jax-cache")

    t0 = time.time()
    print("Devices:", jax.devices(), flush=True)

    dv = np.load(paths.data_cache("variable_shape_train.npz"))
    tr_mask = ~dv["is_holdout"]
    ho_mask = dv["is_holdout"]

    brc_tr = dv["boundary_r_cos"][tr_mask].astype(np.float32)
    bzs_tr = dv["boundary_z_sin"][tr_mask].astype(np.float32)
    req_tr = dv["reqs"][tr_mask].astype(np.float32)
    nfp_tr = dv["n_field_periods"][tr_mask].astype(np.int32)
    nc_tr = dv["n_coils_per_half_period"][tr_mask].astype(np.int32)
    tr_groups, tr_probs = build_balanced_groups(nfp_tr, nc_tr)

    # Exact DESC-aligned (40x21+40x20, P_bs=72, P_cc=224 midpoint, P_cv=336, 0.18 cusp) verifier for holdout validation
    eval_40p = make_surf_geom(40, 21, stagger=False)
    eval_40d = make_surf_geom(40, 20, stagger=True)
    ev_m40, _ = make_metrics_checker_b(S_MAX, N_MAX, 40, 21, 72, 224, 336, c2f_stride=4)
    v4_eval = make_viol4_b(S_MAX, N_MAX, 30, 30, 48, 112, 320)

    # Assemble 100%-certified teacher pool
    t_brc, t_bzs, t_req, t_nfp, t_nc = [], [], [], [], []
    t_cx, t_cy, t_cz, t_cu = [], [], [], []

    new_teacher_path = Path(args.teacher_new) if args.teacher_new else (paths.DATA_CACHE_DIR / "var_lm_teacher_r04.npz")
    if new_teacher_path.exists():
        dn = np.load(new_teacher_path)
        print(f"Loaded new teacher {new_teacher_path}: n={len(dn['reqs'])}", flush=True)
        reps = 1 if args.pure_teacher else 2
        for _ in range(reps):
            t_brc.append(dn["boundary_r_cos"].astype(np.float32))
            t_bzs.append(dn["boundary_z_sin"].astype(np.float32))
            t_req.append(dn["reqs"].astype(np.float32))
            t_nfp.append(dn["n_field_periods"].astype(np.int32))
            t_nc.append(dn["n_coils_per_half_period"].astype(np.int32))
            t_cx.append(dn["coil_x_n"].astype(np.float32))
            t_cy.append(dn["coil_y_n"].astype(np.float32))
            t_cz.append(dn["coil_z_n"].astype(np.float32))
            t_cu.append(dn["currents"].astype(np.float32))
    else:
        print(f"[WARN] New teacher {new_teacher_path} not found; filtering legacy teachers only.", flush=True)

    for leg_name in (() if args.pure_teacher else ("var_lm_teacher_mt.npz", "var_lm_teacher_v2.npz")):
        lp = paths.data_cache(leg_name)
        if not lp.exists():
            continue
        dl = np.load(lp)
        keep = filter_teacher_v4(
            v4_eval,
            dl["boundary_r_cos"], dl["boundary_z_sin"], dl["reqs"],
            dl["n_field_periods"], dl["n_coils_per_half_period"],
            dl["coil_x_n"], dl["coil_y_n"], dl["coil_z_n"], dl["currents"],
        )
        print(f"Filtered {leg_name}: {int(keep.sum())}/{len(keep)} strictly pass v4_30 ({keep.mean():.3f})", flush=True)
        if keep.any():
            t_brc.append(dl["boundary_r_cos"][keep].astype(np.float32))
            t_bzs.append(dl["boundary_z_sin"][keep].astype(np.float32))
            t_req.append(dl["reqs"][keep].astype(np.float32))
            t_nfp.append(dl["n_field_periods"][keep].astype(np.int32))
            t_nc.append(dl["n_coils_per_half_period"][keep].astype(np.int32))
            t_cx.append(dl["coil_x_n"][keep].astype(np.float32))
            t_cy.append(dl["coil_y_n"][keep].astype(np.float32))
            t_cz.append(dl["coil_z_n"][keep].astype(np.float32))
            t_cu.append(dl["currents"][keep].astype(np.float32))

    tb_rc = np.concatenate(t_brc, axis=0)
    tb_zs = np.concatenate(t_bzs, axis=0)
    tb_rq = np.concatenate(t_req, axis=0)
    tb_nf = np.concatenate(t_nfp, axis=0)
    tb_nc = np.concatenate(t_nc, axis=0)
    tb_cx = np.concatenate(t_cx, axis=0)
    tb_cy = np.concatenate(t_cy, axis=0)
    tb_cz = np.concatenate(t_cz, axis=0)
    tb_cu = np.concatenate(t_cu, axis=0)
    te_groups, te_probs = build_balanced_groups(tb_nf, tb_nc)
    print(f"Total certified teacher pool: {len(tb_rq)} samples ({time.time()-t0:.1f}s)", flush=True)

    # Strictly held-out stratified validation set (from variable_shape_train is_holdout==True; ZERO eval leakage!)
    # 256 relaxed-real loose + 256 real medium (fe>=0.025) + 256 real tight (0.004<=fe<0.025) = 768 holdout samples
    val_rng = np.random.default_rng(777)
    ho_brc = dv["boundary_r_cos"][ho_mask].astype(np.float32)
    ho_bzs = dv["boundary_z_sin"][ho_mask].astype(np.float32)
    ho_req = dv["reqs"][ho_mask].astype(np.float32)
    ho_nfp = dv["n_field_periods"][ho_mask].astype(np.int32)
    ho_nc = dv["n_coils_per_half_period"][ho_mask].astype(np.int32)
    ho_fe = ho_req[:, 3]
    ho_all = np.arange(len(ho_fe))
    ho_m = np.where(ho_fe >= 0.025)[0]
    ho_t = np.where((ho_fe >= 0.004) & (ho_fe < 0.025))[0]
    iv_l = val_rng.choice(ho_all, size=256, replace=len(ho_all) < 256)
    iv_m = val_rng.choice(ho_m, size=256, replace=len(ho_m) < 256)
    iv_t = val_rng.choice(ho_t, size=256, replace=len(ho_t) < 256)
    va_rq_l = ho_req[iv_l].copy()
    va_rq_l[:, 0] = np.minimum(va_rq_l[:, 0], val_rng.uniform(0.10, 0.72, size=256).astype(np.float32))
    va_rq_l[:, 1] = np.minimum(va_rq_l[:, 1], val_rng.uniform(0.05, 0.85, size=256).astype(np.float32))
    va_rq_l[:, 2] = np.maximum(va_rq_l[:, 2], np.exp(val_rng.uniform(np.log(2.0), np.log(12.0), size=256)).astype(np.float32))
    va_rq_l[:, 3] = np.exp(val_rng.uniform(np.log(0.10), np.log(0.55), size=256)).astype(np.float32)
    va_idx = np.concatenate([iv_l, iv_m, iv_t])
    va_brc_np = ho_brc[va_idx]
    va_bzs_np = ho_bzs[va_idx]
    va_req_np = np.concatenate([va_rq_l, ho_req[iv_m], ho_req[iv_t]], axis=0)
    va_nfp_np = ho_nfp[va_idx]
    va_nc_np = ho_nc[va_idx]

    va_brc = jnp.asarray(va_brc_np, jnp.float32)
    va_bzs = jnp.asarray(va_bzs_np, jnp.float32)
    va_req = jnp.asarray(va_req_np, jnp.float32)
    va_nfp = jnp.asarray(va_nfp_np, jnp.int32)
    va_nc = jnp.asarray(va_nc_np, jnp.int32)

    if args.scratch:
        print(f"Initializing fresh variable_shape model from scratch (h={args.hidden}, 4 blocks + 2 attns)...", flush=True)
        params = init_var(jax.random.PRNGKey(args.seed), h=args.hidden, n_blocks=4)
    else:
        if args.init_ckpt:
            init_ckpt = Path(args.init_ckpt).expanduser()
        elif (paths.CHECKPOINTS_DIR / "overnight_r04_var.pkl").exists():
            init_ckpt = paths.CHECKPOINTS_DIR / "overnight_r04_var.pkl"
        else:
            init_ckpt = paths.checkpoint("coil_equiv_var_v9_distill_best.pkl")
        print(f"Warm-starting from checkpoint: {init_ckpt}", flush=True)
        ckpt = pickle.load(open(init_ckpt, "rb"))
        params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params"])
    n_p = sum(int(x.size) for x in jax.tree_util.tree_leaves(params))
    print(f"Model parameters: {n_p:,}", flush=True)

    warmup = min(400, max(50, args.steps // 20))
    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.1,
        peak_value=args.lr,
        warmup_steps=warmup,
        decay_steps=args.steps,
        end_value=args.lr * 0.02,
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    var_loss_r04 = make_var_loss_r04(n_th=24, n_ze=24, P_bs=40, P_cc=96, P_cv=192)

    w_mse_c = jnp.float32(args.w_mse_c)
    w_mse_i = jnp.float32(args.w_mse_i)
    w_phys = jnp.float32(args.w_phys)

    def loss_one(p, r, z, q, nf, nc_, yx, yy, yz, yu, has_t):
        q_nn = _clamp_reqs_nn(q)
        cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q_nn, nf, nc_)
        phys_l, s0_ok, fe = var_loss_r04(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
        mf = mask_c.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mf), 1.0)
        mse_c = (
            jnp.sum(jnp.mean((cx - yx) ** 2, axis=-1) * mf)
            + jnp.sum(jnp.mean((cy - yy) ** 2, axis=-1) * mf)
            + jnp.sum(jnp.mean((cz - yz) ** 2, axis=-1) * mf)
        ) / (3.0 * denom * R0 * R0)
        mse_i = jnp.sum(((cur - yu) / (1e5 * R0)) ** 2 * mf) / denom
        # O(1)-balanced teacher supervision + physics (fixes 2000x MSE drowning from legacy r04!)
        tot = w_phys * phys_l + has_t * (w_mse_c * mse_c + w_mse_i * mse_i)
        return tot, s0_ok, fe

    @jax.jit
    def step_fn(p, st, br, bz, bq, bnf, bnc, bx, by, bzz, bu, ht):
        def bl(pp):
            ls, oks, fes = jax.vmap(
                lambda r, z, q, nf, nc_, x, y, zz, u, h: loss_one(pp, r, z, q, nf, nc_, x, y, zz, u, h)
            )(br, bz, bq, bnf, bnc, bx, by, bzz, bu, ht)
            return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))

        (l, aux), grads = jax.value_and_grad(bl, has_aux=True)(p)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_batch_fn(p, b_r, b_z, b_q, b_nf, b_nc):
        def one(r, z, q, nf, nc_):
            R0 = jnp.maximum(jnp.abs(r[0, 4]), 0.1)
            rc_n, zs_n = (r / R0).reshape(45), (z / R0).reshape(45)
            q_nn = _clamp_reqs_nn(q)
            cx, cy, cz, cur, mask_c, mr_u, _ = forward_var(p, r, z, q_nn, nf, nc_)
            x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(N_MAX * 45), cur / (1e5 * R0)])
            sp = eval_40p(rc_n, zs_n, nf)
            sd = eval_40d(rc_n, zs_n, nf)
            R_sym, s_sign, mask_s = sym_mats_b(nf, S_MAX)
            valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]
            mc, mp, mv, mf, msr = ev_m40(x0, mr_u, sp, (R_sym, s_sign, mask_s, mask_c, valid_sc), surf_dual=sd)
            v4 = metrics_to_viol4_var(mc, mp, mv, mf, msr, q[:4])
            ok0 = metrics_ok_x0_var(mc, mp, mv, mf, msr, q[:4])
            return v4, ok0

        return jax.vmap(one)(b_r, b_z, b_q, b_nf, b_nc)

    def val_fn(p):
        v4_chunks, ok_chunks = [], []
        val_bs = 64
        n_va = va_brc.shape[0]
        for i in range(0, n_va, val_bs):
            j = min(i + val_bs, n_va)
            v4_c, ok_c = val_batch_fn(p, va_brc[i:j], va_bzs[i:j], va_req[i:j], va_nfp[i:j], va_nc[i:j])
            v4_chunks.append(np.asarray(v4_c))
            ok_chunks.append(np.asarray(ok_c))
        v4s = np.concatenate(v4_chunks, axis=0)
        ok0s = np.concatenate(ok_chunks, axis=0)
        mx = np.max(v4s, axis=1)
        s0 = float(np.mean(ok0s.astype(np.float32)))
        s0_l = float(np.mean(ok0s[:256].astype(np.float32)))
        s0_m = float(np.mean(ok0s[256:512].astype(np.float32)))
        s0_t = float(np.mean(ok0s[512:].astype(np.float32)))
        pm = np.mean((v4s <= 0.0).astype(np.float32), axis=0)
        mlog = float(np.mean(np.log1p(np.maximum(mx, 0.0))))
        ml_l = float(np.mean(np.log1p(np.maximum(mx[:256], 0.0))))
        ml_m = float(np.mean(np.log1p(np.maximum(mx[256:512], 0.0))))
        ml_t = float(np.mean(np.log1p(np.maximum(mx[512:], 0.0))))
        return s0, (s0_l, s0_m, s0_t), pm, mlog, (ml_l, ml_m, ml_t)

    out_pkl = Path(args.out) if args.out else (paths.CHECKPOINTS_DIR / "overnight_r04_var.pkl")
    out_pkl.parent.mkdir(parents=True, exist_ok=True)

    # Evaluate baseline step 0
    s0_0, (s0l_0, s0m_0, s0t_0), pm_0, ml_0, (mll_0, mlm_0, mlt_0) = val_fn(params)
    best_score = float(s0_0) - 0.8 * float(ml_0)
    print(
        f"step     0 ({time.time()-t0:5.1f}s) | val_s0={float(s0_0):.3f} (L={float(s0l_0):.3f} M={float(s0m_0):.3f} T={float(s0t_0):.3f}) "
        f"mlog={float(ml_0):.4f} (L={float(mll_0):.3f} M={float(mlm_0):.3f} T={float(mlt_0):.3f}) score={best_score:.4f}",
        flush=True,
    )

    rng = np.random.default_rng(args.seed)
    bs_t = args.bs_teacher
    bs_p = args.bs_phys
    zero_x = np.zeros((bs_p, N_MAX, 15), dtype=np.float32)
    zero_u = np.zeros((bs_p, N_MAX), dtype=np.float32)
    ht_np = np.concatenate([np.ones(bs_t, dtype=np.float32), np.zeros(bs_p, dtype=np.float32)])
    ht_j = jnp.asarray(ht_np, jnp.float32)

    for s in range(1, args.steps + 1):
        it = sample_balanced(te_groups, te_probs, rng, bs_t)
        ip = sample_balanced(tr_groups, tr_probs, rng, bs_p)

        p_nf = nfp_tr[ip]
        p_nc = nc_tr[ip]
        p_rq = sample_reqs_stratified(rng, bs_p, p_nf, p_nc)
        # Half of pure-physics batch uses real unclipped train reqs (full benchmark support incl. req_cp<0.28),
        # half uses stratified L/M/T
        half_p = bs_p // 2
        base_q = req_tr[ip[:half_p]].copy()
        jit_f = np.exp(rng.uniform(-0.18, 0.18, size=(half_p, 4))).astype(np.float32)
        base_q *= jit_f
        p_rq[:half_p] = base_q
        # Apply fatness augmentation mainly on loose/medium samples so tight targets stay physically feasible
        is_lm = p_rq[:, 3] >= 0.03
        p_rc = brc_tr[ip].copy()
        p_zs = bzs_tr[ip].copy()
        if is_lm.any():
            p_rc[is_lm], p_zs[is_lm] = augment_fatness(p_rc[is_lm], p_zs[is_lm], rng, prob=0.40)
        if (~is_lm).any():
            p_rc[~is_lm], p_zs[~is_lm] = augment_fatness(p_rc[~is_lm], p_zs[~is_lm], rng, prob=0.10)

        br = np.concatenate([tb_rc[it], p_rc], axis=0)
        bz = np.concatenate([tb_zs[it], p_zs], axis=0)
        bq = np.concatenate([tb_rq[it], p_rq], axis=0)
        bnf = np.concatenate([tb_nf[it], p_nf], axis=0)
        bnc = np.concatenate([tb_nc[it], p_nc], axis=0)
        bx = np.concatenate([tb_cx[it], zero_x], axis=0)
        by = np.concatenate([tb_cy[it], zero_x], axis=0)
        bzz = np.concatenate([tb_cz[it], zero_x], axis=0)
        bu = np.concatenate([tb_cu[it], zero_u], axis=0)

        params, opt_state, l, (ok, fe) = step_fn(
            params, opt_state,
            jnp.asarray(br), jnp.asarray(bz), jnp.asarray(bq),
            jnp.asarray(bnf), jnp.asarray(bnc),
            jnp.asarray(bx), jnp.asarray(by), jnp.asarray(bzz), jnp.asarray(bu),
            ht_j,
        )

        if s == 1 or s % args.eval_every == 0 or s == args.steps:
            s0, (s0l, s0m, s0t), pm, ml, (mll, mlm, mlt) = val_fn(params)
            score = float(s0) - 0.8 * float(ml)
            saved = ""
            if score > best_score:
                best_score = score
                saved = " *BEST*"
                tmp_pkl = out_pkl.with_suffix(".pkl.tmp")
                with open(tmp_pkl, "wb") as f:
                    pickle.dump(
                        {
                            "params": jax.tree_util.tree_map(np.asarray, params),
                            "step": s,
                            "val_s0": float(s0),
                            "val_s0_lmt": [float(s0l), float(s0m), float(s0t)],
                            "val_mlog": float(ml),
                            "val_mlog_lmt": [float(mll), float(mlm), float(mlt)],
                            "val_score": best_score,
                        },
                        f,
                    )
                os.replace(tmp_pkl, out_pkl)
            print(
                f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(ok):.3f} | "
                f"val_s0={float(s0):.3f} (L={float(s0l):.3f} M={float(s0m):.3f} T={float(s0t):.3f}) "
                f"mlog={float(ml):.4f} (L={float(mll):.3f} M={float(mlm):.3f} T={float(mlt):.3f}) "
                f"score={score:.4f}{saved}",
                flush=True,
            )

    if not out_pkl.exists():
        with open(out_pkl, "wb") as f:
            pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": args.steps, "val_score": best_score}, f)
    print(f"Done. Best checkpoint saved to {out_pkl} (score={best_score:.4f}) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
