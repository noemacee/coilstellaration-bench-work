import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import least_squares

from leaderboard.src.backend import evaluate
import train_distill as td
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

cos_a, sin_a, dcos_th, dcos_ze, dsin_th, dsin_ze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 30, 30, 3)
P = 40
b_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(b_bs[0], jnp.float32), jnp.asarray(b_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P)
Pcc = 112
b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(b_cc[0], jnp.float32)
Pcv = 180
b_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
dB_cv, d2B_cv = jnp.asarray(b_cv[1], jnp.float32), jnp.asarray(b_cv[2], jnp.float32)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

def make_res_fn(rc_n, zs_n, reqs):
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_th @ rc_n, dcos_ze @ rc_n
    dZ_th, dZ_ze = dsin_th @ zs_n, dsin_ze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)
    s_sq = sx * sx + sy * sy + sz * sz

    def res(xv):
        cm = xv[:225].reshape(5, 3, 15)
        ci = xv[225:] * 1e5
        ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
        acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
        acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
        acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
        acxf, acyf, aczf = acx30.reshape(1, 30 * Pcc), acy30.reshape(1, 30 * Pcc), acz30.reshape(1, 30 * Pcc)
        c_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T
        a_sq = acxf * acxf + acyf * acyf + aczf * aczf
        d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + mask_flat).reshape(5 * Pcc, 30 * Pcc), axis=-1) + 1e-8)
        d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1) + 1e-8)

        c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * P), (cm[:, 1, :] @ B_coil).reshape(1, 5 * P), (cm[:, 2, :] @ B_coil).reshape(1, 5 * P)
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * P) * dt_w
        px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
        py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
        pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
        dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
        dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
        dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]
        dx, dy, dz = sx - px, sy - py, sz - pz
        d2 = dx * dx + dy * dy + dz * dz + 1e-8
        ww = all_I * (jax.lax.rsqrt(d2) / d2)
        Bx, By, Bz = jnp.sum((dly * dz - dlz * dy) * ww, 1, keepdims=True), jnp.sum((dlz * dx - dlx * dz) * ww, 1, keepdims=True), jnp.sum((dlx * dy - dly * dx) * ww, 1, keepdims=True)
        fe = ((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        curv = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10) / (spd * spd2)

        r_fe = 0.02 * (fe / req_fe) + 4.0 * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.85) / req_fe) / np.sqrt(900.0) * 10.0
        r_cc = 20.0 * jax.nn.relu((req_cc * 1.04 - d_cc) / req_cc)
        r_cp = 20.0 * jax.nn.relu((req_cp * 1.04 - d_cp) / req_cp)
        r_cv = (20.0 * jax.nn.relu((curv - req_cv * 0.94) / req_cv)).reshape(-1)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        r_arc = (0.2 * (spd - mean_spd) / mean_spd).reshape(-1)
        return jnp.concatenate([r_fe, r_cc, r_cp, r_cv, r_arc])
    return res

@jax.jit
def res_and_jac(xv, rc_n, zs_n, reqs):
    fn = make_res_fn(rc_n, zs_n, reqs)
    return fn(xv), jax.jacfwd(fn)(xv)

@jax.jit
def res_only(xv, rc_n, zs_n, reqs):
    return make_res_fn(rc_n, zs_n, reqs)(xv)

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews.get('p_init', ews.get('params')))
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
j_eqI = jax.jit(lambda rc, zs, q: (lambda cm, cur: jnp.concatenate([cm.reshape(-1), cur / 1e5]))(*td.forward_ws_clip(e_p, e_s, rc, zs, q, 9)[:2]))

eval_tight = pickle.load(open(Path.home() / 'coilstellaration-work/eval_cache/fixed_shape_tight_n20.pkl', 'rb'))[14:]

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x0 = np.asarray(j_eqI(brc, bzs, req), np.float64)
        ls = least_squares(
            lambda x: np.asarray(res_only(jnp.asarray(x, jnp.float32), rc_n, zs_n, req), np.float64),
            x0,
            jac=lambda x: np.asarray(res_and_jac(jnp.asarray(x, jnp.float32), rc_n, zs_n, req)[1], np.float64),
            method='trf',
            max_nfev=40,
        )
        x = ls.x
        cm_f = x[:225].reshape(5, 3, 15) * R0
        cur_f = x[225:] * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

preds, _ = evaluate.inference_model(model=Runner(), eval_datas=eval_tight, deadline=None)
bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
for i, inst in enumerate(bs.per_instance):
    v = inst.metric_scores.violations
    print(f'TRF tight[{14+i}] feas={inst.metric_scores.strictly_feasible} | cc={v["min_normalized_coil_to_coil_distance"]:.3f} cp={v["min_normalized_coil_to_plasma_distance"]:.3f} cv={v["max_normalized_coil_curvature"]:.3f} fe={v["max_normalized_field_error"]:.3f}', flush=True)
