import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from scipy.optimize import minimize

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
chk30 = jax.jit(ns_c['check_feasible_30'])

cos_a, sin_a, dcos_th, dcos_ze, dsin_th, dsin_ze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 30, 30, 3)
P = 32
b_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(b_bs[0], jnp.float32), jnp.asarray(b_bs[1], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / P)
Pcc = 96
b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(b_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(b_cc[1], jnp.float32), jnp.asarray(b_cc[2], jnp.float32)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

def make_val_grad(rc_n, zs_n, reqs):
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

    def obj(xv, lam_m, rho):
        cm = xv[:225].reshape(5, 3, 15)
        ci = xv[225:] * 1e5
        ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
        acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
        acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
        aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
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
        fe = jnp.abs((Bx * nx + By * ny + Bz * nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
        curv = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10) / (spd * spd2)

        # Constraint violations (<= 0 feasible)
        g_cc = (req_cc * 1.02 - jnp.min(d_cc)) / req_cc
        g_cp = (req_cp * 1.02 - jnp.min(d_cp)) / req_cp
        g_cv = (jnp.max(curv) - req_cv * 0.98) / req_cv
        g_fe = (jnp.max(fe) - req_fe * 0.90) / req_fe
        gs = jnp.array([g_cc, g_cp, g_cv, g_fe])
        # Smooth ALM + mean fe + arc length
        alm = jnp.sum(jax.nn.relu(lam_m + rho * gs)**2 - lam_m**2) / (2.0 * rho)
        smooth_pen = 0.05 * jnp.mean((fe / req_fe)**2) + 2.0 * jnp.mean(jax.nn.relu(1.02 - d_cc / req_cc)**2) + 2.0 * jnp.mean(jax.nn.relu(1.02 - d_cp / req_cp)**2) + 2.0 * jnp.mean(jax.nn.relu(curv / req_cv - 0.98)**2)
        mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
        l_arc = 0.05 * jnp.mean(((spd - mean_spd) / mean_spd)**2)
        return alm + smooth_pen + l_arc, gs

    return obj

@jax.jit
def vg_fn(xv, lam_m, rho, rc_n, zs_n, reqs):
    obj = make_val_grad(rc_n, zs_n, reqs)
    (val, gs), grad = jax.value_and_grad(obj, has_aux=True)(xv, lam_m, rho)
    return val, grad, gs

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class Runner:
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        x = j_v14(brc, bzs, req)
        if not bool(chk30(x, rc_n, zs_n, req)):
            x_np = np.asarray(x, np.float64)
            lam_m = np.zeros(4, np.float32)
            rho = np.float32(10.0)
            for _ in range(4):
                def f_and_g(xv):
                    v, g, _ = vg_fn(jnp.asarray(xv, jnp.float32), jnp.asarray(lam_m), rho, rc_n, zs_n, req)
                    return float(v), np.asarray(g, np.float64)
                res = minimize(f_and_g, x_np, jac=True, method='L-BFGS-B', options={'maxiter': 15})
                x_np = res.x
                _, _, gs = vg_fn(jnp.asarray(x_np, jnp.float32), jnp.asarray(lam_m), rho, rc_n, zs_n, req)
                gs_np = np.asarray(gs)
                if np.all(gs_np <= 0.0) and bool(chk30(jnp.asarray(x_np, jnp.float32), rc_n, zs_n, req)):
                    break
                lam_m = np.maximum(0.0, lam_m + float(rho) * gs_np).astype(np.float32)
                rho = np.float32(min(float(rho) * 3.0, 1000.0))
            x = jnp.asarray(x_np, jnp.float32)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

m = Runner()
cache = {}
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'ALM + L-BFGS-B (from v14) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
