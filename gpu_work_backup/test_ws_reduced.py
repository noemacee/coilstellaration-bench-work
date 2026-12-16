import os, time, pickle
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
import train_step4_v3_nedo as base

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

# Surface grid (16x16) for winding surface & Biot-Savart
n_th_s, n_ze_s = 16, 16
cos_s, sin_s, dcos_dth_s, dcos_dze_s, dsin_dth_s, dsin_dze_s, cos_ze_s, sin_ze_s = precompute_halfperiod_surf(5, 9, n_th_s, n_ze_s, 3)
S = n_th_s * n_ze_s

# Coil quadrature P=24, Pcc=64
P = 24
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_pinv = jnp.asarray(np.linalg.pinv(np.asarray(bases_bs[0], np.float32).T).T, jnp.float32)  # (P, 15)
dt_w = jnp.float32(2.0 * np.pi / P)
th_p = jnp.asarray(np.linspace(0, 2 * np.pi, P, endpoint=False), jnp.float32)

Pcc = 64
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cc[1], jnp.float32), jnp.asarray(bases_cc[2], jnp.float32)
mask_cc = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

ms_b = jnp.arange(5, dtype=jnp.float32)[:, None]
ns_b = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
ze_init = jnp.asarray((np.arange(5, dtype=np.float32) + 0.5) * (np.pi / 15.0))

# Build winding surface Fourier coeffs on (16, 16) grid, damped to avoid concave pinch
th_w = np.linspace(0, 2 * np.pi, 16, endpoint=False, dtype=np.float32)
ze_w = np.linspace(0, np.pi / 3.0, 16, endpoint=False, dtype=np.float32)
THW, ZEW = np.meshgrid(th_w, ze_w, indexing='ij')
# Spectral damp for winding surface
damp_b = jnp.asarray(1.0 / (1.0 + 0.08 * (np.arange(5)[:, None]**2 + np.arange(-4, 5)[None, :]**2)), jnp.float32)

def eval_surf_rz(rc, zs, th, ze):
    # th: (5, P), ze: (5, P), rc/zs: (5, 9)
    ang = ms_b[None, None, :, :] * th[:, :, None, None] - ns_b[None, None, :, :] * (3.0 * ze[:, :, None, None])
    c = jnp.cos(ang); s = jnp.sin(ang)
    R = jnp.sum(c * rc[None, None, :, :], axis=(-2, -1))
    Z = jnp.sum(s * zs[None, None, :, :], axis=(-2, -1))
    dR_th = jnp.sum((-ms_b[None, None, :, :] * s) * rc[None, None, :, :], axis=(-2, -1))
    dZ_th = jnp.sum((ms_b[None, None, :, :] * c) * zs[None, None, :, :], axis=(-2, -1))
    # Outward poloidal normal
    nR = dZ_th
    nZ = -dR_th
    n_len = jnp.sqrt(nR * nR + nZ * nZ + 1e-8)
    nR, nZ = nR / n_len, nZ / n_len
    R_ctr = jnp.mean(R, axis=1, keepdims=True)
    Z_ctr = jnp.mean(Z, axis=1, keepdims=True)
    sgn = jnp.where(jnp.mean((R - R_ctr) * nR + (Z - Z_ctr) * nZ, axis=1, keepdims=True) >= 0, 1.0, -1.0)
    return R, Z, nR * sgn, nZ * sgn

# Reduced params u (55 floats):
# u[0:25]: phi_k(th) = ze_init[k] + a0 + a1*cos(th) + b1*sin(th) + a2*cos(2th) + b2*sin(2th)  (5x5=25)
# u[25:50]: d_k(th) = d_base + d0 + d1*cos(th) + e1*sin(th) + d2*cos(2th) + e2*sin(2th) (5x5=25)
# u[50:55]: currents (5)
harm_basis = jnp.stack([
    jnp.ones_like(th_p),
    jnp.cos(th_p), jnp.sin(th_p),
    jnp.cos(2.0 * th_p), jnp.sin(2.0 * th_p),
], axis=0)  # (5, P)

def u_to_coils(u, rc_d, zs_d, d_base):
    phi_c = ze_init[:, None] + u[:25].reshape(5, 5) @ harm_basis  # (5, P)
    d_c = d_base + u[25:50].reshape(5, 5) @ harm_basis  # (5, P)
    th_grid = jnp.broadcast_to(th_p[None, :], (5, P))
    R, Z, nR, nZ = eval_surf_rz(rc_d, zs_d, th_grid, phi_c)
    Rw = R + d_c * nR
    Zw = Z + d_c * nZ
    cx_p = Rw * jnp.cos(phi_c)
    cy_p = Rw * jnp.sin(phi_c)
    cz_p = Zw
    cm = jnp.stack([cx_p @ B_pinv, cy_p @ B_pinv, cz_p @ B_pinv], axis=1)  # (5, 3, 15)
    ci = u[50:55]
    return cm, ci

def solve_reduced(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n = (brc / R0).reshape(45)
    zs_n = (bzs / R0).reshape(45)
    rc_d = (brc / R0) * damp_b
    zs_d = (bzs / R0) * damp_b

    R_s, Z_s = cos_s @ rc_n, sin_s @ zs_n
    dR_th, dR_ze = dcos_dth_s @ rc_n, dcos_dze_s @ rc_n
    dZ_th, dZ_ze = dsin_dth_s @ zs_n, dsin_dze_s @ zs_n
    sx, sy, sz = (R_s * cos_ze_s)[:, None], (R_s * sin_ze_s)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze_s, dR_th * sin_ze_s, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze_s - R_s * sin_ze_s, dR_ze * sin_ze_s + R_s * cos_ze_s, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(req[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(req[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(req[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(req[3], 1e-3)
    d_base = req_cp * 1.35

    def res_fn(u, w):
        cm, ci = u_to_coils(u, rc_d, zs_d, d_base)
        ci_e5 = ci * 1e5
        c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * P), (cm[:, 1, :] @ B_bs).reshape(1, 5 * P), (cm[:, 2, :] @ B_bs).reshape(1, 5 * P)
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * P) * dt_w, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * P) * dt_w, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * P) * dt_w
        px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * P)
        py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * P)
        pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * P)
        dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * P)
        dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * P)
        dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * P)
        all_I = jnp.repeat((s_sym[:, None] * ci_e5[None, :]).reshape(-1), P)[None, :]
        dx, dy, dz = sx - px, sy - py, sz - pz
        d2 = dx*dx + dy*dy + dz*dz + 1e-8
        ww = all_I * (jax.lax.rsqrt(d2) / d2)
        Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*ww, 1, keepdims=True), jnp.sum((dlz*dx - dlx*dz)*ww, 1, keepdims=True), jnp.sum((dlx*dy - dly*dx)*ww, 1, keepdims=True)
        fe = ((Bx*nx + By*ny + Bz*nz) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8))[:, 0]

        ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
        acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
        acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
        aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
        c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
        a_sq = acxf*acxf + acyf*acyf + aczf*aczf
        s_sq = sx*sx + sy*sy + sz*sz
        d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc).reshape(5*Pcc, 30*Pcc), axis=-1) + 1e-8)
        d_cp = jnp.sqrt(jnp.min(jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0), axis=-1) + 1e-8)

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
        spd = jnp.sqrt(spd2)
        crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
        curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)

        r_fe = 0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
        r_cc = w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
        r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
        r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
        r_reg = 0.1 * u[:50]
        r_I = 0.05 * (ci - 1.0)
        return jnp.concatenate([r_fe, r_cc, r_cp, r_cv.reshape(-1), r_reg, r_I])

    u = jnp.zeros(55, jnp.float32).at[50:55].set(1.0)
    w = jnp.ones(4, jnp.float32)
    lam = jnp.float32(0.05)

    for _ in range(12):
        r0 = res_fn(u, w)
        c0 = 0.5 * jnp.sum(r0 * r0)
        J = jax.jacfwd(lambda uu: res_fn(uu, w))(u)
        A = J.T @ J + lam * jnp.eye(55, dtype=jnp.float32)
        g = J.T @ r0
        du = jnp.linalg.solve(A, -g)
        du = du * jnp.minimum(1.0, 0.5 / jnp.sqrt(jnp.sum(du * du) + 1e-12))
        u_try = u + du
        r1 = res_fn(u_try, w)
        c1 = 0.5 * jnp.sum(r1 * r1)
        acc = c1 < c0
        u = jnp.where(acc, u_try, u)
        lam = jnp.where(acc, jnp.maximum(lam * 0.4, 1e-3), jnp.minimum(lam * 3.5, 20.0))
        w = jnp.where(acc, jnp.minimum(w * 2.2, 600.0), w)

    cm, ci = u_to_coils(u, rc_d, zs_d, d_base)
    return cm[:, 0, :] * R0, cm[:, 1, :] * R0, cm[:, 2, :] * R0, ci * 1e5 * R0

j_solve = jax.jit(solve_reduced)

class Runner:
    def run(self, inp):
        cx, cy, cz, ci = j_solve(jnp.asarray(inp['boundary_r_cos'], jnp.float32), jnp.asarray(inp['boundary_z_sin'], jnp.float32), jnp.asarray(inp['requirement_metrics'], jnp.float32))
        return {'coil_x_n': np.asarray(cx), 'coil_y_n': np.asarray(cy), 'coil_z_n': np.asarray(cz), 'currents': np.asarray(ci)}

m = Runner()
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'Reduced 55-var Winding-Surface LM (12 steps) | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
