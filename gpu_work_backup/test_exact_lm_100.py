import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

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

def make_exact_step(n_th=24, n_ze=24, P=32, Pcc=96, Pcv=144):
    cos_a, sin_a, dcos_th, dcos_ze, dsin_th, dsin_ze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    S = n_th * n_ze
    b_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
    B_coil, dB_coil = jnp.asarray(b_bs[0], jnp.float32), jnp.asarray(b_bs[1], jnp.float32)
    dt_w = jnp.float32(2.0 * np.pi / P)
    b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    B_cc = jnp.asarray(b_cc[0], jnp.float32)
    b_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    dB_cv, d2B_cv = jnp.asarray(b_cv[1], jnp.float32), jnp.asarray(b_cv[2], jnp.float32)
    mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)
    ks_m = np.arange(-7, 8, dtype=np.float32)
    spec_r = jnp.asarray(np.broadcast_to(0.008 * (1.0 + 0.05 * ks_m**2), (5, 3, 15)).reshape(225))

    def step_fn(xv, lam, w, rc_n, zs_n, reqs):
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

        def residuals(z, w):
            cm = z[:225].reshape(5, 3, 15)
            ci = z[225:] * 1e5
            ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
            acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
            acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
            aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
            c_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T
            a_sq = acxf * acxf + acyf * acyf + aczf * aczf
            d_cc = jnp.sqrt(jnp.min((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1) + 1e-8)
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

            r_fe = (0.02 * (fe / req_fe) + w[0] * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.82) / req_fe)) / np.sqrt(S)
            r_cc = (w[1] * jax.nn.relu((req_cc * 1.03 - d_cc) / req_cc)).reshape(-1)
            r_cp = w[2] * jax.nn.relu((req_cp * 1.03 - d_cp) / req_cp) / 4.0
            r_cv = (w[3] * jax.nn.relu((curv - req_cv * 0.96) / req_cv)).reshape(-1)
            mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
            r_arc = (1.0 * (spd - mean_spd) / mean_spd).reshape(-1)
            return jnp.concatenate([r_fe, r_cc, r_cp, r_cv, r_arc, spec_r * z[:225]])

        r, J = residuals(xv, w), jax.jacfwd(lambda z: residuals(z, w))(xv)
        A = J.T @ J
        A = A + (lam * jnp.diag(A) + 1e-4) * jnp.eye(230)
        g = J.T @ r
        dx = jnp.linalg.solve(A, -g)
        dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx*dx) + 1e-12))
        x_try = xv + dx
        c0 = jnp.sum(r*r)
        c1 = jnp.sum(residuals(x_try, w)**2)
        acc = c1 < c0
        xv = jnp.where(acc, x_try, xv)
        lam = jnp.where(acc, jnp.maximum(lam * 0.4, 1e-4), jnp.minimum(lam * 3.5, 50.0))
        w = jnp.where(acc, jnp.minimum(w * 2.0, 400.0), w)
        return xv, lam, w
    return jax.jit(step_fn)

st24 = make_exact_step(20, 20, 24, Pcc=80, Pcv=120)
st30 = make_exact_step(30, 30, 36, Pcc=112, Pcv=160)

v14_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v14_best.pkl', 'rb'))['params'])
j_v14 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v14_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}

class Runner:
    def __init__(self, fn): self.fn = fn
    def run(self, inputs):
        brc = jnp.asarray(inputs['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inputs['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inputs['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
        xf = self.fn(brc, bzs, req, rc_n, zs_n)
        cm_f = np.asarray(xf[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(xf[225:]) * 1e5 * R0
        return {'coil_x_n': cm_f[:,0,:], 'coil_y_n': cm_f[:,1,:], 'coil_z_n': cm_f[:,2,:], 'currents': cur_f}

def run_exact(rc, zs, q, rn, zn):
    x = j_v14(rc, zs, q)
    if bool(chk30(x, rn, zn, q)): return x
    lam = jnp.float32(0.05)
    w = jnp.array([8.0, 24.0, 24.0, 12.0], jnp.float32)
    for _ in range(6):
        x, lam, w = st24(x, lam, w, rn, zn, q)
        if bool(chk30(x, rn, zn, q)): return x
    for _ in range(8):
        x, lam, w = st30(x, lam, w, rn, zn, q)
        if bool(chk30(x, rn, zn, q)): return x
    return x

m = Runner(run_exact)
cache = {}
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
print(f'Exact 230x230 balanced LM | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
