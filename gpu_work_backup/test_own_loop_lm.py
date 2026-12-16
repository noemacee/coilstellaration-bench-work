import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_distill as td
from train_flow_seed import sample_euler
from smooth_eqI_mod import smooth_offset_init
from export_flow_ctbv_v2 import check_feasible_mean

with open('/home/noe/coilstellaration-work/test_diag_stages.py') as f:
    src_d = f.read().split('specs_st =')[0]
ns_d = {}
exec(src_d, ns_d)
make_stage_diag = ns_d['make_stage_diag']

with open('/home/noe/coilstellaration-work/test_30_exit_rates.py') as f:
    src_c = f.read().split('pcg_16 =')[0]
ns_c = {}
exec(src_c, ns_c)
# Use MEAN field error on 30x30 for check_feasible_30_mean (no false positives, catches early convergence!)
cos_a30, sin_a30 = ns_c['cos_a30'], ns_c['sin_a30']
dcos_dth30, dcos_dze30 = ns_c['dcos_dth30'], ns_c['dcos_dze30']
dsin_dth30, dsin_dze30 = ns_c['dsin_dth30'], ns_c['dsin_dze30']
cos_ze30, sin_ze30 = ns_c['cos_ze30'], ns_c['sin_ze30']
B_cc30, B_bs30, dB_bs30, dt_30 = ns_c['B_cc30'], ns_c['B_bs30'], ns_c['dB_bs30'], ns_c['dt_30']
dB_cv30, d2B_cv30, mask_cc30 = ns_c['dB_cv30'], ns_c['d2B_cv30'], ns_c['mask_cc30']
R_sym, s_sym = ns_c['R_sym'], ns_c['s_sym']

def chk30_mean(xv, rc_n, zs_n, reqs):
    R_s, Z_s = cos_a30 @ rc_n, sin_a30 @ zs_n
    dR_th, dR_ze = dcos_dth30 @ rc_n, dcos_dze30 @ rc_n
    dZ_th, dZ_ze = dsin_dth30 @ zs_n, dsin_dze30 @ zs_n
    sx, sy, sz = (R_s * cos_ze30)[:, None], (R_s * sin_ze30)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze30, dR_th * sin_ze30, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze30 - R_s * sin_ze30, dR_ze * sin_ze30 + R_s * cos_ze30, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc30).reshape(1, 5 * 112), (cm[:, 1, :] @ B_cc30).reshape(1, 5 * 112), (cm[:, 2, :] @ B_cc30).reshape(1, 5 * 112)
    acx30 = (R_sym[:, 0:1, 0]*ccx + R_sym[:, 0:1, 1]*ccy + R_sym[:, 0:1, 2]*ccz).reshape(30, 112)
    acy30 = (R_sym[:, 1:2, 0]*ccx + R_sym[:, 1:2, 1]*ccy + R_sym[:, 1:2, 2]*ccz).reshape(30, 112)
    acz30 = (R_sym[:, 2:3, 0]*ccx + R_sym[:, 2:3, 1]*ccy + R_sym[:, 2:3, 2]*ccz).reshape(30, 112)
    acx, acy, acz = acx30.reshape(1, 30 * 112), acy30.reshape(1, 30 * 112), acz30.reshape(1, 30 * 112)
    idx_cc = jnp.argmin((ccx.T - acx)**2 + (ccy.T - acy)**2 + (ccz.T - acz)**2 + mask_cc30, axis=-1)
    cj, nq = idx_cc // 112, idx_cc % 112
    nq1 = (nq + 1) % 112
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jnp.clip(((ccx[0] - ax)*abx + (ccy[0] - ay)*aby + (ccz[0] - az)*abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0)
    dx_cc, dy_cc, dz_cc = ccx[0] - (ax + t_seg*abx), ccy[0] - (ay + t_seg*aby), ccz[0] - (az + t_seg*abz)
    min_cc = jnp.sqrt(jnp.min(dx_cc*dx_cc + dy_cc*dy_cc + dz_cc*dz_cc) + 1e-10) / mr_unit
    min_cp = jnp.sqrt(jnp.min((sx - acx)**2 + (sy - acy)**2 + (sz - acz)**2) + 1e-8) / mr_unit
    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv30, cm[:, 1, :] @ dB_cv30, cm[:, 2, :] @ dB_cv30
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv30, cm[:, 1, :] @ d2B_cv30, cm[:, 2, :] @ d2B_cv30
    cx_x, cx_y, cx_z = dcy*d2z - dcz*d2y, dcz*d2x - dcx*d2z, dcx*d2y - dcy*d2x
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    max_cv = jnp.max(jnp.sqrt(cx_x*cx_x + cx_y*cx_y + cx_z*cx_z + 1e-10) / (spd2 * jnp.sqrt(spd2))) * mr_unit
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs30).reshape(1, 5 * 40), (cm[:, 1, :] @ B_bs30).reshape(1, 5 * 40), (cm[:, 2, :] @ B_bs30).reshape(1, 5 * 40)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs30).reshape(1, 5 * 40) * dt_30, (cm[:, 1, :] @ dB_bs30).reshape(1, 5 * 40) * dt_30, (cm[:, 2, :] @ dB_bs30).reshape(1, 5 * 40) * dt_30
    px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * 40)
    py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * 40)
    pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * 40)
    dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * 40)
    dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * 40)
    dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * 40)
    I_rep = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), 40)[None, :]
    rx, ry, rz = sx - px, sy - py, sz - pz
    r2 = rx*rx + ry*ry + rz*rz + 1e-8
    wI = I_rep * (jax.lax.rsqrt(r2) / r2)
    Bx, By, Bz = jnp.sum((dly*rz - dlz*ry)*wI, 1, keepdims=True), jnp.sum((dlz*rx - dlx*rz)*wI, 1, keepdims=True), jnp.sum((dlx*ry - dly*rx)*wI, 1, keepdims=True)
    B_mag = jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
    fe_pt = jnp.abs(Bx*nx + By*ny + Bz*nz) / B_mag; mean_fe = jnp.mean(fe_pt); max_fe = jnp.max(fe_pt)
    return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (mean_fe <= reqs[3] * 0.68) & (max_fe <= reqs[3] * 1.20)

j_chk16 = jax.jit(check_feasible_mean)
j_chk30 = jax.jit(chk30_mean)

d16 = make_stage_diag(16, 16, 20, Pcc=80, Pcv=120, n_pcg=16)
d24 = make_stage_diag(24, 24, 32, Pcc=96, Pcv=144, n_pcg=16)
d30 = make_stage_diag(30, 30, 40, Pcc=112, Pcv=160, n_pcg=20)
j_d16_2 = jax.jit(lambda x, w, l, r, z, q: d16(x, w, l, r, z, q, 2))
j_d24_2 = jax.jit(lambda x, w, l, r, z, q: d24(x, w, l, r, z, q, 2))
j_d30_2 = jax.jit(lambda x, w, l, r, z, q: d30(x, w, l, r, z, q, 2))

ews = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/p_init_e2e_k3_wide_best.pkl', 'rb'))
e_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['p_init'])
e_s = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, 'dtype') else x, ews['stats'])
f_ckpt = pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/flow_phys_best.pkl', 'rb'))
f_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), f_ckpt['params'])
dx_std = jnp.asarray(f_ckpt['dx_std'], jnp.float32)
z_bank = jnp.asarray(f_ckpt['z_bank'], jnp.float32)

@jax.jit
def run_flow(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    fx, fy, fz, fc = sample_euler(f_p, brc, bzs, req, z_bank[0], dx_std, 4)
    return jnp.concatenate([(jnp.stack([fx, fy, fz], axis=1) / R0).reshape(225), fc / (1e5 * R0)])

@jax.jit
def run_ws(brc, bzs, req):
    cm, cur, _, _, _, _ = td.forward_ws_clip(e_p, e_s, brc, bzs, req, 9)
    return jnp.concatenate([cm.reshape(-1), cur / 1e5])

@jax.jit
def run_smooth(brc, bzs, req):
    cm, cur, _, _, _ = smooth_offset_init(brc, bzs, req, d_mult=1.25)
    return jnp.concatenate([cm.reshape(-1), cur / 1e5])

w1 = jnp.ones(4, jnp.float32)
lam1 = jnp.float32(0.05)

class LoopRunner:
    def __init__(self):
        self.d24_steps = []
        self.d30_steps = []
        self.restarts = []
        self.s0_exits = []
    def run(self, inp):
        brc = jnp.asarray(inp['boundary_r_cos'], jnp.float32)
        bzs = jnp.asarray(inp['boundary_z_sin'], jnp.float32)
        req = jnp.asarray(inp['requirement_metrics'], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0, 4]), 0.1))
        rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)

        x0 = run_flow(brc, bzs, req)
        if bool(j_chk16(x0, rc_n, zs_n, req)):
            self.s0_exits.append(1); self.d24_steps.append(0); self.d30_steps.append(0); self.restarts.append(0)
            cm = np.asarray(x0[:225]).reshape(5,3,15)*R0; ci = np.asarray(x0[225:])*1e5*R0
            return {'coil_x_n': cm[:,0,:], 'coil_y_n': cm[:,1,:], 'coil_z_n': cm[:,2,:], 'currents': ci}
        self.s0_exits.append(0)

        x = run_ws(brc, bzs, req)
        w, l = w1, lam1
        n24, n30, nrst = 0, 0, 0
        done = False
        # Loop d24 in 2-step chunks (up to 6 steps)
        for _ in range(3):
            x, w, l = j_d24_2(x, w, l, rc_n, zs_n, req)
            n24 += 2
            if bool(j_chk30(x, rc_n, zs_n, req)):
                done = True; break
        # Loop d30 in 2-step chunks (up to 8 steps)
        if not done:
            for _ in range(4):
                x, w, l = j_d30_2(x, w, l, rc_n, zs_n, req)
                n30 += 2
                if bool(j_chk30(x, rc_n, zs_n, req)):
                    done = True; break
        # Analytic smooth_offset_init restart if not converged!
        if not done:
            nrst = 1
            x_best = x
            x = run_smooth(brc, bzs, req)
            w, l = w1, lam1
            for _ in range(2):
                x, w, l = j_d24_2(x, w, l, rc_n, zs_n, req)
                n24 += 2
            for _ in range(3):
                x, w, l = j_d30_2(x, w, l, rc_n, zs_n, req)
                n30 += 2
                if bool(j_chk30(x, rc_n, zs_n, req)):
                    done = True; break
            if not done:
                x = x_best  # keep original if restart didn't pass either

        self.d24_steps.append(n24); self.d30_steps.append(n30); self.restarts.append(nrst)
        cm = np.asarray(x[:225]).reshape(5,3,15)*R0; ci = np.asarray(x[225:])*1e5*R0
        return {'coil_x_n': cm[:,0,:], 'coil_y_n': cm[:,1,:], 'coil_z_n': cm[:,2,:], 'currents': ci}

CACHE_DIR = Path.home() / 'coilstellaration-work' / 'eval_cache'
eval_by_s = {s: pickle.load(open(CACHE_DIR / f'fixed_shape_{s}_n20.pkl', 'rb')) for s in ('loose', 'medium', 'tight')}
m = LoopRunner()
all_inst, by_s = [], {}
for s in ('loose', 'medium', 'tight'):
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None)
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_inst.extend(bs.per_instance)
    by_s[s] = sm['strict_feasibility']
tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
est_ms = 4.0 + np.mean(m.d24_steps)*14.55 + np.mean(m.d30_steps)*27.48
print(f'OWN Loop LM + restart | strict={tot["strict_feasibility"]:.4f} mean={tot["mean"]:.4f} | L={by_s["loose"]:.3f} M={by_s["medium"]:.3f} T={by_s["tight"]:.3f}', flush=True)
print(f'Avg steps: s0_exit={np.mean(m.s0_exits):.3f}, d24={np.mean(m.d24_steps):.2f}, d30={np.mean(m.d30_steps):.2f}, restarts={np.mean(m.restarts):.3f} | est_ONNX_ms={est_ms:.1f}ms', flush=True)
