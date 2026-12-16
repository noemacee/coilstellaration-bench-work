import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp

from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}

# Plasma surface grid (12x12)
cos_s, sin_s, dcos_dth_s, dcos_dze_s, dsin_dth_s, dsin_dze_s, cos_ze_s, sin_ze_s = precompute_halfperiod_surf(5, 9, 12, 12, 3)

# Winding surface grid on 1 half-period (16x16)
n_th_w, n_ze_w = 16, 16
th_w = np.linspace(0, 2 * np.pi, n_th_w, endpoint=False, dtype=np.float32)
ze_w = np.linspace(0, np.pi / 3.0, n_ze_w, endpoint=False, dtype=np.float32) + (np.pi / 3.0 / (2 * n_ze_w))
THW, ZEW = np.meshgrid(th_w, ze_w, indexing="ij")  # (16, 16)
thw_f = jnp.asarray(THW.reshape(-1))  # (256,)
zew_f = jnp.asarray(ZEW.reshape(-1))  # (256,)

# Plasma boundary Fourier evaluation on ze_w (at th_w)
ms_b = np.arange(5, dtype=np.float32)[:, None]
ns_b = np.arange(-4, 5, dtype=np.float32)[None, :]
ang_bw = ms_b[None, None, :, :] * THW[:, :, None, None] - ns_b[None, None, :, :] * (3.0 * ZEW[:, :, None, None])
cos_bw = jnp.asarray(np.cos(ang_bw).reshape(n_th_w, n_ze_w, 45))
sin_bw = jnp.asarray(np.sin(ang_bw).reshape(n_th_w, n_ze_w, 45))

# Current potential modes: m in [0..3], n in [-2..2], excluding (0,0) and negative-m duplicates (m=0, n<=0)
modes = []
for m in range(0, 4):
    for n in range(-2, 3):
        if m == 0 and n <= 0:
            continue
        modes.append((m, n))
K_modes = len(modes)
m_arr = jnp.asarray([m for m, n in modes], jnp.float32)  # (K,)
n3_arr = jnp.asarray([3.0 * n for m, n in modes], jnp.float32)  # (K,)
mode_reg = jnp.asarray([1.0 + 0.25 * (m**2 + n**2) for m, n in modes], jnp.float32)

# Precompute sin/cos of (m*thw - 3n*zew) on winding grid (256, K)
ang_phi = m_arr[None, :] * thw_f[:, None] - n3_arr[None, :] * zew_f[:, None]
cos_phi_w = jnp.cos(ang_phi)  # (256, K)

# Coil filament extraction grid (32 points in theta)
n_th_c = 32
th_c = jnp.asarray(np.linspace(0, 2 * np.pi, n_th_c, endpoint=False, dtype=np.float32))
ze_c_targets = jnp.asarray((np.arange(5, dtype=np.float32) + 0.5) * (np.pi / 15.0))  # (5,)
bases_c = base.precompute_bases(5, 9, n_modes=15, n_pts=n_th_c, n_th=4, n_ze=4, nfp=3)
B_pinv = jnp.asarray(np.linalg.pinv(np.asarray(bases_c[0], np.float32).T).T, jnp.float32)  # (32, 15)

# Plasma boundary Fourier evaluation at arbitrary (th_c, ze) for winding surface eval
def eval_winding_rz(rc_f, zs_f, d_off, th, ze):
    # th: (...), ze: (...)
    # Evaluate plasma boundary at (th, ze)
    ang = ms_b[None, :, :] * th[..., None, None] - ns_b[None, :, :] * (3.0 * ze[..., None, None])
    R_p = jnp.sum(jnp.cos(ang) * rc_f.reshape(5, 9), axis=(-2, -1))
    Z_p = jnp.sum(jnp.sin(ang) * zs_f.reshape(5, 9), axis=(-2, -1))
    # Axis/center at ze (average over th_c):
    ang0 = ms_b[None, None, :, :] * th_c[:, None, None, None] - ns_b[None, None, :, :] * (3.0 * ze[..., None, :, None, None] if False else 0.0)
    return R_p, Z_p

@jax.jit
def nescoil_solve(b_rcos, b_zsin, reqs, d_mult, reg_phi):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_f = (b_rcos / R0).reshape(45)
    zs_f = (b_zsin / R0).reshape(45)

    # Plasma surface (144, 3) & normals
    R_s, Z_s = cos_s @ rc_f, sin_s @ zs_f
    dR_th_s, dR_ze_s = dcos_dth_s @ rc_f, dcos_dze_s @ rc_f
    dZ_th_s, dZ_ze_s = dsin_dth_s @ zs_f, dsin_dze_s @ zs_f
    sx, sy, sz = (R_s * cos_ze_s)[:, None], (R_s * sin_ze_s)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th_s * cos_ze_s, dR_th_s * sin_ze_s, dZ_th_s
    ezex, ezey, ezez = dR_ze_s * cos_ze_s - R_s * sin_ze_s, dR_ze_s * sin_ze_s + R_s * cos_ze_s, dZ_ze_s
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th_s)) + 1e-8)
    d_off = reqs[1] * mr_unit * d_mult

    # Winding surface on (16, 16) grid: circular cross section around plasma center at each ze_w
    R_pw = jnp.einsum("ijk,k->ij", cos_bw, rc_f)  # (16, 16)
    Z_pw = jnp.einsum("ijk,k->ij", sin_bw, zs_f)
    R_ctr = jnp.mean(R_pw, axis=0, keepdims=True)  # (1, 16)
    Z_ctr = jnp.mean(Z_pw, axis=0, keepdims=True)
    r_max = jnp.max(jnp.sqrt((R_pw - R_ctr)**2 + (Z_pw - Z_ctr)**2 + 1e-8), axis=0, keepdims=True)  # (1, 16)
    r_w_ze = jnp.mean(r_max) + d_off  # constant minor radius torus with varying center (R_ctr(ze), Z_ctr(ze))

    # Fourier fit R_ctr(ze) and Z_ctr(ze) from 16 ze points (n=0, 1*3, 2*3) for smooth d/dze!
    ze_1d = zew_f[:n_ze_w]
    Rc_0 = jnp.mean(R_ctr)
    Rc_c1 = 2.0 * jnp.mean(R_ctr[0] * jnp.cos(3.0 * ze_1d))
    Zc_s1 = 2.0 * jnp.mean(Z_ctr[0] * jnp.sin(3.0 * ze_1d))

    def winding_pt_and_tan(th, ze):
        Rc = Rc_0 + Rc_c1 * jnp.cos(3.0 * ze)
        dRc = -3.0 * Rc_c1 * jnp.sin(3.0 * ze)
        Zc = Zc_s1 * jnp.sin(3.0 * ze)
        dZc = 3.0 * Zc_s1 * jnp.cos(3.0 * ze)
        Rw = Rc + r_w_ze * jnp.cos(th)
        Zw = Zc + r_w_ze * jnp.sin(th)
        dRw_th = -r_w_ze * jnp.sin(th)
        dZw_th = r_w_ze * jnp.cos(th)
        dRw_ze = dRc
        dZw_ze = dZc
        cz, sz_ = jnp.cos(ze), jnp.sin(ze)
        x = Rw * cz
        y = Rw * sz_
        z = Zw
        ex_th, ey_th, ez_th = dRw_th * cz, dRw_th * sz_, dZw_th
        ex_ze, ey_ze, ez_ze = dRw_ze * cz - Rw * sz_, dRw_ze * sz_ + Rw * cz, dZw_ze
        return x, y, z, ex_th, ey_th, ez_th, ex_ze, ey_ze, ez_ze

    wx, wy, wz, ex_th, ey_th, ez_th, ex_ze, ey_ze, ez_ze = winding_pt_and_tan(thw_f, zew_f)

    # Expand winding grid across 6 stellarator symmetries: (6, 256)
    # Note: K_0 dA = e_th, K_k dA = (-3n e_th - m e_ze) * cos_phi_w
    # Under symmetry R_sym[k], current transforms as s_sym[k] * R_sym[k] @ K
    wx6 = R_sym[:, 0, 0:1]*wx + R_sym[:, 0, 1:2]*wy + R_sym[:, 0, 2:3]*wz
    wy6 = R_sym[:, 1, 0:1]*wx + R_sym[:, 1, 1:2]*wy + R_sym[:, 1, 2:3]*wz
    wz6 = R_sym[:, 2, 0:1]*wx + R_sym[:, 2, 1:2]*wy + R_sym[:, 2, 2:3]*wz

    def rot_vec6(vx, vy, vz):
        rx = (R_sym[:, 0, 0:1]*vx + R_sym[:, 0, 1:2]*vy + R_sym[:, 0, 2:3]*vz) * s_sym[:, None]
        ry = (R_sym[:, 1, 0:1]*vx + R_sym[:, 1, 1:2]*vy + R_sym[:, 1, 2:3]*vz) * s_sym[:, None]
        rz = (R_sym[:, 2, 0:1]*vx + R_sym[:, 2, 1:2]*vy + R_sym[:, 2, 2:3]*vz) * s_sym[:, None]
        return rx.reshape(1, -1), ry.reshape(1, -1), rz.reshape(1, -1)

    ethx6, ethy6, ethz6 = rot_vec6(ex_th, ey_th, ez_th)
    ezex6, ezey6, ezez6 = rot_vec6(ex_ze, ey_ze, ez_ze)
    px, py, pz = wx6.reshape(1, -1), wy6.reshape(1, -1), wz6.reshape(1, -1)

    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2

    # Base field b0 from e_th
    cr_th_n = ((ethy6*dz - ethz6*dy)*nx + (ethz6*dx - ethx6*dz)*ny + (ethx6*dy - ethy6*dx)*nz) * inv_r3  # (144, 1536)
    cr_ze_n = ((ezey6*dz - ezez6*dy)*nx + (ezez6*dx - ezex6*dz)*ny + (ezex6*dy - ezey6*dx)*nz) * inv_r3  # (144, 1536)
    b0 = jnp.sum(cr_th_n, axis=1)  # (144,)

    # Mode matrix M: (144, K)
    c6 = jnp.tile(cos_phi_w, (6, 1))  # (1536, K)
    M_th = cr_th_n @ c6  # (144, K)
    M_ze = cr_ze_n @ c6  # (144, K)
    M = (-n3_arr[None, :]) * M_th - m_arr[None, :] * M_ze

    A = M.T @ M + reg_phi * jnp.mean(jnp.diag(M.T @ M) + 1e-8) * jnp.diag(mode_reg)
    phi = jnp.linalg.solve(A, -(M.T @ b0))  # (K,)

    # Extract 5 coil contours Phi(th_c, ze) = ze_c_targets[j] using 5 Newton steps
    th_grid = jnp.broadcast_to(th_c[None, :], (5, n_th_c))
    ze_grid = jnp.broadcast_to(ze_c_targets[:, None], (5, n_th_c))
    for _ in range(5):
        ang = m_arr[None, None, :] * th_grid[:, :, None] - n3_arr[None, None, :] * ze_grid[:, :, None]
        val = ze_grid + jnp.sum(phi[None, None, :] * jnp.sin(ang), axis=-1) - ze_c_targets[:, None]
        dval = 1.0 - jnp.sum((phi * n3_arr)[None, None, :] * jnp.cos(ang), axis=-1)
        dval = jnp.where(jnp.abs(dval) < 0.2, 0.2, dval)
        ze_grid = ze_grid - jnp.clip(val / dval, -0.05, 0.05)

    cx_p, cy_p, cz_p, *_ = winding_pt_and_tan(th_grid, ze_grid)
    cm = jnp.stack([cx_p @ B_pinv, cy_p @ B_pinv, cz_p @ B_pinv], axis=1) * R0
    cur = jnp.full((5,), 3e5 * R0, jnp.float32)
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

class Runner:
    def __init__(self, dm, rp): self.args = (jnp.float32(dm), jnp.float32(rp))
    def run(self, inputs):
        cx, cy, cz, cur = nescoil_solve(
            jnp.asarray(inputs["boundary_r_cos"], jnp.float32),
            jnp.asarray(inputs["boundary_z_sin"], jnp.float32),
            jnp.asarray(inputs["requirement_metrics"], jnp.float32),
            *self.args
        )
        return {"coil_x_n": np.asarray(cx), "coil_y_n": np.asarray(cy), "coil_z_n": np.asarray(cz), "currents": np.asarray(cur)}

for dm, rp in [(1.15, 0.05), (1.25, 0.05), (1.25, 0.20), (1.35, 0.10)]:
    m = Runner(dm, rp)
    all_inst, s_strs, cache = [], [], {}
    for s in ("loose", "medium", "tight"):
        preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=cache)
        sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
        all_inst.extend(bs.per_instance)
        s_strs.append(f"{s[0]}={sm['strict_feasibility']:.2f}")
    tot = scoring.aggregate_instances(all_inst, config.SCORING_SETTINGS)
    print(f"NESCOIL(dm={dm}, rp={rp}) | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} ({' '.join(s_strs)})", flush=True)
