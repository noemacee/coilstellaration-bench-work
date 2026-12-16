import numpy as np
import jax, jax.numpy as jnp
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf

nfp = 3
n_th_p, n_ze_p = 10, 10
cos_p, sin_p, dcos_dth_p, dcos_dze_p, dsin_dth_p, dsin_dze_p, cos_ze_p, sin_ze_p = precompute_halfperiod_surf(5, 9, n_th_p, n_ze_p, nfp)

n_th_w, n_ze_w = 16, 16
th_w = np.linspace(0, 2*np.pi, n_th_w, endpoint=False, dtype=np.float32)
ze_w = np.linspace(0, 2*np.pi/nfp, n_ze_w, endpoint=False, dtype=np.float32)
TH_w, ZE_w = np.meshgrid(th_w, ze_w, indexing="ij")
ms_s = np.arange(5, dtype=np.float32)[:, None]
ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
ang_w = ms_s[None, None, :, :] * TH_w[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE_w[:, :, None, None])
cos_w = jnp.asarray(np.cos(ang_w).reshape(n_th_w * n_ze_w, 45))
sin_w = jnp.asarray(np.sin(ang_w).reshape(n_th_w * n_ze_w, 45))
cos_ze_w = jnp.asarray(np.cos(ZE_w).reshape(n_th_w, n_ze_w))
sin_ze_w = jnp.asarray(np.sin(ZE_w).reshape(n_th_w, n_ze_w))
th_w_j = jnp.asarray(TH_w, jnp.float32)

# Toroidal Fourier DFT on ze_w (16 pts on [0, 2pi/nfp)) -> 16 modes [-7..8]
ks_ze = np.arange(-7, 9, dtype=np.float32)
B_ze = np.where(ks_ze[:, None] < 0, np.sin((-ks_ze[:, None]) * nfp * ze_w[None, :]), np.cos(ks_ze[:, None] * nfp * ze_w[None, :])).astype(np.float32)
dB_ze = np.where(ks_ze[:, None] < 0, (-ks_ze[:, None] * nfp) * np.cos((-ks_ze[:, None]) * nfp * ze_w[None, :]), -(ks_ze[:, None] * nfp) * np.sin(ks_ze[:, None] * nfp * ze_w[None, :])).astype(np.float32)
B_ze_pinv = jnp.asarray(np.linalg.pinv(B_ze.T).T, jnp.float32)  # (16, 16): vals @ B_ze_pinv -> coeffs
dB_ze_j = jnp.asarray(dB_ze, jnp.float32)  # (16, 16): coeffs @ dB_ze_j -> d/dze at ze_w
ks_ze_neg = jnp.asarray(ks_ze < 0)
ks_ze_abs = jnp.asarray(np.abs(ks_ze) * nfp, jnp.float32)

# Replicated 3-period winding grid & surface current modes
modes = [(m, n) for m in range(0, 4) for n in range(-2, 3) if not (m == 0 and n <= 0)]
M_modes = len(modes)
modes_m = jnp.asarray([m for m, n in modes], jnp.float32)
modes_n = jnp.asarray([n * nfp for m, n in modes], jnp.float32)
reg_diag = jnp.asarray([1.0 + m**2 + (n * nfp)**2 for m, n in modes], jnp.float32)

# Rotation matrices for nfp=3
R_fp = jnp.asarray([[[np.cos(2*np.pi*k/nfp), -np.sin(2*np.pi*k/nfp), 0],
                     [np.sin(2*np.pi*k/nfp),  np.cos(2*np.pi*k/nfp), 0],
                     [0, 0, 1]] for k in range(nfp)], jnp.float32)  # (3, 3, 3)
all_W_th = jnp.asarray(np.tile(TH_w.reshape(-1), nfp), jnp.float32)  # (768,)
all_W_ze = jnp.asarray(np.concatenate([ZE_w.reshape(-1) + 2*np.pi*k/nfp for k in range(nfp)]), jnp.float32)
ang_modes = modes_m[:, None] * all_W_th[None, :] - modes_n[:, None] * all_W_ze[None, :]
dPhi_th_all = (modes_m[:, None] * np.cos(ang_modes)).astype(np.float32)  # (20, 768)
dPhi_ze_all = (-modes_n[:, None] * np.cos(ang_modes)).astype(np.float32)  # (20, 768)
dth_dze = np.float32((2 * np.pi / n_th_w) * (2 * np.pi / nfp / n_ze_w))

# Coil extraction grid (5 coils x 32 pts)
n_th_c = 32
th_c = np.linspace(0, 2 * np.pi, n_th_c, endpoint=False, dtype=np.float32)
th_c_j = jnp.asarray(th_c, jnp.float32)
B_c = np.asarray(base.precompute_bases(5, 9, n_modes=15, n_pts=n_th_c, n_th=4, n_ze=4, nfp=3)[0], np.float32)
ks_c = np.arange(-7, 8, dtype=np.float32)
filt_c = np.where(np.abs(ks_c) <= 4, 1.0, 0.0).astype(np.float32)
B_pinv_filt = jnp.asarray(np.linalg.pinv(B_c.T).T * filt_c[None, :], jnp.float32)  # (32, 15)
targets_phi = jnp.asarray((np.arange(5, dtype=np.float32) + 0.5) * (np.pi / (nfp * 5)), jnp.float32)

def solve_nescoil_jax(boundary_r_cos, boundary_z_sin, requirement_metrics, d_mult=1.35, lam_val=40.0):
    R0 = jnp.maximum(jnp.abs(boundary_r_cos[0, 4]), 0.1)
    rc_f = (boundary_r_cos / R0).reshape(45)
    zs_f = (boundary_z_sin / R0).reshape(45)

    # Plasma surface (10x10 half-period)
    R_p = (cos_p @ rc_f[:, None])[:, 0]
    Z_p = (sin_p @ zs_f[:, None])[:, 0]
    dR_th_p = (dcos_dth_p @ rc_f[:, None])[:, 0]
    dR_ze_p = (dcos_dze_p @ rc_f[:, None])[:, 0]
    dZ_th_p = (dsin_dth_p @ zs_f[:, None])[:, 0]
    dZ_ze_p = (dsin_dze_p @ zs_f[:, None])[:, 0]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_p * dZ_th_p)) + 1e-8)
    p_pts = jnp.stack([R_p * cos_ze_p, R_p * sin_ze_p, Z_p], axis=-1)  # (100, 3)
    eth_p = jnp.stack([dR_th_p * cos_ze_p, dR_th_p * sin_ze_p, dZ_th_p], axis=-1)
    eze_p = jnp.stack([dR_ze_p * cos_ze_p - R_p * sin_ze_p, dR_ze_p * sin_ze_p + R_p * cos_ze_p, dZ_ze_p], axis=-1)
    nv_p = jnp.cross(eth_p, eze_p)
    p_n = nv_p * jax.lax.rsqrt(jnp.sum(nv_p * nv_p, axis=-1, keepdims=True) + 1e-12)

    # Winding surface (16x16 per period)
    R_w0 = (cos_w @ rc_f[:, None])[:, 0].reshape(n_th_w, n_ze_w)
    Z_w0 = (sin_w @ zs_f[:, None])[:, 0].reshape(n_th_w, n_ze_w)
    R_ctr = jnp.mean(R_w0, axis=0)  # (16,)
    Z_ctr = jnp.mean(Z_w0, axis=0)  # (16,)
    dR = R_w0 - R_ctr[None, :]
    dZ = Z_w0 - Z_ctr[None, :]
    r_max = jnp.max(jnp.sqrt(dR * dR + dZ * dZ + 1e-8), axis=0)  # (16,)
    d_off = jnp.maximum(requirement_metrics[1], 0.5) * mr_unit * d_mult
    r_coil = r_max + d_off  # (16,)

    # Toroidal derivatives via B_ze
    c_Rctr = (R_ctr[None, :] @ B_ze_pinv)[0]
    c_Zctr = (Z_ctr[None, :] @ B_ze_pinv)[0]
    c_rcoil = (r_coil[None, :] @ B_ze_pinv)[0]
    dR_ctr_ze = (c_Rctr[None, :] @ dB_ze_j)[0]
    dZ_ctr_ze = (c_Zctr[None, :] @ dB_ze_j)[0]
    drcoil_ze = (c_rcoil[None, :] @ dB_ze_j)[0]

    R_w = R_ctr[None, :] + r_coil[None, :] * jnp.cos(th_w_j)
    Z_w = Z_ctr[None, :] + r_coil[None, :] * jnp.sin(th_w_j)
    dR_th_w = -r_coil[None, :] * jnp.sin(th_w_j)
    dZ_th_w = r_coil[None, :] * jnp.cos(th_w_j)
    dR_ze_w = dR_ctr_ze[None, :] + drcoil_ze[None, :] * jnp.cos(th_w_j)
    dZ_ze_w = dZ_ctr_ze[None, :] + drcoil_ze[None, :] * jnp.sin(th_w_j)

    w_pts_per = jnp.stack([R_w * cos_ze_w, R_w * sin_ze_w, Z_w], axis=-1).reshape(256, 3)
    w_rth_per = jnp.stack([dR_th_w * cos_ze_w, dR_th_w * sin_ze_w, dZ_th_w], axis=-1).reshape(256, 3)
    w_rze_per = jnp.stack([dR_ze_w * cos_ze_w - R_w * sin_ze_w, dR_ze_w * sin_ze_w + R_w * cos_ze_w, dZ_ze_w], axis=-1).reshape(256, 3)

    W_pts = jnp.einsum("fij,nj->fni", R_fp, w_pts_per).reshape(768, 3)
    W_rth = jnp.einsum("fij,nj->fni", R_fp, w_rth_per).reshape(768, 3)
    W_rze = jnp.einsum("fij,nj->fni", R_fp, w_rze_per).reshape(768, 3)

    # Biot-Savart kernel (100, 768, 3) -> G = cross(n_p, diff) * inv_r3 * dth_dze
    diff = p_pts[:, None, :] - W_pts[None, :, :]  # (100, 768, 3)
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    ww = (jax.lax.rsqrt(d2) / d2) * dth_dze  # (100, 768)
    # Note: dot(cross(K, diff), n_p) = dot(K, cross(diff, n_p))!
    G = jnp.cross(diff, p_n[:, None, :]) * ww[:, :, None]  # (100, 768, 3)
    G_flat = G.reshape(100, 768 * 3)

    b0 = (G_flat @ W_rth.reshape(768 * 3, 1))[:, 0]  # (100,)
    # K_modes: (20, 768, 3) -> (768*3, 20)
    K_modes = (dPhi_ze_all[:, :, None] * W_rth[None, :, :] - dPhi_th_all[:, :, None] * W_rze[None, :, :]).reshape(M_modes, 768 * 3).T
    A = G_flat @ K_modes  # (100, 20)

    H = A.T @ A + lam_val * jnp.diag(reg_diag)
    g_rhs = -(A.T @ b0[:, None])[:, 0]
    # 16-iter Jacobi-CG on 20x20 SPD
    inv_d = 1.0 / jnp.maximum(jnp.diag(H), 1e-3)
    c = jnp.zeros(M_modes, jnp.float32)
    r = g_rhs
    z = inv_d * r
    p = z
    rz = jnp.sum(r * z)
    for _ in range(16):
        Ap = jnp.sum(H * p[None, :], axis=1)
        pAp = jnp.sum(p * Ap)
        al = rz / jnp.maximum(pAp, 1e-10)
        c = c + al * p
        r = r - al * Ap
        z = inv_d * r
        rz_new = jnp.sum(r * z)
        p = z + (rz_new / jnp.maximum(rz, 1e-10)) * p
        rz = rz_new

    # Extract 5 coils via 6 Newton iters on Phi(th_c, ze_k) = targets_phi
    ze_k = jnp.broadcast_to(targets_phi[:, None], (5, 32))
    for _ in range(6):
        ang = modes_m[:, None, None] * th_c_j[None, None, :] - modes_n[:, None, None] * ze_k[None, :, :]
        f_val = (ze_k - targets_phi[:, None]) + jnp.sum(c[:, None, None] * jnp.sin(ang), axis=0)
        df_val = 1.0 + jnp.sum((c * (-modes_n))[:, None, None] * jnp.cos(ang), axis=0)
        ze_k = ze_k - f_val / jnp.clip(df_val, 0.25, 4.0)

    # Evaluate R_ctr, Z_ctr, r_coil at ze_k via Fourier basis
    ang_z = ks_ze_abs[:, None, None] * ze_k[None, :, :]
    B_zk = jnp.where(ks_ze_neg[:, None, None], jnp.sin(ang_z), jnp.cos(ang_z))  # (16, 5, 32)
    R_ctr_k = jnp.sum(c_Rctr[:, None, None] * B_zk, axis=0)
    Z_ctr_k = jnp.sum(c_Zctr[:, None, None] * B_zk, axis=0)
    r_coil_k = jnp.sum(c_rcoil[:, None, None] * B_zk, axis=0)

    Rk = R_ctr_k + r_coil_k * jnp.cos(th_c_j[None, :])
    Zk = Z_ctr_k + r_coil_k * jnp.sin(th_c_j[None, :])
    cx_pts = Rk * jnp.cos(ze_k)
    cy_pts = Rk * jnp.sin(ze_k)
    cz_pts = Zk

    cx_m = jnp.sum(cx_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cy_m = jnp.sum(cy_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cz_m = jnp.sum(cz_pts[:, :, None] * B_pinv_filt[None, :, :], axis=1)
    cm = jnp.stack([cx_m, cy_m, cz_m], axis=1)  # (5, 3, 15)
    cur = jnp.full((5,), 3e5, jnp.float32)
    return cm, cur, R0, rc_f, zs_f
