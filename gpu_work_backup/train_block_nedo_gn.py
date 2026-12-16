import pickle, time, glob, sys
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
from train_phys_wide import sample_wide_reqs
from train_dense_nn import forward_dense, dense_physics_loss, stats as dense_stats
from train_nedo_gn import g16, g24, init_nedo
from export_pcg_v2 import R_sym, s_sym, eye5, diag_reg, spec_r

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_dense_1024_20k.pkl", "rb") as f:
    ws = pickle.load(f)
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, dense_stats)

files = sorted(glob.glob(str(Path.home() / "coilstellaration-work" / "data_cache" / "wide_teacher_w*.npz")))
datas = [np.load(f) for f in files]
wt_brc = np.concatenate([d["b_rcos"] for d in datas], 0)
wt_bzs = np.concatenate([d["b_zsin"] for d in datas], 0)
wt_mr = np.concatenate([d["mr"] for d in datas], 0)
wt_rq = np.concatenate([d["reqs"] for d in datas], 0)
wt_cx = np.concatenate([d["cx"] for d in datas], 0)
wt_cy = np.concatenate([d["cy"] for d in datas], 0)
wt_cz = np.concatenate([d["cz"] for d in datas], 0)
wt_ci = np.concatenate([d["ci"] for d in datas], 0)
print(f"Loaded {wt_brc.shape[0]} wide_teacher samples", flush=True)

ks = np.arange(-7, 8, dtype=np.float32)
spec_scale_cm = jnp.asarray(np.broadcast_to(1.0 / (1.0 + 0.5 * ks**2), (5, 3, 15)).reshape(225))
spec_scale = jnp.concatenate([spec_scale_cm * 0.2, jnp.full((5,), 0.05, jnp.float32)])
diag_reg_blk = diag_reg[:225].reshape(5, 45)

def compute_block_gn(xv, wv, rc_n, zs_n, reqs, gr):
    R_s, Z_s = gr["cos_a"] @ rc_n, gr["sin_a"] @ zs_n
    dR_th, dR_ze = gr["dcos_dth"] @ rc_n, gr["dcos_dze"] @ rc_n
    dZ_th, dZ_ze = gr["dsin_dth"] @ zs_n, gr["dsin_dze"] @ zs_n
    sx, sy, sz = (R_s * gr["cos_ze"])[:, None], (R_s * gr["sin_ze"])[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * gr["cos_ze"], dR_th * gr["sin_ze"], dZ_th
    ezex, ezey, ezez = dR_ze * gr["cos_ze"] - R_s * gr["sin_ze"], dR_ze * gr["sin_ze"] + R_s * gr["cos_ze"], dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    req_cc, req_cp = jnp.maximum(reqs[0], 1e-3) * mr_unit, jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv, req_fe = jnp.maximum(reqs[2], 1e-3) / mr_unit, jnp.maximum(reqs[3], 1e-3)
    s_sq = sx * sx + sy * sy + sz * sz
    S, P, Pcc, Pcv, dt_w = gr["S"], gr["P"], gr["Pcc"], gr["Pcv"], gr["dt_w"]
    B_cc, B_coil, dB_coil, dB_cv, d2B_cv = gr["B_cc"], gr["B_coil"], gr["dB_coil"], gr["dB_cv"], gr["d2B_cv"]

    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
    acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
    acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
    acxf, acyf, aczf = acx.reshape(1, 30 * Pcc), acy.reshape(1, 30 * Pcc), acz.reshape(1, 30 * Pcc)
    c_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T
    a_sq = acxf * acxf + acyf * acyf + aczf * aczf
    idx_cc = jax.lax.stop_gradient(jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + gr["mask_flat"]).reshape(5, Pcc, 30 * Pcc), axis=-1))
    idx_cp = jax.lax.stop_gradient(jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1))

    # FE + J_fe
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
    inv_r3 = jax.lax.rsqrt(d2) / d2
    crx, cry, crz = dly * dz - dlz * dy, dlz * dx - dlx * dz, dlx * dy - dly * dx
    ww = all_I * inv_r3
    Bx, By, Bz = jnp.sum(crx * ww, axis=1, keepdims=True), jnp.sum(cry * ww, axis=1, keepdims=True), jnp.sum(crz * ww, axis=1, keepdims=True)
    B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
    inv_B = jax.lax.rsqrt(B2)
    Bn = Bx * nx + By * ny + Bz * nz
    fe = (Bn * inv_B)[:, 0]
    r_fe = 0.02 * (fe / req_fe) + wv * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.85) / req_fe)
    dr_dfe = (0.02 / req_fe + wv * jnp.where(jnp.abs(fe) > req_fe * 0.85, 1.0 / req_fe, 0.0))[:, None]
    c_b = Bn * inv_B / B2
    ux, uy, uz = (nx * inv_B - c_b * Bx) * dr_dfe, (ny * inv_B - c_b * By) * dr_dfe, (nz * inv_B - c_b * Bz) * dr_dfe
    ucr = ux * crx + uy * cry + uz * crz
    J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
    gdx, gdy, gdz = (dy * uz - dz * uy) * ww, (dz * ux - dx * uz) * ww, (dx * uy - dy * ux) * ww
    coef = 3.0 * ucr * ww / d2
    gpx, gpy, gpz = coef * dx - (uy * dlz - uz * dly) * ww, coef * dy - (uz * dlx - ux * dlz) * ww, coef * dz - (ux * dly - uy * dlx) * ww
    gpx_k, gpy_k, gpz_k = gpx.reshape(S, 6, 5 * P), gpy.reshape(S, 6, 5 * P), gpz.reshape(S, 6, 5 * P)
    gdx_k, gdy_k, gdz_k = gdx.reshape(S, 6, 5 * P), gdy.reshape(S, 6, 5 * P), gdz.reshape(S, 6, 5 * P)
    gc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gpx_k + R_sym[None, :, 1, 0:1] * gpy_k + R_sym[None, :, 2, 0:1] * gpz_k, axis=1)
    gc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gpx_k + R_sym[None, :, 1, 1:2] * gpy_k + R_sym[None, :, 2, 1:2] * gpz_k, axis=1)
    gc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gpx_k + R_sym[None, :, 1, 2:3] * gpy_k + R_sym[None, :, 2, 2:3] * gpz_k, axis=1)
    gdc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gdx_k + R_sym[None, :, 1, 0:1] * gdy_k + R_sym[None, :, 2, 0:1] * gdz_k, axis=1) * dt_w
    gdc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gdx_k + R_sym[None, :, 1, 1:2] * gdy_k + R_sym[None, :, 2, 1:2] * gdz_k, axis=1) * dt_w
    gdc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gdx_k + R_sym[None, :, 1, 2:3] * gdy_k + R_sym[None, :, 2, 2:3] * gdz_k, axis=1) * dt_w
    J_x = (gc0x.reshape(S * 5, P) @ B_coil.T + gdc0x.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
    J_y = (gc0y.reshape(S * 5, P) @ B_coil.T + gdc0y.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
    J_z = (gc0z.reshape(S * 5, P) @ B_coil.T + gdc0z.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
    J_fe_blk = jnp.stack([J_x, J_y, J_z], axis=2).reshape(S, 5, 45).transpose(1, 2, 0)  # (5, 45, S)
    H_fe_blk = jnp.matmul(J_fe_blk, J_fe_blk.transpose(0, 2, 1))  # (5, 45, 45)
    g_fe_blk = jnp.matmul(J_fe_blk, jnp.broadcast_to(r_fe[None, :, None], (5, S, 1)))[:, :, 0]  # (5, 45)
    H_ci = J_ci_fe.T @ J_ci_fe + jnp.eye(5, dtype=jnp.float32) * (0.04 + 0.05)
    g_ci = (J_ci_fe.T @ r_fe[:, None])[:, 0]

    # Curvature (already 5 x 45 x 45)
    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
    cr_norm = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
    curv = cr_norm / (spd * spd2)
    r_cv = wv * jax.nn.relu((curv - req_cv * 0.95) / req_cv)
    w_cv_act = jnp.where(curv > req_cv * 0.95, wv / req_cv, 0.0)
    inv_s3 = w_cv_act / (cr_norm * spd * spd2)
    vx, vy, vz = crx_cv * inv_s3, cry_cv * inv_s3, crz_cv * inv_s3
    gd2x, gd2y, gd2z = vy * dcz - vz * dcy, vz * dcx - vx * dcz, vx * dcy - vy * dcx
    coef_cv = 3.0 * w_cv_act * curv / spd2
    gdx_cv, gdy_cv, gdz_cv = (d2cy * vz - d2cz * vy) - coef_cv * dcx, (d2cz * vx - d2cx * vz) - coef_cv * dcy, (d2cx * vy - d2cy * vx) - coef_cv * dcz
    J_cv_n = jnp.stack([gdx_cv[:,:,None]*dB_cv.T[None]+gd2x[:,:,None]*d2B_cv.T[None], gdy_cv[:,:,None]*dB_cv.T[None]+gd2y[:,:,None]*d2B_cv.T[None], gdz_cv[:,:,None]*dB_cv.T[None]+gd2z[:,:,None]*d2B_cv.T[None]], axis=2).reshape(5, Pcv, 45)
    H_cv_blk = jnp.matmul(J_cv_n.transpose(0, 2, 1), J_cv_n)
    g_cv_blk = jnp.matmul(J_cv_n.transpose(0, 2, 1), r_cv[:, :, None])[:, :, 0]

    # CP (already 5 x 45 x 45)
    cp_k, cp_j, cp_q = idx_cp // Pcc // 5, (idx_cp // Pcc) % 5, idx_cp % Pcc
    dpx, dpy, dpz = sx[:, 0] - acxf[0, idx_cp], sy[:, 0] - acyf[0, idx_cp], sz[:, 0] - aczf[0, idx_cp]
    d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
    r_cp = wv * jax.nn.relu((req_cp * 1.03 - d_cp) / req_cp)
    gcp_s = jnp.where(d_cp < req_cp * 1.03, wv / req_cp / d_cp, 0.0)
    gcpx, gcpy, gcpz = gcp_s * dpx, gcp_s * dpy, gcp_s * dpz
    Rk = R_sym[cp_k]
    g_cp_prim = jnp.stack([Rk[:,0,0]*gcpx+Rk[:,1,0]*gcpy+Rk[:,2,0]*gcpz, Rk[:,0,1]*gcpx+Rk[:,1,1]*gcpy+Rk[:,2,1]*gcpz, Rk[:,0,2]*gcpx+Rk[:,1,2]*gcpy+Rk[:,2,2]*gcpz], axis=-1)
    J_cp_45 = (g_cp_prim[:, :, None] * B_cc[:, cp_q].T[:, None, :]).reshape(S, 45)
    m_cp = eye5[cp_j].T[:, :, None]
    J_cp_blk = m_cp * J_cp_45[None, :, :]
    H_cp_blk = jnp.matmul(J_cp_blk.transpose(0, 2, 1), J_cp_blk)
    g_cp_blk = jnp.matmul(J_cp_blk.transpose(0, 2, 1), (m_cp[:, :, 0] * r_cp[None, :])[:, :, None])[:, :, 0]

    # CC (5 x Pcc x 45 per-coil diagonal block)
    cj, nq = idx_cc // Pcc, idx_cc % Pcc
    nq1 = (nq + 1) % Pcc
    sym_k, prim_j = cj // 5, cj % 5
    ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
    abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
    cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
    t_seg = jax.lax.stop_gradient(jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0))
    dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
    d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
    r_cc = wv * jax.nn.relu((req_cc * 1.03 - d_cc) / req_cc)  # (5, Pcc)
    gcc_s = jnp.where(d_cc < req_cc * 1.03, -wv / req_cc / d_cc, 0.0)
    g_cc_pt = jnp.stack([gcc_s * dx_cc, gcc_s * dy_cc, gcc_s * dz_cc], axis=-1)
    J_cc_i_blk = (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :]).reshape(5, Pcc, 45)
    H_cc_blk = jnp.matmul(J_cc_i_blk.transpose(0, 2, 1), J_cc_i_blk)
    g_cc_blk = jnp.matmul(J_cc_i_blk.transpose(0, 2, 1), r_cc[:, :, None])[:, :, 0]

    H_blk = H_fe_blk + H_cv_blk + H_cp_blk + H_cc_blk
    g_blk = g_fe_blk + g_cv_blk + g_cp_blk + g_cc_blk + (spec_r[:225].reshape(5, 45)**2) * xv[:225].reshape(5, 45)
    diag_blk = jnp.diagonal(H_blk, axis1=1, axis2=2)
    H_blk = H_blk + jnp.eye(45, dtype=jnp.float32)[None, :, :] * (0.05 * jnp.maximum(diag_blk, 1e-2) * diag_reg_blk + (spec_r[:225].reshape(5, 45)**2))[:, :, None]

    # 15-iter batched Jacobi-CG on (5, 45, 45)
    inv_d = 1.0 / jnp.maximum(jnp.diagonal(H_blk, axis1=1, axis2=2), 1e-3)
    b_blk = -g_blk
    x_b = jnp.zeros_like(b_blk)
    r_b = b_blk
    z_b = inv_d * r_b
    p_b = z_b
    rz_b = jnp.sum(r_b * z_b, axis=-1, keepdims=True)
    for _ in range(15):
        Ap_b = jnp.matmul(H_blk, p_b[:, :, None])[:, :, 0]
        pAp_b = jnp.sum(p_b * Ap_b, axis=-1, keepdims=True)
        al = jnp.where(pAp_b > 1e-10, rz_b / jnp.maximum(pAp_b, 1e-10), 0.0)
        x_b = x_b + al * p_b
        r_b = r_b - al * Ap_b
        z_b = inv_d * r_b
        rz_new = jnp.sum(r_b * z_b, axis=-1, keepdims=True)
        bt = jnp.where(rz_b > 1e-10, rz_new / jnp.maximum(rz_b, 1e-10), 0.0)
        p_b = z_b + jnp.clip(bt, 0.0, 10.0) * p_b
        rz_b = rz_new

    # 6-iter CG on 5x5 currents
    x_i = jnp.zeros(5, jnp.float32)
    r_i = -g_ci
    p_i = r_i
    rr_i = jnp.sum(r_i * r_i)
    for _ in range(6):
        Ap_i = jnp.sum(H_ci * p_i[None, :], axis=1)
        al_i = rr_i / (jnp.sum(p_i * Ap_i) + 1e-12)
        x_i = x_i + al_i * p_i
        r_i = r_i - al_i * Ap_i
        rr_new_i = jnp.sum(r_i * r_i)
        p_i = r_i + (rr_new_i / (rr_i + 1e-12)) * p_i
        rr_i = rr_new_i

    dx_blk = jnp.clip(jnp.concatenate([x_b.reshape(225), x_i]), -0.8, 0.8)
    d_vec = jnp.concatenate([diag_blk.reshape(225), jnp.diag(H_ci)])
    stats_feat = jnp.array([
        jnp.mean(jnp.abs(fe)) / req_fe, jnp.max(jnp.abs(fe)) / req_fe,
        jnp.min(d_cc) / req_cc, jnp.min(d_cp) / req_cp,
        jnp.max(curv) / req_cv, jnp.log1p(wv),
    ], dtype=jnp.float32)
    return jax.lax.stop_gradient(dx_blk), jax.lax.stop_gradient(d_vec), jax.lax.stop_gradient(stats_feat)

def forward_blk_nedo(np_p, dx_blk, d_vec, prev_dx, stats_feat):
    log_d = (jnp.log1p(jnp.maximum(d_vec, 0.0)) - 3.0) * 0.25
    x_in = jnp.concatenate([dx_blk, log_d, prev_dx, stats_feat])
    h = jax.nn.silu(base.lin(np_p["in"], x_in))
    for blk in np_p["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    dx_corr = base.lin(np_p["out"], h) * spec_scale
    gate = jax.nn.softplus(np_p["alpha"] - 2.0)
    dx = gate * dx_blk + dx_corr
    dx = dx * jnp.minimum(1.0, 0.5 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
    return dx

p_init_frozen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])

def solve_blk_nedo(params, b_rcos, b_zsin, reqs):
    cm, cur, R0 = forward_dense(p_init_frozen, st, b_rcos, b_zsin, reqs)
    rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    sched = [(g16, 1.0, 0), (g16, 2.5, 1), (g24, 6.0, 2), (g24, 15.0, 3)]
    for gr, wv, step_idx in sched:
        dx_blk, d_vec, s_feat = compute_block_gn(xv, jnp.float32(wv), rc_n, zs_n, reqs, gr)
        prog = jnp.array([step_idx / 3.0, float(step_idx < 2), float(step_idx >= 2), reqs[0], reqs[1], reqs[3]], jnp.float32)
        dx = forward_blk_nedo(params, dx_blk, d_vec, prev_dx, jnp.concatenate([s_feat, prog]))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    ci_f = xv[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    Nw = wt_brc.shape[0]
    params = init_nedo(jax.random.PRNGKey(8181), in_dim=230*3 + 12, h=384, n_layers=3)

    rng = np.random.default_rng(9090)
    B = 64
    def sample_batch():
        idx = rng.integers(0, N, size=B // 2)
        widx = rng.integers(0, Nw, size=B // 2)
        return {
            "b_rcos": jnp.asarray(np.concatenate([train["boundary_r_cos"][idx], wt_brc[widx]], 0)),
            "b_zsin": jnp.asarray(np.concatenate([train["boundary_z_sin"][idx], wt_bzs[widx]], 0)),
            "mr": jnp.asarray(np.concatenate([train["minor_radius"][idx], wt_mr[widx]], 0)),
            "reqs": jnp.asarray(np.concatenate([sample_wide_reqs(rng, B // 2), wt_rq[widx]], 0)),
            "t_cx": jnp.asarray(wt_cx[widx]), "t_cy": jnp.asarray(wt_cy[widx]),
            "t_cz": jnp.asarray(wt_cz[widx]), "t_ci": jnp.asarray(wt_ci[widx]),
        }

    val_rng = np.random.default_rng(777)
    val_b = {
        "b_rcos": jnp.asarray(val["boundary_r_cos"][:128]),
        "b_zsin": jnp.asarray(val["boundary_z_sin"][:128]),
        "mr": jnp.asarray(val["minor_radius"][:128]),
        "reqs": jnp.asarray(sample_wide_reqs(val_rng, 128)),
    }

    opt = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adamw(optax.cosine_decay_schedule(2e-4, 8000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch, use_mse=True):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_blk_nedo(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        l_phys, aux = dense_physics_loss(batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi, batch["reqs"], n_coil_pts=48, n_th=20, n_ze=20)
        if use_mse:
            m = B // 2
            l_mse = jnp.mean((px[m:] - batch["t_cx"])**2 + (py[m:] - batch["t_cy"])**2 + (pz[m:] - batch["t_cz"])**2) + jnp.mean(((pi[m:] - batch["t_ci"]) / 1e5)**2)
            return l_phys + 0.5 * l_mse, aux
        return l_phys, aux

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b, True)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b, False)

    best_val = 1e9
    print("Training Block-NeDO-GN (5x45x45 + 5x5 CG, K=4, 8,000 steps, GPU 5)...", flush=True)
    for s in range(1, 8001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 1000 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            if vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "block_nedo_gn_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "step": s, "val": vl_f}, f)
            print(f"  step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={float(vaux[0]):.3f} v_fe={float(vaux[1]):.3f} v_cc={float(vaux[2]):.3f} v_cp={float(vaux[3]):.3f} v_cv={float(vaux[4]):.3f}", flush=True)

if __name__ == "__main__":
    main()
