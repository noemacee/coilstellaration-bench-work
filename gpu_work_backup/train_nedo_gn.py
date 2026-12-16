import pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax
print("Devices:", jax.devices(), flush=True)

import train_step4_v3_nedo as base
import physics_loss
import train_distill as td
from train_phys_wide import sample_wide_reqs
from test_2d_pareto import precompute_halfperiod_surf, R_sym, s_sym, eye5, spec_r, diag_reg

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "p_init_e2e_smooth_v3.pkl", "rb") as f:
    ws = pickle.load(f)
st = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["stats"])

def make_grid(n_th, n_ze, P, Pcc, Pcv):
    cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    return {
        "cos_a": cos_a, "sin_a": sin_a, "dcos_dth": dcos_dth, "dcos_dze": dcos_dze,
        "dsin_dth": dsin_dth, "dsin_dze": dsin_dze, "cos_ze": cos_ze, "sin_ze": sin_ze,
        "B_coil": jnp.asarray(bases_bs[0], jnp.float32), "dB_coil": jnp.asarray(bases_bs[1], jnp.float32),
        "B_cc": jnp.asarray(bases_cc[0], jnp.float32),
        "dB_cv": jnp.asarray(bases_cv[1], jnp.float32), "d2B_cv": jnp.asarray(bases_cv[2], jnp.float32),
        "S": cos_a.shape[0], "P": P, "Pcc": Pcc, "Pcv": Pcv,
        "dt_w": jnp.float32(2.0 * np.pi / P),
        "mask_flat": jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc),
    }

g16 = make_grid(16, 16, 24, 64, 100)
g24 = make_grid(24, 24, 32, 80, 120)

def init_nedo(key, in_dim=230*3 + 12, h=384, n_layers=3):
    keys = jax.random.split(key, n_layers + 3)
    def lin(k, i, o, scale=1.0):
        return {"w": jax.random.normal(k, (i, o), jnp.float32) * (scale / np.sqrt(i)), "b": jnp.zeros((o,), jnp.float32)}
    blocks = []
    for i in range(n_layers):
        k1, k2 = jax.random.split(keys[i + 1])
        blocks.append({"l1": lin(k1, h, h), "l2": lin(k2, h, h, 0.2), "g": jnp.ones((h,), jnp.float32), "beta": jnp.zeros((h,), jnp.float32)})
    return {
        "in": lin(keys[0], in_dim, h),
        "blocks": blocks,
        "out": lin(keys[-2], h, 230, 0.05),
        "alpha": jnp.zeros((230,), jnp.float32),  # sigmoid/softplus step scale around 0.5
    }

def forward_nedo(np_p, g_vec, d_vec, xv, prev_dx, stats_feat):
    # Jacobi-preconditioned Newton direction
    dx_diag = -g_vec / (d_vec + 0.05 * jnp.maximum(d_vec, 1e-2) * diag_reg)
    dx_diag = jnp.clip(dx_diag, -1.0, 1.0)
    log_d = (jnp.log1p(jnp.maximum(d_vec, 0.0)) - 3.0) * 0.25
    x_in = jnp.concatenate([dx_diag, log_d, prev_dx, stats_feat])
    h = jax.nn.silu(base.lin(np_p["in"], x_in))
    for blk in np_p["blocks"]:
        z = base.layer_norm(h, blk["g"], blk["beta"])
        z = jax.nn.silu(base.lin(blk["l1"], z))
        h = h + base.lin(blk["l2"], z)
    dx_corr = base.lin(np_p["out"], h)
    gate = jax.nn.softplus(np_p["alpha"] + 0.0)
    dx = gate * dx_diag + dx_corr
    dx = dx * jnp.minimum(1.0, 1.0 / jnp.sqrt(jnp.sum(dx * dx) + 1e-12))
    return dx

def compute_grad_diag(xv, wv, rc_n, zs_n, reqs, gr):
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
    c_sq, a_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T, acxf * acxf + acyf * acyf + aczf * aczf
    idx_cc = jax.lax.stop_gradient(jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + gr["mask_flat"]).reshape(5, Pcc, 30 * Pcc), axis=-1))
    idx_cp = jax.lax.stop_gradient(jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1))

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
    r_fe = 0.02 * (fe / req_fe) + wv * jnp.sign(fe) * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
    dr_dfe = (0.02 / req_fe + wv * jnp.where(jnp.abs(fe) > req_fe * 0.65, 1.0 / req_fe, 0.0))[:, None]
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
    J_cm_fe = jnp.stack([gc0x.reshape(S, 5, P) @ B_coil.T + gdc0x.reshape(S, 5, P) @ dB_coil.T,
                         gc0y.reshape(S, 5, P) @ B_coil.T + gdc0y.reshape(S, 5, P) @ dB_coil.T,
                         gc0z.reshape(S, 5, P) @ B_coil.T + gdc0z.reshape(S, 5, P) @ dB_coil.T], axis=2).reshape(S, 225)
    J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=1)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx * dcx + dcy * dcy + dcz * dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx_cv, cry_cv, crz_cv = dcy * d2cz - dcz * d2cy, dcz * d2cx - dcx * d2cz, dcx * d2cy - dcy * d2cx
    crn = jnp.sqrt(crx_cv * crx_cv + cry_cv * cry_cv + crz_cv * crz_cv + 1e-10)
    curv = crn / (spd * spd2)
    mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
    r_arc = 1.5 * (spd - mean_spd) / mean_spd
    gsp = 1.5 / mean_spd
    J_arc = ((gsp * dcx / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcx / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :],
             (gsp * dcy / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcy / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :],
             (gsp * dcz / spd)[:, :, None] * dB_cv.T[None, :, :] - (gsp / Pcv * jnp.sum(dcz / spd, axis=-1, keepdims=True))[:, :, None] * dB_cv.T[None, :, :])
    r_cv = wv * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
    gcv = jnp.where(curv > req_cv * 0.90, wv / req_cv, 0.0)
    ux_c, uy_c, uz_c = crx_cv / crn, cry_cv / crn, crz_cv / crn
    inv_s3, inv_s5 = gcv / (spd * spd2), -3.0 * gcv * crn / (spd2 * spd2 * spd)
    gd2x, gd2y, gd2z = (uz_c * dcy - uy_c * dcz) * inv_s3, (ux_c * dcz - uz_c * dcx) * inv_s3, (uy_c * dcx - ux_c * dcy) * inv_s3
    gdx_c, gdy_c, gdz_c = (uy_c * d2cz - uz_c * d2cy) * inv_s3 + inv_s5 * dcx, (uz_c * d2cx - ux_c * d2cz) * inv_s3 + inv_s5 * dcy, (ux_c * d2cy - uy_c * d2cx) * inv_s3 + inv_s5 * dcz
    J_cv = (gdx_c[:, :, None] * dB_cv.T[None, :, :] + gd2x[:, :, None] * d2B_cv.T[None, :, :],
            gdy_c[:, :, None] * dB_cv.T[None, :, :] + gd2y[:, :, None] * d2B_cv.T[None, :, :],
            gdz_c[:, :, None] * dB_cv.T[None, :, :] + gd2z[:, :, None] * d2B_cv.T[None, :, :])
    d_cv_cm = jnp.zeros((225,), dtype=jnp.float32)
    g_cv_cm = jnp.zeros((225,), dtype=jnp.float32)
    for c_i in range(5):
        Ja_i = jnp.concatenate([J_arc[0][c_i], J_arc[1][c_i], J_arc[2][c_i]], axis=1)
        Jc_i = jnp.concatenate([J_cv[0][c_i], J_cv[1][c_i], J_cv[2][c_i]], axis=1)
        s0, s1 = c_i * 45, (c_i + 1) * 45
        d_cv_cm = d_cv_cm.at[s0:s1].add(jnp.sum(Ja_i * Ja_i, axis=0) + jnp.sum(Jc_i * Jc_i, axis=0))
        g_cv_cm = g_cv_cm.at[s0:s1].add(Ja_i.T @ r_arc[c_i] + Jc_i.T @ r_cv[c_i])

    dpx, dpy, dpz = sx[:, 0] - acxf[0, idx_cp], sy[:, 0] - acyf[0, idx_cp], sz[:, 0] - aczf[0, idx_cp]
    d_cp = jnp.sqrt(dpx * dpx + dpy * dpy + dpz * dpz + 1e-8)
    r_cp = wv * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
    gcp_s = jnp.where(d_cp < req_cp * 1.07, -wv / req_cp / d_cp, 0.0)
    g_cp_pt = jnp.stack([gcp_s * dpx, gcp_s * dpy, gcp_s * dpz], axis=-1)
    k_cp, q_cp = idx_cp // Pcc, idx_cp % Pcc
    g_cp_prim = jnp.sum(R_sym[k_cp // 5] * (-g_cp_pt)[:, None, :], axis=-1)
    J_cp_cm = (eye5[k_cp % 5][:, :, None, None] * (g_cp_prim[:, None, :, None] * B_cc[:, q_cp].T[:, None, None, :])).reshape(S, 225)

    cj, nq = idx_cc // Pcc, idx_cc % Pcc
    nq1 = (nq + 1) % Pcc
    ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
    abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
    cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
    t_seg = jax.lax.stop_gradient(jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0))
    dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
    d_cc = jnp.sqrt(dx_cc * dx_cc + dy_cc * dy_cc + dz_cc * dz_cc + 1e-10)
    r_cc = (wv * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)).reshape(-1)
    gcc_s = jnp.where(d_cc < req_cc * 1.12, -wv / req_cc / d_cc, 0.0)
    g_cc_pt = jnp.stack([gcc_s * dx_cc, gcc_s * dy_cc, gcc_s * dz_cc], axis=-1)
    J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
    g_cc_prim = jnp.sum(R_sym[cj // 5] * (-g_cc_pt)[:, :, None, :], axis=-1)
    B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, nq].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0)
    J_cc_j = eye5[cj % 5][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
    J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)

    # ONLY vector products & diagonal sums — ZERO (225, 225) matrices!
    g_cm = J_cp_cm.T @ r_cp + J_cc_cm.T @ r_cc + g_cv_cm + (spec_r**2) * xv[:225]
    g_vec = J_fe.T @ r_fe
    g_vec = g_vec.at[:225].add(g_cm)

    d_cm = jnp.sum(J_cp_cm * J_cp_cm, axis=0) + jnp.sum(J_cc_cm * J_cc_cm, axis=0) + d_cv_cm + spec_r**2
    d_vec = jnp.sum(J_fe * J_fe, axis=0)
    d_vec = d_vec.at[:225].add(d_cm)
    d_vec = d_vec.at[225:].add(0.04)

    stats_feat = jnp.array([
        jnp.mean(jnp.abs(fe)) / req_fe, jnp.max(jnp.abs(fe)) / req_fe,
        jnp.min(d_cc) / req_cc, jnp.min(d_cp) / req_cp,
        jnp.max(curv) / req_cv, jnp.log1p(wv),
    ], dtype=jnp.float32)
    return g_vec, d_vec, stats_feat

def solve_nedo_k8(params, b_rcos, b_zsin, reqs):
    p_init, np_p = params["p_init"], params["nedo"]
    cm, cur, R0, rc_n, zs_n, _ = td.forward_ws_clip(p_init, st, b_rcos, b_zsin, reqs, 9)
    xv = jnp.concatenate([cm.reshape(-1), cur / 1e5]).astype(jnp.float32)
    prev_dx = jnp.zeros((230,), jnp.float32)
    sched = [(g16, 1.0, 0), (g16, 2.2, 1), (g16, 4.8, 2), (g16, 10.6, 3),
             (g24, 23.4, 4), (g24, 51.5, 5), (g24, 113.0, 6), (g24, 250.0, 7)]
    for gr, wv, step_idx in sched:
        g_vec, d_vec, s_feat = compute_grad_diag(xv, jnp.float32(wv), rc_n, zs_n, reqs, gr)
        step_oh = jax.nn.one_hot(step_idx, 6, dtype=jnp.float32) # 6 -> padded or 8
        # use 6-dim or 8-dim? in_dim = 230*3 + 12 -> s_feat (6) + 6-dim stage/progress!
        prog = jnp.array([step_idx / 7.0, float(step_idx < 4), float(step_idx >= 4), 0.0, 0.0, 0.0], jnp.float32)
        dx = forward_nedo(np_p, g_vec, d_vec, xv, prev_dx, jnp.concatenate([s_feat, prog]))
        xv = xv + dx
        prev_dx = dx
    cm_f = xv[:225].reshape(5, 3, 15) * R0
    ci_f = xv[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f

def main():
    t0 = time.time()
    train, val = base.load_data()
    N = train["boundary_r_cos"].shape[0]
    p_init = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32) if hasattr(x, "dtype") else x, ws["p_init"])
    nedo_p = init_nedo(jax.random.PRNGKey(999))
    params = {"p_init": p_init, "nedo": nedo_p}

    rng = np.random.default_rng(1234)
    B = 64
    def sample_batch():
        idx = rng.integers(0, N, size=B)
        return {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(sample_wide_reqs(rng, B)),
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
        optax.adamw(optax.cosine_decay_schedule(2e-4, 3000, alpha=0.05), weight_decay=1e-4),
    )
    opt_s = opt.init(params)

    def loss_fn(pr, batch):
        px, py, pz, pi = jax.vmap(lambda brc, bzs, rq: solve_nedo_k8(pr, brc, bzs, rq))(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        phys = physics_loss.compute_physics_metrics_batch(
            batch["b_rcos"], batch["b_zsin"], batch["mr"], px, py, pz, pi,
            nfp=3, n_coil_pts=48, n_theta=24, n_zeta=24,
        )
        req_cc, req_cp = jnp.maximum(batch["reqs"][:, 0], 1e-3), jnp.maximum(batch["reqs"][:, 1], 1e-3)
        req_cv, req_fe = jnp.maximum(batch["reqs"][:, 2], 1e-3), jnp.maximum(batch["reqs"][:, 3], 1e-3)
        v_cc = jax.nn.relu((req_cc - phys["min_cc"]) / req_cc + 0.03)
        v_cp = jax.nn.relu((req_cp - phys["min_cp"]) / req_cp + 0.03)
        v_cv = jax.nn.relu((phys["max_curv"] - req_cv) / req_cv + 0.03)
        v_fe = jax.nn.relu((phys["max_fe"] - req_fe) / req_fe + 0.03)
        sp = jnp.mean((phys["min_cc"] >= req_cc) & (phys["min_cp"] >= req_cp) & (phys["max_curv"] <= req_cv) & (phys["max_fe"] <= req_fe))
        l = jnp.mean(3.0 * (jnp.log1p(v_cc) + v_cc) + 2.0 * (jnp.log1p(v_cp) + v_cp) + 2.0 * (jnp.log1p(v_cv) + v_cv) + 5.0 * (jnp.log1p(v_fe) + 0.5 * v_fe))
        return l, (sp, jnp.mean(v_fe), jnp.mean(v_cc), jnp.mean(v_cp), jnp.mean(v_cv))

    @jax.jit
    def step(pr, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pr, b)
        u, o = opt.update(g, o, pr)
        return optax.apply_updates(pr, u), o, l, aux

    @jax.jit
    def eval_val(pr):
        return loss_fn(pr, val_b)

    best_val = 1e9
    print("Training NeDO-GN (3,000 steps, K=8 @ 16x16+24x24, B=64, GPU 4)...", flush=True)
    for s in range(1, 3001):
        params, opt_s, l, aux = step(params, opt_s, sample_batch())
        if s == 1 or s % 300 == 0:
            vl, vaux = eval_val(params)
            vl_f = float(vl)
            sp, vfe, vcc, vcp, vcv = [float(x) for x in vaux]
            if np.isfinite(vl_f) and vl_f < best_val:
                best_val = vl_f
                with open(Path.home() / "coilstellaration-work" / "checkpoints" / "nedo_gn_best.pkl", "wb") as f:
                    pickle.dump({"params": jax.device_get(params), "stats": jax.device_get(st)}, f)
            print(f"  step {s:4d} ({time.time()-t0:5.1f}s) | tr={float(l):.3f} val={vl_f:.3f} (best={best_val:.3f}) | strict={sp:.3f} v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

if __name__ == "__main__":
    main()
