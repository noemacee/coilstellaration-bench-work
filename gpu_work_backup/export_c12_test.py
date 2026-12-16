import os, pickle, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym
from train_coil_equiv_v9 import forward_v9, make_coil_tokens
from train_corrector_v11 import apply_c11, diag_loss_and_fb

cos_24, sin_24, dcos_th24, dcos_ze24, dsin_th24, dsin_ze24, cos_ze24, sin_ze24 = precompute_halfperiod_surf(5, 9, 24, 24, 3)
P_24 = 32
b_bs24 = base.precompute_bases(5, 9, n_modes=15, n_pts=P_24, n_th=4, n_ze=4, nfp=3)
B_bs24, dB_bs24 = jnp.asarray(b_bs24[0], jnp.float32), jnp.asarray(b_bs24[1], jnp.float32)
dt_24 = jnp.float32(2.0 * np.pi / P_24)

P_CC = 80
b_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=P_CC, n_th=4, n_ze=4, nfp=3)
B_cc = jnp.asarray(b_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(b_cc[1], jnp.float32), jnp.asarray(b_cc[2], jnp.float32)
mask_cc = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, P_CC, 30, P_CC)).reshape(5 * P_CC, 30 * P_CC)
idx_256 = jnp.asarray(np.linspace(0, 575, 256, dtype=np.int32))

# Symmetry accumulation matrices: (30*P, 3) -> (5*P, 3) for positions and currents
# R_sym: (30, 3, 3), s_sym: (30,)
def diag_loss_and_fb_analytic(y, rc_n, zs_n, reqs):
    R_s, Z_s = cos_24 @ rc_n, sin_24 @ zs_n
    dR_th, dR_ze = dcos_th24 @ rc_n, dcos_ze24 @ rc_n
    dZ_th, dZ_ze = dsin_th24 @ zs_n, dsin_ze24 @ zs_n
    sx, sy, sz = (R_s * cos_ze24)[:, None], (R_s * sin_ze24)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze24, dR_th * sin_ze24, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze24 - R_s * sin_ze24, dR_ze * sin_ze24 + R_s * cos_ze24, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
    req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
    req_fe = jnp.maximum(reqs[3], 1e-3)
    s_sq = sx*sx + sy*sy + sz*sz

    cm = y[:225].reshape(5, 3, 15)
    ci = y[225:] * 1e5

    # 1. Field error + analytic grad
    c0x, c0y, c0z = (cm[:, 0, :] @ B_bs24).reshape(1, 5 * P_24), (cm[:, 1, :] @ B_bs24).reshape(1, 5 * P_24), (cm[:, 2, :] @ B_bs24).reshape(1, 5 * P_24)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24, (cm[:, 1, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24, (cm[:, 2, :] @ dB_bs24).reshape(1, 5 * P_24) * dt_24
    px = (R_sym[:, 0:1, 0]*c0x + R_sym[:, 0:1, 1]*c0y + R_sym[:, 0:1, 2]*c0z).reshape(1, 30 * P_24)
    py = (R_sym[:, 1:2, 0]*c0x + R_sym[:, 1:2, 1]*c0y + R_sym[:, 1:2, 2]*c0z).reshape(1, 30 * P_24)
    pz = (R_sym[:, 2:3, 0]*c0x + R_sym[:, 2:3, 1]*c0y + R_sym[:, 2:3, 2]*c0z).reshape(1, 30 * P_24)
    dlx = (R_sym[:, 0:1, 0]*dc0x + R_sym[:, 0:1, 1]*dc0y + R_sym[:, 0:1, 2]*dc0z).reshape(1, 30 * P_24)
    dly = (R_sym[:, 1:2, 0]*dc0x + R_sym[:, 1:2, 1]*dc0y + R_sym[:, 1:2, 2]*dc0z).reshape(1, 30 * P_24)
    dlz = (R_sym[:, 2:3, 0]*dc0x + R_sym[:, 2:3, 1]*dc0y + R_sym[:, 2:3, 2]*dc0z).reshape(1, 30 * P_24)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P_24)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    inv_d = jax.lax.rsqrt(d2)
    inv_d3 = inv_d / d2
    ww = all_I * inv_d3
    cx_d = dly*dz - dlz*dy
    cy_d = dlz*dx - dlx*dz
    cz_d = dlx*dy - dly*dx
    Bx = jnp.sum(cx_d * ww, 1, keepdims=True)
    By = jnp.sum(cy_d * ww, 1, keepdims=True)
    Bz = jnp.sum(cz_d * ww, 1, keepdims=True)
    inv_B = jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8)
    Bn = Bx*nx + By*ny + Bz*nz
    fe_s = (Bn * inv_B)[:, 0]
    abs_fe = jnp.abs(fe_s)
    sgn_fe = jnp.where(fe_s >= 0.0, 1.0, -1.0)
    N_surf = 576.0
    g_fe = ((2.0 / N_surf) * jax.nn.relu(abs_fe / req_fe - 0.85) * sgn_fe / req_fe + (0.10 / N_surf) * fe_s / (req_fe * req_fe))[:, None]
    B2_inv = inv_B * inv_B
    gBx = g_fe * inv_B * (nx - Bn * B2_inv * Bx)
    gBy = g_fe * inv_B * (ny - Bn * B2_inv * By)
    gBz = g_fe * inv_B * (nz - Bn * B2_inv * Bz)
    # g_ww = gB . cross(dl, d)
    g_all_I = jnp.sum((gBx * cx_d + gBy * cy_d + gBz * cz_d) * inv_d3, axis=0)
    g_ww = (gBx * ww, gBy * ww, gBz * ww)
    # d(gB . (dl x d))/d_dl = d x gB; d/d_d = gB x dl; d/dp = -d/d_d = dl x gB
    g_dlx = jnp.sum(dy * g_ww[2] - dz * g_ww[1], axis=0)
    g_dly = jnp.sum(dz * g_ww[0] - dx * g_ww[2], axis=0)
    g_dlz = jnp.sum(dx * g_ww[1] - dy * g_ww[0], axis=0)
    # plus d_inv_d3 / d_p = 3 * d / d2 * inv_d3
    g_d2 = -1.5 * jnp.sum((gBx * cx_d + gBy * cy_d + gBz * cz_d) * ww, axis=0) # wait: d(d2)/dp = -2*d
    # Wait: g_ww_dot = sum_s (gB . cross) * all_I * inv_d3; d(inv_d3)/dp = -1.5 * inv_d3 / d2 * (-2*d) = 3 * inv_d3 * d / d2
    s_dot_ww = (gBx * cx_d + gBy * cy_d + gBz * cz_d) * ww / d2
    g_px = jnp.sum(dly * g_ww[2] - dlz * g_ww[1] + 3.0 * dx * s_dot_ww, axis=0)
    g_py = jnp.sum(dlz * g_ww[0] - dlx * g_ww[2] + 3.0 * dy * s_dot_ww, axis=0)
    g_pz = jnp.sum(dlx * g_ww[1] - dly * g_ww[0] + 3.0 * dz * s_dot_ww, axis=0)

    # Pull back symmetry (30, 5*P_24)
    g_p3 = jnp.stack([g_px, g_py, g_pz], axis=1).reshape(6, 5 * P_24, 3)
    g_dl3 = jnp.stack([g_dlx, g_dly, g_dlz], axis=1).reshape(6, 5 * P_24, 3)
    g_c0 = jnp.einsum('sij,spi->pj', R_sym, g_p3).reshape(5, P_24, 3)
    g_dc0 = jnp.einsum('sij,spi->pj', R_sym, g_dl3).reshape(5, P_24, 3) * dt_24
    g_cm_fe = jnp.transpose(g_c0, (0, 2, 1)) @ B_bs24.T + jnp.transpose(g_dc0, (0, 2, 1)) @ dB_bs24.T
    g_ci_fe = jnp.sum(s_sym[:, None] * jnp.sum(g_all_I.reshape(6, 5, P_24), axis=2), axis=0) * 1e5

    # 2. CC & CP distances + analytic grad
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 1, :] @ B_cc).reshape(1, 5 * P_CC), (cm[:, 2, :] @ B_cc).reshape(1, 5 * P_CC)
    acxf = (R_sym[:, 0:1, 0]*ccx + R_sym[:, 0:1, 1]*ccy + R_sym[:, 0:1, 2]*ccz).reshape(1, 30 * P_CC)
    acyf = (R_sym[:, 1:2, 0]*ccx + R_sym[:, 1:2, 1]*ccy + R_sym[:, 1:2, 2]*ccz).reshape(1, 30 * P_CC)
    aczf = (R_sym[:, 2:3, 0]*ccx + R_sym[:, 2:3, 1]*ccy + R_sym[:, 2:3, 2]*ccz).reshape(1, 30 * P_CC)
    c_sq = (ccx*ccx + ccy*ccy + ccz*ccz).T
    a_sq = acxf*acxf + acyf*acyf + aczf*aczf
    dist2_cc = (jnp.maximum(c_sq + a_sq - 2.0*(ccx.T@acxf + ccy.T@acyf + ccz.T@aczf), 0.0) + mask_cc).reshape(5, P_CC, 30*P_CC)
    idx_cc = jnp.argmin(dist2_cc, axis=-1)  # (5, P_CC)
    min_d2_cc = jnp.take_along_axis(dist2_cc, idx_cc[:, :, None], axis=-1)[:, :, 0]
    d_cc = jnp.sqrt(min_d2_cc + 1e-8)
    # nearest partner coords:
    ax_n = jnp.take(acxf[0], idx_cc)
    ay_n = jnp.take(acyf[0], idx_cc)
    az_n = jnp.take(aczf[0], idx_cc)
    w_cc = -20.0 * jax.nn.relu(1.04 - d_cc / req_cc) / (req_cc * d_cc) # 10 * d/d(d_cc) (relu^2)
    dx_cc = ccx.reshape(5, P_CC) - ax_n
    dy_cc = ccy.reshape(5, P_CC) - ay_n
    dz_cc = ccz.reshape(5, P_CC) - az_n
    g_cc_self = jnp.stack([w_cc * dx_cc, w_cc * dy_cc, w_cc * dz_cc], axis=2)  # (5, P_CC, 3)
    # Partner gradient: scatter -g_cc_self into (30*P_CC, 3) via one-hot or matmul? Wait: 5*P_CC=400, 30*P_CC=2400 -> (400, 2400) matmul is tiny and 100% ONNX-safe!
    oh_cc = jax.nn.one_hot(idx_cc.reshape(-1), 30 * P_CC, dtype=jnp.float32)  # (400, 2400)
    g_ac_cc = (oh_cc.T @ (-g_cc_self.reshape(5 * P_CC, 3))).reshape(6, 5 * P_CC, 3)
    g_cc_total = g_cc_self + jnp.einsum('sij,spi->pj', R_sym, g_ac_cc).reshape(5, P_CC, 3)

    dist2_cp = jnp.maximum(s_sq + a_sq - 2.0*(sx@acxf + sy@acyf + sz@aczf), 0.0).reshape(576, 30, P_CC)[:, :5, :] # (576, 5, P_CC)
    idx_cp = jnp.argmin(dist2_cp, axis=0)  # (5, P_CC)
    min_d2_cp = jnp.take_along_axis(dist2_cp, idx_cp[None, :, :], axis=0)[0]
    d_cp = jnp.sqrt(min_d2_cp + 1e-8)
    sx_n = jnp.take(sx[:, 0], idx_cp)
    sy_n = jnp.take(sy[:, 0], idx_cp)
    sz_n = jnp.take(sz[:, 0], idx_cp)
    w_cp = -20.0 * jax.nn.relu(1.03 - d_cp / req_cp) / (req_cp * d_cp)
    g_cp_total = jnp.stack([w_cp * (ccx.reshape(5, P_CC) - sx_n), w_cp * (ccy.reshape(5, P_CC) - sy_n), w_cp * (ccz.reshape(5, P_CC) - sz_n)], axis=2)
    g_cm_cc_cp = jnp.transpose(g_cc_total + g_cp_total, (0, 2, 1)) @ B_cc.T

    # 3. Curvature & arc-length + analytic grad
    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    cr_norm = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10)
    curv = cr_norm / (spd * spd2)
    g_curv = 20.0 * jax.nn.relu(curv / req_cv - 0.98) / req_cv
    g_crx, g_cry, g_crz = (g_curv / (cr_norm * spd * spd2)) * crx, (g_curv / (cr_norm * spd * spd2)) * cry, (g_curv / (cr_norm * spd * spd2)) * crz
    g_spd = -3.0 * g_curv * curv / spd
    mean_spd = jnp.mean(spd, axis=-1, keepdims=True) + 1e-6
    N_cv = 5.0 * P_CC
    rel_s = (spd - mean_spd) / mean_spd
    g_rel = (0.10 / N_cv) * rel_s
    g_spd = g_spd + (g_rel / mean_spd - jnp.mean(g_rel * spd / (mean_spd * mean_spd), axis=-1, keepdims=True))
    g_d2cx = g_crz * dcy - g_cry * dcz
    g_d2cy = g_crx * dcz - g_crz * dcx
    g_d2cz = g_cry * dcx - g_crx * dcy
    g_dcx = g_cry * d2cz - g_crz * d2cy + (g_spd / spd) * dcx
    g_dcy = g_crz * d2cx - g_crx * d2cz + (g_spd / spd) * dcy
    g_dcz = g_crx * d2cy - g_cry * d2cx + (g_spd / spd) * dcz
    g_dc = jnp.stack([g_dcx, g_dcy, g_dcz], axis=1)
    g_d2c = jnp.stack([g_d2cx, g_d2cy, g_d2cz], axis=1)
    g_cm_cv = g_dc @ dB_cv.T + g_d2c @ d2B_cv.T

    g_cm = g_cm_fe + g_cm_cc_cp + g_cm_cv
    g_y = jnp.concatenate([g_cm.reshape(225), g_ci_fe])
    g_coil = jnp.concatenate([g_y[:225].reshape(5, 45), (g_y[225:] / 5.0)[:, None]], axis=1)

    field = jnp.clip((fe_s / req_fe)[idx_256], -8.0, 8.0)
    slack_k = jnp.clip(jnp.stack([
        jnp.min(d_cc, axis=1) / req_cc - 1.0,
        jnp.min(d_cp, axis=1) / req_cp - 1.0,
        1.0 - jnp.max(curv, axis=1) / req_cv,
    ], axis=1), -1.0, 3.0)
    return g_coil, field, slack_k

# 1. Verify analytic gradient matches JAX autodiff!
v12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/coil_equiv_v12_best.pkl', 'rb'))['params'])
c12_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / 'coilstellaration-work/checkpoints/corrector_v12_best.pkl', 'rb'))['params'])
d0 = np.load(Path.home() / 'coilstellaration-work/lmt_teacher_16k.npz')
brc = jnp.asarray(d0['boundary_r_cos'][0], jnp.float32)
bzs = jnp.asarray(d0['boundary_z_sin'][0], jnp.float32)
req = jnp.asarray(d0['reqs'][0], jnp.float32)
R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
y0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
g_ref, f_ref, s_ref = diag_loss_and_fb(y0, rc_n, zs_n, req)
g_ana, f_ana, s_ana = diag_loss_and_fb_analytic(y0, rc_n, zs_n, req)
print('Max diff g_coil:', float(jnp.max(jnp.abs(g_ref - g_ana))), 'field:', float(jnp.max(jnp.abs(f_ref - f_ana))), 'slack:', float(jnp.max(jnp.abs(s_ref - s_ana))), flush=True)

# 2. Export c12(2) to ONNX and benchmark!
def c12_onnx_fn(brc, bzs, req):
    R0 = jnp.maximum(jnp.abs(brc[0, 4]), 0.1)
    rc_n, zs_n = (brc / R0).reshape(45), (bzs / R0).reshape(45)
    toks, _, _, _ = make_coil_tokens(brc, bzs, req)
    cx, cy, cz, ci = forward_v9(v12_p, brc, bzs, req)
    y = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), ci / (1e5 * R0)])
    for _ in range(2):
        g_c, fld, slk = diag_loss_and_fb_analytic(y, rc_n, zs_n, req)
        y = apply_c11(c12_p, toks, y, g_c, fld, slk)
    cm = y[:225].reshape(5, 3, 15) * R0
    cur = y[225:] * 1e5 * R0
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], cur

m_onnx = to_onnx(c12_onnx_fn, [jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((4,), jnp.float32)])
onnx_path = '/home/noe/coilstellaration-work/c12_2r.onnx'
with open(onnx_path, 'wb') as f:
    f.write(m_onnx.SerializeToString())
print('Exported', onnx_path, 'size KB:', os.path.getsize(onnx_path)/1024, flush=True)

so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
sess = ort.InferenceSession(onnx_path, sess_options=so, providers=['CPUExecutionProvider'])
inp = {'in_0': np.asarray(brc), 'in_1': np.asarray(bzs), 'in_2': np.asarray(req)}
for _ in range(5): sess.run(None, inp)
t0 = time.perf_counter()
for _ in range(100): sess.run(None, inp)
dt = (time.perf_counter() - t0) * 1000.0 / 100.0
print(f'c12(2) ONNX CPU latency (1 thread): {dt:.3f} ms', flush=True)
