import os, time
os.environ.setdefault('JAX_PLATFORMS', 'cpu')
import numpy as np
import jax, jax.numpy as jnp
from jax2onnx import to_onnx
import onnxruntime as ort

from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym, eye5, diag_reg, spec_r
import train_step4_v3_nedo as base

n_th, n_ze, P, Pcc, Pcv = 30, 30, 40, 112, 160
cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=P, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
S = cos_a.shape[0]
dt_w = jnp.float32(2.0 * np.pi / P)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, Pcc, 30, Pcc)).reshape(5 * Pcc, 30 * Pcc)

so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
def bench(name, fn, shapes):
    m = to_onnx(fn, [jax.ShapeDtypeStruct(s, jnp.float32 if d=='f' else jnp.int32) for s, d in shapes], model_name=name)
    sess = ort.InferenceSession(m.SerializeToString(), sess_options=so, providers=['CPUExecutionProvider'])
    inps = {}
    for s in sess.get_inputs():
        inps[s.name] = np.zeros(s.shape, np.float32 if 'float' in s.type else np.int32)
    for _ in range(3): sess.run(None, inps)
    t0 = time.perf_counter()
    for _ in range(20): sess.run(None, inps)
    print(f'{name:25s}: {(time.perf_counter()-t0)/20*1000:.2f} ms', flush=True)

# 1. Biot-Savart J_fe only (given sx,sy,sz,nx,ny,nz)
def part_fe(xv, sx, sy, sz, nx, ny, nz):
    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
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
    c_b = Bn * inv_B / B2
    ux, uy, uz = (nx * inv_B - c_b * Bx), (ny * inv_B - c_b * By), (nz * inv_B - c_b * Bz)
    ucr = ux * crx + uy * cry + uz * crz
    J_ci_fe = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5
    coef = 3.0 * ucr * ww / d2
    gpx, gpy, gpz = coef * dx - (uy * dlz - uz * dly) * ww, coef * dy - (uz * dlx - ux * dlz) * ww, coef * dz - (ux * dly - uy * dlx) * ww
    gpx_k, gpy_k, gpz_k = gpx.reshape(S, 6, 5 * P), gpy.reshape(S, 6, 5 * P), gpz.reshape(S, 6, 5 * P)
    gx_0 = jnp.sum((R_sym[:, 0:1, 0] * gpx_k + R_sym[:, 1:2, 0] * gpy_k + R_sym[:, 2:3, 0] * gpz_k) * s_sym[None, :, None], axis=1)
    gy_0 = jnp.sum((R_sym[:, 0:1, 1] * gpx_k + R_sym[:, 1:2, 1] * gpy_k + R_sym[:, 2:3, 1] * gpz_k) * s_sym[None, :, None], axis=1)
    gz_0 = jnp.sum((R_sym[:, 0:1, 2] * gpx_k + R_sym[:, 1:2, 2] * gpy_k + R_sym[:, 2:3, 2] * gpz_k) * s_sym[None, :, None], axis=1)
    J_cm = jnp.stack([gx_0.reshape(S, 5, P) @ B_coil.T, gy_0.reshape(S, 5, P) @ B_coil.T, gz_0.reshape(S, 5, P) @ B_coil.T], axis=2).reshape(S, 225)
    J = jnp.concatenate([J_cm, J_ci_fe], axis=1)
    return J.T @ J, fe

bench('part_fe (900x1200 + JTJ)', part_fe, [((230,),'f'), ((S,1),'f'), ((S,1),'f'), ((S,1),'f'), ((S,1),'f'), ((S,1),'f'), ((S,1),'f')])

# 2. idx_cc + idx_cp search (done once per stage)
def part_idx(xv, sx, sy, sz):
    cm = xv[:225].reshape(5, 3, 15)
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acxf = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
    acyf = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
    aczf = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
    c_sq = (ccx * ccx + ccy * ccy + ccz * ccz).T
    a_sq = acxf * acxf + acyf * acyf + aczf * aczf
    s_sq = sx * sx + sy * sy + sz * sz
    idx_cc = jnp.argmin((jnp.maximum(c_sq + a_sq - 2.0 * (ccx.T @ acxf + ccy.T @ acyf + ccz.T @ aczf), 0.0) + mask_flat).reshape(5, Pcc, 30 * Pcc), axis=-1)
    idx_cp = jnp.argmin(jnp.maximum(s_sq + a_sq - 2.0 * (sx @ acxf + sy @ acyf + sz @ aczf), 0.0), axis=-1)
    return idx_cc, idx_cp

bench('part_idx (cc+cp argmin)', part_idx, [((230,),'f'), ((S,1),'f'), ((S,1),'f'), ((S,1),'f')])

# 3. J_cc_cm only
def part_cc(xv, idx_cc):
    cm = xv[:225].reshape(5, 3, 15)
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
    acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, Pcc)
    acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, Pcc)
    acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, Pcc)
    cj, nq = idx_cc // Pcc, idx_cc % Pcc
    nq1 = (nq + 1) % Pcc
    sym_k, prim_j = cj // 5, cj % 5
    ax, ay, az = acx[cj, nq], acy[cj, nq], acz[cj, nq]
    abx, aby, abz = acx[cj, nq1] - ax, acy[cj, nq1] - ay, acz[cj, nq1] - az
    cx5, cy5, cz5 = ccx.reshape(5, Pcc), ccy.reshape(5, Pcc), ccz.reshape(5, Pcc)
    t_seg = jnp.clip(((cx5 - ax) * abx + (cy5 - ay) * aby + (cz5 - az) * abz) / (abx * abx + aby * aby + abz * abz + 1e-10), 0.0, 1.0)
    dx_cc, dy_cc, dz_cc = cx5 - (ax + t_seg * abx), cy5 - (ay + t_seg * aby), cz5 - (az + t_seg * abz)
    g_cc_pt = jnp.stack([dx_cc, dy_cc, dz_cc], axis=-1)
    J_cc_i = eye5[:, None, :, None, None] * (g_cc_pt[:, :, :, None] * B_cc.T[None, :, None, :])[:, :, None, :, :]
    g_cc_prim = jnp.sum(R_sym[sym_k] * (-g_cc_pt)[:, :, None, :], axis=-1)
    B_q_seg = (1.0 - t_seg)[:, :, None] * B_cc[:, nq].transpose(1, 2, 0) + t_seg[:, :, None] * B_cc[:, nq1].transpose(1, 2, 0)
    J_cc_j = eye5[prim_j][:, :, :, None, None] * (g_cc_prim[:, :, None, :, None] * B_q_seg[:, :, None, None, :])
    J_cc_cm = (J_cc_i + J_cc_j).reshape(5 * Pcc, 225)
    return J_cc_cm.T @ J_cc_cm

bench('part_cc (J_cc + JTJ)', part_cc, [((230,),'f'), ((5, Pcc),'i')])
