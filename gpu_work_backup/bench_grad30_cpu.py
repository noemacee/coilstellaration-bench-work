import time
import numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort

from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym, spec_r
import train_step4_v3_nedo as base

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 30, 30, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=40, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=112, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
B_cc = jnp.asarray(bases_cc[0], jnp.float32)
dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
dt_w = jnp.float32(2.0 * np.pi / 40)
mask_flat = jnp.broadcast_to(jnp.eye(5, 30, dtype=jnp.float32)[:, None, :, None] * 1e6, (5, 112, 30, 112)).reshape(5 * 112, 30 * 112)

def get_indices(xv, sx, sy, sz):
    cm = xv[:225].reshape(5, 3, 15)
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * 112), (cm[:, 1, :] @ B_cc).reshape(1, 5 * 112), (cm[:, 2, :] @ B_cc).reshape(1, 5 * 112)
    acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * 112)
    acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * 112)
    acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * 112)
    idx_cc = jnp.argmin((ccx.T - acx)**2 + (ccy.T - acy)**2 + (ccz.T - acz)**2 + mask_flat, axis=-1)
    idx_cp = jnp.argmin((sx - acx)**2 + (sy - acy)**2 + (sz - acz)**2, axis=-1)
    return idx_cc, idx_cp

def loss_30(xv, rc_n, zs_n, reqs, w, idx_cc, idx_cp):
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
    dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
    ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx * nvx + nvy * nvy + nvz * nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)
    req_cc, req_cp = jnp.maximum(reqs[0], 1e-3) * mr_unit, jnp.maximum(reqs[1], 1e-3) * mr_unit
    req_cv, req_fe = jnp.maximum(reqs[2], 1e-3) / mr_unit, jnp.maximum(reqs[3], 1e-3)

    cm = xv[:225].reshape(5, 3, 15)
    ci = xv[225:] * 1e5
    ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * 112), (cm[:, 1, :] @ B_cc).reshape(1, 5 * 112), (cm[:, 2, :] @ B_cc).reshape(1, 5 * 112)
    acx30 = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(30, 112)
    acy30 = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(30, 112)
    acz30 = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(30, 112)
    acx, acy, acz = acx30.reshape(1, 30 * 112), acy30.reshape(1, 30 * 112), acz30.reshape(1, 30 * 112)
    cj, nq = idx_cc // 112, idx_cc % 112
    nq1 = (nq + 1) % 112
    ax, ay, az = acx30[cj, nq], acy30[cj, nq], acz30[cj, nq]
    abx, aby, abz = acx30[cj, nq1] - ax, acy30[cj, nq1] - ay, acz30[cj, nq1] - az
    t_seg = jax.lax.stop_gradient(jnp.clip(((ccx[0] - ax) * abx + (ccy[0] - ay) * aby + (ccz[0] - az) * abz) / (abx*abx + aby*aby + abz*abz + 1e-10), 0.0, 1.0))
    d_cc = jnp.sqrt((ccx[0] - (ax + t_seg * abx))**2 + (ccy[0] - (ay + t_seg * aby))**2 + (ccz[0] - (az + t_seg * abz))**2 + 1e-10)
    d_cp = jnp.sqrt((sx[:,0] - acx[0, idx_cp])**2 + (sy[:,0] - acy[0, idx_cp])**2 + (sz[:,0] - acz[0, idx_cp])**2 + 1e-8)

    c0x, c0y, c0z = (cm[:, 0, :] @ B_coil).reshape(1, 5 * 40), (cm[:, 1, :] @ B_coil).reshape(1, 5 * 40), (cm[:, 2, :] @ B_coil).reshape(1, 5 * 40)
    dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_coil).reshape(1, 5 * 40) * dt_w, (cm[:, 1, :] @ dB_coil).reshape(1, 5 * 40) * dt_w, (cm[:, 2, :] @ dB_coil).reshape(1, 5 * 40) * dt_w
    px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * 40)
    py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * 40)
    pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * 40)
    dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * 40)
    dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * 40)
    dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * 40)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), 40)[None, :]
    dx, dy, dz = sx - px, sy - py, sz - pz
    d2 = dx*dx + dy*dy + dz*dz + 1e-8
    wI = all_I * (jax.lax.rsqrt(d2) / d2)
    Bx, By, Bz = jnp.sum((dly*dz - dlz*dy)*wI, axis=1), jnp.sum((dlz*dx - dlx*dz)*wI, axis=1), jnp.sum((dlx*dy - dly*dx)*wI, axis=1)
    fe = (Bx * nx[:,0] + By * ny[:,0] + Bz * nz[:,0]) * jax.lax.rsqrt(Bx*Bx + By*By + Bz*Bz + 1e-8)

    dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
    d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    spd = jnp.sqrt(spd2)
    crx, cry, crz = dcy*d2cz - dcz*d2cy, dcz*d2cx - dcx*d2cz, dcx*d2cy - dcy*d2cx
    curv = jnp.sqrt(crx*crx + cry*cry + crz*crz + 1e-10) / (spd * spd2)
    r_fe = w[0] * jax.nn.relu((jnp.abs(fe) - req_fe * 0.65) / req_fe)
    r_cc = w[1] * jax.nn.relu((req_cc * 1.12 - d_cc) / req_cc)
    r_cp = w[2] * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
    r_cv = w[3] * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
    return 0.5 * (jnp.sum(r_fe**2) + jnp.sum(r_cc**2) + jnp.sum(r_cp**2) + jnp.sum(r_cv**2) + jnp.sum((spec_r * xv[:225])**2))

def lbfgs_4(xv, rc_n, zs_n, reqs, w):
    R_s, Z_s = cos_a @ rc_n, sin_a @ zs_n
    sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
    def step(c, _):
        x, m, v = c
        icc, icp = get_indices(x, sx, sy, sz)
        val, g = jax.value_and_grad(loss_30)(x, rc_n, zs_n, reqs, w, icc, icp)
        m = 0.9 * m + 0.1 * g
        v = 0.99 * v + 0.01 * (g * g)
        x = x - 0.02 * m / (jnp.sqrt(v) + 1e-6)
        return (x, m, v), val
    (xf, _, _), _ = jax.lax.scan(step, (xv, jnp.zeros_like(xv), jnp.zeros_like(xv)), None, length=4)
    return xf

m = to_onnx(lbfgs_4, [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((45,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
], model_name="grad30_4")
so = ort.SessionOptions()
so.intra_op_num_threads = 1
so.inter_op_num_threads = 1
sess = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
feed = {inp.name: np.ones([d for d in inp.shape], np.float32) * 0.1 for inp in sess.get_inputs()}
for _ in range(3): sess.run(None, feed)
t0 = time.perf_counter()
for _ in range(10): sess.run(None, feed)
print(f"4x value_and_grad(loss_30) in ONNX CPU: {(time.perf_counter()-t0)*100.0:.2f} ms")
