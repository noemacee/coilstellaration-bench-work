import os, time, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
from train_coil_equiv_v9 import forward_v9
from smooth_eqI_mod import smooth_offset_init
import train_step4_v3_nedo as base
from export_pcg_v2 import precompute_halfperiod_surf, R_sym, s_sym

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_30v = src_c.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    """v_cc = jnp.maximum(0.0, reqs[0] * 1.03 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.03 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.97) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.92) / reqs[3]
    return jnp.maximum(jnp.maximum(v_cc, v_cp), jnp.maximum(v_cv, v_fe))"""
)
ns_30 = {}; exec(src_30v, ns_30); viol_30 = jax.jit(ns_30["check_feasible_30"])

def make_clean_lm_step(n_th, n_ze, n_pts, Pcc, Pcv):
    cos_s, sin_s, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, n_th, n_ze, 3)
    bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=n_pts, n_th=4, n_ze=4, nfp=3)
    B_bs, dB_bs = jnp.asarray(bases_bs[0], jnp.float32), jnp.asarray(bases_bs[1], jnp.float32)
    bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcc, n_th=4, n_ze=4, nfp=3)
    B_cc = jnp.asarray(bases_cc[0], jnp.float32)
    bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=Pcv, n_th=4, n_ze=4, nfp=3)
    dB_cv, d2B_cv = jnp.asarray(bases_cv[1], jnp.float32), jnp.asarray(bases_cv[2], jnp.float32)
    dt = jnp.float32(2.0 * np.pi / n_pts)
    m_cc_np = np.zeros((5, Pcc, 30, Pcc), dtype=np.float32)
    for c in range(5): m_cc_np[c, :, c, :] = 1e6
    mask_cc = jnp.asarray(m_cc_np.reshape(5 * Pcc, 30 * Pcc))

    def eval_res(x, rc_n, zs_n, reqs, w):
        R_s, Z_s = cos_s @ rc_n, sin_s @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
        dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
        sx, sy, sz = (R_s * cos_ze)[:, None], (R_s * sin_ze)[:, None], Z_s[:, None]
        ethx, ethy, ethz = dR_th * cos_ze, dR_th * sin_ze, dZ_th
        ezex, ezey, ezez = dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze
        nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
        inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
        nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]
        mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

        cm = x[:225].reshape(5, 3, 15)
        ci = x[225:] * 1e5

        c0x, c0y, c0z = (cm[:, 0, :] @ B_bs).reshape(1, 5 * n_pts), (cm[:, 1, :] @ B_bs).reshape(1, 5 * n_pts), (cm[:, 2, :] @ B_bs).reshape(1, 5 * n_pts)
        dc0x, dc0y, dc0z = (cm[:, 0, :] @ dB_bs).reshape(1, 5 * n_pts) * dt, (cm[:, 1, :] @ dB_bs).reshape(1, 5 * n_pts) * dt, (cm[:, 2, :] @ dB_bs).reshape(1, 5 * n_pts) * dt
        px = (R_sym[:, 0:1, 0] * c0x + R_sym[:, 0:1, 1] * c0y + R_sym[:, 0:1, 2] * c0z).reshape(1, 30 * n_pts)
        py = (R_sym[:, 1:2, 0] * c0x + R_sym[:, 1:2, 1] * c0y + R_sym[:, 1:2, 2] * c0z).reshape(1, 30 * n_pts)
        pz = (R_sym[:, 2:3, 0] * c0x + R_sym[:, 2:3, 1] * c0y + R_sym[:, 2:3, 2] * c0z).reshape(1, 30 * n_pts)
        dlx = (R_sym[:, 0:1, 0] * dc0x + R_sym[:, 0:1, 1] * dc0y + R_sym[:, 0:1, 2] * dc0z).reshape(1, 30 * n_pts)
        dly = (R_sym[:, 1:2, 0] * dc0x + R_sym[:, 1:2, 1] * dc0y + R_sym[:, 1:2, 2] * dc0z).reshape(1, 30 * n_pts)
        dlz = (R_sym[:, 2:3, 0] * dc0x + R_sym[:, 2:3, 1] * dc0y + R_sym[:, 2:3, 2] * dc0z).reshape(1, 30 * n_pts)
        I_rep = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), n_pts)[None, :]
        rx, ry, rz = sx - px, sy - py, sz - pz
        r2 = rx*rx + ry*ry + rz*rz + 1e-8
        wI = I_rep * (jax.lax.rsqrt(r2) / r2)
        Bx = jnp.sum((dly * rz - dlz * ry) * wI, axis=1)
        By = jnp.sum((dlz * rx - dlx * rz) * wI, axis=1)
        Bz = jnp.sum((dlx * ry - dly * rx) * wI, axis=1)
        B_mag = jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
        fe = (Bx * nx[:, 0] + By * ny[:, 0] + Bz * nz[:, 0]) / B_mag
        # Only penalize fe above 0.78 * reqs[3] (+ tiny 0.02 tie-breaker)
        fe_abs = jnp.abs(fe)
        r_fe = w[3] * jnp.where(fe_abs > reqs[3] * 0.78, (fe_abs - reqs[3] * 0.78) * jnp.sign(fe) / reqs[3], 0.02 * fe / reqs[3])

        ccx, ccy, ccz = (cm[:, 0, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 1, :] @ B_cc).reshape(1, 5 * Pcc), (cm[:, 2, :] @ B_cc).reshape(1, 5 * Pcc)
        acx = (R_sym[:, 0:1, 0] * ccx + R_sym[:, 0:1, 1] * ccy + R_sym[:, 0:1, 2] * ccz).reshape(1, 30 * Pcc)
        acy = (R_sym[:, 1:2, 0] * ccx + R_sym[:, 1:2, 1] * ccy + R_sym[:, 1:2, 2] * ccz).reshape(1, 30 * Pcc)
        acz = (R_sym[:, 2:3, 0] * ccx + R_sym[:, 2:3, 1] * ccy + R_sym[:, 2:3, 2] * ccz).reshape(1, 30 * Pcc)
        d2_cc = (ccx.T - acx)**2 + (ccy.T - acy)**2 + (ccz.T - acz)**2 + mask_cc
        d_cc = jnp.sqrt(jnp.min(d2_cc, axis=1) + 1e-10) / mr_unit
        r_cc = w[0] * jax.nn.relu(reqs[0] * 1.12 - d_cc) / reqs[0]

        d2_cp = (sx - acx)**2 + (sy - acy)**2 + (sz - acz)**2
        d_cp = jnp.sqrt(jnp.min(d2_cp, axis=1) + 1e-8) / mr_unit
        r_cp = w[1] * jax.nn.relu(reqs[1] * 1.10 - d_cp) / reqs[1]

        dcx, dcy, dcz = cm[:, 0, :] @ dB_cv, cm[:, 1, :] @ dB_cv, cm[:, 2, :] @ dB_cv
        d2x, d2y, d2z = cm[:, 0, :] @ d2B_cv, cm[:, 1, :] @ d2B_cv, cm[:, 2, :] @ d2B_cv
        cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
        spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
        cv = jnp.sqrt(cxx*cxx + cxy*cxy + cxz*cxz + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_unit
        r_cv = w[2] * jax.nn.relu(cv - reqs[2] * 0.85).reshape(-1) / reqs[2]

        r_reg = 1e-3 * (x[225:] - 3.0)
        return jnp.concatenate([r_fe, r_cc, r_cp, r_cv, r_reg])

    # Reverse-mode VJP/JVP is MUCH faster when n_res > 230? No, 230 cols -> jacfwd is 230 JVPs!
    # Wait: compute J with jacfwd ONLY on the active/non-zero residuals? No, jacfwd in XLA is fast if n_th*n_ze <= 256!
    @jax.jit
    def step(x, rc_n, zs_n, reqs, w, lam):
        r, J = eval_res(x, rc_n, zs_n, reqs, w), jax.jacfwd(lambda z: eval_res(z, rc_n, zs_n, reqs, w))(x)
        H = J.T @ J
        g = J.T @ r
        diag_H = jnp.maximum(jnp.diag(H), 1e-4)
        dx = jnp.linalg.solve(H + lam * jnp.diag(diag_H) + 1e-5 * jnp.eye(230, dtype=jnp.float32), -g)
        x_new = x + dx
        l0 = 0.5 * jnp.sum(r * r)
        r_new = eval_res(x_new, rc_n, zs_n, reqs, w)
        l1 = 0.5 * jnp.sum(r_new * r_new)
        acc = l1 < l0
        return jnp.where(acc, x_new, x), jnp.where(acc, jnp.maximum(lam * 0.3, 1e-5), jnp.minimum(lam * 5.0, 1e3))

    return step

st16 = make_clean_lm_step(12, 12, 16, 48, 72)
st24 = make_clean_lm_step(20, 20, 28, 72, 108)

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
j_v20 = jax.jit(lambda rc, zs, q: (lambda cx, cy, cz, ci, R0: jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1)/R0).reshape(225), ci/(1e5*R0)]))(*forward_v9(v20_p, rc, zs, q), jnp.maximum(jnp.abs(rc[0,4]), 0.1)))
j_soi = jax.jit(lambda rc, zs, q: (lambda cm, cur, R0, *_: jnp.concatenate([cm.reshape(225), cur/1e5]))(*smooth_offset_init(rc, zs, q, d_mult=1.25)))

CACHE_DIR = Path.home() / "coilstellaration-work" / "eval_cache"
eval_by_s = {s: pickle.load(open(CACHE_DIR / f"fixed_shape_{s}_n20.pkl", "rb")) for s in ("loose", "medium", "tight")}
w0 = jnp.array([10.0, 10.0, 10.0, 3.0], jnp.float32)

# Warmup
r0 = eval_by_s["loose"][0]
brc0, bzs0, req0 = jnp.asarray(r0.boundary.r_cos, jnp.float32), jnp.asarray(r0.boundary.z_sin, jnp.float32), jnp.asarray(r0.requirement_metrics.to_array(), jnp.float32)
R0 = jnp.maximum(jnp.abs(brc0[0,4]), 0.1)
_ = st16(j_v20(brc0, bzs0, req0), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0, w0, jnp.float32(0.1))[0].block_until_ready()
_ = st24(j_v20(brc0, bzs0, req0), (brc0/R0).reshape(45), (bzs0/R0).reshape(45), req0, w0, jnp.float32(0.1))[0].block_until_ready()
print("Warmup done!", flush=True)

def solve_one(x0, rc_n, zs_n, req):
    x, lam = x0, jnp.float32(0.1)
    for k in range(10):
        if float(viol_30(x, rc_n, zs_n, req)) <= 0.0: return x, True
        x, lam = st16(x, rc_n, zs_n, req, w0, lam)
    lam = jnp.float32(0.05)
    for k in range(10):
        if float(viol_30(x, rc_n, zs_n, req)) <= 0.0: return x, True
        x, lam = st24(x, rc_n, zs_n, req, w0, lam)
    return x, float(viol_30(x, rc_n, zs_n, req)) <= 0.0

class CleanLM:
    def __init__(self): self.times = []
    def run(self, inputs):
        t0 = time.perf_counter()
        brc = jnp.asarray(inputs["boundary_r_cos"], jnp.float32)
        bzs = jnp.asarray(inputs["boundary_z_sin"], jnp.float32)
        req = jnp.asarray(inputs["requirement_metrics"], jnp.float32)
        R0 = float(jnp.maximum(jnp.abs(brc[0,4]), 0.1))
        rc_n, zs_n = (brc/R0).reshape(45), (bzs/R0).reshape(45)
        x, ok = solve_one(j_v20(brc, bzs, req), rc_n, zs_n, req)
        if not ok:
            x2, ok2 = solve_one(j_soi(brc, bzs, req), rc_n, zs_n, req)
            if ok2 or float(viol_30(x2, rc_n, zs_n, req)) < float(viol_30(x, rc_n, zs_n, req)):
                x = x2
        self.times.append((time.perf_counter() - t0)*1000)
        cm_f = np.asarray(x[:225]).reshape(5, 3, 15) * R0
        cur_f = np.asarray(x[225:]) * 1e5 * R0
        return {"coil_x_n": cm_f[:,0,:], "coil_y_n": cm_f[:,1,:], "coil_z_n": cm_f[:,2,:], "currents": cur_f}

m = CleanLM()
all_i, all_t = [], []
for s in ("loose", "medium", "tight"):
    m.times.clear()
    preds, _ = evaluate.inference_model(model=m, eval_datas=eval_by_s[s], deadline=None)
    bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache={})
    sm = scoring.aggregate_instances(bs.per_instance, config.SCORING_SETTINGS)
    all_i.extend(bs.per_instance); all_t.extend(m.times)
    print(f"CleanLM {s:6s}: strict={sm['strict_feasibility']:.4f} mean={sm['mean']:.4f} avg_ms={np.mean(m.times):.1f}", flush=True)
tot = scoring.aggregate_instances(all_i, config.SCORING_SETTINGS)
print(f"TOTAL | strict={tot['strict_feasibility']:.4f} mean={tot['mean']:.4f} avg_ms={np.mean(all_t):.1f}", flush=True)
