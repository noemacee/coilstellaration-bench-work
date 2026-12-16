import time, numpy as np, jax, jax.numpy as jnp
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_step4_v3_nedo as base

NFP = 3
N_COILS = 5
P_c = 64
bases_c = base.precompute_bases(5, 9, n_modes=15, n_pts=P_c, n_th=4, n_ze=4, nfp=3)
B_coil = np.asarray(bases_c[0], np.float32)  # (15, P_c)
dB_coil = np.asarray(bases_c[1], np.float32)  # (15, P_c)
PINV_B_R = jnp.asarray(np.linalg.pinv(B_coil), jnp.float32)  # (P_c, 15)

R_list, s_list = [], []
for k in range(NFP):
    a = 2.0 * np.pi * k / NFP
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0), jnp.float32)
s_sym = jnp.asarray(np.array(s_list, np.float32), jnp.float32)

def precompute_surf(n_pol=5, n_tor=9, n_th=16, n_ze=16, nfp=3):
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms[None, None, :, :] * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dcos_dze = (ns_s[None, None, :, :] * nfp * sin_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dth = (ms[None, None, :, :] * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    dsin_dze = (-ns_s[None, None, :, :] * nfp * cos_a).reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    return [jnp.asarray(x, jnp.float32) for x in (
        cos_a.reshape(n_th*n_ze, -1), sin_a.reshape(n_th*n_ze, -1),
        dcos_dth, dcos_dze, dsin_dth, dsin_dze,
        np.cos(ZE).reshape(-1), np.sin(ZE).reshape(-1)
    )]

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_surf()

th_c = np.linspace(0.0, 2.0 * np.pi, P_c, endpoint=False)
ze_c = (np.pi / NFP) * (np.arange(N_COILS) + 0.5) / N_COILS
TH_c, ZE_c = np.meshgrid(th_c, ze_c, indexing="ij")  # (P_c, 5)
ms = np.arange(5)[:, None]
ns_s = np.arange(-4, 5)[None, :]
ang_c = ms[None, None, :, :] * TH_c[:, :, None, None] - ns_s[None, None, :, :] * (NFP * ZE_c[:, :, None, None])
ca_c = np.cos(ang_c).astype(np.float32)
sa_c = np.sin(ang_c).astype(np.float32)
dca_th = (-ms[None, None] * sa_c).reshape(P_c * 5, 45).astype(np.float32)
dca_ze = (ns_s[None, None] * NFP * sa_c).reshape(P_c * 5, 45).astype(np.float32)
dsa_th = (ms[None, None] * ca_c).reshape(P_c * 5, 45).astype(np.float32)
dsa_ze = (-ns_s[None, None] * NFP * ca_c).reshape(P_c * 5, 45).astype(np.float32)
ca_c = jnp.asarray(ca_c.reshape(P_c * 5, 45))
sa_c = jnp.asarray(sa_c.reshape(P_c * 5, 45))
dca_th, dca_ze, dsa_th, dsa_ze = jnp.asarray(dca_th), jnp.asarray(dca_ze), jnp.asarray(dsa_th), jnp.asarray(dsa_ze)
cos_zc = jnp.asarray(np.cos(ZE_c).reshape(P_c * 5), jnp.float32)
sin_zc = jnp.asarray(np.sin(ZE_c).reshape(P_c * 5), jnp.float32)

B_coil_j = jnp.asarray(B_coil)
dB_coil_j = jnp.asarray(dB_coil)
dt_w = jnp.float32(2.0 * np.pi / P_c)

@jax.jit
def solve_ws(b_rcos, b_zsin, reqs, cp_mult=1.15, lam_i=0.05):
    rc_f, zs_f = b_rcos.reshape(-1), b_zsin.reshape(-1)
    R_s, Z_s = cos_a @ rc_f, sin_a @ zs_f
    dR_th, dR_ze = dcos_dth @ rc_f, dcos_dze @ rc_f
    dZ_th, dZ_ze = dsin_dth @ zs_f, dsin_dze @ zs_f
    surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1)
    surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    d_off = jnp.maximum(reqs[1], 0.1) * mr_unit * cp_mult
    R_c = ca_c @ rc_f
    Z_c = sa_c @ zs_f
    dRc_th, dRc_ze = dca_th @ rc_f, dca_ze @ rc_f
    dZc_th, dZc_ze = dsa_th @ zs_f, dsa_ze @ zs_f
    cp_c = jnp.stack([R_c * cos_zc, R_c * sin_zc, Z_c], axis=-1)
    ec_th = jnp.stack([dRc_th * cos_zc, dRc_th * sin_zc, dZc_th], axis=-1)
    ec_ze = jnp.stack([dRc_ze * cos_zc - R_c * sin_zc, dRc_ze * sin_zc + R_c * cos_zc, dZc_ze], axis=-1)
    nc_vec = jnp.cross(ec_th, ec_ze, axis=-1)
    nc_hat = nc_vec / jnp.sqrt(jnp.sum(nc_vec**2, axis=-1, keepdims=True) + 1e-12)
    R0 = jnp.abs(b_rcos[0, 4]) + 1e-6
    r_axis_c = jnp.stack([R0 * cos_zc, R0 * sin_zc, jnp.zeros_like(R_c)], axis=-1)
    out_sign = jnp.where(jnp.mean(jnp.sum(nc_hat * (cp_c - r_axis_c), axis=-1)) >= 0.0, 1.0, -1.0)
    coil_pts = (cp_c + out_sign * d_off * nc_hat).reshape(P_c, 5, 3).transpose(1, 0, 2)

    cm = jnp.matmul(coil_pts.transpose(0, 2, 1), PINV_B_R)
    c0 = jnp.matmul(cm, B_coil_j).transpose(0, 2, 1)
    dc0 = jnp.matmul(cm, dB_coil_j).transpose(0, 2, 1) * dt_w

    all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(6, 5, P_c, 3)
    all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(6, 5, P_c, 3)
    diff = surf_pts[:, None, None, None, :] - all_pts[None, :, :, :, :]
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2
    cr = jnp.cross(all_dl[None, :, :, :, :], diff) * inv_r3[:, :, :, :, None]
    B_unit = jnp.sum(cr * s_sym[None, :, None, None, None], axis=(1, 3))
    M = jnp.sum(B_unit * surf_n[:, None, :], axis=-1)
    MTM = M.T @ M
    scale = jnp.mean(jnp.diag(MTM)) + 1e-8
    I_sol = jnp.linalg.solve(MTM + lam_i * scale * jnp.eye(5), lam_i * scale * jnp.ones((5,), jnp.float32))
    I_sol = I_sol / (jnp.mean(jnp.abs(I_sol)) + 1e-8) * (1e5 * R0)
    return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], I_sol

fields = [
    "min_normalized_coil_to_coil_distance",
    "min_normalized_coil_to_plasma_distance",
    "max_normalized_coil_curvature",
    "max_normalized_field_error",
]

for cp_mult in [1.12, 1.25]:
    achieved_cache = {}
    all_scores = []
    for stratum in ("loose", "medium", "tight"):
        eval_datas = eval_local.load_eval_cached("fixed_shape", stratum, 20)
        preds = []
        for d in eval_datas:
            req_arr = np.array([getattr(d.requirement_metrics, f) for f in fields], dtype=np.float32)
            px, py, pz, cur = solve_ws(jnp.asarray(d.boundary.r_cos, jnp.float32), jnp.asarray(d.boundary.z_sin, jnp.float32), jnp.asarray(req_arr, jnp.float32), cp_mult=cp_mult)
            cs = types.Coilset(coil_x_n=np.asarray(px).tolist(), coil_y_n=np.asarray(py).tolist(), coil_z_n=np.asarray(pz).tolist(), currents=np.asarray(cur).tolist(), n_field_periods=3, is_stellarator_symmetric=True)
            preds.append(d.model_copy(update={"predicted_coilset": cs}))
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        all_scores.extend(bs.per_instance)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    sf, mn = ov["strict_feasibility"], ov["mean"]
    print(f"WindingSurface cp_mult={cp_mult} | strict={sf:.4f} mean={mn:.4f}", flush=True)
    for f in fields:
        pr = np.mean([s.metric_scores.violations[f] <= 1e-3 for s in all_scores])
        mv = np.median([s.metric_scores.violations[f] for s in all_scores])
        print(f"  {f:40s} pass={pr:.3f} med_viol={mv:.4f}", flush=True)
