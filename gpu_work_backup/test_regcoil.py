import numpy as np, jax, jax.numpy as jnp
import eval_local
from coilstellaration import types
from coilstellaration.benchmark import scoring
from leaderboard.src.backend import config, evaluate
import train_step4_v3_nedo as base
from test_2d_pareto import make_stage
from jax.scipy.linalg import cho_factor, cho_solve

NFP = 3
N_COILS = 5
P_c = 64
bases_c = base.precompute_bases(5, 9, n_modes=15, n_pts=P_c, n_th=4, n_ze=4, nfp=3)
B_coil = jnp.asarray(bases_c[0], jnp.float32)
PINV_B_R = jnp.asarray(np.linalg.pinv(np.asarray(bases_c[0])), jnp.float32)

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

def precompute_p_surf(n_pol=5, n_tor=9, n_th=16, n_ze=16, nfp=3):
    N_tor = (n_tor - 1) // 2
    th = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False)
    ze = np.linspace(0.0, np.pi / nfp, n_ze, endpoint=True)
    TH, ZE = np.meshgrid(th, ze, indexing="ij")
    ms = np.arange(n_pol)[:, None]
    ns_s = np.arange(-N_tor, N_tor + 1)[None, :]
    ang = ms[None, None, :, :] * TH[:, :, None, None] - ns_s[None, None, :, :] * (nfp * ZE[:, :, None, None])
    ca, sa = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    return [jnp.asarray(x, jnp.float32) for x in (
        ca.reshape(n_th*n_ze, -1), sa.reshape(n_th*n_ze, -1),
        (-ms[None,None]*sa).reshape(n_th*n_ze, -1), (ns_s[None,None]*nfp*sa).reshape(n_th*n_ze, -1),
        (ms[None,None]*ca).reshape(n_th*n_ze, -1), (-ns_s[None,None]*nfp*ca).reshape(n_th*n_ze, -1),
        np.cos(ZE).reshape(-1), np.sin(ZE).reshape(-1)
    )]

ca_p, sa_p, dca_th_p, dca_ze_p, dsa_th_p, dsa_ze_p, cz_p, sz_p = precompute_p_surf()

NW_TH, NW_ZE = 16, 16
th_w = np.linspace(0.0, 2.0 * np.pi, NW_TH, endpoint=False)
ze_w = np.linspace(0.0, np.pi / NFP, NW_ZE, endpoint=True)
dth_w = 2.0 * np.pi / NW_TH
dze_w = (np.pi / NFP) / (NW_ZE - 1)
w_ze = np.ones(NW_ZE, dtype=np.float32)
w_ze[0] = 0.5; w_ze[-1] = 0.5
TH_w, ZE_w = np.meshgrid(th_w, ze_w, indexing="ij")
W_quad = jnp.asarray((dth_w * dze_w * np.broadcast_to(w_ze[None, :], (NW_TH, NW_ZE))).reshape(-1), jnp.float32)

lp_mask = np.zeros((5, 9), dtype=np.float32)
lp_mask[:3, 2:7] = 1.0
LP_MASK = jnp.asarray(lp_mask, jnp.float32)

ms_p = np.arange(5)[:, None]
ns_p = np.arange(-4, 5)[None, :]
ang_w = ms_p[None, None] * TH_w[:, :, None, None] - ns_p[None, None] * (NFP * ZE_w[:, :, None, None])
ca_w = jnp.asarray(np.cos(ang_w).reshape(NW_TH * NW_ZE, -1), jnp.float32)
sa_w = jnp.asarray(np.sin(ang_w).reshape(NW_TH * NW_ZE, -1), jnp.float32)
dca_th_w = jnp.asarray((-ms_p[None, None] * np.sin(ang_w)).reshape(NW_TH * NW_ZE, -1), jnp.float32)
dca_ze_w = jnp.asarray((ns_p[None, None] * NFP * np.sin(ang_w)).reshape(NW_TH * NW_ZE, -1), jnp.float32)
dsa_th_w = jnp.asarray((ms_p[None, None] * np.cos(ang_w)).reshape(NW_TH * NW_ZE, -1), jnp.float32)
dsa_ze_w = jnp.asarray((-ns_p[None, None] * NFP * np.cos(ang_w)).reshape(NW_TH * NW_ZE, -1), jnp.float32)
cz_w = jnp.asarray(np.cos(ZE_w).reshape(-1), jnp.float32)
sz_w = jnp.asarray(np.sin(ZE_w).reshape(-1), jnp.float32)

phi_modes = []
for n in range(1, 4):
    phi_modes.append((0, n))
for m in range(1, 5):
    for n in range(-3, 4):
        phi_modes.append((m, n))
K_PHI = len(phi_modes)
m_phi = np.array([p[0] for p in phi_modes], dtype=np.float32)[:, None]
n_phi = np.array([p[1] for p in phi_modes], dtype=np.float32)[:, None]
ang_phi = m_phi * TH_w.reshape(1, -1) - n_phi * (NFP * ZE_w.reshape(1, -1))
DPHI_TH = jnp.asarray((m_phi * np.cos(ang_phi)).T, jnp.float32)
DPHI_ZE = jnp.asarray((-n_phi * NFP * np.cos(ang_phi)).T, jnp.float32)
REG_PHI = jnp.asarray(1.0 + 0.1 * (m_phi[:, 0]**2 + (NFP * n_phi[:, 0])**2), jnp.float32)

def eval_surf_at_tz(rc_lp, zs_lp, d_off, th, ze):
    ms_j = jnp.arange(5, dtype=jnp.float32)[None, :, None]
    ns_j = jnp.arange(-4, 5, dtype=jnp.float32)[None, None, :]
    ang = ms_j * th[:, None, None] - ns_j * (NFP * ze[:, None, None])
    ca, sa = jnp.cos(ang), jnp.sin(ang)
    R = jnp.sum(rc_lp[None] * ca, axis=(1, 2))
    Z = jnp.sum(zs_lp[None] * sa, axis=(1, 2))
    dR_th = jnp.sum(rc_lp[None] * (-ms_j * sa), axis=(1, 2))
    dR_ze = jnp.sum(rc_lp[None] * (ns_j * NFP * sa), axis=(1, 2))
    dZ_th = jnp.sum(zs_lp[None] * (ms_j * ca), axis=(1, 2))
    dZ_ze = jnp.sum(zs_lp[None] * (-ns_j * NFP * ca), axis=(1, 2))
    cz, sz = jnp.cos(ze), jnp.sin(ze)
    pt = jnp.stack([R * cz, R * sz, Z], axis=-1)
    eth = jnp.stack([dR_th * cz, dR_th * sz, dZ_th], axis=-1)
    eze = jnp.stack([dR_ze * cz - R * sz, dR_ze * sz + R * cz, dZ_ze], axis=-1)
    nv = jnp.cross(eth, eze, axis=-1)
    nhat = nv / jnp.sqrt(jnp.sum(nv**2, axis=-1, keepdims=True) + 1e-12)
    return pt + d_off * nhat

@jax.jit
def regcoil_init(b_rcos, b_zsin, reqs, lam_reg=1e-3, cp_mult=1.18):
    rc_f, zs_f = b_rcos.reshape(-1), b_zsin.reshape(-1)
    R_s, Z_s = ca_p @ rc_f, sa_p @ zs_f
    dR_th, dR_ze = dca_th_p @ rc_f, dca_ze_p @ rc_f
    dZ_th, dZ_ze = dsa_th_p @ zs_f, dsa_ze_p @ zs_f
    surf_pts = jnp.stack([R_s * cz_p, R_s * sz_p, Z_s], axis=-1)
    e_th = jnp.stack([dR_th * cz_p, dR_th * sz_p, dZ_th], axis=-1)
    e_ze = jnp.stack([dR_ze * cz_p - R_s * sz_p, dR_ze * sz_p + R_s * cz_p, dZ_ze], axis=-1)
    nv = jnp.cross(e_th, e_ze, axis=-1)
    surf_n = nv / jnp.sqrt(jnp.sum(nv**2, axis=-1, keepdims=True) + 1e-12)
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th)) + 1e-8)

    R0 = jnp.abs(b_rcos[0, 4]) + 1e-6
    rc_lp = (b_rcos * LP_MASK).reshape(-1)
    zs_lp = (b_zsin * LP_MASK).reshape(-1)
    Rw, Zw = ca_w @ rc_lp, sa_w @ zs_lp
    dRw_th, dRw_ze = dca_th_w @ rc_lp, dca_ze_w @ rc_lp
    dZw_th, dZw_ze = dsa_th_w @ zs_lp, dsa_ze_w @ zs_lp
    pw0 = jnp.stack([Rw * cz_w, Rw * sz_w, Zw], axis=-1)
    ew_th0 = jnp.stack([dRw_th * cz_w, dRw_th * sz_w, dZw_th], axis=-1)
    ew_ze0 = jnp.stack([dRw_ze * cz_w - Rw * sz_w, dRw_ze * sz_w + Rw * cz_w, dZw_ze], axis=-1)
    nw_vec = jnp.cross(ew_th0, ew_ze0, axis=-1)
    nw_hat = nw_vec / jnp.sqrt(jnp.sum(nw_vec**2, axis=-1, keepdims=True) + 1e-12)
    r_ax = jnp.stack([R0 * cz_w, R0 * sz_w, jnp.zeros_like(Rw)], axis=-1)
    out_sign = jnp.where(jnp.mean(jnp.sum(nw_hat * (pw0 - r_ax), axis=-1)) >= 0.0, 1.0, -1.0)
    d_off = jnp.maximum(reqs[1], 0.1) * mr_unit * cp_mult * out_sign

    pw = pw0 + d_off * nw_hat
    all_pw = jnp.einsum("kdc,wc->kwd", R_sym, pw)
    diff = surf_pts[:, None, None, :] - all_pw[None, :, :, :]
    d2 = jnp.sum(diff * diff, axis=-1) + 1e-8
    inv_r3 = jax.lax.rsqrt(d2) / d2

    eth_sym = jnp.einsum("kdc,wc->kwd", R_sym, ew_th0) * s_sym[:, None, None]
    eze_sym = jnp.einsum("kdc,wc->kwd", R_sym, ew_ze0) * s_sym[:, None, None]
    G0 = jnp.float32(1.0 / (2.0 * np.pi))
    cr_th = jnp.sum(jnp.cross(eth_sym[None], diff) * surf_n[:, None, None, :], axis=-1) * inv_r3 * W_quad[None, None, :]
    cr_ze = jnp.sum(jnp.cross(eze_sym[None], diff) * surf_n[:, None, None, :], axis=-1) * inv_r3 * W_quad[None, None, :]
    G_th = jnp.sum(cr_th, axis=1)
    G_ze = jnp.sum(cr_ze, axis=1)
    b0 = jnp.sum(-G0 * G_th, axis=1)
    M_phi = G_ze @ DPHI_TH - G_th @ DPHI_ZE

    MTM = M_phi.T @ M_phi
    scale = jnp.mean(jnp.diag(MTM)) + 1e-8
    phi_sol = jnp.linalg.solve(MTM + lam_reg * scale * jnp.diag(REG_PHI), -(M_phi.T @ b0))

    th_c = jnp.linspace(0.0, 2.0 * np.pi, P_c, endpoint=False)
    ze_targets = (np.pi / NFP) * (jnp.arange(N_COILS, dtype=jnp.float32) + 0.5) / N_COILS
    m_j = jnp.asarray(m_phi[:, 0], jnp.float32)[None, :]
    n_j = jnp.asarray(n_phi[:, 0], jnp.float32)[None, :]

    def extract_coil(ze_t):
        ze_v = jnp.full((P_c,), ze_t, jnp.float32)
        for _ in range(4):
            ang = m_j * th_c[:, None] - n_j * (NFP * ze_v[:, None])
            phi_v = G0 * ze_v + jnp.sin(ang) @ phi_sol
            dphi_ze = G0 + jnp.cos(ang) @ (-n_j[0] * NFP * phi_sol)
            step = jnp.clip((G0 * ze_t - phi_v) / (jnp.where(jnp.abs(dphi_ze) > 1e-3, dphi_ze, 1e-3)), -0.15, 0.15)
            ze_v = jnp.clip(ze_v + step, 0.01, np.pi / NFP - 0.01)
        return eval_surf_at_tz(rc_lp.reshape(5, 9), zs_lp.reshape(5, 9), d_off, th_c, ze_v)

    coil_pts = jax.vmap(extract_coil)(ze_targets)
    cm = jnp.matmul(coil_pts.transpose(0, 2, 1), PINV_B_R)
    curr = jnp.full((5,), 1e5 * R0, jnp.float32)
    return cm, curr, R0

s2 = make_stage(24, 24, 32, 128, 240)
def jax_solve(A, b): return cho_solve(cho_factor(A), b)

fields = [
    "min_normalized_coil_to_coil_distance",
    "min_normalized_coil_to_plasma_distance",
    "max_normalized_coil_curvature",
    "max_normalized_field_error",
]

for k_lm in [0, 3, 6]:
    @jax.jit
    def fn(b_rcos, b_zsin, reqs):
        cm, curr, R0 = regcoil_init(b_rcos, b_zsin, reqs)
        if k_lm > 0:
            rc_n, zs_n = (b_rcos / R0).reshape(-1), (b_zsin / R0).reshape(-1)
            x = jnp.concatenate([(cm / R0).reshape(-1), (curr / R0) / 1e5]).astype(jnp.float32)
            w = jnp.array([25.0, 35.0, 30.0, 30.0], dtype=jnp.float32)
            x, _, _ = s2(x, w, jnp.float32(0.05), rc_n, zs_n, reqs, k_lm, jax_solve)
            cm_f = x[:225].reshape(5, 3, 15) * R0
            ci_f = (x[225:] * 1e5) * R0
            return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], ci_f
        return cm[:, 0, :], cm[:, 1, :], cm[:, 2, :], curr

    achieved_cache = {}
    all_scores = []
    for stratum in ("loose", "medium", "tight"):
        eval_datas = eval_local.load_eval_cached("fixed_shape", stratum, 20)
        preds = []
        for d in eval_datas:
            req_arr = np.array([getattr(d.requirement_metrics, f) for f in fields], dtype=np.float32)
            px, py, pz, cur = fn(jnp.asarray(d.boundary.r_cos, jnp.float32), jnp.asarray(d.boundary.z_sin, jnp.float32), jnp.asarray(req_arr, jnp.float32))
            cs = types.Coilset(coil_x_n=np.asarray(px).tolist(), coil_y_n=np.asarray(py).tolist(), coil_z_n=np.asarray(pz).tolist(), currents=np.asarray(cur).tolist(), n_field_periods=3, is_stellarator_symmetric=True)
            preds.append(d.model_copy(update={"predicted_coilset": cs}))
        bs, _ = evaluate.evaluate_data(preds, deadline=None, achieved_cache=achieved_cache)
        all_scores.extend(bs.per_instance)
    ov = scoring.aggregate_instances(all_scores, config.SCORING_SETTINGS)
    sf, mn = ov["strict_feasibility"], ov["mean"]
    print(f"REGCOIL + K_lm={k_lm} | strict={sf:.4f} mean={mn:.4f}", flush=True)
    for f in fields:
        pr = np.mean([s.metric_scores.violations[f] <= 1e-3 for s in all_scores])
        mv = np.median([s.metric_scores.violations[f] for s in all_scores])
        print(f"  {f:40s} pass={pr:.3f} med_viol={mv:.4f}", flush=True)
