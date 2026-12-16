import os, pickle, time
os.environ["JAX_PLATFORMS"] = "cpu"
import numpy as np
import jax, jax.numpy as jnp
import jax2onnx, onnxruntime as ort
from pathlib import Path
import train_step4_v3_nedo as base

with open(Path.home() / "coilstellaration-work" / "checkpoints" / "step4_v3_weights.pkl", "rb") as f:
    w = pickle.load(f)

def precompute_halfperiod_surf(n_pol, n_tor, n_th=28, n_ze=28, nfp=3):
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
    cos_a = cos_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    sin_a = sin_a.reshape(n_th * n_ze, n_pol * n_tor).astype(np.float32)
    cos_ze = np.cos(ZE).reshape(n_th * n_ze).astype(np.float32)
    sin_ze = np.sin(ZE).reshape(n_th * n_ze).astype(np.float32)
    return [jnp.asarray(x) for x in (cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze)]

R_list, s_list = [], []
for k in range(3):
    a = 2.0 * np.pi * k / 3.0
    ca, sa = np.cos(a), np.sin(a)
    R_list.append(np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], np.float32))
    s_list.append(1.0)
    R_list.append(np.array([[ca, sa, 0.0], [sa, -ca, 0.0], [0.0, 0.0, -1.0]], np.float32))
    s_list.append(-1.0)
R_sym = jnp.asarray(np.stack(R_list, 0)) # (6, 3, 3)
s_sym = jnp.asarray(np.array(s_list, np.float32)) # (6,)

cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze = precompute_halfperiod_surf(5, 9, 20, 20, 3)
bases_bs = base.precompute_bases(5, 9, n_modes=15, n_pts=32, n_th=4, n_ze=4, nfp=3)
bases_cc = base.precompute_bases(5, 9, n_modes=15, n_pts=96, n_th=4, n_ze=4, nfp=3)
bases_cv = base.precompute_bases(5, 9, n_modes=15, n_pts=160, n_th=4, n_ze=4, nfp=3)
B_coil, dB_coil = jnp.asarray(bases_bs[0]), jnp.asarray(bases_bs[1])
B_cc = jnp.asarray(bases_cc[0])
dB_cv, d2B_cv = jnp.asarray(bases_cv[1]), jnp.asarray(bases_cv[2])
P, Pcc, Pcv, S = B_coil.shape[1], B_cc.shape[1], dB_cv.shape[1], cos_a.shape[0]
dt = jnp.float32(2.0 * np.pi / P)
ns = jnp.arange(-7, 8, dtype=jnp.float32)
spec_r = jnp.broadcast_to((0.002 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1)
diag_reg = jnp.concatenate([jnp.broadcast_to((1.0 + 0.05 * ns**2)[None, None, :], (5, 3, 15)).reshape(-1), jnp.ones(5, dtype=jnp.float32)])

def pure_cholesky_solve(A, b):
    N = A.shape[0]
    L = jnp.zeros_like(A)
    def col_body(j, L):
        s = jnp.sum(L[j, :]**2)
        Ljj = jnp.sqrt(jnp.maximum(A[j, j] - s, 1e-12))
        L = L.at[j, j].set(Ljj)
        col = (A[:, j] - L @ L[j, :]) / Ljj
        col_upd = jnp.where(jnp.arange(N) > j, col, L[:, j])
        return L.at[:, j].set(col_upd)
    L = jax.lax.fori_loop(0, N, col_body, L)
    def fwd_body(i, y):
        return y.at[i].set((b[i] - jnp.dot(L[i, :], y)) / L[i, i])
    y = jax.lax.fori_loop(0, N, fwd_body, jnp.zeros_like(b))
    def bwd_body(k, x):
        i = N - 1 - k
        return x.at[i].set((y[i] - jnp.dot(L[:, i], x)) / L[i, i])
    return jax.lax.fori_loop(0, N, bwd_body, jnp.zeros_like(b))

def build_jtj_and_g(x, surf_pts, surf_n, reqs, weights, idx_cc, idx_cp, x0_i_mean):
    w_fe, w_cc, w_cp, w_cv = weights
    req_cc, req_cp, req_cv, req_fe = reqs
    cm = x[:225].reshape(5, 3, 15)
    ci = x[225:] * 1e5

    # 1. fe + analytic J_fe (S, 230)
    c0 = jnp.einsum("ncm,mp->npc", cm, B_coil)
    dc0 = jnp.einsum("ncm,mp->npc", cm, dB_coil) * dt
    all_pts = jnp.einsum("kdc,npc->knpd", R_sym, c0).reshape(-1, 3)
    all_dl = jnp.einsum("kdc,npc->knpd", R_sym, dc0).reshape(-1, 3)
    all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)
    diff = surf_pts[:, None, :] - all_pts[None, :, :]
    d2 = jnp.sum(diff**2, axis=-1) + 1e-8
    inv_r3 = 1.0 / (d2 * jnp.sqrt(d2))
    cr = jnp.cross(all_dl[None, :, :], diff)
    w = all_I[None, :, None] * inv_r3[:, :, None]
    B = jnp.sum(cr * w, axis=1)
    B2 = jnp.sum(B**2, axis=-1) + 1e-8
    Bmag = jnp.sqrt(B2)
    Bn = jnp.sum(B * surf_n, axis=-1)
    fe = Bn / Bmag
    fe_viol = jax.nn.relu((jnp.abs(fe) - req_fe * 0.66) / req_fe)
    r_fe = 0.02 * (fe / req_fe) + w_fe * jnp.sign(fe) * fe_viol
    dr_dfe = 0.02 / req_fe + w_fe * jnp.where(jnp.abs(fe) > req_fe * 0.66, 1.0 / req_fe, 0.0)
    u = ((surf_n / Bmag[:, None]) - (Bn / (Bmag * B2))[:, None] * B) * dr_dfe[:, None]
    ucr = jnp.sum(u[:, None, :] * cr, axis=-1)
    J_ci_fe = jnp.einsum("sknp,k->sn", (ucr * inv_r3).reshape(S, 6, 5, P), s_sym) * 1e5
    g_dl = jnp.cross(diff, u[:, None, :]) * w
    g_pts = -(jnp.cross(u[:, None, :], all_dl[None, :, :]) * w - (3.0 * ucr * all_I[None, :] * inv_r3 / d2)[:, :, None] * diff)
    g_c0 = jnp.einsum("sknpd,kdc->snpc", g_pts.reshape(S, 6, 5, P, 3), R_sym)
    g_dc0 = jnp.einsum("sknpd,kdc->snpc", g_dl.reshape(S, 6, 5, P, 3), R_sym) * dt
    J_cm_fe = (jnp.einsum("snpc,mp->sncm", g_c0, B_coil) + jnp.einsum("snpc,mp->sncm", g_dc0, dB_coil)).reshape(S, 225)
    J_fe = jnp.concatenate([J_cm_fe, J_ci_fe], axis=-1)

    # 2. cc + cp: use jax.vmap(jax.value_and_grad) on tiny 3-vectors, then scatter to JTJ!
    # Actually, even simpler: r_cc has (5*Pcc,) = 480 residuals, each only depends on 2 coils -> compute J_cc via B_cc!
    c_pts_cc = jnp.einsum("ncm,mp->npc", cm, B_cc) # (5, Pcc, 3)
    all_cc = jnp.einsum("kdc,npc->knpd", R_sym, c_pts_cc).reshape(30, Pcc, 3)
    coil_j = idx_cc // Pcc
    node_q = idx_cc % Pcc
    sym_k = coil_j // 5
    prim_j = coil_j % 5
    pt_q = all_cc[coil_j, node_q]
    pt_prev = all_cc[coil_j, (node_q - 1) % Pcc]
    pt_next = all_cc[coil_j, (node_q + 1) % Pcc]

    def cc_pair_res_and_g(p, a, b):
        ab = b - a
        t = jnp.clip(jnp.sum((p - a) * ab) / (jnp.sum(ab**2) + 1e-10), 0.0, 1.0)
        proj = a + t * ab
        d = jnp.sqrt(jnp.sum((p - proj)**2) + 1e-10)
        return w_cc * jax.nn.relu((req_cc * 1.10 - d) / req_cc)

    def cc_both(p, prev, q, nxt):
        def f(p_, prev_, q_, nxt_):
            d1 = cc_pair_res_and_g(p_, prev_, q_)
            d2 = cc_pair_res_and_g(p_, q_, nxt_)
            return jnp.maximum(d1, d2)
        return jax.value_and_grad(f, argnums=(0, 1, 2, 3))(p, prev, q, nxt)

    r_cc, (gp, gprev, gq, gnxt) = jax.vmap(jax.vmap(cc_both))(c_pts_cc, pt_prev, pt_q, pt_next) # (5, Pcc)
    # Chain gp -> cm_i, and gprev/gq/gnxt -> R_sym[sym_k]^T -> cm_{prim_j}
    # Assemble J_cc (5*Pcc, 225) cleanly via 4 small scatter-free einsums? Wait: prim_j is per (5, Pcc)!
    # Scatter to (5*Pcc, 5, 3, 15): use one-hot on prim_j!
    oh_i = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] # (5, 1, 5, 1, 1)
    J_cc_i = oh_i * jnp.einsum("npc,mp->npcm", gp, B_cc)[:, :, None, :, :] # (5, Pcc, 5, 3, 15)
    oh_j = jax.nn.one_hot(prim_j, 5)[:, :, :, None, None] # (5, Pcc, 5, 1, 1)
    R_k = R_sym[sym_k] # (5, Pcc, 3, 3)
    g_prim_prev = jnp.einsum("npdc,npc->npd", R_k, gprev)
    g_prim_q = jnp.einsum("npdc,npc->npd", R_k, gq)
    g_prim_nxt = jnp.einsum("npdc,npc->npd", R_k, gnxt)
    B_prev = B_cc[:, (node_q - 1) % Pcc].transpose(1, 2, 0) # (5, Pcc, 15)
    B_q = B_cc[:, node_q].transpose(1, 2, 0)
    B_nxt = B_cc[:, (node_q + 1) % Pcc].transpose(1, 2, 0)
    J_cc_j = oh_j * (
        g_prim_prev[:, :, None, :, None] * B_prev[:, :, None, None, :]
        + g_prim_q[:, :, None, :, None] * B_q[:, :, None, None, :]
        + g_prim_nxt[:, :, None, :, None] * B_nxt[:, :, None, None, :]
    )
    J_cc = jnp.concatenate([(J_cc_i + J_cc_j).reshape(5 * Pcc, 225), jnp.zeros((5 * Pcc, 5), jnp.float32)], axis=-1)

    # 3. cp: (S, 230)
    cp_k = idx_cp // Pcc // 5
    cp_j = (idx_cp // Pcc) % 5
    cp_q = idx_cp % Pcc
    pt_cp = all_cc.reshape(-1, 3)[idx_cp]
    diff_cp0 = surf_pts - pt_cp
    d_cp = jnp.sqrt(jnp.sum(diff_cp0**2, axis=-1) + 1e-8)
    r_cp = w_cp * jax.nn.relu((req_cp * 1.07 - d_cp) / req_cp)
    g_cp_pt = jnp.where(d_cp < req_cp * 1.07, w_cp / req_cp / d_cp, 0.0)[:, None] * diff_cp0 # d(r_cp)/d(pt_cp) = +diff_cp0/d_cp * ...
    g_cp_prim = jnp.einsum("sdc,sc->sd", R_sym[cp_k], g_cp_pt) # (S, 3)
    B_cp = B_cc[:, cp_q].T # (S, 15)
    J_cp_cm = (jax.nn.one_hot(cp_j, 5)[:, :, None, None] * g_cp_prim[:, None, :, None] * B_cp[:, None, None, :]).reshape(S, 225)
    J_cp = jnp.concatenate([J_cp_cm, jnp.zeros((S, 5), jnp.float32)], axis=-1)

    # 4. curv: (5*Pcv, 230)
    dc = jnp.einsum("ncm,mp->npc", cm, dB_cv)
    d2c = jnp.einsum("ncm,mp->npc", cm, d2B_cv)
    def cv_pt(dc1, d2c1):
        spd = jnp.sqrt(jnp.sum(dc1**2) + 1e-8)
        curv = jnp.sqrt(jnp.sum(jnp.cross(dc1, d2c1)**2) + 1e-10) / (spd ** 3)
        return w_cv * jax.nn.relu((curv - req_cv * 0.90) / req_cv)
    r_cv, (g_dc, g_d2c) = jax.vmap(jax.vmap(jax.value_and_grad(cv_pt, argnums=(0, 1))))(dc, d2c)
    J_cv_cm = (jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * (
        g_dc[:, :, None, :, None] * dB_cv[None, :, :][..., None].transpose(0, 2, 1, 3) if False else 0
    ))
    # Clean einsum for J_cv: (5, Pcv, 5, 3, 15)
    J_cv_block = jnp.eye(5, dtype=jnp.float32)[:, None, :, None, None] * (
        g_dc[:, :, None, :, None] * dB_cv.T[None, :, None, None, :]
        + g_d2c[:, :, None, :, None] * d2B_cv.T[None, :, None, None, :]
    )
    J_cv = jnp.concatenate([J_cv_block.reshape(5 * Pcv, 225), jnp.zeros((5 * Pcv, 5), jnp.float32)], axis=-1)

    # 5. Combine JTJ and g!
    r_all = jnp.concatenate([r_fe, r_cc.reshape(-1), r_cp, r_cv.reshape(-1)])
    J_all = jnp.concatenate([J_fe, J_cc, J_cp, J_cv], axis=0)
    JTJ = J_all.T @ J_all
    g = J_all.T @ r_all
    # Add diagonal spec_r and mean current anchor directly!
    JTJ = JTJ + jnp.diag(jnp.concatenate([spec_r**2, jnp.full((5,), 0.04, jnp.float32)]))
    r_sm = spec_r * x[:225]
    r_i = (jnp.mean(x[225:]) - x0_i_mean) * 1.0
    g = g + jnp.concatenate([spec_r * r_sm, jnp.full((5,), 0.2 * r_i, jnp.float32)])
    cost = 0.5 * (jnp.sum(r_all**2) + jnp.sum(r_sm**2) + r_i**2)
    return cost, JTJ, g

# Quick benchmark in ORT CPU!
def one_step_ort(x, surf_pts, surf_n, reqs, weights, idx_cc, idx_cp):
    cost, JTJ, g = build_jtj_and_g(x, surf_pts, surf_n, reqs, weights, idx_cc, idx_cp, jnp.float32(1.0))
    A = JTJ + jnp.diag(jnp.maximum(jnp.diag(JTJ), 1e-3) * diag_reg)
    return pure_cholesky_solve(A, -g)

specs = [
    jax.ShapeDtypeStruct((230,), jnp.float32),
    jax.ShapeDtypeStruct((S, 3), jnp.float32),
    jax.ShapeDtypeStruct((S, 3), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((4,), jnp.float32),
    jax.ShapeDtypeStruct((5, Pcc), jnp.int32),
    jax.ShapeDtypeStruct((S,), jnp.int32),
]
m = jax2onnx.to_onnx(one_step_ort, specs, opset=20)
sess = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
ins = [np.ones(s.shape, np.float32 if s.dtype == jnp.float32 else np.int32) for s in specs]
feed = {inp.name: arr for inp, arr in zip(sess.get_inputs(), ins)}
_ = sess.run(None, feed)
t0 = time.perf_counter()
for _ in range(10):
    _ = sess.run(None, feed)
print(f"Full 1-step Analytic LM + Cholesky ORT CPU (S={S}, P={P}, Pcc={Pcc}, Pcv={Pcv}): {(time.perf_counter()-t0)/10*1000:.2f}ms")
