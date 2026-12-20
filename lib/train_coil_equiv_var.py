import os, pickle, time
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import optax

print("Devices:", jax.devices(), flush=True)

N_MAX = 8
S_MAX = 10  # max 2 * nfp (nfp <= 5)
N_TH_C = 16
N_TH_S = 12
N_ZE_S = 12
P_BS = 20

th_c = jnp.asarray(np.linspace(0, 2 * np.pi, N_TH_C, endpoint=False, dtype=np.float32))
ms_b = jnp.arange(5, dtype=jnp.float32)[None, None, :, None]
ns_b = jnp.arange(-4, 5, dtype=jnp.float32)[None, None, None, :]

# Coil evaluation bases (15 modes, P_BS pts)
M_c = 7
t_bs = np.linspace(0.0, 2.0 * np.pi, P_BS, endpoint=False, dtype=np.float32)
ks = np.arange(-M_c, M_c + 1, dtype=np.float32)
B_bs = jnp.asarray(np.where(ks[:, None] < 0, np.sin((-ks[:, None]) * t_bs[None, :]), np.cos(ks[:, None] * t_bs[None, :])), jnp.float32)
dB_bs = jnp.asarray(np.where(ks[:, None] < 0, (-ks[:, None]) * np.cos((-ks[:, None]) * t_bs[None, :]), -ks[:, None] * np.sin(ks[:, None] * t_bs[None, :])), jnp.float32)
d2B_bs = jnp.asarray(np.where(ks[:, None] < 0, -((-ks[:, None])**2) * np.sin((-ks[:, None]) * t_bs[None, :]), -(ks[:, None]**2) * np.cos(ks[:, None] * t_bs[None, :])), jnp.float32)
B_pinv_16 = jnp.asarray(np.linalg.pinv(
    np.where(ks[:, None] < 0, np.sin((-ks[:, None]) * np.linspace(0, 2*np.pi, N_TH_C, endpoint=False)[None, :]),
             np.cos(ks[:, None] * np.linspace(0, 2*np.pi, N_TH_C, endpoint=False)[None, :])).T
).T, jnp.float32)
dt_bs = jnp.float32(2.0 * np.pi / P_BS)

spec_cm1 = jnp.asarray(0.5 / (1.0 + 0.15 * ks**2), jnp.float32)
spec_scale = jnp.concatenate([jnp.broadcast_to(spec_cm1, (3, 15)).reshape(45), jnp.array([1.0], jnp.float32)])

# Surface grid (N_TH_S, N_ZE_S) in normalized u in [0,1), v in [0,1) -> ze = v * 2*pi/nfp
u_s = np.linspace(0, 2 * np.pi, N_TH_S, endpoint=False, dtype=np.float32)
v_s = np.linspace(0, 2 * np.pi, N_ZE_S, endpoint=False, dtype=np.float32)  # represents nfp * ze
US, VS = np.meshgrid(u_s, v_s, indexing="ij")  # (12, 12)
ms_s = np.arange(5, dtype=np.float32)[:, None]
ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
ang_s = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
cos_s = jnp.asarray(np.cos(ang_s).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
sin_s = jnp.asarray(np.sin(ang_s).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dcos_dth_s = jnp.asarray((-ms_s[None, None, :, :] * np.sin(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dcos_dnze_s = jnp.asarray((ns_s[None, None, :, :] * np.sin(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dsin_dth_s = jnp.asarray((ms_s[None, None, :, :] * np.cos(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
dsin_dnze_s = jnp.asarray((-ns_s[None, None, :, :] * np.cos(ang_s)).reshape(N_TH_S * N_ZE_S, 45), jnp.float32)
vs_flat = jnp.asarray(VS.reshape(N_TH_S * N_ZE_S), jnp.float32)


def make_var_tokens(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n = (b_rcos / R0).reshape(45)
    zs_n = (b_zsin / R0).reshape(45)
    nfp_f = jnp.asarray(nfp, jnp.float32)
    nc_f = jnp.asarray(ncoils, jnp.float32)

    idx = jnp.arange(N_MAX, dtype=jnp.float32)
    mask_c = idx < nc_f
    ze_c = (jnp.minimum(idx, nc_f - 1.0) + 0.5) * (jnp.pi / (nfp_f * nc_f))
    ze_prev = jnp.where(idx == 0.0, -ze_c[0], (jnp.maximum(idx - 1.0, 0.0) + 0.5) * (jnp.pi / (nfp_f * nc_f)))
    ze_next = jnp.where(idx >= nc_f - 1.0, 2.0 * (jnp.pi / nfp_f) - ze_c, (jnp.minimum(idx + 1.0, nc_f - 1.0) + 0.5) * (jnp.pi / (nfp_f * nc_f)))

    def eval_ring(ze_vec):
        # ze_vec: (N_MAX,) -> (N_MAX, N_TH_C, 45)
        ang = ms_b * th_c[None, :, None, None] - ns_b * (nfp_f * ze_vec[:, None, None, None])
        ca = jnp.cos(ang).reshape(N_MAX, N_TH_C, 45)
        sa = jnp.sin(ang).reshape(N_MAX, N_TH_C, 45)
        dc = (nfp_f * ns_b * jnp.sin(ang)).reshape(N_MAX, N_TH_C, 45)
        ds = (-nfp_f * ns_b * jnp.cos(ang)).reshape(N_MAX, N_TH_C, 45)
        R = ca @ rc_n
        Z = sa @ zs_n
        dR = dc @ rc_n
        dZ = ds @ zs_n
        return R, Z, dR, dZ

    Rc, Zc, dRc, dZc = eval_ring(ze_c)
    Rp, Zp, _, _ = eval_ring(ze_prev)
    Rn, Zn, _, _ = eval_ring(ze_next)

    # Smooth offset init for variable (nfp, ncoils)
    ze_s = vs_flat / nfp_f
    R_s = cos_s @ rc_n
    dZ_th_s = dsin_dth_s @ zs_n
    mr_unit = jnp.sqrt(jnp.abs(2.0 * jnp.mean(R_s * dZ_th_s)) + 1e-8)

    R_ctr = jnp.mean(Rc, axis=-1, keepdims=True)
    Z_ctr = jnp.mean(Zc, axis=-1, keepdims=True)
    r_max = jnp.max(jnp.sqrt((Rc - R_ctr)**2 + (Zc - Z_ctr)**2 + 1e-8), axis=-1, keepdims=True)
    r_coil = r_max + reqs[1] * mr_unit * 1.20
    R_coil = R_ctr + r_coil * jnp.cos(th_c[None, :])
    Z_coil = Z_ctr + r_coil * jnp.sin(th_c[None, :])
    cx_pts = R_coil * jnp.cos(ze_c[:, None])
    cy_pts = R_coil * jnp.sin(ze_c[:, None])
    cz_pts = Z_coil
    cm0 = jnp.stack([
        cx_pts @ B_pinv_16,
        cy_pts @ B_pinv_16,
        cz_pts @ B_pinv_16,
    ], axis=1)  # (N_MAX, 3, 15)
    cur0 = jnp.full((N_MAX,), 3e5, jnp.float32)

    # Sinusoidal coil-slot positional encoding (works for any ncoils)
    phi = (idx + 0.5) / nc_f
    pos = jnp.stack([
        jnp.sin(jnp.pi * phi), jnp.cos(jnp.pi * phi),
        jnp.sin(2.0 * jnp.pi * phi), jnp.cos(2.0 * jnp.pi * phi),
        phi,
    ], axis=1)  # (N_MAX, 5)

    glob = jnp.concatenate([
        rc_n, zs_n, reqs, jnp.log(jnp.maximum(reqs, 1e-4)),
        jnp.array([jnp.log(nfp_f), jnp.log(nc_f), 1.0 / nfp_f, 1.0 / nc_f], jnp.float32)
    ])  # 102
    glob8 = jnp.broadcast_to(glob[None, :], (N_MAX, glob.shape[0]))

    toks = jnp.concatenate([
        Rc, Zc, dRc, dZc,
        Rp[:, ::2], Zp[:, ::2], Rn[:, ::2], Zn[:, ::2],
        cm0.reshape(N_MAX, 45), (cur0 / 1e5)[:, None], pos, glob8
    ], axis=1)  # (N_MAX, 249)
    return toks, cm0, cur0, R0, mr_unit, mask_c


TOK_DIM = 16 * 4 + 8 * 4 + 45 + 1 + 5 + 102  # 249


def init_var(key, in_dim=TOK_DIM, h=512, n_blocks=4):
    keys = jax.random.split(key, 1 + 2 * n_blocks + 9)
    w0 = jax.random.normal(keys[0], (in_dim, h), jnp.float32) * jnp.sqrt(2.0 / in_dim)
    blocks = []
    for i in range(n_blocks):
        w1 = jax.random.normal(keys[1+2*i], (h, h), jnp.float32) * jnp.sqrt(2.0 / h)
        w2 = jax.random.normal(keys[2+2*i], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        blocks.append((w1, jnp.zeros(h, jnp.float32), w2, jnp.zeros(h, jnp.float32)))
    attns = []
    for j in range(2):
        b = -9 + 4 * j
        wq = jax.random.normal(keys[b], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
        wk = jax.random.normal(keys[b+1], (h, h), jnp.float32) * jnp.sqrt(1.0 / h)
        wv = jax.random.normal(keys[b+2], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        wo = jax.random.normal(keys[b+3], (h, h), jnp.float32) * (0.1 * jnp.sqrt(2.0 / h))
        attns.append((wq, wk, wv, wo))
    w_out = jax.random.normal(keys[-1], (h, 46), jnp.float32) * 1e-3
    return {
        "in": (w0, jnp.zeros(h, jnp.float32)),
        "blocks": blocks,
        "attns": attns,
        "out": (w_out, jnp.zeros(46, jnp.float32)),
    }


def attn_block(h, attn_p, mask_c):
    wq, wk, wv, wo = attn_p
    h_dim = h.shape[-1]
    head_dim = h_dim // 4
    q = (h @ wq).reshape(N_MAX, 4, head_dim).transpose(1, 0, 2)
    k = (h @ wk).reshape(N_MAX, 4, head_dim).transpose(1, 0, 2)
    v = (h @ wv).reshape(N_MAX, 4, head_dim).transpose(1, 0, 2)
    logits = jnp.matmul(q, k.transpose(0, 2, 1)) / jnp.sqrt(jnp.float32(head_dim))
    logits = jnp.where(mask_c[None, None, :], logits, -1e9)
    att = jax.nn.softmax(logits, axis=-1)
    return jnp.matmul(att, v).transpose(1, 0, 2).reshape(N_MAX, h_dim) @ wo


def forward_var(params, b_rcos, b_zsin, reqs, nfp, ncoils):
    toks, cm0, cur0, R0, mr_unit, mask_c = make_var_tokens(b_rcos, b_zsin, reqs, nfp, ncoils)
    wi, bi = params["in"]
    h = jax.nn.silu(toks @ wi + bi)
    for w1, b1, w2, b2 in params["blocks"][:2]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    h = h + attn_block(h, params["attns"][0], mask_c)
    for w1, b1, w2, b2 in params["blocks"][2:]:
        h = h + jax.nn.silu(jax.nn.silu(h @ w1 + b1) @ w2 + b2)
    h = h + attn_block(h, params["attns"][1], mask_c)
    wo, bo = params["out"]
    delta = (h @ wo + bo) * spec_scale[None, :]
    cm = cm0 + delta[:, :45].reshape(N_MAX, 3, 15)
    cur = cur0 + delta[:, 45] * 1e5
    cx = cm[:, 0, :] * R0
    cy = cm[:, 1, :] * R0
    cz = cm[:, 2, :] * R0
    currents = cur * R0
    return cx, cy, cz, currents, mask_c, mr_unit, R0


def var_physics_loss(cx, cy, cz, cur, b_rcos, b_zsin, reqs, nfp, ncoils, mask_c, mr_unit, R0):
    cm = jnp.stack([cx, cy, cz], axis=1) / R0  # (N_MAX, 3, 15)
    ci = cur / R0
    nfp_f = jnp.asarray(nfp, jnp.float32)

    # Symmetry rotations for s = 0..S_MAX-1
    s_idx = jnp.arange(S_MAX, dtype=jnp.int32)
    mask_s = s_idx < (2 * nfp)
    ang_rot = (jnp.where(s_idx % 2 == 0, s_idx // 2, (s_idx + 1) // 2) * (2.0 * jnp.pi / nfp_f))
    ca, sa = jnp.cos(ang_rot), jnp.sin(ang_rot)
    is_refl = (s_idx % 2 == 1)
    # Build (S_MAX, 3, 3)
    R_sym = jnp.zeros((S_MAX, 3, 3), jnp.float32)
    R_sym = R_sym.at[:, 0, 0].set(ca)
    R_sym = R_sym.at[:, 0, 1].set(jnp.where(is_refl, sa, -sa))
    R_sym = R_sym.at[:, 1, 0].set(sa)
    R_sym = R_sym.at[:, 1, 1].set(jnp.where(is_refl, -ca, ca))
    R_sym = R_sym.at[:, 2, 2].set(jnp.where(is_refl, -1.0, 1.0))
    s_sign = jnp.where(is_refl, -1.0, 1.0)

    # Surface points & normals
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    ze_s = vs_flat / nfp_f
    R_s = cos_s @ rc_n
    Z_s = sin_s @ zs_n
    dR_th = dcos_dth_s @ rc_n
    dR_ze = (dcos_dnze_s @ rc_n) * nfp_f
    dZ_th = dsin_dth_s @ zs_n
    dZ_ze = (dsin_dnze_s @ zs_n) * nfp_f
    cze, sze = jnp.cos(ze_s), jnp.sin(ze_s)
    sx, sy, sz = (R_s * cze)[:, None], (R_s * sze)[:, None], Z_s[:, None]
    ethx, ethy, ethz = dR_th * cze, dR_th * sze, dZ_th
    ezex, ezey, ezez = dR_ze * cze - R_s * sze, dR_ze * sze + R_s * cze, dZ_ze
    nvx, nvy, nvz = ethy * ezez - ethz * ezey, ethz * ezex - ethx * ezez, ethx * ezey - ethy * ezex
    inv_nv = jax.lax.rsqrt(nvx*nvx + nvy*nvy + nvz*nvz + 1e-12)
    nx, ny, nz = (nvx * inv_nv)[:, None], (nvy * inv_nv)[:, None], (nvz * inv_nv)[:, None]

    # Coil points: (N_MAX, P_BS)
    c0x = cm[:, 0, :] @ B_bs
    c0y = cm[:, 1, :] @ B_bs
    c0z = cm[:, 2, :] @ B_bs
    dc0x = (cm[:, 0, :] @ dB_bs) * dt_bs
    dc0y = (cm[:, 1, :] @ dB_bs) * dt_bs
    dc0z = (cm[:, 2, :] @ dB_bs) * dt_bs

    # All symmetry-expanded coils: (S_MAX, N_MAX, P_BS)
    px = R_sym[:, 0, 0, None, None]*c0x + R_sym[:, 0, 1, None, None]*c0y + R_sym[:, 0, 2, None, None]*c0z
    py = R_sym[:, 1, 0, None, None]*c0x + R_sym[:, 1, 1, None, None]*c0y + R_sym[:, 1, 2, None, None]*c0z
    pz = R_sym[:, 2, 0, None, None]*c0x + R_sym[:, 2, 1, None, None]*c0y + R_sym[:, 2, 2, None, None]*c0z
    dlx = R_sym[:, 0, 0, None, None]*dc0x + R_sym[:, 0, 1, None, None]*dc0y + R_sym[:, 0, 2, None, None]*dc0z
    dly = R_sym[:, 1, 0, None, None]*dc0x + R_sym[:, 1, 1, None, None]*dc0y + R_sym[:, 1, 2, None, None]*dc0z
    dlz = R_sym[:, 2, 0, None, None]*dc0x + R_sym[:, 2, 1, None, None]*dc0y + R_sym[:, 2, 2, None, None]*dc0z

    valid_sc = (mask_s[:, None] & mask_c[None, :])[:, :, None]  # (S_MAX, N_MAX, 1)
    I_sc = (s_sign[:, None] * ci[None, :])[:, :, None] * valid_sc.astype(jnp.float32)

    # Flatten (S_MAX * N_MAX * P_BS) = 1600
    M_tot = S_MAX * N_MAX * P_BS
    pxf, pyf, pzf = px.reshape(1, M_tot), py.reshape(1, M_tot), pz.reshape(1, M_tot)
    dlxf, dlyf, dlzf = dlx.reshape(1, M_tot), dly.reshape(1, M_tot), dlz.reshape(1, M_tot)
    If = jnp.broadcast_to(I_sc, (S_MAX, N_MAX, P_BS)).reshape(1, M_tot)

    rx, ry, rz = sx - pxf, sy - pyf, sz - pzf
    r2 = rx*rx + ry*ry + rz*rz + 1e-8
    wI = If * (jax.lax.rsqrt(r2) / r2)
    Bx = jnp.sum((dlyf * rz - dlzf * ry) * wI, axis=1, keepdims=True)
    By = jnp.sum((dlzf * rx - dlxf * rz) * wI, axis=1, keepdims=True)
    Bz = jnp.sum((dlxf * ry - dlyf * rx) * wI, axis=1, keepdims=True)
    B_mag = jnp.sqrt(Bx*Bx + By*By + Bz*Bz + 1e-12)
    fe = jnp.abs(Bx * nx + By * ny + Bz * nz) / B_mag
    max_fe = jnp.max(fe)
    loss_fe = jnp.mean(jax.nn.softplus((fe - reqs[3] * 0.85) / (0.1 * reqs[3]))**2) + jnp.maximum(0.0, max_fe / reqs[3] - 0.92)**2

    # Coil-plasma distance (mask invalid coils/syms with 1e6)
    valid_flat = jnp.broadcast_to(valid_sc, (S_MAX, N_MAX, P_BS)).reshape(1, M_tot)
    d2_cp = jnp.where(valid_flat, (sx - pxf)**2 + (sy - pyf)**2 + (sz - pzf)**2, 1e6)
    min_cp = jnp.sqrt(jnp.min(d2_cp) + 1e-8) / mr_unit
    loss_cp = jax.nn.relu(reqs[1] * 1.05 - min_cp) ** 2

    # Coil-coil distance (base coils vs all valid sym coils excluding self)
    c0xf, c0yf, c0zf = c0x.reshape(N_MAX * P_BS, 1), c0y.reshape(N_MAX * P_BS, 1), c0z.reshape(N_MAX * P_BS, 1)
    # self mask: s==0 and c_i == c_j
    c_id = jnp.repeat(jnp.arange(N_MAX), P_BS)[:, None]  # (N_MAX*P_BS, 1)
    sc_s = jnp.repeat(jnp.arange(S_MAX), N_MAX * P_BS)[None, :]
    sc_c = jnp.tile(jnp.repeat(jnp.arange(N_MAX), P_BS), S_MAX)[None, :]
    valid_i = jnp.repeat(mask_c, P_BS)[:, None]
    valid_pair = valid_i & valid_flat & ~((sc_s == 0) & (c_id == sc_c))
    d2_cc = jnp.where(valid_pair, (c0xf - pxf)**2 + (c0yf - pyf)**2 + (c0zf - pzf)**2, 1e6)
    min_cc = jnp.sqrt(jnp.min(d2_cc) + 1e-8) / mr_unit
    loss_cc = jax.nn.relu(reqs[0] * 1.05 - min_cc) ** 2

    # Curvature
    dcx, dcy, dcz = cm[:, 0, :] @ dB_bs, cm[:, 1, :] @ dB_bs, cm[:, 2, :] @ dB_bs
    d2x, d2y, d2z = cm[:, 0, :] @ d2B_bs, cm[:, 1, :] @ d2B_bs, cm[:, 2, :] @ d2B_bs
    cxx, cxy, cxz = dcy * d2z - dcz * d2y, dcz * d2x - dcx * d2z, dcx * d2y - dcy * d2x
    spd2 = dcx*dcx + dcy*dcy + dcz*dcz + 1e-8
    cv = jnp.sqrt(cxx*cxx + cxy*cxy + cxz*cxz + 1e-10) / (spd2 * jnp.sqrt(spd2)) * mr_unit
    cv = jnp.where(mask_c[:, None], cv, 0.0)
    max_cv = jnp.max(cv)
    loss_cv = jax.nn.relu(max_cv / reqs[2] - 0.90) ** 2

    strict_ok = (min_cc >= reqs[0]) & (min_cp >= reqs[1]) & (max_cv <= reqs[2]) & (max_fe <= reqs[3])
    return 10.0 * loss_fe + 20.0 * (loss_cc + loss_cp + loss_cv), strict_ok, max_fe


def main():
    t0 = time.time()
    dv = np.load(Path.home() / "coilstellaration-work/data_cache/variable_shape_train.npz")
    df = np.load(Path.home() / "coilstellaration-work/data_cache/fixed_shape_train.npz")

    tr_v = ~dv["is_holdout"]
    ho_v = dv["is_holdout"]

    # Unified dataset: all variable_shape train + 130k fixed_shape train
    n_f = int((~df["is_holdout"]).sum())
    n_v = int(tr_v.sum())
    print(f"Train samples: var={n_v}, fixed={n_f}", flush=True)

    v_brc = dv["boundary_r_cos"][tr_v]
    v_bzs = dv["boundary_z_sin"][tr_v]
    v_req = dv["reqs"][tr_v]
    v_nfp = dv["n_field_periods"][tr_v]
    v_nc = dv["n_coils_per_half_period"][tr_v]
    v_cm = np.stack([dv["coil_x_n"][tr_v], dv["coil_y_n"][tr_v], dv["coil_z_n"][tr_v]], axis=2)  # (N, 8, 3, 15)
    v_cur = dv["currents"][tr_v]

    tr_f = ~df["is_holdout"]
    f_brc = df["boundary_r_cos"][tr_f]
    f_bzs = df["boundary_z_sin"][tr_f]
    f_req = df["reqs"][tr_f]
    f_nfp = np.full(n_f, 3, dtype=np.int32)
    f_nc = np.full(n_f, 5, dtype=np.int32)
    f_cm = np.zeros((n_f, N_MAX, 3, 15), dtype=np.float32)
    f_cm[:, :5] = np.stack([df["coil_x_n"][tr_f], df["coil_y_n"][tr_f], df["coil_z_n"][tr_f]], axis=2)
    f_cur = np.zeros((n_f, N_MAX), dtype=np.float32)
    f_cur[:, :5] = df["currents"][tr_f]

    brc = np.concatenate([v_brc, f_brc], axis=0)
    bzs = np.concatenate([v_bzs, f_bzs], axis=0)
    req = np.concatenate([v_req, f_req], axis=0)
    nfp = np.concatenate([v_nfp, f_nfp], axis=0)
    nc = np.concatenate([v_nc, f_nc], axis=0)
    cm_gt = np.concatenate([v_cm, f_cm], axis=0)
    cur_gt = np.concatenate([v_cur, f_cur], axis=0)
    N_tot = len(brc)

    # Validation slice (256 variable_shape holdout)
    va_brc = jnp.asarray(dv["boundary_r_cos"][ho_v][:256])
    va_bzs = jnp.asarray(dv["boundary_z_sin"][ho_v][:256])
    va_req = jnp.asarray(dv["reqs"][ho_v][:256])
    va_nfp = jnp.asarray(dv["n_field_periods"][ho_v][:256])
    va_nc = jnp.asarray(dv["n_coils_per_half_period"][ho_v][:256])

    params = init_var(jax.random.PRNGKey(42))
    steps = 30000
    sched = optax.cosine_decay_schedule(5e-4, steps, alpha=0.02)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def batch_loss(p, b_r, b_z, b_q, b_nf, b_nc, b_cm, b_cu):
        def one(r, z, q, nf, nc_, cgt, igt):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            phys_l, ok, fe = var_physics_loss(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
            cm_pred = jnp.stack([cx, cy, cz], axis=1) / R0
            gt_n = cgt / R0
            m = mask_c[:, None, None].astype(jnp.float32)
            mse_c = jnp.sum(((cm_pred - gt_n) ** 2) * m) / (jnp.sum(m) * 45.0)
            mse_i = jnp.sum(((cur / R0 - igt / R0) / 1e5) ** 2 * mask_c.astype(jnp.float32)) / jnp.sum(mask_c)
            return phys_l + 2.0 * mse_c + 0.5 * mse_i, ok, fe
        ls, oks, fes = jax.vmap(one)(b_r, b_z, b_q, b_nf, b_nc, b_cm, b_cu)
        return jnp.mean(ls), (jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes))

    @jax.jit
    def step_fn(p, st, b_r, b_z, b_q, b_nf, b_nc, b_cm, b_cu):
        (l, aux), grads = jax.value_and_grad(batch_loss, has_aux=True)(p, b_r, b_z, b_q, b_nf, b_nc, b_cm, b_cu)
        ups, st = opt.update(grads, st, p)
        return optax.apply_updates(p, ups), st, l, aux

    @jax.jit
    def val_fn(p):
        def one(r, z, q, nf, nc_):
            cx, cy, cz, cur, mask_c, mr_unit, R0 = forward_var(p, r, z, q, nf, nc_)
            l, ok, fe = var_physics_loss(cx, cy, cz, cur, r, z, q, nf, nc_, mask_c, mr_unit, R0)
            return l, ok, fe
        ls, oks, fes = jax.vmap(one)(va_brc, va_bzs, va_req, va_nfp, va_nc)
        return jnp.mean(ls), jnp.mean(oks.astype(jnp.float32)), jnp.mean(fes)

    rng = np.random.default_rng(0)
    bs = 256
    best_strict = -1.0
    out_pkl = Path.home() / "coilstellaration-work/checkpoints/coil_equiv_var_best.pkl"
    for s in range(1, steps + 1):
        idx = rng.integers(0, N_tot, size=bs)
        params, opt_state, l, (tr_ok, tr_fe) = step_fn(
            params, opt_state,
            jnp.asarray(brc[idx]), jnp.asarray(bzs[idx]), jnp.asarray(req[idx]),
            jnp.asarray(nfp[idx]), jnp.asarray(nc[idx]),
            jnp.asarray(cm_gt[idx]), jnp.asarray(cur_gt[idx]),
        )
        if s == 1 or s % 1000 == 0:
            vl, vok, vfe = val_fn(params)
            if float(vok) > best_strict:
                best_strict = float(vok)
                with open(out_pkl, "wb") as f:
                    pickle.dump({"params": jax.tree_util.tree_map(np.asarray, params), "step": s, "val_strict": best_strict}, f)
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | tr={float(l):.4f} ok={float(tr_ok):.3f} | val_l={float(vl):.4f} strict={float(vok):.3f} (best={best_strict:.3f}) fe={float(vfe):.4f}", flush=True)

if __name__ == "__main__":
    main()
