import jax
import jax.numpy as jnp
import numpy as np

def eval_coil_fourier_basis(n_modes: int, n_pts: int):
    # n_modes = 2*M + 1, modes ordered -M ... 0 ... M
    M = (n_modes - 1) // 2
    t = jnp.linspace(0.0, 2.0 * jnp.pi, n_pts, endpoint=False)
    ns = jnp.arange(-M, M + 1)
    # DESC FourierSeries: n < 0 -> sin(|n| t), n >= 0 -> cos(n t)
    basis = jnp.where(ns[None, :] < 0, jnp.sin((-ns[None, :]) * t[:, None]), jnp.cos(ns[None, :] * t[:, None]))
    dbasis = jnp.where(ns[None, :] < 0, (-ns[None, :]) * jnp.cos((-ns[None, :]) * t[:, None]), -ns[None, :] * jnp.sin(ns[None, :] * t[:, None]))
    d2basis = jnp.where(ns[None, :] < 0, -((-ns[None, :])**2) * jnp.sin((-ns[None, :]) * t[:, None]), -(ns[None, :]**2) * jnp.cos(ns[None, :] * t[:, None]))
    return basis, dbasis, d2basis

def eval_surface_basis(n_pol: int, n_tor: int, nfp: int, n_theta: int, n_zeta: int):
    # SurfaceRZFourier: m = 0..n_pol-1, n = -N_tor..N_tor where N_tor = (n_tor-1)//2
    # Evaluate over one half-period or full period: zeta in [0, 2*pi/nfp)
    N_tor = (n_tor - 1) // 2
    theta = jnp.linspace(0.0, 2.0 * jnp.pi, n_theta, endpoint=False)
    zeta = jnp.linspace(0.0, 2.0 * jnp.pi / nfp, n_zeta, endpoint=False)
    th, ze = jnp.meshgrid(theta, zeta, indexing="ij")  # (n_theta, n_zeta)
    ms = jnp.arange(n_pol)[:, None]  # (n_pol, 1)
    ns = jnp.arange(-N_tor, N_tor + 1)[None, :]  # (1, n_tor)
    # angle = m*theta - n*nfp*zeta  (check DESC/constellaration sign!)
    angle = ms[None, None, :, :] * th[:, :, None, None] - ns[None, None, :, :] * (nfp * ze[:, :, None, None])
    cos_a = jnp.cos(angle)
    sin_a = jnp.sin(angle)
    dcos_dth = -ms[None, None, :, :] * sin_a
    dcos_dze = ns[None, None, :, :] * nfp * sin_a
    dsin_dth = ms[None, None, :, :] * cos_a
    dsin_dze = -ns[None, None, :, :] * nfp * cos_a
    return ze, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze

def compute_physics_metrics_batch(
    boundary_r_cos,   # (B, n_pol, n_tor)
    boundary_z_sin,   # (B, n_pol, n_tor)
    minor_radius,     # (B,)
    coil_x_n,         # (B, C, M)
    coil_y_n,         # (B, C, M)
    coil_z_n,         # (B, C, M)
    currents,         # (B, C)
    nfp: int = 3,
    n_coil_pts: int = 48,
    n_theta: int = 16,
    n_zeta: int = 16,
):
    B, C, M = coil_x_n.shape
    _, n_pol, n_tor = boundary_r_cos.shape

    # 1. Evaluate unique coils (B, C, P, 3) and derivatives
    basis, dbasis, d2basis = eval_coil_fourier_basis(M, n_coil_pts)
    cx = jnp.einsum("bcm,pm->bcp", coil_x_n, basis)
    cy = jnp.einsum("bcm,pm->bcp", coil_y_n, basis)
    cz = jnp.einsum("bcm,pm->bcp", coil_z_n, basis)
    c_pts = jnp.stack([cx, cy, cz], axis=-1)  # (B, C, P, 3)

    dcx = jnp.einsum("bcm,pm->bcp", coil_x_n, dbasis)
    dcy = jnp.einsum("bcm,pm->bcp", coil_y_n, dbasis)
    dcz = jnp.einsum("bcm,pm->bcp", coil_z_n, dbasis)
    dc_pts = jnp.stack([dcx, dcy, dcz], axis=-1)

    d2cx = jnp.einsum("bcm,pm->bcp", coil_x_n, d2basis)
    d2cy = jnp.einsum("bcm,pm->bcp", coil_y_n, d2basis)
    d2cz = jnp.einsum("bcm,pm->bcp", coil_z_n, d2basis)
    d2c_pts = jnp.stack([d2cx, d2cy, d2cz], axis=-1)

    # Curvature: |c' x c''| / |c'|^3 * minor_radius
    cross_12 = jnp.cross(dc_pts, d2c_pts, axis=-1)
    speed = jnp.sqrt(jnp.sum(dc_pts ** 2, axis=-1) + 1e-12)
    kappa = jnp.sqrt(jnp.sum(cross_12 ** 2, axis=-1) + 1e-12) / (speed ** 3)
    norm_curvature = kappa * minor_radius[:, None, None]  # (B, C, P)
    max_norm_curvature = jnp.max(norm_curvature, axis=(1, 2))

    # 2. Expand stellarator symmetry: 2 * nfp copies
    # Symmetries: (x, y, z, I) and (x, -y, -z, I) rotated by 2*pi*k/nfp around z
    # Wait: in DESC, does stellarator symmetry negate current or keep current?
    # For a coilset, reflection (x,y,z)->(x,-y,-z) reverses curve orientation t->-t if not reversed,
    # Wait: we will verify current sign directly against DESC!
    sym_pts_list = []
    sym_dl_list = []
    sym_I_list = []
    dt = 2.0 * jnp.pi / n_coil_pts
    for k in range(nfp):
        ang = 2.0 * jnp.pi * k / nfp
        ca, sa = jnp.cos(ang), jnp.sin(ang)
        # Positive parity: R_z(ang) @ (x, y, z)
        px = ca * cx - sa * cy
        py = sa * cx + ca * cy
        pz = cz
        dpx = (ca * dcx - sa * dcy) * dt
        dpy = (sa * dcx + ca * dcy) * dt
        dpz = dcz * dt
        sym_pts_list.append(jnp.stack([px, py, pz], axis=-1))
        sym_dl_list.append(jnp.stack([dpx, dpy, dpz], axis=-1))
        sym_I_list.append(currents)

        # Stellarator symmetric partner: R_z(ang) @ (x, -y, -z), tangent negated -> current negated if same orientation,
        # so d(x,-y,-z)/dt = (dx, -dy, -dz), and with I_sym = -I? Let's check!
        sx = ca * cx - sa * (-cy)
        sy = sa * cx + ca * (-cy)
        sz = -cz
        dsx = (ca * dcx - sa * (-dcy)) * dt
        dsy = (sa * dcx + ca * (-dcy)) * dt
        dsz = (-dcz) * dt
        sym_pts_list.append(jnp.stack([sx, sy, sz], axis=-1))
        sym_dl_list.append(jnp.stack([dsx, dsy, dsz], axis=-1))
        sym_I_list.append(-currents)

    all_c_pts = jnp.concatenate(sym_pts_list, axis=1)   # (B, 2*nfp*C, P, 3)
    all_c_dl = jnp.concatenate(sym_dl_list, axis=1)     # (B, 2*nfp*C, P, 3)
    all_I = jnp.concatenate(sym_I_list, axis=1)         # (B, 2*nfp*C)

    # 3. Coil-to-coil min distance (between distinct coils in all_c_pts, or unique vs all others)
    # Check unique coils (0..C-1) against all other coils in all_c_pts
    C_tot = all_c_pts.shape[1]
    # Flatten all_c_pts per coil: (B, C, P, 3) vs (B, C_tot, P, 3)
    diff_cc = c_pts[:, :, None, :, None, :] - all_c_pts[:, None, :, None, :, :]  # (B, C, C_tot, P, P, 3)
    dist_cc = jnp.sqrt(jnp.sum(diff_cc ** 2, axis=-1) + 1e-10)
    # Mask self-coil (coil i with copy 0, which is at index i in sym_pts_list[0])
    # sym_pts_list[0] is indices 0..C-1
    coil_idx = jnp.arange(C)[:, None]
    all_idx = jnp.arange(C_tot)[None, :]
    self_mask = (coil_idx == all_idx)[None, :, :, None, None]
    dist_cc = jnp.where(self_mask, 1e6, dist_cc)
    min_cc_dist = jnp.min(dist_cc, axis=(1, 2, 3, 4)) / minor_radius

    # 4. Plasma surface points and normals (one field period is sufficient by symmetry!)
    ze, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze = eval_surface_basis(
        n_pol, n_tor, nfp, n_theta, n_zeta
    )
    R = jnp.einsum("bmn,tzmn->btz", boundary_r_cos, cos_a)
    Z = jnp.einsum("bmn,tzmn->btz", boundary_z_sin, sin_a)
    dR_dth = jnp.einsum("bmn,tzmn->btz", boundary_r_cos, dcos_dth)
    dR_dze = jnp.einsum("bmn,tzmn->btz", boundary_r_cos, dcos_dze)
    dZ_dth = jnp.einsum("bmn,tzmn->btz", boundary_z_sin, dsin_dth)
    dZ_dze = jnp.einsum("bmn,tzmn->btz", boundary_z_sin, dsin_dze)

    cos_z = jnp.cos(ze)[None, :, :]
    sin_z = jnp.sin(ze)[None, :, :]
    sx_p = R * cos_z
    sy_p = R * sin_z
    sz_p = Z
    s_pts = jnp.stack([sx_p, sy_p, sz_p], axis=-1).reshape(B, -1, 3)  # (B, S, 3)

    e_th = jnp.stack([dR_dth * cos_z, dR_dth * sin_z, dZ_dth], axis=-1)
    e_ze = jnp.stack([dR_dze * cos_z - R * sin_z, dR_dze * sin_z + R * cos_z, dZ_dze], axis=-1)
    n_vec = jnp.cross(e_th, e_ze, axis=-1).reshape(B, -1, 3)
    n_hat = n_vec / (jnp.sqrt(jnp.sum(n_vec ** 2, axis=-1, keepdims=True) + 1e-12))

    # 5. Coil-to-plasma min distance
    all_c_flat = all_c_pts.reshape(B, -1, 3)  # (B, C_tot*P, 3)
    diff_cp = s_pts[:, :, None, :] - all_c_flat[:, None, :, :]  # (B, S, C_tot*P, 3)
    dist_cp = jnp.sqrt(jnp.sum(diff_cp ** 2, axis=-1) + 1e-10)
    min_cp_dist = jnp.min(dist_cp, axis=(1, 2)) / minor_radius

    # 6. Biot-Savart on plasma surface
    # B(r_s) = sum_j I_j (dl_j x (r_s - r_j)) / |r_s - r_j|^3
    all_dl_flat = all_c_dl.reshape(B, -1, 3)
    all_I_flat = jnp.repeat(all_I, n_coil_pts, axis=1)  # (B, C_tot*P)
    # diff_cp is r_s - r_j: (B, S, M_pts, 3)
    r3 = (jnp.sum(diff_cp ** 2, axis=-1) + 1e-10) ** 1.5
    cross_dl_r = jnp.cross(all_dl_flat[:, None, :, :], diff_cp, axis=-1)
    B_vec = jnp.sum(cross_dl_r * (all_I_flat[:, None, :, None] / r3[:, :, :, None]), axis=2)  # (B, S, 3)
    B_mag = jnp.sqrt(jnp.sum(B_vec ** 2, axis=-1) + 1e-12)
    Bn = jnp.abs(jnp.sum(B_vec * n_hat, axis=-1))
    field_err = Bn / B_mag
    max_field_error = jnp.max(field_err, axis=1)

    return {
        "min_cc": min_cc_dist,
        "min_cp": min_cp_dist,
        "max_curv": max_norm_curvature,
        "max_fe": max_field_error,
    }
