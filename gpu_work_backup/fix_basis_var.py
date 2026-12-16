p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

old_cb = """def coil_basis(P):
    t = jnp.linspace(0.0, 2.0 * jnp.pi, P, endpoint=False, dtype=jnp.float32)
    B = [jnp.ones_like(t)]
    dB = [jnp.zeros_like(t)]
    d2B = [jnp.zeros_like(t)]
    for m in range(1, 8):
        B.extend([jnp.cos(m * t), jnp.sin(m * t)])
        dB.extend([-m * jnp.sin(m * t), m * jnp.cos(m * t)])
        d2B.extend([-(m**2) * jnp.cos(m * t), -(m**2) * jnp.sin(m * t)])
    return jnp.stack(B, axis=0), jnp.stack(dB, axis=0), jnp.stack(d2B, axis=0), jnp.float32(2.0 * jnp.pi / P)"""

new_cb = """def coil_basis(P):
    t = np.linspace(0.0, 2.0 * np.pi, P, endpoint=False, dtype=np.float32)
    ks = np.arange(-7, 8, dtype=np.float32)[:, None]
    B = np.where(ks < 0, np.sin((-ks) * t[None, :]), np.cos(ks * t[None, :]))
    dB = np.where(ks < 0, (-ks) * np.cos((-ks) * t[None, :]), -ks * np.sin(ks * t[None, :]))
    d2B = -(ks**2) * B
    return jnp.asarray(B, jnp.float32), jnp.asarray(dB, jnp.float32), jnp.asarray(d2B, jnp.float32), jnp.float32(2.0 * np.pi / P)"""

old_sb = """def surf_basis(n_th, n_ze):
    th = jnp.linspace(0.0, 2.0 * jnp.pi, n_th, endpoint=False, dtype=jnp.float32)
    nze = jnp.linspace(0.0, jnp.pi, n_ze, endpoint=False, dtype=jnp.float32)
    TH, NZE = jnp.meshgrid(th, nze, indexing="ij")
    th_f, nze_f = TH.reshape(-1), NZE.reshape(-1)
    ms = jnp.arange(5, dtype=jnp.float32)[:, None]
    ns = jnp.arange(-4, 5, dtype=jnp.float32)[None, :]
    ang = ms.reshape(5, 1, 1) * th_f[None, None, :] - ns.reshape(1, 9, 1) * nze_f[None, None, :]
    cos_s = jnp.cos(ang).reshape(45, -1).T
    sin_s = jnp.sin(ang).reshape(45, -1).T
    dcos_dth = (-ms.reshape(5, 1, 1) * jnp.sin(ang)).reshape(45, -1).T
    dcos_dnze = (ns.reshape(1, 9, 1) * jnp.sin(ang)).reshape(45, -1).T
    dsin_dth = (ms.reshape(5, 1, 1) * jnp.cos(ang)).reshape(45, -1).T
    dsin_dnze = (-ns.reshape(1, 9, 1) * jnp.cos(ang)).reshape(45, -1).T
    return cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, nze_f"""

new_sb = """def surf_basis(n_th, n_ze):
    u_s = np.linspace(0.0, 2.0 * np.pi, n_th, endpoint=False, dtype=np.float32)
    v_s = np.linspace(0.0, 2.0 * np.pi, n_ze, endpoint=False, dtype=np.float32)
    US, VS = np.meshgrid(u_s, v_s, indexing="ij")
    ms_s = np.arange(5, dtype=np.float32)[:, None]
    ns_s = np.arange(-4, 5, dtype=np.float32)[None, :]
    ang = ms_s[None, None, :, :] * US[:, :, None, None] - ns_s[None, None, :, :] * VS[:, :, None, None]
    cos_s = jnp.asarray(np.cos(ang).reshape(n_th * n_ze, 45), jnp.float32)
    sin_s = jnp.asarray(np.sin(ang).reshape(n_th * n_ze, 45), jnp.float32)
    dcos_dth = jnp.asarray((-ms_s[None, None, :, :] * np.sin(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dcos_dnze = jnp.asarray((ns_s[None, None, :, :] * np.sin(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dsin_dth = jnp.asarray((ms_s[None, None, :, :] * np.cos(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    dsin_dnze = jnp.asarray((-ns_s[None, None, :, :] * np.cos(ang)).reshape(n_th * n_ze, 45), jnp.float32)
    return cos_s, sin_s, dcos_dth, dcos_dnze, dsin_dth, dsin_dnze, jnp.asarray(VS.reshape(n_th * n_ze), jnp.float32)"""

assert old_cb in s and old_sb in s
s = s.replace(old_cb, new_cb).replace(old_sb, new_sb)
s = s.replace("w_proj = jnp.concatenate([jnp.array([1.0 / 32.0]), jnp.full(14, 2.0 / 32.0)])",
              "w_proj = jnp.concatenate([jnp.full(7, 2.0 / 32.0), jnp.array([1.0 / 32.0]), jnp.full(7, 2.0 / 32.0)])")
# Also fix m_wt for [-7..7] ordering: center is index 7!
s = s.replace("m_wt = jnp.array([0., 0., 0., 0.01, 0.01, 0.02, 0.02, 0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.4, 0.4], jnp.float32)",
              "m_wt = jnp.array([0.4, 0.2, 0.1, 0.05, 0.02, 0.01, 0.0, 0.0, 0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4], jnp.float32)")
open(p, "w").write(s)
print("Fixed bases!")
