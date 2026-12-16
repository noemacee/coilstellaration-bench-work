p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

old_soi = """    dR, dZ = R_p - Rc, Z_p - Zc
    inv = jax.lax.rsqrt(dR*dR + dZ*dZ + 1e-8)
    off = d_mult * reqs[1] * mr_unit
    Ro, Zo = R_p + off * dR * inv, Z_p + off * dZ * inv"""

new_soi = """    off = d_mult * reqs[1] * mr_unit
    a_r = jnp.max(jnp.abs(R_p - Rc), axis=1, keepdims=True) + off
    a_z = jnp.max(jnp.abs(Z_p - Zc), axis=1, keepdims=True) + off
    Ro = Rc + a_r * jnp.cos(th[None, :])
    Zo = Zc + a_z * jnp.sin(th[None, :])"""

assert old_soi in s
s = s.replace(old_soi, new_soi)
s = s.replace("for k in range(36):", "for k in range(44):")
s = s.replace("k == 35", "k == 43")
open(p, "w").write(s)
print("Patched smooth ellipse SOI!")
