with open('/home/noe/coilstellaration-work/train_corrector_v10.py') as f:
    s = f.read()

s = s.replace(
    'spec_scale = jnp.concatenate([jnp.broadcast_to(jnp.asarray(0.5 / (1.0 + 0.15 * ks**2)), (5, 3, 15)).reshape(225), jnp.full((5,), 1.0, jnp.float32)])',
    'spec_scale = jnp.concatenate([jnp.broadcast_to(jnp.asarray(0.1 / (1.0 + 0.15 * ks**2)), (5, 3, 15)).reshape(225), jnp.full((5,), 0.2, jnp.float32)])'
)
s = s.replace(
    '    wo, bo = c_params[\'out\']\n    dy = (h @ wo + bo) * spec_scale',
    '    h = (h - jnp.mean(h)) * jax.lax.rsqrt(jnp.var(h) + 1e-5)\n    wo, bo = c_params[\'out\']\n    dy = (h @ wo + bo) * spec_scale'
)
s = s.replace('1e-5, 3e-4, 500, 25000, 1e-5', '1e-5, 1e-4, 500, 20000, 1e-5')
s = s.replace('step_fns = [make_step(r) for r in (1, 2, 3)]', 'step_fns = [make_step(r) for r in (1, 2)]')
s = s.replace('forward_rounds(cp, rc, zs, q, 3)', 'forward_rounds(cp, rc, zs, q, 2)')
s = s.replace('r_idx = int(rng.integers(0, 3))', 'r_idx = int(rng.integers(0, 2))')
s = s.replace('range(1, 25001)', 'range(1, 20001)')
with open('/home/noe/coilstellaration-work/train_corrector_v10.py', 'w') as f:
    f.write(s)
