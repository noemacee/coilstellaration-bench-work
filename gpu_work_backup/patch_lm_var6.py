p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

s = s.replace(
    "r_fe = jnp.sqrt(w[0] / float(N_S)) * (fe / (0.4 * reqs[3]))",
    "act_fe = (jnp.abs(fe) > 0.3 * reqs[3]).astype(jnp.float32)\n"
    "        r_fe = jnp.sqrt(w[0]) * jnp.maximum(0.0, jnp.abs(fe) - 0.3 * reqs[3]) / reqs[3]"
).replace(
    "J_fe_w = jnp.sqrt(w[0] / float(N_S)) * (J_fe / (0.4 * reqs[3]))",
    "J_fe_w = (jnp.sqrt(w[0]) / reqs[3]) * (jnp.sign(fe) * act_fe)[:, None] * J_fe"
).replace(
    "c_fe = (w[0] / float(N_S)) * jnp.sum((fe_t / (0.4 * reqs[3]))**2)",
    "c_fe = w[0] * jnp.sum((jnp.maximum(0.0, jnp.abs(fe_t) - 0.3 * reqs[3]) / reqs[3])**2)"
).replace(
    "r_cv = jnp.sqrt(w[3] / float(P_cv)) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]",
    "r_cv = jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]"
).replace(
    "s30 = jax.jit(make_stage_var(30, 30, 40, 112, 160, use_pcg=True))",
    "s30 = jax.jit(make_stage_var(30, 30, 40, 112, 160, use_pcg=False))"
)

open(p, "w").write(s)
print("Patched exact hinge r_fe + unscaled r_cv + s30 chol!")
