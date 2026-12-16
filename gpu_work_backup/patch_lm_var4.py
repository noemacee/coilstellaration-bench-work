p = "/home/noe/coilstellaration-work/test_fresh_lm_var.py"
s = open(p).read()

s = s.replace(
    "r_fe = jnp.sqrt(w[0]) * (fe / reqs[3])",
    "r_fe = jnp.sqrt(w[0] / float(N_S)) * (fe / (0.4 * reqs[3]))"
).replace(
    "J_fe_w = jnp.sqrt(w[0]) * (J_fe / reqs[3])",
    "J_fe_w = jnp.sqrt(w[0] / float(N_S)) * (J_fe / (0.4 * reqs[3]))"
).replace(
    "c_fe = w[0] * jnp.sum((fe_t / reqs[3])**2)",
    "c_fe = (w[0] / float(N_S)) * jnp.sum((fe_t / (0.4 * reqs[3]))**2)"
).replace(
    "r_cv = jnp.sqrt(w[3]) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]",
    "r_cv = jnp.sqrt(w[3] / float(P_cv)) * jnp.maximum(0.0, curv - reqs[2] * 0.88) / reqs[2]"
).replace(
    "r_sp = 0.3 * (spd - jnp.mean(spd))",
    "r_sp = (0.05 / jnp.sqrt(float(P_cv))) * (spd - jnp.mean(spd))"
).replace(
    "r_hf = (c3 * m_wt[None, :]).reshape(-1)",
    "r_hf = (0.05 * c3 * m_wt[None, :]).reshape(-1)"
)

open(p, "w").write(s)
print("Patched RMS residual scaling!")
