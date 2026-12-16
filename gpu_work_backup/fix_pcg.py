from pathlib import Path
p = Path.home() / "coilstellaration-work" / "bench_pinv_pcg.py"
txt = p.read_text()
old_pcg = """def pcg_solve(A, b, M_inv, n_iters=10):
    x = M_inv @ b
    r = b - A @ x
    z = M_inv @ r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(n_iters):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_inv @ r
        rz_new = jnp.dot(r, z)
        beta = rz_new / (rz + 1e-12)
        p = z + beta * p
        rz = rz_new
    return x"""
new_pcg = """def pcg_solve(A, b, M_inv, n_iters=10):
    M_s = 0.5 * (M_inv + M_inv.T)
    x = M_s @ b
    r = b - A @ x
    z = M_s @ r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(n_iters):
        Ap = A @ p
        pAp = jnp.dot(p, Ap)
        alpha = jnp.where(pAp > 1e-10, rz / jnp.maximum(pAp, 1e-10), 0.0)
        x = x + alpha * p
        r = r - alpha * Ap
        z = M_s @ r
        rz_new = jnp.dot(r, z)
        beta = jnp.where(rz > 1e-10, rz_new / jnp.maximum(rz, 1e-10), 0.0)
        p = z + jnp.clip(beta, 0.0, 10.0) * p
        rz = rz_new
    return jnp.where(jnp.isfinite(x), x, 0.0)"""
assert old_pcg in txt
p.write_text(txt.replace(old_pcg, new_pcg))
print("Patched bench_pinv_pcg.py")
