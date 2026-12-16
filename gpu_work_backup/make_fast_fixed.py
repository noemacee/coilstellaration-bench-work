s = open("/home/noe/coilstellaration-work/export_fresh_lm_fixed.py").read()

# Add pcg_solve alongside chol_solve
pcg_fn = """def pcg_solve(A, b):
    d_inv = 1.0 / (jnp.diag(A) + 1e-6)
    x = jnp.zeros_like(b)
    r = b
    z = d_inv * r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(24):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = d_inv * r
        rz_new = jnp.dot(r, z)
        p = z + (rz_new / (rz + 1e-12)) * p
        rz = rz_new
    return x

import builtins; builtins.chol_solve = chol_solve; builtins.pcg_solve = pcg_solve"""

s = s.replace("import builtins; builtins.chol_solve = chol_solve", pcg_fn)

# Create ns_pcg for s16 and s24 (fast 0.18ms solver), keep ns_st with chol_solve for s30!
old_stages = """ns_s = {"chol_solve": chol_solve}; exec(src_s, ns_s); mk_t = ns_s["make_stage_diag"]
ns_st = {"chol_solve": chol_solve}; exec(src_s.replace("spec_r**", "(0.3*spec_r)**"), ns_st); mk_tt = ns_st["make_stage_diag"]

s16_fn = mk_t(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)
s24_fn = mk_t(24, 24, 28, Pcc=80, Pcv=120, n_pcg=1)
s30_fn = mk_tt(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)"""

new_stages = """src_pcg = src_s.replace("chol_solve(", "pcg_solve(")
ns_p = {"pcg_solve": pcg_solve}; exec(src_pcg, ns_p); mk_tp = ns_p["make_stage_diag"]
ns_st = {"chol_solve": chol_solve}; exec(src_s.replace("spec_r**", "(0.3*spec_r)**"), ns_st); mk_tt = ns_st["make_stage_diag"]

s16_fn = mk_tp(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)
s24_fn = mk_tp(24, 24, 28, Pcc=80, Pcv=120, n_pcg=1)
s30_fn = mk_tt(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)"""

assert old_stages in s, "old_stages not found"
s = s.replace(old_stages, new_stages)

old_loop = """def run_lm_loop(x0, rc_n, zs_n, req, max_steps=44):
    v4_0 = viol4_30(x0, rc_n, zs_n, req)
    bv0 = jnp.max(v4_0)
    def cond(carry):
        x, w, l, k, bx, bv, v4 = carry
        return (k < max_steps) & (bv > 0.0)
    def body(carry):
        x, w, l, k, bx, bv, v4 = carry
        l_in = jnp.where((k == 8) | (k == 16), jnp.float32(0.03), l)
        # Choose resolution via nested cond
        def do_16(z): return s16_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_24(z): return s24_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_30(z): return s30_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        x_try, _, l_try = jax.lax.cond(
            k < 8, do_16,
            lambda z: jax.lax.cond(k < 16, do_24, do_30, z),
            (x, w, l_in)
        )
        # Check viol4 every 2 steps (k % 2 == 1) or last step
        def do_check(z):
            xt, lt = z
            v4_t = viol4_30(xt, rc_n, zs_n, req)
            vt = jnp.max(v4_t)
            better = vt < bv
            ok_step = vt < bv + 0.05
            nbx = jnp.where(better, xt, bx)
            nbv = jnp.where(better, vt, bv)
            nx = jnp.where(ok_step, xt, bx)
            nl = jnp.where(ok_step, lt, jnp.minimum(l_in * 4.0, 20.0))
            nv4 = jnp.where(ok_step, v4_t, v4)
            nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
            return nx, nw, nl, nbx, nbv, nv4
        def skip_check(z):
            xt, lt = z
            return xt, w, lt, bx, bv, v4
        nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond((k % 2 == 1) | (k == max_steps - 1), do_check, skip_check, (x_try, l_try))
        return (nx, nw, nl, k + 1, nbx, nbv, nv4)

    init = (x0, wt, jnp.float32(0.05), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[4], out[5]"""

new_loop = """def run_lm_loop(x0, rc_n, zs_n, req, max_steps=26):
    v4_0 = viol4_30(x0, rc_n, zs_n, req)
    bv0 = jnp.max(v4_0)
    def cond(carry):
        x, w, l, k, bx, bv, v4 = carry
        return (k < max_steps) & (bv > 0.0)
    def body(carry):
        x, w, l, k, bx, bv, v4 = carry
        l_in = jnp.where((k == 12) | (k == 16), jnp.float32(0.03), l)
        def do_16(z): return s16_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_24(z): return s24_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_30(z): return s30_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        x_try, _, l_try = jax.lax.cond(
            k < 12, do_16,
            lambda z: jax.lax.cond(k < 16, do_24, do_30, z),
            (x, w, l_in)
        )
        def do_check(z):
            xt, lt = z
            v4_t = viol4_30(xt, rc_n, zs_n, req)
            vt = jnp.max(v4_t)
            better = vt < bv
            ok_step = vt < bv + 0.05
            nbx = jnp.where(better, xt, bx)
            nbv = jnp.where(better, vt, bv)
            nx = jnp.where(ok_step, xt, bx)
            nl = jnp.where(ok_step, lt, jnp.minimum(l_in * 4.0, 20.0))
            nv4 = jnp.where(ok_step, v4_t, v4)
            nw = jnp.where(nv4 > 0.0, jnp.minimum(w * 1.4, 800.0), w)
            return nx, nw, nl, nbx, nbv, nv4
        def skip_check(z):
            xt, lt = z
            return xt, w, lt, bx, bv, v4
        # During s16 (k < 12), only run viol4_30 on k==11 or if chk16 passes!
        need_chk = jnp.where(k < 12, (k == 11) | chk16(x_try, rc_n, zs_n, req), (k == 15) | (k >= 16))
        nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond(need_chk, do_check, skip_check, (x_try, l_try))
        return (nx, nw, nl, k + 1, nbx, nbv, nv4)

    init = (x0, wt, jnp.float32(0.05), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[4], out[5]"""

assert old_loop in s, "old_loop not found"
s = s.replace(old_loop, new_loop)
s = s.replace("max_steps=44", "max_steps=26")
s = s.replace("fresh_lm_fixed.onnx", "fresh_lm_fixed_fast.onnx")
open("/home/noe/coilstellaration-work/export_fresh_lm_fixed_fast.py", "w").write(s)
print("Wrote export_fresh_lm_fixed_fast.py")
