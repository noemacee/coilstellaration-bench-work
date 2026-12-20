import os, pickle
os.environ.setdefault("JAX_PLATFORMS", "cpu")
from pathlib import Path
import numpy as np
import jax, jax.numpy as jnp
import onnx
from onnx import helper, numpy_helper, TensorProto
from jax2onnx import to_onnx
from train_coil_equiv_v9 import forward_v9
from smooth_eqI_mod import smooth_offset_init

def chol_solve(A, b):
    B = 46; K = 5
    idx = jnp.arange(B)
    I_B = jnp.eye(B, dtype=jnp.float32)
    def factor_inv_46(M):
        def body_c(k, L):
            col = M[:, k] - L @ L[k, :]
            diag = jnp.sqrt(jnp.maximum(col[k], 1e-8))
            return L.at[:, k].set(jnp.where(idx >= k, col / diag, 0.0))
        L = jax.lax.fori_loop(0, B, body_c, jnp.zeros((B, B), jnp.float32))
        def body_f(k, Y):
            rhs = I_B[k, :] - L[k, :] @ Y
            return Y.at[k, :].set(rhs / L[k, k])
        return jax.lax.fori_loop(0, B, body_f, jnp.zeros((B, B), jnp.float32))
    blocks = [[A[i*B:(i+1)*B, j*B:(j+1)*B] for j in range(K)] for i in range(K)]
    Linvs = [None] * K
    L_sub = [[None] * K for _ in range(K)]
    for j in range(K):
        Linv_j = factor_inv_46(blocks[j][j])
        Linvs[j] = Linv_j
        for i in range(j + 1, K):
            L_ij = blocks[i][j] @ Linv_j.T
            L_sub[i][j] = L_ij
            for l in range(j + 1, i + 1):
                blocks[i][l] = blocks[i][l] - L_ij @ L_sub[l][j].T
    bv = [b[i*B:(i+1)*B] for i in range(K)]
    yv = [None] * K
    for i in range(K):
        rhs = bv[i]
        for j in range(i):
            rhs = rhs - L_sub[i][j] @ yv[j]
        yv[i] = Linvs[i] @ rhs
    xv = [None] * K
    for i in range(K - 1, -1, -1):
        rhs = yv[i]
        for j in range(i + 1, K):
            rhs = rhs - L_sub[j][i].T @ xv[j]
        xv[i] = Linvs[i].T @ rhs
    return jnp.concatenate(xv)
def pcg_solve(A, b):
    d_inv = 1.0 / (jnp.diag(A) + 1e-6)
    x = jnp.zeros_like(b)
    r = b
    z = d_inv * r
    p = z
    rz = jnp.dot(r, z)
    for _ in range(28):
        Ap = A @ p
        alpha = rz / (jnp.dot(p, Ap) + 1e-12)
        x = x + alpha * p
        r = r - alpha * Ap
        z = d_inv * r
        rz_new = jnp.dot(r, z)
        p = z + (rz_new / (rz + 1e-12)) * p
        rz = rz_new
    return x

import builtins; builtins.chol_solve = chol_solve; builtins.pcg_solve = pcg_solve

with open("/home/noe/coilstellaration-work/test_diag_stages.py") as f:
    src_d_base = f.read().split("specs_st =")[0]
src_s = src_d_base.replace(
    "src_u = f.read().split(\x27st_unr =\x27)[0]",
    "src_u = f.read().split(\x27st_unr =\x27)[0]"
    ".replace(\x27req_cc * 1.12\x27, \x27req_cc * 1.10\x27)"
    ".replace(\x27req_cp * 1.07\x27, \x27req_cp * 1.09\x27)"
    ".replace(\x27req_cv * 0.90\x27, \x27req_cv * 0.88\x27)"
    ".replace(\x271.5 * (spd - mean_spd)\x27, \x270.3 * (spd - mean_spd)\x27)"
    ".replace(\x271.5 * d_mean_spd\x27, \x270.3 * d_mean_spd\x27)"
)
src_s = src_s.replace('ns_u = {}', 'ns_u = {\'chol_solve\': chol_solve}')
src_s = src_s.replace("pcg_diag(A, -g, n_pcg)", "chol_solve(A + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g)")
src_s = src_s.replace('ns_u = {}', 'ns_u = {\'chol_solve\': chol_solve}')
src_s = src_s.replace("pcg_diag(A0, -g0, n_pcg)", "chol_solve(A0 + 1e-4 * jnp.eye(230, dtype=jnp.float32), -g0)")
src_pcg = src_s.replace("chol_solve(", "pcg_solve(")
ns_p = {"pcg_solve": pcg_solve}; exec(src_pcg, ns_p); mk_tp = ns_p["make_stage_diag"]
ns_st = {"chol_solve": chol_solve}; exec(src_s.replace("spec_r**", "(0.3*spec_r)**"), ns_st); mk_tt = ns_st["make_stage_diag"]

s16_fn = mk_tp(16, 16, 20, Pcc=64, Pcv=96, n_pcg=1)
s24_fn = mk_tp(24, 24, 28, Pcc=80, Pcv=120, n_pcg=1)
s30_fn = mk_tt(30, 30, 40, Pcc=112, Pcv=160, n_pcg=1)

with open("/home/noe/coilstellaration-work/test_30_exit_rates.py") as f:
    src_c = f.read().split("pcg_16 =")[0]
src_30v = src_c.replace(
    "return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)",
    """v_cc = jnp.maximum(0.0, reqs[0] * 1.04 - min_cc) / reqs[0]
    v_cp = jnp.maximum(0.0, reqs[1] * 1.04 - min_cp) / reqs[1]
    v_cv = jnp.maximum(0.0, max_cv - reqs[2] * 0.92) / reqs[2]
    v_fe = jnp.maximum(0.0, max_fe - reqs[3] * 0.86) / reqs[3]
    return jnp.array([v_fe, v_cc, v_cp, v_cv])"""
)
ns_30 = {}; exec(src_30v, ns_30); viol4_30 = ns_30["check_feasible_30"]
src_exit = src_c.replace("return (min_cc >= reqs[0] * 1.02) & (min_cp >= reqs[1] * 1.02) & (max_cv <= reqs[2] * 0.98) & (max_fe <= reqs[3] * 0.92)", "return (min_cc >= reqs[0] * 1.008) & (min_cp >= reqs[1] * 1.008) & (max_cv <= reqs[2] * 0.982) & (max_fe <= reqs[3] * 0.978)")
ns_exit = {}; exec(src_exit, ns_exit); check_x0_exit = ns_exit["check_feasible_30"]

src_16v = src_c.replace("precompute_halfperiod_surf(5, 9, 30, 30, 3)", "precompute_halfperiod_surf(5, 9, 16, 16, 3)")
src_16v = src_16v.replace("n_pts=40", "n_pts=24").replace("5 * 40", "5 * 24").replace("30 * 40", "30 * 24").replace(", 40)", ", 24)").replace("/ 40", "/ 24").replace("n_pts=160", "n_pts=96")
src_16v = src_16v.replace("1.02", "1.05").replace("0.98", "0.84").replace("0.92", "0.86")
ns_16 = {}; exec(src_16v, ns_16); chk16 = ns_16["check_feasible_30"]

v20_p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), pickle.load(open(Path.home() / "coilstellaration-work/checkpoints/coil_equiv_v20_best.pkl", "rb"))["params"])
wt = jnp.array([12., 16., 16., 16.], jnp.float32)

def run_lm_loop(x0, rc_n, zs_n, req, max_steps=38):
    v4_0 = viol4_30(x0, rc_n, zs_n, req)
    bv0 = jnp.max(v4_0)
    def cond(carry):
        x, w, l, k, bx, bv, v4 = carry
        return (k < max_steps) & (bv > 0.0)
    def body(carry):
        x, w, l, k, bx, bv, v4 = carry
        l_in = jnp.where((k == 8) | (k == 15), jnp.float32(0.03), l)
        # Choose resolution via nested cond
        def do_16(z): return s16_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_24(z): return s24_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        def do_30(z): return s30_fn(z[0], z[1], z[2], rc_n, zs_n, req, 1)
        x_try, _, l_try = jax.lax.cond(
            k < 8, do_16,
            lambda z: jax.lax.cond(k < 15, do_24, do_30, z),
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
        need_chk = jax.lax.cond(k < 8, lambda _: (k == 7) | chk16(x_try, rc_n, zs_n, req), lambda _: (k % 2 == 1) | (k == max_steps - 1), None)
        nx, nw, nl, nbx, nbv, nv4 = jax.lax.cond(need_chk, do_check, skip_check, (x_try, l_try))
        return (nx, nw, nl, k + 1, nbx, nbv, nv4)

    init = (x0, wt, jnp.float32(0.05), jnp.int32(0), x0, bv0, v4_0)
    out = jax.lax.while_loop(cond, body, init)
    return out[4], out[5]

def solve_full(b_rcos, b_zsin, reqs, nfp, ncoils):
    R0 = jnp.maximum(jnp.abs(b_rcos[0, 4]), 0.1)
    rc_n, zs_n = (b_rcos / R0).reshape(45), (b_zsin / R0).reshape(45)
    cx, cy, cz, cur = forward_v9(v20_p, b_rcos, b_zsin, reqs)
    x0 = jnp.concatenate([(jnp.stack([cx, cy, cz], axis=1) / R0).reshape(225), cur / (1e5 * R0)])
    # Fast Stage 0 check: chk16 -> viol4_30
    ok16 = chk16(x0, rc_n, zs_n, reqs)
    ok0 = jax.lax.cond(ok16, lambda _: check_x0_exit(x0, rc_n, zs_n, reqs), lambda _: jnp.bool_(False), None)

    def run_fallback(_):
        def get_seed(att):
            def s125(_):
                cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.25)
                return jnp.concatenate([cm.reshape(225), cu / 1e5])
            def s108(_):
                cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.45)
                return jnp.concatenate([cm.reshape(225), cu / 1e5])
            return jax.lax.cond(att == 0, lambda _: x0, lambda _: jax.lax.cond(att == 1, s125, s108, None), None)

        def att_cond(c):
            xb, bvb, att = c
            return (att < 3) & ((att == 0) | (bvb > 0.020))
        def att_body(c):
            xb, bvb, att = c
            xs = get_seed(att)
            xt, bvt = run_lm_loop(xs, rc_n, zs_n, reqs, max_steps=38)
            better = bvt < bvb
            return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)
        out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
        return out[0]

    xf = jax.lax.cond(ok0, lambda _: x0, run_fallback, None)
    cm_f = xf[:225].reshape(5, 3, 15) * R0
    cur_f = xf[225:] * 1e5 * R0
    return cm_f[:, 0, :], cm_f[:, 1, :], cm_f[:, 2, :], cur_f

if __name__ == "__main__":
    import argparse
    _ap = argparse.ArgumentParser(add_help=False)
    _ap.add_argument("--out", type=str, default="")
    _a, _ = _ap.parse_known_args()

    print("Tracing to_onnx...", flush=True)
    m = to_onnx(solve_full, [
        jax.ShapeDtypeStruct((5,9), jnp.float32), jax.ShapeDtypeStruct((5,9), jnp.float32),
        jax.ShapeDtypeStruct((4,), jnp.float32), jax.ShapeDtypeStruct((), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32),
    ], model_name="fresh_lm_fixed", opset=17)

    in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "nfp_i32", "ncoils_i32"]
    def rename_var_rec(g, old, new):
        for node in g.node:
            for i, x in enumerate(node.input):
                if x == old: node.input[i] = new
            for i, x in enumerate(node.output):
                if x == old: node.output[i] = new
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    rename_var_rec(attr.g, old, new)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        rename_var_rec(sg, old, new)

    for inp, nm in zip(m.graph.input, in_names):
        old = inp.name; inp.name = nm
        rename_var_rec(m.graph, old, nm)
    m.graph.input[3].name = "n_field_periods"; m.graph.input[3].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.input[4].name = "n_coils_per_half_period"; m.graph.input[4].type.tensor_type.elem_type = TensorProto.INT64
    m.graph.node.insert(0, helper.make_node("Cast", ["n_coils_per_half_period"], ["ncoils_i32"], to=TensorProto.INT32, name="cast_nc"))
    m.graph.node.insert(0, helper.make_node("Cast", ["n_field_periods"], ["nfp_i32"], to=TensorProto.INT32, name="cast_nfp"))

    for out_t, nm in zip(m.graph.output, ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]):
        old = out_t.name; out_t.name = nm
        for node in m.graph.node:
            for i, x in enumerate(node.output):
                if x == old: node.output[i] = nm

    def fix_reduces(g, inits):
        for n in g.node:
            if n.op_type in ("ReduceMean", "ReduceMin", "ReduceMax") and len(n.input) == 2 and n.input[1] in inits:
                axes = numpy_helper.to_array(inits[n.input[1]]).tolist()
                if isinstance(axes, int): axes = [axes]
                n.attribute.append(helper.make_attribute("axes", [int(a) for a in axes]))
                del n.input[1]
            for attr in n.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    sub = dict(inits); sub.update({i.name: i for i in attr.g.initializer})
                    fix_reduces(attr.g, sub)

    fix_reduces(m.graph, {i.name: i for i in m.graph.initializer})

    def compress_fp16_rec(g):
        for idx in range(len(g.initializer) - 1, -1, -1):
            init = g.initializer[idx]
            arr = numpy_helper.to_array(init)
            if arr.dtype == np.float32 and arr.nbytes >= 100_000:
                wname = init.name; del g.initializer[idx]
                hname = wname + "_f16"
                g.initializer.append(numpy_helper.from_array(np.clip(arr, -65500.0, 65500.0).astype(np.float16), name=hname))
                g.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))
        for node in g.node:
            for attr in node.attribute:
                if attr.type == onnx.AttributeProto.GRAPH:
                    compress_fp16_rec(attr.g)
                elif attr.type == onnx.AttributeProto.GRAPHS:
                    for sg in attr.graphs:
                        compress_fp16_rec(sg)

    compress_fp16_rec(m.graph)

    m.metadata_props.append(onnx.StringStringEntryProto(key="supported_tracks", value="fixed_shape"))
    out = _a.out or os.environ.get("HQ_ONNX_OUT") or str(Path(os.environ.get("HQ_ARTIFACTS_DIR", Path.home() / "coilstellaration-work")) / "onnx" / "fresh_lm_fixed_candidate.onnx")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, out)
    print(f"Saved {out}: {os.path.getsize(out)/1e6:.2f} MB", flush=True)
