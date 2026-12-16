p = "/home/noe/coilstellaration-work/export_fresh_lm_fixed.py"
s = open(p).read()

old_fb = """    def run_fallback(_):
        x1, bv1 = run_lm_loop(x0, rc_n, zs_n, reqs, max_steps=44)
        def try_soi125(z):
            xb, bvb = z
            cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.25)
            xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
            x2, bv2 = run_lm_loop(xs, rc_n, zs_n, reqs, max_steps=44)
            use2 = bv2 < bvb
            return jnp.where(use2, x2, xb), jnp.where(use2, bv2, bvb)
        x1, bv1 = jax.lax.cond(bv1 > 0.0, try_soi125, lambda z: z, (x1, bv1))
        def try_soi108(z):
            xb, bvb = z
            cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.08)
            xs = jnp.concatenate([cm.reshape(225), cu / 1e5])
            x3, bv3 = run_lm_loop(xs, rc_n, zs_n, reqs, max_steps=44)
            use3 = bv3 < bvb
            return jnp.where(use3, x3, xb), jnp.where(use3, bv3, bvb)
        x1, bv1 = jax.lax.cond(bv1 > 0.0, try_soi108, lambda z: z, (x1, bv1))
        return x1"""

new_fb = """    def run_fallback(_):
        def get_seed(att):
            def s125(_):
                cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.25)
                return jnp.concatenate([cm.reshape(225), cu / 1e5])
            def s108(_):
                cm, cu, _, _, _ = smooth_offset_init(b_rcos, b_zsin, reqs, d_mult=1.08)
                return jnp.concatenate([cm.reshape(225), cu / 1e5])
            return jax.lax.cond(att == 0, lambda _: x0, lambda _: jax.lax.cond(att == 1, s125, s108, None), None)

        def att_cond(c):
            xb, bvb, att = c
            return (att < 3) & (bvb > 0.0)
        def att_body(c):
            xb, bvb, att = c
            xs = get_seed(att)
            xt, bvt = run_lm_loop(xs, rc_n, zs_n, reqs, max_steps=44)
            better = bvt < bvb
            return (jnp.where(better, xt, xb), jnp.where(better, bvt, bvb), att + 1)
        out = jax.lax.while_loop(att_cond, att_body, (x0, jnp.float32(1e9), jnp.int32(0)))
        return out[0]"""

assert old_fb in s, "old_fb not found"
s = s.replace(old_fb, new_fb)

old_io = """for inp, nm in zip(m.graph.input, in_names):
    old = inp.name; inp.name = nm
    for node in m.graph.node:
        for i, x in enumerate(node.input):
            if x == old: node.input[i] = nm"""

new_io = """def rename_var_rec(g, old, new):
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
    rename_var_rec(m.graph, old, nm)"""

assert old_io in s, "old_io not found"
s = s.replace(old_io, new_io)

old_fp16 = """# Compress >= 200KB float32 weights to fp16 + Cast
for idx in range(len(m.graph.initializer) - 1, -1, -1):
    init = m.graph.initializer[idx]
    arr = numpy_helper.to_array(init)
    if arr.dtype == np.float32 and arr.nbytes >= 200_000 and arr.shape != (560, 3360):
        wname = init.name; del m.graph.initializer[idx]
        hname = wname + "_f16"
        m.graph.initializer.append(numpy_helper.from_array(arr.astype(np.float16), name=hname))
        m.graph.node.insert(0, helper.make_node("Cast", [hname], [wname], to=TensorProto.FLOAT, name=wname+"_c32"))"""

new_fp16 = """def compress_fp16_rec(g):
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

compress_fp16_rec(m.graph)"""

assert old_fp16 in s, "old_fp16 not found"
s = s.replace(old_fp16, new_fp16)

open(p, "w").write(s)
print("Patched successfully")
