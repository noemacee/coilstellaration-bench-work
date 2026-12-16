import os
import pickle
import time
from pathlib import Path
import numpy as np
import jax
import jax.numpy as jnp
import optax
import jax2onnx
import onnx

import physics_loss
import train_step4_v3_nedo as base

OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"


def init_nedo_pcg(key, n_modes=15, h=96, K=3):
    def mk(k, d_in, d_out, scale=1.0):
        return {"w": jax.random.normal(k, (d_in, d_out)) * (scale / np.sqrt(d_in)), "b": jnp.zeros((d_out,))}
    keys = jax.random.split(key, 6)
    D = n_modes * 3 + 1
    # Per-coil input: norm_modes(45) + grad_norm(45) + curr(1) + gcurr(1) + reqs(4) + viols(4) = 100
    in_d = n_modes * 3 * 2 + 2 + 4 + 4
    return {
        "in": mk(keys[0], in_d, h),
        "l1": mk(keys[1], h, h),
        "l2": mk(keys[2], h, h, scale=0.1),
        # Outputs per coil: precond (D), res_step (D), and 5 scalars (w_fe, w_cc, w_cp, w_cv, alpha)
        "out": mk(keys[3], h, 2 * D + 5, scale=0.01),
        "lam": jnp.array(-0.5, dtype=jnp.float32),
    }


def make_nedo_pcg_fn(p_init, p_pcg, stats, bases, n_pol, n_tor, n_coils=5, n_modes=15, K=3, cg_iters=4):
    (B_coil, dB_coil, d2B_coil, cos_a, sin_a, dcos_dth, dcos_dze, dsin_dth, dsin_dze, cos_ze, sin_ze) = [
        jnp.asarray(x) for x in bases
    ]
    c_mean = jnp.asarray(stats["c_mean"])
    c_std = jnp.asarray(stats["c_std"])
    i_mean = jnp.asarray(stats["i_mean"])
    i_std = jnp.asarray(stats["i_std"])
    dt = jnp.float32(2.0 * np.pi / B_coil.shape[1])
    ns = jnp.arange(-(n_modes - 1) // 2, (n_modes - 1) // 2 + 1, dtype=jnp.float32)
    spec_damp = (1.0 + 0.25 * ns**2)[None, None, :]

    def predict_one(b_rcos, b_zsin, reqs):
        c_modes, curr, R0, rc_n, zs_n, rn = base.forward_warmstart(
            p_init, stats, b_rcos, b_zsin, reqs, n_tor, n_coils, n_modes
        )
        R_s = cos_a @ rc_n
        Z_s = sin_a @ zs_n
        dR_th, dR_ze = dcos_dth @ rc_n, dcos_dze @ rc_n
        dZ_th, dZ_ze = dsin_dth @ zs_n, dsin_dze @ zs_n
        surf_pts = jnp.stack([R_s * cos_ze, R_s * sin_ze, Z_s], axis=-1)
        e_th = jnp.stack([dR_th * cos_ze, dR_th * sin_ze, dZ_th], axis=-1)
        e_ze = jnp.stack([dR_ze * cos_ze - R_s * sin_ze, dR_ze * sin_ze + R_s * cos_ze, dZ_ze], axis=-1)
        n_vec = jnp.cross(e_th, e_ze, axis=-1)
        surf_n = n_vec / jnp.sqrt(jnp.sum(n_vec**2, axis=-1, keepdims=True) + 1e-12)
        mr_unit = jnp.sqrt(jnp.mean((R_s - 1.0)**2 + Z_s**2) + 1e-6)

        req_cc = jnp.maximum(reqs[0], 1e-3) * mr_unit
        req_cp = jnp.maximum(reqs[1], 1e-3) * mr_unit
        req_cv = jnp.maximum(reqs[2], 1e-3) / mr_unit
        req_fe = jnp.maximum(reqs[3], 1e-3)

        curr_s = curr / 1e5
        state = (c_modes, curr_s)
        D = n_modes * 3 + 1

        for _ in range(K):
            def residual_fn(st, w_vec):
                cm, cs = st
                ci = cs * 1e5
                cx, cy, cz = cm[:, 0, :] @ B_coil, cm[:, 1, :] @ B_coil, cm[:, 2, :] @ B_coil
                dcx, dcy, dcz = cm[:, 0, :] @ dB_coil, cm[:, 1, :] @ dB_coil, cm[:, 2, :] @ dB_coil
                d2cx, d2cy, d2cz = cm[:, 0, :] @ d2B_coil, cm[:, 1, :] @ d2B_coil, cm[:, 2, :] @ d2B_coil

                c_pts = jnp.stack([cx, cy, cz], axis=-1)
                dc_pts = jnp.stack([dcx, dcy, dcz], axis=-1)
                d2c_pts = jnp.stack([d2cx, d2cy, d2cz], axis=-1)
                cross12 = jnp.cross(dc_pts, d2c_pts, axis=-1)
                spd2 = jnp.sum(dc_pts**2, axis=-1) + 1e-8
                curv = jnp.sqrt(jnp.sum(cross12**2, axis=-1) + 1e-10) / (spd2 * jnp.sqrt(spd2))
                r_cv = jax.nn.relu(curv - req_cv * 0.92).reshape(-1) * w_vec[3]

                pts_l, dl_l, i_l = [], [], []
                for k in range(3):
                    a = 2.0 * jnp.pi * k / 3.0
                    ca, sa = jnp.cos(a), jnp.sin(a)
                    pts_l.append(jnp.stack([ca*cx - sa*cy, sa*cx + ca*cy, cz], -1))
                    dl_l.append(jnp.stack([ca*dcx - sa*dcy, sa*dcx + ca*dcy, dcz], -1) * dt)
                    i_l.append(ci)
                    pts_l.append(jnp.stack([ca*cx + sa*cy, sa*cx - ca*cy, -cz], -1))
                    dl_l.append(jnp.stack([ca*dcx + sa*dcy, sa*dcx - ca*dcy, -dcz], -1) * dt)
                    i_l.append(-ci)
                all_pts = jnp.concatenate(pts_l, 0)
                all_dl = jnp.concatenate(dl_l, 0).reshape(-1, 3)
                all_I = jnp.repeat(jnp.concatenate(i_l, 0), B_coil.shape[1])

                diff_cc = c_pts[:, None, :, None, :] - all_pts[None, :, None, :, :]
                d2_cc = jnp.sum(diff_cc**2, axis=-1) + 1e-10
                d_cc = jnp.sqrt(d2_cc + jnp.eye(n_coils, 30, dtype=jnp.float32)[:, :, None, None] * 1e6)
                r_cc = jax.nn.relu(req_cc * 1.06 - d_cc).reshape(-1) * w_vec[1]

                all_pts_flat = all_pts.reshape(-1, 3)
                diff_cp = surf_pts[:, None, :] - all_pts_flat[None, :, :]
                d2_cp = jnp.sum(diff_cp**2, axis=-1) + 1e-8
                d_cp = jnp.sqrt(d2_cp)
                r_cp = jax.nn.relu(req_cp * 1.06 - d_cp).reshape(-1) * w_vec[2]

                r3 = d2_cp * d_cp
                B = jnp.sum(jnp.cross(all_dl[None, :, :], diff_cp) * (all_I[None, :, None] / r3[:, :, None]), axis=1)
                Bn = jnp.sum(B * surf_n, axis=-1)
                B2 = jnp.sum(B**2, axis=-1) + 1e-8
                fe = Bn / jnp.sqrt(B2)
                r_fe = fe * w_vec[0]
                return jnp.concatenate([r_fe, r_cc, r_cp, r_cv])

            # 1. Compute base residual & gradient (weights = [1, 1, 1, 1]) for NeDO features
            w_ones = jnp.ones((4,), dtype=jnp.float32)
            r0, vjp0 = jax.vjp(lambda st: residual_fn(st, w_ones), state)
            g0 = vjp0(r0)[0]
            g0_cm = jax.lax.stop_gradient(g0[0]) * c_std
            g0_ci = jax.lax.stop_gradient(g0[1]) * (i_std / 1e5)
            gcm_n = g0_cm / (jnp.sqrt(jnp.mean(g0_cm**2)) + 1e-6)
            gci_n = g0_ci / (jnp.sqrt(jnp.mean(g0_ci**2)) + 1e-6)

            # Summary of current violations (4 scalars)
            s_fe = jnp.sqrt(jnp.mean(r0[:surf_pts.shape[0]]**2) + 1e-10)
            s_cc = jnp.max(r0[surf_pts.shape[0]:surf_pts.shape[0] + n_coils*30*B_coil.shape[1]**2])
            viols_s = jnp.stack([s_fe, s_cc, jnp.mean(jnp.abs(r0)), jnp.sum(r0**2) * 1e-3])

            coil_feats = jnp.concatenate([
                ((state[0] - c_mean) / c_std).reshape(n_coils, -1),
                gcm_n.reshape(n_coils, -1),
                ((state[1] * 1e5 - i_mean) / i_std)[:, None],
                gci_n[:, None],
                jnp.broadcast_to(rn[None, :], (n_coils, 4)),
                jnp.broadcast_to(jnp.log1p(jnp.abs(viols_s))[None, :], (n_coils, 4)),
            ], axis=-1)

            hn = jax.nn.gelu(base.lin(p_pcg["in"], coil_feats))
            hn = hn + 0.5 * jnp.mean(hn, axis=0, keepdims=True)
            hn = hn + base.lin(p_pcg["l2"], jax.nn.gelu(base.lin(p_pcg["l1"], hn)))
            out_n = base.lin(p_pcg["out"], hn)

            precond = 0.2 + 2.0 * jax.nn.sigmoid(out_n[:, :D])
            res_step = jnp.tanh(out_n[:, D:2*D])
            ctrl = jnp.mean(out_n[:, 2*D:], axis=0)  # (5,)
            w_vec = jnp.array([
                2.0 * jax.nn.sigmoid(ctrl[0]) + 0.5,
                6.0 * jax.nn.sigmoid(ctrl[1]) + 2.0,
                6.0 * jax.nn.sigmoid(ctrl[2]) + 2.0,
                2.0 * jax.nn.sigmoid(ctrl[3]) + 0.5,
            ])
            alpha_step = jax.nn.sigmoid(ctrl[4])

            # 2. Matrix-Free PCG Gauss-Newton step (stop_grad through JVP/VJP for 1st-order training stability)
            state_sg = jax.tree.map(jax.lax.stop_gradient, state)
            w_sg = jax.lax.stop_gradient(w_vec)
            r, vjp_fn = jax.vjp(lambda st: residual_fn(st, w_sg), state_sg)
            b = jax.tree.map(lambda x: -x, vjp_fn(r)[0])
            lam = jnp.exp(p_pcg["lam"])

            def matvec(v):
                _, jv = jax.jvp(lambda st: residual_fn(st, w_sg), (state_sg,), (v,))
                jtv = vjp_fn(jv)[0]
                return (jtv[0] + lam * spec_damp * v[0], jtv[1] + lam * v[1])

            P_cm = precond[:, :-1].reshape(n_coils, 3, n_modes) * (c_std ** 2)
            P_ci = precond[:, -1] * ((i_std / 1e5) ** 2)
            def apply_M(v):
                return (P_cm * v[0], P_ci * v[1])

            x = jax.tree.map(jnp.zeros_like, state_sg)
            rc = b
            zc = apply_M(rc)
            pc = zc
            rzold = sum(jnp.sum(u * v) for u, v in zip(jax.tree.leaves(rc), jax.tree.leaves(zc)))
            for _ in range(cg_iters):
                Ap = matvec(pc)
                pAp = sum(jnp.sum(u * v) for u, v in zip(jax.tree.leaves(pc), jax.tree.leaves(Ap))) + 1e-12
                ak = rzold / pAp
                x = jax.tree.map(lambda a, b_: a + ak * b_, x, pc)
                rc = jax.tree.map(lambda a, b_: a - ak * b_, rc, Ap)
                zc = apply_M(rc)
                rznew = sum(jnp.sum(u * v) for u, v in zip(jax.tree.leaves(rc), jax.tree.leaves(zc)))
                bk = rznew / (rzold + 1e-12)
                pc = jax.tree.map(lambda a, b_: a + bk * b_, zc, pc)
                rzold = rznew

            # Combine PCG-GN step (with learned alpha) + small learned residual
            x_sg = jax.tree.map(jax.lax.stop_gradient, x)
            step_norm = jnp.sqrt(jnp.sum(x_sg[0]**2) + 1e-12)
            trust = jnp.minimum(1.0, 0.3 / step_norm) * alpha_step
            cm_next = state[0] + trust * x_sg[0] + 0.05 * res_step[:, :-1].reshape(n_coils, 3, n_modes) * c_std
            cs_next = state[1] + trust * x_sg[1] + 0.05 * res_step[:, -1] * (i_std / 1e5)
            state = (cm_next, cs_next)

        cm_f, cs_f = state
        return cm_f[:, 0, :] * R0, cm_f[:, 1, :] * R0, cm_f[:, 2, :] * R0, cs_f * 1e5 * R0

    return predict_one


def main():
    t0 = time.time()
    train, _ = base.load_data()
    N, n_pol, n_tor = train["boundary_r_cos"].shape
    n_coils, n_modes = train["coil_x_n"].shape[1], train["coil_x_n"].shape[2]
    bases = base.precompute_bases(n_pol, n_tor, n_modes=n_modes, n_pts=16, n_th=6, n_ze=6, nfp=3)

    with open(OUT_DIR / "step4_v3_weights.pkl", "rb") as f:
        w_prev = pickle.load(f)
    p_init = jax.tree.map(jnp.asarray, w_prev["p_init"])
    stats = w_prev["stats"]

    p_pcg = init_nedo_pcg(jax.random.PRNGKey(7), n_modes=n_modes, h=96, K=3)
    print(f"Step 8 NeDO-PCG-GN params: {sum(x.size for x in jax.tree.leaves(p_pcg)):,}")

    n_steps = 6000
    opt = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(optax.warmup_cosine_decay_schedule(1e-5, 1e-3, 200, n_steps, 1e-5), weight_decay=1e-4),
    )
    os_state = opt.init(p_pcg)

    def loss_fn(pp, pi_frozen, batch):
        pred_one = make_nedo_pcg_fn(pi_frozen, pp, stats, bases, n_pol, n_tor, n_coils, n_modes, K=3, cg_iters=4)
        px, py, pz, pi = jax.vmap(pred_one)(batch["b_rcos"], batch["b_zsin"], batch["reqs"])
        return base.eval_batch_physics_loss(px, py, pz, pi, batch, stats, n_tor)

    @jax.jit
    def train_step(pp, pi_frozen, o, b):
        (l, aux), g = jax.value_and_grad(loss_fn, has_aux=True)(pp, pi_frozen, b)
        u, o = opt.update(g, o, pp)
        return optax.apply_updates(pp, u), o, l, aux

    rng = np.random.default_rng(2)
    B = 64
    for s in range(1, n_steps + 1):
        idx = rng.integers(0, N, size=B)
        batch = {
            "b_rcos": jnp.asarray(train["boundary_r_cos"][idx]),
            "b_zsin": jnp.asarray(train["boundary_z_sin"][idx]),
            "mr": jnp.asarray(train["minor_radius"][idx]),
            "reqs": jnp.asarray(train["reqs"][idx]),
            "cx": jnp.asarray(train["coil_x_n"][idx]),
            "cy": jnp.asarray(train["coil_y_n"][idx]),
            "cz": jnp.asarray(train["coil_z_n"][idx]),
            "ci": jnp.asarray(train["currents"][idx]),
        }
        p_pcg, os_state, l, aux = train_step(p_pcg, p_init, os_state, batch)
        if s == 1 or s % 1000 == 0:
            pl, vfe, vcc, vcp, vcv = [float(x) for x in aux]
            print(f"step {s:5d} ({time.time()-t0:5.1f}s) | phys={pl:.4f} | v_fe={vfe:.3f} v_cc={vcc:.3f} v_cp={vcp:.3f} v_cv={vcv:.3f}", flush=True)

    p_init_cpu = jax.device_get(p_init)
    p_pcg_cpu = jax.device_get(p_pcg)
    pred_cpu = make_nedo_pcg_fn(p_init_cpu, p_pcg_cpu, stats, bases, n_pol, n_tor, n_coils, n_modes, K=3, cg_iters=4)

    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        return pred_cpu(boundary_r_cos, boundary_z_sin, requirement_metrics)

    jax.config.update("jax_enable_x64", True)
    model_onnx = jax2onnx.to_onnx(
        onnx_fn,
        inputs=[
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((n_pol, n_tor), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int64),
            jax.ShapeDtypeStruct((), jnp.int64),
        ],
        opset=20,
    )
    in_names = ["boundary_r_cos", "boundary_z_sin", "requirement_metrics", "n_field_periods", "n_coils_per_half_period"]
    out_names = ["coil_x_n", "coil_y_n", "coil_z_n", "currents"]
    for i, nm in enumerate(in_names):
        old = model_onnx.graph.input[i].name
        model_onnx.graph.input[i].name = nm
        for node in model_onnx.graph.node:
            for k, inp in enumerate(node.input):
                if inp == old:
                    node.input[k] = nm
    for i, nm in enumerate(out_names):
        old = model_onnx.graph.output[i].name
        model_onnx.graph.output[i].name = nm
        for node in model_onnx.graph.node:
            for k, outp in enumerate(node.output):
                if outp == old:
                    node.output[k] = nm

    meta = model_onnx.metadata_props.add()
    meta.key = "supported_tracks"
    meta.value = "fixed_shape"

    out_path = OUT_DIR / "step8_nedo_pcg.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved ONNX -> {out_path}")


if __name__ == "__main__":
    main()
