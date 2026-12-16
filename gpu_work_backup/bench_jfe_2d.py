import time, numpy as np
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
from jax2onnx import to_onnx
import onnxruntime as ort
ort.set_default_logger_severity(3)

rng = np.random.default_rng(0)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1

for S, P in [(324, 24), (576, 32)]:
    # Keep x, y, z as separate (S, 30P) or (5, P) arrays -> ZERO 4D transposes, ZERO jnp.cross!
    def jfe_2d(cm, ci, sx, sy, sz, nx, ny, nz, B_coil, dB_coil, R_sym, s_sym):
        # cm: (5, 3, 15), sx/sy/sz/nx/ny/nz: (S, 1)
        dt_w = jnp.float32(2.0 * np.pi / P)
        # c0x, c0y, c0z: (5, P)
        c0x = cm[:, 0, :] @ B_coil
        c0y = cm[:, 1, :] @ B_coil
        c0z = cm[:, 2, :] @ B_coil
        dc0x = (cm[:, 0, :] @ dB_coil) * dt_w
        dc0y = (cm[:, 1, :] @ dB_coil) * dt_w
        dc0z = (cm[:, 2, :] @ dB_coil) * dt_w

        # Symmetry: R_sym (6, 3, 3) -> 3 linear combos of (5*P,) -> (6, 5*P) -> (1, 30*P)
        c0xf, c0yf, c0zf = c0x.reshape(1, 5 * P), c0y.reshape(1, 5 * P), c0z.reshape(1, 5 * P)
        dc0xf, dc0yf, dc0zf = dc0x.reshape(1, 5 * P), dc0y.reshape(1, 5 * P), dc0z.reshape(1, 5 * P)
        px = (R_sym[:, 0:1, 0] * c0xf + R_sym[:, 0:1, 1] * c0yf + R_sym[:, 0:1, 2] * c0zf).reshape(1, 30 * P)
        py = (R_sym[:, 1:2, 0] * c0xf + R_sym[:, 1:2, 1] * c0yf + R_sym[:, 1:2, 2] * c0zf).reshape(1, 30 * P)
        pz = (R_sym[:, 2:3, 0] * c0xf + R_sym[:, 2:3, 1] * c0yf + R_sym[:, 2:3, 2] * c0zf).reshape(1, 30 * P)
        dlx = (R_sym[:, 0:1, 0] * dc0xf + R_sym[:, 0:1, 1] * dc0yf + R_sym[:, 0:1, 2] * dc0zf).reshape(1, 30 * P)
        dly = (R_sym[:, 1:2, 0] * dc0xf + R_sym[:, 1:2, 1] * dc0yf + R_sym[:, 1:2, 2] * dc0zf).reshape(1, 30 * P)
        dlz = (R_sym[:, 2:3, 0] * dc0xf + R_sym[:, 2:3, 1] * dc0yf + R_sym[:, 2:3, 2] * dc0zf).reshape(1, 30 * P)

        all_I = jnp.repeat((s_sym[:, None] * ci[None, :]).reshape(-1), P)[None, :]  # (1, 30P)
        dx = sx - px  # (S, 30P)
        dy = sy - py
        dz = sz - pz
        d2 = dx * dx + dy * dy + dz * dz + 1e-8
        inv_r3 = jax.lax.rsqrt(d2) / d2
        # cr = dl x diff
        crx = dly * dz - dlz * dy
        cry = dlz * dx - dlx * dz
        crz = dlx * dy - dly * dx
        ww = all_I * inv_r3
        Bx = jnp.sum(crx * ww, axis=1, keepdims=True)
        By = jnp.sum(cry * ww, axis=1, keepdims=True)
        Bz = jnp.sum(crz * ww, axis=1, keepdims=True)
        B2 = Bx * Bx + By * By + Bz * Bz + 1e-8
        inv_B = jax.lax.rsqrt(B2)
        Bn = Bx * nx + By * ny + Bz * nz
        fe = (Bn * inv_B)[:, 0]

        c_b = Bn * inv_B / B2
        ux = nx * inv_B - c_b * Bx  # (S, 1)
        uy = ny * inv_B - c_b * By
        uz = nz * inv_B - c_b * Bz
        ucr = ux * crx + uy * cry + uz * crz  # (S, 30P)
        J_ci = jnp.sum((ucr * inv_r3).reshape(S, 6, 5, P) * s_sym[None, :, None, None], axis=(1, 3)) * 1e5

        # g_dl = (diff x u) * ww
        gdx = (dy * uz - dz * uy) * ww
        gdy = (dz * ux - dx * uz) * ww
        gdz = (dx * uy - dy * ux) * ww
        # g_pts = -((u x dl) * ww - 3 * ucr * ww / d2 * diff)
        coef = 3.0 * ucr * ww / d2
        gpx = coef * dx - (uy * dlz - uz * dly) * ww
        gpy = coef * dy - (uz * dlx - ux * dlz) * ww
        gpz = coef * dz - (ux * dly - uy * dlx) * ww

        # Fold R_sym^T over k=0..5 -> (S, 6, 5P) -> sum over k -> (S, 5P)
        gpx_k, gpy_k, gpz_k = gpx.reshape(S, 6, 5 * P), gpy.reshape(S, 6, 5 * P), gpz.reshape(S, 6, 5 * P)
        gdx_k, gdy_k, gdz_k = gdx.reshape(S, 6, 5 * P), gdy.reshape(S, 6, 5 * P), gdz.reshape(S, 6, 5 * P)
        gc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gpx_k + R_sym[None, :, 1, 0:1] * gpy_k + R_sym[None, :, 2, 0:1] * gpz_k, axis=1)
        gc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gpx_k + R_sym[None, :, 1, 1:2] * gpy_k + R_sym[None, :, 2, 1:2] * gpz_k, axis=1)
        gc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gpx_k + R_sym[None, :, 1, 2:3] * gpy_k + R_sym[None, :, 2, 2:3] * gpz_k, axis=1)
        gdc0x = jnp.sum(R_sym[None, :, 0, 0:1] * gdx_k + R_sym[None, :, 1, 0:1] * gdy_k + R_sym[None, :, 2, 0:1] * gdz_k, axis=1) * dt_w
        gdc0y = jnp.sum(R_sym[None, :, 0, 1:2] * gdx_k + R_sym[None, :, 1, 1:2] * gdy_k + R_sym[None, :, 2, 1:2] * gdz_k, axis=1) * dt_w
        gdc0z = jnp.sum(R_sym[None, :, 0, 2:3] * gdx_k + R_sym[None, :, 1, 2:3] * gdy_k + R_sym[None, :, 2, 2:3] * gdz_k, axis=1) * dt_w

        # (S*5, P) @ (P, 15) -> (S, 5, 15)
        J_x = (gc0x.reshape(S * 5, P) @ B_coil.T + gdc0x.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
        J_y = (gc0y.reshape(S * 5, P) @ B_coil.T + gdc0y.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
        J_z = (gc0z.reshape(S * 5, P) @ B_coil.T + gdc0z.reshape(S * 5, P) @ dB_coil.T).reshape(S, 5, 15)
        J_cm = jnp.stack([J_x, J_y, J_z], axis=2).reshape(S, 225)
        return fe, jnp.concatenate([J_cm, J_ci], axis=-1)

    specs = [
        jax.ShapeDtypeStruct((5, 3, 15), jnp.float32),
        jax.ShapeDtypeStruct((5,), jnp.float32),
        jax.ShapeDtypeStruct((S, 1), jnp.float32), jax.ShapeDtypeStruct((S, 1), jnp.float32), jax.ShapeDtypeStruct((S, 1), jnp.float32),
        jax.ShapeDtypeStruct((S, 1), jnp.float32), jax.ShapeDtypeStruct((S, 1), jnp.float32), jax.ShapeDtypeStruct((S, 1), jnp.float32),
        jax.ShapeDtypeStruct((15, P), jnp.float32), jax.ShapeDtypeStruct((15, P), jnp.float32),
        jax.ShapeDtypeStruct((6, 3, 3), jnp.float32), jax.ShapeDtypeStruct((6,), jnp.float32),
    ]
    m = to_onnx(jfe_2d, specs, model_name=f"jfe2d_{S}_{P}")
    s = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
    ins = [rng.normal(size=sp.shape).astype(np.float32) * 0.1 for sp in specs]
    feed = {inp.name: val for inp, val in zip(s.get_inputs(), ins)}
    for _ in range(3): s.run(None, feed)
    t0 = time.perf_counter()
    for _ in range(20): s.run(None, feed)
    print(f"2D-split J_fe (S={S}, P={P}) ORT 1-thread: {(time.perf_counter()-t0)/20*1000:.2f} ms")
