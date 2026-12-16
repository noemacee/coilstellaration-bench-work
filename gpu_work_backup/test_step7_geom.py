import jax
import jax.numpy as jnp
import numpy as np
import jax2onnx
import onnx
from pathlib import Path

OUT_DIR = Path.home() / "coilstellaration-work" / "checkpoints"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def build_geom_init_fn(n_pol=5, n_tor=9, n_coils=5, n_modes=15, nfp=3, n_pts=32):
    # Precompute poloidal grid & DFT matrix
    th = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False).astype(np.float32)
    M = (n_modes - 1) // 2
    ns = np.arange(-M, M + 1)
    B_coil = np.where(ns[:, None] < 0, np.sin((-ns[:, None]) * th[None, :]), np.cos(ns[:, None] * th[None, :])).astype(np.float32)
    B_pinv_T = np.linalg.pinv(B_coil).astype(np.float32)  # (P, M)

    N_tor = (n_tor - 1) // 2
    # Toroidal angles for C=5 unique coils in half-period [0, pi/nfp]
    phis = (np.pi / nfp) * (np.arange(n_coils) + 0.5) / n_coils  # (C,)
    ms = np.arange(n_pol)[None, None, :, None]      # (1, 1, n_pol, 1)
    ns_s = np.arange(-N_tor, N_tor + 1)[None, None, None, :]  # (1, 1, 1, n_tor)
    TH = th[None, :, None, None]                    # (1, P, 1, 1)
    PH = phis[:, None, None, None]                  # (C, 1, 1, 1)
    ang = ms * TH - ns_s * (nfp * PH)               # (C, P, n_pol, n_tor)
    cos_a = np.cos(ang).astype(np.float32)
    sin_a = np.sin(ang).astype(np.float32)
    dcos_dth = (-ms * sin_a).astype(np.float32)
    dsin_dth = (ms * cos_a).astype(np.float32)
    cos_ph = np.cos(phis)[:, None].astype(np.float32)
    sin_ph = np.sin(phis)[:, None].astype(np.float32)

    B_pinv_j = jnp.asarray(B_pinv_T)
    cos_a_j = jnp.asarray(cos_a)
    sin_a_j = jnp.asarray(sin_a)
    dcos_j = jnp.asarray(dcos_dth)
    dsin_j = jnp.asarray(dsin_dth)
    cos_ph_j = jnp.asarray(cos_ph)
    sin_ph_j = jnp.asarray(sin_ph)

    def geom_predict(b_rcos, b_zsin, reqs):
        # Cross-sections at C toroidal planes: (C, P)
        R = jnp.einsum("mn,cpmn->cp", b_rcos, cos_a_j)
        Z = jnp.einsum("mn,cpmn->cp", b_zsin, sin_a_j)
        dR = jnp.einsum("mn,cpmn->cp", b_rcos, dcos_j)
        dZ = jnp.einsum("mn,cpmn->cp", b_zsin, dsin_j)

        # Outward poloidal normal in (R, Z) plane: rotate tangent (dR, dZ)
        # Check orientation: at theta=0, R=R0+a, Z=0, dR=0, dZ>0 -> (dZ, -dR) points outward!
        norm_len = jnp.sqrt(dR**2 + dZ**2 + 1e-10)
        nR = dZ / norm_len
        nZ = -dR / norm_len

        # Estimate minor radius from cross-section area/radius
        R0 = jnp.mean(R)
        mr = jnp.sqrt(jnp.mean((R - R0)**2 + Z**2) + 1e-6)

        # Offset by req_cp * mr * 1.15 (safety margin for spacing)
        offset = jnp.maximum(reqs[1], 0.1) * mr * 1.15
        Rc = R + offset * nR
        Zc = Z + offset * nZ

        Xc = Rc * cos_ph_j
        Yc = Rc * sin_ph_j

        cx_n = Xc @ B_pinv_j
        cy_n = Yc @ B_pinv_j
        cz_n = Zc @ B_pinv_j
        # Current for B0 ~ 1T: 2*pi*R0 / (mu0 * 2*nfp*C)
        I0 = (2.0 * np.pi * R0) / (4e-7 * np.pi * 2.0 * nfp * n_coils)
        currents = jnp.full((n_coils,), I0, dtype=jnp.float32)
        return cx_n, cy_n, cz_n, currents

    return geom_predict


def main():
    fn = build_geom_init_fn()
    def onnx_fn(boundary_r_cos, boundary_z_sin, requirement_metrics, n_field_periods, n_coils_per_half_period):
        return fn(boundary_r_cos, boundary_z_sin, requirement_metrics)

    jax.config.update("jax_enable_x64", True)
    model_onnx = jax2onnx.to_onnx(
        onnx_fn,
        inputs=[
            jax.ShapeDtypeStruct((5, 9), jnp.float32),
            jax.ShapeDtypeStruct((5, 9), jnp.float32),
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
    out_path = OUT_DIR / "step7_geom_init.onnx"
    onnx.save(model_onnx, str(out_path))
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
