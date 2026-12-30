"""Clean, side-effect-free inference & safe checkpoint I/O for AGLA-Flow v2.5 and CA-AGLA v3.5.

Design guarantees for Proxima Fusion engineers:
  - ZERO top-level `os.environ["OMP_NUM_THREADS"]` or `jax.config` side effects on import.
  - Safe, pickle-free `.npz` (`allow_pickle=False` + UTF-8 `__meta_json__` pytree schema)
    checkpoint I/O with transparent `.pkl` fallback for legacy local checkpoints.
  - Single checkpoint load (`ckpt_dict` passed directly from `LearnedRegcoil.__init__`).
  - Zero-recompile JAX-traced `con_params` & physical-meter `con_ctx` support for custom
    differentiable constraints via `@physical_constraint`.
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval import research_bench as rb
from lib import amp_flow as af
from lib import ca_agla as ca
from lib import surface_cloud_fm as scfm

_NPZ_META_KEY = "__meta_json__"


# =============================================================================
# 1. Safe Pickle-Free `.npz` Checkpoint Serialization (+ Legacy `.pkl` Loader)
# =============================================================================

def _encode_tree(obj: Any, arrays: dict[str, np.ndarray]) -> Any:
    """Recursively encode a nested checkpoint dict into JSON schema + flat numpy arrays."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray) or hasattr(obj, "__array__") or hasattr(obj, "__jax_array__"):
        arr = np.asarray(obj)
        key = f"a_{len(arrays):05d}"
        arrays[key] = arr
        return {"__arr__": key}
    if isinstance(obj, dict):
        return {"__dict__": [[str(k), _encode_tree(v, arrays)] for k, v in obj.items()]}
    if isinstance(obj, tuple):
        return {"__tuple__": [_encode_tree(v, arrays) for v in obj]}
    if isinstance(obj, list):
        return {"__list__": [_encode_tree(v, arrays) for v in obj]}
    raise TypeError(f"Unsupported checkpoint leaf type for safe .npz serialization: {type(obj)!r}")


def _decode_tree(node: Any, arrays: Any) -> Any:
    """Reconstruct exact Python dicts/tuples/lists/ndarrays from JSON schema + npz archive."""
    if node is None or isinstance(node, (bool, int, float, str)):
        return node
    if isinstance(node, dict):
        if "__arr__" in node:
            return np.array(arrays[node["__arr__"]], copy=True)
        if "__dict__" in node:
            return {k: _decode_tree(v, arrays) for k, v in node["__dict__"]}
        if "__tuple__" in node:
            return tuple(_decode_tree(v, arrays) for v in node["__tuple__"])
        if "__list__" in node:
            return [_decode_tree(v, arrays) for v in node["__list__"]]
        return {k: _decode_tree(v, arrays) for k, v in node.items()}
    if isinstance(node, list):
        return [_decode_tree(v, arrays) for v in node]
    return node


def save_safe_checkpoint(ckpt: dict[str, Any], out_path: str | Path) -> dict[str, Any]:
    """Save a checkpoint as an uncompressed, RCE-free `.npz` (`allow_pickle=False` compatible)."""
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    schema = _encode_tree(ckpt, arrays)
    meta_bytes = np.frombuffer(json.dumps(schema, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)
    arrays[_NPZ_META_KEY] = meta_bytes
    np.savez(out_p, **arrays)
    sha256 = hashlib.sha256(out_p.read_bytes()).hexdigest()
    return {
        "path": str(out_p),
        "n_arrays": len(arrays) - 1,
        "size_bytes": int(out_p.stat().st_size),
        "sha256": sha256,
    }


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    """Load either a safe `.npz` checkpoint (`allow_pickle=False`) or legacy `.pkl` checkpoint."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {p}")
    if p.suffix.lower() == ".npz":
        with np.load(p, allow_pickle=False) as z:
            if _NPZ_META_KEY not in z.files:
                raise ValueError(f"Invalid safe checkpoint .npz (missing {_NPZ_META_KEY!r}): {p}")
            meta_raw = bytes(np.asarray(z[_NPZ_META_KEY], dtype=np.uint8).tobytes()).decode("utf-8")
            schema = json.loads(meta_raw)
            return _decode_tree(schema, z)
    with p.open("rb") as f:
        return pickle.load(f)


def detect_checkpoint_mode(ckpt: dict[str, Any]) -> str:
    """Auto-detect the appropriate `LearnedRegcoil` mode from checkpoint keys."""
    if ("params_v4" in ckpt and ckpt["params_v4"] is not None) or ("params_ca" in ckpt and ckpt["params_ca"] is not None):
        return "constraint"
    if "params_fb" in ckpt and ("params_early_1pass" in ckpt or "params_late" in ckpt):
        return "agla"
    return "steered"


def physical_constraint(fn: Callable[[dict[str, Any], Any], tuple[Any, Any]]) -> Callable:
    """Decorator marking `fn(ctx, con_params) -> (c_vec, w_vec)` to receive physical-meter `con_ctx` + JAX-traced `con_params`.

    Inside `fn(ctx, con_params)`:
      - `ctx["pts_u_m"]`: `(NC, P, 3)` unique half-period coil curves in physical meters.
      - `ctx["d1_u_m"]`, `ctx["d2_u_m"]`: first/second angular derivatives in physical meters.
      - `ctx["pts_all_m"]`: `(S, NC, P, 3)` full-torus symmetry-expanded coil curves in meters.
      - `ctx["cur_rel"]`: `(NC,)` unit-mean relative coil currents.
      - `ctx["mask_c"]`: `(NC,)` boolean active-coil mask; `ctx["mask_sym"]`: `(S,)` active symmetry slots.
      - `ctx["R_sym"]`: `(S, 3, 3)`, `ctx["s_sym"]`: `(S,)`, `ctx["nfp"]`, `ctx["R0_m"]`, `ctx["a_m"]`, `ctx["a_n"]`.
      - `ctx["surf_xyz_m"]`: `(N_s, 3)` plasma boundary points in meters, `ctx["surf_da_m2"]`: `(N_s,)` area weights.
      - `con_params`: fixed-shape JAX pytree (dict/array) passed at call time -> ZERO XLA recompile on sweeps!

    Return `(c_vec, w_vec)` as 1D JAX arrays of equal length where `c_vec[i] <= 0` means satisfied.
    """
    setattr(fn, "_uses_physical_ctx", True)
    return fn


# =============================================================================
# 2. AGLA-Flow v2.5 Predictor Factory (Zero Env Mutation, Single-Load)
# =============================================================================

def make_agla_predictor(
    ckpt_path: Path | None,
    fb_steps: int = 1,
    skip_if_feasible: bool = True,
    tighten_loose_reqs: bool = True,
    use_early_1pass: bool | None = None,
    k_select: int = 1,
    temp_z0: float = 1.0,
    fp32_exact: bool = True,
    ckpt_dict: dict[str, Any] | None = None,
    verbose_compile: bool = False,
):
    """Build exact JIT predictor for AGLA-Flow (v1/v2 dual-encoder AND v2.5 shared single encoder)."""
    import jax
    import jax.numpy as jnp

    if fp32_exact:
        jax.config.update("jax_default_matmul_precision", "highest")

    ckpt = ckpt_dict if ckpt_dict is not None else load_checkpoint(ckpt_path)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = False
    t_cut = float(cfg.get("t_cut", 0.60))
    n_early = int(cfg.get("n_early", 4))
    n_late = int(cfg.get("n_late", 2))
    has_1p = ("params_early_1pass" in ckpt) and (ckpt["params_early_1pass"] is not None)
    do_1p = has_1p if use_early_1pass is None else bool(use_early_1pass and has_1p)
    shared_enc = bool(cfg.get("shared_surf_encoder", False)) and do_1p

    p_early = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_early"]) if (not do_1p) else None
    p_early_1p = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_early_1pass"]) if do_1p else None
    p_late = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_late"])
    p_fb = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_fb"])
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    use_active_slice = (jax.default_backend() == "cpu")
    jit_cache: dict[tuple[int, int, int, int], Any] = {}

    def _get_fn(K: int, nfp_val: int, nc_val: int, n_fb_pts: int):
        kc = (int(K), int(nfp_val) if use_active_slice else 0, int(nc_val), int(n_fb_pts))
        if kc in jit_cache:
            return jit_cache[kc]
        if len(jit_cache) >= 64:
            jit_cache.clear()
        if verbose_compile:
            print(f"[LearnedRegcoil] Compiling XLA graph (mode=agla, K={K}, nc={nc_val}); set JAX_COMPILATION_CACHE_DIR to persist.", flush=True)
        eval_loss_fn, eval_adj_fn = af.make_agla_physics_and_adjoint_engine(
            p_bs=int(cfg.get("p_bs", 64)),
            p_geom=int(cfg.get("p_geom", 48)),
            kernel=str(cfg.get("bs_kernel", "dipole")),
            cfg=cfg,
            fixed_nfp=int(nfp_val) if use_active_slice else None,
        )

        @jax.jit
        def _run(sf_enc, sze_enc, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, ctx, phi, axc, msk, nfp_i, a_n, glob_c, base_1, reqs_j, z0):
            sze_k = jnp.broadcast_to(sze_enc[None], (K,) + sze_enc.shape)
            ctx_k = jnp.broadcast_to(ctx[None], (K,) + ctx.shape)
            phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
            msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
            nfp_k = jnp.full((K,), nfp_i, jnp.int32)

            sh_l1, cd_l1 = scfm.encode_surface(p_late, sf_enc, glob_c, cfg)
            kv_l1 = scfm.precompute_ca_kv(p_late, sh_l1, cfg)
            kv_l = [(jnp.broadcast_to(kc_[None], (K,) + kc_.shape), jnp.broadcast_to(vc_[None], (K,) + vc_.shape)) for kc_, vc_ in kv_l1]
            sh_l = jnp.broadcast_to(sh_l1[None], (K,) + sh_l1.shape)
            cd_l = jnp.broadcast_to(cd_l1[None], (K,) + cd_l1.shape)

            if do_1p:
                if shared_enc:
                    sh_e, cd_e = sh_l, cd_l
                else:
                    sh_e1, cd_e1 = scfm.encode_surface(p_early_1p, sf_enc, glob_c, cfg)
                    sh_e = jnp.broadcast_to(sh_e1[None], (K,) + sh_e1.shape)
                    cd_e = jnp.broadcast_to(cd_e1[None], (K,) + cd_e1.shape)
                z0_m = z0 * msk_k[:, :, None]
                v_e = scfm.predict_velocity(p_early_1p, sh_e, sze_k, cd_e, z0_m, jnp.zeros((K,), jnp.float32), ctx_k, phi_k, msk_k, nfp_k, cfg)
                x_mid = (z0_m + jnp.float32(t_cut) * v_e) * msk_k[:, :, None]
            else:
                sh_e1, cd_e1 = scfm.encode_surface(p_early, sf_enc, glob_c, cfg)
                kv_e1 = scfm.precompute_ca_kv(p_early, sh_e1, cfg)
                kv_e = [(jnp.broadcast_to(kc_[None], (K,) + kc_.shape), jnp.broadcast_to(vc_[None], (K,) + vc_.shape)) for kc_, vc_ in kv_e1]
                sh_e = jnp.broadcast_to(sh_e1[None], (K,) + sh_e1.shape)
                cd_e = jnp.broadcast_to(cd_e1[None], (K,) + cd_e1.shape)
                dt_e = jnp.float32(t_cut / float(n_early))
                x_mid, _ = jax.lax.scan(
                    lambda x, i: ((x + dt_e * scfm.predict_velocity(p_early, sh_e, sze_k, cd_e, x, jnp.full((K,), i * dt_e), ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=kv_e)) * msk_k[:, :, None], None),
                    z0 * msk_k[:, :, None], jnp.arange(n_early),
                )

            dt_l = jnp.float32((1.0 - t_cut) / float(n_late))
            x_cur, _ = jax.lax.scan(
                lambda x, i: ((x + dt_l * scfm.predict_velocity(p_late, sh_l, sze_k, cd_l, x, jnp.full((K,), t_cut + i * dt_l), ctx_k, phi_k, msk_k, nfp_k, cfg, ca_kv_cache=kv_l)) * msk_k[:, :, None], None),
                x_mid, jnp.arange(n_late),
            )

            sf_fb_k = jnp.broadcast_to(sf_fb[None], (K,) + sf_fb.shape)
            sxyz_k = jnp.broadcast_to(sxyz_fb[None], (K,) + sxyz_fb.shape)
            sze_fb_k = jnp.broadcast_to(sze_fb[None], (K,) + sze_fb.shape)
            axc_k = jnp.broadcast_to(axc[None], (K,) + axc.shape)
            a_k = jnp.full((K,), a_n, jnp.float32)
            g_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)
            if n_fb_pts == scfm.N_SURF:
                sh_b = sh_l
            else:
                n_ze_fb_i = n_fb_pts // 16
                sh_grid = sh_l.reshape(K, 16, 16, sh_l.shape[-1])
                sh_b = jax.image.resize(sh_grid, (K, n_ze_fb_i, 16, sh_l.shape[-1]), method="linear").reshape(K, n_fb_pts, sh_l.shape[-1])

            fe_last = jnp.zeros((K,), jnp.float32)
            if K == 1 and skip_if_feasible and fb_steps >= 2:
                ev0 = jax.vmap(lambda x1: eval_adj_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x_cur)

                def _do_fb_chain(xc_in):
                    dx0 = af.apply_amp_feedback_step(
                        p_fb, xc_in, ev0["f_surf"], ev0["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                        ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 0, cfg, surf_h_enc=sh_b,
                    )
                    x1 = af.apply_agla_multiplicative_update(xc_in, dx0, base_1[None], mode_mean, mode_std, msk_k)
                    ev1 = jax.vmap(lambda x1_: eval_adj_fn(x1_, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x1)

                    def _do_step1(x1_in):
                        dx1 = af.apply_amp_feedback_step(
                            p_fb, x1_in, ev1["f_surf"], ev1["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                            ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, 1, cfg, surf_h_enc=sh_b,
                        )
                        return af.apply_agla_multiplicative_update(x1_in, dx1, base_1[None], mode_mean, mode_std, msk_k), ev1["fe_max"]

                    return jax.lax.cond(ev1["j_raw"][0] > 1e-6, _do_step1, lambda z: (z, ev1["fe_max"]), x1)

                x_cur, fe_last = jax.lax.cond(ev0["j_raw"][0] > 1e-6, _do_fb_chain, lambda z: (z, ev0["fe_max"]), x_cur)
            else:
                for s_i in range(fb_steps):
                    ev = jax.vmap(lambda x1: eval_adj_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x_cur)
                    fe_last = ev["fe_max"]
                    dx = af.apply_amp_feedback_step(
                        p_fb, x_cur, ev["f_surf"], ev["f_coil_agla"], sf_fb_k, sxyz_k, sze_fb_k,
                        ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, s_i, cfg, surf_h_enc=sh_b,
                    )
                    x_cand = af.apply_agla_multiplicative_update(x_cur, dx, base_1[None], mode_mean, mode_std, msk_k)
                    if skip_if_feasible:
                        x_cur = jnp.where((ev["j_raw"] > 1e-6)[:, None, None], x_cand, x_cur)
                    else:
                        x_cur = x_cand

            loc = base_1[None] + x_cur * mode_std[None, None] + mode_mean[None, None]
            if K > 1 and k_select > 1:
                ev_s = jax.vmap(lambda lc: eval_loss_fn(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
                scores_k = ev_s["j_hinge"]
            else:
                scores_k = fe_last
            return loc, scores_k

        jit_cache[kc] = _run
        return _run

    def sample_coilsets(r_cos, z_sin, reqs, nfp: int, ncoils: int, K: int = 1, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        if tighten_loose_reqs:
            rq[0] = max(rq[0], 0.25); rq[1] = max(rq[1], 0.42); rq[2] = min(rq[2], 6.0); rq[3] = min(rq[3], 0.06)
        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
        if use_active_slice:
            n_ze_fb = max(16, 2 * int(ncoils) + 4)
        else:
            n_ze_fb = 16 if int(ncoils) <= 6 else (28 if int(ncoils) <= scfm.NC_MAX else 2 * int(ncoils) + 4)
        cl_fb = cl if n_ze_fb == 16 else scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq)
        nc_buf = int(ncoils) if use_active_slice else max(scfm.NC_MAX, int(ncoils))
        ctx_b = np.zeros((nc_buf, ctx.shape[1]), dtype=np.float32); ctx_b[:ncoils] = ctx
        phi_b = np.zeros((nc_buf,), dtype=np.float32); phi_b[:ncoils] = phi_c
        ax_b = np.zeros((nc_buf, 2), dtype=np.float32); ax_b[:ncoils] = ax_c
        msk_b = np.zeros((nc_buf,), dtype=bool); msk_b[:ncoils] = True
        base_b = scfm.make_base_local_from_ctx_jax(jnp.asarray(ctx_b))
        glob_c = scfm.make_global_cond(rq, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])

        fn = _get_fn(int(K), int(nfp), nc_buf, int(cl_fb["surf_xyz"].shape[0]))
        z0_act = jnp.float32(temp_z0) * jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), int(ncoils), scfm.LATENT_DIM), jnp.float32)
        z0 = z0_act if nc_buf == int(ncoils) else jnp.zeros((int(K), nc_buf, scfm.LATENT_DIM), jnp.float32).at[:, :ncoils, :].set(z0_act)
        loc_k, sc_k = fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
            jnp.asarray(cl_fb["surf_feats"]), jnp.asarray(cl_fb["surf_xyz"]), jnp.asarray(cl_fb["surf_nrm"]), jnp.asarray(cl_fb["surf_da"]), jnp.asarray(cl_fb["surf_ze"]),
            jnp.asarray(ctx_b), jnp.asarray(phi_b), jnp.asarray(ax_b), jnp.asarray(msk_b),
            jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]), jnp.asarray(glob_c), base_b, jnp.asarray(rq, jnp.float32), z0,
        )
        loc_k.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        coils = [scfm.local_to_desc_coils(loc_np[j, :ncoils], ax_c, phi_c, cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=False) for j in range(int(K))]
        return coils, sc_np, dt_ms

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None):
        K_use = max(1, int(k_select))
        coils, scs, dt_ms = sample_coilsets(r_cos, z_sin, reqs, nfp, ncoils, K=K_use, seed=seed, minor_radius=minor_radius)
        bj = int(np.argmin(scs)) if K_use > 1 else 0
        return coils[bj], {"supported": True, "init_ms": dt_ms, "fe_fb": float(scs[bj]) if K_use == 1 else 0.0}

    return predict_best, sample_coilsets, cfg


# =============================================================================
# 3. Unified CA-AGLA v3.5 / v3.3 Predictor Factory (Zero Env Mutation, Single-Load)
# =============================================================================

def make_ca_agla_predictor(
    ckpt_path: Path | None,
    gen2_ckpt_path: Path | None,
    arm: str = "ca_agla",
    m_steps: int = 24,
    cg_iters: int = 4,
    k_draw: int = 1,
    k_keep: int = 1,
    temp_z0: float = 1.0,
    tighten_loose_reqs: bool = True,
    extra_con_fn: Callable | None = None,
    use_super_nyquist_fb: bool = True,
    con_rank_weight: float = 1.0,
    enforce_topology_guard: bool = False,
    ckpt_dict: dict[str, Any] | None = None,
    n_con_slots: int = 32,
    verbose_compile: bool = False,
    z0_zero: bool = False,
    include_z0_zero: bool = False,
):
    """Build unified predictor for `CA-AGLA v3.5/v3.3`, `arm_n0`, `arm_c1`, `arm_c2`, `arm_c2_f32`.

    Supports both safe `.npz` (`allow_pickle=False`) and legacy `.pkl` checkpoints, pre-loaded
    `ckpt_dict` (zero double-loading), and zero-recompile JAX-traced `con_params` pytrees.
    """
    import jax
    import jax.numpy as jnp

    if arm in ("arm_c1", "arm_c2"):
        jax.config.update("jax_enable_x64", True)
    else:
        jax.config.update("jax_default_matmul_precision", "highest")

    ck = ckpt_dict if ckpt_dict is not None else (load_checkpoint(ckpt_path) if (ckpt_path is not None and Path(ckpt_path).exists()) else None)
    if ck is not None:
        stage1_type = str(ck.get("stage1_type", ck.get("cfg", {}).get("stage1_type", "gen2")))
        cfg = dict(ck["cfg"])
        cfg["use_bf16"] = False
        cfg_g2 = dict(ck["cfg_g2"])
        cfg_g2["use_bf16"] = False
        p_gen2 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_gen2"])
        p_ca = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ck["params_ca"])
        mode_mean = jnp.asarray(ck["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(ck["mode_std"], jnp.float32)
    else:
        if gen2_ckpt_path is None:
            raise ValueError("gen2_ckpt_path is required when ckpt_path/ckpt_dict is not provided.")
        g2 = load_checkpoint(gen2_ckpt_path)
        cfg = ca.default_ca_agla_config()
        if "params_early_1pass" in g2 and "params_late" in g2:
            stage1_type = "agla_v25"
            cfg_g2 = dict(g2["cfg"])
            cfg_g2["use_bf16"] = False
            p_gen2 = {
                "params_early_1pass": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_early_1pass"]),
                "params_late": jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_late"]),
            }
        elif "params_stage1" in g2 and "cfg_stage1" in g2:
            stage1_type = str(g2.get("stage1_type", "gen2_heun6"))
            cfg_g2 = dict(g2["cfg_stage1"])
            cfg_g2["use_bf16"] = False
            p_gen2 = (
                jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), g2["params_stage1"])
                if g2["params_stage1"] is not None
                else None
            )
        else:
            stage1_type = "gen2"
            cfg_g2 = dict(g2["cfg"])
            cfg_g2["use_bf16"] = False
            raw_p_g2 = g2["params_ema"] if "params_ema" in g2 else g2["params_ema_final"]
            p_gen2 = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p_g2)
        p_ca = None
        mode_mean = jnp.asarray(g2["mode_mean"], jnp.float32)
        mode_std = jnp.asarray(g2["mode_std"], jnp.float32)

    n_in_al = int(cfg.get("n_inner_al", 4))
    hist_al = int(cfg.get("lbfgs_hist", ca.LBFGS_HIST))
    slots_use = max(20, int(n_con_slots))
    eng32 = ca.make_ca_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), cfg=cfg, dtype_str="float32")
    step_once = ca.make_ca_agla_step_fn(eng32, cfg, extra_con_fn=extra_con_fn) if p_ca is not None else None
    c1_solver = ca.make_classical_al_lbfgs_solver(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), n_steps=m_steps, n_inner=n_in_al, history=hist_al, cfg=cfg, extra_con_fn=extra_con_fn) if arm == "arm_c1" else None
    c2_cfg = {**cfg, "rho_max": 200.0, "lam_max": 80.0} if arm in ("arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex") else cfg
    c2_solver = (
        ca.make_classical_al_cggn_solver(
            p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), n_steps=m_steps, cg_iters=cg_iters, n_inner=n_in_al,
            cfg=c2_cfg, extra_con_fn=extra_con_fn,
            dtype_str="float32" if arm in ("arm_c2_f32", "arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex") else "float64",
            con_rank_weight=con_rank_weight,
            exact_l1_con=0.50 if arm == "arm_c2_f32_unhandicapped" else 0.0,
            use_current_simplex=(arm in ("arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex")),
            n_con_slots=slots_use,
        )
        if arm in ("arm_c2", "arm_c2_f32", "arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex")
        else None
    )

    jit_stage1: dict[tuple[int, int], Any] = {}
    jit_refine: dict[tuple[Any, ...], Any] = {}

    def _get_stage1(K: int, nc_pad: int):
        kc = (int(K), int(nc_pad))
        if kc in jit_stage1:
            return jit_stage1[kc]
        if len(jit_stage1) >= 32:
            jit_stage1.clear()

        @jax.jit
        def _s1(sf_enc, sze_enc, ctx_c, phi, axc, msk, nfp_i, a_n, glob_c, base_1, req_cc, req_cp, z0):
            sf_k = jnp.broadcast_to(sf_enc[None], (K,) + sf_enc.shape)
            sze_k = jnp.broadcast_to(sze_enc[None], (K,) + sze_enc.shape)
            ctx_k = jnp.broadcast_to(ctx_c[None], (K,) + ctx_c.shape)
            phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
            msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
            nfp_k = jnp.full((K,), nfp_i, jnp.int32)
            glob_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)
            if stage1_type == "agla_v25":
                x_raw = ca.run_stage1_agla_v25_jax(
                    p_gen2["params_early_1pass"], p_gen2["params_late"], sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_g2,
                )
            elif stage1_type == "zero" or p_gen2 is None:
                m_f = msk_k[:, :, None].astype(jnp.float32)
                x_raw = jnp.broadcast_to((-mode_mean / jnp.maximum(mode_std, jnp.float32(1e-6)))[None, None, :], (K, nc_pad, scfm.LATENT_DIM)) * m_f
            elif stage1_type == "det_1pass":
                sh_d, cd_d = scfm.encode_surface(p_gen2, sf_k, glob_k, cfg_g2)
                x_raw = scfm.predict_velocity(
                    p_gen2, sh_d, sze_k, cd_d, jnp.zeros_like(z0), jnp.zeros((K,), jnp.float32),
                    ctx_k, phi_k, msk_k, nfp_k, cfg_g2,
                ) * msk_k[:, :, None].astype(jnp.float32)
            else:
                n_h = int(cfg_g2.get("n_heun_stage1", cfg.get("n_heun_stage1", 6)))
                x_raw = ca.run_stage1_heun_jax(p_gen2, sf_k, sze_k, ctx_k, phi_k, msk_k, nfp_k, glob_k, z0, cfg_g2, n_steps=n_h)
            x0 = jax.vmap(lambda xr: ca.project_inboard_bore_jax(xr, base_1, mode_mean, mode_std, ctx_c, axc, msk, nfp_i, a_n, req_cc, req_cp))(x_raw)
            loc0 = base_1[None] + x0 * mode_std[None, None] + mode_mean[None, None]
            return x0, loc0

        jit_stage1[kc] = _s1
        return _s1

    def _get_refine_range(K: int, nc_pad: int, n_fb: int, s_start: int, s_end: int, has_cood_spec: bool = False, has_con_params: bool = False):
        kc = (int(K), int(nc_pad), int(n_fb), int(s_start), int(s_end), bool(has_cood_spec), bool(has_con_params))
        if kc in jit_refine:
            return jit_refine[kc]
        if len(jit_refine) >= 48:
            jit_refine.clear()
        if verbose_compile:
            print(f"[LearnedRegcoil] Compiling XLA graph (mode=constraint, K={K}, nc_pad={nc_pad}, M={s_end-s_start}); set JAX_COMPILATION_CACHE_DIR to persist across sessions.", flush=True)

        @jax.jit
        def _ref(x_or_carry_k, base_1, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, ctx_geom, axc, phi, msk, nfp_i, a_n, r0_m, elong, reqs_j, cood_spec_j, con_params_j):
            cs = ca.make_default_con_spec_jax(reqs_j, n_coils_pad=nc_pad, dtype=jnp.float32)
            cs["R0_m"] = r0_m
            if has_con_params:
                cs["con_params"] = con_params_j
            if has_cood_spec:
                cs["cood_spec"] = cood_spec_j

            def _iter_key(raw_fe_v, raw_con_v, fe_v):
                j_all = raw_fe_v + raw_con_v
                j_w = raw_fe_v + jnp.float32(con_rank_weight) * raw_con_v
                return jnp.where(j_all <= jnp.float32(1e-6), jnp.float32(-1e6) + fe_v, jnp.float32(1e3) * j_w + fe_v)

            def _one(inp_i):
                if arm in ("ca_agla", "arm_n0"):
                    carry0 = ca.init_ca_carry(inp_i, cfg, n_con_slots=slots_use) if s_start == 0 else inp_i
                    x_init_i = carry0[0]

                    def _body(state_in, s_i):
                        c_in, xb_in, kb_in = state_in
                        c_n, aux_s = step_once(
                            p_ca, c_in, s_i, m_steps, base_1, mode_mean, mode_std,
                            sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, bn_fb, ctx_geom, axc, phi, msk, nfp_i, a_n, elong, reqs_j[3], cs, True
                        )
                        k_cur = _iter_key(aux_s["raw_fe_in"], aux_s["raw_con_in"], aux_s["fe_in"])
                        upd = k_cur < kb_in
                        xb_out = jnp.where(upd, c_in[0], xb_in)
                        kb_out = jnp.where(upd, k_cur, kb_in)
                        return (c_n, xb_out, kb_out), None

                    (c_fin, x_best_scan, k_best_scan), _ = jax.lax.scan(
                        _body, (carry0, x_init_i, jnp.float32(1e12)), jnp.arange(s_start, s_end, dtype=jnp.int32)
                    )
                    sup_m = eng32["eval_supervision"](c_fin[0], base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                    k_m = _iter_key(sup_m["raw_fe_viol"], sup_m["raw_con_viol"], sup_m["fe_max"])
                    use_m = k_m <= k_best_scan
                    x_fin = jnp.where(use_m, c_fin[0], x_best_scan)
                    carry_out = c_fin
                    if s_end == m_steps:
                        sup_b = eng32["eval_supervision"](x_fin, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                        return carry_out, x_fin, sup_b["j_sup"], sup_b["j_raw"], sup_b["raw_fe_viol"], sup_b["raw_con_viol"], sup_b["fe_max"]
                    return carry_out, c_fin[0], sup_m["j_sup"], sup_m["j_raw"], sup_m["raw_fe_viol"], sup_m["raw_con_viol"], sup_m["fe_max"]
                elif arm == "arm_c1":
                    x_fin = c1_solver(inp_i, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs)
                    carry_out = x_fin
                elif arm in ("arm_c2", "arm_c2_f32", "arm_c2_f32_unhandicapped", "arm_c2_f32_al200_simplex"):
                    x_fin = c2_solver(inp_i, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs)
                    carry_out = x_fin
                else:
                    x_fin = inp_i
                    carry_out = x_fin

                sup = eng32["eval_supervision"](x_fin, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
                return carry_out, x_fin, sup["j_sup"], sup["j_raw"], sup["raw_fe_viol"], sup["raw_con_viol"], sup["fe_max"]

            carry_k, x_fin_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = jax.vmap(_one)(x_or_carry_k)
            loc_k = base_1[None] + x_fin_k * mode_std[None, None] + mode_mean[None, None]
            return carry_k, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k

        jit_refine[kc] = _ref
        return _ref

    @jax.jit
    def _score_stage1(x0_k, base_1, sxyz_fb, snrm_fb, sda_fb, bn_fb, axc, phi, msk, nfp_i, a_n, r0_m, reqs_j):
        cs = ca.make_default_con_spec_jax(reqs_j, n_coils_pad=x0_k.shape[1], dtype=jnp.float32)
        cs["R0_m"] = r0_m

        def _sc(x1):
            sup = eng32["eval_supervision"](x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, bn_fb, a_n, reqs_j[3], cs, extra_con_fn=extra_con_fn)
            return sup["j_sup"], sup["j_raw"]

        return jax.vmap(_sc)(x0_k)

    def sample_coilsets(
        r_cos,
        z_sin,
        reqs,
        nfp: int,
        ncoils: int,
        K: int = 1,
        seed: int = 0,
        minor_radius: float | None = None,
        bn_target_fn: Callable | None = None,
        k_draw_override: int | None = None,
        beta_div: float = 1.5,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
    ):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        rq_cond = rq.copy()
        if tighten_loose_reqs and cood_spec is None:
            rq_cond[0] = max(rq_cond[0], 0.25)
            rq_cond[1] = max(rq_cond[1], 0.42)
            rq_cond[2] = min(rq_cond[2], 6.0)
            rq_cond[3] = min(rq_cond[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
        n_ze_fb = max(28 if use_super_nyquist_fb else 16, 3 * int(ncoils))
        n_th_fb = 20 if use_super_nyquist_fb else 16
        cl_fb = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=n_th_fb, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=False)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond)
        a_n = float(cl["minor_radius_n"])
        R0 = float(cl["R0"])
        elong = float(cl["max_elong"])

        if bn_target_fn is not None:
            th_fb = np.arange(n_th_fb, dtype=np.float64) * (2.0 * math.pi / float(n_th_fb))
            ze_fb = (np.arange(n_ze_fb, dtype=np.float64) + 0.5) * (math.pi / (float(nfp) * float(n_ze_fb)))
            bn_fb_np = np.asarray(bn_target_fn(th_fb, ze_fb, cl_fb["surf_xyz"], cl_fb["surf_nrm"], cl_fb["surf_da"]), dtype=np.float32)
        else:
            bn_fb_np = np.zeros((cl_fb["surf_xyz"].shape[0],), dtype=np.float32)

        nc_pad = max(scfm.NC_MAX, int(ncoils)) if jax.default_backend() != "cpu" else int(ncoils)
        ctx_p = np.zeros((nc_pad, scfm.D_COIL_CTX), dtype=np.float32); ctx_p[:ncoils] = ctx
        phi_p = np.zeros((nc_pad,), dtype=np.float32); phi_p[:ncoils] = phi_c
        ax_p = np.zeros((nc_pad, 2), dtype=np.float32); ax_p[:ncoils] = ax_c
        msk_p = np.zeros((nc_pad,), dtype=bool); msk_p[:ncoils] = True

        glob_c = scfm.make_global_cond(rq_cond, a_n, int(nfp), int(ncoils), elong)
        base_1 = scfm.make_base_local_from_ctx_np(ctx_p)
        ctx_geom_p = ca.strip_req_cp_from_ctx_np(ctx_p)

        kd = int(k_draw_override) if k_draw_override is not None else max(int(K), int(k_draw))
        rng = np.random.default_rng(int(seed))
        if kd >= 2:
            half = (kd + 1) // 2
            z_half = rng.normal(0.0, float(temp_z0), size=(half, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
            z0 = np.concatenate([z_half, -z_half], axis=0)[:kd]
        else:
            z0 = rng.normal(0.0, float(temp_z0), size=(kd, nc_pad, scfm.LATENT_DIM)).astype(np.float32)
        if z0_zero:
            z0 = np.zeros_like(z0)
        elif include_z0_zero and kd >= 1:
            z0[0] = 0.0
        z0[:, ncoils:, :] = 0.0

        s1_fn = _get_stage1(kd, nc_pad)
        x0_k, loc0_k = s1_fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx_p), jnp.asarray(phi_p),
            jnp.asarray(ax_p), jnp.asarray(msk_p), jnp.int32(nfp), jnp.float32(a_n), jnp.asarray(glob_c),
            jnp.asarray(base_1), jnp.float32(rq[0]), jnp.float32(rq[1]), jnp.asarray(z0),
        )

        sf_fb_j = jnp.asarray(cl_fb["surf_feats"])
        sxyz_fb_j = jnp.asarray(cl_fb["surf_xyz"])
        snrm_fb_j = jnp.asarray(cl_fb["surf_nrm"])
        sda_fb_j = jnp.asarray(cl_fb["surf_da"])
        sze_fb_j = jnp.asarray(cl_fb["surf_ze"])
        bn_fb_j = jnp.asarray(bn_fb_np)
        base_1_j = jnp.asarray(base_1)
        ctx_geom_j = jnp.asarray(ctx_geom_p)
        ax_p_j = jnp.asarray(ax_p)
        phi_p_j = jnp.asarray(phi_p)
        msk_p_j = jnp.asarray(msk_p)
        nfp_j = jnp.int32(nfp)
        a_n_j = jnp.float32(a_n)
        r0_j = jnp.float32(R0)
        elong_j = jnp.float32(elong)
        rq_j = jnp.asarray(rq, jnp.float32)

        n_fb_pts = cl_fb["surf_xyz"].shape[0]
        has_cs = cood_spec is not None
        if has_cs:
            from eval import constraint_ood_bench as cood
            cood_j = cood.constraint_spec_to_jax(cood_spec, dtype=jnp.float32)
        else:
            cood_j = jnp.float32(0.0)
        has_cp = con_params is not None
        cp_j = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), con_params) if has_cp else jnp.float32(0.0)

        if kd > K and arm in ("ca_agla", "arm_n0") and m_steps > 4:
            ref_coarse = _get_refine_range(kd, nc_pad, n_fb_pts, 0, 4, has_cood_spec=has_cs, has_con_params=has_cp)
            carry_c, loc_c, j_sup_c, j_raw_c, _, _, _ = ref_coarse(
                x0_k, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, r0_j, elong_j, rq_j, cood_j, cp_j,
            )
            sel = ca.select_repulsive_boltzmann_np(
                np.asarray(loc_c)[:, :ncoils, :], np.asarray(j_sup_c), k_keep=int(K),
                beta_div=beta_div, raw_viols=np.asarray(j_raw_c),
            )
            sel_j = jnp.asarray(sel)
            carry_sel = jax.tree_util.tree_map(lambda arr: arr[sel_j], carry_c)
            ref_tail = _get_refine_range(int(K), nc_pad, n_fb_pts, 4, m_steps, has_cood_spec=has_cs, has_con_params=has_cp)
            _, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = ref_tail(
                carry_sel, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, r0_j, elong_j, rq_j, cood_j, cp_j,
            )
        else:
            if kd > K:
                en0, rv0 = _score_stage1(
                    x0_k, base_1_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, bn_fb_j,
                    ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, r0_j, rq_j,
                )
                sel = ca.select_repulsive_boltzmann_np(
                    np.asarray(loc0_k)[:, :ncoils, :], np.asarray(en0), k_keep=int(K),
                    beta_div=beta_div, raw_viols=np.asarray(rv0),
                )
                x0_k = x0_k[jnp.asarray(sel)]
            ref_fn = _get_refine_range(int(K), nc_pad, n_fb_pts, 0, m_steps, has_cood_spec=has_cs, has_con_params=has_cp)
            _, loc_k, j_sup_k, j_raw_k, raw_fe_k, raw_con_k, fe_k = ref_fn(
                x0_k, base_1_j, sf_fb_j, sxyz_fb_j, snrm_fb_j, sda_fb_j, sze_fb_j,
                bn_fb_j, ctx_geom_j, ax_p_j, phi_p_j, msk_p_j, nfp_j, a_n_j, r0_j, elong_j, rq_j, cood_j, cp_j,
            )
        loc_np = np.asarray(loc_k, dtype=np.float64)
        j_sup_np = np.asarray(j_sup_k, dtype=np.float64)
        j_raw_np = np.asarray(j_raw_k, dtype=np.float64)
        raw_fe_np = np.asarray(raw_fe_k, dtype=np.float64)
        raw_con_np = np.asarray(raw_con_k, dtype=np.float64)
        fe_np = np.asarray(fe_k, dtype=np.float64)
        ms = (time.perf_counter() - t0) * 1000.0

        coils_list = []
        for ki in range(int(K)):
            cx, cy, cz, cur = scfm.local_to_desc_coils(loc_np[ki, :ncoils], ax_c, phi_c, minor_radius_n=a_n, R0=R0, use_current_simplex=False)
            coils_list.append((cx, cy, cz, cur))
        return coils_list, {
            "j_sup": j_sup_np,
            "j_raw": j_raw_np,
            "raw_fe": raw_fe_np,
            "raw_con": raw_con_np,
            "fe_fb": fe_np,
            "init_ms": ms,
            "a_phys_m": float(a_n * R0),
        }

    def predict_best(
        r_cos,
        z_sin,
        reqs,
        nfp: int,
        ncoils: int,
        seed: int = 0,
        minor_radius: float | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
        con_params: Any = None,
    ):
        K_use = max(1, int(k_keep))
        coils_list, info = sample_coilsets(
            r_cos, z_sin, reqs, nfp, ncoils, K=K_use, seed=seed, minor_radius=minor_radius,
            bn_target_fn=bn_target_fn, k_draw_override=max(K_use, int(k_draw)),
            cood_spec=cood_spec, con_params=con_params,
        )
        if float(con_rank_weight) > 1.0:
            rank_score = (
                info["j_sup"]
                + 1e3 * (info["j_raw"] > 1e-6).astype(np.float64)
                + 1e4 * (info["raw_con"] > 1e-6).astype(np.float64)
                + 1e3 * (float(con_rank_weight) * info["raw_con"] + info["raw_fe"])
            )
        else:
            rank_score = info["j_sup"] + 1e3 * (info["j_raw"] > 1e-6).astype(np.float64)

        bi = int(np.argmin(rank_score))
        if enforce_topology_guard and len(coils_list) > 1:
            from lib import learned_regcoil as lrc

            if minor_radius is not None and float(minor_radius) > 1e-8:
                a_phys = float(minor_radius)
            elif float(info.get("a_phys_m", 0.0)) > 1e-8:
                a_phys = float(info["a_phys_m"])
            else:
                _, a_phys, _ = scfm.compute_minor_radius_from_rz(r_cos, z_sin, int(nfp))
            ax_xyz = rb.extract_interior_axis_xyz(r_cos, z_sin, nfp=int(nfp), sym=True, n_pts_per_fp=32, n_th=96)
            for cand_i in np.argsort(rank_score):
                cx_i, cy_i, cz_i, cur_i = coils_list[int(cand_i)]
                rep_i = lrc.check_candidate_topology(
                    cx_i, cy_i, cz_i, cur_i, r_cos, z_sin, ax_xyz, nfp=int(nfp), minor_radius=a_phys,
                    sym=True, include_planarity=False,
                )
                if rep_i["topo_ok"]:
                    bi = int(cand_i)
                    break
        return coils_list[bi], {
            "init_ms": float(info["init_ms"]),
            "best_k": bi,
            "fe_fb": float(info["fe_fb"][bi]),
            "raw_con": float(info["raw_con"][bi]),
            "raw_fe": float(info["raw_fe"][bi]),
            "j_raw": float(info["j_raw"][bi]),
            "j_sup": float(info["j_sup"][bi]),
        }

    return predict_best, sample_coilsets
