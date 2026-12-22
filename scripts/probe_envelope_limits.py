#!/usr/bin/env python3
"""Zero-Shot Extrapolation & Envelope-Limit Stress Test for Learned REGCOIL FM.

Systematically pushes our ALREADY-TRAINED checkpoints (ZERO retraining!) beyond every
dimension of the training distribution to map the exact working envelope AND the exact
breaking cliffs across 5 true zero-shot axes:
  Axis 1 — Unseen higher coil counts (`nc = 5..12` steered + `nc = 14, 16` pure unsteered!)
           on external `W7-X` (`nfp=5`) and `HSX` (`nfp=4`) (0 training examples of `nfp>=2, nc>=9`!).
  Axis 2 — Unseen higher field periods (`nfp = 7, 8` steered + `nfp = 10` pure unsteered!)
           (0 examples of `nfp >= 7` in either CoilStellaration or QUASR!).
  Axis 3 — Extreme engineering requirements on `W7-X` & `HSX`:
           huge blanket clearance `req_cp in {0.7, 1.2, 1.6, 2.2, 3.0} a`,
           ultra-stiff curvature `req_cv in {3.5, 2.0, 1.5, 1.2}`,
           ultra-tight field error `req_fe in {0.01, 0.005, 0.002}`,
           wide coil-coil gap `req_cc in {0.35, 0.60, 0.85} a` (compared directly vs REGCOIL!).
  Axis 4 — Extreme aspect ratios (`A = 2.5` ultra-compact & `A = 25.0` ultra-slender, outside `[3.5, 20]`).
  Axis 5 — Alien geometry families (`ITER`-like D-shaped axisymmetric tokamak `nfp=1, nc=6,9` + `M=16, N=16` boundary).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths

paths.ensure_lib_on_path()

from eval import research_bench as rb
from lib import surface_cloud_fm as scfm
from lib.learned_regcoil import LearnedRegcoil
from scripts.run_phase3_id_ood_init_baselines import _extract_surf_points_for_lm


def make_unbounded_pure_flow_sampler(ckpt_path: Path):
    """Run our exact trained pure unsteered Flow weights on ARBITRARY `nc` (even `nc > 12`) & `nfp` (even `nfp > 8`).

    Proves whether the weight-shared continuous-angle Coil DiT extrapolates beyond `NC_MAX=12` & `nfp=8`!
    """
    import jax
    import jax.numpy as jnp

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = False
    raw_p = ckpt["params_ema_final"] if "params_ema_final" in ckpt else ckpt["params_ema"]
    params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    cache: dict[int, Any] = {}

    def _get_fn(nc: int):
        if nc in cache:
            return cache[nc]

        @jax.jit
        def _sample(sf, sze, ctx, phi, msk, nfp_i, glob_c, z0):
            base_1 = (
                scfm.make_base_local_from_ctx_jax(ctx)
                if cfg.get("residual_base", False)
                else jnp.zeros((nc, scfm.LATENT_DIM), jnp.float32)
            )
            x_std = scfm.sample_flow_ode(
                params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0,
                cfg=cfg, n_steps=12, method="heun", cfg_scale=1.0, glob_uncond=None,
            )
            return base_1[None, :, :] + x_std * mode_std[None, None, :] + mode_mean[None, None, :]

        cache[nc] = _sample
        return _sample

    def predict(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64)
        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, minor_radius=minor_radius)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils),
            axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq,
        )
        glob_c = scfm.make_global_cond(rq, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])
        msk = np.ones((int(ncoils),), dtype=bool)
        fn = _get_fn(int(ncoils))
        z0 = jax.random.normal(jax.random.PRNGKey(int(seed)), (1, int(ncoils), scfm.LATENT_DIM), jnp.float32)
        loc = fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]), jnp.asarray(ctx),
            jnp.asarray(phi_c), jnp.asarray(msk), jnp.int32(nfp), jnp.asarray(glob_c), z0,
        )
        loc.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc, dtype=np.float64)[0]
        return scfm.local_to_desc_coils(
            loc_np, ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
        ), {"init_ms": dt_ms}

    return predict


def _make_rotating_ellipse_stellarator(nfp: int, aspect_ratio: float = 10.0, elong: float = 1.65, helical_excur: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Construct a clean, physical rotating-ellipse stellarator boundary for ANY `nfp` and `aspect_ratio`."""
    M, N = 3, 2
    rc = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    zs = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    n0 = N
    a = 1.0 / float(aspect_ratio)
    # Major radius + gentle helical axis excursion
    rc[0, n0] = 1.0
    rc[0, n0 + 1] = helical_excur
    zs[0, n0 + 1] = -helical_excur
    # Rotating elliptical cross-section (stellarator-symmetric, strictly non-self-intersecting!)
    r_avg = a * 0.5 * (math.sqrt(elong) + 1.0 / math.sqrt(elong))
    r_rot = a * 0.5 * (math.sqrt(elong) - 1.0 / math.sqrt(elong))
    rc[1, n0] = r_avg
    zs[1, n0] = r_avg
    rc[1, n0 + 1] = r_rot
    zs[1, n0 + 1] = -r_rot
    return rc, zs


def _make_iter_like_tokamak(aspect_ratio: float = 3.1, kappa: float = 1.70, delta: float = 0.33) -> tuple[np.ndarray, np.ndarray]:
    """Construct a clean D-shaped axisymmetric ITER-like tokamak boundary (`nfp=1`, `0` in training!)."""
    # Exact Miller parameterization fitted to Fourier (M=5, N=0)
    M, N = 5, 1
    th = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
    a = 1.0 / float(aspect_ratio)
    R_th = 1.0 + a * np.cos(th + math.asin(delta) * np.sin(th))
    Z_th = kappa * a * np.sin(th)
    rc = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    zs = np.zeros((M + 1, 2 * N + 1), dtype=np.float64)
    n0 = N
    rc[0, n0] = float(np.mean(R_th))
    for m in range(1, M + 1):
        rc[m, n0] = 2.0 * float(np.mean(R_th * np.cos(m * th)))
        zs[m, n0] = 2.0 * float(np.mean(Z_th * np.sin(m * th)))
    return rc, zs


def _eval_case(
    tag: str,
    axis_name: str,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    nfp: int,
    ncoils: int,
    reqs: np.ndarray,
    init_g3_fast: LearnedRegcoil,
    init_g2_m3: LearnedRegcoil,
    unbounded_g3,
    jax_lm_getter,
    compare_regcoil: bool = False,
) -> dict[str, Any]:
    from desc.equilibrium import Equilibrium

    dsurf = rb.build_desc_surface(r_cos, z_sin, nfp=int(nfp), sym=True)
    eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
    a_val = abs(float(np.asarray(eq.compute("a")["a"])))
    ax_xyz = rb.extract_magnetic_axis_xyz(eq)
    xyz_lm, n_lm, a_lm = _extract_surf_points_for_lm(eq, int(nfp), True)
    runner = jax_lm_getter(int(nfp), int(ncoils), coil_order=7, sym=True)

    methods: list[tuple[str, Any]] = []
    within_contract = (1 <= int(nfp) <= 8) and (2 <= int(ncoils) <= 12)
    if within_contract:
        methods.append(("pure_gen3_fast", lambda: init_g3_fast.init_coils(r_cos, z_sin, reqs, nfp, ncoils, seed=42, minor_radius=a_val)))
        methods.append(("steered_gen2_m3", lambda: init_g2_m3.init_coils(r_cos, z_sin, reqs, nfp, ncoils, seed=42, minor_radius=a_val)))
    else:
        methods.append(("pure_gen3_unbounded", lambda: unbounded_g3(r_cos, z_sin, reqs, nfp, ncoils, seed=42, minor_radius=a_val)))
    if compare_regcoil:
        methods.append(("regcoil_sweep", lambda: (lambda t: (t[:4], t[4]))(rb.regcoil_lambda_sweep_init(eq, ncoils=int(ncoils), reqs=reqs, coil_order=7))))

    res_methods: dict[str, Any] = {}
    for mname, fn in methods:
        try:
            (cx0, cy0, cz0, cur0), info = fn()
            snaps = runner(cx0, cy0, cz0, cur0, xyz_lm, n_lm, a_lm, reqs, checkpoints=(0, 40))
            out_m: dict[str, Any] = {"init_ms": float(info.get("init_ms", 0.0)), "fallback_used": bool(info.get("fallback_used", False))}
            for st in (0, 40):
                cxs, cys, czs, curs, _ = snaps[st]
                ev = rb.evaluate_coilset_desc_full(
                    eq=eq, cx=cxs, cy=cys, cz=czs, currents=curs, reqs=reqs, nfp=int(nfp), sym=True,
                    surf_m=64, surf_n=64, coil_n=160,
                    check_linking=True, check_outside_plasma=True, check_self_intersection=True,
                    axis_curve=ax_xyz, r_cos=r_cos, z_sin=z_sin,
                )
                out_m[f"s{st}"] = {
                    "score": float(ev["score"]),
                    "strict": bool(ev["strict"]),
                    "phys": bool(ev["physically_valid_strict"]),
                    "fe": float(ev["max_normalized_field_error"]),
                    "cc": float(ev["min_normalized_coil_to_coil_distance"]),
                    "cp": float(ev["min_normalized_coil_to_plasma_distance"]),
                    "cv": float(ev["max_normalized_coil_curvature"]),
                    "L_a": float(ev["planarity"]["mean_length_over_a"]),
                    "dperp_a": float(ev["planarity"]["max_dperp_over_a"]),
                    "Lk": bool(ev["linking"]["linking_passed"]),
                    "SI": bool(ev["physical_gates"]["no_self_intersection"]),
                    "out": bool(ev["physical_gates"]["coils_outside_plasma"]),
                }
            res_methods[mname] = out_m
        except Exception as e:
            res_methods[mname] = {"error": str(e)[:160]}

    # Compact console summary line
    parts = []
    for mname, mv in res_methods.items():
        if "error" in mv:
            parts.append(f"{mname}: ERR({mv['error'][:40]})")
        else:
            s0, s40 = mv["s0"], mv["s40"]
            fb = " [FB]" if mv.get("fallback_used") else ""
            parts.append(
                f"{mname}{fb}: s0(fe={s0['fe']:.3f},Lk={int(s0['Lk'])},SI={int(s0['SI'])}) -> "
                f"s40(sc={s40['score']:.3f},phys={int(s40['phys'])},fe={s40['fe']:.4f},cc={s40['cc']:.2f},cp={s40['cp']:.2f},cv={s40['cv']:.2f},Lk={int(s40['Lk'])})"
            )
    print(f"[{axis_name:10s}] {tag:30s} (nfp={nfp}, nc={ncoils}, A={1.0/max(a_val,1e-6):.1f}) | " + " || ".join(parts), flush=True)
    return {"tag": tag, "axis": axis_name, "nfp": int(nfp), "ncoils": int(ncoils), "aspect_ratio": float(1.0 / max(a_val, 1e-6)), "reqs": [float(x) for x in reqs], "methods": res_methods}


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    import jax

    parser = argparse.ArgumentParser(description="5-Axis Zero-Shot Extrapolation & Envelope-Limit Stress Test")
    parser.add_argument("--gen2-ckpt", type=str, default=str(paths.ARTIFACTS_DIR / "checkpoints" / "fm_gen2_phys_align.pkl"))
    parser.add_argument("--gen3-ckpt", type=str, default=str(paths.ARTIFACTS_DIR / "checkpoints" / "fm_gen3_maxmargin_hit.pkl"))
    parser.add_argument("--out", type=str, default=str(paths.ARTIFACTS_DIR / "eval_runs" / "fm_envelope_limits_probe.json"))
    args = parser.parse_args()

    t0 = time.time()
    print(f"[EnvelopeProbe] JAX devices: {jax.devices()}", flush=True)

    # Disable tighten_loose_reqs so we test the model's RAW response to extreme requirements!
    init_g3_fast = LearnedRegcoil.from_checkpoint(args.gen3_ckpt, mode="fast", fp32=True, retry_k_on_topo_fail=4, tighten_loose_reqs=False)
    init_g2_m3 = LearnedRegcoil.from_checkpoint(args.gen2_ckpt, mode="steered", fp32=True, k_select=8, steer_steps=28, steer_lr=0.06, tighten_loose_reqs=False)
    unbounded_g3 = make_unbounded_pure_flow_sampler(Path(args.gen3_ckpt))
    jax_lm_getter = rb.make_frozen_jax_lm_optimizer()

    ood_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    planar_instances, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    w7x = [x for x in planar_instances if x.instance_id == "desc_w7_x_planar_qi"][0]
    hsx = [x for x in ood_instances if x.instance_id == "desc_hsx_qa_qh"][0]

    results: list[dict[str, Any]] = []

    # -------------------------------------------------------------------------
    # AXIS 1: Unseen Higher Coil Counts (`nc` extrapolation — 0 training examples for nfp>=2, nc>=9 or ANY nc>12!)
    # -------------------------------------------------------------------------
    print("\n================ [AXIS 1] Coil-Count (`nc`) Extrapolation on W7-X (nfp=5) & HSX (nfp=4) ================", flush=True)
    # Note: cc scales roughly inversely with nc so higher nc remains geometrically feasible!
    for nc in (5, 7, 8, 9, 10, 12, 14, 16):
        req_cc_nc = min(0.35, 1.5 / float(nc))
        req_nc = np.array([req_cc_nc, 0.70, 3.5, 0.015], dtype=np.float64)
        results.append(_eval_case(f"W7X_nc{nc}", "A1_nc", w7x.r_cos, w7x.z_sin, 5, nc, req_nc, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=(nc in (8, 10, 12))))

    for nc in (6, 8, 10, 12):
        req_cc_nc = min(0.32, 1.6 / float(nc))
        req_nc = np.array([req_cc_nc, 0.70, 3.5, 0.015], dtype=np.float64)
        results.append(_eval_case(f"HSX_nc{nc}", "A1_nc", hsx.r_cos, hsx.z_sin, 4, nc, req_nc, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=(nc in (10, 12))))

    # -------------------------------------------------------------------------
    # AXIS 2: Unseen Higher Field Periods (`nfp = 7, 8, 10` — ZERO examples in CS or QUASR!)
    # -------------------------------------------------------------------------
    print("\n================ [AXIS 2] Unseen Field-Period (`nfp = 6, 7, 8, 10`) Extrapolation ================", flush=True)
    for nfp_t, ar_t, nc_t in [(6, 11.0, 4), (7, 12.5, 4), (8, 14.0, 4), (10, 16.0, 3)]:
        rc_s, zs_s = _make_rotating_ellipse_stellarator(nfp=nfp_t, aspect_ratio=ar_t, elong=1.65, helical_excur=0.025)
        req_nfp = np.array([0.30, 0.70, 3.5, 0.015], dtype=np.float64)
        results.append(_eval_case(f"RotEll_nfp{nfp_t}_nc{nc_t}", "A2_nfp", rc_s, zs_s, nfp_t, nc_t, req_nfp, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=(nfp_t in (7, 8))))

    # -------------------------------------------------------------------------
    # AXIS 3: Extreme Engineering Constraints (`req_cp`, `req_cv`, `req_fe`, `req_cc`) vs REGCOIL!
    # -------------------------------------------------------------------------
    print("\n================ [AXIS 3] Extreme Engineering Requirements (W7-X nfp=5, nc=5) vs REGCOIL ================", flush=True)
    # 3A: Huge blanket clearance req_cp (training capped ~1.0-1.2 a!)
    for cp_t in (0.7, 1.2, 1.6, 2.2, 3.0):
        # At huge cp=2.2-3.0 a, high-m field modes decay exponentially so realistic fe relaxes slightly (check raw fe too!)
        req_t = np.array([0.30, cp_t, 3.5, 0.02], dtype=np.float64)
        results.append(_eval_case(f"W7X_cp_{cp_t:.1f}a", "A3_req_cp", w7x.r_cos, w7x.z_sin, 5, 5, req_t, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # 3B: Ultra-stiff curvature req_cv (low curvature = nearly circular/gently bent HTS cables!)
    for cv_t in (3.5, 2.0, 1.5, 1.2):
        req_t = np.array([0.30, 0.75, cv_t, 0.02], dtype=np.float64)
        results.append(_eval_case(f"W7X_cv_{cv_t:.1f}", "A3_req_cv", w7x.r_cos, w7x.z_sin, 5, 5, req_t, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # 3C: Ultra-tight field error req_fe
    for fe_t in (0.01, 0.005, 0.002):
        req_t = np.array([0.30, 0.70, 3.5, fe_t], dtype=np.float64)
        results.append(_eval_case(f"W7X_fe_{fe_t:.3f}", "A3_req_fe", w7x.r_cos, w7x.z_sin, 5, 5, req_t, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # 3D: Wide coil-coil gap req_cc
    for cc_t in (0.35, 0.60, 0.85):
        req_t = np.array([cc_t, 0.75, 3.5, 0.02], dtype=np.float64)
        results.append(_eval_case(f"W7X_cc_{cc_t:.2f}a", "A3_req_cc", w7x.r_cos, w7x.z_sin, 5, 5, req_t, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # -------------------------------------------------------------------------
    # AXIS 4: Extreme Aspect Ratios (`A = 2.5` ultra-compact & `A = 25.0` ultra-slender)
    # -------------------------------------------------------------------------
    print("\n================ [AXIS 4] Extreme Aspect Ratios (A = 2.5 & A = 25.0) ================", flush=True)
    for ar_t, nfp_t, nc_t in [(2.5, 2, 4), (25.0, 5, 5)]:
        rc_a, zs_a = _make_rotating_ellipse_stellarator(nfp=nfp_t, aspect_ratio=ar_t, elong=1.45, helical_excur=0.015)
        req_a = np.array([0.25, 0.60, 3.5, 0.015], dtype=np.float64)
        results.append(_eval_case(f"RotEll_A{ar_t}_nfp{nfp_t}_nc{nc_t}", "A4_aspect", rc_a, zs_a, nfp_t, nc_t, req_a, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # -------------------------------------------------------------------------
    # AXIS 5: Alien Physics Family (ITER-like D-Shaped Tokamak `nfp=1` + High-Order `M=16, N=16` Surface)
    # -------------------------------------------------------------------------
    print("\n================ [AXIS 5] Alien Physics Family (ITER-like Tokamak & M=16, N=16) ================", flush=True)
    rc_tok, zs_tok = _make_iter_like_tokamak(aspect_ratio=3.1, kappa=1.70, delta=0.33)
    for nc_tok in (6, 9):
        req_tok = np.array([0.20, 0.55, 3.5, 0.01], dtype=np.float64)
        results.append(_eval_case(f"ITER_Tokamak_nc{nc_tok}", "A5_alien", rc_tok, zs_tok, 1, nc_tok, req_tok, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    # Pad W7-X to M=16, N=16 with a small physical high-order ripple (m=8, n=6) to verify arbitrary high (M,N) ingestion
    rc_16 = np.zeros((17, 33), dtype=np.float64)
    zs_16 = np.zeros((17, 33), dtype=np.float64)
    ms, ns_tot = w7x.r_cos.shape
    ns = (ns_tot - 1) // 2
    rc_16[:ms, 16 - ns : 16 + ns + 1] = w7x.r_cos
    zs_16[:ms, 16 - ns : 16 + ns + 1] = w7x.z_sin
    rc_16[8, 16 + 6] = 1.5e-4
    zs_16[8, 16 + 6] = -1.5e-4
    req_16 = np.array([0.30, 0.70, 3.5, 0.015], dtype=np.float64)
    results.append(_eval_case("W7X_M16_N16_highorder", "A5_alien", rc_16, zs_16, 5, 5, req_16, init_g3_fast, init_g2_m3, unbounded_g3, jax_lm_getter, compare_regcoil=True))

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    report = {"elapsed_s": round(time.time() - t0, 1), "n_cases": len(results), "cases": results}
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved 5-axis envelope probe ({len(results)} cases) to {out_p} in {report['elapsed_s']}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
