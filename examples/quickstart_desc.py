#!/usr/bin/env python3
"""Minimal DESC quickstart for LearnedRegcoil (CA-AGLA v3.5).

Demonstrates:
  1. Loading a safe pickle-free `.npz` checkpoint (`mode="auto"`).
  2. Vacuum W7-X initialization -> native `desc.coils.CoilSet` scaled to physical Amperes.
  3. Zero-shot custom engineering constraint (`@physical_constraint` 3D outboard port keep-out)
     parameterized via JAX-traced `con_params` so sweeping port radii triggers ZERO XLA recompile.

Tip: set `export JAX_COMPILATION_CACHE_DIR=~/.cache/jax_xla` before running to persist
the one-time (~30 s) XLA compilation across Python sessions.

Usage:
    python3 examples/quickstart_desc.py --ckpt ../artifacts/checkpoints/ca_agla_v35.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# Persist XLA compilation cache across sessions if not already configured by the user.
os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/learned_regcoil_xla"))

# Allow running directly from a cloned repo without `pip install -e .`
_REPO_DIR = Path(__file__).resolve().parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

import jax
import jax.numpy as jnp

# Initialize JAX backend before importing DESC (prevents DESC from masking CUDA devices on import).
_ = jax.devices()
from desc.examples import get as desc_get

from lib.learned_regcoil import LearnedRegcoil, physical_constraint


@physical_constraint
def equatorial_port_keepout(ctx, params):
    """Zero-shot 3D cylindrical keep-out corridor in physical meters (full torus!).

    Args:
        ctx: Physical-meter geometry dictionary (`pts_all_m`, `mask_c`, `mask_sym`, `R0_m`, `a_m`, ...).
        params: JAX-traced dict `{"r_cyl_m", "z_m", "phi_rad", "radius_m"}` -> zero recompile on sweeps!

    Returns:
        (c_vec, w_vec): 1D JAX arrays where `c_vec <= 0` means strictly satisfied.
    """
    pts = ctx["pts_all_m"]  # (S, NC, P, 3) full symmetry-expanded coil points in meters
    valid = (ctx["mask_sym"][:, None] & ctx["mask_c"][None, :])[:, :, None]  # (S, NC, 1)

    cph, sph = jnp.cos(params["phi_rad"]), jnp.sin(params["phi_rad"])
    # Half-ray starting at (r_cyl_m, z_m) along radial direction (cph, sph, 0)
    origin = jnp.array([params["r_cyl_m"] * cph, params["r_cyl_m"] * sph, params["z_m"]], dtype=pts.dtype)
    axis = jnp.array([cph, sph, 0.0], dtype=pts.dtype)
    rel = pts - origin[None, None, None, :]
    proj = jnp.maximum(jnp.sum(rel * axis[None, None, None, :], axis=-1), 0.0)
    perp = rel - proj[..., None] * axis[None, None, None, :]
    dist_m = jnp.sqrt(jnp.sum(perp * perp, axis=-1) + 1e-8)
    dist_m = jnp.where(valid, dist_m, 1e6)

    # Smooth minimum distance to port cylinder (normalized violation: >0 means collision)
    d_min_m = jnp.min(dist_m)
    c_port = (params["radius_m"] - d_min_m) / jnp.maximum(params["radius_m"], 1e-3)
    return jnp.array([c_port], dtype=pts.dtype), jnp.array([1.0], dtype=pts.dtype)


def main() -> int:
    ap = argparse.ArgumentParser(description="DESC quickstart for LearnedRegcoil (CA-AGLA v3.5)")
    ap.add_argument("--ckpt", default="ca-agla-v3.5", help="Local .npz/.pkl path or pretrained alias")
    ap.add_argument("--eq", default="W7-X", help="DESC example equilibrium name (e.g. W7-X, NCSX, HSX, precise_QA)")
    ap.add_argument("--ncoils", type=int, default=5, help="Number of unique modular coils per half-period")
    ap.add_argument("--k", type=int, default=8, help="Parallel flow draws (K=1 for ~70 ms, K=16 for max hit rate)")
    args = ap.parse_args()

    init = LearnedRegcoil.from_pretrained(args.ckpt, k_select=args.k, verbose_compile=True)
    eq = desc_get(args.eq)

    # 1. Vacuum (or auto-detected finite-beta if eq has <beta>_vol > 1e-4) initialization
    reqs = (0.30, 0.70, 3.5, 0.015)  # [min_cc/a, min_cp/a, max_curv*a, max_fe]
    coilset, diag = init.init_from_desc(eq, ncoils=args.ncoils, reqs=reqs, scale_currents_to_eq=True)
    print(
        f"[{args.eq} baseline] {len(coilset)} coils/hp | topo_ok={diag['topo_ok']} | "
        f"init_ms={diag['init_ms']:.1f} | finite_beta={diag['finite_beta_active']} | "
        f"B_tgt={diag['target_B_mean_T']:.2f} T"
    )

    # 2. Zero-shot 3D maintenance-port sweep (second radius runs with ZERO XLA recompile!)
    R0 = float(eq.compute("R0")["R0"])
    a = float(eq.compute("a")["a"])
    for r_port_over_a in (0.35, 0.45):
        con_params = {
            "r_cyl_m": R0 + 0.5 * a,
            "z_m": 0.0,
            "phi_rad": 0.0,
            "radius_m": r_port_over_a * a,
        }
        cs_p, diag_p = init.init_from_desc(
            eq,
            ncoils=args.ncoils,
            reqs=reqs,
            extra_con_fn=equatorial_port_keepout,
            con_params=con_params,
            scale_currents_to_eq=True,
        )
        print(
            f"[{args.eq} + port r={r_port_over_a:.2f}a] warm={diag_p['warm_call']} | "
            f"topo_ok={diag_p['topo_ok']} | init_ms={diag_p['init_ms']:.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
