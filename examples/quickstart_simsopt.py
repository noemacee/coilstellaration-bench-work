#!/usr/bin/env python3
"""Minimal SIMSOPT quickstart for LearnedRegcoil (CA-AGLA v3.5).

Builds an arbitrary `simsopt.geo.SurfaceRZFourier`, initializes modular coils with
`LearnedRegcoil.init_from_simsopt`, and evaluates native `BiotSavart` + `SquaredFlux`.

Usage:
    python3 examples/quickstart_simsopt.py --ckpt ../artifacts/checkpoints/ca_agla_v35.npz
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_COMPILATION_CACHE_DIR", os.path.expanduser("~/.cache/learned_regcoil_xla"))

# Allow running directly from a cloned repo without `pip install -e .`
_REPO_DIR = Path(__file__).resolve().parent.parent
if str(_REPO_DIR) not in sys.path:
    sys.path.insert(0, str(_REPO_DIR))

import numpy as np
from simsopt.field import BiotSavart
from simsopt.geo import SurfaceRZFourier
from simsopt.objectives import SquaredFlux

from lib.learned_regcoil import LearnedRegcoil


def make_example_qa_surface(nfp: int = 2) -> SurfaceRZFourier:
    """Create a simple rotating-ellipse QA-like stellarator boundary in SIMSOPT."""
    nphi, ntheta = 32, 32
    s = SurfaceRZFourier(
        nfp=nfp,
        stellsym=True,
        mpol=2,
        ntor=2,
        quadpoints_phi=np.linspace(0.0, 0.5 / nfp, nphi, endpoint=False),
        quadpoints_theta=np.linspace(0.0, 1.0, ntheta, endpoint=False),
    )
    s.set_rc(0, 0, 1.0)
    s.set_rc(1, 0, 0.16)
    s.set_zs(1, 0, 0.16)
    s.set_rc(1, 1, 0.04)
    s.set_zs(1, 1, -0.04)
    return s


def main() -> int:
    ap = argparse.ArgumentParser(description="SIMSOPT quickstart for LearnedRegcoil (CA-AGLA v3.5)")
    ap.add_argument("--ckpt", default="ca-agla-v3.5", help="Local .npz/.pkl path or pretrained alias")
    ap.add_argument("--ncoils", type=int, default=4, help="Unique modular coils per half-period")
    ap.add_argument("--k", type=int, default=8, help="Parallel flow draws (K=1..16)")
    args = ap.parse_args()

    init = LearnedRegcoil.from_pretrained(args.ckpt, k_select=args.k, verbose_compile=True)
    surface = make_example_qa_surface(nfp=2)

    (coils, base_curves, base_currents), diag = init.init_from_simsopt(
        surface,
        ncoils=args.ncoils,
        reqs=(0.35, 0.70, 3.5, 0.015),
        quadpoints=64,
        fix_first_current=True,
    )

    bs = BiotSavart(coils)
    bs.set_points(surface.gamma().reshape((-1, 3)))
    jf = SquaredFlux(surface, bs, definition="normalized")
    print(
        f"[SIMSOPT init] {len(base_curves)} unique ({len(coils)} full-torus) coils | "
        f"topo_ok={diag['topo_ok']} | init_ms={diag['init_ms']:.1f} | "
        f"SquaredFlux={float(jf.J()):.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
