#!/usr/bin/env python3
"""Convert legacy `.pkl` checkpoints into safe, RCE-free `.npz` (`allow_pickle=False`) archives.

Asserts bit-exact `0.0` FP32/metadata parity on reload with `np.load(..., allow_pickle=False)`
and prints SHA256 hashes suitable for Hugging Face model cards.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from lib.agla_infer import load_checkpoint, save_safe_checkpoint


def _assert_tree_equal(a: Any, b: Any, path: str = "root") -> float:
    max_diff = 0.0
    if isinstance(a, np.ndarray):
        if not isinstance(b, np.ndarray):
            raise AssertionError(f"{path}: expected ndarray, got {type(b)}")
        if a.shape != b.shape or a.dtype != b.dtype:
            raise AssertionError(f"{path}: shape/dtype mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}")
        if a.size > 0:
            diff = float(np.max(np.abs(a.astype(np.float64) - b.astype(np.float64)))) if np.issubdtype(a.dtype, np.number) else (0.0 if np.array_equal(a, b) else 1.0)
            max_diff = max(max_diff, diff)
        return max_diff
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            raise AssertionError(f"{path}: key mismatch {set(a.keys()) ^ set(b.keys())}")
        for k in a:
            max_diff = max(max_diff, _assert_tree_equal(a[k], b[k], f"{path}.{k}"))
        return max_diff
    if isinstance(a, (list, tuple)):
        if type(a) is not type(b) or len(a) != len(b):
            raise AssertionError(f"{path}: sequence mismatch {type(a)}({len(a)}) vs {type(b)}({len(b)})")
        for i, (xa, xb) in enumerate(zip(a, b)):
            max_diff = max(max_diff, _assert_tree_equal(xa, xb, f"{path}[{i}]"))
        return max_diff
    if a != b:
        raise AssertionError(f"{path}: scalar mismatch {a!r} vs {b!r}")
    return max_diff


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert .pkl checkpoint(s) to safe allow_pickle=False .npz format.")
    ap.add_argument("inputs", nargs="+", help="Input .pkl checkpoint path(s)")
    ap.add_argument("--out", default="", help="Optional explicit output .npz path (single input only)")
    args = ap.parse_args()

    if args.out and len(args.inputs) != 1:
        raise SystemExit("--out can only be used with a single input checkpoint.")

    for src_s in args.inputs:
        src = Path(src_s)
        dst = Path(args.out) if args.out else src.with_suffix(".npz")
        raw = load_checkpoint(src)
        info = save_safe_checkpoint(raw, dst)
        reloaded = load_checkpoint(dst)
        diff = _assert_tree_equal(raw, reloaded)
        if diff != 0.0:
            raise AssertionError(f"Non-zero roundtrip diff {diff} for {dst}")
        print(
            f"[OK] {src.name} -> {dst.name} | {info['size_bytes'] / (1024**2):.2f} MiB | "
            f"{info['n_arrays']} arrays | max_diff={diff:.1e} | sha256={info['sha256']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
