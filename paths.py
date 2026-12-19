"""Environment-aware paths for Proxima CoilStellaration-Bench runs.

Works identically on local Mac (`~/hq/depts/proxima/`) and ephemeral remote VMs
(`~/hq-worker/proxima/`), removing hardcoded `/home/noe/coilstellaration-work/` paths.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent
LIB_DIR = REPO_DIR / "lib"
DEPT_DIR = REPO_DIR.parent

ARTIFACTS_DIR = Path(os.environ.get("HQ_ARTIFACTS_DIR", DEPT_DIR / "artifacts")).expanduser()
CHECKPOINTS_DIR = ARTIFACTS_DIR / "checkpoints"
DATA_CACHE_DIR = ARTIFACTS_DIR / "data_cache"
EVAL_CACHE_DIR = ARTIFACTS_DIR / "eval_cache"
ONNX_DIR = ARTIFACTS_DIR / "onnx"
RUN_DIR = Path(os.environ["HQ_RUN_DIR"]).expanduser() if "HQ_RUN_DIR" in os.environ else (DEPT_DIR / "runs" / "local")


def ensure_lib_on_path() -> None:
    for p in (str(REPO_DIR), str(LIB_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def lib_file(name: str) -> Path:
    return LIB_DIR / name


def checkpoint(name: str) -> Path:
    candidates = [
        CHECKPOINTS_DIR / name,
        Path.home() / "coilstellaration-work" / "checkpoints" / name,
        REPO_DIR / "checkpoints" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return CHECKPOINTS_DIR / name


def data_cache(name: str) -> Path:
    candidates = [
        DATA_CACHE_DIR / name,
        Path.home() / "coilstellaration-work" / "data_cache" / name,
        REPO_DIR / "data_cache" / name,
    ]
    for c in candidates:
        if c.exists():
            return c
    return DATA_CACHE_DIR / name


def onnx_out(name: str) -> Path:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    return ONNX_DIR / name
