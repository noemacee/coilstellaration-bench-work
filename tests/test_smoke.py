"""Fast local smoke tests for Proxima repo (runs on Mac CPU before syncing to VM)."""

from __future__ import annotations

import ast
import os
import py_compile
import subprocess
import sys
import unittest
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
LIB_DIR = REPO_DIR / "lib"
EVAL_ORACLE = REPO_DIR / "eval" / "eval_oracle.py"

ACTIVE_FILES = [
    REPO_DIR / "paths.py",
    REPO_DIR / "export_fresh_lm_fixed.py",
    REPO_DIR / "export_fresh_lm_fixed_v32.py",
    REPO_DIR / "export_fresh_lm_var_v19.py",
    REPO_DIR / "train_l2o_fixed_v2.py",
    REPO_DIR / "export_l2o_fixed_v2.py",
    REPO_DIR / "train_v23_distill.py",
    REPO_DIR / "train_var_v9_distill.py",
    REPO_DIR / "gen_lm_teacher_var_v2.py",
    REPO_DIR / "export_var_v9_nn.py",
    EVAL_ORACLE,
    REPO_DIR / "eval" / "gpu_probe.py",
]


class TestProximaSmoke(unittest.TestCase):
    def test_oracle_exists_and_cli_help(self) -> None:
        self.assertTrue(EVAL_ORACLE.is_file(), "eval/eval_oracle.py is missing")
        proc = subprocess.run(
            [sys.executable, str(EVAL_ORACLE), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"eval_oracle --help failed:\n{proc.stderr}")
        self.assertIn("CoilStellaration-Bench", proc.stdout)

    def test_all_active_and_lib_files_compile(self) -> None:
        targets = [p for p in ACTIVE_FILES if p.exists()]
        targets.extend(sorted(LIB_DIR.glob("*.py")))
        targets.extend(sorted((REPO_DIR / "scripts").glob("*.py")))
        self.assertGreater(len(targets), 10)
        for path in targets:
            with self.subTest(file=str(path.relative_to(REPO_DIR))):
                py_compile.compile(str(path), doraise=True)

    def test_no_missing_local_helper_imports(self) -> None:
        available = {p.stem for p in REPO_DIR.glob("*.py")} | {p.stem for p in LIB_DIR.glob("*.py")}
        import importlib.util

        stdlib = set(getattr(sys, "stdlib_module_names", set())) | {"__future__", "builtins"}
        external_allowed = stdlib | {
            "jax", "jax2onnx", "numpy", "onnx",
            "onnxruntime", "optax", "scipy", "coilstellaration", "leaderboard", "yaml", "desc",
        }
        missing = []
        for path in ACTIVE_FILES:
            if not path.exists():
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                mods = []
                if isinstance(node, ast.ImportFrom) and node.module:
                    mods.append(node.module.split(".")[0])
                elif isinstance(node, ast.Import):
                    mods.extend(a.name.split(".")[0] for a in node.names)
                for m in mods:
                    if m in available or m in external_allowed:
                        continue
                    if importlib.util.find_spec(m) is not None:
                        continue
                    missing.append((path.name, m))
        self.assertEqual(missing, [], f"Unresolved local imports: {missing}")

    def test_optional_onnx_contract_smoke(self) -> None:
        onnx_env = os.environ.get("PROXIMA_SMOKE_ONNX", "")
        if not onnx_env:
            return
        proc = subprocess.run(
            [sys.executable, str(EVAL_ORACLE), onnx_env, "--contract-only"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, f"ONNX contract check failed:\n{proc.stdout}\n{proc.stderr}")


if __name__ == "__main__":
    unittest.main()
