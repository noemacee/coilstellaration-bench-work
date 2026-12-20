# CoilStellaration-Bench Solvers

Hybrid equivariant neural warm-starts and unrolled physics/geometry solvers for Proxima Fusion's [CoilStellaration-Bench](https://huggingface.co/datasets/proxima-fusion/coilstellaration), compiled directly into standalone pure-FP32 ONNX graphs.

The benchmark asks for single-forward-pass 3D stellarator coilset synthesis satisfying magnetic-field accuracy (`field_error`) and strict engineering constraints (`coil_to_coil`, `coil_to_plasma`, curvature, arclength) under a `50 MiB` ONNX cap and single-core CPU ONNX Runtime latency scoring.

Public ONNX checkpoints: [huggingface.co/noemacee](https://huggingface.co/noemacee).

## Approach

Pure neural predictors hit fast inference (~1 ms) but struggle to satisfy all geometric and magnetic-field constraints simultaneously—especially on tight variable-shape equilibria. Pure numerical optimization solves the physics accurately but is too slow from cold starts.

The solver combines both inside a single exported ONNX graph:

1. **Equivariant neural warm-start:** A coil-token network (`train_v23_distill.py`, `train_var_v9_distill.py`) predicts an initial Fourier filament parameterization from target plasma surface Fourier modes and constraint bounds.
2. **Unrolled constrained Levenberg-Marquardt / AL-LM:** Starting from the neural seed, the graph runs staged differentiable Biot-Savart magnetic field evaluation and exact barrier residuals (coil-to-coil spacing, coil-to-plasma clearance, curvature, arclength) using damped LM / augmented Lagrangian updates (`export_fresh_lm_fixed.py`, `export_fresh_lm_var_v19.py`).
3. **Single-core CPU latency engineering:** Active-row Top-K compression, BLAS-3/SO(3) Biot-Savart formulation, chord/Gauss-Newton reuse, and fast Stage-0 early-exit feasibility checks keep median 1-core ONNX Runtime latency well below 1 s while remaining pure FP32 and under 50 MiB.

## Verified Results (`main`, 1-Core CPU ONNX Runtime)

Evaluated with `eval/eval_oracle.py` (`OMP_NUM_THREADS=1`, zero failed cases, zero ONNX contract errors):

| Track | Exporter (`main`) | Split | Strict Pass | Tight Strict | Mean Score | 1-Core CPU Time | ONNX Size |
|---|---|---|---:|---:|---:|---:|---:|
| `variable_shape` + `fixed_shape` | `export_fresh_lm_var_v19.py` | `var n=300` | **99.0%** (297/300) | **97.0%** | 0.9969 | 429 ms | 43.3 MiB |
| `variable_shape` + `fixed_shape` | `export_fresh_lm_var_v19.py` | `var n=750` | **97.7%** (733/750) | **94.4%** | 0.9973 | 562 ms | 43.3 MiB |
| `variable_shape` + `fixed_shape` | `export_fresh_lm_var_v19.py` | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 248 ms | 43.3 MiB |
| `fixed_shape` specialist | `export_fresh_lm_fixed.py` | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 95.5 ms | 23.1 MiB |
| `fixed_shape` specialist | `export_fresh_lm_fixed.py` | `fix n=2771` (full) | **94.6%** (2622/2771) | **95.5%** | 0.9855 | 161 ms | 23.1 MiB |

## Repository Layout

- `export_fresh_lm_fixed.py` — `fixed_shape` hybrid neural + unrolled LM ONNX exporter
- `export_fresh_lm_var_v19.py` — unified `fixed_shape,variable_shape` hybrid ONNX exporter
- `train_v23_distill.py`, `train_var_v9_distill.py`, `gen_lm_teacher_var_v2.py` — teacher generation and warm-start distillation
- `eval/eval_oracle.py` — contract validation and single-core CPU ONNX Runtime evaluator
- `lib/` — physics losses, local evaluation helpers, and solver components
- `scripts/` — dataset cache preparation utilities
- `tests/` — fast local compile/import/CLI smoke tests
- `legacy/` — earlier solver iterations kept for reference

## Quick Checks

```bash
# Local smoke tests (syntax, imports, evaluator CLI)
python3 -m unittest discover -s tests -v

# Evaluate an exported ONNX checkpoint on 1 CPU core
python3 eval/eval_oracle.py path/to/model.onnx --track variable_shape --split eval --n 20 --cpus 1
```
