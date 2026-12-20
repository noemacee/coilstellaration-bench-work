# CoilStellaration-Bench Hybrid Solvers

Code for exporting hybrid neural warm-start + unrolled physics solvers to standalone pure-FP32 ONNX models for Proxima Fusion's [CoilStellaration-Bench](https://huggingface.co/spaces/proxima-fusion/coilstellaration-bench).

Given a stellarator plasma boundary (`SurfaceRZFourier`) and four normalized engineering requirements—minimum coil-to-coil spacing, minimum coil-to-plasma clearance, maximum coil curvature, and maximum normal magnetic field error—each exported ONNX model outputs a symmetric filament coilset (`coil_x_n`, `coil_y_n`, `coil_z_n`, `currents`) in a single CPU forward pass under the 50 MiB size cap.

## Published ONNX Models

All checkpoints are pure FP32 ONNX graphs validated with `eval/eval_oracle.py` on a single dedicated CPU core (`OMP_NUM_THREADS=1`, zero failed cases, zero ONNX contract errors):

| Model (Hugging Face) | Tracks | Evaluated Split | Strict Pass | Tight Strict | Mean Score | 1-Core CPU Time | Size / Params |
|---|---|---|---:|---:|---:|---:|---:|
| [coilstellaration-hybrid-lm-universal](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-universal) | `fixed_shape,variable_shape` | `var n=750` | **98.53%** (739/750) | **96.0%** | 0.9982 | 671 ms | 44.8 MiB / 4.92M |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 261 ms | |
| [coilstellaration-hybrid-lm-universal-fast](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-universal-fast) | `fixed_shape,variable_shape` | `var n=750` | **97.73%** (733/750) | **94.4%** | 0.9973 | 562 ms | 43.3 MiB / 4.93M |
| | | `var n=300` | **99.00%** (297/300) | **97.0%** | 0.9969 | 429 ms | |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 248 ms | |
| [coilstellaration-hybrid-lm-fixed](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-fixed) | `fixed_shape` | `fix n=2771` (full) | **98.63%** (2733/2771) | **96.8%** | 0.9974 | 279 ms | 19.5 MiB / 3.68M |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 208 ms | |

*Timing note: single-core timings above were measured on an isolated CPU core via `eval/eval_oracle.py`; absolute wall-clock numbers vary slightly with host CPU generation.*

## How It Works

Direct neural regression runs in under a millisecond, but rarely clears all four constraints simultaneously on tight equilibria. Running a cold-start optimizer from scratch solves the physics accurately, but is slow on a single CPU thread. Compiling both into one ONNX graph bridges the gap:

1. **Equivariant neural warm-start (`train_universal_warmstart.py`, `train_fixed_warmstart.py`):** A lightweight coil-token network predicts initial order-7 Fourier coil shapes and currents from the normalized plasma boundary and target requirements. Warm-start weights are distilled strictly on the `train` split using solver-generated teachers (`generate_teachers.py`) and differentiable physics losses.
2. **Staged unrolled Levenberg-Marquardt / AL-LM (`export_universal_solver.py`, `export_fixed_solver.py`):** Starting from the neural prediction (or an automatic geometric offset seed when a quick 16x16 check flags a trapped seed), the graph runs staged Biot-Savart normal-field evaluation and exact geometric barriers (bidirectional segment-projected coil-coil spacing, continuous surface-projected coil-plasma clearance, dense curvature with an anti-cusp guard, and tangential arclength regularization). Hard tail cases escalate to a feasibility-centered augmented Lagrangian LM stage.
3. **1-core CPU ONNX engineering:** To stay fast on `OMP_NUM_THREADS=1` while fitting well under 50 MiB, the exported graphs use a DESC-aligned half-period checkerboard grid (`40x21 + 40x20`, `P_bs=64`), 3-tier dynamic active-row Biot-Savart Jacobians exploiting `SO(3)` stellarator symmetry, Jacobi-equilibrated recursive Cholesky solves, Shamanskii chord reuse, clip-safe geodesic acceleration, compact 2-matrix surface tables, and fast early exits when constraints are already met.

## Repository Layout

- `export_universal_solver.py` — exports the unified `fixed_shape,variable_shape` hybrid ONNX solver (4-bucket dynamic dispatch over field periods and coil counts)
- `export_fixed_solver.py` — exports the compact `fixed_shape` (`nfp=3, n_coils=5`) hybrid ONNX solver
- `generate_teachers.py` — generates solver-certified training targets from the `train` split
- `train_universal_warmstart.py` — trains and distills the variable-shape neural warm-start network
- `train_fixed_warmstart.py` — trains and distills the fixed-shape neural warm-start network
- `eval/eval_oracle.py` — ONNX contract checker and single-core CPU evaluator wrapping upstream `coilstellaration` scoring
- `eval/gpu_probe.py` — GPU JAX/vmap diagnostic harness for rapid physics ablations
- `paths.py` — workspace/artifact path resolver (keeps `.onnx`, `.pkl`, and `.npz` artifacts out of Git)
- `lib/` — shared physics residuals, basis builders, and model architectures
- `scripts/` — dataset cache preparation utilities
- `tests/` — local compile, import, and CLI smoke tests
- `legacy/` — archived earlier iterations kept for history

## Usage

Run the local smoke suite (no GPU or dataset download required):

```bash
python3 -m unittest discover -s tests -v
```

Export an ONNX checkpoint (requires JAX, `jax2onnx`, and a warm-start checkpoint under `HQ_ARTIFACTS_DIR/checkpoints/`):

```bash
python3 export_universal_solver.py
python3 export_fixed_solver.py
```

Validate contract compliance and benchmark an ONNX file on 1 CPU core:

```bash
python3 eval/eval_oracle.py path/to/model.onnx --track variable_shape --split eval --n 20 --cpus 1
python3 eval/eval_oracle.py path/to/model.onnx --track fixed_shape --split eval --n 0 --cpus 1
```
