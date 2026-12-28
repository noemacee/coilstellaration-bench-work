# Learned REGCOIL (`CA-AGLA v3.5`) & `CoilStellaration-Bench` Solvers

A drop-in neural coilset initializer for arbitrary stellarator plasma boundaries in **DESC** and **SIMSOPT** — generalizing zero-shot across unseen plasma geometries (`Geometry-OOD`), arbitrary `(nfp, ncoils)` topologies, finite-$\beta$ virtual-casing equilibria, and unseen differentiable engineering constraints (`Constraint-OOD`) — alongside our published pure-FP32 ONNX hybrid solvers for Proxima Fusion's [CoilStellaration-Bench](https://huggingface.co/spaces/proxima-fusion/coilstellaration-bench).

---

## Quickstart (`LearnedRegcoil` — DESC & SIMSOPT)

```bash
pip install -e .                  # core (numpy, scipy, jax)
pip install -e ".[desc,hub]"      # + DESC adapter & Hugging Face Hub auto-download
pip install -e ".[simsopt]"       # + SIMSOPT adapter
```

> **XLA cache tip:** Set `export JAX_COMPILATION_CACHE_DIR=~/.cache/learned_regcoil_xla` once so the ~30 s first-run XLA compile is reused across sessions (`warm` inference is `70 ms` at `K=1` or `~0.56 s` at `K=16` on GPU).

```python
import jax, jax.numpy as jnp
jax.devices()  # initialize CUDA before importing DESC (otherwise DESC masks GPUs by default)
from desc.examples import get as desc_get
from lib.learned_regcoil import LearnedRegcoil, physical_constraint

# 1. Load safe pickle-free .npz checkpoint (auto-detects CA-AGLA v3.5 vs AGLA-Flow v2.5)
init = LearnedRegcoil.from_pretrained("ca-agla-v3.5")   # or LearnedRegcoil("path/to/ca_agla_v35.npz")

# 2. Drop-in DESC initialization (auto-scales currents to physical Amperes; auto-detects finite-beta!)
eq = desc_get("W7-X")
coilset, diag = init.init_from_desc(eq, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015))

# 3. Zero-shot custom engineering constraint in physical meters (ZERO recompile across sweeps!)
@physical_constraint
def max_outer_radius(ctx, params):
    r_m = jnp.sqrt(ctx["pts_all_m"][..., 0] ** 2 + ctx["pts_all_m"][..., 1] ** 2 + 1e-8)
    valid = (ctx["mask_sym"][:, None] & ctx["mask_c"][None, :])[:, :, None]
    r_max = jnp.max(jnp.where(valid, r_m, 0.0))
    return jnp.array([r_max / params["r_cap_m"] - 1.0]), jnp.array([1.0])

coilset_c, diag_c = init.init_from_desc(
    eq, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015),
    extra_con_fn=max_outer_radius, con_params={"r_cap_m": 7.2},
)
```

For SIMSOPT, use `init.init_from_simsopt(surface, ncoils=4, reqs=...)` -> `((coils, base_curves, base_currents), diag)`. Full runnable examples live in [`examples/quickstart_desc.py`](examples/quickstart_desc.py) and [`examples/quickstart_simsopt.py`](examples/quickstart_simsopt.py).

---

## Headline Results (`CA-AGLA v3.5`)

Full evaluation tables, ablations, external SIMSOPT verification, and free-boundary `VMEC++` + 150-transit Poincaré proofs are in [`docs/CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md) and [`docs/CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md).

### 1. Zero-Shot `Constraint-OOD-Bench v1.0` (`N = 66`, 6 Unseen Constraint Axes, 0-Slack, 8/8 Gates)

Trained strictly on synthetic allowed auxiliary constraints (`ALLOWED_TRAIN_AUX_CONSTRAINTS`); **zero training exposure** to CAD keep-out ports/divertor ducts, LHA-2023 HTS EM load, ReBCO tape centroid strain, PCA planarity, or real DESC finite-$\beta$ equilibria. All pass/fail grades run in exact `float64` DESC `LinearGrid(80, 80)`:

| Method | BS Deriv Calls | Wall ms | `cad` (12) | `hts_em` (11) | `rebco` (12) | `planar` (12) | `comp` (14) | `fb` (5) | **ALL `comb_strict`** | **`comb_score`** | **8/8 Gates** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `circular_offset` (Analytic) | 0 | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.000 | 100.0% |
| `regcoil_sweep` (Classical REGCOIL) | 0 | 1,563 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.012 | 97.0% |
| `agla_flow_v25` (Vacuum Learned) | 2 | 18 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.337 | 97.0% |
| `stage1_arm_c2_f32` (`K=1, M=24` CG-GN) | 216 | 251 | 25.0% | 9.1% | 16.7% | 0.0% | 7.1% | 20.0% | **12.1%** *(8/66)* | 0.577 | 89.4% |
| `stage1_arm_c2_f32_k16` (`K=16, M=24` CG-GN) | 3,456 | 2,756 | 41.7% | 18.2% | 33.3% | 25.0% | 14.3% | 40.0% | **27.3%** *(18/66)* | 0.802 | 98.5% |
| `CA-AGLA v3.3 K=16` (`M=24`, legacy S1) | 384 | 572 | 50.0% | 9.1% | 50.0% | 41.7% | 21.4% | 20.0% | **33.3%** *(22/66)* | 0.878 | 100.0% |
| **`CA-AGLA v3.5 K=1` (`M=24`, Zero-Shot)** | **24** | **70.1** | 50.0% | 36.4% | **66.7%** | 58.3% | 42.9% | **80.0%** | **53.0%** *(35/66)* | 0.921 | **100.0%** |
| **`CA-AGLA v3.5 K=16` (`M=24`, Zero-Shot)** | 384 | 559 | **58.3%** | **45.5%** | 58.3% | **58.3%** | **50.0%** | **80.0%** | **56.1%** *(37/66)* | **0.939** | **100.0%** |

- **Constrained Handoff (`+40` JAX CG-GN, `918 ms` total):** **`66.7%` (`44/66`, `14.7×` REGCOIL `4.5%`)**, including **`60.0% -> 50.0%`** on the `n=10` disjoint `ref`-witnessed tasks.
- **External `SIMSOPT` L-BFGS-B (`n=12`):** `CA-AGLA v3.5` hits **`66.7%` (`8/12`, score `0.933`) at `iter_0`** before SIMSOPT runs a single iteration (vs. `REGCOIL it400 = 41.7%`).
- **Free-Boundary Physics (`4` doubly-OOD unseen-QUASR Step-0 winners):** **`4/4` (`100%`)** achieve `5/5` 150-transit true-axis Poincaré confinement (`fe_free = 0.0019–0.0117`; `2/4` `VMEC++` converged).

### 2. Frozen `Geometry-OOD v1.1` (Arbitrary `(M, N, nfp, nc)`, Zero Regression)

| Benchmark | Classical REGCOIL | `AGLA-Flow v2.5` (Vacuum) | `CA-AGLA v3.3` | **`CA-AGLA v3.5` (Unified)** |
|---|---:|---:|---:|---:|
| **`ID-60 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.000` / `0.300` (`0.819`) | `0.200` / `0.633` (`0.945`) | `0.283` / `0.650` (`0.915`) | **`0.450` / `0.667`** (**`0.953`**, 100% 7g) |
| **`OOD-64 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.000` / `0.359` (`0.772`) | `0.172` / **`0.703`** (`0.954`) | `0.172` / `0.484` (`0.926`) | **`0.344`** / `0.609` (`0.920`, `Lk/SI 100%`) |
| **`Holdout-30`** valid shapes / `cov@0.50a` | — | `28/30` / `0.380` | `28/30` / **`0.464`** | **`29/30`** / `0.360` |
| **`DESC-1000`** (6 killers, real `DESC ESS` mean / strict) | `0.290` (`0/6`) | `0.701` (`1/6`) | `0.447` (`0/6`) | **`0.710`** (**`2/6`**, `6/6 Lk`, `2.45×` REGCOIL) |

---

## How `CA-AGLA v3.5` Works

1. **Resolution-Agnostic 3D Surface Cloud Input:** Evaluates any plasma boundary `(M, N, nfp, nc)` directly on a 3D half-period surface point cloud `(xyz/R0, n_hat, local_geom)` with zero `(5, 9)` Fourier truncation.
2. **Stage-1 Multi-Modal Flow Prior + Bore Projection:** A 3-NFE shared-encoder Rectified Flow prior (`AGLA-Flow v2.5`) generates diverse coilsets in a local $SO(2)_z$-equivariant coil frame, followed by a dead-zone inboard-bore projection ($\Pi_{\text{bore}}$) for compact / thick-blanket reactors.
3. **Stage-2 Constraint-Agnostic Neural-Secant Operator (`M = 24`):** Blind to constraint identities (verified `0.0` bit-exact invariance to `reqs[0..2]`). At each step it receives only universal primal-dual signals: the Biot–Savart normal-field VJP, the PHR Augmented-Lagrangian constraint VJP preconditioned by a per-DOF unit-normalized diagonal curvature EMA (`p_con_v35_diag`), conflict geometry, and recurrent memory, trained with Exact-$L_1$ Huber supervision on synthetic auxiliary constraints only.
4. **Exact 6-Gate Topological Guard (`< 2 ms` CPU):** Lazily verifies Gauss linking (`|Lk(coil, axis)| == 1`, `Lk(c_i, c_j) == 0`), coils strictly outside plasma, zero self-intersection, anti-cusp speed ratio, and current balance before returning coils to DESC or SIMSOPT.

---

## Safe Checkpoints & Frozen Benchmarks (Pickle-Free `.npz`)

All release checkpoints are serialized as uncompressed, RCE-free `.npz` archives (`allow_pickle=False` + UTF-8 JSON pytree schema, verified `0.0e+00` bit-exact FP32 parity against training `.pkl` files via [`scripts/convert_ckpt_to_npz.py`](scripts/convert_ckpt_to_npz.py)). Binaries are never committed to Git.

| Artifact | Size | Mode | SHA256 |
|---|---:|---|---|
| `ca_agla_v35.npz` | 154.1 MiB | `constraint` (unified default) | `89caa57387aee4f0f0b9a56e48a5c9f38a985cfc4528406e5eb36748f55180e8` |
| `agla_flow_v25.npz` | 146.0 MiB | `agla` (fast 1-core CPU vacuum) | `21ab715a67395d6bc201f36b3970957c36ebe9273b809ace5230742a9b9ac321` |
| `constraint_ood_suite_v1.npz` | 1.6 MiB | Frozen `N=66` benchmark suite | `56dd154f1edb9471fa838af9df2799c34a59fa71625f64534227fe508961a018` |

---

## Honest Limits & Operating Contract

- **Stellarator symmetry (`sym=True`):** Currently required (`1 <= nfp <= 12`, `2 <= ncoils <= 16`). Non-stellarator-symmetric (`sym=False`) surfaces raise a clear `ValueError`.
- **Cold XLA compile:** First call for a new `(K, nc_pad, extra_con_fn)` shape compiles in ~25–35 s; always pass sweep parameters via `con_params` (not Python closures) and set `JAX_COMPILATION_CACHE_DIR`.
- **Hit rate vs. basin spread:** `v3.5`'s distilled 3-NFE Stage-1 dramatically lifts Step-0 hit rate (`Pass@1 45.3%`, `Pass@16 83.3%`, `DESC-1000 0.710`) while narrowing inter-sample Chamfer spread compared to `v3.3`'s 6-Heun prior (`0.080 a` vs `0.522 a`); increase `temp_z0` (`1.3–1.5`) when exploring wider basins.
- **Vacuum `OOD-64 s40`:** For pure vacuum workloads where sub-100 ms 1-core CPU speed or peak `OOD-64 s40` (`0.703` vs `0.609`) matters most, load `agla_flow_v25.npz` (`mode="agla"`).

---

## Published `CoilStellaration-Bench` ONNX Hybrid Solvers

For the official `CoilStellaration-Bench` CPU leaderboard (fixed `(5, 9)` boundary input, `< 50 MiB` standalone pure-FP32 ONNX graph, `OMP_NUM_THREADS=1`), our published hybrid neural warm-start + unrolled LM checkpoints remain frozen on Hugging Face and validated via `eval/eval_oracle.py`:

| Model (Hugging Face) | Tracks | Evaluated Split | Strict Pass | Tight Strict | Mean Score | 1-Core CPU Time | Size / Params |
|---|---|---|---:|---:|---:|---:|---:|
| [coilstellaration-hybrid-lm-universal](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-universal) | `fixed_shape,variable_shape` | `var n=750` | **98.53%** (739/750) | **96.0%** | 0.9982 | 671 ms | 44.8 MiB / 4.92M |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 261 ms | |
| [coilstellaration-hybrid-lm-universal-fast](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-universal-fast) | `fixed_shape,variable_shape` | `var n=750` | **97.73%** (733/750) | **94.4%** | 0.9973 | 562 ms | 43.3 MiB / 4.93M |
| | | `var n=300` | **99.00%** (297/300) | **97.0%** | 0.9969 | 429 ms | |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 248 ms | |
| [coilstellaration-hybrid-lm-fixed](https://huggingface.co/noemacee/coilstellaration-hybrid-lm-fixed) | `fixed_shape` | `fix n=2771` (full) | **98.63%** (2733/2771) | **96.8%** | 0.9974 | 279 ms | 19.5 MiB / 3.68M |
| | | `fix n=60` | **100.0%** (60/60) | **100.0%** | 1.0000 | 208 ms | |

---

## Repository Layout & Verification

- `lib/learned_regcoil.py` — drop-in `LearnedRegcoil` API (native DESC & SIMSOPT adapters, `@physical_constraint`, 6-gate topology guard)
- `lib/agla_infer.py` — side-effect-free inference factory & pickle-free `.npz` checkpoint serialization
- `lib/ca_agla.py`, `lib/amp_flow.py`, `lib/surface_cloud_fm.py` — `CA-AGLA v3.5` & `AGLA-Flow v2.5` core models and physics engines
- `eval/constraint_ood_bench.py`, `eval/research_bench.py`, `eval/eval_oracle.py` — frozen `Constraint-OOD v1.0`, `Geometry-OOD v1.1`, and official ONNX oracle evaluators
- `examples/` — copy-paste DESC & SIMSOPT quickstarts
- `docs/` — full technical reports ([`CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md), [`CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md))
- `scripts/` — training, evaluation, and checkpoint conversion drivers (`convert_ckpt_to_npz.py`, `train_ca_agla.py`, `build_and_eval_constraint_ood_bench.py`)
- `export_universal_solver.py`, `export_fixed_solver.py`, `train_*_warmstart.py` — ONNX hybrid solver training & export pipeline
- `tests/` — unit tests (API, safe `.npz`, DESC/SIMSOPT adapters, zero-leakage invariance, physical gates)

```bash
# Local unit tests (no GPU or dataset download required)
python3 -m unittest discover -s tests -v

# Convert a legacy .pkl checkpoint to safe .npz with bit-exact verification
python3 scripts/convert_ckpt_to_npz.py path/to/ca_agla_v35.pkl

# Validate a CoilStellaration-Bench ONNX submission on 1 CPU core
python3 eval/eval_oracle.py path/to/model.onnx --track variable_shape --split eval --n 20 --cpus 1
```
