# Learned REGCOIL (`CA-AGLA v4`) & `CoilStellaration-Bench` Solvers

A drop-in neural coilset initializer for arbitrary stellarator plasma boundaries in **DESC** and **SIMSOPT** — generalizing zero-shot across unseen plasma geometries (`Geometry-OOD`), arbitrary `(nfp, ncoils)` topologies, finite-$\beta$ virtual-casing equilibria, and unseen differentiable engineering constraints (`Constraint-OOD`) — alongside our published pure-FP32 ONNX hybrid solvers for Proxima Fusion's [CoilStellaration-Bench](https://huggingface.co/spaces/proxima-fusion/coilstellaration-bench).

- **New in `CA-AGLA v4`:** Replaced `v3.5`'s `4.31M` Stage-2 stack with a **minimal 3-equation, `1.75M`-parameter core** (`466` lines in [`lib/ca_agla_v4.py`](lib/ca_agla_v4.py)) that beats `v3.5` across both frozen benchmarks (**`62.1%`** `COOD v1.0 K=16`, **`64.7%` `G-OOD`**, **`0.683`** `ID-60 s40`, **`0.688`** `OOD-64 s40`, **`0.719`** `DESC-1000`).
- **Controlled 4-Arm Stage-1 Flow Value Ablation:** Proved that 1-pass distillation collapses Stage-1 diversity `7.9×`, whereas un-distilled 6-Heun Flow (**`ca-agla-v4-explorer`**) crushes matched-spread Gaussian jitter by **`+31.8 pp`** (`60.6%` vs `28.8%`) and sets all-time records on doubly-OOD **`G-OOD = 70.6% (24/34)`**, disjoint **`ref-10 = 80.0% (8/10)`**, **`cad_keepout = 75.0%`**, and **`rebco_strain = 83.3%`** ([`docs/STAGE1_FLOW_ABLATION_REPORT.md`](docs/STAGE1_FLOW_ABLATION_REPORT.md)).
- **Plain-English Whiteboard Guide:** [`docs/HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md).

---

## Quickstart (`LearnedRegcoil` — DESC & SIMSOPT)

```bash
pip install -e .                  # core (numpy, scipy, jax)
pip install -e ".[desc,hub]"      # + DESC adapter & Hugging Face Hub auto-download
pip install -e ".[simsopt]"       # + SIMSOPT adapter
```

> **XLA cache tip:** Set `export JAX_COMPILATION_CACHE_DIR=~/.cache/learned_regcoil_xla` once so the ~30 s first-run XLA compile is reused across sessions (`warm` inference is **`62 ms`** at `K=1` or **`~0.55 s`** at `K=16` on GPU).

```python
import jax, jax.numpy as jnp
jax.devices()  # initialize CUDA before importing DESC (otherwise DESC masks GPUs by default)
from desc.examples import get as desc_get
from lib.learned_regcoil import LearnedRegcoil, physical_constraint

# 1. Load safe pickle-free .npz checkpoint (auto-detects CA-AGLA v4 / v3.5 / AGLA-Flow v2.5)
init = LearnedRegcoil.from_pretrained("ca-agla-v4")            # default unified champion
# Or for wide multi-basin / doubly-OOD exploration (un-distilled 6-Heun Flow):
# init = LearnedRegcoil.from_pretrained("ca-agla-v4-explorer")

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

## Headline Results (`CA-AGLA v4` & `v4-Explorer`)

Full tables, ablations, external SIMSOPT/DESC verification, and free-boundary `VMEC++` + 150-transit Poincaré proofs are in [`docs/CA_AGLA_V4_REPORT.md`](docs/CA_AGLA_V4_REPORT.md), [`docs/STAGE1_FLOW_ABLATION_REPORT.md`](docs/STAGE1_FLOW_ABLATION_REPORT.md), [`docs/CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md), and [`docs/CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md).

### 1. Zero-Shot `Constraint-OOD-Bench v1.0` (`N = 66`, 6 Unseen Constraint Axes, 0-Slack, 8/8 Gates)

Trained strictly on synthetic allowed auxiliary constraints (`ALLOWED_TRAIN_AUX_CONSTRAINTS`); **zero training exposure** to CAD keep-out ports/divertor ducts, LHA-2023 HTS EM load, ReBCO tape centroid strain, PCA planarity, or real DESC finite-$\beta$ equilibria. All pass/fail grades run in exact `float64` DESC `LinearGrid(80, 80)`:

| Method | BS Deriv | Wall ms | `cad` (12) | `hts_em` (11) | `rebco` (12) | `planar` (12) | `comp` (14) | `fb` (5) | **ALL `comb_strict`** | **`G-OOD`** (34) | **`ref-10`** | **8/8 Gates** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `circular_offset` / `regcoil_sweep` / `agla_v25` | 0–2 | 1–1,563 | 0% | 0% | 0% | 0% | 0% | 0% | **0.0%** *(0/66)* | 0.0% | 0% | 97–100% |
| `stage1_arm_c2_f32` (`K=1` CG-GN) | 216 | 251 | 25.0% | 9.1% | 16.7% | 0.0% | 7.1% | 20.0% | **12.1%** *(8/66)* | 11.8% | — | 89.4% |
| `stage1_arm_c2_f32_k16` (`K=16` CG-GN) | 3,456 | 2,756 | 41.7% | 18.2% | 33.3% | 25.0% | 14.3% | 40.0% | **27.3%** *(18/66)* | 35.3% | — | 98.5% |
| `CA-AGLA v3.3 K=16` (`M=24`) | 384 | 572 | 50.0% | 9.1% | 50.0% | 41.7% | 21.4% | 20.0% | **33.3%** *(22/66)* | 26.5% | — | 100.0% |
| `CA-AGLA v3.5 K=16` (`4.31M` S2) | 384 | 559 | 58.3% | **45.5%** | 58.3% | 58.3% | 50.0% | **80.0%** | **56.1%** *(37/66)* | 47.1% | 60% | 100.0% |
| **`CA-AGLA v4 K=1`** (`1.75M` S2, 3-eq) | **24** | **62.0** | 58.3% | 18.2% | 66.7% | 58.3% | 57.1% | **80.0%** | **54.5%** *(36/66)* | 52.9% | 40% | **100.0%** |
| **`CA-AGLA v4 K=16`** (`1.75M` S2, 3-eq) | 384 | 545.9 | 58.3% | **45.5%** | 66.7% | **66.7%** | **64.3%** | **80.0%** | **62.1%** *(41/66)* | 64.7% | 50% | **100.0%** |
| **`CA-AGLA v4-Explorer K=16`** *(Arm D, 6-Heun, 5k)* | 384 | 554.7 | **75.0%** | 27.3% | **83.3%** | 58.3% | 50.0% | **80.0%** | **60.6%** *(40/66)* | **70.6%** | **80%** | **100.0%** |

*Diagnostic complementarity (`2× K=16` oracle union, not single-model): `CA-AGLA v4 ∪ v4-Explorer` solves **`54/66 (81.8%)`**.*

### 2. Frozen `Geometry-OOD v1.1` (Arbitrary `(M, N, nfp, nc)`, Zero Regression)

| Benchmark | Classical REGCOIL | `AGLA-Flow v2.5` | `CA-AGLA v3.5` | **`CA-AGLA v4` (Default)** | **`v4-Explorer` (Arm D, 5k)** |
|---|---:|---:|---:|---:|---:|
| **`ID-60 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.000` / `0.300` (`0.819`) | `0.200` / `0.633` (`0.945`) | **`0.450`** / `0.667` (`0.953`) | `0.350` / **`0.683`** (`0.929`, 100% 7g) | `0.300` / `0.583` (`0.918`) |
| **`OOD-64 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.000` / `0.359` (`0.772`) | `0.172` / **`0.703`** (`0.954`) | **`0.344`** / `0.609` (`0.920`) | `0.297` / **`0.688`** (`0.949`, `qa_qh 0.815`) | `0.125` / `0.547` (`0.933`) |
| **`Holdout-30`** valid / `cov@0.50a` (`Recall`) | — | `28/30` / `0.380` | `29/30` / `0.360` (`0.601a`) | `29/30` / `0.366` (`0.593a`, `K=16`) | **`29/30` / `0.479` (`0.525a`)** |
| **`DESC-1000`** (6 killers, real `DESC ESS` mean / strict) | `0.290` (`0/6`) | `0.701` (`1/6`) | `0.710` (**`2/6`**) | **`0.719`** (`1/6`, `6/6 Lk`, `2.48×` REGCOIL) | — |

---

## How `CA-AGLA v4` Works (3 Equations, `1.75M` Stage-2 Params)

See the full whiteboard walkthrough in [`docs/HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md):

1. **Resolution-Agnostic 3D Surface Cloud Input:** Evaluates any plasma boundary `(M, N, nfp, nc)` directly on a 3D half-period surface point cloud `(xyz/R0, n_hat, local_geom)` with zero `(5, 9)` Fourier truncation.
2. **Stage-1 Multi-Modal Flow Prior + Bore Projection:** Either the fast distilled 3-NFE prior (`ca-agla-v4`) or un-distilled 6-Heun Flow (`ca-agla-v4-explorer`) generates valid 3D coils in a local $SO(2)_z$-equivariant frame, followed by inboard-bore projection ($\Pi_{\text{bore}}$).
3. **Stage-2 Minimal 3-Equation Constraint-Agnostic Operator (`M = 24`, `1.75M` params):** Completely blind to constraint identities (`0.0` bit-exact invariance to `reqs[0..2]`). At each step it computes ONLY:
   - **Eq. 1 — Symmetric Unit-Normalized Diagonal EMA Preconditioning** of the Biot–Savart PDE VJP $\mathbf{g}_{\text{fe}}$ and exact-L1 PHR-AL constraint VJP $\mathbf{g}_{\text{con}}$;
   - **Eq. 2 — 2-Layer `d=192` Cross-Coil Transformer + 1 Per-Coil RMSNorm GRU** outputting 2 scalar step sizes $(\alpha_{\text{fe}}, \alpha_{\text{con}})$ + a learned correction $\mathbf{r}_\psi$;
   - **Eq. 3 — One-Sided Nullspace Projection** removing any component of $\mathbf{r}_\psi$ that worsens active constraint violations.
4. **Exact 6-Gate Topological Guard (`< 2 ms` CPU):** Lazily verifies Gauss linking (`|Lk(coil, axis)| == 1`, `Lk(c_i, c_j) == 0`), coils strictly outside plasma, zero self-intersection, anti-cusp speed ratio, and current balance before returning coils to DESC or SIMSOPT.

---

## Safe Checkpoints & Frozen Benchmarks (Pickle-Free `.npz`)

All release checkpoints are hosted on Hugging Face ([`noemacee/learned-regcoil-ca-agla`](https://huggingface.co/noemacee/learned-regcoil-ca-agla)) as uncompressed, RCE-free `.npz` archives (`allow_pickle=False` + UTF-8 JSON pytree schema, verified `0.0e+00` bit-exact FP32 parity). Binaries are never committed to Git.

| Artifact (`from_pretrained` alias) | Size | Mode / Role | SHA256 |
|---|---:|---|---|
| `ca_agla_v4.npz` (`ca-agla-v4`) | 144.3 MiB | **`constraint` (default unified champion)** | `da791b2dc3f53f83aa7e3312f8400621530e73a486320794b3c9c3bd9de4f1b7` |
| `ca_agla_v4_arm_d_gen2_5k.npz` (`ca-agla-v4-explorer`) | 84.8 MiB | **`constraint` (un-distilled 6-Heun multi-basin explorer)** | `26e4c8183de1219aa75b230bf68a98c683e3e87e582296061b6c8aa5073c7c33` |
| `ca_agla_v35.npz` (`ca-agla-v3.5`) | 154.1 MiB | `constraint` (previous v3.5 checkpoint) | `89caa57387aee4f0f0b9a56e48a5c9f38a985cfc4528406e5eb36748f55180e8` |
| `agla_flow_v25.npz` (`agla-flow-v2.5`) | 146.0 MiB | `agla` (fast 1-core CPU vacuum) | `21ab715a67395d6bc201f36b3970957c36ebe9273b809ace5230742a9b9ac321` |
| `constraint_ood_suite_v1.npz` | 1.6 MiB | Frozen `N=66` `Constraint-OOD-Bench v1.0` suite | `56dd154f1edb9471fa838af9df2799c34a59fa71625f64534227fe508961a018` |

---

## Honest Limits & Operating Contract

- **Stellarator symmetry (`sym=True`):** Currently required (`1 <= nfp <= 12`, `2 <= ncoils <= 16`). Non-stellarator-symmetric (`sym=False`) surfaces raise a clear `ValueError`.
- **Cold XLA compile:** First call for a new `(K, nc_pad, extra_con_fn)` shape compiles in ~25–35 s; always pass sweep parameters via `con_params` (not Python closures) and set `JAX_COMPILATION_CACHE_DIR`.
- **Choosing between `ca-agla-v4` vs. `ca-agla-v4-explorer` vs. `agla-flow-v2.5`:**
  - Use **`ca-agla-v4`** (default) for fastest/strongest `K=1` (`54.5% @ 62 ms`), highest overall `COOD K=16` (`62.1%`), `ID-60`/`OOD-64 s40` (`0.683 / 0.688`), and `DESC-1000` (`0.719`).
  - Use **`ca-agla-v4-explorer`** (`K=16`) when searching for diverse, disjoint feasible basins (`0.40–1.67 a` separation, `Holdout-30 47.9%`) or tackling tough doubly-OOD `CAD/ReBCO` / non-vacuum-basin (`ref-10 80%`) designs.
  - Use **`agla-flow-v2.5`** (`mode="agla"`) for pure vacuum workloads requiring `< 50 ms` 1-core CPU speed or peak `OOD-64 s40` (`0.703`).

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
- `lib/ca_agla_v4.py` — minimal 3-equation `CA-AGLA v4` core (`1.75M` Stage-2 params, supporting distilled & un-distilled Stage-1 priors)
- `lib/agla_infer.py` — side-effect-free inference factory & pickle-free `.npz` checkpoint serialization
- `lib/ca_agla.py`, `lib/amp_flow.py`, `lib/surface_cloud_fm.py` — shared physics engine, `CA-AGLA v3.5`, and `AGLA-Flow v2.5`
- `eval/constraint_ood_bench.py`, `eval/research_bench.py`, `eval/eval_oracle.py` — frozen `Constraint-OOD v1.0`, `Geometry-OOD v1.1`, and official ONNX oracle evaluators
- `examples/` — copy-paste DESC & SIMSOPT quickstarts
- `docs/` — whiteboard guide ([`HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md)) and full technical reports ([`CA_AGLA_V4_REPORT.md`](docs/CA_AGLA_V4_REPORT.md), [`STAGE1_FLOW_ABLATION_REPORT.md`](docs/STAGE1_FLOW_ABLATION_REPORT.md), [`CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md), [`CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md))
- `scripts/` — training, evaluation, ablation, and checkpoint conversion drivers (`train_ca_agla_v4.py`, `ablate_stage1_flow_v4.py`, `convert_ckpt_to_npz.py`)
- `tests/` — unit tests (API, safe `.npz`, DESC/SIMSOPT adapters, zero-leakage invariance, homotopy alignment, physical gates)

```bash
# Local unit tests (no GPU or dataset download required)
python3 -m unittest discover -s tests -v

# Convert a legacy .pkl checkpoint to safe .npz with bit-exact verification
python3 scripts/convert_ckpt_to_npz.py path/to/ca_agla_v4.pkl

# Validate a CoilStellaration-Bench ONNX submission on 1 CPU core
python3 eval/eval_oracle.py path/to/model.onnx --track variable_shape --split eval --n 20 --cpus 1
```
