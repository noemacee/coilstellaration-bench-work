# Learned REGCOIL (`CA-AGLA v4.5` / `v4`) & `CoilStellaration-Bench` Solvers

A drop-in neural coilset initializer for arbitrary stellarator plasma boundaries in **DESC** and **SIMSOPT** — generalizing zero-shot across unseen plasma geometries (`Geometry-OOD`), arbitrary `(nfp, ncoils)` topologies, finite-$\beta$ virtual-casing equilibria, and unseen differentiable engineering constraints (`Constraint-OOD`) — alongside our published pure-FP32 ONNX hybrid solvers and independent audit of the top external leaders on Proxima Fusion's [CoilStellaration-Bench](https://huggingface.co/spaces/proxima-fusion/coilstellaration-bench).

- **New in `CA-AGLA v4.5 Clean` (`84.83 MiB` — `1.70×` smaller than `v4`):** Trained 100% from scratch on a **16-gauge Fourier + 4-symmetry canonical arclength purged dataset** (`0` leaks across all `822` protected eval boundaries + `57` QUASR IDs), combining an **un-distilled 6-Heun Flow Stage 1** (`20.47M`, Stage 1A + self-teacher late OOD Stage 1B) with the minimal **3-equation `1.75M` GRU Stage 2** (`lib/ca_agla_v4.py`). Sets all-time single-model records on **`Constraint-OOD-Bench v1.0`** (**`66.7%` [44/66]** at `K=16` MAP-anchored, **`65.2%` [43/66]** at `K=1 z_0=0 @ 65 ms`, **`73.5%` [25/34]** doubly-OOD `G-OOD`, **`100%`** `8/8` gates), **`OOD-64 s40` continuous `mean` (`0.9683`)**, and **`DESC-1000` (`0.7208`, `2.49×` REGCOIL)**, while crushing both capacity-matched `20.47M` clean deterministic `Arm B-Large` (`+17.6` to `+23.5 pp` `G-OOD` at matched `5k` steps, scaling to `73.5%` at `11k`) and un-handicapped classical `K=16, M=24` CG-GN (`+27.3 pp` at `5.0×` faster speed and `9×` fewer Biot–Savart calls) ([`docs/CA_AGLA_V45_CLEAN_REPORT.md`](docs/CA_AGLA_V45_CLEAN_REPORT.md)).
- **Top-5 External `CoilStellaration-Bench` ONNX Audit:** Independent 1-core CPU audit of the top 5 public external leaderboard ONNX models (`TennysonM/coilnewton`, `coilnewton-swift`, `Kokoslocke/coil-net v007`, `a-hernandez/net-lm`, `NannaQin123/ctbv-variable`) confirming clean `100% SI/Lk` on fixed-`(5,9)` vacuum `ID-60` (`86.7–96.7%`), alongside a structural wall on `OOD-64` (`0/64` native `(M,N)`, `0.0–3.1%` Step-0, `14.1–25.0%` `+40 LM`, `9.6×–51.8×` median slowdown, `0%` custom-constraint interface) ([`docs/LEADERBOARD_AUDIT_REPORT.md`](docs/LEADERBOARD_AUDIT_REPORT.md)).
- **Plain-English Whiteboard Guide:** [`docs/HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md).

---

## Quickstart (`LearnedRegcoil` — DESC & SIMSOPT)

```bash
pip install -e .                  # core (numpy, scipy, jax)
pip install -e ".[desc,hub]"      # + DESC adapter & Hugging Face Hub auto-download
pip install -e ".[simsopt]"       # + SIMSOPT adapter
```

> **XLA cache tip:** Set `export JAX_COMPILATION_CACHE_DIR=~/.cache/learned_regcoil_xla` once so the ~30 s first-run XLA compile is reused across sessions (`warm` inference is **`62–65 ms`** at `K=1` or **`~0.55 s`** at `K=16` on GPU).

```python
import jax, jax.numpy as jnp
jax.devices()  # initialize CUDA before importing DESC (otherwise DESC masks GPUs by default)
from desc.examples import get as desc_get
from lib.learned_regcoil import LearnedRegcoil, physical_constraint

# 1. Load safe pickle-free .npz checkpoint with live SHA256 verification (auto-detects mode)
init = LearnedRegcoil.from_pretrained("ca-agla-v4.5")  # 16-gauge-clean v4.5 (local / pending HF upload)
# Published Hugging Face Hub presets (auto-download if not cached locally):
# init = LearnedRegcoil.from_pretrained("ca-agla-v4")           # distilled 3-NFE v4
# init = LearnedRegcoil.from_pretrained("ca-agla-v4-explorer")  # un-distilled 6-Heun Arm D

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

## Headline Results (`CA-AGLA v4.5 Clean`, Watertight Controls & `v4`)

Full tables, 16-gauge purge receipts, ablations, external SIMSOPT/DESC verification, and free-boundary `VMEC++` + 150-transit Poincaré proofs live in [`docs/CA_AGLA_V45_CLEAN_REPORT.md`](docs/CA_AGLA_V45_CLEAN_REPORT.md), [`docs/LEADERBOARD_AUDIT_REPORT.md`](docs/LEADERBOARD_AUDIT_REPORT.md), [`docs/STAGE1_FLOW_ABLATION_REPORT.md`](docs/STAGE1_FLOW_ABLATION_REPORT.md), [`docs/CA_AGLA_V4_REPORT.md`](docs/CA_AGLA_V4_REPORT.md), [`docs/CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md), and [`docs/CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md).

### 1. Zero-Shot `Constraint-OOD-Bench v1.0` (`N = 66`, 6 Unseen Constraint Axes, 0-Slack, 8/8 Gates)

Trained strictly on synthetic allowed auxiliary constraints (`ALLOWED_TRAIN_AUX_CONSTRAINTS`); **zero training exposure** to CAD keep-out ports/divertor ducts, LHA-2023 HTS EM load, ReBCO tape centroid strain, PCA planarity, or real DESC finite-$\beta$ equilibria. All pass/fail grades run in exact `float64` DESC `LinearGrid(80, 80)`:

| Method | BS Deriv | Wall ms | `cad` (12) | `hts_em` (11) | `rebco` (12) | `planar` (12) | `comp` (14) | `fb` (5) | **ALL `comb_strict`** | **`G-OOD`** (34) | **`ref-10`** | **8/8 Gates** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `circular_offset` / `regcoil_sweep` / `agla_v25` | 0–2 | 1–1,563 | 0% | 0% | 0% | 0% | 0% | 0% | **0.0%** *(0/66)* | 0.0% | 0% | 97–100% |
| Un-Handicapped Classical CG-GN (`v4.5 S1`, `al200_simplex`, `K=16`) | 3,456 | 2,781 | 16.7% | 27.3% | 33.3% | 58.3% | 57.1% | 40.0% | **39.4%** *(26/66)* | 41.2% | 30% | 100.0% |
| Clean `Arm B-Large` (`20.47M det_1pass`, `5k`, `K=1` / `K=16` MAP) | 24 / 384 | 60 / 544 | 50.0% | 18.2% | 58 / 50% | 42 / 50% | 36 / 57% | 80 / **100%** | **43.9% / 50.0%** | 29.4 / 41.2% | 40% | 100.0% |
| Clean `CA-AGLA v4.5` (`20.47M` Flow, `5k`, `K=16` MAP) | 384 | 555.5 | **75.0%** | 36.4% | 50.0% | 58.3% | 57.1% | 60.0% | **56.1%** *(37/66)* | 58.8% | **80%** | 100.0% |
| `CA-AGLA v4 K=16` *(legacy distilled, `11k`)* | 384 | 545.9 | 58.3% | **45.5%** | 66.7% | **66.7%** | 64.3% | 80.0% | **62.1%** *(41/66)* | 64.7% | 50% | 100.0% |
| **`CA-AGLA v4.5 Clean` (`11k`, `K=1 z_0=0`)** | **24** | **65.0** | 58.3% | **45.5%** | 66.7% | **66.7%** | **78.6%** | 80.0% | **65.2%** *(43/66)* | 67.6% | 50% | 98.5% |
| **`CA-AGLA v4.5 Clean` (`11k`, `K=16` MAP — CHAMP)** | **384** | **554.2** | 50.0% | **45.5%** | **100.0%** | 58.3% | 71.4% | 80.0% | **66.7%** *(44/66)* | **73.5%** | 60% | **100.0%** |

*Constrained Multi-Basin (`n=12`) diversity: `CA-AGLA v4.5 Clean` achieves `final_feas_chamfer = 0.474 a` (`K=16` MAP, max `0.728 a`) / `0.475 a` (`K=16` stoch, max `0.814 a`) — `4.8×` wider than harness-matched distilled `v4` (`0.098 a`). Diagnostic unions: `k16_map ∪ k1_z0 = 74.2% (49/66)`, `k16_sto ∪ k1_z0 = 77.3% (51/66)`.*

### 2. Frozen `Geometry-OOD v1.1` (Arbitrary `(M, N, nfp, nc)`) & `DESC-1000`

| Benchmark | Classical REGCOIL | Top-5 Ext ONNX (`CoilNewton`) | `AGLA-Flow v2.5` | `CA-AGLA v4` *(legacy)* | **`CA-AGLA v4.5 Clean` (`K=1 z_0=0` / `K=16` MAP)** |
|---|---:|---:|---:|---:|---:|
| **`ID-60 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.050` / `0.300` (`0.823`) | **`0.967`** *(ID specialist)* | `0.200` / `0.633` (`0.945`) | `0.350` / **`0.683`** (`0.929`) | `0.300/0.650` (`49 ms`) · **`0.367`/0.633** (`0.911`) |
| **`OOD-64 Tier A`** (`s0` / `s40` phys, `mean@40`) | `0.000` / `0.359` (`0.772`) | `0.031` / `0.250` (`0.502`, `0/64` nat) | `0.172` / **`0.703`** (`0.954`) | **`0.297`** / `0.688` (`0.949`) | `0.266/0.562` (`51 ms`) · `0.281/0.594` (**`0.968`**)* |
| **`Holdout-30`** valid / `cov@0.35 / 0.50a` (`Rec_med`) | — | — | `28/30` / `0.216 / 0.380` (`0.565a`) | `29/30` / `0.206 / 0.366` (`0.593a`) | **`29/30` / `0.248 / 0.459` (`0.519a`)** *(pure stoch)* |
| **`DESC-1000`** (6 killers, real `DESC ESS` mean / `Lk`) | `0.290` (`0/6` strict) | — | `0.701` (`6/6 Lk`, `1/6`) | `0.719` (`6/6 Lk`, `1/6`) | **`0.721`** (`6/6 Lk`, `2.49×` REGCOIL, `0/6` strict) |
| **`Homotopy-8`** (`any / multi / crossed / mean_ch`) | — | — | — | `6/8 / 6/8 / 2/8 / 0.374a` | **`7/8 / 6/8 / 3/8 / 0.861a`** *(pure stoch; W7X+HSX)* |

*\*`CA-AGLA v4.5 Clean` is evaluated with 0% 16-gauge QUASR leakage (`676` QUASR + `530` CS near-twins purged before training Stage 1 from scratch), setting an all-time `OOD-64 s40` continuous `mean = 0.9683` and tying `M3`'s `unseen_topology = 0.786` record while honestly disclosing the post-purge `s40` strict shift (`0.688 → 0.594`).*

---

## How `CA-AGLA v4.5` Works (Un-Distilled 6-Heun Flow + 3-Equation GRU)

See the full whiteboard walkthrough in [`docs/HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md):

1. **Resolution-Agnostic 3D Surface Cloud Input:** Evaluates any plasma boundary `(M, N, nfp, nc)` directly on a 3D half-period surface point cloud `(xyz/R0, n_hat, local_geom)` with zero `(5, 9)` Fourier truncation.
2. **Stage-1 Un-Distilled 6-Heun Flow Prior (`20.47M`, Stage 1A + 1B) + Bore Projection:** Generates valid 3D coils in a local $SO(2)_z$-equivariant frame without distillation spread collapse (`99.3%` CS / `100.3%` QUASR spread preserved; `ood_val fe_med` `-73.8%` to `0.0206`), followed by inboard-bore projection ($\Pi_{\text{bore}}$).
3. **Stage-2 Minimal 3-Equation Constraint-Agnostic Operator (`M = 24`, `1.75M` params):** Completely blind to constraint identities (`0.0` bit-exact invariance to `reqs[0..2]`). Trained with `15% z_0=0` + `85% temp ~ U[0.8, 1.4]` so slot `0` (`z_0 = 0`) is a `65.2% @ 65 ms` MAP solver while slots `1..15` explore diverse basins (`0.474 a` separation):
   - **Eq. 1 — Symmetric Unit-Normalized Diagonal EMA Preconditioning** of the Biot–Savart PDE VJP $\mathbf{g}_{\text{fe}}$ and exact-L1 PHR-AL constraint VJP $\mathbf{g}_{\text{con}}$;
   - **Eq. 2 — 2-Layer `d=192` Cross-Coil Transformer + 1 Per-Coil RMSNorm GRU** outputting 2 scalar step sizes $(\alpha_{\text{fe}}, \alpha_{\text{con}})$ + a learned correction $\mathbf{r}_\psi$;
   - **Eq. 3 — One-Sided Nullspace Projection** removing any component of $\mathbf{r}_\psi$ that worsens active constraint violations.
4. **Exact 6-Gate Topological Guard (`< 2 ms` CPU):** Lazily verifies Gauss linking (`|Lk(coil, axis)| == 1`, `Lk(c_i, c_j) == 0`), coils strictly outside plasma, zero self-intersection, anti-cusp speed ratio, and current balance before returning coils to DESC or SIMSOPT.

---

## Safe Checkpoints & Frozen Benchmarks (Pickle-Free `.npz`)

Release checkpoints are archived as uncompressed, RCE-free `.npz` files (`allow_pickle=False` + UTF-8 JSON pytree schema + live SHA256 verification in `from_pretrained(..., verify_sha256=True)`). Published checkpoints are hosted on Hugging Face ([`noemacee/learned-regcoil-ca-agla`](https://huggingface.co/noemacee/learned-regcoil-ca-agla)); binaries are never committed to Git.

| Artifact (`from_pretrained` alias) | Size | Status / Role | SHA256 |
|---|---:|---|---|
| `ca_agla_v45_clean.npz` (`ca-agla-v4.5`) | **84.8 MiB** | **`constraint` (16-gauge-clean unified champion; local / pending HF upload)** | `d060f8c3bf13f63f7825064bb6886f16ba42cf974a99abface1ebed0c27d387c` |
| `ca_agla_v4.npz` (`ca-agla-v4`) | 144.3 MiB | `constraint` (published HF v4 distilled 3-NFE) | `da791b2dc3f53f83aa7e3312f8400621530e73a486320794b3c9c3bd9de4f1b7` |
| `ca_agla_v4_arm_d_gen2_5k.npz` (`ca-agla-v4-explorer`) | 84.8 MiB | `constraint` (published HF un-distilled 6-Heun Arm D) | `26e4c8183de1219aa75b230bf68a98c683e3e87e582296061b6c8aa5073c7c33` |
| `ca_agla_v35.npz` (`ca-agla-v3.5`) | 154.1 MiB | `constraint` (published HF v3.5 checkpoint) | `89caa57387aee4f0f0b9a56e48a5c9f38a985cfc4528406e5eb36748f55180e8` |
| `agla_flow_v25.npz` (`agla-flow-v2.5`) | 146.0 MiB | `agla` (published HF `< 50 ms` 1-core CPU vacuum) | `21ab715a67395d6bc201f36b3970957c36ebe9273b809ace5230742a9b9ac321` |
| `constraint_ood_suite_v1.npz` | 1.6 MiB | Published HF frozen `N=66` `Constraint-OOD-Bench v1.0` suite | `56dd154f1edb9471fa838af9df2799c34a59fa71625f64534227fe508961a018` |

---

## Honest Limits & Operating Contract

- **Stellarator symmetry (`sym=True`):** Currently required (`1 <= nfp <= 12`, `2 <= ncoils <= 16`). Non-stellarator-symmetric (`sym=False`) surfaces raise a clear `ValueError`.
- **Cold XLA compile:** First call for a new `(K, nc_pad, extra_con_fn)` shape compiles in ~25–35 s; always pass sweep parameters via `con_params` (not Python closures) and set `JAX_COMPILATION_CACHE_DIR`.
- **Choosing a preset:**
  - Use **`ca-agla-v4.5`** for 100% 16-gauge-clean unified performance (`84.8 MiB`, `65.2% @ 65 ms` at `K=1` MAP, `66.7%` overall / `73.5%` `G-OOD` / `0.474 a` multi-basin spread at `K=16` MAP, `0.9683` `OOD-64 s40 mean`, `0.7208` `DESC-1000`).
  - Use **`ca-agla-v4`** / **`ca-agla-v4-explorer`** for currently published HF Hub zero-config downloads until `ca_agla_v45_clean.npz` is uploaded.
  - Use **`agla-flow-v2.5`** (`mode="agla"`) for pure vacuum workloads requiring `< 50 ms` 1-core CPU speed.

---

## Published `CoilStellaration-Bench` ONNX Hybrid Solvers

For the official `CoilStellaration-Bench` CPU leaderboard (fixed `(5, 9)` boundary input, `< 50 MiB` standalone pure-FP32 ONNX graph, `OMP_NUM_THREADS=1`), our published hybrid neural warm-start + unrolled LM checkpoints remain frozen on Hugging Face and validated via `eval/eval_oracle.py` (see [`docs/LEADERBOARD_AUDIT_REPORT.md`](docs/LEADERBOARD_AUDIT_REPORT.md) for the apples-to-apples comparison against the top 5 external leaderboard ONNX models):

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

- `lib/learned_regcoil.py` — drop-in `LearnedRegcoil` API (native DESC & SIMSOPT adapters, `@physical_constraint`, live SHA256 check, 2D periodic trigonometric finite-$\beta$ interpolation, 6-gate topology guard)
- `lib/ca_agla_v4.py` — minimal 3-equation `CA-AGLA v4 / v4.5` core (`1.75M` Stage-2 params, supporting un-distilled 6-Heun Flow & distilled Stage-1 priors)
- `lib/agla_infer.py` — side-effect-free inference factory & pickle-free `.npz` checkpoint serialization
- `lib/ca_agla.py`, `lib/amp_flow.py`, `lib/surface_cloud_fm.py` — shared physics engine (incl. un-handicapped AL200/simplex/exact-L1 classical CG-GN and `sm_120`-safe `_safe_min_last`), `CA-AGLA v3.5`, and `AGLA-Flow v2.5`
- `eval/constraint_ood_bench.py`, `eval/research_bench.py`, `eval/eval_oracle.py` — frozen `Constraint-OOD v1.0`, `Geometry-OOD v1.1`, and official ONNX oracle evaluators
- `examples/` — copy-paste DESC & SIMSOPT quickstarts
- `docs/` — whiteboard guide ([`HOW_CA_AGLA_WORKS.md`](docs/HOW_CA_AGLA_WORKS.md)) and full audited reports ([`CA_AGLA_V45_CLEAN_REPORT.md`](docs/CA_AGLA_V45_CLEAN_REPORT.md), [`LEADERBOARD_AUDIT_REPORT.md`](docs/LEADERBOARD_AUDIT_REPORT.md), [`STAGE1_FLOW_ABLATION_REPORT.md`](docs/STAGE1_FLOW_ABLATION_REPORT.md), [`CA_AGLA_V4_REPORT.md`](docs/CA_AGLA_V4_REPORT.md), [`CA_AGLA_V35_REPORT.md`](docs/CA_AGLA_V35_REPORT.md), [`CONSTRAINT_OOD_BENCH.md`](docs/CONSTRAINT_OOD_BENCH.md))
- `scripts/` — training, evaluation, purge, leaderboard audit, and checkpoint conversion drivers (`purge_clean_datasets.py`, `ablate_stage1_flow_v4.py`, `train_ca_agla_v4.py`, `audit_leaderboard_onnx.py`, `convert_ckpt_to_npz.py`)
- `tests/` — `67` unit tests across 11 suites (16-gauge purge, API, safe `.npz`, SHA256, DESC/SIMSOPT adapters, zero-leakage invariance, homotopy alignment, leaderboard audit helpers, physical gates)

```bash
# Local unit tests (no GPU or dataset download required)
python3 -m unittest discover -s tests -v

# Convert a legacy .pkl checkpoint to safe .npz with bit-exact verification
python3 scripts/convert_ckpt_to_npz.py path/to/ca_agla_v4.pkl

# Validate a CoilStellaration-Bench ONNX submission on 1 CPU core
python3 eval/eval_oracle.py path/to/model.onnx --track variable_shape --split eval --n 20 --cpus 1
```
