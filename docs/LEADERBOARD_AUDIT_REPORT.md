# External `CoilStellaration-Bench` Top-5 Leaderboard ONNX Audit

**Date:** 2026-12-29 | **Branch:** `exp/leaderboard_top_audit` (off `main` @ `116ab9e`) | **Compute:** Zero-GPU 1-core CPU (`OMP_NUM_THREADS=1`, `CUDA_VISIBLE_DEVICES=""`, `eval_oracle.dedicated_cpu_lease(1)` on `proxima` x86_64 AVX-512)  
**Reproducibility Artifacts (outside Git):** `artifacts/eval_runs/leaderboard_audit/{leaderboard_top5_audit.json, audit_*.json, oracle_*_both_n20.json, downloaded_models_meta.json, *.onnx}` | **Audit Script & Unit Tests:** [audit_leaderboard_onnx.py](file:///Users/nm/hq/depts/proxima/repo/scripts/audit_leaderboard_onnx.py), [test_leaderboard_audit.py](file:///Users/nm/hq/depts/proxima/repo/tests/test_leaderboard_audit.py) (`53/53` local tests pass, `0`-byte diff on immutable `eval/`).

---

## Executive Summary

We audited the **top 5 external public ONNX models** on Proxima Fusion's `CoilStellaration-Bench` leaderboard (excluding our own `noemacee/*` submissions and already-audited `gaspardthrl/*` `PARIS` models) — spanning the **`#1` overall leader (`100.0%` @ `6.8 ms`)**, the **sub-2 ms ultra-fast Pareto leader (`1.85 ms`)**, the **`~30–40 ms` Pareto leader**, and two **`100.0%` Levenberg–Marquardt leaders** — under the exact same frozen v1.1 protocol (`eval/eval_oracle.py`, `ID-60` with all 7 physical gates, `OOD-64` Step-0 + `+40` frozen JAX LM polish, and fair gauge-normalized current scaling).

**Two crystal-clear, zero-spin conclusions emerge:**

1. **On In-Distribution `(5, 9)` Vacuum QI (`eval_oracle` & `ID-60`), the top external leaders are genuinely clean — NOT self-intersection cheaters:** Unlike our legacy MSE-averaged `pareto_h5v4_var.onnx` (`SI = 61.7%`, `phys = 56.7%`), **all 5 external leaders achieve `100.0%` zero self-intersection (`SI`), `100.0%` Gauss linking (`Lk`), `100.0%` coils-outside-plasma (`outP`), and `100.0%` `all_gates` on `ID-60`**, scoring **`86.7%–96.7%` physically valid strict** (`98.3%–100.0%` on official `eval_oracle --n 20`) in **`0.73–103.4 ms` median** on 1 CPU core. Every single one achieves this via **neural warm-start + in-graph Newton / Gauss–Newton / LM solver + aggressive early-exit & int8 quantization**.
2. **The moment they leave fixed-`(5, 9)` vacuum QI (`OOD-64`, arbitrary `(M, N)`, `Constraint-OOD`, multi-modality), ALL 5 hit a structural brick wall:**
   - **Zero native `(M, N)` generality:** **`0 / 64` native support** across all 5 models (even models declaring dynamic input shapes crash on `Broadcast`/`Reshape` when `(M, N) != (5, 9)`).
   - **Hard crashes even after `(5, 9)` center-crop assistance:** `17–22 / 64` OOD shapes still crash (`42–47 / 64` supported) due to hardcoded `(nfp, nc)` lookup tables (`nfp ∈ {1, 6}`, `nc ∈ {2, 3, 9, 10}`), including a **silent ONNX contract bug in `kokoslocke_v007`** (returning `8` coils instead of `9` or `10` on 3 shapes with `nc ∈ {9, 10}`).
   - **Collapse on `OOD-64` (even with `+40` LM polish):** Across all 5 leaders, Step-0 `OOD-64 phys` is **`0.0%–3.1%` (`0–2 / 64`, with `0 / 57` on non-DESC QUASR OOD equilibria)** and `+40 LM` reaches only **`14.1%–25.0%`** (`mean = 0.387–0.552`) — **losing even to classical `REGCOIL` (`35.9%`, `0.772`)** and trailing **`AGLA-Flow v2.5` (`70.3%`, `0.954`)** and **`CA-AGLA v4` (`68.8%`, `0.949`)** by **`44–56 pp`**.
   - **Topological collapse & `9.6×–51.8×` median OOD slowdown (up to `207×` mean):** On supported OOD shapes, Gauss linking drops to **`42.9%` (`Net-LM`), `50.0%` (`CTBV-Var`), `60.5%` (`CoilNewton-Swift`), and `76.6%` (`CoilNewton`)**; `CoilNewton-Swift` drops to **`74.4%` `SI`** (`25.6%` self-intersections); and `OOD-64 / ID-60` latency spikes **`9.6×–51.8×` median** (**`6.7×–207×` mean**: `2.79 → 133.3 ms` med / `6.38 → 1,318 ms` mean for `CoilNewton`; `6.94 → 359.1 ms` med for `Kokoslocke v007`).
   - **Zero custom-constraint or multi-basin capability:** All 5 hardcode the 4-scalar `requirement_metrics` interface (`accepts_custom_constraints = False`, **`0%`** on `Constraint-OOD-Bench v1.0` ports/HTS EM/ReBCO strain/planarity/finite-$\beta$ vs **`62.1%`** for `CA-AGLA v4` / **`70.6%` `G-OOD`** for `v4-Explorer`) and are strictly deterministic **`K = 1`** mappings (cannot sample multiple basins like `Holdout-30`).
   - **Important honest nuance (`DESC-7` zero-leakage built-ins):** On the 7 classic smooth stellarators (`HSX`, `NCSX`, `Precise QA/QH`, `ESTELL`, `Reactor QA`, `ARIES-CS`, all `(5, 9)`-approximable with `nfp ∈ {2..5}, nc ∈ {4..6}`), **`CoilNewton`'s in-graph Gauss–Newton generalizes remarkably well (`s0 = 2/7`, `s40 = 6/7 = 85.7%`, `mean = 0.992`, `100% SI/Lk`, `20.0 ms`)** — even edging `CA-AGLA v4` (`5/7`, `0.982`) and `v4-Explorer` (`5/7`, `0.986`) by solving `ARIES-CS` (note `+40 LM` preserved `CoilNewton`'s order-10 coils at `63` DOFs/coil vs order-7 `45` DOFs/coil for baselines), whereas `Net-LM` (`2/7`) and `CTBV-Var` (`1/7`) collapse even there.

---

## 1. Static ONNX Graph Dissection — How Sub-50 ms / `100%` Speed Works

| Model Slug (HF Repo / File) | MiB (`SHA256[:12]`) | Oracle `n_params` (`float` / `int8` / `const`) | Nodes (`Depth`) | `Loop / If / Scan` | `MM+Gemm` / `Trig` | `boundary_r_cos` / `coil_x_n` (`ord`) | `custom_con` |
|---|---:|---:|---:|---:|---:|---|---:|
| **`tennyson_coilnewton`** (`TennysonM/coilstellaration-coilnewton`) | `9.99` (`24f269c9d6b8`) | `4,573,067` (`4.56M` / `0` / `0`) | `30,698` (`8`) | `4 / 42 / 0` | `2,110 / 1,378` | `[0, 0]` / `[0, 21]` (`ord=10`) | `False` |
| **`tennyson_coilnewton_swift`** (`TennysonM/coilstellaration-coilnewton-swift`) | `7.17` (`01b5fffa7a91`) | `4,703,383` (`0.41M` / `4.71M` / `0`) | `9,977` (`15`) | `0 / 478 / 0` | `660 / 0` | `[5, 9]` / `[0, 0]` (`ord=7,10`) | `False` |
| **`kokoslocke_v007`** (`Kokoslocke/coil-net`, `v007-dd002-full`) | `22.01` (`3a4b0b196b5e`) | `5,562,083` (`5.12M` / `0` / `0.45M`) | `8,811` (`3`) | `1 / 3 / 0` | `621 / 140` | `['m', 'n']` / `[]` (`ord=7`) | `False` |
| **`ahernandez_net_lm`** (`a-hernandez/coilstellaration-net-lm`) | `48.56` (`ae978c748672`) | `31,612,557` (`2.22M` / `29.33M` / `0`) | `144,828` (`27`) | `220 / 843 / 0` | `4,963 / 3,312` | `[5, 9]` / `['K', 'modes']` (`ord=6`) | `False` |
| **`nannaqin_ctbv_var`** (`NannaQin123/coilstellaration-ctbv-variable`) | `47.79` (`125f45276fa9`) | `28,151,686` (`2.92M` / `25.17M` / `0`) | `180,418` (`28`) | `340 / 740 / 0` | `7,249 / 6,292` | `[5, 9]` / `['coils', 13]` (`ord=6`) | `False` |

**How the fastest public models reach `1.85–39.8 ms` on 1 CPU core (confirmed jointly from ONNX graphs & model cards):**
1. **`CoilNewton` (`6.79 ms` var, `100%` oracle):** A tiny neural start network already satisfies all 4 requirements on ~72% of ID rows in `< 3 ms`. Inside the ONNX graph (`Loop=4, If=42`), a **quick-accept upper bound** evaluates a coarse field map on half the coil points + exact checks on peak hotspots; if the certified bound passes, the solver is skipped completely. Only misses enter an in-graph **trust-region Gauss–Newton** loop (using symmetry-summed Jacobians on 432 field nodes + exact benchmark `81×161` verification + CG in later rounds, outputting order-10 coils).
2. **`CoilNewton-Swift` (`1.85 ms` var, `98.3%` oracle):** Eliminates `Loop`/`Scan` (`Loop=0, Trig=0` via precomputed trig tables), packs the start network into **8-bit quantized weights (`4.71M` int8)**, and chains **478 `If` classifier gates** so ~73% of ID shapes execute only ~80 nodes (`0.73 ms` median on `ID-60`!) while flagged misses trigger unrolled least-squares steps (dynamically switching between order-7 and order-10 outputs).
3. **`Kokoslocke v007` (`39.76 ms` var, `98.3%` oracle):** A compact `8,811`-node shared per-coil network (`5.12M` float params) paired with **1 in-graph repair `Loop` + 3 `If` gates** (`6.94 ms` median on `ID-60`, `37.0 ms` mean when tight rows trigger the repair loop).
4. **`Net-LM` (`103.3 ms`) & `CTBV-Var` (`171.2 ms`):** Both pack large **8-bit quantized neural predictors (`25.2–29.3M` int8)** plus massive unrolled/looped **in-graph Levenberg–Marquardt solvers (`145k–180k` nodes, `220–340` `Loop`s, `740–843` `If`s)** hard-specialized to `[5, 9]` inputs and order-6 coils.

---

## 2. Master Apples-to-Apples Scoreboard (All 13 Models)

*Evaluation fairness & protocol disclosures:*
- **Fair gauge-normalized current handling:** Vacuum Biot–Savart and all official + v1.1 metrics are 100% invariant to positive scalar current rescaling. Dimensionless unit-current ONNX models (`CoilNewton-Swift`, `Net-LM`, `CTBV-Var`, and all 3 `PARIS` models — `60/60` rescaled) are scaled to `mean|I| = 1e5 A` so `non_degenerate_B` (`>= 1e-3 T`) never unfairly penalizes scale-invariant outputs (recomputed identically for `PARIS` from `paris_v11_audit.json`), while degenerate zero-current outputs (`raw_cur = 0.0`) remain caught.
- **Why `ID-60` (`80×80`) is slightly lower than `eval_oracle --n 20` (`81×161`, `--repeats 1`):** `ID-60` draws 60 *unique* boundaries deeper into `variable_shape/eval` and scores on DESC `80×80` / `coil_n=200`. The `2–8` non-strict `ID-60` rows are **predominantly small-to-moderate `cp`/`cc` violations** (e.g., `CoilNewton`'s 2 misses are `id_medium_005` `cc = 0.421, score = 0.919` and `id_tight_005` `cp = 0.930, score = 0.955`; other leaders also miss primarily `cp`/`cc`, down to `score = 0.624` on `Net-LM` and `0.780` on `CoilNewton-Swift`, plus occasional `fe` misses such as `Swift` `id_tight_002` and `Kokoslocke` `id_medium_007`), while every model retains **`96.7%–100.0%` `soft0.9`** and **`100.0%` `all_gates`** (`SI=Lk=out=1.000`). Note `eval_oracle.py` ran `--repeats 1` for the 5 external leaders & `PARIS` (vs `--repeats 3` for `pareto_h5v4_var.onnx`).
- **Generous `OOD-64` `+40 LM` coil-order preservation:** To never truncate an external model's higher-order coils, `audit_leaderboard_onnx.py` runs frozen JAX LM at `coil_order = max(7, ord_in)` — giving `CoilNewton` and order-10 `CoilNewton-Swift` outputs (including all 7 `DESC-7` shapes) **`coil_order = 10` (`63` DOFs/coil)** vs **`coil_order = 7` (`45` DOFs/coil)** for `Kokoslocke`, `Net-LM` (`6→7`), `CTBV-Var` (`6→7`), `PARIS`, `REGCOIL`, `AGLA v2.5`, `CA-AGLA v4`, and `v4-Explorer`.
- **Timing domains:** All ONNX models and `REGCOIL`/`AGLA v2.5` report **1-core CPU** (`OMP_NUM_THREADS=1`). `CA-AGLA v4` & `v4-Explorer` report **RTX PRO 6000 GPU** warm medians (`K=16`: `362 / 365–372 ms` vacuum `ID-60 / OOD-64` and `546 ms` constrained `COOD v1.0` for `v4`; `372 / 376–382 ms` vacuum and `555 ms` `COOD v1.0` for `v4-Explorer`; `K=1`: `62.0 / 64.6 ms` GPU; `~2.0–2.9 s` mean incl. XLA shape recompiles; not yet ONNX-exported).

| Model / Family | 1c CPU ms (`Ora var` / `ID-60 med`) | Oracle `n=20` (`var` / `fix`) | `ID-60` `phys` (`mean`, `SI/Lk`) | `OOD-64` Sup (`nat` / `tr59`) | `OOD-64` `s0` `phys` (`mean`, `ms`) | `OOD-64` `+40 LM` `phys` (`mean`, `Lk`) | `DESC-7` (`0%` leak) `s40` (`mean`) | `COOD v1.0` (`N=66`) | `Holdout-30` `cov@0.50a` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`tennyson_coilnewton`** (`#1` LB) | `6.79` / `2.79` | **`1.000 / 1.000`** | **`0.967`** (`0.998`, `1.00/1.00`) | `0` / `47` | `0.031` (`0.184`, `133 ms`) | `0.250` (`0.502`, `0.72`) | **`6/7`** (`0.992`) | `0%` (unsp) | `K=1` det |
| **`tennyson_coilnewton_swift`** | **`1.85` / `0.73`** | `0.983 / 0.983` | `0.950` (`0.992`, `1.00/1.00`) | `0` / `43` | `0.016` (`0.098`, `13.4 ms`) | `0.156` (`0.387`, `0.60`) | `3/7` (`0.911`) | `0%` (unsp) | `K=1` det |
| **`kokoslocke_v007`** | `39.76` / `6.94` | `0.983 / 0.983` | `0.883` (`0.991`, `1.00/1.00`) | `0` / `45` | `0.031` (`0.158`, `359 ms`) | `0.203` (`0.552`, `0.84`) | `3/7` (`0.956`) | `0%` (unsp) | `K=1` det |
| **`ahernandez_net_lm`** | `103.3` / `70.4` | **`1.000 / 1.000`** | `0.867` (`0.990`, `1.00/1.00`) | `0` / `42` | `0.016` (`0.191`, `785 ms`) | `0.156` (`0.502`, `0.43`) | `2/7` (`0.851`) | `0%` (unsp) | `K=1` det |
| **`nannaqin_ctbv_var`** | `171.2` / `103.4` | **`1.000 / 1.000`** | `0.883` (`0.991`, `1.00/1.00`) | `0` / `42` | `0.000` (`0.185`, `998 ms`) | `0.141` (`0.506`, `0.50`) | `1/7` (`0.779`) | `0%` (unsp) | `K=1` det |
| `paris_neural_classical` (Gaspard)* | `612.6` / `329.9` | `0.817 / 0.867` | `0.783`* (`0.975`, `1.00/1.00`) | `0` / `58` | `0.063`* (`0.179`, `1,670 ms`) | `0.188`* (`0.629`, `0.83`) | `4/7` (`0.840`) | `0%` (unsp) | `K=1` det |
| `paris_neural_grad` (Gaspard)* | `567.2` / `334.4` | `0.717 / 0.850` | `0.683`* (`0.937`, `1.00/1.00`) | `0` / `58` | `0.000`* (`0.163`, `967 ms`) | `0.156`* (`0.679`, `0.81`) | `1/7` (`0.760`) | `0%` (unsp) | `K=1` det |
| `paris_neural_forward` (Gaspard)* | `726.9` / `275.5` | `0.617 / 0.517` | `0.650`* (`0.932`, `1.00/1.00`) | `0` / `58` | `0.000`* (`0.070`, `1,273 ms`) | `0.266`* (`0.661`, `0.84`) | `3/7` (`0.739`) | `0%` (unsp) | `K=1` det |
| `pareto_h5v4_var.onnx` (Ours, old) | `468.4` / `172.9` | `0.967 / 1.000` | `0.567` (`0.984`, `0.62/0.92`) | `0` / `55`† | `0.000`† (`0.000`†, `1.2 ms`†) | `0.016`† (`0.370`, `0.25`)† | `0/7`† (`0.464`)† | `0%` (unsp) | `0.035`† |
| Classical **`regcoil_sweep`** | — / `1,600` | N/A | `0.050`→`0.300` (`0.823`, `1.00/0.97`) | **`64 / 64`** | `0.000` (`0.003`, `1,391 ms`) | `0.359` (`0.772`, `0.89`) | `0/7` (`0.747`) | `0.0%`→`4.5%` | `K=1` det |
| **`AGLA-Flow v2.5`** (`K=1` 1c CPU) | — / `44.4`‡ | N/A | `0.200`→`0.633` (`0.945`, `1.00/0.98`) | **`64 / 64`** | `0.172` (`0.423`, **`44.4 ms`**) | **`0.703`** (**`0.954`**, **`0.98`**) | `4/7` (`0.932`) | `0.0%`→`50.0%` | `0.380` |
| **`CA-AGLA v4`** (`11k`, GPU `K=16`) | `62` (`K=1`) / `362` GPU§ | N/A | `0.350`→`0.683` (`0.929`, `1.00/1.00`) | **`64 / 64`** | **`0.297`** (`0.597`, `365–372 ms` GPU§) | `0.688` (`0.949`, **`0.98`**) | `5/7` (`0.982`) | **`62.1%`** (`G-OOD 64.7%`) | `0.366` |
| **`v4-Explorer` (`Arm D`, 5k GPU)** | `65` (`K=1`) / `372` GPU§ | N/A | `0.300`→`0.583` (`0.918`, `1.00/0.98`) | **`64 / 64`** | `0.125` (`0.479`, `376–382 ms` GPU§) | `0.547` (`0.933`, `0.95`) | `5/7` (`0.986`) | `60.6%` (**`G-OOD 70.6%`**) | **`0.479`** |

*\*`PARIS` `ID-60` and `OOD-64 s0` `phys` values use exact fair gauge-normalized currents (raw un-rescaled `PARIS` fails `non_degenerate_B` on `60/60`); `PARIS` `OOD-64 s40` reports `s40_strict & s40_lk & s40_si` (since `paris_v11_audit.json` omits `s40_out` and secondary gates at `s40`). †`pareto_h5v4_var.onnx` `OOD-64`, `DESC-7`, and `Holdout-30` columns cite its underlying fixed-`(5,9)` NN `pareto_h4_var_nn` from `phase3_id_ood_init_baselines.json` / `BASELINE_SCOREBOARD.md`. ‡`AGLA-Flow v2.5` 1-core pinned CPU median on 12 balanced OOD shapes (`37.9 ms` `M=1` / `44.4 ms` `M=2` skip / `50.3 ms` worst). §`CA-AGLA v4` & `v4-Explorer` show vacuum `K=16` warm GPU medians on `ID-60`/`OOD-64` (`546 ms` / `555 ms` on constrained `COOD v1.0`).*

---

## 3. `OOD-64` Per-Axis Autopsy & Physical Gate Failures

| External Leader (`OOD-64`, trunc59) | `qa_qh` (27) `s40` (`sup`, `Lk@0`) | `high_order` (13) `s40` (`sup`, `Lk@0`) | `unseen_topo` (14) `s40` (`sup`, `Lk@0`) | `extreme_geom` (10) `s40` (`sup`, `Lk@0`) | `OOD-64` `SI@0 / Lk@0 / out@0` | `OOD-64` ms (`med / mean`) |
|---|---:|---:|---:|---:|---:|---:|
| **`tennyson_coilnewton`** | `0.444` (`27/27`, `0.93`) | `0.154` (`8/13`, `0.38`) | **`0.000`** (`5/14`, `0.40`) | `0.200` (`7/10`, `0.86`) | `0.936 / 0.766 / 0.957` | `133.3 / 1,318 ms` |
| **`tennyson_coilnewton_swift`** | `0.222` (`27/27`, `0.70`) | `0.154` (`8/13`, `0.38`) | **`0.000`** (`0/14`, `—`) | `0.200` (`8/10`, `0.50`) | **`0.744 / 0.605 / 0.837`** | `13.4 / 13.9 ms` |
| **`kokoslocke_v007`** | `0.370` (`27/27`, `0.96`) | `0.077` (`8/13`, `1.00`) | **`0.000`** (`3/14`, `0.67`) | `0.200` (`7/10`, `1.00`) | `1.000 / 0.956 / 0.889` | `359.1 / 300.7 ms` |
| **`ahernandez_net_lm`** | `0.333` (`27/27`, `0.48`) | **`0.000`** (`8/13`, `0.12`) | **`0.000`** (`0/14`, `—`) | `0.100` (`7/10`, `0.57`) | `1.000 /` **`0.429`** `/ 1.000` | `785.1 / 1,939 ms` |
| **`nannaqin_ctbv_var`** | `0.259` (`27/27`, `0.59`) | **`0.000`** (`8/13`, `0.12`) | **`0.000`** (`0/14`, `—`) | `0.200` (`7/10`, `0.57`) | `1.000 /` **`0.500`** `/ 1.000` | `997.7 / 2,301 ms` |
| *Compare:* **`AGLA-Flow v2.5`** | `0.704` (`27/27`) | **`0.538`** (`13/13`) | **`0.714`** (`14/14`) | **`0.900`** (`10/10`) | **`1.000 / 0.984 / 1.000`** | **`44.4 ms`** (`12`-OOD) |
| *Compare:* **`CA-AGLA v4 (11k)`** | **`0.815`** (`27/27`) | `0.462` (`13/13`) | `0.643` (`14/14`) | `0.700` (`10/10`) | `1.000 / 0.984 / 0.984` | `365–372 ms` GPU (vac) |

**Key Failure Autopsies:**
1. **`0 / 57` Step-0 across ALL 5 leaders on non-DESC QUASR OOD:** Every single Step-0 OOD pass across all 5 leaders occurred exclusively on smooth `nfp = 2` DESC built-ins (`desc_estell`, `desc_precise_qa`, `desc_reactor_qa`). Not one of the 5 leaders solved a single QUASR OOD shape at Step 0.
2. **Hardcoded `(nfp, nc)` crash tables & degenerate currents:** All 5 fail on `unseen_topology` (`0.0%` `s40` across ALL 5!), crashing on `nfp ∈ {1, 6}` and `nc ∈ {2, 3, 9, 10}` (`17–22 / 64` crashes; `kokoslocke_v007` silently returned `(8, 15)` on 3 shapes with `nc ∈ {9, 10}` — `quasr_0157440`, `quasr_0158488`, `quasr_0161122` — before our strict output-shape contract assertion caught it; `tennyson_coilnewton` emitted exact all-zero currents `raw_cur = 0.0` yielding `fe = NaN` on `quasr_1602178_unseen_topology`, `nfp=4, nc=2`).
3. **"Fake `1.000`" unlinked / cusp OOD solutions caught only by v1.1 gates:** `ahernandez_net_lm` scores `strict = True (1.000)` while **failing Gauss linking (`Lk = False`)** on 4 OOD shapes (`desc_reactor_qa` at `s0/s40`, `desc_precise_qa` `s40`, `quasr_0198102` `s40`, `quasr_2494892` `s40`), and `nannaqin_ctbv_var` scores `1.000` while failing `anti_cusp_ok` on `desc_estell` (`s0/s40`) and `Lk = False` on `quasr_1916338` (`s40`).
4. **Honest credit on `DESC-7`:** `tennyson_coilnewton` solves **`6 / 7`** (`HSX`, `Precise QA`, `Precise QH`, `ESTELL`, `Reactor QA`, `ARIES-CS`, missing only `NCSX` at `0.94`) after `+40 LM` (`0.992` mean, `20.0 ms`, `100% SI/Lk`, evaluated at its native `coil_order = 10` vs `7` for baselines), demonstrating that an in-graph trust-region Gauss–Newton solver genuinely transfers when `(nfp, nc)` lies in-support and `(5, 9)` modes capture most of the boundary.

---

## 4. Strategic Takeaways for Proxima Fusion & Engineering Lessons to Borrow

1. **Two orthogonal engineering regimes — not a direct conflict:**
   - The `CoilStellaration-Bench` leaderboard has converged to **hyper-specialized fixed-`(5, 9)` vacuum QI in-graph Newton/LM solvers** (`1.85–171 ms`, `98–100%` ID). Trying to out-race `CoilNewton-Swift` (`1.85 ms` 1-core CPU) on fixed-`(5, 9)` vacuum QI is a dead end for a generative physics project.
   - Conversely, **zero** leaderboard leaders solve Jan-Hendrik's real Proxima engineering workflow: arbitrary `(M, N)` boundaries (`0/64` native), unseen `(nfp, nc)` (`0/14`), high-order shapes (`0–15%`), multi-basin exploration (`K=1` deterministic), finite-$\beta$ $B_n^{\text{target}}$, or zero-shot 3D reactor constraints (`0%` interface vs `62.1%` for `CA-AGLA v4` and `70.6% G-OOD` / `80.0% ref-10` for `v4-Explorer`).
2. **Three concrete CPU-speed tricks worth borrowing if Proxima ever needs a sub-50 ms ONNX tier for `CA-AGLA`:**
   - **8-bit block weight quantization** (used by `CoilNewton-Swift`, `Net-LM`, and `CTBV-Var` to pack `25–30M` weights into `< 48 MiB` with negligible accuracy loss).
   - **Cheap bound / classifier-gated early-exit** (`CoilNewton`'s coarse-map upper-bound check + `CoilNewton-Swift`'s gating classifiers skip refinement on ~72% of easy inputs).
   - **Precomputed trig / geometry tables** (`Trig = 0` in `CoilNewton-Swift`).
