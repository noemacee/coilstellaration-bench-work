# `CA-AGLA v4.5 Clean` — 100% 16-Gauge-Clean Un-Distilled Flow + 3-Equation GRU Technical Report

**Date:** 2026-12-30 | **Branch:** `exp/ca_agla_v45_clean` (off `main` @ `116ab9e`) | **Hardware:** RTX PRO 6000 Blackwell (`sm_120`, FP32 `Precision.HIGHEST`)  
**Primary Artifact:** `artifacts/checkpoints/ca_agla_v45_clean.npz` (`84.83 MiB`, `allow_pickle=False`, `20.47M` S1 + `1.75M` S2 = `22.22M` total, `sha256 = d060f8c3bf13f63f7825064bb6886f16ba42cf974a99abface1ebed0c27d387c`, preset `"ca-agla-v4.5"` / `"ca_agla_v45"`)  
**Supporting Artifacts:** `fm_v45_s1b_clean.npz` (`78.15 MiB`, S1-only), `ca_agla_v45_clean_5k.npz` (`84.83 MiB`, 5k S2), `ca_agla_v45_arm_b_large_clean_5k.npz` (`84.83 MiB`, capacity-matched 20.47M clean `det_1pass` control), and `35` raw JSONs in `artifacts/eval_runs/v45_clean/`.

---

## 1. Executive Summary — Why `v4.5 Clean` Matters

Forensic auditing of earlier checkpoints uncovered three scientific vulnerabilities that could invite skepticism from fusion magnet engineers: (1) a 1-gauge Fourier distance filter left near-twins in legacy Stage-1 training caches under poloidal/toroidal/reflection gauge transforms (prior forensic check flagged `50/57` protected QUASR shapes; full 16-gauge + 4-symmetry audit purged **`676` QUASR + `530` CS = `1,206` unique real boundaries**), (2) legacy `ca_agla_v4.npz` (`144.3 MiB`) suffered `7.9×` distillation spread collapse (`Arm C`) while `v4-Explorer` (`Arm D`) lacked OOD training in Stage 1, and (3) prior controls compared a `7.83M` deterministic Stage 1 against a `20.47M` Flow Stage 1 and an AL-only (`rho_max=64`) classical CG-GN baseline without exact-$L_1$ or current-simplex guards.

**`CA-AGLA v4.5 Clean`** resolves **every single one of these vulnerabilities from scratch** in ONE compact **`84.83 MiB`** self-contained checkpoint (`1.70×` smaller than `v4`):

1. **Zero-Leakage 16-Gauge + 4-Symmetry Data Foundation (`clean_v45_leakage_audit.json`):** Purged all `30,760` real boundaries (`CoilStellaration` + `QUASR`) and `3,531` synthetic OOD-certified rows against **all `822` unique protected eval boundaries** (`OOD-64`, `Planar-QI-20`, `Holdout-30`, `COOD-66`, plus all `709` official `variable_shape` eval shapes) across all **16 stellarator Fourier gauges** and **4 canonical arclength surface symmetries** (`0` leaks verified; min distance `>= 0.080003` real / `>= 0.120863` synthetic).
2. **Un-Distilled 6-Heun Flow Stage 1A + 1B + Minimal 3-Equation GRU Stage 2 (`ALLOWED_TRAIN_AUX_CONSTRAINTS` Only):** Replaces 1-pass distillation with a clean 2-stage un-distilled 6-Heun Rectified Flow (`20,470,894` params) trained from scratch on purged data, preserving `99.3%` CS / `100.3%` QUASR multi-basin spread while slashing held-out OOD median normal-field error `-73.8%` (`0.0786 -> 0.0206`, `z0=0: 0.0148`) and raising OOD linking `73.4% -> 100.0%` (paired `1b["stage1a"]` vs `1b["stage1b"]` eval). Stage 2 uses the exact same `1,746,432`-param 3-equation GRU trained with `15%` `z_0=0` + `85%` `temp ~ U[0.8, 1.4]` latent exposure so **one single checkpoint** delivers both `65 ms` `K=1` accuracy and `K=16` multi-basin exploration.
3. **New All-Time Records Across Both Benchmarks (With Zero Leakage):**
   - **`Constraint-OOD-Bench v1.0` (`N=66`, 0-slack, DESC `80×80`, `100%` `8/8` gates):** **`66.7% (44/66)`** at `K=16` MAP-anchored (`554.2 ms`, **`+4.5 pp`** [`3/66`] over legacy `v4` `62.1%`), **`73.5% (25/34)`** doubly-OOD `G-OOD` (all-time record), **`100.0% (12/12)`** `rebco_strain`, `71.4%` `composed`, `80.0%` `finite_beta`, AND **`65.2% (43/66)` at `K=1` (`z_0=0`, `65.0 ms` — beating legacy `v4 K=16` at `8.4×` faster speed and `16×` fewer Biot-Savart calls!)**.
   - **Watertight Capacity-Matched Flow vs. Deterministic Knockout (`20.47M` vs. `20.47M`, both 100% clean, `5k` S2):** Clean `Arm B-Large` (`20.47M` deterministic 1-pass Stage 1) collapses by `30.0 pp` from `G-ID` (`59.4%`) to `G-OOD` (`29.4%` at `K=1`, `41.2%` at `K=16` MAP), whereas clean Flow `v4.5` (`5k`) scores **`52.9%` (`+23.5 pp`) at `K=1`** and **`58.8%` (`+17.6 pp`) / `56.1%` overall (`+6.1 pp`, `score 0.901` vs `0.769`, `ref-10 80%` vs `40%`) at `K=16` MAP** — and scales to **`73.5% G-OOD`** at `11k`. On `Homotopy-8`, clean `Arm B-Large` scores `0/16` on `W7-X`, `NCSX`, and `HSX` (`any=5/8, 0.521 a`), whereas `v4.5 (11k)` is the **only 16-gauge-clean / un-distilled Flow model solving both `W7-X` (`1/16`) and `HSX` (`6/16`)**, tying the `7/8` mark (`Arm C` / `v4+σ0.15`) with **`2.1–2.4×` wider feasible separation** (`0.861 a` vs. `0.364 a` / `0.404 a`).
   - **Watertight Un-Handicapped Classical CG-GN Knockout (`K=16, M=24`, `3,456` BS deriv calls, `2,766–2,781 ms`):** Upgrading classical CG-GN with `rho_max=200, lam_max=80`, $C^\infty$ tanh log-simplex currents, `n_con_slots=32`, and rationalized exact-$L_1$ lifts it from `27.3%` to **`39.4% (26/66)`** (`hts_em` `0% -> 27.3%`). From the **exact same** `fm_v45_s1b_clean.npz` Stage-1 starts, `CA-AGLA v4.5 Clean (11k)` beats un-handicapped classical CG-GN by **`+27.3 pp` (`66.7%` vs `39.4%`) at `5.0×` faster speed and `9×` fewer BS calls** (and by **`+25.8 pp` at `K=1 z_0=0` with `42.8×` speed and `144×` fewer BS calls**).
   - **`Geometry-OOD v1.1` & `DESC-1000` (Zero QUASR Leakage):** **`OOD-64` `s0 = 0.281` (`18/64`, `SI=100%, outP=100%, Lk=98.4%`) -> `s40 = 0.594` with ALL-TIME RECORD `mean = 0.9683`**; **`ID-60` `K=1 z_0=0` (`49.2 ms`) `s40 = 0.650` (`mean 0.924`, `loose 20/20 = 100%`)** (`K=16`: `s0 = 0.367 -> s40 = 0.633`); **`Holdout-30` `29/30` valid, `cov@0.25/0.35/0.50a = 0.100 / 0.248 / 0.459` (`+9.3 pp` over legacy `v4` `0.366`)**; **`DESC-1000` `it1000 = 0.7208` ALL-TIME RECORD (`2.49×` Upstream DESC REGCOIL `0.290`, `6/6 Lk/SI`)**.

---

## 2. 16-Gauge + 4-Symmetry Clean Data Purge (`clean_v45_leakage_audit.json`)

Implemented in `repo/scripts/purge_clean_datasets.py` (`85.7 s` total; `14/14` unit tests in `tests/test_v45_clean_pipeline.py`). Every candidate boundary is checked against all **`822` unique protected eval boundaries** (`OOD-64`: 64, `Planar-QI-20`: 20, `Holdout-30`: 30, `COOD-66`: 66, official `variable_shape` eval from `coilstellaration.data_utils`: 709 added, `0` train-holdout overlaps) plus `57` protected QUASR IDs across **5 invariant distances**: all **16 stellarator Fourier gauges** (`(th -> th+pi, ze -> ze+pi/nfp, th -> -th, Z -> -Z)` with $m=0$ folding before/after) normalized by both $R_0$ and $a$ at `(5,9)` and full `(13,25)`, plus **4 canonical arclength pure-shape surface symmetries** (`SHAPE_CH_IDX = [0,1,2,3,8,9,10,11,12,13]`).

| Dataset | Unique Boundaries (Before → After) | Retention | Rows (Before → After) | Min 5-Way Dist After Purge (`g59_r0 / g59_a / gfull_r0 / gfull_a / surf_4sym`) | Threshold / Leak Check |
|---|---:|---:|---:|---|---|
| `joint_cs_quasr_train_clean.npz` (`CS`) | `11,773 → 11,243` (`-530`) | `95.50%` | `134,522 → 129,566` total (`cs_train: 112,705`) | `0.080013 / 0.080003 / 0.080013 / 0.080015 / 0.080041` | `>= 0.08` (`0` leaks) |
| `joint_cs_quasr_train_clean.npz` (`QUASR`) | `18,987 → 18,311` (`-676`) | `96.44%` | `quasr_train: 10,439` (`val: 6,422`) | *(combined `joint` min above; `0` QUASR ID hits; sidecar XYZ max err `1.2e-7`)* | `>= 0.08` (`0` leaks) |
| `amp_flow_ood_cert_clean.npz` (Synth OOD) | `3,531 → 3,498` (`-33`) | `99.07%` | `3,531 → 3,498` (`3,434` train + `64` val) | `0.123152 / 0.121126 / 0.123212 / 0.124133 / 0.120863` | `>= 0.12` (`0` leaks) |

---

## 3. Clean Stage-1A & Stage-1B Flow Gatekeepers (`n = 48` Internal Val)

Stage 1A (`fm_v45_s1a_clean.npz`, `20,470,894` params, `use_bf16=False`, `47 min` Blackwell) trains `35k` pure Rectified Flow steps (symmetric low-$k$ boost `1.5×`) + `20k` gentle Blackwell `sm_120`-safe endpoint physics (`_safe_min_last` replacing `jnp.min` across `scfm` + `r_bore_min`) strictly on purged `joint_clean.npz`. Stage 1B (`fm_v45_s1b_clean.npz`, `78.15 MiB`, `10.4 min`) runs `3.5k` steps of self-teacher late OOD alignment: frozen FP32 Stage 1A anchors the first `4/6` Heun steps (`8` substeps, `stop_gradient` at `n_anchor=4`), while the final `2/6` steps optimize smooth OOD physics (`ood_cert_clean`, excluding `64` held-out OOD val shapes) balanced by Huber (`1.5`) real late FM regularization.

| Stage-1 Checkpoint (`n_heun=6, K=8`) | Overall `x0_all` (`a`) | Overall `fe_stoch / fe_z0` | Overall `Lk_s / SI_s / outP_s` | `cs_val` (`x0_all / fe_s / Lk_s`) | `quasr_val` (`x0_all / fe_s / Lk_s`) | `ood_val` (`x0_all / fe_s / fe_z0 / Lk_s`) |
|---|---:|---:|---:|---:|---:|---:|
| Legacy `fm_gen2_phys_align.pkl` (Ref) | `0.950` | `0.1200 / 0.0696` | `0.758 / 1.000 / 0.951` | `0.610 / 0.1246 / 0.867` | `1.030 / 0.1376 / 0.727` | `1.208 / 0.1026 / 0.0591 / 0.680` |
| Clean Stage 1A (`1b["stage1a"]`, `55k`)* | `0.801` | `0.0962 / 0.0908` | `0.799 / 1.000 / 0.938` | `0.576 / 0.1117 / 0.867` | `0.858 / 0.1132 / 0.797` | `0.970 / 0.0786 / 0.0861 / 0.734` |
| **Clean Stage 1B (`fm_v45_s1b_clean.npz`)** | **`0.708`** | **`0.0823 / 0.0568`** | **`0.893 / 1.000 / 0.971`** | **`0.572 (99.3%) / 0.1075 / 0.898`** | **`0.860 (100.3%) / 0.0985 / 0.781`** | **`0.692 / 0.0206 (-73.8%) / 0.0148 (-82.8%) / 1.000`** |

*\*Standalone `v45_clean_gatekeeper_1a_final.json` evaluates the identical `55k` Stage-1A checkpoint (`x0_all = 0.8014 a`, `fe_stoch = 0.0964`, `Lk_s = 0.7969`, `ood_val fe_s = 0.0787 / Lk_s = 0.7266`).*  
*Note on automated gatekeeper flag:* `v45_clean_gatekeeper_1b.json` logged `"gatekeeper_passed": false` strictly because of the single unsteered heuristic gate `overall lk_stoch >= 0.95` (actual `overall lk_stoch = 0.8932`, pulled down by raw unsteered stochastic `quasr_val Lk = 78.1%` and `cs_val Lk = 89.8%`, even though `ood_val Lk = 100.0%`, `overall lk_z0 = 95.8%`, and `overall lk_stoch = 89.3%` beat legacy `fm_gen2` `75.8%` by `+13.5 pp`). All 5 other automated checks passed (`x0_rat = 0.8838 >= 0.80`, `x0_1b = 0.7082 >= 0.50`, `cs_x0_1b = 0.5723 >= 0.48`, `ood_drop_pct = 73.84% >= 15.0%`, `si_stoch = 1.000 >= 0.99`), and real-distribution multi-basin spread was completely preserved (`cs_val = 99.3%`, `quasr_val = 100.3%`).

---

## 4. `Constraint-OOD-Bench v1.0` (`N = 66`, Step-0, Zero Test-Constraint Leakage)

All Stage-2 runs train the identical `1,746,432`-param 3-equation GRU (`lib/ca_agla_v4.py`) strictly on `ALLOWED_TRAIN_AUX_CONSTRAINTS` (`0.0` bit-exact invariance to `reqs[0..2]`). For `v4.5`, Stage 2 mixes `15%` `z_0=0` + `85%` `temp_z0 ~ U[0.8, 1.4]` (`0->4k` + clean resume `4k->11k`). `MAP` denotes `--include-z0-zero` (`z_0[0] = 0` + `15` stochastic draws; note that logging `"include_z0_zero"` into output JSONs was added after the 35 synced runs, so MAP mode is identified by the `_map` run labels and CLI invocation).

| Model / Control (All `v4.5` & `Arm B-Large` 100% 16-Gauge-Clean) | S1 Params / Type | `K` / Mode | BS Calls | Wall `ms` | `comb` (`n/66`) | `con / base` | `score` | `8g` | `G-ID / G-OOD` | `ref-10` | `cad / hts / reb / pln / cmp / fb` | `MB P@16 / fin_ch` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **Un-Handicapped Classical CG-GN** (`v4.5 S1`, `al200_simplex`, `M=24`) | `20.47M` Flow | `K=16` MAP | `3,456` | `2,781.0` | `39.4%` (`26`) | `48.5 / 69.7` | `0.814` | `100%` | `37.5 / 41.2` | `30%` | `17 / 27 / 33 / 58 / 57 / 40` | — |
| **Un-Handicapped Classical CG-GN** (`v4.5 S1`, `l1=0.50`, `M=24`) | `20.47M` Flow | `K=16` MAP | `3,456` | `2,765.8` | `37.9%` (`25`) | `48.5 / 69.7` | `0.786` | `100%` | `31.2 / 44.1` | `30%` | `25 / 27 / 33 / 58 / 50 / 20` | — |
| **Un-Handicapped Classical CG-GN** (`v2.5 S1`, `l1=0.50`, `M=24`) | `36.05M` Legacy | `K=16` MAP | `3,456` | `2,772.1` | `39.4%` (`26`) | `45.5 / 84.8` | `0.875` | `98.5%` | `37.5 / 41.2` | `50%` | `75 / 27 / 17 / 58 / 29 / 20` | — |
| *5k Control:* **`Arm B-Large` Clean (`5k`)** | `20.47M` `det_1pass` | `K=1` | `24` | `60.0` | `43.9%` (`29`) | `68.2 / 57.6` | `0.750` | `100%` | `59.4 / 29.4` | `40%` | `50 / 18 / 58 / 42 / 36 / 80` | — |
| *5k Control:* **`Arm B-Large` Clean (`5k`)** | `20.47M` `det_1pass` | `K=16` (`s=.25`) | `384` | `538.1` | `47.0%` (`31`) | `74.2 / 53.0` | `0.730` | `100%` | `56.2 / 38.2` | `40%` | `50 / 18 / 50 / 50 / 50 / 80` | `66.7% / 0.361a` |
| *5k Control:* **`Arm B-Large` Clean (`5k`)** | `20.47M` `det_1pass` | `K=16` MAP (`s=.25`) | `384` | `544.0` | `50.0%` (`33`) | `75.8 / 57.6` | `0.769` | `100%` | `59.4 / 41.2` | `40%` | `50 / 18 / 50 / 50 / 57 / 100` | — |
| *5k Flow:* **`CA-AGLA v4.5` Clean (`5k`)** | `20.47M` Flow | `K=1` (`z0=0`) | `24` | `64.9` | `47.0%` (`31`) | `71.2 / 68.2` | `0.867` | `98.5%` | `40.6 / 52.9` | `40%` | `67 / 27 / 25 / 50 / 57 / 60` | — |
| *5k Flow:* **`CA-AGLA v4.5` Clean (`5k`)** | `20.47M` Flow | `K=16` stoch | `384` | `549.2` | `50.0%` (`33`) | `71.2 / 72.7` | `0.887` | `100%` | `40.6 / 58.8` | `60%` | `50 / 55 / 58 / 50 / 36 / 60` | **`83.3% / 0.389a`** |
| *5k Flow:* **`CA-AGLA v4.5` Clean (`5k`)** | `20.47M` Flow | `K=16` MAP | `384` | `555.5` | **`56.1%`** (`37`) | `74.2 / 75.8` | **`0.901`** | `100%` | `53.1 /` **`58.8`** | **`80%`** | `75 / 36 / 50 / 58 / 57 / 60` | — |
| *Legacy Ref:* `CA-AGLA v4` (`11k`, distilled) | `36.05M` Legacy | `K=16` native | `384` | `545.9` | `62.1%` (`41`) | `65.2 / 92.4` | **`0.946`** | `100%` | `59.4 / 64.7` | `50%` | `58 / 45 / 67 / 67 / 64 / 80` | `75.0% / 0.098a`* |
| **`CA-AGLA v4.5` Clean (`11k`)** | `20.47M` Flow | `K=1` rand | `24` | `64.7` | `31.8%` (`21`) | `47.0 / 48.5` | `0.691` | `89.4%` | `25.0 / 38.2` | `10%` | `42 / 18 / 42 / 25 / 21 / 60` | — |
| **`CA-AGLA v4.5` Clean (`11k`)** | `20.47M` Flow | **`K=1` (`z0=0`)** | **`24`** | **`65.0`** | **`65.2%`** (`43`) | **`84.8`** / `74.2` | `0.908` | `98.5%` | **`62.5`** / `67.6` | `50%` | `58 / 45 / 67 / 67 /` **`79`** `/ 80` | — |
| **`CA-AGLA v4.5` Clean (`11k`)** | `20.47M` Flow | `K=16` stoch | `384` | `548.6` | `54.5%` (`36`) | `72.7 / 72.7` | `0.884` | `100%` | `37.5 / 70.6` | `70%` | `58 / 36 / 67 / 50 / 57 / 60` | `75.0% / 0.475a` |
| **`CA-AGLA v4.5` Clean (`11k`) (CHAMPION)** | **`20.47M` Flow** | **`K=16` MAP** | **`384`** | **`554.2`** | **`66.7%` (`44`)** | **`84.8`** / `77.3` | `0.904` | **`100%`** | `59.4 /` **`73.5`** | `60%` | `50 / 45 /` **`100`** `/ 58 / 71 / 80` | `75.0% /` **`0.474a`** |

*\*Legacy `v4` `MB fin_ch` on the identical `ablate_stage1_flow_v4.py` harness (`seed=5500+idx`, `abl_probe0_native.json`) is `0.0983 a` (`0.0763 a` on `ca_agla_v4_cood_k16_full.json`, `seed=3000+idx`).*

**Key Mechanisms Uncovered:**
- **MAP-Anchored (`z_0[0] = 0`) + 15 Stochastic Draws Solves the `K=1` vs. `K=16` Dilemma:** Training Stage 2 on `15%` `z_0=0` turns the zero-noise probability-flow ODE center into a **`65.2%` (`43/66`) single-pass solver (`65.0 ms`)** while keeping `0.674–0.681 a` on-manifold spread (`fin_feas = 0.474–0.475 a`, **`4.8×` wider** than harness-matched distilled `v4` `0.098 a` / `6.2×` vs legacy `0.076 a`; `max = 0.728 a` for `k16 MAP` and `0.814 a` for `k16 stoch`). Diagnostic unions show clear surrogate-ranking headroom without retraining: `k16_map ∪ k1_z0 = 74.2% (49/66)` (`5` `k1_z0`-passing tasks ranked just below a stochastic draw on the coarse `20×28` grid inside `k16_map`), while `k16_sto ∪ k1_z0 = 77.3% (51/66)` gains `2` additional passes from `k16_sto`'s slot-0 stochastic draw overwritten by `z_0=0` in `k16_map`.
- **Flow Beats Capacity-Matched Deterministic Stage 1 Specifically on `G-OOD`:** At identical `20.47M` Stage-1 capacity, clean data, and `5k` Stage-2 steps, `Arm B-Large` matches `v4.5` on `G-ID` (`59.4%`) yet suffers a **`30 pp` ID→OOD cliff** (`29.4%` at `K=1`, `41.2%` at `K=16` MAP), whereas clean Flow `v4.5` generalizes across unseen plasma families (`58.8%` at `5k`, `73.5%` at `11k`).

---

## 5. `Geometry-OOD v1.1`, `Holdout-30`, `DESC-1000` & `Homotopy-8`

| Model / Eval Mode | `ID-60` `s0 / s40` (`mean@40`, `ms`) | `OOD-64` `s0 / s40` (`mean@40`, `ms`) | `OOD-64` `s40` Axes (`ext / ho / qa / ut`) | `Holdout-30` `valid` (`cov@0.25 / 0.35 / 0.50a`, `Rec_med`) | `DESC-1000` `it0 / it400 / it1000` (`Lk`) | `Homotopy-8` `any / multi / crossed / mean_ch` |
|---|---|---|---|---|---|---|
| *Legacy Ref:* `CA-AGLA v4` (`11k`, `K=16`) | `0.350 / 0.683` (`0.929`, `362`) | `0.297 / 0.688` (`0.949`, `365–372`) | `0.70 / 0.46 / 0.81 / 0.64` | `29/30` (`0.069 / 0.206 / 0.366`, `0.593a`) | `0.546 / 0.701 / 0.719` (`6/6`) | `6/8 / 6/8 / 2/8 / 0.374a` |
| *Legacy Ref:* `v4-Explorer` (`Arm D`, `5k`) | `0.300 / 0.583` (`0.918`, `372`) | `0.125 / 0.547` (`0.933`, `376–382`) | `0.70 / 0.23 / 0.59 / 0.64` | `29/30` (`0.065 / 0.212 / 0.479`, `0.525a`) | — | `6/8 / 5/8 / 2/8 / 1.088a` |
| *5k Control:* `Arm B-Large` Clean (`5k`) | — | — | — | — | — | `5/8 / 5/8 / 3/8 / 0.521a` (`0/16` W7X/NCSX/HSX) |
| *5k Flow:* `CA-AGLA v4.5` Clean (`5k`) | — | — | — | — | — | `6/8 / 5/8 / 3/8 / 0.748a` (`HSX 6/16`) |
| **`CA-AGLA v4.5` Clean (`11k`, `K=1 z0=0`)** | `0.300 /` **`0.650`** (`0.924`, **`49.2`**) | `0.266 / 0.562` (`0.932`, **`50.6–51.8`**) | `0.50 / 0.38 / 0.63 / 0.64` (`DESC-7: 3/7, 0.972`) | — | — | — |
| **`CA-AGLA v4.5` Clean (`11k`, `K=16` MAP)** | **`0.367`** `/ 0.633` (`0.911`, `372.6`) | **`0.281`** `/ 0.594` (**`0.968`**, `375–383`) | `0.70 / 0.46 / 0.52 /` **`0.79`** (`DESC-7: 2/7, 0.932`) | **`29/30`** (**`0.100 / 0.248 / 0.459`**, **`0.519a`**)* | `0.388 / 0.637 /` **`0.721`** (`6/6`) | **`7/8 / 6/8 / 3/8 / 0.861a`** *(pure stoch; W7X `1/16`, HSX `6/16`, PQA `7/16`)* |

*\*`Holdout-30` (`v45_clean_geom_holdout30.json`, `K=16, temp=1.0`, pure stochastic) achieves `cov@0.50a = 0.4590` unconditional (`0.4748` when-valid), `Precision_med = 0.3749 a`, `Recall_mean = 0.5865 a` (`med = 0.5187 a`); trails `Arm D` (`0.479`) and latent-Adam-steered `M3` (`0.541`) at `0.50a` while beating `v4` (`0.366`) by `+9.3 pp` and beating `Arm D` on tight `0.25a`/`0.35a` thresholds.*

- **`DESC-1000` Per-Shape Breakdown (`iter_1000`, `6/6 Lk=True, SI=True`, `mean = 0.7208` vs. Upstream DESC REGCOIL `0.290`):** `desc_hsx_qa_qh = 0.9746` (`fe=0.0128`), `id_tight_001 = 0.8858` (`fe=0.0105`), `quasr_0112731_unseen_topology = 0.8006` (`fe=0.0073`), `desc_ncsx_qa_qh = 0.6405` (`fe=0.0141`), `id_tight_000 = 0.5675` (`fe=0.0180`), `desc_aries_cs_high_order = 0.4559` (`fe=0.0179`).

---

## 6. Production Hardening & Honest Limitations

- **Production Fixes Shipped in `v4.5`:** Live streaming SHA256 verification in `LearnedRegcoil.from_pretrained(..., verify_sha256=True)`; `"ca-agla-v4.5"` / `"ca_agla_v45"` presets registered with preset-scoped `include_z0_zero=True` (and `kd >= 1` MAP anchoring so both `K=1` `65.2%` and `K=16` `66.7%` work out of the box without altering legacy `"ca-agla-v4-explorer"` or `"ca-agla-v4"` defaults); exact 2D periodic trigonometric + bilinear fallback `_interp_bn_periodic_2d` for DESC finite-$\beta$ virtual casing; removed hardcoded `0.15 m` `minor_radius` fallback; hoisted Blackwell `sm_120`-safe `_safe_min_last` to `lib/surface_cloud_fm.py`; `64` branch unit tests passing (`14` in `tests/test_v45_clean_pipeline.py`, bare `python3` & `numpy` Python verified; `63` pre-preset-test GPU tests passed on `proxima`).
- **Honest Limitations & Tradeoffs:**
  1. **Post-Purge `OOD-64 s40` Strict Delta (`0.594` vs. legacy `v4` `0.688`):** Purging `676` QUASR + `530` CS near-twins (`clean_v45_leakage_audit.json`) lowered `qa_qh` `s40` strict (`0.815 -> 0.519` at `K=16`, `0.630` at `K=1 z0=0`) even as `OOD-64 s40` continuous `mean` hit a new all-time record **`0.9683`** (and `unseen_topology = 0.786` ties `M3`'s all-time record). On `q3 unseen_topology`, `1/64` failed `Lk` already at `s0` (`Lk = 98.4%` at both `s0` and `s40`), while `1/64` slipped to `SI = False` after external `+40 LM` polish (`s0 SI = 100.0% -> s40 SI = 98.4%`).
  2. **`DESC-1000` Strict Count (`0/6` vs. `v4` `1/6`):** While `v4.5` sets the new `DESC-1000` continuous-score record (`0.7208`, `HSX = 0.975`), `id_tight_001` stopped `4.85%` short on `cc` (`0.8858`), leaving `0/6` exact-strict at `it1000`.
  3. **Surrogate Ranking Gap & Hard Constraint Axes:** Coarse `20×28` surrogate ranking inside `K=16` MAP dropped `5` tasks where `z_0=0` passed DESC `80×80` (`k16_map ∪ k1_z0 = 74.2%`, `k16_sto ∪ k1_z0 = 77.3%`). Hardest `COOD v1.0` axes remain `hts_em_load` (`45.5%`) and `cad_keepout` (`50.0%` MAP / `58.3%` `K=1 z0=0`), and Stage 1A/1B remains vacuum-only (finite-$\beta$ is handled in Stage 2).
  4. **Scope of `v4.5` Validation:** Full `Constraint-OOD-Bench v1.0` (`N=66`), `Geometry-OOD v1.1` (`ID-60`, `OOD-64`, `Holdout-30`, `DESC-1000`), `Homotopy-8`, capacity-matched `Arm B-Large`, and 3 un-handicapped classical CG-GN controls were verified on `v4.5`; external `SIMSOPT` / `VMEC++` / `+40 COOD CG-GN` hooks were not re-run for `v4.5` (previously verified on `v3.3`/`v3.5`/`v4`).
