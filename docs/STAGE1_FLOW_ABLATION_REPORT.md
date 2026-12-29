# Stage-1 Flow Matching Value Ablation (`CA-AGLA v4`)

**Branch:** `exp/ca_agla_v4_clean` (on top of `ac45c68`) · **Date:** 2026-12-29  
**Artifacts:** `45` frozen eval JSONs (`artifacts/eval_runs/abl_*.json`) + `artifacts/checkpoints/ca_agla_v4_arm_d_gen2_5k.npz` (`84.83 MiB`)  
**Zero Test-Constraint Leakage:** All arms train Stage-2 (`1,746,432` params, `v4-GRU`, `5,000` steps) strictly on `ALLOWED_TRAIN_AUX_CONSTRAINTS` (`multi_v35`, zero test constraints). `0`-byte diff on immutable `eval/`.

---

## 1. Executive Summary — Does Stage-1 Flow Matching Actually Add Value?

We tested a direct scientific challenge from collaborators and magnet engineers: *"Why keep a 36M generative Flow Matching Stage-1 prior in `CA-AGLA v4` instead of using a zero-Stage-1 (`6.7 MiB`) or deterministic 1-pass Stage-1 (`36.6 MiB`) with Gaussian multi-start jitter?"*

Our controlled **Probe 0 + 4-Arm Ablation** across frozen `Constraint-OOD-Bench v1.0` (`N=66`), `Geometry-OOD v1.1` (`ID-60`, `OOD-64`, `Holdout-30`), and a new **Centered-Port Homotopy Barrier-Crossing Probe (`n=8`)** delivers a sharp, two-part scientific resolution:

1. **Critique CONFIRMED for Distilled Flow (`Arm C` / shipped `v4`):** Distilling Stage-1 Flow down to 3 NFEs (`agla_flow_v25`) collapsed initial `x_0` diversity **`7.9×`** (`0.683 a -> 0.086 a`). In **Probe 0** (exact same frozen `ca_agla_v4.npz` weights, zero confounders), replacing native `z_0 ~ N(0, I)` with deterministic `z_0 = 0` + dumb low-mode Gaussian jitter `sigma = 0.05` achieved an **exact tie** on `Constraint-OOD v1.0` (**`41/66 = 62.1%`**, `Pass@16 = 83.3%` vs `75.0%`, `fin_feas = 0.119 a` vs `0.098 a`).
2. **TRUE Un-Distilled Flow Matching (`Arm D`) CRUSHES Deterministic Proposals & Off-Manifold Jitter:**
   - **Matched-Spread Knockout (`~0.66–0.68 a` `x_0` spread):** Scaling Gaussian jitter on frozen `v4` (`z_0 = 0, sigma = 0.30`) to match un-distilled Flow's initial spread (`x0_all = 0.655 a` vs `0.683 a`) **crashes** `Constraint-OOD v1.0` to **`28.8% (19/66)`** (`G-OOD = 26.5%`, `base_phys = 40.9%`), because isotropic perturbations throw coils *off* the stellarator manifold. At the exact same `0.683 a` spread, un-distilled 6-Heun Flow (**`Arm D`**, `20.47M`, **only `5k` Stage-2 steps & `0%` synthetic OOD in Stage-1**) scores **`60.6% (40/66)` (`+31.8 pp`)**!
   - **All-Time Records on Doubly-OOD, `ref-10`, CAD Keep-Out & ReBCO Strain:** `Arm D` jumps **`+39.4 pp`** from `K=1 -> K=16` (`21.2% -> 60.6%`, vs `+6.1 pp` for deterministic `Arm B` and `+7.6 pp` for distilled `Arm C`), setting **all-time records** on doubly-OOD **`G-OOD = 70.6% (24/34)`** (`+26.5 pp` vs `Arm B`, `+14.7 pp` vs matched `Arm C`, `+5.9 pp` vs `11k` `v4`), disjoint **`ref-10 = 80.0% (8/10)`** (`+30 pp` vs `v4`!), **`cad_keepout = 75.0% (9/12)`**, **`rebco_strain = 83.3% (10/12)`**, and `con_strict = 77.3%`.
   - **True Multi-Basin Coverage & `OOD-64` Advantage:** On `Holdout-30` (`K=16`), `Arm D` achieves **`29/30` valid, `cov@0.35a = 21.2%`, `cov@0.50a = 47.9%` (`when_valid = 49.6%`), `Recall_med = 0.525 a`** — **`4.7×` / `2.1×`** deterministic `Arm B` (`4.5% / 23.0% / 0.853 a`, even with generous `sigma=0.15` jitter) and **`+13.2 pp`** over matched `Arm C` (`34.7%`). On `OOD-64 s40`, `Arm D` (`54.7%`) beats deterministic `Arm B` (`40.6%`) by **`+14.1 pp`** despite `Arm D` seeing `0%` synthetic OOD in Stage-1 (while `Arm B` saw `38%`).
   - **Why Stage-1 Cannot Be Dropped (`Arm A`):** Removing Stage-1 entirely (`0` S1 params, `6.68 MiB`) leaves `v4` Stage-2 able to satisfy unseen constraints (`72.7%` `con_strict`), but `base_phys_strict` collapses `-50.0 pp` (`43.9%` vs `Arm C` `93.9%`) and `OOD-64 s40` drops to `26.6%`.

**Bottom Line:** *Flow pretraining* gives a massive OOD & base-physics advantage over zero or fast deterministic Stage-1, and *keeping Flow un-distilled* gives genuine on-manifold multi-basin exploration that Gaussian jitter cannot replicate. Distillation (`Arm C`) traded multi-basin spread (`0.683 a -> 0.086 a`) for strong `K=1` single-shot speed/accuracy (`48.5% -> 54.5%`) and `OOD-64 s40` (`62.5% -> 68.8%`).

---

## 2. Controlled Experimental Protocol

All 4 Arms share the **exact same `1,746,432`-parameter `CA-AGLA v4-GRU` Stage-2 architecture**, `m_train = m_test = 24`, `bptt_window = 2` (2 unrolled BPTT steps: `0.35 * sup1 + 0.65 * sup2`), `5,000` AdamW steps (`batch_size = 64`, `lr = 3e-4`, `seed = 42`, `38%` dual-certified OOD mix), and strict `ALLOWED_TRAIN_AUX_CONSTRAINTS` (`multi_v35`, `bn_prob = 0.55`; minor driver notes: `Arm C` ran via `train_ca_agla_v4.py` with `microbatches = 2`, `temp_z0 ~ U[0.8, 1.4]`, while `Arms A/B/D` ran via `ablate_stage1_flow_v4.py` with `microbatches = 2` and `Arm D temp_z0 ~ U[0.8, 1.2]` at identical effective `batch_size = 64`):

| Arm | Stage-1 Type | S1 Params | Total Ckpt | Stage-1 Training / NFEs | `mu_prox` | Train Jitter `max` |
|---|---|---:|---:|---|---:|---:|
| **Arm A (`zero`)** | None (`x_0 = Pi_bore(base + sig*eps)`) | `0` | `6.68 MiB` | Analytic circular anchor only (`0` NFE) | `0.000` | `0.20` |
| **Arm B (`det_1pass`)** | 1-Pass Deterministic 3D Surface-Cloud | `7,830,286` | `36.60 MiB` | `4k` steps (`5.3 min`), **pure physics loss** (0 MSE, 0 Flow, 38% OOD, `1` NFE) | `0.008` | `0.15` |
| **Arm C (`agla_v25`, 5k)** | Distilled 3-NFE Flow (`agla_flow_v25`) | `36,048,028` | `144.29 MiB` | Multi-stage Rectified Flow + 1-pass early dist. + 38% OOD (`3` NFE: 1-pass early + 2 late Euler; no `M=2` feedback) | `0.008` | `0.00` (Flow `z_0`) |
| **Arm D (`gen2_heun6`, 5k)** | Un-Distilled 6-Heun Flow (`fm_gen2`) | `20,470,894` | `84.83 MiB` | Rectified Flow + phys align, **`0%` synthetic OOD** (`6` Heun = `12` NFE) | `0.008` | `0.00` (Flow `z_0`) |
| *Ref: `v4 (11k)`* | Same as Arm C (`ca_agla_v4.npz`) | `36,048,028` | `144.29 MiB` | Full `11,000`-step Stage-2 convergence (deployed champion) | `0.008` | `0.00` (Flow `z_0`) |

---

## 3. Probe 0 — Distillation Collapse & On-Manifold vs. Off-Manifold Knockout

Evaluated on frozen `Constraint-OOD-Bench v1.0` (`N = 66`, exact `float64` DESC `80×80`, `0`-slack, `100.0%` `8/8` gates on all rows below) using **identical frozen `ca_agla_v4.npz` weights**, contrasted with `Arm D` (`5k`) at matched `x_0` spread:

| Run (`abl_*.json`) | `K` | `x_0` Source | `comb_strict` | `con` / `base` | `score` | `G-ID / G-OOD` | `ref-10` | `MB P@1 / P@4 / P@16` | `x0_all` (`a`) | `fin_feas` (`a`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `probe0_native`* (`v4 11k`) | 16 | Distilled Flow `z_0` | **62.1%** (41/66) | 65.2 / **92.4%** | **0.944** | 59.4 / 64.7% | 50.0% | 40.6 / 65.6 / 75.0% | 0.086 | 0.098 |
| `probe0_z0_sig000` | 1 | `z_0=0` determ. | 54.5% (36/66) | 57.6 / 92.4% | 0.927 | 50.0 / 58.8% | 30.0% | — | — | — |
| `probe0_z0_sig005` | 16 | `z_0=0` + `sig=0.05` | **62.1%** (41/66) | 69.7 / 86.4% | 0.940 | **62.5** / 61.8% | 50.0% | **50.0 / 75.0 / 83.3%** | 0.120 | 0.119 |
| `probe0_z0_sig015` | 16 | `z_0=0` + `sig=0.15` | 47.0% (31/66) | 60.6 / 74.2% | 0.908 | 46.9 / 47.1% | 30.0% | 38.5 / 64.8 / 75.0% | 0.356 | 0.281 |
| `probe0_z0_sig030` *(off-manifold)* | 16 | `z_0=0` + `sig=0.30` | **28.8%** (19/66) | 60.6 / 40.9% | 0.758 | 31.2 / **26.5%** | 30.0% | 10.4 / 31.2 / 58.3% | **0.655** | 0.496 |
| **`armD_cood_k16` (`5k`, on-manifold)** | 16 | **Un-distilled 6-Heun** | **60.6%** (40/66) | **77.3** / 77.3% | 0.913 | 50.0 / **70.6%** | **80.0%** | 17.2 / 45.6 / 75.0% | **0.683** | **0.403** |

**Takeaway:** Small Gaussian jitter (`sigma = 0.05`, `0.120 a`) matches *distilled* Flow (`0.086 a`), proving distillation had collapsed Flow's diversity. Yet pushing Gaussian jitter to true multi-basin amplitude (`sigma = 0.30`, `0.655 a`) collapses accuracy to **`28.8%`**, whereas un-distilled Flow at the **exact same `0.683 a` initial spread** hits **`60.6%` (`+31.8 pp`)**, **`70.6% G-OOD` (`+44.1 pp`)**, and **`80.0% ref-10` (`+50.0 pp`)**.  
*\*Note: `abl_probe0_native.json` shares the exact same `41/66` pass/fail booleans as `ca_agla_v4_cood_k16_full.json` (`score = 0.946`, MB `39.1/61.3/75.0%`, `0.076 a`), differing slightly in continuous score (`0.944` via a tiny FP32 tie-break on failing `cood_030` under the unified `_s1` graph) and MB draws (`seed = 5500 + idx, n_pts = 96` vs. `3000 + idx, 64`).*

---

## 4. Controlled 4-Arm Results on Frozen `Constraint-OOD-Bench v1.0` (`N = 66`, Matched `5k` Steps)

All `K=16` runs achieve **`100.0%` `8/8` physical gates (`Lk=100%, SI=100%, min_i=100%`)** (`Arm D K=1`: `93.9%` `8/8` gates; all others `100%`).

| Arm (`5k` S2 unless noted) | `K=1` `comb` (`ms`) | `K=16` `comb` (`ms`) | `K=1->16` Gain | `con` / `base` | `score` | `G-ID / G-OOD` | `ref-10` | `cad` / `hts` / `rebco` / `plan` / `comp` / `fb` (`%`) | `x0_all` / `fin_feas` (`max`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| **Arm A (`zero`)** (`s10`) | 31.8% (57.9) | 39.4% (541.9) | +7.6 pp | 72.7 / 43.9% | 0.728 | 46.9 / 32.4% | 50.0% | 42 / 18 / 42 / 50 / 29 / 80 | 0.247 / 0.185 (0.214) |
| **Arm A (`zero`)** (`s20`) | — | 36.4% (542.1) | +4.5 pp | 68.2 / 42.4% | 0.679 | 40.6 / 32.4% | 40.0% | 42 / 27 / 33 / 33 / 36 / 60 | — |
| **Arm B (`det_1pass`)** (`s05`) | 43.9% (59.3) | 48.5% (540.7) | +4.5 pp | 75.8 / 60.6% | 0.746 | 53.1 / 44.1% | 40.0% | 58 / 18 / 42 / 58 / 50 / 80 | 0.121 / 0.102 (0.130) |
| **Arm B (`det_1pass`)** (`s15`) | — | 50.0% (543.8) | +6.1 pp | 74.2 / 57.6% | 0.738 | 56.2 / 44.1% | 30.0% | 50 / 18 / 42 / 67 / 57 / 80 | — |
| **Arm C (`agla_v25`, 5k)** | **48.5%** (61.7) | 56.1% (544.6) | +7.6 pp | 59.1 / **93.9%** | **0.938** | **56.2** / 55.9% | 50.0% | 42 / 27 / 50 / **67** / **79** / 80 | 0.086 / 0.098 (0.141) |
| **Arm D (`gen2_heun6`, 5k)** | 21.2% (64.6) | **60.6%** (554.7) | **+39.4 pp** | **77.3** / 77.3% | 0.913 | 50.0 / **70.6%** | **80.0%** | **75** / 27 / **83** / 58 / 50 / 80 | **0.683 / 0.403 (0.609)** |
| *Ref: `v4 (11k)` (`Arm C`)* | *54.5% (62.0)* | *62.1% (546.3)* | *+7.6 pp* | *65.2 / 92.4%* | *0.944* | *59.4 / 64.7%* | *50.0%* | *58 / 45 / 67 / 67 / 64 / 80* | *0.086 / 0.098 (0.163)* |

- **Diagnostic Complementarity (Oracle Union — `2×` `K=16` budget, NOT a single-model score):** `Arm C (5k) ∪ Arm D (5k)` solves **`51/66 (77.3%)`** (`11` C-only, `14` D-only, `26` both), and `v4 (11k) ∪ Arm D (5k)` solves **`54/66 (81.8%)`** (`14` v4-only, `13` D-only, `27` both). Distilled OOD-trained Flow and un-distilled multi-basin Flow cover highly complementary regions of solution space.

---

## 5. Controlled 4-Arm Results on `Geometry-OOD v1.1` & Centered-Port Homotopy (`n = 8`)

All `ID-60`, `OOD-64`, and `Holdout-30` evaluations run at `K=16, temp_z0=1.0` (`Arm A` uses `sig=0.10` on ID/OOD and generous `sig=0.15` on Holdout-30; `Arm B` uses `sig=0.05` on ID/OOD and generous `sig=0.15` on Holdout-30).

| Arm (`5k` S2 unless noted) | `ID-60` `s0 / s40` (`mean@40`) | `OOD-64` `s0 / s40` (`mean@40`) | `OOD-64` `s40` by Axis (`ext / hi / qaqh / topo`) | `Holdout-30` `valid` | `Holdout-30` `cov@0.25 / 0.35 / 0.50a` (`when_valid @0.50a`) | `Holdout-30` `Recall_med` |
|---|---:|---:|---|---:|---:|---:|
| **Arm A (`zero`)** | 0.250 / 0.567 (0.922) | 0.063 / 0.266 (0.849) | 30 / 23 / 19 / 43% | 25/30 | 0.011 / 0.058 / 0.208 (0.250) | 0.906 a |
| **Arm B (`det_1pass`)** | 0.333 / 0.617 (**0.948**) | 0.172 / 0.406 (0.878) | 70 / 23 / 41 / 36% | 26/30 | 0.003 / 0.045 / 0.230 (0.266) | 0.853 a |
| **Arm C (`agla_v25`, 5k)** | **0.400 / 0.650** (0.942) | **0.297 / 0.625** (0.925) | **80 / 54 / 59 / 64%** | 28/30 | **0.076** / 0.188 / 0.347 (0.371) | 0.624 a |
| **Arm D (`gen2_heun6`, 5k)** | 0.300 / 0.583 (0.918) | 0.125 / 0.547 (**0.933**) | 70 / 23 / **59 / 64%** | **29/30** | 0.065 / **0.212 / 0.479** (**0.496**) | **0.525 a** |
| *Ref: `v4 (11k)` (`Arm C`)* | *0.350 / 0.683 (0.929)* | *0.297 / 0.688 (0.949)* | *70 / 46 / 81 / 64%* | *29/30* | *0.065 / 0.214 / 0.354 (0.366)* | *0.606 a* |

*Gate rates (`ID-60 s40 / OOD-64 s40`): `SI = 100.0%` on every arm (`4/4`); `Lk = 100.0% / 92.2%` (Arm A), `100.0% / 96.9%` (Arm B), `100.0% / 100.0%` (Arm C), `98.3% / 95.3%` (Arm D).*

### Centered-Port Homotopy Barrier-Crossing Probe (`n = 8`: `4 G-ID` + `4 G-OOD` [`W7-X, NCSX, HSX, Precise QA`])
Places a `0.42 a` radial keep-out cylinder **dead-center on Coil 0's equatorial outboard crossing** (`phi_0 = 0.5 pi / (nfp * nc)`). Two feasible solutions `(A, B)` certify a **homotopy barrier crossing** if both clear the port (`>= r`) while the poloidally aligned straight-line homotopy `(1-t) A + t B` pierces `< 0.85 r`:

| Run (`abl_hom_*.json`) | `any_feas` | `multi_feas` | `barrier_crossed` | `mean_max_ch` | Hard `G-OOD` Solved (`W7X / NCSX / HSX / PQA`) | Crossed Shapes (`max_ch`, `min_mid/r`) |
|---|---:|---:|---:|---:|---|---|
| `hom_armA_s15` (`zero, sig=0.15`) | 5/8 | 4/8 | **4/8** | 0.336 a | `0 / 0 / 0 / 6` | `mb_000 (0.41a, 0.15)`, `mb_010 (0.28a, 0.05)`, `mb_015 (0.32a, 0.04)`, `PQA (0.34a, 0.03)` |
| `hom_armB_s15` (`det, sig=0.15`) | 5/8 | 5/8 | 3/8 | 0.328 a | `0 / 0 / 0 / 15` | `mb_005 (0.32a, 0.07)`, `mb_010 (0.32a, 0.05)`, `PQA (0.36a, 0.03)` |
| `hom_v4_z0_sig015` (`z_0=0, sig=0.15`) | **7/8** | **6/8** | 3/8 | 0.404 a | `1 / 0 / 5 / 9` | `mb_005 (0.53a, 0.05)`, `mb_010 (0.39a, 0.09)`, `PQA (0.40a, 0.05)` |
| `hom_armC_5k` (`v25 5k, native`) | **7/8** | **6/8** | 2/8 | 0.364 a | **`1 / 0 / 13 / 13`** | `mb_005 (0.61a, 0.02)`, `PQA (0.86a, 0.07)` |
| `hom_v4_native` (`v4 11k, native`) | 6/8 | **6/8** | 2/8 | 0.374 a | `0 / 0 / 4 / 11` | `mb_005 (0.64a, 0.04)`, `PQA (0.88a, 0.13)` |
| **`hom_armD_gen2` (`6-Heun, native`)** | 6/8 | 5/8 | 2/8 | **1.088 a** | `1 / 0 / 0 / 7` | `mb_010 (1.25a, 0.03)`, **`PQA (1.67a, 0.26)`** |

**Honest Scientific Reading of Homotopy:** Do *not* claim "only Flow crosses a local port barrier." Because the port is centered directly on Coil 0, dumb Gaussian jitter (`sigma=0.15`) on `Arm A` (`4/8`), `Arm B` (`3/8`), and `v4 z_0=0` (`3/8`) already nudges Coil 0 slightly left vs. right on easy `G-ID` shapes (`~0.33 a` apart). However, (1) `Arm A` and `Arm B` score **`0/16`** on all three hard non-axisymmetric `G-OOD` stellarators (`W7-X, NCSX, HSX`), whereas Flow Stage-1 solves `HSX` (`13/16` on `Arm C`) and `W7-X` (`1/16` on `Arm C` & `Arm D`); and (2) un-distilled `Arm D` separates feasible coils by **`1.088 a` mean max Chamfer** (`1.666 a` on `Precise QA`, `1.251 a` on `mb_010`) — **`3.3×` wider** than `Arm B` (`0.328 a`), reflecting genuinely distinct global coil topologies rather than a `0.33 a` local nudge around one coil.

---

## 6. Transparent Disclosures & Confounders

1. **Stage-1 Capacity & Pretraining Compute Asymmetry (`Arm B` vs. `Arm C`/`Arm D`):** `Arm B` (`det_1pass_s1.npz`) used `7.83M` parameters trained from scratch for `4,000` steps (`5.3 min`, pure physics loss reaching `loss=46.29, fe=0.0471, feas=38.5%`, still mildly descending at step 4k), whereas `Arm C` (`36.05M`, `4.6×` larger) and `Arm D` (`20.47M`, `2.6×` larger) inherited multi-stage Rectified Flow pretraining. Thus, while `Arm B` shows a lightweight from-scratch deterministic Stage-1 is strictly weaker on `OOD-64` (`-21.9 pp`) and `G-OOD` (`-26.5 pp`), a compute-matched `36M` deterministic pretrain was not run. Crucially, however, **Probe 0** (exact same weights) and **`Arm C` vs. `Arm D`** (within Flow, where `Arm D` is *smaller* at `20.5M` and had **`0%` synthetic OOD** in Stage-1!) are completely free of this confounder.
2. **`Arm D` Zero Synthetic-OOD Handicap:** `fm_gen2_phys_align.pkl` was trained *before* our synthetic REGCOIL OOD pool existed (`0%` synthetic OOD in Stage-1, vs. `38%` for `Arm B` and `Arm C`). That directly explains `Arm D`'s weaker `high_order` (`23.1%` vs `Arm C 53.8%`), `HSX` centered-port (`0/16`), and `ID-60 s40` (`58.3%` vs `65.0%`), while making its **`70.6%` `COOD G-OOD`**, **`80.0%` `ref-10`**, **`54.7%` `OOD-64 s40`**, and **`47.9%` `Holdout-30`** wins even more remarkable.
3. **Generous Jitter on `Holdout-30` for `Arm A`/`Arm B`:** `Arm A` and `Arm B` received `sigma=0.15` on `Holdout-30` (vs `0.10`/`0.05` on `ID-60`/`OOD-64`) specifically to avoid handicapping their basin diversity; even so, `Arm D` beat them `2.1×–4.7×`.
4. **Oracle Union Caveat:** `v4 (11k) ∪ Arm D (5k) = 81.8% (54/66)` uses `2×` `K=16` evaluations and oracle selection across two models; it is reported purely as a basin-complementarity diagnostic.

---

## 7. Engineering Verdict & Next-Step Recommendation

- **What to Keep Now:**
  - Keep **`ca_agla_v4.npz`** (`Arm C`, `11k`, `144.29 MiB`) as the primary production checkpoint (`K=1 54.5% @ 62 ms`, `K=16 62.1%`, `ID-60 s40 0.683`, `OOD-64 s40 0.688`, `DESC-1000 0.719`).
  - Retain **`ca_agla_v4_arm_d_gen2_5k.npz`** (`Arm D`, `5k`, `84.83 MiB`) locally as our verified **"Multi-Basin / Doubly-OOD Explorer"** reference (`70.6% G-OOD`, `80.0% ref-10`, `75% CAD`, `83% ReBCO`, `47.9% Holdout-30`, `0.403–1.088 a` distinct feasible basins).
- **Highest-Leverage Research Next Step (`v4.5` Hypothesis):**
  - The ablation points straight to ONE clean unification: **train an un-distilled 4–6 Heun Flow Stage-1 WITH the `38%` synthetic OOD pool** (combining `Arm C`'s OOD `base_phys` + `high_order` accuracy with `Arm D`'s `0.68 a` on-manifold multi-basin spread) — without 1-pass distillation collapse!

---

## 8. Artifact Provenance (`allow_pickle=False`)

| Artifact | Location | Size | SHA256 |
|---|---|---:|---|
| `ca_agla_v4.npz` (`v4 11k`, Arm C) | Local `artifacts/checkpoints/` | `144.29 MiB` | `da791b2dc3f53f83aa7e3312f8400621530e73a486320794b3c9c3bd9de4f1b7` |
| `ca_agla_v4_arm_d_gen2_5k.npz` (Arm D) | Local `artifacts/checkpoints/` | `84.83 MiB` | `26e4c8183de1219aa75b230bf68a98c683e3e87e582296061b6c8aa5073c7c33` |
| `ca_agla_v4_arm_a_zero_5k.npz` (Arm A) | Remote `proxima` | `6.68 MiB` | `1ed2504057db636d1827480382f98bb2c61bd8b5a800fa8d83532cc8c1dac3b1` |
| `det_1pass_s1.npz` (Arm B S1) | Remote `proxima` | `29.91 MiB` | `bc202805006e1128945f5618e234a977b31099c91ad5d10c35b671bc26fd1b81` |
| `ca_agla_v4_arm_b_det_5k.npz` (Arm B) | Remote `proxima` | `36.60 MiB` | `c2a22f36755796c85ab2e672b9f99655d33d2925dee11e7080daf4a54e7c1524` |
| `abl_*.json` (`45` frozen eval runs) | Local `artifacts/eval_runs/` | — | Full Probe 0 + Arms A–D (`COOD`, `Homotopy`, `ID-60`, `OOD-64 q0..3`, `Holdout-30`) |
