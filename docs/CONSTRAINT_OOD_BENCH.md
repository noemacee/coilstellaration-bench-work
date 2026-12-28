# `Constraint-OOD-Bench v1.0` — A Dual-Certified, Zero-Slack Benchmark for Generalizable Stellarator Coil Design

> **Status:** **FROZEN v1.0** (2026-12-27) · **Suite:** `N = 66` dual-certified tasks (`32 G-ID` unseen holdout QI + `34 G-OOD` DESC built-ins & QUASR) across 6 reactor-grade constraint axes · **Harness:** [`eval/constraint_ood_bench.py`](../eval/constraint_ood_bench.py) · **Suite Artifact:** `constraint_ood_suite_v1.npz` (`1.6 MiB`, `sha256: 56dd154f1edb9471fa838af9df2799c34a59fa71625f64534227fe508961a018`)

---

## 1. Why `Constraint-OOD-Bench v1.0` Exists

Existing stellarator coil benchmarks (`CoilStellaration-Bench`, our frozen `Geometry-OOD v1.1`) test **Geometry-OOD**—whether an initializer generalizes across new plasma shapes `(M, N, nfp, nc)` under the fixed 4-tuple `[cc, cp, cv, fe]` in vacuum ($B_n^{\text{plasma}} = 0$). Yet in reactor magnet design (such as Proxima's *Stellaris*), **every design iteration introduces new engineering constraints that were never present during model training**: equatorial maintenance ports, vertical divertor pumping ducts, finite-build HTS peak surface field and Lorentz loads, ReBCO tape hard-way bending and torsional winding strain, quasi-planarity + conductor-length budgets, simultaneous multi-constraint trade-offs, and non-zero plasma-$\beta$ normal fields.

`Constraint-OOD-Bench v1.0` is a dual-certified benchmark for **Constraint-OOD generalization**—measuring whether a learned initializer or neural solver can adapt **zero-shot** (frozen weights, zero retraining) to unseen differentiable engineering constraints and unseen finite-$\beta$ targets across BOTH unseen in-distribution QI plasmas (`G-ID`) and out-of-distribution QA/QH/high-order/unseen-topology plasmas (`G-OOD`).

---

## 2. Benchmark Contract, Anti-Leakage Taxonomy & Physical Gates

### 2.1 Strict Train vs. Test Constraint Taxonomy (`ALLOWED` vs. `RESERVED`)
To prevent hidden task leakage when training Constraint-OOD models, [`eval/constraint_ood_bench.py`](../eval/constraint_ood_bench.py) enforces an explicit taxonomic split:
- **Allowed Training Auxiliary Constraints (`ALLOWED_TRAIN_AUX_CONSTRAINTS`):** `arc_length_cap_random`, `outer_RZ_cryostat_box_random`, `current_target_random`, `l2_rms_curvature_random`, `random_latent_ball`, `synthetic_low_mn_bn_odd`.
- **Reserved Strictly Test-Only Constraints (`RESERVED_TEST_ONLY_CONSTRAINTS` — NEVER trained on):**
  1. `cad_keepout_port_cylinder` (full-torus equatorial maintenance port cylinder)
  2. `cad_keepout_divertor_duct` (full-torus upper vertical divertor pumping duct)
  3. `hts_lha2023_bmax_and_lorentz_force` (Landreman–Hurwitz–Antonsen 2023 finite-build HTS peak surface field & Lorentz load)
  4. `rebco_centroid_frame_hard_bend_and_twist_strain` (singularity-free centroid-aligned ReBCO tape strain)
  5. `pca_max_dperp_planarity_with_length_budget` (3D PCA max out-of-plane excursion + strict conductor length cap)
  6. `real_desc_finite_beta_virtual_casing` (real DESC finite-$\beta$ equilibrium virtual-casing $B_{\text{plasma}}\cdot\hat{\mathbf{n}}$)
  7. `multi_constraint_compositions` (2–3 simultaneous unseen constraints)

### 2.2 Strict 0-Slack Grading & 8 Hard Physical Gates
Every candidate coilset is verified in **exact `float64`** on DESC `LinearGrid(80, 80)` (`coil_n = 200`, full-torus `2 * nfp * nc` expansion for all clearances and EM fields, using uniform `inst.minor_radius` across all 6 unseen constraint verifiers) with **zero slack** on `[cc, cp, cv, fe]` AND every active unseen constraint, plus **8 non-negotiable physical gates**:
1–7. All 7 frozen v1.1 physical gates (`|Lk(coil, axis)| == 1 & Lk(c_i, c_j) == 0`, `coils_outside_plasma`, exact 3D segment `no_self_intersection`, `anti_cusp`, `non_degenerate_B`, `current_balance <= 3.0 & net_eff >= 0.5`, `L/a <= 80`).
8. **Anti-Current-Collapse Gate (New in v1.0):** $\min_c |I_c| / I_{\text{rms}} \ge 0.40$ — enforced across all tasks (including pure finite-$\beta$ in both JAX and NumPy verifiers) to prevent cheating HTS $B_{\max}$ or Lorentz force limits by turning off a single coil.

### 2.3 Physics Formulations & Exact Zero-Recompile JAX Oracle
All 6 axes share a single fixed-shape JAX pytree `ConstraintSpec` (`active_mask[6], weights[6], port_geom[8], div_geom[8], em_caps[4], mech_caps[4]`) verified in [`tests/test_constraint_ood_bench.py`](../tests/test_constraint_ood_bench.py) (exact `value_and_grad` + `jvp` finite even on perfect circles, zero closure recompilation):
- **Axis 1 — 3D Full-Torus CAD Keep-Out (`cad_keepout`, `N=12`: 6 `G-ID`, 6 `G-OOD`):** Half-ray/capsule clearance evaluated over all `2 * nfp * nc` symmetry-expanded coils (catching mirror-coil intrusion!) for equatorial maintenance ports (`port_equatorial`, 6 tasks) and vertical divertor ducts (`divertor_duct`, 6 tasks), paired with an anti-ballooning coil-length upper guard (`1.24×`).
- **Axis 2 — Finite-Build HTS Electromagnetic Load (`hts_em_load`, `N=11`: 5 `G-ID`, 6 `G-OOD`):** Exact Landreman–Hurwitz–Antonsen (2023) circular winding-pack regularization $\delta^2 = e^{-1/2} r_{\text{wp}}^2$ (matching `simsopt.field.force.regularization_circ(r_wp)` bit-exact in unit tests) across all `2 * nfp * nc` coils, computing scale-invariant peak conductor surface field $\hat{B}_{\text{surf}}$ and peak Lorentz load $\hat{f}_L$.
- **Axis 3 — Centroid-Aligned ReBCO Winding Strain (`rebco_strain`, `N=12`: 6 `G-ID`, 6 `G-OOD`):** Analytical, singularity-free centroid frame $(\hat{\mathbf{t}}, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ with hard-way curvature $\kappa_{\text{hard}} a$, exact frame twist $\omega_t a$ (verified against $O(\Delta t^2)$ finite differences to `6.68e-6` and exact `0.0` on tilted planar loops), and combined strain metric $\eta_{\text{strain}} = \sqrt{(\kappa_{\text{hard}} a)^2 + (\omega_t a)^2}$.
- **Axis 4 — Quasi-Planarity + Strict Conductor Cost (`planar_cost`, `N=12`: 6 `G-ID`, 6 `G-OOD`):** Simultaneous PCA max out-of-plane excursion $\max_c d_{\perp,\max}/a$ cap (`<= 0.84×`) AND tight conductor length cap (`<= 1.08×`), blocking the degenerate trick of inflating coil perimeter to look flat.
- **Axis 5 — Composed Multi-Constraint Trade-Offs (`composed`, `N=14`: 6 `G-ID`, 8 `G-OOD`):** 2-way and 3-way simultaneous active constraints: `comp_port_planar` (4), `comp_em_strain` (4), `comp_port_em` (4), and 3-way `comp_port_planar_strain` (2 `G-OOD`).
- **Axis 6 — Real DESC Finite-$\beta$ Virtual Casing (`finite_beta`, `N=5`: 3 `G-ID` holdout QI at $\langle\beta\rangle = 3.1\text{--}3.3\%$ + 2 `G-OOD` `W7-X` [`2.0%`, `R0=5.52 m`] & `Precise QA` [`2.6%`]):** Exact DESC `compute_B_plasma` normal-field cancellation alone and combined with unseen geometric/mechanical constraints.

---

## 3. Dual Pre-Freeze Certification Proof (100% Gate A & 100% Gate B)

Every single one of the `66` frozen tasks passed **BOTH** pre-freeze gates before locking `constraint_ood_suite_v1.npz`:
- **Gate A (Certified Solvability — `66/66 = 100.0%`):** Each task stores an explicit verified witness coilset `C_cert` (generated by constrained PHR-AL CG-GN, independent of `CA-AGLA`) passing exact DESC `80×80` (`coil_n=200`), all `8/8` physical gates, and strict `0`-slack `[cc, cp, cv, fe]` + all active unseen constraints.
- **Gate B (Non-Triviality — `66/66 = 100.0%`):** BOTH unconstrained reference coils `C_ref` AND vacuum `AGLA-Flow v2.5` (`C_vac`) strictly fail the unseen constraint(s) (`0/66` pass rate!), with **minimum relative violation `18.0%` on `C_ref` and `19.7%` on `C_vac`** across the entire 66-task suite.

| Axis | Tasks (`G-ID / G-OOD`) | Gate A Witnesses (`vac / ref`) | Gate B Median Viol (`C_ref`) | Gate B Min Viol (`C_ref`) | Gate B Median Viol (`C_vac`) | Gate B Min Viol (`C_vac`) |
|---|---:|---:|---:|---:|---:|---:|
| **`cad_keepout`** | 12 (6 / 6) | 100% (`8 / 4`) | 82.7% | 41.5% | 73.0% | 52.5% |
| **`hts_em_load`** | 11 (5 / 6) | 100% (`9 / 2`) | 45.7% | 19.2% | 30.6% | 19.7% |
| **`rebco_strain`** | 12 (6 / 6) | 100% (`11 / 1`) | 235.8% | 34.3% | 43.5% | 32.3% |
| **`planar_cost`** | 12 (6 / 6) | 100% (`11 / 1`) | 92.1% | 29.3% | 38.9% | 23.0% |
| **`composed`** | 14 (6 / 8) | 100% (`13 / 1`) | 85.6% | 64.0% | 35.4% | 20.5% |
| **`finite_beta`** | 5 (3 / 2) | 100% (`4 / 1`) | 73.9% | 18.0% | 40.1% | 35.1% |
| **ALL (`N = 66`)** | **66 (32 / 34)** | **100% (`56 / 10`)** | — | **18.0%** | — | **19.7%** |

---

## 4. Baseline & Unified `CA-AGLA v3.5` Reference Scoreboard (`N = 66`, Exact DESC `80×80`, 8 Gates, 0-Slack)

| Method | Precision (Device) | BS Deriv Calls | Wall ms | `cad` (12) | `hts_em` (11) | `rebco` (12) | `planar` (12) | `comp` (14) | `fb` (5) | **ALL `comb_strict`** | **`comb_score`** | **8/8 Gates** |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `circular_offset` (Analytic) | FP64 (CPU) | 0 | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.000 | 100.0% |
| `regcoil_sweep` (Vacuum) | FP64 (CPU) | 0 | 1,563 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.012 | 97.0% |
| `agla_flow_v25` (Vacuum Learned) | FP32 (GPU) | 2 | 18 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | **0.0%** *(0/66)* | 0.337 | 97.0% |
| `stage1_arm_c2_f32` (`K=1, M=24` CG-GN) | FP32 (GPU) | 216 | 251 | 25.0% | 9.1% | 16.7% | 0.0% | 7.1% | 20.0% | **12.1%** *(8/66)* | 0.577 | 89.4% |
| `stage1_arm_c2_f32_k16` (`K=16, M=24` CG-GN) | FP32 (GPU) | 3,456 | 2,756 | 41.7% | 18.2% | 33.3% | 25.0% | 14.3% | 40.0% | **27.3%** *(18/66)* | 0.802 | 98.5% |
| `ca_agla_v33_k16` (`K=16, M=24`) | FP32 (GPU) | 384 | 572 | 50.0% | 9.1% | 50.0% | 41.7% | 21.4% | 20.0% | **33.3%** *(22/66)* | 0.878 | 100.0% |
| **`ca_agla_v35_k1` (`K=1, M=24`, Zero-Shot)** | FP32 (GPU) | **24** | **70.1** | 50.0% | 36.4% | **66.7%** | 58.3% | 42.9% | **80.0%** | **53.0%** *(35/66)* | 0.921 | **100.0%** |
| **`ca_agla_v35_k16` (`K=16, M=24`, Zero-Shot)** | FP32 (GPU) | 384 | 559 | **58.3%** | **45.5%** | 58.3% | **58.3%** | **50.0%** | **80.0%** | **56.1%** *(37/66)* | **0.939** | **100.0%** |

See [`CA_AGLA_V35_REPORT.md`](CA_AGLA_V35_REPORT.md) for full `+40` constrained CG-GN handoff (`66.7%` / `44/66`, `14.7×` REGCOIL), stratified `ref`-witnessed (`n=10`) anti-bias breakdown, external `SIMSOPT` L-BFGS-B verification (`n=12`), and `4/4` doubly-OOD 150-transit Poincaré + free-boundary `VMEC++` proofs.

---

## 5. Reproducibility & Honest Scope Disclosures

1. **Exact CLI:**
   - Suite build & dual certification: `python3 scripts/build_and_eval_constraint_ood_bench.py --mode build`
   - Full baseline evaluation: `python3 scripts/build_and_eval_constraint_ood_bench.py --mode eval_baselines`
   - Unit tests: `python3 -m unittest discover -s tests -p "test_c*.py" -v`
2. **Honest Scope & Known Limits:**
   - Frozen size is **`N = 66`** (`32 G-ID + 34 G-OOD`); 6 borderline tasks were excluded rather than relaxing Gate B (`>= 18.0%` `C_ref` / `>= 19.7%` `C_vac`).
   - `hts_em_load` uses the circular winding-pack LHA (2023) formula (`regularization_circ`); rectangular winding-pack aspect ratio & anisotropic critical-current $J_c(B,\theta)$ curves are natural v2.0 extensions.
   - Always report both `ALL (66)` and `ref`-witnessed (`10`) subsets when comparing `agla_flow_v25 + CG-GN` against new learned models.
