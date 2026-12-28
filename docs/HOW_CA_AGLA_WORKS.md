# How `CA-AGLA v4` Works (The 3-Equation Whiteboard Guide)

`CA-AGLA v4` (**Constraint-Agnostic Adjoint-Guided Flow**) is a drop-in neural coilset initializer for arbitrary stellarator plasma boundaries (`DESC` and `SIMSOPT`) that generalizes zero-shot to **unseen plasma shapes** (`Geometry-OOD`), **unseen `(nfp, ncoils)` topologies**, **real finite-$\beta$ equilibria**, and **arbitrary unseen differentiable engineering constraints** (`Constraint-OOD`: 3D CAD ports, HTS EM force/field caps, ReBCO tape strain, coil planarity, composed constraints).

The entire Stage-2 constraint-solving operator lives in **one 466-line core** ([`lib/ca_agla_v4.py`](../lib/ca_agla_v4.py), `684` lines total including predictor, reusing [`lib/ca_agla.py`](../lib/ca_agla.py)'s shared Biot–Savart/constraint physics engine; **`1,746,432` parameters** — `2.5×` smaller than `CA-AGLA v3.5`'s `4,312,454`) and fits on a single whiteboard in **3 equations**.

---

## 1. The Big Picture (Two Stages, One Self-Contained `.npz`)

Given any stellarator-symmetric plasma boundary `(r_cos, z_sin)` of arbitrary Fourier order `(M, N)`, field periods `nfp`, desired unique coils `nc`, engineering clearances `[cc, cp, cv, fe]`, optional finite-$\beta$ plasma normal field $b_n^{\text{target}}$, and **any user-supplied differentiable constraints** $\mathbf{c}(C) \le \mathbf{0}$:

1. **Stage 1 — Fast 3D Surface-Cloud Flow Prior (`~12 ms` GPU):**
   - Evaluates the boundary directly on a resolution-agnostic 3D half-period surface point cloud `(xyz / R_0, n_hat, local_geom)` — **zero `(5, 9)` Fourier truncation**.
   - Runs a 3-NFE Rectified Flow prior (shared surface encoder from `AGLA-Flow v2.5`) to draw $K$ diverse candidate coilsets $\mathbf{x}^{(0)}$ in a local $SO(2)_z$-equivariant coil frame (`46` DOFs per coil: order-7 3D Fourier curve + log-current), then applies a dead-zone inboard-bore safety projection $\Pi_{\text{bore}}$.
2. **Stage 2 — 3-Equation Constraint-Agnostic Neural Operator ($M = 24$ steps, `62 ms` at $K=1$ / `546 ms` at $K=16$):**
   - **Structurally blind to what the constraints are** (verified bit-exact `0.0` invariance to raw `reqs[0..2]`).
   - Instead of memorizing constraint IDs, at each step $s = 0, \dots, 23$ it queries the exact physics engine for **two universal gradients** — the Biot–Savart normal-field gradient $\mathbf{g}_{\text{pde}}$ and the aggregate Augmented-Lagrangian constraint gradient $\mathbf{g}_{\text{con}}$ — and computes a guaranteed-safe step $\Delta \mathbf{x}^{(s)}$ using the 3 equations below.
3. **Exact 6-Gate Topological Guard (`< 2 ms` CPU):**
   - Lazily verifies Gauss linking (`|Lk(coil_i, axis)| == 1`, `Lk(coil_i, coil_j) == 0`), coils strictly outside plasma, zero self-intersection, anti-cusp speed ratio, and current balance before returning native `DESC` or `SIMSOPT` coils.

---

## 2. The 3 Equations of Stage 2 (`lib/ca_agla_v4.py`)

At step $s \in \{0, \dots, M-1\}$, the exact differentiable physics oracle evaluates:
- **PDE objective:** smooth max-normalized Biot–Savart normal-field error $J_{\text{pde}}(\mathbf{x})$ (against $b_n^{\text{target}}$, zero in vacuum) $\implies \mathbf{g}_{\text{pde}} = \nabla_{\mathbf{x}} J_{\text{pde}}$.
- **Constraint objective:** textbook Powell–Hestenes–Rockafellar Augmented Lagrangian (PHR-AL) over ALL active inequalities $\mathbf{c}(\mathbf{x}) \le \mathbf{0}$ (clearances + curvature + self-clearance + any user `@physical_constraint`):
  $$\mathcal{L}_{\text{con}}(\mathbf{x}; \boldsymbol{\lambda}, \rho) = \frac{1}{2\rho}\sum_i \Big(\max\big(0, \lambda_i + \rho\, c_i(\mathbf{x})\big)^2 - \lambda_i^2\Big) \implies \mathbf{g}_{\text{con}} = \nabla_{\mathbf{x}} \mathcal{L}_{\text{con}}.$$

From $(\mathbf{g}_{\text{pde}}, \mathbf{g}_{\text{con}})$ alone, `CA-AGLA v4` applies **3 equations**:

### Equation 1 — Symmetric Per-DOF Diagonal Preconditioning
Different coil harmonics ($k = 0 \dots 7$, currents vs. shape modes) and different unseen constraints (meters vs. Tesla vs. strain) span orders of magnitude in curvature. Both gradients pass through the **exact same 3-line unit-normalized diagonal EMA** (making it strictly invariant to $\rho$ jumps and constraint units):

$$\mathbf{u} = \frac{\mathbf{g}}{\max(\mathrm{rms}(\mathbf{g}), 10^{-4})}, \qquad \mathbf{v}^{(s+1)} = 0.80\,\mathbf{v}^{(s)} + 0.20\,\min(\mathbf{u}^2, 25),$$

$$\mathbf{d}_{\text{pde}} = -\tanh\!\left(\frac{f_e}{\tau_{\text{fe}}}\right)\,\mathrm{unit\_rms}\!\left(\frac{\mathbf{g}_{\text{pde}}}{\sqrt{\mathbf{v}_{\text{pde}} + 0.04}}\right), \qquad \mathbf{d}_{\text{con}} = -\tanh\!\left(\frac{c_{\text{gate}}}{\tau_c}\right)\,\mathrm{unit\_rms}\!\left(\frac{\mathbf{g}_{\text{con}}}{\sqrt{\mathbf{v}_{\text{con}} + 0.04}}\right)$$

with $\tau_{\text{fe}} = 0.003$ and $\tau_c = 0.012$. Near zero violation ($\tanh \to 0$), each direction smoothly turns itself off so feasible coils never jitter.

### Equation 2 — Compact Nonlocal Transformer + 1 Per-Coil GRU $\to$ One-Sided Safe Update
A lightweight **2-layer** Coil$\leftrightarrow$Surface Transformer ($d = 192$, 6 heads, $1.75\text{M}$ params) reads ONLY universal primal-dual signals — per-coil `188-D` $[\mathbf{x}, \mathbf{d}_{\text{pde}}, \mathbf{d}_{\text{con}}, \Delta\mathbf{x}_{\text{prev}}, 4\text{ grad scalars}]$, global `12-D` primal-dual state, and `3-D` surface normal-field residual $r_n$ — updates **one per-coil RMSNorm GRU hidden state** $\mathbf{h}^{(s)}$, and outputs just **two scalar step sizes** $(\alpha_{\text{pde}}, \alpha_{\text{con}}) \in (0, 2)^2$ per coil plus a learned nonlocal correction $\mathbf{r}_\psi \in \mathbb{R}^{N_c \times 46}$:

$$\Delta\mathbf{x}^{(s)} = \alpha_{\text{pde}}\,\Pi_{\mathbf{g}_{\text{con}} \le 0}(\mathbf{d}_{\text{pde}}) \;+\; \alpha_{\text{con}}\,\mathbf{d}_{\text{con}} \;+\; \Pi_{\mathbf{g}_{\text{con}} \le 0}(\mathbf{r}_\psi)$$

where $\Pi_{\mathbf{g}_{\text{con}} \le 0}(\mathbf{v}) = \mathbf{v} - w(c_{\text{gate}})\,\frac{\max(\langle \mathbf{v}, \mathbf{g}_{\text{con}}\rangle, 0)}{\|\mathbf{g}_{\text{con}}\|^2 + \epsilon}\,\mathbf{g}_{\text{con}}$ removes ONLY any component that points uphill into an active constraint violation.

- **Physical guarantee:** Because $\langle \mathbf{d}_{\text{con}}, \mathbf{g}_{\text{con}}\rangle \le 0$ per coil, $\Pi_{\mathbf{g}_{\text{con}} \le 0}(\mathbf{d}_{\text{pde}})$ removes uphill PDE components globally, and $\Pi_{\mathbf{g}_{\text{con}} \le 0}(\mathbf{r}_\psi)$ smoothly projects out uphill neural residual components via $w(c_{\text{gate}}) = \tanh(c_{\text{gate}} / 0.010)$, the operator structurally suppresses constraint sabotage even on constraints never seen during training (verified under adversarial residual bias in `tests/test_ca_agla_v4.py`).
- **Why the 1 GRU is essential:** A controlled 1-variable ablation at 5,000 steps proved that removing the GRU drops `Constraint-OOD-Bench v1.0` from **`56.1%` to `36.4%` (`-19.7 pp`)**. Without recurrence, a memoryless step cannot tell whether a constraint is stalling, oscillating, or trading off against Biot–Savart across steps; with just **one** RMSNorm GRU (`+222k` params), it learns quasi-Newton-like trajectory memory without any hand-engineered L-BFGS ring buffers.

### Equation 3 — Textbook PHR-AL Dual Update + Exact-$L_1$ Supervision (Training Only)
Every $n_{\text{inner}} = 4$ steps, the dual multipliers update by standard PHR-AL:

$$\lambda_i \leftarrow \mathrm{clip}\!\big(\max(0, \lambda_i + \rho\, c_i),\, 0,\, 80\big), \qquad \rho \leftarrow \min(2\rho, 200) \text{ if } c_{\max}^{(s)} > 0.75\,c_{\max}^{\text{prev}}.$$

During training (`11,000` steps, $W = 2$ truncated BPTT, `~2.4×` fewer steps than `v3.5`), the network is supervised ONLY on synthetic allowed auxiliary constraints (`ALLOWED_TRAIN_AUX_CONSTRAINTS`: random arc-length caps, outer $RZ$ cryostat boxes, current targets, $L_2$ RMS curvature, random latent balls, and synthetic low-$(m,n)$ odd $b_n^{\text{target}}$) with a per-constraint **Exact-$L_1$ Charbonnier / pseudo-Huber term**, $w_{\text{con}}\sum_i w_i\!\big((c_i^+)^2 + \beta_{L_1}(\sqrt{(c_i^+)^2 + 10^{-6}} - 10^{-3})\big)$ ($\beta_{L_1} = 0.45, w_{\text{con}} = 200$ default; $\beta_{L_1} = 0.50, w_{\text{con}} = 240$ in the `11k` `ca_agla_v4.npz` champion), so small `1%–5%` residual violations keep strong gradient signal all the way to strict `0`-slack feasibility. **Zero test constraints** (CAD ports, divertor ducts, LHA-2023 HTS EM forces, ReBCO tape strain, PCA planarity, or real DESC finite-$\beta$ equilibria) ever appear in training.

---

## 3. What We Deleted from `CA-AGLA v3.5` (And Why Deleting It Made It Better)

| Component in `CA-AGLA v3.5` | In `CA-AGLA v4` | Impact |
|---|---|---|
| 2-loop L-BFGS ring buffers (`S_hist, Y_hist, cnt, p1_qn, p1_perp`) | **Deleted** | Replaced cleanly by 3-line symmetric diagonal EMA + 1 GRU |
| Hardcoded 4-band harmonic masks (`_BAND_MASKS_NP`) & 12 band gates | **Deleted** | Replaced by **2 scalar step sizes** `(\alpha_pde, \alpha_con)` per coil |
| `103-D` `coil_ctx_geom` + `349-D` coil feature soup | **Deleted** | Replaced by clean `188-D` `[x, d_pde, d_con, dx_prev, 4 scalars]` |
| `35-D` step vector + `16-D` sinusoidal step embeddings | **Deleted** | Replaced by `12-D` primal-dual state |
| `3`-layer `d=256` Transformer (`4.31M` Stage-2 params; `2,327`-line `ca_agla.py` incl. physics engine & classical baselines) | **2-layer `d=192` (`1.75M` params, `466`-line Stage-2 core, reusing shared physics engine)** | **`+6.1 pp` `Constraint-OOD`, `+17.6 pp` doubly-OOD `G-OOD`, `+7.8 pp` `OOD-64 s40`, new `ID-60` & `DESC-1000` records!** |

---

## 4. Drop-In Usage (Identical API for `v3.5` and `v4`)

```python
from lib.learned_regcoil import LearnedRegcoil, physical_constraint

init = LearnedRegcoil("path/to/ca_agla_v4.npz")  # auto-detects v4 ("constraint" mode)
coilset, diag = init.init_from_desc(eq, ncoils=5, reqs=(0.30, 0.70, 3.5, 0.015))
```

Full quantitative benchmarks, ablations, and honest tradeoffs live in [`CA_AGLA_V4_REPORT.md`](CA_AGLA_V4_REPORT.md).
