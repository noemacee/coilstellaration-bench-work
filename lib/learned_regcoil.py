"""Drop-In Topology-Guarded "Learned REGCOIL" Initializer for DESC & SIMSOPT Workflows.

Hardened production interface wrapping our 3D Surface-Cloud Conditional Flow-Matching
architecture (`lib/surface_cloud_fm.py`):
  1. Deterministic FP32 inference by default (`fp32=True`, zero bf16 Tensor Core jitter).
  2. Fast exact topological & physical gate filtering (`< 2 ms` per candidate on CPU):
       - Gauss linking (`|Lk(coil_i, axis)| == 1`, `Lk(coil_i, coil_j) == 0`)
       - Strictly outside plasma (`coils_outside_plasma`)
       - Zero intra-coil self-intersection (`no_self_intersection`)
       - Smooth parameterization (`anti_cusp_ok`, `min_spd_rat >= 0.18`)
       - Bounded currents (`current_balance_ok`, `max|I|/mean|I| <= 3.0`)
     Selection ALWAYS prioritizes topologically valid candidates before ranking by
     physics potential, with automatic retry (`fast` mode) and safe `circular_offset`
     fallback if every particle fails topology.
  3. Explicit input-contract validation (`sym=True`, `1 <= nfp <= 8`, `2 <= ncoils <= 12`).
  4. Native DESC `CoilSet` return (`init_from_desc`, `sample_basins_from_desc`) plus full
     per-call diagnostics (wall time, linking, self-clearance, coil length `L/a`, `d_perp/a`).
"""

from __future__ import annotations

import math
import pickle
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from eval import research_bench as rb
from lib import surface_cloud_fm as scfm


def validate_inputs(
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    reqs: np.ndarray,
    nfp: int,
    ncoils: int,
    sym: bool = True,
    max_nfp: int = 8,
    max_ncoils: int = scfm.NC_MAX,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate geometry & requirement contracts with clear errors for engineers."""
    if not bool(sym):
        raise ValueError(
            "LearnedRegcoil currently requires stellarator symmetry (`sym=True`). "
            "Non-stellarator-symmetric (`sym=False`) full-period clouds are not yet supported."
        )
    if not (1 <= int(nfp) <= int(max_nfp)):
        raise ValueError(f"Unsupported nfp={nfp}. Supported range is 1 <= nfp <= {max_nfp}.")
    if not (2 <= int(ncoils) <= int(max_ncoils)):
        raise ValueError(f"Unsupported ncoils={ncoils}. Supported range is 2 <= ncoils <= {max_ncoils}.")

    rc = np.asarray(r_cos, dtype=np.float64)
    zs = np.asarray(z_sin, dtype=np.float64)
    rq = np.asarray(reqs, dtype=np.float64).reshape(-1)
    if rc.ndim != 2 or zs.ndim != 2 or rc.shape != zs.shape or rc.shape[1] % 2 != 1:
        raise ValueError(f"Expected matching 2D Fourier arrays (M+1, 2N+1); got r_cos={rc.shape}, z_sin={zs.shape}.")
    if rq.shape != (4,):
        raise ValueError(f"Expected reqs of length 4 [req_cc, req_cp, req_cv, req_fe]; got shape {rq.shape}.")
    if not (np.all(np.isfinite(rc)) and np.all(np.isfinite(zs)) and np.all(np.isfinite(rq))):
        raise ValueError("Non-finite (NaN/Inf) entries in r_cos, z_sin, or reqs.")
    if np.any(rq <= 0.0):
        raise ValueError(f"All 4 target requirements must be strictly positive; got {rq.tolist()}.")
    return rc, zs, rq


def check_candidate_topology(
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    cur: np.ndarray,
    r_cos: np.ndarray,
    z_sin: np.ndarray,
    ax_xyz: np.ndarray,
    nfp: int,
    minor_radius: float,
    sym: bool = True,
    n_pts_lk: int = 48,
    n_pts_geom: int = 64,
    include_planarity: bool = True,
) -> dict[str, Any]:
    """Fast exact 6-gate topological & geometric sanity check (short-circuits on failure)."""
    if not (np.all(np.isfinite(cx)) and np.all(np.isfinite(cy)) and np.all(np.isfinite(cz)) and np.all(np.isfinite(cur))):
        return {
            "topo_ok": False,
            "linking_passed": False,
            "coils_outside_plasma": False,
            "no_self_intersection": False,
            "anti_cusp_ok": False,
            "current_balance_ok": False,
            "length_ok": False,
            "mean_length_over_a": float("nan"),
            "max_dperp_over_a": float("nan"),
        }

    # Cheapest checks first (currents, cusps, coil length) before heavier linking/segment checks!
    abs_i = np.abs(np.asarray(cur, dtype=np.float64))
    mean_abs_i = float(np.mean(abs_i))
    cur_bal = float(np.max(abs_i) / max(mean_abs_i, 1e-12))
    net_eff = float(abs(np.sum(cur)) / max(float(np.sum(abs_i)), 1e-12))
    cur_ok = bool(cur_bal <= 3.0 and net_eff >= 0.50)

    pts_g, d1_g, d2_g, d3_g = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts_geom)
    spd = np.linalg.norm(d1_g, axis=-1)
    spd_rat = spd / np.maximum(np.mean(spd, axis=-1, keepdims=True), 1e-12)
    anti_cusp_ok = bool(float(np.min(spd_rat)) >= 0.18)

    # Fast exact coil length directly from d1_g
    dt = 2.0 * math.pi / float(n_pts_geom)
    mean_len_a = float(np.mean(np.sum(spd, axis=-1) * dt) / max(float(minor_radius), 1e-8))
    length_ok = bool(mean_len_a <= 60.0)

    pts_lk, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=n_pts_lk)
    lk = rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=int(nfp), sym=bool(sym))
    linking_ok = bool(lk["linking_passed"])

    out_ok = bool(rb.check_coils_outside_plasma(pts_g, r_cos, z_sin, nfp=int(nfp), sym=bool(sym), n_th=64)["coils_outside_plasma"])
    si_ok = bool(rb.check_coil_self_intersection(pts_g, minor_radius=float(minor_radius))["no_self_intersection"])

    topo_ok = bool(linking_ok and out_ok and si_ok and anti_cusp_ok and cur_ok and length_ok)
    out = {
        "topo_ok": topo_ok,
        "linking_passed": linking_ok,
        "coils_outside_plasma": out_ok,
        "no_self_intersection": si_ok,
        "anti_cusp_ok": anti_cusp_ok,
        "current_balance_ok": cur_ok,
        "length_ok": length_ok,
        "mean_length_over_a": mean_len_a,
    }
    if include_planarity:
        plan = rb.coil_planarity_metrics(pts_g, minor_radius=float(minor_radius), d1=d1_g, d2=d2_g, d3=d3_g)
        out["max_dperp_over_a"] = float(plan["max_dperp_over_a"])
        out["max_sigma3_over_a"] = float(plan["max_sigma3_over_a"])
    return out


def select_best_topologically_valid(
    candidates: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    scores: np.ndarray,
    topo_reports: list[dict[str, Any]],
) -> tuple[int | None, int]:
    """Select lowest-score candidate strictly among topologically valid (`topo_ok`) entries.

    Returns `(best_idx_or_None, n_topo_valid)`. Never picks an unlinked/interlocked coilset
    when ANY topologically valid candidate exists!
    """
    valid_indices = [i for i, rep in enumerate(topo_reports) if rep.get("topo_ok", False)]
    if not valid_indices:
        return None, 0
    best_i = min(valid_indices, key=lambda i: float(scores[i]) if np.isfinite(scores[i]) else float("inf"))
    return int(best_i), len(valid_indices)


class LearnedRegcoil:
    """Hardened 3D Surface-Cloud Conditional Flow-Matching "Learned REGCOIL" Initializer.

    Four recommended operating modes:
      - `mode="fast"` (Pure Unsteered Flow, e.g. `fm_gen3_maxmargin_hit.pkl`):
          Single-shot `K=1` 12-step Heun ODE (`~13 ms` GPU / `~116 ms` 1-core CPU) with
          automatic `K=4` unsteered retry ONLY if draw 0 fails topological gates. Zero
          test-time optimization inside.
      - `mode="agla"` (Adjoint-Guided Late-Activation Flow, e.g. `agla_flow_v25.pkl`):
          Zero-search `K=1` 1-pass early flow + late ODE + `M=1..2` Dual-Adjoint VJP
          (`~12–20 ms` GPU / `~44–90 ms` 1-core CPU, supports `nfp <= 12`, `nc <= 16`)
          with automatic `K=4` retry on rare topology fails. Best default for fast
          vacuum stellarator initialization (`DESC-1000`, `OOD-64 s40`).
      - `mode="constraint"` (Unified Constraint-Agnostic AGLA v3.5 / v3.3, e.g. `ca_agla_v35.pkl`):
          Self-contained OOD-trained Stage-1 (`AGLA-Flow v2.5` 3-NFE shared-encoder prior in `v3.5`,
          or unblurred 6-Heun `gen2` prior in `v3.3`) + `M=24` recurrent neural-secant operator with
          per-DOF unit-normalized diagonal constraint curvature preconditioning (`p_con_v35_diag`).
          Supports arbitrary zero-shot test-time constraints (`extra_con_fn` or `cood_spec`) and
          finite-beta plasma normal fields (`bn_target_fn`) with geometry-margin-first selection
          (`con_rank_weight=10.0`) and strict 6-gate topology filtering (`~0.56 s` warm GPU at
          `K=16`; zero external `gen2_ckpt_path` needed for self-contained `v3.5` checkpoints).
      - `mode="steered"` (M3 Physics-Steered Flow, e.g. `fm_gen2_phys_align.pkl`):
          `K=8` parallel ODE draws + 28 preconditioned latent-space Biot-Savart/clearance
          Adam steps (`~110 ms` GPU), strictly filtered by exact 6-gate topology before
          picking best-of-K. Also supports `w_planar > 0` for zero-retraining quasi-planar steering.
    """

    def __init__(
        self,
        ckpt_path: str | Path,
        mode: str = "steered",
        fp32: bool = True,
        n_steps: int = 12,
        method: str = "heun",
        k_select: int | None = None,
        steer_steps: int | None = None,
        steer_lr: float = 0.06,
        w_planar: float = 0.0,
        use_final_ema: bool = True,
        tighten_loose_reqs: bool = True,
        retry_k_on_topo_fail: int = 4,
        fb_steps: int = 2,
        temp_z0: float = 1.0,
        skip_if_feasible: bool = True,
        gen2_ckpt_path: str | Path | None = None,
        m_steps: int = 24,
        k_draw: int | None = None,
        con_rank_weight: float = 10.0,
        extra_con_fn: Callable | None = None,
    ) -> None:
        if mode not in ("fast", "steered", "agla", "constraint"):
            raise ValueError(f"mode must be 'fast', 'steered', 'agla', or 'constraint'; got {mode!r}")

        import jax
        import jax.numpy as jnp

        if fp32:
            jax.config.update("jax_default_matmul_precision", "highest")

        self.ckpt_path = Path(ckpt_path)
        self.mode = mode
        self.fp32 = bool(fp32)
        self.n_steps = int(n_steps)
        self.method = str(method)
        default_k = 1 if mode in ("fast", "agla") else (16 if mode == "constraint" else 8)
        self.k_select = int(k_select if k_select is not None else default_k)
        self.k_draw = int(k_draw if k_draw is not None else max(self.k_select, 16 if mode == "constraint" else self.k_select))
        self.steer_steps = int(steer_steps if steer_steps is not None else (0 if mode in ("fast", "agla", "constraint") else 28))
        self.steer_lr = float(steer_lr)
        self.w_planar = float(w_planar)
        self.tighten_loose_reqs = bool(tighten_loose_reqs)
        self.retry_k_on_topo_fail = int(retry_k_on_topo_fail)
        self.fb_steps = int(fb_steps)
        self.m_steps = int(m_steps)
        self.temp_z0 = float(temp_z0)
        self.skip_if_feasible = bool(skip_if_feasible)
        self.con_rank_weight = float(con_rank_weight)
        self.default_extra_con_fn = extra_con_fn
        self.gen2_ckpt_path = (
            Path(gen2_ckpt_path)
            if gen2_ckpt_path is not None
            else (self.ckpt_path.parent / "fm_gen2_phys_align.pkl")
        )
        self.max_nfp = 12 if mode in ("agla", "constraint") else 8
        self.max_ncoils = 16 if mode in ("agla", "constraint") else scfm.NC_MAX
        self._warm_keys: set[tuple[Any, ...]] = set()

        if mode == "agla":
            from scripts.train_agla_flow import make_agla_predictor

            self._agla_pred, self._agla_sample, self.cfg = make_agla_predictor(
                self.ckpt_path,
                fb_steps=self.fb_steps,
                skip_if_feasible=self.skip_if_feasible,
                tighten_loose_reqs=self.tighten_loose_reqs,
                k_select=self.k_select,
                temp_z0=self.temp_z0,
                fp32_exact=self.fp32,
            )
            self._params = None
            self._sampler_cache = {}
            self._ca_pred_cache: dict[int, tuple[Any, Any]] = {}
            return

        if mode == "constraint":
            self._params = None
            self._sampler_cache = {}
            self._ca_pred_cache = {}
            with self.ckpt_path.open("rb") as f:
                ck_meta = pickle.load(f)
            self.cfg = dict(ck_meta.get("cfg", {}))
            self.stage1_type = str(ck_meta.get("stage1_type", self.cfg.get("stage1_type", "gen2")))
            self.self_contained_stage1 = bool("params_gen2" in ck_meta and "cfg_g2" in ck_meta)
            self._get_ca_predictor(self.default_extra_con_fn)
            return

        with self.ckpt_path.open("rb") as f:
            ckpt = pickle.load(f)
        self.cfg = dict(ckpt["cfg"])
        if self.fp32:
            # Deterministic FP32 inference eliminates bf16 Tensor Core nondeterminism!
            self.cfg["use_bf16"] = False
        raw_p = ckpt["params_ema_final"] if (use_final_ema and "params_ema_final" in ckpt) else ckpt["params_ema"]
        self._params = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), raw_p)
        self._mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
        self._mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)
        self._eval_phys_one = scfm.make_differentiable_physics_loss_fn(p_bs=32, p_geom=48)
        self._sampler_cache: dict[tuple[int, int, float], Any] = {}

        # Warm up primary K (and retry K in fast mode) so latency measurements are warm
        warm_ks = sorted({self.k_select, self.retry_k_on_topo_fail} if mode == "fast" else {self.k_select})
        for kw in warm_ks:
            self._warmup_k(kw, self.steer_steps, self.w_planar)

    @classmethod
    def from_checkpoint(cls, ckpt_path: str | Path, **kwargs) -> "LearnedRegcoil":
        return cls(ckpt_path=ckpt_path, **kwargs)

    @staticmethod
    def _pad_nc(arr: np.ndarray, nc: int) -> np.ndarray:
        out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
        out[:nc] = arr[:nc]
        return out

    def _get_sampler(self, K: int, steer_steps: int, w_planar: float):
        import jax
        import jax.numpy as jnp

        key_c = (int(K), int(steer_steps), round(float(w_planar), 4))
        if key_c in self._sampler_cache:
            return self._sampler_cache[key_c]

        params = self._params
        cfg = self.cfg
        mode_mean = self._mode_mean
        mode_std = self._mode_std
        eval_phys_one = self._eval_phys_one
        n_steps = self.n_steps
        method = self.method
        steer_lr = self.steer_lr
        need_scores = (int(K) > 1) or (int(steer_steps) > 0)

        @jax.jit
        def _sample_k(sf, sze, ctx, phi, msk, nfp_i, glob_c, z0, ax_c, s_xyz, s_nrm, a_n, reqs_j):
            base_1 = (
                scfm.make_base_local_from_ctx_jax(ctx)
                if cfg.get("residual_base", False)
                else jnp.zeros((scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
            )

            def _pot_x(x_1):
                loc_1 = base_1 + x_1 * mode_std[None, :] + mode_mean[None, :]
                r = eval_phys_one(loc_1, ax_c, phi, msk, nfp_i, s_xyz, s_nrm, a_n, reqs_j)
                tot = (
                    1.2 * r["loss_fe"]
                    + 3.5 * r["loss_cp"]
                    + 3.5 * r["loss_cc"]
                    + 1.8 * r["loss_cv"]
                    + 8.0 * r["loss_self"]
                    + 2.0 * r["loss_cusp"]
                )
                if w_planar > 0.0:
                    tot = tot + jnp.float32(w_planar) * r["loss_planar"]
                return tot

            x_std = scfm.sample_flow_ode(
                params, sf, sze, ctx, phi, msk, nfp_i, glob_c, z0,
                cfg=cfg, n_steps=n_steps, method=method, cfg_scale=1.0, glob_uncond=None,
            )

            if steer_steps > 0:
                vg = jax.vmap(jax.value_and_grad(_pot_x))
                b1, b2, eps_a = jnp.float32(0.80), jnp.float32(0.98), jnp.float32(1e-6)

                def _step(carry, i):
                    x_cur, m_cur, v_cur = carry
                    _, g = vg(x_cur)
                    g = jnp.where(jnp.isfinite(g), g, 0.0) * msk[None, :, None]
                    gn = jnp.sqrt(jnp.sum(g * g, axis=(1, 2), keepdims=True) + 1e-8)
                    g = g * jnp.minimum(1.0, 12.0 / gn)
                    t_i = jnp.float32(i + 1)
                    m_new = b1 * m_cur + (1.0 - b1) * g
                    v_new = b2 * v_cur + (1.0 - b2) * (g * g)
                    m_hat = m_new / (1.0 - b1 ** t_i)
                    v_hat = v_new / (1.0 - b2 ** t_i)
                    frac = jnp.float32(i) / jnp.float32(max(steer_steps, 1))
                    lr_t = jnp.float32(steer_lr) * (0.20 + 0.80 * 0.5 * (1.0 + jnp.cos(3.14159265 * frac)))
                    dx = lr_t * m_hat / (jnp.sqrt(v_hat) + eps_a)
                    dx = jnp.clip(dx, -0.25, 0.25)
                    x_new = (x_cur - dx) * msk[None, :, None]
                    return (x_new, m_new, v_new), None

                z_zero = jnp.zeros_like(x_std)
                (x_std, _, _), _ = jax.lax.scan(_step, (x_std, z_zero, z_zero), jnp.arange(steer_steps))

            loc = base_1[None, :, :] + x_std * mode_std[None, None, :] + mode_mean[None, None, :]
            scores = jax.vmap(_pot_x)(x_std) if need_scores else jnp.zeros((K,), jnp.float32)
            return loc, scores

        self._sampler_cache[key_c] = _sample_k
        return _sample_k

    def _warmup_k(self, K: int, steer_steps: int, w_planar: float) -> None:
        import jax.numpy as jnp

        fn = self._get_sampler(K, steer_steps, w_planar)
        out_w, _ = fn(
            jnp.zeros((scfm.N_SURF, scfm.D_SURF), jnp.float32),
            jnp.zeros((scfm.N_SURF,), jnp.float32),
            jnp.zeros((scfm.NC_MAX, scfm.D_COIL_CTX), jnp.float32),
            jnp.zeros((scfm.NC_MAX,), jnp.float32),
            jnp.ones((scfm.NC_MAX,), jnp.bool_),
            jnp.int32(3),
            jnp.zeros((scfm.D_GLOB,), jnp.float32),
            jnp.zeros((K, scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32),
            jnp.ones((scfm.NC_MAX, 2), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.ones((scfm.N_SURF, 3), jnp.float32),
            jnp.float32(0.15),
            jnp.array([0.4, 0.7, 3.0, 0.02], jnp.float32),
        )
        out_w.block_until_ready()

    def _get_ca_predictor(self, extra_con_fn: Callable | None):
        """Fetch or build a cached CA-AGLA v3.5 / v3.3 predictor keyed by `id(extra_con_fn)`."""
        key = 0 if extra_con_fn is None else id(extra_con_fn)
        if key not in self._ca_pred_cache:
            from scripts.train_ca_agla import make_ca_agla_predictor

            if len(self._ca_pred_cache) >= 8:
                self._ca_pred_cache.clear()
            g2_arg = None if getattr(self, "self_contained_stage1", False) else self.gen2_ckpt_path
            self._ca_pred_cache[key] = make_ca_agla_predictor(
                self.ckpt_path,
                g2_arg,
                arm="ca_agla",
                m_steps=self.m_steps,
                k_draw=self.k_draw,
                k_keep=self.k_select,
                temp_z0=self.temp_z0,
                tighten_loose_reqs=(self.tighten_loose_reqs and extra_con_fn is None),
                extra_con_fn=extra_con_fn,
                con_rank_weight=self.con_rank_weight,
                enforce_topology_guard=False,  # LearnedRegcoil applies exact lazy 6-gate guard below
            )
        return self._ca_pred_cache[key]

    def _raw_sample_k(
        self,
        r_cos: np.ndarray,
        z_sin: np.ndarray,
        reqs: np.ndarray,
        nfp: int,
        ncoils: int,
        K: int,
        seed: int,
        minor_radius: float | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]], np.ndarray, dict[str, Any]]:
        if self.mode == "agla":
            if extra_con_fn is not None or bn_target_fn is not None or cood_spec is not None:
                raise ValueError("extra_con_fn, cood_spec, and bn_target_fn require mode='constraint' (CA-AGLA v3.5 / v3.3).")
            coils_list, sc_np, _ = self._agla_sample(
                r_cos, z_sin, reqs, nfp=int(nfp), ncoils=int(ncoils), K=int(K), seed=int(seed), minor_radius=minor_radius
            )
            cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
            return coils_list, sc_np, cl
        if self.mode == "constraint":
            con_fn = self.default_extra_con_fn if extra_con_fn is None else extra_con_fn
            _, samp_fn = self._get_ca_predictor(con_fn)
            coils_list, info = samp_fn(
                r_cos, z_sin, reqs, nfp=int(nfp), ncoils=int(ncoils), K=int(K), seed=int(seed),
                minor_radius=minor_radius, bn_target_fn=bn_target_fn,
                k_draw_override=max(int(K), self.k_draw),
                cood_spec=cood_spec,
            )
            j_raw = np.asarray(info["j_raw"], dtype=np.float64)
            raw_con = np.asarray(info["raw_con"], dtype=np.float64)
            raw_fe = np.asarray(info["raw_fe"], dtype=np.float64)
            j_sup = np.asarray(info["j_sup"], dtype=np.float64)
            if self.con_rank_weight > 1.0:
                sc_np = (
                    j_sup
                    + 1e3 * (j_raw > 1e-6).astype(np.float64)
                    + 1e4 * (raw_con > 1e-6).astype(np.float64)
                    + 1e3 * (self.con_rank_weight * raw_con + raw_fe)
                )
            else:
                sc_np = j_sup + 1e3 * (j_raw > 1e-6).astype(np.float64)
            cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=False)
            return coils_list, sc_np, cl
        if extra_con_fn is not None or bn_target_fn is not None:
            raise ValueError(f"extra_con_fn and bn_target_fn require mode='constraint'; got mode={self.mode!r}.")
        import jax
        import jax.numpy as jnp

        st_s = self.steer_steps if steer_steps is None else int(steer_steps)
        wp = self.w_planar if w_planar is None else float(w_planar)
        rq_cond = np.asarray(reqs, dtype=np.float64).copy()
        if self.tighten_loose_reqs:
            rq_cond[0] = max(rq_cond[0], 0.28)
            rq_cond[1] = max(rq_cond[1], 0.45)
            rq_cond[2] = min(rq_cond[2], 6.0)
            rq_cond[3] = min(rq_cond[3], 0.06)

        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, minor_radius=minor_radius)
        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils),
            axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq_cond,
        )
        glob_c = scfm.make_global_cond(rq_cond, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])
        ctx_p = self._pad_nc(ctx, ncoils)
        phi_p = self._pad_nc(phi_c, ncoils)
        ax_p = self._pad_nc(ax_c, ncoils)
        msk = np.arange(scfm.NC_MAX) < int(ncoils)

        fn = self._get_sampler(int(K), st_s, wp)
        z0 = jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)
        loc_k, sc_k = fn(
            jnp.asarray(cl["surf_feats"]),
            jnp.asarray(cl["surf_ze"]),
            jnp.asarray(ctx_p),
            jnp.asarray(phi_p),
            jnp.asarray(msk),
            jnp.int32(nfp),
            jnp.asarray(glob_c),
            z0,
            jnp.asarray(ax_p),
            jnp.asarray(cl["surf_xyz"]),
            jnp.asarray(cl["surf_nrm"]),
            jnp.float32(cl["minor_radius_n"]),
            jnp.asarray(rq_cond, jnp.float32),
        )
        loc_k.block_until_ready()
        loc_np = np.asarray(loc_k, dtype=np.float64)
        sc_np = np.asarray(sc_k, dtype=np.float64)
        coils_list = [
            scfm.local_to_desc_coils(
                loc_np[j, :ncoils], ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"]
            )
            for j in range(int(K))
        ]
        return coils_list, sc_np, cl

    def init_coils(
        self,
        r_cos: np.ndarray,
        z_sin: np.ndarray,
        reqs: np.ndarray,
        nfp: int,
        ncoils: int,
        seed: int = 0,
        minor_radius: float | None = None,
        sym: bool = True,
        k_samples: int | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        enforce_topology_guard: bool = True,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], dict[str, Any]]:
        """Generate a single topologically verified coilset `(cx, cy, cz, currents)` + diagnostics."""
        rc, zs, rq = validate_inputs(
            r_cos, z_sin, reqs, nfp=nfp, ncoils=ncoils, sym=sym, max_nfp=self.max_nfp, max_ncoils=self.max_ncoils
        )
        K = self.k_select if k_samples is None else int(k_samples)
        con_key = 0 if (extra_con_fn is None and self.default_extra_con_fn is None) else id(extra_con_fn or self.default_extra_con_fn)
        warm_sig = (self.mode, int(K), int(ncoils), con_key, cood_spec is not None)
        is_warm = (self.mode in ("fast", "steered")) or (warm_sig in self._warm_keys)
        t0 = time.perf_counter()

        coils_k, sc_k, cl = self._raw_sample_k(
            rc, zs, rq, nfp=int(nfp), ncoils=int(ncoils), K=K, seed=int(seed),
            minor_radius=minor_radius, steer_steps=steer_steps, w_planar=w_planar,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
        )
        self._warm_keys.add(warm_sig)
        a_phys = float(minor_radius) if (minor_radius is not None and minor_radius > 1e-8) else (cl["minor_radius_n"] * cl["R0"])

        if not enforce_topology_guard:
            best_j = int(np.argmin(sc_k)) if len(sc_k) > 1 else 0
            dt_ms = (time.perf_counter() - t0) * 1000.0
            return coils_k[best_j], {
                "supported": True, "mode": self.mode, "warm_call": is_warm,
                "init_ms": dt_ms, "topo_check_ms": 0.0,
                "k_evaluated": K, "n_topo_valid": None, "fallback_used": False,
                "fp32_deterministic": self.fp32,
            }

        t_topo0 = time.perf_counter()
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=int(nfp), sym=True, n_pts_per_fp=32, n_th=96)

        # Lazy-sorted topological filtering: inspect candidates in ascending potential order and
        # STOP on the very first candidate passing all 6 exact gates (exact same winner, ~8x faster!).
        def _pick_first_valid(c_list, s_arr):
            order = sorted(range(len(c_list)), key=lambda i: float(s_arr[i]) if np.isfinite(s_arr[i]) else float("inf"))
            n_checked = 0
            for idx_i in order:
                n_checked += 1
                cx_i, cy_i, cz_i, cur_i = c_list[idx_i]
                rep_i = check_candidate_topology(
                    cx_i, cy_i, cz_i, cur_i, rc, zs, ax_xyz, nfp=int(nfp), minor_radius=a_phys,
                    sym=True, include_planarity=False,
                )
                if rep_i["topo_ok"]:
                    # Compute exact planarity only once for the selected winner
                    pts_w, d1_w, d2_w, d3_w = rb.eval_fourier_coils(cx_i, cy_i, cz_i, n_pts=64)
                    pl_w = rb.coil_planarity_metrics(pts_w, minor_radius=a_phys, d1=d1_w, d2=d2_w, d3=d3_w)
                    rep_i["max_dperp_over_a"] = float(pl_w["max_dperp_over_a"])
                    rep_i["max_sigma3_over_a"] = float(pl_w["max_sigma3_over_a"])
                    return idx_i, rep_i, n_checked
            return None, None, n_checked

        best_j, chosen_rep, n_checked = _pick_first_valid(coils_k, sc_k)
        k_eval_total = K
        retried = False

        # In fast K=1 mode, if the single unsteered draw failed linking/topology, retry K=retry_k_on_topo_fail!
        if best_j is None and K == 1 and self.retry_k_on_topo_fail > 1:
            retried = True
            coils_r, sc_r, _ = self._raw_sample_k(
                rc, zs, rq, nfp=int(nfp), ncoils=int(ncoils), K=self.retry_k_on_topo_fail,
                seed=int(seed) + 77777, minor_radius=minor_radius, steer_steps=steer_steps, w_planar=w_planar,
                extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
            )
            best_r, rep_r, n_chk_r = _pick_first_valid(coils_r, sc_r)
            k_eval_total += self.retry_k_on_topo_fail
            n_checked += n_chk_r
            if best_r is not None:
                coils_k, best_j, chosen_rep = coils_r, best_r, rep_r

        fallback_used = False
        if best_j is not None and chosen_rep is not None:
            chosen = coils_k[best_j]
        else:
            # Guaranteed-linked circular-offset safety net so engineers NEVER receive an unlinked coilset!
            fallback_used = True
            chosen = rb.circular_offset_init(
                rc, zs, nfp=int(nfp), ncoils=int(ncoils), req_cp=float(rq[1]), minor_radius=a_phys, coil_order=7
            )
            chosen_rep = check_candidate_topology(
                chosen[0], chosen[1], chosen[2], chosen[3], rc, zs, ax_xyz, nfp=int(nfp), minor_radius=a_phys, sym=True
            )

        t_end = time.perf_counter()
        diag = {
            "supported": True,
            "mode": self.mode,
            "warm_call": is_warm,
            "init_ms": (t_end - t0) * 1000.0,
            "topo_check_ms": (t_end - t_topo0) * 1000.0,
            "k_evaluated": k_eval_total,
            "topo_candidates_checked": int(n_checked),
            "retried_on_topo_fail": retried,
            "fallback_used": fallback_used,
            "fp32_deterministic": self.fp32,
            **chosen_rep,
        }
        return chosen, diag

    def init_from_desc(
        self,
        eq,
        ncoils: int,
        reqs: tuple[float, float, float, float] | np.ndarray = (0.35, 0.70, 3.5, 0.01),
        seed: int = 0,
        k_samples: int | None = None,
        steer_steps: int | None = None,
        w_planar: float | None = None,
        enforce_topology_guard: bool = True,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
        cood_spec: dict[str, np.ndarray] | None = None,
    ):
        """Drop-in DESC initializer: `eq -> (desc.coils.CoilSet, diagnostics)`."""
        from constellaration.geometry import surface_utils_desc

        sm = surface_utils_desc.from_desc_fourier_rz_toroidal_surface(eq.surface)
        r_cos = np.asarray(sm.r_cos, dtype=np.float64)
        z_sin = np.asarray(sm.z_sin, dtype=np.float64)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        (cx, cy, cz, cur), diag = self.init_coils(
            r_cos, z_sin, np.asarray(reqs, dtype=np.float64),
            nfp=int(eq.NFP), ncoils=int(ncoils), seed=int(seed),
            minor_radius=a_val, sym=bool(eq.sym),
            k_samples=k_samples, steer_steps=steer_steps, w_planar=w_planar,
            enforce_topology_guard=enforce_topology_guard,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn, cood_spec=cood_spec,
        )
        cs = rb.build_desc_coilset(cx, cy, cz, cur, nfp=int(eq.NFP), sym=bool(eq.sym))
        return cs, diag

    def sample_basins_from_desc(
        self,
        eq,
        ncoils: int,
        reqs: tuple[float, float, float, float] | np.ndarray = (0.35, 0.70, 3.5, 0.01),
        k_samples: int = 16,
        min_chamfer_over_a: float = 0.20,
        seed: int = 0,
        w_planar: float | None = None,
        extra_con_fn: Callable | None = None,
        bn_target_fn: Callable | None = None,
    ) -> list[tuple[Any, dict[str, Any]]]:
        """Sample deduplicated, topologically valid distinct coil basins for a DESC equilibrium."""
        from constellaration.geometry import surface_utils_desc

        sm = surface_utils_desc.from_desc_fourier_rz_toroidal_surface(eq.surface)
        r_cos = np.asarray(sm.r_cos, dtype=np.float64)
        z_sin = np.asarray(sm.z_sin, dtype=np.float64)
        a_val = abs(float(np.asarray(eq.compute("a")["a"])))
        nfp = int(eq.NFP)
        rc, zs, rq = validate_inputs(
            r_cos, z_sin, np.asarray(reqs, dtype=np.float64), nfp=nfp, ncoils=ncoils, sym=bool(eq.sym),
            max_nfp=self.max_nfp, max_ncoils=self.max_ncoils,
        )

        coils_k, sc_k, _ = self._raw_sample_k(
            rc, zs, rq, nfp=nfp, ncoils=int(ncoils), K=int(k_samples), seed=int(seed),
            minor_radius=a_val, w_planar=w_planar,
            extra_con_fn=extra_con_fn, bn_target_fn=bn_target_fn,
        )
        ax_xyz = rb.extract_interior_axis_xyz(rc, zs, nfp=nfp, sym=True, n_pts_per_fp=32, n_th=96)

        ranked = sorted(range(len(coils_k)), key=lambda i: float(sc_k[i]))
        kept: list[tuple[Any, dict[str, Any]]] = []
        kept_pts: list[np.ndarray] = []
        for idx in ranked:
            cx, cy, cz, cur = coils_k[idx]
            rep = check_candidate_topology(cx, cy, cz, cur, rc, zs, ax_xyz, nfp=nfp, minor_radius=a_val, sym=True)
            if not rep["topo_ok"]:
                continue
            pts_u, _, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
            if all(
                rb.coilset_chamfer_distance(pts_u, kp, nfp=nfp, sym=True, n_arclength_pts=64, minor_radius=a_val) >= min_chamfer_over_a
                for kp in kept_pts
            ):
                kept_pts.append(pts_u)
                rep["potential_score"] = float(sc_k[idx])
                rep["sample_idx"] = int(idx)
                kept.append((rb.build_desc_coilset(cx, cy, cz, cur, nfp=nfp, sym=True), rep))
        return kept
