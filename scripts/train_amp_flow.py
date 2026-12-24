#!/usr/bin/env python3
"""Canonical AMP-Flow v3 Trainer, Pre-Bet-0 Gate, Bet-0 Falsification & Full v1.1 Evaluator.

Supports all stages cleanly via `--stage`:
  - `pre_bet0`:  30s CPU quadrature error check (`|fe_approx - fe_exact| < 0.002` on p50/p90 coils
                 at d=0.5a, logging d=0.4a) + real chunked ONNX Biot-Savart 1c CPU ORT benchmark -> locks kernel!
  - `phase1`:    Train lean 3.20M Phase I Multi-Basin Flow Prior (NO use_ot, NO Dispersive, ZERO fe loss,
                 C^inf heat-flow anchor, 0.5*tanh current simplex, arclength-canonical 16x16 cloud).
  - `phase2`:    Freeze Phase I; train 1.45M Phase II Delta_psi (M=2 unroll w/ sg(f_1), dead-zone hinge-proximal
                 mu=0.02, super-Nyquist phase-jittered Fourier loss max(32,3*Nc)x24, margin-relaxed GT + calibrated
                 sigma_eta, optional 40% REGCOIL-certified OOD mix for Bet 1).
  - `bet0_gatekeeper`: 4-arm head-to-head on identical z0 (Arm A Phase I vs Arm B1 equal-time L-BFGS vs
                 Arm B2 matrix-free CG-GN vs Arm C AMP-Flow M=1,2) across ID-60, Holdout-30, OOD-64 & alien triad
                 -> programmatically enforces ALL 3 Professor KILL criteria!
  - `eval_v11`:  Full frozen v1.1 suite (ID-60, Holdout-30, OOD-64, Init-Bench SIMSOPT, 36-case Envelope,
                 fb-vs-80x80 ratio audit) + 0-GPU-h 4/6/12-step plain RF + M=2 sweep for conditional Bet 2.
  - `reflow`:    Conditional 1-round per-boundary Conditional ReFlow (ONLY if 4-step plain RF drops >=3pp).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths

paths.ensure_lib_on_path()

from eval import eval_oracle
from eval import research_bench as rb
from lib import amp_flow as af
from lib import surface_cloud_fm as scfm
from scripts.train_learned_regcoil_fm import _build_global_cond_batch_jax, _compute_quasr_sampling_probs


def _pad_nc_np(arr: np.ndarray, nc: int) -> np.ndarray:
    out = np.zeros((scfm.NC_MAX,) + arr.shape[1:], dtype=arr.dtype)
    out[:nc] = arr[:nc]
    return out


# =============================================================================
# Stage 0: Pre-Bet-0 (30s CPU Quadrature Gate + Chunked ONNX 1c CPU ORT Check)
# =============================================================================


def _build_chunked_bs_onnx(p_bs: int, n_coils_tot: int, n_surf: int, kernel: str, out_path: Path) -> Path:
    """Export a real chunked ONNX Biot-Savart graph (16-pt surface tiles) for honest 1c CPU ORT timing."""
    import onnx
    from onnx import TensorProto, helper

    M_seg = n_coils_tot * p_bs
    chunk = 16
    assert n_surf % chunk == 0
    n_chunks = n_surf // chunk

    inputs = [
        helper.make_tensor_value_info("surf_xyz", TensorProto.FLOAT, [n_surf, 3]),
        helper.make_tensor_value_info("r_flat", TensorProto.FLOAT, [M_seg, 3]),
        helper.make_tensor_value_info("idl_or_r2", TensorProto.FLOAT, [M_seg, 3]),
        helper.make_tensor_value_info("i_flat", TensorProto.FLOAT, [M_seg, 1]),
    ]
    outputs = [helper.make_tensor_value_info("B_out", TensorProto.FLOAT, [n_surf, 3])]

    nodes = []
    inits = [
        helper.make_tensor("eps_d", TensorProto.FLOAT, [1], [1e-8]),
        helper.make_tensor("eps_h", TensorProto.FLOAT, [1], [1e-9]),
        helper.make_tensor("neg_1p5", TensorProto.FLOAT, [1], [-1.5]),
        helper.make_tensor("half", TensorProto.FLOAT, [1], [0.5]),
        helper.make_tensor("ax_m1", TensorProto.INT64, [1], [-1]),
        helper.make_tensor("ax_1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("sh_r", TensorProto.INT64, [3], [1, M_seg, 3]),
        helper.make_tensor("sh_i", TensorProto.INT64, [3], [1, M_seg, 1]),
        helper.make_tensor("sh_c", TensorProto.INT64, [3], [chunk, 1, 3]),
        helper.make_tensor("idx0", TensorProto.INT64, [1], [0]),
        helper.make_tensor("idx1", TensorProto.INT64, [1], [1]),
        helper.make_tensor("idx2", TensorProto.INT64, [1], [2]),
    ]

    nodes.append(helper.make_node("Reshape", ["r_flat", "sh_r"], ["r1_b"]))
    nodes.append(helper.make_node("Reshape", ["idl_or_r2", "sh_r"], ["r2_b"]))
    nodes.append(helper.make_node("Reshape", ["i_flat", "sh_i"], ["i_b"]))

    def _cross(a: str, b: str, pref: str) -> str:
        nodes.extend(
            [
                helper.make_node("Gather", [a, "idx0"], [f"{pref}_a0"], axis=2),
                helper.make_node("Gather", [a, "idx1"], [f"{pref}_a1"], axis=2),
                helper.make_node("Gather", [a, "idx2"], [f"{pref}_a2"], axis=2),
                helper.make_node("Gather", [b, "idx0"], [f"{pref}_b0"], axis=2),
                helper.make_node("Gather", [b, "idx1"], [f"{pref}_b1"], axis=2),
                helper.make_node("Gather", [b, "idx2"], [f"{pref}_b2"], axis=2),
                helper.make_node("Mul", [f"{pref}_a1", f"{pref}_b2"], [f"{pref}_c0a"]),
                helper.make_node("Mul", [f"{pref}_a2", f"{pref}_b1"], [f"{pref}_c0b"]),
                helper.make_node("Sub", [f"{pref}_c0a", f"{pref}_c0b"], [f"{pref}_c0"]),
                helper.make_node("Mul", [f"{pref}_a2", f"{pref}_b0"], [f"{pref}_c1a"]),
                helper.make_node("Mul", [f"{pref}_a0", f"{pref}_b2"], [f"{pref}_c1b"]),
                helper.make_node("Sub", [f"{pref}_c1a", f"{pref}_c1b"], [f"{pref}_c1"]),
                helper.make_node("Mul", [f"{pref}_a0", f"{pref}_b1"], [f"{pref}_c2a"]),
                helper.make_node("Mul", [f"{pref}_a1", f"{pref}_b0"], [f"{pref}_c2b"]),
                helper.make_node("Sub", [f"{pref}_c2a", f"{pref}_c2b"], [f"{pref}_c2"]),
                helper.make_node("Concat", [f"{pref}_c0", f"{pref}_c1", f"{pref}_c2"], [f"{pref}_cr"], axis=2),
            ]
        )
        return f"{pref}_cr"

    chunk_outs = []
    for ci in range(n_chunks):
        st = helper.make_tensor(f"st_{ci}", TensorProto.INT64, [1], [ci * chunk])
        en = helper.make_tensor(f"en_{ci}", TensorProto.INT64, [1], [(ci + 1) * chunk])
        inits.extend([st, en])
        p = f"c{ci}"
        nodes.append(helper.make_node("Slice", ["surf_xyz", f"st_{ci}", f"en_{ci}", "idx0"], [f"{p}_xs"]))
        nodes.append(helper.make_node("Reshape", [f"{p}_xs", "sh_c"], [f"{p}_xsb"]))
        nodes.append(helper.make_node("Sub", [f"{p}_xsb", "r1_b"], [f"{p}_d1"]))
        if kernel == "hh":
            nodes.append(helper.make_node("Sub", [f"{p}_xsb", "r2_b"], [f"{p}_d2"]))
            nodes.append(helper.make_node("Mul", [f"{p}_d1", f"{p}_d1"], [f"{p}_d1s"]))
            nodes.append(helper.make_node("ReduceSum", [f"{p}_d1s", "ax_m1"], [f"{p}_n1s"], keepdims=1))
            nodes.append(helper.make_node("Add", [f"{p}_n1s", "eps_h"], [f"{p}_n1se"]))
            nodes.append(helper.make_node("Sqrt", [f"{p}_n1se"], [f"{p}_n1"]))
            nodes.append(helper.make_node("Mul", [f"{p}_d2", f"{p}_d2"], [f"{p}_d2s"]))
            nodes.append(helper.make_node("ReduceSum", [f"{p}_d2s", "ax_m1"], [f"{p}_n2s"], keepdims=1))
            nodes.append(helper.make_node("Add", [f"{p}_n2s", "eps_h"], [f"{p}_n2se"]))
            nodes.append(helper.make_node("Sqrt", [f"{p}_n2se"], [f"{p}_n2"]))
            nodes.append(helper.make_node("Mul", [f"{p}_d1", f"{p}_d2"], [f"{p}_dotp"]))
            nodes.append(helper.make_node("ReduceSum", [f"{p}_dotp", "ax_m1"], [f"{p}_dot"], keepdims=1))
            nodes.append(helper.make_node("Mul", [f"{p}_n1", f"{p}_n2"], [f"{p}_n12"]))
            nodes.append(helper.make_node("Add", [f"{p}_n12", f"{p}_dot"], [f"{p}_den1"]))
            nodes.append(helper.make_node("Add", [f"{p}_den1", "eps_h"], [f"{p}_den2"]))
            nodes.append(helper.make_node("Mul", [f"{p}_n12", f"{p}_den2"], [f"{p}_den"]))
            nodes.append(helper.make_node("Add", [f"{p}_n1", f"{p}_n2"], [f"{p}_num1"]))
            nodes.append(helper.make_node("Mul", ["i_b", f"{p}_num1"], [f"{p}_num2"]))
            nodes.append(helper.make_node("Div", [f"{p}_num2", f"{p}_den"], [f"{p}_wt"]))
            cr = _cross(f"{p}_d1", f"{p}_d2", p)
            nodes.append(helper.make_node("Mul", [cr, f"{p}_wt"], [f"{p}_term"]))
        else:
            nodes.append(helper.make_node("Mul", [f"{p}_d1", f"{p}_d1"], [f"{p}_r2v"]))
            nodes.append(helper.make_node("ReduceSum", [f"{p}_r2v", "ax_m1"], [f"{p}_r2s"], keepdims=1))
            nodes.append(helper.make_node("Add", [f"{p}_r2s", "eps_d"], [f"{p}_r2e"]))
            nodes.append(helper.make_node("Pow", [f"{p}_r2e", "neg_1p5"], [f"{p}_invr3"]))
            cr = _cross("r2_b", f"{p}_d1", p)
            nodes.append(helper.make_node("Mul", [cr, f"{p}_invr3"], [f"{p}_term"]))
        nodes.append(helper.make_node("ReduceSum", [f"{p}_term", "ax_1"], [f"{p}_B"], keepdims=0))
        chunk_outs.append(f"{p}_B")

    nodes.append(helper.make_node("Concat", chunk_outs, ["B_out"], axis=0))
    graph = helper.make_graph(nodes, f"chunked_bs_{kernel}_{p_bs}", inputs, outputs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.checker.check_model(model)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(out_path))
    return out_path


def run_pre_bet0(args) -> int:
    """Day-1 Gate: Absolute |fe_approx - fe_exact| < 0.002 on p50/p90 coils + real 1c CPU ORT chunked timing."""
    import jax
    import jax.numpy as jnp
    import onnxruntime as ort

    t0 = time.time()
    print("[Pre-Bet-0] Running quadrature accuracy & 1-core CPU ORT chunked Biot-Savart benchmark...", flush=True)

    # 1. Pick real p50 (L ~ 28a) and p90 (L ~ 42a) coils from OOD/Holdout/Joint dataset (plus synthetic tight d=0.4a/0.5a coils!)
    # Use frozen joint_cs_quasr_train.npz + sidecar if present, else fall back to id_holdout_multibasin_suite.npz
    joint_p = Path(args.joint_dataset)
    sidecar_p = Path(args.sidecar)
    test_cases = []
    if joint_p.exists() and sidecar_p.exists():
        jd = np.load(joint_p, allow_pickle=False)
        sd = np.load(sidecar_p, allow_pickle=False)
        loc_all = np.asarray(jd["loc_all"], dtype=np.float64)
        ach = np.asarray(jd["ach_reqs"], dtype=np.float64)
        nc_all = np.asarray(jd["nc_all"], dtype=np.int32)
        nfp_all = np.asarray(jd["nfp_all"], dtype=np.int32)
        bdy_all = np.asarray(jd["bdy_all"], dtype=np.int32)
        axc_all = np.asarray(jd["axc_all"], dtype=np.float64)
        phi_all = np.asarray(jd["phi_all"], dtype=np.float64)
        a_n_u = np.asarray(jd["a_n_u"], dtype=np.float64)
        s_xyz_u = np.asarray(sd["surf_xyz_u"], dtype=np.float64)
        s_nrm_u = np.asarray(sd["surf_nrm_u"], dtype=np.float64)
        # Measure coil lengths L/a on stride-32 subset of CS coils with cp in [0.40, 0.58]a
        _, dB64, _, _ = rb.desc_fourier_basis(64, scfm.COIL_ORDER)
        cand = np.nonzero((ach[:, 1] >= 0.38) & (ach[:, 1] <= 0.60) & (ach[:, 3] <= 0.04))[0][::10]
        lengths = []
        for idx in cand[:400]:
            nc = int(nc_all[idx])
            bi = int(bdy_all[idx])
            cx, cy, cz, cur = scfm.local_to_desc_coils(loc_all[idx, :nc], axc_all[idx, :nc], phi_all[idx, :nc], a_n_u[bi], R0=1.0)
            pts, d1, _, _ = rb.eval_fourier_coils(cx, cy, cz, n_pts=64)
            L_a = float(np.mean(np.sum(np.linalg.norm(d1, axis=-1), axis=-1) * (2.0 * math.pi / 64.0)) / a_n_u[bi])
            lengths.append((L_a, int(idx), float(ach[idx, 1])))
        lengths.sort(key=lambda z: z[0])
        if len(lengths) >= 12:
            # Pick 4 near p50 (~28a) and 4 near p90 (~42a) and 4 tightest cp (~0.40-0.46a)
            mid = len(lengths) // 2
            p90_i = int(0.90 * (len(lengths) - 1))
            picks = (
                [("p50_d05", x) for x in lengths[max(0, mid - 2) : mid + 2]]
                + [("p90_d05", x) for x in lengths[max(0, p90_i - 2) : min(len(lengths), p90_i + 2)]]
                + [("tight_d04", x) for x in sorted(lengths, key=lambda z: (z[2], -z[0]))[:4]]
            )
            for tag, (L_a, idx, cp_a) in picks:
                nc = int(nc_all[idx])
                bi = int(bdy_all[idx])
                nfp = int(nfp_all[idx])
                cx, cy, cz, cur = scfm.local_to_desc_coils(loc_all[idx, :nc], axc_all[idx, :nc], phi_all[idx, :nc], a_n_u[bi], R0=1.0)
                test_cases.append(
                    {
                        "tag": tag, "L_over_a": L_a, "cp_over_a": cp_a, "nfp": nfp, "nc": nc,
                        "cx": cx, "cy": cy, "cz": cz, "cur": cur,
                        "surf_xyz": s_xyz_u[bi], "surf_nrm": s_nrm_u[bi],
                    }
                )

    # Fallback / supplemental controlled analytic long-coil test (L=42a at exact d=0.4a and d=0.5a)
    if len(test_cases) < 6:
        rc = np.zeros((3, 5)); zs = np.zeros((3, 5))
        rc[0, 2] = 1.0; rc[1, 2] = 0.12; zs[1, 2] = 0.24
        cl = scfm.extract_surface_cloud(rc, zs, nfp=4, sym=True, canonical_arclength=True)
        for d_a in (0.50, 0.40):
            nc = 6; a = cl["minor_radius_n"]
            phi_c = (np.arange(nc) + 0.5) * math.pi / (4.0 * nc)
            cx = np.zeros((nc, 15)); cy = np.zeros((nc, 15)); cz = np.zeros((nc, 15))
            for c in range(nc):
                cp_, sp_ = math.cos(phi_c[c]), math.sin(phi_c[c])
                u = np.zeros(15); z = np.zeros(15)
                u[7] = 1.0; u[8] = (1.0 + d_a) * a; z[6] = (2.0 + d_a) * a; u[10] = 0.15 * a
                cx[c] = cp_ * u; cy[c] = sp_ * u; cz[c] = z
            test_cases.append(
                {
                    "tag": f"p90_d{int(d_a*10):02d}", "L_over_a": 42.0, "cp_over_a": d_a, "nfp": 4, "nc": nc,
                    "cx": cx, "cy": cy, "cz": cz, "cur": np.ones(nc),
                    "surf_xyz": cl["surf_xyz"].astype(np.float64), "surf_nrm": cl["surf_nrm"].astype(np.float64),
                }
            )

    def _eval_fe_kernel(tc: dict[str, Any], p_bs: int, kernel: str) -> float:
        B_bs, dB_bs, _, _ = rb.desc_fourier_basis(p_bs, scfm.COIL_ORDER)
        C = np.stack([tc["cx"], tc["cy"], tc["cz"]], axis=1)  # (nc, 3, 15)
        r_bs = jnp.asarray(np.einsum("cdk,pk->cpd", C, B_bs), jnp.float32)
        dl_bs = jnp.asarray(np.einsum("cdk,pk->cpd", C, dB_bs * (2.0 * math.pi / p_bs)), jnp.float32)
        nf = int(tc["nfp"])
        R_sym = jnp.asarray(af._R_TAB_NP[nf, : 2 * nf], jnp.float32)
        s_sym = jnp.asarray(af._S_TAB_NP[nf, : 2 * nf], jnp.float32)
        r_all = jnp.einsum("sij,cpj->scpi", R_sym, r_bs)
        dl_all = jnp.einsum("sij,cpj->scpi", R_sym, dl_bs)
        I_sc = s_sym[:, None] * jnp.asarray(tc["cur"], jnp.float32)[None, :]
        B = af.eval_biot_savart_chunked_jax(r_all, dl_all, I_sc, jnp.asarray(tc["surf_xyz"], jnp.float32), kernel=kernel, chunk_surf=16)
        B_np = np.asarray(B, dtype=np.float64)
        bn = np.abs(np.sum(B_np * tc["surf_nrm"], axis=-1)) / (np.linalg.norm(B_np, axis=-1) + 1e-12)
        return float(np.max(bn))

    # Ground-truth exact reference: coil_n = 200 periodic point-dipole (matches DESC coil_n=200!)
    exact_fes = [_eval_fe_kernel(tc, 200, "dipole") for tc in test_cases]
    candidates = [("dipole", 64), ("hh", 64), ("dipole", 80)]
    results = []
    onnx_dir = paths.ONNX_DIR / "pre_bet0_bench"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    for kernel, p_bs in candidates:
        errs_all, errs_p90, errs_d04 = [], [], []
        for tc, fe_ex in zip(test_cases, exact_fes):
            fe_ap = _eval_fe_kernel(tc, p_bs, kernel)
            ae = abs(fe_ap - fe_ex)
            errs_all.append(ae)
            if "p90" in tc["tag"]:
                errs_p90.append(ae)
            if "d04" in tc["tag"]:
                errs_d04.append(ae)

        # Build & benchmark real chunked ONNX graph on 1 pinned CPU core (typical 48 coils = nfp=4, nc=6, 256 pts)
        op = _build_chunked_bs_onnx(p_bs, 48, 256, kernel, onnx_dir / f"bs_{kernel}_{p_bs}.onnx")
        with eval_oracle.dedicated_cpu_lease(1):
            so = ort.SessionOptions()
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(op), sess_options=so, providers=["CPUExecutionProvider"])
            s_in = np.random.randn(256, 3).astype(np.float32)
            r_in = np.random.randn(48 * p_bs, 3).astype(np.float32)
            r2_in = np.random.randn(48 * p_bs, 3).astype(np.float32)
            i_in = np.ones((48 * p_bs, 1), dtype=np.float32)
            feed = {"surf_xyz": s_in, "r_flat": r_in, "idl_or_r2": r2_in, "i_flat": i_in}
            for _ in range(5):
                sess.run(None, feed)
            ts = []
            for _ in range(25):
                t_a = time.perf_counter()
                sess.run(None, feed)
                ts.append((time.perf_counter() - t_a) * 1000.0)
            ort_ms = float(np.median(ts))

        max_p90 = float(max(errs_p90)) if errs_p90 else float(max(errs_all))
        max_d04 = float(max(errs_d04)) if errs_d04 else float(max(errs_all))
        passed = bool(max_p90 < 0.002)
        rec = {
            "kernel": kernel,
            "p_bs": p_bs,
            "max_abs_err_all": float(max(errs_all)),
            "max_abs_err_p90_d05": max_p90,
            "max_abs_err_d04": max_d04,
            "ort_1core_cpu_ms_48coils": round(ort_ms, 3),
            "passed_0002_gate": passed,
        }
        results.append(rec)
        print(f"  [Pre-Bet-0] {kernel:6s} P_bs={p_bs:2d} | p90_d05_err={max_p90:.5f} d04_err={max_d04:.5f} | 1c ORT={ort_ms:.2f} ms | pass={passed}", flush=True)

    passing = [r for r in results if r["passed_0002_gate"]]
    chosen = min(passing, key=lambda r: r["ort_1core_cpu_ms_48coils"]) if passing else min(results, key=lambda r: r["max_abs_err_p90_d05"])
    lock = {
        "chosen_kernel": chosen["kernel"],
        "chosen_p_bs": int(chosen["p_bs"]),
        "ort_1core_cpu_ms_48coils": chosen["ort_1core_cpu_ms_48coils"],
        "candidates": results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(lock, indent=2), encoding="utf-8")
    print(f"[Pre-Bet-0 LOCKED] kernel={lock['chosen_kernel']} p_bs={lock['chosen_p_bs']} (1c ORT={lock['ort_1core_cpu_ms_48coils']:.2f} ms) -> {out_p}", flush=True)
    return 0


# =============================================================================
# Stage 1: Phase I Frozen Multi-Basin Flow Prior (3.20M params, ZERO fe loss!)
# =============================================================================


def run_phase1(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Phase I] JAX devices: {jax.devices()}", flush=True)
    jd = np.load(args.joint_dataset, allow_pickle=False)
    sd = np.load(args.sidecar, allow_pickle=False)

    surf_feats_u = jnp.asarray(sd["surf_feats_u"], jnp.float32)
    surf_ze_u = jnp.asarray(sd["surf_ze_u"], jnp.float32)
    bdy_rc_u = jnp.asarray(sd["bdy_rc_u"], jnp.float32)
    bdy_zs_u = jnp.asarray(sd["bdy_zs_u"], jnp.float32)
    a_n_u = jnp.asarray(jd["a_n_u"], jnp.float32)
    elong_u = jnp.asarray(jd["elong_u"], jnp.float32)

    loc_all = jnp.asarray(jd["loc_all"], jnp.float32)
    ctx_all = jnp.asarray(jd["ctx_all"], jnp.float32)
    phi_all = jnp.asarray(jd["phi_all"], jnp.float32)
    axc_all = jnp.asarray(jd["axc_all"], jnp.float32)
    nfp_all = jnp.asarray(jd["nfp_all"], jnp.int32)
    nc_all = jnp.asarray(jd["nc_all"], jnp.int32)
    bdy_all = jnp.asarray(jd["bdy_all"], jnp.int32)
    ach_reqs = jnp.asarray(jd["ach_reqs"], jnp.float32)
    src_np = np.asarray(jd["src_all"], dtype=np.int8)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    nfp_np = np.asarray(jd["nfp_all"], dtype=np.int32)
    nc_np = np.asarray(jd["nc_all"], dtype=np.int32)

    mode_mean_np = np.asarray(sd["cinf_mode_mean"], dtype=np.float32)
    mode_std_np = np.asarray(sd["cinf_mode_std"], dtype=np.float32)
    mode_mean = jnp.asarray(mode_mean_np)
    mode_std = jnp.asarray(mode_std_np)

    cs_tr_idx = np.nonzero((src_np == 0) & (~val_np))[0].astype(np.int32)
    q_tr_idx = np.nonzero((src_np == 1) & (~val_np))[0].astype(np.int32)
    cs_val_idx = np.nonzero((src_np == 0) & val_np)[0].astype(np.int32)
    q_val_idx = np.nonzero((src_np == 1) & val_np)[0].astype(np.int32)
    q_tr_probs = _compute_quasr_sampling_probs(nfp_np[q_tr_idx], nc_np[q_tr_idx], power=0.65) if len(q_tr_idx) else None

    cfg = af.default_amp_flow_config()
    cfg["use_bf16"] = bool(args.use_bf16)
    if args.lock_json and Path(args.lock_json).exists():
        lk = json.loads(Path(args.lock_json).read_text(encoding="utf-8"))
        cfg["p_bs"] = int(lk["chosen_p_bs"])
        cfg["bs_kernel"] = str(lk["chosen_kernel"])

    key = jax.random.PRNGKey(args.seed)
    key, k_init = jax.random.split(key)
    params = scfm.init_fm_params(k_init, cfg)
    ema_params = jax.tree_util.tree_map(lambda x: x.copy(), params)
    print(f"  Phase I initialized: {scfm.count_params(params):,} params | C^inf anchor | NO use_ot | ZERO fe loss", flush=True)

    ks = np.array([abs(i - scfm.COIL_ORDER) for i in range(scfm.N_MODES)], dtype=np.float32)
    w_k = np.where(ks <= 2, 1.4, 1.0).astype(np.float32)
    latent_w = jnp.asarray(np.concatenate([w_k, w_k, w_k, np.array([1.4], np.float32)]), jnp.float32)
    latent_w = latent_w / jnp.mean(latent_w)

    neutral_req = jnp.array([0.45, 0.75, 4.0, 0.02], jnp.float32)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.05,
        peak_value=args.lr,
        warmup_steps=min(1500, max(args.steps // 8, 100)),
        decay_steps=args.steps,
        end_value=args.lr * 0.05,
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    def _sample_hindsight_reqs(rng_k, ach_b):
        k1, k2, k3, k4, k5, k6 = jax.random.split(rng_k, 6)
        B = ach_b.shape[0]
        is_broad = jax.random.uniform(k1, (B,)) < 0.25
        m_cc = jnp.where(is_broad, jax.random.uniform(k2, (B,), minval=0.55, maxval=0.98), jax.random.uniform(k2, (B,), minval=0.88, maxval=1.00))
        m_cp = jnp.where(is_broad, jax.random.uniform(k3, (B,), minval=0.60, maxval=0.98), jax.random.uniform(k3, (B,), minval=0.90, maxval=1.00))
        m_cv = jnp.where(is_broad, jax.random.uniform(k4, (B,), minval=1.00, maxval=2.00), jax.random.uniform(k4, (B,), minval=1.00, maxval=1.18))
        m_fe = jnp.where(is_broad, jnp.exp(jax.random.uniform(k5, (B,), minval=0.0, maxval=1.5)), jax.random.uniform(k5, (B,), minval=1.00, maxval=1.30))
        rq = jnp.stack(
            [
                jnp.clip(ach_b[:, 0] * m_cc, 0.05, 4.0),
                jnp.clip(ach_b[:, 1] * m_cp, 0.10, 4.0),
                jnp.clip(ach_b[:, 2] * m_cv, 0.30, 15.0),
                jnp.clip(ach_b[:, 3] * m_fe, 0.001, 0.50),
            ],
            axis=-1,
        )
        drop = jax.random.uniform(k6, (B,)) < 0.10
        rq_glob = jnp.where(drop[:, None], neutral_req[None, :], rq)
        return rq, rq_glob

    def _loss_fn(p, batch_idx, step_key, eval_mode: bool = False):
        k_req, k_t, k_z, k_sn, k_de, k_dd = jax.random.split(step_key, 6)
        bi = bdy_all[batch_idx]
        sf = surf_feats_u[bi]
        if not eval_mode:
            sf = sf + jax.random.normal(k_sn, sf.shape, dtype=jnp.float32) * jnp.float32(0.015)
        sze = surf_ze_u[bi]
        a_b = a_n_u[bi]
        el_b = elong_u[bi]

        loc_b = loc_all[batch_idx]
        ctx_b = ctx_all[batch_idx]
        phi_b = phi_all[batch_idx]
        axc_b = axc_all[batch_idx]
        nfp_b = nfp_all[batch_idx]
        nc_b = nc_all[batch_idx]
        ach_b = ach_reqs[batch_idx]
        mask_b = idx_nc_j < nc_b[:, None]

        reqs_anc, reqs_glob = (ach_b, ach_b) if eval_mode else _sample_hindsight_reqs(k_req, ach_b)
        ctx_b = ctx_b.at[:, :, -2].set(ctx_b[:, :, -3] + reqs_anc[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_glob, a_b, nfp_b, nc_b, el_b)

        # Dynamic C^inf heat-flow anchor straight from boundary Fourier coeffs!
        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(
            bdy_rc_u[bi], bdy_zs_u[bi], axc_b, phi_b, mask_b, reqs_anc[:, 0], reqs_anc[:, 1], nfp_b, a_b
        )
        x1 = ((loc_b - base_b) - mode_mean[None, None, :]) / mode_std[None, None, :]
        x1 = jnp.where(mask_b[:, :, None], x1, 0.0)
        # Strictly independent conditional prior z0 ~ N(0, I) (NO cross-boundary use_ot!)
        z0 = jnp.where(mask_b[:, :, None], jax.random.normal(k_z, x1.shape, dtype=jnp.float32), 0.0)

        if eval_mode:
            t = jax.random.uniform(k_t, (x1.shape[0],), minval=1e-3, maxval=1.0 - 1e-3)
        else:
            t = jnp.clip(jax.nn.sigmoid(jax.random.normal(k_t, (x1.shape[0],), dtype=jnp.float32)), 1e-3, 1.0 - 1e-3)
        x_t = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * x1
        v_tgt = x1 - z0

        dr = 0.0 if eval_mode else 0.05
        surf_h, c_dec = scfm.encode_surface(p, sf, glob_b, cfg, drop_rate=dr, drop_key=k_de)
        v_hat = scfm.predict_velocity(p, surf_h, sze, c_dec, x_t, t, ctx_b, phi_b, mask_b, nfp_b, cfg, drop_rate=dr, drop_key=k_dd)
        diff = v_hat - v_tgt
        sq = (diff * diff) * latent_w[None, None, :]
        denom = jnp.maximum(jnp.sum(mask_b.astype(jnp.float32)) * float(scfm.LATENT_DIM), 1.0)
        return jnp.sum(jnp.where(mask_b[:, :, None], sq, 0.0)) / denom

    @jax.jit
    def train_step(p, ema_p, st, b_idx, sk):
        loss, grads = jax.value_and_grad(_loss_fn)(p, b_idx, sk, False)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads)
        ups, st_n = opt.update(grads, st, p)
        p_n = optax.apply_updates(p, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.999 * e + 0.001 * x, ema_p, p_n)
        return p_n, ema_n, st_n, loss

    @jax.jit
    def val_step(p, b_idx, sk):
        return _loss_fn(p, b_idx, sk, True)

    rng_np = np.random.default_rng(args.seed + 999)
    n_q_b = int(round(args.batch_size * 0.30)) if len(q_tr_idx) else 0
    n_cs_b = args.batch_size - n_q_b
    val_cs = [jnp.asarray(rng_np.choice(cs_val_idx, size=args.batch_size, replace=(len(cs_val_idx) < args.batch_size))) for _ in range(8)]
    val_q = [jnp.asarray(rng_np.choice(q_val_idx, size=min(args.batch_size, len(q_val_idx)), replace=False)) for _ in range(4)]

    best_val, best_ema = 1e9, None
    hist = []
    acc, cnt = 0.0, 0
    t_tr = time.time()
    for step in range(1, args.steps + 1):
        cs_b = rng_np.choice(cs_tr_idx, size=n_cs_b, replace=False)
        q_b = rng_np.choice(q_tr_idx, size=n_q_b, replace=(len(q_tr_idx) < n_q_b), p=q_tr_probs) if n_q_b > 0 else np.array([], np.int32)
        b_idx = np.concatenate([cs_b, q_b], axis=0) if n_q_b > 0 else cs_b
        key, sk = jax.random.split(key)
        params, ema_params, opt_state, loss = train_step(params, ema_params, opt_state, jnp.asarray(b_idx), sk)
        acc += float(loss); cnt += 1
        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_tr
            print(f"  [Phase I] step {step:6d}/{args.steps} ({step/max(dt,1e-6):5.1f} it/s, {dt:5.0f}s) | fm={acc/cnt:.4f}", flush=True)
            acc, cnt = 0.0, 0
        if step % args.val_every == 0 or step == args.steps:
            vk = jax.random.PRNGKey(777)
            v_cs = float(np.mean([float(val_step(ema_params, vb, jax.random.fold_in(vk, i))) for i, vb in enumerate(val_cs)]))
            v_q = float(np.mean([float(val_step(ema_params, vb, jax.random.fold_in(vk, 100 + i))) for i, vb in enumerate(val_q)]))
            v_c = 0.55 * v_cs + 0.45 * v_q
            hist.append({"step": step, "val_cs": v_cs, "val_q": v_q, "val_comb": v_c})
            tag = ""
            if v_c < best_val:
                best_val = v_c
                best_ema = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), ema_params)
                tag = " *BEST*"
            print(f"    [Phase I VAL {step}] cs={v_cs:.4f} quasr={v_q:.4f} comb={v_c:.4f}{tag}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fin_ema = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), ema_params)
    payload = {
        "stage": "phase1",
        "cfg": cfg,
        "params_gen": best_ema if best_ema is not None else fin_ema,
        "params_gen_final": fin_ema,
        "mode_mean": mode_mean_np,
        "mode_std": mode_std_np,
        "val_history": hist,
        "best_val": float(best_val),
        "elapsed_s": round(time.time() - t0, 1),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[Phase I DONE] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# Stage 2: Phase II Closed-Loop Proximal Operator Delta_psi (Frozen Phase I!)
# =============================================================================


def run_phase2(args) -> int:
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Phase II] Loading frozen Phase I from {args.phase1_ckpt}...", flush=True)
    with Path(args.phase1_ckpt).open("rb") as f:
        p1 = pickle.load(f)
    cfg = dict(p1["cfg"])
    if args.lock_json and Path(args.lock_json).exists():
        lk = json.loads(Path(args.lock_json).read_text(encoding="utf-8"))
        cfg["p_bs"] = int(lk["chosen_p_bs"])
        cfg["bs_kernel"] = str(lk["chosen_kernel"])
    cfg["use_bf16"] = bool(args.use_bf16)

    params_gen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), p1["params_gen"])
    mode_mean = jnp.asarray(p1["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(p1["mode_std"], jnp.float32)

    jd = np.load(args.joint_dataset, allow_pickle=False)
    sd = np.load(args.sidecar, allow_pickle=False)
    surf_feats_u = jnp.asarray(sd["surf_feats_u"], jnp.float32)
    surf_xyz_u = jnp.asarray(sd["surf_xyz_u"], jnp.float32)
    surf_nrm_u = jnp.asarray(sd["surf_nrm_u"], jnp.float32)
    surf_da_u = jnp.asarray(sd["surf_da_u"], jnp.float32)
    surf_ze_u = jnp.asarray(sd["surf_ze_u"], jnp.float32)
    bdy_rc_u = jnp.asarray(sd["bdy_rc_u"], jnp.float32)
    bdy_zs_u = jnp.asarray(sd["bdy_zs_u"], jnp.float32)
    a_n_u = jnp.asarray(jd["a_n_u"], jnp.float32)
    elong_u = jnp.asarray(jd["elong_u"], jnp.float32)

    loc_all = jnp.asarray(jd["loc_all"], jnp.float32)
    ctx_all = jnp.asarray(jd["ctx_all"], jnp.float32)
    phi_all = jnp.asarray(jd["phi_all"], jnp.float32)
    axc_all = jnp.asarray(jd["axc_all"], jnp.float32)
    nfp_all = jnp.asarray(jd["nfp_all"], jnp.int32)
    nc_all = jnp.asarray(jd["nc_all"], jnp.int32)
    bdy_all = jnp.asarray(jd["bdy_all"], jnp.int32)
    ach_reqs = jnp.asarray(jd["ach_reqs"], jnp.float32)
    src_np = np.asarray(jd["src_all"], dtype=np.int8)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    nfp_np = np.asarray(jd["nfp_all"], dtype=np.int32)
    nc_np = np.asarray(jd["nc_all"], dtype=np.int32)

    cs_tr_idx = np.nonzero((src_np == 0) & (~val_np))[0].astype(np.int32)
    q_tr_idx = np.nonzero((src_np == 1) & (~val_np))[0].astype(np.int32)
    q_tr_probs = _compute_quasr_sampling_probs(nfp_np[q_tr_idx], nc_np[q_tr_idx], power=0.65) if len(q_tr_idx) else None

    # Optional certified OOD pool (Bet 1: 40% mix!)
    has_ood = bool(args.ood_cert_npz) and Path(args.ood_cert_npz).exists()
    if has_ood:
        od = np.load(args.ood_cert_npz, allow_pickle=False)
        o_sf = jnp.asarray(od["surf_feats"], jnp.float32)
        o_sxyz = jnp.asarray(od["surf_xyz"], jnp.float32)
        o_snrm = jnp.asarray(od["surf_nrm"], jnp.float32)
        o_sda = jnp.asarray(od["surf_da"], jnp.float32)
        o_sze = jnp.asarray(od["surf_ze"], jnp.float32)
        o_rc = jnp.asarray(od["bdy_rc"], jnp.float32)
        o_zs = jnp.asarray(od["bdy_zs"], jnp.float32)
        o_ctx = jnp.asarray(od["ctx_all"], jnp.float32)
        o_phi = jnp.asarray(od["phi_all"], jnp.float32)
        o_axc = jnp.asarray(od["axc_all"], jnp.float32)
        o_nfp = jnp.asarray(od["nfp_all"], jnp.int32)
        o_nc = jnp.asarray(od["nc_all"], jnp.int32)
        o_a = jnp.asarray(od["a_n_all"], jnp.float32)
        o_el = jnp.asarray(od["elong_all"], jnp.float32)
        o_reqs = jnp.asarray(od["reqs_all"], jnp.float32)
        n_ood_tot = int(o_nfp.shape[0])
        print(f"  Loaded {n_ood_tot} REGCOIL-certified OOD tuples (mix={args.ood_frac:.2f})", flush=True)
    else:
        n_ood_tot = 0

    key = jax.random.PRNGKey(args.seed)
    key, k_fb = jax.random.split(key)
    fb_params = af.init_amp_feedback_params(k_fb, cfg)
    fb_ema = jax.tree_util.tree_map(lambda x: x.copy(), fb_params)
    print(
        f"  Phase II Delta_psi initialized: {scfm.count_params(fb_params):,} params | "
        f"Total AMP-Flow={scfm.count_params(params_gen)+scfm.count_params(fb_params):,} | "
        f"kernel={cfg['bs_kernel']} P_bs={cfg['p_bs']} | M=2 w/ sg(f_1) | super-Nyquist 36x24 loss",
        flush=True,
    )

    phys_eval = af.make_amp_physics_engine(p_bs=int(cfg["p_bs"]), p_geom=int(cfg["p_geom"]), kernel=str(cfg["bs_kernel"]), cfg=cfg)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]
    mu_prox = jnp.float32(cfg["mu_prox"])
    n_ze_loss = 36   # >= max(32, 3*Nc) for all Nc <= 12 (strictly super-Nyquist!)
    n_th_loss = 24

    # Auto-calibrate GT perturbation noise sigma_eta so 70-80% start outside Omega_eps (Professor Watch-Out #3!)
    def _relax_gt_reqs(ach_b, k_r):
        k1, k2, k3, k4 = jax.random.split(k_r, 4)
        B = ach_b.shape[0]
        r_cc = jnp.clip((ach_b[:, 0] / jnp.float32(cfg["margin_cc"])) * jax.random.uniform(k1, (B,), minval=0.80, maxval=0.98), 0.05, 4.0)
        r_cp = jnp.clip((ach_b[:, 1] / jnp.float32(cfg["margin_cp"])) * jax.random.uniform(k2, (B,), minval=0.82, maxval=0.98), 0.10, 4.0)
        r_cv = jnp.clip((ach_b[:, 2] / jnp.float32(cfg["margin_cv"])) * jax.random.uniform(k3, (B,), minval=1.02, maxval=1.25), 0.40, 15.0)
        r_fe = jnp.clip((ach_b[:, 3] / jnp.float32(cfg["margin_fe"])) * jax.random.uniform(k4, (B,), minval=1.02, maxval=1.35), 0.005, 0.25)
        return jnp.stack([r_cc, r_cp, r_cv, r_fe], axis=-1)

    @jax.jit
    def _probe_sigma_eta(b_idx, sig_eta, k_pr):
        bi = bdy_all[b_idx]
        nc_b = nc_all[b_idx]
        mask_b = idx_nc_j < nc_b[:, None]
        reqs_b = _relax_gt_reqs(ach_reqs[b_idx], k_pr)
        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(
            bdy_rc_u[bi], bdy_zs_u[bi], axc_all[b_idx], phi_all[b_idx], mask_b, reqs_b[:, 0], reqs_b[:, 1], nfp_all[b_idx], a_n_u[bi]
        )
        x_gt = jnp.where(mask_b[:, :, None], ((loc_all[b_idx] - base_b) - mode_mean[None, None, :]) / mode_std[None, None, :], 0.0)
        x_pert = x_gt + jnp.where(mask_b[:, :, None], jax.random.normal(k_pr, x_gt.shape) * sig_eta, 0.0)
        loc_p = base_b + x_pert * mode_std[None, None, :] + mode_mean[None, None, :]
        out = jax.vmap(phys_eval)(loc_p, axc_all[b_idx], phi_all[b_idx], mask_b, nfp_all[b_idx], surf_xyz_u[bi], surf_nrm_u[bi], surf_da_u[bi], a_n_u[bi], reqs_b)
        return jnp.mean((out["j_hinge"] > 1e-4).astype(jnp.float32))

    rng_np = np.random.default_rng(args.seed + 123)
    cal_idx = jnp.asarray(rng_np.choice(cs_tr_idx, size=128, replace=False))
    best_sig = 0.04
    best_gap = 1e9
    for cand_s in (0.005, 0.012, 0.025, 0.05, 0.08, 0.14):
        frac_out = float(_probe_sigma_eta(cal_idx, jnp.float32(cand_s), jax.random.PRNGKey(42)))
        if abs(frac_out - 0.75) < best_gap:
            best_gap = abs(frac_out - 0.75)
            best_sig = cand_s
        print(f"    [sigma_eta cal] sigma={cand_s:.3f} -> outside_Omega_eps={frac_out:.3f}", flush=True)
    sigma_eta = jnp.float32(best_sig)
    print(f"  Locked sigma_eta = {best_sig:.3f} (target 70-80% outside Omega_eps)", flush=True)

    # Fast 4-step Heun Phase I generator (FROZEN!) for generating realistic C^(0) starts on GPU!
    def _gen_phase1_batch(sf, sze, ctx, phi, msk, nfp, glob_b, z0):
        surf_h, c_dec = scfm.encode_surface(params_gen, sf, glob_b, cfg)
        ca_kv = scfm.precompute_ca_kv(params_gen, surf_h, cfg)
        dt = jnp.float32(0.25)

        def _heun(x, i):
            t0_ = jnp.full((x.shape[0],), jnp.float32(i) * dt, dtype=jnp.float32)
            t1_ = jnp.minimum(t0_ + dt, 1.0)
            v0 = scfm.predict_velocity(params_gen, surf_h, sze, c_dec, x, t0_, ctx, phi, msk, nfp, cfg, ca_kv_cache=ca_kv)
            v1 = scfm.predict_velocity(params_gen, surf_h, sze, c_dec, x + dt * v0, t1_, ctx, phi, msk, nfp, cfg, ca_kv_cache=ca_kv)
            return (x + 0.5 * dt * (v0 + v1)) * msk[:, :, None], None

        x_fin, _ = jax.lax.scan(_heun, z0 * msk[:, :, None], jnp.arange(4))
        return jax.lax.stop_gradient(x_fin), jax.lax.stop_gradient(surf_h)

    def _batch_loss(p_fb, sf, sxyz, snrm, sda, sze, brc, bzs, ctx, phi, axc, nfp, nc, a_b, el_b, reqs_b, x0_in, is_gt_branch, step_key):
        k_z, k_jit = jax.random.split(step_key, 2)
        B = sf.shape[0]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs_b[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs_b, a_b, nfp, nc, el_b)

        base_b = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(brc, bzs, axc, phi, msk, reqs_b[:, 0], reqs_b[:, 1], nfp, a_b)
        z0 = jax.random.normal(k_z, (B, scfm.NC_MAX, scfm.LATENT_DIM), dtype=jnp.float32)
        x_gen, surf_h = _gen_phase1_batch(sf, sze, ctx_c, phi, msk, nfp, glob_b, z0)
        x0 = jnp.where(is_gt_branch[:, None, None], x0_in, x_gen) * msk[:, :, None]

        # Build genuine super-Nyquist phase-jittered loss grid (36 x 24 = 864 pts) from real Fourier coeffs!
        ku1, ku2 = jax.random.split(k_jit, 2)
        u_ze = jax.random.uniform(ku1, (B,), minval=0.0, maxval=1.0)
        u_th = jax.random.uniform(ku2, (B,), minval=0.0, maxval=1.0)

        def _make_loss_grid(rc_i, zs_i, nf_i, uz, ut):
            th_l = (jnp.arange(n_th_loss, dtype=jnp.float32) + ut) * (2.0 * math.pi / float(n_th_loss))
            ze_l = (jnp.arange(n_ze_loss, dtype=jnp.float32) + uz) * (math.pi / (jnp.maximum(nf_i.astype(jnp.float32), 1.0) * float(n_ze_loss)))
            return af.eval_surface_grid_jax(rc_i, zs_i, nf_i, th_l, ze_l)

        l_xyz, l_nrm, l_da, _ = jax.vmap(_make_loss_grid)(brc, bzs, nfp, u_ze, u_th)

        # Step 0 feedback features on 256-pt cloud (stop_gradient on input features!)
        phys_ckpt = jax.checkpoint(phys_eval)
        loc0 = base_b + x0 * mode_std[None, None, :] + mode_mean[None, None, :]
        ev0 = jax.vmap(phys_ckpt)(loc0, axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b)
        f_surf_0 = jax.lax.stop_gradient(ev0["f_surf"])
        f_coil_0 = jax.lax.stop_gradient(ev0["f_coil"])
        dx1 = af.apply_amp_feedback_step(
            p_fb, x0, f_surf_0, f_coil_0, sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, 0, cfg, surf_h_enc=surf_h
        )
        x1 = (x0 + dx1) * msk[:, :, None]
        loc1 = base_b + x1 * mode_std[None, None, :] + mode_mean[None, None, :]

        # Step 1 super-Nyquist loss + step 1 feedback features (MANDATORY stop_gradient on f_1!)
        ev1_loss = jax.vmap(phys_ckpt)(loc1, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)
        ev1_fb = jax.vmap(phys_ckpt)(jax.lax.stop_gradient(loc1), axc, phi, msk, nfp, sxyz, snrm, sda, a_b, reqs_b)
        f_surf_1 = jax.lax.stop_gradient(ev1_fb["f_surf"])
        f_coil_1 = jax.lax.stop_gradient(ev1_fb["f_coil"])

        dx2 = af.apply_amp_feedback_step(
            p_fb, x1, f_surf_1, f_coil_1, sf, sxyz, sze, ctx_c, axc, phi, msk, nfp, a_b, glob_b, 1, cfg, surf_h_enc=surf_h
        )
        x2 = (x1 + dx2) * msk[:, :, None]
        loc2 = base_b + x2 * mode_std[None, None, :] + mode_mean[None, None, :]
        ev2_loss = jax.vmap(phys_ckpt)(loc2, axc, phi, msk, nfp, l_xyz, l_nrm, l_da, a_b, reqs_b, sxyz)

        # Un-gated Dead-Zone Hinge-Proximal Loss (soft-capped only for extreme outlier stability!)
        cap = lambda z: 25.0 * jnp.log1p(jnp.maximum(z, 0.0) / 25.0)
        j1 = jnp.mean(cap(ev1_loss["j_hinge"]))
        j2 = jnp.mean(cap(ev2_loss["j_hinge"]))
        prox = 0.5 * mu_prox * jnp.mean(jnp.sum(msk[:, :, None] * (x2 - x0) ** 2, axis=(1, 2)))
        tot = j2 + 0.3 * j1 + prox
        aux = (j2, j1, prox, jnp.mean(ev2_loss["fe_max"]), jnp.mean(ev0["fe_max"]), jnp.mean((ev2_loss["j_raw"] <= 1e-6).astype(jnp.float32)))
        return tot, aux

    sched = optax.warmup_cosine_decay_schedule(
        init_value=args.lr * 0.05, peak_value=args.lr, warmup_steps=min(400, max(args.steps // 10, 50)),
        decay_steps=args.steps, end_value=args.lr * 0.05,
    )
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(learning_rate=sched, weight_decay=1e-4))
    opt_state = opt.init(fb_params)

    @jax.jit
    def train_step(p_fb, ema_fb, st, real_idx, ood_idx, sk):
        k_req, k_gt, k_loss = jax.random.split(sk, 3)
        bi = bdy_all[real_idx]
        nc_r = nc_all[real_idx]
        msk_r = idx_nc_j < nc_r[:, None]
        reqs_r = _relax_gt_reqs(ach_reqs[real_idx], k_req)
        base_r = jax.vmap(af.make_cinf_anchor_from_fourier_jax)(
            bdy_rc_u[bi], bdy_zs_u[bi], axc_all[real_idx], phi_all[real_idx], msk_r, reqs_r[:, 0], reqs_r[:, 1], nfp_all[real_idx], a_n_u[bi]
        )
        x_gt = jnp.where(msk_r[:, :, None], ((loc_all[real_idx] - base_r) - mode_mean[None, None, :]) / mode_std[None, None, :], 0.0)
        k_g1, k_g2 = jax.random.split(k_gt, 2)
        x_gt_pert = x_gt + jnp.where(msk_r[:, :, None], jax.random.normal(k_g1, x_gt.shape) * sigma_eta, 0.0)
        is_gt_r = jax.random.uniform(k_g2, (real_idx.shape[0],)) < 0.50

        if has_ood and ood_idx.shape[0] > 0:
            sf = jnp.concatenate([surf_feats_u[bi], o_sf[ood_idx]], axis=0)
            sxyz = jnp.concatenate([surf_xyz_u[bi], o_sxyz[ood_idx]], axis=0)
            snrm = jnp.concatenate([surf_nrm_u[bi], o_snrm[ood_idx]], axis=0)
            sda = jnp.concatenate([surf_da_u[bi], o_sda[ood_idx]], axis=0)
            sze = jnp.concatenate([surf_ze_u[bi], o_sze[ood_idx]], axis=0)
            brc = jnp.concatenate([bdy_rc_u[bi], o_rc[ood_idx]], axis=0)
            bzs = jnp.concatenate([bdy_zs_u[bi], o_zs[ood_idx]], axis=0)
            ctx = jnp.concatenate([ctx_all[real_idx], o_ctx[ood_idx]], axis=0)
            phi = jnp.concatenate([phi_all[real_idx], o_phi[ood_idx]], axis=0)
            axc = jnp.concatenate([axc_all[real_idx], o_axc[ood_idx]], axis=0)
            nfp = jnp.concatenate([nfp_all[real_idx], o_nfp[ood_idx]], axis=0)
            nc = jnp.concatenate([nc_r, o_nc[ood_idx]], axis=0)
            a_b = jnp.concatenate([a_n_u[bi], o_a[ood_idx]], axis=0)
            el_b = jnp.concatenate([elong_u[bi], o_el[ood_idx]], axis=0)
            reqs_b = jnp.concatenate([reqs_r, o_reqs[ood_idx]], axis=0)
            x0_in = jnp.concatenate([x_gt_pert, jnp.zeros((ood_idx.shape[0], scfm.NC_MAX, scfm.LATENT_DIM), jnp.float32)], axis=0)
            is_gt = jnp.concatenate([is_gt_r, jnp.zeros((ood_idx.shape[0],), jnp.bool_)], axis=0)
        else:
            sf, sxyz, snrm, sda, sze = surf_feats_u[bi], surf_xyz_u[bi], surf_nrm_u[bi], surf_da_u[bi], surf_ze_u[bi]
            brc, bzs = bdy_rc_u[bi], bdy_zs_u[bi]
            ctx, phi, axc, nfp, nc = ctx_all[real_idx], phi_all[real_idx], axc_all[real_idx], nfp_all[real_idx], nc_r
            a_b, el_b, reqs_b, x0_in, is_gt = a_n_u[bi], elong_u[bi], reqs_r, x_gt_pert, is_gt_r

        # Microbatch gradient accumulation (4 microbatches x 16 = exact batch=64 at 1/4 peak VRAM!)
        n_mb = 4 if sf.shape[0] >= 32 and (sf.shape[0] % 4 == 0) else 1
        mb_sz = sf.shape[0] // n_mb
        vg_mb = jax.value_and_grad(_batch_loss, has_aux=True)

        def _acc_mb(carry, mb_i):
            tot_a, aux_a, g_a = carry
            s0 = mb_i * mb_sz
            sl = lambda arr: jax.lax.dynamic_slice_in_dim(arr, s0, mb_sz, axis=0)
            (t_i, a_i), g_i = vg_mb(
                p_fb, sl(sf), sl(sxyz), sl(snrm), sl(sda), sl(sze), sl(brc), sl(bzs),
                sl(ctx), sl(phi), sl(axc), sl(nfp), sl(nc), sl(a_b), sl(el_b), sl(reqs_b),
                sl(x0_in), sl(is_gt), jax.random.fold_in(k_loss, mb_i),
            )
            g_new = jax.tree_util.tree_map(lambda a, b: a + b, g_a, g_i)
            aux_new = tuple(x + y for x, y in zip(aux_a, a_i))
            return (tot_a + t_i, aux_new, g_new), None

        z_grads = jax.tree_util.tree_map(jnp.zeros_like, p_fb)
        z_aux = tuple(jnp.float32(0.0) for _ in range(6))
        (tot_s, aux_s, grads_s), _ = jax.lax.scan(_acc_mb, (jnp.float32(0.0), z_aux, z_grads), jnp.arange(n_mb))
        inv_mb = jnp.float32(1.0 / float(n_mb))
        tot = tot_s * inv_mb
        aux = tuple(x * inv_mb for x in aux_s)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g * inv_mb, jnp.zeros_like(g)), grads_s)
        ups, st_n = opt.update(grads, st, p_fb)
        p_n = optax.apply_updates(p_fb, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema_fb, p_n)
        return p_n, ema_n, st_n, tot, aux

    n_ood_b = int(round(args.batch_size * args.ood_frac)) if has_ood else 0
    n_real_b = args.batch_size - n_ood_b
    n_q_b = int(round(n_real_b * 0.30)) if len(q_tr_idx) else 0
    n_cs_b = n_real_b - n_q_b

    t_tr = time.time()
    accs = np.zeros(6, dtype=np.float64)
    cnt = 0
    for step in range(1, args.steps + 1):
        cs_b = rng_np.choice(cs_tr_idx, size=n_cs_b, replace=False)
        q_b = rng_np.choice(q_tr_idx, size=n_q_b, replace=(len(q_tr_idx) < n_q_b), p=q_tr_probs) if n_q_b > 0 else np.array([], np.int32)
        r_idx = np.concatenate([cs_b, q_b], axis=0) if n_q_b > 0 else cs_b
        o_idx = rng_np.choice(n_ood_tot, size=n_ood_b, replace=(n_ood_tot < n_ood_b)).astype(np.int32) if n_ood_b > 0 else np.array([], np.int32)
        key, sk = jax.random.split(key)
        fb_params, fb_ema, opt_state, tot, aux = train_step(fb_params, fb_ema, opt_state, jnp.asarray(r_idx), jnp.asarray(o_idx), sk)
        accs += np.array([float(x) for x in aux], dtype=np.float64)
        cnt += 1
        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t_tr
            m = accs / max(cnt, 1)
            print(
                f"  [Phase II] step {step:5d}/{args.steps} ({step/max(dt,1e-6):5.2f} it/s, {dt:5.0f}s) | "
                f"J2={m[0]:.4f} J1={m[1]:.4f} prox={m[2]:.4f} | fe0={m[4]:.3f}->fe2={m[3]:.3f} | raw_pass={m[5]:.3f}",
                flush=True,
            )
            accs[:] = 0.0; cnt = 0

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "stage": "amp_flow_v3",
        "cfg": cfg,
        "params_gen": p1["params_gen"],
        "params_fb": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), fb_ema),
        "params_fb_raw": jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), fb_params),
        "mode_mean": p1["mode_mean"],
        "mode_std": p1["mode_std"],
        "sigma_eta": float(best_sig),
        "ood_cert_used": has_ood,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with out_p.open("wb") as f:
        pickle.dump(payload, f)
    print(f"[Phase II DONE] Saved {out_p} ({out_p.stat().st_size/1e6:.1f} MB) in {payload['elapsed_s']}s", flush=True)
    return 0


# =============================================================================
# Predictor Factory & Stages 3/4/5 (Bet 0 Gatekeeper, Full v1.1 Eval, Conditional ReFlow)
# =============================================================================


def make_amp_flow_predictor(
    ckpt_path: Path,
    n_steps: int = 6,
    method: str = "euler",
    fb_steps: int = 2,
    arm: str = "amp",  # "phase1", "amp", "lbfgs", "cggn"
    arm_iters: int = 2,
    skip_if_feasible: bool = True,
    tighten_loose_reqs: bool = True,
):
    """Build JIT predictor for any Bet-0 arm (A=phase1, B1=lbfgs, B2=cggn, C=amp M=1,2) on identical z0!"""
    import jax
    import jax.numpy as jnp

    with ckpt_path.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = False
    params_gen = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_gen"])
    params_fb = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_fb"]) if "params_fb" in ckpt else None
    mode_mean = jnp.asarray(ckpt["mode_mean"], jnp.float32)
    mode_std = jnp.asarray(ckpt["mode_std"], jnp.float32)

    # On 1-core CPU: use exact active (nfp, nc) slicing for minimal FLOPs.
    # On GPU multi-shape eval: pad to fixed NC_MAX=12 & fixed_nfp=None so only 2 XLA graphs compile (never hits vm.max_map_count)!
    use_active_slice = (jax.default_backend() == "cpu")
    jit_cache: dict[tuple[int, int, int, int], Any] = {}

    def _get_fn(K: int, nfp_val: int, nc_val: int, n_fb_pts: int):
        kc = (int(K), int(nfp_val) if use_active_slice else 0, int(nc_val), int(n_fb_pts))
        if kc in jit_cache:
            return jit_cache[kc]
        if len(jit_cache) >= 64:
            jit_cache.clear()

        phys_eval = af.make_amp_physics_engine(
            p_bs=int(cfg["p_bs"]),
            p_geom=int(cfg["p_geom"]),
            kernel=str(cfg["bs_kernel"]),
            cfg=cfg,
            fixed_nfp=int(nfp_val) if use_active_slice else None,
        )
        lbfgs_fn = af.make_arm_b1_lbfgs_solver(phys_eval, mu_prox=float(cfg["mu_prox"]), n_steps=max(1, arm_iters)) if arm == "lbfgs" else None
        cggn_fn = af.make_arm_b2_cggn_solver(phys_eval, mu_prox=float(cfg["mu_prox"]), n_gn_steps=max(1, arm_iters), cg_iters=5) if arm == "cggn" else None

        @jax.jit
        def _run(sf_enc, sze_enc, sf_fb, sxyz_fb, snrm_fb, sda_fb, sze_fb, ctx, phi, axc, msk, nfp_i, a_n, glob_c, base_1, reqs_j, z0):
            x0_k = scfm.sample_flow_ode(
                params_gen, sf_enc, sze_enc, ctx, phi, msk, nfp_i, glob_c, z0, cfg=cfg, n_steps=n_steps, method=method
            )
            if arm == "phase1" or (arm == "amp" and fb_steps <= 0):
                loc = base_1[None, :, :] + x0_k * mode_std[None, None, :] + mode_mean[None, None, :]
                return loc, jnp.zeros((K,), jnp.float32)

            if arm == "amp":
                surf_h_1, _ = scfm.encode_surface(params_gen, sf_enc, glob_c, cfg)
                sh_b = jnp.broadcast_to(surf_h_1[None], (K,) + surf_h_1.shape) if n_fb_pts == scfm.N_SURF else None
                sf_fb_k = jnp.broadcast_to(sf_fb[None], (K,) + sf_fb.shape)
                sxyz_k = jnp.broadcast_to(sxyz_fb[None], (K,) + sxyz_fb.shape)
                sze_k = jnp.broadcast_to(sze_fb[None], (K,) + sze_fb.shape)
                ctx_k = jnp.broadcast_to(ctx[None], (K,) + ctx.shape)
                axc_k = jnp.broadcast_to(axc[None], (K,) + axc.shape)
                phi_k = jnp.broadcast_to(phi[None], (K,) + phi.shape)
                msk_k = jnp.broadcast_to(msk[None], (K,) + msk.shape)
                nfp_k = jnp.full((K,), nfp_i, jnp.int32)
                a_k = jnp.full((K,), a_n, jnp.float32)
                g_k = jnp.broadcast_to(glob_c[None], (K,) + glob_c.shape)

                x_cur = x0_k
                for s_i in range(fb_steps):
                    loc_c = base_1[None, :, :] + x_cur * mode_std[None, None, :] + mode_mean[None, None, :]
                    ev = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc_c)
                    dx = af.apply_amp_feedback_step(
                        params_fb, x_cur, ev["f_surf"], ev["f_coil"], sf_fb_k, sxyz_k, sze_k,
                        ctx_k, axc_k, phi_k, msk_k, nfp_k, a_k, g_k, s_i, cfg, surf_h_enc=sh_b,
                    )
                    if skip_if_feasible:
                        need = (ev["j_raw"] > 1e-6).astype(jnp.float32)[:, None, None]
                        dx = dx * need
                    x_cur = (x_cur + dx) * msk_k[:, :, None]
                loc = base_1[None, :, :] + x_cur * mode_std[None, None, :] + mode_mean[None, None, :]
                ev_f = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
                return loc, ev_f["fe_max"]

            if arm == "lbfgs":
                x_fin = jax.vmap(lambda x1: lbfgs_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x0_k)
                loc = base_1[None, :, :] + x_fin * mode_std[None, None, :] + mode_mean[None, None, :]
                ev_f = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
                return loc, ev_f["fe_max"]

            if arm == "cggn":
                x_fin = jax.vmap(lambda x1: cggn_fn(x1, base_1, mode_mean, mode_std, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(x0_k)
                loc = base_1[None, :, :] + x_fin * mode_std[None, None, :] + mode_mean[None, None, :]
                ev_f = jax.vmap(lambda lc: phys_eval(lc, axc, phi, msk, nfp_i, sxyz_fb, snrm_fb, sda_fb, a_n, reqs_j))(loc)
                return loc, ev_f["fe_max"]

            raise ValueError(f"Unknown arm={arm}")

        jit_cache[kc] = _run
        return _run

    @jax.jit
    def _anchor_exact_train_fn(rc_p, zs_p, ax_a, phi_a, msk_a, r_cc, r_cp, nfp_i, a_n):
        return af.make_cinf_anchor_from_fourier_jax(rc_p, zs_p, ax_a, phi_a, msk_a, r_cc, r_cp, nfp_i, a_n)

    def sample_coilsets(r_cos, z_sin, reqs, nfp: int, ncoils: int, K: int = 1, seed: int = 0, minor_radius: float | None = None):
        t0 = time.perf_counter()
        rq = np.asarray(reqs, dtype=np.float64).copy()
        if tighten_loose_reqs:
            rq[0] = max(rq[0], 0.25)
            rq[1] = max(rq[1], 0.42)
            rq[2] = min(rq[2], 6.0)
            rq[3] = min(rq[3], 0.06)
        cl = scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=16, minor_radius=minor_radius, canonical_arclength=True)
        if use_active_slice:
            n_ze_fb = max(16, 2 * int(ncoils) + 4)
        else:
            n_ze_fb = 16 if int(ncoils) <= 6 else (28 if int(ncoils) <= scfm.NC_MAX else 2 * int(ncoils) + 4)
        cl_fb = cl if n_ze_fb == 16 else scfm.extract_surface_cloud(r_cos, z_sin, nfp=int(nfp), sym=True, n_th=16, n_ze=n_ze_fb, minor_radius=minor_radius, canonical_arclength=True)

        ctx, phi_c, ax_c = scfm.extract_coil_local_context(
            r_cos, z_sin, nfp=int(nfp), ncoils=int(ncoils), axis_rz_fp=cl["axis_rz_fp"], minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], reqs=rq
        )
        rc_p, zs_p = af.pad_boundary_fourier(r_cos, z_sin, R0=cl["R0"])
        nc_buf = int(ncoils) if use_active_slice else max(scfm.NC_MAX, int(ncoils))
        ctx_b = np.zeros((nc_buf, ctx.shape[1]), dtype=np.float32); ctx_b[:ncoils] = ctx
        phi_b = np.zeros((nc_buf,), dtype=np.float32); phi_b[:ncoils] = phi_c
        ax_b = np.zeros((nc_buf, 2), dtype=np.float32); ax_b[:ncoils] = ax_c
        msk_b = np.zeros((nc_buf,), dtype=bool); msk_b[:ncoils] = True
        base_b = _anchor_exact_train_fn(
            jnp.asarray(rc_p), jnp.asarray(zs_p), jnp.asarray(ax_b), jnp.asarray(phi_b), jnp.asarray(msk_b),
            jnp.float32(rq[0]), jnp.float32(rq[1]), jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]),
        )
        glob_c = scfm.make_global_cond(rq, cl["minor_radius_n"], int(nfp), int(ncoils), cl["max_elong"])

        fn = _get_fn(int(K), int(nfp), nc_buf, int(cl_fb["surf_xyz"].shape[0]))
        z0_act = jax.random.normal(jax.random.PRNGKey(int(seed)), (int(K), int(ncoils), scfm.LATENT_DIM), jnp.float32)
        z0 = z0_act if nc_buf == int(ncoils) else jnp.zeros((int(K), nc_buf, scfm.LATENT_DIM), jnp.float32).at[:, :ncoils, :].set(z0_act)
        loc_k, fe_fb_k = fn(
            jnp.asarray(cl["surf_feats"]), jnp.asarray(cl["surf_ze"]),
            jnp.asarray(cl_fb["surf_feats"]), jnp.asarray(cl_fb["surf_xyz"]), jnp.asarray(cl_fb["surf_nrm"]), jnp.asarray(cl_fb["surf_da"]), jnp.asarray(cl_fb["surf_ze"]),
            jnp.asarray(ctx_b), jnp.asarray(phi_b), jnp.asarray(ax_b), jnp.asarray(msk_b),
            jnp.int32(nfp), jnp.float32(cl["minor_radius_n"]), jnp.asarray(glob_c), base_b, jnp.asarray(rq, jnp.float32), z0,
        )
        loc_k.block_until_ready()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        loc_np = np.asarray(loc_k, dtype=np.float64)
        fe_fb_np = np.asarray(fe_fb_k, dtype=np.float64)
        coils_list = [
            scfm.local_to_desc_coils(
                loc_np[j, :ncoils], ax_c=ax_c, phi_c=phi_c, minor_radius_n=cl["minor_radius_n"], R0=cl["R0"], use_current_simplex=True
            )
            for j in range(int(K))
        ]
        return coils_list, fe_fb_np, dt_ms

    def predict_best(r_cos, z_sin, reqs, nfp: int, ncoils: int, seed: int = 0, minor_radius: float | None = None):
        coils_k, fe_fb_k, dt_ms = sample_coilsets(r_cos, z_sin, reqs, nfp, ncoils, K=1, seed=seed, minor_radius=minor_radius)
        return coils_k[0], {"supported": True, "init_ms": dt_ms, "fe_fb": float(fe_fb_k[0])}

    return predict_best, sample_coilsets, cfg


def _eval_step0_suite(
    instances: list[rb.BenchmarkInstance],
    predict_fn,
    tag: str,
    seed_offset: int = 0,
    orig_indices: list[int] | None = None,
) -> dict[str, Any]:
    from desc.equilibrium import Equilibrium

    # Group by (boundary Fourier shape, nfp, ncoils) so DESC & predictor stay 100% hot with ZERO recompilation!
    order = sorted(
        range(len(instances)),
        key=lambda idx: (instances[idx].r_cos.shape, int(instances[idx].nfp), int(instances[idx].ncoils)),
    )
    recs: list[dict[str, Any] | None] = [None] * len(instances)
    fe_ratios = []
    for loc_i in order:
        inst = instances[loc_i]
        true_i = int(orig_indices[loc_i]) if orig_indices is not None else (int(seed_offset) + int(loc_i))
        dsurf = rb.build_desc_surface(inst.r_cos, inst.z_sin, nfp=inst.nfp, sym=inst.sym)
        eq = Equilibrium(surface=dsurf, check_orientation=False, ensure_nested=False)
        ax_xyz = rb.extract_magnetic_axis_xyz(eq)
        (cx, cy, cz, cur), info = predict_fn(inst.r_cos, inst.z_sin, inst.reqs, inst.nfp, inst.ncoils, seed=1000 + true_i, minor_radius=inst.minor_radius)
        ev = rb.evaluate_coilset_desc_full(
            eq=eq, cx=cx, cy=cy, cz=cz, currents=cur, reqs=inst.reqs,
            nfp=inst.nfp, sym=inst.sym, surf_m=80, surf_n=80, coil_n=200,
            check_linking=True, check_outside_plasma=True, check_self_intersection=True,
            axis_curve=ax_xyz, r_cos=inst.r_cos, z_sin=inst.z_sin,
        )
        if info.get("fe_fb", 0.0) > 1e-5:
            fe_ratios.append(float(ev["max_normalized_field_error"]) / float(info["fe_fb"]))
        recs[loc_i] = {
            "orig_i": true_i,
            "id": inst.instance_id,
            "strict": bool(ev["strict"]),
            "phys": bool(ev["physically_valid_strict"]),
            "score": float(ev["score"]),
            "fe": float(ev["max_normalized_field_error"]),
            "si": bool(ev["physical_gates"]["no_self_intersection"]),
            "lk": bool(ev["physical_gates"]["linking_passed"]),
            "init_ms": float(info["init_ms"]),
        }
    recs_f = [r for r in recs if r is not None]
    out = {
        "n": len(recs_f),
        "strict": float(np.mean([r["strict"] for r in recs_f])),
        "phys": float(np.mean([r["phys"] for r in recs_f])),
        "mean_score": float(np.mean([r["score"] for r in recs_f])),
        "fe_median": float(np.median([r["fe"] for r in recs_f])),
        "si_rate": float(np.mean([r["si"] for r in recs_f])),
        "lk_rate": float(np.mean([r["lk"] for r in recs_f])),
        "init_ms_median": float(np.median([r["init_ms"] for r in recs_f])),
        "fe_80x80_over_fb_median": float(np.median(fe_ratios)) if fe_ratios else None,
        "per_instance": recs_f,
    }
    print(
        f"  [{tag}] strict={out['strict']:.3f} phys={out['phys']:.3f} mean={out['mean_score']:.3f} "
        f"fe_med={out['fe_median']:.4f} SI={out['si_rate']:.3f} Lk={out['lk_rate']:.3f} ms={out['init_ms_median']:.1f}",
        flush=True,
    )
    return out


def _build_alien_triad() -> list[rb.BenchmarkInstance]:
    """Exact alien triad from Professor Bet-0 Gatekeeper: ITER_nc9, HSX_nc12, W7X_cp=1.2a."""
    from scripts.probe_envelope_limits import _make_iter_like_tokamak

    ood_all, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    planar_all, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    hsx = [x for x in ood_all if x.instance_id == "desc_hsx_qa_qh"][0]
    w7x = [x for x in planar_all if x.instance_id == "desc_w7_x_planar_qi"][0]

    triad = []
    # 1. ITER_nc9
    rc_it, zs_it = _make_iter_like_tokamak()
    _, a_it, _ = scfm.compute_minor_radius_from_rz(rc_it, zs_it, 1)
    triad.append(
        rb.BenchmarkInstance(
            instance_id="alien_ITER_nc9", category="alien", source="synthetic",
            nfp=1, ncoils=9, sym=True, r_cos=rc_it, z_sin=zs_it,
            reqs=np.array([0.20, 0.55, 4.0, 0.02], np.float64), minor_radius=float(a_it),
        )
    )
    # 2. HSX_nc12
    triad.append(
        rb.BenchmarkInstance(
            instance_id="alien_HSX_nc12", category="alien", source="desc_builtin",
            nfp=int(hsx.nfp), ncoils=12, sym=True, r_cos=hsx.r_cos, z_sin=hsx.z_sin,
            reqs=np.array([0.22, 0.65, 4.0, 0.02], np.float64), minor_radius=float(hsx.minor_radius),
        )
    )
    # 3. W7X_cp_1.2a
    triad.append(
        rb.BenchmarkInstance(
            instance_id="alien_W7X_cp12", category="alien", source="desc_builtin",
            nfp=int(w7x.nfp), ncoils=5, sym=True, r_cos=w7x.r_cos, z_sin=w7x.z_sin,
            reqs=np.array([0.35, 1.20, 4.0, 0.02], np.float64), minor_radius=float(w7x.minor_radius),
        )
    )
    return triad


def _measure_1core_cpu_ms_subprocess(ckpt_path: Path, arm: str, fb_steps: int, arm_iters: int, n_steps: int = 6) -> float:
    """Measure honest 1-core pinned CPU inference latency in a clean JAX-CPU subprocess (zero GPU contamination!)."""
    import subprocess

    code = f"""
import os, time, numpy as np
os.environ['JAX_PLATFORMS'] = 'cpu'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['XLA_FLAGS'] = '--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1'
import sys; sys.path.insert(0, {str(REPO_DIR)!r})
import paths; paths.ensure_lib_on_path()
from eval import eval_oracle
from scripts.train_amp_flow import make_amp_flow_predictor
from pathlib import Path
rc = np.zeros((5, 9)); zs = np.zeros((5, 9))
rc[0, 4] = 1.0; rc[1, 4] = 0.14; zs[1, 4] = 0.22; rc[1, 5] = 0.03
reqs = np.array([0.35, 0.70, 3.5, 0.015], dtype=np.float64)
with eval_oracle.dedicated_cpu_lease(1):
    pred, _, _ = make_amp_flow_predictor(Path({str(ckpt_path)!r}), n_steps={n_steps}, method='euler', fb_steps={fb_steps}, arm={arm!r}, arm_iters={arm_iters})
    for _ in range(2):
        pred(rc, zs, reqs, 4, 6, seed=0)
    ts = []
    for k in range(7):
        _, info = pred(rc, zs, reqs, 4, 6, seed=k + 1)
        ts.append(info['init_ms'])
print(f'CPU_MS={{float(np.median(ts)):.3f}}')
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=240)
    for line in proc.stdout.splitlines():
        if line.startswith("CPU_MS="):
            return float(line.split("=", 1)[1])
    print(f"  [WARN] CPU timing subprocess fallback ({arm}): {proc.stderr[-300:]}", flush=True)
    return -1.0


def run_bet0_gatekeeper(args) -> int:
    """Hard Gatekeeper Falsification: Arm A vs B1 (equal-wall-clock L-BFGS) vs B2 (CG-GN) vs C (AMP-Flow M=1,2)."""
    from scripts.eval_learned_regcoil_v11 import eval_pass_at_k_and_multibasin
    from scripts.run_phase3_id_ood_init_baselines import load_id_eval_instances

    t0 = time.time()
    ckpt_p = Path(args.ckpt)
    id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    alien_insts = _build_alien_triad()
    mb_npz = paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz"

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_cache_p = out_dir / "bet0_cpu_ms.json"
    if args.single_arm:
        cpu_ms = {}
        b1_eq_steps = int(args.b1_steps_override)
    elif cpu_cache_p.exists() and cpu_cache_p.stat().st_size > 32:
        cpu_ms = json.loads(cpu_cache_p.read_text(encoding="utf-8"))
        c_ms = cpu_ms.get("arm_C_m2", 44.3)
        b1_eq_steps = 4 if (cpu_ms.get("arm_B1_lbfgs_4", 999.0) <= 1.15 * c_ms) else 2
        print(f"\n[Bet-0 1/3] Reusing cached 1-core CPU ms: {json.dumps(cpu_ms)} (b1_eq_steps={b1_eq_steps})", flush=True)
    else:
        # 1. Measure honest 1-core pinned CPU ms for Arm C (M=1, M=2), Arm B1 (1, 2, 4 steps), and Arm B2 (1-step CG-GN)
        print("\n[Bet-0 1/3] Timing all arms strictly on 1-core pinned CPU (clean JAX-CPU subprocess)...", flush=True)
        cpu_ms = {
            "arm_A_phase1": _measure_1core_cpu_ms_subprocess(ckpt_p, "phase1", 0, 0),
            "arm_C_m1": _measure_1core_cpu_ms_subprocess(ckpt_p, "amp", 1, 0),
            "arm_C_m2": _measure_1core_cpu_ms_subprocess(ckpt_p, "amp", 2, 0),
            "arm_B1_lbfgs_1": _measure_1core_cpu_ms_subprocess(ckpt_p, "lbfgs", 0, 1),
            "arm_B1_lbfgs_2": _measure_1core_cpu_ms_subprocess(ckpt_p, "lbfgs", 0, 2),
            "arm_B1_lbfgs_4": _measure_1core_cpu_ms_subprocess(ckpt_p, "lbfgs", 0, 4),
            "arm_B2_cggn_1": _measure_1core_cpu_ms_subprocess(ckpt_p, "cggn", 0, 1),
        }
        cpu_cache_p.write_text(json.dumps(cpu_ms, indent=2), encoding="utf-8")
        print(f"  1-core CPU ms: {json.dumps(cpu_ms)}", flush=True)

        # Pick equal-wall-clock B1 step count matching Arm C M=2 (minimum 2 steps so B1 is never strawmanned!)
        c_ms = cpu_ms["arm_C_m2"] if cpu_ms["arm_C_m2"] > 0 else 40.0
        b1_eq_steps = 2
        if cpu_ms["arm_B1_lbfgs_2"] > 0 and cpu_ms["arm_B1_lbfgs_4"] > 0:
            b1_eq_steps = 4 if cpu_ms["arm_B1_lbfgs_4"] <= 1.15 * c_ms else 2
        print(f"  Selected equal-wall-clock Arm B1 L-BFGS steps = {b1_eq_steps} (vs Arm C M=2 = {c_ms:.1f} ms)", flush=True)

    # 2. Evaluate every (arm, suite) in its own clean subprocess -> <25k mmaps/proc, zero DESC recompiles!
    arms_spec = [
        ("arm_A_phase1", "phase1", 0, 0),
        (f"arm_B1_lbfgs_{b1_eq_steps}", "lbfgs", 0, b1_eq_steps),
        ("arm_B2_cggn_1", "cggn", 0, 1),
        ("arm_C_amp_m1", "amp", 1, 0),
        ("arm_C_amp_m2", "amp", 2, 0),
    ]

    def _eval_arm_suite_in_proc(name: str, arm_t: str, fb_s: int, a_it: int, suite_key: str) -> Any:
        pred_fn, samp_fn, _ = make_amp_flow_predictor(ckpt_p, n_steps=6, method="euler", fb_steps=fb_s, arm=arm_t, arm_iters=a_it)
        if suite_key == "id_60":
            return _eval_step0_suite(id_insts, pred_fn, f"{name}/ID-60")
        if suite_key == "ood_64":
            return _eval_step0_suite(ood_insts, pred_fn, f"{name}/OOD-64")
        if suite_key.startswith("ood_q"):
            qi = int(suite_key[-1])
            ood_ord = sorted(range(len(ood_insts)), key=lambda idx: (ood_insts[idx].r_cos.shape, int(ood_insts[idx].nfp), int(ood_insts[idx].ncoils)))
            sub_idx = ood_ord[qi * 16 : (qi + 1) * 16]
            return _eval_step0_suite([ood_insts[k] for k in sub_idx], pred_fn, f"{name}/OOD-q{qi}", orig_indices=sub_idx)
        if suite_key == "alien_3":
            return _eval_step0_suite(alien_insts, pred_fn, f"{name}/Alien-3")
        if suite_key == "holdout_30":
            from desc.equilibrium import Equilibrium
            mb_d = np.load(mb_npz, allow_pickle=False)
            mb_idx = json.loads(str(mb_d["__index_json__"]))
            mb_order = sorted(range(len(mb_idx)), key=lambda idx: (int(mb_idx[idx]["nfp"]), int(mb_idx[idx]["ncoils"])))
            mb_gens: list[Any] = [None] * len(mb_idx)
            mb_refs: list[Any] = [None] * len(mb_idx)
            mb_nfps: list[int] = [0] * len(mb_idx)
            mb_as: list[float] = [0.0] * len(mb_idx)
            for i_idx in mb_order:
                rec = mb_idx[i_idx]
                nf, nc, a_mb = int(rec["nfp"]), int(rec["ncoils"]), float(rec["minor_radius"])
                p_ = f"mb_{rec['idx']:03d}"
                r_c, z_s = np.array(mb_d[f"{p_}_r_cos"], np.float64), np.array(mb_d[f"{p_}_z_sin"], np.float64)
                reqs_mb = np.array(mb_d[f"{p_}_reqs"], np.float64)
                rcx, rcy, rcz = np.array(mb_d[f"{p_}_ref_cx"], np.float64), np.array(mb_d[f"{p_}_ref_cy"], np.float64), np.array(mb_d[f"{p_}_ref_cz"], np.float64)
                eq = Equilibrium(surface=rb.build_desc_surface(r_c, z_s, nfp=nf, sym=True), check_orientation=False, ensure_nested=False)
                ax_xyz = rb.extract_magnetic_axis_xyz(eq)
                refs_i = [rb.eval_fourier_coils(rcx[m], rcy[m], rcz[m], n_pts=96)[0] for m in range(rcx.shape[0])]
                coils_k, _, _ = samp_fn(r_c, z_s, reqs_mb, nf, nc, K=16, seed=9000 + i_idx, minor_radius=a_mb)
                gens_i = []
                for cx_k, cy_k, cz_k, cur_k in coils_k:
                    ev = rb.evaluate_coilset_desc_full(
                        eq=eq, cx=cx_k, cy=cy_k, cz=cz_k, currents=cur_k, reqs=reqs_mb, nfp=nf, sym=True,
                        surf_m=80, surf_n=80, coil_n=200, check_linking=False, check_outside_plasma=False, check_self_intersection=False,
                        axis_curve=ax_xyz, r_cos=r_c, z_sin=z_s,
                    )
                    pts_k, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=96)
                    phys_ok = False
                    if ev["strict"] and ev["all_physical_gates_passed"]:
                        pts_lk, _, _, _ = rb.eval_fourier_coils(cx_k, cy_k, cz_k, n_pts=64)
                        phys_ok = bool(
                            rb.check_coilset_linking_gates(pts_lk, ax_xyz, nfp=nf, sym=True)["linking_passed"]
                            and rb.check_coils_outside_plasma(pts_k, r_c, z_s, nfp=nf, sym=True)["coils_outside_plasma"]
                            and rb.check_coil_self_intersection(pts_k, minor_radius=ev["minor_radius"])["no_self_intersection"]
                        )
                    gens_i.append({"strict": ev["strict"], "physically_valid_strict": phys_ok, "pts_unique": pts_k})
                mb_gens[i_idx] = gens_i; mb_refs[i_idx] = refs_i; mb_nfps[i_idx] = nf; mb_as[i_idx] = a_mb
            mb_res = rb.compute_mode_recall_precision(mb_gens, mb_refs, nfps=mb_nfps, minor_radii=mb_as, n_arclength_pts=96)
            cov35_m = float(mb_res["basin_coverage_unconditional"].get("cov@0.35a", 0.0))
            cov50_m = float(mb_res["basin_coverage_unconditional"].get("cov@0.50a", 0.0))
            n_val_m = int(mb_res["n_shapes_with_ge1_valid"])
            print(f"  [{name}/Holdout-30] cov@0.35a={cov35_m:.3f} cov@0.50a={cov50_m:.3f} valid={n_val_m}/30", flush=True)
            return mb_res
        raise ValueError(f"Unknown suite_key={suite_key}")

    if args.single_arm:
        spec_map = {s[0]: s for s in arms_spec}
        nm, at, fbs, ait = spec_map[args.single_arm]
        res_one = _eval_arm_suite_in_proc(nm, at, fbs, ait, args.single_suite)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(res_one, indent=2), encoding="utf-8")
        return 0

    arm_results: dict[str, Any] = {}
    print("\n[Bet-0 2/3] Evaluating all 5 arms head-to-head on identical z0 (clean subprocess per suite)...", flush=True)
    for name, arm_t, fb_s, a_it in arms_spec:
        sub_p = out_dir / f"bet0_arm_{name}.json"
        if sub_p.exists() and sub_p.stat().st_size > 128:
            print(f"  [RESUME {name}] Reusing {sub_p}", flush=True)
            arm_results[name] = json.loads(sub_p.read_text(encoding="utf-8"))
            continue
        print(f"\n--- Evaluating {name} ---", flush=True)
        want_ho = name in ("arm_A_phase1", f"arm_B1_lbfgs_{b1_eq_steps}", "arm_C_amp_m1", "arm_C_amp_m2")
        suites = ["id_60", "ood_q0", "ood_q1", "ood_q2", "ood_q3", "alien_3"] + (["holdout_30"] if want_ho else [])
        arm_d: dict[str, Any] = {"holdout_30": None}
        for sk in suites:
            sp = out_dir / f"bet0_arm_{name}_{sk}.json"
            if sp.exists() and sp.stat().st_size > 64:
                arm_d[sk] = json.loads(sp.read_text(encoding="utf-8"))
                continue
            cmd = [
                sys.executable, "-u", str(Path(__file__).resolve()),
                "--stage", "bet0_gatekeeper", "--ckpt", str(ckpt_p),
                "--single-arm", name, "--single-suite", sk, "--b1-steps-override", str(b1_eq_steps),
                "--out", str(sp),
            ]
            proc = subprocess.run(cmd, cwd=str(REPO_DIR))
            if proc.returncode != 0 or not sp.exists():
                raise RuntimeError(f"Gatekeeper arm {name}/{sk} failed (rc={proc.returncode})")
            arm_d[sk] = json.loads(sp.read_text(encoding="utf-8"))
        # Merge sorted 4x16 OOD chunks back into exact original index order!
        qs = [arm_d.pop(f"ood_q{qi}") for qi in range(4)]
        recs_ood = sorted([r for q in qs for r in q["per_instance"]], key=lambda r: int(r.get("orig_i", 0)))
        arm_d["ood_64"] = {
            "n": len(recs_ood),
            "strict": float(np.mean([r["strict"] for r in recs_ood])),
            "phys": float(np.mean([r["phys"] for r in recs_ood])),
            "mean_score": float(np.mean([r["score"] for r in recs_ood])),
            "fe_median": float(np.median([r["fe"] for r in recs_ood])),
            "si_rate": float(np.mean([r["si"] for r in recs_ood])),
            "lk_rate": float(np.mean([r["lk"] for r in recs_ood])),
            "init_ms_median": float(np.median([r["init_ms"] for r in recs_ood])),
            "fe_80x80_over_fb_median": qs[0].get("fe_80x80_over_fb_median"),
            "per_instance": recs_ood,
        }
        print(
            f"  [{name}/OOD-64 MERGED] strict={arm_d['ood_64']['strict']:.3f} phys={arm_d['ood_64']['phys']:.3f} "
            f"mean={arm_d['ood_64']['mean_score']:.3f} fe_med={arm_d['ood_64']['fe_median']:.4f} "
            f"SI={arm_d['ood_64']['si_rate']:.3f} Lk={arm_d['ood_64']['lk_rate']:.3f}",
            flush=True,
        )
        sub_p.write_text(json.dumps(arm_d, indent=2), encoding="utf-8")
        arm_results[name] = arm_d

    # 3. Enforce exact Professor KILL Criteria!
    print("\n[Bet-0 3/3] Checking Professor's 3 Hard KILL Criteria...", flush=True)
    b1 = arm_results[f"arm_B1_lbfgs_{b1_eq_steps}"]
    b2 = arm_results["arm_B2_cggn_1"]
    c2 = arm_results["arm_C_amp_m2"]

    c_id_p0 = c2["id_60"]["phys"]
    b1_id_p0 = b1["id_60"]["phys"]
    gate1_pass = bool((c_id_p0 >= 0.45) and (c_id_p0 >= b1_id_p0 + 0.15))

    c_ood_p0, c_ood_m0 = c2["ood_64"]["phys"], c2["ood_64"]["mean_score"]
    b1_ood_p0, b1_ood_m0 = b1["ood_64"]["phys"], b1["ood_64"]["mean_score"]
    b2_ood_p0, b2_ood_m0 = b2["ood_64"]["phys"], b2["ood_64"]["mean_score"]
    beats_b1_ood = bool((c_ood_p0 >= b1_ood_p0) and (c_ood_m0 >= b1_ood_m0))
    cpu_ratio_b2 = (cpu_ms["arm_C_m2"] / cpu_ms["arm_B2_cggn_1"]) if (cpu_ms["arm_C_m2"] > 0 and cpu_ms["arm_B2_cggn_1"] > 0) else 1.0
    b2_ok = bool((c_ood_m0 >= b2_ood_m0 - 0.02 and cpu_ratio_b2 <= 0.45) or (c_ood_m0 > b2_ood_m0 and c_ood_p0 >= b2_ood_p0))
    gate2_pass = bool(beats_b1_ood and b2_ok)

    c_cov50 = float(c2["holdout_30"]["basin_coverage_unconditional"].get("cov@0.50a", 0.0))
    c_cov35 = float(c2["holdout_30"]["basin_coverage_unconditional"].get("cov@0.35a", 0.0))
    b1_cov50 = float(b1["holdout_30"]["basin_coverage_unconditional"].get("cov@0.50a", 0.0))
    gate3_pass = bool((c_cov50 >= 0.45) and (c_cov35 >= 0.24) and (c_cov50 >= b1_cov50 - 0.05))

    overall_pass = bool(gate1_pass and gate2_pass and gate3_pass)
    verdict = {
        "verdict": "PASS" if overall_pass else "KILL_PIVOT",
        "gates": {
            "gate1_id_phys0_and_margin": {"passed": gate1_pass, "arm_C": c_id_p0, "arm_B1": b1_id_p0, "req": ">=0.45 & >=B1+0.15"},
            "gate2_ood_vs_B1_B2": {"passed": gate2_pass, "arm_C_ood_phys": c_ood_p0, "arm_C_ood_mean": c_ood_m0, "arm_B1_ood_phys": b1_ood_p0, "arm_B1_ood_mean": b1_ood_m0, "arm_B2_ood_phys": b2_ood_p0, "arm_B2_ood_mean": b2_ood_m0, "cpu_ratio_C_over_B2": round(cpu_ratio_b2, 3)},
            "gate3_holdout_diversity": {"passed": gate3_pass, "arm_C_cov50": c_cov50, "arm_C_cov35": c_cov35, "arm_B1_cov50": b1_cov50, "req": "cov50>=0.45 & cov35>=0.24 & >=B1-0.05"},
        },
        "cpu_1core_ms": cpu_ms,
        "arms": arm_results,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"\n[BET-0 GATEKEEPER VERDICT] => {verdict['verdict']} | gates={json.dumps(verdict['gates'])}", flush=True)
    return 0


def run_eval_v11(args) -> int:
    """Full frozen v1.1 evaluation + 0-GPU-h 4/6/12-step plain RF sweep (Bet 2 decision)."""
    from scripts.eval_learned_regcoil_v11 import eval_pass_at_k_and_multibasin, eval_suite_tier_a, eval_tier_b_single_method
    from scripts.run_phase3_id_ood_init_baselines import load_id_eval_instances

    t0 = time.time()
    ckpt_p = Path(args.ckpt)
    id_insts = load_id_eval_instances(n_per_stratum=20, unique_boundaries=True)
    ood_insts, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "ood_eval_suite.npz")
    mb_npz = paths.DATA_CACHE_DIR / "id_holdout_multibasin_suite.npz"

    # 1. Full v1.1 Tier-A + Pass@K + Holdout-30 + Tier B1 SIMSOPT at 6-step Euler + M=2
    pred_fn, samp_fn, cfg = make_amp_flow_predictor(ckpt_p, n_steps=args.n_steps, method=args.method, fb_steps=args.fb_steps, arm="amp")
    jax_lm_getter = rb.make_frozen_jax_lm_optimizer()
    print("\n[Eval v1.1 1/5] ID-Bench (60 unique, Tier A)...", flush=True)
    id_res, id_cache = eval_suite_tier_a(id_insts, "ID-Bench", pred_fn, jax_lm_getter)
    print("\n[Eval v1.1 2/5] ID Pass@K + Holdout-30 Multi-Basin (K=16)...", flush=True)
    pass_k, mb_res = eval_pass_at_k_and_multibasin(id_insts, samp_fn, mb_npz, K=16)
    print("\n[Eval v1.1 3/5] OOD-Bench (64 equilibria, Tier A)...", flush=True)
    ood_res, ood_cache = eval_suite_tier_a(ood_insts, "OOD-Bench", pred_fn, jax_lm_getter)

    sims_out = None
    if args.with_simsopt:
        print("\n[Eval v1.1 4/5] Init-Bench Tier B1 SIMSOPT (exact 20-shape subset)...", flush=True)
        tier_b_id = []
        for strat, k_pick in [("loose", 3), ("medium", 3), ("tight", 4)]:
            tier_b_id.extend([x for x in id_insts if x.category == strat][:k_pick])
        desc_qa = [x for x in ood_insts if x.category == "qa_qh" and x.source == "desc_builtin"]
        quasr_qa = [x for x in ood_insts if x.category == "qa_qh" and x.source == "quasr"]
        desc_ho = [x for x in ood_insts if x.category == "high_order" and x.source == "desc_builtin"]
        quasr_ho = [x for x in ood_insts if x.category == "high_order" and x.source == "quasr"]
        tier_b_ood = (
            desc_qa[:2] + quasr_qa[:2]
            + [x for x in ood_insts if x.category == "unseen_topology"][:2]
            + (desc_ho[:1] + quasr_ho[:2])[:2]
            + [x for x in ood_insts if x.category == "extreme_geom"][:2]
        )
        sims_out, _ = eval_tier_b_single_method(tier_b_id + tier_b_ood, {**id_cache, **ood_cache}, True, False, 400)

    # 2. Envelope Cliff Audit (headline thick-blanket W7-X + dense HSX nc=12 + compact ITER nc=9 + extreme A)
    print("\n[Eval v1.1 4b/5] Envelope Cliff Audit (W7-X cp=0.7..1.6a, HSX nc=12, ITER nc=6/9)...", flush=True)
    from scripts.probe_envelope_limits import _make_iter_like_tokamak, _make_rotating_ellipse_stellarator
    planar_all, _ = rb.load_suite_npz(paths.DATA_CACHE_DIR / "planar_qi_suite.npz")
    w7x = [x for x in planar_all if x.instance_id == "desc_w7_x_planar_qi"][0]
    hsx = [x for x in ood_insts if x.instance_id == "desc_hsx_qa_qh"][0]
    rc_w7, zs_w7, a_w7 = w7x.r_cos, w7x.z_sin, float(w7x.minor_radius)
    rc_hsx, zs_hsx, a_hsx = hsx.r_cos, hsx.z_sin, float(hsx.minor_radius)
    rc_it, zs_it = _make_iter_like_tokamak(); _, a_it, _ = scfm.compute_minor_radius_from_rz(rc_it, zs_it, 1)
    rc_a25, zs_a25 = _make_rotating_ellipse_stellarator(nfp=3, aspect_ratio=25.0); _, a_a25, _ = scfm.compute_minor_radius_from_rz(rc_a25, zs_a25, 3)
    cliff_insts = [
        rb.BenchmarkInstance("W7X_cp_0.7a", "cliff", "desc", 5, 5, True, rc_w7, zs_w7, a_w7, np.array([0.35, 0.70, 4.0, 0.02]), {}),
        rb.BenchmarkInstance("W7X_cp_1.2a", "cliff", "desc", 5, 5, True, rc_w7, zs_w7, a_w7, np.array([0.35, 1.20, 4.0, 0.02]), {}),
        rb.BenchmarkInstance("W7X_cp_1.6a", "cliff", "desc", 5, 5, True, rc_w7, zs_w7, a_w7, np.array([0.35, 1.60, 4.0, 0.05]), {}),
        rb.BenchmarkInstance("HSX_nc12", "cliff", "desc", 4, 12, True, rc_hsx, zs_hsx, a_hsx, np.array([0.22, 0.65, 4.0, 0.02]), {}),
        rb.BenchmarkInstance("ITER_nc6", "cliff", "syn", 1, 6, True, rc_it, zs_it, a_it, np.array([0.30, 0.60, 4.0, 0.02]), {}),
        rb.BenchmarkInstance("ITER_nc9", "cliff", "syn", 1, 9, True, rc_it, zs_it, a_it, np.array([0.20, 0.55, 4.0, 0.02]), {}),
        rb.BenchmarkInstance("RotEll_A25", "cliff", "syn", 3, 5, True, rc_a25, zs_a25, a_a25, np.array([0.40, 0.80, 4.0, 0.02]), {}),
    ]
    cliff_res, _ = eval_suite_tier_a(cliff_insts, "Envelope-Cliffs", pred_fn, jax_lm_getter)

    # 3. 0-GPU-h Bet-2 Step Sweep (4-step Euler vs 6-step Euler vs 12-step Heun + M=2) + 1c CPU ms!
    print("\n[Eval v1.1 5/5] 0-GPU-h Bet-2 Step Sweep (4-Euler vs 6-Euler vs 12-Heun + M=2)...", flush=True)
    sweep = {}
    for label, ns, mth in [("euler_4", 4, "euler"), ("euler_6", 6, "euler"), ("heun_12", 12, "heun")]:
        p_s, _, _ = make_amp_flow_predictor(ckpt_p, n_steps=ns, method=mth, fb_steps=args.fb_steps, arm="amp")
        s_id = _eval_step0_suite(id_insts, p_s, f"Bet2/{label}/ID")
        s_ood = _eval_step0_suite(ood_insts, p_s, f"Bet2/{label}/OOD")
        sweep[label] = {
            "id_phys0": s_id["phys"], "id_strict0": s_id["strict"], "id_mean0": s_id["mean_score"],
            "ood_phys0": s_ood["phys"], "ood_mean0": s_ood["mean_score"],
            "fe_80x80_over_fb_median_id": s_id["fe_80x80_over_fb_median"],
            "fe_80x80_over_fb_median_ood": s_ood["fe_80x80_over_fb_median"],
        }
    cpu_e4 = _measure_1core_cpu_ms_subprocess(ckpt_p, "amp", args.fb_steps, 0, n_steps=4)
    cpu_e6 = _measure_1core_cpu_ms_subprocess(ckpt_p, "amp", args.fb_steps, 0, n_steps=6)
    drop_id = sweep["heun_12"]["id_phys0"] - sweep["euler_4"]["id_phys0"]
    drop_ood = sweep["heun_12"]["ood_phys0"] - sweep["euler_4"]["ood_phys0"]
    need_reflow = bool(max(drop_id, drop_ood) >= 0.03)

    report = {
        "ckpt": str(ckpt_p),
        "model_cfg": cfg,
        "id_bench_tier_a": id_res,
        "id_bench_pass_at_k": pass_k,
        "id_holdout_mode_recall": mb_res,
        "ood_bench_tier_a": ood_res,
        "envelope_cliffs_tier_a": cliff_res,
        "init_bench_tier_b1_simsopt": sims_out,
        "bet2_step_sweep": sweep,
        "cpu_1core_ms_euler4": cpu_e4,
        "cpu_1core_ms_euler6": cpu_e6,
        "bet2_trigger_reflow": need_reflow,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Eval v1.1 DONE] Saved {out_p} | cpu_e4={cpu_e4:.1f}ms cpu_e6={cpu_e6:.1f}ms need_reflow={need_reflow}", flush=True)
    return 0


def run_reflow(args) -> int:
    """Conditional Bet-2: 1-round strictly per-boundary Conditional ReFlow (12-step Heun teacher -> 4-step student)."""
    import jax
    import jax.numpy as jnp
    import optax

    t0 = time.time()
    print(f"[Bet-2 Conditional ReFlow] Distilling 12-step Heun Phase I -> 4-step straight flow from {args.ckpt}...", flush=True)
    with Path(args.ckpt).open("rb") as f:
        ckpt = pickle.load(f)
    cfg = dict(ckpt["cfg"])
    cfg["use_bf16"] = bool(args.use_bf16)
    p_teach = jax.tree_util.tree_map(lambda x: jnp.asarray(x, jnp.float32), ckpt["params_gen"])
    params = jax.tree_util.tree_map(lambda x: x.copy(), p_teach)
    ema_params = jax.tree_util.tree_map(lambda x: x.copy(), p_teach)

    jd = np.load(args.joint_dataset, allow_pickle=False)
    sd = np.load(args.sidecar, allow_pickle=False)
    surf_feats_u = jnp.asarray(sd["surf_feats_u"], jnp.float32)
    surf_ze_u = jnp.asarray(sd["surf_ze_u"], jnp.float32)
    a_n_u = jnp.asarray(jd["a_n_u"], jnp.float32)
    elong_u = jnp.asarray(jd["elong_u"], jnp.float32)
    ctx_all = jnp.asarray(jd["ctx_all"], jnp.float32)
    phi_all = jnp.asarray(jd["phi_all"], jnp.float32)
    nfp_all = jnp.asarray(jd["nfp_all"], jnp.int32)
    nc_all = jnp.asarray(jd["nc_all"], jnp.int32)
    bdy_all = jnp.asarray(jd["bdy_all"], jnp.int32)
    ach_reqs = jnp.asarray(jd["ach_reqs"], jnp.float32)
    val_np = np.asarray(jd["row_is_val"], dtype=bool)
    tr_idx = np.nonzero(~val_np)[0].astype(np.int32)
    idx_nc_j = jnp.arange(scfm.NC_MAX, dtype=jnp.int32)[None, :]

    sched = optax.warmup_cosine_decay_schedule(args.lr * 0.1, args.lr, 300, args.steps, args.lr * 0.05)
    opt = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-4))
    opt_state = opt.init(params)

    @jax.jit
    def reflow_step(p, ema_p, st, b_idx, sk):
        k_z, k_t = jax.random.split(sk, 2)
        bi = bdy_all[b_idx]
        sf, sze, a_b, el_b = surf_feats_u[bi], surf_ze_u[bi], a_n_u[bi], elong_u[bi]
        ctx, phi, nfp, nc, reqs = ctx_all[b_idx], phi_all[b_idx], nfp_all[b_idx], nc_all[b_idx], ach_reqs[b_idx]
        msk = idx_nc_j < nc[:, None]
        ctx_c = ctx.at[:, :, -2].set(ctx[:, :, -3] + reqs[:, 1:2])
        glob_b = _build_global_cond_batch_jax(reqs, a_b, nfp, nc, el_b)
        z0 = jnp.where(msk[:, :, None], jax.random.normal(k_z, (b_idx.shape[0], scfm.NC_MAX, scfm.LATENT_DIM)), 0.0)

        # Teacher 12-step Heun strictly paired per-boundary (S_i, r_i, z_{0,i})!
        sh_t, cd_t = scfm.encode_surface(p_teach, sf, glob_b, cfg)
        kv_t = scfm.precompute_ca_kv(p_teach, sh_t, cfg)
        dt = jnp.float32(1.0 / 12.0)

        def _heun(x, i):
            t0_ = jnp.full((x.shape[0],), jnp.float32(i) * dt)
            t1_ = jnp.minimum(t0_ + dt, 1.0)
            v0 = scfm.predict_velocity(p_teach, sh_t, sze, cd_t, x, t0_, ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_t)
            v1 = scfm.predict_velocity(p_teach, sh_t, sze, cd_t, x + dt * v0, t1_, ctx_c, phi, msk, nfp, cfg, ca_kv_cache=kv_t)
            return (x + 0.5 * dt * (v0 + v1)) * msk[:, :, None], None

        x1_t, _ = jax.lax.scan(_heun, z0, jnp.arange(12))
        x1_t = jax.lax.stop_gradient(x1_t)
        t = jax.random.uniform(k_t, (b_idx.shape[0],), minval=1e-3, maxval=1.0 - 1e-3)
        x_t = (1.0 - t[:, None, None]) * z0 + t[:, None, None] * x1_t
        v_tgt = x1_t - z0

        def _l(p_cur):
            sh, cd = scfm.encode_surface(p_cur, sf, glob_b, cfg)
            vh = scfm.predict_velocity(p_cur, sh, sze, cd, x_t, t, ctx_c, phi, msk, nfp, cfg)
            denom = jnp.maximum(jnp.sum(msk.astype(jnp.float32)) * float(scfm.LATENT_DIM), 1.0)
            return jnp.sum(jnp.where(msk[:, :, None], (vh - v_tgt) ** 2, 0.0)) / denom

        loss, grads = jax.value_and_grad(_l)(p)
        grads = jax.tree_util.tree_map(lambda g: jnp.where(jnp.isfinite(g), g, jnp.zeros_like(g)), grads)
        ups, st_n = opt.update(grads, st, p)
        p_n = optax.apply_updates(p, ups)
        ema_n = jax.tree_util.tree_map(lambda e, x: 0.998 * e + 0.002 * x, ema_p, p_n)
        return p_n, ema_n, st_n, loss

    rng_np = np.random.default_rng(args.seed)
    key = jax.random.PRNGKey(args.seed)
    for step in range(1, args.steps + 1):
        b_idx = rng_np.choice(tr_idx, size=args.batch_size, replace=False)
        key, sk = jax.random.split(key)
        params, ema_params, opt_state, loss = reflow_step(params, ema_params, opt_state, jnp.asarray(b_idx), sk)
        if step % args.log_every == 0 or step == 1:
            print(f"  [ReFlow] step {step:5d}/{args.steps} | loss={float(loss):.4f}", flush=True)

    out_p = Path(args.out_ckpt)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    new_ckpt = dict(ckpt)
    new_ckpt["params_gen"] = jax.tree_util.tree_map(lambda x: np.asarray(x, dtype=np.float32), ema_params)
    new_ckpt["reflow_steps"] = args.steps
    with out_p.open("wb") as f:
        pickle.dump(new_ckpt, f)
    print(f"[Bet-2 ReFlow DONE] Saved {out_p} in {time.time()-t0:.1f}s", flush=True)
    return 0


def main() -> int:
    try:
        import desc
        desc.set_device("gpu")
    except Exception:
        pass
    parser = argparse.ArgumentParser(description="AMP-Flow v3 Canonical Pipeline")
    parser.add_argument("--stage", choices=("pre_bet0", "phase1", "phase2", "bet0_gatekeeper", "eval_v11", "reflow"), required=True)
    parser.add_argument("--joint-dataset", type=str, default=str(paths.DATA_CACHE_DIR / "joint_cs_quasr_train.npz"))
    parser.add_argument("--sidecar", type=str, default=str(paths.DATA_CACHE_DIR / "amp_flow_v3_sidecar.npz"))
    parser.add_argument("--ood-cert-npz", type=str, default="")
    parser.add_argument("--lock-json", type=str, default="")
    parser.add_argument("--phase1-ckpt", type=str, default="")
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--out-ckpt", type=str, default="")
    parser.add_argument("--out", type=str, default="")
    parser.add_argument("--steps", type=int, default=25000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--ood-frac", type=float, default=0.40)
    parser.add_argument("--use-bf16", action="store_true")
    parser.add_argument("--n-steps", type=int, default=6)
    parser.add_argument("--method", type=str, default="euler")
    parser.add_argument("--fb-steps", type=int, default=2)
    parser.add_argument("--with-simsopt", action="store_true")
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--val-every", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-arm", type=str, default="")
    parser.add_argument("--single-suite", type=str, default="")
    parser.add_argument("--b1-steps-override", type=int, default=2)
    args = parser.parse_args()

    if args.stage == "pre_bet0":
        return run_pre_bet0(args)
    if args.stage == "phase1":
        return run_phase1(args)
    if args.stage == "phase2":
        return run_phase2(args)
    if args.stage == "bet0_gatekeeper":
        return run_bet0_gatekeeper(args)
    if args.stage == "eval_v11":
        return run_eval_v11(args)
    if args.stage == "reflow":
        return run_reflow(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
