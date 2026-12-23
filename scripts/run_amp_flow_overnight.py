#!/usr/bin/env python3
"""Unattended, Resumable Overnight Orchestrator for AMP-Flow v3 (Pre-Bet-0 -> Bet 0 -> Auto Kill Gate -> Bet 1 -> Cond Bet 2).

Runs cleanly inside `run_remote.sh` (detached setsid supervisor) after the user closes their laptop!
Every stage writes an atomic completion marker / output artifact so `--resume` skips finished stages safely.
Programmatically enforces all 3 Professor Critic KILL criteria at Bet 0:
  - If `bet0_gatekeeper_verdict.json["verdict"] == "PASS"`: automatically proceeds to Bet 1 (REGCOIL OOD cert +
    full Phase II + full frozen v1.1 eval + 0-GPU-h Bet 2 step sweep + conditional ReFlow).
  - If `"KILL_PIVOT"`: stops immediately (zero wasted GPU spend!) and writes a crisp diagnostic + pivot report.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parent.parent
if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import paths


def _run_step(name: str, cmd: list[str], done_path: Path, resume: bool) -> None:
    if resume and done_path.exists() and done_path.stat().st_size > 128:
        print(f"\n[SKIP {name}] Already exists: {done_path}", flush=True)
        return
    print(f"\n============================================================", flush=True)
    print(f"[START {name}] {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}", flush=True)
    print(f"  cmd: {' '.join(cmd)}", flush=True)
    print(f"============================================================", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, cwd=str(REPO_DIR))
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage {name} FAILED with exit code {proc.returncode} after {dt:.1f}s")
    if not done_path.exists():
        raise RuntimeError(f"Stage {name} exited 0 but expected output missing: {done_path}")
    print(f"[DONE {name}] Completed in {dt/60.0:.2f} min -> {done_path}", flush=True)


def _write_summary_report(out_md: Path, lock_p: Path, bet0_p: Path, bet1_eval_p: Path, bet2_eval_p: Path, t_start: float) -> None:
    lines = [
        "# AMP-Flow v3 Unattended Overnight Run Report",
        f"- **Completed UTC:** `{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ')}`",
        f"- **Total Wall Time:** `{(time.time() - t_start)/3600.0:.2f} h`",
        "",
    ]
    if lock_p.exists():
        lk = json.loads(lock_p.read_text(encoding="utf-8"))
        lines.append("## Pre-Bet-0 Quadrature & 1-Core CPU ORT Lock")
        lines.append(f"- Locked kernel: **`{lk['chosen_kernel']}`** (`P_bs={lk['chosen_p_bs']}`), 1c ORT = **`{lk['ort_1core_cpu_ms_48coils']:.2f} ms`**")
        lines.append("```json\n" + json.dumps(lk["candidates"], indent=2) + "\n```\n")

    if bet0_p.exists():
        b0 = json.loads(bet0_p.read_text(encoding="utf-8"))
        lines.append(f"## Bet 0 Gatekeeper Verdict: **`{b0['verdict']}`**")
        lines.append("```json\n" + json.dumps(b0["gates"], indent=2) + "\n```")
        lines.append("### 1-Core Pinned CPU Latency (ms)")
        lines.append("```json\n" + json.dumps(b0["cpu_1core_ms"], indent=2) + "\n```\n")
        if b0["verdict"] != "PASS":
            lines.append("> **AUTO-HALTED AFTER BET 0:** At least one Professor KILL criterion triggered. Bet 1 was skipped to save GPU spend. Execute the pre-committed pivot: **Frozen Phase I Flow Prior + Learned Preconditioner inside 2-step Matrix-Free CG-GN**.")

    for title, ep in [("Bet 1 Full v1.1 Evaluation", bet1_eval_p), ("Bet 2 Conditional ReFlow Evaluation", bet2_eval_p)]:
        if ep.exists():
            ev = json.loads(ep.read_text(encoding="utf-8"))
            id_s0 = ev["id_bench_tier_a"]["by_step"]["step_0"]["overall"]
            id_s40 = ev["id_bench_tier_a"]["by_step"]["step_40"]["overall"]
            ood_s0 = ev["ood_bench_tier_a"]["by_step"]["step_0"]["overall"]
            ood_s40 = ev["ood_bench_tier_a"]["by_step"]["step_40"]["overall"]
            mb = ev["id_holdout_mode_recall"]
            lines.append(f"## {title}")
            lines.append(f"- **ID-60:** `s0 strict={id_s0['strict']:.3f}, phys={id_s0['physically_valid_strict']:.3f}, mean={id_s0['mean_score']:.3f}` | `s40 phys={id_s40['physically_valid_strict']:.3f}, mean={id_s40['mean_score']:.3f}`")
            lines.append(f"- **OOD-64:** `s0 strict={ood_s0['strict']:.3f}, phys={ood_s0['physically_valid_strict']:.3f}, mean={ood_s0['mean_score']:.3f}` | `s40 phys={ood_s40['physically_valid_strict']:.3f}, mean={ood_s40['mean_score']:.3f}`")
            cov35 = mb["basin_coverage_unconditional"].get("cov@0.35a", 0.0)
            cov50 = mb["basin_coverage_unconditional"].get("cov@0.50a", 0.0)
            rec_m = mb.get("recall_chamfer_over_a_mean")
            rec_s = f"{rec_m:.3f}a" if rec_m is not None else "None"
            lines.append(f"- **Holdout-30 (K=16):** `cov@0.35a={cov35:.3f}, cov@0.50a={cov50:.3f}, Recall={rec_s}, valid={mb['n_shapes_with_ge1_valid']}/30`")
            lines.append(f"- **1-Core CPU ms:** `euler_4={ev['cpu_1core_ms_euler4']:.1f} ms`, `euler_6={ev['cpu_1core_ms_euler6']:.1f} ms` | `trigger_reflow={ev['bet2_trigger_reflow']}`")
            lines.append("```json\n" + json.dumps(ev["bet2_step_sweep"], indent=2) + "\n```\n")

    lines.append("\n**STATUS: COMPLETE — SAFE TO TERMINATE VM**")
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[REPORT] Wrote {out_md}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Unattended AMP-Flow v3 Overnight Pipeline")
    parser.add_argument("--resume", action="store_true", default=True)
    parser.add_argument("--phase1-steps", type=int, default=22000, help="~0.7 GPU-h on RTX PRO 6000")
    parser.add_argument("--bet0-phase2-steps", type=int, default=4500, help="~0.7 GPU-h on RTX PRO 6000")
    parser.add_argument("--bet1-phase2-steps", type=int, default=16000, help="~2.8-3.3 GPU-h on RTX PRO 6000")
    parser.add_argument("--reflow-steps", type=int, default=6000, help="~1.0-1.2 GPU-h conditional")
    parser.add_argument("--ood-cert-target", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--force-bet1", action="store_true", help="Override Bet 0 kill gate (default: False = strict kill!)")
    args = parser.parse_args()

    t_start = time.time()
    py = sys.executable
    dc = paths.DATA_CACHE_DIR
    ck = paths.CHECKPOINTS_DIR
    er = paths.ARTIFACTS_DIR / "eval_runs"
    ck.mkdir(parents=True, exist_ok=True)
    er.mkdir(parents=True, exist_ok=True)

    sidecar_p = dc / "amp_flow_v3_sidecar.npz"
    ood_cert_p = dc / "amp_flow_ood_cert.npz"
    lock_p = er / "amp_flow_pre_bet0_lock.json"
    p1_ckpt = ck / "amp_flow_v3_phase1.pkl"
    bet0_ckpt = ck / "amp_flow_v3_bet0.pkl"
    bet0_verdict_p = er / "amp_flow_bet0_gatekeeper.json"
    bet1_ckpt = ck / "amp_flow_v3_bet1.pkl"
    bet1_eval_p = er / "amp_flow_bet1_v11.json"
    bet2_ckpt = ck / "amp_flow_v3_bet2_reflow.pkl"
    bet2_eval_p = er / "amp_flow_bet2_v11.json"
    report_md = er / "AMP_FLOW_RUN_REPORT.md"

    # 1. Build Arclength-Canonical + Fourier Boundary Sidecar (~90s on 64 CPUs)
    _run_step(
        "1_sidecar",
        [py, "scripts/build_amp_flow_data.py", "--mode", "sidecar", "--out", str(sidecar_p), "--workers", str(args.workers)],
        sidecar_p,
        args.resume,
    )

    # 2. Pre-Bet-0 Mandatory Day-1 Gate (~30s CPU)
    _run_step(
        "2_pre_bet0",
        [py, "scripts/train_amp_flow.py", "--stage", "pre_bet0", "--sidecar", str(sidecar_p), "--out", str(lock_p)],
        lock_p,
        args.resume,
    )

    # 3. Bet 0 Phase I (~0.7 GPU-h)
    _run_step(
        "3_bet0_phase1",
        [
            py, "scripts/train_amp_flow.py", "--stage", "phase1",
            "--sidecar", str(sidecar_p), "--lock-json", str(lock_p),
            "--out-ckpt", str(p1_ckpt), "--steps", str(args.phase1_steps),
            "--batch-size", "256", "--lr", "3.5e-4", "--use-bf16", "--log-every", "500", "--val-every", "4000",
        ],
        p1_ckpt,
        args.resume,
    )

    # 4. Bet 0 Phase II (~0.7 GPU-h, real data only)
    _run_step(
        "4_bet0_phase2",
        [
            py, "scripts/train_amp_flow.py", "--stage", "phase2",
            "--sidecar", str(sidecar_p), "--lock-json", str(lock_p),
            "--phase1-ckpt", str(p1_ckpt), "--out-ckpt", str(bet0_ckpt),
            "--steps", str(args.bet0_phase2_steps), "--batch-size", "64", "--lr", "3e-4",
            "--use-bf16", "--log-every", "250",
        ],
        bet0_ckpt,
        args.resume,
    )

    # 5. Bet 0 4-Arm Gatekeeper Falsification
    _run_step(
        "5_bet0_gatekeeper",
        [
            py, "scripts/train_amp_flow.py", "--stage", "bet0_gatekeeper",
            "--ckpt", str(bet0_ckpt), "--out", str(bet0_verdict_p),
        ],
        bet0_verdict_p,
        args.resume,
    )

    verdict = json.loads(bet0_verdict_p.read_text(encoding="utf-8"))
    print(f"\n>>> BET 0 AUTOMATIC GATEKEEPER DECISION: {verdict['verdict']} <<<", flush=True)
    if verdict["verdict"] != "PASS" and not args.force_bet1:
        _write_summary_report(report_md, lock_p, bet0_verdict_p, bet1_eval_p, bet2_eval_p, t_start)
        print("[HALTED CLEANLY] Bet 0 KILL criterion triggered. Zero Bet-1 GPU hours spent!", flush=True)
        return 0

    # 6. Bet 1 Offline Discrete-Contour REGCOIL Certified OOD Pool (~5-8 min on 64 CPUs)
    _run_step(
        "6_bet1_ood_cert",
        [
            py, "scripts/build_amp_flow_data.py", "--mode", "ood_cert",
            "--sidecar", str(sidecar_p), "--out", str(ood_cert_p),
            "--n-target", str(args.ood_cert_target), "--n-candidates", str(args.ood_cert_target * 3),
            "--workers", str(args.workers),
        ],
        ood_cert_p,
        args.resume,
    )

    # 7. Bet 1 Full Phase II Training (60% real + 40% REGCOIL-certified OOD, ~3.0 GPU-h)
    _run_step(
        "7_bet1_phase2",
        [
            py, "scripts/train_amp_flow.py", "--stage", "phase2",
            "--sidecar", str(sidecar_p), "--lock-json", str(lock_p),
            "--phase1-ckpt", str(p1_ckpt), "--ood-cert-npz", str(ood_cert_p), "--ood-frac", "0.40",
            "--out-ckpt", str(bet1_ckpt), "--steps", str(args.bet1_phase2_steps),
            "--batch-size", "64", "--lr", "3e-4", "--use-bf16", "--log-every", "500",
        ],
        bet1_ckpt,
        args.resume,
    )

    # 8. Bet 1 Full Frozen v1.1 Evaluation + Bet 2 0-GPU-h Step Sweep
    _run_step(
        "8_bet1_eval_v11",
        [
            py, "scripts/train_amp_flow.py", "--stage", "eval_v11",
            "--ckpt", str(bet1_ckpt), "--out", str(bet1_eval_p),
            "--n-steps", "6", "--method", "euler", "--fb-steps", "2", "--with-simsopt",
        ],
        bet1_eval_p,
        args.resume,
    )

    # 9. Conditional Bet 2 ReFlow (ONLY if 4-step plain RF dropped >= 3pp vs 12-step Heun!)
    ev1 = json.loads(bet1_eval_p.read_text(encoding="utf-8"))
    if ev1.get("bet2_trigger_reflow", False):
        _run_step(
            "9_bet2_cond_reflow",
            [
                py, "scripts/train_amp_flow.py", "--stage", "reflow",
                "--sidecar", str(sidecar_p), "--ckpt", str(bet1_ckpt),
                "--out-ckpt", str(bet2_ckpt), "--steps", str(args.reflow_steps),
                "--batch-size", "256", "--lr", "2e-4", "--use-bf16", "--log-every", "500",
            ],
            bet2_ckpt,
            args.resume,
        )
        _run_step(
            "10_bet2_eval_v11",
            [
                py, "scripts/train_amp_flow.py", "--stage", "eval_v11",
                "--ckpt", str(bet2_ckpt), "--out", str(bet2_eval_p),
                "--n-steps", "4", "--method", "euler", "--fb-steps", "2",
            ],
            bet2_eval_p,
            args.resume,
        )
    else:
        print("\n[SKIP Bet-2 ReFlow] 4-step plain RF + M=2 already within <3pp of 12-step Heun!", flush=True)

    _write_summary_report(report_md, lock_p, bet0_verdict_p, bet1_eval_p, bet2_eval_p, t_start)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
