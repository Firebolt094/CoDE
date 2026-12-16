"""Multi-seed CEGIS-Dispatch synthesis runner (5 parallel seeds using best hyperparameters).

Launches seeds `0..4` concurrently via `subprocess.Popen`, saves each run to
`results/final/multiseed_makespan/seed_{s}/`, and aggregates validation + zero-shot
Taillard (`ta`) & DMU (`dmu`) Mean ± Std + Best Seed summary.

Usage:
    .venv/bin/python experiments/run_multiseed.py --dry-run
    .venv/bin/python experiments/run_multiseed.py --max-parallel 5
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    BEST_HYPERPARAMS,
    RESULTS_FINAL_DIR,
    ParallelJob,
    build_main_cmd,
    eval_scorer_instances,
    run_parallel_jobs,
)
from utils.benchmark import load_family
from utils.eval_utils import load_policy_for_eval


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run parallel multi-seed CEGIS-Dispatch synthesis.")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="Random seeds to run (default: 0 1 2 3 4).")
    p.add_argument("--max-parallel", type=int, default=5, help="Max concurrent synthesis processes (default: 5).")
    p.add_argument("--save-root", default=str(RESULTS_FINAL_DIR / "multiseed_makespan"), help="Root output directory.")
    p.add_argument("--train-path", default=BEST_HYPERPARAMS["train_path"], help="Training dataset directory (default: ./data/mixed_train_0).")
    p.add_argument("--val-path", default=BEST_HYPERPARAMS["val_path"], help="Validation dataset directory (default: ./data/mixed_val_0).")
    p.add_argument("--llm", default=BEST_HYPERPARAMS["llm"], help="LLM backend (default: openrouter).")
    p.add_argument("--llm-model", default=BEST_HYPERPARAMS["llm_model"], help="LLM model slug.")
    p.add_argument("--max-ce-itr", type=int, default=BEST_HYPERPARAMS["max_ce_itr"], help="Max CE iterations (default: 60).")
    p.add_argument("--max-stall", type=int, default=BEST_HYPERPARAMS["max_stall"], help="Max stall iterations (default: 15).")
    p.add_argument("--min-experts", type=int, default=1, help="Minimum experts required in MoE (default: 1).")
    p.add_argument("--max-experts", type=int, default=BEST_HYPERPARAMS["max_experts"], help="Maximum experts allowed in MoE (default: 4).")
    p.add_argument("--exact-experts", action="store_true", help="Require EXACTLY --max-experts distinct experts.")
    p.add_argument("--cpsat-workers", type=int, default=BEST_HYPERPARAMS["cpsat_workers"], help="CP-SAT workers per job (default: 4).")
    p.add_argument("--device", default="auto", help="Device for training/eval ('auto', 'cuda', 'cpu').")
    p.add_argument("--dry-run", action="store_true", help="Print commands without executing.")
    p.add_argument("--force", action="store_true", help="Re-run even if summary.json already exists.")
    return p.parse_args(argv)


def summarize_multiseed(
    save_root: Path,
    seeds: list[int],
    device: str = "auto",
    train_path: Optional[str] = None,
    val_path: Optional[str] = None,
) -> dict[str, Any]:
    """Evaluate all completed seed policies on Taillard (`ta`) & DMU (`dmu`) and save summary."""
    ta_insts = load_family("ta", root=REPO_ROOT / "data")
    dmu_insts = load_family("dmu", root=REPO_ROOT / "data")

    seed_rows: list[dict[str, Any]] = []
    for s in seeds:
        s_dir = save_root / f"seed_{s}"
        sum_file = s_dir / "summary.json"
        if not sum_file.is_file():
            continue
        meta = json.loads(sum_file.read_text(encoding="utf-8"))
        loaded = load_policy_for_eval(s_dir, device=device)
        ta_eval = eval_scorer_instances(loaded.scorer, ta_insts, device=device, include_due_dates=loaded.use_due_dates)
        dmu_eval = eval_scorer_instances(loaded.scorer, dmu_insts, device=device, include_due_dates=loaded.use_due_dates)
        seed_rows.append(
            {
                "seed": s,
                "save_dir": str(s_dir),
                "val_gap_pct": float(meta.get("best_val_gap", float("nan"))) * 100.0,
                "train_gap_pct": float(meta.get("best_train_gap", float("nan"))) * 100.0,
                "ta_mean_makespan": ta_eval["mean_makespan"],
                "ta_gap_pct": ta_eval["mean_gap_pct"],
                "dmu_mean_makespan": dmu_eval["mean_makespan"],
                "dmu_gap_pct": dmu_eval["mean_gap_pct"],
                "ce_iterations": meta.get("ce_iterations"),
                "num_parameters": meta.get("num_parameters"),
            }
        )

    summary: dict[str, Any] = {
        "train_path": train_path,
        "val_path": val_path,
        "seeds_evaluated": len(seed_rows),
        "per_seed": seed_rows,
    }
    if seed_rows:
        for key in ("val_gap_pct", "ta_gap_pct", "dmu_gap_pct", "ta_mean_makespan", "dmu_mean_makespan"):
            vals = [r[key] for r in seed_rows]
            summary[f"{key}_mean"] = float(np.mean(vals))
            summary[f"{key}_std"] = float(np.std(vals))
        best_by_val = min(seed_rows, key=lambda r: r["val_gap_pct"])
        best_by_ta = min(seed_rows, key=lambda r: r["ta_gap_pct"])
        summary["best_seed_by_val"] = best_by_val
        summary["best_seed_by_ta"] = best_by_ta

    out_path = save_root / "multiseed_summary.json"
    save_root.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[MULTISEED SUMMARY] Saved -> {out_path}")
    if seed_rows:
        print(
            f"  Seeds ({len(seed_rows)}): "
            f"Val={summary['val_gap_pct_mean']:.2f}±{summary['val_gap_pct_std']:.2f}% | "
            f"TA={summary['ta_gap_pct_mean']:.2f}±{summary['ta_gap_pct_std']:.2f}% | "
            f"DMU={summary['dmu_gap_pct_mean']:.2f}±{summary['dmu_gap_pct_std']:.2f}%"
        )
        print(
            f"  Best by Val: seed_{summary['best_seed_by_val']['seed']} "
            f"(Val={summary['best_seed_by_val']['val_gap_pct']:.2f}%, "
            f"TA={summary['best_seed_by_val']['ta_gap_pct']:.2f}%, "
            f"DMU={summary['best_seed_by_val']['dmu_gap_pct']:.2f}%)"
        )
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    save_root = Path(args.save_root)
    overrides: dict[str, Any] = {
        "train_path": args.train_path,
        "val_path": args.val_path,
        "llm": args.llm,
        "llm_model": args.llm_model,
        "max_ce_itr": args.max_ce_itr,
        "max_stall": args.max_stall,
        "min_experts": args.min_experts,
        "max_experts": args.max_experts,
        "exact_experts": bool(args.exact_experts),
        "cpsat_workers": args.cpsat_workers,
        "device": args.device,
    }
    if args.llm == "stub":
        overrides["reasoning_effort"] = None
        overrides["summarizer_reasoning_effort"] = None
        overrides["test_benchmark"] = "none"

    jobs: list[ParallelJob] = []
    for s in args.seeds:
        s_dir = save_root / f"seed_{s}"
        cmd = build_main_cmd(save_dir=s_dir, seed=s, overrides=overrides, no_stream=True)
        jobs.append(ParallelJob(name=f"multiseed_s{s}", cmd=cmd, save_dir=s_dir))

    run_parallel_jobs(jobs, max_parallel=args.max_parallel, dry_run=args.dry_run, force=args.force)

    if not args.dry_run:
        summarize_multiseed(
            save_root,
            args.seeds,
            device=args.device,
            train_path=args.train_path,
            val_path=args.val_path,
        )


if __name__ == "__main__":
    main()
