"""Shared utilities for paper experiments and ablation studies.

Provides:
- `BEST_HYPERPARAMS` & `build_main_cmd(...)` for reproducible `main.py` synthesis jobs
- `ParallelJob` & `run_parallel_jobs(...)` concurrent `subprocess.Popen` orchestrator with
  auto-resume (`summary.json`), `--dry-run`, `--force`, and per-job log redirection
- `PUBLISHED_TA` & `PUBLISHED_DMU` literature tables (from `experiments-to-do.md`)
- Cached CP-SAT solution loader (`results_cpsat_9_15_6755.json`)
- Per-instance evaluation helpers (makespan & tardiness)
- IEEE/ICASSP publication plotters (Dolan–Moré performance profiles, scalability curves,
  expert-count ablations, and comparison bar charts)
"""

from __future__ import annotations

import json
import math
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT: Path = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

RESULTS_FINAL_DIR: Path = REPO_ROOT / "results" / "final"
BASELINE_RESULTS_DIR: Path = REPO_ROOT / "results" / "baseline_results"
ADDITIONAL_BASELINE_RESULTS_DIR: Path = REPO_ROOT / "results" / "additional_baseline_results"
DEFAULT_OUR_NAME: str = "CEGIS-MoE (Ours)"

# Best verified hyperparameters (from openrouter_run_12, 8.54% val / 14.60% ta / 21.73% dmu).
BEST_HYPERPARAMS: dict[str, Any] = {
    "model": "moe",
    "llm": "openrouter",
    "llm_model": "deepseek/deepseek-v4.1-flash",
    "reasoning_effort": "medium",
    "feedback_mode": "stall_gated",
    "hint_stall": 3,
    "hint_refresh_every": 2,
    "max_stall": 15,
    "summary_max_words": 400,
    "summarizer_reasoning_effort": "medium",
    "max_ce_itr": 60,
    "max_ver_itr": 10,
    "target_gap": 0.01,
    "verifier": "z3",
    "max_experts": 4,
    "cpsat_workers": 4,
    "train_path": "./data/mixed_train_0",
    "val_path": "./data/mixed_val_0",
    "test_benchmark": "ta",
    "init_mode": "scratch",
    "objective": "makespan",
    "use_due_dates": False,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
}

# Published literature numbers verbatim from `experiments-to-do.md` (mean makespan, gap % to BKS).
PUBLISHED_TA: dict[str, dict[str, tuple[float, float]]] = {
    "15x15": {
        "SPT_lit": (1902.6, 54.8),
        "MWKR_lit": (1927.5, 56.8),
        "GP": (1543.2, 25.6),
        "L2D": (1547.4, 25.9),
        "SeEvo": (1440.8, 17.2),
    },
    "20x15": {
        "SPT_lit": (2253.6, 65.1),
        "MWKR_lit": (2190.7, 60.5),
        "GP": (1763.2, 29.2),
        "L2D": (1774.7, 30.0),
        "SeEvo": (1657.5, 21.4),
    },
    "20x20": {
        "SPT_lit": (2655.8, 64.2),
        "MWKR_lit": (2518.6, 55.7),
        "GP": (2075.2, 28.3),
        "L2D": (2128.1, 31.6),
        "SeEvo": (1947.8, 20.4),
    },
    "30x15": {
        "SPT_lit": (2888.4, 61.3),
        "MWKR_lit": (2728.0, 52.4),
        "GP": (2342.8, 30.9),
        "L2D": (2378.8, 32.9),
        "SeEvo": (2209.0, 23.4),
    },
    "30x20": {
        "SPT_lit": (3234.7, 66.0),
        "MWKR_lit": (3193.3, 63.9),
        "GP": (2611.1, 34.0),
        "L2D": (2603.9, 33.6),
        "SeEvo": (2448.6, 25.7),
    },
    "50x15": {
        "SPT_lit": (4194.7, 51.2),
        "MWKR_lit": (3907.8, 40.9),
        "GP": (3347.2, 20.7),
        "L2D": (3393.8, 22.4),
        "SeEvo": (3214.0, 15.9),
    },
    "50x20": {
        "SPT_lit": (4532.2, 59.4),
        "MWKR_lit": (4375.1, 53.8),
        "GP": (3532.2, 24.2),
        "L2D": (3593.9, 26.4),
        "SeEvo": (3362.9, 18.2),
    },
    "100x20": {
        "SPT_lit": (7564.6, 41.0),
        "MWKR_lit": (7128.8, 32.9),
        "GP": (6024.3, 12.3),
        "L2D": (6097.6, 13.6),
        "SeEvo": (5881.3, 9.6),
    },
}

PUBLISHED_DMU: dict[str, dict[str, tuple[float, float]]] = {
    "20x15": {
        "MWKR_lit": (4909.9, 62.4),
        "MOPNR_lit": (4513.2, 49.3),
        "GP": (4171.6, 38.0),
        "L2D": (4215.3, 39.4),
        "SeEvo": (3870.4, 28.0),
    },
    "20x20": {
        "MWKR_lit": (5489.0, 58.1),
        "MOPNR_lit": (5052.3, 45.5),
        "GP": (4549.9, 31.0),
        "L2D": (4804.5, 38.4),
        "SeEvo": (4330.1, 24.7),
    },
    "30x15": {
        "MWKR_lit": (6252.9, 61.2),
        "MOPNR_lit": (5742.8, 48.0),
        "GP": (5381.7, 38.7),
        "L2D": (5557.9, 43.3),
        "SeEvo": (5185.7, 33.7),
    },
    "30x20": {
        "MWKR_lit": (6925.0, 63.0),
        "MOPNR_lit": (6491.9, 52.8),
        "GP": (5833.8, 37.3),
        "L2D": (5967.4, 40.5),
        "SeEvo": (5624.3, 32.4),
    },
    "40x15": {
        "MWKR_lit": (7484.2, 53.6),
        "MOPNR_lit": (7105.5, 45.9),
        "GP": (6704.0, 37.6),
        "L2D": (6663.9, 36.8),
        "SeEvo": (6374.9, 30.9),
    },
    "40x20": {
        "MWKR_lit": (8460.9, 61.4),
        "MOPNR_lit": (7870.7, 50.2),
        "GP": (7392.0, 41.0),
        "L2D": (7375.8, 40.7),
        "SeEvo": (7042.8, 34.4),
    },
    "50x15": {
        "MWKR_lit": (8906.0, 49.7),
        "MOPNR_lit": (8436.5, 41.8),
        "GP": (8190.2, 37.6),
        "L2D": (8179.4, 37.5),
        "SeEvo": (7863.5, 32.1),
    },
    "50x20": {
        "MWKR_lit": (9807.0, 57.5),
        "MOPNR_lit": (9408.0, 51.1),
        "GP": (8775.1, 40.9),
        "L2D": (8751.6, 40.5),
        "SeEvo": (8463.4, 35.9),
    },
}


# ---------------------------------------------------------------------------
# Parallel Job Orchestrator
# ---------------------------------------------------------------------------


@dataclass
class ParallelJob:
    """One subprocess synthesis / evaluation job managed by `run_parallel_jobs`."""

    name: str
    cmd: list[str]
    save_dir: Path
    done_marker: Optional[Path] = None
    env: Optional[dict[str, str]] = None
    cwd: Path = REPO_ROOT

    def resolved_done_marker(self) -> Path:
        return self.done_marker if self.done_marker is not None else (self.save_dir / "summary.json")


def build_main_cmd(
    save_dir: str | Path,
    seed: int = 0,
    overrides: Optional[dict[str, Any]] = None,
    python_bin: Optional[str] = None,
    no_stream: bool = True,
) -> list[str]:
    """Build a complete CLI invocation for `main.py` from `BEST_HYPERPARAMS` + `overrides`."""
    cfg = dict(BEST_HYPERPARAMS)
    if overrides:
        cfg.update(overrides)

    py = python_bin or sys.executable
    cmd: list[str] = [
        py,
        str(REPO_ROOT / "main.py"),
        "--model", str(cfg["model"]),
        "--llm", str(cfg["llm"]),
        "--feedback-mode", str(cfg["feedback_mode"]),
        "--hint-stall", str(cfg["hint_stall"]),
        "--hint-refresh-every", str(cfg["hint_refresh_every"]),
        "--max-stall", str(cfg["max_stall"]),
        "--summary-max-words", str(cfg["summary_max_words"]),
        "--max-ce-itr", str(cfg["max_ce_itr"]),
        "--max-ver-itr", str(cfg["max_ver_itr"]),
        "--target-gap", str(cfg["target_gap"]),
        "--verifier", str(cfg["verifier"]),
        "--max-experts", str(cfg["max_experts"]),
        "--cpsat-workers", str(cfg["cpsat_workers"]),
        "--train-path", str(cfg["train_path"]),
        "--val-path", str(cfg["val_path"]),
        "--test-benchmark", str(cfg["test_benchmark"]),
        "--init-mode", str(cfg["init_mode"]),
        "--objective", str(cfg["objective"]),
        "--device", str(cfg["device"]),
        "--seed", str(seed),
        "--save-dir", str(save_dir),
    ]

    if cfg.get("llm_model"):
        cmd.extend(["--llm-model", str(cfg["llm_model"])])
    if cfg.get("reasoning_effort"):
        cmd.extend(["--reasoning-effort", str(cfg["reasoning_effort"])])
    if cfg.get("summarizer_llm"):
        cmd.extend(["--summarizer-llm", str(cfg["summarizer_llm"])])
    if cfg.get("summarizer_model"):
        cmd.extend(["--summarizer-model", str(cfg["summarizer_model"])])
    if cfg.get("summarizer_reasoning_effort"):
        cmd.extend(["--summarizer-reasoning-effort", str(cfg["summarizer_reasoning_effort"])])
    if cfg.get("llm_timeout") is not None:
        cmd.extend(["--llm-timeout", str(cfg["llm_timeout"])])
    if cfg.get("min_experts") is not None and int(cfg["min_experts"]) > 1:
        cmd.extend(["--min-experts", str(int(cfg["min_experts"]))])
    if cfg.get("exact_experts"):
        cmd.append("--exact-experts")
    if cfg.get("use_due_dates"):
        cmd.append("--use-due-dates")
    else:
        cmd.append("--no-due-dates")
    if no_stream:
        cmd.append("--no-stream")

    return cmd


def run_parallel_jobs(
    jobs: Sequence[ParallelJob],
    max_parallel: int = 4,
    dry_run: bool = False,
    force: bool = False,
    poll_interval: float = 1.0,
) -> list[dict[str, Any]]:
    """Run `jobs` concurrently (up to `max_parallel` workers) with resume and per-job logs."""
    results: list[dict[str, Any]] = []
    pending: list[ParallelJob] = []

    for job in jobs:
        marker = job.resolved_done_marker()
        if not force and marker.is_file():
            print(f"[SKIP] {job.name}: already finished ({marker})")
            results.append({"name": job.name, "status": "skipped", "returncode": 0, "elapsed_s": 0.0, "save_dir": str(job.save_dir)})
            continue
        pending.append(job)

    if dry_run:
        print(f"\n[DRY-RUN] {len(pending)} job(s) queued (max_parallel={max_parallel}):")
        for idx, job in enumerate(pending, 1):
            print(f"  {idx}. [{job.name}] -> {job.save_dir}")
            print(f"     {shlex.join(job.cmd)}")
            results.append({"name": job.name, "status": "dry_run", "returncode": 0, "elapsed_s": 0.0, "save_dir": str(job.save_dir)})
        return results

    if not pending:
        print("[ORCHESTRATOR] All jobs already complete (pass --force to re-run).")
        return results

    max_workers = max(1, int(max_parallel))
    running: list[tuple[ParallelJob, subprocess.Popen, Any, float]] = []
    queue = list(pending)
    total_todo = len(pending)
    finished = 0

    print(f"\n[ORCHESTRATOR] Launching {total_todo} job(s) with max_parallel={max_workers}...")

    try:
        while queue or running:
            while queue and len(running) < max_workers:
                job = queue.pop(0)
                job.save_dir.mkdir(parents=True, exist_ok=True)
                log_path = job.save_dir / "subprocess.log"
                log_f = open(log_path, "w", encoding="utf-8")
                log_f.write(f"# CMD: {shlex.join(job.cmd)}\n")
                log_f.flush()
                proc = subprocess.Popen(
                    job.cmd,
                    cwd=str(job.cwd),
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                    env=job.env,
                )
                print(f"  [START] {job.name} (pid={proc.pid}) -> {log_path}")
                running.append((job, proc, log_f, time.perf_counter()))

            still_running: list[tuple[ParallelJob, subprocess.Popen, Any, float]] = []
            for job, proc, log_f, t0 in running:
                rc = proc.poll()
                if rc is None:
                    still_running.append((job, proc, log_f, t0))
                    continue
                log_f.close()
                elapsed = time.perf_counter() - t0
                finished += 1
                status = "ok" if rc == 0 else "failed"
                tag = "DONE" if rc == 0 else f"FAIL(rc={rc})"
                print(f"  [{tag} {finished}/{total_todo}] {job.name} ({elapsed:.1f}s)")
                results.append(
                    {
                        "name": job.name,
                        "status": status,
                        "returncode": int(rc),
                        "elapsed_s": round(elapsed, 2),
                        "save_dir": str(job.save_dir),
                    }
                )
            running = still_running
            if running:
                time.sleep(poll_interval)
    except KeyboardInterrupt:
        print("\n[ORCHESTRATOR] KeyboardInterrupt — terminating active child processes...")
        for job, proc, log_f, _ in running:
            try:
                proc.terminate()
            except Exception:
                pass
            try:
                log_f.close()
            except Exception:
                pass
        raise

    return results


# ---------------------------------------------------------------------------
# Cached CP-SAT & Evaluation Helpers
# ---------------------------------------------------------------------------


def load_cached_cpsat_solutions(data_root: str | Path = "./data") -> dict[str, dict[str, Any]]:
    """Load `data/solutions/results_cpsat_9_15_6755.json` indexed by instance name."""
    p = Path(data_root) / "solutions" / "results_cpsat_9_15_6755.json"
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    if isinstance(raw, list):
        for entry in raw:
            name = entry.get("instance")
            if not name:
                continue
            ub = entry.get("ub") or {}
            lb = entry.get("lb") or {}
            out[str(name)] = {
                "makespan": float(ub["value"]) if ub.get("value") is not None else None,
                "lower_bound": float(lb["value"]) if lb.get("value") is not None else None,
                "runtime_s": float(ub["time"]) if ub.get("time") is not None else None,
            }
    return out


def size_key(inst: dict[str, Any]) -> str:
    pt = inst["processing_times"]
    return f"{int(pt.shape[-2])}x{int(pt.shape[-1])}"


def sort_size_keys(keys: Sequence[str]) -> list[str]:
    def _k(s: str) -> tuple[int, int, int]:
        j, m = [int(x) for x in s.lower().split("x")]
        return (j * m, j, m)
    return sorted(set(keys), key=_k)


def eval_scorer_instances(
    scorer: Any,
    instances: list[dict[str, Any]],
    device: str | torch.device = "auto",
    include_due_dates: bool = False,
) -> dict[str, Any]:
    """Run `GTSim` on `instances` and return per-instance makespans, tardinesses, gaps, and runtime."""
    from scorer import resolve_device
    from simulator import GTSim

    dev = resolve_device(device)
    if hasattr(scorer, "to"):
        scorer.to(dev)
    if hasattr(scorer, "eval"):
        scorer.eval()
    sim = GTSim(scorer=scorer, device=dev)

    t0 = time.perf_counter()
    res = sim.run_batch(instances, record=False, include_due_dates=include_due_dates)
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    per_inst: dict[str, dict[str, Any]] = {}
    for idx, inst in enumerate(instances):
        name = str(inst.get("name", f"inst_{idx}"))
        cmax = float(res.makespans[idx])
        tard = float(res.tardinesses[idx]) if idx < len(res.tardinesses) else 0.0
        bks = inst.get("upper_bound") or inst.get("makespan")
        bks_f = float(bks) if bks is not None else None
        gap_pct = ((cmax - bks_f) / max(bks_f, 1.0) * 100.0) if bks_f is not None else None
        t_opt = inst.get("tardiness_opt")
        t_opt_f = float(t_opt) if t_opt is not None else None
        per_inst[name] = {
            "name": name,
            "size": size_key(inst),
            "makespan": cmax,
            "bks": bks_f,
            "gap_pct": gap_pct,
            "tardiness": tard,
            "tardiness_opt": t_opt_f,
        }

    return {
        "per_instance": per_inst,
        "mean_makespan": float(res.mean_makespan),
        "mean_gap_pct": float(res.mean_gap) * 100.0,
        "mean_tardiness": float(res.mean_tardiness),
        "mean_tardiness_gap_pct": float(res.mean_tardiness_gap) * 100.0,
        "total_runtime_ms": elapsed_ms,
        "mean_runtime_ms": elapsed_ms / max(len(instances), 1),
    }


def group_metrics_by_size(
    per_instance: dict[str, dict[str, Any]],
    metric_key: str = "makespan",
    gap_key: Optional[str] = "gap_pct",
) -> dict[str, dict[str, float]]:
    """Aggregate per-instance results by `JxM` size group + `'Overall'`."""
    buckets: dict[str, list[dict[str, Any]]] = {}
    for rec in per_instance.values():
        buckets.setdefault(rec["size"], []).append(rec)

    out: dict[str, dict[str, float]] = {}
    for sz in sort_size_keys(list(buckets.keys())):
        rows = buckets[sz]
        vals = [float(r[metric_key]) for r in rows if r.get(metric_key) is not None]
        gaps = [float(r[gap_key]) for r in rows if gap_key and r.get(gap_key) is not None]
        out[sz] = {
            "n": float(len(rows)),
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "std": float(np.std(vals)) if vals else float("nan"),
            "gap_pct": float(np.mean(gaps)) if gaps else float("nan"),
        }

    all_rows = list(per_instance.values())
    all_vals = [float(r[metric_key]) for r in all_rows if r.get(metric_key) is not None]
    all_gaps = [float(r[gap_key]) for r in all_rows if gap_key and r.get(gap_key) is not None]
    out["Overall"] = {
        "n": float(len(all_rows)),
        "mean": float(np.mean(all_vals)) if all_vals else float("nan"),
        "std": float(np.std(all_vals)) if all_vals else float("nan"),
        "gap_pct": float(np.mean(all_gaps)) if all_gaps else float("nan"),
    }
    return out


# ---------------------------------------------------------------------------
# IEEE / ICASSP Publication Plotters
# ---------------------------------------------------------------------------

PAPER_PALETTE: list[str] = [
    "#0072B2",  # Blue (Ours)
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#CC79A7",  # Reddish purple
    "#E69F00",  # Orange
    "#56B4E9",  # Sky blue
    "#111111",  # Black (CP-SAT)
    "#882255",  # Wine
]

# Consistent, maximally distinct semantic color mapping shared across Makespan, Tardiness, and Scalability plots.
# Every method occupies a distinct hue family (Royal Blue, Black, Red, Green, Orange, Purple,
# Brown, Cyan, Olive, Magenta, Gold, Slate Gray) so no two curves share a similar color.
METHOD_COLORS: dict[str, str] = {
    "cegis-moe (ours)": "#0055CC",  # Royal Blue (bold)
    "ours": "#0055CC",
    "cp-sat": "#111111",            # Black
    "self-labeling": "#D62728",     # Red
    "gphh": "#2CA02C",              # Green
    "gphh (nguyen)": "#00695C",     # Dark Teal
    "eoh": "#FF7F0E",               # Orange
    "l2d": "#8E44AD",               # Purple
    "reevo": "#8C564B",             # Brown
    "insa": "#00ACC1",              # Cyan
    "mwkr": "#808000",              # Olive
    "mdd": "#808000",               # Olive
    "mopnr": "#E7298A",             # Magenta
    "edd": "#E7298A",               # Magenta
    "spt": "#D4A017",               # Gold
    "atc": "#D4A017",               # Gold
    "fifo": "#707070",              # Slate Gray
    "cr": "#707070",                # Slate Gray
}

EXTERNAL_BASELINE_DISPLAY: dict[str, str] = {
    "self_labeling": "Self-Labeling",
    "gphh": "GPHH",
    "eoh": "EoH",
    "reevo": "ReEvo",
    "l2d": "L2D",
    "seevo": "SeEvo",
}


def load_external_baseline_results(
    baseline_dir: str | Path,
    benchmark: str,
    instances: Sequence[dict[str, Any]],
    objective: str = "makespan",
) -> dict[str, dict[str, dict[str, Any]]]:
    """Load per-instance baseline JSON files from `results/baseline_results/`.

    Skips duplicate `*copy*.json` files, matches by `(objective, benchmark)`, and
    recomputes `gap_pct` against each instance's unified `upper_bound` BKS.
    Returns `{display_label: {inst_name: {name, size, makespan, bks, gap_pct, runtime_ms}}}`.
    """
    bdir = Path(baseline_dir)
    if not bdir.is_dir():
        return {}

    inst_by_name = {str(inst["name"]): inst for inst in instances}
    want_bmk = benchmark.strip().lower()
    want_obj = objective.strip().lower()
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    seen_ids: set[str] = set()

    for jf in sorted(bdir.glob("*.json")):
        if "copy" in jf.stem.lower():
            continue
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        if str(payload.get("objective", "")).strip().lower() != want_obj:
            continue
        if str(payload.get("benchmark", "")).strip().lower() != want_bmk:
            continue
        mid = str(payload.get("method_id") or payload.get("method") or jf.stem).strip().lower()
        is_nguyen = "nguyen" in jf.stem.lower()
        dedup_key = f"{mid}_nguyen" if is_nguyen else mid
        if dedup_key in seen_ids:
            continue
        raw_insts = payload.get("instances")
        if not isinstance(raw_insts, list) or not raw_insts:
            continue

        per_inst: dict[str, dict[str, Any]] = {}
        for row in raw_insts:
            if not isinstance(row, dict):
                continue
            name = str(row.get("name", ""))
            if name not in inst_by_name:
                continue
            inst = inst_by_name[name]
            pt = inst["processing_times"]
            size_str = f"{int(pt.shape[-2])}x{int(pt.shape[-1])}"
            val_key = "makespan" if want_obj == "makespan" else "tardiness"
            if row.get(val_key) is None:
                continue
            val = float(row[val_key])
            bks = float(inst["upper_bound"]) if (want_obj == "makespan" and inst.get("upper_bound") is not None) else None
            gap_pct = ((val - bks) / max(bks, 1.0) * 100.0) if bks is not None else None
            rt_s = row.get("runtime_s")
            per_inst[name] = {
                "name": name,
                "size": size_str,
                val_key: val,
                "bks": bks,
                "gap_pct": gap_pct,
                "runtime_ms": float(rt_s) * 1000.0 if rt_s is not None else None,
            }

        if len(per_inst) == len(instances):
            seen_ids.add(dedup_key)
            base_disp = EXTERNAL_BASELINE_DISPLAY.get(mid, str(payload.get("method") or mid))
            disp = f"{base_disp} (Nguyen)" if is_nguyen else base_disp
            loaded[disp] = per_inst

    return loaded


def _is_our_method(name: str, our_name: Optional[str] = None) -> bool:
    low = name.strip().lower()
    if our_name and low == our_name.strip().lower():
        return True
    return ("ours" in low) or ("cegis" in low)


def method_color(name: str, fallback_idx: int = 0, our_name: Optional[str] = None) -> str:
    low = name.strip().lower()
    if _is_our_method(name, our_name=our_name):
        return "#0055CC"
    if low in METHOD_COLORS:
        return METHOD_COLORS[low]
    if "cp-sat" in low or "cpsat" in low:
        return "#111111"
    return PAPER_PALETTE[fallback_idx % len(PAPER_PALETTE)]

PAPER_LINESTYLES: list[str] = ["-", "--", "-.", ":", "-", "--", "-.", ":"]
PAPER_MARKERS: list[str] = ["o", "s", "^", "D", "v", "P", "X", "*"]


def apply_paper_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _save_fig(fig: plt.Figure, out_base: Path) -> tuple[Path, Path]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_base.with_suffix(".pdf")
    png_path = out_base.with_suffix(".png")
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)
    return pdf_path, png_path


def write_figure_caption(
    out_base: str | Path,
    caption: str,
    protocol: str,
) -> Path:
    """Write a copy-pasteable paper caption + detailed experimental protocol to `<stem>_caption.txt`."""
    base = Path(out_base)
    caption_path = base.parent / f"{base.stem}_caption.txt"
    caption_path.parent.mkdir(parents=True, exist_ok=True)
    content = (
        "========================================================================\n"
        "PAPER CAPTION (Copy-Paste Ready)\n"
        "========================================================================\n"
        + caption.strip()
        + "\n\n"
        "========================================================================\n"
        "EXPERIMENTAL PROTOCOL & IMPLEMENTATION DETAILS (For Paper Text)\n"
        "========================================================================\n"
        + protocol.strip()
        + "\n"
    )
    caption_path.write_text(content, encoding="utf-8")
    return caption_path


def _legend_ncol(n_items: int, max_cols: int = 4) -> int:
    """Choose a balanced column count so bottom legends form neat, even rows."""
    if n_items <= max_cols:
        return max(1, n_items)
    rows = math.ceil(n_items / max_cols)
    return math.ceil(n_items / rows)


def _smooth_monotone_ecdf(y: np.ndarray, smooth: float) -> np.ndarray:
    """Apply edge-padded Gaussian smoothing while preserving ECDF monotonicity and [0, 1] bounds."""
    s = float(smooth)
    if s <= 0.0 or len(y) < 3:
        return y
    sigma = s * 2.0
    radius = max(1, int(math.ceil(3.0 * sigma)))
    grid = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(y, pad_width=radius, mode="edge")
    sm = np.convolve(padded, kernel, mode="valid")
    sm = np.clip(sm, 0.0, 1.0)
    return np.maximum.accumulate(sm)


def plot_performance_profile(
    method_values: dict[str, dict[str, float]],
    out_base: str | Path,
    title: str = "Performance Profile",
    xlabel: str = r"Performance Ratio $\tau$",
    ylabel: str = r"  $\tau \times$ Best",
    tau_max: Optional[float] = None,
    additive_shift: float = 0.0,
    smooth: float = 0.0,
    our_name: Optional[str] = None,
    legend_ncol: int = 5,
) -> tuple[Path, Path]:
    """Generate a Dolan–Moré (2002) performance profile over per-instance evaluated methods.

    `method_values` maps `method_label -> {instance_name: objective_value}`.
    Only instances present across all methods (or with finite values) are included.
    For tardiness where optimal value may be 0, pass `additive_shift=1.0` so ratio
    `(val + shift) / (best + shift)` is well-defined and monotone.
    `smooth > 0` applies monotone-preserving Gaussian smoothing (`0` = exact step ECDF;
    e.g., `1.0` light, `2.0` gentle, `4.0` strong).
    """
    apply_paper_style()
    methods = [m for m, d in method_values.items() if d]
    if not methods:
        raise ValueError("plot_performance_profile requires at least one non-empty method")

    # Collect common instance set across methods.
    common_insts = sorted(
        set.intersection(*(set(method_values[m].keys()) for m in methods))
    )
    if not common_insts:
        common_insts = sorted(set.union(*(set(method_values[m].keys()) for m in methods)))

    # Best objective per instance across all plotted methods.
    best_per_inst: dict[str, float] = {}
    for inst in common_insts:
        vals = [
            float(method_values[m][inst])
            for m in methods
            if inst in method_values[m] and math.isfinite(float(method_values[m][inst]))
        ]
        if vals:
            best_per_inst[inst] = min(vals)

    valid_insts = sorted(best_per_inst.keys())
    n_inst = max(len(valid_insts), 1)

    ratios_by_method: dict[str, np.ndarray] = {}
    all_finite_ratios: list[float] = []
    for m in methods:
        r_list: list[float] = []
        for inst in valid_insts:
            v = method_values[m].get(inst)
            if v is None or not math.isfinite(float(v)):
                r_list.append(float("inf"))
                continue
            b = best_per_inst[inst]
            denom = b + additive_shift
            if denom <= 0.0:
                ratio = 1.0 if float(v) <= 0.0 else float("inf")
            else:
                ratio = (float(v) + additive_shift) / denom
            ratio = max(1.0, ratio)
            r_list.append(ratio)
            if math.isfinite(ratio):
                all_finite_ratios.append(ratio)
        ratios_by_method[m] = np.array(r_list, dtype=np.float64)

    if tau_max is None:
        if all_finite_ratios:
            p95 = float(np.percentile(all_finite_ratios, 95))
            tau_hi = max(1.15, min(float(max(all_finite_ratios)) * 1.02, max(1.6, p95 * 1.1)))
        else:
            tau_hi = 2.0
    else:
        tau_hi = float(tau_max)

    taus = np.linspace(1.0, tau_hi, 600)

    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for idx, m in enumerate(methods):
        arr = ratios_by_method[m]
        y = np.array([(arr <= t).mean() for t in taus], dtype=np.float64)
        is_ours = _is_our_method(m, our_name=our_name)
        is_cpsat = "cp-sat" in m.lower() or "cpsat" in m.lower()
        color = method_color(m, idx, our_name=our_name)
        lw = 2.6 if is_ours else 1.45
        zorder = 10 if is_ours else (6 if is_cpsat else 4)
        if float(smooth) > 0.0:
            y_plot = _smooth_monotone_ecdf(y, smooth=float(smooth))
            ax.plot(
                taus,
                y_plot,
                label=m,
                color=color,
                linewidth=lw,
                linestyle="-",
                zorder=zorder,
            )
        else:
            ax.step(
                taus,
                y,
                where="post",
                label=m,
                color=color,
                linewidth=lw,
                linestyle="-",
                zorder=zorder,
            )

    ax.set_xlim(1.0, tau_hi)
    ax.set_ylim(0.0, 1.03)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ncol = min(max(1, int(legend_ncol)), max(1, len(methods)))
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=ncol,
        frameon=True,
        framealpha=0.95,
        fontsize=8.4 if ncol >= 5 else 9.0,
        columnspacing=1.0 if ncol >= 5 else 1.4,
        handlelength=1.8 if ncol >= 5 else 2.2,
        handletextpad=0.45,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(out_base))


def plot_performance_profile_combined(
    panels: Sequence[dict[str, Any]],
    out_base: str | Path,
    layout: str = "horizontal",
    xlabel: str = r"Performance Ratio $\tau$",
    ylabel: str = r"Fraction Solved ($\leq \tau \times$ Best)",
    additive_shift: float = 0.0,
    smooth: float = 0.0,
    our_name: Optional[str] = None,
    legend_ncol: int = 5,
) -> tuple[Path, Path]:
    """Combined 2-panel Dolan–Moré performance profile with a single shared bottom legend.

    `panels`: list of dicts, each with:
        `{"title": str, "method_values": dict[str, dict[str, float]], "tau_max": Optional[float]}`
    `layout`:
        - `"horizontal"`: 1x2 side-by-side two-column figure with a SINGLE straight-line bottom legend.
        - `"vertical"`: 2x1 stacked single-column figure with large readable fonts and 1 shared bottom legend.
    """
    apply_paper_style()
    n_panels = len(panels)
    if n_panels < 1:
        raise ValueError("plot_performance_profile_combined requires at least one panel")

    # Collect ordered union of methods across panels for consistent shared legend.
    all_methods: list[str] = []
    for pan in panels:
        for m, d in pan["method_values"].items():
            if d and m not in all_methods:
                all_methods.append(m)

    is_horiz = str(layout).strip().lower() == "horizontal"
    if is_horiz:
        fig, axes = plt.subplots(1, n_panels, figsize=(11.8, 3.85), sharey=True)
    else:
        fig, axes = plt.subplots(n_panels, 1, figsize=(5.4, 6.7))
    axes_list = list(np.atleast_1d(axes))

    for p_idx, (ax, pan) in enumerate(zip(axes_list, panels)):
        mv = pan["method_values"]
        methods = [m for m in all_methods if m in mv and mv[m]]
        common_insts = sorted(set.intersection(*(set(mv[m].keys()) for m in methods))) if methods else []
        if not common_insts and methods:
            common_insts = sorted(set.union(*(set(mv[m].keys()) for m in methods)))

        best_per_inst: dict[str, float] = {}
        for inst in common_insts:
            vals = [float(mv[m][inst]) for m in methods if inst in mv[m] and math.isfinite(float(mv[m][inst]))]
            if vals:
                best_per_inst[inst] = min(vals)
        valid_insts = sorted(best_per_inst.keys())

        ratios_by_method: dict[str, np.ndarray] = {}
        all_finite: list[float] = []
        for m in methods:
            r_list: list[float] = []
            for inst in valid_insts:
                v = mv[m].get(inst)
                if v is None or not math.isfinite(float(v)):
                    r_list.append(float("inf"))
                    continue
                b = best_per_inst[inst]
                denom = b + additive_shift
                ratio = (1.0 if float(v) <= 0.0 else float("inf")) if denom <= 0.0 else (float(v) + additive_shift) / denom
                r_list.append(ratio)
                if math.isfinite(ratio):
                    all_finite.append(ratio)
            ratios_by_method[m] = np.array(r_list, dtype=np.float64)

        t_max = pan.get("tau_max")
        if t_max is None:
            if all_finite:
                p95 = float(np.percentile(all_finite, 95))
                tau_hi = max(1.15, min(float(max(all_finite)) * 1.02, max(1.6, p95 * 1.1)))
            else:
                tau_hi = 2.0
        else:
            tau_hi = float(t_max)

        taus = np.linspace(1.0, tau_hi, 600)
        for m_idx, m in enumerate(methods):
            arr = ratios_by_method[m]
            y = np.array([(arr <= t).mean() for t in taus], dtype=np.float64)
            is_ours = _is_our_method(m, our_name=our_name)
            is_cpsat = "cp-sat" in m.lower() or "cpsat" in m.lower()
            color = method_color(m, m_idx, our_name=our_name)
            lw = 2.6 if is_ours else 1.45
            zorder = 10 if is_ours else (6 if is_cpsat else 4)
            if float(smooth) > 0.0:
                y_plot = _smooth_monotone_ecdf(y, smooth=float(smooth))
                ax.plot(taus, y_plot, label=m, color=color, linewidth=lw, linestyle="-", zorder=zorder)
            else:
                ax.step(taus, y, where="post", label=m, color=color, linewidth=lw, linestyle="-", zorder=zorder)

        ax.set_xlim(1.0, tau_hi)
        ax.set_ylim(0.0, 1.03)
        ax.set_title(pan["title"], pad=6, fontsize=11.0 if is_horiz else 11.5)
        ax.tick_params(axis="both", labelsize=9.5 if is_horiz else 10.0)
        if is_horiz:
            ax.set_xlabel(xlabel, fontsize=10.5)
            if p_idx == 0:
                ax.set_ylabel(ylabel, fontsize=10.5)
        else:
            ax.set_ylabel(ylabel, fontsize=10.0)
            if p_idx == n_panels - 1:
                ax.set_xlabel(xlabel, fontsize=10.5)

    # Gather unique legend handles in canonical order.
    handle_map: dict[str, Any] = {}
    for ax in axes_list:
        hs, ls = ax.get_legend_handles_labels()
        for h, l in zip(hs, ls):
            handle_map.setdefault(l, h)
    handles = [handle_map[m] for m in all_methods if m in handle_map]
    labels = [m for m in all_methods if m in handle_map]

    if is_horiz:
        # Single straight horizontal row for two-column figure!
        n_items = len(labels)
        leg_fs = 7.7 if n_items >= 10 else (8.4 if n_items >= 7 else 9.0)
        fig.tight_layout(w_pad=1.2, rect=(0.0, 0.10, 1.0, 1.0))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.085),
            ncol=n_items,
            frameon=True,
            framealpha=0.95,
            fontsize=leg_fs,
            columnspacing=0.85 if n_items >= 10 else 1.2,
            handlelength=1.4 if n_items >= 10 else 1.8,
            handletextpad=0.45,
        )
    else:
        ncol = min(max(1, int(legend_ncol)), max(1, len(labels)))
        fig.tight_layout(h_pad=1.1, rect=(0.0, 0.085 if ncol >= 5 else 0.095, 1.0, 1.0))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.075 if ncol >= 5 else 0.085),
            ncol=ncol,
            frameon=True,
            framealpha=0.95,
            fontsize=7.3 if ncol >= 5 else 8.2,
            columnspacing=0.65 if ncol >= 5 else 0.85,
            handlelength=1.15 if ncol >= 5 else 1.45,
            handletextpad=0.35 if ncol >= 5 else 0.45,
        )
    return _save_fig(fig, Path(out_base))

def plot_scalability_curves(
    scale_labels: Sequence[str],
    quality_by_method: dict[str, Sequence[Optional[float]]],
    runtime_ms_by_method: dict[str, Sequence[Optional[float]]],
    out_base: str | Path,
    quality_ylabel: str = "Mean Gap to Best / BKS (%)",
    title: str = "Scalability: Solution Quality & Inference Runtime",
    layout: str = "horizontal",
    our_name: Optional[str] = None,
) -> tuple[Path, Path]:
    """Two-panel IEEE scalability figure (`horizontal` 1x2 two-column or `vertical` 2x1 single-column)."""
    apply_paper_style()
    x = np.arange(len(scale_labels))
    is_horiz = str(layout).strip().lower() == "horizontal"

    if is_horiz:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.8, 3.95))
    else:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.4, 6.7), sharex=True)

    methods = list(quality_by_method.keys())

    for idx, m in enumerate(methods):
        color = method_color(m, idx, our_name=our_name)
        marker = PAPER_MARKERS[idx % len(PAPER_MARKERS)]
        is_ours = _is_our_method(m, our_name=our_name)
        lw = 2.5 if is_ours else 1.5
        ms = 6.5 if is_ours else 5.0

        q_vals = quality_by_method[m]
        xs_q = [x[i] for i, v in enumerate(q_vals) if v is not None and math.isfinite(float(v))]
        ys_q = [float(v) for v in q_vals if v is not None and math.isfinite(float(v))]
        if xs_q:
            ax1.plot(xs_q, ys_q, marker=marker, color=color, linewidth=lw, markersize=ms, label=m, zorder=10 if is_ours else 3)

        r_vals = runtime_ms_by_method.get(m, [])
        xs_r = [x[i] for i, v in enumerate(r_vals) if v is not None and math.isfinite(float(v)) and float(v) > 0]
        ys_r = [float(v) for v in r_vals if v is not None and math.isfinite(float(v)) and float(v) > 0]
        if xs_r:
            ax2.plot(xs_r, ys_r, marker=marker, color=color, linewidth=lw, markersize=ms, label=m, zorder=10 if is_ours else 3)

    if is_horiz:
        for ax in (ax1, ax2):
            ax.set_xticks(x)
            ax.set_xticklabels(scale_labels, rotation=32, ha="right")
            ax.set_xlabel("Benchmark Scale ($J \\times M$)")
    else:
        ax2.set_xticks(x)
        ax2.set_xticklabels(scale_labels, rotation=32, ha="right", fontsize=9.5)
        ax2.set_xlabel("Benchmark Scale ($J \\times M$)", fontsize=10.5)
        ax1.tick_params(axis="y", labelsize=9.5)
        ax2.tick_params(axis="y", labelsize=9.5)

    ax1.set_ylabel(quality_ylabel, fontsize=10.0 if is_horiz else 10.5)
    ax1.set_title("(a) Solution Quality vs. Problem Scale", fontsize=11.0 if is_horiz else 11.5)

    ax2.set_yscale("log")
    ax2.set_ylabel("Mean Runtime per Instance", fontsize=10.0 if is_horiz else 10.5)
    ax2.set_title("(b) Inference Runtime vs. Problem Scale", fontsize=11.0 if is_horiz else 11.5)

    handles, labels = ax1.get_legend_handles_labels()
    if is_horiz:
        n_leg = len(labels)
        fig.suptitle(title, fontsize=11.5, y=0.99)
        fig.tight_layout(w_pad=1.4, rect=(0.0, 0.08, 1.0, 0.94))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.065),
            ncol=n_leg,
            frameon=True,
            framealpha=0.95,
            fontsize=7.7 if n_leg >= 8 else 8.6,
            columnspacing=0.85 if n_leg >= 8 else 1.15,
            handlelength=1.5 if n_leg >= 8 else 1.9,
            handletextpad=0.45,
        )
    else:
        ncol = _legend_ncol(len(labels), max_cols=4)
        fig.tight_layout(h_pad=1.0, rect=(0.0, 0.09, 1.0, 1.0))
        fig.legend(
            handles,
            labels,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.075),
            ncol=ncol,
            frameon=True,
            framealpha=0.95,
            fontsize=9.0,
            columnspacing=1.0,
            handlelength=1.8,
            handletextpad=0.5,
        )
    return _save_fig(fig, Path(out_base))


def plot_ablation_experts(
    k_values: Sequence[int],
    series: dict[str, Sequence[float]],
    out_base: str | Path,
    title: str = "Ablation: Effect of Maximum Expert Capacity $K$",
    ylabel: str = "Mean Optimality Gap to BKS (%)",
) -> tuple[Path, Path]:
    """Line + marker plot of optimality gap vs upper-limit expert budget K with bottom legend."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    xs = list(range(len(k_values)))
    for idx, (lbl, vals) in enumerate(series.items()):
        color = PAPER_PALETTE[idx % len(PAPER_PALETTE)]
        marker = PAPER_MARKERS[idx % len(PAPER_MARKERS)]
        ax.plot(xs, vals, marker=marker, linewidth=2.0, markersize=6.5, color=color, label=lbl)
        for xi, yi in zip(xs, vals):
            if math.isfinite(yi):
                ax.annotate(f"{yi:.1f}%", (xi, yi), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)

    ax.set_xticks(xs)
    ax.set_xticklabels([f"$K={k}$" for k in k_values])
    ax.set_xlabel("Maximum Experts Allowed ($K$)")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ncol = _legend_ncol(len(series), max_cols=4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncol=ncol,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.3,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(out_base))


def plot_ablation_experts_2panel(
    k_values: Sequence[int],
    soft_ta: Sequence[Optional[float]],
    soft_dmu: Sequence[Optional[float]],
    hard_ta: Sequence[Optional[float]],
    hard_dmu: Sequence[Optional[float]],
    soft_used: Sequence[Optional[int]],
    soft_active: Optional[Sequence[Optional[int]]] = None,
    hard_active: Optional[Sequence[Optional[int]]] = None,
    out_base: str | Path = "ablation_experts",
    title: str = "Ablation: Soft Upper-Bound ($\\leq K$) vs. Hard Exact ($= K$) Experts",
) -> tuple[Path, Path]:
    """2-panel figure comparing soft upper-bound (<= K) vs hard exact (= K) expert budgets.

    Panel (a): Zero-shot Taillard (80) and DMU (80) optimality gaps vs. K.
    Panel (b): Final experts declared (and active >= 1% on Taillard) vs. K.
    """
    apply_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.4))
    xs = list(range(len(k_values)))
    k_labels = [f"$K={k}$" for k in k_values]

    def _plot_opt(ax: plt.Axes, ys: Sequence[Optional[float]], **kwargs: Any) -> None:
        px = [i for i, v in enumerate(ys) if v is not None and math.isfinite(float(v))]
        py = [float(ys[i]) for i in px]
        if px:
            ax.plot(px, py, **kwargs)

    c_ta = "#0055CC"
    c_dmu = "#D55E00"
    c_act_soft = "#00ACC1"
    c_act_hard = "#2CA02C"

    # Panel (a): Quality comparison (solid = Soft <= K, dashed = Hard Exact = K)
    _plot_opt(
        ax1, soft_ta, color=c_ta, linestyle="-", marker="o", linewidth=2.3, markersize=6.2,
        label="Taillard: Soft ($\\leq K$)",
    )
    _plot_opt(
        ax1, hard_ta, color=c_ta, linestyle="--", marker="^", linewidth=1.9, markersize=6.2,
        markerfacecolor="white", markeredgewidth=1.6, label="Taillard: Exact ($= K$)",
    )
    _plot_opt(
        ax1, soft_dmu, color=c_dmu, linestyle="-", marker="s", linewidth=2.3, markersize=5.8,
        label="DMU: Soft ($\\leq K$)",
    )
    _plot_opt(
        ax1, hard_dmu, color=c_dmu, linestyle="--", marker="D", linewidth=1.9, markersize=5.6,
        markerfacecolor="white", markeredgewidth=1.6, label="DMU: Exact ($= K$)",
    )

    def _annotate_pair(
        ax: plt.Axes,
        s_arr: Sequence[Optional[float]],
        h_arr: Sequence[Optional[float]],
        color: str,
        fs: float,
        default_up: bool = False,
        upper_ceiling: Optional[Sequence[Optional[float]]] = None,
        lower_floor: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        for i in xs:
            sv = s_arr[i] if i < len(s_arr) else None
            hv = h_arr[i] if i < len(h_arr) else None
            s_ok = sv is not None and math.isfinite(float(sv))
            h_ok = hv is not None and math.isfinite(float(hv))
            ceil_v = upper_ceiling[i] if (upper_ceiling is not None and i < len(upper_ceiling)) else None
            floor_v = lower_floor[i] if (lower_floor is not None and i < len(lower_floor)) else None
            if s_ok and h_ok:
                s_val, h_val = float(sv), float(hv)
                if abs(s_val - h_val) < 0.05:
                    dy = 7 if default_up else -13
                    ax.annotate(
                        f"{s_val:.1f}%", (i, s_val), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=fs, color=color, fontweight="bold",
                    )
                else:
                    hi_is_s = s_val >= h_val
                    hi_v, lo_v = (s_val, h_val) if hi_is_s else (h_val, s_val)
                    # Check if upper point is very close to the other curve above it; if so nudge slightly right/below.
                    hi_dy = 7
                    hi_dx = 0
                    if ceil_v is not None and math.isfinite(float(ceil_v)) and (float(ceil_v) - hi_v) < 2.6:
                        hi_dy = -12
                    lo_dy = -13
                    if floor_v is not None and math.isfinite(float(floor_v)) and (lo_v - float(floor_v)) < 2.6:
                        lo_dy = 7
                    ax.annotate(
                        f"{hi_v:.1f}%", (i, hi_v), textcoords="offset points",
                        xytext=(hi_dx, hi_dy), ha="center", fontsize=fs, color=color,
                        fontweight="bold" if hi_is_s else "normal",
                    )
                    ax.annotate(
                        f"{lo_v:.1f}%", (i, lo_v), textcoords="offset points",
                        xytext=(0, lo_dy), ha="center", fontsize=fs, color=color,
                        fontweight="normal" if hi_is_s else "bold",
                    )
            elif s_ok:
                dy = 7 if default_up else -13
                ax.annotate(
                    f"{float(sv):.1f}%", (i, float(sv)), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=fs, color=color, fontweight="bold",
                )
            elif h_ok:
                dy = 7 if default_up else -13
                ax.annotate(
                    f"{float(hv):.1f}%", (i, float(hv)), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=fs, color=color,
                )

    dmu_min_at_k = [
        min([float(v) for v in (soft_dmu[i], hard_dmu[i]) if v is not None and math.isfinite(float(v))], default=None)
        for i in xs
    ]
    ta_max_at_k = [
        max([float(v) for v in (soft_ta[i], hard_ta[i]) if v is not None and math.isfinite(float(v))], default=None)
        for i in xs
    ]
    _annotate_pair(ax1, soft_ta, hard_ta, c_ta, fs=7.2, default_up=False, upper_ceiling=dmu_min_at_k)
    _annotate_pair(ax1, soft_dmu, hard_dmu, c_dmu, fs=7.2, default_up=True, lower_floor=ta_max_at_k)

    ax1.set_xticks(xs)
    ax1.set_xticklabels(k_labels)
    ax1.set_xlabel("Expert Budget ($K$)")
    ax1.set_ylabel("Mean Optimality Gap to BKS (%)")
    ax1.set_title("(a) Zero-Shot Quality: Soft ($\\leq K$) vs. Exact ($= K$)")
    ax1.margins(y=0.14)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.2,
    )

    # Panel (b): Effective Experts Used vs. Budget K
    ax2.plot(
        xs, [int(k) for k in k_values], color="#111111", linestyle=":", linewidth=1.6,
        marker="x", markersize=5.5, label="Exact ($= K$) Declared ($y=K$)",
    )
    _plot_opt(
        ax2, soft_used, color=c_ta, linestyle="-", marker="o", linewidth=2.3, markersize=6.5,
        label="Soft ($\\leq K$) Declared",
    )
    if soft_active is not None:
        _plot_opt(
            ax2, soft_active, color=c_act_soft, linestyle="--", marker="s", linewidth=1.8, markersize=5.8,
            label="Soft ($\\leq K$) Active ($\\geq 1$% TA)",
        )
    if hard_active is not None:
        _plot_opt(
            ax2, hard_active, color=c_act_hard, linestyle="-.", marker="^", linewidth=1.9, markersize=6.2,
            label="Exact ($= K$) Active ($\\geq 1$% TA)",
        )

    for i, u in enumerate(soft_used):
        if u is not None:
            ax2.annotate(
                f"{int(u)}", (i, float(u)), textcoords="offset points",
                xytext=(0, 7), ha="center", fontsize=8.0, color=c_ta, fontweight="bold",
            )

    max_k = max(int(k) for k in k_values) if k_values else 8
    ax2.set_xticks(xs)
    ax2.set_xticklabels(k_labels)
    ax2.set_yticks(list(range(0, max_k + 2)))
    ax2.set_ylim(0.0, max_k + 0.8)
    ax2.set_xlabel("Expert Budget ($K$)")
    ax2.set_ylabel("Number of Experts Used")
    ax2.set_title("(b) Self-Pruning vs. Forced Capacity")
    ax2.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.2,
    )

    fig.suptitle(title, fontsize=11.5, y=0.98)
    fig.tight_layout(rect=(0.0, 0.04, 1.0, 0.94))
    return _save_fig(fig, Path(out_base))


def plot_ablation_experts_combined(
    k_values: Sequence[int],
    soft_ta: Sequence[Optional[float]],
    soft_dmu: Sequence[Optional[float]],
    hard_ta: Sequence[Optional[float]],
    hard_dmu: Sequence[Optional[float]],
    soft_used: Sequence[Optional[int]],
    out_base: str | Path = "ablation_experts_combined",
    title: str = "Ablation: Soft ($\\leq K$) vs. Exact ($= K$) Expert Budget",
) -> tuple[Path, Path]:
    """Single-panel combined plot overlaying Soft (<= K) and Exact (= K) quality curves,
    with soft-cap final expert counts displayed directly in the x-axis labels & callouts."""
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(7.6, 4.7))
    xs = list(range(len(k_values)))

    def _plot_opt(ys: Sequence[Optional[float]], **kwargs: Any) -> None:
        px = [i for i, v in enumerate(ys) if v is not None and math.isfinite(float(v))]
        py = [float(ys[i]) for i in px]
        if px:
            ax.plot(px, py, **kwargs)

    c_ta = "#0055CC"
    c_dmu = "#D55E00"

    _plot_opt(
        soft_ta, color=c_ta, linestyle="-", marker="o", linewidth=2.4, markersize=6.4,
        label="Taillard (80), Soft Cap ($\\leq K$)",
    )
    _plot_opt(
        hard_ta, color=c_ta, linestyle="--", marker="^", linewidth=1.9, markersize=6.4,
        markerfacecolor="white", markeredgewidth=1.6, label="Taillard (80), Hard Exact ($= K$)",
    )
    _plot_opt(
        soft_dmu, color=c_dmu, linestyle="-", marker="s", linewidth=2.4, markersize=5.9,
        label="DMU (80), Soft Cap ($\\leq K$)",
    )
    _plot_opt(
        hard_dmu, color=c_dmu, linestyle="--", marker="D", linewidth=1.9, markersize=5.8,
        markerfacecolor="white", markeredgewidth=1.6, label="DMU (80), Hard Exact ($= K$)",
    )

    def _annotate_pair_single(
        s_arr: Sequence[Optional[float]],
        h_arr: Sequence[Optional[float]],
        color: str,
        fs: float,
        default_up: bool = False,
        upper_ceiling: Optional[Sequence[Optional[float]]] = None,
        lower_floor: Optional[Sequence[Optional[float]]] = None,
    ) -> None:
        for i in xs:
            sv = s_arr[i] if i < len(s_arr) else None
            hv = h_arr[i] if i < len(h_arr) else None
            s_ok = sv is not None and math.isfinite(float(sv))
            h_ok = hv is not None and math.isfinite(float(hv))
            ceil_v = upper_ceiling[i] if (upper_ceiling is not None and i < len(upper_ceiling)) else None
            floor_v = lower_floor[i] if (lower_floor is not None and i < len(lower_floor)) else None
            if s_ok and h_ok:
                s_val, h_val = float(sv), float(hv)
                if abs(s_val - h_val) < 0.05:
                    dy = 7 if default_up else -13
                    ax.annotate(
                        f"{s_val:.1f}%", (i, s_val), textcoords="offset points",
                        xytext=(0, dy), ha="center", fontsize=fs, color=color, fontweight="bold",
                    )
                else:
                    hi_is_s = s_val >= h_val
                    hi_v, lo_v = (s_val, h_val) if hi_is_s else (h_val, s_val)
                    hi_dy = 7
                    if ceil_v is not None and math.isfinite(float(ceil_v)) and (float(ceil_v) - hi_v) < 2.6:
                        hi_dy = -12
                    lo_dy = -13
                    if floor_v is not None and math.isfinite(float(floor_v)) and (lo_v - float(floor_v)) < 2.6:
                        lo_dy = 7
                    ax.annotate(
                        f"{hi_v:.1f}%", (i, hi_v), textcoords="offset points",
                        xytext=(0, hi_dy), ha="center", fontsize=fs, color=color,
                        fontweight="bold" if hi_is_s else "normal",
                    )
                    ax.annotate(
                        f"{lo_v:.1f}%", (i, lo_v), textcoords="offset points",
                        xytext=(0, lo_dy), ha="center", fontsize=fs, color=color,
                        fontweight="normal" if hi_is_s else "bold",
                    )
            elif s_ok:
                dy = 7 if default_up else -13
                ax.annotate(
                    f"{float(sv):.1f}%", (i, float(sv)), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=fs, color=color, fontweight="bold",
                )
            elif h_ok:
                dy = 7 if default_up else -13
                ax.annotate(
                    f"{float(hv):.1f}%", (i, float(hv)), textcoords="offset points",
                    xytext=(0, dy), ha="center", fontsize=fs, color=color,
                )

    dmu_min_at_k = [
        min([float(v) for v in (soft_dmu[i], hard_dmu[i]) if v is not None and math.isfinite(float(v))], default=None)
        for i in xs
    ]
    ta_max_at_k = [
        max([float(v) for v in (soft_ta[i], hard_ta[i]) if v is not None and math.isfinite(float(v))], default=None)
        for i in xs
    ]
    _annotate_pair_single(soft_ta, hard_ta, c_ta, fs=7.6, default_up=False, upper_ceiling=dmu_min_at_k)
    _annotate_pair_single(soft_dmu, hard_dmu, c_dmu, fs=7.6, default_up=True, lower_floor=ta_max_at_k)

    tick_labels = [
        f"$K={k}$\n(soft: {int(soft_used[i])})" if (i < len(soft_used) and soft_used[i] is not None) else f"$K={k}$"
        for i, k in enumerate(k_values)
    ]
    ax.set_xticks(xs)
    ax.set_xticklabels(tick_labels)
    ax.set_xlabel("Expert Budget $K$  (bottom row: final experts used under Soft Cap $\\leq K$)")
    ax.set_ylabel("Mean Optimality Gap to BKS (%)")
    ax.set_title(title, pad=8)
    ax.margins(y=0.14)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.23),
        ncol=2,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.4,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(out_base))


def plot_ablation_bar(
    labels: Sequence[str],
    series: dict[str, Sequence[Optional[float]]],
    out_base: str | Path,
    title: str = "Ablation Comparison",
    ylabel: str = "Mean Optimality Gap to BKS (%)",
    failed_annotations: Optional[dict[int, str]] = None,
) -> tuple[Path, Path]:
    """Grouped bar chart for feedback / LLM writer / verifier ablations with bottom legend.

    Entries whose values are `None`/`NaN` (e.g., models that failed all verification attempts)
    are rendered as clear hatched failure markers instead of misleading bars.
    """
    apply_paper_style()
    fig, ax = plt.subplots(figsize=(max(6.8, 1.55 * len(labels)), 4.4))
    n_groups = len(labels)
    n_series = max(len(series), 1)
    width = 0.72 / n_series
    x = np.arange(n_groups)

    all_finite: list[float] = []
    for vals in series.values():
        for v in vals:
            if v is not None and math.isfinite(float(v)):
                all_finite.append(float(v))
    y_max = max(all_finite) if all_finite else 50.0

    for s_idx, (s_name, vals) in enumerate(series.items()):
        offset = (s_idx - (n_series - 1) / 2.0) * width
        color = PAPER_PALETTE[s_idx % len(PAPER_PALETTE)]
        plot_vals = [float(v) if (v is not None and math.isfinite(float(v))) else 0.0 for v in vals]
        bars = ax.bar(
            x + offset,
            plot_vals,
            width=width * 0.92,
            label=s_name,
            color=color,
            edgecolor="black",
            linewidth=0.5,
        )
        for idx_g, (bar, raw_v) in enumerate(zip(bars, vals)):
            if raw_v is None or not math.isfinite(float(raw_v)):
                bar.set_visible(False)
                continue
            v = float(raw_v)
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(0.35, 0.012 * y_max),
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    # Render clean hatched failure callout boxes for groups where synthesis failed.
    for idx_g in range(n_groups):
        group_missing = all(
            (vals[idx_g] is None or not math.isfinite(float(vals[idx_g])))
            for vals in series.values()
        )
        if group_missing:
            note = (failed_annotations or {}).get(idx_g, "Failed\n(0 verified)")
            stub_h = max(4.0, 0.14 * y_max)
            ax.bar(
                x[idx_g],
                stub_h,
                width=0.62,
                color="#EEEEEE",
                edgecolor="#888888",
                linewidth=0.9,
                linestyle="--",
                hatch="///",
                zorder=2,
            )
            ax.text(
                x[idx_g],
                stub_h + max(0.8, 0.025 * y_max),
                note,
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#A61C1C",
            )

    ax.set_ylim(0.0, y_max * 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=16, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=8)
    ncol = _legend_ncol(len(series), max_cols=4)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        ncol=ncol,
        frameon=True,
        framealpha=0.95,
        columnspacing=1.3,
    )
    fig.tight_layout()
    return _save_fig(fig, Path(out_base))
