"""Asynchronous background benchmark evaluator for accepted CEGIS policies.

Spawns a single fork-safe (`spawn`) CPU worker process so every accepted policy is
evaluated zero-shot on a held-out benchmark (default: Taillard1993, `ta`, 80 instances)
in parallel with the main CEGIS loop without CUDA context contention or blocking the LLM.

Outputs saved inside the active run directory:
- `<run_dir>/test_<benchmark>/policy_<idx:02d>_ce<ce:02d>/`:
    - `spec.json` (for MoE policies)
    - `eval_summary.json` (aggregate metrics, per-size breakdown, baseline comparison)
    - `eval_per_instance.csv` (all per-instance makespans and BKS gaps)
- `<run_dir>/test_<benchmark>/history.jsonl` (chronological accepted-policy test log)
- `<run_dir>/plots/<plot_stem>.{pdf,png}` (live-updating IEEE/ICASSP test convergence plot)
"""

from __future__ import annotations

import copy
import csv
import json
import multiprocessing as mp
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from scorer import Scorer
from utils.benchmark import FAMILIES, group_by_size, load_family
from utils.eval_utils import (
    BASELINE_SPECS,
    build_baseline_scorer,
    evaluate_scorer_on_dataset,
)
from utils.plotting import (
    ExperimentPlotter,
    render_benchmark_convergence_plot,
    render_benchmark_gap_diff_plot,
)

# Process-local cache inside the spawned background worker so instances and rule baselines
# are loaded/computed only once per run.
_WORKER_CACHE: dict[str, Any] = {}

BENCHMARK_DISPLAY_NAMES: dict[str, str] = {
    "ta": "Taillard1993",
    "ft": "Fisher-Thompson",
    "la": "Lawrence",
    "abz": "Adams-Balas-Zawack",
    "orb": "Applegate-Cook (ORB)",
    "swv": "Storer-Wu-Vaccari",
    "yn": "Yamada-Nakano",
    "dmu": "Demirkol-Mehta-Uzsoy",
}


def _plot_stem_for_benchmark(benchmark_name: str) -> str:
    key = benchmark_name.strip().lower()
    if key == "ta":
        return "taillard_test_convergence"
    return f"{key}_test_convergence"


def _get_worker_benchmark_bundle(
    benchmark_name: str,
    data_root: str,
    baseline_keys: list[str],
) -> dict[str, Any]:
    """Load held-out benchmark instances and precompute rule baselines once per worker process."""
    cache_key = f"{benchmark_name}|{data_root}|{','.join(baseline_keys)}"
    if cache_key in _WORKER_CACHE:
        return _WORKER_CACHE[cache_key]

    instances = load_family(benchmark_name, root=data_root)
    bks_vals = [
        float(inst.get("upper_bound") or inst.get("makespan") or 0.0)
        for inst in instances
        if (inst.get("upper_bound") or inst.get("makespan")) is not None
    ]
    mean_bks = sum(bks_vals) / max(len(bks_vals), 1)

    baseline_makespans: dict[str, float] = {}
    baseline_gaps: dict[str, float] = {}
    baseline_makespan_diffs: dict[str, float] = {}
    for b_key in baseline_keys:
        if b_key not in BASELINE_SPECS:
            continue
        b_scorer = build_baseline_scorer(b_key, device="cpu")
        b_summary, _ = evaluate_scorer_on_dataset(
            scorer=b_scorer,
            method_label=b_scorer.label,
            dataset_name=benchmark_name,
            instances=instances,
            device="cpu",
            use_due_dates=False,
        )
        baseline_makespans[b_scorer.label] = float(b_summary.mean_makespan)
        baseline_gaps[b_scorer.label] = float(b_summary.mean_gap_ub)
        baseline_makespan_diffs[b_scorer.label] = float(b_summary.mean_makespan_diff)

    bundle = {
        "instances": instances,
        "mean_bks": mean_bks,
        "baseline_makespans": baseline_makespans,
        "baseline_gaps": baseline_gaps,
        "baseline_makespan_diffs": baseline_makespan_diffs,
    }
    _WORKER_CACHE[cache_key] = bundle
    return bundle


def _run_benchmark_eval_job(
    *,
    policy_idx: int,
    ce_iter: int,
    policy_snapshot: dict[str, Any],
    model_type: str,
    model_kwargs: dict[str, Any],
    use_due_dates: bool,
    val_gap: float,
    train_gap: float,
    benchmark_name: str,
    data_root: str,
    baseline_keys: list[str],
    test_root_dir: str,
    plot_dir: str,
    run_stem: str,
) -> dict[str, Any]:
    """Top-level picklable worker function executed inside the spawned background process."""
    t0 = time.perf_counter()
    bundle = _get_worker_benchmark_bundle(benchmark_name, data_root, baseline_keys)
    instances = bundle["instances"]
    mean_bks = float(bundle["mean_bks"])
    baseline_makespans = dict(bundle["baseline_makespans"])
    baseline_gaps = dict(bundle["baseline_gaps"])
    baseline_makespan_diffs = dict(bundle["baseline_makespan_diffs"])

    # Reconstruct scorer on CPU from the accepted policy snapshot.
    mk = dict(model_kwargs)
    mk["use_due_dates"] = bool(use_due_dates)
    if model_type == "moe":
        scorer = Scorer(model_type="moe", spec=policy_snapshot, device="cpu", **mk)
    else:
        scorer = Scorer(model_type=model_type, device="cpu", **mk)
        scorer.restore_policy_snapshot(policy_snapshot)

    method_label = f"Policy #{policy_idx} (CE {ce_iter})"
    summary, _ = evaluate_scorer_on_dataset(
        scorer=scorer,
        method_label=method_label,
        dataset_name=benchmark_name,
        instances=instances,
        device="cpu",
        use_due_dates=use_due_dates,
    )

    # Per-size breakdown (e.g., 15x15 .. 100x20 for Taillard1993).
    by_size: dict[str, dict[str, Any]] = {}
    size_groups = group_by_size(instances)
    rows_by_size: dict[str, list[Any]] = {}
    for r in summary.rows:
        rows_by_size.setdefault(f"{r.J}x{r.M}", []).append(r)
    for sz in sorted(
        size_groups.keys(),
        key=lambda s: (int(s.split("x")[0]) * int(s.split("x")[1]), int(s.split("x")[0])),
    ):
        srows = rows_by_size.get(sz, [])
        if not srows:
            continue
        by_size[sz] = {
            "n_instances": len(srows),
            "mean_makespan": float(sum(r.makespan for r in srows) / len(srows)),
            "mean_bks": float(sum(r.upper_bound for r in srows) / len(srows)),
            "mean_makespan_diff": float(sum(r.makespan_diff for r in srows) / len(srows)),
            "mean_gap_ub": float(sum(r.gap_ub for r in srows) / len(srows)),
            "n_bks_hits": int(sum(1 for r in srows if r.is_bks)),
        }

    # Persist per-policy test artifacts inside `<run_dir>/test_<benchmark>/policy_<idx>_ce<ce>/`.
    test_root = Path(test_root_dir)
    policy_dir = test_root / f"policy_{policy_idx:02d}_ce{ce_iter:02d}"
    policy_dir.mkdir(parents=True, exist_ok=True)

    spec_file: Optional[Path] = None
    if model_type == "moe":
        spec_file = policy_dir / "spec.json"
        spec_file.write_text(json.dumps(policy_snapshot, indent=2), encoding="utf-8")

    csv_file = policy_dir / "eval_per_instance.csv"
    fieldnames = [
        "dataset",
        "method",
        "instance",
        "J",
        "M",
        "ops",
        "makespan",
        "upper_bound",
        "lower_bound",
        "makespan_diff",
        "closed",
        "gap_ub",
        "gap_lb",
        "is_bks",
        "runtime_ms",
    ]
    with open(csv_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in summary.rows:
            writer.writerow(asdict(r))

    elapsed_s = time.perf_counter() - t0
    record: dict[str, Any] = {
        "policy_idx": int(policy_idx),
        "ce_iter": int(ce_iter),
        "benchmark": benchmark_name,
        "n_instances": int(summary.n_instances),
        "mean_makespan": float(summary.mean_makespan),
        "mean_bks": float(mean_bks),
        "mean_makespan_diff": float(summary.mean_makespan_diff),
        "std_makespan_diff": float(summary.std_makespan_diff),
        "median_makespan_diff": float(summary.median_makespan_diff),
        "max_makespan_diff": float(summary.max_makespan_diff),
        "mean_gap_ub": float(summary.mean_gap_ub),
        "std_gap_ub": float(summary.std_gap_ub),
        "median_gap_ub": float(summary.median_gap_ub),
        "max_gap_ub": float(summary.max_gap_ub),
        "mean_gap_lb": float(summary.mean_gap_lb),
        "n_bks_hits": int(summary.n_bks_hits),
        "pct_bks_hits": float(summary.pct_bks_hits),
        "train_gap": float(train_gap),
        "val_gap": float(val_gap),
        "expert_usage": dict(summary.expert_usage),
        "by_size": by_size,
        "baseline_makespans": baseline_makespans,
        "baseline_gaps": baseline_gaps,
        "baseline_makespan_diffs": baseline_makespan_diffs,
        "eval_elapsed_s": float(elapsed_s),
        "policy_dir": str(policy_dir),
        "spec_file": str(spec_file) if spec_file else None,
        "csv_file": str(csv_file),
    }

    summary_file = policy_dir / "eval_summary.json"
    summary_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
    record["summary_file"] = str(summary_file)

    # Append to chronological history.jsonl and re-render the live test convergence plot.
    history_file = test_root / "history.jsonl"
    with open(history_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")

    all_records: list[dict[str, Any]] = []
    for line in history_file.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            all_records.append(json.loads(line))
    all_records.sort(key=lambda r: int(r["policy_idx"]))

    display_name = BENCHMARK_DISPLAY_NAMES.get(benchmark_name.lower(), benchmark_name)
    plot_stem = _plot_stem_for_benchmark(benchmark_name)
    pdf_p, png_p = render_benchmark_convergence_plot(
        records=all_records,
        out_dir=plot_dir,
        stem=plot_stem,
        bks_makespan=mean_bks,
        baseline_makespans=baseline_makespans,
        benchmark_title=f"{display_name}, {summary.n_instances} inst.",
        run_stem=run_stem,
    )
    gap_stem = plot_stem.replace("_convergence", "_gap_convergence")
    gpdf_p, gpng_p = render_benchmark_gap_diff_plot(
        records=all_records,
        out_dir=plot_dir,
        stem=gap_stem,
        baseline_gaps=baseline_gaps,
        baseline_makespan_diffs=baseline_makespan_diffs,
        benchmark_title=f"{display_name}, {summary.n_instances} inst.",
        run_stem=run_stem,
    )
    record["plot_pdf"] = str(pdf_p)
    record["plot_png"] = str(png_p)
    record["gap_plot_pdf"] = str(gpdf_p)
    record["gap_plot_png"] = str(gpng_p)
    record["history_file"] = str(history_file)
    return record


class AsyncBenchmarkEvaluator:
    """Manages non-blocking background evaluation of accepted policies on a held-out benchmark."""

    def __init__(
        self,
        benchmark_name: str,
        run_dir: str | Path,
        plot_dir: str | Path,
        baseline_keys: list[str],
        data_root: str | Path = "./data",
        run_stem: str = "",
    ) -> None:
        key = benchmark_name.strip().lower()
        if key not in FAMILIES:
            raise ValueError(
                f"Unknown test benchmark {benchmark_name!r}. Available: {sorted(FAMILIES)}"
            )
        self.benchmark_name = key
        self.display_name = BENCHMARK_DISPLAY_NAMES.get(key, key)
        self.run_dir = Path(run_dir)
        self.plot_dir = Path(plot_dir)
        self.test_root_dir = self.run_dir / f"test_{self.benchmark_name}"
        self.test_root_dir.mkdir(parents=True, exist_ok=True)
        # Ensure clean history file for a fresh run.
        hist_path = self.test_root_dir / "history.jsonl"
        if hist_path.exists():
            hist_path.unlink()
        self.data_root = str(Path(data_root).resolve())
        self.baseline_keys = [b for b in baseline_keys if b in BASELINE_SPECS]
        self.run_stem = run_stem

        # Spawned single worker avoids PyTorch CUDA fork hazards and serializes plot/history writes.
        self._executor = ProcessPoolExecutor(
            max_workers=1,
            mp_context=mp.get_context("spawn"),
        )
        self._pending: list[tuple[int, int, Future[dict[str, Any]]]] = []
        self.completed: list[dict[str, Any]] = []
        self.errors: list[str] = []
        self.plot_paths: list[Path] = []
        self._closed = False

    def submit(
        self,
        *,
        policy_idx: int,
        ce_iter: int,
        policy_snapshot: dict[str, Any],
        model_type: str,
        model_kwargs: Optional[dict[str, Any]] = None,
        use_due_dates: bool = False,
        val_gap: float = 0.0,
        train_gap: float = 0.0,
    ) -> None:
        """Queue an accepted policy for immediate background evaluation (non-blocking)."""
        if self._closed:
            return
        # Ensure CPU/detached copy for safe cross-process pickling.
        if model_type == "moe":
            snap = copy.deepcopy(policy_snapshot)
        else:
            snap = {k: v.detach().cpu().clone() for k, v in policy_snapshot.items()}

        fut = self._executor.submit(
            _run_benchmark_eval_job,
            policy_idx=int(policy_idx),
            ce_iter=int(ce_iter),
            policy_snapshot=snap,
            model_type=str(model_type),
            model_kwargs=dict(model_kwargs or {}),
            use_due_dates=bool(use_due_dates),
            val_gap=float(val_gap),
            train_gap=float(train_gap),
            benchmark_name=self.benchmark_name,
            data_root=self.data_root,
            baseline_keys=list(self.baseline_keys),
            test_root_dir=str(self.test_root_dir),
            plot_dir=str(self.plot_dir),
            run_stem=self.run_stem,
        )
        self._pending.append((int(policy_idx), int(ce_iter), fut))

    def _consume_future(
        self,
        policy_idx: int,
        ce_iter: int,
        fut: Future[dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        try:
            rec = fut.result()
            self.completed.append(rec)
            self.completed.sort(key=lambda r: int(r["policy_idx"]))
            pdf_p = rec.get("plot_pdf")
            png_p = rec.get("plot_png")
            gpdf_p = rec.get("gap_plot_pdf")
            gpng_p = rec.get("gap_plot_png")
            paths: list[Path] = []
            for p_str in (pdf_p, png_p, gpdf_p, gpng_p):
                if p_str:
                    paths.append(Path(p_str))
            if paths:
                self.plot_paths = paths
            return rec
        except Exception as exc:
            self.errors.append(
                f"Background {self.benchmark_name} eval failed for Policy #{policy_idx} (CE {ce_iter}): {exc}"
            )
            return None

    def poll_completed(self) -> list[dict[str, Any]]:
        """Collect any finished background evaluations without blocking."""
        newly_done: list[dict[str, Any]] = []
        still_pending: list[tuple[int, int, Future[dict[str, Any]]]] = []
        for p_idx, ce_iter, fut in self._pending:
            if fut.done():
                rec = self._consume_future(p_idx, ce_iter, fut)
                if rec is not None:
                    newly_done.append(rec)
            else:
                still_pending.append((p_idx, ce_iter, fut))
        self._pending = still_pending
        return newly_done

    def wait_all(self) -> list[dict[str, Any]]:
        """Wait for all in-flight background evaluations to complete and shut down the worker."""
        newly_done: list[dict[str, Any]] = []
        for p_idx, ce_iter, fut in self._pending:
            rec = self._consume_future(p_idx, ce_iter, fut)
            if rec is not None:
                newly_done.append(rec)
        self._pending.clear()
        self.close(wait=True)
        return newly_done

    def close(self, wait: bool = True) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=wait)


# ---------------------------------------------------------------------------
# Asynchronous Validation Makespan Plotter (Separate Spawned Process)
# ---------------------------------------------------------------------------


def _render_val_makespan_plot_job(
    *,
    out_dir: str,
    val_opt_makespan: Optional[float],
    train_opt_makespan: Optional[float],
    baseline_makespans: dict[str, float],
    baseline_gaps: dict[str, float],
    title_suffix: str,
    run_stem: str,
    iterations: list[int],
    train_makespans: list[float],
    val_makespans: list[float],
    incumbent_val_makespans: list[float],
    train_gaps: list[float],
    val_gaps: list[float],
    incumbent_val_gaps: list[float],
    accepted_flags: list[bool],
    cex_provided_flags: Optional[list[bool]] = None,
    cex_refreshed_flags: Optional[list[bool]] = None,
) -> tuple[str, str, str, str]:
    """Top-level picklable worker rendering `makespan_convergence` & `gap_convergence` in a separate process."""
    plotter = ExperimentPlotter(
        out_dir=out_dir,
        val_opt_makespan=val_opt_makespan,
        train_opt_makespan=train_opt_makespan,
        baseline_makespans=baseline_makespans,
        baseline_gaps=baseline_gaps,
        title_suffix=title_suffix,
        run_stem=run_stem,
    )
    plotter.iterations = list(iterations)
    plotter.train_makespans = list(train_makespans)
    plotter.val_makespans = list(val_makespans)
    plotter.incumbent_val_makespans = list(incumbent_val_makespans)
    plotter.train_gaps = list(train_gaps)
    plotter.val_gaps = list(val_gaps)
    plotter.incumbent_val_gaps = list(incumbent_val_gaps)
    plotter.accepted_flags = list(accepted_flags)
    plotter.cex_provided_flags = list(cex_provided_flags) if cex_provided_flags is not None else [False] * len(iterations)
    plotter.cex_refreshed_flags = list(cex_refreshed_flags) if cex_refreshed_flags is not None else [False] * len(iterations)
    if incumbent_val_makespans:
        plotter._best_val_cmax = float(incumbent_val_makespans[-1])
    if incumbent_val_gaps:
        plotter._best_val_gap = float(incumbent_val_gaps[-1])
    pdf_p, png_p = plotter.render_makespan_plot()
    gpdf_p, gpng_p = plotter.render_gap_diff_plot()
    return str(pdf_p), str(png_p), str(gpdf_p), str(gpng_p)


class AsyncValPlotter:
    """Drop-in non-blocking wrapper around `ExperimentPlotter` that renders in a separate process."""

    def __init__(
        self,
        out_dir: str | Path,
        val_opt_makespan: Optional[float] = None,
        train_opt_makespan: Optional[float] = None,
        baseline_makespans: Optional[dict[str, float]] = None,
        baseline_gaps: Optional[dict[str, float]] = None,
        title_suffix: str = "",
        run_stem: str = "",
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.val_opt_makespan = val_opt_makespan
        self.train_opt_makespan = train_opt_makespan
        self.baseline_makespans = dict(baseline_makespans or {})
        self.baseline_gaps = dict(baseline_gaps or {})
        self.title_suffix = title_suffix
        self.run_stem = run_stem

        prefix = f"{run_stem}_" if run_stem else ""
        self.makespan_pdf_path: Path = self.out_dir / f"{prefix}makespan_convergence.pdf"
        self.makespan_png_path: Path = self.out_dir / f"{prefix}makespan_convergence.png"
        self.gap_pdf_path: Path = self.out_dir / f"{prefix}gap_convergence.pdf"
        self.gap_png_path: Path = self.out_dir / f"{prefix}gap_convergence.png"

        self.iterations: list[int] = []
        self.train_makespans: list[float] = []
        self.val_makespans: list[float] = []
        self.incumbent_val_makespans: list[float] = []
        self.train_gaps: list[float] = []
        self.val_gaps: list[float] = []
        self.incumbent_val_gaps: list[float] = []
        self.accepted_flags: list[bool] = []
        self.cex_provided_flags: list[bool] = []
        self.cex_refreshed_flags: list[bool] = []
        self._best_val_cmax: float = float("inf")
        self._best_val_gap: float = float("inf")

        self._executor = ProcessPoolExecutor(
            max_workers=1,
            mp_context=mp.get_context("spawn"),
        )
        self._pending: list[Future[tuple[str, str, str, str]]] = []
        self.errors: list[str] = []
        self._closed = False

    def record_iteration(
        self,
        ce_iter: int,
        train_makespan: float,
        val_makespan: float,
        train_gap: float,
        val_gap: float,
        accepted: bool,
        cex_provided: bool = False,
        cex_refreshed: bool = False,
    ) -> tuple[Path, Path]:
        """Record metrics and dispatch plot rendering asynchronously (non-blocking)."""
        self.iterations.append(int(ce_iter))
        self.train_makespans.append(float(train_makespan))
        self.val_makespans.append(float(val_makespan))
        self.train_gaps.append(float(train_gap))
        self.val_gaps.append(float(val_gap))
        self.accepted_flags.append(bool(accepted))
        self.cex_provided_flags.append(bool(cex_provided))
        self.cex_refreshed_flags.append(bool(cex_refreshed))
        if accepted or self._best_val_cmax == float("inf"):
            self._best_val_cmax = min(self._best_val_cmax, float(val_makespan))
            self._best_val_gap = min(self._best_val_gap, float(val_gap))
        self.incumbent_val_makespans.append(self._best_val_cmax)
        self.incumbent_val_gaps.append(self._best_val_gap)

        if not self._closed:
            # Prune already-finished futures so `_pending` stays tiny.
            still_running: list[Future[tuple[str, str, str, str]]] = []
            for fut in self._pending:
                if fut.done():
                    try:
                        fut.result()
                    except Exception as exc:
                        self.errors.append(f"Background val plot render failed: {exc}")
                else:
                    still_running.append(fut)
            self._pending = still_running

            fut = self._executor.submit(
                _render_val_makespan_plot_job,
                out_dir=str(self.out_dir),
                val_opt_makespan=self.val_opt_makespan,
                train_opt_makespan=self.train_opt_makespan,
                baseline_makespans=dict(self.baseline_makespans),
                baseline_gaps=dict(self.baseline_gaps),
                title_suffix=self.title_suffix,
                run_stem=self.run_stem,
                iterations=list(self.iterations),
                train_makespans=list(self.train_makespans),
                val_makespans=list(self.val_makespans),
                incumbent_val_makespans=list(self.incumbent_val_makespans),
                train_gaps=list(self.train_gaps),
                val_gaps=list(self.val_gaps),
                incumbent_val_gaps=list(self.incumbent_val_gaps),
                accepted_flags=list(self.accepted_flags),
                cex_provided_flags=list(self.cex_provided_flags),
                cex_refreshed_flags=list(self.cex_refreshed_flags),
            )
            self._pending.append(fut)

        return self.makespan_pdf_path, self.makespan_png_path

    def wait_all(self) -> list[Path]:
        """Wait for any in-flight plot renders to finish and shut down the worker process."""
        for fut in self._pending:
            try:
                fut.result()
            except Exception as exc:
                self.errors.append(f"Background val plot render failed: {exc}")
        self._pending.clear()
        self.close(wait=True)
        paths: list[Path] = []
        for p in (self.makespan_pdf_path, self.makespan_png_path, self.gap_pdf_path, self.gap_png_path):
            if p.is_file():
                paths.append(p)
        return paths

    def close(self, wait: bool = True) -> None:
        if not self._closed:
            self._closed = True
            self._executor.shutdown(wait=wait)
