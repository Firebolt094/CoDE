"""Standalone benchmark evaluation & ICASSP LaTeX/figure generator for trained CEGIS-Dispatch policies.

Examples:
    # Evaluate a run folder on ALL standard datasets (synthetic val + 8 classic/standard families):
    .venv/bin/python evaluate.py --policy ./results/10_10_train_0/ollama_run_1 --datasets all

    # Evaluate on ONE dataset:
    .venv/bin/python evaluate.py --policy ./results/10_10_train_0/ollama_run_1/best_moe_spec.json --datasets ta

    # Evaluate on a custom LIST of datasets + compare against another policy:
    .venv/bin/python evaluate.py \\
        --policy ./results/10_10_train_0/ollama_z3 \\
        --compare ./results/10_10_train_0/ollama_noz3 \\
        --datasets 10_10_val_0 15_15_val_0 ft la orb ta dmu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

import numpy as np

from utils.benchmark import list_available_datasets
from utils.eval_utils import (
    BASELINE_SPECS,
    DatasetEvalSummary,
    InstanceEvalRow,
    LoadedPolicy,
    build_baseline_scorer,
    evaluate_scorer_on_dataset,
    load_policy_for_eval,
    resolve_datasets,
    write_benchmark_makespan_diff_tex,
    write_benchmark_summary_tex,
    write_eval_csv,
    write_eval_markdown,
    write_policy_spec_tex,
    write_size_generalization_tex,
)
from utils.plotting import (
    plot_benchmark_gap_bars,
    plot_benchmark_makespan_diff_bars,
    plot_gap_ecdf,
    plot_makespan_parity,
    plot_moe_routing_map,
    plot_size_generalization,
)


def run_evaluation(
    policy_path: str | Path,
    datasets: list[str],
    data_root: str | Path = "./data",
    out_dir: Optional[str | Path] = None,
    policy_label: Optional[str] = None,
    compare_policies: Optional[list[str | Path]] = None,
    compare_labels: Optional[list[str]] = None,
    baselines: Optional[list[str]] = None,
    device: str = "auto",
    use_due_dates: Optional[bool] = None,
    max_ops: Optional[int] = None,
    include_large: bool = False,
    verify_hashes: bool = True,
    no_plots: bool = False,
) -> dict[str, Any]:
    """Load policy (and optional comparison policies/baselines), evaluate on `datasets`, and save artifacts."""
    primary: LoadedPolicy = load_policy_for_eval(
        policy_path,
        device=device,
        label=policy_label or "CEGIS-MoE",
        use_due_dates=use_due_dates,
    )

    extra_policies: list[LoadedPolicy] = []
    for idx, cpath in enumerate(compare_policies or []):
        clabel = (
            compare_labels[idx]
            if (compare_labels and idx < len(compare_labels))
            else None
        )
        lp = load_policy_for_eval(cpath, device=device, label=clabel, use_due_dates=use_due_dates)
        if lp.label == primary.label:
            lp.label = f"{lp.label}_{idx + 2}"
        extra_policies.append(lp)

    baseline_names = ["spt", "mwkr", "mopnr"] if baselines is None else [b.strip().lower() for b in baselines if b.strip()]
    baseline_scorers = [build_baseline_scorer(b, device=device) for b in baseline_names]

    dataset_map = resolve_datasets(
        dataset_args=datasets,
        data_root=data_root,
        max_ops=max_ops,
        include_large=include_large,
        verify_hashes=verify_hashes,
    )
    if not dataset_map:
        raise ValueError("No datasets/instances remained after dataset resolution and --max-ops filtering.")

    eval_dir = Path(out_dir) if out_dir is not None else (primary.result_dir / "eval")
    tables_dir = eval_dir / "tables"
    plots_dir = eval_dir / "plots"
    eval_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    if not no_plots:
        plots_dir.mkdir(parents=True, exist_ok=True)

    # Order columns: baselines first, then comparison policies, then primary policy (Ours) last or highlighted.
    # For paper tables & bar charts, listing baselines -> compare -> primary makes the rightmost column Ours!
    method_order: list[str] = (
        [b.label for b in baseline_scorers]
        + [p.label for p in extra_policies]
        + [primary.label]
    )

    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]] = {}
    all_rows: list[InstanceEvalRow] = []
    primary_rows: list[InstanceEvalRow] = []
    expert_usage_by_ds: dict[str, dict[str, float]] = {}
    observed_C_chunks: list[np.ndarray] = []

    print(
        f"[EVAL] Policy: {primary.label} ({primary.source_path}) | "
        f"device={primary.scorer.device} | use_due_dates={primary.use_due_dates}"
    )
    print(
        f"[EVAL] Datasets ({len(dataset_map)}): "
        + ", ".join(f"{k}({len(v)})" for k, v in dataset_map.items())
    )
    print(f"[EVAL] Output directory: {eval_dir}\n")

    for ds_name, instances in dataset_map.items():
        ds_summaries: dict[str, DatasetEvalSummary] = {}

        # 1. Classic dispatching baselines.
        for b_scorer in baseline_scorers:
            s_b, _ = evaluate_scorer_on_dataset(
                scorer=b_scorer,
                method_label=b_scorer.label,
                dataset_name=ds_name,
                instances=instances,
                device=device,
                use_due_dates=False,
            )
            ds_summaries[b_scorer.label] = s_b
            all_rows.extend(s_b.rows)

        # 2. Optional comparison policies.
        for cp in extra_policies:
            s_cp, _ = evaluate_scorer_on_dataset(
                scorer=cp.scorer,
                method_label=cp.label,
                dataset_name=ds_name,
                instances=instances,
                device=device,
                use_due_dates=cp.use_due_dates,
            )
            ds_summaries[cp.label] = s_cp
            all_rows.extend(s_cp.rows)

        # 3. Primary policy.
        s_p, obs_C = evaluate_scorer_on_dataset(
            scorer=primary.scorer,
            method_label=primary.label,
            dataset_name=ds_name,
            instances=instances,
            device=device,
            use_due_dates=primary.use_due_dates,
        )
        ds_summaries[primary.label] = s_p
        all_rows.extend(s_p.rows)
        primary_rows.extend(s_p.rows)
        if s_p.expert_usage:
            expert_usage_by_ds[ds_name] = s_p.expert_usage
        if obs_C is not None and len(obs_C) > 0:
            observed_C_chunks.append(obs_C)

        summaries_by_ds[ds_name] = ds_summaries

        # Console per-dataset summary line.
        b_txt = " | ".join(
            f"{m}={ds_summaries[m].mean_gap_ub * 100.0:.2f}%"
            for m in method_order
        )
        print(
            f"  {ds_name:<14} (N={s_p.n_instances:>3}) | {b_txt} | "
            f"BKS={s_p.n_bks_hits}/{s_p.n_instances} | {s_p.mean_runtime_ms:.2f} ms/inst"
        )

    # Save CSV + LaTeX tables.
    csv_path = write_eval_csv(all_rows, eval_dir / "eval_per_instance.csv")
    table_paths: list[Path] = [
        write_benchmark_summary_tex(
            summaries_by_ds, method_order, primary.label, tables_dir / "table_benchmark_summary.tex"
        ),
        write_benchmark_makespan_diff_tex(
            summaries_by_ds, method_order, primary.label, tables_dir / "table_benchmark_makespan_diff.tex"
        ),
        write_size_generalization_tex(
            all_rows, method_order, primary.label, tables_dir / "table_size_generalization.tex"
        ),
    ]
    if primary.spec is not None:
        table_paths.append(write_policy_spec_tex(primary.spec, tables_dir / "table_policy_spec.tex"))

    # Save ICASSP publication-grade figures (PDF + 300-DPI PNG).
    plot_paths: list[Path] = []
    if not no_plots:
        plot_paths.extend(
            plot_benchmark_gap_bars(summaries_by_ds, method_order, primary.label, plots_dir)
        )
        plot_paths.extend(
            plot_benchmark_makespan_diff_bars(summaries_by_ds, method_order, primary.label, plots_dir)
        )
        plot_paths.extend(
            plot_gap_ecdf(all_rows, method_order, primary.label, plots_dir)
        )
        plot_paths.extend(
            plot_makespan_parity(primary_rows, primary.label, plots_dir)
        )
        if len({(r.J, r.M) for r in primary_rows}) >= 2:
            plot_paths.extend(
                plot_size_generalization(all_rows, method_order, primary.label, plots_dir)
            )
        if primary.scorer.is_spec_driven and expert_usage_by_ds:
            obs_C_all = np.concatenate(observed_C_chunks, axis=0) if observed_C_chunks else None
            plot_paths.extend(
                plot_moe_routing_map(primary.scorer.model, expert_usage_by_ds, obs_C_all, plots_dir)
            )

    md_path = write_eval_markdown(
        policy=primary,
        summaries_by_ds=summaries_by_ds,
        method_order=method_order,
        table_paths=table_paths,
        plot_paths=plot_paths,
        out_path=eval_dir / "eval_report.md",
    )

    overall_primary_gap = float(np.mean([r.gap_ub for r in primary_rows])) if primary_rows else 0.0
    overall_primary_diff = float(np.mean([r.makespan_diff for r in primary_rows])) if primary_rows else 0.0
    overall_bks_hits = sum(1 for r in primary_rows if r.is_bks)

    json_payload: dict[str, Any] = {
        "policy": {
            "label": primary.label,
            "source_path": str(primary.source_path),
            "model_type": primary.scorer.model_type,
            "num_parameters": primary.scorer.num_parameters,
            "use_due_dates": primary.use_due_dates,
        },
        "methods": method_order,
        "overall": {
            "n_instances": len(primary_rows),
            "mean_gap_ub": overall_primary_gap,
            "mean_gap_ub_pct": overall_primary_gap * 100.0,
            "mean_makespan_diff": overall_primary_diff,
            "n_bks_hits": overall_bks_hits,
            "pct_bks_hits": (overall_bks_hits / len(primary_rows)) if primary_rows else 0.0,
        },
        "datasets": {
            ds_name: {
                m: s.to_summary_dict()
                for m, s in m_map.items()
            }
            for ds_name, m_map in summaries_by_ds.items()
        },
        "artifacts": {
            "eval_dir": str(eval_dir),
            "csv": str(csv_path),
            "markdown_report": str(md_path),
            "tables": [str(p) for p in table_paths],
            "plots": [str(p) for p in plot_paths],
        },
    }
    json_path = eval_dir / "eval_results.json"
    json_path.write_text(json.dumps(json_payload, indent=2), encoding="utf-8")

    print(
        f"\n[EVAL] Overall {primary.label}: mean gap = {overall_primary_gap * 100.0:.2f}% "
        f"| BKS hits = {overall_bks_hits}/{len(primary_rows)}"
    )
    print(f"[EVAL] Saved JSON/CSV/Report: {json_path}, {csv_path}, {md_path}")
    print(f"[EVAL] Saved {len(table_paths)} LaTeX table(s) in {tables_dir}")
    if plot_paths:
        print(f"[EVAL] Saved {len(plot_paths) // 2} figure(s) (PDF+PNG) in {plots_dir}")
    return json_payload


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained CEGIS-Dispatch policy across JSSP datasets and generate ICASSP LaTeX tables & figures."
    )
    parser.add_argument(
        "--policy",
        required=False,
        help="Path to a run directory (e.g. ./results/.../run_1), a MoE .json spec, or a .pt Scorer checkpoint.",
    )
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all"],
        help=(
            "One or more dataset names, size-filtered names (e.g. ta_15x15), paths, or presets "
            "('all', 'classic', 'benchmarks', 'synthetic', 'synthetic_all'). Default: all."
        ),
    )
    parser.add_argument(
        "--data-root",
        default="./data",
        help="Root directory containing synthetic splits, instances/, and solutions/ (default: ./data).",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for evaluation artifacts (default: <policy_result_dir>/eval).",
    )
    parser.add_argument(
        "--label",
        default=None,
        help="Display label for the evaluated policy in tables & figures (default: 'CEGIS-MoE').",
    )
    parser.add_argument(
        "--compare",
        nargs="*",
        default=None,
        help="Optional additional trained policy paths (dirs, .json, or .pt) to compare alongside --policy.",
    )
    parser.add_argument(
        "--compare-labels",
        nargs="*",
        default=None,
        help="Optional display labels matching --compare.",
    )
    parser.add_argument(
        "--baselines",
        nargs="*",
        default=["spt", "mwkr", "mopnr"],
        choices=sorted(BASELINE_SPECS.keys()),
        help="Classic JSSP dispatching baselines to include (default: spt mwkr mopnr; pass --baselines with no args to skip).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: 'auto', 'cpu', or 'cuda' (default: auto).",
    )
    due_group = parser.add_mutually_exclusive_group()
    due_group.add_argument(
        "--use-due-dates",
        dest="use_due_dates",
        action="store_true",
        help="Force due-date features on during evaluation.",
    )
    due_group.add_argument(
        "--no-due-dates",
        dest="use_due_dates",
        action="store_false",
        help="Force pure makespan mode (no due-date features) during evaluation.",
    )
    parser.set_defaults(use_due_dates=None)

    parser.add_argument(
        "--max-ops",
        type=int,
        default=None,
        help="Optional maximum J*M operation count per instance (useful when evaluating `tai`).",
    )
    parser.add_argument(
        "--include-large",
        action="store_true",
        help="Include ultra-large `tai` (DacolTeppan2022/standard, up to 1000x1000) in `all` / `benchmarks`.",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip sha256 verification when loading synthetic splits.",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PDF/PNG plots (still writes JSON, CSV, Markdown, and LaTeX tables).",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="List all discoverable datasets under --data-root and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    if args.list_datasets:
        avail = list_available_datasets(args.data_root)
        print("Discoverable datasets under", args.data_root)
        print("  Synthetic splits: ", ", ".join(avail["synthetic"]) or "(none)")
        print("  Standard families:", ", ".join(avail["benchmarks"]) or "(none)")
        print("  Large families:   ", ", ".join(avail["large_benchmarks"]) or "(none)")
        print("  Presets:          all, classic, benchmarks, synthetic, synthetic_all")
        return

    if not args.policy:
        raise SystemExit("error: --policy is required unless --list-datasets is set.")

    run_evaluation(
        policy_path=args.policy,
        datasets=args.datasets,
        data_root=args.data_root,
        out_dir=args.out_dir,
        policy_label=args.label,
        compare_policies=args.compare,
        compare_labels=args.compare_labels,
        baselines=args.baselines,
        device=args.device,
        use_due_dates=args.use_due_dates,
        max_ops=args.max_ops,
        include_large=args.include_large,
        verify_hashes=not args.no_verify_hashes,
        no_plots=args.no_plots,
    )


if __name__ == "__main__":
    main()
