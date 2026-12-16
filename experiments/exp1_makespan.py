"""Experiment 1: Minimize Makespan on Taillard (80) and DMU (80) Benchmarks.

Evaluates:
- Multi-seed CEGIS-MoE (`Ours (Mean ± Std)` + `Ours (Best)` across seeds)
- Classic PDRs (`SPT`, `MWKR`, `MOPNR`, `FIFO`) in `GTSim`
- Classical constructive heuristic `INSA` (parallel CPU, cached to JSON)
- Exact solver `CP-SAT` (cached `data/solutions/results_cpsat_9_15_6755.json`)
- Merges published literature numbers (`GP`, `L2D`, `SeEvo`) into publication LaTeX tables
- Generates Dolan–Moré performance profiles over all per-instance evaluated methods only

Usage:
    .venv/bin/python experiments/exp1_makespan.py
    .venv/bin/python experiments/exp1_makespan.py --policies results/final/multiseed_makespan/seed_*
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from baselines.insa import solve_insa_batch
from experiments.common import (
    ADDITIONAL_BASELINE_RESULTS_DIR,
    BASELINE_RESULTS_DIR,
    DEFAULT_OUR_NAME,
    PUBLISHED_DMU,
    PUBLISHED_TA,
    RESULTS_FINAL_DIR,
    eval_scorer_instances,
    group_metrics_by_size,
    load_cached_cpsat_solutions,
    load_external_baseline_results,
    plot_performance_profile,
    plot_performance_profile_combined,
    sort_size_keys,
    write_figure_caption,
)
from utils.benchmark import load_family
from utils.eval_utils import build_baseline_scorer, load_policy_for_eval


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Experiment 1: Makespan benchmark evaluation (Taillard & DMU).")
    p.add_argument(
        "--policies",
        nargs="*",
        default=None,
        help="One or more CEGIS-MoE policy dirs or .json/.pt files (default: results/final/multiseed_makespan/seed_*).",
    )
    p.add_argument("--out-dir", default=str(RESULTS_FINAL_DIR / "exp1_makespan"), help="Output directory.")
    p.add_argument("--data-root", default=str(REPO_ROOT / "data"), help="Benchmark data root.")
    p.add_argument("--baseline-dir", default=str(BASELINE_RESULTS_DIR), help="Directory of external per-instance baseline JSONs.")
    p.add_argument(
        "--additional-baseline-dir",
        default=str(ADDITIONAL_BASELINE_RESULTS_DIR),
        help="Optional directory of additional per-instance baseline JSONs (e.g., GPHH Nguyen).",
    )
    p.add_argument(
        "--keep-both-gphh",
        action="store_true",
        help="If set, plot both the earlier GPHH and `GPHH (Nguyen)` separately instead of using Nguyen GPHH as `GPHH`.",
    )
    p.add_argument(
        "--our-name",
        default=DEFAULT_OUR_NAME,
        help=f"Display label for our method in plots and captions (default: {DEFAULT_OUR_NAME!r}).",
    )
    p.add_argument("--device", default="auto", help="Device for GTSim ('auto', 'cuda', 'cpu').")
    p.add_argument("--insa-workers", type=int, default=16, help="CPU workers for parallel INSA evaluation (default: 16).")
    p.add_argument("--skip-insa", action="store_true", help="Skip running INSA heuristic.")
    p.add_argument("--skip-cpsat", action="store_true", help="Skip CP-SAT column / curve.")
    p.add_argument("--force-insa", action="store_true", help="Recompute INSA even if cache exists.")
    p.add_argument(
        "--smooth",
        type=float,
        default=2.0,
        help="Monotone Gaussian smoothing strength for performance profiles (0 = exact step ECDF; default: 2.0).",
    )
    p.add_argument(
        "--exclude-methods",
        nargs="*",
        default=["FIFO"],
        help="Method labels to omit from performance profile plots (default: FIFO; pass empty `--exclude-methods` to plot all).",
    )
    p.add_argument(
        "--legend-ncol",
        type=int,
        default=5,
        help="Legend columns for individual & vertical combined performance profiles (default: 5).",
    )
    return p.parse_args(argv)


def _discover_policies(explicit: Optional[list[str]]) -> list[Path]:
    if explicit:
        paths = [Path(x) for x in explicit if Path(x).exists()]
        if not paths:
            raise FileNotFoundError(f"None of the supplied --policies exist: {explicit}")
        return paths

    ms_root = RESULTS_FINAL_DIR / "multiseed_makespan"
    if ms_root.is_dir():
        seeds = sorted(
            d for d in ms_root.glob("seed_*") if d.is_dir() and (d / "best_moe_spec.json").is_file()
        )
        if seeds:
            return seeds

    raise FileNotFoundError(
        "No finished multi-seed policies found under results/final/multiseed_makespan/seed_*. "
        "Run `experiments/run_multiseed.py` first or pass `--policies <dir_or_spec>` explicitly."
    )


def _eval_or_load_insa(
    bmk: str,
    instances: list[dict[str, Any]],
    cache_path: Path,
    workers: int,
    force: bool = False,
) -> dict[str, dict[str, Any]]:
    cache: dict[str, Any] = {}
    if cache_path.is_file() and not force:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if bmk in cache and len(cache[bmk]) == len(instances):
            print(f"  [INSA] Loaded cached {bmk} results ({len(instances)} inst) from {cache_path}")
            return cache[bmk]

    print(f"  [INSA] Running parallel INSA on {bmk} ({len(instances)} inst, workers={workers})...")
    raw_rows = solve_insa_batch(instances, max_workers=workers)
    per_inst: dict[str, dict[str, Any]] = {}
    for inst, row in zip(instances, raw_rows):
        name = str(inst["name"])
        cmax = float(row["makespan"])
        bks = float(inst["upper_bound"]) if inst.get("upper_bound") is not None else None
        gap_pct = ((cmax - bks) / max(bks, 1.0) * 100.0) if bks is not None else None
        pt = inst["processing_times"]
        per_inst[name] = {
            "name": name,
            "size": f"{int(pt.shape[-2])}x{int(pt.shape[-1])}",
            "makespan": cmax,
            "bks": bks,
            "gap_pct": gap_pct,
            "runtime_ms": float(row["runtime_ms"]),
        }
    cache[bmk] = per_inst
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
    return per_inst


def _eval_cached_cpsat(
    instances: list[dict[str, Any]],
    cpsat_map: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    per_inst: dict[str, dict[str, Any]] = {}
    for inst in instances:
        name = str(inst["name"])
        entry = cpsat_map.get(name)
        if not entry or entry.get("makespan") is None:
            continue
        cmax = float(entry["makespan"])
        bks = float(inst["upper_bound"]) if inst.get("upper_bound") is not None else None
        gap_pct = ((cmax - bks) / max(bks, 1.0) * 100.0) if bks is not None else None
        pt = inst["processing_times"]
        per_inst[name] = {
            "name": name,
            "size": f"{int(pt.shape[-2])}x{int(pt.shape[-1])}",
            "makespan": cmax,
            "bks": bks,
            "gap_pct": gap_pct,
            "runtime_ms": float(entry["runtime_s"]) * 1000.0 if entry.get("runtime_s") is not None else None,
        }
    return per_inst


def _format_cell(cmax: Optional[float], gap: Optional[float], bold: bool = False) -> str:
    if cmax is None or gap is None or not (math.isfinite(cmax) and math.isfinite(gap)):
        return "--"
    txt = f"{cmax:.1f} ({gap:.1f})"
    return f"\\textbf{{{txt}}}" if bold else txt


def _build_latex_table(
    bmk: str,
    sizes: list[str],
    published: dict[str, dict[str, tuple[float, float]]],
    eval_grouped: dict[str, dict[str, dict[str, float]]],
    ours_seed_groups: list[dict[str, dict[str, float]]],
    ours_best_grouped: dict[str, dict[str, float]],
    include_insa: bool,
    include_cpsat: bool,
    n_seeds: int,
) -> str:
    """Build publication-ready LaTeX table matching `experiments-to-do.md` format."""
    if bmk == "ta":
        pdr_cols = ["SPT", "MWKR", "MOPNR", "FIFO"]
        label = "tab:taillard"
        bmk_title = "Taillard's benchmark (80 instances)"
    else:
        pdr_cols = ["MWKR", "MOPNR", "FIFO", "SPT"]
        label = "tab:dmu"
        bmk_title = "the DMU benchmark (80 instances)"

    cols: list[str] = list(pdr_cols)
    if include_insa and "INSA" in eval_grouped:
        cols.append("INSA")
    # Prefer directly evaluated per-instance baselines (from results/baseline_results/) over literature fallbacks.
    ext_order = ["GPHH", "GPHH (Nguyen)", "EoH", "ReEvo", "L2D", "SeEvo", "Self-Labeling"]
    lit_cols_used: list[str] = []
    for name in ext_order:
        if name in eval_grouped:
            cols.append(name)
        elif name == "GPHH" and "GP" in next(iter(published.values()), {}):
            cols.append("GP")
            lit_cols_used.append("GP")
        elif name in ("L2D", "SeEvo") and name in next(iter(published.values()), {}):
            cols.append(name)
            lit_cols_used.append(name)
    if n_seeds > 1:
        cols.append("Ours (Mean)")
    cols.append("Ours (Best)" if n_seeds > 1 else "Ours")
    if include_cpsat and "CP-SAT" in eval_grouped:
        cols.append("CP-SAT")

    col_spec = "l" + "c" * len(cols)
    header = " & ".join(["Size"] + cols) + " \\\\"

    lines: list[str] = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{3.5pt}",
        "\\renewcommand{\\arraystretch}{1.05}",
        "\\resizebox{\\textwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        header,
        "\\midrule",
    ]

    all_rows = sizes + ["Overall"]
    for row_idx, sz in enumerate(all_rows):
        if sz == "Overall":
            lines.append("\\midrule")
        # Gather (cmax, gap) per column to determine best non-exact heuristic for bolding.
        row_vals: dict[str, tuple[Optional[float], Optional[float]]] = {}
        for c in cols:
            if c in lit_cols_used:
                if sz == "Overall":
                    cmaxs = [published[s][c][0] for s in sizes if s in published and c in published[s]]
                    gaps = [published[s][c][1] for s in sizes if s in published and c in published[s]]
                    row_vals[c] = (float(np.mean(cmaxs)), float(np.mean(gaps))) if gaps else (None, None)
                else:
                    row_vals[c] = published.get(sz, {}).get(c, (None, None))
            elif c == "Ours (Mean)":
                cmaxs = [sg[sz]["mean"] for sg in ours_seed_groups if sz in sg]
                gaps = [sg[sz]["gap_pct"] for sg in ours_seed_groups if sz in sg]
                row_vals[c] = (float(np.mean(cmaxs)), float(np.mean(gaps))) if gaps else (None, None)
            elif c in ("Ours (Best)", "Ours"):
                g = ours_best_grouped.get(sz)
                row_vals[c] = (g["mean"], g["gap_pct"]) if g else (None, None)
            else:
                g = eval_grouped.get(c, {}).get(sz)
                row_vals[c] = (g["mean"], g["gap_pct"]) if g else (None, None)

        non_exact_gaps = [
            row_vals[c][1]
            for c in cols
            if c != "CP-SAT" and row_vals[c][1] is not None and math.isfinite(row_vals[c][1])
        ]
        best_gap = min(non_exact_gaps) if non_exact_gaps else None

        sz_lbl = "\\textbf{Overall}" if sz == "Overall" else f"${sz.replace('x', '\\times ')}$"
        cells = [sz_lbl]
        for c in cols:
            cm, gp = row_vals[c]
            is_best = (
                c != "CP-SAT"
                and best_gap is not None
                and gp is not None
                and abs(gp - best_gap) <= 0.05
            )
            if c == "Ours (Mean)" and n_seeds > 1:
                gaps_list = [sg[sz]["gap_pct"] for sg in ours_seed_groups if sz in sg]
                std_g = float(np.std(gaps_list)) if gaps_list else 0.0
                txt = f"{cm:.1f} ({gp:.1f}$\\pm${std_g:.1f})" if cm is not None and gp is not None else "--"
                cells.append(f"\\textbf{{{txt}}}" if is_best else txt)
            else:
                cells.append(_format_cell(cm, gp, bold=is_best))
        lines.append(" & ".join(cells) + " \\\\")

    seed_note = (
        f"Our method is reported across {n_seeds} independent synthesis seeds (Mean $\\pm$ Std and Best Seed)"
        if n_seeds > 1
        else "Our method is reported from our synthesized CEGIS-MoE policy"
    )
    eval_ext_names = [c for c in ("GPHH", "GPHH (Nguyen)", "EoH", "ReEvo", "L2D", "Self-Labeling") if c in cols and c not in lit_cols_used]
    ext_note = (
        f" {', '.join(eval_ext_names)} are evaluated per-instance on the exact same benchmark instances and BKS table;"
        if eval_ext_names
        else ""
    )
    lit_note = (
        f" {', '.join(lit_cols_used)} {'is' if len(lit_cols_used) == 1 else 'are'} imported from \\citet{{huang2024seevo}}."
        if lit_cols_used
        else ""
    )
    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}%",
            "}",
            f"\\caption{{Makespan results on {bmk_title}. Each entry reports mean makespan and percentage gap to best-known solution (BKS) in parentheses (lower is better; best non-exact heuristic in bold). "
            f"SPT, MWKR, MOPNR, FIFO, INSA, and Ours are evaluated inside identical active-schedule / disjunctive-graph evaluators;{ext_note}{lit_note} "
            f"{seed_note}, synthesized solely on 48 mixed synthetic $6\\times 6$--$15\\times 10$ instances (zero-shot size transfer on every row).}}",
            f"\\label{{{label}}}",
            "\\end{table*}",
        ]
    )
    return "\n".join(lines) + "\n"


def run_exp1(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(args.data_root)

    policy_paths = _discover_policies(args.policies)
    loaded_policies = [load_policy_for_eval(p, device=args.device) for p in policy_paths]
    print(f"[EXP 1] Loaded {len(loaded_policies)} CEGIS-MoE policy(ies): {[lp.label for lp in loaded_policies]}")

    cpsat_map = {} if args.skip_cpsat else load_cached_cpsat_solutions(data_root)
    insa_cache_path = out_dir / "insa_cache.json"

    all_results: dict[str, Any] = {"policies": [str(p) for p in policy_paths], "benchmarks": {}}
    combined_panels: list[dict[str, Any]] = []
    combined_summaries: list[str] = []

    for bmk, published in (("ta", PUBLISHED_TA), ("dmu", PUBLISHED_DMU)):
        print(f"\n[EXP 1] Evaluating benchmark: {bmk.upper()}...")
        instances = load_family(bmk, root=data_root)
        sizes = sort_size_keys(list({f"{int(i['processing_times'].shape[-2])}x{int(i['processing_times'].shape[-1])}" for i in instances}))

        eval_per_inst: dict[str, dict[str, dict[str, Any]]] = {}
        eval_grouped: dict[str, dict[str, dict[str, float]]] = {}

        # 1. Classic PDRs in GTSim.
        for rule_key in ("spt", "mwkr", "mopnr", "fifo"):
            bl = build_baseline_scorer(rule_key, device=args.device)
            res = eval_scorer_instances(bl, instances, device=args.device, include_due_dates=False)
            eval_per_inst[bl.label] = res["per_instance"]
            eval_grouped[bl.label] = group_metrics_by_size(res["per_instance"], "makespan", "gap_pct")
            print(f"  {bl.label:8s}: gap={res['mean_gap_pct']:.2f}% (Cmax={res['mean_makespan']:.1f})")

        # 2. INSA constructive heuristic (parallel CPU).
        if not args.skip_insa:
            insa_pi = _eval_or_load_insa(bmk, instances, insa_cache_path, workers=args.insa_workers, force=args.force_insa)
            eval_per_inst["INSA"] = insa_pi
            eval_grouped["INSA"] = group_metrics_by_size(insa_pi, "makespan", "gap_pct")
            print(f"  {'INSA':8s}: gap={eval_grouped['INSA']['Overall']['gap_pct']:.2f}% (Cmax={eval_grouped['INSA']['Overall']['mean']:.1f})")

        # 3. Cached CP-SAT exact solver.
        if not args.skip_cpsat and cpsat_map:
            cpsat_pi = _eval_cached_cpsat(instances, cpsat_map)
            if len(cpsat_pi) == len(instances):
                eval_per_inst["CP-SAT"] = cpsat_pi
                eval_grouped["CP-SAT"] = group_metrics_by_size(cpsat_pi, "makespan", "gap_pct")
                print(f"  {'CP-SAT':8s}: gap={eval_grouped['CP-SAT']['Overall']['gap_pct']:.2f}% (Cmax={eval_grouped['CP-SAT']['Overall']['mean']:.1f})")

        # 3b. External per-instance baselines (e.g., GPHH, EoH, ReEvo, L2D, Self-Labeling).
        ext_baselines = load_external_baseline_results(args.baseline_dir, bmk, instances, objective="makespan")
        if args.additional_baseline_dir:
            add_baselines = load_external_baseline_results(args.additional_baseline_dir, bmk, instances, objective="makespan")
            ext_baselines.update(add_baselines)
        if not args.keep_both_gphh and "GPHH (Nguyen)" in ext_baselines:
            ext_baselines["GPHH"] = ext_baselines.pop("GPHH (Nguyen)")
        for b_name, b_pi in ext_baselines.items():
            eval_per_inst[b_name] = b_pi
            eval_grouped[b_name] = group_metrics_by_size(b_pi, "makespan", "gap_pct")
            print(f"  {b_name:14s}: gap={eval_grouped[b_name]['Overall']['gap_pct']:.2f}% (Cmax={eval_grouped[b_name]['Overall']['mean']:.1f})")

        # 4. CEGIS-MoE seeds.
        seed_evals: list[dict[str, Any]] = []
        seed_groups: list[dict[str, dict[str, float]]] = []
        for lp in loaded_policies:
            res = eval_scorer_instances(lp.scorer, instances, device=args.device, include_due_dates=lp.use_due_dates)
            grp = group_metrics_by_size(res["per_instance"], "makespan", "gap_pct")
            seed_evals.append({"label": lp.label, "path": str(lp.source_path), "eval": res, "grouped": grp})
            seed_groups.append(grp)
            print(f"  Ours[{lp.label}]: gap={res['mean_gap_pct']:.2f}% (Cmax={res['mean_makespan']:.1f})")

        best_seed = min(seed_evals, key=lambda r: r["eval"]["mean_gap_pct"])
        ours_best_pi = best_seed["eval"]["per_instance"]
        ours_best_grp = best_seed["grouped"]

        # 5. Dolan–Moré performance profile (per-instance evaluated methods, respecting --exclude-methods).
        our_lbl = str(args.our_name).strip() or DEFAULT_OUR_NAME
        excl_set = {m.strip().lower() for m in (args.exclude_methods or []) if m.strip()}
        prof_dict: dict[str, dict[str, float]] = {}
        if our_lbl.lower() not in excl_set and "ours" not in excl_set:
            prof_dict[our_lbl] = {k: v["makespan"] for k, v in ours_best_pi.items()}
        profile_order = (
            "Self-Labeling",
            "GPHH",
            "GPHH (Nguyen)",
            "EoH",
            "ReEvo",
            "L2D",
            "INSA",
            "MWKR",
            "MOPNR",
            "FIFO",
            "SPT",
            "CP-SAT",
        )
        excluded_present: list[str] = []
        for lbl in profile_order:
            if lbl in eval_per_inst:
                if lbl.lower() in excl_set:
                    excluded_present.append(lbl)
                    continue
                prof_dict[lbl] = {k: v["makespan"] for k, v in eval_per_inst[lbl].items()}

        pdf_p, png_p = plot_performance_profile(
            prof_dict,
            out_base=out_dir / f"perf_profile_{bmk}",
            title=f"Dolan–Moré Performance Profile ({'Taillard' if bmk == 'ta' else 'DMU'}, 80 Instances)",
            tau_max=1.75 if bmk == "ta" else 1.85,
            smooth=float(args.smooth),
            our_name=our_lbl,
            legend_ncol=int(args.legend_ncol),
        )
        combined_panels.append(
            {
                "title": f"({'a' if bmk == 'ta' else 'b'}) {'Taillard' if bmk == 'ta' else 'DMU'} (80 Instances)",
                "method_values": prof_dict,
                "tau_max": 1.75 if bmk == "ta" else 1.85,
            }
        )
        bmk_full = "Taillard (ta, 80 instances, 15x15 to 100x20)" if bmk == "ta" else "Demirkol-Mehta-Uzsoy (dmu, 80 instances, 20x15 to 50x20)"
        ours_ov = ours_best_grp["Overall"]
        seed_gaps = [s["eval"]["mean_gap_pct"] for s in seed_evals]
        pdr_summary = ", ".join(
            f"{m}: {eval_grouped[m]['Overall']['gap_pct']:.2f}% (C_max={eval_grouped[m]['Overall']['mean']:.1f})"
            for m in profile_order
            if m in eval_grouped
        )
        ext_plotted = [m for m in ("Self-Labeling", "GPHH", "GPHH (Nguyen)", "EoH", "ReEvo", "L2D") if m in prof_dict]
        pdr_plotted = [m for m in ("MWKR", "MOPNR", "FIFO", "SPT") if m in prof_dict]
        ext_cap_clause = f"learned/LLM baselines ({', '.join(ext_plotted)}); " if ext_plotted else ""
        omit_parts: list[str] = []
        if excluded_present:
            omit_parts.append(f"{', '.join(excluded_present)} omitted from the plot for visual clarity")
        omit_parts.append("literature-only SeEvo omitted because only group-level means are published")
        omit_clause = "; ".join(omit_parts) + " (all included in the accompanying table)"
        smooth_clause = (
            f" Curves are lightly smoothed with a monotone-preserving Gaussian kernel ($\\sigma_{{\\text{{smooth}}}}={float(args.smooth):g}$) "
            f"for readability while preserving ECDF ordering and $[0, 1]$ bounds."
            if float(args.smooth) > 0.0
            else ""
        )
        cap_txt = (
            f"Dolan--Mor\\'e performance profile on {bmk_full} comparing our synthesized CEGIS-MoE policy "
            f"(best of {len(loaded_policies)} seeds: {best_seed['label']}, mean gap {ours_ov['gap_pct']:.2f}% to BKS, "
            f"multi-seed mean {float(np.mean(seed_gaps)):.2f}% $\\pm$ {float(np.std(seed_gaps)):.2f}%) against "
            f"per-instance evaluated baselines ({ext_cap_clause}classic dispatching rules {', '.join(pdr_plotted)}; "
            f"constructive heuristic INSA; and exact solver CP-SAT). For each performance ratio $\\tau \\ge 1$, the curve reports "
            f"the fraction of the 80 benchmark instances on which a method's makespan lies within $\\tau \\times C_{{\\min}}$, "
            f"where $C_{{\\min}}$ is the best makespan achieved among the plotted methods on that instance. Higher curves indicate "
            f"stronger dominance; {omit_clause}.{smooth_clause}"
        )
        proto_txt = (
            f"- Benchmark: {bmk_full}; optimality gap (%) computed per instance as 100 * (C_max - BKS) / BKS against a unified "
            f"best-known solution (BKS) table (`data/solutions/bks.json`).\n"
            f"- Training & Zero-Shot Transfer: CEGIS-MoE was synthesized exclusively on 48 synthetic mixed-size instances "
            f"(`mixed_train_0`: 6x6 to 15x10) and selected on 60 validation instances (`mixed_val_0`) using DeepSeek v4.1 Flash "
            f"with stall-gated counterexample summaries (max 60 CE iterations, hint_stall=3, hint_refresh=2, max_stall=15, Z3 verifier). "
            f"All 80 benchmark instances are strictly unseen zero-shot size-transfer evaluations.\n"
            f"- Evaluated Methods & Overall Mean Gaps to BKS:\n"
            f"  * CEGIS-MoE (Ours, best={best_seed['label']}): {ours_ov['gap_pct']:.2f}% (mean C_max={ours_ov['mean']:.1f}); "
            f"{len(loaded_policies)}-seed Mean +/- Std: {float(np.mean(seed_gaps)):.2f}% +/- {float(np.std(seed_gaps)):.2f}%\n"
            f"  * Baselines: {pdr_summary}\n"
            f"- Plot Filtering & Smoothing: excluded_from_plot={excluded_present or 'none'}, smooth={float(args.smooth):g} "
            f"(re-render with `--smooth <val>` and `--exclude-methods <list>`).\n"
            f"- Evaluators: CEGIS-MoE and PDRs (SPT, MWKR, MOPNR, FIFO) run inside the identical batched Giffler-Thompson active-schedule "
            f"simulator (`GTSim`, PyTorch). INSA runs the exact disjunctive-graph insertion algorithm (`baselines/insa.py`). "
            f"External per-instance baselines ({', '.join(ext_plotted) if ext_plotted else 'none'}) are loaded from `{args.baseline_dir}` "
            f"and scored against the identical BKS table. CP-SAT numbers come from cached OR-Tools CP-SAT runs (`data/solutions/results_cpsat_9_15_6755.json`).\n"
            f"- Performance Ratio Definition: tau_i(m) = C_max(m, i) / min_{{m'}} C_max(m', i); curves plot P(tau_i(m) <= tau)."
        )
        cap_p = write_figure_caption(out_dir / f"perf_profile_{bmk}", cap_txt, proto_txt)
        combined_summaries.append(
            f"{bmk.upper()}: Ours={ours_ov['gap_pct']:.2f}% ({float(np.mean(seed_gaps)):.2f}% +/- {float(np.std(seed_gaps)):.2f}%)"
        )
        print(f"  [PLOT] Saved {pdf_p}, {png_p} & {cap_p}")

        # 6. LaTeX table.
        tex = _build_latex_table(
            bmk=bmk,
            sizes=sizes,
            published=published,
            eval_grouped=eval_grouped,
            ours_seed_groups=seed_groups,
            ours_best_grouped=ours_best_grp,
            include_insa=(not args.skip_insa),
            include_cpsat=(not args.skip_cpsat),
            n_seeds=len(loaded_policies),
        )
        tex_name = "tab_taillard.tex" if bmk == "ta" else "tab_dmu.tex"
        tex_path = out_dir / tex_name
        tex_path.write_text(tex, encoding="utf-8")
        print(f"  [LATEX] Saved {tex_path}")

        all_results["benchmarks"][bmk] = {
            "sizes": sizes,
            "methods_grouped": eval_grouped,
            "ours_seeds": [
                {"label": s["label"], "path": s["path"], "overall_gap_pct": s["eval"]["mean_gap_pct"], "overall_makespan": s["eval"]["mean_makespan"], "grouped": s["grouped"]}
                for s in seed_evals
            ],
            "ours_best_label": best_seed["label"],
            "ours_best_grouped": ours_best_grp,
            "plots": [str(pdf_p), str(png_p)],
            "latex_table": str(tex_path),
        }

    # 7. Combined vertical (single-column) and horizontal (two-column, 1-row legend) profiles.
    if len(combined_panels) == 2:
        comb_cap = (
            f"Combined Dolan--Mor\\'e performance profiles across Taillard (80 instances) and DMU (80 instances) "
            f"comparing our synthesized CEGIS-MoE policy ({'; '.join(combined_summaries)}) against all per-instance "
            f"evaluated baselines with a single shared legend."
            + (
                f" Curves are lightly smoothed with a monotone-preserving Gaussian kernel ($\\sigma_{{\\text{{smooth}}}}={float(args.smooth):g}$)."
                if float(args.smooth) > 0.0
                else ""
            )
        )
        comb_proto = (
            f"- Layouts:\n"
            f"  * `perf_profile_combined_vertical`: 2x1 stacked single-column figure with 1 shared bottom legend.\n"
            f"  * `perf_profile_combined_horizontal`: 1x2 side-by-side two-column figure with 1 single-row bottom legend.\n"
            f"- Settings: smooth={float(args.smooth):g}, excluded_from_plot={args.exclude_methods or 'none'}.\n"
            f"- Summary: {'; '.join(combined_summaries)}."
        )
        for lay in ("vertical", "horizontal"):
            stem = out_dir / f"perf_profile_combined_{lay}"
            c_pdf, c_png = plot_performance_profile_combined(
                combined_panels,
                out_base=stem,
                layout=lay,
                smooth=float(args.smooth),
                our_name=str(args.our_name).strip() or DEFAULT_OUR_NAME,
                legend_ncol=int(args.legend_ncol),
            )
            write_figure_caption(stem, comb_cap, comb_proto)
            print(f"  [PLOT] Saved combined ({lay}) {c_pdf} & {c_png}")

    res_path = out_dir / "exp1_results.json"
    res_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[EXP 1 DONE] Full results -> {res_path}")
    return all_results


def main(argv: Optional[list[str]] = None) -> None:
    run_exp1(parse_args(argv))


if __name__ == "__main__":
    main()
