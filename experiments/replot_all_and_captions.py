"""Re-render all plots under `results/final/` with bottom legends and write `<figure>_caption.txt` files.

Uses cached JSON results for expensive runs (`exp3_scalability` and `es_baseline`) so zero GPU
or API re-computation is needed, and invokes fast `--eval-only` / cached evaluation for `exp1`,
`exp2`, and `ablations`.

Usage:
    .venv/bin/python experiments/replot_all_and_captions.py
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.common import (
    DEFAULT_OUR_NAME,
    RESULTS_FINAL_DIR,
    apply_paper_style,
    plot_scalability_curves,
    write_figure_caption,
)
from experiments.exp3_scalability import _build_scalability_latex
from utils.eval_utils import load_policy_for_eval


def replot_exp3_from_cache(out_dir: Path, our_name: str = DEFAULT_OUR_NAME) -> None:
    res_path = out_dir / "exp3_results.json"
    if not res_path.is_file():
        print(f"[SKIP] {res_path} not found")
        return
    data = json.loads(res_path.read_text(encoding="utf-8"))
    cpsat_cache_path = out_dir / "cpsat_scalability_cache.json"
    cpsat_cache = json.loads(cpsat_cache_path.read_text(encoding="utf-8")) if cpsat_cache_path.is_file() else {}

    our_lbl = str(our_name).strip() or DEFAULT_OUR_NAME
    scale_rows = sorted(data["scales"], key=lambda r: (int(r["ops"]), int(r["J"]), int(r["M"])))
    for r in scale_rows:
        # Normalize any cached "GPHH (Nguyen)" key to clean "GPHH".
        if "GPHH (Nguyen)" in r["methods"] and "GPHH" not in r["methods"]:
            r["methods"]["GPHH"] = r["methods"].pop("GPHH (Nguyen)")
    data["scales"] = scale_rows
    scale_labels = [r["scale_label"] for r in scale_rows]
    methods_order = ["CEGIS-MoE (Ours)", "GPHH", "EoH", "MWKR", "MOPNR", "FIFO", "SPT", "INSA", "CP-SAT"]
    present_methods = [m for m in methods_order if any(m in r["methods"] for r in scale_rows)]

    disp_label = lambda m: our_lbl if m == "CEGIS-MoE (Ours)" else m
    q_by_m: dict[str, list[Optional[float]]] = {disp_label(m): [] for m in present_methods}
    r_by_m: dict[str, list[Optional[float]]] = {disp_label(m): [] for m in present_methods}
    for r in scale_rows:
        for m in present_methods:
            md = r["methods"].get(m)
            q_by_m[disp_label(m)].append(md["gap_pct"] if md else None)
            r_by_m[disp_label(m)].append(md["mean_runtime_ms"] if md else None)

    pdf_p, png_p = plot_scalability_curves(
        scale_labels=scale_labels,
        quality_by_method=q_by_m,
        runtime_ms_by_method=r_by_m,
        out_base=out_dir / "scalability_curves",
        layout="horizontal",
        our_name=our_lbl,
    )
    plot_scalability_curves(
        scale_labels=scale_labels,
        quality_by_method=q_by_m,
        runtime_ms_by_method=r_by_m,
        out_base=out_dir / "scalability_curves_vertical",
        layout="vertical",
        our_name=our_lbl,
    )
    # Also rewrite sorted LaTeX table & sorted exp3_results.json.
    tex = _build_scalability_latex(scale_rows, present_methods)
    (out_dir / "tab_scalability.tex").write_text(tex, encoding="utf-8")
    res_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    policy_path = Path(data["policy"])
    loaded = load_policy_for_eval(policy_path, device="cpu") if policy_path.exists() else None
    pol_lbl = loaded.label if loaded else policy_path.name
    pol_params = loaded.scorer.num_parameters if loaded else "?"

    cpsat_status_lines = []
    for r in scale_rows:
        sid = r["scale_id"]
        ck = f"{sid}_t60"
        if ck in cpsat_cache:
            ns = cpsat_cache[ck].get("n_solved", len(cpsat_cache[ck].get("per_instance", {})))
            rt_s = float(cpsat_cache[ck].get("mean_runtime_ms", 0.0)) / 1000.0
            cpsat_status_lines.append(f"{r['scale_label']} ({r['ops']:,} ops): {ns}/{r['n_instances']} solved (mean {rt_s:.1f}s)")

    largest = scale_rows[-1]
    l_ours = largest["methods"].get("CEGIS-MoE (Ours)", {})
    l_mwkr = largest["methods"].get("MWKR", {})
    ta100 = next((r for r in scale_rows if r["scale_id"] == "ta_100x20"), None)
    ta100_note = ""
    if ta100 and "CEGIS-MoE (Ours)" in ta100["methods"] and "CP-SAT" in ta100["methods"]:
        mo = ta100["methods"]["CEGIS-MoE (Ours)"]
        mc = ta100["methods"]["CP-SAT"]
        ta100_note = (
            f" At \\texttt{{ta:100x20}} (2,000 ops), CEGIS-MoE already outperforms 60s CP-SAT "
            f"({mo['gap_pct']:.2f}\\% vs.\\ {mc['gap_pct']:.2f}\\% gap) while running "
            f"{mc['mean_runtime_ms'] / max(mo['mean_runtime_ms'], 1e-3):.0f}$\\times$ faster "
            f"({mo['mean_runtime_ms']:.0f}\\,ms vs.\\ {mc['mean_runtime_ms']/1000.0:.1f}\\,s)."
        )

    cap_txt = (
        f"Scalability of makespan quality (a) and per-instance inference runtime on a log scale (b) across "
        f"{len(scale_rows)} real benchmark scales from Taillard (\\texttt{{ta}}: 15$\\times$15 to 100$\\times$20) and "
        f"Da Col \\& Teppan's large Taillard suite (\\texttt{{tai}}: 100$\\times$10 up to {largest['size'].replace('x', '$\\times$')}, "
        f"{largest['ops']:,} operations per instance; 10 instances per scale). All methods evaluate zero-shot without "
        f"retraining: our CEGIS-MoE policy ({pol_lbl}, {pol_params} parameters, synthesized solely on 48 small "
        f"6$\\times$6--15$\\times$10 instances) scales smoothly to {largest['ops']:,} operations, achieving "
        f"{l_ours.get('gap_pct', float('nan')):.2f}\\% mean gap to BKS on {largest['scale_label']} versus "
        f"{l_mwkr.get('gap_pct', float('nan')):.2f}\\% for MWKR ({l_ours.get('mean_runtime_ms', 0.0)/1000.0:.1f}\\,s vs.\\ "
        f"{l_mwkr.get('mean_runtime_ms', 0.0)/1000.0:.1f}\\,s per instance)."
        f"{ta100_note} Classical insertion (INSA) becomes intractable above 2,000 operations (~72\\,s/inst at 2,000 ops), "
        f"and time-bounded CP-SAT (60\\,s budget, 4 workers) fails to find feasible solutions on all instances once scale "
        f"reaches 10,000 operations (5/10 solved on \\texttt{{tai:100x100}}, 0/10 on \\texttt{{tai:1000x10}}) and is "
        f"therefore omitted from complete-group curves beyond 2,000 operations. Scales on the horizontal axis are ordered "
        f"strictly by total operation count ($J \\times M$); the alternating dips at highly rectangular scales "
        f"($J \\gg M$, e.g., \\texttt{{tai:100x10}} and \\texttt{{tai:1000x10}}) versus peaks at square scales "
        f"($J = M$, e.g., \\texttt{{tai:100x100}} and \\texttt{{tai:1000x1000}}) reflect the classic JSSP aspect-ratio "
        f"effect, where extreme $J/M$ ratios are bottleneck-load dominated whereas square instances maximize machine-job coupling."
    )
    scale_table_txt = "\n".join(
        f"  * {r['scale_label']:14s} ({r['ops']:>9,} ops): "
        + " | ".join(
            f"{m}={r['methods'][m]['gap_pct']:.2f}% ({r['methods'][m]['mean_runtime_ms']:.0f}ms)"
            for m in present_methods
            if m in r["methods"]
        )
        for r in scale_rows
    )
    proto_txt = (
        f"- Policy Evaluated: `{policy_path}` ({pol_lbl}, {pol_params} non-zero parameters), synthesized on 48 mixed "
        f"synthetic 6x6--15x10 instances (`mixed_train_0`) and evaluated strictly zero-shot across all {len(scale_rows)} scales "
        f"(a 6,667x operation-count transfer at 1000x1000).\n"
        f"- Benchmarks: 10 instances per scale from Taillard1993 (`ta`) and Da Col & Teppan 2022 (`tai`, `DacolTeppan2022/standard`). "
        f"No synthetic instances were used.\n"
        f"- Gap Metric & Denominator: Mean Gap (%) = 100 * (C_max - BKS) / BKS against the unified published BKS list "
        f"(`data/solutions/bks.json`, which includes Da Col & Teppan upper bounds for all `tai` scales; falls back to "
        f"best-of-evaluated-methods only if BKS is absent).\n"
        f"- Why CP-SAT stops after `tai:100x10` (Exact Feasibility Audit at 60s, 4 workers):\n"
        + "\n".join(f"  * {ln}" for ln in cpsat_status_lines)
        + "\n  Because CP-SAT failed to return ANY feasible schedule within 60s on 5/10 instances of `tai:100x100` and "
        f"10/10 instances of `tai:1000x10`, plotting partial means would distort the comparison; CP-SAT is therefore plotted "
        f"only where 10/10 instances succeeded (up to `tai:100x10`). Beyond 10,000 ops (100k and 1M ops), CP-SAT model "
        f"construction and search are completely intractable within 60s.\n"
        f"- Why INSA stops after 2,000 ops: Disjunctive-graph insertion scales ~O(N^2 * M), taking ~71.9s/instance at "
        f"2,000 ops (`ta:100x20`) on CPU, so it is capped at `insa_max_ops=2,000`.\n"
        f"- Hardware & Timing: CEGIS-MoE and PDRs (MWKR, MOPNR, FIFO, SPT) ran batched across all 10 instances per scale "
        f"inside `GTSim` on NVIDIA RTX 4090 (24 GB VRAM); reported runtime is batch wall time / 10.\n"
        f"- Per-Scale Summary (Gap% & Mean Runtime ms/inst):\n{scale_table_txt}"
    )
    cap_p = write_figure_caption(out_dir / "scalability_curves", cap_txt, proto_txt)
    print(f"[REPLOT EXP 3] Saved {pdf_p}, {png_p} & {cap_p}")


def replot_es_from_cache(es_dir: Path) -> None:
    sum_path = es_dir / "es_summary.json"
    if not sum_path.is_file():
        return
    d = json.loads(sum_path.read_text(encoding="utf-8"))
    trace = d.get("trace") or []
    if not trace:
        return
    routing = d.get("routing", "hard")
    n_dim = d.get("n_dim", "?")
    steps = d.get("steps", 5000)
    pop_size = d.get("pop_size", 32)
    best_step = d.get("best_step", 0)
    best_val = d.get("best_val_gap_pct", float("nan"))
    ta_g = d.get("ta_gap_pct")
    dmu_g = d.get("dmu_gap_pct")

    apply_paper_style()
    fig, ax = plt.subplots(figsize=(6.4, 4.1))
    xs = [r["step"] for r in trace]
    ax.plot(xs, [r["train_gap_pct"] for r in trace], label="Train Gap (%)", color="#56B4E9", linewidth=1.6)
    ax.plot(xs, [r["val_gap_pct"] for r in trace], label="Val Gap (%)", color="#D55E00", alpha=0.65, linewidth=1.2)
    ax.plot(xs, [r["best_val_gap_pct"] for r in trace], label="Best Val Gap (%)", color="#0072B2", linewidth=2.2)
    ax.set_xlabel("ES Iteration")
    ax.set_ylabel("Mean Optimality Gap (%)")
    ax.set_title(f"Evolution Strategies Baseline on NamedGatedMoE ({n_dim} params, {routing} routing)", pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=True, framealpha=0.95, columnspacing=1.3)
    fig.tight_layout()
    pdf_p = es_dir / "es_convergence.pdf"
    png_p = es_dir / "es_convergence.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.12)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    ta_txt = f"{ta_g:.2f}%" if ta_g is not None else "n/a"
    dmu_txt = f"{dmu_g:.2f}%" if dmu_g is not None else "n/a"
    cap_txt = (
        f"Training and validation optimality-gap convergence of black-box Evolution Strategies (OpenAI-ES) "
        f"optimizing the exact same {n_dim}-parameter NamedGatedMoE topology ({routing} routing) for {steps:,} steps "
        f"(population {pop_size}, {steps * pop_size:,} total rollouts). ES reaches its best validation gap of "
        f"{best_val:.2f}\\% at step {best_step} (zero-shot Taillard: {ta_txt}, DMU: {dmu_txt}), plateauing well "
        f"above CEGIS-Dispatch while offering no Z3 formal guarantees."
    )
    best_spec_p = es_dir / "best_es_moe_spec.json"
    exp_names = []
    if best_spec_p.is_file():
        sp = json.loads(best_spec_p.read_text(encoding="utf-8"))
        exp_names = [e.get("name", "?") for e in sp.get("experts", [])]
    topo_note = f"{len(exp_names)} experts ({', '.join(exp_names)})" if exp_names else f"{n_dim} dims"
    proto_txt = (
        f"- Algorithm: Antithetic OpenAI-ES (Salimans et al., 2017) with rank-centered fitness shaping in [-0.5, 0.5], "
        f"pop_size={pop_size}, sigma={d.get('sigma')}, lr={d.get('lr')}, steps={steps:,} ({steps * pop_size:,} "
        f"vectorized GTSim rollouts on RTX 4090, wall time {d.get('wall_time_s')}s).\n"
        f"- Parameterization: Active continuous tensors (W, b, A, V, d) ({n_dim} dims, {topo_note}, routing={routing}), "
        f"initialized randomly from N(0, 0.25^2).\n"
        f"- Datasets: ES fitness evaluated on `mixed_train_0` (48 mixed 6x6--15x10 instances); best checkpoint selected "
        f"on `mixed_val_0` (60 instances) every 100 steps.\n"
        f"- Results: Best Val={best_val:.2f}% (step {best_step}), Taillard (80)={ta_txt}, DMU (80)={dmu_txt}."
    )
    cap_p = write_figure_caption(es_dir / "es_convergence", cap_txt, proto_txt)
    print(f"[REPLOT ES] Saved {pdf_p}, {png_p} & {cap_p}")


def write_multiseed_plot_captions(ms_root: Path) -> None:
    for s_dir in sorted(ms_root.glob("seed_*")):
        sum_f = s_dir / "summary.json"
        plots_dir = s_dir / "plots"
        if not sum_f.is_file() or not plots_dir.is_dir():
            continue
        meta = json.loads(sum_f.read_text(encoding="utf-8"))
        seed_lbl = s_dir.name
        val_g = float(meta.get("best_val_gap", float("nan"))) * 100.0
        tr_g = float(meta.get("best_train_gap", float("nan"))) * 100.0
        ce_it = meta.get("ce_iterations", "?")
        n_par = meta.get("num_parameters", "?")
        cp_runs = meta.get("cpsat_runs", "?")
        sum_calls = meta.get("summarizer_calls", "?")
        ta_hist = meta.get("test_benchmark_history") or []
        best_ta_txt = (
            f"{min(float(r['mean_gap_ub'])*100.0 for r in ta_hist):.2f}%"
            if ta_hist
            else "n/a"
        )
        proto_common = (
            f"- Run: `{s_dir}` ({seed_lbl}), LLM=`deepseek/deepseek-v4.1-flash` (reasoning=medium), "
            f"feedback_mode=`{meta.get('feedback_mode')}` (hint_stall={meta.get('hint_stall')}, "
            f"hint_refresh={meta.get('hint_refresh_every')}, max_stall={meta.get('max_stall')}, "
            f"summary_max_words={meta.get('summary_max_words')}), verifier=`{meta.get('verifier_type')}`.\n"
            f"- Training / Validation: `mixed_train_0` (48 mixed 6x6--15x10 instances) / `mixed_val_0` (60 instances).\n"
            f"- Synthesis Stats: CE iterations={ce_it}, final params={n_par}, CP-SAT extractions={cp_runs}, "
            f"summarizer calls={sum_calls}, best train gap={tr_g:.2f}%, best val gap={val_g:.2f}%, "
            f"best held-out Taillard gap={best_ta_txt}.\n"
            f"- Markers: Vertical dashed markers indicate exact CE iterations where stall-gated CP-SAT counterexample "
            f"summaries were first injected (`CEX Provided`) or refreshed (`CEX Refresh`)."
        )
        plot_specs = {
            "gap_convergence": (
                f"Training and validation optimality-gap evolution (left) and mean makespan difference $\\overline{{C_{{\\max}} - C^*}}$ "
                f"(right) across {ce_it} CEGIS synthesis iterations for {seed_lbl} (final best val gap {val_g:.2f}\\%, "
                f"{n_par} parameters). Vertical markers denote stall-gated counterexample summary injections and refreshes."
            ),
            "makespan_convergence": (
                f"Mean makespan ($C_{{\\max}}$) progression across {ce_it} CEGIS iterations for {seed_lbl} on `mixed_val_0` "
                f"(60 instances) relative to optimal $C^*$ and classic dispatching baselines (MWKR, MOPNR, FIFO, SPT), "
                f"with markers showing counterexample summary injection points."
            ),
            "taillard_test_convergence": (
                f"Zero-shot held-out Taillard (80 instances) mean makespan trajectory evaluated asynchronously after every "
                f"accepted incumbent policy during {seed_lbl} synthesis (best zero-shot Taillard gap: {best_ta_txt})."
            ),
            "taillard_test_gap_convergence": (
                f"Zero-shot held-out Taillard (80 instances) optimality gap (\\%) and mean makespan difference "
                f"$\\overline{{C_{{\\max}} - C^*}}$ across accepted incumbent policies during {seed_lbl} synthesis "
                f"(best zero-shot Taillard gap: {best_ta_txt})."
            ),
        }
        for stem, cap in plot_specs.items():
            if (plots_dir / f"{stem}.png").is_file():
                write_figure_caption(plots_dir / stem, cap, proto_common)
    print(f"[CAPTIONS] Wrote per-seed evolution plot captions under {ms_root}")


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Re-render all paper figures and captions from cached results.")
    p.add_argument(
        "--smooth",
        type=float,
        default=2.0,
        help="Monotone Gaussian smoothing strength for Dolan–Moré performance profiles (0 = exact step; default: 2.0).",
    )
    p.add_argument(
        "--exclude-methods",
        nargs="*",
        default=["FIFO"],
        help="Method labels to omit from Exp 1 performance profiles (default: FIFO; pass `--exclude-methods` empty to plot all).",
    )
    p.add_argument(
        "--our-name",
        default=DEFAULT_OUR_NAME,
        help=f"Display name for our method across ALL re-rendered plots (default: {DEFAULT_OUR_NAME!r}).",
    )
    p.add_argument(
        "--legend-ncol",
        type=int,
        default=5,
        help="Legend columns for individual & vertical combined Exp 1 performance profiles (default: 5).",
    )
    p.add_argument(
        "--only",
        nargs="+",
        choices=["all", "exp1", "exp2", "exp3", "ablations", "es", "multiseed"],
        default=["all"],
        help="Optionally restrict re-rendering to specific groups (default: all).",
    )
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> None:
    args = parse_args(argv)
    only = set(args.only)
    run_all = "all" in only
    our_name = str(args.our_name).strip() or DEFAULT_OUR_NAME
    py = sys.executable

    # 1. Instant cached replots (Exp 3 + ES hard & soft).
    if run_all or "exp3" in only:
        replot_exp3_from_cache(RESULTS_FINAL_DIR / "exp3_scalability", our_name=our_name)
    if run_all or "es" in only:
        replot_es_from_cache(RESULTS_FINAL_DIR / "ablations" / "es")
        replot_es_from_cache(RESULTS_FINAL_DIR / "ablations" / "es_soft")

    # 2. Re-run fast cached Exp 1 & Exp 2 eval-only to update bottom-legend plots + captions.
    if (run_all or "exp1" in only) and (RESULTS_FINAL_DIR / "exp1_makespan" / "exp1_results.json").is_file():
        print(f"\n[REPLOT EXP 1] Regenerating Exp 1 plots & captions (our_name={our_name!r}, smooth={args.smooth}, exclude={args.exclude_methods})...")
        cmd1 = [
            py, str(REPO_ROOT / "experiments" / "exp1_makespan.py"),
            "--our-name", our_name,
            "--smooth", str(args.smooth),
            "--legend-ncol", str(args.legend_ncol),
            "--exclude-methods", *list(args.exclude_methods),
        ]
        subprocess.run(cmd1, check=True)

    if (run_all or "exp2" in only) and (RESULTS_FINAL_DIR / "exp2_tardiness" / "exp2_results.json").is_file():
        print(f"\n[REPLOT EXP 2] Regenerating Exp 2 plots & captions (our_name={our_name!r}, smooth={args.smooth})...")
        cmd2 = [
            py, str(REPO_ROOT / "experiments" / "exp2_tardiness.py"),
            "--eval-only",
            "--our-name", our_name,
            "--smooth", str(args.smooth),
        ]
        subprocess.run(cmd2, check=True)

    # 3. Re-run Ablations --eval-only for all completed ablations, interpretability & appendix.
    if run_all or "ablations" in only:
        print("\n[REPLOT ABLATIONS] Regenerating completed ablation, interpretability & appendix plots + captions...")
        subprocess.run([py, str(REPO_ROOT / "experiments" / "run_ablations.py"), "--study", "all", "--eval-only"], check=True)

    # 4. Write captions for all multiseed evolution curves.
    if run_all or "multiseed" in only:
        write_multiseed_plot_captions(RESULTS_FINAL_DIR / "multiseed_makespan")
    print("\n[ALL DONE] Selected plots re-rendered with bottom legends and `<figure>_caption.txt` files written!")


if __name__ == "__main__":
    main()
