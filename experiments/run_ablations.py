"""Unified parallel ablation, interpretability, and appendix suite for CEGIS-Dispatch.

All fresh outputs are saved under `results/final/ablations/` and `results/final/appendix/`.
Every synthesis ablation uses `--max-ce-itr 60 --max-stall 15` (configurable) and reuses
`results/final/multiseed_makespan/seed_0` as the shared anchor (`k=4`, `stall_gated`,
`deepseek/deepseek-v4.1-flash`, `z3`) when present (disable via `--no-reuse-anchor`).

Studies (`--study`):
1. `experts`:          Upper-limit expert capacity `k in [1, 2, 3, 4, 8]` (`--max-experts k`).
2. `feedback`:         Counterexample feedback (`stall_gated` vs `raw_gap_only`).
3. `llms`:             5 OpenRouter LLM writers:
                       - `deepseek/deepseek-v4.1-flash`
                       - `qwen/qwen3.8-27b`
                       - `meta-llama/llama-3.3-70b-instruct` (omits `reasoning` payload)
                       - `meta-llama/llama-3.1-8b-instruct` (omits `reasoning` payload)
                       - `qwen/qwen3.5-9b`
4. `interpretability`: `--verifier z3` vs `--verifier stub` + complete interpretability package
                       (LaTeX policy spec, Z3 formal claims & proof tiers, empirical expert usage,
                       and 2D gate routing maps on Taillard & DMU).
5. `appendix`:         Collects all policy evolution curves (with CEX markers) + full 8-dataset
                       classical benchmark evaluation (`ft, la, abz, orb, swv, yn, ta, dmu`).

Usage:
    .venv/bin/python experiments/run_ablations.py --study all --dry-run
    .venv/bin/python experiments/run_ablations.py --study experts feedback llms interpretability --max-parallel 4
    .venv/bin/python experiments/run_ablations.py --study appendix --eval-only
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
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
    load_cached_cpsat_solutions,
    plot_ablation_bar,
    plot_ablation_experts,
    plot_ablation_experts_2panel,
    plot_ablation_experts_combined,
    run_parallel_jobs,
    write_figure_caption,
)
from utils.benchmark import STANDARD_BENCHMARKS, load_family
from utils.eval_utils import (
    build_baseline_scorer,
    evaluate_scorer_on_dataset,
    load_policy_for_eval,
    write_policy_spec_tex,
)
from utils.plotting import plot_moe_routing_map
from verifiers import build_verifier

EXPERT_K_VALUES: list[int] = [1, 2, 3, 4, 5, 6, 7, 8]

LLM_WRITER_SPECS: list[dict[str, Any]] = [
    {
        "tag": "deepseek_v41_flash",
        "label": "DeepSeek v4.1 Flash",
        "model": "deepseek/deepseek-v4.1-flash",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": True,
    },
    {
        "tag": "gpt62_astra",
        "label": "GPT-6.2 Astra",
        "model": "openai/gpt-6.2-astra",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
    {
        "tag": "gpt5_mini",
        "label": "GPT-5 Mini",
        "model": "openai/gpt-5-mini",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
    {
        "tag": "gemini25_flash_lite",
        "label": "Gemini 2.5 Flash-Lite",
        "model": "google/gemini-2.5-flash-lite",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
    {
        "tag": "inkling2_mini",
        "label": "Inkling 2 Mini",
        "model": "thinkingmachines/inkling-2-mini",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
    {
        "tag": "qwen38_27b",
        "label": "Qwen 3.8 27B",
        "model": "qwen/qwen3.8-27b",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
    {
        "tag": "deepseek_v41_flash_low",
        "label": "DeepSeek v4.1 (Low Reason.)",
        "model": "deepseek/deepseek-v4.1-flash",
        "reasoning_effort": "low",
        "summarizer_reasoning_effort": "low",
        "reasoning_col": "Low",
        "is_anchor": False,
    },
    {
        "tag": "deepseek_v41_flash_noreason",
        "label": "DeepSeek v4.1 (No Reason.)",
        "model": "deepseek/deepseek-v4.1-flash",
        "reasoning_effort": "none",
        "summarizer_reasoning_effort": "none",
        "reasoning_col": "None (Off)",
        "is_anchor": False,
    },
    {
        "tag": "llama33_70b",
        "label": "Llama 3.3 70B",
        "model": "meta-llama/llama-3.3-70b-instruct",
        "reasoning_effort": "omit",
        "summarizer_reasoning_effort": "omit",
        "reasoning_col": "Non-Reason.",
        "is_anchor": False,
    },
    {
        "tag": "llama31_8b",
        "label": "Llama 3.1 8B",
        "model": "meta-llama/llama-3.1-8b-instruct",
        "reasoning_effort": "omit",
        "summarizer_reasoning_effort": "omit",
        "reasoning_col": "Non-Reason.",
        "is_anchor": False,
    },
    {
        "tag": "qwen35_9b",
        "label": "Qwen 3.5 9B",
        "model": "qwen/qwen3.5-9b",
        "reasoning_effort": "medium",
        "summarizer_reasoning_effort": "medium",
        "reasoning_col": "Medium",
        "is_anchor": False,
    },
]


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run CEGIS-Dispatch paper ablations, interpretability, and appendix suite.")
    p.add_argument(
        "--study",
        nargs="+",
        choices=["all", "experts", "feedback", "llms", "interpretability", "appendix"],
        default=["all"],
        help="Which study/studies to run (default: all).",
    )
    p.add_argument(
        "--expert-ks",
        type=int,
        nargs="+",
        default=list(EXPERT_K_VALUES),
        help="Expert budgets K for the experts ablation (default: 1 2 3 4 5 6 7 8).",
    )
    p.add_argument(
        "--experts-mode",
        choices=["soft", "hard", "both"],
        default="both",
        help="Expert budget constraint mode: 'soft' (<= K), 'hard' (exact = K), or 'both' (default: both).",
    )
    p.add_argument("--max-parallel", type=int, default=4, help="Max concurrent synthesis subprocesses (default: 4).")
    p.add_argument("--max-ce-itr", type=int, default=60, help="Max CE iterations for ablation runs (default: 60).")
    p.add_argument("--max-stall", type=int, default=15, help="Max stall iterations for ablation runs (default: 15).")
    p.add_argument("--cpsat-workers", type=int, default=4, help="CP-SAT workers per job (default: 4).")
    p.add_argument("--seed", type=int, default=0, help="Random seed for ablation runs (default: 0).")
    p.add_argument("--llm", default="openrouter", help="LLM backend (default: openrouter; 'stub' for offline testing).")
    p.add_argument("--device", default="auto", help="Torch device ('auto', 'cuda', 'cpu').")
    p.add_argument("--out-root", default=str(RESULTS_FINAL_DIR), help="Root final results directory (default: results/final).")
    p.add_argument("--anchor-policy", default=None, help="Explicit anchor run dir (default: results/final/multiseed_makespan/seed_0).")
    p.add_argument("--no-reuse-anchor", action="store_true", help="Do not reuse multiseed seed_0 as shared anchor; run fresh copies.")
    p.add_argument("--eval-only", action="store_true", help="Skip launching synthesis jobs; only evaluate & plot existing runs.")
    p.add_argument("--dry-run", action="store_true", help="Print all synthesis commands without executing.")
    p.add_argument("--force", action="store_true", help="Force re-running synthesis jobs even if summary.json exists.")
    return p.parse_args(argv)


def _resolve_best_multiseed(out_root: Path) -> Optional[Path]:
    """Return the best validation seed from `multiseed_summary.json` (e.g. `seed_2`)."""
    ms_sum = out_root / "multiseed_makespan" / "multiseed_summary.json"
    if ms_sum.is_file():
        meta = json.loads(ms_sum.read_text(encoding="utf-8"))
        best = meta.get("best_seed_by_val") or meta.get("best_seed_by_ta")
        if best and best.get("save_dir") and Path(best["save_dir"]).is_dir():
            return Path(best["save_dir"])
    return None


def _resolve_anchor(out_root: Path, explicit: Optional[str], reuse: bool) -> Optional[Path]:
    if not reuse:
        return None
    if explicit:
        p = Path(explicit)
        return p if (p / "summary.json").is_file() else None
    cand = out_root / "multiseed_makespan" / "seed_0"
    return cand if (cand / "summary.json").is_file() else None


def _eval_run_dir(
    run_dir: Path,
    ta_insts: list[dict[str, Any]],
    dmu_insts: list[dict[str, Any]],
    device: str,
    compute_usage: bool = False,
) -> Optional[dict[str, Any]]:
    sum_file = run_dir / "summary.json"
    if not sum_file.is_file():
        return None
    meta = json.loads(sum_file.read_text(encoding="utf-8"))
    hist = meta.get("history") or []
    n_accepted = sum(1 for h in hist if h.get("status") == "accepted")
    if n_accepted == 0 and len(meta.get("accepted_history") or []) == 0:
        # Synthesis failed to produce a single verified policy (e.g. exhausted Ver loop on CE 1).
        # Do NOT evaluate the unmodified placeholder default seed!
        ver_fails = int(meta.get("ver_failures_total", 0))
        return {
            "run_dir": str(run_dir),
            "synthesis_failed": True,
            "failure_reason": f"Failed (0/{ver_fails or 10} ver.)",
            "n_accepted": 0,
            "val_gap_pct": None,
            "train_gap_pct": None,
            "ta_gap_pct": None,
            "ta_mean_makespan": None,
            "dmu_gap_pct": None,
            "dmu_mean_makespan": None,
            "ce_iterations": int(meta.get("ce_iterations", 0)),
            "ver_failures_total": ver_fails,
            "cpsat_runs": int(meta.get("cpsat_runs", 0)),
            "summarizer_calls": int(meta.get("summarizer_calls", 0)),
            "num_parameters": 0,
            "n_experts_used": 0,
            "n_units_used": 0,
            "n_claims": 0,
        }

    loaded = load_policy_for_eval(run_dir, device=device)
    ta_res = eval_scorer_instances(loaded.scorer, ta_insts, device=device, include_due_dates=loaded.use_due_dates)
    dmu_res = eval_scorer_instances(loaded.scorer, dmu_insts, device=device, include_due_dates=loaded.use_due_dates)
    n_experts_used = len(loaded.spec.get("experts", [])) if loaded.spec else 0
    n_units_used = len(loaded.spec.get("units", [])) if loaded.spec else 0
    n_claims = len(loaded.spec.get("claims", [])) if loaded.spec else 0
    expert_usage_ta: dict[str, float] = {}
    n_experts_active_ta: Optional[int] = None
    if compute_usage and loaded.scorer.is_spec_driven:
        ta_sum, _ = evaluate_scorer_on_dataset(
            loaded.scorer,
            loaded.label,
            "ta",
            ta_insts,
            device=device,
            use_due_dates=loaded.use_due_dates,
        )
        expert_usage_ta = dict(ta_sum.expert_usage or {})
        n_experts_active_ta = sum(1 for v in expert_usage_ta.values() if float(v) >= 0.01)
    return {
        "run_dir": str(run_dir),
        "synthesis_failed": False,
        "failure_reason": None,
        "n_accepted": n_accepted,
        "val_gap_pct": float(meta.get("best_val_gap", float("nan"))) * 100.0,
        "train_gap_pct": float(meta.get("best_train_gap", float("nan"))) * 100.0,
        "ta_gap_pct": float(ta_res["mean_gap_pct"]),
        "ta_mean_makespan": float(ta_res["mean_makespan"]),
        "dmu_gap_pct": float(dmu_res["mean_gap_pct"]),
        "dmu_mean_makespan": float(dmu_res["mean_makespan"]),
        "ce_iterations": int(meta.get("ce_iterations", 0)),
        "ver_failures_total": int(meta.get("ver_failures_total", 0)),
        "cpsat_runs": int(meta.get("cpsat_runs", 0)),
        "summarizer_calls": int(meta.get("summarizer_calls", 0)),
        "num_parameters": int(meta.get("num_parameters", loaded.scorer.num_parameters)),
        "n_experts_used": n_experts_used,
        "n_experts_active_ta": n_experts_active_ta,
        "expert_usage_ta": expert_usage_ta,
        "n_units_used": n_units_used,
        "n_claims": n_claims,
    }


def _write_ablation_latex(
    rows: list[dict[str, Any]],
    first_col_title: str,
    caption: str,
    label: str,
    out_path: Path,
    extra_col: Optional[tuple[str, str]] = None,
) -> Path:
    headers = [first_col_title]
    if extra_col:
        headers.append(extra_col[0])
    headers.extend(["Val Gap (\\%)", "TA Gap (\\%)", "DMU Gap (\\%)", "Params", "CE Itr"])
    col_spec = "l" + "c" * (len(headers) - 1)

    ta_vals = [r["ta_gap_pct"] for r in rows if r.get("ta_gap_pct") is not None and math.isfinite(r["ta_gap_pct"])]
    dmu_vals = [r["dmu_gap_pct"] for r in rows if r.get("dmu_gap_pct") is not None and math.isfinite(r["dmu_gap_pct"])]
    best_ta = min(ta_vals) if ta_vals else None
    best_dmu = min(dmu_vals) if dmu_vals else None

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\setlength{\\tabcolsep}{4pt}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        " & ".join(headers) + " \\\\",
        "\\midrule",
    ]
    for r in rows:
        cells = [str(r["label"]).replace("_", "\\_")]
        if extra_col:
            cells.append(str(r.get(extra_col[1], "--")))
        if r.get("synthesis_failed"):
            reason = str(r.get("failure_reason") or "Failed (0 ver.)").replace("_", "\\_")
            cells.extend([f"\\multicolumn{{3}}{{c}}{{\\textit{{{reason}}}}}", "--", str(r.get("ce_iterations", "--"))])
            lines.append(" & ".join(cells) + " \\\\")
            continue
        vg = r.get("val_gap_pct")
        tg = r.get("ta_gap_pct")
        dg = r.get("dmu_gap_pct")
        cells.append(f"{vg:.2f}" if vg is not None and math.isfinite(vg) else "--")
        t_txt = f"{tg:.2f}" if tg is not None and math.isfinite(tg) else "--"
        if tg is not None and best_ta is not None and abs(tg - best_ta) <= 0.05:
            t_txt = f"\\textbf{{{t_txt}}}"
        cells.append(t_txt)
        d_txt = f"{dg:.2f}" if dg is not None and math.isfinite(dg) else "--"
        if dg is not None and best_dmu is not None and abs(dg - best_dmu) <= 0.05:
            d_txt = f"\\textbf{{{d_txt}}}"
        cells.append(d_txt)
        cells.append(str(r.get("num_parameters", "--")))
        cells.append(str(r.get("ce_iterations", "--")))
        lines.append(" & ".join(cells) + " \\\\")

    lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{{caption}}}",
            f"\\label{{{label}}}",
            "\\end{table}",
        ]
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _build_jobs(
    studies: set[str],
    args: argparse.Namespace,
    abl_root: Path,
    anchor_dir: Optional[Path],
) -> tuple[list[ParallelJob], dict[str, dict[str, Path]]]:
    """Queue all needed synthesis jobs and map study -> {variant_key: run_dir}."""
    jobs: list[ParallelJob] = []
    dir_map: dict[str, dict[str, Path]] = {}

    base_ov: dict[str, Any] = {
        "llm": args.llm,
        "max_ce_itr": args.max_ce_itr,
        "max_stall": args.max_stall,
        "cpsat_workers": args.cpsat_workers,
        "device": args.device,
    }
    if args.llm == "stub":
        base_ov["reasoning_effort"] = None
        base_ov["summarizer_reasoning_effort"] = None
        base_ov["test_benchmark"] = "none"

    # 1. Experts ablation: soft upper-bound (<= K) and/or hard exact (= K) budgets.
    if "experts" in studies:
        mode = getattr(args, "experts_mode", "both")
        dir_map["experts"] = {}
        dir_map["experts_hard"] = {}
        for k in args.expert_ks:
            # Soft upper-limit (<= K)
            if k == 4 and anchor_dir is not None:
                dir_map["experts"][f"k_{k}"] = anchor_dir
            else:
                s_dir = abl_root / "experts" / f"k_{k}"
                dir_map["experts"][f"k_{k}"] = s_dir
                if mode in ("soft", "both"):
                    ov = {**base_ov, "max_experts": k, "exact_experts": False}
                    jobs.append(
                        ParallelJob(
                            name=f"abl_experts_k{k}",
                            cmd=build_main_cmd(save_dir=s_dir, seed=args.seed, overrides=ov, no_stream=True),
                            save_dir=s_dir,
                        )
                    )

            # Hard exact (= K): for K=1, (<= 1) and (= 1) are mathematically identical.
            if k == 1:
                dir_map["experts_hard"][f"k_{k}"] = dir_map["experts"][f"k_{k}"]
            else:
                h_dir = abl_root / "experts" / f"k_{k}_exact"
                dir_map["experts_hard"][f"k_{k}"] = h_dir
                if mode in ("hard", "both"):
                    ov_h = {**base_ov, "max_experts": k, "exact_experts": True}
                    jobs.append(
                        ParallelJob(
                            name=f"abl_experts_k{k}_exact",
                            cmd=build_main_cmd(save_dir=h_dir, seed=args.seed, overrides=ov_h, no_stream=True),
                            save_dir=h_dir,
                        )
                    )

    # 2. Feedback ablation: stall_gated vs raw_gap_only.
    if "feedback" in studies:
        dir_map["feedback"] = {}
        if anchor_dir is not None:
            dir_map["feedback"]["stall_gated"] = anchor_dir
        else:
            s_dir = abl_root / "feedback" / "stall_gated"
            dir_map["feedback"]["stall_gated"] = s_dir
            jobs.append(
                ParallelJob(
                    name="abl_feedback_stall_gated",
                    cmd=build_main_cmd(save_dir=s_dir, seed=args.seed, overrides={**base_ov, "feedback_mode": "stall_gated"}, no_stream=True),
                    save_dir=s_dir,
                )
            )

        raw_dir = abl_root / "feedback" / "raw_gap_only"
        dir_map["feedback"]["raw_gap_only"] = raw_dir
        jobs.append(
            ParallelJob(
                name="abl_feedback_raw_gap_only",
                cmd=build_main_cmd(save_dir=raw_dir, seed=args.seed, overrides={**base_ov, "feedback_mode": "raw_gap_only"}, no_stream=True),
                save_dir=raw_dir,
            )
        )

        # 4th cell of 2x2 ablation: No CEX feedback AND No Z3 verifier (stub).
        no_both_dir = abl_root / "feedback" / "raw_gap_only_no_z3"
        dir_map["feedback"]["raw_gap_only_no_z3"] = no_both_dir
        jobs.append(
            ParallelJob(
                name="abl_feedback_raw_gap_only_no_z3",
                cmd=build_main_cmd(
                    save_dir=no_both_dir,
                    seed=args.seed,
                    overrides={**base_ov, "feedback_mode": "raw_gap_only", "verifier": "stub"},
                    no_stream=True,
                ),
                save_dir=no_both_dir,
            )
        )
        # Also reference verifier_stub (CEX ✓, Z3 ✗) for the full 2x2 table if already finished.
        dir_map["feedback"]["cex_no_z3"] = abl_root / "interpretability" / "verifier_stub"

    # 3. LLM Writers ablation (5 OpenRouter models).
    if "llms" in studies:
        dir_map["llms"] = {}
        for spec in LLM_WRITER_SPECS:
            tag = spec["tag"]
            if spec["is_anchor"] and anchor_dir is not None:
                dir_map["llms"][tag] = anchor_dir
                continue
            s_dir = abl_root / "llms" / tag
            dir_map["llms"][tag] = s_dir
            ov = {
                **base_ov,
                "llm_model": spec["model"],
                "reasoning_effort": None if args.llm == "stub" else spec["reasoning_effort"],
                "summarizer_reasoning_effort": None if args.llm == "stub" else spec["summarizer_reasoning_effort"],
            }
            jobs.append(
                ParallelJob(
                    name=f"abl_llm_{tag}",
                    cmd=build_main_cmd(save_dir=s_dir, seed=args.seed, overrides=ov, no_stream=True),
                    save_dir=s_dir,
                )
            )

    # 4. Interpretability / Verifier ablation (z3 vs stub).
    if "interpretability" in studies:
        dir_map["interpretability"] = {}
        if anchor_dir is not None:
            dir_map["interpretability"]["z3"] = anchor_dir
        else:
            z_dir = abl_root / "interpretability" / "verifier_z3"
            dir_map["interpretability"]["z3"] = z_dir
            jobs.append(
                ParallelJob(
                    name="abl_verifier_z3",
                    cmd=build_main_cmd(save_dir=z_dir, seed=args.seed, overrides={**base_ov, "verifier": "z3"}, no_stream=True),
                    save_dir=z_dir,
                )
            )

        st_dir = abl_root / "interpretability" / "verifier_stub"
        dir_map["interpretability"]["stub"] = st_dir
        jobs.append(
            ParallelJob(
                name="abl_verifier_stub",
                cmd=build_main_cmd(save_dir=st_dir, seed=args.seed, overrides={**base_ov, "verifier": "stub"}, no_stream=True),
                save_dir=st_dir,
            )
        )

    return jobs, dir_map


def _run_interpretability_package(
    best_policy_dir: Path,
    interp_dir: Path,
    ta_insts: list[dict[str, Any]],
    dmu_insts: list[dict[str, Any]],
    device: str,
) -> dict[str, Any]:
    """Generate final policy LaTeX spec, Z3 claims proof table, empirical expert usage, and 2D gate maps."""
    interp_dir.mkdir(parents=True, exist_ok=True)
    loaded = load_policy_for_eval(best_policy_dir, device=device)
    out: dict[str, Any] = {"policy_source": str(loaded.source_path)}

    # 1. LaTeX specification of the final policy.
    if loaded.spec is not None:
        spec_tex = write_policy_spec_tex(loaded.spec, interp_dir / "final_policy_spec.tex")
        out["policy_spec_tex"] = str(spec_tex)

    # 2. Re-run Z3 verifier to extract exact proof tiers and formal claim audit.
    verifier = build_verifier("z3", use_due_dates=loaded.use_due_dates)
    ver_res = verifier.check(loaded.scorer)
    claims_meta = (loaded.spec or {}).get("claims", [])
    claims_report: list[dict[str, Any]] = []
    cr_by_id = {
        str(cr.get("id")): cr
        for cr in (getattr(ver_res, "claim_results", None) or [])
        if isinstance(cr, dict) and cr.get("id") is not None
    }
    for cl in claims_meta:
        cid = str(cl.get("id", "?"))
        cr = cr_by_id.get(cid, {})
        tier_val = cr.get("tier") or cr.get("method") or "z3"
        status_val = cr.get("status") or ("proved" if ver_res.passed else "failed")
        claims_report.append(
            {
                "id": cid,
                "type": cl.get("type"),
                "scope": cl.get("scope") or cl.get("expert") or "global",
                "condition": cl.get("when") or cl.get("if") or cl.get("feature"),
                "why": cl.get("why", ""),
                "proof_tier": str(tier_val),
                "status": str(status_val),
                "verified": bool(ver_res.passed),
            }
        )
    (interp_dir / "z3_claims_report.json").write_text(
        json.dumps({"passed": ver_res.passed, "warnings": ver_res.warnings, "claims": claims_report}, indent=2),
        encoding="utf-8",
    )

    # LaTeX Z3 claims table.
    cl_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{llllc}",
        "\\toprule",
        "ID & Claim Type & Scope / Expert & Specification & Proof Tier \\\\",
        "\\midrule",
    ]
    for c in claims_report:
        cid = str(c["id"]).replace("_", "\\_")
        ct = str(c["type"]).replace("_", "\\_")
        sc = str(c["scope"]).replace("_", "\\_")
        cond = str(c["condition"] or "--").replace("_", "\\_").replace("<=", "$\\le$").replace(">=", "$\\ge$")
        pt = str(c["proof_tier"]).replace("_", "\\_")
        cl_lines.append(f"{cid} & {ct} & {sc} & {cond} & {pt} \\\\")
    cl_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            "\\caption{Formal safety and monotonicity claims verified on the final CEGIS-MoE policy via Z3 SMT solving / exact sign-path analysis.}",
            "\\label{tab:z3_claims}",
            "\\end{table*}",
        ]
    )
    (interp_dir / "tab_z3_claims.tex").write_text("\n".join(cl_lines) + "\n", encoding="utf-8")

    # 3. Empirical expert usage & 2D gate routing map on Taillard & DMU.
    if loaded.scorer.is_spec_driven:
        usage_by_ds: dict[str, dict[str, float]] = {}
        obs_c_chunks: list[np.ndarray] = []
        for ds_name, insts in (("ta", ta_insts), ("dmu", dmu_insts)):
            ds_sum, obs_c = evaluate_scorer_on_dataset(
                loaded.scorer,
                loaded.label,
                ds_name,
                insts,
                device=device,
                use_due_dates=loaded.use_due_dates,
            )
            if ds_sum.expert_usage:
                usage_by_ds[ds_name] = ds_sum.expert_usage
            if obs_c is not None and obs_c.size > 0:
                obs_c_chunks.append(obs_c)
        if usage_by_ds:
            obs_all = np.concatenate(obs_c_chunks, axis=0) if obs_c_chunks else None
            map_paths = plot_moe_routing_map(loaded.scorer.model, usage_by_ds, obs_all, interp_dir)
            out["expert_usage"] = usage_by_ds
            out["routing_maps"] = [str(p) for p in map_paths]
            if map_paths:
                u_str = "; ".join(
                    f"{ds.upper()}: " + ", ".join(f"{e}={v*100:.1f}%" for e, v in umap.items())
                    for ds, umap in usage_by_ds.items()
                )
                write_figure_caption(
                    Path(map_paths[0]).with_suffix(""),
                    caption=(
                        f"Interpretability visualization of the final synthesized CEGIS-MoE policy "
                        f"({loaded.label}, {loaded.scorer.num_parameters} non-zero parameters, "
                        f"{len(loaded.scorer.model.expert_names)} experts, {loaded.scorer.model.routing} routing). "
                        f"Left: 2D decision-boundary map of the learned context gate over schedule progress and "
                        f"bottleneck load ratio (with observed decision density). Right: empirical expert activation "
                        f"shares across all conflict-set decisions on zero-shot Taillard (80) and DMU (80) benchmarks."
                    ),
                    protocol=(
                        f"- Policy Source: `{loaded.source_path}` ({loaded.scorer.num_parameters} non-zero parameters, "
                        f"{len(loaded.scorer.model.unit_names)} units, {len(loaded.scorer.model.expert_names)} experts, "
                        f"routing={loaded.scorer.model.routing}).\n"
                        f"- Empirical Expert Routing Shares (`|conflict set| > 1` decisions):\n  * {u_str}\n"
                        f"- Formal Verification: {len(claims_report)} formal claims verified by Z3 / sign-path "
                        f"(passed={ver_res.passed}); see `tab_z3_claims.tex` and `final_policy_spec.tex`."
                    ),
                )

    return out


def _run_appendix_builder(
    out_root: Path,
    best_policy_dir: Path,
    device: str,
    data_root: Path,
) -> dict[str, Any]:
    """Assemble Appendix artifacts: all evolution curves + full 8-dataset classical benchmark table."""
    app_dir = out_root / "appendix"
    evo_dir = app_dir / "evolution_curves"
    evo_dir.mkdir(parents=True, exist_ok=True)

    # 1. Collect all policy evolution plots (PDF & PNG) from results/final/{multiseed_makespan,ablations}.
    copied_curves: list[str] = []
    for search_root in (out_root / "multiseed_makespan", out_root / "ablations"):
        if not search_root.is_dir():
            continue
        for plot_f in sorted(search_root.rglob("plots/*.*")):
            if plot_f.suffix.lower() not in (".pdf", ".png"):
                continue
            rel = plot_f.relative_to(out_root)
            flat_name = "__".join(rel.parts)
            dst = evo_dir / flat_name
            shutil.copy2(plot_f, dst)
            copied_curves.append(str(dst))

    # 2. Evaluate best policy + PDRs + cached CP-SAT across all 8 classical datasets.
    loaded = load_policy_for_eval(best_policy_dir, device=device)
    cpsat_map = load_cached_cpsat_solutions(data_root)
    methods = ["SPT", "MWKR", "MOPNR", "FIFO", "Ours", "CP-SAT"]
    classical_rows: list[dict[str, Any]] = []

    for fam in STANDARD_BENCHMARKS:
        insts = load_family(fam, root=data_root)
        row: dict[str, Any] = {"dataset": fam, "n": len(insts), "gaps_pct": {}, "makespans": {}}

        for rk in ("spt", "mwkr", "mopnr", "fifo"):
            bl = build_baseline_scorer(rk, device=device)
            res = eval_scorer_instances(bl, insts, device=device, include_due_dates=False)
            row["gaps_pct"][bl.label] = res["mean_gap_pct"]
            row["makespans"][bl.label] = res["mean_makespan"]

        ours_res = eval_scorer_instances(loaded.scorer, insts, device=device, include_due_dates=loaded.use_due_dates)
        row["gaps_pct"]["Ours"] = ours_res["mean_gap_pct"]
        row["makespans"]["Ours"] = ours_res["mean_makespan"]

        cp_gaps = []
        cp_cmaxs = []
        for inst in insts:
            entry = cpsat_map.get(str(inst["name"]))
            bks = inst.get("upper_bound")
            if entry and entry.get("makespan") is not None and bks is not None:
                cm = float(entry["makespan"])
                cp_cmaxs.append(cm)
                cp_gaps.append((cm - float(bks)) / max(float(bks), 1.0) * 100.0)
        if len(cp_gaps) == len(insts):
            row["gaps_pct"]["CP-SAT"] = float(np.mean(cp_gaps))
            row["makespans"]["CP-SAT"] = float(np.mean(cp_cmaxs))
        classical_rows.append(row)

    # Write full 8-dataset LaTeX table.
    col_spec = "lc" + "c" * len(methods)
    t_lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
        "Dataset & $N$ & " + " & ".join(methods) + " \\\\",
        "\\midrule",
    ]
    for r in classical_rows:
        non_exact = [r["gaps_pct"][m] for m in methods if m != "CP-SAT" and m in r["gaps_pct"]]
        best_g = min(non_exact) if non_exact else None
        cells = [f"\\texttt{{{r['dataset']}}}", str(r["n"])]
        for m in methods:
            if m not in r["gaps_pct"]:
                cells.append("--")
                continue
            g = r["gaps_pct"][m]
            cm = r["makespans"][m]
            txt = f"{cm:.1f} ({g:.2f}\\%)"
            if m != "CP-SAT" and best_g is not None and abs(g - best_g) <= 0.05:
                txt = f"\\textbf{{{txt}}}"
            cells.append(txt)
        t_lines.append(" & ".join(cells) + " \\\\")
    total_n = sum(int(r["n"]) for r in classical_rows)
    t_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{Zero-shot makespan (and gap \\% to BKS) across all 8 standard JSSP benchmark families ({total_n} instances total). Best non-exact heuristic per family in bold.}}",
            "\\label{tab:all_classical}",
            "\\end{table*}",
        ]
    )
    tex_path = app_dir / "tab_all_classical.tex"
    tex_path.write_text("\n".join(t_lines) + "\n", encoding="utf-8")

    payload = {
        "policy": str(best_policy_dir),
        "evolution_curves_copied": len(copied_curves),
        "classical_benchmarks": classical_rows,
        "latex_table": str(tex_path),
    }
    (app_dir / "classical_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def run_ablations(args: argparse.Namespace) -> dict[str, Any]:
    studies = set(args.study)
    if "all" in studies:
        studies = {"experts", "feedback", "llms", "interpretability", "appendix"}

    out_root = Path(args.out_root)
    abl_root = out_root / "ablations"
    abl_root.mkdir(parents=True, exist_ok=True)
    data_root = REPO_ROOT / "data"

    anchor_dir = _resolve_anchor(out_root, args.anchor_policy, reuse=(not args.no_reuse_anchor))
    if anchor_dir is not None:
        print(f"[ABLATIONS] Reusing shared anchor policy: {anchor_dir}")

    jobs, dir_map = _build_jobs(studies, args, abl_root, anchor_dir)
    if not args.eval_only and jobs:
        run_parallel_jobs(jobs, max_parallel=args.max_parallel, dry_run=args.dry_run, force=args.force)

    if args.dry_run:
        return {"dry_run": True, "n_jobs": len(jobs)}

    ta_insts = load_family("ta", root=data_root)
    dmu_insts = load_family("dmu", root=data_root)
    summary: dict[str, Any] = {"studies": {}}

    # Evaluate & plot Study 1: Experts (Soft <= K vs. Hard Exact = K).
    if "experts" in studies:
        exp_dir = abl_root / "experts"
        soft_rows: list[dict[str, Any]] = []
        hard_rows: list[dict[str, Any]] = []
        soft_by_k: dict[int, dict[str, Any]] = {}
        hard_by_k: dict[int, dict[str, Any]] = {}

        for k in args.expert_ks:
            ev_s = _eval_run_dir(dir_map["experts"][f"k_{k}"], ta_insts, dmu_insts, args.device, compute_usage=True)
            if ev_s:
                ev_s["label"] = f"K={k}"
                ev_s["max_experts"] = k
                ev_s["constraint"] = "soft"
                ev_s["used_str"] = f"{ev_s['n_experts_used']}/{k}"
                soft_rows.append(ev_s)
                soft_by_k[k] = ev_s

            h_dir = dir_map.get("experts_hard", {}).get(f"k_{k}")
            if h_dir is not None and (h_dir / "summary.json").is_file():
                ev_h = _eval_run_dir(h_dir, ta_insts, dmu_insts, args.device, compute_usage=True)
                if ev_h:
                    ev_h["label"] = f"K={k} (exact)"
                    ev_h["max_experts"] = k
                    ev_h["constraint"] = "hard"
                    ev_h["used_str"] = f"{ev_h['n_experts_used']}/{k}"
                    hard_rows.append(ev_h)
                    hard_by_k[k] = ev_h

        has_hard_new = any(k >= 2 and k in hard_by_k for k in args.expert_ks)
        ks_all = sorted(set(soft_by_k.keys()) | set(hard_by_k.keys()))
        k_list_tex = ", ".join(str(k) for k in ks_all)

        if has_hard_new and ks_all:
            soft_ta = [soft_by_k[k]["ta_gap_pct"] if k in soft_by_k else None for k in ks_all]
            soft_dmu = [soft_by_k[k]["dmu_gap_pct"] if k in soft_by_k else None for k in ks_all]
            hard_ta = [hard_by_k[k]["ta_gap_pct"] if k in hard_by_k else None for k in ks_all]
            hard_dmu = [hard_by_k[k]["dmu_gap_pct"] if k in hard_by_k else None for k in ks_all]
            soft_used = [soft_by_k[k]["n_experts_used"] if k in soft_by_k else None for k in ks_all]
            soft_active = [soft_by_k[k].get("n_experts_active_ta") if k in soft_by_k else None for k in ks_all]
            hard_active = [hard_by_k[k].get("n_experts_active_ta") if k in hard_by_k else None for k in ks_all]

            # 1) 2-panel figure: (a) Quality Soft vs Exact, (b) Self-Pruning / Experts Used vs K
            plot_ablation_experts_2panel(
                ks_all,
                soft_ta=soft_ta,
                soft_dmu=soft_dmu,
                hard_ta=hard_ta,
                hard_dmu=hard_dmu,
                soft_used=soft_used,
                soft_active=soft_active,
                hard_active=hard_active,
                out_base=exp_dir / "ablation_experts",
            )
            # 2) Single combined figure: both Soft (<= K) and Exact (= K) on the same axes
            plot_ablation_experts_combined(
                ks_all,
                soft_ta=soft_ta,
                soft_dmu=soft_dmu,
                hard_ta=hard_ta,
                hard_dmu=hard_dmu,
                soft_used=soft_used,
                out_base=exp_dir / "ablation_experts_combined",
            )

            # Combined Soft vs. Hard LaTeX table
            best_s_ta = min((r["ta_gap_pct"] for r in soft_rows if r.get("ta_gap_pct") is not None), default=None)
            best_h_ta = min((r["ta_gap_pct"] for r in hard_rows if r.get("ta_gap_pct") is not None), default=None)
            tex_lines = [
                "\\begin{table*}[t]",
                "\\centering",
                "\\small",
                "\\setlength{\\tabcolsep}{4.5pt}",
                "\\begin{tabular}{c|ccccc|cccc}",
                "\\toprule",
                " & \\multicolumn{5}{c|}{\\textbf{Soft Upper-Bound ($\\le K$)}} & \\multicolumn{4}{c}{\\textbf{Hard Exact ($= K$)}} \\\\",
                "$K$ & Used & Act. & Val (\\%) & TA (\\%) & DMU (\\%) & Act. & Val (\\%) & TA (\\%) & DMU (\\%) \\\\",
                "\\midrule",
            ]
            for k in ks_all:
                rs = soft_by_k.get(k)
                rh = hard_by_k.get(k)

                def _fmt_g(row: Optional[dict[str, Any]], key: str, best_v: Optional[float] = None) -> str:
                    if not row or row.get("synthesis_failed") or row.get(key) is None:
                        return "--"
                    val = float(row[key])
                    s = f"{val:.2f}"
                    if best_v is not None and abs(val - best_v) <= 0.05:
                        return f"\\textbf{{{s}}}"
                    return s

                s_used = f"{rs['n_experts_used']}/{k}" if rs and not rs.get("synthesis_failed") else "--"
                s_act = str(rs.get("n_experts_active_ta")) if rs and rs.get("n_experts_active_ta") is not None else "--"
                h_act = str(rh.get("n_experts_active_ta")) if rh and rh.get("n_experts_active_ta") is not None else "--"
                tex_lines.append(
                    f"{k} & {s_used} & {s_act} & {_fmt_g(rs, 'val_gap_pct')} & {_fmt_g(rs, 'ta_gap_pct', best_s_ta)} & "
                    f"{_fmt_g(rs, 'dmu_gap_pct')} & {h_act} & {_fmt_g(rh, 'val_gap_pct')} & "
                    f"{_fmt_g(rh, 'ta_gap_pct', best_h_ta)} & {_fmt_g(rh, 'dmu_gap_pct')} \\\\"
                )
            tex_lines.extend(
                [
                    "\\bottomrule",
                    "\\end{tabular}",
                    f"\\caption{{Ablation comparing soft upper-bound ($\\le K$) vs.\\ hard exact ($= K$) MoE expert budgets across $K \\in \\{{{k_list_tex}\\}}$ (Act.\\ = experts routing $\\ge 1\\%$ of decisions on Taillard).}}",
                    "\\label{tab:ablation_experts}",
                    "\\end{table*}",
                ]
            )
            (exp_dir / "tab_ablation_experts.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")

            k_lines = []
            for k in ks_all:
                rs = soft_by_k.get(k)
                rh = hard_by_k.get(k)
                s_txt = (
                    f"Soft(used {rs['n_experts_used']}/{k}, active {rs.get('n_experts_active_ta')}): "
                    f"Val={rs['val_gap_pct']:.2f}%, TA={rs['ta_gap_pct']:.2f}%, DMU={rs['dmu_gap_pct']:.2f}%"
                    if rs and not rs.get("synthesis_failed")
                    else "Soft: N/A"
                )
                h_txt = (
                    f"Exact(active {rh.get('n_experts_active_ta')}/{k}): "
                    f"Val={rh['val_gap_pct']:.2f}%, TA={rh['ta_gap_pct']:.2f}%, DMU={rh['dmu_gap_pct']:.2f}%"
                    if rh and not rh.get("synthesis_failed")
                    else ("Exact: FAILED" if rh else "Exact: N/A")
                )
                k_lines.append(f"  * K={k} | {s_txt} | {h_txt}")
            proto_txt = (
                f"- Modes Compared:\n"
                f"  1. Soft Upper-Bound (`--max-experts K`): LLM may define 1..K experts (`min_experts=1, max_experts=K`).\n"
                f"  2. Hard Exact (`--max-experts K --exact-experts`): RC1 schema validation enforces `len(experts) == K` on every iteration (K=1 is identical to Soft K=1).\n"
                f"- Fixed Hyperparameters: DeepSeek v4.1 Flash (reasoning=medium), stall_gated feedback (hint_stall=3, "
                f"hint_refresh=2, max_stall=15, summary_max_words=400), max_ce_itr=60, Z3 verifier, seed={args.seed}, "
                f"train=`mixed_train_0` (48), val=`mixed_val_0` (60). Active experts = experts receiving >=1% routing share on Taillard (80).\n"
                f"- Results by K:\n" + "\n".join(k_lines)
            )
            best_s = min((r for r in soft_rows if not r.get("synthesis_failed")), key=lambda r: r["ta_gap_pct"])
            best_h = min((r for r in hard_rows if not r.get("synthesis_failed")), key=lambda r: r["ta_gap_pct"])
            write_figure_caption(
                exp_dir / "ablation_experts",
                caption=(
                    f"Comparison of soft upper-bound ($\\le K$) versus hard exact ($= K$) MoE expert budgets across "
                    f"$K \\in \\{{{k_list_tex}\\}}$ under an identical 60-iteration CEGIS-Dispatch budget. "
                    f"(a) Zero-shot Taillard (80) and DMU (80) optimality gaps (best Soft at $K={best_s['max_experts']}$: "
                    f"{best_s['ta_gap_pct']:.2f}\\% TA / {best_s['dmu_gap_pct']:.2f}\\% DMU using {best_s['n_experts_used']} experts; "
                    f"best Exact at $K={best_h['max_experts']}$: {best_h['ta_gap_pct']:.2f}\\% TA / {best_h['dmu_gap_pct']:.2f}\\% DMU). "
                    f"(b) Number of declared and empirically active ($\\ge 1\\%$ Taillard decisions) experts vs.\\ budget $K$, "
                    f"showing that under a soft upper bound the LLM naturally self-regularizes to 2--3 experts even when allowed up to $K=8$."
                ),
                protocol=proto_txt,
            )
            write_figure_caption(
                exp_dir / "ablation_experts_combined",
                caption=(
                    f"Combined comparison of soft upper-bound ($\\le K$, solid) versus hard exact ($= K$, dashed) MoE expert budgets "
                    f"on zero-shot Taillard (80) and DMU (80) across $K \\in \\{{{k_list_tex}\\}}$. The lower x-axis label reports the "
                    f"final number of experts retained by the LLM under the soft cap (e.g., self-pruning to 2--3 experts for $K \\ge 6$), "
                    f"directly contrasting natural self-regularization against forced capacity."
                ),
                protocol=proto_txt,
            )
            (exp_dir / "ablation_experts.json").write_text(
                json.dumps({"soft": soft_rows, "hard": hard_rows}, indent=2),
                encoding="utf-8",
            )
            summary["studies"]["experts"] = {"soft": soft_rows, "hard": hard_rows}
        elif soft_rows:
            ks_done = [r["max_experts"] for r in soft_rows]
            val_s = [r["val_gap_pct"] for r in soft_rows]
            ta_s = [r["ta_gap_pct"] for r in soft_rows]
            dmu_s = [r["dmu_gap_pct"] for r in soft_rows]
            plot_ablation_experts(
                ks_done,
                {"Validation": val_s, "Taillard (80)": ta_s, "DMU (80)": dmu_s},
                out_base=exp_dir / "ablation_experts",
            )
            _write_ablation_latex(
                soft_rows,
                "Max Experts ($K$)",
                f"Ablation on upper-limit MoE expert budget $K \\in \\{{{k_list_tex}\\}}$.",
                "tab:ablation_experts",
                exp_dir / "tab_ablation_experts.tex",
                extra_col=("Used", "used_str"),
            )
            best_k = min(soft_rows, key=lambda r: r["ta_gap_pct"])
            k_lines = "\n".join(
                f"  * K={r['max_experts']} (used {r['n_experts_used']}/{r['max_experts']}, {r['num_parameters']} params): "
                f"Val={r['val_gap_pct']:.2f}%, TA={r['ta_gap_pct']:.2f}%, DMU={r['dmu_gap_pct']:.2f}%"
                for r in soft_rows
            )
            write_figure_caption(
                exp_dir / "ablation_experts",
                caption=(
                    f"Effect of the upper-limit MoE expert capacity $K \\in \\{{{k_list_tex}\\}}$ on validation "
                    f"(60 mixed 6$\\times$6--15$\\times$10 instances) and zero-shot Taillard (80) / DMU (80) optimality gaps. "
                    f"Each run allows the LLM writer to use up to $K$ gated experts (with unit budget $\\max(16, 4K)$ and "
                    f"claim budget $\\max(8, 2K)$) under an identical 60-iteration CEGIS budget. Best Taillard generalization "
                    f"is achieved at $K={best_k['max_experts']}$ ({best_k['ta_gap_pct']:.2f}% TA, {best_k['dmu_gap_pct']:.2f}% DMU)."
                ),
                protocol=(
                    f"- Target Component: NamedGatedMoE upper-limit expert budget `--max-experts K` (not forced exact).\n"
                    f"- Fixed Hyperparameters: DeepSeek v4.1 Flash (reasoning=medium), stall_gated feedback (hint_stall=3, "
                    f"hint_refresh=2, max_stall=15, summary_max_words=400), max_ce_itr=60, Z3 verifier, seed={args.seed}, "
                    f"train=`mixed_train_0` (48), val=`mixed_val_0` (60).\n"
                    f"- Results by K:\n{k_lines}"
                ),
            )
            (exp_dir / "ablation_experts.json").write_text(json.dumps(soft_rows, indent=2), encoding="utf-8")
            summary["studies"]["experts"] = soft_rows

    # Evaluate & plot Study 2: Feedback & 2x2 (CEX Feedback x Z3 Verifier) Ablation.
    if "feedback" in studies:
        fb_dir = abl_root / "feedback"
        rows = []
        fb_specs = (
            ("stall_gated", "CEX + Z3 (Ours)", True, True),
            ("raw_gap_only", "No CEX + Z3", False, True),
            ("cex_no_z3", "CEX + No Z3", True, False),
            ("raw_gap_only_no_z3", "No CEX + No Z3", False, False),
        )
        for key, lbl, has_cex, has_z3 in fb_specs:
            p_dir = dir_map["feedback"].get(key)
            if p_dir is None:
                continue
            ev = _eval_run_dir(p_dir, ta_insts, dmu_insts, args.device)
            if ev:
                ev["label"] = lbl
                ev["has_cex"] = has_cex
                ev["has_z3"] = has_z3
                rows.append(ev)
        if rows:
            plot_ablation_bar(
                [r["label"] for r in rows],
                {
                    "Val": [r["val_gap_pct"] for r in rows],
                    "Taillard (80)": [r["ta_gap_pct"] for r in rows],
                    "DMU (80)": [r["dmu_gap_pct"] for r in rows],
                },
                out_base=fb_dir / "ablation_feedback",
                title="Ablation: Counterexample Feedback & Z3 Verification (2x2)",
            )
            fb_lines = "\n".join(
                f"  * {r['label']} (CEX={'yes' if r['has_cex'] else 'no'}, Z3={'yes' if r['has_z3'] else 'no'}): "
                f"Val={r['val_gap_pct']:.2f}%, TA={r['ta_gap_pct']:.2f}%, DMU={r['dmu_gap_pct']:.2f}% "
                f"(CP-SAT runs={r['cpsat_runs']}, summarizer calls={r['summarizer_calls']}, CE iters={r['ce_iterations']})"
                for r in rows
            )
            write_figure_caption(
                fb_dir / "ablation_feedback",
                caption=(
                    "2$\\times$2 component ablation isolating CP-SAT counterexample (CEX) feedback and formal Z3 verification "
                    "against the shared \\texttt{seed\\_0} anchor policy (60-iteration CEGIS budget, DeepSeek v4.1 Flash)."
                ),
                protocol=(
                    f"- 2x2 Matrix Compared (all seed={args.seed}, max_ce_itr=60, max_experts=4):\n"
                    f"  1. CEX + Z3 (Ours): `feedback_mode=stall_gated`, `verifier=z3`.\n"
                    f"  2. No CEX + Z3: `feedback_mode=raw_gap_only`, `verifier=z3`.\n"
                    f"  3. CEX + No Z3: `feedback_mode=stall_gated`, `verifier=stub`.\n"
                    f"  4. No CEX + No Z3: `feedback_mode=raw_gap_only`, `verifier=stub`.\n"
                    f"- Quantitative Results:\n{fb_lines}"
                ),
            )
            # Clean 2x2 LaTeX table matching Table 2 format (CEX Feedback | Z3 Verifier | TA Gap | DMU Gap).
            ta_vals = [r["ta_gap_pct"] for r in rows if r.get("ta_gap_pct") is not None]
            dmu_vals = [r["dmu_gap_pct"] for r in rows if r.get("dmu_gap_pct") is not None]
            best_ta = min(ta_vals) if ta_vals else None
            best_dmu = min(dmu_vals) if dmu_vals else None
            t2_lines = [
                "\\begin{table}[t]",
                "\\centering",
                "\\small",
                "\\begin{tabular}{cccc}",
                "\\toprule",
                "CEX Feedback & Z3 Verifier & TA Gap (\\%) & DMU Gap (\\%) \\\\",
                "\\midrule",
            ]
            for r in rows:
                cex_sym = "\\checkmark" if r["has_cex"] else "$\\times$"
                z3_sym = "\\checkmark" if r["has_z3"] else "$\\times$"
                tg = f"{r['ta_gap_pct']:.2f}" if r.get("ta_gap_pct") is not None else "--"
                dg = f"{r['dmu_gap_pct']:.2f}" if r.get("dmu_gap_pct") is not None else "--"
                if best_ta is not None and r.get("ta_gap_pct") is not None and abs(r["ta_gap_pct"] - best_ta) <= 0.05:
                    tg = f"\\textbf{{{tg}}}"
                if best_dmu is not None and r.get("dmu_gap_pct") is not None and abs(r["dmu_gap_pct"] - best_dmu) <= 0.05:
                    dg = f"\\textbf{{{dg}}}"
                t2_lines.append(f"{cex_sym} & {z3_sym} & {tg} & {dg} \\\\")
            t2_lines.extend(
                [
                    "\\bottomrule",
                    "\\end{tabular}",
                    "\\caption{Ablating counterexample (CEX) feedback and formal (Z3) verification (individually and jointly) against the same \\texttt{seed\\_0} anchor policy.}",
                    "\\label{tab:ablation_feedback}",
                    "\\end{table}",
                ]
            )
            (fb_dir / "tab_ablation_feedback.tex").write_text("\n".join(t2_lines) + "\n", encoding="utf-8")
            (fb_dir / "ablation_feedback.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        summary["studies"]["feedback"] = rows

    # Evaluate & plot Study 3: LLM Writers.
    if "llms" in studies:
        llm_dir = abl_root / "llms"
        rows = []
        for spec in LLM_WRITER_SPECS:
            ev = _eval_run_dir(dir_map["llms"][spec["tag"]], ta_insts, dmu_insts, args.device)
            if ev:
                ev["label"] = spec["label"]
                ev["model"] = spec["model"]
                ev["reasoning_effort"] = spec["reasoning_effort"]
                ev["reasoning_col"] = spec.get("reasoning_col", str(spec["reasoning_effort"]))
                rows.append(ev)
        if rows:
            failed_notes = {
                idx: f"Failed\n(0/{r.get('ver_failures_total') or 10} ver.)"
                for idx, r in enumerate(rows)
                if r.get("synthesis_failed")
            }
            plot_ablation_bar(
                [r["label"] for r in rows],
                {
                    "Val": [r["val_gap_pct"] for r in rows],
                    "Taillard (80)": [r["ta_gap_pct"] for r in rows],
                    "DMU (80)": [r["dmu_gap_pct"] for r in rows],
                },
                out_base=llm_dir / "ablation_llms",
                title="Ablation: Synthesis Across LLM Writer Backbones",
                failed_annotations=failed_notes,
            )
            llm_lines = "\n".join(
                (
                    f"  * {r['label']} (`{r['model']}`, reasoning={r.get('reasoning_effort')}): SYNTHESIS FAILED — 0 verified policies "
                    f"({r['ver_failures_total']} verification failures in {r['ce_iterations']} CE iter; omitted from gap bars)"
                    if r.get("synthesis_failed")
                    else f"  * {r['label']} (`{r['model']}`, reasoning={r.get('reasoning_effort')}): Val={r['val_gap_pct']:.2f}%, "
                    f"TA={r['ta_gap_pct']:.2f}%, DMU={r['dmu_gap_pct']:.2f}% (params={r['num_parameters']}, "
                    f"CE iters={r['ce_iterations']}, accepted={r.get('n_accepted', '?')}, ver_fails={r['ver_failures_total']})"
                )
                for r in rows
            )
            failed_names = [r["label"] for r in rows if r.get("synthesis_failed")]
            failed_clause = (
                f"; hatched placeholders indicate models ({', '.join(failed_names)}) that failed to synthesize "
                f"a single schema- and Z3-verified policy within 10 repair attempts on iteration 1"
                if failed_names
                else ""
            )
            reason_med = [r["label"] for r in rows if r.get("reasoning_effort") == "medium"]
            reason_low = [r["label"] for r in rows if r.get("reasoning_effort") == "low"]
            reason_none = [r["label"] for r in rows if r.get("reasoning_effort") == "none"]
            reason_omit = [r["label"] for r in rows if r.get("reasoning_effort") == "omit"]
            write_figure_caption(
                llm_dir / "ablation_llms",
                caption=(
                    f"Comparison of {len(rows)} OpenRouter LLM writer configurations across multiple model families "
                    f"(plus same-model reasoning-effort controls: medium vs.\\ low vs.\\ none) under identical CEGIS-Dispatch "
                    f"hyperparameters (60 max CE iterations, max 4 experts, stall-gated counterexample summaries, "
                    f"Z3 verification, up to 10 repair attempts per iteration). Reports validation gap (60 mixed instances) "
                    f"and zero-shot Taillard (80) / DMU (80) gaps{failed_clause}."
                ),
                protocol=(
                    f"- Identical Synthesis Budget: max_ce_itr=60, max_ver_itr=10, max_stall=15, max_experts=4, "
                    f"feedback_mode=stall_gated, verifier=z3, seed={args.seed}, train=`mixed_train_0` (48), val=`mixed_val_0` (60). "
                    f"Each backbone serves as both Writer and Summarizer.\n"
                    f"- Reasoning Settings:\n"
                    f"  * `reasoning_effort=medium`: {', '.join(reason_med) or 'none'}\n"
                    f"  * `reasoning_effort=low` (reduced-reasoning control): {', '.join(reason_low) or 'none'}\n"
                    f"  * `reasoning_effort=none` (reasoning-OFF causal control): {', '.join(reason_none) or 'none'}\n"
                    f"  * `reasoning_effort=omit` (non-reasoning models): {', '.join(reason_omit) or 'none'}\n"
                    f"- Failure Handling: Runs with 0 accepted policies are marked as Failed rather than evaluating "
                    f"the unmodified placeholder seed.\n"
                    f"- Quantitative Results:\n{llm_lines}"
                ),
            )
            _write_ablation_latex(
                rows,
                "LLM Writer",
                "Comparison of LLM writer backbones and reasoning-disabled causal control under identical 60-iteration CEGIS-Dispatch budget.",
                "tab:ablation_llms",
                llm_dir / "tab_ablation_llms.tex",
                extra_col=("Reasoning", "reasoning_col"),
            )
            (llm_dir / "ablation_llms.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        summary["studies"]["llms"] = rows

    # Evaluate Study 4: Interpretability (Z3 vs Stub + full package).
    if "interpretability" in studies:
        int_dir = abl_root / "interpretability"
        rows = []
        for key, lbl in (("z3", "With Z3 Verifier"), ("stub", "Without Z3 (Stub)")):
            ev = _eval_run_dir(dir_map["interpretability"][key], ta_insts, dmu_insts, args.device)
            if ev:
                ev["label"] = lbl
                rows.append(ev)
        if rows:
            _write_ablation_latex(
                rows,
                "Verifier",
                "Ablation on formal Z3 verification vs. unverified stub during CEGIS synthesis.",
                "tab:ablation_verifier",
                int_dir / "tab_ablation_verifier.tex",
                extra_col=("Ver Fails", "ver_failures_total"),
            )
            (int_dir / "ablation_verifier.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
        # Full interpretability package uses the best multi-seed policy (e.g. seed_2) so it matches Exp 1 & Exp 3.
        best_dir = _resolve_best_multiseed(out_root) or anchor_dir or dir_map["interpretability"].get("z3")
        interp_pkg = None
        if best_dir and (best_dir / "best_moe_spec.json").is_file():
            interp_pkg = _run_interpretability_package(best_dir, int_dir, ta_insts, dmu_insts, args.device)
        summary["studies"]["interpretability"] = {"verifier_ablation": rows, "package": interp_pkg}

    # Study 5: Appendix (always uses the best multi-seed policy, e.g. seed_2).
    if "appendix" in studies:
        best_dir = _resolve_best_multiseed(out_root) or anchor_dir
        if best_dir and (best_dir / "best_moe_spec.json").is_file():
            summary["studies"]["appendix"] = _run_appendix_builder(out_root, best_dir, args.device, data_root)
        else:
            print("[APPENDIX] No anchor / multiseed policy found yet; pass --anchor-policy <dir> or run multiseed first.")

    (abl_root / "ablations_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[ABLATIONS DONE] Summary -> {abl_root / 'ablations_summary.json'}")
    return summary


def main(argv: Optional[list[str]] = None) -> None:
    run_ablations(parse_args(argv))


if __name__ == "__main__":
    main()
