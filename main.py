"""Main orchestration pipeline for CEGIS-Dispatch.

Connects the modular components:
- `utils.data`: dataset loading (`load_dataset`, `get_instance`)
- `scorer.py`: unified `Scorer` wrapper (`moe`, `mlp`, `trm`, `eql`)
- `llm.py`: LLM Weight-Space Programming writer (`propose_policy`, OpenRouter & Stub)
- `verifiers.py`: 4-step formal verifier (schema RC1 -> `scorer.compile()` -> Z3 claims RC2 + warnings)
- `simulator.py`: batched Giffler-Thompson simulator (`GTSim`, `SimulationResult`)
- `oracle.py`: CP-SAT binary-search trace checker (`OracleTraceChecker`, `CounterExample`, Stages A–E)
- `feedback.py`: attribution, clustering, and 3-layer LLM feedback report (`build_feedback_report`, Stages F–H)
"""

from __future__ import annotations

import argparse
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import torch

from feedback import (
    DEFAULT_MAX_REPORT_CHARS,
    DEFAULT_N_CLUSTERS,
    DEFAULT_N_REP,
    FeedbackReport,
    MinimalFeedback,
    build_feedback_report,
    build_minimal_feedback,
)
from llm import (
    DEFAULT_PROMPT_DIR,
    LLM_REGISTRY,
    BaseLLMWriter,
    HypothesisEntry,
    PolicyHistory,
    PolicyHistoryEntry,
    StubLLMWriter,
    build_llm_writer,
)
from models.moe import make_budget
from oracle import CounterExample, OracleTraceChecker
from scorer import MODEL_REGISTRY, Scorer
from simulator import GTSim, SimulationResult
from summarizer import (
    DEFAULT_SUMMARY_MAX_WORDS,
    BaseCounterexampleSummarizer,
    SummarizerResult,
    build_counterexample_summarizer,
)
from utils.async_eval import AsyncBenchmarkEvaluator, AsyncValPlotter
from utils.data import get_instance, load_dataset
from utils.eval_utils import BASELINE_SPECS, TARDINESS_BASELINE_LABELS, build_baseline_scorer
from utils.llm_utils import fetch_openrouter_credits, summarize_credit_delta
from utils.logger import ExperimentLogger, _diff_moe_specs, resolve_log_path
from utils.plotting import ExperimentPlotter, compute_optimal_mean_makespan
from verifiers import VERIFIER_REGISTRY, Verifier, build_verifier

MAX_ITR_VER_LOOP: int = 5
MAX_ITR_CE_LOOP: int = 10
MAX_STALL: int = 5
HINT_STALL: int = 3
HINT_REFRESH_EVERY: int = 4
MAX_LLM_ERRORS: int = 2
HISTORY_KEEP_ACCEPTED: int = 5
TARGET_GAP: float = 0.05
FEEDBACK_MODES: tuple[str, ...] = ("stall_gated", "always_summarized", "always_raw", "raw_gap_only")
OBJECTIVES: tuple[str, ...] = ("makespan", "tardiness")


@dataclass
class PipelineConfig:
    """Configuration for a full CEGIS-Dispatch run."""

    model_type: str = "moe"
    llm_type: str = "stub"
    llm_model: Optional[str] = None
    ollama_url: Optional[str] = None
    ollama_num_ctx: int = 16384
    prompt_dir: str = str(DEFAULT_PROMPT_DIR)
    train_path: str = "./data/mixed_train_0"
    val_path: str = "./data/mixed_val_0"
    use_due_dates: bool = False
    objective: str = "makespan"
    min_experts: int = 1
    max_experts: int = 4
    exact_experts: bool = False
    cpsat_workers: int = 8
    max_itr_ver_loop: int = MAX_ITR_VER_LOOP
    max_itr_ce_loop: int = MAX_ITR_CE_LOOP
    max_stall: int = MAX_STALL
    hint_stall: int = HINT_STALL
    hint_refresh_every: int = HINT_REFRESH_EVERY
    feedback_mode: str = "stall_gated"  # "stall_gated" | "always_summarized" | "always_raw"
    summary_max_words: int = DEFAULT_SUMMARY_MAX_WORDS
    summarizer_llm_type: Optional[str] = None
    summarizer_model: Optional[str] = None
    summarizer_reasoning_effort: Optional[str] = "low"
    max_llm_errors: int = MAX_LLM_ERRORS
    max_accepted_history: int = HISTORY_KEEP_ACCEPTED
    target_gap: float = TARGET_GAP
    verifier_type: str = "z3"
    device: str = "auto"
    seed: int = 0
    save_dir: Optional[str] = None
    log_file: Optional[str] = None
    max_cex_instances: Optional[int] = None
    n_clusters: int = DEFAULT_N_CLUSTERS
    n_rep: int = DEFAULT_N_REP
    max_report_chars: int = DEFAULT_MAX_REPORT_CHARS
    plot_baselines: list[str] = field(default_factory=lambda: ["mwkr", "mopnr", "fifo", "spt"])
    test_benchmark: Optional[str] = "ta"
    init_mode: str = "scratch"  # "scratch" (unbiased zero-seed CE 1) or "seed" (show default MoE seed)
    stream_llm: bool = True
    llm_total_timeout: Optional[float] = None
    reasoning_effort: Optional[str] = None
    verify_dataset_hashes: bool = True
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.target_gap < 0.0:
            raise ValueError(f"target_gap must be >= 0.0, got {self.target_gap}")
        if self.max_stall < 1:
            raise ValueError(f"max_stall must be >= 1, got {self.max_stall}")
        if self.hint_stall < 0:
            raise ValueError(f"hint_stall must be >= 0, got {self.hint_stall}")
        if self.hint_refresh_every < 0:
            raise ValueError(f"hint_refresh_every must be >= 0, got {self.hint_refresh_every}")
        if self.hint_stall > self.max_stall:
            self.hint_stall = self.max_stall
        if self.feedback_mode not in FEEDBACK_MODES:
            raise ValueError(
                f"feedback_mode must be one of {FEEDBACK_MODES}, got {self.feedback_mode!r}"
            )
        if self.summary_max_words < 20:
            raise ValueError(f"summary_max_words must be >= 20, got {self.summary_max_words}")
        if self.max_llm_errors < 1:
            raise ValueError(f"max_llm_errors must be >= 1, got {self.max_llm_errors}")
        if self.max_accepted_history < 1:
            raise ValueError(f"max_accepted_history must be >= 1, got {self.max_accepted_history}")
        if self.init_mode not in ("scratch", "seed"):
            raise ValueError(f"init_mode must be 'scratch' or 'seed', got {self.init_mode!r}")
        self.objective = str(self.objective).strip().lower()
        if self.objective not in OBJECTIVES:
            raise ValueError(f"objective must be one of {OBJECTIVES}, got {self.objective!r}")
        if self.objective == "tardiness":
            self.use_due_dates = True
        if self.max_experts < 1:
            raise ValueError(f"max_experts must be >= 1, got {self.max_experts}")
        if self.min_experts < 1 or self.min_experts > self.max_experts:
            raise ValueError(
                f"min_experts must satisfy 1 <= min_experts <= max_experts ({self.max_experts}), got {self.min_experts}"
            )
        if self.cpsat_workers < 1:
            raise ValueError(f"cpsat_workers must be >= 1, got {self.cpsat_workers}")


@dataclass
class PipelineResult:
    """Final artifacts and metrics returned by `run_cegis_pipeline`."""

    best_policy: dict[str, Any]
    best_weights: dict[str, Any]
    best_train_gap: float
    best_val_gap: float
    val_result: Optional[SimulationResult]
    ce_iterations: int
    ver_failures_total: int
    stall_counter: int
    history: list[dict[str, Any]]
    accepted_history: list[PolicyHistoryEntry] = field(default_factory=list)
    hypothesis_history: list[HypothesisEntry] = field(default_factory=list)
    converged: bool = False
    stopped_due_to_stall: bool = False
    log_path: Optional[Path] = None
    policy_log_path: Optional[Path] = None
    llm_input_log_path: Optional[Path] = None
    plot_paths: list[Path] = field(default_factory=list)
    baseline_makespans: dict[str, float] = field(default_factory=dict)
    credit_report: Optional[dict[str, Any]] = None
    test_benchmark_history: list[dict[str, Any]] = field(default_factory=list)
    cpsat_runs: int = 0
    summarizer_calls: int = 0


def load_split_instances(
    path: str | Path,
    verify: bool = True,
) -> list[dict[str, Any]]:
    """Load a dataset split via `utils.data.load_dataset` and materialize per-instance dicts."""
    data, records, _ = load_dataset(path, verify=verify)
    return [get_instance(data, records, i) for i in range(len(records))]


def run_cegis_pipeline(
    config: PipelineConfig,
    scorer: Optional[Scorer] = None,
    llm_writer: Optional[BaseLLMWriter | StubLLMWriter] = None,
    verifier: Optional[Verifier] = None,
    simulator: Optional[GTSim] = None,
    oracle_checker: Optional[OracleTraceChecker] = None,
    logger: Optional[ExperimentLogger] = None,
    summarizer: Optional[BaseCounterexampleSummarizer] = None,
) -> PipelineResult:
    """Execute the CEGIS-Dispatch synthesis loop with Z3 verification and val-based selection."""
    torch.manual_seed(config.seed)

    # 1. Load training and validation splits.
    train_instances = load_split_instances(config.train_path, verify=config.verify_dataset_hashes)
    val_instances = (
        load_split_instances(config.val_path, verify=config.verify_dataset_hashes)
        if config.val_path
        else []
    )

    # 2. Initialize Scorer and LLM Writer.
    if scorer is None:
        model_kwargs = {"use_due_dates": config.use_due_dates, **config.model_kwargs}
        if config.model_type.strip().lower() == "moe":
            if "budget" not in model_kwargs or model_kwargs["budget"] is None:
                model_kwargs["budget"] = make_budget(
                    config.max_experts,
                    exact_experts=config.exact_experts,
                    min_experts=config.min_experts,
                )
            model_kwargs.setdefault("k", min(2, int(config.max_experts)))
        scorer = Scorer(model_type=config.model_type, device=config.device, **model_kwargs)
    if llm_writer is None:
        llm_kwargs: dict[str, Any] = {}
        llm_key = config.llm_type.strip().lower()
        if llm_key in ("openrouter", "ollama"):
            llm_kwargs["stream"] = bool(config.stream_llm)
            if config.llm_total_timeout is not None:
                llm_kwargs["total_timeout"] = float(config.llm_total_timeout)
        if llm_key == "openrouter" and config.reasoning_effort is not None:
            llm_kwargs["reasoning_effort"] = config.reasoning_effort
        if llm_key == "ollama":
            llm_kwargs["base_url"] = config.ollama_url
            llm_kwargs["num_ctx"] = config.ollama_num_ctx
        llm_writer = build_llm_writer(
            llm_type=config.llm_type,
            prompt_dir=config.prompt_dir,
            model=config.llm_model,
            seed=config.seed,
            **llm_kwargs,
        )

    if summarizer is None and config.feedback_mode in ("stall_gated", "always_summarized"):
        writer_model_resolved = getattr(getattr(llm_writer, "config", None), "model", None) or config.llm_model
        writer_api_key = getattr(getattr(llm_writer, "config", None), "api_key", None)
        summarizer = build_counterexample_summarizer(
            writer_llm_type=config.llm_type,
            writer_model=writer_model_resolved,
            summarizer_llm_type=config.summarizer_llm_type,
            summarizer_model=config.summarizer_model,
            prompt_dir=config.prompt_dir,
            max_words=config.summary_max_words,
            api_key=writer_api_key,
            ollama_url=config.ollama_url,
            ollama_num_ctx=config.ollama_num_ctx,
            reasoning_effort=config.summarizer_reasoning_effort,
            stream=bool(config.stream_llm),
            total_timeout=config.llm_total_timeout,
        )

    # 3. Initialize Verifier, Simulator, Oracle trace checker, and ExperimentLogger.
    verifier = (
        verifier
        if verifier is not None
        else build_verifier(config.verifier_type, use_due_dates=config.use_due_dates)
    )
    simulator = simulator if simulator is not None else GTSim(scorer=scorer, device=scorer.device)
    oracle_checker = (
        oracle_checker
        if oracle_checker is not None
        else OracleTraceChecker(
            seed=config.seed,
            target_gap=config.target_gap,
            max_counterexamples=config.max_cex_instances,
            num_workers=config.cpsat_workers,
            objective=config.objective,
        )
    )

    owns_logger = logger is None
    if logger is None:
        log_path = resolve_log_path(
            model_type=scorer.model_type,
            llm_type=config.llm_type,
            verifier_type=verifier.name,
            train_path=config.train_path,
            save_dir=config.save_dir,
            log_file=config.log_file,
        )
        logger = ExperimentLogger(
            log_path=log_path,
            echo_to_console=True,
            use_clean_companion_names=(config.save_dir is not None),
        )
    else:
        log_path = logger.log_path

    # Wire verbatim LLM input logger hook (captures every Writer & Summarizer prompt).
    if hasattr(llm_writer, "request_logger"):
        llm_writer.request_logger = logger.log_llm_input
    if summarizer is not None and hasattr(summarizer, "request_logger"):
        summarizer.request_logger = logger.log_llm_input

    async_test_eval: Optional[AsyncBenchmarkEvaluator] = None
    async_val_plotter: Optional[AsyncValPlotter] = None
    try:
        logger.log_config(
            config=config,
            scorer=scorer,
            llm_writer=llm_writer,
            verifier=verifier,
            n_train=len(train_instances),
            n_val=len(val_instances),
        )

        # Snapshot OpenRouter credits before the loop (best-effort; never aborts a run).
        credits_start: Optional[dict[str, Any]] = None
        is_openrouter = config.llm_type.strip().lower() == "openrouter"
        if is_openrouter:
            try:
                api_key_cfg = getattr(getattr(llm_writer, "config", None), "api_key", None)
                credits_start = fetch_openrouter_credits(api_key=api_key_cfg)
            except Exception as exc:
                logger.warning(f"[OpenRouter] Could not snapshot starting credits: {exc}")

        # Evaluate classic rule-based dispatching baselines once on the selection split for live plot reference.
        is_tardiness = config.objective == "tardiness"
        eval_ref_instances = val_instances if val_instances else train_instances
        baseline_makespans: dict[str, float] = {}
        baseline_gaps: dict[str, float] = {}
        raw_bl = [b.strip().lower() for b in (config.plot_baselines or []) if b.strip()]
        if "none" in raw_bl:
            resolved_bl: list[str] = []
        elif is_tardiness and raw_bl == ["mwkr", "mopnr", "fifo", "spt"]:
            resolved_bl = ["atc", "mdd", "edd", "cr"]
        elif "all" in raw_bl:
            resolved_bl = ["atc", "mdd", "edd", "cr"] if is_tardiness else ["mwkr", "mopnr", "fifo", "spt", "lwkr"]
        else:
            valid_bl = set(BASELINE_SPECS) | set(TARDINESS_BASELINE_LABELS)
            resolved_bl = [b for b in raw_bl if b in valid_bl]
        for b_key in resolved_bl:
            b_scorer = build_baseline_scorer(b_key, device=scorer.device)
            b_sim = GTSim(scorer=b_scorer, device=scorer.device).run_batch(
                eval_ref_instances, record=False, include_due_dates=config.use_due_dates
            )
            baseline_makespans[b_scorer.label] = float(
                b_sim.mean_tardiness if is_tardiness else b_sim.mean_makespan
            )
            baseline_gaps[b_scorer.label] = float(
                b_sim.mean_tardiness_gap if is_tardiness else b_sim.mean_gap
            )

        # Initialize live IEEE/ICASSP plotter (updates after every evaluated CE iteration).
        plot_dir = log_path.parent / "plots"
        run_stem = "" if config.save_dir is not None else log_path.stem
        if is_tardiness:
            t_val_opts = [float(i["tardiness_opt"]) for i in eval_ref_instances if i.get("tardiness_opt") is not None]
            t_tr_opts = [float(i["tardiness_opt"]) for i in train_instances if i.get("tardiness_opt") is not None]
            val_opt_cmax = (sum(t_val_opts) / len(t_val_opts)) if len(t_val_opts) == len(eval_ref_instances) and t_val_opts else None
            train_opt_cmax = (sum(t_tr_opts) / len(t_tr_opts)) if len(t_tr_opts) == len(train_instances) and t_tr_opts else None
        else:
            val_opt_cmax = compute_optimal_mean_makespan(eval_ref_instances)
            train_opt_cmax = compute_optimal_mean_makespan(train_instances)
        split_label = Path(config.val_path or config.train_path).name
        plotter = AsyncValPlotter(
            out_dir=plot_dir,
            val_opt_makespan=val_opt_cmax,
            train_opt_makespan=train_opt_cmax,
            baseline_makespans=baseline_makespans,
            baseline_gaps=baseline_gaps,
            title_suffix=split_label.replace("_", " "),
            run_stem=run_stem,
        )
        async_val_plotter = plotter
        saved_plot_paths: list[Path] = []
        if baseline_makespans:
            bl_str = " | ".join(
                f"{lbl}={baseline_makespans[lbl]:.2f} ({baseline_gaps[lbl] * 100:.2f}%)"
                for lbl in baseline_makespans
            )
            opt_lbl = "T*" if is_tardiness else "C*"
            opt_str = f"Optimal {opt_lbl}={val_opt_cmax:.2f} | " if val_opt_cmax is not None else ""
            logger.info(f"[BASELINES on {split_label}] {opt_str}{bl_str}")

        # Initialize background held-out test benchmark evaluator (default: Taillard1993 `ta`, makespan only).
        raw_test_bmk = (config.test_benchmark or "").strip().lower()
        if raw_test_bmk and raw_test_bmk != "none" and not is_tardiness:
            try:
                async_test_eval = AsyncBenchmarkEvaluator(
                    benchmark_name=raw_test_bmk,
                    run_dir=log_path.parent,
                    plot_dir=plot_dir,
                    baseline_keys=resolved_bl,
                    data_root=Path("./data"),
                    run_stem=run_stem,
                )
                logger.info(
                    f"[TEST BENCHMARK] Parallel zero-shot evaluation enabled for "
                    f"{async_test_eval.display_name} ({raw_test_bmk}) -> {async_test_eval.test_root_dir}"
                )
            except Exception as exc:
                logger.warning(f"[TEST BENCHMARK] Could not enable {raw_test_bmk!r}: {exc}")
                async_test_eval = None

        incumbent_policy: dict[str, Any] = scorer.get_policy_snapshot()
        best_val_gap = float("inf")
        best_train_gap = float("inf")
        best_val_result: Optional[SimulationResult] = None
        incumbent_train_sim: Optional[SimulationResult] = None
        incumbent_minimal_feedback: Optional[MinimalFeedback] = None
        accepted_policy_count = 0
        stall_counter = 0
        ver_failures_total = 0
        ce_iterations = 0
        cpsat_runs = 0
        summarizer_calls = 0
        consecutive_llm_errors = 0
        converged = False
        stopped_due_to_stall = False

        policy_history = PolicyHistory(max_accepted=config.max_accepted_history)
        incumbent_counterexamples: Optional[list[CounterExample]] = None
        incumbent_feedback_report: Optional[FeedbackReport] = None
        incumbent_cex_summary: Optional[SummarizerResult] = None
        incumbent_summary_stall: Optional[int] = None
        last_warnings: list[str] = []
        history: list[dict[str, Any]] = []

        def _summarize_incumbent(ce_num: int, is_refresh: bool = False) -> None:
            nonlocal incumbent_cex_summary, incumbent_summary_stall, summarizer_calls
            if (
                config.feedback_mode not in ("stall_gated", "always_summarized")
                or summarizer is None
                or incumbent_feedback_report is None
            ):
                return
            prev_sum = (
                incumbent_cex_summary.summary
                if (is_refresh and incumbent_cex_summary is not None)
                else None
            )
            summarizer.request_context = {
                "ce_iter": ce_num,
                "stall_counter": stall_counter,
                "role": "summarizer",
                "is_refresh": is_refresh,
            }
            sum_res = summarizer.summarize(
                feedback_report=incumbent_feedback_report,
                minimal_feedback=incumbent_minimal_feedback,
                incumbent_policy=incumbent_policy if scorer.is_spec_driven else None,
                rejected_history=list(policy_history.rejected),
                max_words=config.summary_max_words,
                previous_summary=prev_sum,
            )
            summarizer_calls += 1
            incumbent_cex_summary = sum_res
            incumbent_summary_stall = stall_counter
            logger.log_counterexample_summary(ce_num, stall_counter, sum_res, is_refresh=is_refresh)

        def _extract_and_summarize_incumbent(ce_num: int) -> None:
            nonlocal incumbent_counterexamples, incumbent_feedback_report, cpsat_runs
            if incumbent_train_sim is None:
                return
            cex_list = oracle_checker.get_counter_example(scorer, incumbent_train_sim, train_instances)
            cpsat_runs += 1
            cached_standalone = (
                incumbent_minimal_feedback.standalone_expert_gaps
                if (incumbent_minimal_feedback is not None and incumbent_minimal_feedback.standalone_expert_gaps)
                else None
            )
            fb_report = build_feedback_report(
                counterexamples=cex_list,
                scorer=scorer,
                sim_result=incumbent_train_sim,
                total_instances=len(train_instances),
                n_clusters=config.n_clusters,
                n_rep=config.n_rep,
                max_report_chars=config.max_report_chars,
                use_due_dates=config.use_due_dates,
                train_instances=train_instances,
                standalone_expert_gaps=cached_standalone,
            )
            incumbent_counterexamples = cex_list
            incumbent_feedback_report = fb_report
            logger.log_counterexamples(ce_num, cex_list)
            if fb_report is not None:
                logger.log_feedback_report(ce_num, fb_report)
            _summarize_incumbent(ce_num, is_refresh=False)

        logger.section("CEGIS SYNTHESIS LOOP")
        sum_model_lbl = getattr(summarizer, "model", None) if summarizer is not None else "disabled"
        logger.info(
            f"[CEGIS] Starting pipeline: {scorer} | verifier={verifier.name} | "
            f"train={len(train_instances)}, val={len(val_instances)} | "
            f"MAX_ITR_CE_LOOP={config.max_itr_ce_loop}, MAX_ITR_VER_LOOP={config.max_itr_ver_loop}, "
            f"HINT_STALL={config.hint_stall}, HINT_REFRESH_EVERY={config.hint_refresh_every}, "
            f"MAX_STALL={config.max_stall}, feedback_mode={config.feedback_mode}, "
            f"summary_max_words={config.summary_max_words}, summarizer={sum_model_lbl}, "
            f"target_gap={config.target_gap:.4f}"
        )

        # 4. Outer CEGIS Loop.
        for ce_iter in range(config.max_itr_ce_loop):
            ce_iterations = ce_iter + 1
            verification_feedback: Optional[str] = None
            verified = False
            ver_attempts = 0
            proposal = None
            ver_result = None
            llm_failed = False
            cex_provided_this_iter = False
            hint_refreshed_this_iter = False

            # 4.0 Lazy CP-SAT + Summarizer activation on soft stall, or Option B adaptive hint refresh.
            if (
                ce_iter > 0
                and config.feedback_mode == "stall_gated"
                and incumbent_train_sim is not None
                and stall_counter >= config.hint_stall
                and incumbent_cex_summary is None
            ):
                logger.info(
                    f"[CE {ce_iter + 1}] Soft-stall threshold reached "
                    f"(stall={stall_counter}/{config.hint_stall}; hard_stop={config.max_stall}) — "
                    f"running lazy CP-SAT counterexample extraction & Summarizer Agent (<= {config.summary_max_words} words)."
                )
                _extract_and_summarize_incumbent(ce_iter + 1)
                cex_provided_this_iter = True
            elif (
                ce_iter > 0
                and config.feedback_mode in ("stall_gated", "always_summarized")
                and config.hint_refresh_every > 0
                and incumbent_feedback_report is not None
                and incumbent_cex_summary is not None
                and incumbent_summary_stall is not None
                and (stall_counter - incumbent_summary_stall) >= config.hint_refresh_every
            ):
                logger.info(
                    f"[CE {ce_iter + 1}] Adaptive hint refresh triggered "
                    f"(stall={stall_counter}, +{stall_counter - incumbent_summary_stall} rejections since "
                    f"last summary at stall={incumbent_summary_stall}) — re-running Summarizer with "
                    f"post-hint rejected attempts (reusing cached CP-SAT report)."
                )
                _summarize_incumbent(ce_iter + 1, is_refresh=True)
                hint_refreshed_this_iter = True

            # Determine exact feedback payload delivered to the Writer on this CE iteration.
            if accepted_policy_count == 0:
                feedback_stage = "init"
                writer_cex: Optional[list[CounterExample]] = None
                writer_report: Optional[FeedbackReport] = None
                writer_summary: Optional[str] = None
                writer_hint_stall: Optional[int] = (
                    config.hint_stall if config.feedback_mode == "stall_gated" else None
                )
            elif config.feedback_mode == "stall_gated":
                writer_cex = None
                writer_report = None
                writer_summary = (
                    incumbent_cex_summary.summary if incumbent_cex_summary is not None else None
                )
                writer_hint_stall = config.hint_stall
                feedback_stage = "summarized_hint" if writer_summary else "minimal"
            elif config.feedback_mode == "always_summarized":
                writer_cex = None
                writer_report = None
                writer_summary = (
                    incumbent_cex_summary.summary if incumbent_cex_summary is not None else None
                )
                writer_hint_stall = 0
                feedback_stage = "summarized_hint" if writer_summary else "minimal"
            elif config.feedback_mode == "raw_gap_only":
                writer_cex = None
                writer_report = None
                writer_summary = None
                writer_hint_stall = None
                feedback_stage = "raw_gap_only"
            else:  # "always_raw"
                writer_cex = incumbent_counterexamples
                writer_report = incumbent_feedback_report
                writer_summary = None
                writer_hint_stall = None
                feedback_stage = "raw_cex" if writer_report is not None else "minimal"

            # 4a. Inner Verification / Repair Loop (RC1 schema -> compile -> RC2 formal claims).
            for ver_iter in range(config.max_itr_ver_loop):
                ver_attempts = ver_iter + 1
                is_init_call = accepted_policy_count == 0 and ver_iter == 0

                if hasattr(llm_writer, "request_context"):
                    llm_writer.request_context = {
                        "ce_iter": ce_iter + 1,
                        "ver_iter": ver_iter + 1,
                        "role": "writer",
                    }

                try:
                    propose_kwargs: dict[str, Any] = {
                        "scorer": scorer,
                        "train_instances": train_instances if is_init_call else None,
                        "verification_feedback": verification_feedback,
                        "verification_warnings": last_warnings if ver_iter == 0 else None,
                        "counterexamples": writer_cex,
                        "policy_history": policy_history.entries_for_llm(),
                        "hypothesis_history": policy_history.hypothesis_history,
                        "feedback_report": writer_report,
                        "stall_counter": stall_counter,
                        "max_stall": config.max_stall,
                        "omit_current_policy": (is_init_call and config.init_mode == "scratch"),
                        "minimal_feedback": incumbent_minimal_feedback if ce_iter > 0 else None,
                        "summarized_counterexamples": writer_summary,
                        "hint_stall": writer_hint_stall,
                    }
                    sig_params = inspect.signature(llm_writer.propose_policy).parameters
                    if "feedback_mode" in sig_params or any(
                        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                    ):
                        propose_kwargs["feedback_mode"] = config.feedback_mode
                    proposal = llm_writer.propose_policy(**propose_kwargs)
                    consecutive_llm_errors = 0
                except RuntimeError as exc:
                    consecutive_llm_errors += 1
                    logger.error(
                        f"[CE {ce_iter + 1} | Ver {ver_iter + 1}/{config.max_itr_ver_loop}] "
                        f"LLM error ({consecutive_llm_errors}/{config.max_llm_errors}): {exc}"
                    )
                    llm_failed = True
                    break

                logger.log_proposal(
                    ce_iter=ce_iter + 1,
                    ver_iter=ver_iter + 1,
                    max_ver_itr=config.max_itr_ver_loop,
                    proposal=proposal,
                    is_spec_driven=scorer.is_spec_driven,
                )
                scorer.set_candidate_policy(proposal.policy)

                ver_result = verifier.check(scorer)
                logger.log_verification(
                    ce_iter=ce_iter + 1,
                    ver_iter=ver_iter + 1,
                    max_ver_itr=config.max_itr_ver_loop,
                    ver_result=ver_result,
                )
                logger.log_policy_verification_event(
                    ce_iter=ce_iter + 1,
                    ver_iter=ver_iter + 1,
                    max_ver_itr=config.max_itr_ver_loop,
                    proposal=proposal,
                    ver_result=ver_result,
                    prev_incumbent_spec=incumbent_policy if (ce_iter > 0 and scorer.is_spec_driven) else None,
                    is_spec_driven=scorer.is_spec_driven,
                )
                if ver_result.passed:
                    verified = True
                    last_warnings = list(ver_result.warnings)
                    break

                ver_failures_total += 1
                verification_feedback = verifier.get_verification_feedback(ver_result)

            if llm_failed:
                scorer.restore_policy_snapshot(incumbent_policy)
                history.append(
                    {
                        "ce_iter": ce_iter + 1,
                        "verified": False,
                        "ver_attempts": ver_attempts,
                        "status": "llm_error",
                        "feedback_stage": feedback_stage,
                        "train_mean_gap": None,
                        "val_mean_gap": None,
                        "stall_counter": stall_counter,
                        "num_counterexamples": 0,
                    }
                )
                if consecutive_llm_errors < config.max_llm_errors and ce_iter + 1 < config.max_itr_ce_loop:
                    logger.warning(
                        f"[CE {ce_iter + 1}] Recoverable LLM error "
                        f"({consecutive_llm_errors}/{config.max_llm_errors}) — preserving incumbent "
                        f"policy and continuing to next CE iteration."
                    )
                    continue
                logger.error(
                    f"[CE {ce_iter + 1}] Reached max consecutive LLM errors ({config.max_llm_errors}) "
                    f"— preserving incumbent policy and stopping cleanly."
                )
                break

            if not verified or proposal is None or ver_result is None:
                logger.warning(
                    f"[CE {ce_iter + 1}] Exhausted MAX_ITR_VER_LOOP ({config.max_itr_ver_loop}) "
                    f"without passing verification; restoring incumbent and stopping."
                )
                scorer.restore_policy_snapshot(incumbent_policy)
                history.append(
                    {
                        "ce_iter": ce_iter + 1,
                        "verified": False,
                        "ver_attempts": ver_attempts,
                        "status": "unverified",
                        "train_mean_gap": None,
                        "val_mean_gap": None,
                        "stall_counter": stall_counter,
                        "num_counterexamples": 0,
                    }
                )
                break

            # 4b. Giffler-Thompson Simulation on train (for counterexamples) AND val (for selection).
            train_sim = simulator.run_batch(
                train_instances, record=True, include_due_dates=config.use_due_dates
            )
            verifier.update_real_states(train_sim)

            val_sim = (
                simulator.run_batch(
                    val_instances, record=False, include_due_dates=config.use_due_dates
                )
                if val_instances
                else train_sim
            )
            train_gap_val = float(train_sim.mean_tardiness_gap if is_tardiness else train_sim.mean_gap)
            train_obj_val = float(train_sim.mean_tardiness if is_tardiness else train_sim.mean_makespan)
            selection_gap = float(val_sim.mean_tardiness_gap if is_tardiness else val_sim.mean_gap)
            val_obj_val = float(val_sim.mean_tardiness if is_tardiness else val_sim.mean_makespan)

            # 4c. Incumbent acceptance / rejection, minimal feedback, and eager-vs-lazy CP-SAT.
            prev_best_val_gap = best_val_gap
            accepted = selection_gap < best_val_gap
            delta_vs_incumbent = (
                selection_gap - prev_best_val_gap if prev_best_val_gap != float("inf") else float("-inf")
            )
            policy_summary = (
                scorer.get_policy_snapshot()
                if scorer.is_spec_driven
                else {"model_type": scorer.model_type, "num_parameters": scorer.num_parameters}
            )
            diff_vs_incumbent = (
                _diff_moe_specs(incumbent_policy, policy_summary)
                if (not accepted and scorer.is_spec_driven and isinstance(policy_summary, dict))
                else []
            )

            # 4d. Update incumbent state, history purging (N=5), and hypothesis tracking.
            prev_rejected_count = len(policy_history.rejected)
            iter_counterexamples: list[CounterExample] = []
            iter_feedback_report: Optional[FeedbackReport] = None
            if accepted:
                incumbent_policy = scorer.get_policy_snapshot()
                incumbent_train_sim = train_sim
                best_val_gap = selection_gap
                best_train_gap = train_gap_val
                best_val_result = val_sim
                accepted_policy_count += 1
                stall_counter = 0

                # Reset cached counterexamples & summary for the new incumbent.
                incumbent_counterexamples = None
                incumbent_feedback_report = None
                incumbent_cex_summary = None
                incumbent_summary_stall = None

                # Always build fast (~20ms, zero-CP-SAT) MinimalFeedback for the new incumbent.
                incumbent_minimal_feedback = build_minimal_feedback(
                    scorer=scorer,
                    train_sim=train_sim,
                    val_sim=val_sim,
                    train_instances=train_instances,
                    val_instances=val_instances,
                    use_due_dates=config.use_due_dates,
                    include_expert_diagnostics=(config.feedback_mode != "raw_gap_only"),
                    objective=config.objective,
                )

                entry = PolicyHistoryEntry(
                    ce_iter=ce_iter + 1,
                    status="accepted",
                    train_gap=train_gap_val,
                    val_gap=selection_gap,
                    val_makespan=val_obj_val,
                    delta_vs_incumbent=delta_vs_incumbent,
                    hypothesis=proposal.hypothesis,
                    reasoning=proposal.reasoning,
                    target=list(proposal.target),
                    warnings=list(ver_result.warnings),
                    policy_summary=policy_summary,
                )
                policy_history.record_accepted(entry)
                hyp_updated = policy_history.record_hypothesis(
                    ce_iter=ce_iter + 1,
                    ver_iter=ver_attempts,
                    hypothesis=proposal.hypothesis,
                    status="accepted",
                    val_gap=selection_gap,
                )
                status_label = "ACCEPTED"

                # Eager CP-SAT only in `always_raw`, `always_summarized`, or `stall_gated` with `hint_stall == 0`.
                eager_cex = (
                    config.feedback_mode in ("always_raw", "always_summarized")
                    or (config.feedback_mode == "stall_gated" and config.hint_stall == 0)
                )
                if eager_cex and selection_gap > config.target_gap:
                    _extract_and_summarize_incumbent(ce_iter + 1)
                    iter_counterexamples = list(incumbent_counterexamples or [])
                    iter_feedback_report = incumbent_feedback_report
                elif selection_gap <= config.target_gap:
                    incumbent_counterexamples = []
                    incumbent_feedback_report = None
                    incumbent_cex_summary = None
                else:
                    logger.info(
                        f"  [CE {ce_iter + 1}] Accepted new incumbent — deferring CP-SAT & Summarizer "
                        f"until soft-stall (hint_stall={config.hint_stall}); Writer will receive Minimal Feedback."
                    )

                # Spawn background zero-shot evaluation on held-out test benchmark (e.g., Taillard1993).
                if async_test_eval is not None:
                    async_test_eval.submit(
                        policy_idx=accepted_policy_count,
                        ce_iter=ce_iter + 1,
                        policy_snapshot=incumbent_policy,
                        model_type=scorer.model_type,
                        model_kwargs=config.model_kwargs,
                        use_due_dates=config.use_due_dates,
                        val_gap=selection_gap,
                        train_gap=train_sim.mean_gap,
                    )
                    logger.info(
                        f"  [TEST {async_test_eval.benchmark_name}] Spawned background evaluation "
                        f"for Accepted Policy #{accepted_policy_count} (CE {ce_iter + 1})."
                    )
            else:
                stall_counter += 1
                entry = PolicyHistoryEntry(
                    ce_iter=ce_iter + 1,
                    status="rejected",
                    train_gap=train_gap_val,
                    val_gap=selection_gap,
                    val_makespan=val_obj_val,
                    delta_vs_incumbent=delta_vs_incumbent,
                    hypothesis=proposal.hypothesis,
                    reasoning=proposal.reasoning,
                    target=list(proposal.target),
                    warnings=list(ver_result.warnings),
                    diff_vs_incumbent=diff_vs_incumbent,
                    policy_summary=policy_summary,
                )
                policy_history.record_rejected(entry)
                hyp_updated = policy_history.record_hypothesis(
                    ce_iter=ce_iter + 1,
                    ver_iter=ver_attempts,
                    hypothesis=proposal.hypothesis,
                    status="rejected",
                    val_gap=selection_gap,
                )
                # Roll back scorer to incumbent so the next LLM patch starts from the best policy.
                scorer.restore_policy_snapshot(incumbent_policy)
                status_label = "REJECTED"
                logger.info(
                    f"  [CE {ce_iter + 1}] Candidate rejected on val — rolled back to incumbent "
                    f"(stall={stall_counter}/{config.max_stall}, hint_stall={config.hint_stall})."
                )

            ok_counterexamples = [c for c in iter_counterexamples if c.status == "ok"]
            failed_counterexamples = [c for c in iter_counterexamples if c.status != "ok"]

            history.append(
                {
                    "ce_iter": ce_iter + 1,
                    "verified": True,
                    "ver_attempts": ver_attempts,
                    "status": status_label.lower(),
                    "feedback_stage": feedback_stage,
                    "cex_provided": cex_provided_this_iter,
                    "hint_refreshed": hint_refreshed_this_iter,
                    "cex_summary_words": (
                        incumbent_cex_summary.word_count if incumbent_cex_summary is not None else 0
                    ),
                    "accepted_policy_idx": accepted_policy_count if accepted else None,
                    "train_mean_makespan": train_obj_val,
                    "train_mean_makespan_diff": (
                        train_obj_val - train_opt_cmax if train_opt_cmax is not None else None
                    ),
                    "train_mean_gap": train_gap_val,
                    "val_mean_makespan": val_obj_val,
                    "val_mean_makespan_diff": (
                        val_obj_val - val_opt_cmax if val_opt_cmax is not None else None
                    ),
                    "val_mean_gap": selection_gap,
                    "best_val_gap": best_val_gap,
                    "delta_vs_incumbent": None if delta_vs_incumbent == float("-inf") else delta_vs_incumbent,
                    "stall_counter": stall_counter,
                    "num_counterexamples": len(ok_counterexamples),
                    "num_counterexample_failures": len(failed_counterexamples),
                    "num_clusters": len(iter_feedback_report.clusters) if iter_feedback_report is not None else 0,
                    "num_warnings": len(ver_result.warnings),
                    "hypothesis_updated": hyp_updated,
                    "accepted_history_len": len(policy_history.accepted),
                    "rejected_history_len": len(policy_history.rejected),
                }
            )

            delta_str = (
                f"{delta_vs_incumbent:+.4f}" if delta_vs_incumbent != float("-inf") else "initial"
            )
            action_note = (
                f"purged_rejected={prev_rejected_count}"
                if accepted and prev_rejected_count > 0
                else ("rolled_back_to_incumbent" if not accepted else "new_incumbent")
            )
            if accepted and iter_feedback_report is not None:
                cex_info = (
                    f"cex_ok={len(ok_counterexamples)} (fail={len(failed_counterexamples)})"
                    f" | clusters={len(iter_feedback_report.clusters)}"
                )
            elif accepted:
                cex_info = f"fb={feedback_stage} (cex_deferred)"
            else:
                cex_info = (
                    f"fb={feedback_stage}"
                    + (
                        f" (hint={incumbent_cex_summary.word_count}w)"
                        if incumbent_cex_summary is not None
                        else ""
                    )
                )
            metric_tag = "tard" if is_tardiness else "cmax"
            logger.info(
                f"[CE {ce_iter + 1}/{config.max_itr_ce_loop}] {status_label} ({action_note}) | "
                f"ver={ver_attempts} | "
                f"train_gap={train_gap_val:.4f} ({metric_tag}={train_obj_val:.2f}) | "
                f"val_gap={selection_gap:.4f} ({metric_tag}={val_obj_val:.2f}, "
                f"delta={delta_str}, best={best_val_gap:.4f}) | "
                f"stall={stall_counter}/{config.max_stall} | "
                f"hist=acc:{len(policy_history.accepted)}/rej:{len(policy_history.rejected)} | "
                f"{cex_info}"
                + (f" | warnings={len(ver_result.warnings)}" if ver_result.warnings else "")
                + (" | hypothesis_updated=True" if hyp_updated else "")
            )

            # Non-blocking harvest of any completed background test benchmark evaluations.
            if async_test_eval is not None:
                for test_rec in async_test_eval.poll_completed():
                    logger.log_test_benchmark_eval(test_rec)

            # Log accept/reject outcome to dedicated policy_evolution.log.
            logger.log_policy_eval_event(
                ce_iter=ce_iter + 1,
                accepted=accepted,
                train_gap=train_gap_val,
                train_cmax=train_obj_val,
                val_gap=selection_gap,
                val_cmax=val_obj_val,
                best_val_gap=best_val_gap,
                delta_vs_incumbent=delta_vs_incumbent,
                prev_rejected_count=prev_rejected_count,
                proposal=proposal,
                policy_snapshot=incumbent_policy if accepted else None,
                is_spec_driven=scorer.is_spec_driven,
            )

            # Live-update makespan/tardiness vs. optimal plot after every evaluated CE iteration.
            pdf_p, png_p = plotter.record_iteration(
                ce_iter=ce_iter + 1,
                train_makespan=train_obj_val,
                val_makespan=val_obj_val,
                train_gap=train_gap_val,
                val_gap=selection_gap,
                accepted=accepted,
                cex_provided=cex_provided_this_iter,
                cex_refreshed=hint_refreshed_this_iter,
            )
            saved_plot_paths = [pdf_p, png_p]

            # 4e. Early stopping checks.
            if selection_gap <= config.target_gap:
                converged = True
                logger.info(
                    f"[CE {ce_iter + 1}] Converged: val_gap={selection_gap:.4f} <= "
                    f"target_gap={config.target_gap:.4f} ({config.target_gap * 100:.2f}%)."
                )
                break

            if (
                accepted
                and incumbent_counterexamples is not None
                and len(incumbent_counterexamples) == 0
            ):
                converged = True
                logger.info(
                    f"[CE {ce_iter + 1}] Zero train counterexamples above target_gap={config.target_gap:.4f}; converged."
                )
                break

            if stall_counter >= config.max_stall:
                stopped_due_to_stall = True
                logger.info(
                    f"[CE {ce_iter + 1}] Early stopping: val_gap stalled for "
                    f"{stall_counter} consecutive iterations (MAX_STALL={config.max_stall})."
                )
                break

        # 5. Ensure incumbent policy is active on scorer & finish any background test evaluations.
        scorer.restore_policy_snapshot(incumbent_policy)
        if best_val_result is None and val_instances:
            best_val_result = simulator.run_batch(
                val_instances, record=False, include_due_dates=config.use_due_dates
            )
            best_val_gap = best_val_result.mean_gap

        # Finish any in-flight background validation plot & held-out test evaluations.
        if async_val_plotter is not None:
            saved_plot_paths = async_val_plotter.wait_all()
            for err_msg in async_val_plotter.errors:
                logger.warning(f"[PLOTTER] {err_msg}")

        test_benchmark_history: list[dict[str, Any]] = []
        if async_test_eval is not None:
            for test_rec in async_test_eval.wait_all():
                logger.log_test_benchmark_eval(test_rec)
            for err_msg in async_test_eval.errors:
                logger.warning(f"[TEST {async_test_eval.benchmark_name}] {err_msg}")
            test_benchmark_history = list(async_test_eval.completed)
            for tp in async_test_eval.plot_paths:
                if tp not in saved_plot_paths:
                    saved_plot_paths.append(tp)

        # 5b. Snapshot ending OpenRouter credits & compute credit usage report.
        credit_report: Optional[dict[str, Any]] = None
        if is_openrouter:
            credits_end: Optional[dict[str, Any]] = None
            try:
                api_key_cfg = getattr(getattr(llm_writer, "config", None), "api_key", None)
                credits_end = fetch_openrouter_credits(api_key=api_key_cfg)
            except Exception as exc:
                logger.warning(f"[OpenRouter] Could not snapshot ending credits: {exc}")
            if credits_start is not None or credits_end is not None:
                total_llm_calls = int(getattr(llm_writer, "call_count", 0)) + (
                    int(getattr(summarizer, "call_count", 0)) if summarizer is not None else 0
                )
                credit_report = summarize_credit_delta(
                    credits_start,
                    credits_end,
                    llm_calls=total_llm_calls,
                )

        # 6. Optionally save best scorer checkpoint, MoE spec JSON, and summary JSON.
        ckpt_path: Optional[Path] = None
        spec_path: Optional[Path] = None
        summary_path: Optional[Path] = None
        if config.save_dir is not None:
            out_dir = Path(config.save_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = scorer.save(out_dir / f"best_{scorer.model_type}_scorer.pt")
            if scorer.is_spec_driven:
                spec_path = out_dir / f"best_{scorer.model_type}_spec.json"
                with open(spec_path, "w") as f:
                    json.dump(scorer.model.to_spec(), f, indent=2)

            summary = {
                "model_type": scorer.model_type,
                "verifier_type": verifier.name,
                "num_parameters": scorer.num_parameters,
                "train_path": config.train_path,
                "val_path": config.val_path,
                "use_due_dates": config.use_due_dates,
                "objective": config.objective,
                "min_experts": config.max_experts if config.exact_experts else config.min_experts,
                "max_experts": config.max_experts,
                "exact_experts": bool(config.exact_experts),
                "cpsat_workers": config.cpsat_workers,
                "feedback_mode": config.feedback_mode,
                "hint_stall": config.hint_stall,
                "hint_refresh_every": config.hint_refresh_every,
                "max_stall": config.max_stall,
                "summary_max_words": config.summary_max_words,
                "summarizer_model": getattr(summarizer, "model", None) if summarizer is not None else None,
                "cpsat_runs": cpsat_runs,
                "summarizer_calls": summarizer_calls,
                "ce_iterations": ce_iterations,
                "ver_failures_total": ver_failures_total,
                "target_gap": config.target_gap,
                "converged": converged,
                "stopped_due_to_stall": stopped_due_to_stall,
                "stall_counter": stall_counter,
                "best_train_gap": best_train_gap,
                "best_val_gap": best_val_gap,
                "val_opt_makespan": val_opt_cmax,
                "val_mean_makespan": best_val_result.mean_makespan if best_val_result else None,
                "val_mean_makespan_diff": (
                    (best_val_result.mean_makespan - val_opt_cmax)
                    if (best_val_result is not None and val_opt_cmax is not None)
                    else None
                ),
                "val_mean_gap": best_val_result.mean_gap if best_val_result else None,
                "checkpoint": str(ckpt_path),
                "spec_json": str(spec_path) if spec_path else None,
                "log_file": str(log_path),
                "policy_evolution_log": str(logger.policy_log_path),
                "llm_inputs_log": str(logger.llm_input_log_path),
                "plots": [str(p) for p in saved_plot_paths],
                "baseline_makespans": baseline_makespans,
                "baseline_gaps": baseline_gaps,
                "baseline_makespan_diffs": (
                    {k: v - val_opt_cmax for k, v in baseline_makespans.items()}
                    if val_opt_cmax is not None
                    else {}
                ),
                "test_benchmark": config.test_benchmark,
                "test_benchmark_history": test_benchmark_history,
                "credit_report": credit_report,
                "hypothesis_history": [h.to_dict() for h in policy_history.hypothesis_history],
                "accepted_history": [e.to_dict() for e in policy_history.accepted],
                "history": history,
            }
            summary_path = out_dir / "summary.json"
            with open(summary_path, "w") as f:
                json.dump(summary, f, indent=2)

        result = PipelineResult(
            best_policy=incumbent_policy,
            best_weights=incumbent_policy,
            best_train_gap=best_train_gap,
            best_val_gap=best_val_gap,
            val_result=best_val_result,
            ce_iterations=ce_iterations,
            ver_failures_total=ver_failures_total,
            stall_counter=stall_counter,
            history=history,
            accepted_history=list(policy_history.accepted),
            hypothesis_history=list(policy_history.hypothesis_history),
            converged=converged,
            stopped_due_to_stall=stopped_due_to_stall,
            log_path=log_path,
            policy_log_path=logger.policy_log_path,
            llm_input_log_path=logger.llm_input_log_path,
            plot_paths=saved_plot_paths,
            baseline_makespans=baseline_makespans,
            credit_report=credit_report,
            test_benchmark_history=test_benchmark_history,
            cpsat_runs=cpsat_runs,
            summarizer_calls=summarizer_calls,
        )
        logger.log_final_summary(
            result=result,
            ckpt_path=ckpt_path,
            spec_path=spec_path,
            summary_path=summary_path,
            plot_paths=saved_plot_paths,
            credit_report=credit_report,
        )
        return result
    finally:
        if async_val_plotter is not None:
            async_val_plotter.close(wait=True)
        if async_test_eval is not None:
            async_test_eval.close(wait=True)
        if owns_logger:
            logger.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CEGIS-Dispatch synthesis pipeline.")
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="moe",
        help="Dispatcher architecture wrapped by Scorer (default: moe).",
    )
    parser.add_argument(
        "--llm",
        choices=sorted(LLM_REGISTRY.keys()),
        default="stub",
        help="LLM writer backend: 'stub', 'openrouter', or 'ollama' (default: stub).",
    )
    parser.add_argument(
        "--llm-model",
        default=None,
        help="Model name/slug (e.g., 'anthropic/claude-sonnet-4' for openrouter, 'qwen2.5-coder:7b' for ollama).",
    )
    parser.add_argument(
        "--ollama-url",
        default=None,
        help="Ollama server URL (default: OLLAMA_HOST or http://localhost:11434).",
    )
    parser.add_argument(
        "--ollama-num-ctx",
        type=int,
        default=16384,
        help="Context window size (`options.num_ctx`) for local Ollama models (default: 16384).",
    )
    parser.add_argument(
        "--prompt-dir",
        default=str(DEFAULT_PROMPT_DIR),
        help="Directory containing system_prompt.txt and context_prompt.txt (default: ./prompt).",
    )
    parser.add_argument(
        "--train-path",
        default="./data/mixed_train_0",
        help="Path to training dataset directory.",
    )
    parser.add_argument(
        "--val-path",
        default="./data/mixed_val_0",
        help="Path to validation dataset directory used for policy selection.",
    )
    due_group = parser.add_mutually_exclusive_group()
    due_group.add_argument(
        "--use-due-dates",
        dest="use_due_dates",
        action="store_true",
        help="Include due-date/tardiness features (slack, due_gap, tardy_frac) in sim, verifier, feedback, and prompts.",
    )
    due_group.add_argument(
        "--no-due-dates",
        dest="use_due_dates",
        action="store_false",
        help="Pure makespan mode: exclude slack, due_gap, and tardy_frac everywhere (default).",
    )
    parser.set_defaults(use_due_dates=False)

    parser.add_argument(
        "--objective",
        choices=list(OBJECTIVES),
        default="makespan",
        help="Optimization objective: 'makespan' (default) or 'tardiness' (unweighted total tardiness; auto-enables --use-due-dates).",
    )
    parser.add_argument(
        "--min-experts",
        type=int,
        default=1,
        help="Minimum number of distinct experts required in NamedGatedMoE (default: 1; must be <= --max-experts).",
    )
    parser.add_argument(
        "--max-experts",
        type=int,
        default=4,
        help="Expert count budget K for NamedGatedMoE (default: 4; scales max_units & max_claims when K > 4).",
    )
    parser.add_argument(
        "--exact-experts",
        action="store_true",
        help="Enforce a hard constraint requiring spec['experts'] to contain EXACTLY --max-experts distinct experts (min_experts == max_experts == K).",
    )
    parser.add_argument(
        "--cpsat-workers",
        type=int,
        default=8,
        help="Number of CP-SAT search workers per OracleTraceChecker solve (default: 8; use 4 when running parallel jobs).",
    )
    parser.add_argument(
        "--max-ver-itr",
        type=int,
        default=MAX_ITR_VER_LOOP,
        help=f"Maximum inner verification loop iterations (default: {MAX_ITR_VER_LOOP}).",
    )
    parser.add_argument(
        "--max-ce-itr",
        type=int,
        default=MAX_ITR_CE_LOOP,
        help=f"Maximum outer CEGIS loop iterations (default: {MAX_ITR_CE_LOOP}).",
    )
    parser.add_argument(
        "--max-stall",
        type=int,
        default=MAX_STALL,
        help=f"Hard early-stop after this many consecutive rejected iterations (default: {MAX_STALL}).",
    )
    parser.add_argument(
        "--hint-stall",
        type=int,
        default=HINT_STALL,
        help=(
            f"Soft stall budget before running lazy CP-SAT + Summarizer Agent hints in stall_gated mode "
            f"(default: {HINT_STALL}; 0 activates hints immediately)."
        ),
    )
    parser.add_argument(
        "--hint-refresh-every",
        type=int,
        default=HINT_REFRESH_EVERY,
        help=(
            f"Option B adaptive hint refresh: re-run Summarizer (reusing cached CP-SAT report) with "
            f"post-hint rejected attempts after this many additional rejections (default: {HINT_REFRESH_EVERY}; "
            f"pass 0 to disable refresh and keep static Option A caching)."
        ),
    )
    parser.add_argument(
        "--feedback-mode",
        choices=list(FEEDBACK_MODES),
        default="stall_gated",
        help=(
            "Counterexample feedback strategy: 'stall_gated' (minimal feedback normally, <=MAX_WORDS "
            "summarized hints after --hint-stall rejections; default), 'always_summarized', or 'always_raw'."
        ),
    )
    parser.add_argument(
        "--summary-max-words",
        type=int,
        default=DEFAULT_SUMMARY_MAX_WORDS,
        help=f"Maximum words allowed in the Summarizer Agent's counterexample hint paragraph (default: {DEFAULT_SUMMARY_MAX_WORDS}).",
    )
    parser.add_argument(
        "--summarizer-llm",
        choices=sorted(LLM_REGISTRY.keys()),
        default=None,
        help="Optional separate backend ('openrouter', 'ollama', 'stub') for the Summarizer Agent (defaults to --llm).",
    )
    parser.add_argument(
        "--summarizer-model",
        default=None,
        help="Optional separate model name/slug for the Summarizer Agent (defaults to --llm-model).",
    )
    parser.add_argument(
        "--summarizer-reasoning-effort",
        choices=["omit", "none", "low", "medium", "high"],
        default="low",
        help="Reasoning effort cap for OpenRouter Summarizer Agent (default: 'low'; use 'omit' for non-reasoning models).",
    )
    parser.add_argument(
        "--max-llm-errors",
        type=int,
        default=MAX_LLM_ERRORS,
        help=f"Max consecutive LLM timeout/error iterations tolerated before aborting (default: {MAX_LLM_ERRORS}).",
    )
    parser.add_argument(
        "--max-accepted-history",
        type=int,
        default=HISTORY_KEEP_ACCEPTED,
        help=f"Number of most recent accepted policies retained in history (default: {HISTORY_KEEP_ACCEPTED}).",
    )
    parser.add_argument(
        "--target-gap",
        type=float,
        default=TARGET_GAP,
        help=(
            f"Decimal optimality gap tolerance for early convergence and counterexample "
            f"filtering, e.g. 0.05 for 5%% gap (default: {TARGET_GAP})."
        ),
    )
    parser.add_argument(
        "--verifier",
        choices=sorted(VERIFIER_REGISTRY.keys()),
        default="z3",
        help="Property verifier backend (default: z3).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Torch device: 'auto', 'cpu', or 'cuda' (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed (default: 0).",
    )
    parser.add_argument(
        "--save-dir",
        default=None,
        help="Optional directory to save best scorer checkpoint, spec JSON, summary.json, and .log file.",
    )
    parser.add_argument(
        "--log-file",
        default=None,
        help="Optional explicit .log file path (defaults to results/<data_family>/<run>.log or <save_dir>/<run>.log).",
    )
    parser.add_argument(
        "--max-cex-instances",
        type=int,
        default=None,
        help="Optional cap on suboptimal training instances analyzed per iteration (default: all included).",
    )
    parser.add_argument(
        "--max-report-chars",
        type=int,
        default=DEFAULT_MAX_REPORT_CHARS,
        help=f"Maximum character budget for the 3-layer LLM feedback report (default: {DEFAULT_MAX_REPORT_CHARS}).",
    )
    parser.add_argument(
        "--plot-baselines",
        nargs="+",
        default=["mwkr", "mopnr", "fifo", "spt"],
        help="Rule-based dispatching baselines to overlay on the live makespan plot (e.g. mwkr mopnr fifo spt, all, or none).",
    )
    parser.add_argument(
        "--test-benchmark",
        default="ta",
        help=(
            "Held-out benchmark family evaluated in a background process after every accepted policy "
            "(default: 'ta' for Taillard1993; pass 'none' to disable)."
        ),
    )
    parser.add_argument(
        "--init-mode",
        choices=["scratch", "seed"],
        default="scratch",
        help=(
            "Initial CE 1 policy synthesis mode: 'scratch' omits the placeholder default MoE seed so "
            "the LLM synthesizes an unbiased policy from scratch (default); 'seed' passes the default MoE seed."
        ),
    )
    parser.add_argument(
        "--no-stream",
        dest="stream_llm",
        action="store_false",
        help="Disable live terminal streaming of LLM thinking and output tokens.",
    )
    parser.set_defaults(stream_llm=True)
    parser.add_argument(
        "--llm-timeout",
        type=float,
        default=None,
        help="Hard total wall-clock timeout (seconds) per LLM request (default: 240s OpenRouter, 360s Ollama).",
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=["omit", "none", "low", "medium", "high"],
        default=None,
        help="Optional reasoning effort cap sent to OpenRouter reasoning models (e.g., 'low', 'medium', or 'omit').",
    )
    parser.add_argument(
        "--no-verify-hashes",
        action="store_true",
        help="Skip sha256 verification when loading datasets.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> PipelineResult:
    args = parse_args(argv)
    cfg = PipelineConfig(
        model_type=args.model,
        llm_type=args.llm,
        llm_model=args.llm_model,
        ollama_url=args.ollama_url,
        ollama_num_ctx=args.ollama_num_ctx,
        prompt_dir=args.prompt_dir,
        train_path=args.train_path,
        val_path=args.val_path,
        use_due_dates=args.use_due_dates,
        objective=args.objective,
        min_experts=args.min_experts,
        max_experts=args.max_experts,
        exact_experts=args.exact_experts,
        cpsat_workers=args.cpsat_workers,
        max_itr_ver_loop=args.max_ver_itr,
        max_itr_ce_loop=args.max_ce_itr,
        max_stall=args.max_stall,
        hint_stall=args.hint_stall,
        hint_refresh_every=args.hint_refresh_every,
        feedback_mode=args.feedback_mode,
        summary_max_words=args.summary_max_words,
        summarizer_llm_type=args.summarizer_llm,
        summarizer_model=args.summarizer_model,
        summarizer_reasoning_effort=args.summarizer_reasoning_effort,
        max_llm_errors=args.max_llm_errors,
        max_accepted_history=args.max_accepted_history,
        target_gap=args.target_gap,
        verifier_type=args.verifier,
        device=args.device,
        seed=args.seed,
        save_dir=args.save_dir,
        log_file=args.log_file,
        max_cex_instances=args.max_cex_instances,
        max_report_chars=args.max_report_chars,
        plot_baselines=args.plot_baselines,
        test_benchmark=args.test_benchmark,
        init_mode=args.init_mode,
        stream_llm=args.stream_llm,
        llm_total_timeout=args.llm_timeout,
        reasoning_effort=args.reasoning_effort,
        verify_dataset_hashes=not args.no_verify_hashes,
    )
    return run_cegis_pipeline(cfg)


if __name__ == "__main__":
    main()
