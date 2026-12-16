"""Counterexample Summarizer Agent for Two-Tier Stall-Gated CEGIS-Dispatch.

Distills a raw 3-layer CP-SAT `FeedbackReport` + incumbent `MinimalFeedback` + MoE spec
into a single plain-text paragraph of at most `MAX_WORDS` (default 200) words.

Supports:
- `LLMCounterexampleSummarizer`: backed by OpenRouter or Ollama (reuses the Writer's
  backend & model unless a separate `--summarizer-model` / `--summarizer-llm` is given).
- `StubCounterexampleSummarizer`: deterministic offline summarizer for `--llm stub`,
  unit tests, and graceful fallback if a summarizer API call fails.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from llm import OllamaConfig, OllamaLLMWriter, OpenRouterConfig, OpenRouterLLMWriter
from utils.llm_utils import DEFAULT_PROMPT_DIR, load_prompt_file

if TYPE_CHECKING:
    from feedback import FeedbackReport, MinimalFeedback
    from utils.llm_utils import PolicyHistoryEntry

DEFAULT_SUMMARY_MAX_WORDS: int = 200
DEFAULT_SUMMARIZER_PROMPT_PATH: Path = DEFAULT_PROMPT_DIR / "summarizer_prompt.txt"


@dataclass
class SummarizerResult:
    """Output of the Counterexample Summarizer Agent."""

    summary: str
    word_count: int
    max_words: int
    truncated: bool
    elapsed_s: float
    backend: str
    model: str
    raw_response: str = ""
    used_fallback: bool = False


def enforce_max_words(text: str, max_words: int = DEFAULT_SUMMARY_MAX_WORDS) -> tuple[str, bool]:
    """Collapse `text` into a single clean paragraph and guarantee `word_count <= max_words`."""
    limit = max(1, int(max_words))
    cleaned = str(text or "").strip()
    # Strip fenced code blocks if the model accidentally wrapped prose in fences.
    cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    # Strip markdown headings / bullet markers at line starts before collapsing into one paragraph.
    lines: list[str] = []
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        line = re.sub(r"^#{1,6}\s+", "", line)
        line = re.sub(r"^(?:[-*•]|\d+[.)])\s+", "", line)
        if line:
            lines.append(line)
    paragraph = re.sub(r"\s+", " ", " ".join(lines)).strip()
    if not paragraph:
        return "", False

    words = paragraph.split()
    if len(words) <= limit:
        return paragraph, False

    # Hard cap to `limit` words, preferring to end cleanly on a sentence boundary when close.
    capped = words[:limit]
    min_sentence_idx = max(1, int(limit * 0.6))
    best_end: Optional[int] = None
    for idx in range(len(capped) - 1, min_sentence_idx - 1, -1):
        if capped[idx].endswith((".", "!", "?")):
            best_end = idx + 1
            break

    if best_end is not None:
        return " ".join(capped[:best_end]), True

    # Trim trailing dangling punctuation on last token and add ellipsis without exceeding `limit`.
    last_tok = capped[-1].rstrip(",;:-—")
    if not last_tok:
        capped = capped[:-1]
        if capped:
            capped[-1] = capped[-1].rstrip(",;:-—") + "..."
    else:
        capped[-1] = last_tok + ("..." if not last_tok.endswith((".", "!", "?")) else "")
    return " ".join(capped), True


_BASE_FEATURE_DEFS: dict[str, str] = {
    "p": "processing time of job j's next op / mean_op_time",
    "work_left": "job j's remaining work including current op / (M * mean_op_time)",
    "ops_left": "job j's remaining operations / M",
    "wait": "max(0, machine_ready[m*] - job_ready[j]) / mean_op_time (time job j has waited for m*)",
    "idle": "max(0, job_ready[j] - machine_ready[m*]) / mean_op_time (idle time m* must wait for job j if dispatched)",
    "next_pt": "processing time of job j's following op / mean_op_time (0 if last op)",
    "next_load": "remaining work on job j's next machine / (J * mean_op_time) (0 if last op)",
    "job_progress": "fraction of job j's ops already completed, k / M",
    "slack": "(due_date[j] - est[j] - work_left[j]) / (M * mean_op_time)",
    "due_gap": "(due_date[j] - est[j]) / (M * mean_op_time)",
}


def _build_summarizer_user_message(
    feedback_report: FeedbackReport,
    minimal_feedback: Optional[MinimalFeedback],
    incumbent_policy: Optional[dict[str, Any]],
    rejected_history: Optional[list[PolicyHistoryEntry]] = None,
    max_words: int = DEFAULT_SUMMARY_MAX_WORDS,
    previous_summary: Optional[str] = None,
) -> str:
    """Assemble the structured input packet given to the Summarizer Agent."""
    is_refresh = bool(previous_summary and str(previous_summary).strip())
    if is_refresh:
        header = (
            f"SUMMARY REFRESH: A previous summary of this incumbent's counterexamples was already "
            f"provided. Write a NEW strictly factual summary paragraph (ONE plain-text paragraph, "
            f"strictly <= {max_words} words) that surfaces under-emphasized counterexample patterns "
            f"(e.g., secondary clusters, context-regime splits, opposing-sign patterns, or unread features) "
            f"without repeating the previous summary verbatim and without proposing edits."
        )
    else:
        header = (
            f"Objectively summarize the counterexample report below into ONE plain-text factual paragraph "
            f"of at most {max_words} words (facts only; do NOT suggest edits or policy changes)."
        )
    sections: list[str] = [header]
    if minimal_feedback is not None:
        sections.append("## Global Incumbent Diagnostics\n" + minimal_feedback.render_text())
    unread_feats = list(getattr(feedback_report, "unread_base_features", []) or [])
    if unread_feats:
        u_lines = [
            f"- {fname}: {_BASE_FEATURE_DEFS.get(fname, 'candidate feature')}"
            for fname in unread_feats
        ]
        sections.append(
            "## Completely Unread Base Features (Not Used by ANY Unit in Current Policy)\n"
            + "\n".join(u_lines)
        )
    else:
        sections.append("## Completely Unread Base Features\n- None (all active base features are read).")
    if isinstance(incumbent_policy, dict):
        # Compact single-line JSON keeps summarizer context tidy.
        sections.append("## Current Incumbent Policy Spec\n" + json.dumps(incumbent_policy))
    if is_refresh:
        sections.append(
            "## Previous Summary Paragraph (Already Shown to Writer)\n"
            + str(previous_summary).strip()
        )
    if rejected_history:
        rej_lines: list[str] = []
        for entry in rejected_history[-10:]:
            diff_txt = "; ".join(entry.diff_vs_incumbent) if entry.diff_vs_incumbent else "(no diff)"
            reason_snip = (entry.reasoning or "").strip().replace("\n", " ")
            if len(reason_snip) > 140:
                reason_snip = reason_snip[:137] + "..."
            rej_lines.append(
                f"- CE {entry.ce_iter}: val_gap={entry.val_gap:.4f} "
                f"(delta={entry.delta_vs_incumbent:+.4f}), train_gap={entry.train_gap:.4f} "
                f"| changes: {diff_txt}"
                + (f" | idea: {reason_snip}" if reason_snip else "")
            )
        sections.append("## Recent Rejected Attempts Against This Incumbent\n" + "\n".join(rej_lines))
    sections.append("## Raw 3-Layer CP-SAT Counterexample Report\n" + feedback_report.text)
    sections.append(
        f"Write ONLY the single factual summary paragraph now (strictly <= {max_words} words, no bullets, headings, or edit recommendations)."
    )
    return "\n\n".join(sections)


class BaseCounterexampleSummarizer:
    """Abstract base class for Counterexample Summarizer Agents."""

    def __init__(self, max_words: int = DEFAULT_SUMMARY_MAX_WORDS) -> None:
        self.max_words = max(1, int(max_words))
        self.call_count: int = 0
        self.request_logger: Optional[Callable[[dict[str, Any], list[dict[str, str]]], None]] = None
        self.request_context: dict[str, Any] = {}

    def summarize(
        self,
        feedback_report: FeedbackReport,
        minimal_feedback: Optional[MinimalFeedback] = None,
        incumbent_policy: Optional[dict[str, Any]] = None,
        rejected_history: Optional[list[PolicyHistoryEntry]] = None,
        max_words: Optional[int] = None,
        previous_summary: Optional[str] = None,
    ) -> SummarizerResult:
        raise NotImplementedError


class StubCounterexampleSummarizer(BaseCounterexampleSummarizer):
    """Deterministic offline summarizer (used by `--llm stub`, tests, and safe API fallback)."""

    def __init__(self, max_words: int = DEFAULT_SUMMARY_MAX_WORDS) -> None:
        super().__init__(max_words=max_words)
        self.model: str = "stub"

    def summarize(
        self,
        feedback_report: FeedbackReport,
        minimal_feedback: Optional[MinimalFeedback] = None,
        incumbent_policy: Optional[dict[str, Any]] = None,
        rejected_history: Optional[list[PolicyHistoryEntry]] = None,
        max_words: Optional[int] = None,
        previous_summary: Optional[str] = None,
    ) -> SummarizerResult:
        t0 = time.perf_counter()
        limit = int(max_words if max_words is not None else self.max_words)
        parts: list[str] = []
        if previous_summary and str(previous_summary).strip():
            n_rej = len(rejected_history) if rejected_history else 0
            parts.append(
                f"Refreshed counterexample summary after {n_rej} rejected attempt(s) on this incumbent:"
            )

        # 1. Global-vs-early-t* standalone expert factual summary.
        standalone = (
            dict(minimal_feedback.standalone_expert_gaps)
            if (minimal_feedback is not None and minimal_feedback.standalone_expert_gaps)
            else dict(getattr(feedback_report, "standalone_expert_gaps", {}) or {})
        )
        usage = dict(minimal_feedback.expert_usage) if minimal_feedback is not None else {}
        policy_gap = (
            float(minimal_feedback.train_gap)
            if minimal_feedback is not None
            else float(feedback_report.mean_gap)
        )
        if standalone:
            best_exp, best_g = min(standalone.items(), key=lambda kv: kv[1])
            worst_exp, worst_g = max(standalone.items(), key=lambda kv: kv[1])
            if worst_exp != best_exp and best_g + 0.03 < policy_gap and usage.get(worst_exp, 0.0) >= 0.15:
                parts.append(
                    f"Expert {best_exp} has a {best_g * 100:.1f}% standalone train gap versus "
                    f"{policy_gap * 100:.1f}% combined, while {worst_exp} ({worst_g * 100:.1f}% standalone) "
                    f"fires on {usage.get(worst_exp, 0.0) * 100:.1f}% of all decisions."
                )

        # 2. Dominant failure clusters & unread features (strictly factual).
        clusters = list(getattr(feedback_report, "clusters", []) or [])
        if clusters:
            top = clusters[:2]
            cl_desc: list[str] = []
            unread_all: list[str] = []
            for cl in top:
                ftype, main_feat, direction = cl.signature
                dom_exp = cl.dominant_expert or "policy"
                dir_word = "higher" if direction == "+" else "lower"
                cl_desc.append(
                    f"{ftype} in {dom_exp} where chosen had {dir_word} {main_feat} "
                    f"({cl.count} cases, total regret {cl.total_regret:.0f})"
                )
                for feat_name, _cnt in getattr(cl, "frequent_unread", [])[:2]:
                    if feat_name not in unread_all:
                        unread_all.append(feat_name)
            for feat_name in getattr(feedback_report, "unread_base_features", []) or []:
                if feat_name not in unread_all:
                    unread_all.append(feat_name)
            parts.append("Top recurring counterexample patterns are " + " and ".join(cl_desc) + ".")
            if unread_all:
                parts.append(
                    f"Active candidate features not read by any unit in the current policy include "
                    f"{', '.join(unread_all[:4])}."
                )
        else:
            unread_global = list(getattr(feedback_report, "unread_base_features", []) or [])
            unread_note = (
                f" Completely unread base features: {', '.join(unread_global[:4])}."
                if unread_global
                else ""
            )
            parts.append(
                f"No actionable counterexample clusters were extracted (mean train gap {policy_gap * 100:.1f}%)."
                f"{unread_note}"
            )

        raw = " ".join(parts)
        summary, truncated = enforce_max_words(raw, max_words=limit)
        self.call_count += 1
        return SummarizerResult(
            summary=summary,
            word_count=len(summary.split()),
            max_words=limit,
            truncated=truncated,
            elapsed_s=time.perf_counter() - t0,
            backend="StubCounterexampleSummarizer",
            model="stub",
            raw_response=raw,
            used_fallback=False,
        )


class LLMCounterexampleSummarizer(BaseCounterexampleSummarizer):
    """LLM-backed Counterexample Summarizer (OpenRouter or Ollama)."""

    def __init__(
        self,
        backend_type: str,
        model: str,
        prompt_path: str | Path = DEFAULT_SUMMARIZER_PROMPT_PATH,
        max_words: int = DEFAULT_SUMMARY_MAX_WORDS,
        api_key: Optional[str] = None,
        ollama_url: Optional[str] = None,
        ollama_num_ctx: int = 16384,
        temperature: float = 0.2,
        reasoning_effort: Optional[str] = "low",
        stream: bool = True,
        total_timeout: float = 120.0,
        max_retries: int = 1,
    ) -> None:
        super().__init__(max_words=max_words)
        self.backend_type = backend_type.strip().lower()
        self.model = model
        self.prompt_path = Path(prompt_path)
        self.system_template = (
            load_prompt_file(self.prompt_path)
            if self.prompt_path.is_file()
            else (
                "Summarize the JSSP counterexample report into ONE plain-text paragraph "
                "of at most {max_words} words using exact feature and expert names."
            )
        )
        self.max_retries = max(0, int(max_retries))

        if self.backend_type == "openrouter":
            self._transport: OpenRouterLLMWriter | OllamaLLMWriter = OpenRouterLLMWriter(
                OpenRouterConfig(
                    model=model,
                    api_key=api_key,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    stream=stream,
                    total_timeout=total_timeout,
                    max_retries=0,
                )
            )
        elif self.backend_type == "ollama":
            self._transport = OllamaLLMWriter(
                OllamaConfig(
                    model=model,
                    base_url=ollama_url,
                    num_ctx=ollama_num_ctx,
                    temperature=temperature,
                    json_mode=False,  # Summarizer returns plain-text paragraph, NOT JSON!
                    stream=stream,
                    total_timeout=total_timeout,
                    max_retries=0,
                )
            )
        else:
            raise ValueError(
                f"Unsupported summarizer backend_type {backend_type!r}. Expected 'openrouter' or 'ollama'."
            )

    def summarize(
        self,
        feedback_report: FeedbackReport,
        minimal_feedback: Optional[MinimalFeedback] = None,
        incumbent_policy: Optional[dict[str, Any]] = None,
        rejected_history: Optional[list[PolicyHistoryEntry]] = None,
        max_words: Optional[int] = None,
        previous_summary: Optional[str] = None,
    ) -> SummarizerResult:
        t0 = time.perf_counter()
        limit = int(max_words if max_words is not None else self.max_words)
        system_msg = self.system_template.replace("{max_words}", str(limit))
        user_msg = _build_summarizer_user_message(
            feedback_report=feedback_report,
            minimal_feedback=minimal_feedback,
            incumbent_policy=incumbent_policy,
            rejected_history=rejected_history,
            max_words=limit,
            previous_summary=previous_summary,
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            ctx = {**self.request_context, "role": "summarizer"}
            self._transport.request_context = ctx
            if self.request_logger is not None:
                self.request_logger(
                    {
                        **ctx,
                        "attempt": attempt + 1,
                        "backend": f"Summarizer({type(self._transport).__name__})",
                        "model": self.model,
                    },
                    messages,
                )
            try:
                raw_content = self._transport._post_chat_completion(messages)
                self.call_count += 1
                summary, truncated = enforce_max_words(raw_content, max_words=limit)
                if summary:
                    return SummarizerResult(
                        summary=summary,
                        word_count=len(summary.split()),
                        max_words=limit,
                        truncated=truncated,
                        elapsed_s=time.perf_counter() - t0,
                        backend=f"LLMCounterexampleSummarizer({self.backend_type})",
                        model=self.model,
                        raw_response=raw_content,
                        used_fallback=False,
                    )
                last_err = ValueError("Summarizer LLM returned empty text.")
            except (TimeoutError, RuntimeError, ValueError) as exc:
                last_err = exc

            if attempt < self.max_retries:
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your previous attempt failed ({last_err}). Keep reasoning minimal and immediately "
                            f"return ONE plain-text paragraph of at most {limit} words."
                        ),
                    }
                )

        # Safe fallback: never abort a CEGIS synthesis run due to a summarizer API hiccup.
        fallback = StubCounterexampleSummarizer(max_words=limit).summarize(
            feedback_report=feedback_report,
            minimal_feedback=minimal_feedback,
            incumbent_policy=incumbent_policy,
            rejected_history=rejected_history,
            max_words=limit,
            previous_summary=previous_summary,
        )
        fallback.used_fallback = True
        fallback.elapsed_s = time.perf_counter() - t0
        fallback.raw_response = f"[fallback after summarizer error: {last_err}] {fallback.raw_response}"
        return fallback


def build_counterexample_summarizer(
    writer_llm_type: str = "stub",
    writer_model: Optional[str] = None,
    summarizer_llm_type: Optional[str] = None,
    summarizer_model: Optional[str] = None,
    prompt_dir: str | Path = DEFAULT_PROMPT_DIR,
    max_words: int = DEFAULT_SUMMARY_MAX_WORDS,
    api_key: Optional[str] = None,
    ollama_url: Optional[str] = None,
    ollama_num_ctx: int = 16384,
    reasoning_effort: Optional[str] = "low",
    stream: bool = True,
    total_timeout: Optional[float] = None,
) -> BaseCounterexampleSummarizer:
    """Build the Counterexample Summarizer Agent.

    If `summarizer_model` (or `summarizer_llm_type`) is explicitly provided, uses that
    separate LLM; otherwise reuses the Writer's backend and model.
    """
    eff_type = (summarizer_llm_type or writer_llm_type or "stub").strip().lower()
    if eff_type == "stub":
        return StubCounterexampleSummarizer(max_words=max_words)

    if eff_type == "openrouter":
        eff_model = (
            summarizer_model
            or writer_model
            or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        )
        eff_timeout = float(total_timeout) if total_timeout is not None else 120.0
    elif eff_type == "ollama":
        eff_model = (
            summarizer_model
            or writer_model
            or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
        )
        eff_timeout = float(total_timeout) if total_timeout is not None else 180.0
    else:
        raise ValueError(
            f"Unsupported summarizer backend {eff_type!r}. Available: stub, openrouter, ollama."
        )

    prompt_path = Path(prompt_dir) / "summarizer_prompt.txt"
    return LLMCounterexampleSummarizer(
        backend_type=eff_type,
        model=eff_model,
        prompt_path=prompt_path,
        max_words=max_words,
        api_key=api_key,
        ollama_url=ollama_url,
        ollama_num_ctx=ollama_num_ctx,
        reasoning_effort=reasoning_effort,
        stream=stream,
        total_timeout=eff_timeout,
    )
