"""LLM Weight-Space Programming (WSP) writers (OpenRouter, Ollama, Stub) for CEGIS-Dispatch.

Loads `system_prompt.txt` and `context_prompt.txt` from the `prompt/` directory and
communicates with either:
- OpenRouter's OpenAI-compatible Chat Completions endpoint (`OpenRouterLLMWriter`), or
- A local Ollama server via its native `/api/chat` endpoint (`OllamaLLMWriter`),
using only the Python standard library (`urllib.request`, zero extra dependencies).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional

from models.moe import DEFAULT_BUDGET
from utils.llm_utils import (
    DEFAULT_CONTEXT_PROMPT_PATH,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_PROMPT_DIR,
    DEFAULT_SYSTEM_PROMPT_PATH,
    OPENROUTER_API_URL,
    HypothesisEntry,
    PolicyHistory,
    PolicyHistoryEntry,
    PolicyProposal,
    StubLLMWriter,
    extract_json_object,
    format_counterexamples,
    format_current_weights,
    format_feedback_section,
    format_hypothesis_history,
    format_minimal_feedback,
    format_parameter_specs,
    format_policy_history,
    format_search_status,
    format_train_summary,
    load_prompt_file,
    parse_policy_response,
    parse_weight_response,
    render_context_template,
    render_system_prompt,
    resolve_ollama_base_url,
    resolve_openrouter_api_key,
)

if TYPE_CHECKING:
    from feedback import FeedbackReport, MinimalFeedback
    from oracle import CounterExample
    from scorer import Scorer


class BaseLLMWriter:
    """Abstract interface for the LLM Weight-Space Programming (WSP) writer."""

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        context_prompt: Optional[str] = None,
        system_prompt_path: str | Path = DEFAULT_SYSTEM_PROMPT_PATH,
        context_prompt_path: str | Path = DEFAULT_CONTEXT_PROMPT_PATH,
    ) -> None:
        self.system_prompt_path = Path(system_prompt_path)
        self.context_prompt_path = Path(context_prompt_path)

        if system_prompt is not None:
            self.system_prompt = system_prompt
        elif self.system_prompt_path.is_file():
            self.system_prompt = load_prompt_file(self.system_prompt_path)
        else:
            self.system_prompt = ""

        if context_prompt is not None:
            self.context_prompt = context_prompt
        elif self.context_prompt_path.is_file():
            self.context_prompt = load_prompt_file(self.context_prompt_path)
        else:
            self.context_prompt = ""

    def propose_policy(
        self,
        scorer: Scorer,
        train_instances: Optional[list[dict[str, Any]]] = None,
        verification_feedback: Optional[str] = None,
        verification_warnings: Optional[list[str]] = None,
        counterexamples: Optional[list[CounterExample]] = None,
        policy_history: Optional[list[PolicyHistoryEntry]] = None,
        hypothesis_history: Optional[list[HypothesisEntry]] = None,
        feedback_report: Optional[FeedbackReport] = None,
        stall_counter: int = 0,
        max_stall: Optional[int] = None,
        omit_current_policy: bool = False,
        minimal_feedback: Optional[MinimalFeedback] = None,
        summarized_counterexamples: Optional[str] = None,
        hint_stall: Optional[int] = None,
        feedback_mode: Optional[str] = None,
    ) -> PolicyProposal:
        """Return a `PolicyProposal` containing a candidate policy spec or weight dict."""
        raise NotImplementedError


class ChatLLMWriter(BaseLLMWriter):
    """Shared chat-completion prompt builder, parse-retry loop, and history handler."""

    def __init__(self, config: Any) -> None:
        self.config = config
        system_prompt = load_prompt_file(config.system_prompt_path)
        context_prompt = load_prompt_file(config.context_prompt_path)
        super().__init__(
            system_prompt=system_prompt,
            context_prompt=context_prompt,
            system_prompt_path=config.system_prompt_path,
            context_prompt_path=config.context_prompt_path,
        )
        self.conversation: list[dict[str, str]] = []
        self.last_raw_response: str = ""
        self.last_thinking: str = ""
        self.last_reasoning: str = ""
        self.last_hypothesis: Optional[str] = None
        self.call_count: int = 0
        self.request_logger: Optional[Callable[[dict[str, Any], list[dict[str, str]]], None]] = None
        self.request_context: dict[str, Any] = {}

    def _build_user_message(
        self,
        scorer: Scorer,
        train_instances: Optional[list[dict[str, Any]]],
        verification_feedback: Optional[str],
        verification_warnings: Optional[list[str]],
        counterexamples: Optional[list[CounterExample]],
        policy_history: Optional[list[PolicyHistoryEntry]],
        hypothesis_history: Optional[list[HypothesisEntry]],
        feedback_report: Optional[FeedbackReport] = None,
        stall_counter: int = 0,
        max_stall: Optional[int] = None,
        omit_current_policy: bool = False,
        minimal_feedback: Optional[MinimalFeedback] = None,
        summarized_counterexamples: Optional[str] = None,
        hint_stall: Optional[int] = None,
        feedback_mode: Optional[str] = None,
    ) -> str:
        spec_for_status: Optional[dict[str, Any]] = None
        budget_for_status: Optional[dict[str, Any]] = None
        if scorer.is_spec_driven:
            budget = getattr(scorer.config, "budget", None) or DEFAULT_BUDGET
            budget_for_status = budget
            param_specs_str = f"NamedGatedMoE JSON spec (structural budget: {json.dumps(budget)})"
            if omit_current_policy:
                current_policy_str = (
                    "None (initial synthesis step — design an original NamedGatedMoE policy from scratch "
                    "using the features, structural budget, and JSON schema above)."
                )
            else:
                spec = scorer.get_candidate_spec() or scorer.model.to_spec()
                spec_for_status = spec
                current_policy_str = (
                    json.dumps(spec, indent=2) if self.config.include_current_weights else "(omitted)"
                )
        else:
            state_dict = scorer.get_weights(clone=True, cpu=True)
            current_policy_str = (
                "(initial synthesis step — propose initial weights from scratch)"
                if omit_current_policy
                else (
                    format_current_weights(
                        state_dict, max_elements_inline=self.config.max_elements_inline
                    )
                    if self.config.include_current_weights
                    else "(omitted)"
                )
            )
            param_specs_str = format_parameter_specs(state_dict)

        warnings_str = (
            "\n".join(f"  - {w}" for w in verification_warnings)
            if verification_warnings
            else "None."
        )
        has_summary = bool(summarized_counterexamples and str(summarized_counterexamples).strip())
        cex_section = format_feedback_section(
            counterexamples=counterexamples,
            feature_names=scorer.feature_names,
            feedback_report=feedback_report,
            summarized_counterexamples=summarized_counterexamples,
            minimal_feedback=minimal_feedback,
            stall_counter=stall_counter,
            hint_stall=hint_stall,
            max_stall=max_stall,
            feedback_mode=feedback_mode,
        )
        fields = {
            "model_type": scorer.model_type,
            "in_features": scorer.in_features,
            "feature_names": ", ".join(scorer.feature_names),
            "parameter_specs": param_specs_str,
            "current_policy": current_policy_str,
            "current_weights": current_policy_str,
            "minimal_feedback": format_minimal_feedback(
                minimal_feedback, raw_gap_only=(feedback_mode == "raw_gap_only")
            ),
            "search_status": format_search_status(
                stall_counter=stall_counter,
                max_stall=max_stall,
                spec=spec_for_status,
                budget=budget_for_status,
                init_from_scratch=omit_current_policy,
                hint_stall=hint_stall,
                hints_active=has_summary,
                feedback_mode=feedback_mode,
            ),
            "train_summary": format_train_summary(
                train_instances, use_due_dates=getattr(scorer, "use_due_dates", True)
            ),
            "policy_history": format_policy_history(policy_history),
            "hypothesis_history": format_hypothesis_history(hypothesis_history),
            "verification_feedback": verification_feedback or "None (no verification failures).",
            "verification_warnings": warnings_str,
            "counterexamples": cex_section,
        }
        return render_context_template(self.context_prompt, fields)

    def _post_chat_completion(self, messages: list[dict[str, str]]) -> str:
        raise NotImplementedError

    def propose_policy(
        self,
        scorer: Scorer,
        train_instances: Optional[list[dict[str, Any]]] = None,
        verification_feedback: Optional[str] = None,
        verification_warnings: Optional[list[str]] = None,
        counterexamples: Optional[list[CounterExample]] = None,
        policy_history: Optional[list[PolicyHistoryEntry]] = None,
        hypothesis_history: Optional[list[HypothesisEntry]] = None,
        feedback_report: Optional[FeedbackReport] = None,
        stall_counter: int = 0,
        max_stall: Optional[int] = None,
        omit_current_policy: bool = False,
        minimal_feedback: Optional[MinimalFeedback] = None,
        summarized_counterexamples: Optional[str] = None,
        hint_stall: Optional[int] = None,
        feedback_mode: Optional[str] = None,
    ) -> PolicyProposal:
        budget = getattr(scorer.config, "budget", None) if scorer.config is not None else None
        rendered_system = render_system_prompt(
            self.system_prompt,
            use_due_dates=getattr(scorer, "use_due_dates", True),
            budget=budget,
        )
        user_msg = self._build_user_message(
            scorer=scorer,
            train_instances=train_instances,
            verification_feedback=verification_feedback,
            verification_warnings=verification_warnings,
            counterexamples=counterexamples,
            policy_history=policy_history,
            hypothesis_history=hypothesis_history,
            feedback_report=feedback_report,
            stall_counter=stall_counter,
            max_stall=max_stall,
            omit_current_policy=omit_current_policy,
            minimal_feedback=minimal_feedback,
            summarized_counterexamples=summarized_counterexamples,
            hint_stall=hint_stall,
            feedback_mode=feedback_mode,
        )

        history = (
            self.conversation[-(2 * self.config.max_history_turns) :]
            if self.config.keep_history
            else []
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": rendered_system},
            *history,
            {"role": "user", "content": user_msg},
        ]

        last_err: Optional[Exception] = None
        for attempt in range(self.config.max_retries + 1):
            if self.request_logger is not None:
                self.request_logger(
                    {
                        **self.request_context,
                        "role": "writer",
                        "attempt": attempt + 1,
                        "backend": type(self).__name__,
                        "model": getattr(self.config, "model", None),
                    },
                    messages,
                )
            try:
                raw_content = self._post_chat_completion(messages)
            except TimeoutError as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    sys.stdout.write(
                        f"\n[LLM timeout] {exc} — retrying with brief-thinking nudge "
                        f"(attempt {attempt + 2}/{self.config.max_retries + 1})...\n"
                    )
                    sys.stdout.flush()
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                "Your previous attempt timed out during internal reasoning before "
                                "finishing output. Keep your internal reasoning very brief (a few "
                                "sentences at most) and immediately return ONLY the valid JSON object."
                            ),
                        }
                    )
                    continue
                raise RuntimeError(str(exc)) from exc
            self.last_raw_response = raw_content
            self.call_count += 1
            try:
                if not raw_content.strip():
                    hint = (
                        " (model emitted thinking tokens only and ran out of output budget)"
                        if self.last_thinking
                        else " (empty response)"
                    )
                    raise ValueError(f"LLM returned empty content{hint}.")
                proposal = parse_policy_response(raw_content, scorer)
                self.last_reasoning = proposal.reasoning
                self.last_hypothesis = proposal.hypothesis
                if self.config.keep_history:
                    self.conversation.append({"role": "user", "content": user_msg})
                    self.conversation.append({"role": "assistant", "content": raw_content})
                return proposal
            except ValueError as exc:
                last_err = exc
                if attempt < self.config.max_retries:
                    if raw_content.strip():
                        messages.append({"role": "assistant", "content": raw_content})
                        nudge = (
                            f"Your previous response could not be parsed: {exc}\n"
                            "Please return ONLY a valid JSON object matching the required format."
                        )
                    else:
                        nudge = (
                            f"Your previous attempt produced no JSON content: {exc}\n"
                            "Keep your internal reasoning brief and immediately return ONLY a valid JSON object."
                        )
                    messages.append({"role": "user", "content": nudge})

        raise RuntimeError(
            f"{type(self).__name__} failed to produce a valid policy after "
            f"{self.config.max_retries + 1} attempts. Last error: {last_err}"
        )


# ---------------------------------------------------------------------------
# Live Terminal Stream Printer (Thinking + Generation)
# ---------------------------------------------------------------------------


class _LiveStreamPrinter:
    """Streams LLM thinking and output tokens directly to stdout without polluting `.log` files."""

    _DIM_CYAN = "\033[2;36m"
    _BOLD_BLUE = "\033[1;34m"
    _RESET = "\033[0m"

    def __init__(
        self,
        model: str,
        context: Optional[dict[str, Any]] = None,
        enabled: bool = True,
    ) -> None:
        self.model = model
        self.context = dict(context or {})
        self.enabled = bool(enabled)
        self._use_color = bool(self.enabled and hasattr(sys.stdout, "isatty") and sys.stdout.isatty())
        self._phase: Optional[str] = None
        self._t0: float = time.perf_counter()
        self._last_hb: float = 0.0
        self._thinking_chars: int = 0
        self._output_chars: int = 0
        self._in_color: bool = False

    def _write(self, text: str) -> None:
        if not self.enabled or not text:
            return
        sys.stdout.write(text)
        sys.stdout.flush()

    def _reset_color(self) -> None:
        if self._in_color:
            self._write(self._RESET)
            self._in_color = False

    def start(self) -> None:
        if not self.enabled:
            return
        self._t0 = time.perf_counter()
        role = str(self.context.get("role", "writer")).lower()
        ce = self.context.get("ce_iter", "?")
        if role == "summarizer":
            stall = self.context.get("stall_counter", "?")
            self._write(f"\n[SUMMARIZER -> {self.model} | CE {ce} Stall {stall}] streaming")
        else:
            ver = self.context.get("ver_iter", "?")
            self._write(f"\n[LLM -> {self.model} | CE {ce} Ver {ver}] streaming")
        self._last_hb = self._t0

    def heartbeat(self) -> None:
        """Show subtle proof-of-life dots during provider keep-alive pauses before first token."""
        if not self.enabled or self._phase is not None:
            return
        now = time.perf_counter()
        if now - self._last_hb >= 1.5:
            self._write(".")
            self._last_hb = now

    def write_thinking(self, text: str) -> None:
        if not text:
            return
        self._thinking_chars += len(text)
        if not self.enabled:
            return
        if self._phase != "thinking":
            self._reset_color()
            self._phase = "thinking"
            header = f"\n--- [LLM Thinking | {self.model}] ---\n"
            if self._use_color:
                self._write(self._DIM_CYAN + header)
                self._in_color = True
            else:
                self._write(header)
        self._write(text)

    def write_content(self, text: str) -> None:
        if not text:
            return
        self._output_chars += len(text)
        if not self.enabled:
            return
        if self._phase != "output":
            self._reset_color()
            self._phase = "output"
            header = f"\n--- [LLM Output | {self.model}] ---\n"
            if self._use_color:
                self._write(self._BOLD_BLUE + header + self._RESET)
            else:
                self._write(header)
        self._write(text)

    def finish(self) -> None:
        if not self.enabled:
            return
        self._reset_color()
        elapsed = time.perf_counter() - self._t0
        parts = [f"{elapsed:.1f}s"]
        if self._thinking_chars > 0:
            parts.append(f"thinking={self._thinking_chars} chars")
        parts.append(f"output={self._output_chars} chars")
        self._write(f"\n--- [LLM Done | {' | '.join(parts)}] ---\n")


def _extract_reasoning_text(obj: dict[str, Any]) -> str:
    """Extract thinking/reasoning delta text from OpenRouter / OpenAI-compatible delta or message."""
    for key in ("reasoning", "reasoning_content"):
        val = obj.get(key)
        if isinstance(val, str) and val:
            return val
    details = obj.get("reasoning_details")
    if isinstance(details, list):
        pieces: list[str] = []
        for item in details:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("summary") or ""
                if isinstance(txt, str) and txt:
                    pieces.append(txt)
        return "".join(pieces)
    return ""


def _extract_content_text(val: Any) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        return "".join(part.get("text", "") for part in val if isinstance(part, dict))
    return ""


# ---------------------------------------------------------------------------
# OpenRouter Backend
# ---------------------------------------------------------------------------


@dataclass
class OpenRouterConfig:
    """Configuration for `OpenRouterLLMWriter`."""

    model: str = "openai/gpt-4o-mini"
    api_key: Optional[str] = None
    base_url: str = OPENROUTER_API_URL
    system_prompt_path: str | Path = DEFAULT_SYSTEM_PROMPT_PATH
    context_prompt_path: str | Path = DEFAULT_CONTEXT_PROMPT_PATH
    temperature: float = 0.2
    max_tokens: Optional[int] = None
    reasoning_effort: Optional[str] = None  # Optional: "low", "medium", "high", or "none"
    timeout: float = 120.0                  # Per-socket-read idle timeout (seconds)
    total_timeout: float = 240.0            # Hard wall-clock deadline per request (seconds)
    max_retries: int = 2
    site_url: Optional[str] = None
    app_name: str = "CEGIS-Dispatch"
    include_current_weights: bool = True
    max_elements_inline: int = 2048
    keep_history: bool = False
    max_history_turns: int = 10
    stream: bool = True


class OpenRouterLLMWriter(ChatLLMWriter):
    """LLM Weight-Space Programming writer backed by OpenRouter Chat Completions API."""

    def __init__(self, config: Optional[OpenRouterConfig] = None) -> None:
        super().__init__(config if config is not None else OpenRouterConfig())

    def _post_chat_completion(self, messages: list[dict[str, str]]) -> str:
        api_key = resolve_openrouter_api_key(self.config.api_key)
        # Always stream SSE over the wire so `total_timeout` is strictly enforced on every
        # chunk and `: OPENROUTER PROCESSING` keep-alive heartbeat (OpenRouter non-streaming
        # keep-alive whitespace otherwise resets socket idle timeouts indefinitely).
        # `self.config.stream` controls only live terminal printing.
        print_stream = bool(self.config.stream)
        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "stream": True,
        }
        if self.config.max_tokens is not None:
            body["max_tokens"] = self.config.max_tokens
        if self.config.reasoning_effort:
            eff = str(self.config.reasoning_effort).strip().lower()
            if eff == "none":
                body["reasoning"] = {"enabled": False}
            elif eff != "omit":
                body["reasoning"] = {"effort": eff}

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "X-Title": self.config.app_name,
        }
        if self.config.site_url:
            headers["HTTP-Referer"] = self.config.site_url

        req = urllib.request.Request(
            self.config.base_url,
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        printer = _LiveStreamPrinter(
            model=self.config.model,
            context=self.request_context,
            enabled=print_stream,
        )
        printer.start()
        deadline = (
            time.perf_counter() + float(self.config.total_timeout)
            if self.config.total_timeout and self.config.total_timeout > 0
            else None
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                ctype = str(resp.headers.get("Content-Type", "")).lower()
                if "text/event-stream" in ctype:
                    thinking_parts: list[str] = []
                    content_parts: list[str] = []
                    for raw_line in resp:
                        if deadline is not None and time.perf_counter() > deadline:
                            self.last_thinking = "".join(thinking_parts)
                            raise TimeoutError(
                                f"OpenRouter request exceeded total_timeout={self.config.total_timeout:.0f}s "
                                f"for model {self.config.model!r} "
                                f"(thinking={sum(len(p) for p in thinking_parts)} chars, "
                                f"output={sum(len(p) for p in content_parts)} chars)"
                            )
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        if line.startswith(":"):
                            printer.heartbeat()
                            continue
                        if not line.startswith("data:"):
                            continue
                        payload_str = line[len("data:") :].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            chunk = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk, dict) and chunk.get("error"):
                            raise RuntimeError(
                                f"OpenRouter stream error for model {self.config.model!r}: {chunk['error']}"
                            )
                        choices = chunk.get("choices") or []
                        if not choices or not isinstance(choices[0], dict):
                            continue
                        delta = choices[0].get("delta") or choices[0].get("message") or {}
                        if not isinstance(delta, dict):
                            continue
                        think_txt = _extract_reasoning_text(delta)
                        if think_txt:
                            thinking_parts.append(think_txt)
                            printer.write_thinking(think_txt)
                        cont_txt = _extract_content_text(delta.get("content"))
                        if cont_txt:
                            content_parts.append(cont_txt)
                            printer.write_content(cont_txt)
                    self.last_thinking = "".join(thinking_parts)
                    return "".join(content_parts)

                raw_chunks: list[bytes] = []
                while True:
                    if deadline is not None and time.perf_counter() > deadline:
                        raise TimeoutError(
                            f"OpenRouter request exceeded total_timeout={self.config.total_timeout:.0f}s "
                            f"for model {self.config.model!r}"
                        )
                    buf = resp.read(8192)
                    if not buf:
                        break
                    raw_chunks.append(buf)
                raw = b"".join(raw_chunks).decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenRouter HTTP {exc.code} error for model {self.config.model!r}: {err_body}"
            ) from exc
        except urllib.error.URLError as exc:
            if isinstance(exc.reason, TimeoutError):
                raise TimeoutError(
                    f"OpenRouter socket timed out after {self.config.timeout:.0f}s for model {self.config.model!r}"
                ) from exc
            raise RuntimeError(f"OpenRouter network error: {exc.reason}") from exc
        finally:
            printer.finish()

        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices or "message" not in choices[0]:
            raise RuntimeError(f"Unexpected OpenRouter response payload: {raw[:500]}")
        msg = choices[0]["message"]
        self.last_thinking = _extract_reasoning_text(msg) if isinstance(msg, dict) else ""
        content = _extract_content_text(msg.get("content", "") if isinstance(msg, dict) else "")
        return str(content)


# ---------------------------------------------------------------------------
# Local Ollama Backend
# ---------------------------------------------------------------------------


@dataclass
class OllamaConfig:
    """Configuration for `OllamaLLMWriter` (local Ollama `/api/chat`)."""

    model: str = "qwen2.5-coder:7b"
    base_url: Optional[str] = None
    system_prompt_path: str | Path = DEFAULT_SYSTEM_PROMPT_PATH
    context_prompt_path: str | Path = DEFAULT_CONTEXT_PROMPT_PATH
    temperature: float = 0.2
    num_ctx: int = 16384
    max_tokens: Optional[int] = None
    json_mode: bool = True
    keep_alive: Optional[str] = None
    timeout: float = 300.0
    total_timeout: float = 360.0
    max_retries: int = 2
    include_current_weights: bool = True
    max_elements_inline: int = 2048
    keep_history: bool = False
    max_history_turns: int = 10
    stream: bool = True


class OllamaLLMWriter(ChatLLMWriter):
    """Local LLM Weight-Space Programming writer backed by Ollama `/api/chat`.

    Uses Ollama's native `/api/chat` endpoint so `options.num_ctx` (default 16384)
    and `format: "json"` can be configured directly without truncating the 3-layer
    feedback report or requiring an API key.
    """

    def __init__(self, config: Optional[OllamaConfig] = None) -> None:
        cfg = config if config is not None else OllamaConfig()
        super().__init__(cfg)

    def _chat_endpoint(self) -> str:
        base = resolve_ollama_base_url(self.config.base_url)
        return f"{base}/api/chat"

    def _post_chat_completion(self, messages: list[dict[str, str]]) -> str:
        endpoint = self._chat_endpoint()
        use_stream = bool(self.config.stream)
        options: dict[str, Any] = {
            "temperature": self.config.temperature,
            "num_ctx": int(self.config.num_ctx),
        }
        if self.config.max_tokens is not None:
            options["num_predict"] = int(self.config.max_tokens)

        body: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "stream": use_stream,
            "options": options,
        }
        if self.config.json_mode:
            body["format"] = "json"
        if self.config.keep_alive is not None:
            body["keep_alive"] = self.config.keep_alive

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        printer = _LiveStreamPrinter(
            model=self.config.model,
            context=self.request_context,
            enabled=use_stream,
        )
        printer.start()
        deadline = (
            time.perf_counter() + float(self.config.total_timeout)
            if self.config.total_timeout and self.config.total_timeout > 0
            else None
        )
        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                if use_stream:
                    thinking_parts: list[str] = []
                    content_parts: list[str] = []
                    for raw_line in resp:
                        if deadline is not None and time.perf_counter() > deadline:
                            self.last_thinking = "".join(thinking_parts)
                            raise TimeoutError(
                                f"Ollama request exceeded total_timeout={self.config.total_timeout:.0f}s "
                                f"for model {self.config.model!r}"
                            )
                        line = raw_line.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            chunk = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(chunk, dict) and chunk.get("error"):
                            raise RuntimeError(
                                f"Ollama error for model {self.config.model!r}: {chunk['error']}"
                            )
                        msg = chunk.get("message") or {}
                        if isinstance(msg, dict):
                            think_txt = msg.get("thinking") or ""
                            if isinstance(think_txt, str) and think_txt:
                                thinking_parts.append(think_txt)
                                printer.write_thinking(think_txt)
                            cont_txt = msg.get("content") or ""
                            if isinstance(cont_txt, str) and cont_txt:
                                content_parts.append(cont_txt)
                                printer.write_content(cont_txt)
                        if chunk.get("done") is True:
                            break
                    self.last_thinking = "".join(thinking_parts)
                    return "".join(content_parts)

                raw = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")
            hint = ""
            if exc.code == 404:
                hint = f" (Have you pulled this model? Try: `ollama pull {self.config.model}`)"
            raise RuntimeError(
                f"Ollama HTTP {exc.code} error at {endpoint} for model {self.config.model!r}: "
                f"{err_body}{hint}"
            ) from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Could not connect to Ollama at {endpoint}: {exc.reason}. "
                "Make sure Ollama is running (`ollama serve`) or set `--ollama-url` / `OLLAMA_HOST`."
            ) from exc
        finally:
            printer.finish()

        data = json.loads(raw)
        if "error" in data and data["error"]:
            raise RuntimeError(f"Ollama error for model {self.config.model!r}: {data['error']}")
        msg = data.get("message")
        if not isinstance(msg, dict) or "content" not in msg:
            raise RuntimeError(f"Unexpected Ollama response payload: {raw[:500]}")
        self.last_thinking = str(msg.get("thinking") or "")
        return str(msg["content"])


# ---------------------------------------------------------------------------
# Registry & Factory
# ---------------------------------------------------------------------------


LLM_REGISTRY: dict[str, type] = {
    "stub": StubLLMWriter,
    "openrouter": OpenRouterLLMWriter,
    "ollama": OllamaLLMWriter,
}


def build_llm_writer(
    llm_type: str = "stub",
    prompt_dir: str | Path = DEFAULT_PROMPT_DIR,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    seed: int = 0,
    **kwargs: Any,
) -> BaseLLMWriter | StubLLMWriter:
    """Instantiate a registered LLM writer (`'stub'`, `'openrouter'`, or `'ollama'`)."""
    key = llm_type.strip().lower()
    pdir = Path(prompt_dir)
    sys_path = pdir / "system_prompt.txt"
    ctx_path = pdir / "context_prompt.txt"

    if key == "stub":
        return StubLLMWriter(
            system_prompt_path=sys_path,
            context_prompt_path=ctx_path,
            seed=seed,
            **kwargs,
        )
    if key == "openrouter":
        chosen_model = model or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
        cfg = OpenRouterConfig(
            model=chosen_model,
            api_key=api_key,
            system_prompt_path=sys_path,
            context_prompt_path=ctx_path,
            **kwargs,
        )
        return OpenRouterLLMWriter(cfg)
    if key == "ollama":
        chosen_model = model or os.environ.get("OLLAMA_MODEL", "qwen2.5-coder:7b")
        cfg = OllamaConfig(
            model=chosen_model,
            system_prompt_path=sys_path,
            context_prompt_path=ctx_path,
            **kwargs,
        )
        return OllamaLLMWriter(cfg)

    available = ", ".join(sorted(LLM_REGISTRY))
    raise ValueError(f"Unsupported llm_type {llm_type!r}. Available: {available}")
