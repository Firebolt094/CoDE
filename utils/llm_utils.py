"""Prompt formatting, policy/hypothesis history tracking, JSON parsing, and StubLLMWriter."""

from __future__ import annotations

import copy
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
from torch import Tensor

from models.moe import DEFAULT_BUDGET, make_default_spec

if TYPE_CHECKING:
    from feedback import FeedbackReport, MinimalFeedback
    from oracle import CounterExample
    from scorer import Scorer

DEFAULT_PROMPT_DIR: Path = Path(__file__).resolve().parent.parent / "prompt"
DEFAULT_SYSTEM_PROMPT_PATH: Path = DEFAULT_PROMPT_DIR / "system_prompt.txt"
DEFAULT_CONTEXT_PROMPT_PATH: Path = DEFAULT_PROMPT_DIR / "context_prompt.txt"
OPENROUTER_API_URL: str = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_AUTH_KEY_URL: str = "https://openrouter.ai/api/v1/auth/key"
OPENROUTER_CREDITS_URL: str = "https://openrouter.ai/api/v1/credits"
DEFAULT_OLLAMA_BASE_URL: str = "http://localhost:11434"


# ---------------------------------------------------------------------------
# Policy Proposal, History, and Hypothesis Tracking Structures
# ---------------------------------------------------------------------------


@dataclass
class PolicyProposal:
    """Output of `LLMWriter.propose_policy(...)`."""

    policy: dict[str, Any]            # NamedGatedMoE spec dict OR weight state_dict
    reasoning: str = ""
    hypothesis: Optional[str] = None  # Non-None when LLM states/updates a hypothesis
    target: list[str] = field(default_factory=list)  # Cluster IDs targeted by this patch (e.g. ["cl_1"])
    raw_response: str = ""


@dataclass
class PolicyHistoryEntry:
    """Record of one evaluated policy (accepted or rejected) passed back to the LLM."""

    ce_iter: int
    status: Literal["accepted", "rejected"]
    train_gap: float
    val_gap: float
    val_makespan: float
    delta_vs_incumbent: float
    hypothesis: Optional[str] = None
    reasoning: str = ""
    target: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    diff_vs_incumbent: list[str] = field(default_factory=list)
    policy_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class HypothesisEntry:
    """Chronological record of explicit hypothesis updates made by the LLM."""

    ce_iter: int
    ver_iter: int
    hypothesis: str
    status: str = "proposed"
    val_gap: Optional[float] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PolicyHistory:
    """Manages accepted/rejected policy history with rejection purging and N-cap.

    Rules:
    - On acceptance: purge ALL rejected entries, append the accepted entry, and retain
      only the last `max_accepted` (default N=5) accepted entries.
    - On rejection: append to `rejected` (visible to the LLM until the next acceptance).
    - Hypothesis updates: recorded in `hypothesis_history` specifically when the LLM
      introduces or changes its hypothesis.
    """

    def __init__(self, max_accepted: int = 5) -> None:
        if max_accepted < 1:
            raise ValueError(f"max_accepted must be >= 1, got {max_accepted}")
        self.max_accepted = int(max_accepted)
        self.accepted: list[PolicyHistoryEntry] = []
        self.rejected: list[PolicyHistoryEntry] = []
        self.hypothesis_history: list[HypothesisEntry] = []
        self.current_hypothesis: Optional[str] = None

    def record_accepted(self, entry: PolicyHistoryEntry) -> None:
        self.rejected.clear()
        self.accepted.append(entry)
        if len(self.accepted) > self.max_accepted:
            self.accepted = self.accepted[-self.max_accepted :]

    def record_rejected(self, entry: PolicyHistoryEntry) -> None:
        self.rejected.append(entry)

    def record_hypothesis(
        self,
        ce_iter: int,
        ver_iter: int,
        hypothesis: Optional[str],
        status: str = "proposed",
        val_gap: Optional[float] = None,
    ) -> bool:
        """Record `hypothesis` iff it is non-empty and changed from `current_hypothesis`."""
        if not hypothesis or not str(hypothesis).strip():
            return False
        cleaned = str(hypothesis).strip()
        if cleaned == self.current_hypothesis:
            return False
        self.current_hypothesis = cleaned
        self.hypothesis_history.append(
            HypothesisEntry(
                ce_iter=ce_iter,
                ver_iter=ver_iter,
                hypothesis=cleaned,
                status=status,
                val_gap=val_gap,
            )
        )
        return True

    def entries_for_llm(self) -> list[PolicyHistoryEntry]:
        """Return the last `N` accepted policies plus all rejected attempts since last accept."""
        return list(self.accepted) + list(self.rejected)


# ---------------------------------------------------------------------------
# Prompt & Environment Helpers
# ---------------------------------------------------------------------------


def load_prompt_file(path: str | Path) -> str:
    """Read a UTF-8 prompt `.txt` file from disk."""
    prompt_path = Path(path)
    if not prompt_path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {prompt_path}")
    return prompt_path.read_text(encoding="utf-8").strip()


def _read_dotenv_var(var_name: str, env_file: Optional[str | Path] = None) -> Optional[str]:
    """Read a variable from `.env` (or explicit `env_file`) without mutating `os.environ`."""
    candidate_paths: list[Path] = []
    if env_file is not None:
        candidate_paths.append(Path(env_file))
    else:
        candidate_paths.append(Path(".env"))
        repo_env = Path(__file__).resolve().parent.parent / ".env"
        if repo_env != candidate_paths[0].resolve():
            candidate_paths.append(repo_env)

    for env_path in candidate_paths:
        if not env_path.is_file():
            continue
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export ") :].strip()
            key, val = line.split("=", 1)
            if key.strip() == var_name:
                cleaned = val.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


def resolve_openrouter_api_key(
    api_key: Optional[str] = None,
    env_file: Optional[str | Path] = None,
) -> str:
    """Resolve `OPENROUTER_API_KEY` from argument, environment variable, or repo `.env` file."""
    if api_key:
        return api_key.strip()

    env_val = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_val:
        return env_val

    dotenv_val = _read_dotenv_var("OPENROUTER_API_KEY", env_file=env_file)
    if dotenv_val:
        return dotenv_val

    raise RuntimeError(
        "OPENROUTER_API_KEY not found. Add `OPENROUTER_API_KEY=sk-or-...` to `.env` "
        "or export OPENROUTER_API_KEY in your shell."
    )


def fetch_openrouter_credits(
    api_key: Optional[str] = None,
    timeout: float = 15.0,
) -> dict[str, Any]:
    """Query OpenRouter `/api/v1/auth/key` and `/api/v1/credits` (never returns the raw key)."""
    key = resolve_openrouter_api_key(api_key)
    headers = {"Authorization": f"Bearer {key}"}

    out: dict[str, Any] = {
        "key_label": None,
        "key_limit": None,
        "key_usage": None,
        "key_limit_remaining": None,
        "is_free_tier": None,
        "account_total_credits": None,
        "account_total_usage": None,
        "account_remaining_credits": None,
        "errors": [],
    }

    # 1. Key-level spending cap & usage (/api/v1/auth/key).
    try:
        req_key = urllib.request.Request(OPENROUTER_AUTH_KEY_URL, headers=headers, method="GET")
        with urllib.request.urlopen(req_key, timeout=timeout) as resp:
            kdata = json.loads(resp.read().decode("utf-8")).get("data", {})
        out["key_label"] = kdata.get("label")
        out["key_limit"] = kdata.get("limit")
        out["key_usage"] = kdata.get("usage")
        out["key_limit_remaining"] = kdata.get("limit_remaining")
        out["is_free_tier"] = kdata.get("is_free_tier")
    except Exception as exc:
        out["errors"].append(f"/auth/key: {exc}")

    # 2. Account-level credit pool (/api/v1/credits).
    try:
        req_cr = urllib.request.Request(OPENROUTER_CREDITS_URL, headers=headers, method="GET")
        with urllib.request.urlopen(req_cr, timeout=timeout) as resp:
            cdata = json.loads(resp.read().decode("utf-8")).get("data", {})
        tot = cdata.get("total_credits")
        used = cdata.get("total_usage")
        out["account_total_credits"] = float(tot) if tot is not None else None
        out["account_total_usage"] = float(used) if used is not None else None
        if tot is not None and used is not None:
            out["account_remaining_credits"] = float(tot) - float(used)
    except Exception as exc:
        out["errors"].append(f"/credits: {exc}")

    return out


def summarize_credit_delta(
    start_info: Optional[dict[str, Any]],
    end_info: Optional[dict[str, Any]],
    llm_calls: int = 0,
) -> dict[str, Any]:
    """Compute credits spent during a run and remaining quota/balance."""
    report: dict[str, Any] = {
        "llm_calls": int(llm_calls),
        "key_label": (end_info or start_info or {}).get("key_label"),
        "key_limit": (end_info or start_info or {}).get("key_limit"),
        "key_usage_start": (start_info or {}).get("key_usage"),
        "key_usage_end": (end_info or {}).get("key_usage"),
        "key_credits_used": None,
        "key_limit_remaining": (end_info or start_info or {}).get("key_limit_remaining"),
        "account_total_credits": (end_info or start_info or {}).get("account_total_credits"),
        "account_usage_start": (start_info or {}).get("account_total_usage"),
        "account_usage_end": (end_info or {}).get("account_total_usage"),
        "account_credits_used": None,
        "account_remaining_credits": (end_info or start_info or {}).get("account_remaining_credits"),
        "errors": list((start_info or {}).get("errors", [])) + list((end_info or {}).get("errors", [])),
    }
    if report["key_usage_start"] is not None and report["key_usage_end"] is not None:
        report["key_credits_used"] = float(report["key_usage_end"]) - float(report["key_usage_start"])
    if report["account_usage_start"] is not None and report["account_usage_end"] is not None:
        report["account_credits_used"] = float(report["account_usage_end"]) - float(report["account_usage_start"])
    return report


def resolve_ollama_base_url(
    base_url: Optional[str] = None,
    env_file: Optional[str | Path] = None,
) -> str:
    """Resolve Ollama host URL from argument, `OLLAMA_HOST`, `.env`, or `http://localhost:11434`."""
    raw = (
        (base_url or "").strip()
        or os.environ.get("OLLAMA_HOST", "").strip()
        or (_read_dotenv_var("OLLAMA_HOST", env_file=env_file) or "").strip()
        or DEFAULT_OLLAMA_BASE_URL
    )
    if "://" not in raw:
        raw = f"http://{raw}"
    raw = raw.rstrip("/")
    for suffix in ("/api/chat", "/v1/chat/completions", "/api"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)].rstrip("/")
            break
    return raw


def render_system_prompt(
    template: str,
    use_due_dates: bool = True,
    budget: Optional[dict[str, int]] = None,
) -> str:
    """Render feature and structural-budget placeholders in `system_prompt.txt`."""
    from models.policy import (
        BASE_FEATURES,
        MAKESPAN_BASE_FEATURES,
        MAKESPAN_REL_FEATURES,
        REL_FEATURES,
    )

    B = dict(DEFAULT_BUDGET, **(budget or {}))
    base = BASE_FEATURES if use_due_dates else MAKESPAN_BASE_FEATURES
    rel = REL_FEATURES if use_due_dates else MAKESPAN_REL_FEATURES
    base_lines = [
        "    p              (processing time of job j's next op / mean_op_time)",
        "    work_left      (job j's remaining work including current op / (M * mean_op_time))",
        "    ops_left       (job j's remaining operations / M, in (0, 1])",
        "    wait           (max(0, machine_ready[m*] - job_ready[j]) / mean_op_time; time job j has waited for m*)",
        "    idle           (max(0, job_ready[j] - machine_ready[m*]) / mean_op_time; idle time m* must wait for job j if dispatched)",
        "    next_pt        (processing time of job j's following op / mean_op_time; 0 if last op)",
        "    next_load      (remaining work on job j's next machine / (J * mean_op_time); 0 if last op)",
        "    job_progress   (fraction of job j's ops already completed, k / M, in [0, 1))",
    ]
    if use_due_dates:
        base_lines.extend(
            [
                "    slack          ((due_date[j] - est[j] - work_left[j]) / (M * mean_op_time); remaining slack)",
                "    due_gap        ((due_date[j] - est[j]) / (M * mean_op_time); time remaining until due date)",
            ]
        )

    ctx_lines = [
        "    progress       (fraction of all ops scheduled, [0, 1])",
        "    conflict_frac  (|conflict set| / J, (0, 1])",
        "    load_ratio     (remaining work on m* / max remaining machine load, [0, 1]; 1 = bottleneck)",
        "    mload          (remaining work on m* / (J * mean_op_time))",
    ]
    if use_due_dates:
        ctx_lines.append("    tardy_frac     (fraction of conflict-set jobs with slack < 0, [0, 1])")

    min_e = int(B.get("min_experts", 1))
    max_e = int(B["max_experts"])
    if min_e == max_e and (bool(B.get("exact_experts", False)) or max_e > 1):
        experts_budget_desc = (
            f"EXACTLY {max_e} experts (hard constraint — spec['experts'] MUST contain "
            f"exactly {max_e} distinct experts on every iteration)"
        )
    elif min_e > 1:
        experts_budget_desc = (
            f"{min_e}..{max_e} experts (must define at least {min_e} and at most {max_e} distinct experts)"
        )
    else:
        experts_budget_desc = f"max {max_e} experts (upper limit — you may use {min_e}..{max_e} experts)"

    replacements = {
        "{n_base_features}": str(len(base)),
        "{base_features}": ", ".join(base),
        "{base_features_desc}": "\n".join(base_lines),
        "{n_rel_features}": str(len(rel)),
        "{rel_features}": ", ".join(rel),
        "{n_context_features}": str(len(ctx_lines)),
        "{context_features_desc}": "\n".join(ctx_lines),
        "{max_units}": str(B["max_units"]),
        "{max_and_units}": str(B["max_and_units"]),
        "{max_fan_in}": str(B["max_fan_in"]),
        "{min_experts}": str(min_e),
        "{max_experts}": str(max_e),
        "{experts_budget_desc}": experts_budget_desc,
        "{max_expert_terms}": str(B["max_expert_terms"]),
        "{max_gate_terms}": str(B["max_gate_terms"]),
        "{min_claims}": str(B["min_claims"]),
        "{max_claims}": str(B["max_claims"]),
    }
    out = template
    for token, val in replacements.items():
        if token in out:
            out = out.replace(token, val)
    return out


def format_train_summary(
    train_instances: Optional[list[dict[str, Any]]],
    use_due_dates: bool = True,
) -> str:
    """Summarize `train_instances` (uniform or mixed `(J, M)` shapes) for initial policy synthesis."""
    if not train_instances:
        return "None (no training instances supplied on this step)."

    n = len(train_instances)
    shape_counts: dict[str, int] = {}
    all_pts: list[Tensor] = []
    imbalances: list[float] = []
    tightnesses: list[float] = []
    has_due = use_due_dates and all("due_dates" in inst for inst in train_instances)

    for inst in train_instances:
        pt = inst["processing_times"].float()
        mc = inst["machines"].long()
        J, M = int(pt.shape[-2]), int(pt.shape[-1])
        sh = f"{J}x{M}"
        shape_counts[sh] = shape_counts.get(sh, 0) + 1
        all_pts.append(pt.reshape(-1))
        loads = torch.zeros(M, dtype=torch.float32).scatter_add_(0, mc.reshape(-1), pt.reshape(-1))
        imbalances.append(float((loads.amax() / loads.mean().clamp_min(1e-9)).item()))
        if has_due:
            due = inst["due_dates"].float()
            work = pt.sum(dim=-1)
            tightnesses.append(float((due / work.clamp_min(1.0)).mean().item()))

    flat_pts = torch.cat(all_pts, dim=0)
    mean_imbalance = sum(imbalances) / max(len(imbalances), 1)

    opt_ubs = [
        float(inst["upper_bound"])
        for inst in train_instances
        if inst.get("upper_bound") is not None
    ]
    ub_str = (
        f"min={min(opt_ubs):.0f}, mean={sum(opt_ubs)/len(opt_ubs):.1f}, max={max(opt_ubs):.0f}"
        if opt_ubs
        else "unavailable"
    )

    if len(shape_counts) == 1:
        only_sh = next(iter(shape_counts))
        j_s, m_s = [int(x) for x in only_sh.split("x")]
        size_line = f"- Count & size: {n} instances of shape {j_s} jobs x {m_s} machines ({j_s * m_s} ops/instance)"
    else:
        breakdown = ", ".join(f"{sh} ({cnt})" for sh, cnt in shape_counts.items())
        size_line = f"- Count & mixed sizes: {n} instances across {len(shape_counts)} configurations: {breakdown}"

    lines = [
        size_line,
        f"- Processing times: min={flat_pts.min().item():.1f}, mean={flat_pts.mean().item():.2f}, "
        f"std={flat_pts.std().item():.2f}, max={flat_pts.max().item():.1f}",
        f"- Mean machine bottleneck ratio (max_load / mean_load): {mean_imbalance:.3f}",
        f"- Optimal reference makespans: {ub_str}",
    ]

    if use_due_dates:
        lines.append(f"- Due dates present: {'yes' if has_due else 'no'}")
        if has_due and tightnesses:
            lines.append(f"- Mean due_date / job_work factor: {sum(tightnesses)/len(tightnesses):.2f}")

    # Include up to 3 diverse sample instances (from distinct shapes when mixed).
    sample_insts: list[dict[str, Any]] = []
    seen_sh: set[str] = set()
    for inst in train_instances:
        sh = f"{inst['processing_times'].shape[-2]}x{inst['processing_times'].shape[-1]}"
        if sh not in seen_sh or len(shape_counts) == 1:
            seen_sh.add(sh)
            sample_insts.append(inst)
        if len(sample_insts) >= 3:
            break

    sample_lines = []
    for inst in sample_insts:
        name = inst.get("name", "?")
        ub = inst.get("upper_bound", "?")
        pt_i = inst["processing_times"].float()
        J_i, M_i = int(pt_i.shape[-2]), int(pt_i.shape[-1])
        sample_lines.append(
            f"    * {name} ({J_i}x{M_i}): opt_makespan={ub}, mean_pt={pt_i.mean().item():.1f}, "
            f"max_job_work={pt_i.sum(-1).max().item():.0f}"
        )
    if sample_lines:
        lines.append("- Sample training instances:\n" + "\n".join(sample_lines))
    return "\n".join(lines)


def format_parameter_specs(state_dict: dict[str, Tensor]) -> str:
    lines = []
    for name, tensor in state_dict.items():
        lines.append(f"  - {name}: shape={list(tensor.shape)}, dtype={tensor.dtype}, numel={tensor.numel()}")
    return "\n".join(lines)


def format_current_weights(
    state_dict: dict[str, Tensor],
    max_elements_inline: int = 2048,
    decimals: int = 4,
) -> str:
    total_elems = sum(t.numel() for t in state_dict.values())
    if total_elems <= max_elements_inline:
        rounded = {
            name: torch.round(t.detach().cpu().float(), decimals=decimals).tolist()
            for name, t in state_dict.items()
        }
        return json.dumps(rounded)

    summary_lines = [
        f"(Total parameters = {total_elems:,} > inline limit {max_elements_inline:,}; showing per-tensor summary)"
    ]
    for name, t in state_dict.items():
        tf = t.detach().cpu().float()
        summary_lines.append(
            f"  - {name} {list(tf.shape)}: "
            f"min={tf.min().item():.4f}, max={tf.max().item():.4f}, "
            f"mean={tf.mean().item():.4f}, std={tf.std(unbiased=False).item():.4f}"
        )
    return "\n".join(summary_lines)


def format_policy_history(
    entries: Optional[list[PolicyHistoryEntry]],
    compact_after_rejected: int = 5,
    keep_recent_full_rejected: int = 3,
) -> str:
    if not entries:
        return "None (initial iteration)."

    rejected_indices = [i for i, e in enumerate(entries) if e.status == "rejected"]
    compact_rejected_set: set[int] = set()
    if len(rejected_indices) > compact_after_rejected:
        # Keep the most recent `keep_recent_full_rejected` rejected entries verbose and
        # compact all older rejected entries so long stalls don't bloat the prompt.
        cutoff = max(0, len(rejected_indices) - max(0, int(keep_recent_full_rejected)))
        compact_rejected_set = set(rejected_indices[:cutoff])

    lines: list[str] = []
    for idx, entry in enumerate(entries):
        tag = "ACCEPTED (INCUMBENT HISTORY)" if entry.status == "accepted" else "REJECTED"
        delta_str = (
            f"{entry.delta_vs_incumbent:+.4f}"
            if entry.delta_vs_incumbent != float("-inf")
            else "initial"
        )
        lines.append(
            f"- [CE {entry.ce_iter} | {tag}] val_gap={entry.val_gap:.4f} (delta={delta_str}), "
            f"val_makespan={entry.val_makespan:.2f}, train_gap={entry.train_gap:.4f}"
        )

        if idx in compact_rejected_set:
            if entry.diff_vs_incumbent:
                lines.append(f"    changes_vs_incumbent: {'; '.join(entry.diff_vs_incumbent)}")
            brief = (entry.hypothesis or entry.reasoning or "").strip().replace("\n", " ")
            if brief:
                if len(brief) > 130:
                    brief = brief[:127] + "..."
                lines.append(f"    summary: {brief}")
            continue

        if entry.hypothesis:
            lines.append(f"    hypothesis: {entry.hypothesis}")
        if entry.target:
            lines.append(f"    target_clusters: {entry.target}")
        if entry.reasoning:
            lines.append(f"    reasoning: {entry.reasoning}")
        if entry.warnings:
            lines.append(f"    sanity_warnings: {'; '.join(entry.warnings)}")
        if entry.status == "rejected":
            if entry.diff_vs_incumbent:
                lines.append(f"    changes_vs_incumbent: {'; '.join(entry.diff_vs_incumbent)}")
            elif entry.policy_summary:
                # Fallback compact summary when structural diff is unavailable.
                summary_json = json.dumps(entry.policy_summary)
                if len(summary_json) <= 800:
                    lines.append(f"    rejected_spec: {summary_json}")
    return "\n".join(lines)


def format_hypothesis_history(
    entries: Optional[list[HypothesisEntry]],
    max_rejected_shown: int = 5,
) -> str:
    if not entries:
        return "None yet (propose an initial hypothesis)."

    # Always keep all accepted hypotheses; cap older rejected hypotheses when stalled.
    rej_indices = [i for i, h in enumerate(entries) if h.status == "rejected"]
    omitted_rej: set[int] = set()
    if len(rej_indices) > max_rejected_shown:
        omitted_rej = set(rej_indices[:-max_rejected_shown])

    lines: list[str] = []
    if omitted_rej:
        lines.append(f"  ... ({len(omitted_rej)} earlier rejected hypotheses omitted for brevity)")
    for idx, h in enumerate(entries, start=1):
        if (idx - 1) in omitted_rej:
            continue
        gap_str = f", val_gap={h.val_gap:.4f}" if h.val_gap is not None else ""
        hyp_txt = h.hypothesis
        if h.status == "rejected" and len(hyp_txt) > 160:
            hyp_txt = hyp_txt[:157] + "..."
        lines.append(f"  H{idx} [CE {h.ce_iter} | {h.status}{gap_str}]: {hyp_txt}")
    return "\n".join(lines)


def format_search_status(
    stall_counter: int = 0,
    max_stall: Optional[int] = None,
    spec: Optional[dict[str, Any]] = None,
    budget: Optional[dict[str, Any]] = None,
    init_from_scratch: bool = False,
    hint_stall: Optional[int] = None,
    hints_active: bool = False,
    feedback_mode: Optional[str] = None,
) -> str:
    """Format current stall status, hint activation tier, and plateau-escape guidance."""
    if init_from_scratch:
        return (
            "- Initial synthesis step (from scratch, no seed policy): design an original "
            "NamedGatedMoE architecture suited to the Training Dataset Summary above."
        )

    is_raw_gap_only = feedback_mode == "raw_gap_only"
    stall = max(0, int(stall_counter))
    cap_str = f"{stall}/{max_stall}" if max_stall is not None else str(stall)
    hint_thresh = (
        int(hint_stall)
        if (not is_raw_gap_only and hint_stall is not None and int(hint_stall) > 0)
        else None
    )

    b = budget or DEFAULT_BUDGET
    min_exp = int(b.get("min_experts", 1))
    max_exp = int(b.get("max_experts", 4))
    if min_exp == max_exp and (bool(b.get("exact_experts", False)) or max_exp > 1):
        exp_req_note = f" (EXACTLY {max_exp} required)"
    elif min_exp > 1:
        exp_req_note = f" (required range: {min_exp}..{max_exp})"
    else:
        exp_req_note = ""
    capacity_note = ""
    if isinstance(spec, dict):
        units = spec.get("units") if isinstance(spec.get("units"), list) else []
        experts = spec.get("experts") if isinstance(spec.get("experts"), list) else []
        n_and = sum(1 for u in units if isinstance(u, dict) and u.get("kind") == "and")
        routing = spec.get("routing", "hard")
        capacity_note = (
            f"Current MoE capacity used: {len(units)}/{b.get('max_units', 16)} units "
            f"({n_and}/{b.get('max_and_units', 4)} 'and' units), "
            f"{len(experts)}/{max_exp} experts{exp_req_note}, routing={routing!r}."
        )

    if stall == 0:
        tier_note = (
            f" (summarized counterexample hints unlock at stall {hint_thresh}/{max_stall})"
            if (hint_thresh is not None and not hints_active)
            else ""
        )
        lines = [
            f"- Consecutive rejections (stall): {cap_str}{tier_note} — normal surgical refinement mode."
        ]
        if capacity_note:
            lines.append(f"- {capacity_note}")
        return "\n".join(lines)

    plateau_thresh = hint_thresh if hint_thresh is not None else 3
    if stall < plateau_thresh:
        tier_note = (
            f" (summarized counterexample hints unlock at stall {hint_thresh}/{max_stall})"
            if (hint_thresh is not None and not hints_active)
            else ""
        )
        lines = [
            f"- Consecutive rejections (stall): {cap_str}{tier_note} — try a distinct, high-leverage edit not yet tested in Policy Evaluation History.",
        ]
        if not is_raw_gap_only:
            lines.append(
                "- Check `Expert routing & standalone train gaps` in Current Incumbent Performance: avoid expanding traffic to a globally weak expert, and fix any weak expert or bad gate region first."
            )
        if capacity_note:
            lines.append(f"- {capacity_note}")
        return "\n".join(lines)

    hint_tag = " — **STALLED: SUMMARIZED COUNTEREXAMPLE HINTS ACTIVE**" if hints_active else " — **PLATEAU ESCAPE MODE ACTIVE**"
    lines = [
        f"- Consecutive rejections (stall): {cap_str}{hint_tag}.",
    ]
    if capacity_note:
        lines.append(f"- {capacity_note}")
    moves = [
        "- Recent attempts have NOT improved validation objective. Avoid repeating directions already rejected in Policy Evaluation History and pick ONE clean untried move:",
        "  1. **Rebalance or upgrade your dominant expert** (if not yet tested): strengthen an under-weighted core feature, bring in an unused base feature, or use conflict-set relative (`_rel`) features.",
    ]
    if max_exp > 1:
        moves.extend(
            [
                f"  2. **Add a specialized expert (up to {max_exp} total) while KEEPING your strongest working expert intact**: do NOT delete or overwrite the best expert; carve out a clean specialized expert (e.g., early-phase, high-conflict, low-load-ratio, or late-stage).",
                "  3. **Try `\"routing\": \"soft\"`** (with e.g. `temperature: 0.5..1.0`): smooth blending across `mload`, `load_ratio`, or `progress` avoids abrupt hard-gate cliffs.",
            ]
        )
    moves.append(
        "  4. **Use nonlinear interactions (`\"kind\": \"and\"` units or fan-in 2–3 units)**: e.g., penalize idling strongly *only when* remaining work is low, or combine `work_left_rel` with `ops_left_rel` / `p_rel` / `wait` / `next_load_rel` inside one unit."
    )
    lines.extend(moves)
    return "\n".join(lines)


def format_minimal_feedback(
    minimal_feedback: Optional[MinimalFeedback],
    raw_gap_only: bool = False,
) -> str:
    """Format minimal incumbent performance signals for the Writer prompt."""
    if minimal_feedback is None:
        return "None (initial synthesis step — no incumbent evaluated yet)."
    return minimal_feedback.render_text(raw_gap_only=raw_gap_only)


def format_feedback_section(
    counterexamples: Optional[list[CounterExample]],
    feature_names: tuple[str, ...],
    feedback_report: Optional[FeedbackReport] = None,
    summarized_counterexamples: Optional[str] = None,
    minimal_feedback: Optional[MinimalFeedback] = None,
    stall_counter: int = 0,
    hint_stall: Optional[int] = None,
    max_stall: Optional[int] = None,
    feedback_mode: Optional[str] = None,
) -> str:
    """Render the Counterexample Hints / Feedback section across all feedback modes."""
    if feedback_mode == "raw_gap_only":
        return (
            "Counterexample feedback disabled (`raw_gap_only` ablation mode). "
            "Improve the current incumbent using ONLY the validation/training gap and Policy Evaluation History above."
        )
    if summarized_counterexamples is not None and str(summarized_counterexamples).strip():
        return (
            "Factual summary of CP-SAT counterexamples on the current incumbent "
            "(use these summarized failure patterns to guide your next policy update; do NOT overfit individual instances):\n\n"
            + str(summarized_counterexamples).strip()
        )
    if feedback_report is not None:
        return feedback_report.text
    if counterexamples:
        return format_counterexamples(counterexamples, feature_names)
    if minimal_feedback is not None and hint_stall is not None and int(hint_stall) > 0:
        cap_txt = f"; hard stop at {max_stall}" if max_stall is not None else ""
        return (
            f"No counterexample hints yet (stall {int(stall_counter)}/{int(hint_stall)} before "
            f"summarized hints unlock{cap_txt}). Improve the current incumbent using the Minimal "
            f"Global Signals (gap, mean makespan diff, per-size gaps, expert routing & standalone "
            f"gaps) and Policy Evaluation History above."
        )
    return "None (initial synthesis step or no counterexamples reported)."


def format_counterexamples(
    counterexamples: Optional[list[CounterExample]],
    feature_names: tuple[str, ...],
) -> str:
    if not counterexamples:
        return "None (initial synthesis step or no counterexamples reported)."

    blocks: list[str] = []
    for idx, ce in enumerate(counterexamples, start=1):
        lines = [f"{idx}. {ce.summary or f'{ce.instance_name} @ step {ce.step_idx}'}"]
        if ce.state is not None and ce.conflict_mask is not None:
            cand_jobs = ce.conflict_mask.nonzero(as_tuple=False).flatten().tolist()
            nf = min(len(feature_names), ce.state.shape[-1])
            reachable_set = set(ce.reachable_jobs)
            unreachable_set = set(ce.unreachable_jobs)
            unknown_set = set(ce.unknown_jobs)
            for j in cand_jobs:
                tags: list[str] = []
                if j == ce.chosen_job:
                    tags.append("SCORER_CHOSE")
                if j in reachable_set:
                    tags.append("REACHABLE")
                elif j in unreachable_set:
                    tags.append("UNREACHABLE")
                elif j in unknown_set:
                    tags.append("UNKNOWN")
                elif j == ce.optimal_job:
                    tags.append("OPTIMAL")
                tag_str = f" [{', '.join(tags)}]" if tags else ""

                meta_parts: list[str] = []
                if j in ce.candidate_scores:
                    meta_parts.append(f"score={ce.candidate_scores[j]:.3f}")
                if j in ce.candidate_regrets:
                    reg = ce.candidate_regrets[j]
                    if reg is None:
                        meta_parts.append("regret=unknown")
                    elif reg > 0:
                        meta_parts.append(f"regret=+{reg:.0f}")
                    else:
                        meta_parts.append("regret=0")
                meta_str = f" ({', '.join(meta_parts)})" if meta_parts else ""

                feat_vals = ", ".join(
                    f"{feature_names[k]}={ce.state[j, k].item():.3f}" for k in range(nf)
                )
                lines.append(f"     job {j}{tag_str}{meta_str}: {feat_vals}")

        if ce.explanation is not None:
            exp = ce.explanation
            diag_note = f" | diagnosis={ce.diagnosis}" if ce.diagnosis else ""
            lines.append(
                f"     MoE explain (score_diff chosen-opt={exp.get('score_diff', 0.0):+.4f}{diag_note}):"
            )
            lines.append(f"       gate={exp.get('gate')}")
            lines.append(f"       unit_contribs={exp.get('units')}")
            lines.append(f"       expert_diffs={exp.get('experts')}")
        blocks.append("\n".join(lines))
    return "\n".join(blocks)


def render_context_template(template: str, fields: dict[str, Any]) -> str:
    """Safely substitute known `{placeholder}` keys without failing on user-edited prose."""
    rendered = template
    used_keys: set[str] = set()
    for key, val in fields.items():
        token = "{" + key + "}"
        if token in rendered:
            rendered = rendered.replace(token, str(val))
            used_keys.add(key)

    extras: list[str] = []
    for key, label in (
        ("train_summary", "Training Dataset Summary"),
        ("current_policy", "Current Policy"),
        ("minimal_feedback", "Current Incumbent Performance (Minimal Global Signals)"),
        ("search_status", "Search Status & Plateau Guidance"),
        ("policy_history", "Policy History"),
        ("hypothesis_history", "Hypothesis Evolution"),
        ("verification_feedback", "Verification Feedback"),
        ("verification_warnings", "Sanity Warnings"),
        ("counterexamples", "Counterexample Hints / Feedback"),
    ):
        if key not in used_keys and fields.get(key):
            extras.append(f"\n## {label}\n{fields[key]}")
    if extras:
        rendered = rendered + "\n" + "\n".join(extras)
    return rendered


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract a JSON object from raw LLM output (handles fenced code blocks and surrounding text)."""
    text = raw_text.strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass

    fenced = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    for block in fenced:
        try:
            obj = json.loads(block)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract a valid JSON object from LLM response: {text[:300]!r}")


def parse_weight_response(
    raw_text: str,
    reference_state_dict: dict[str, Tensor],
) -> tuple[dict[str, Tensor], str]:
    """Parse and validate LLM JSON response into a `state_dict` matching `reference_state_dict`."""
    payload = extract_json_object(raw_text)
    reasoning = str(payload.get("reasoning", ""))

    if "weights" in payload and isinstance(payload["weights"], dict):
        raw_weights = payload["weights"]
    else:
        raw_weights = {
            k: v for k, v in payload.items() if k not in ("reasoning", "hypothesis", "target")
        }

    if not raw_weights:
        raise ValueError("LLM response contained an empty weight dictionary.")

    parsed: dict[str, Tensor] = {}
    for name, values in raw_weights.items():
        if name not in reference_state_dict:
            valid_keys = ", ".join(reference_state_dict.keys())
            raise ValueError(f"Unknown parameter name {name!r}. Valid keys: {valid_keys}")

        ref = reference_state_dict[name]
        tensor = torch.tensor(values, dtype=ref.dtype)
        if tuple(tensor.shape) != tuple(ref.shape):
            raise ValueError(
                f"Shape mismatch for parameter {name!r}: expected {list(ref.shape)}, "
                f"got {list(tensor.shape)}"
            )
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite values (NaN/Inf) found in parameter {name!r}")
        parsed[name] = tensor

    return parsed, reasoning


def parse_policy_response(
    raw_text: str,
    scorer: Scorer,
) -> PolicyProposal:
    """Parse raw LLM JSON output into a `PolicyProposal` for either `NamedGatedMoE` or weight-based scorers."""
    payload = extract_json_object(raw_text)
    reasoning = str(payload.get("reasoning", ""))
    raw_hyp = payload.get("hypothesis")
    hypothesis: Optional[str] = str(raw_hyp).strip() if (raw_hyp is not None and str(raw_hyp).strip()) else None

    raw_target = payload.get("target")
    target: list[str] = []
    if isinstance(raw_target, list):
        target = [str(t).strip() for t in raw_target if str(t).strip()]
    elif isinstance(raw_target, str) and raw_target.strip():
        target = [raw_target.strip()]

    if scorer.is_spec_driven:
        if "spec" in payload and isinstance(payload["spec"], dict):
            spec = payload["spec"]
        elif "units" in payload and "experts" in payload:
            # Accept a top-level MoE spec object directly as well.
            spec = {
                k: v for k, v in payload.items() if k not in ("reasoning", "hypothesis", "target")
            }
        else:
            raise ValueError(
                "Expected a JSON object with a 'spec' dict (containing 'units', 'experts', 'gate', 'claims')."
            )
        # If top-level hypothesis was omitted, fall back to spec['strategy'] when present.
        if hypothesis is None and isinstance(spec.get("strategy"), str) and spec["strategy"].strip():
            hypothesis = spec["strategy"].strip()
        return PolicyProposal(
            policy=spec,
            reasoning=reasoning,
            hypothesis=hypothesis,
            target=target,
            raw_response=raw_text,
        )

    weights, reasoning = parse_weight_response(raw_text, scorer.get_weights(clone=True, cpu=True))
    return PolicyProposal(
        policy=weights,
        reasoning=reasoning,
        hypothesis=hypothesis,
        target=target,
        raw_response=raw_text,
    )


# ---------------------------------------------------------------------------
# Offline Stub Writer
# ---------------------------------------------------------------------------


class StubLLMWriter:
    """Deterministic placeholder LLM writer for offline dry runs prior to live API calls."""

    def __init__(
        self,
        system_prompt: Optional[str] = None,
        context_prompt: Optional[str] = None,
        system_prompt_path: str | Path = DEFAULT_SYSTEM_PROMPT_PATH,
        context_prompt_path: str | Path = DEFAULT_CONTEXT_PROMPT_PATH,
        seed: int = 0,
        perturb_scale: float = 0.05,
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
        self.seed = seed
        self.perturb_scale = perturb_scale
        self.call_count = 0
        self.feedback_log: list[dict[str, Any]] = []
        self.request_logger: Optional[Any] = None
        self.request_context: dict[str, Any] = {}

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
        has_summary = bool(summarized_counterexamples and str(summarized_counterexamples).strip())
        self.feedback_log.append(
            {
                "call": self.call_count,
                "received_train_instances": bool(train_instances),
                "has_ver_feedback": bool(verification_feedback),
                "num_warnings": len(verification_warnings) if verification_warnings else 0,
                "num_counterexamples": len(counterexamples) if counterexamples else 0,
                "num_clusters": len(feedback_report.clusters) if feedback_report is not None else 0,
                "report_chars": len(feedback_report.text) if feedback_report is not None else 0,
                "has_minimal_feedback": minimal_feedback is not None,
                "has_summarized_hints": has_summary,
                "summary_words": len(str(summarized_counterexamples).split()) if has_summary else 0,
                "stall_counter": int(stall_counter),
                "num_policy_history": len(policy_history) if policy_history else 0,
                "num_hypothesis_history": len(hypothesis_history) if hypothesis_history else 0,
                "feedback_mode": feedback_mode,
            }
        )
        budget = getattr(scorer.config, "budget", None) or DEFAULT_BUDGET
        if self.request_logger is not None:
            rendered_sys = render_system_prompt(
                self.system_prompt,
                use_due_dates=getattr(scorer, "use_due_dates", True),
                budget=budget,
            )
            cex_str = format_feedback_section(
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
            cur_spec = (
                None
                if omit_current_policy
                else ((scorer.get_candidate_spec() or scorer.model.to_spec()) if scorer.is_spec_driven else None)
            )
            if omit_current_policy:
                cur_str = (
                    "None (initial synthesis step — design an original NamedGatedMoE policy from scratch "
                    "using the features, structural budget, and JSON schema above)."
                )
            else:
                cur_str = (
                    json.dumps(cur_spec, indent=2)
                    if scorer.is_spec_driven
                    else format_current_weights(scorer.get_weights(clone=True, cpu=True))
                )
            user_preview = render_context_template(
                self.context_prompt,
                {
                    "model_type": scorer.model_type,
                    "in_features": scorer.in_features,
                    "feature_names": ", ".join(scorer.feature_names),
                    "parameter_specs": f"NamedGatedMoE JSON spec (structural budget: {json.dumps(budget)})" if scorer.is_spec_driven else "weights",
                    "current_policy": cur_str,
                    "current_weights": cur_str,
                    "minimal_feedback": format_minimal_feedback(
                        minimal_feedback, raw_gap_only=(feedback_mode == "raw_gap_only")
                    ),
                    "search_status": format_search_status(
                        stall_counter=stall_counter,
                        max_stall=max_stall,
                        spec=cur_spec,
                        budget=budget,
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
                    "verification_warnings": "\n".join(f"  - {w}" for w in (verification_warnings or [])) or "None.",
                    "counterexamples": cex_str,
                },
            )
            self.request_logger(
                {**self.request_context, "role": "writer", "attempt": 1, "backend": "StubLLMWriter", "model": "stub"},
                [
                    {"role": "system", "content": rendered_sys},
                    {"role": "user", "content": user_preview},
                ],
            )

        target_ids = list(feedback_report.cluster_ids[:1]) if feedback_report is not None else []

        if scorer.is_spec_driven:
            if self.call_count == 0:
                stub_k = min(2, int(budget.get("max_experts", 2)))
                spec = make_default_spec(
                    k=stub_k,
                    routing="hard",
                    use_due_dates=getattr(scorer, "use_due_dates", False),
                )
                self.call_count += 1
                return PolicyProposal(
                    policy=spec,
                    reasoning=f"Initialize {stub_k}-expert hard-routed MoE.",
                    hypothesis=spec.get("strategy"),
                    target=[],
                )

            spec = copy.deepcopy(scorer.model.to_spec())
            spec["version"] = int(spec.get("version", 1)) + 1
            # Deterministic valid perturbations that preserve all 3 seed claims (C1, C2, C3).
            step_idx = self.call_count
            for exp in spec.get("experts", []):
                if exp["name"] == "protect_bottleneck":
                    exp["a"]["more_work"] = round(1.0 + 0.25 * (step_idx % 4), 3)
                    exp["a"]["short_op"] = round(0.5 + 0.2 * ((step_idx + 1) % 3), 3)
                    exp["a"]["would_idle"] = round(-3.0 - 0.5 * (step_idx % 3), 3)
            hyp = None
            if step_idx % 2 == 1:
                hyp = (
                    f"Iteration {step_idx}: increase bottleneck idle penalty and work_left weighting "
                    f"to reduce regret on bottleneck machines."
                )
                spec["strategy"] = hyp
            self.call_count += 1
            return PolicyProposal(
                policy=spec,
                reasoning=f"Stub MoE patch #{step_idx} tuning protect_bottleneck unit weights.",
                hypothesis=hyp,
                target=target_ids,
            )

        # Weight-driven fallback (`mlp`, `trm`, `eql`).
        weights = scorer.get_weights(clone=True, cpu=True)
        if self.call_count == 0 and verification_feedback is None and not counterexamples:
            self.call_count += 1
            return PolicyProposal(
                policy=weights,
                reasoning="Initial weight-driven scorer weights.",
                hypothesis="Initial weight-driven dispatcher baseline.",
            )

        g = torch.Generator().manual_seed(self.seed + 1000 + self.call_count)
        perturbed: dict[str, Tensor] = {}
        for name, tensor in weights.items():
            if tensor.is_floating_point():
                noise = torch.randn(tensor.shape, generator=g, dtype=tensor.dtype) * self.perturb_scale
                perturbed[name] = tensor + noise
            else:
                perturbed[name] = tensor
        self.call_count += 1
        return PolicyProposal(
            policy=perturbed,
            reasoning=f"Stub weight perturbation #{self.call_count}.",
            hypothesis=None,
        )
