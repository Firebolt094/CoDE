"""Counterexample attribution, clustering, and 3-layer LLM feedback report (Stages F–H).

Implements Stages F, G, and H of `CEX_FEEDBACK_SPEC.md` (v0.1, exact target T = C*):
- Stage F (`attribute_counterexample`): computes reference candidate `b`, MoE `explain(ctx, chosen, b)`,
  `expert_preferences(ctx, reach=A*, eps)`, failure type (`tie` / `gate_error` / `missing_rule`),
  standardized feature diffs `Δ_f = (x_chosen,f - x_b,f) / σ_f`, `main_feature`, `direction`,
  and `unread` features (not read by any unit in raw or `_rel` form with `|Δ_f| >= tau_unread`).
- Stage G (`cluster_attributions`): groups `status == "ok"` attributions by
  `(failure_type, main_feature, direction)`, aggregates regret/gap-share/expert/unit/unread/t*
  statistics, ranks by total regret descending into stable ids `cl_1, cl_2, ...`, and selects
  up to `n_rep` representatives preferring `exact=True` and `best_known=False`.
- Stage H (`build_feedback_report`): builds a deterministic, 3-sig-fig, tensor-free 3-layer report
  (Layer 1 global signals, Layer 2 top clusters + template diagnoses, Layer 3 representative tables,
  and cluster-ID footer) capped at `max_report_chars` by trimming Layer 3 first, then Layer 2,
  and never trimming Layer 1 or the footer.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Optional

import torch
from torch import Tensor

from models.policy import (
    BASE_FEATURES,
    CONTEXT_FEATURES,
    MAKESPAN_BASE_FEATURES,
    MAKESPAN_CONTEXT_FEATURES,
)

if TYPE_CHECKING:
    from oracle import CounterExample
    from scorer import Scorer
    from simulator import SimulationResult

DEFAULT_TIE_EPS: float = 1e-4
DEFAULT_TAU_UNREAD: float = 0.75
DEFAULT_N_CLUSTERS: int = 5
DEFAULT_N_REP: int = 2
DEFAULT_MAX_REPORT_CHARS: int = 12000
DEFAULT_GATE_ERROR_MAX_GAP_EXCESS: float = 0.15

FailureType = Literal["tie", "gate_error", "missing_rule"]
Direction = Literal["+", "-"]

# Human-readable phrasing for `(feature, direction)` signatures in Layer 2.
_FEATURE_PHRASES: dict[str, tuple[str, str]] = {
    "p": ("longer operation (higher p)", "shorter operation (lower p)"),
    "work_left": ("more remaining work (higher work_left)", "less remaining work (lower work_left)"),
    "ops_left": ("more ops remaining (higher ops_left)", "fewer ops remaining (lower ops_left)"),
    "wait": ("longer job wait (higher wait)", "shorter job wait (lower wait)"),
    "idle": ("more machine idle time (higher idle)", "less machine idle time (lower idle)"),
    "next_pt": ("longer next op (higher next_pt)", "shorter next op (lower next_pt)"),
    "next_load": ("heavier downstream machine (higher next_load)", "lighter downstream machine (lower next_load)"),
    "job_progress": ("further-along job (higher job_progress)", "earlier-stage job (lower job_progress)"),
    "slack": ("looser slack (higher slack)", "tighter slack (lower slack)"),
    "due_gap": ("larger due_gap (higher due_gap)", "smaller due_gap (lower due_gap)"),
}


# ---------------------------------------------------------------------------
# Deterministic 3-significant-digit formatting helpers (no raw tensors)
# ---------------------------------------------------------------------------


def _fmt3(val: Optional[float | int], signed: bool = False) -> str:
    """Format a scalar deterministically to 3 significant digits (exact for ints)."""
    if val is None:
        return "n/a"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:+d}" if signed else f"{val:d}"
    f = float(val)
    if not math.isfinite(f):
        return "nan" if math.isnan(f) else ("+inf" if f > 0 else "-inf")
    if abs(f) < 1e-12:
        return "+0" if signed else "0"
    if signed:
        return f"{f:+.3g}"
    return f"{f:.3g}"


def _fmt_pct(frac: Optional[float]) -> str:
    """Format a decimal fraction (e.g. 0.0482 -> '4.82%') to 3 significant digits."""
    if frac is None:
        return "n/a"
    return f"{_fmt3(float(frac) * 100.0)}%"


def _signature_words(failure_type: str, main_feature: str, direction: str) -> str:
    pos_txt, neg_txt = _FEATURE_PHRASES.get(
        main_feature,
        (f"higher {main_feature}", f"lower {main_feature}"),
    )
    feat_txt = pos_txt if direction == "+" else neg_txt
    return f"{failure_type}: chose candidate with {feat_txt}"


def _failure_code_bucket(status: str) -> str:
    """Normalize status codes like 'replay_mismatch(step=5)' -> 'replay_mismatch'."""
    if "(" in status:
        return status.split("(", 1)[0].strip()
    return status.strip()


# ---------------------------------------------------------------------------
# Spec inspection & rollout feature standard deviations
# ---------------------------------------------------------------------------


def _resolve_use_due_dates(scorer: Optional[Scorer], use_due_dates: Optional[bool]) -> bool:
    if use_due_dates is not None:
        return bool(use_due_dates)
    if scorer is not None and hasattr(scorer, "use_due_dates"):
        return bool(scorer.use_due_dates)
    return True


def get_spec_read_base_features(
    scorer: Optional[Scorer],
    use_due_dates: Optional[bool] = None,
) -> set[str]:
    """Return the set of active base features read by any unit in `scorer`'s MoE spec (raw or `_rel`)."""
    with_due = _resolve_use_due_dates(scorer, use_due_dates)
    active_base = BASE_FEATURES if with_due else MAKESPAN_BASE_FEATURES
    if scorer is None or not getattr(scorer, "is_spec_driven", False):
        return set(active_base)
    spec = scorer.model.to_spec()
    read_base: set[str] = set()
    for unit in spec.get("units", []):
        if unit.get("kind", "relu") == "and":
            continue
        for feat_name, weight in unit.get("w", {}).items():
            if abs(float(weight)) <= 0.0:
                continue
            base = feat_name[:-4] if feat_name.endswith("_rel") else feat_name
            if base in active_base:
                read_base.add(base)
    return read_base


def compute_feature_stds(
    sim_result: Optional[SimulationResult],
    counterexamples: Optional[list[CounterExample]] = None,
    use_due_dates: bool = True,
) -> dict[str, float]:
    """Compute per-feature std `σ_f` over all conflict-set members in the rollout log.

    Computed once per iteration from `sim_result.traces[0]['step_logs']`. If `sim_result`
    has no recorded step logs (e.g. unit test passing synthetic `CounterExample`s), falls
    back to conflict-set members across `counterexamples`.
    """
    active_base = BASE_FEATURES if use_due_dates else MAKESPAN_BASE_FEATURES
    rows: list[Tensor] = []

    if sim_result is not None and sim_result.traces:
        seen_log_ids: set[int] = set()
        for tr in sim_result.traces:
            step_logs = tr.get("step_logs") or []
            if not step_logs or id(step_logs) in seen_log_ids:
                continue
            seen_log_ids.add(id(step_logs))
            for entry in step_logs:
                F_t = entry.get("F")
                conflict = entry.get("conflict")
                if F_t is None or conflict is None:
                    continue
                mask = conflict.bool()
                if mask.any():
                    rows.append(F_t[mask].float())

    if not rows and counterexamples:
        for ce in counterexamples:
            if ce.status != "ok" or ce.state is None or ce.conflict_mask is None:
                continue
            mask = ce.conflict_mask.bool()
            if mask.any():
                rows.append(ce.state[mask].float())

    if not rows:
        return {f: 1.0 for f in active_base}

    stacked = torch.cat(rows, dim=0)  # [N_cand, NF]
    stds_t = stacked.std(dim=0, unbiased=False)
    out: dict[str, float] = {}
    for feat in active_base:
        idx = BASE_FEATURES.index(feat)
        if idx < stds_t.numel():
            s = float(stds_t[idx].item())
            out[feat] = s if (math.isfinite(s) and s >= 1e-6) else 0.0
        else:
            out[feat] = 0.0
    return out


# ---------------------------------------------------------------------------
# Stage F: Per-Record Attribution
# ---------------------------------------------------------------------------


@dataclass
class Attribution:
    """Stage F attribution for one `status == 'ok'` CounterExample."""

    ce: CounterExample
    ref: int
    failure_type: FailureType
    explain: dict[str, Any]
    prefs: dict[str, Any]
    delta: dict[str, float]
    main_feature: str
    direction: Direction
    unread: list[str]
    dominant_expert: Optional[str] = None
    correct_experts: list[str] = field(default_factory=list)


def _rebuild_ctx(ce: CounterExample) -> dict[str, Tensor]:
    if ce.state is None or ce.conflict_mask is None:
        raise ValueError(f"CounterExample {ce.instance_id} is missing state/conflict_mask")
    F_t = ce.state.unsqueeze(0).float()
    conflict_t = ce.conflict_mask.unsqueeze(0).bool()
    if ce.context is not None:
        C_t = ce.context.unsqueeze(0).float()
    else:
        C_t = torch.zeros((1, len(CONTEXT_FEATURES)), dtype=torch.float32)
    return {"F": F_t, "conflict": conflict_t, "C": C_t}


def _label_score_vector(
    score_vec: Tensor,
    conflict_jobs: list[int],
    reach_set: set[int],
    eps: float,
) -> dict[str, Any]:
    """Label a 1D `[J]` score vector on `conflict_jobs` as 'correct' / 'wrong' / 'tie'."""
    vals = {j: float(score_vec[j].item()) for j in conflict_jobs}
    max_s = max(vals.values())
    top = [j for j in conflict_jobs if vals[j] >= max_s - eps]
    top_set = set(top)
    if top_set and top_set <= reach_set:
        label = "correct"
    elif top_set.isdisjoint(reach_set):
        label = "wrong"
    else:
        label = "tie"
    return {"label": label, "top": top, "max_score": max_s}


def expert_preferences(
    scorer: Optional[Scorer],
    ctx: dict[str, Tensor],
    reach: list[int],
    eps: float = DEFAULT_TIE_EPS,
    policy_scores: Optional[Tensor] = None,
) -> dict[str, Any]:
    """Compute top sets within `eps` and 'correct'/'wrong'/'tie' labels for policy & each expert.

    Returns:
        `{"policy": {"label", "top", "max_score"}, "experts": {expert_name: {"label", "top", "max_score"}}}`
    """
    conflict_jobs = sorted(ctx["conflict"][0].bool().nonzero(as_tuple=False).flatten().tolist())
    reach_set = set(int(j) for j in reach)

    if policy_scores is not None:
        pol_vec = policy_scores.detach().cpu().float()
    elif scorer is not None:
        pol_vec = scorer.score(ctx, no_grad=True)[0].detach().cpu().float()
    else:
        raise ValueError("Either `scorer` or `policy_scores` must be provided to expert_preferences()")

    result: dict[str, Any] = {
        "policy": _label_score_vector(pol_vec, conflict_jobs, reach_set, eps),
        "experts": {},
    }

    if scorer is not None and getattr(scorer, "is_spec_driven", False) and hasattr(scorer.model, "parts"):
        prepared = scorer._prepare_policy_ctx(ctx, None)
        with torch.no_grad():
            _, S, _ = scorer.model.parts(prepared)  # [1, J, K]
        S_cpu = S[0].detach().cpu().float()
        for k, ename in enumerate(scorer.model.expert_names):
            result["experts"][ename] = _label_score_vector(S_cpu[:, k], conflict_jobs, reach_set, eps)

    return result


def attribute_counterexample(
    ce: CounterExample,
    scorer: Optional[Scorer],
    feature_stds: dict[str, float],
    read_base_features: Optional[set[str]] = None,
    eps: float = DEFAULT_TIE_EPS,
    tau_unread: float = DEFAULT_TAU_UNREAD,
    use_due_dates: Optional[bool] = None,
    viable_gate_experts: Optional[set[str]] = None,
) -> Attribution:
    """Run Stage F attribution on a single `status == 'ok'` CounterExample."""
    if ce.status != "ok":
        raise ValueError(f"Cannot attribute non-ok CounterExample (status={ce.status!r})")
    if not ce.reachable_jobs:
        raise ValueError(f"CounterExample {ce.instance_id} has empty A* (reachable_jobs)")

    with_due = _resolve_use_due_dates(scorer, use_due_dates)
    active_base = BASE_FEATURES if with_due else MAKESPAN_BASE_FEATURES

    ctx = _rebuild_ctx(ce)
    reach_sorted = sorted(set(int(j) for j in ce.reachable_jobs))

    # Policy score vector for reference candidate `b` and tie detection.
    if ce.scores is not None:
        pol_scores = ce.scores.detach().cpu().float()
    elif scorer is not None:
        pol_scores = scorer.score(ctx, no_grad=True)[0].detach().cpu().float()
    else:
        J = ce.state.shape[0]
        pol_scores = torch.full((J,), float("-inf"))
        for j, s in ce.candidate_scores.items():
            pol_scores[j] = float(s)

    # Reference candidate b: argmax of policy score over A*, ties -> lowest index.
    ref = max(reach_sorted, key=lambda j: float(pol_scores[j].item()))

    # Exact MoE explanation for (chosen, b).
    exp: Optional[dict[str, Any]] = None
    if scorer is not None and getattr(scorer, "is_spec_driven", False):
        exp = scorer.explain(ctx, 0, ce.chosen_job, ref)
    if exp is None:
        score_diff = float(pol_scores[ce.chosen_job].item() - pol_scores[ref].item())
        exp = {"score_diff": round(score_diff, 4), "gate": {}, "units": {}, "experts": {}}

    # Policy & per-expert preference labels.
    prefs = expert_preferences(scorer, ctx, reach=reach_sorted, eps=eps, policy_scores=pol_scores)

    # Failure type (first match wins: tie -> gate_error -> missing_rule).
    # Exclude globally weak opposite-polarity experts from triggering false `gate_error`
    # attribution when `viable_gate_experts` is supplied.
    reach_set = set(reach_sorted)
    correct_experts = [
        ename
        for ename, info in prefs["experts"].items()
        if info["label"] == "correct"
        and (viable_gate_experts is None or ename in viable_gate_experts)
    ]
    if set(prefs["policy"]["top"]) & reach_set:
        failure_type: FailureType = "tie"
    elif correct_experts:
        failure_type = "gate_error"
    else:
        failure_type = "missing_rule"

    # Dominant expert at t* (mode / argmax pi, deterministic tie-break by expert list order).
    dominant_expert: Optional[str] = None
    gate_map: dict[str, float] = exp.get("gate") or {}
    if gate_map:
        expert_order = (
            list(scorer.model.expert_names)
            if (scorer is not None and getattr(scorer, "is_spec_driven", False))
            else list(gate_map.keys())
        )
        dominant_expert = max(expert_order, key=lambda name: float(gate_map.get(name, -1.0)))

    # Standardized feature differences Δ_f = (x_chosen,f - x_b,f) / σ_f over active base features.
    F_cpu = ce.state.detach().cpu().float()
    nf = F_cpu.shape[-1]
    delta: dict[str, float] = {}
    for feat in active_base:
        idx = BASE_FEATURES.index(feat)
        if idx >= nf:
            delta[feat] = 0.0
            continue
        diff = float(F_cpu[ce.chosen_job, idx].item() - F_cpu[ref, idx].item())
        sigma = float(feature_stds.get(feat, 0.0))
        if abs(diff) < 1e-9:
            delta[feat] = 0.0
        elif sigma >= 1e-6:
            delta[feat] = diff / sigma
        else:
            delta[feat] = diff

    # main_feature = argmax_f |Δ_f| (ties -> active_base order).
    main_feature = max(active_base, key=lambda f: abs(delta[f]))
    direction: Direction = "+" if delta[main_feature] >= 0.0 else "-"

    # unread: features no unit reads (raw or _rel) with |Δ_f| >= tau_unread.
    if read_base_features is None:
        read_base_features = get_spec_read_base_features(scorer, use_due_dates=with_due)
    unread = [
        f
        for f in active_base
        if f not in read_base_features and abs(delta[f]) >= tau_unread
    ]
    unread.sort(key=lambda f: (-abs(delta[f]), active_base.index(f)))

    return Attribution(
        ce=ce,
        ref=ref,
        failure_type=failure_type,
        explain=exp,
        prefs=prefs,
        delta=delta,
        main_feature=main_feature,
        direction=direction,
        unread=unread,
        dominant_expert=dominant_expert,
        correct_experts=correct_experts,
    )


# ---------------------------------------------------------------------------
# Stage G: Clustering
# ---------------------------------------------------------------------------


@dataclass
class Cluster:
    """Stage G cluster of `status == 'ok'` attributions sharing `(failure_type, main_feature, direction)`."""

    cluster_id: str
    signature: tuple[FailureType, str, Direction]
    attributions: list[Attribution]
    count: int
    n_instances: int
    total_regret: float
    regret_share: float
    mean_regret_pct: float
    total_gap_share: float
    dominant_expert: Optional[str]
    top_units: list[tuple[str, float, float]]  # (unit_name, mean_signed, mean_abs)
    frequent_unread: list[tuple[str, int]]     # (feature, count_in_cluster)
    t_hist: dict[str, int]
    representatives: list[Attribution]
    top_correct_expert: Optional[str] = None
    gate_error_pair: Optional[tuple[str, str]] = None
    mean_context: dict[str, float] = field(default_factory=dict)


def _regret_numeric(ce: CounterExample) -> float:
    if ce.regret is not None:
        return float(ce.regret)
    bounds = ce.regret_bounds.get(ce.chosen_job)
    if bounds is not None:
        return float(bounds[0])
    return 0.0


def cluster_attributions(
    attributions: list[Attribution],
    n_rep: int = DEFAULT_N_REP,
    expert_order: Optional[list[str]] = None,
    use_due_dates: bool = True,
) -> list[Cluster]:
    """Group `status == 'ok'` attributions by `(failure_type, main_feature, direction)` and rank."""
    ok_attrs = [a for a in attributions if a.ce.status == "ok"]
    if not ok_attrs:
        return []
    active_ctx = CONTEXT_FEATURES if use_due_dates else MAKESPAN_CONTEXT_FEATURES

    groups: dict[tuple[FailureType, str, Direction], list[Attribution]] = {}
    for attr in ok_attrs:
        sig = (attr.failure_type, attr.main_feature, attr.direction)
        groups.setdefault(sig, []).append(attr)

    all_total_regret = sum(_regret_numeric(a.ce) for a in ok_attrs)
    exp_rank = {name: idx for idx, name in enumerate(expert_order or [])}

    raw_clusters: list[Cluster] = []
    for sig, members in groups.items():
        count = len(members)
        n_instances = len({a.ce.instance_id for a in members})
        total_regret = sum(_regret_numeric(a.ce) for a in members)
        regret_share = total_regret / all_total_regret if all_total_regret > 0.0 else 0.0

        reg_pcts = [float(a.ce.regret_pct) for a in members if a.ce.regret_pct is not None]
        mean_regret_pct = sum(reg_pcts) / len(reg_pcts) if reg_pcts else 0.0
        total_gap_share = sum(float(a.ce.gap_share) for a in members if a.ce.gap_share is not None)

        # Dominant expert: mode of argmax π (deterministic tie-break).
        dom_counts = Counter(a.dominant_expert for a in members if a.dominant_expert is not None)
        dominant_expert: Optional[str] = None
        if dom_counts:
            dominant_expert = min(
                dom_counts.keys(),
                key=lambda e: (-dom_counts[e], exp_rank.get(e, 10**6), e),
            )

        # Most frequent correct expert & (correct_expert, selected_expert) pair (for gate_error diagnosis).
        corr_counts: Counter[str] = Counter()
        pair_counts: Counter[tuple[str, str]] = Counter()
        for a in members:
            for e in a.correct_experts:
                corr_counts[e] += 1
                if a.dominant_expert is not None:
                    pair_counts[(e, a.dominant_expert)] += 1
        top_correct_expert: Optional[str] = None
        if corr_counts:
            top_correct_expert = min(
                corr_counts.keys(),
                key=lambda e: (-corr_counts[e], exp_rank.get(e, 10**6), e),
            )
        gate_error_pair: Optional[tuple[str, str]] = None
        if pair_counts:
            distinct_pairs = {p: cnt for p, cnt in pair_counts.items() if p[0] != p[1]}
            cand_pairs = distinct_pairs if distinct_pairs else pair_counts
            gate_error_pair = min(
                cand_pairs.keys(),
                key=lambda p: (-cand_pairs[p], exp_rank.get(p[0], 10**6), exp_rank.get(p[1], 10**6), p),
            )

        # Top-3 units by mean |contribution|.
        unit_abs_sum: dict[str, float] = {}
        unit_signed_sum: dict[str, float] = {}
        for a in members:
            units_map = a.explain.get("units") or {}
            for uname, uval in units_map.items():
                v = float(uval)
                unit_abs_sum[uname] = unit_abs_sum.get(uname, 0.0) + abs(v)
                unit_signed_sum[uname] = unit_signed_sum.get(uname, 0.0) + v
        top_units = sorted(
            [
                (uname, unit_signed_sum[uname] / count, unit_abs_sum[uname] / count)
                for uname in unit_abs_sum
                if unit_abs_sum[uname] > 1e-12
            ],
            key=lambda item: (-item[2], item[0]),
        )[:3]

        # Frequent unread features.
        unread_counts: Counter[str] = Counter()
        unread_mag_sum: dict[str, float] = {}
        for a in members:
            for f in a.unread:
                unread_counts[f] += 1
                unread_mag_sum[f] = unread_mag_sum.get(f, 0.0) + abs(a.delta.get(f, 0.0))
        frequent_unread = sorted(
            unread_counts.items(),
            key=lambda kv: (-kv[1], -unread_mag_sum.get(kv[0], 0.0), BASE_FEATURES.index(kv[0])),
        )

        # t*/T_steps histogram: early < 0.33 <= mid < 0.66 <= late.
        t_hist = {"early": 0, "mid": 0, "late": 0}
        for a in members:
            tf = float(a.ce.t_frac)
            if tf < 0.33:
                t_hist["early"] += 1
            elif tf < 0.66:
                t_hist["mid"] += 1
            else:
                t_hist["late"] += 1

        # Mean context across members (for gate_error diagnosis, prefer members matching gate_error_pair).
        ctx_members = (
            [
                a
                for a in members
                if gate_error_pair is not None
                and gate_error_pair[0] in a.correct_experts
                and a.dominant_expert == gate_error_pair[1]
            ]
            if gate_error_pair is not None
            else members
        ) or members
        mean_context: dict[str, float] = {}
        ctx_tensors = [a.ce.context.detach().cpu().float() for a in ctx_members if a.ce.context is not None]
        if ctx_tensors:
            mean_c = torch.stack(ctx_tensors, dim=0).mean(dim=0)
            for cname in active_ctx:
                idx = CONTEXT_FEATURES.index(cname)
                if idx < mean_c.numel():
                    mean_context[cname] = float(mean_c[idx].item())

        # Representatives: up to n_rep, highest regret first, ties -> lowest instance_id;
        # prefer exact=True and best_known=False.
        sorted_reps = sorted(
            members,
            key=lambda a: (
                not bool(a.ce.exact),
                bool(a.ce.best_known),
                -_regret_numeric(a.ce),
                a.ce.instance_id,
            ),
        )
        reps = sorted_reps[: max(0, int(n_rep))]

        raw_clusters.append(
            Cluster(
                cluster_id="",
                signature=sig,
                attributions=members,
                count=count,
                n_instances=n_instances,
                total_regret=total_regret,
                regret_share=regret_share,
                mean_regret_pct=mean_regret_pct,
                total_gap_share=total_gap_share,
                dominant_expert=dominant_expert,
                top_units=top_units,
                frequent_unread=frequent_unread,
                t_hist=t_hist,
                representatives=reps,
                top_correct_expert=top_correct_expert,
                gate_error_pair=gate_error_pair,
                mean_context=mean_context,
            )
        )

    # Rank clusters by total regret descending, deterministic tie-break by signature.
    raw_clusters.sort(key=lambda c: (-c.total_regret, -c.count, c.signature))
    for idx, cl in enumerate(raw_clusters, start=1):
        cl.cluster_id = f"cl_{idx}"

    return raw_clusters


# ---------------------------------------------------------------------------
# Stage H: Deterministic 3-Layer LLM Feedback Report
# ---------------------------------------------------------------------------


@dataclass
class FeedbackReport:
    """Complete Stage F–H feedback bundle passed to the LLM writer and logger."""

    text: str
    layer1_text: str
    layer2_text: str
    layer3_text: str
    footer_text: str
    cluster_ids: list[str]
    clusters: list[Cluster]
    attributions: list[Attribution]
    failure_counts: dict[str, int]
    total_instances: int
    included_instances: int
    mean_gap: float
    trimmed_layer3: bool = False
    trimmed_layer2: bool = False
    max_report_chars: int = DEFAULT_MAX_REPORT_CHARS
    standalone_expert_gaps: dict[str, float] = field(default_factory=dict)
    unread_base_features: list[str] = field(default_factory=list)


class _SingleExpertScorer:
    """Lightweight GTSim-compatible wrapper that forces a `NamedGatedMoE` to use only expert `k`."""

    def __init__(self, scorer: Scorer, expert_idx: int) -> None:
        self._scorer = scorer
        self._expert_idx = int(expert_idx)
        self.device = scorer.device

    def eval(self) -> _SingleExpertScorer:
        return self

    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        prepared = self._scorer._prepare_policy_ctx(ctx, None)
        with torch.no_grad():
            _, S, _ = self._scorer.model.parts(prepared)  # [B, J, K]
        scores = S[..., self._expert_idx]
        conflict = prepared["conflict"].bool()
        return scores.masked_fill(~conflict, float("-inf"))


def compute_standalone_expert_gaps(
    scorer: Optional[Scorer],
    train_instances: Optional[list[dict[str, Any]]],
    use_due_dates: bool = False,
    objective: str = "makespan",
) -> dict[str, float]:
    """Evaluate each MoE expert standalone across `train_instances` to report global train gaps."""
    if (
        scorer is None
        or not getattr(scorer, "is_spec_driven", False)
        or not hasattr(scorer.model, "parts")
        or not train_instances
    ):
        return {}
    from simulator import GTSim

    gaps: dict[str, float] = {}
    for k, ename in enumerate(scorer.model.expert_names):
        exp_scorer = _SingleExpertScorer(scorer, k)
        sim_res = GTSim(scorer=exp_scorer, device=scorer.device).run_batch(
            train_instances, record=False, include_due_dates=use_due_dates
        )
        gaps[ename] = float(
            sim_res.mean_tardiness_gap if objective == "tardiness" else sim_res.mean_gap
        )
    return gaps


def _compute_all_decision_expert_usage(
    scorer: Optional[Scorer],
    sim_result: Optional[SimulationResult],
) -> dict[str, float]:
    """Compute fraction of all GT decision steps (`|K_t| > 1`) where each expert is selected/weighted."""
    if (
        scorer is None
        or not getattr(scorer, "is_spec_driven", False)
        or sim_result is None
        or not sim_result.traces
    ):
        return {}
    ctx_rows: list[Tensor] = []
    seen_log_ids: set[int] = set()
    for tr in sim_result.traces:
        step_logs = tr.get("step_logs") or []
        if not step_logs or id(step_logs) in seen_log_ids:
            continue
        seen_log_ids.add(id(step_logs))
        for entry in step_logs:
            C_t = entry.get("C")
            conflict = entry.get("conflict")
            if C_t is None or conflict is None:
                continue
            dec_mask = conflict.bool().sum(dim=-1) > 1
            if dec_mask.any():
                ctx_rows.append(C_t[dec_mask].float())

    if not ctx_rows:
        return {}

    all_C = torch.cat(ctx_rows, dim=0).to(scorer.device)
    with torch.no_grad():
        pi = scorer.model.gate(all_C).detach().cpu().float()  # [N_dec, K]
    mean_pi = pi.mean(dim=0)
    return {
        ename: float(mean_pi[k].item())
        for k, ename in enumerate(scorer.model.expert_names)
    }


def _compute_fatal_expert_usage(
    attributions: list[Attribution],
    expert_names: list[str],
) -> dict[str, float]:
    if not attributions or not expert_names:
        return {}
    totals = {e: 0.0 for e in expert_names}
    n = 0
    for a in attributions:
        gate_map = a.explain.get("gate") or {}
        if not gate_map:
            continue
        n += 1
        for e in expert_names:
            totals[e] += float(gate_map.get(e, 0.0))
    if n == 0:
        return {}
    return {e: totals[e] / n for e in expert_names}


def _render_layer1(
    ok_records: list[CounterExample],
    failure_records: list[CounterExample],
    attributions: list[Attribution],
    total_instances: int,
    included_instances: int,
    mean_gap: float,
    fatal_expert_usage: dict[str, float],
    all_expert_usage: dict[str, float],
    expert_names: list[str],
    standalone_expert_gaps: Optional[dict[str, float]] = None,
    unread_base_features: Optional[list[str]] = None,
) -> tuple[str, dict[str, int]]:
    failure_counts: dict[str, int] = {}
    for rec in failure_records:
        code = _failure_code_bucket(rec.status)
        failure_counts[code] = failure_counts.get(code, 0) + 1

    n_ok = len(ok_records)
    n_best_known = sum(1 for r in ok_records if r.best_known)
    bk_note = f" ({n_best_known} best_known/FEASIBLE)" if n_best_known else ""

    lines: list[str] = [
        "### Layer 1: Global Signals",
        f"- Included / total instances: {included_instances} / {total_instances} "
        f"(ok={n_ok}{bk_note}, failed={len(failure_records)}) | mean train gap: {_fmt_pct(mean_gap)}",
    ]

    if failure_counts:
        fail_str = ", ".join(f"{k}={v}" for k, v in sorted(failure_counts.items()))
        lines.append(f"- Extraction failure counts: {fail_str}")
    else:
        lines.append("- Extraction failure counts: none")

    if attributions:
        n_attr = len(attributions)
        ft_counts = Counter(a.failure_type for a in attributions)
        lines.append(
            "- Failure type shares: "
            + ", ".join(
                f"{ft}={ft_counts[ft]} ({_fmt_pct(ft_counts[ft] / n_attr)})"
                for ft in ("tie", "gate_error", "missing_rule")
            )
        )

        if expert_names:
            usage_parts: list[str] = []
            for ename in expert_names:
                f_use = fatal_expert_usage.get(ename, 0.0)
                a_use = all_expert_usage.get(ename, 0.0)
                usage_parts.append(f"{ename}: fatal={_fmt_pct(f_use)} vs all={_fmt_pct(a_use)}")
            lines.append("- Expert usage (fatal t* vs all decisions): " + "; ".join(usage_parts))
            if standalone_expert_gaps:
                gap_parts = [
                    f"{ename}={_fmt_pct(standalone_expert_gaps[ename])}"
                    for ename in expert_names
                    if ename in standalone_expert_gaps
                ]
                if gap_parts:
                    lines.append(
                        "- Standalone expert train gaps (if each expert ran alone): "
                        + ", ".join(gap_parts)
                    )

        t_hist = {"early": 0, "mid": 0, "late": 0}
        for a in attributions:
            tf = float(a.ce.t_frac)
            if tf < 0.33:
                t_hist["early"] += 1
            elif tf < 0.66:
                t_hist["mid"] += 1
            else:
                t_hist["late"] += 1
        lines.append(
            f"- Fatal step t*/T_steps histogram: "
            f"early(<0.33)={t_hist['early']} ({_fmt_pct(t_hist['early'] / n_attr)}), "
            f"mid(0.33..0.66)={t_hist['mid']} ({_fmt_pct(t_hist['mid'] / n_attr)}), "
            f"late(>=0.66)={t_hist['late']} ({_fmt_pct(t_hist['late'] / n_attr)})"
        )

        gap_shares = [float(a.ce.gap_share) for a in attributions if a.ce.gap_share is not None]
        reg_pcts = [float(a.ce.regret_pct) for a in attributions if a.ce.regret_pct is not None]
        total_regret = sum(_regret_numeric(a.ce) for a in attributions)
        mean_gs = sum(gap_shares) / len(gap_shares) if gap_shares else None
        mean_rp = sum(reg_pcts) / len(reg_pcts) if reg_pcts else None
        lines.append(
            f"- First fatal decision impact: mean gap_share={_fmt_pct(mean_gs)}, "
            f"mean regret_pct={_fmt_pct(mean_rp)}, total regret={_fmt3(total_regret)}"
        )
    else:
        lines.append("- No ok counterexample records available for clustering.")

    if unread_base_features is not None:
        u_txt = ", ".join(unread_base_features) if unread_base_features else "none (all active base features are read)"
        lines.append(f"- Completely unread base features (not used by any unit): {u_txt}")

    return "\n".join(lines), failure_counts


def _cluster_diagnosis(cl: Cluster) -> str:
    ft, feat, direction = cl.signature
    dir_txt = "chosen higher (+)" if direction == "+" else "chosen lower (-)"
    if ft == "gate_error":
        if cl.gate_error_pair is not None:
            corr_exp, sel_exp = cl.gate_error_pair
        else:
            corr_exp = cl.top_correct_expert or "<correct_rule>"
            sel_exp = cl.dominant_expert or "<selected_rule>"
        if cl.mean_context:
            ctx_bits = ", ".join(
                f"{cname}={_fmt3(cl.mean_context[cname])}"
                for cname in ("load_ratio", "progress", "conflict_frac", "mload", "tardy_frac")
                if cname in cl.mean_context
            )
        else:
            ctx_bits = "observed context"
        return (
            f"rule {corr_exp} would have chosen correctly, "
            f"but the gate selected {sel_exp} at {ctx_bits}"
        )
    if ft == "missing_rule":
        return (
            f"no rule prefers the reachable candidate; "
            f"it differs mainly in {feat} ({dir_txt})"
        )
    return (
        f"policy tied within eps between chosen and reachable candidate; "
        f"it differs mainly in {feat} ({dir_txt})"
    )


def _render_layer2_block(cl: Cluster) -> str:
    ft, feat, direction = cl.signature
    sig_words = _signature_words(ft, feat, direction)
    lines = [
        f"- [{cl.cluster_id}] {sig_words} | count={cl.count} ({cl.n_instances} inst) | "
        f"regret={_fmt3(cl.total_regret)} ({_fmt_pct(cl.regret_share)} of all regret) | "
        f"mean_regret_pct={_fmt_pct(cl.mean_regret_pct)} | gap_share_sum={_fmt3(cl.total_gap_share)}",
    ]
    unit_str = (
        ", ".join(f"{u}({_fmt3(ms, signed=True)}, |mean|={_fmt3(ma)})" for u, ms, ma in cl.top_units)
        if cl.top_units
        else "none"
    )
    unread_str = (
        ", ".join(f"{f}({cnt}/{cl.count})" for f, cnt in cl.frequent_unread[:4])
        if cl.frequent_unread
        else "none"
    )
    lines.append(
        f"  dominant_expert={cl.dominant_expert or 'n/a'} | "
        f"t*_hist=early:{cl.t_hist['early']},mid:{cl.t_hist['mid']},late:{cl.t_hist['late']} | "
        f"top_units=[{unit_str}] | unread=[{unread_str}]"
    )
    lines.append(f"  diagnosis: {_cluster_diagnosis(cl)}")
    return "\n".join(lines)


def _render_layer3_rep(
    cl: Cluster,
    rep_idx: int,
    attr: Attribution,
    read_base_features: set[str],
    use_due_dates: bool = True,
) -> str:
    ce = attr.ce
    active_base = BASE_FEATURES if use_due_dates else MAKESPAN_BASE_FEATURES
    active_ctx = CONTEXT_FEATURES if use_due_dates else MAKESPAN_CONTEXT_FEATURES
    bounds = ce.regret_bounds.get(ce.chosen_job)
    if ce.exact:
        reg_str = _fmt3(ce.regret)
    elif bounds is not None:
        reg_str = f"[{_fmt3(bounds[0])}, {_fmt3(bounds[1])}] (inexact)"
    else:
        reg_str = _fmt3(ce.regret)

    bk_tag = ", best_known=True" if ce.best_known else ""
    d_str = str(ce.d) if ce.d is not None else "n/a"
    t_str = str(ce.t_star) if ce.t_star is not None else str(ce.step_idx)
    m_str = str(ce.machine) if ce.machine is not None else "n/a"

    lines = [
        f"#### [{cl.cluster_id}.{rep_idx}] inst={ce.instance_id}{bk_tag} | "
        f"t*={t_str}/{ce.t_steps} (d={d_str}, M*={m_str}) | "
        f"C_policy={ce.c_policy}, C*={ce.c_star} (gap={_fmt_pct(ce.gap_pct)}) | "
        f"regret={reg_str} (regret_pct={_fmt_pct(ce.regret_pct)}, gap_share={_fmt_pct(ce.gap_share)})",
    ]

    # Context & gate weights.
    ctx_parts: list[str] = []
    if ce.context is not None:
        c_cpu = ce.context.detach().cpu().float()
        for cname in active_ctx:
            idx = CONTEXT_FEATURES.index(cname)
            if idx < c_cpu.numel():
                ctx_parts.append(f"{cname}={_fmt3(float(c_cpu[idx].item()))}")
    ctx_str = ", ".join(ctx_parts) if ctx_parts else "n/a"

    gate_map = attr.explain.get("gate") or {}
    gate_str = (
        ", ".join(f"{e}={_fmt3(v)}" for e, v in gate_map.items())
        if gate_map
        else "n/a"
    )
    lines.append(f"  context: {ctx_str} | gate pi: {gate_str}")

    # Compact chosen vs ref(b) table: read features + top unread features + main_feature.
    chosen_score = ce.candidate_scores.get(ce.chosen_job)
    ref_score = ce.candidate_scores.get(attr.ref)
    lines.append(
        f"  chosen=job {ce.chosen_job} (score={_fmt3(chosen_score)}) vs "
        f"ref b=job {attr.ref} (score={_fmt3(ref_score)}, A*={ce.reachable_jobs}):"
    )

    display_feats: list[tuple[str, str]] = []
    seen_feats: set[str] = set()
    for f in active_base:
        if f in read_base_features:
            display_feats.append((f, "read"))
            seen_feats.add(f)
    for f in attr.unread[:3]:
        if f not in seen_feats:
            display_feats.append((f, "unread"))
            seen_feats.add(f)
    if attr.main_feature not in seen_feats:
        tag = "read" if attr.main_feature in read_base_features else "unread"
        display_feats.append((attr.main_feature, tag))

    F_cpu = ce.state.detach().cpu().float()
    lines.append("    feature       | chosen | ref(b) | delta_sigma | status")
    for fname, tag in display_feats:
        fidx = BASE_FEATURES.index(fname)
        if fidx >= F_cpu.shape[-1]:
            continue
        xv = float(F_cpu[ce.chosen_job, fidx].item())
        bv = float(F_cpu[attr.ref, fidx].item())
        dv = attr.delta.get(fname, 0.0)
        star = "*" if fname == attr.main_feature else " "
        lines.append(
            f"    {fname:<12}{star} | {_fmt3(xv):>6} | {_fmt3(bv):>6} | "
            f"{_fmt3(dv, signed=True):>11} | {tag}"
        )

    # Unit contributions from explain.
    units_map = attr.explain.get("units") or {}
    nonzero_units = [(u, float(v)) for u, v in units_map.items() if abs(float(v)) > 1e-9]
    unit_str = (
        ", ".join(f"{u}={_fmt3(v, signed=True)}" for u, v in nonzero_units[:6])
        if nonzero_units
        else "none"
    )
    lines.append(
        f"  unit_contribs [weighted a_u*(h_chosen - h_b); >0 favors chosen] "
        f"(s_chosen - s_b = {_fmt3(attr.explain.get('score_diff'), signed=True)}): {unit_str}"
    )

    # Expert preference labels.
    pref_parts = [f"policy={attr.prefs['policy']['label']}(top={attr.prefs['policy']['top']})"]
    for ename, info in attr.prefs.get("experts", {}).items():
        pref_parts.append(f"{ename}={info['label']}(top={info['top']})")
    lines.append("  expert_prefs: " + ", ".join(pref_parts))

    return "\n".join(lines)


def _assemble_report(
    layer1: str,
    layer2_blocks: list[str],
    layer3_blocks: list[str],
    footer: str,
    max_report_chars: int,
) -> tuple[str, str, str, bool, bool]:
    """Assemble L1 + L2 + L3 + Footer, trimming L3 first, then L2, and never L1/Footer."""
    l2_keep = list(layer2_blocks)
    l3_keep = list(layer3_blocks)
    trimmed_l3 = False
    trimmed_l2 = False

    def compose(l2: list[str], l3: list[str], note_l2: bool, note_l3: bool) -> tuple[str, str, str]:
        l2_lines = ["### Layer 2: Failure Clusters (ranked by total regret)"]
        if l2:
            l2_lines.extend(l2)
        else:
            l2_lines.append("- None.")
        if note_l2:
            l2_lines.append("  [Remaining lower-regret clusters trimmed to fit max_report_chars]")
        l2_str = "\n".join(l2_lines)

        l3_lines = ["### Layer 3: Representative Counterexamples"]
        if l3:
            l3_lines.extend(l3)
        else:
            l3_lines.append("- None" + (" (trimmed to fit max_report_chars)." if note_l3 else "."))
        if l3 and note_l3:
            l3_lines.append("  [Remaining representative examples trimmed to fit max_report_chars]")
        l3_str = "\n".join(l3_lines)

        parts = [layer1, l2_str]
        if l3 or note_l3 or not l2:
            parts.append(l3_str)
        parts.append(footer)
        return "\n\n".join(parts), l2_str, l3_str

    full, l2_str, l3_str = compose(l2_keep, l3_keep, trimmed_l2, trimmed_l3)

    # Trim Layer 3 first (from the end = lowest-priority cluster/rep).
    while len(full) > max_report_chars and l3_keep:
        l3_keep.pop()
        trimmed_l3 = True
        full, l2_str, l3_str = compose(l2_keep, l3_keep, trimmed_l2, trimmed_l3)

    # If still over cap and Layer 3 is now empty, drop the Layer 3 section header too.
    if len(full) > max_report_chars and not l3_keep:
        l3_str = ""
        l2_lines = ["### Layer 2: Failure Clusters (ranked by total regret)"] + (l2_keep or ["- None."])
        l2_str = "\n".join(l2_lines)
        full = "\n\n".join([layer1, l2_str, footer])

    # Trim Layer 2 next (from the end = lowest-regret cluster).
    while len(full) > max_report_chars and l2_keep:
        l2_keep.pop()
        trimmed_l2 = True
        l2_lines = ["### Layer 2: Failure Clusters (ranked by total regret)"]
        if l2_keep:
            l2_lines.extend(l2_keep)
            l2_lines.append("  [Lower-regret clusters trimmed to fit max_report_chars]")
        else:
            l2_lines.append("- [Clusters trimmed to fit max_report_chars]")
        l2_str = "\n".join(l2_lines)
        full = "\n\n".join([layer1, l2_str, footer])

    # If still over cap even with empty L2/L3, keep Layer 1 + Footer intact (NEVER trim Layer 1).
    if len(full) > max_report_chars and not l2_keep:
        l2_str = ""
        full = "\n\n".join([layer1, footer])

    return full, l2_str, l3_str, trimmed_l3, trimmed_l2


def build_feedback_report(
    counterexamples: list[CounterExample],
    scorer: Optional[Scorer] = None,
    sim_result: Optional[SimulationResult] = None,
    total_instances: Optional[int] = None,
    eps: float = DEFAULT_TIE_EPS,
    tau_unread: float = DEFAULT_TAU_UNREAD,
    n_clusters: int = DEFAULT_N_CLUSTERS,
    n_rep: int = DEFAULT_N_REP,
    max_report_chars: int = DEFAULT_MAX_REPORT_CHARS,
    use_due_dates: Optional[bool] = None,
    train_instances: Optional[list[dict[str, Any]]] = None,
    standalone_expert_gaps: Optional[dict[str, float]] = None,
) -> FeedbackReport:
    """Run Stages F, G, and H to produce a deterministic 3-layer LLM feedback report."""
    with_due = _resolve_use_due_dates(scorer, use_due_dates)
    ok_records = [ce for ce in counterexamples if ce.status == "ok"]
    failure_records = [ce for ce in counterexamples if ce.status != "ok"]

    if total_instances is None:
        if sim_result is not None and sim_result.traces:
            total_instances = len(sim_result.traces)
        else:
            total_instances = len(counterexamples)
    included_instances = len(counterexamples)
    if sim_result is not None:
        mean_gap = float(sim_result.mean_gap)
    elif counterexamples:
        mean_gap = sum(float(c.gap_pct) for c in counterexamples) / len(counterexamples)
    else:
        mean_gap = 0.0

    # Stage F: feature stds once per iteration, standalone expert health, then per-record attribution.
    active_base = BASE_FEATURES if with_due else MAKESPAN_BASE_FEATURES
    feature_stds = compute_feature_stds(sim_result, ok_records, use_due_dates=with_due)
    read_base_features = get_spec_read_base_features(scorer, use_due_dates=with_due)
    unread_base_features = [f for f in active_base if f not in read_base_features]

    resolved_standalone_gaps = (
        dict(standalone_expert_gaps)
        if standalone_expert_gaps is not None
        else compute_standalone_expert_gaps(scorer, train_instances, use_due_dates=with_due)
    )
    viable_gate_experts: Optional[set[str]] = None
    if resolved_standalone_gaps:
        best_standalone = min(resolved_standalone_gaps.values())
        gap_cutoff = max(mean_gap, best_standalone) + DEFAULT_GATE_ERROR_MAX_GAP_EXCESS
        viable_gate_experts = {
            ename
            for ename, g in resolved_standalone_gaps.items()
            if g <= gap_cutoff or abs(g - best_standalone) <= 1e-9
        }

    attributions: list[Attribution] = []
    for ce in ok_records:
        if ce.state is None or ce.conflict_mask is None or not ce.reachable_jobs:
            continue
        attr = attribute_counterexample(
            ce=ce,
            scorer=scorer,
            feature_stds=feature_stds,
            read_base_features=read_base_features,
            eps=eps,
            tau_unread=tau_unread,
            use_due_dates=with_due,
            viable_gate_experts=viable_gate_experts,
        )
        # Keep CE's inline explanation/diagnosis aligned with Stage F.
        ce.explanation = attr.explain
        ce.diagnosis = attr.failure_type
        attributions.append(attr)

    expert_names: list[str] = (
        list(scorer.model.expert_names)
        if (scorer is not None and getattr(scorer, "is_spec_driven", False))
        else []
    )

    # Stage G: cluster ok attributions.
    clusters = cluster_attributions(
        attributions=attributions,
        n_rep=n_rep,
        expert_order=expert_names,
        use_due_dates=with_due,
    )
    top_clusters = clusters[: max(0, int(n_clusters))]
    cluster_ids = [cl.cluster_id for cl in top_clusters]

    # Stage H: render Layers 1, 2, 3 and Footer under `max_report_chars`.
    fatal_usage = _compute_fatal_expert_usage(attributions, expert_names)
    all_usage = _compute_all_decision_expert_usage(scorer, sim_result)
    layer1_text, failure_counts = _render_layer1(
        ok_records=ok_records,
        failure_records=failure_records,
        attributions=attributions,
        total_instances=total_instances,
        included_instances=included_instances,
        mean_gap=mean_gap,
        fatal_expert_usage=fatal_usage,
        all_expert_usage=all_usage,
        expert_names=expert_names,
        standalone_expert_gaps=resolved_standalone_gaps,
        unread_base_features=unread_base_features,
    )

    layer2_blocks = [_render_layer2_block(cl) for cl in top_clusters]
    layer3_blocks: list[str] = []
    for cl in top_clusters:
        for r_idx, rep_attr in enumerate(cl.representatives, start=1):
            layer3_blocks.append(
                _render_layer3_rep(cl, r_idx, rep_attr, read_base_features, use_due_dates=with_due)
            )

    footer_text = (
        f"Cluster IDs (use in \"target\": [...]): [{', '.join(cluster_ids)}]"
        if cluster_ids
        else "Cluster IDs: []"
    )

    full_text, layer2_text, layer3_text, trimmed_l3, trimmed_l2 = _assemble_report(
        layer1=layer1_text,
        layer2_blocks=layer2_blocks,
        layer3_blocks=layer3_blocks,
        footer=footer_text,
        max_report_chars=max_report_chars,
    )

    return FeedbackReport(
        text=full_text,
        layer1_text=layer1_text,
        layer2_text=layer2_text,
        layer3_text=layer3_text,
        footer_text=footer_text,
        cluster_ids=cluster_ids,
        clusters=clusters,
        attributions=attributions,
        failure_counts=failure_counts,
        total_instances=total_instances,
        included_instances=included_instances,
        mean_gap=mean_gap,
        trimmed_layer3=trimmed_l3,
        trimmed_layer2=trimmed_l2,
        max_report_chars=max_report_chars,
        standalone_expert_gaps=resolved_standalone_gaps,
        unread_base_features=unread_base_features,
    )


# ---------------------------------------------------------------------------
# Minimal Incumbent Feedback (Fast, Zero-CP-SAT Global & Expert Diagnostics)
# ---------------------------------------------------------------------------


@dataclass
class MinimalFeedback:
    """Compact incumbent diagnostics shown to the Writer on normal (non-stalled) steps.

    Runs in ~20ms with ZERO CP-SAT calls:
    - Train & Val distance from optimal (`%` gap AND mean makespan diff `C_max - C*`)
    - Per-problem-size train gap & makespan diff breakdown
    - Per-expert routing usage (%) and standalone train gap (if each expert ran alone)
    """

    train_gap: float
    train_mean_makespan: float
    val_gap: float
    val_mean_makespan: float
    train_opt_makespan: Optional[float] = None
    train_mean_makespan_diff: Optional[float] = None
    val_opt_makespan: Optional[float] = None
    val_mean_makespan_diff: Optional[float] = None
    n_train: int = 0
    n_val: int = 0
    per_size_train_gaps: dict[str, float] = field(default_factory=dict)
    per_size_train_diffs: dict[str, float] = field(default_factory=dict)
    expert_usage: dict[str, float] = field(default_factory=dict)
    standalone_expert_gaps: dict[str, float] = field(default_factory=dict)
    objective: str = "makespan"

    def render_text(self, raw_gap_only: bool = False) -> str:
        """Render a concise (~100-180 token) diagnostic summary for the Writer LLM.

        When `raw_gap_only=True`, emits ONLY validation and training scalar gaps (no per-size
        breakdown, no expert routing usage, and no standalone expert train gaps).
        """
        is_tard = self.objective == "tardiness"
        metric_lbl = "Tardiness" if is_tard else "C_max"
        opt_lbl = "T*" if is_tard else "C*"
        val_diff_str = (
            f", mean diff={self.val_mean_makespan_diff:+.2f} vs {opt_lbl}={self.val_opt_makespan:.2f}"
            if (not raw_gap_only and self.val_mean_makespan_diff is not None and self.val_opt_makespan is not None)
            else ""
        )
        tr_diff_str = (
            f", mean diff={self.train_mean_makespan_diff:+.2f} vs {opt_lbl}={self.train_opt_makespan:.2f}"
            if (not raw_gap_only and self.train_mean_makespan_diff is not None and self.train_opt_makespan is not None)
            else ""
        )
        lines: list[str] = [
            f"- Validation ({self.n_val} inst): gap={_fmt_pct(self.val_gap)} "
            f"(mean {metric_lbl}={self.val_mean_makespan:.2f}{val_diff_str})",
            f"- Training ({self.n_train} inst): gap={_fmt_pct(self.train_gap)} "
            f"(mean {metric_lbl}={self.train_mean_makespan:.2f}{tr_diff_str})",
        ]
        if raw_gap_only:
            return "\n".join(lines)
        if self.per_size_train_gaps:
            sz_parts: list[str] = []
            for sz_lbl, gap_val in self.per_size_train_gaps.items():
                diff_v = self.per_size_train_diffs.get(sz_lbl)
                if diff_v is not None:
                    sz_parts.append(f"{sz_lbl}: {_fmt_pct(gap_val)} ({diff_v:+.1f})")
                else:
                    sz_parts.append(f"{sz_lbl}: {_fmt_pct(gap_val)}")
            lines.append("- Train gap by size (mean C_max - C*): " + " | ".join(sz_parts))

        if self.expert_usage or self.standalone_expert_gaps:
            names = list(self.expert_usage.keys()) or list(self.standalone_expert_gaps.keys())
            for ename in self.standalone_expert_gaps:
                if ename not in names:
                    names.append(ename)
            exp_parts: list[str] = []
            for ename in names:
                u = self.expert_usage.get(ename)
                g = self.standalone_expert_gaps.get(ename)
                u_str = f"usage={_fmt_pct(u)}" if u is not None else "usage=n/a"
                g_str = f"standalone_gap={_fmt_pct(g)}" if g is not None else "standalone_gap=n/a"
                exp_parts.append(f"{ename} ({u_str}, {g_str})")
            lines.append("- Expert routing & standalone train gaps: " + "; ".join(exp_parts))

        return "\n".join(lines)


def _mean_opt_objective(
    instances: Optional[list[dict[str, Any]]],
    objective: str = "makespan",
) -> Optional[float]:
    if not instances:
        return None
    ubs: list[float] = []
    for inst in instances:
        if objective == "tardiness":
            ub = inst.get("tardiness_opt")
            if ub is None:
                ub = inst.get("tardiness_upper_bound")
        else:
            ub = inst.get("upper_bound") or inst.get("makespan")
        if ub is not None:
            ubs.append(float(ub))
    if len(ubs) != len(instances) or not ubs:
        return None
    return sum(ubs) / len(ubs)


def build_minimal_feedback(
    scorer: Optional[Scorer],
    train_sim: SimulationResult,
    val_sim: Optional[SimulationResult],
    train_instances: list[dict[str, Any]],
    val_instances: Optional[list[dict[str, Any]]] = None,
    use_due_dates: Optional[bool] = None,
    standalone_expert_gaps: Optional[dict[str, float]] = None,
    include_expert_diagnostics: bool = True,
    objective: str = "makespan",
) -> MinimalFeedback:
    """Build fast, zero-CP-SAT global + per-size + standalone-expert diagnostics."""
    with_due = _resolve_use_due_dates(scorer, use_due_dates)
    eff_val_sim = val_sim if val_sim is not None else train_sim
    eff_val_insts = val_instances if val_instances else train_instances
    is_tard = objective == "tardiness"

    tr_opt = _mean_opt_objective(train_instances, objective=objective)
    va_opt = _mean_opt_objective(eff_val_insts, objective=objective)

    # Per-size train gap & metric diff breakdown.
    per_size_train_gaps: dict[str, float] = {}
    per_size_train_diffs: dict[str, float] = {}
    if include_expert_diagnostics:
        by_size_gaps: dict[tuple[int, int], list[float]] = {}
        by_size_diffs: dict[tuple[int, int], list[float]] = {}
        for idx, inst in enumerate(train_instances):
            pt = inst.get("processing_times")
            if pt is None:
                continue
            J_i, M_i = int(pt.shape[-2]), int(pt.shape[-1])
            tr_i = train_sim.traces[idx] if idx < len(train_sim.traces) else {}
            if is_tard:
                val_i = float(train_sim.tardinesses[idx]) if idx < len(train_sim.tardinesses) else 0.0
                opt_i = float(inst.get("tardiness_opt") if inst.get("tardiness_opt") is not None else val_i)
                gap_i = float(tr_i.get("tardiness_gap", 0.0)) if isinstance(tr_i, dict) else 0.0
            else:
                val_i = float(train_sim.makespans[idx]) if idx < len(train_sim.makespans) else 0.0
                opt_i = float(inst.get("upper_bound") or inst.get("makespan") or val_i)
                gap_i = (val_i - opt_i) / max(opt_i, 1.0)
            by_size_gaps.setdefault((J_i, M_i), []).append(gap_i)
            by_size_diffs.setdefault((J_i, M_i), []).append(val_i - opt_i)

        sorted_sizes = sorted(by_size_gaps.keys(), key=lambda s: (s[0] * s[1], s[0], s[1]))
        per_size_train_gaps = {
            f"{j}x{m}": sum(by_size_gaps[(j, m)]) / len(by_size_gaps[(j, m)])
            for (j, m) in sorted_sizes
        }
        per_size_train_diffs = {
            f"{j}x{m}": sum(by_size_diffs[(j, m)]) / len(by_size_diffs[(j, m)])
            for (j, m) in sorted_sizes
        }

    if include_expert_diagnostics:
        expert_usage = _compute_all_decision_expert_usage(scorer, train_sim)
        resolved_standalone = (
            dict(standalone_expert_gaps)
            if standalone_expert_gaps is not None
            else compute_standalone_expert_gaps(
                scorer, train_instances, use_due_dates=with_due, objective=objective
            )
        )
    else:
        expert_usage = {}
        resolved_standalone = {}

    tr_gap = float(train_sim.mean_tardiness_gap if is_tard else train_sim.mean_gap)
    tr_val = float(train_sim.mean_tardiness if is_tard else train_sim.mean_makespan)
    va_gap = float(eff_val_sim.mean_tardiness_gap if is_tard else eff_val_sim.mean_gap)
    va_val = float(eff_val_sim.mean_tardiness if is_tard else eff_val_sim.mean_makespan)

    return MinimalFeedback(
        train_gap=tr_gap,
        train_mean_makespan=tr_val,
        train_opt_makespan=tr_opt,
        train_mean_makespan_diff=(tr_val - tr_opt if tr_opt is not None else None),
        val_gap=va_gap,
        val_mean_makespan=va_val,
        val_opt_makespan=va_opt,
        val_mean_makespan_diff=(va_val - va_opt if va_opt is not None else None),
        n_train=len(train_instances),
        n_val=len(eff_val_insts),
        per_size_train_gaps=per_size_train_gaps,
        per_size_train_diffs=per_size_train_diffs,
        expert_usage=expert_usage,
        standalone_expert_gaps=resolved_standalone,
        objective=objective,
    )
