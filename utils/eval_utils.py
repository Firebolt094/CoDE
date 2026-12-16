"""Policy evaluation engine, classic JSSP baselines, dataset resolver, and LaTeX generators."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from torch import Tensor

from models.moe import NamedGatedMoE
from models.policy import BASE_FEATURES, CONTEXT_FEATURES
from scorer import Scorer, resolve_device
from simulator import GTSim
from utils.benchmark import (
    CLASSIC,
    FAMILIES,
    STANDARD_BENCHMARKS,
    group_by_size,
    list_available_datasets,
    load_family,
)
from utils.data import get_instance, load_dataset


# ---------------------------------------------------------------------------
# Classic JSSP Dispatching Rule Baselines (run inside identical GTSim)
# ---------------------------------------------------------------------------

BASELINE_SPECS: dict[str, tuple[str, int, float]] = {
    # key -> (Display Label, column index in F[J,10], sign: +1 maximize, -1 minimize)
    "spt": ("SPT", BASE_FEATURES.index("p"), -1.0),
    "lpt": ("LPT", BASE_FEATURES.index("p"), 1.0),
    "mwkr": ("MWKR", BASE_FEATURES.index("work_left"), 1.0),
    "lwkr": ("LWKR", BASE_FEATURES.index("work_left"), -1.0),
    "mopnr": ("MOPNR", BASE_FEATURES.index("ops_left"), 1.0),
    "fifo": ("FIFO", BASE_FEATURES.index("wait"), 1.0),
}

TARDINESS_BASELINE_LABELS: dict[str, str] = {
    "edd": "EDD",
    "mdd": "MDD",
    "cr": "CR",
    "atc": "ATC",
}


def apply_singer_pinedo_due_dates(
    instances: list[dict[str, Any]],
    tightness: float = 1.5,
) -> list[dict[str, Any]]:
    """Assign Singer & Pinedo (1998) job due dates `d_j = floor(f * sum_m p_{jm})` to instances.

    Returns shallow-copied instance dicts with `due_dates` (`Tensor[J]` int64) and `due_factor`.
    """
    f = float(tightness)
    out: list[dict[str, Any]] = []
    for inst in instances:
        cp = dict(inst)
        pt = cp["processing_times"].float()
        due = torch.floor(f * pt.sum(dim=-1)).to(torch.int64)
        cp["due_dates"] = due
        cp["due_factor"] = f
        out.append(cp)
    return out


class RuleBaselineScorer:
    """Deterministic zero-parameter dispatching rule compatible with `GTSim`."""

    def __init__(self, rule_name: str, device: torch.device) -> None:
        key = rule_name.strip().lower()
        if key not in BASELINE_SPECS:
            raise ValueError(
                f"Unknown baseline {rule_name!r}. Available: {sorted(BASELINE_SPECS)}"
            )
        self.rule_key = key
        self.label, self._col_idx, self._sign = BASELINE_SPECS[key]
        self.device = device
        self.in_features = 8
        self.is_spec_driven = False
        self.use_due_dates = False

    def eval(self) -> RuleBaselineScorer:
        return self

    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        F_t = ctx["F"]
        conflict = ctx["conflict"].bool()
        scores = self._sign * F_t[..., self._col_idx]
        return scores.masked_fill(~conflict, float("-inf"))


class TardinessRuleScorer:
    """Classic due-date / tardiness dispatching rules (`EDD`, `MDD`, `CR`, `ATC`) for `GTSim`."""

    def __init__(self, rule_name: str, device: torch.device, atc_k: float = 2.0) -> None:
        key = rule_name.strip().lower()
        if key not in TARDINESS_BASELINE_LABELS:
            raise ValueError(
                f"Unknown tardiness baseline {rule_name!r}. Available: {sorted(TARDINESS_BASELINE_LABELS)}"
            )
        self.rule_key = key
        self.label = TARDINESS_BASELINE_LABELS[key]
        self.device = device
        self.atc_k = float(atc_k)
        self.in_features = 10
        self.is_spec_driven = False
        self.use_due_dates = True

    def eval(self) -> TardinessRuleScorer:
        return self

    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        conflict = ctx["conflict"].bool()
        due = ctx.get("due")
        if due is None:
            raise ValueError(f"TardinessRuleScorer({self.label}) requires `due_dates` in GTSim instances")
        due_f = due.float()
        est = ctx["est"].float()
        work_left = ctx["work_left"].float()
        p = ctx["p"].float().clamp_min(1e-6)

        if self.rule_key == "edd":
            # Earliest Due Date: smaller due_date -> higher priority.
            scores = -due_f
        elif self.rule_key == "mdd":
            # Modified Due Date (Baker & Bertrand 1982): min max(d_j, est_j + work_left_j).
            scores = -torch.maximum(due_f, est + work_left)
        elif self.rule_key == "cr":
            # Critical Ratio: min (d_j - est_j) / work_left_j.
            scores = -(due_f - est) / work_left.clamp_min(1.0)
        else:  # "atc"
            # Apparent Tardiness Cost (Vepsalainen & Morton 1987):
            # I_j = (1 / p_j) * exp(-max(0, d_j - est_j - work_left_j) / (K * p_bar)).
            mu = ctx["mu"].float()[:, None].clamp_min(1e-6)
            slack_pos = (due_f - est - work_left).clamp_min(0.0)
            scores = (1.0 / p) * torch.exp(-slack_pos / (self.atc_k * mu))

        return scores.masked_fill(~conflict, float("-inf"))


def build_baseline_scorer(
    rule_name: str,
    device: str | torch.device = "cpu",
    atc_k: float = 2.0,
) -> RuleBaselineScorer | TardinessRuleScorer:
    key = rule_name.strip().lower()
    dev = resolve_device(device)
    if key in TARDINESS_BASELINE_LABELS:
        return TardinessRuleScorer(key, dev, atc_k=atc_k)
    return RuleBaselineScorer(key, dev)


# ---------------------------------------------------------------------------
# Policy Loading
# ---------------------------------------------------------------------------


@dataclass
class LoadedPolicy:
    """Resolved policy ready for evaluation, plus metadata and default results dir."""

    label: str
    scorer: Scorer
    source_path: Path
    result_dir: Path
    use_due_dates: bool
    spec: Optional[dict[str, Any]] = None


def load_policy_for_eval(
    policy_path: str | Path,
    device: str | torch.device = "auto",
    label: Optional[str] = None,
    use_due_dates: Optional[bool] = None,
) -> LoadedPolicy:
    """Load a trained policy from a run directory, MoE `.json` spec, or `.pt` Scorer checkpoint."""
    p = Path(policy_path)
    if not p.exists():
        raise FileNotFoundError(f"Policy path not found: {p}")

    resolved_dev = resolve_device(device)
    summary_meta: dict[str, Any] = {}

    if p.is_dir():
        result_dir = p
        summary_file = p / "summary.json"
        if summary_file.is_file():
            summary_meta = json.loads(summary_file.read_text(encoding="utf-8"))
        # Prefer MoE JSON spec, else best_*_scorer.pt, else any .json / .pt.
        spec_cand = p / "best_moe_spec.json"
        pt_cands = sorted(p.glob("best_*_scorer.pt"))
        if spec_cand.is_file():
            target_file = spec_cand
        elif pt_cands:
            target_file = pt_cands[0]
        else:
            raise FileNotFoundError(
                f"No 'best_moe_spec.json' or 'best_*_scorer.pt' found inside directory: {p}"
            )
    else:
        target_file = p
        result_dir = p.parent
        summary_file = result_dir / "summary.json"
        if summary_file.is_file():
            summary_meta = json.loads(summary_file.read_text(encoding="utf-8"))

    # Infer `use_due_dates` if not explicitly overridden.
    inferred_due = (
        bool(use_due_dates)
        if use_due_dates is not None
        else bool(summary_meta.get("use_due_dates", False))
    )

    if target_file.suffix.lower() == ".json":
        spec = json.loads(target_file.read_text(encoding="utf-8"))
        # Allow loading either raw spec or wrapped {"spec": {...}}.
        if "spec" in spec and isinstance(spec["spec"], dict) and "units" not in spec:
            spec = spec["spec"]
        scorer = Scorer(
            model_type="moe",
            spec=spec,
            use_due_dates=inferred_due,
            device=resolved_dev,
        )
        default_label = label or result_dir.name or target_file.stem
        return LoadedPolicy(
            label=default_label,
            scorer=scorer,
            source_path=target_file,
            result_dir=result_dir,
            use_due_dates=inferred_due,
            spec=scorer.model.to_spec(),
        )

    if target_file.suffix.lower() == ".pt":
        scorer = Scorer.load(target_file, device=resolved_dev)
        actual_due = bool(use_due_dates) if use_due_dates is not None else scorer.use_due_dates
        spec = scorer.model.to_spec() if scorer.is_spec_driven else None
        default_label = label or result_dir.name or target_file.stem
        return LoadedPolicy(
            label=default_label,
            scorer=scorer,
            source_path=target_file,
            result_dir=result_dir,
            use_due_dates=actual_due,
            spec=spec,
        )

    raise ValueError(f"Unsupported policy file type: {target_file} (expected directory, .json, or .pt)")


# ---------------------------------------------------------------------------
# Dataset Resolution
# ---------------------------------------------------------------------------


def _load_synthetic_split(split_dir: Path, verify_hashes: bool = True) -> list[dict[str, Any]]:
    data, records, _ = load_dataset(split_dir, verify=verify_hashes)
    instances: list[dict[str, Any]] = []
    for i in range(len(records)):
        inst = get_instance(data, records, i)
        if "upper_bound" not in inst or inst["upper_bound"] is None:
            inst["upper_bound"] = inst.get("makespan")
        if "lower_bound" not in inst or inst["lower_bound"] is None:
            inst["lower_bound"] = inst["upper_bound"]
        if "closed" not in inst:
            inst["closed"] = inst["upper_bound"] == inst["lower_bound"]
        instances.append(inst)
    return instances


def resolve_datasets(
    dataset_args: list[str],
    data_root: str | Path = "./data",
    max_ops: Optional[int] = None,
    include_large: bool = False,
    verify_hashes: bool = True,
) -> dict[str, list[dict[str, Any]]]:
    """Resolve CLI dataset tokens (single, list, presets, size-filtered, or paths) into instances."""
    root = Path(data_root)
    avail = list_available_datasets(root)
    val_splits = [s for s in avail["synthetic"] if "_val_" in s]

    expanded: list[str] = []
    for tok in dataset_args:
        low = tok.strip().lower()
        if low == "all":
            expanded.extend(val_splits)
            expanded.extend([f for f in STANDARD_BENCHMARKS if f in avail["benchmarks"]])
            if include_large and "tai" in avail["large_benchmarks"]:
                expanded.append("tai")
        elif low == "classic":
            expanded.extend([f for f in CLASSIC if f in avail["benchmarks"]])
        elif low == "benchmarks":
            expanded.extend([f for f in STANDARD_BENCHMARKS if f in avail["benchmarks"]])
            if include_large and "tai" in avail["large_benchmarks"]:
                expanded.append("tai")
        elif low == "synthetic":
            expanded.extend(val_splits)
        elif low == "synthetic_all":
            expanded.extend(avail["synthetic"])
        else:
            expanded.append(tok.strip())

    # Deduplicate preserving order.
    deduped: list[str] = []
    seen: set[str] = set()
    for item in expanded:
        if item not in seen:
            seen.add(item)
            deduped.append(item)

    resolved: dict[str, list[dict[str, Any]]] = {}
    for item in deduped:
        candidate_path = Path(item)
        if candidate_path.is_dir() and (candidate_path / "instances.pt").is_file():
            ds_name = candidate_path.name
            instances = _load_synthetic_split(candidate_path, verify_hashes=verify_hashes)
        elif (root / item).is_dir() and (root / item / "instances.pt").is_file():
            ds_name = item
            instances = _load_synthetic_split(root / item, verify_hashes=verify_hashes)
        elif item.lower() in FAMILIES:
            ds_name = item.lower()
            instances = load_family(ds_name, root=root)
        elif "_" in item and item.split("_", 1)[0].lower() in FAMILIES:
            fam, size_filter = item.split("_", 1)
            fam = fam.lower()
            all_fam = load_family(fam, root=root)
            by_size = group_by_size(all_fam)
            if size_filter not in by_size:
                raise KeyError(
                    f"Size {size_filter!r} not found in family {fam!r}. Available sizes: {sorted(by_size)}"
                )
            ds_name = f"{fam}_{size_filter}"
            instances = by_size[size_filter]
        else:
            raise ValueError(
                f"Unknown dataset {item!r}. Available synthetic={avail['synthetic']}, "
                f"benchmarks={avail['benchmarks']}, large={avail['large_benchmarks']}, "
                "or presets: all, classic, benchmarks, synthetic."
            )

        if max_ops is not None:
            instances = [
                inst
                for inst in instances
                if int(inst["processing_times"].shape[-2] * inst["processing_times"].shape[-1])
                <= int(max_ops)
            ]
        if instances:
            resolved[ds_name] = instances

    return resolved


# ---------------------------------------------------------------------------
# Size-Batched Evaluation Engine
# ---------------------------------------------------------------------------


@dataclass
class InstanceEvalRow:
    dataset: str
    method: str
    instance: str
    J: int
    M: int
    ops: int
    makespan: float
    upper_bound: float
    lower_bound: float
    makespan_diff: float
    closed: bool
    gap_ub: float
    gap_lb: float
    is_bks: bool
    runtime_ms: float


@dataclass
class DatasetEvalSummary:
    dataset: str
    method: str
    n_instances: int
    sizes: list[str]
    mean_makespan: float
    mean_bks: float
    mean_makespan_diff: float
    std_makespan_diff: float
    median_makespan_diff: float
    max_makespan_diff: float
    mean_gap_ub: float
    std_gap_ub: float
    median_gap_ub: float
    max_gap_ub: float
    mean_gap_lb: float
    n_bks_hits: int
    pct_bks_hits: float
    mean_runtime_ms: float
    expert_usage: dict[str, float] = field(default_factory=dict)
    rows: list[InstanceEvalRow] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("rows", None)
        return d


def evaluate_scorer_on_dataset(
    scorer: Any,
    method_label: str,
    dataset_name: str,
    instances: list[dict[str, Any]],
    device: str | torch.device = "cpu",
    use_due_dates: bool = False,
) -> tuple[DatasetEvalSummary, Optional[np.ndarray]]:
    """Evaluate any `Scorer` or `RuleBaselineScorer` on a dataset (batched per `(J, M)` shape).

    Returns `(DatasetEvalSummary, observed_C_array_or_None)` where `observed_C_array`
    collects decision-step context vectors `[N_dec, 5]` when `scorer` is a `NamedGatedMoE`.
    """
    dev = resolve_device(device)
    sim = GTSim(scorer=scorer, device=dev)
    is_moe = bool(getattr(scorer, "is_spec_driven", False) and isinstance(getattr(scorer, "model", None), NamedGatedMoE))

    size_groups = group_by_size(instances)
    sorted_sizes = sorted(
        size_groups.keys(),
        key=lambda s: (int(s.split("x")[0]) * int(s.split("x")[1]), int(s.split("x")[0])),
    )

    rows: list[InstanceEvalRow] = []
    ctx_batches: list[Tensor] = []

    for sz in sorted_sizes:
        group = size_groups[sz]
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        sim_res = sim.run_batch(group, record=is_moe, include_due_dates=use_due_dates)
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        per_inst_ms = elapsed_ms / max(len(group), 1)

        for idx, inst in enumerate(group):
            J, M = int(inst["processing_times"].shape[-2]), int(inst["processing_times"].shape[-1])
            cmax = float(sim_res.makespans[idx])
            ub = float(inst.get("upper_bound") or inst.get("makespan") or cmax)
            lb = float(inst.get("lower_bound") or ub)
            closed = bool(inst.get("closed", abs(ub - lb) < 1e-9))
            gap_ub = (cmax - ub) / max(ub, 1.0)
            gap_lb = (cmax - lb) / max(lb, 1.0)
            makespan_diff = cmax - ub
            rows.append(
                InstanceEvalRow(
                    dataset=dataset_name,
                    method=method_label,
                    instance=str(inst.get("name", f"{dataset_name}_{idx}")),
                    J=J,
                    M=M,
                    ops=J * M,
                    makespan=cmax,
                    upper_bound=ub,
                    lower_bound=lb,
                    makespan_diff=makespan_diff,
                    closed=closed,
                    gap_ub=gap_ub,
                    gap_lb=gap_lb,
                    is_bks=cmax <= ub + 1e-6,
                    runtime_ms=per_inst_ms,
                )
            )

        if is_moe and sim_res.traces:
            step_logs = sim_res.traces[0].get("step_logs") or []
            for entry in step_logs:
                C_t = entry.get("C")
                conflict = entry.get("conflict")
                if C_t is None or conflict is None:
                    continue
                dec_mask = conflict.bool().sum(dim=-1) > 1
                if dec_mask.any():
                    ctx_batches.append(C_t[dec_mask].float().cpu())

    expert_usage: dict[str, float] = {}
    observed_C: Optional[np.ndarray] = None
    if is_moe and ctx_batches:
        all_C = torch.cat(ctx_batches, dim=0)
        observed_C = all_C.numpy()
        with torch.no_grad():
            pi = scorer.model.gate(all_C.to(dev)).detach().cpu().float()
        mean_pi = pi.mean(dim=0)
        expert_usage = {
            ename: float(mean_pi[k].item())
            for k, ename in enumerate(scorer.model.expert_names)
        }

    gaps_ub = np.asarray([r.gap_ub for r in rows], dtype=float)
    gaps_lb = np.asarray([r.gap_lb for r in rows], dtype=float)
    cmaxs = np.asarray([r.makespan for r in rows], dtype=float)
    bks_arr = np.asarray([r.upper_bound for r in rows], dtype=float)
    diffs = np.asarray([r.makespan_diff for r in rows], dtype=float)
    n_hits = sum(1 for r in rows if r.is_bks)

    summary = DatasetEvalSummary(
        dataset=dataset_name,
        method=method_label,
        n_instances=len(rows),
        sizes=sorted_sizes,
        mean_makespan=float(cmaxs.mean()) if len(rows) else 0.0,
        mean_bks=float(bks_arr.mean()) if len(rows) else 0.0,
        mean_makespan_diff=float(diffs.mean()) if len(rows) else 0.0,
        std_makespan_diff=float(diffs.std(ddof=0)) if len(rows) else 0.0,
        median_makespan_diff=float(np.median(diffs)) if len(rows) else 0.0,
        max_makespan_diff=float(diffs.max()) if len(rows) else 0.0,
        mean_gap_ub=float(gaps_ub.mean()) if len(rows) else 0.0,
        std_gap_ub=float(gaps_ub.std(ddof=0)) if len(rows) else 0.0,
        median_gap_ub=float(np.median(gaps_ub)) if len(rows) else 0.0,
        max_gap_ub=float(gaps_ub.max()) if len(rows) else 0.0,
        mean_gap_lb=float(gaps_lb.mean()) if len(rows) else 0.0,
        n_bks_hits=n_hits,
        pct_bks_hits=(n_hits / len(rows)) if rows else 0.0,
        mean_runtime_ms=float(np.mean([r.runtime_ms for r in rows])) if rows else 0.0,
        expert_usage=expert_usage,
        rows=rows,
    )
    return summary, observed_C


# ---------------------------------------------------------------------------
# LaTeX (IEEEtran / booktabs) & CSV / Markdown Export
# ---------------------------------------------------------------------------


def _tex_escape(text: str) -> str:
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
    )


def _format_sizes_compact(sizes: list[str]) -> str:
    if not sizes:
        return "--"
    if len(sizes) == 1:
        return sizes[0].replace("x", r"$\times$")
    first = sizes[0].replace("x", r"$\times$")
    last = sizes[-1].replace("x", r"$\times$")
    return f"{first}--{last}"


def write_eval_csv(all_rows: list[InstanceEvalRow], out_path: Path) -> Path:
    """Write flat per-instance CSV across all datasets and evaluated methods."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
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
        "gap_ub_pct",
        "gap_lb_pct",
        "is_bks",
        "runtime_ms",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in all_rows:
            writer.writerow(
                {
                    "dataset": r.dataset,
                    "method": r.method,
                    "instance": r.instance,
                    "J": r.J,
                    "M": r.M,
                    "ops": r.ops,
                    "makespan": f"{r.makespan:.1f}",
                    "upper_bound": f"{r.upper_bound:.1f}",
                    "lower_bound": f"{r.lower_bound:.1f}",
                    "makespan_diff": f"{r.makespan_diff:.1f}",
                    "closed": r.closed,
                    "gap_ub_pct": f"{r.gap_ub * 100.0:.4f}",
                    "gap_lb_pct": f"{r.gap_lb * 100.0:.4f}",
                    "is_bks": r.is_bks,
                    "runtime_ms": f"{r.runtime_ms:.3f}",
                }
            )
    return out_path


def write_benchmark_summary_tex(
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write an IEEEtran/ICASSP `booktabs` table comparing all methods across datasets."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "lcc" + "r" * len(method_order) + "rr"
    method_headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r" (\%)}" if m == primary_method else _tex_escape(m) + r" (\%)")
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean optimality gap (\%) relative to optimal / best-known makespan ($C^*$) across JSSP benchmarks. Best heuristic per row in \textbf{bold}.}",
        r"\label{tab:benchmark_summary}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Dataset & $N$ & Size & {method_headers} & BKS Hit & Time (ms) \\\\",
        r"\midrule",
    ]

    overall_gaps: dict[str, list[float]] = {m: [] for m in method_order}
    overall_hits = 0
    overall_n = 0
    overall_times: list[float] = []

    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[primary_method]
        best_gap = min(m_map[m].mean_gap_ub for m in method_order if m in m_map)

        cells: list[str] = []
        for m in method_order:
            if m not in m_map:
                cells.append("--")
                continue
            s = m_map[m]
            overall_gaps[m].extend(r.gap_ub for r in s.rows)
            val_str = f"{s.mean_gap_ub * 100.0:.2f}"
            if abs(s.mean_gap_ub - best_gap) <= 1e-9:
                val_str = rf"\textbf{{{val_str}}}"
            cells.append(val_str)

        overall_hits += ref.n_bks_hits
        overall_n += ref.n_instances
        overall_times.extend(r.runtime_ms for r in ref.rows)

        hit_str = f"{ref.n_bks_hits}/{ref.n_instances}"
        lines.append(
            f"{_tex_escape(ds_name)} & {ref.n_instances} & {_format_sizes_compact(ref.sizes)} & "
            f"{' & '.join(cells)} & {hit_str} & {ref.mean_runtime_ms:.2f} \\\\"
        )

    # Weighted overall average across all evaluated instances.
    lines.append(r"\midrule")
    ov_means = {m: (float(np.mean(g)) if g else float("inf")) for m, g in overall_gaps.items()}
    best_ov = min(ov_means.values()) if ov_means else float("inf")
    ov_cells: list[str] = []
    for m in method_order:
        if not overall_gaps[m]:
            ov_cells.append("--")
            continue
        v = f"{ov_means[m] * 100.0:.2f}"
        if abs(ov_means[m] - best_ov) <= 1e-9:
            v = rf"\textbf{{{v}}}"
        ov_cells.append(v)
    mean_t = float(np.mean(overall_times)) if overall_times else 0.0
    lines.append(
        rf"\textbf{{Overall}} & {overall_n} & -- & {' & '.join(ov_cells)} & "
        f"{overall_hits}/{overall_n} & {mean_t:.2f} \\\\"
    )

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_benchmark_makespan_diff_tex(
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write an IEEEtran/ICASSP `booktabs` table of mean absolute makespan difference (C_max - C*)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "lcc" + "r" * len(method_order)
    method_headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r"}" if m == primary_method else _tex_escape(m))
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean absolute makespan difference from optimal / best-known ($\overline{C_{\max} - C^*}$) across JSSP benchmarks. Best heuristic per row in \textbf{bold}.}",
        r"\label{tab:benchmark_makespan_diff}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Dataset & $N$ & Size & {method_headers} \\\\",
        r"\midrule",
    ]

    overall_diffs: dict[str, list[float]] = {m: [] for m in method_order}
    overall_n = 0

    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[primary_method]
        best_diff = min(m_map[m].mean_makespan_diff for m in method_order if m in m_map)

        cells: list[str] = []
        for m in method_order:
            if m not in m_map:
                cells.append("--")
                continue
            s = m_map[m]
            overall_diffs[m].extend(r.makespan_diff for r in s.rows)
            val_str = f"{s.mean_makespan_diff:.1f}"
            if abs(s.mean_makespan_diff - best_diff) <= 1e-9:
                val_str = rf"\textbf{{{val_str}}}"
            cells.append(val_str)

        overall_n += ref.n_instances
        lines.append(
            f"{_tex_escape(ds_name)} & {ref.n_instances} & {_format_sizes_compact(ref.sizes)} & "
            f"{' & '.join(cells)} \\\\"
        )

    lines.append(r"\midrule")
    ov_means = {m: (float(np.mean(d)) if d else float("inf")) for m, d in overall_diffs.items()}
    best_ov = min(ov_means.values()) if ov_means else float("inf")
    ov_cells: list[str] = []
    for m in method_order:
        if not overall_diffs[m]:
            ov_cells.append("--")
            continue
        v = f"{ov_means[m]:.1f}"
        if abs(ov_means[m] - best_ov) <= 1e-9:
            v = rf"\textbf{{{v}}}"
        ov_cells.append(v)
    lines.append(rf"\textbf{{Overall}} & {overall_n} & -- & {' & '.join(ov_cells)} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_size_generalization_tex(
    all_rows: list[InstanceEvalRow],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write a size-stratified (`J x M`) zero-shot generalization LaTeX table."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    by_size: dict[tuple[int, int], dict[str, list[float]]] = {}
    for r in all_rows:
        by_size.setdefault((r.J, r.M), {}).setdefault(r.method, []).append(r.gap_ub)

    sorted_keys = sorted(by_size.keys(), key=lambda jm: (jm[0] * jm[1], jm[0], jm[1]))
    col_spec = "lcr" + "r" * len(method_order)
    headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r" (\%)}" if m == primary_method else _tex_escape(m) + r" (\%)")
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Zero-shot size generalization across problem scales ($J \times M$): mean optimality gap (\%) relative to $C^*$.}",
        r"\label{tab:size_generalization}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Scale ($J \\times M$) & Ops & $N$ & {headers} \\\\",
        r"\midrule",
    ]

    for J, M in sorted_keys:
        m_map = by_size[(J, M)]
        n_inst = len(m_map.get(primary_method, []))
        means = {m: float(np.mean(m_map[m])) for m in method_order if m in m_map}
        best_g = min(means.values()) if means else float("inf")
        cells = []
        for m in method_order:
            if m not in means:
                cells.append("--")
                continue
            val = f"{means[m] * 100.0:.2f}"
            if abs(means[m] - best_g) <= 1e-9:
                val = rf"\textbf{{{val}}}"
            cells.append(val)
        lines.append(f"${J} \\times {M}$ & {J * M} & {n_inst} & {' & '.join(cells)} \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_benchmark_makespan_diff_tex(
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write an IEEEtran/ICASSP `booktabs` table of mean absolute makespan difference (C_max - C*)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "lcc" + "r" * len(method_order)
    method_headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r"}" if m == primary_method else _tex_escape(m))
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean absolute makespan difference from optimal / best-known ($\overline{C_{\max} - C^*}$) across JSSP benchmarks. Best heuristic per row in \textbf{bold}.}",
        r"\label{tab:benchmark_makespan_diff}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Dataset & $N$ & Size & {method_headers} \\\\",
        r"\midrule",
    ]

    overall_diffs: dict[str, list[float]] = {m: [] for m in method_order}
    overall_n = 0

    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[primary_method]
        best_diff = min(m_map[m].mean_makespan_diff for m in method_order if m in m_map)

        cells: list[str] = []
        for m in method_order:
            if m not in m_map:
                cells.append("--")
                continue
            s = m_map[m]
            overall_diffs[m].extend(r.makespan_diff for r in s.rows)
            val_str = f"{s.mean_makespan_diff:.1f}"
            if abs(s.mean_makespan_diff - best_diff) <= 1e-9:
                val_str = rf"\textbf{{{val_str}}}"
            cells.append(val_str)

        overall_n += ref.n_instances
        lines.append(
            f"{_tex_escape(ds_name)} & {ref.n_instances} & {_format_sizes_compact(ref.sizes)} & "
            f"{' & '.join(cells)} \\\\"
        )

    lines.append(r"\midrule")
    ov_means = {m: (float(np.mean(d)) if d else float("inf")) for m, d in overall_diffs.items()}
    best_ov = min(ov_means.values()) if ov_means else float("inf")
    ov_cells: list[str] = []
    for m in method_order:
        if not overall_diffs[m]:
            ov_cells.append("--")
            continue
        v = f"{ov_means[m]:.1f}"
        if abs(ov_means[m] - best_ov) <= 1e-9:
            v = rf"\textbf{{{v}}}"
        ov_cells.append(v)
    lines.append(rf"\textbf{{Overall}} & {overall_n} & -- & {' & '.join(ov_cells)} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_policy_spec_tex(spec: dict[str, Any], out_path: Path) -> Path:
    """Render a compact, readable LaTeX table summarizing a synthesized `NamedGatedMoE` spec."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Synthesized \texttt{NamedGatedMoE} dispatching policy structure (units, experts, gate, and formal claims).}",
        r"\label{tab:policy_spec}",
        r"\resizebox{\columnwidth}{!}{%",
        r"\begin{tabular}{lll}",
        r"\toprule",
        r"Component & Name & Definition \\",
        r"\midrule",
    ]

    for u in spec.get("units", []):
        uname = _tex_escape(u["name"])
        kind = u.get("kind", "relu")
        if kind == "and":
            defn = r"$\min(" + ", ".join(r"\texttt{" + _tex_escape(i) + "}" for i in u.get("inputs", [])) + r")$"
        else:
            terms = [f"{v:+.2g}\\,\\texttt{{{_tex_escape(f)}}}" for f, v in u.get("w", {}).items()]
            b = float(u.get("b", 0.0))
            if abs(b) > 1e-9 or not terms:
                terms.append(f"{b:+.2g}")
            inner = " ".join(terms).lstrip("+")
            defn = (r"$\mathrm{ReLU}(" + inner + r")$") if kind == "relu" else (r"$" + inner + r"$")
        lines.append(f"Unit ({kind}) & \\texttt{{{uname}}} & {defn} \\\\")

    lines.append(r"\midrule")
    for e in spec.get("experts", []):
        ename = _tex_escape(e["name"])
        terms = [f"{v:+.2g}\\,\\texttt{{{_tex_escape(u)}}}" for u, v in e.get("a", {}).items()]
        defn = r"$" + (" ".join(terms).lstrip("+") if terms else "0") + r"$"
        lines.append(f"Expert & \\texttt{{{ename}}} & {defn} \\\\")

    lines.append(r"\midrule")
    for ename, g in spec.get("gate", {}).items():
        en = _tex_escape(ename)
        terms = [f"{v:+.2g}\\,\\texttt{{{_tex_escape(f)}}}" for f, v in g.get("w", {}).items()]
        b = float(g.get("b", 0.0))
        if abs(b) > 1e-9 or not terms:
            terms.append(f"{b:+.2g}")
        defn = r"$" + " ".join(terms).lstrip("+") + r"$"
        lines.append(f"Gate & \\texttt{{{en}}} & {defn} \\\\")

    claims = spec.get("claims", [])
    if claims:
        lines.append(r"\midrule")
        for cl in claims:
            cid = _tex_escape(cl.get("id", ""))
            ctype = cl.get("type", "")
            if ctype == "monotone":
                desc = f"monotone {cl.get('direction')} in \\texttt{{{_tex_escape(cl.get('feature', ''))}}} ({_tex_escape(cl.get('scope', 'score'))})"
            elif ctype == "gate_region":
                desc = f"\\texttt{{{_tex_escape(cl.get('expert', ''))}}} ({cl.get('mode', 'if')}): \\texttt{{{_tex_escape(cl.get('when', ''))}}}"
            else:
                desc = f"prefers {cl.get('then', 'a')}: \\texttt{{{_tex_escape(cl.get('if', ''))}}}"
            lines.append(f"Claim & \\texttt{{{cid}}} & {desc} \\\\")

    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table}",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_benchmark_makespan_diff_tex(
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write an IEEEtran/ICASSP `booktabs` table of mean absolute makespan difference (C_max - C*)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "lcc" + "r" * len(method_order)
    method_headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r"}" if m == primary_method else _tex_escape(m))
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean absolute makespan difference from optimal / best-known ($\overline{C_{\max} - C^*}$) across JSSP benchmarks. Best heuristic per row in \textbf{bold}.}",
        r"\label{tab:benchmark_makespan_diff}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Dataset & $N$ & Size & {method_headers} \\\\",
        r"\midrule",
    ]

    overall_diffs: dict[str, list[float]] = {m: [] for m in method_order}
    overall_n = 0

    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[primary_method]
        best_diff = min(m_map[m].mean_makespan_diff for m in method_order if m in m_map)

        cells: list[str] = []
        for m in method_order:
            if m not in m_map:
                cells.append("--")
                continue
            s = m_map[m]
            overall_diffs[m].extend(r.makespan_diff for r in s.rows)
            val_str = f"{s.mean_makespan_diff:.1f}"
            if abs(s.mean_makespan_diff - best_diff) <= 1e-9:
                val_str = rf"\textbf{{{val_str}}}"
            cells.append(val_str)

        overall_n += ref.n_instances
        lines.append(
            f"{_tex_escape(ds_name)} & {ref.n_instances} & {_format_sizes_compact(ref.sizes)} & "
            f"{' & '.join(cells)} \\\\"
        )

    lines.append(r"\midrule")
    ov_means = {m: (float(np.mean(d)) if d else float("inf")) for m, d in overall_diffs.items()}
    best_ov = min(ov_means.values()) if ov_means else float("inf")
    ov_cells: list[str] = []
    for m in method_order:
        if not overall_diffs[m]:
            ov_cells.append("--")
            continue
        v = f"{ov_means[m]:.1f}"
        if abs(ov_means[m] - best_ov) <= 1e-9:
            v = rf"\textbf{{{v}}}"
        ov_cells.append(v)
    lines.append(rf"\textbf{{Overall}} & {overall_n} & -- & {' & '.join(ov_cells)} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_eval_markdown(
    policy: LoadedPolicy,
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    table_paths: list[Path],
    plot_paths: list[Path],
    out_path: Path,
) -> Path:
    """Write a concise Markdown report with summary metrics and ready-to-paste LaTeX snippets."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Evaluation Report: `{policy.label}`",
        "",
        f"- **Source policy**: `{policy.source_path}`",
        f"- **Architecture**: `{policy.scorer.model_type}` ({policy.scorer.num_parameters} params, `use_due_dates={policy.use_due_dates}`)",
        f"- **Datasets evaluated**: {', '.join(summaries_by_ds.keys())}",
        "",
        "## Benchmark Summary (Mean Optimality Gap % vs. BKS / Optimal $C^*$)",
        "",
    ]

    header = "| Dataset | N | Sizes | " + " | ".join(f"{m} (%)" for m in method_order) + " | BKS Hit | Avg ms |"
    sep = "|---|---:|---|" + "|".join("---:" for _ in method_order) + "|---:|---:|"
    lines.extend([header, sep])

    all_gaps: dict[str, list[float]] = {m: [] for m in method_order}
    total_n = 0
    total_hits = 0
    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[policy.label]
        total_n += ref.n_instances
        total_hits += ref.n_bks_hits
        vals = []
        for m in method_order:
            if m in m_map:
                all_gaps[m].extend(r.gap_ub for r in m_map[m].rows)
                vals.append(f"{m_map[m].mean_gap_ub * 100.0:.2f}%")
            else:
                vals.append("--")
        sz_txt = ref.sizes[0] if len(ref.sizes) == 1 else f"{ref.sizes[0]}..{ref.sizes[-1]}"
        lines.append(
            f"| {ds_name} | {ref.n_instances} | {sz_txt} | "
            + " | ".join(vals)
            + f" | {ref.n_bks_hits}/{ref.n_instances} | {ref.mean_runtime_ms:.2f} |"
        )

    ov_vals = [f"{np.mean(all_gaps[m]) * 100.0:.2f}%" if all_gaps[m] else "--" for m in method_order]
    lines.append(
        f"| **Overall** | **{total_n}** | -- | "
        + " | ".join(f"**{v}**" for v in ov_vals)
        + f" | **{total_hits}/{total_n}** | -- |"
    )

    lines.extend(
        [
            "",
            "## Mean Absolute Makespan Difference from Optimal / BKS ($\\overline{C_{\\max} - C^*}$)",
            "",
            "| Dataset | N | Sizes | " + " | ".join(f"{m} (ΔC)" for m in method_order) + " |",
            "|---|---:|---|" + "|".join("---:" for _ in method_order) + "|",
        ]
    )
    all_diffs: dict[str, list[float]] = {m: [] for m in method_order}
    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[policy.label]
        d_vals = []
        for m in method_order:
            if m in m_map:
                all_diffs[m].extend(r.makespan_diff for r in m_map[m].rows)
                d_vals.append(f"+{m_map[m].mean_makespan_diff:.1f}")
            else:
                d_vals.append("--")
        sz_txt = ref.sizes[0] if len(ref.sizes) == 1 else f"{ref.sizes[0]}..{ref.sizes[-1]}"
        lines.append(f"| {ds_name} | {ref.n_instances} | {sz_txt} | " + " | ".join(d_vals) + " |")
    ov_dvals = [f"+{np.mean(all_diffs[m]):.1f}" if all_diffs[m] else "--" for m in method_order]
    lines.append(f"| **Overall** | **{total_n}** | -- | " + " | ".join(f"**{v}**" for v in ov_dvals) + " |")

    lines.extend(["", "## Ready-to-Paste LaTeX Snippets (ICASSP / IEEEtran)", "", "```latex"])
    for tp in table_paths:
        lines.append(f"\\input{{{tp.parent.name}/{tp.name}}}")
    lines.append("")
    for pp in plot_paths:
        if pp.suffix == ".pdf":
            lines.append(
                f"\\includegraphics[width=\\columnwidth]{{{pp.parent.name}/{pp.name}}}"
            )
    lines.append("```")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def write_benchmark_makespan_diff_tex(
    summaries_by_ds: dict[str, dict[str, DatasetEvalSummary]],
    method_order: list[str],
    primary_method: str,
    out_path: Path,
) -> Path:
    """Write an IEEEtran/ICASSP `booktabs` table of mean absolute makespan difference (C_max - C*)."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    col_spec = "lcc" + "r" * len(method_order)
    method_headers = " & ".join(
        (r"\textbf{" + _tex_escape(m) + r"}" if m == primary_method else _tex_escape(m))
        for m in method_order
    )

    lines = [
        r"% Auto-generated by CEGIS-Dispatch evaluate.py (requires \usepackage{booktabs})",
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Mean absolute makespan difference from optimal / best-known ($\overline{C_{\max} - C^*}$) across JSSP benchmarks. Best heuristic per row in \textbf{bold}.}",
        r"\label{tab:benchmark_makespan_diff}",
        r"\resizebox{\columnwidth}{!}{%",
        f"\\begin{{tabular}}{{{col_spec}}}",
        r"\toprule",
        f"Dataset & $N$ & Size & {method_headers} \\\\",
        r"\midrule",
    ]

    overall_diffs: dict[str, list[float]] = {m: [] for m in method_order}
    overall_n = 0

    for ds_name, m_map in summaries_by_ds.items():
        ref = m_map[primary_method]
        best_diff = min(m_map[m].mean_makespan_diff for m in method_order if m in m_map)

        cells: list[str] = []
        for m in method_order:
            if m not in m_map:
                cells.append("--")
                continue
            s = m_map[m]
            overall_diffs[m].extend(r.makespan_diff for r in s.rows)
            val_str = f"{s.mean_makespan_diff:.1f}"
            if abs(s.mean_makespan_diff - best_diff) <= 1e-9:
                val_str = rf"\textbf{{{val_str}}}"
            cells.append(val_str)

        overall_n += ref.n_instances
        lines.append(
            f"{_tex_escape(ds_name)} & {ref.n_instances} & {_format_sizes_compact(ref.sizes)} & "
            f"{' & '.join(cells)} \\\\"
        )

    lines.append(r"\midrule")
    ov_means = {m: (float(np.mean(d)) if d else float("inf")) for m, d in overall_diffs.items()}
    best_ov = min(ov_means.values()) if ov_means else float("inf")
    ov_cells: list[str] = []
    for m in method_order:
        if not overall_diffs[m]:
            ov_cells.append("--")
            continue
        v = f"{ov_means[m]:.1f}"
        if abs(ov_means[m] - best_ov) <= 1e-9:
            v = rf"\textbf{{{v}}}"
        ov_cells.append(v)
    lines.append(rf"\textbf{{Overall}} & {overall_n} & -- & {' & '.join(ov_cells)} \\")
    lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
