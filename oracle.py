"""
CP-SAT oracle and decision-level counterexample extractor for CEGIS-Dispatch.

Implements Stages A–E of `CEX_FEEDBACK_SPEC.md` (v0.1, exact target T = C*):
- Inputs & caching: `start_act = to_active(start_opt)` cached per instance; trajectory cache
  keyed by `(instance_id, sha1(choice_sequence), C*)`.
- Stage A: exact integer replay of logged GT choices verifying `K_t == logged conflict`
  at every step and `replayed_makespan == C_policy` (`replay_mismatch` on discrepancy).
- Stage B: active-oracle GT replay (`score_j = -start_act[j, next_op_j]`) verifying
  `oracle_makespan == C*` (`oracle_mismatch`) and finding first disagreement `d`.
- Stage C: CP-SAT prefix feasibility binary search over non-forced decision steps in
  `[d, last]` for fatal step `t*`, with `start_act` warm-start hints updated on feasible
  probes and one retry at `long_limit` on CP-SAT `UNKNOWN`.
- Stage D: labels every `j in K_{t*}` as `A*` (reachable), `unreachable` (with exact/bounded
  `regret_j = (lower - C*, upper - C*)` and `exact_j`), or `unknown`, reusing Stage C's
  unreachable proof for `chosen` without re-querying.
- Stage E: emits typed `CounterExample` records with status (`"ok"` or failure code),
  `regret_pct`, `gap_share`, `n_queries`, `solve_time`, and `C[5]` context.
"""

from __future__ import annotations

import copy
import hashlib
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
import torch
from ortools.sat.python import cp_model
from torch import Tensor

if TYPE_CHECKING:
    from scorer import Scorer
    from simulator import SimulationResult


@dataclass
class CounterExample:
    """Stage E counterexample record (status == 'ok' or typed failure code)."""

    # Identity
    instance_name: str
    step_idx: int
    state: Optional[Tensor]
    conflict_mask: Optional[Tensor]
    chosen_job: int
    optimal_job: int
    gap: float
    summary: str = ""

    # Spec Stage E fields
    instance_id: str = ""
    best_known: bool = False
    c_star: Optional[int] = None
    c_policy: Optional[int] = None
    gap_pct: float = 0.0
    d: Optional[int] = None
    t_star: Optional[int] = None
    t_steps: int = 0
    t_frac: float = 0.0
    machine: Optional[int] = None
    context: Optional[Tensor] = None
    scores: Optional[Tensor] = None

    # Candidate labels & regret bounds
    reachable_jobs: list[int] = field(default_factory=list)
    unreachable_jobs: list[int] = field(default_factory=list)
    unknown_jobs: list[int] = field(default_factory=list)
    candidate_scores: dict[int, float] = field(default_factory=dict)
    candidate_regrets: dict[int, Optional[float]] = field(default_factory=dict)
    regret_bounds: dict[int, Optional[tuple[int, int]]] = field(default_factory=dict)
    candidate_exact: dict[int, bool] = field(default_factory=dict)

    # First fatal decision summary
    pre_jump_makespan: Optional[int] = None
    post_jump_makespan: Optional[int] = None
    regret: Optional[float] = None
    regret_pct: Optional[float] = None
    gap_share: Optional[float] = None
    exact: bool = False

    # Cost & status
    n_queries: int = 0
    solve_time: float = 0.0
    status: str = "ok"  # "ok" or failure code

    # Optional MoE explanation (also populated by feedback.py Stage F)
    explanation: Optional[dict[str, Any]] = None
    diagnosis: str = ""

    def __post_init__(self) -> None:
        if not self.instance_id:
            self.instance_id = self.instance_name
        if self.t_star is None and self.status == "ok":
            self.t_star = self.step_idx
        if self.gap_pct == 0.0 and self.gap > 0.0:
            self.gap_pct = self.gap


def to_active(
    processing_times: Tensor | list[list[int]],
    machines: Tensor | list[list[int]],
    start: Tensor | list[list[int]],
) -> Tensor:
    """Convert a semi-active schedule into an active schedule via gap insertion.

    Processes operations in CP-SAT start-time order and places each at the earliest
    machine gap that fits without violating job precedence. Guaranteed not to move
    any operation later (so makespan stays optimal and tardiness cannot worsen).
    """
    P = processing_times.to(torch.int64).tolist() if isinstance(processing_times, Tensor) else processing_times
    Mc = machines.to(torch.int64).tolist() if isinstance(machines, Tensor) else machines
    S = start.to(torch.int64).tolist() if isinstance(start, Tensor) else start

    J, M = len(P), len(P[0])
    order = sorted((S[j][k], j, k) for j in range(J) for k in range(M))
    busy: list[list[tuple[int, int]]] = [[] for _ in range(M)]
    new: list[list[int]] = [[0] * M for _ in range(J)]

    for _, j, k in order:
        m, p = Mc[j][k], P[j][k]
        t = new[j][k - 1] + P[j][k - 1] if k > 0 else 0
        for a, b in busy[m]:
            if t + p <= a:
                break
            t = max(t, b)
        new[j][k] = t
        busy[m].append((t, t + p))
        busy[m].sort()

    return torch.tensor(new, dtype=torch.int64)


class CPSAT:
    def __init__(self):
        self.model = None

    def solve_cp_sat(self, instance, time_limit=60, num_workers=8, seed=0, objective="makespan"):
        """Solve JSSP via OR-Tools CP-SAT for `objective` in {'makespan', 'tardiness'}.

        Input: dictionary with keys `"machines"` `(J, M)`, `"processing_times"` `(J, M)`,
        and (for `objective='tardiness'`) `"due_dates"` `(J,)`.
        """
        obj = str(objective).strip().lower()
        if obj not in ("makespan", "tardiness"):
            raise ValueError(f"Unsupported objective {objective!r}; expected 'makespan' or 'tardiness'")

        self.model = cp_model.CpModel()
        machines = instance["machines"].to(torch.int64).tolist()
        processing_times = instance["processing_times"].to(torch.int64).tolist()
        J, M = len(processing_times), len(processing_times[0])

        horizon = int(np.sum(processing_times))

        starts = {}
        ends = {}
        per_machine = [[] for _ in range(M)]

        for j in range(J):
            for m in range(M):
                start_time = self.model.new_int_var(0, horizon, f"s_{j}_{m}")
                end_time = self.model.new_int_var(0, horizon, f"e_{j}_{m}")
                interval = self.model.new_interval_var(
                    start_time, processing_times[j][m], end_time, f"interval_{j}_{m}"
                )

                per_machine[machines[j][m]].append(interval)
                starts[j, m] = start_time
                ends[j, m] = end_time

                if m > 0:
                    self.model.add(starts[j, m] >= ends[j, m - 1])

        for interval in per_machine:
            self.model.add_no_overlap(interval)

        cmax = self.model.new_int_var(0, horizon, "cmax")
        self.model.add_max_equality(cmax, [ends[j, M - 1] for j in range(J)])

        due_list: Optional[list[int]] = None
        if obj == "tardiness":
            if "due_dates" not in instance or instance["due_dates"] is None:
                raise ValueError("objective='tardiness' requires `due_dates` in instance")
            due_raw = instance["due_dates"]
            due_list = due_raw.to(torch.int64).tolist() if isinstance(due_raw, Tensor) else [int(x) for x in due_raw]
            tard_vars = []
            for j in range(J):
                tv = self.model.new_int_var(0, horizon, f"tard_{j}")
                self.model.add(tv >= ends[j, M - 1] - int(due_list[j]))
                tard_vars.append(tv)
            self.model.minimize(sum(tard_vars))
        else:
            self.model.minimize(cmax)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_workers = num_workers
        solver.parameters.random_seed = seed

        time_start = time.time()
        status = solver.Solve(self.model)
        time_end = time.time()
        time_taken = time_end - time_start

        if status not in [cp_model.CpSolverStatus.OPTIMAL, cp_model.CpSolverStatus.FEASIBLE]:
            return {
                "status": solver.StatusName(status),
                "objective": obj,
                "makespan": None,
                "tardiness": None,
                "lower": None,
                "start": None,
                "time": time_taken,
            }

        start = torch.tensor(
            [[solver.Value(starts[j, k]) for k in range(M)] for j in range(J)],
            dtype=torch.int64,
        )
        cmax_val = int(solver.Value(cmax))
        tard_val: Optional[int] = None
        if due_list is not None:
            tard_val = int(
                sum(max(0, int(solver.Value(ends[j, M - 1])) - int(due_list[j])) for j in range(J))
            )

        return {
            "status": solver.StatusName(status),
            "objective": obj,
            "makespan": cmax_val,
            "tardiness": tard_val,
            "lower": int(round(solver.BestObjectiveBound())),
            "start": start,
            "time": time_taken,
        }

    def solve_prefix(
        self,
        instance: dict[str, Any],
        fixed_starts: dict[tuple[int, int], int],
        machine_floors: list[int],
        target_makespan: Optional[int] = None,
        hint_start: Optional[Tensor] = None,
        time_limit: float = 2.0,
        num_workers: int = 4,
        seed: int = 0,
        objective: str = "makespan",
    ) -> dict[str, Any]:
        """Solve `Reach(P, target)` (when `target_makespan` is set) or `f(P)` (when None).

        Supports `objective` in `{'makespan', 'tardiness'}`. (For `objective='tardiness'`,
        `target_makespan` acts as the target total tardiness upper bound `T*`.)
        """
        obj = str(objective).strip().lower()
        if obj not in ("makespan", "tardiness"):
            raise ValueError(f"Unsupported objective {objective!r}; expected 'makespan' or 'tardiness'")

        model = cp_model.CpModel()
        self.model = model

        machines = instance["machines"].to(torch.int64).tolist()
        processing_times = instance["processing_times"].to(torch.int64).tolist()
        J, M = len(processing_times), len(processing_times[0])

        total_pt = int(np.sum(processing_times))
        max_floor = max(machine_floors) if machine_floors else 0
        max_fixed_end = max(
            (s + processing_times[j][k] for (j, k), s in fixed_starts.items()),
            default=0,
        )
        horizon = max(total_pt, max_floor + total_pt, max_fixed_end + total_pt)
        if obj == "makespan" and target_makespan is not None:
            horizon = max(horizon, int(target_makespan))

        hint_list = hint_start.to(torch.int64).tolist() if isinstance(hint_start, Tensor) else None

        starts: dict[tuple[int, int], Any] = {}
        ends: dict[tuple[int, int], Any] = {}
        per_machine: list[list[Any]] = [[] for _ in range(M)]

        for j in range(J):
            for k in range(M):
                p = processing_times[j][k]
                m = machines[j][k]
                if (j, k) in fixed_starts:
                    s_val = int(fixed_starts[(j, k)])
                    e_val = s_val + p
                    start_var = model.new_constant(s_val)
                    end_var = model.new_constant(e_val)
                    interval = model.new_fixed_size_interval_var(start_var, p, f"fix_{j}_{k}")
                else:
                    lb = int(machine_floors[m])
                    if k > 0 and (j, k - 1) in fixed_starts:
                        lb = max(lb, int(fixed_starts[(j, k - 1)]) + processing_times[j][k - 1])
                    start_var = model.new_int_var(lb, horizon, f"s_{j}_{k}")
                    end_var = model.new_int_var(lb + p, horizon + p, f"e_{j}_{k}")
                    interval = model.new_interval_var(start_var, p, end_var, f"int_{j}_{k}")
                    if hint_list is not None:
                        h_val = int(hint_list[j][k])
                        if lb <= h_val <= horizon:
                            model.add_hint(start_var, h_val)

                per_machine[m].append(interval)
                starts[j, k] = start_var
                ends[j, k] = end_var

                if k > 0:
                    model.add(starts[j, k] >= ends[j, k - 1])

        for intervals in per_machine:
            model.add_no_overlap(intervals)

        due_list: Optional[list[int]] = None
        if obj == "tardiness":
            if "due_dates" not in instance or instance["due_dates"] is None:
                raise ValueError("solve_prefix(objective='tardiness') requires `due_dates`")
            due_raw = instance["due_dates"]
            due_list = due_raw.to(torch.int64).tolist() if isinstance(due_raw, Tensor) else [int(x) for x in due_raw]
            tard_vars = []
            for j in range(J):
                tv = model.new_int_var(0, horizon + total_pt, f"tard_{j}")
                model.add(tv >= ends[j, M - 1] - int(due_list[j]))
                tard_vars.append(tv)
            obj_expr = sum(tard_vars)
            if target_makespan is not None:
                model.add(obj_expr <= int(target_makespan))
            else:
                model.minimize(obj_expr)
            cmax = None
        else:
            cmax = model.new_int_var(0, horizon + total_pt, "cmax")
            model.add_max_equality(cmax, [ends[j, M - 1] for j in range(J)])
            if target_makespan is not None:
                model.add(cmax <= int(target_makespan))
            else:
                model.minimize(cmax)

        solver = cp_model.CpSolver()
        solver.parameters.max_time_in_seconds = float(time_limit)
        solver.parameters.num_workers = int(num_workers)
        solver.parameters.random_seed = int(seed)

        t0 = time.time()
        status = solver.Solve(model)
        elapsed = time.time() - t0
        status_name = solver.StatusName(status)

        if status in (cp_model.CpSolverStatus.OPTIMAL, cp_model.CpSolverStatus.FEASIBLE):
            sol_start = torch.tensor(
                [[int(solver.Value(starts[j, k])) for k in range(M)] for j in range(J)],
                dtype=torch.int64,
            )
            if obj == "tardiness":
                assert due_list is not None
                upper = int(
                    sum(max(0, int(solver.Value(ends[j, M - 1])) - int(due_list[j])) for j in range(J))
                )
            else:
                assert cmax is not None
                upper = int(solver.Value(cmax))
            lower = int(round(solver.BestObjectiveBound())) if target_makespan is None else upper
            return {
                "status": status_name,
                "reachable": True,
                "optimal": status == cp_model.CpSolverStatus.OPTIMAL,
                "makespan": upper,
                "tardiness": upper if obj == "tardiness" else None,
                "upper": upper,
                "lower": min(lower, upper),
                "start": sol_start,
                "time": elapsed,
            }

        if status == cp_model.CpSolverStatus.INFEASIBLE:
            return {
                "status": status_name,
                "reachable": False,
                "optimal": False,
                "makespan": None,
                "tardiness": None,
                "upper": None,
                "lower": None,
                "start": None,
                "time": elapsed,
            }

        return {
            "status": status_name,
            "reachable": None,
            "optimal": False,
            "makespan": None,
            "tardiness": None,
            "upper": None,
            "lower": None,
            "start": None,
            "time": elapsed,
        }


# ---------------------------------------------------------------------------
# Stage A & Stage B: Pure-Integer GT Replay & Active-Oracle Trajectory
# ---------------------------------------------------------------------------


def _gt_step_conflict_int(
    processing_times: list[list[int]],
    machines: list[list[int]],
    job_ready: list[int],
    machine_ready: list[int],
    job_op: list[int],
) -> tuple[int, int, list[int], list[int]]:
    """Compute exact integer `(c_star, m_star, conflict_jobs, est_per_job)` for one GT step."""
    J, M = len(processing_times), len(processing_times[0])
    est = [0] * J
    c_star: Optional[int] = None
    j_star = -1
    m_star = -1

    for j in range(J):
        k = job_op[j]
        if k >= M:
            continue
        m = machines[j][k]
        p = processing_times[j][k]
        s = job_ready[j] if job_ready[j] >= machine_ready[m] else machine_ready[m]
        e = s + p
        est[j] = s
        if c_star is None or e < c_star:
            c_star = e
            j_star = j
            m_star = m

    assert c_star is not None and j_star >= 0
    conflict_jobs = [
        j
        for j in range(J)
        if job_op[j] < M and machines[j][job_op[j]] == m_star and est[j] < c_star
    ]
    if j_star not in conflict_jobs:
        # Zero-length operation safety guard.
        conflict_jobs.append(j_star)
        conflict_jobs.sort()

    return c_star, m_star, conflict_jobs, est


def _stage_a_replay_and_check(
    processing_times: list[list[int]],
    machines: list[list[int]],
    step_logs: list[dict[str, Any]],
    b_idx: int,
    c_policy: int,
    objective: str = "makespan",
    due_dates: Optional[list[int]] = None,
) -> tuple[
    Optional[str],
    list[tuple[dict[tuple[int, int], int], list[int], list[int], list[int]]],
    list[int],
    list[int],
    list[int],
]:
    """Stage A: Exact integer replay verifying `K_t == logged conflict` and `makespan == C_policy`.

    Returns:
        `(failure_code, prefix_states, decision_steps, choices, machines_at_step)`
    """
    J, M = len(processing_times), len(processing_times[0])
    t_steps = J * M
    if len(step_logs) != t_steps:
        return f"replay_mismatch(len={len(step_logs)}!={t_steps})", [], [], [], []

    fixed_starts: dict[tuple[int, int], int] = {}
    job_ready = [0] * J
    machine_ready = [0] * M
    job_op = [0] * J

    prefix_states = [(dict(fixed_starts), list(job_ready), list(machine_ready), list(job_op))]
    decision_steps: list[int] = []
    choices: list[int] = []
    machines_at_step: list[int] = []

    for step_i, entry in enumerate(step_logs):
        _, m_star, conflict_int, est = _gt_step_conflict_int(
            processing_times, machines, job_ready, machine_ready, job_op
        )
        logged_conf = entry["conflict"][b_idx].nonzero(as_tuple=False).flatten().tolist()
        if conflict_int != logged_conf:
            return f"replay_mismatch({step_i})", [], [], [], []

        chosen = int(entry["choice"][b_idx].item())
        if chosen not in conflict_int:
            return f"replay_mismatch({step_i})", [], [], [], []

        if len(conflict_int) > 1:
            decision_steps.append(step_i)

        k = job_op[chosen]
        m = machines[chosen][k]
        p = processing_times[chosen][k]
        s = est[chosen]
        c = s + p

        fixed_starts[(chosen, k)] = s
        job_ready[chosen] = c
        machine_ready[m] = c
        job_op[chosen] = k + 1

        choices.append(chosen)
        machines_at_step.append(m_star)
        prefix_states.append(
            (dict(fixed_starts), list(job_ready), list(machine_ready), list(job_op))
        )

    if objective == "tardiness" and due_dates is not None:
        replayed_val = sum(max(0, job_ready[j] - int(due_dates[j])) for j in range(J))
    else:
        replayed_val = max(job_ready) if job_ready else 0
    if replayed_val != int(c_policy):
        return f"replay_mismatch(val={replayed_val}!={c_policy})", [], [], [], []

    return None, prefix_states, decision_steps, choices, machines_at_step


def _stage_b_oracle_trajectory(
    processing_times: list[list[int]],
    machines: list[list[int]],
    start_act: Tensor | list[list[int]],
    c_star: int,
    policy_choices: list[int],
    objective: str = "makespan",
    due_dates: Optional[list[int]] = None,
) -> tuple[Optional[str], Optional[int], list[int]]:
    """Stage B: Replay GT with `score_j = -start_act[j, next_op_j]` (ties -> lowest index).

    Verifies `oracle_makespan == C*` and returns `(failure_code, d, oracle_choices)` where
    `d` is the first step where `policy_choices[t] != oracle_choices[t]`.
    """
    J, M = len(processing_times), len(processing_times[0])
    s_act = start_act.to(torch.int64).tolist() if isinstance(start_act, Tensor) else start_act

    job_ready = [0] * J
    machine_ready = [0] * M
    job_op = [0] * J
    oracle_choices: list[int] = []

    for _ in range(J * M):
        _, _, conflict_int, est = _gt_step_conflict_int(
            processing_times, machines, job_ready, machine_ready, job_op
        )
        # score_j = -start_act[j, next_op_j], ties -> lowest job index => min (start_act, j).
        chosen = min(conflict_int, key=lambda j: (s_act[j][job_op[j]], j))
        k = job_op[chosen]
        m = machines[chosen][k]
        p = processing_times[chosen][k]
        c = est[chosen] + p

        job_ready[chosen] = c
        machine_ready[m] = c
        job_op[chosen] = k + 1
        oracle_choices.append(chosen)

    if objective == "tardiness" and due_dates is not None:
        oracle_val = sum(max(0, job_ready[j] - int(due_dates[j])) for j in range(J))
    else:
        oracle_val = max(job_ready) if job_ready else 0
    if oracle_val != int(c_star):
        return f"oracle_mismatch(val={oracle_val}!={c_star})", None, oracle_choices

    d: Optional[int] = None
    for t, (pc, oc) in enumerate(zip(policy_choices, oracle_choices)):
        if pc != oc:
            d = t
            break

    if d is None:
        return "oracle_mismatch(no_disagreement)", None, oracle_choices

    return None, d, oracle_choices


def _replay_gt_prefix_states(
    processing_times: list[list[int]],
    machines: list[list[int]],
    step_logs: list[dict[str, Any]],
    b_idx: int,
) -> tuple[list[tuple[dict[tuple[int, int], int], list[int], list[int], list[int]]], list[int]]:
    """Backward-compatible helper returning `(prefix_states, decision_steps)`."""
    J, M = len(processing_times), len(processing_times[0])
    fixed_starts: dict[tuple[int, int], int] = {}
    job_ready = [0] * J
    machine_ready = [0] * M
    job_op = [0] * J

    prefix_states = [(dict(fixed_starts), list(job_ready), list(machine_ready), list(job_op))]
    decision_steps: list[int] = []

    for step_i, entry in enumerate(step_logs):
        conflict = entry["conflict"][b_idx]
        if int(conflict.sum().item()) > 1:
            decision_steps.append(step_i)

        chosen = int(entry["choice"][b_idx].item())
        k = job_op[chosen]
        m = machines[chosen][k]
        p = processing_times[chosen][k]
        s = max(job_ready[chosen], machine_ready[m])
        c = s + p

        fixed_starts[(chosen, k)] = s
        job_ready[chosen] = c
        machine_ready[m] = c
        job_op[chosen] = k + 1

        prefix_states.append(
            (dict(fixed_starts), list(job_ready), list(machine_ready), list(job_op))
        )

    return prefix_states, decision_steps


# ---------------------------------------------------------------------------
# OracleTraceChecker (Stages A–E)
# ---------------------------------------------------------------------------


class OracleTraceChecker:
    """Implements Stages A–E of `CEX_FEEDBACK_SPEC.md` with choice-sequence caching."""

    def __init__(
        self,
        time_limit: int = 60,
        num_workers: int = 8,
        seed: int = 0,
        max_counterexamples: Optional[int] = None,
        prefix_time_limit: float = 2.0,
        long_time_limit: float = 10.0,
        prefix_num_workers: int = 4,
        target_gap: float = 0.0,
        use_active_hint: bool = True,
        objective: str = "makespan",
    ) -> None:
        if target_gap < 0.0:
            raise ValueError(f"target_gap must be >= 0.0, got {target_gap}")
        obj = str(objective).strip().lower()
        if obj not in ("makespan", "tardiness"):
            raise ValueError(f"Unsupported objective {objective!r}; expected 'makespan' or 'tardiness'")
        self.time_limit = time_limit
        self.num_workers = num_workers
        self.seed = seed
        self.max_counterexamples = max_counterexamples  # None => all included suboptimal instances
        self.prefix_time_limit = float(prefix_time_limit)
        self.long_time_limit = float(long_time_limit)
        self.prefix_num_workers = int(prefix_num_workers)
        self.target_gap = float(target_gap)
        self.use_active_hint = bool(use_active_hint)
        self.objective = obj

        # Caches per spec §1 & §2:
        #   _active_cache[instance_id] = start_act
        #   _cex_cache[(instance_id, sha1(choices), c_star)] = CounterExample
        self._active_cache: dict[str, Tensor] = {}
        self._cex_cache: dict[tuple[str, str, int], CounterExample] = {}

    def ensure_optimal_start(self, instance: dict[str, Any]) -> Optional[Tensor]:
        """Return saved optimal `start` tensor `[J, M]`, solving via CP-SAT only if missing."""
        if self.objective == "tardiness":
            start = instance.get("tardiness_start")
            if isinstance(start, Tensor) and (start >= 0).all():
                return start
            cpsat = CPSAT()
            solution = cpsat.solve_cp_sat(
                {
                    "machines": instance["machines"],
                    "processing_times": instance["processing_times"],
                    "due_dates": instance["due_dates"],
                },
                time_limit=self.time_limit,
                num_workers=self.num_workers,
                seed=self.seed,
                objective="tardiness",
            )
            if solution["start"] is not None:
                instance["tardiness_start"] = solution["start"]
                instance["tardiness_opt"] = solution["tardiness"]
                instance["tardiness_lower"] = solution["lower"]
                instance["tardiness_status"] = solution["status"]
            return solution["start"]

        start = instance.get("start")
        if isinstance(start, Tensor) and (start >= 0).all():
            return start

        cpsat = CPSAT()
        solution = cpsat.solve_cp_sat(
            {
                "machines": instance["machines"],
                "processing_times": instance["processing_times"],
            },
            time_limit=self.time_limit,
            num_workers=self.num_workers,
            seed=self.seed,
            objective="makespan",
        )
        if solution["start"] is not None:
            instance["start"] = solution["start"]
            instance["upper_bound"] = solution["makespan"]
            instance["lower_bound"] = solution["lower"]
            instance["status"] = solution["status"]
        return solution["start"]

    def _get_active_start(
        self,
        instance_id: str,
        processing_times: list[list[int]],
        machines: list[list[int]],
        opt_start: Tensor,
    ) -> Tensor:
        if instance_id not in self._active_cache:
            self._active_cache[instance_id] = to_active(processing_times, machines, opt_start)
        return self._active_cache[instance_id]

    def _reach_with_retry(
        self,
        cpsat: CPSAT,
        instance: dict[str, Any],
        fixed_starts: dict[tuple[int, int], int],
        machine_floors: list[int],
        target_makespan: int,
        hint_start: Optional[Tensor],
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Run `Reach(P, target)` retrying once with `long_time_limit` if CP-SAT returns UNKNOWN."""
        res = cpsat.solve_prefix(
            instance,
            fixed_starts=fixed_starts,
            machine_floors=machine_floors,
            target_makespan=target_makespan,
            hint_start=hint_start,
            time_limit=self.prefix_time_limit,
            num_workers=self.prefix_num_workers,
            seed=self.seed,
            objective=self.objective,
        )
        stats["n_queries"] += 1
        stats["solve_time"] += float(res["time"])

        if res["reachable"] is None and self.long_time_limit > self.prefix_time_limit:
            res = cpsat.solve_prefix(
                instance,
                fixed_starts=fixed_starts,
                machine_floors=machine_floors,
                target_makespan=target_makespan,
                hint_start=hint_start,
                time_limit=self.long_time_limit,
                num_workers=self.prefix_num_workers,
                seed=self.seed,
                objective=self.objective,
            )
            stats["n_queries"] += 1
            stats["solve_time"] += float(res["time"])
        return res

    def _min_makespan_with_retry(
        self,
        cpsat: CPSAT,
        instance: dict[str, Any],
        fixed_starts: dict[tuple[int, int], int],
        machine_floors: list[int],
        hint_start: Optional[Tensor],
        stats: dict[str, Any],
    ) -> dict[str, Any]:
        """Run `f(P)` (minimize objective), retrying once with `long_time_limit` on UNKNOWN."""
        res = cpsat.solve_prefix(
            instance,
            fixed_starts=fixed_starts,
            machine_floors=machine_floors,
            target_makespan=None,
            hint_start=hint_start,
            time_limit=self.prefix_time_limit,
            num_workers=self.prefix_num_workers,
            seed=self.seed,
            objective=self.objective,
        )
        stats["n_queries"] += 1
        stats["solve_time"] += float(res["time"])

        if res["reachable"] is None and self.long_time_limit > self.prefix_time_limit:
            res = cpsat.solve_prefix(
                instance,
                fixed_starts=fixed_starts,
                machine_floors=machine_floors,
                target_makespan=None,
                hint_start=hint_start,
                time_limit=self.long_time_limit,
                num_workers=self.prefix_num_workers,
                seed=self.seed,
                objective=self.objective,
            )
            stats["n_queries"] += 1
            stats["solve_time"] += float(res["time"])
        return res

    def _stage_c_fatal_step(
        self,
        instance: dict[str, Any],
        prefix_states: list[tuple[dict[tuple[int, int], int], list[int], list[int], list[int]]],
        search_steps: list[int],
        target_makespan: int,
        hint_start: Optional[Tensor],
        stats: dict[str, Any],
    ) -> tuple[Optional[str], Optional[int], Optional[Tensor]]:
        """Stage C: Binary search over decision steps in `[d, last]` for fatal step `t*`."""
        if not search_steps:
            return "end_reachable", None, hint_start

        cpsat = CPSAT()
        current_hint = hint_start if self.use_active_hint else None

        # Step 1: Confirm Reach(state after last decision step) == False.
        last_after = search_steps[-1] + 1
        last_fixed, _, last_floors, _ = prefix_states[last_after]
        end_check = self._reach_with_retry(
            cpsat, instance, last_fixed, last_floors, target_makespan, current_hint, stats
        )
        if end_check["reachable"] is True:
            return "end_reachable", None, end_check["start"]
        if end_check["reachable"] is None:
            return f"unknown(step={search_steps[-1]})", None, current_hint

        # Step 2: Binary search for smallest t in search_steps with Reach(P_{t+1}, C*) == False.
        lo = 0
        hi = len(search_steps) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            s_after = search_steps[mid] + 1
            fixed, _, floors, _ = prefix_states[s_after]
            probe = self._reach_with_retry(
                cpsat, instance, fixed, floors, target_makespan, current_hint, stats
            )
            if probe["reachable"] is True:
                lo = mid + 1
                if self.use_active_hint and probe["start"] is not None:
                    current_hint = probe["start"]
            elif probe["reachable"] is False:
                hi = mid
            else:
                return f"unknown(step={search_steps[mid]})", None, current_hint

        return None, search_steps[lo], current_hint

    def _stage_d_label_candidates(
        self,
        instance: dict[str, Any],
        processing_times: list[list[int]],
        machines: list[list[int]],
        prefix_before: tuple[dict[tuple[int, int], int], list[int], list[int], list[int]],
        conflict: Tensor,
        scores_vec: Tensor,
        chosen_job: int,
        target_makespan: int,
        hint_start: Optional[Tensor],
        stats: dict[str, Any],
    ) -> tuple[
        list[int],
        list[int],
        list[int],
        dict[int, float],
        dict[int, Optional[float]],
        dict[int, Optional[tuple[int, int]]],
        dict[int, bool],
    ]:
        """Stage D: Label every `j in K_{t*}`; reuse Stage C's unreachable proof for `chosen_job`."""
        base_fixed, base_job_ready, base_mach_ready, base_job_op = prefix_before
        cand_jobs = conflict.nonzero(as_tuple=False).flatten().tolist()

        cpsat = CPSAT()
        reachable_jobs: list[int] = []
        unreachable_jobs: list[int] = []
        unknown_jobs: list[int] = []
        candidate_scores: dict[int, float] = {}
        candidate_regrets: dict[int, Optional[float]] = {}
        regret_bounds: dict[int, Optional[tuple[int, int]]] = {}
        candidate_exact: dict[int, bool] = {}

        for j in cand_jobs:
            candidate_scores[j] = float(scores_vec[j].item())
            k = base_job_op[j]
            m = machines[j][k]
            p = processing_times[j][k]
            s = max(base_job_ready[j], base_mach_ready[m])
            c = s + p

            cand_fixed = dict(base_fixed)
            cand_fixed[(j, k)] = s
            cand_floors = list(base_mach_ready)
            cand_floors[m] = c

            if j == chosen_job:
                # Chosen job is already proven unreachable in Stage C; reuse instead of querying Reach again.
                unreachable_jobs.append(j)
                opt_res = self._min_makespan_with_retry(
                    cpsat, instance, cand_fixed, cand_floors, None, stats
                )
                if opt_res["reachable"] is True and opt_res["upper"] is not None:
                    lo_r = int(opt_res["lower"]) - target_makespan
                    hi_r = int(opt_res["upper"]) - target_makespan
                    regret_bounds[j] = (max(0, lo_r), max(0, hi_r))
                    candidate_regrets[j] = float(max(0, hi_r))
                    candidate_exact[j] = bool(opt_res["optimal"])
                else:
                    regret_bounds[j] = None
                    candidate_regrets[j] = None
                    candidate_exact[j] = False
                continue

            feas = self._reach_with_retry(
                cpsat,
                instance,
                cand_fixed,
                cand_floors,
                target_makespan,
                hint_start if self.use_active_hint else None,
                stats,
            )
            if feas["reachable"] is True:
                reachable_jobs.append(j)
                regret_bounds[j] = (0, 0)
                candidate_regrets[j] = 0.0
                candidate_exact[j] = True
            elif feas["reachable"] is False:
                unreachable_jobs.append(j)
                opt_res = self._min_makespan_with_retry(
                    cpsat, instance, cand_fixed, cand_floors, None, stats
                )
                if opt_res["reachable"] is True and opt_res["upper"] is not None:
                    lo_r = int(opt_res["lower"]) - target_makespan
                    hi_r = int(opt_res["upper"]) - target_makespan
                    regret_bounds[j] = (max(0, lo_r), max(0, hi_r))
                    candidate_regrets[j] = float(max(0, hi_r))
                    candidate_exact[j] = bool(opt_res["optimal"])
                else:
                    regret_bounds[j] = None
                    candidate_regrets[j] = None
                    candidate_exact[j] = False
            else:
                unknown_jobs.append(j)
                regret_bounds[j] = None
                candidate_regrets[j] = None
                candidate_exact[j] = False

        return (
            reachable_jobs,
            unreachable_jobs,
            unknown_jobs,
            candidate_scores,
            candidate_regrets,
            regret_bounds,
            candidate_exact,
        )

    def _make_failure_record(
        self,
        instance_id: str,
        status: str,
        best_known: bool,
        c_star: Optional[int],
        c_policy: Optional[int],
        gap: float,
        stats: dict[str, Any],
        d: Optional[int] = None,
        t_star: Optional[int] = None,
        t_steps: int = 0,
    ) -> CounterExample:
        return CounterExample(
            instance_name=instance_id,
            instance_id=instance_id,
            step_idx=t_star if t_star is not None else -1,
            state=None,
            conflict_mask=None,
            chosen_job=-1,
            optimal_job=-1,
            gap=gap,
            gap_pct=gap,
            best_known=best_known,
            c_star=c_star,
            c_policy=c_policy,
            d=d,
            t_star=t_star,
            t_steps=t_steps,
            n_queries=int(stats["n_queries"]),
            solve_time=float(stats["solve_time"]),
            status=status,
            summary=f"{instance_id}: counterexample extraction failed [{status}]",
        )

    def get_counter_example(
        self,
        scorer: Optional[Scorer],
        sim_result: SimulationResult,
        instances: list[dict[str, Any]],
    ) -> list[CounterExample]:
        """Run Stages A–E over all included suboptimal training instances (or top `max_counterexamples`)."""
        gap_key = "tardiness_gap" if self.objective == "tardiness" else "gap"
        suboptimal = [
            (idx, trace)
            for idx, trace in enumerate(sim_result.traces)
            if float(trace.get(gap_key, 0.0)) > self.target_gap
        ]
        suboptimal.sort(key=lambda pair: float(pair[1].get(gap_key, 0.0)), reverse=True)
        if self.max_counterexamples is not None:
            suboptimal = suboptimal[: self.max_counterexamples]

        records: list[CounterExample] = []

        for idx, trace in suboptimal:
            inst = instances[idx]
            gap = float(trace.get(gap_key, 0.0))
            step_logs = trace.get("step_logs") or []
            b_idx = int(trace.get("batch_idx", idx))
            instance_id = str(trace.get("instance_name", inst.get("name", f"inst_{idx}")))
            status_key = "tardiness_status" if self.objective == "tardiness" else "status"
            best_known = str(inst.get(status_key, "OPTIMAL")).upper() == "FEASIBLE"
            val_key = "tardiness" if self.objective == "tardiness" else "makespan"
            c_policy = int(round(float(trace.get(val_key, 0.0))))

            opt_start = self.ensure_optimal_start(inst)
            if not step_logs or opt_start is None:
                continue

            processing_times = inst["processing_times"].to(torch.int64).tolist()
            machines = inst["machines"].to(torch.int64).tolist()
            due_list: Optional[list[int]] = None
            if self.objective == "tardiness" and inst.get("due_dates") is not None:
                d_raw = inst["due_dates"]
                due_list = d_raw.to(torch.int64).tolist() if isinstance(d_raw, Tensor) else [int(x) for x in d_raw]
            J, M = len(processing_times), len(processing_times[0])
            t_steps = J * M

            if self.objective == "tardiness":
                c_star_raw = inst.get("tardiness_opt")
                if c_star_raw is not None:
                    c_star = int(c_star_raw)
                else:
                    assert due_list is not None
                    comp_opt = (opt_start[:, -1] + inst["processing_times"][:, -1]).to(torch.int64).tolist()
                    c_star = int(sum(max(0, comp_opt[j] - due_list[j]) for j in range(J)))
            else:
                c_star_raw = inst.get("upper_bound") or inst.get("makespan")
                c_star = (
                    int(c_star_raw)
                    if c_star_raw is not None
                    else int((opt_start + inst["processing_times"]).max().item())
                )
            if c_policy <= c_star:
                continue

            # §2 Choice-sequence cache lookup: key = (instance_id, sha1(choices), C*).
            raw_choices = [int(entry["choice"][b_idx].item()) for entry in step_logs]
            choice_hash = hashlib.sha1(bytes(raw_choices) if max(raw_choices, default=0) < 256 else ",".join(map(str, raw_choices)).encode()).hexdigest()
            cache_key = (instance_id, choice_hash, c_star)
            if cache_key in self._cex_cache:
                cached = copy.deepcopy(self._cex_cache[cache_key])
                cached.n_queries = 0
                cached.solve_time = 0.0
                # Refresh MoE attribution against the current scorer if available.
                if cached.status == "ok" and scorer is not None and cached.optimal_job >= 0 and cached.context is not None and cached.state is not None and cached.conflict_mask is not None:
                    self._attach_moe_explanation(cached, scorer)
                records.append(cached)
                continue

            stats: dict[str, Any] = {"n_queries": 0, "solve_time": 0.0}

            # Stage A: exact integer replay & consistency check.
            err_a, prefix_states, decision_steps, policy_choices, machines_at_step = (
                _stage_a_replay_and_check(
                    processing_times,
                    machines,
                    step_logs,
                    b_idx,
                    c_policy,
                    objective=self.objective,
                    due_dates=due_list,
                )
            )
            if err_a is not None:
                rec = self._make_failure_record(
                    instance_id, err_a, best_known, c_star, c_policy, gap, stats, t_steps=t_steps
                )
                self._cex_cache[cache_key] = copy.deepcopy(rec)
                records.append(rec)
                continue

            # Stage B: active-oracle trajectory & first disagreement d.
            start_act = self._get_active_start(instance_id, processing_times, machines, opt_start)
            err_b, d, oracle_choices = _stage_b_oracle_trajectory(
                processing_times,
                machines,
                start_act,
                c_star,
                policy_choices,
                objective=self.objective,
                due_dates=due_list,
            )
            if err_b is not None or d is None:
                rec = self._make_failure_record(
                    instance_id, err_b or "oracle_mismatch", best_known, c_star, c_policy, gap, stats, t_steps=t_steps
                )
                self._cex_cache[cache_key] = copy.deepcopy(rec)
                records.append(rec)
                continue

            # Search range: decision steps in [d, T_steps - 1].
            search_steps = [s for s in decision_steps if s >= d]

            # Stage C: binary search for fatal step t*.
            err_c, t_star, latest_hint = self._stage_c_fatal_step(
                instance=inst,
                prefix_states=prefix_states,
                search_steps=search_steps,
                target_makespan=c_star,
                hint_start=start_act,
                stats=stats,
            )
            if err_c is not None or t_star is None:
                rec = self._make_failure_record(
                    instance_id,
                    err_c or "unknown",
                    best_known,
                    c_star,
                    c_policy,
                    gap,
                    stats,
                    d=d,
                    t_star=t_star,
                    t_steps=t_steps,
                )
                self._cex_cache[cache_key] = copy.deepcopy(rec)
                records.append(rec)
                continue

            entry = step_logs[t_star]
            conflict = entry["conflict"][b_idx]
            scores_vec = entry["scores"][b_idx]
            chosen_job = int(entry["choice"][b_idx].item())
            context_vec = entry["C"][b_idx] if "C" in entry else None
            machine_star = machines_at_step[t_star]

            # Stage D: label every candidate at t*.
            (
                reachable_jobs,
                unreachable_jobs,
                unknown_jobs,
                candidate_scores,
                candidate_regrets,
                regret_bounds,
                candidate_exact,
            ) = self._stage_d_label_candidates(
                instance=inst,
                processing_times=processing_times,
                machines=machines,
                prefix_before=prefix_states[t_star],
                conflict=conflict,
                scores_vec=scores_vec,
                chosen_job=chosen_job,
                target_makespan=c_star,
                hint_start=latest_hint,
                stats=stats,
            )

            # Stage D consistency checks.
            stage_d_err: Optional[str] = None
            if chosen_job not in unreachable_jobs:
                stage_d_err = "chosen_reachable"
            elif not reachable_jobs:
                stage_d_err = "empty_reachable"
            elif t_star == d and oracle_choices[t_star] not in reachable_jobs:
                stage_d_err = "oracle_mismatch(oracle_choice_not_reachable)"

            if stage_d_err is not None:
                rec = self._make_failure_record(
                    instance_id,
                    stage_d_err,
                    best_known,
                    c_star,
                    c_policy,
                    gap,
                    stats,
                    d=d,
                    t_star=t_star,
                    t_steps=t_steps,
                )
                self._cex_cache[cache_key] = copy.deepcopy(rec)
                records.append(rec)
                continue

            # Reference candidate b: argmax of policy score over A*, ties -> lowest index.
            optimal_job = min(reachable_jobs, key=lambda j: (-candidate_scores[j], j))
            chosen_regret = candidate_regrets.get(chosen_job)
            chosen_exact = bool(candidate_exact.get(chosen_job, False))
            post_jump = int(c_star + chosen_regret) if chosen_regret is not None else None
            regret_pct = (chosen_regret / max(c_star, 1)) if chosen_regret is not None else None
            gap_share = (
                (chosen_regret / max(c_policy - c_star, 1))
                if chosen_regret is not None
                else None
            )

            regret_str = f"+{int(chosen_regret)}" if chosen_regret is not None else "unknown"
            summary = (
                f"{instance_id} @ t*={t_star} (d={d}, M*={machine_star}): "
                f"chose job {chosen_job} (regret={regret_str}, gap_share={gap_share:.2f}); "
                f"A*={reachable_jobs}, unreachable={unreachable_jobs}"
                if gap_share is not None
                else f"{instance_id} @ t*={t_star} (d={d}, M*={machine_star}): "
                f"chose job {chosen_job} (regret={regret_str}); A*={reachable_jobs}"
            )

            rec = CounterExample(
                instance_name=instance_id,
                instance_id=instance_id,
                step_idx=t_star,
                state=entry["F"][b_idx].detach().cpu(),
                conflict_mask=conflict.detach().cpu(),
                chosen_job=chosen_job,
                optimal_job=optimal_job,
                gap=gap,
                gap_pct=gap,
                summary=summary,
                best_known=best_known,
                c_star=c_star,
                c_policy=c_policy,
                d=d,
                t_star=t_star,
                t_steps=t_steps,
                t_frac=float(t_star) / max(t_steps, 1),
                machine=machine_star,
                context=context_vec.detach().cpu() if context_vec is not None else None,
                scores=scores_vec.detach().cpu(),
                reachable_jobs=reachable_jobs,
                unreachable_jobs=unreachable_jobs,
                unknown_jobs=unknown_jobs,
                candidate_scores=candidate_scores,
                candidate_regrets=candidate_regrets,
                regret_bounds=regret_bounds,
                candidate_exact=candidate_exact,
                pre_jump_makespan=c_star,
                post_jump_makespan=post_jump,
                regret=chosen_regret,
                regret_pct=regret_pct,
                gap_share=gap_share,
                exact=chosen_exact,
                n_queries=int(stats["n_queries"]),
                solve_time=float(stats["solve_time"]),
                status="ok",
            )

            if scorer is not None:
                self._attach_moe_explanation(rec, scorer)

            self._cex_cache[cache_key] = copy.deepcopy(rec)
            records.append(rec)

        # Sort ok records by descending regret then gap; keep failure records at end for Layer 1 stats.
        ok_recs = [r for r in records if r.status == "ok"]
        fail_recs = [r for r in records if r.status != "ok"]
        ok_recs.sort(
            key=lambda ce: (ce.regret if ce.regret is not None else -1.0, ce.gap),
            reverse=True,
        )
        return ok_recs + fail_recs

    def _attach_moe_explanation(self, rec: CounterExample, scorer: Scorer) -> None:
        if (
            rec.optimal_job < 0
            or rec.context is None
            or rec.state is None
            or rec.conflict_mask is None
            or not hasattr(scorer, "explain")
        ):
            return
        step_ctx = {
            "F": rec.state.unsqueeze(0),
            "conflict": rec.conflict_mask.unsqueeze(0),
            "C": rec.context.unsqueeze(0),
        }
        rec.explanation = scorer.explain(step_ctx, 0, rec.chosen_job, rec.optimal_job)
        exp_choices = scorer.expert_choices(step_ctx) if hasattr(scorer, "expert_choices") else None
        if exp_choices is not None:
            picked = {int(v) for v in exp_choices[0].tolist()}
            rec.diagnosis = "gate_error" if picked.intersection(rec.reachable_jobs) else "missing_rule"
