"""Classical INSA (Insertion Algorithm) constructive heuristic for JSSP makespan minimization.

Based on Dorndorf & Pesch (1995) / classical disjunctive-graph insertion:
1. Sort all J * M operations by descending processing time (ties broken by descending total
   job work, then job index, then operation index).
2. Insert operations one-by-one into their assigned machine's sequence at the feasible
   (acyclic) position that minimizes the resulting partial schedule's makespan
   (ties broken by earliest start time, then earlier insertion position).
3. Extract exact feasible earliest-start schedule `[J, M]` and makespan.

Fast and exact in pure Python for all classic benchmarks (up to ~2,000 operations).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Optional

import torch
from torch import Tensor


def _eval_full_disjunctive_graph(
    p_flat: list[int],
    job_pred: list[int],
    job_succ: list[int],
    mach_seqs: list[list[int]],
    n_ops: int,
) -> tuple[bool, int, list[int]]:
    """Evaluate acyclicity and exact earliest-start makespan over the full disjunctive graph.

    All conjunctive job-precedence arcs `(j, k-1) -> (j, k)` are ALWAYS present alongside
    the disjunctive machine-sequence arcs among already-inserted operations, guaranteeing
    no transitive job-order inversion can ever occur during insertion.
    """
    in_deg = [0] * n_ops
    mach_succ = [-1] * n_ops

    for u in range(n_ops):
        if job_pred[u] >= 0:
            in_deg[u] += 1

    for seq in mach_seqs:
        slen = len(seq)
        for idx in range(slen - 1):
            u = seq[idx]
            v = seq[idx + 1]
            mach_succ[u] = v
            in_deg[v] += 1

    starts = [0] * n_ops
    queue = [u for u in range(n_ops) if in_deg[u] == 0]
    head = 0
    visited = 0
    cmax = 0

    while head < len(queue):
        u = queue[head]
        head += 1
        visited += 1
        end_u = starts[u] + p_flat[u]
        if end_u > cmax:
            cmax = end_u

        js = job_succ[u]
        if js >= 0:
            if end_u > starts[js]:
                starts[js] = end_u
            in_deg[js] -= 1
            if in_deg[js] == 0:
                queue.append(js)

        ms = mach_succ[u]
        if ms >= 0:
            if end_u > starts[ms]:
                starts[ms] = end_u
            in_deg[ms] -= 1
            if in_deg[ms] == 0:
                queue.append(ms)

    if visited != n_ops:
        return False, 0, starts
    return True, cmax, starts


def solve_insa(instance: dict[str, Any]) -> dict[str, Any]:
    """Run classical INSA insertion heuristic on a single JSSP instance dict.

    Expects `instance["processing_times"]` `(J, M)` and `instance["machines"]` `(J, M)`.
    Returns dict with keys: `makespan`, `start` (`Tensor[J, M]`), `tardiness` (if `due_dates` present),
    `runtime_ms`, and `name`.
    """
    t0 = time.perf_counter()
    pt_t = instance["processing_times"]
    mc_t = instance["machines"]
    P = pt_t.to(torch.int64).tolist() if isinstance(pt_t, Tensor) else pt_t
    Mc = mc_t.to(torch.int64).tolist() if isinstance(mc_t, Tensor) else mc_t

    J = len(P)
    M = len(P[0])
    n_ops = J * M

    p_flat = [0] * n_ops
    op_mach = [0] * n_ops
    job_pred = [-1] * n_ops
    job_succ = [-1] * n_ops
    job_work = [sum(P[j]) for j in range(J)]

    ops_order: list[tuple[int, int, int, int, int]] = []
    for j in range(J):
        base = j * M
        for k in range(M):
            u = base + k
            p_flat[u] = int(P[j][k])
            op_mach[u] = int(Mc[j][k])
            if k > 0:
                job_pred[u] = u - 1
            if k + 1 < M:
                job_succ[u] = u + 1
            # Sort by descending processing time, then descending total job work, then (j, k).
            ops_order.append((-p_flat[u], -job_work[j], j, k, u))

    ops_order.sort()

    mach_seqs: list[list[int]] = [[] for _ in range(M)]
    final_starts = [0] * n_ops

    for _, _, _, _, u in ops_order:
        m = op_mach[u]
        seq = mach_seqs[m]

        best_pos = -1
        best_key: Optional[tuple[int, int, int]] = None
        best_starts: Optional[list[int]] = None

        # Try all insertion positions 0..len(seq) in machine m's current sequence.
        for pos in range(len(seq) + 1):
            seq.insert(pos, u)
            acyclic, cmax, st = _eval_full_disjunctive_graph(
                p_flat, job_pred, job_succ, mach_seqs, n_ops
            )
            seq.pop(pos)
            if acyclic:
                key = (cmax, st[u], pos)
                if best_key is None or key < best_key:
                    best_key = key
                    best_pos = pos
                    best_starts = st

        if best_pos < 0:
            raise RuntimeError(f"INSA found no acyclic insertion position for op {u} on machine {m}")

        seq.insert(best_pos, u)
        assert best_starts is not None
        final_starts = best_starts

    start_mat = torch.tensor(
        [[final_starts[j * M + k] for k in range(M)] for j in range(J)],
        dtype=torch.int64,
    )
    comp = [final_starts[j * M + (M - 1)] + p_flat[j * M + (M - 1)] for j in range(J)]
    cmax_exact = max(comp) if comp else 0

    out: dict[str, Any] = {
        "name": instance.get("name", "inst"),
        "makespan": int(cmax_exact),
        "start": start_mat,
        "runtime_ms": (time.perf_counter() - t0) * 1000.0,
    }
    if "due_dates" in instance and instance["due_dates"] is not None:
        due = instance["due_dates"]
        due_list = due.to(torch.int64).tolist() if isinstance(due, Tensor) else list(due)
        out["tardiness"] = int(sum(max(0, comp[j] - int(due_list[j])) for j in range(J)))
    return out


def _insa_worker(payload: dict[str, Any]) -> dict[str, Any]:
    res = solve_insa(payload)
    # Return plain Python types for fast IPC across processes.
    return {
        "name": res["name"],
        "makespan": res["makespan"],
        "runtime_ms": res["runtime_ms"],
        "tardiness": res.get("tardiness"),
    }


def solve_insa_batch(
    instances: list[dict[str, Any]],
    max_workers: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Run INSA across a list of instances in parallel using `ProcessPoolExecutor`."""
    if not instances:
        return []
    if max_workers == 1 or len(instances) == 1:
        return [
            {
                "name": r["name"],
                "makespan": r["makespan"],
                "runtime_ms": r["runtime_ms"],
                "tardiness": r.get("tardiness"),
            }
            for r in (solve_insa(inst) for inst in instances)
        ]

    payloads = [
        {
            "name": inst.get("name", f"inst_{i}"),
            "processing_times": inst["processing_times"].to(torch.int64).tolist()
            if isinstance(inst["processing_times"], Tensor)
            else inst["processing_times"],
            "machines": inst["machines"].to(torch.int64).tolist()
            if isinstance(inst["machines"], Tensor)
            else inst["machines"],
            **(
                {
                    "due_dates": inst["due_dates"].to(torch.int64).tolist()
                    if isinstance(inst["due_dates"], Tensor)
                    else list(inst["due_dates"])
                }
                if "due_dates" in inst and inst["due_dates"] is not None
                else {}
            ),
        }
        for i, inst in enumerate(instances)
    ]
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        return list(pool.map(_insa_worker, payloads))
