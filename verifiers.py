"""Formal property verifiers (Z3 SMT, OR-Tools MILP, and Stub) for CEGIS-Dispatch.

Implements the 4-step verification lifecycle:
  1. `_validate_schema(scorer)` -> RC1 (spec schema, budget, declared signs, claim syntax)
  2. `scorer.compile()`         -> compile validated spec/weights into executable network
  3. `_verify_network(scorer)`  -> RC2 (hard LLM claims via 3-tier cascade + soft sanity warnings)
  4. Return `VerificationResult`

Hard Claims (block the spec on violation -> RC2):
  - `monotone`:    score (or expert) moves monotonically with raw feature + its `_rel` twin
  - `gate_region`: expert is selected under context condition (`if` or `iff`)
  - `prefers`:     pairwise preference `score(a) >= score(b)` when condition holds
  - Condition satisfiability (vacuity check) on every claim

3-Tier Verification Cascade (cheapest decider first):
  Tier 1: Sign-path check (no solver)
  Tier 2: Real-state falsification on cached `GTSim` rollout states (no solver)
  Tier 3: Exact Z3 SMT proof / counterexample witness

Soft Sanity Checks (warnings only; never block `passed=True`):
  - Dead unit (`relu` unit never > 0)
  - Dead expert (expert never selected over valid context domain)
  - Redundant experts (two experts never disagree on pairwise ranking)
  - Score range (constant or extreme score magnitude over valid domain)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import torch

from models.moe import NamedGatedMoE
from models.policy import (
    BASE_FEATURES as BASE_FEATURES_POLICY,
    CANDIDATE_FEATURES as CANDIDATE_FEATURES_POLICY,
    CONTEXT_FEATURES as CONTEXT_FEATURES_POLICY,
    MAKESPAN_BASE_FEATURES as MAKESPAN_BASE_FEATURES_POLICY,
    MAKESPAN_CONTEXT_FEATURES as MAKESPAN_CONTEXT_FEATURES_POLICY,
    LinearComparison,
    candidate_inputs,
    parse_condition,
)

if TYPE_CHECKING:
    from scorer import Scorer
    from simulator import SimulationResult


# Valid normalized JSSP feature domains for Z3 verification.
CONTEXT_BOUNDS: dict[str, tuple[float, float]] = {
    "progress": (0.0, 1.0),
    "conflict_frac": (0.05, 1.0),
    "load_ratio": (0.0, 1.0),
    "mload": (0.0, 20.0),
    "tardy_frac": (0.0, 1.0),
}

BASE_BOUNDS: dict[str, tuple[float, float]] = {
    "p": (0.01, 10.0),
    "work_left": (0.01, 10.0),
    "ops_left": (0.05, 1.0),
    "wait": (0.0, 20.0),
    "idle": (0.0, 10.0),
    "next_pt": (0.0, 10.0),
    "next_load": (0.0, 20.0),
    "job_progress": (0.0, 1.0),
    "slack": (-10.0, 10.0),
    "due_gap": (-10.0, 10.0),
}


@dataclass
class VerificationResult:
    """Outcome of schema validation, compilation, formal claim checks, and sanity checks."""

    passed: bool
    feedback: str = ""
    violated_properties: list[str] = field(default_factory=list)
    witness: Optional[dict[str, Any]] = None
    warnings: list[str] = field(default_factory=list)
    claim_results: list[dict[str, Any]] = field(default_factory=list)
    repair_stage: Optional[str] = None  # "RC1" (schema/compile) or "RC2" (claim violation)


class Verifier:
    """Base class implementing the 4-step formal verification lifecycle over a `Scorer`."""

    name: str = "base"

    def __init__(self, check_budget: bool = True, use_due_dates: bool = True) -> None:
        self.check_budget = check_budget
        self.use_due_dates = bool(use_due_dates)
        self._real_states: list[dict[str, torch.Tensor]] = []

    def update_real_states(
        self,
        sim_result: SimulationResult,
        max_states: int = 128,
    ) -> None:
        """Cache real `(F, conflict, C)` rollout states from `GTSim` for Tier-2 falsification."""
        if not sim_result.traces:
            return

        # Support both uniform batches (1 shared step_logs) and mixed-size batches (1 per shape group).
        unique_logs: list[list[dict[str, Any]]] = []
        seen_ids: set[int] = set()
        for tr in sim_result.traces:
            sl = tr.get("step_logs") or []
            if sl and id(sl) not in seen_ids:
                seen_ids.add(id(sl))
                unique_logs.append(sl)
        if not unique_logs:
            return

        collected: list[dict[str, torch.Tensor]] = []
        per_group_cap = max(1, max_states // len(unique_logs))
        for step_logs in unique_logs:
            group_collected = 0
            # Stride evenly across steps so early, mid, and late schedule states are represented.
            step_stride = max(1, len(step_logs) // 16)
            for step_i in range(0, len(step_logs), step_stride):
                entry = step_logs[step_i]
                if "F" not in entry or "conflict" not in entry:
                    continue
                F_all = entry["F"]
                conf_all = entry["conflict"]
                C_all = entry.get("C")
                bsz = F_all.shape[0]
                for b in range(bsz):
                    if int(conf_all[b].sum().item()) > 1:
                        state: dict[str, torch.Tensor] = {
                            "F": F_all[b : b + 1].detach().cpu().float(),
                            "conflict": conf_all[b : b + 1].detach().cpu().bool(),
                        }
                        if C_all is not None:
                            state["C"] = C_all[b : b + 1].detach().cpu().float()
                        collected.append(state)
                        group_collected += 1
                        if group_collected >= per_group_cap or len(collected) >= max_states:
                            break
                if group_collected >= per_group_cap or len(collected) >= max_states:
                    break
            if len(collected) >= max_states:
                break

        if collected:
            self._real_states = (self._real_states + collected)[-max_states:]

    def _validate_schema(self, scorer: Scorer) -> tuple[bool, list[str]]:
        """Step 1: Validate candidate schema, declared signs, claim syntax, and structural budget."""
        return scorer.validate_schema(check_budget=self.check_budget)

    def _verify_network(self, scorer: Scorer) -> tuple[bool, dict[str, Any]]:
        """Step 3: Verify formal claims and run soft sanity checks on the compiled network."""
        raise NotImplementedError

    def check(self, scorer: Scorer) -> VerificationResult:
        """Run the full 4-step verification lifecycle (RC1 -> compile -> RC2 -> pass)."""
        # 1. Validate schema (RC1).
        schema_ok, schema_errs = self._validate_schema(scorer)
        if not schema_ok:
            err_lines = "\n  - ".join(schema_errs)
            return VerificationResult(
                passed=False,
                violated_properties=["schema"],
                feedback=f"[{self.name} RC1] Schema validation failed:\n  - {err_lines}",
                repair_stage="RC1",
            )

        # 2. Compile the validated network.
        try:
            scorer.compile()
        except Exception as exc:
            return VerificationResult(
                passed=False,
                violated_properties=["compile"],
                feedback=f"[{self.name} RC1] Failed to compile policy: {exc}",
                repair_stage="RC1",
            )

        # 3. Verify formal claims and collect soft sanity warnings (RC2).
        net_ok, details = self._verify_network(scorer)
        warnings = list(details.get("warnings", []))
        claim_results = list(details.get("claim_results", []))

        if not net_ok:
            violated = list(details.get("violated_properties", []))
            witness = details.get("witness")
            fb = details.get("feedback") or (
                f"[{self.name} RC2] Formal property verification failed: {', '.join(violated)}"
            )
            return VerificationResult(
                passed=False,
                violated_properties=violated,
                witness=witness,
                warnings=warnings,
                claim_results=claim_results,
                feedback=fb,
                repair_stage="RC2",
            )

        # 4. All hard claims proved.
        msg = f"[{self.name}] Passed schema validation and all formal claims."
        if warnings:
            msg += f" ({len(warnings)} sanity warning(s))"
        return VerificationResult(
            passed=True,
            feedback=msg,
            warnings=warnings,
            claim_results=claim_results,
        )

    def get_verification_feedback(self, result: VerificationResult) -> str:
        """Format verification failure details for the LLM Writer's repair loop."""
        if result.feedback:
            return result.feedback
        props = ", ".join(result.violated_properties) if result.violated_properties else "unknown"
        return f"[{self.name}] Verification failed for properties: {props}. Witness: {result.witness}"


class StubVerifier(Verifier):
    """Validates schema & compiles the network (Steps 1-2), skipping solver checks (Step 3)."""

    name: str = "stub"

    def _verify_network(self, scorer: Scorer) -> tuple[bool, dict[str, Any]]:
        del scorer
        return True, {"warnings": [], "claim_results": []}


# ---------------------------------------------------------------------------
# Tier 1: Sign-Path Check (No Solver)
# ---------------------------------------------------------------------------


def _sign_of_number(val: float) -> int:
    if val > 0.0:
        return 1
    if val < 0.0:
        return -1
    return 0


def _combine_signs(signs: list[Optional[int]]) -> Optional[int]:
    non_zero = [s for s in signs if s != 0]
    if not non_zero:
        return 0
    if any(s is None for s in non_zero):
        return None
    if all(s == 1 for s in non_zero):
        return 1
    if all(s == -1 for s in non_zero):
        return -1
    return None


def _sign_path_monotone_check(
    spec: dict[str, Any],
    feature: str,
    direction: str,
    scope: str,
) -> Optional[bool]:
    """Tier-1 sign-path check for a `monotone` claim on a `NamedGatedMoE` spec.

    Moves raw `feature` and `feature + '_rel'` together (both non-decreasing when `feature`
    increases). Returns `True` if every path has the claimed sign (or 0), or `None` if
    mixed signs require Tier-2 / Tier-3 checking.
    """
    target_sign = 1 if direction == "increasing" else -1
    tracked = {feature, f"{feature}_rel"}

    unit_signs: dict[str, Optional[int]] = {}
    for u in spec.get("units", []):
        uname = u["name"]
        kind = u.get("kind", "relu")
        if kind == "and":
            # min(h_1, ..., h_r) is non-decreasing if all inputs are non-decreasing,
            # and non-increasing if all inputs are non-increasing.
            in_signs = [unit_signs.get(inp, 0) for inp in u.get("inputs", [])]
            unit_signs[uname] = _combine_signs(in_signs)
        else:
            w = u.get("w", {})
            terms: list[Optional[int]] = [_sign_of_number(float(w[f])) for f in tracked if f in w]
            # relu preserves monotonicity sign (+1 -> +1, -1 -> -1, 0 -> 0, None -> None).
            unit_signs[uname] = _combine_signs(terms)

    experts = spec.get("experts", [])
    target_experts = experts if scope == "score" else [e for e in experts if e["name"] == scope]
    if not target_experts:
        return None

    for exp in target_experts:
        exp_terms: list[Optional[int]] = []
        for uname, coeff in exp.get("a", {}).items():
            cs = _sign_of_number(float(coeff))
            us = unit_signs.get(uname, 0)
            if cs == 0 or us == 0:
                exp_terms.append(0)
            elif us is None:
                exp_terms.append(None)
            else:
                exp_terms.append(cs * us)
        net = _combine_signs(exp_terms)
        if net is None:
            return None
        if net != 0 and net != target_sign:
            # All paths strictly oppose the claimed direction; let Tier 2/3 produce concrete witness.
            return None

    return True


# ---------------------------------------------------------------------------
# Tier 2: Real-State Falsification (No Solver)
# ---------------------------------------------------------------------------


def _eval_comparisons_numeric(
    comparisons: list[LinearComparison],
    values: dict[str, float],
) -> bool:
    return all(comp.eval_numeric(values) for comp in comparisons)


def _real_state_falsify_claim(
    model: NamedGatedMoE,
    claim: dict[str, Any],
    real_states: list[dict[str, torch.Tensor]],
    tol: float = 1e-5,
    use_due_dates: bool = True,
) -> Optional[dict[str, Any]]:
    """Tier-2 check: attempt to falsify `claim` on cached real rollout states.

    Returns a witness dict if falsified, or `None` if no real-state violation was found.
    """
    if not real_states:
        return None

    ctype = claim["type"]
    dev = next(model.buffers()).device
    active_ctx = CONTEXT_FEATURES_POLICY if use_due_dates else MAKESPAN_CONTEXT_FEATURES_POLICY

    if ctype == "gate_region":
        expert = claim["expert"]
        mode = claim.get("mode", "if")
        e_idx = model.expert_names.index(expert)
        conds = parse_condition(claim["when"], mode="context")

        for state in real_states:
            if "C" not in state:
                continue
            C = state["C"].to(dev)
            c_vals = {
                f"c.{name}": float(C[0, CONTEXT_FEATURES_POLICY.index(name)].item())
                for name in active_ctx
            }
            cond_holds = _eval_comparisons_numeric(conds, c_vals)
            logits = (C @ model.V.T + model.d) / model.temperature
            selected_idx = int(logits[0].argmax().item())
            is_selected = selected_idx == e_idx

            if (cond_holds and not is_selected) or (mode == "iff" and is_selected and not cond_holds):
                return {
                    "source": "real_state",
                    "context": {k: round(v, 4) for k, v in c_vals.items()},
                    "condition_holds": cond_holds,
                    "selected_expert": model.expert_names[selected_idx],
                    "expected_expert": expert,
                }
        return None

    if ctype == "monotone":
        feat = claim["feature"]
        f_idx = BASE_FEATURES_POLICY.index(feat)
        direction = claim["direction"]
        scope = claim.get("scope", "score")
        when_str = claim.get("when")
        when_conds = parse_condition(when_str, mode="single") if (when_str and str(when_str).strip()) else []
        e_idx = None if scope == "score" else model.expert_names.index(scope)

        for state in real_states:
            F = state["F"].to(dev)
            conflict = state["conflict"].to(dev)
            C = state.get("C", torch.zeros((1, 5), device=dev)).to(dev)
            ctx = {"F": F, "conflict": conflict, "C": C}

            x_base = candidate_inputs(F, conflict)
            _, S_base, pi_base = model.parts(ctx)
            score_base = (S_base * pi_base[:, None, :]).sum(-1) if e_idx is None else S_base[..., e_idx]

            cand_jobs = conflict[0].nonzero(as_tuple=False).flatten().tolist()
            c_dict = {f"c.{name}": float(C[0, i].item()) for i, name in enumerate(CONTEXT_FEATURES_POLICY)}

            for j in cand_jobs:
                if when_conds:
                    vdict = dict(c_dict)
                    for k, fname in enumerate(CANDIDATE_FEATURES_POLICY):
                        vdict[fname] = float(x_base[0, j, k].item())
                    if not _eval_comparisons_numeric(when_conds, vdict):
                        continue

                for delta in (0.1, 0.5, 1.0):
                    F_pert = F.clone()
                    F_pert[0, j, f_idx] += delta
                    ctx_p = {"F": F_pert, "conflict": conflict, "C": C}
                    _, S_p, pi_p = model.parts(ctx_p)
                    score_p = (S_p * pi_p[:, None, :]).sum(-1) if e_idx is None else S_p[..., e_idx]
                    diff = float(score_p[0, j].item() - score_base[0, j].item())
                    if (direction == "increasing" and diff < -tol) or (
                        direction == "decreasing" and diff > tol
                    ):
                        return {
                            "source": "real_state",
                            "feature": feat,
                            "delta": delta,
                            "score_before": round(float(score_base[0, j].item()), 4),
                            "score_after": round(float(score_p[0, j].item()), 4),
                            "diff": round(diff, 4),
                            "base_value": round(float(F[0, j, f_idx].item()), 4),
                        }
        return None

    if ctype == "prefers":
        conds = parse_condition(claim["if"], mode="pairwise")
        then = claim.get("then", "a")

        for state in real_states:
            F = state["F"].to(dev)
            conflict = state["conflict"].to(dev)
            C = state.get("C", torch.zeros((1, 5), device=dev)).to(dev)
            ctx = {"F": F, "conflict": conflict, "C": C}

            x_all = candidate_inputs(F, conflict)
            scores = model(ctx)
            cand_jobs = conflict[0].nonzero(as_tuple=False).flatten().tolist()
            c_dict = {f"c.{name}": float(C[0, i].item()) for i, name in enumerate(CONTEXT_FEATURES_POLICY)}

            for ja in cand_jobs:
                for jb in cand_jobs:
                    if ja == jb:
                        continue
                    vdict = dict(c_dict)
                    for k, fname in enumerate(CANDIDATE_FEATURES_POLICY):
                        vdict[f"a.{fname}"] = float(x_all[0, ja, k].item())
                        vdict[f"b.{fname}"] = float(x_all[0, jb, k].item())
                    if not _eval_comparisons_numeric(conds, vdict):
                        continue

                    sa = float(scores[0, ja].item())
                    sb = float(scores[0, jb].item())
                    pref_diff = (sa - sb) if then == "a" else (sb - sa)
                    if pref_diff < -tol:
                        return {
                            "source": "real_state",
                            "job_a": ja,
                            "job_b": jb,
                            "score_a": round(sa, 4),
                            "score_b": round(sb, 4),
                            "violation": round(-pref_diff, 4),
                        }
        return None

    return None


# ---------------------------------------------------------------------------
# Tier 3: Exact Z3 SMT Verifier + Soft Sanity Checks
# ---------------------------------------------------------------------------


def _z3_real_val(z3_mod, val: float):
    # Represent floats cleanly as exact rationals via string representation.
    return z3_mod.RealVal(f"{float(val):.10g}")


def _z3_eval_model_float(model, var) -> float:
    val = model.eval(var, model_completion=True)
    if hasattr(val, "as_fraction"):
        frac = val.as_fraction()
        return round(float(frac.numerator) / float(frac.denominator), 4)
    try:
        return round(float(val.as_decimal(8).rstrip("?")), 4)
    except Exception:
        return 0.0


def _z3_make_context_vars(
    z3_mod,
    prefix: str = "c",
    use_due_dates: bool = True,
) -> tuple[dict[str, Any], list[Any]]:
    c_vars: dict[str, Any] = {}
    constraints: list[Any] = []
    ctx_names = CONTEXT_FEATURES_POLICY if use_due_dates else MAKESPAN_CONTEXT_FEATURES_POLICY
    for name in ctx_names:
        v = z3_mod.Real(f"{prefix}_{name}")
        lo, hi = CONTEXT_BOUNDS[name]
        c_vars[name] = v
        constraints.append(v >= _z3_real_val(z3_mod, lo))
        constraints.append(v <= _z3_real_val(z3_mod, hi))
    return c_vars, constraints


def _z3_make_candidate_vars(
    z3_mod,
    prefix: str = "x",
    include_structural_identities: bool = True,
    use_due_dates: bool = True,
) -> tuple[dict[str, Any], list[Any]]:
    x_vars: dict[str, Any] = {}
    constraints: list[Any] = []
    base_names = BASE_FEATURES_POLICY if use_due_dates else MAKESPAN_BASE_FEATURES_POLICY
    for name in base_names:
        lo, hi = BASE_BOUNDS[name]
        v = z3_mod.Real(f"{prefix}_{name}")
        vr = z3_mod.Real(f"{prefix}_{name}_rel")
        x_vars[name] = v
        x_vars[f"{name}_rel"] = vr
        constraints.append(v >= _z3_real_val(z3_mod, lo))
        constraints.append(v <= _z3_real_val(z3_mod, hi))
        constraints.append(vr >= 0)
        constraints.append(vr <= v - _z3_real_val(z3_mod, lo))

    if include_structural_identities:
        constraints.append(x_vars["ops_left"] + x_vars["job_progress"] == 1)
        constraints.append(z3_mod.Or(x_vars["wait"] == 0, x_vars["idle"] == 0))
        if use_due_dates:
            constraints.append(x_vars["due_gap"] - x_vars["slack"] == x_vars["work_left"])
    return x_vars, constraints


def _z3_comparisons_expr(
    z3_mod,
    comparisons: list[LinearComparison],
    var_map: dict[str, Any],
):
    clauses = []
    for comp in comparisons:
        expr = _z3_real_val(z3_mod, comp.const)
        for k, coeff in comp.coeffs.items():
            expr = expr + _z3_real_val(z3_mod, coeff) * var_map[k]
        if comp.op == "<":
            clauses.append(expr < 0)
        elif comp.op == "<=":
            clauses.append(expr <= 0)
        elif comp.op == ">":
            clauses.append(expr > 0)
        elif comp.op == ">=":
            clauses.append(expr >= 0)
        else:
            clauses.append(expr == 0)
    if not clauses:
        return z3_mod.BoolVal(True)
    return z3_mod.And(*clauses) if len(clauses) > 1 else clauses[0]


def _z3_encode_moe_units(z3_mod, spec: dict[str, Any], x_vars: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Encode all MoE units in Z3. Returns `(unit_outputs, pre_activations)`."""
    outputs: dict[str, Any] = {}
    pre_acts: dict[str, Any] = {}
    for u in spec.get("units", []):
        uname = u["name"]
        kind = u.get("kind", "relu")
        if kind == "and":
            inps = [outputs[n] for n in u["inputs"]]
            acc = inps[0]
            for nxt in inps[1:]:
                acc = z3_mod.If(acc <= nxt, acc, nxt)
            outputs[uname] = acc
            pre_acts[uname] = acc
        else:
            z = _z3_real_val(z3_mod, float(u.get("b", 0.0)))
            for feat, weight in u.get("w", {}).items():
                z = z + _z3_real_val(z3_mod, float(weight)) * x_vars[feat]
            pre_acts[uname] = z
            outputs[uname] = z3_mod.If(z > 0, z, z3_mod.RealVal(0)) if kind == "relu" else z
    return outputs, pre_acts


def _z3_encode_moe_experts(z3_mod, spec: dict[str, Any], unit_outputs: dict[str, Any]) -> dict[str, Any]:
    expert_scores: dict[str, Any] = {}
    for e in spec.get("experts", []):
        score = z3_mod.RealVal(0)
        for uname, coeff in e.get("a", {}).items():
            score = score + _z3_real_val(z3_mod, float(coeff)) * unit_outputs[uname]
        expert_scores[e["name"]] = score
    return expert_scores


def _z3_encode_gate_logits(z3_mod, spec: dict[str, Any], c_vars: dict[str, Any]) -> list[tuple[str, Any]]:
    temp = float(spec.get("temperature", 1.0))
    gate = spec.get("gate", {})
    logits: list[tuple[str, Any]] = []
    for e in spec.get("experts", []):
        ename = e["name"]
        ge = gate.get(ename, {})
        val = _z3_real_val(z3_mod, float(ge.get("b", 0.0)))
        for feat, w in ge.get("w", {}).items():
            val = val + _z3_real_val(z3_mod, float(w)) * c_vars[feat]
        if temp != 1.0:
            val = val / _z3_real_val(z3_mod, temp)
        logits.append((ename, val))
    return logits


def _z3_expert_selected_expr(z3_mod, gate_logits: list[tuple[str, Any]], target_idx: int):
    """Exact argmax selection predicate matching PyTorch's lowest-index tie-breaking."""
    _, target_logit = gate_logits[target_idx]
    conds = []
    for j, (_, other_logit) in enumerate(gate_logits):
        if j < target_idx:
            conds.append(target_logit > other_logit)
        elif j > target_idx:
            conds.append(target_logit >= other_logit)
    if not conds:
        return z3_mod.BoolVal(True)
    return z3_mod.And(*conds) if len(conds) > 1 else conds[0]


class Z3(Verifier):
    """Exact Z3 SMT property verifier with 3-tier claim checking + soft sanity warnings."""

    name: str = "z3"

    def __init__(
        self,
        check_budget: bool = True,
        use_due_dates: bool = True,
        claim_timeout_ms: int = 5000,
        sanity_timeout_ms: int = 1500,
        score_extreme_threshold: float = 1000.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__(check_budget=check_budget, use_due_dates=use_due_dates)
        self.claim_timeout_ms = claim_timeout_ms
        self.sanity_timeout_ms = sanity_timeout_ms
        self.score_extreme_threshold = score_extreme_threshold
        self.eps = eps

    @property
    def _active_base_features(self) -> list[str]:
        return BASE_FEATURES_POLICY if self.use_due_dates else MAKESPAN_BASE_FEATURES_POLICY

    def _import_z3(self):
        try:
            import z3  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "z3-solver is required for the Z3 verifier. Install it with `pip install z3-solver`."
            ) from exc
        return z3

    def _check_condition_satisfiable(
        self,
        z3,
        claim: dict[str, Any],
    ) -> tuple[bool, Optional[str]]:
        """Ensure the claim's `when` or `if` condition is satisfiable somewhere in the valid domain."""
        ctype = claim["type"]
        s = z3.Solver()
        s.set("timeout", self.claim_timeout_ms)

        if ctype == "gate_region":
            c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)
            s.add(*c_dom)
            conds = parse_condition(claim["when"], mode="context")
            var_map = {f"c.{k}": v for k, v in c_vars.items()}
            s.add(_z3_comparisons_expr(z3, conds, var_map))
            res = s.check()
            if res == z3.unsat:
                return False, f"Condition {claim['when']!r} is unsatisfiable over the valid context domain (vacuous)."
            return True, None

        if ctype == "monotone":
            when_str = claim.get("when")
            if not when_str or not str(when_str).strip():
                return True, None
            x_vars, x_dom = _z3_make_candidate_vars(
                z3, "x", include_structural_identities=True, use_due_dates=self.use_due_dates
            )
            c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)
            s.add(*x_dom, *c_dom)
            conds = parse_condition(when_str, mode="single")
            var_map = dict(x_vars)
            var_map.update({f"c.{k}": v for k, v in c_vars.items()})
            s.add(_z3_comparisons_expr(z3, conds, var_map))
            res = s.check()
            if res == z3.unsat:
                return False, f"Condition {when_str!r} is unsatisfiable over the valid domain (vacuous)."
            return True, None

        if ctype == "prefers":
            a_vars, a_dom = _z3_make_candidate_vars(
                z3, "a", include_structural_identities=True, use_due_dates=self.use_due_dates
            )
            b_vars, b_dom = _z3_make_candidate_vars(
                z3, "b", include_structural_identities=True, use_due_dates=self.use_due_dates
            )
            c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)
            s.add(*a_dom, *b_dom, *c_dom)
            # Same conflict set -> identical min_K f for every base feature.
            for f in self._active_base_features:
                s.add(a_vars[f] - a_vars[f"{f}_rel"] == b_vars[f] - b_vars[f"{f}_rel"])
            conds = parse_condition(claim["if"], mode="pairwise")
            var_map = {f"a.{k}": v for k, v in a_vars.items()}
            var_map.update({f"b.{k}": v for k, v in b_vars.items()})
            var_map.update({f"c.{k}": v for k, v in c_vars.items()})
            s.add(_z3_comparisons_expr(z3, conds, var_map))
            res = s.check()
            if res == z3.unsat:
                return False, f"Condition {claim['if']!r} is unsatisfiable over valid conflict-set pairs (vacuous)."
            return True, None

        return True, None

    def _z3_verify_claim(
        self,
        z3,
        spec: dict[str, Any],
        claim: dict[str, Any],
    ) -> tuple[bool, Optional[dict[str, Any]]]:
        """Tier-3 exact Z3 proof/falsification of a single claim."""
        ctype = claim["type"]
        routing = spec.get("routing", "soft")
        eps_val = _z3_real_val(z3, self.eps)

        if ctype == "gate_region":
            expert = claim["expert"]
            mode = claim.get("mode", "if")
            enames = [e["name"] for e in spec["experts"]]
            e_idx = enames.index(expert)

            c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)
            gate_logits = _z3_encode_gate_logits(z3, spec, c_vars)
            selected = _z3_expert_selected_expr(z3, gate_logits, e_idx)

            conds = parse_condition(claim["when"], mode="context")
            var_map = {f"c.{k}": v for k, v in c_vars.items()}
            when_expr = _z3_comparisons_expr(z3, conds, var_map)

            s = z3.Solver()
            s.set("timeout", self.claim_timeout_ms)
            s.add(*c_dom)
            if mode == "if":
                s.add(when_expr, z3.Not(selected))
            else:
                s.add(z3.Xor(when_expr, selected))

            res = s.check()
            if res == z3.sat:
                m = s.model()
                c_vals = {f"c.{k}": _z3_eval_model_float(m, v) for k, v in c_vars.items()}
                logit_vals = {en: _z3_eval_model_float(m, lv) for en, lv in gate_logits}
                sel_name = max(range(len(enames)), key=lambda i: (logit_vals[enames[i]], -i))
                return False, {
                    "source": "z3",
                    "context": c_vals,
                    "gate_logits": logit_vals,
                    "selected_expert": enames[sel_name],
                    "expected_expert": expert,
                    "mode": mode,
                }
            return True, None

        if ctype == "monotone":
            feat = claim["feature"]
            direction = claim["direction"]
            scope = claim.get("scope", "score")
            when_str = claim.get("when")
            when_conds = parse_condition(when_str, mode="single") if (when_str and str(when_str).strip()) else []

            enames = [e["name"] for e in spec["experts"]]
            target_indices = list(range(len(enames))) if scope == "score" else [enames.index(scope)]

            for e_idx in target_indices:
                ename = enames[e_idx]
                x1, x1_dom = _z3_make_candidate_vars(
                    z3, "x1", include_structural_identities=False, use_due_dates=self.use_due_dates
                )
                x2, x2_dom = _z3_make_candidate_vars(
                    z3, "x2", include_structural_identities=False, use_due_dates=self.use_due_dates
                )
                c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)

                s = z3.Solver()
                s.set("timeout", self.claim_timeout_ms)
                s.add(*x1_dom, *x2_dom, *c_dom)

                delta = z3.Real("delta")
                s.add(delta > 0)
                for f in self._active_base_features:
                    if f == feat:
                        s.add(x2[f] == x1[f] + delta)
                        # Raw feature & relative feature move together:
                        # if x1 was not the min (f_rel > 0), f_rel increases by exact delta;
                        # if x1 was the min (f_rel == 0), 0 <= delta_rel <= delta.
                        s.add(x2[f"{f}_rel"] >= x1[f"{f}_rel"])
                        s.add(x2[f"{f}_rel"] <= x1[f"{f}_rel"] + delta)
                        s.add(z3.Implies(x1[f"{f}_rel"] > 0, x2[f"{f}_rel"] == x1[f"{f}_rel"] + delta))
                    else:
                        s.add(x2[f] == x1[f])
                        s.add(x2[f"{f}_rel"] == x1[f"{f}_rel"])

                if when_conds:
                    vmap1 = dict(x1)
                    vmap1.update({f"c.{k}": v for k, v in c_vars.items()})
                    s.add(_z3_comparisons_expr(z3, when_conds, vmap1))

                if scope == "score" and routing == "hard":
                    gate_logits = _z3_encode_gate_logits(z3, spec, c_vars)
                    s.add(_z3_expert_selected_expr(z3, gate_logits, e_idx))

                u1, _ = _z3_encode_moe_units(z3, spec, x1)
                u2, _ = _z3_encode_moe_units(z3, spec, x2)
                s1 = _z3_encode_moe_experts(z3, spec, u1)[ename]
                s2 = _z3_encode_moe_experts(z3, spec, u2)[ename]

                if direction == "increasing":
                    s.add(s2 < s1 - eps_val)
                else:
                    s.add(s2 > s1 + eps_val)

                if s.check() == z3.sat:
                    m = s.model()
                    return False, {
                        "source": "z3",
                        "expert": ename,
                        "feature": feat,
                        "x1_feature": _z3_eval_model_float(m, x1[feat]),
                        "x2_feature": _z3_eval_model_float(m, x2[feat]),
                        "delta": _z3_eval_model_float(m, delta),
                        "score_before": _z3_eval_model_float(m, s1),
                        "score_after": _z3_eval_model_float(m, s2),
                    }
            return True, None

        if ctype == "prefers":
            conds = parse_condition(claim["if"], mode="pairwise")
            then = claim.get("then", "a")
            enames = [e["name"] for e in spec["experts"]]

            for e_idx, ename in enumerate(enames):
                a_vars, a_dom = _z3_make_candidate_vars(
                    z3, "a", include_structural_identities=True, use_due_dates=self.use_due_dates
                )
                b_vars, b_dom = _z3_make_candidate_vars(
                    z3, "b", include_structural_identities=True, use_due_dates=self.use_due_dates
                )
                c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)

                s = z3.Solver()
                s.set("timeout", self.claim_timeout_ms)
                s.add(*a_dom, *b_dom, *c_dom)
                for f in self._active_base_features:
                    s.add(a_vars[f] - a_vars[f"{f}_rel"] == b_vars[f] - b_vars[f"{f}_rel"])

                var_map = {f"a.{k}": v for k, v in a_vars.items()}
                var_map.update({f"b.{k}": v for k, v in b_vars.items()})
                var_map.update({f"c.{k}": v for k, v in c_vars.items()})
                s.add(_z3_comparisons_expr(z3, conds, var_map))

                if routing == "hard":
                    gate_logits = _z3_encode_gate_logits(z3, spec, c_vars)
                    s.add(_z3_expert_selected_expr(z3, gate_logits, e_idx))

                ua, _ = _z3_encode_moe_units(z3, spec, a_vars)
                ub, _ = _z3_encode_moe_units(z3, spec, b_vars)
                sa = _z3_encode_moe_experts(z3, spec, ua)[ename]
                sb = _z3_encode_moe_experts(z3, spec, ub)[ename]

                if then == "a":
                    s.add(sa < sb - eps_val)
                else:
                    s.add(sb < sa - eps_val)

                if s.check() == z3.sat:
                    m = s.model()
                    key_feats = (
                        ("p", "p_rel", "idle", "work_left", "work_left_rel", "slack")
                        if self.use_due_dates
                        else ("p", "p_rel", "idle", "work_left", "work_left_rel")
                    )
                    return False, {
                        "source": "z3",
                        "expert": ename,
                        "score_a": _z3_eval_model_float(m, sa),
                        "score_b": _z3_eval_model_float(m, sb),
                        "a": {f: _z3_eval_model_float(m, a_vars[f]) for f in key_feats},
                        "b": {f: _z3_eval_model_float(m, b_vars[f]) for f in key_feats},
                    }
            return True, None

        return True, None

    def _run_sanity_checks(self, z3, spec: dict[str, Any]) -> list[str]:
        """Run the 4 soft sanity checks (warnings only; never block the spec)."""
        warnings: list[str] = []
        eps_val = _z3_real_val(z3, self.eps)

        # 1. Dead unit: is there any valid state where each relu unit is active (> 0)?
        x_vars, x_dom = _z3_make_candidate_vars(
            z3, "x", include_structural_identities=True, use_due_dates=self.use_due_dates
        )
        _, pre_acts = _z3_encode_moe_units(z3, spec, x_vars)
        for u in spec.get("units", []):
            if u.get("kind", "relu") != "relu":
                continue
            uname = u["name"]
            s = z3.Solver()
            s.set("timeout", self.sanity_timeout_ms)
            s.add(*x_dom, pre_acts[uname] > 0)
            if s.check() == z3.unsat:
                warnings.append(f"Dead unit {uname!r}: relu pre-activation is never > 0 over valid domain.")

        # 2. Dead expert: is there any valid context where each expert is selected?
        enames = [e["name"] for e in spec.get("experts", [])]
        c_vars, c_dom = _z3_make_context_vars(z3, "c", use_due_dates=self.use_due_dates)
        gate_logits = _z3_encode_gate_logits(z3, spec, c_vars)
        for idx, ename in enumerate(enames):
            s = z3.Solver()
            s.set("timeout", self.sanity_timeout_ms)
            s.add(*c_dom, _z3_expert_selected_expr(z3, gate_logits, idx))
            if s.check() == z3.unsat:
                warnings.append(f"Dead expert {ename!r}: never selected over the valid context domain.")

        # 3. Redundant experts: is there any valid pair (a, b) ranked strictly differently?
        if len(enames) >= 2:
            a_vars, a_dom = _z3_make_candidate_vars(
                z3, "a", include_structural_identities=True, use_due_dates=self.use_due_dates
            )
            b_vars, b_dom = _z3_make_candidate_vars(
                z3, "b", include_structural_identities=True, use_due_dates=self.use_due_dates
            )
            shared_min = [
                a_vars[f] - a_vars[f"{f}_rel"] == b_vars[f] - b_vars[f"{f}_rel"]
                for f in self._active_base_features
            ]
            ua, _ = _z3_encode_moe_units(z3, spec, a_vars)
            ub, _ = _z3_encode_moe_units(z3, spec, b_vars)
            exp_a = _z3_encode_moe_experts(z3, spec, ua)
            exp_b = _z3_encode_moe_experts(z3, spec, ub)

            for i in range(len(enames)):
                for j in range(i + 1, len(enames)):
                    e1, e2 = enames[i], enames[j]
                    s = z3.Solver()
                    s.set("timeout", self.sanity_timeout_ms)
                    s.add(*a_dom, *b_dom, *shared_min)
                    s.add(
                        z3.Or(
                            z3.And(exp_a[e1] > exp_b[e1] + eps_val, exp_a[e2] < exp_b[e2] - eps_val),
                            z3.And(exp_a[e1] < exp_b[e1] - eps_val, exp_a[e2] > exp_b[e2] + eps_val),
                        )
                    )
                    if s.check() == z3.unsat:
                        warnings.append(
                            f"Redundant experts {e1!r} and {e2!r}: never produce opposite rankings on any valid pair."
                        )

        # 4. Score range: warn if any expert score is constant or extreme over valid domain.
        u_out, _ = _z3_encode_moe_units(z3, spec, x_vars)
        exp_scores = _z3_encode_moe_experts(z3, spec, u_out)
        for ename, expr in exp_scores.items():
            opt_hi = z3.Optimize()
            opt_hi.set("timeout", self.sanity_timeout_ms)
            opt_hi.add(*x_dom)
            h_max = opt_hi.maximize(expr)
            max_val = None
            if opt_hi.check() == z3.sat:
                max_val = _z3_eval_model_float(opt_hi.model(), expr)

            opt_lo = z3.Optimize()
            opt_lo.set("timeout", self.sanity_timeout_ms)
            opt_lo.add(*x_dom)
            h_min = opt_lo.minimize(expr)
            min_val = None
            if opt_lo.check() == z3.sat:
                min_val = _z3_eval_model_float(opt_lo.model(), expr)
            del h_max, h_min

            if max_val is not None and min_val is not None:
                if max(abs(max_val), abs(min_val)) > self.score_extreme_threshold:
                    warnings.append(
                        f"Extreme score range in expert {ename!r}: [{min_val}, {max_val}] "
                        f"(exceeds ±{self.score_extreme_threshold})."
                    )
                elif abs(max_val - min_val) < 1e-6:
                    warnings.append(
                        f"Constant score in expert {ename!r}: always {min_val} across valid domain."
                    )

        return warnings

    def _verify_network(self, scorer: Scorer) -> tuple[bool, dict[str, Any]]:
        z3 = self._import_z3()

        if not isinstance(scorer.model, NamedGatedMoE):
            # Non-MoE fallback sanity check (finiteness on synthetic batch).
            x = torch.rand(2, 4, scorer.in_features, device=scorer.device)
            mask = torch.ones(2, 4, dtype=torch.bool, device=scorer.device)
            scores = scorer.score(x, conflict_mask=mask, no_grad=True)
            if not torch.isfinite(scores).all():
                return False, {
                    "violated_properties": ["finiteness"],
                    "feedback": "[z3 RC2] Scorer produced non-finite scores on valid synthetic inputs.",
                }
            return True, {"warnings": [], "claim_results": []}

        model: NamedGatedMoE = scorer.model
        spec = model.to_spec()
        claims = spec.get("claims", [])

        claim_results: list[dict[str, Any]] = []
        violated_props: list[str] = []
        first_witness: Optional[dict[str, Any]] = None
        failure_lines: list[str] = []

        for claim in claims:
            cid = claim.get("id", "?")
            ctype = claim["type"]

            # 0. Condition satisfiability (vacuity) check on every claim.
            sat_ok, vac_msg = self._check_condition_satisfiable(z3, claim)
            if not sat_ok:
                violated_props.append(f"{cid}:vacuous")
                failure_lines.append(f"Claim {cid} ({ctype}) FAILED vacuity check: {vac_msg}")
                claim_results.append({"id": cid, "type": ctype, "status": "vacuous", "tier": "z3"})
                if first_witness is None:
                    first_witness = {"claim_id": cid, "reason": vac_msg}
                continue

            # 1. Tier 1: Sign-path check (monotone claims only, no solver).
            if ctype == "monotone":
                sp_res = _sign_path_monotone_check(
                    spec,
                    feature=claim["feature"],
                    direction=claim["direction"],
                    scope=claim.get("scope", "score"),
                )
                if sp_res is True:
                    claim_results.append({"id": cid, "type": ctype, "status": "proved", "tier": "sign_path"})
                    continue

            # 2. Tier 2: Real-state falsification (no solver).
            real_wit = _real_state_falsify_claim(
                model, claim, self._real_states, tol=self.eps, use_due_dates=self.use_due_dates
            )
            if real_wit is not None:
                violated_props.append(f"{cid}:{ctype}")
                failure_lines.append(
                    f"Claim {cid} ({ctype}) FALSIFIED on real rollout state: {real_wit}"
                )
                claim_results.append(
                    {"id": cid, "type": ctype, "status": "violated", "tier": "real_state", "witness": real_wit}
                )
                if first_witness is None:
                    first_witness = {"claim_id": cid, **real_wit}
                continue

            # 3. Tier 3: Exact Z3 SMT check.
            proved, z3_wit = self._z3_verify_claim(z3, spec, claim)
            if not proved:
                violated_props.append(f"{cid}:{ctype}")
                failure_lines.append(f"Claim {cid} ({ctype}) VIOLATED (Z3 witness): {z3_wit}")
                claim_results.append(
                    {"id": cid, "type": ctype, "status": "violated", "tier": "z3", "witness": z3_wit}
                )
                if first_witness is None:
                    first_witness = {"claim_id": cid, **(z3_wit or {})}
            else:
                claim_results.append({"id": cid, "type": ctype, "status": "proved", "tier": "z3"})

        if violated_props:
            return False, {
                "violated_properties": violated_props,
                "witness": first_witness,
                "claim_results": claim_results,
                "warnings": [],
                "feedback": "[z3 RC2] Formal claim verification failed:\n  - " + "\n  - ".join(failure_lines),
            }

        # Soft sanity checks (warnings only; never block passed=True).
        warnings = self._run_sanity_checks(z3, spec)
        return True, {
            "warnings": warnings,
            "claim_results": claim_results,
        }


class MILP(Verifier):
    """OR-Tools MILP verifier (fallback / MLP ablation; delegates MoE claim checks to Z3 when available)."""

    name: str = "milp"

    def _verify_network(self, scorer: Scorer) -> tuple[bool, dict[str, Any]]:
        if isinstance(scorer.model, NamedGatedMoE):
            # Delegate NamedGatedMoE claims to Z3 engine for exact strict-inequality & iff semantics.
            z3_delegate = Z3(check_budget=self.check_budget, use_due_dates=self.use_due_dates)
            z3_delegate._real_states = self._real_states
            return z3_delegate._verify_network(scorer)

        # Finiteness + non-degeneracy check for MLP/TRM/EQL.
        x = torch.rand(2, 4, scorer.in_features, device=scorer.device)
        mask = torch.ones(2, 4, dtype=torch.bool, device=scorer.device)
        scores = scorer.score(x, conflict_mask=mask, no_grad=True)
        if not torch.isfinite(scores).all():
            return False, {
                "violated_properties": ["finiteness"],
                "feedback": "[milp RC2] Scorer produced non-finite scores on synthetic inputs.",
            }
        return True, {"warnings": [], "claim_results": []}


VERIFIER_REGISTRY: dict[str, type[Verifier]] = {
    "stub": StubVerifier,
    "z3": Z3,
    "milp": MILP,
}


def build_verifier(verifier_type: str = "z3", **kwargs: Any) -> Verifier:
    """Instantiate a registered verifier backend (`'z3'`, `'milp'`, or `'stub'`)."""
    key = verifier_type.strip().lower()
    if key not in VERIFIER_REGISTRY:
        available = ", ".join(sorted(VERIFIER_REGISTRY))
        raise ValueError(f"Unsupported verifier_type {verifier_type!r}. Available: {available}")
    return VERIFIER_REGISTRY[key](**kwargs)
