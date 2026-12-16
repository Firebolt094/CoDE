"""
Shared base for the learned scorer architectures (BasicMLP, NamedGatedMoE, EQL).

Every policy has one interface:

    scores = policy(ctx)          # [B, J]; higher = dispatch first

`ctx` must contain:
    "F"        [B, J, 10]  per-candidate features produced by simulate()
    "conflict" [B, J]      bool mask of the GT conflict set
    "C"        [B, 5]      per-decision context features (context_features())

Every policy can be exported to / rebuilt from a JSON-able spec
(`to_spec()` / `from_spec()`), which is the format the LLM reads and writes.
"""

from dataclasses import dataclass
import re
from typing import Literal

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# Feature names
# ---------------------------------------------------------------------------
BASE_FEATURES = ["p", "work_left", "ops_left", "wait", "idle", "next_pt",
                 "next_load", "job_progress", "slack", "due_gap"]           # = simulate()'s F columns
REL_FEATURES = [f + "_rel" for f in BASE_FEATURES]                          # F minus min over conflict set
CANDIDATE_FEATURES = BASE_FEATURES + REL_FEATURES                           # 20 per-candidate inputs
CONTEXT_FEATURES = ["progress", "conflict_frac", "load_ratio", "mload", "tardy_frac"]

DUE_DATE_CANDIDATE_BASE = ["slack", "due_gap"]
DUE_DATE_CANDIDATE_FEATURES = DUE_DATE_CANDIDATE_BASE + [f + "_rel" for f in DUE_DATE_CANDIDATE_BASE]
DUE_DATE_CONTEXT_FEATURES = ["tardy_frac"]
MAKESPAN_BASE_FEATURES = [f for f in BASE_FEATURES if f not in DUE_DATE_CANDIDATE_BASE]
MAKESPAN_REL_FEATURES = [f + "_rel" for f in MAKESPAN_BASE_FEATURES]
MAKESPAN_CANDIDATE_FEATURES = MAKESPAN_BASE_FEATURES + MAKESPAN_REL_FEATURES
MAKESPAN_CONTEXT_FEATURES = [f for f in CONTEXT_FEATURES if f not in DUE_DATE_CONTEXT_FEATURES]

_CANDIDATE_SET = set(CANDIDATE_FEATURES)
_CONTEXT_SET = set(CONTEXT_FEATURES)

_TOKEN_RE = re.compile(
    r"\s*(?:(<=|>=|==|<|>|=|\+|-|\*)|"
    r"((?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)|"
    r"([A-Za-z_][A-Za-z0-9_.]*))"
)


@dataclass(frozen=True)
class LinearComparison:
    """Normalized linear comparison: `sum(coeffs[k] * var[k]) + const <op> 0`."""

    coeffs: dict[str, float]
    const: float
    op: Literal["<", "<=", ">", ">=", "="]
    raw: str = ""

    def eval_numeric(self, values: dict[str, float], tol: float = 1e-9) -> bool:
        val = self.const + sum(c * values[k] for k, c in self.coeffs.items())
        if self.op == "<":
            return val < -tol
        if self.op == "<=":
            return val <= tol
        if self.op == ">":
            return val > tol
        if self.op == ">=":
            return val >= -tol
        return abs(val) <= tol


def _validate_var_name(name: str, mode: Literal["single", "context", "pairwise"]) -> str:
    if name.startswith("c."):
        feat = name[2:]
        if feat not in _CONTEXT_SET:
            raise ValueError(f"Unknown context feature {name!r}")
        return name
    if mode == "context":
        if name in _CONTEXT_SET:
            return f"c.{name}"
        raise ValueError(
            f"Context condition expected c.<context_feature> (one of {CONTEXT_FEATURES}), got {name!r}"
        )
    if mode == "single":
        if name in _CANDIDATE_SET:
            return name
        raise ValueError(
            f"Single-candidate condition expected candidate feature or c.<context>, got {name!r}"
        )
    if mode == "pairwise":
        if name.startswith(("a.", "b.")):
            feat = name[2:]
            if feat not in _CANDIDATE_SET:
                raise ValueError(f"Unknown candidate feature {name!r}")
            return name
        raise ValueError(
            f"Pairwise condition expected a.<feat>, b.<feat>, or c.<context>, got {name!r}"
        )
    raise ValueError(f"Unsupported condition mode: {mode!r}")


def _tokenize_linear_expr(expr: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    pos = 0
    n = len(expr)
    while pos < n:
        if expr[pos].isspace():
            pos += 1
            continue
        m = _TOKEN_RE.match(expr, pos)
        if not m:
            raise ValueError(f"Unexpected token at position {pos} in condition: {expr!r}")
        op_tok, num_tok, id_tok = m.groups()
        if op_tok is not None:
            tokens.append(("OP", op_tok))
        elif num_tok is not None:
            tokens.append(("NUM", num_tok))
        else:
            tokens.append(("ID", id_tok))
        pos = m.end()
    return tokens


def _parse_linear_term(
    tokens: list[tuple[str, str]],
    mode: Literal["single", "context", "pairwise"],
) -> tuple[dict[str, float], float]:
    """Parse `term := number | feature | number * feature | term + term | term - term`."""
    if not tokens:
        raise ValueError("Empty expression side in linear comparison")

    coeffs: dict[str, float] = {}
    const = 0.0
    idx = 0
    n = len(tokens)
    first = True

    while idx < n:
        sign = 1.0
        if tokens[idx] == ("OP", "+"):
            sign = 1.0
            idx += 1
        elif tokens[idx] == ("OP", "-"):
            sign = -1.0
            idx += 1
        elif not first:
            raise ValueError(f"Expected '+' or '-' before token {tokens[idx][1]!r}")

        if idx >= n:
            raise ValueError("Dangling '+' or '-' at end of term")

        kind, val = tokens[idx]
        if kind == "NUM":
            num = float(val)
            idx += 1
            if idx < n and tokens[idx] == ("OP", "*"):
                idx += 1
                if idx >= n or tokens[idx][0] != "ID":
                    raise ValueError("Expected feature name after '*'")
                var = _validate_var_name(tokens[idx][1], mode)
                coeffs[var] = coeffs.get(var, 0.0) + sign * num
                idx += 1
            else:
                const += sign * num
        elif kind == "ID":
            var = _validate_var_name(val, mode)
            idx += 1
            coeff = 1.0
            if idx < n and tokens[idx] == ("OP", "*"):
                idx += 1
                if idx >= n or tokens[idx][0] != "NUM":
                    raise ValueError("Only linear terms (number * feature) are supported")
                coeff = float(tokens[idx][1])
                idx += 1
            coeffs[var] = coeffs.get(var, 0.0) + sign * coeff
        else:
            raise ValueError(f"Unexpected token {val!r} in linear term")
        first = False

    # Drop exact zeros to keep AST clean.
    coeffs = {k: v for k, v in coeffs.items() if v != 0.0}
    return coeffs, const


def parse_condition(
    expr: str,
    mode: Literal["single", "context", "pairwise"] = "single",
) -> list[LinearComparison]:
    """Parse a conjunction of linear comparisons joined by `and`.

    Grammar:
        comparison := term op term      op in {<, <=, >, >=, =, ==}
        term       := number | feature | number * feature | term + term | term - term
        feature    := f (single) | a.f, b.f (pairwise) | c.g (context)
    """
    if not isinstance(expr, str) or not expr.strip():
        raise ValueError("Condition must be a non-empty string")

    parts = re.split(r"\band\b", expr, flags=re.IGNORECASE)
    comparisons: list[LinearComparison] = []
    comp_ops = {"<", "<=", ">", ">=", "=", "=="}

    for part in parts:
        clause = part.strip()
        if not clause:
            raise ValueError(f"Empty clause in condition: {expr!r}")
        tokens = _tokenize_linear_expr(clause)
        op_indices = [i for i, (k, v) in enumerate(tokens) if k == "OP" and v in comp_ops]
        if len(op_indices) != 1:
            raise ValueError(
                f"Each clause must contain exactly one comparison operator (<, <=, >, >=, =): {clause!r}"
            )
        op_idx = op_indices[0]
        raw_op = tokens[op_idx][1]
        norm_op: Literal["<", "<=", ">", ">=", "="] = "=" if raw_op == "==" else raw_op  # type: ignore[assignment]

        lhs_coeffs, lhs_const = _parse_linear_term(tokens[:op_idx], mode)
        rhs_coeffs, rhs_const = _parse_linear_term(tokens[op_idx + 1 :], mode)

        merged = dict(lhs_coeffs)
        for k, v in rhs_coeffs.items():
            merged[k] = merged.get(k, 0.0) - v
        merged = {k: v for k, v in merged.items() if v != 0.0}

        comparisons.append(
            LinearComparison(
                coeffs=merged,
                const=lhs_const - rhs_const,
                op=norm_op,
                raw=clause,
            )
        )

    return comparisons


def context_features(nxt, conflict, load, mstar, F, J, M, mu):
    """Per-decision context, identical for every candidate in the conflict set.
        progress       fraction of all operations already scheduled
        conflict_frac  |conflict set| / J
        load_ratio     remaining work on m* / largest remaining machine load (1 = bottleneck)
        mload          remaining work on m* / (J * mean op time)
        tardy_frac     fraction of conflict-set jobs whose slack is already negative
    """
    cf = conflict.float()
    progress = nxt.clamp(max=M).sum(1).float() / (J * M)
    conflict_frac = cf.sum(1) / J
    ml = load.gather(1, mstar[:, None])[:, 0]
    load_ratio = ml / load.amax(1).clamp(min=1e-9)
    mload = ml / (J * mu)
    tardy = ((F[..., 8] < 0).float() * cf).sum(1) / cf.sum(1).clamp(min=1)
    return torch.stack([progress, conflict_frac, load_ratio, mload, tardy], -1)


def candidate_inputs(F, conflict):
    """[B, J, 20]: raw features plus features relative to the conflict-set minimum.
    Ranking happens inside the conflict set, so 'how much longer than the shortest
    candidate' is often more informative than the raw value."""
    big = torch.finfo(F.dtype).max
    fmin = F.masked_fill(~conflict[..., None], big).amin(1, keepdim=True)
    fmin = torch.where(fmin == big, torch.zeros_like(fmin), fmin)          # empty set safety
    return torch.cat([F, F - fmin], -1)


# ---------------------------------------------------------------------------
# Base class
# ---------------------------------------------------------------------------
class Policy(nn.Module):
    """Shared helpers: input building, anchoring to the LLM-written weights."""

    def inputs(self, ctx):
        return candidate_inputs(ctx["F"], ctx["conflict"]), ctx["C"]

    def effective_params(self):
        """Weights as the forward pass uses them (after sign constraints and masks)."""
        return {n: p for n, p in self.named_parameters()}

    def set_anchor(self):
        """Remember the current (LLM-written) weights; anchor_penalty() pulls tuning back to them."""
        self._anchor = {n: v.detach().clone() for n, v in self.effective_params().items()}

    def anchor_penalty(self):
        if not hasattr(self, "_anchor"):
            return torch.zeros(())
        eff = self.effective_params()
        return sum(((eff[n] - a) ** 2).sum() for n, a in self._anchor.items())

    def n_params(self):
        return sum(int(v.numel()) for v in self.effective_params().values())

    def regularizer(self):
        return torch.zeros(())
