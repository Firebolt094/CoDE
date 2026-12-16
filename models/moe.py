"""Named gated mixture of experts for an LLM-only WSP loop (no gradient training).

The spec the LLM writes is the single source of truth: the weight tensors are compiled
from it once, never change, and to_spec() returns the spec itself. To change the policy,
edit the spec and build a new network.

    units      h_u = act(w_u . x + b_u)   act in {relu, linear};  'and' units = min of other units
    experts    S_e = a_e . h              each expert is one readable rule over the units
    gate       pi  = route(V c + d)       c = context features (same for the whole conflict set)
    score      s_j = sum_e pi_e * S_e(j)

Routing is per decision, never per candidate. routing: 'soft' (softmax / temperature)
or 'hard' (top-1, an exact if-else over rules).
"""

import copy
import math

import torch

from .policy import (
    BASE_FEATURES,
    CANDIDATE_FEATURES,
    CONTEXT_FEATURES,
    MAKESPAN_BASE_FEATURES,
    MAKESPAN_CANDIDATE_FEATURES,
    MAKESPAN_CONTEXT_FEATURES,
    Policy,
    parse_condition,
)

ROUTINGS = ("soft", "hard")
CLAIM_TYPES = ("monotone", "gate_region", "prefers")


class NamedGatedMoE(Policy):
    def __init__(self, spec):
        super().__init__()
        errs = validate_spec(spec, budget=None, check_budget=False)
        if errs:
            raise ValueError("invalid spec:\n  " + "\n  ".join(errs))
        self.spec = copy.deepcopy(spec)
        self.routing = spec.get("routing", "soft")
        self.temperature = float(spec.get("temperature", 1.0))
        fi = {n: i for i, n in enumerate(CANDIDATE_FEATURES)}
        ci = {n: i for i, n in enumerate(CONTEXT_FEATURES)}

        # ---- units: relu/linear units become rows of W, b; and-units are assembled later
        self.unit_names = [u["name"] for u in spec["units"]]
        ui = {n: i for i, n in enumerate(self.unit_names)}
        lin = [u for u in spec["units"] if u.get("kind", "relu") != "and"]
        self.lin_names = [u["name"] for u in lin]
        W, b = torch.zeros(len(lin), len(CANDIDATE_FEATURES)), torch.zeros(len(lin))
        for r, u in enumerate(lin):
            for f, v in u.get("w", {}).items():
                W[r, fi[f]] = v
            b[r] = u.get("b", 0.0)
        self.register_buffer("W", W)                                     # [UL, 20]
        self.register_buffer("b", b)                                     # [UL]
        self.register_buffer("is_relu", torch.tensor([u.get("kind", "relu") == "relu" for u in lin],
                                                     dtype=torch.bool))
        # assembly plan, in spec order: ('lin', row of W) or ('and', [positions of earlier units])
        li = {n: r for r, n in enumerate(self.lin_names)}
        self._plan = [("and", [ui[n] for n in u["inputs"]]) if u.get("kind", "relu") == "and"
                      else ("lin", li[u["name"]]) for u in spec["units"]]

        # ---- experts
        self.expert_names = [e["name"] for e in spec["experts"]]
        A = torch.zeros(len(self.expert_names), len(self.unit_names))
        for k, e in enumerate(spec["experts"]):
            for n, v in e.get("a", {}).items():
                A[k, ui[n]] = v
        self.register_buffer("A", A)                                     # [K, U]

        # ---- gate (keyed by expert name; experts without an entry get a zero logit)
        V, d = torch.zeros(len(self.expert_names), len(CONTEXT_FEATURES)), torch.zeros(len(self.expert_names))
        for k, name in enumerate(self.expert_names):
            ge = spec.get("gate", {}).get(name, {})
            for f, v in ge.get("w", {}).items():
                V[k, ci[f]] = v
            d[k] = ge.get("b", 0.0)
        self.register_buffer("V", V)                                     # [K, 5]
        self.register_buffer("d", d)                                     # [K]

    # -- forward pass ---------------------------------------------------------------
    def units(self, x):
        z = x @ self.W.T + self.b                                        # [B, J, UL]
        z = torch.where(self.is_relu, torch.relu(z), z)
        cols = []
        for kind, arg in self._plan:
            cols.append(z[..., arg] if kind == "lin" else torch.stack([cols[i] for i in arg], -1).amin(-1))
        return torch.stack(cols, -1)                                     # [B, J, U]

    def gate(self, c):
        logits = (c @ self.V.T + self.d) / self.temperature              # [B, K]
        if self.routing == "soft":
            return torch.softmax(logits, -1)
        return torch.nn.functional.one_hot(logits.argmax(-1), logits.shape[-1]).float()

    def parts(self, ctx):
        x, c = self.inputs(ctx)
        H = self.units(x)                                                # [B, J, U]
        S = H @ self.A.T                                                 # [B, J, K] per-expert scores
        return H, S, self.gate(c)

    @torch.no_grad()
    def forward(self, ctx):
        _, S, pi = self.parts(ctx)
        return (S * pi[:, None, :]).sum(-1)                              # [B, J]

    # -- feedback helpers -----------------------------------------------------------
    @torch.no_grad()
    def explain(self, ctx, b, ja, jb):
        """Split score(ja) - score(jb) in instance b across units. Exact: the unit
        contributions sum to the score difference. Also reports the gate and each
        expert's own score difference."""
        H, S, pi = self.parts(ctx)
        contrib = (pi[b][:, None] * self.A * (H[b, ja] - H[b, jb])[None, :]).sum(0)
        return {"score_diff": float(contrib.sum()),
                "gate": {n: round(float(p), 4) for n, p in zip(self.expert_names, pi[b])},
                "units": dict(sorted(((n, round(float(v), 4)) for n, v in zip(self.unit_names, contrib)),
                                     key=lambda t: -abs(t[1]))),
                "experts": {n: round(float(S[b, ja, k] - S[b, jb, k]), 4) for k, n in enumerate(self.expert_names)}}

    @torch.no_grad()
    def expert_choices(self, ctx):
        """[B, K]: the candidate each expert alone would pick. If some expert picks a
        correct candidate but the policy did not -> gate error; if none does -> missing rule."""
        _, S, _ = self.parts(ctx)
        return S.masked_fill(~ctx["conflict"][..., None], -math.inf).argmax(1)

    def n_params(self):
        """Number of non-zero numbers in the policy (its size as written)."""
        return int(sum((t != 0).sum() for t in (self.W, self.b, self.A, self.V, self.d)))

    # -- spec round trip ------------------------------------------------------------
    def to_spec(self):
        return copy.deepcopy(self.spec)

    @classmethod
    def from_spec(cls, spec):
        return cls(spec)


# ---------------------------------------------------------------------------
# Spec validation
# ---------------------------------------------------------------------------
DEFAULT_BUDGET = {"max_units": 16,         # named units of any kind (relu, linear, and)
                  "max_and_units": 4,      # conjunction units among them
                  "max_fan_in": 3,         # features per unit / inputs per and-unit
                  "min_experts": 1,        # minimum rules
                  "max_experts": 4,        # rules (K)
                  "max_expert_terms": 6,   # units used by one rule
                  "max_gate_terms": 3,     # context features read by one expert's gate logit
                  "min_claims": 1,         # at least one formal claim per spec
                  "max_claims": 8}         # at most ~8 formal claims per spec


def make_budget(max_experts: int = 4, exact_experts: bool = False, min_experts: int = 1) -> dict[str, int]:
    """Build a structural MoE budget for a given expert count range `[min_experts, max_experts]`.

    When `exact_experts=True`, enforces `min_experts == max_experts == K` as a hard
    RC1 structural constraint. When `max_experts > 4` (e.g. K=8 ablation), scales
    `max_units = max(16, 4*K)` and `max_claims = max(8, 2*K)` proportionally so
    additional experts are not starved of units or formal claims.
    """
    k = int(max_experts)
    lo = k if exact_experts else int(min_experts)
    if k < 1:
        raise ValueError(f"max_experts must be >= 1, got {max_experts}")
    if lo < 1 or lo > k:
        raise ValueError(f"min_experts must satisfy 1 <= min_experts <= max_experts ({k}), got {lo}")
    budget = dict(DEFAULT_BUDGET)
    budget["min_experts"] = lo
    budget["max_experts"] = k
    budget["exact_experts"] = bool(exact_experts or (lo == k and k > 1))
    budget["max_units"] = max(DEFAULT_BUDGET["max_units"], 4 * k)
    budget["max_claims"] = max(DEFAULT_BUDGET["max_claims"], 2 * k)
    return budget


def validate_claims(claims, expert_names, budget=None, check_budget=True, use_due_dates=True):
    """Validate the `claims` list of a `NamedGatedMoE` spec."""
    B = dict(DEFAULT_BUDGET, **(budget or {}))
    allowed_base = BASE_FEATURES if use_due_dates else MAKESPAN_BASE_FEATURES
    allowed_cand = set(CANDIDATE_FEATURES if use_due_dates else MAKESPAN_CANDIDATE_FEATURES)
    allowed_ctx = set(CONTEXT_FEATURES if use_due_dates else MAKESPAN_CONTEXT_FEATURES)

    def _check_cond_vars(cid_label, conds):
        bad = []
        for comp in conds:
            for k in comp.coeffs:
                if k.startswith("c."):
                    if k[2:] not in allowed_ctx:
                        bad.append(f"{cid_label}: disabled context feature {k!r} (use_due_dates=False)")
                elif k.startswith(("a.", "b.")):
                    if k[2:] not in allowed_cand:
                        bad.append(f"{cid_label}: disabled candidate feature {k!r} (use_due_dates=False)")
                elif k not in allowed_cand:
                    bad.append(f"{cid_label}: disabled candidate feature {k!r} (use_due_dates=False)")
        return bad

    errs = []
    if claims is None:
        if check_budget and B["min_claims"] > 0:
            errs.append(f"at least {B['min_claims']} claim(s) required in spec['claims']")
        return errs
    if not isinstance(claims, list):
        return ["spec['claims'] must be a list of claim objects"]

    if check_budget:
        if len(claims) < B["min_claims"]:
            errs.append(f"{len(claims)} claims < min_claims {B['min_claims']}")
        if len(claims) > B["max_claims"]:
            errs.append(f"{len(claims)} claims > max_claims {B['max_claims']}")

    seen_ids = set()
    for idx, cl in enumerate(claims):
        if not isinstance(cl, dict):
            errs.append(f"claim[{idx}] must be a dict")
            continue
        cid = cl.get("id")
        if not isinstance(cid, str) or not cid.strip():
            errs.append(f"claim[{idx}]: missing non-empty string 'id'")
            cid_label = f"claim[{idx}]"
        else:
            cid_label = f"claim {cid}"
            if cid in seen_ids:
                errs.append(f"duplicate claim id {cid!r}")
            seen_ids.add(cid)

        ctype = cl.get("type")
        if ctype not in CLAIM_TYPES:
            errs.append(f"{cid_label}: unknown claim type {ctype!r} (expected one of {CLAIM_TYPES})")
            continue

        if ctype == "monotone":
            feat = cl.get("feature")
            if feat not in allowed_base:
                errs.append(f"{cid_label}: monotone feature {feat!r} must be a raw candidate feature in {allowed_base}")
            direction = cl.get("direction")
            if direction not in ("increasing", "decreasing"):
                errs.append(f"{cid_label}: monotone direction must be 'increasing' or 'decreasing', got {direction!r}")
            scope = cl.get("scope", "score")
            if scope != "score" and scope not in expert_names:
                errs.append(f"{cid_label}: monotone scope {scope!r} must be 'score' or an expert name ({expert_names})")
            when = cl.get("when")
            if when is not None and str(when).strip():
                try:
                    conds = parse_condition(when, mode="single")
                    errs += _check_cond_vars(cid_label, conds)
                except ValueError as exc:
                    errs.append(f"{cid_label}: invalid 'when' condition: {exc}")

        elif ctype == "gate_region":
            expert = cl.get("expert")
            if expert not in expert_names:
                errs.append(f"{cid_label}: gate_region expert {expert!r} not in {expert_names}")
            mode = cl.get("mode", "if")
            if mode not in ("if", "iff"):
                errs.append(f"{cid_label}: gate_region mode must be 'if' or 'iff', got {mode!r}")
            when = cl.get("when")
            if not when or not str(when).strip():
                errs.append(f"{cid_label}: gate_region requires a non-empty 'when' condition")
            else:
                try:
                    conds = parse_condition(when, mode="context")
                    errs += _check_cond_vars(cid_label, conds)
                except ValueError as exc:
                    errs.append(f"{cid_label}: invalid 'when' condition: {exc}")

        elif ctype == "prefers":
            cond = cl.get("if")
            if not cond or not str(cond).strip():
                errs.append(f"{cid_label}: prefers requires a non-empty 'if' condition")
            else:
                try:
                    conds = parse_condition(cond, mode="pairwise")
                    errs += _check_cond_vars(cid_label, conds)
                except ValueError as exc:
                    errs.append(f"{cid_label}: invalid 'if' condition: {exc}")
            then = cl.get("then", "a")
            if then not in ("a", "b"):
                errs.append(f"{cid_label}: prefers 'then' must be 'a' or 'b', got {then!r}")

    return errs


def _is_finite_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))


def validate_spec(spec, budget=None, check_budget=True, use_due_dates=True):
    """Check an LLM-written spec. Returns a list of problems (empty = OK).

    Always checked: structural types, unknown names, duplicate names, unit kinds,
    and-units that use later units, routing, declared signs ("signs": {"idle": +1}),
    and claim syntax/references.
    When `use_due_dates=False`, due-date/tardiness features (`slack`, `due_gap`, `_rel`,
    `tardy_frac`) are disallowed in units, gate, and claims.
    With check_budget: the structural budget (DEFAULT_BUDGET, overridable, including 1..8 claims)."""
    if not isinstance(spec, dict):
        return [f"spec must be a dict, got {type(spec).__name__}"]

    B = dict(DEFAULT_BUDGET, **(budget or {}))
    allowed_cand = CANDIDATE_FEATURES if use_due_dates else MAKESPAN_CANDIDATE_FEATURES
    allowed_ctx = CONTEXT_FEATURES if use_due_dates else MAKESPAN_CONTEXT_FEATURES
    errs = []

    raw_units = spec.get("units", [])
    if not isinstance(raw_units, list):
        errs.append(f"spec['units'] must be a list of unit dicts, got {type(raw_units).__name__}")
        units = []
    else:
        units = []
        for idx, u in enumerate(raw_units):
            if not isinstance(u, dict):
                errs.append(f"units[{idx}] must be a dict, got {type(u).__name__}")
            else:
                units.append(u)

    names = [u.get("name") for u in units]
    for idx, un in enumerate(names):
        if not isinstance(un, str) or not un.strip():
            errs.append(f"units[{idx}]: missing non-empty string 'name'")
    valid_names = [un for un in names if isinstance(un, str) and un.strip()]
    if len(set(valid_names)) != len(valid_names):
        errs.append("duplicate unit names")
    if spec.get("routing", "soft") not in ROUTINGS:
        errs.append(f"routing must be one of {ROUTINGS}")
    temp = spec.get("temperature", 1.0)
    if not _is_finite_num(temp) or float(temp) <= 0.0:
        errs.append(f"temperature must be a finite positive number, got {temp!r}")

    def check_signs(owner, values, signs, vocab):
        if signs is None:
            return []
        if not isinstance(signs, dict):
            return [f"{owner}: 'signs' must be a dict, got {type(signs).__name__}"]
        out = []
        for k, s in signs.items():
            if s not in (-1, 1) or isinstance(s, bool):
                out.append(f"{owner}: sign of {k} must be +1 or -1")
            elif k not in vocab:
                out.append(f"{owner}: sign declared for unknown {k}")
            elif _is_finite_num(values.get(k, 0.0)) and float(values.get(k, 0.0)) * s < 0:
                out.append(f"{owner}: {k} = {values[k]} contradicts declared sign {s:+d}")
        return out

    for u in units:
        uname = u.get("name")
        kind = u.get("kind", "relu")
        if kind not in ("relu", "linear", "and"):
            errs.append(f"unit {uname}: unknown kind {kind}")
        if kind == "and":
            inputs = u.get("inputs", [])
            if not isinstance(inputs, list):
                errs.append(f"and-unit {uname}: 'inputs' must be a list, got {type(inputs).__name__}")
                inputs = []
            elif not inputs:
                errs.append(f"and-unit {uname}: needs inputs")
            else:
                my_pos = names.index(uname) if uname in names else -1
                errs += [
                    f"and-unit {uname}: unknown or later unit {i}"
                    for i in inputs
                    if i not in names or (my_pos >= 0 and names.index(i) >= my_pos)
                ]
            if check_budget and len(inputs) > B["max_fan_in"]:
                errs.append(f"unit {uname}: fan-in {len(inputs)} > {B['max_fan_in']}")
        else:
            w = u.get("w", {})
            if not isinstance(w, dict):
                errs.append(f"unit {uname}: 'w' must be a dict, got {type(w).__name__}")
                w = {}
            errs += [f"unit {uname}: unknown or disallowed feature {f}" for f in w if f not in allowed_cand]
            for f, v in w.items():
                if not _is_finite_num(v):
                    errs.append(f"unit {uname}: non-finite weight for {f}: {v!r}")
            bv = u.get("b", 0.0)
            if not _is_finite_num(bv):
                errs.append(f"unit {uname}: non-finite bias {bv!r}")
            errs += check_signs(f"unit {uname}", w, u.get("signs", {}), allowed_cand)
            if check_budget and len(w) > B["max_fan_in"]:
                errs.append(f"unit {uname}: fan-in {len(w)} > {B['max_fan_in']}")

    raw_experts = spec.get("experts", [])
    if not isinstance(raw_experts, list):
        errs.append(f"spec['experts'] must be a list of expert dicts, got {type(raw_experts).__name__}")
        experts = []
    else:
        experts = []
        for idx, e in enumerate(raw_experts):
            if not isinstance(e, dict):
                errs.append(f"experts[{idx}] must be a dict, got {type(e).__name__}")
            else:
                experts.append(e)

    enames = [e.get("name") for e in experts]
    for idx, en in enumerate(enames):
        if not isinstance(en, str) or not en.strip():
            errs.append(f"experts[{idx}]: missing non-empty string 'name'")
    valid_enames = [en for en in enames if isinstance(en, str) and en.strip()]
    if len(set(valid_enames)) != len(valid_enames):
        errs.append("duplicate expert names")
    if not experts:
        errs.append("at least one expert is required")
    for e in experts:
        ename = e.get("name")
        a = e.get("a", {})
        if not isinstance(a, dict):
            errs.append(f"expert {ename}: 'a' must be a dict of {{unit_name: weight}}, got {type(a).__name__}")
            a = {}
        errs += [f"expert {ename}: unknown unit {n}" for n in a if n not in names]
        for n, v in a.items():
            if not _is_finite_num(v):
                errs.append(f"expert {ename}: non-finite weight for {n}: {v!r}")
        errs += check_signs(f"expert {ename}", a, e.get("signs", {}), names)
        if check_budget and len(a) > B["max_expert_terms"]:
            errs.append(f"expert {ename}: {len(a)} terms > {B['max_expert_terms']}")

    gate = spec.get("gate", {})
    if gate is None:
        gate = {}
    if not isinstance(gate, dict):
        errs.append(
            f"spec['gate'] must be a dict mapping expert names ({valid_enames}) to "
            f"{{\"w\": {{...}}, \"b\": float}}, got {type(gate).__name__}"
        )
    else:
        for n, g in gate.items():
            if n not in enames:
                errs.append(
                    f"gate entry for unknown expert {n!r} "
                    f"(gate must be keyed by expert names: {valid_enames})"
                )
            if not isinstance(g, dict):
                errs.append(
                    f"gate {n!r}: value must be a dict {{\"w\": {{context_feat: float}}, \"b\": float}}, "
                    f"got {type(g).__name__}"
                )
                continue
            gw = g.get("w", {})
            if not isinstance(gw, dict):
                errs.append(f"gate {n}: 'w' must be a dict, got {type(gw).__name__}")
                gw = {}
            errs += [f"gate {n}: unknown or disallowed context feature {f}" for f in gw if f not in allowed_ctx]
            for f, v in gw.items():
                if not _is_finite_num(v):
                    errs.append(f"gate {n}: non-finite weight for {f}: {v!r}")
            bv = g.get("b", 0.0)
            if not _is_finite_num(bv):
                errs.append(f"gate {n}: non-finite bias {bv!r}")
            errs += check_signs(f"gate {n}", gw, g.get("signs", {}), allowed_ctx)
            if check_budget and len(gw) > B["max_gate_terms"]:
                errs.append(f"gate {n}: {len(gw)} terms > {B['max_gate_terms']}")

    if check_budget:
        if len(units) > B["max_units"]:
            errs.append(f"{len(units)} units > max_units {B['max_units']}")
        n_and = sum(u.get("kind", "relu") == "and" for u in units)
        if n_and > B["max_and_units"]:
            errs.append(f"{n_and} and-units > max_and_units {B['max_and_units']}")
        min_exp = int(B.get("min_experts", 1))
        max_exp = int(B["max_experts"])
        is_exact = bool(B.get("exact_experts", False)) or (min_exp == max_exp and max_exp > 1)
        if is_exact and len(experts) != max_exp:
            errs.append(
                f"{len(experts)} experts != required exact_experts {max_exp} (max_experts={max_exp}; "
                f"hard constraint: spec['experts'] MUST contain EXACTLY {max_exp} distinct experts)"
            )
        else:
            if len(experts) < min_exp:
                errs.append(f"{len(experts)} experts < min_experts {min_exp}")
            if len(experts) > max_exp:
                errs.append(f"{len(experts)} experts > max_experts {max_exp}")

    if "claims" in spec or check_budget:
        errs += validate_claims(
            spec.get("claims"),
            enames,
            budget=B,
            check_budget=check_budget,
            use_due_dates=use_due_dates,
        )
    return errs


# ---------------------------------------------------------------------------
# Seed spec
# ---------------------------------------------------------------------------
def make_default_spec(k=2, routing="hard", use_due_dates=False):
    """A starting spec with k experts drawn from classic dispatching ideas, including formal claims.
    Useful for testing and as an optional warm-start seed (`--init-mode seed`)."""
    unit_defs = {
        "short_op": {"name": "short_op", "kind": "linear", "w": {"p_rel": -1.0}, "b": 0.0,
                     "signs": {"p_rel": -1},
                     "why": "negative relative processing time (unclipped SPT ordering across all candidates)"},
        "would_idle": {"name": "would_idle", "kind": "relu", "w": {"idle": 1.0}, "b": -0.25, "signs": {"idle": 1},
                       "why": "machine m* would sit idle more than 0.25 mean ops waiting for this job"},
        "more_work": {"name": "more_work", "kind": "relu", "w": {"work_left_rel": 1.0}, "b": 0.0,
                      "signs": {"work_left_rel": 1},
                      "why": "job has more remaining work than the least-loaded candidate"},
        "late": {"name": "late", "kind": "relu", "w": {"slack": -1.0}, "b": 0.0,
                 "signs": {"slack": -1},
                 "why": "how far past its due date the job already is (0 if on time)"},
        "next_busy": {"name": "next_busy", "kind": "linear", "w": {"next_load": 1.0}, "b": 0.0,
                      "signs": {"next_load": 1},
                      "why": "remaining load on the job's next machine"},
        "short_and_long_job": {"name": "short_and_long_job", "kind": "and", "inputs": ["short_op", "more_work"],
                               "why": "short operation AND a job with lots of work left"},
    }
    library = [
        # Put protect_bottleneck before spt so ties at load_ratio == 0.8 select protect_bottleneck cleanly.
        ({"name": "protect_bottleneck", "a": {"would_idle": -3.0, "more_work": 1.0, "short_op": 0.5},
          "signs": {"would_idle": -1, "more_work": 1, "short_op": 1},
          "why": "never idle the bottleneck; favour long jobs"},
         {"w": {"load_ratio": 10.0}, "b": -8.0, "signs": {"load_ratio": 1},
          "why": "active when m* is within 20% of the most loaded machine"}),
        ({"name": "spt", "a": {"short_op": 1.0}, "signs": {"short_op": 1}, "why": "shortest processing time"},
         {"w": {}, "b": 0.0, "why": "default rule"}),
        ({"name": "mwkr", "a": {"more_work": 1.0, "short_and_long_job": 0.5},
          "signs": {"more_work": 1, "short_and_long_job": 1}, "why": "most work remaining"},
         {"w": {"progress": -4.0}, "b": -0.5, "signs": {"progress": -1},
          "why": "early in the schedule when not at bottleneck"}),
        ({"name": "feed_bottleneck", "a": {"next_busy": 0.5, "short_op": 0.5},
          "signs": {"next_busy": 1, "short_op": 1},
          "why": "send work towards heavily loaded next machines"},
         {"w": {"mload": 2.0}, "b": -1.0, "signs": {"mload": 1},
          "why": "when m* itself has lots of work"}),
    ]
    if use_due_dates:
        library.append(
            ({"name": "due_first", "a": {"late": 1.0, "short_op": 0.3},
              "signs": {"late": 1, "short_op": 1}, "why": "rescue late jobs"},
             {"w": {"tardy_frac": 6.0}, "b": -3.0, "signs": {"tardy_frac": 1},
              "why": "when many candidates are already late"})
        )

    experts, gate = [], {}
    for i in range(k):
        e, g = library[i % len(library)]
        e = copy.deepcopy(e)
        e["name"] = e["name"] if i < len(library) else f"{e['name']}_{i}"
        experts.append(e)
        gate[e["name"]] = copy.deepcopy(g)

    # Keep only units referenced by active experts (plus transitive inputs for and-units) to avoid dead units.
    needed = set()
    for e in experts:
        needed.update(e.get("a", {}).keys())
    for uname in list(needed):
        if unit_defs[uname].get("kind") == "and":
            needed.update(unit_defs[uname]["inputs"])
    units = [copy.deepcopy(u) for name, u in unit_defs.items() if name in needed]

    # Build C3 antecedent matching all candidate features actually read by active experts.
    c3_clauses = ["a.p_rel <= b.p_rel", "a.idle <= b.idle", "a.work_left_rel >= b.work_left_rel"]
    if "next_busy" in needed:
        c3_clauses.append("a.next_load >= b.next_load")
    if "late" in needed:
        c3_clauses.append("a.slack <= b.slack")

    # C2 gate_region mode: only meaningful when k >= 2 (for k == 1 the single expert is always active).
    claims = [
        {
            "id": "C1",
            "type": "monotone",
            "feature": "idle",
            "direction": "decreasing",
            "scope": "protect_bottleneck",
            "why": "within the bottleneck rule, more idling is never preferred",
        },
        {
            "id": "C3",
            "type": "prefers",
            "if": " and ".join(c3_clauses),
            "then": "a",
            "why": "a candidate dominating on all active rule features is never ranked lower",
        },
    ]
    if 2 <= k <= 3:
        claims.insert(
            1,
            {
                "id": "C2",
                "type": "gate_region",
                "expert": "protect_bottleneck",
                "when": "c.load_ratio >= 0.8",
                "mode": "iff" if k == 2 else "if",
                "why": "the bottleneck rule is selected near the bottleneck machine",
            },
        )

    strategy_txt = (
        "Single-expert bottleneck-protecting dispatching rule (penalize idling, favour remaining work and short operations)."
        if k == 1
        else "Protect the bottleneck machine from idling (load_ratio >= 0.8); elsewhere prefer shortest processing time."
    )

    return {
        "type": "named_gated_moe",
        "version": 1,
        "strategy": strategy_txt,
        "routing": routing,
        "temperature": 1.0,
        "units": units,
        "experts": experts,
        "gate": gate,
        "claims": claims,
    }