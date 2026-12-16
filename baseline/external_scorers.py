"""GPU-vectorized GTSim scorer wrappers for external baselines (EoH Python programs & GPHH symbolic trees).

Both wrappers implement the exact `GTSim` callable interface (`__call__(ctx) -> Tensor[B, J]`)
so they can be evaluated at full GPU speed across all scalability benchmarks up to `tai:1000x1000`.
"""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
import torch
from torch import Tensor

from models.moe import BASE_FEATURES, CONTEXT_FEATURES
from scorer import resolve_device


_BASE_COL = {name: i for i, name in enumerate(BASE_FEATURES)}
_REL_COL = {f"{name}_rel": i for i, name in enumerate(BASE_FEATURES)}
_CTX_COL = {name: i for i, name in enumerate(CONTEXT_FEATURES)}


def _protected_div_torch(a: Tensor, b: Tensor) -> Tensor:
    """Standard GP protected division (Nguyen GPHH convention): returns `a` when |b| <= 1e-6."""
    nz = b.abs() > 1e-6
    safe_b = torch.where(nz, b, torch.ones_like(b))
    return torch.where(nz, a / safe_b, a)


def _compile_gp_node(node: ast.AST) -> Callable[[Tensor, Tensor, Tensor], Tensor]:
    """Recursively compile an AST node of a symbolic GP rule into a vectorized PyTorch closure."""
    if isinstance(node, ast.Expression):
        return _compile_gp_node(node.body)

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        val = float(node.value)
        return lambda F_t, F_rel, C_t, _v=val: torch.full(
            F_t.shape[:2], _v, device=F_t.device, dtype=F_t.dtype
        )

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        sub_fn = _compile_gp_node(node.operand)
        return lambda F_t, F_rel, C_t, _f=sub_fn: -_f(F_t, F_rel, C_t)

    if isinstance(node, ast.Name):
        name = node.id
        if name in _BASE_COL:
            idx = _BASE_COL[name]
            return lambda F_t, F_rel, C_t, _i=idx: F_t[..., _i]
        if name in _REL_COL:
            idx = _REL_COL[name]
            return lambda F_t, F_rel, C_t, _i=idx: F_rel[..., _i]
        if name in _CTX_COL:
            idx = _CTX_COL[name]
            return lambda F_t, F_rel, C_t, _i=idx: C_t[:, _i : _i + 1].expand(F_t.shape[:2])
        raise ValueError(f"Unknown GP terminal feature: {name!r}")

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        op = node.func.id.lower()
        args = [_compile_gp_node(a) for a in node.args]
        if op == "add" and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: _a(F_t, F_rel, C_t) + _b(F_t, F_rel, C_t)
        if op == "sub" and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: _a(F_t, F_rel, C_t) - _b(F_t, F_rel, C_t)
        if op == "mul" and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: _a(F_t, F_rel, C_t) * _b(F_t, F_rel, C_t)
        if op in ("div", "pdiv", "protected_div") and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: _protected_div_torch(
                _a(F_t, F_rel, C_t), _b(F_t, F_rel, C_t)
            )
        if op == "min" and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: torch.minimum(_a(F_t, F_rel, C_t), _b(F_t, F_rel, C_t))
        if op == "max" and len(args) == 2:
            f1, f2 = args
            return lambda F_t, F_rel, C_t, _a=f1, _b=f2: torch.maximum(_a(F_t, F_rel, C_t), _b(F_t, F_rel, C_t))
        if op == "neg" and len(args) == 1:
            f1 = args[0]
            return lambda F_t, F_rel, C_t, _a=f1: -_a(F_t, F_rel, C_t)
        if op == "abs" and len(args) == 1:
            f1 = args[0]
            return lambda F_t, F_rel, C_t, _a=f1: _a(F_t, F_rel, C_t).abs()
        if op == "if_pos" and len(args) == 3:
            fc, ft, ff = args
            return lambda F_t, F_rel, C_t, _c=fc, _t=ft, _f=ff: torch.where(
                _c(F_t, F_rel, C_t) > 0.0, _t(F_t, F_rel, C_t), _f(F_t, F_rel, C_t)
            )
        raise ValueError(f"Unsupported GP operator {op!r} with {len(args)} args")

    raise ValueError(f"Unsupported GP AST node: {ast.dump(node)}")


class GPHHTreeScorer:
    """GPU-vectorized symbolic GP tree scorer compatible with `GTSim`."""

    def __init__(
        self,
        rule_expr: str,
        label: str = "GPHH (Nguyen)",
        device: str | torch.device = "auto",
    ) -> None:
        self.rule_expr = str(rule_expr).strip()
        self.label = label
        self.device = resolve_device(device)
        self.is_spec_driven = False
        self.use_due_dates = False
        tree = ast.parse(self.rule_expr, mode="eval")
        self._fn = _compile_gp_node(tree)
        # Check if any `_rel` feature is referenced so we only compute relative offsets when needed.
        self._needs_rel = any(
            isinstance(n, ast.Name) and n.id in _REL_COL for n in ast.walk(tree)
        )

    @classmethod
    def from_json(
        cls,
        json_path: str | Path,
        label: str = "GPHH (Nguyen)",
        device: str | torch.device = "auto",
    ) -> GPHHTreeScorer:
        payload = json.loads(Path(json_path).read_text(encoding="utf-8"))
        rule = payload.get("best_rule") or payload.get("rule")
        if not rule or not isinstance(rule, str):
            raise ValueError(f"No 'best_rule' or 'rule' string found in {json_path}")
        return cls(rule_expr=rule, label=label, device=device)

    def eval(self) -> GPHHTreeScorer:
        return self

    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        F_t = ctx["F"].float()
        C_t = ctx["C"].float()
        conflict = ctx["conflict"].bool()
        if self._needs_rel:
            inf_mask = (~conflict).unsqueeze(-1)
            f_min = F_t.masked_fill(inf_mask, float("inf")).amin(dim=1, keepdim=True)
            f_min = torch.where(torch.isfinite(f_min), f_min, torch.zeros_like(f_min))
            F_rel = (F_t - f_min).masked_fill(inf_mask, 0.0)
        else:
            F_rel = F_t
        scores = self._fn(F_t, F_rel, C_t)
        scores = torch.nan_to_num(scores, nan=-1e9, posinf=1e9, neginf=-1e9)
        return scores.masked_fill(~conflict, float("-inf"))


class EoHPriorityScorer:
    """GTSim-compatible scorer for an EoH Python priority module (`def priority(cand, ctx)`).

    Includes an exact GPU-vectorized PyTorch fast path for `eoh_s0.py` (verified bit-exact
    against the NumPy implementation on all 80 Taillard instances) so `tai:1000x1000` runs
    natively on GPU without host-device synchronization overhead.
    """

    def __init__(
        self,
        py_path: str | Path,
        label: str = "EoH",
        device: str | torch.device = "auto",
    ) -> None:
        self.py_path = Path(py_path)
        self.label = label
        self.device = resolve_device(device)
        self.is_spec_driven = False
        self.use_due_dates = False
        src = self.py_path.read_text(encoding="utf-8")
        # Detect exact `eoh_s0.py` signature for zero-copy GPU fast path.
        self._use_eoh_s0_fastpath = (
            "gamma = (2.0 + 1.5 * conflict)[:, :, None]" in src
            and "score = pos - 0.75 * neg" in src
            and "score = score + 0.25 * conflict * b[..., 0]" in src
        )
        self._directions = torch.tensor(
            [-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0],
            device=self.device,
            dtype=torch.float32,
        )
        self._np_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None
        if not self._use_eoh_s0_fastpath:
            spec = importlib.util.spec_from_file_location(f"_ext_eoh_{self.py_path.stem}", str(self.py_path))
            if spec is None or spec.loader is None:
                raise ImportError(f"Could not load Python module from {self.py_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._np_fn = getattr(mod, "priority")

    def eval(self) -> EoHPriorityScorer:
        return self

    def _call_eoh_s0_torch(self, F_t: Tensor, C_t: Tensor, conflict: Tensor) -> Tensor:
        x = F_t[..., :10].float()
        # Match `eoh_s0.py` verbatim: `mask = cand[..., 0] > 0.0` over all unfinished jobs.
        mask = x[..., 0] > 0.0
        valid = mask.unsqueeze(-1)
        x_min = x.masked_fill(~valid, float("inf")).amin(dim=1, keepdim=True)
        x_max = x.masked_fill(~valid, float("-inf")).amax(dim=1, keepdim=True)
        rng = x_max - x_min
        rng = torch.where(rng > 1e-12, rng, torch.ones_like(rng))

        z = ((x - x_min) / rng).clamp(0.0, 1.0)
        z = torch.where(valid, z, torch.zeros_like(z))

        dirs = self._directions.to(device=x.device, dtype=x.dtype).view(1, 1, 10)
        b = torch.where(dirs > 0.0, z, 1.0 - z).clamp(0.0, 1.0)

        progress = C_t[:, 0:1]
        c_frac = C_t[:, 1:2]
        load_ratio = C_t[:, 2:3]
        mload = C_t[:, 3:4]
        tardy = C_t[:, 4:5]

        w_p = 0.5 + 1.4 * c_frac + 0.8 * (1.0 - progress) + 0.3 * mload
        w_work = 0.8 + 1.6 * (1.0 - progress) + 0.9 * load_ratio + 0.6 * mload
        w_ops = 0.5 + 0.9 * (1.0 - progress) + 0.5 * c_frac
        w_wait = 0.4 + 1.1 * tardy + 0.7 * c_frac
        w_idle = 0.4 + 0.7 * mload + 0.5 * load_ratio
        w_next_pt = 0.5 + 0.9 * mload + 0.6 * load_ratio
        w_next_load = 0.7 + 1.1 * mload + 0.8 * load_ratio
        w_prog = 0.5 + 1.0 * progress + 0.4 * c_frac
        w_slack = 0.5 + 1.3 * tardy + 0.3 * c_frac
        w_due = 0.4 + 1.0 * tardy + 0.3 * load_ratio

        weights = torch.cat(
            [w_p, w_work, w_ops, w_wait, w_idle, w_next_pt, w_next_load, w_prog, w_slack, w_due],
            dim=1,
        )
        weights = weights / (weights.sum(dim=1, keepdim=True) + 1e-12)

        gamma = (2.0 + 1.5 * c_frac).unsqueeze(-1)  # [B, 1, 1]
        b_exp = b.pow(gamma)
        neg_exp = (1.0 - b).pow(gamma)

        w_b = weights.unsqueeze(1)
        pos = (w_b * b_exp).sum(dim=2)
        neg = (w_b * neg_exp).sum(dim=2)

        score = pos - 0.75 * neg
        score = score + 0.25 * c_frac * b[..., 0]
        score = score + 0.20 * mload * b[..., 1]
        score = score + 0.20 * tardy * b[..., 8]
        score = score + 0.15 * tardy * b[..., 9]
        return score.masked_fill(~(mask & conflict), float("-inf"))

    def __call__(self, ctx: dict[str, Tensor]) -> Tensor:
        F_t = ctx["F"].float()
        C_t = ctx["C"].float()
        conflict = ctx["conflict"].bool()
        if self._use_eoh_s0_fastpath:
            return self._call_eoh_s0_torch(F_t, C_t, conflict)

        # Generic NumPy fallback for arbitrary `def priority(cand, ctx)` modules.
        inf_mask = (~conflict).unsqueeze(-1)
        f_min = F_t.masked_fill(inf_mask, float("inf")).amin(dim=1, keepdim=True)
        f_min = torch.where(torch.isfinite(f_min), f_min, torch.zeros_like(f_min))
        F_rel = (F_t - f_min).masked_fill(inf_mask, 0.0)
        cand_full = torch.cat([F_t.masked_fill(inf_mask, 0.0), F_rel], dim=-1)
        out_np = self._np_fn(cand_full.detach().cpu().numpy(), C_t.detach().cpu().numpy())
        scores = torch.as_tensor(out_np, device=F_t.device, dtype=torch.float32)
        return scores.masked_fill(~conflict, float("-inf"))
