"""Unified Scorer wrapper encapsulating JSSP dispatching models (`moe`, `mlp`, `trm`, `eql`).

Supports BOTH:
- **Spec-driven `Policy` architectures** (primary: `NamedGatedMoE` / `"moe"`, where the JSON
  spec is the single source of truth, staged via `set_candidate_policy`, validated via
  `validate_schema`, and compiled via `compile()`), and
- **Weight-driven architectures** (`MLP` / `"mlp"`, `TinyRecursiveModel` / `"trm"`, `EQL` / `"eql"`).

Provides a single model-agnostic interface for `GTSim`, `Verifier`, `OracleTraceChecker`,
`LLMWriter`, and `main.py`.
"""

from __future__ import annotations

import copy
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch import Tensor

from models import (
    ALL_FEATURES,
    EQL,
    EQLConfig,
    MLP,
    MLPConfig,
    MoEConfig,
    NamedGatedMoE,
    Policy,
    TRMConfig,
    TinyRecursiveModel,
    make_default_spec,
    select_job,
    validate_spec,
)

# Registry mapping architecture name -> (ModelClass, ConfigClass).
MODEL_REGISTRY: dict[str, tuple[type[nn.Module], type]] = {
    "moe": (NamedGatedMoE, MoEConfig),
    "mlp": (MLP, MLPConfig),
    "trm": (TinyRecursiveModel, TRMConfig),
    "eql": (EQL, EQLConfig),
}


def register_model(name: str, model_cls: type[nn.Module], config_cls: type) -> None:
    """Register a new dispatcher architecture so `Scorer(name, ...)` can construct it."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Model registry name must be a non-empty string")
    MODEL_REGISTRY[key] = (model_cls, config_cls)


def resolve_device(device: Optional[str | torch.device]) -> torch.device:
    """Resolve `None` or `'auto'` into CUDA if available, otherwise CPU."""
    if device is None or (isinstance(device, str) and device.lower() == "auto"):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _instantiate_model(model_cls: type[nn.Module], cfg: Any) -> nn.Module:
    if model_cls is NamedGatedMoE:
        budget = getattr(cfg, "budget", None) or {}
        eff_k = min(int(cfg.k), int(budget["max_experts"])) if "max_experts" in budget else int(cfg.k)
        spec = (
            cfg.spec
            if cfg.spec is not None
            else make_default_spec(
                k=eff_k,
                routing=cfg.routing,
                use_due_dates=getattr(cfg, "use_due_dates", False),
            )
        )
        return NamedGatedMoE(spec)
    if model_cls is EQL:
        return EQL(
            n_layers=cfg.n_layers,
            unary=cfg.unary,
            n_each=cfg.n_each,
            n_mult=cfg.n_mult,
            division=cfg.division,
            use_context=cfg.use_context,
            theta=cfg.theta,
            init_scale=cfg.init_scale,
            seed=cfg.seed,
        )
    return model_cls(cfg)


class Scorer:
    """Unified wrapper around a neural/symbolic JSSP dispatching scorer (`moe`, `mlp`, `trm`, `eql`)."""

    def __init__(
        self,
        model_type: str = "moe",
        config: Optional[Any] = None,
        model: Optional[nn.Module] = None,
        device: Optional[str | torch.device] = None,
        **config_kwargs: Any,
    ) -> None:
        self._device = resolve_device(device)
        self.pending_policy: Optional[dict[str, Any]] = None

        if model is not None:
            if config is not None or config_kwargs:
                raise ValueError("Pass either `model` OR (`config` / `config_kwargs`), not both")
            self.model: nn.Module = model.to(self._device)
            self.config: Any = getattr(model, "config", None)
            self.model_type: str = model_type.strip().lower() if model_type else type(model).__name__.lower()
            return

        key = model_type.strip().lower()
        if key not in MODEL_REGISTRY:
            available = ", ".join(sorted(MODEL_REGISTRY))
            raise ValueError(f"Unknown model_type {model_type!r}. Registered models: {available}")

        model_cls, config_cls = MODEL_REGISTRY[key]
        if config is not None:
            if config_kwargs:
                raise ValueError("Cannot pass both an explicit `config` object and extra `config_kwargs`")
            if not isinstance(config, config_cls):
                raise TypeError(
                    f"Expected config of type {config_cls.__name__} for model_type={key!r}, "
                    f"got {type(config).__name__}"
                )
            cfg = config
        else:
            cfg = config_cls(**config_kwargs)

        self.model_type = key
        self.config = cfg
        self.model = _instantiate_model(model_cls, cfg).to(self._device)

    @property
    def is_policy_model(self) -> bool:
        """True when the wrapped network subclasses `models.policy.Policy` (takes `ctx`)."""
        return isinstance(self.model, Policy)

    @property
    def is_spec_driven(self) -> bool:
        """True when the wrapped network is compiled from a JSON spec (`NamedGatedMoE`)."""
        return isinstance(self.model, NamedGatedMoE)

    @property
    def device(self) -> torch.device:
        for param in self.model.parameters():
            return param.device
        for buf in self.model.buffers():
            return buf.device
        return self._device

    @property
    def use_due_dates(self) -> bool:
        """Whether due-date / tardiness features (`slack`, `due_gap`, `tardy_frac`) are enabled."""
        if self.config is not None and hasattr(self.config, "use_due_dates"):
            return bool(self.config.use_due_dates)
        return True

    @property
    def in_features(self) -> int:
        if self.config is not None and hasattr(self.config, "in_features"):
            return int(self.config.in_features)
        return len(ALL_FEATURES)

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.config is not None and hasattr(self.config, "feature_names"):
            return tuple(self.config.feature_names)
        return ALL_FEATURES

    @property
    def num_parameters(self) -> int:
        if isinstance(self.model, Policy) and hasattr(self.model, "n_params"):
            return int(self.model.n_params())
        return sum(p.numel() for p in self.model.parameters())

    def to(self, device: str | torch.device) -> Scorer:
        self._device = resolve_device(device)
        self.model.to(self._device)
        return self

    def eval(self) -> Scorer:
        self.model.eval()
        return self

    def train(self, mode: bool = True) -> Scorer:
        self.model.train(mode)
        return self

    # ------------------------------------------------------------------
    # Candidate Staging, Schema Validation & Compilation (for Verifier)
    # ------------------------------------------------------------------

    def set_candidate_policy(self, policy: dict[str, Any]) -> None:
        """Stage a proposed policy (MoE spec dict or weight dict) prior to verification & compile."""
        if self.is_spec_driven:
            self.pending_policy = copy.deepcopy(policy)
        else:
            self.pending_policy = {k: v.detach().clone() for k, v in policy.items()}

    def get_candidate_spec(self) -> Optional[dict[str, Any]]:
        """Return the staged MoE spec if present, otherwise the currently compiled MoE spec."""
        if not self.is_spec_driven:
            return None
        if self.pending_policy is not None:
            return self.pending_policy
        return self.model.to_spec()

    def validate_schema(self, check_budget: bool = True) -> tuple[bool, list[str]]:
        """Validate either the staged candidate policy or the currently active policy schema."""
        if self.is_spec_driven:
            spec = self.get_candidate_spec()
            if not isinstance(spec, dict):
                return False, ["MoE policy spec must be a JSON object/dict"]
            budget = getattr(self.config, "budget", None) if self.config is not None else None
            errs = validate_spec(
                spec,
                budget=budget,
                check_budget=check_budget,
                use_due_dates=self.use_due_dates,
            )
            return len(errs) == 0, errs

        # Weight-driven models (`mlp`, `trm`, `eql`): check keys, shapes, and finiteness.
        ref = self.model.state_dict()
        cand = self.pending_policy if self.pending_policy is not None else ref
        errs: list[str] = []
        if not isinstance(cand, dict) or not cand:
            return False, ["Weight dictionary must be a non-empty dict"]
        for k, v in cand.items():
            if k not in ref:
                errs.append(f"Unknown parameter key {k!r}")
                continue
            if not isinstance(v, Tensor):
                errs.append(f"Parameter {k!r} is not a Tensor")
                continue
            if tuple(v.shape) != tuple(ref[k].shape):
                errs.append(
                    f"Shape mismatch for {k!r}: expected {list(ref[k].shape)}, got {list(v.shape)}"
                )
            elif v.is_floating_point() and not torch.isfinite(v).all():
                errs.append(f"Non-finite values (NaN/Inf) in parameter {k!r}")
        return len(errs) == 0, errs

    def compile(self) -> None:
        """Compile the staged candidate policy into the active executable network."""
        if self.pending_policy is None:
            return
        if self.is_spec_driven:
            spec = copy.deepcopy(self.pending_policy)
            self.model = NamedGatedMoE.from_spec(spec).to(self._device)
            if isinstance(self.config, MoEConfig):
                self.config.spec = spec
                self.config.routing = spec.get("routing", self.config.routing)
                self.config.k = len(spec.get("experts", [])) or self.config.k
            self.pending_policy = None
            return

        proposed = self.pending_policy
        is_full = set(proposed.keys()) == set(self.model.state_dict().keys())
        self.load_weights(proposed, strict=is_full)
        self.pending_policy = None

    # ------------------------------------------------------------------
    # Scoring & Dispatching
    # ------------------------------------------------------------------

    def _prepare_policy_ctx(
        self,
        x_or_ctx: Tensor | dict[str, Any],
        conflict_mask: Optional[Tensor],
    ) -> dict[str, Any]:
        target_dev = self.device
        if isinstance(x_or_ctx, dict):
            F_t = x_or_ctx["F"].to(device=target_dev)
            c_mask = (
                conflict_mask.to(device=target_dev, dtype=torch.bool)
                if conflict_mask is not None
                else x_or_ctx["conflict"].to(device=target_dev, dtype=torch.bool)
            )
            C_t = (
                x_or_ctx["C"].to(device=target_dev)
                if "C" in x_or_ctx and x_or_ctx["C"] is not None
                else torch.zeros((F_t.shape[0], 5), device=target_dev, dtype=F_t.dtype)
            )
            out_ctx = dict(x_or_ctx)
            out_ctx["F"] = F_t
            out_ctx["conflict"] = c_mask
            out_ctx["C"] = C_t
            return out_ctx

        F_t = x_or_ctx.to(device=target_dev)
        if F_t.shape[-1] < len(ALL_FEATURES):
            pad = torch.zeros(
                (*F_t.shape[:-1], len(ALL_FEATURES) - F_t.shape[-1]),
                device=target_dev,
                dtype=F_t.dtype,
            )
            F_t = torch.cat([F_t, pad], dim=-1)
        c_mask = (
            conflict_mask.to(device=target_dev, dtype=torch.bool)
            if conflict_mask is not None
            else torch.ones(F_t.shape[:2], device=target_dev, dtype=torch.bool)
        )
        C_t = torch.zeros((F_t.shape[0], 5), device=target_dev, dtype=F_t.dtype)
        return {"F": F_t, "conflict": c_mask, "C": C_t}

    def _unpack_inputs(
        self,
        x_or_ctx: Tensor | dict[str, Any],
        conflict_mask: Optional[Tensor],
    ) -> tuple[Tensor, Optional[Tensor]]:
        """Accept either `(x_features, conflict_mask)` or a `GTSim` `ctx` dict."""
        if isinstance(x_or_ctx, dict):
            x_features = x_or_ctx["F"]
            if conflict_mask is None:
                conflict_mask = x_or_ctx.get("conflict")
            if x_features.shape[-1] == len(ALL_FEATURES) and self.in_features < len(ALL_FEATURES):
                x_features = x_features[..., : self.in_features]
        else:
            x_features = x_or_ctx

        x_features = x_features.to(device=self.device)
        if conflict_mask is not None:
            conflict_mask = conflict_mask.to(device=self.device, dtype=torch.bool)
        return x_features, conflict_mask

    def __call__(
        self,
        x_features: Tensor | dict[str, Any],
        conflict_mask: Optional[Tensor] = None,
        **kwargs: Any,
    ) -> Tensor:
        """Forward pass through the underlying model (accepts tensor or `GTSim` `ctx` dict)."""
        if self.is_policy_model:
            ctx = self._prepare_policy_ctx(x_features, conflict_mask)
            scores = self.model(ctx)
            return scores.masked_fill(~ctx["conflict"], float("-inf"))
        x_tensor, mask_tensor = self._unpack_inputs(x_features, conflict_mask)
        return self.model(x_tensor, conflict_mask=mask_tensor, **kwargs)

    def score(
        self,
        x_features: Tensor | dict[str, Any],
        conflict_mask: Optional[Tensor] = None,
        no_grad: bool = False,
        **kwargs: Any,
    ) -> Tensor:
        """Compute `[B, J]` priority scores with `-inf` outside `conflict_mask`."""
        if no_grad:
            with torch.no_grad():
                return self.__call__(x_features, conflict_mask=conflict_mask, **kwargs)
        return self.__call__(x_features, conflict_mask=conflict_mask, **kwargs)

    def dispatch(
        self,
        x_features: Tensor | dict[str, Any],
        conflict_mask: Optional[Tensor] = None,
        no_grad: bool = True,
        **kwargs: Any,
    ) -> tuple[Tensor, Tensor]:
        """Return `(winner_job_idx, scores)` using deterministic lowest-index tie-breaking."""
        scores = self.score(x_features, conflict_mask=conflict_mask, no_grad=no_grad, **kwargs)
        return select_job(scores), scores

    # ------------------------------------------------------------------
    # Explainability Passthroughs (NamedGatedMoE)
    # ------------------------------------------------------------------

    def explain(self, ctx: dict[str, Any], b: int, ja: int, jb: int) -> Optional[dict[str, Any]]:
        """Explain `score(ja) - score(jb)` across units/experts/gate if supported (`NamedGatedMoE`)."""
        if hasattr(self.model, "explain"):
            prepared = self._prepare_policy_ctx(ctx, None)
            return self.model.explain(prepared, b, ja, jb)
        return None

    def expert_choices(self, ctx: dict[str, Any]) -> Optional[Tensor]:
        """Return `[B, K]` per-expert winning job indices if supported (`NamedGatedMoE`)."""
        if hasattr(self.model, "expert_choices"):
            prepared = self._prepare_policy_ctx(ctx, None)
            return self.model.expert_choices(prepared)
        return None

    # ------------------------------------------------------------------
    # Weight / Spec Snapshots & Persistence
    # ------------------------------------------------------------------

    def named_parameters(self):
        return self.model.named_parameters()

    def get_weights(self, clone: bool = True, cpu: bool = False) -> dict[str, Tensor]:
        """Return the model's `state_dict` (detached; optionally cloned and/or moved to CPU)."""
        out: dict[str, Tensor] = {}
        for k, v in self.model.state_dict().items():
            t = v.detach()
            if cpu:
                t = t.cpu()
            if clone:
                t = t.clone()
            out[k] = t
        return out

    def load_weights(self, weights: dict[str, Tensor], strict: bool = True) -> None:
        """Load a full (`strict=True`) or partial (`strict=False`) weight dict into the model."""
        target_device = self.device
        moved = {k: v.to(device=target_device) for k, v in weights.items()}
        incompatible = self.model.load_state_dict(moved, strict=strict)
        if not strict and incompatible.unexpected_keys:
            raise KeyError(
                f"Unexpected parameter key(s) in partial weight update: "
                f"{incompatible.unexpected_keys}"
            )

    def clone_snapshot(self) -> dict[str, Tensor]:
        """Return an isolated deep CPU copy of all state_dict tensors."""
        return self.get_weights(clone=True, cpu=True)

    def get_policy_snapshot(self) -> dict[str, Any]:
        """Return an isolated snapshot of the active policy (JSON spec for MoE, CPU state_dict otherwise)."""
        if self.is_spec_driven:
            return copy.deepcopy(self.model.to_spec())
        return self.clone_snapshot()

    def restore_policy_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore a snapshot produced by `get_policy_snapshot()`."""
        self.pending_policy = None
        if self.is_spec_driven:
            spec = copy.deepcopy(snapshot)
            self.model = NamedGatedMoE.from_spec(spec).to(self._device)
            if isinstance(self.config, MoEConfig):
                self.config.spec = spec
                self.config.routing = spec.get("routing", self.config.routing)
                self.config.k = len(spec.get("experts", [])) or self.config.k
        else:
            self.load_weights(snapshot, strict=True)

    def save(self, path: str | Path) -> Path:
        """Save `model_type`, serialized `config`, and spec or CPU `state_dict` to a `.pt` checkpoint."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cfg_dict = asdict(self.config) if (self.config is not None and is_dataclass(self.config)) else None
        payload: dict[str, Any] = {
            "model_type": self.model_type,
            "config": cfg_dict,
        }
        if self.is_spec_driven:
            payload["spec"] = copy.deepcopy(self.model.to_spec())
        else:
            payload["state_dict"] = self.clone_snapshot()
        torch.save(payload, out_path)
        return out_path

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: Optional[str | torch.device] = None,
    ) -> Scorer:
        """Load a `Scorer` saved via `Scorer.save()`."""
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        model_type = payload["model_type"]
        cfg_dict = payload.get("config") or {}
        if "hidden_dims" in cfg_dict and isinstance(cfg_dict["hidden_dims"], list):
            cfg_dict["hidden_dims"] = tuple(cfg_dict["hidden_dims"])
        if "unary" in cfg_dict and isinstance(cfg_dict["unary"], list):
            cfg_dict["unary"] = tuple(cfg_dict["unary"])

        if "spec" in payload and payload["spec"] is not None:
            cfg_dict["spec"] = payload["spec"]
            return cls(model_type=model_type, device=device, **cfg_dict)

        scorer = cls(model_type=model_type, device=device, **cfg_dict)
        scorer.load_weights(payload["state_dict"], strict=True)
        return scorer

    def __repr__(self) -> str:
        return (
            f"Scorer(model_type={self.model_type!r}, in_features={self.in_features}, "
            f"params={self.num_parameters:,}, device={self.device})"
        )
