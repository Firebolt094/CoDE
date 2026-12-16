from dataclasses import dataclass
from . import ALL_FEATURES_TRM, BASE_FEATURES_POLICY, BASE_FEATURES_TRM
from .policy import MAKESPAN_BASE_FEATURES as MAKESPAN_BASE_FEATURES_POLICY
from typing import Any, Literal, NamedTuple, Optional
from torch import Tensor

@dataclass
class TRMConfig:
    """Configuration for the JSSP Tiny Recursive Model."""

    # Input feature schema
    use_due_dates: bool = True
    num_features: Optional[int] = None

    # Backbone architecture (defaults follow Figure 1's 4x block at compact WSP-friendly scale)
    d_model: int = 64
    n_heads: int = 4
    num_layers: int = 4
    d_ff: int = 128
    norm_type: Literal["rmsnorm", "layernorm"] = "rmsnorm"
    norm_placement: Literal["post", "pre"] = "post"
    mlp_type: Literal["swiglu", "gelu"] = "swiglu"
    bias: bool = False
    dropout: float = 0.0
    norm_eps: float = 1e-6

    # JSSP conflict-set handling
    condition_on_conflict_mask: bool = True
    attend_only_conflict: bool = False

    # TRM recursion and deep-supervision defaults (Figure 1 & Figure 3)
    n_latent: int = 6
    T_cycles: int = 3
    n_supervision: int = 16
    halt_threshold: float = 0.0
    q_head_init_bias: float = -5.0
    init_std: float = 0.02

    def __post_init__(self) -> None:
        if self.in_features <= 0:
            raise ValueError(f"in_features must be positive, got {self.in_features}")
        if self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("d_model and n_heads must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.d_ff <= 0:
            raise ValueError(f"d_ff must be positive, got {self.d_ff}")
        if self.norm_type not in ("rmsnorm", "layernorm"):
            raise ValueError(f"Unsupported norm_type: {self.norm_type!r}")
        if self.norm_placement not in ("post", "pre"):
            raise ValueError(f"Unsupported norm_placement: {self.norm_placement!r}")
        if self.mlp_type not in ("swiglu", "gelu"):
            raise ValueError(f"Unsupported mlp_type: {self.mlp_type!r}")
        if self.n_latent < 1:
            raise ValueError(f"n_latent must be >= 1, got {self.n_latent}")
        if self.T_cycles < 1:
            raise ValueError(f"T_cycles must be >= 1, got {self.T_cycles}")
        if self.n_supervision < 1:
            raise ValueError(f"n_supervision must be >= 1, got {self.n_supervision}")

    @property
    def in_features(self) -> int:
        if self.num_features is not None:
            return self.num_features
        return len(ALL_FEATURES_TRM) if self.use_due_dates else len(BASE_FEATURES_TRM)

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.num_features is None:
            return ALL_FEATURES_TRM if self.use_due_dates else BASE_FEATURES_TRM
        if self.num_features == len(ALL_FEATURES_TRM):
            return ALL_FEATURES_TRM
        if self.num_features == len(BASE_FEATURES_TRM):
            return BASE_FEATURES_TRM
        return tuple(f"feat_{i}" for i in range(self.num_features))


@dataclass
class MLPConfig:
    """Configuration for the 3-layer JSSP dispatching MLP."""

    use_due_dates: bool = True
    num_features: Optional[int] = None
    hidden_dims: tuple[int, int] = (16, 16)
    activation: Literal["relu", "gelu", "silu"] = "relu"
    bias: bool = True
    dropout: float = 0.0
    init_std: Optional[float] = None  # None -> Kaiming init for ReLU, Xavier otherwise

    def __post_init__(self) -> None:
        if self.in_features <= 0:
            raise ValueError(f"in_features must be positive, got {self.in_features}")
        if len(self.hidden_dims) != 2 or any(h <= 0 for h in self.hidden_dims):
            raise ValueError(
                f"hidden_dims must be a tuple of 2 positive ints, got {self.hidden_dims}"
            )
        if self.activation not in ("relu", "gelu", "silu"):
            raise ValueError(f"Unsupported activation: {self.activation!r}")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}")

    @property
    def in_features(self) -> int:
        if self.num_features is not None:
            return self.num_features
        return len(ALL_FEATURES_TRM) if self.use_due_dates else len(BASE_FEATURES_TRM)

    @property
    def feature_names(self) -> tuple[str, ...]:
        if self.num_features is None:
            return ALL_FEATURES_TRM if self.use_due_dates else BASE_FEATURES_TRM
        if self.num_features == len(ALL_FEATURES_TRM):
            return ALL_FEATURES_TRM
        if self.num_features == len(BASE_FEATURES_TRM):
            return BASE_FEATURES_TRM
        return tuple(f"feat_{i}" for i in range(self.num_features))


@dataclass
class MoEConfig:
    """Configuration for the spec-driven `NamedGatedMoE` policy."""

    k: int = 2
    routing: Literal["soft", "hard"] = "hard"
    spec: Optional[dict[str, Any]] = None
    budget: Optional[dict[str, int]] = None
    use_due_dates: bool = True

    def __post_init__(self) -> None:
        if self.k < 1:
            raise ValueError(f"k must be >= 1, got {self.k}")
        if self.routing not in ("soft", "hard"):
            raise ValueError(f"Unsupported routing: {self.routing!r}")

    @property
    def in_features(self) -> int:
        return len(BASE_FEATURES_POLICY) if self.use_due_dates else len(MAKESPAN_BASE_FEATURES_POLICY)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(BASE_FEATURES_POLICY) if self.use_due_dates else tuple(MAKESPAN_BASE_FEATURES_POLICY)


@dataclass
class EQLConfig:
    """Configuration for the Equation-Learner (`EQL`) policy ablation."""

    n_layers: int = 1
    unary: tuple[str, ...] = ("id", "relu", "sq")
    n_each: int = 2
    n_mult: int = 2
    division: bool = False
    use_context: bool = True
    theta: float = 1e-3
    init_scale: float = 0.3
    seed: Optional[int] = None
    use_due_dates: bool = True

    @property
    def in_features(self) -> int:
        return len(BASE_FEATURES_POLICY) if self.use_due_dates else len(MAKESPAN_BASE_FEATURES_POLICY)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return tuple(BASE_FEATURES_POLICY) if self.use_due_dates else tuple(MAKESPAN_BASE_FEATURES_POLICY)


class TRMStepOutput(NamedTuple):
    """Output of a single `deep_recursion` call."""

    y: Tensor        # Detached answer state [B, J, d_model]
    z: Tensor        # Detached latent reasoning state [B, J, d_model]
    scores: Tensor   # Per-job dispatch scores [B, J] (-inf outside conflict set)
    q_logit: Tensor  # Halting / correctness logit [B]


class TRMForwardOutput(NamedTuple):
    """Full output of `TinyRecursiveModel.forward(..., return_all_steps=True)`."""

    scores: Tensor                 # Final per-job dispatch scores [B, J]
    q_logit: Tensor                # Final halting logit [B]
    steps_used: Tensor             # Supervision steps executed per batch element [B]
    step_scores: list[Tensor]      # Per-step scores list, each [B, J]
    step_q_logits: list[Tensor]    # Per-step q_logits list, each [B]


class TRMLossOutput(NamedTuple):
    """Loss breakdown for one TRM deep-supervision step."""

    loss: Tensor      # Combined CE + q_loss_weight * BCE loss
    ce_loss: Tensor   # Softmax cross-entropy over conflict-set dispatch scores
    q_loss: Tensor    # Binary cross-entropy on halting head q_logit
    accuracy: Tensor  # Exact dispatch match rate for this step