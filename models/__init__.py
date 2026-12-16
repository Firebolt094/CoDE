"""Model architectures for CEGIS-Dispatch."""

# Scale-free per-candidate JSSP features seen by the TRM.
BASE_FEATURES_TRM: tuple[str, ...] = (
    "pt",         # 0: processing time of the operation / mean op time
    "work_left",  # 1: remaining work of the job (this op incl.) / (M * mean op time)
    "ops_left",   # 2: operations left in the job (this op incl.) / M
    "wait",       # 3: ready wait time while machine was busy / mean op time
    "idle",       # 4: idle time machine would have before this op starts / mean op time
    "next_pt",    # 5: processing time of job's following op (0 if last) / mean op time
    "next_load",  # 6: remaining work queued for following op's machine / (J * mean op time)
    "progress",   # 7: fraction of the job already done (operations)
)

DUE_DATE_FEATURES_TRM: tuple[str, ...] = (
    "due_slack",  # 8: (due_date - earliest_start - remaining_work) / (M * mean op time)
    "due_in",     # 9: (due_date - earliest_start) / (M * mean op time)
)

ALL_FEATURES_TRM: tuple[str, ...] = BASE_FEATURES_TRM + DUE_DATE_FEATURES_TRM

# Backward-compatible aliases used by Scorer / MLP / TRM helpers.
BASE_FEATURES: tuple[str, ...] = BASE_FEATURES_TRM
DUE_DATE_FEATURES: tuple[str, ...] = DUE_DATE_FEATURES_TRM
ALL_FEATURES: tuple[str, ...] = ALL_FEATURES_TRM

# Feature names used by the learned policies (BasicMLP, NamedGatedMoE, EQL); specs refer to these names.
from .policy import (
    BASE_FEATURES as BASE_FEATURES_POLICY,              # the 10 columns of F
    REL_FEATURES as REL_FEATURES_POLICY,                # F minus its conflict-set minimum
    CANDIDATE_FEATURES as CANDIDATE_FEATURES_POLICY,    # BASE + REL: 20 per-candidate inputs
    CONTEXT_FEATURES as CONTEXT_FEATURES_POLICY,        # 5 per-decision context inputs (ctx["C"])
    LinearComparison,
    Policy,
    candidate_inputs,
    context_features,
    parse_condition,
)

from .configs import (
    EQLConfig,
    MLPConfig,
    MoEConfig,
    TRMConfig,
    TRMForwardOutput,
    TRMLossOutput,
    TRMStepOutput,
)
from .eql import EQL
from .layers import (
    GELUMLP,
    MultiHeadSelfAttention,
    RMSNorm,
    SwiGLUMLP,
)
from .mlp import MLP
from .moe import (
    CLAIM_TYPES,
    DEFAULT_BUDGET,
    ROUTINGS,
    NamedGatedMoE,
    make_budget,
    make_default_spec,
    validate_claims,
    validate_spec,
)
from .trm import (
    TRMBackbone,
    TRMBlock,
    TinyRecursiveModel,
)
from .utils import (
    build_mlp,
    build_norm,
    compute_trm_step_loss,
    deep_supervision_step,
    select_job,
)

__all__ = [
    "ALL_FEATURES",
    "ALL_FEATURES_TRM",
    "BASE_FEATURES",
    "BASE_FEATURES_POLICY",
    "BASE_FEATURES_TRM",
    "CANDIDATE_FEATURES_POLICY",
    "CLAIM_TYPES",
    "CONTEXT_FEATURES_POLICY",
    "DEFAULT_BUDGET",
    "DUE_DATE_FEATURES",
    "DUE_DATE_FEATURES_TRM",
    "EQL",
    "EQLConfig",
    "GELUMLP",
    "LinearComparison",
    "MLP",
    "MLPConfig",
    "MoEConfig",
    "MultiHeadSelfAttention",
    "NamedGatedMoE",
    "Policy",
    "REL_FEATURES_POLICY",
    "RMSNorm",
    "ROUTINGS",
    "SwiGLUMLP",
    "TRMBackbone",
    "TRMBlock",
    "TRMConfig",
    "TRMForwardOutput",
    "TRMLossOutput",
    "TRMStepOutput",
    "TinyRecursiveModel",
    "build_mlp",
    "build_norm",
    "candidate_inputs",
    "compute_trm_step_loss",
    "context_features",
    "deep_supervision_step",
    "make_default_spec",
    "parse_condition",
    "select_job",
    "validate_claims",
    "validate_spec",
]
