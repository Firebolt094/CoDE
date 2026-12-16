"""Simple 3-layer MLP dispatcher for static Job Shop Scheduling Problem (JSSP).

Applies a compact, permutation-equivariant 3-layer feed-forward network
(`fc1 -> act -> fc2 -> act -> fc3`) independently to each job's `NF` scale-free
features and masks non-conflict jobs with `-inf`.

Defaults to ReLU activations with `hidden_dims=(16, 16)` (465 parameters for
`NF=10`), making the network both exact-encodable in Z3/MILP property verifiers
and small enough for transparent Weight Space Programming (WSP).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from torch import Tensor

from .configs import MLPConfig
from .utils import select_job


def _build_activation(name: str) -> nn.Module:
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    raise ValueError(f"Unsupported activation: {name!r}")


class MLP(nn.Module):
    """3-layer MLP dispatcher mapping `[B, J, NF]` job features to `[B, J]` priority scores.

    Explicit layer names (`fc1`, `fc2`, `fc3`) are preserved without `nn.Sequential`
    wrapping so Z3/MILP verifiers and external Weight Space Programming tools can
    directly inspect and edit each layer's weight and bias tensors.
    """

    def __init__(self, config: Optional[MLPConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else MLPConfig()
        h1, h2 = self.config.hidden_dims

        self.fc1 = nn.Linear(self.config.in_features, h1, bias=self.config.bias)
        self.act1 = _build_activation(self.config.activation)
        self.dropout1 = nn.Dropout(self.config.dropout)

        self.fc2 = nn.Linear(h1, h2, bias=self.config.bias)
        self.act2 = _build_activation(self.config.activation)
        self.dropout2 = nn.Dropout(self.config.dropout)

        self.fc3 = nn.Linear(h2, 1, bias=self.config.bias)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        for idx, layer in enumerate((self.fc1, self.fc2, self.fc3)):
            if std is not None:
                nn.init.trunc_normal_(layer.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
            elif self.config.activation == "relu" and idx < 2:
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            else:
                nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def _validate_inputs(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor],
    ) -> Optional[Tensor]:
        if x_features.ndim != 3:
            raise ValueError(
                f"Expected x_features with shape [B, J, NF], got {tuple(x_features.shape)}"
            )
        if x_features.shape[-1] != self.config.in_features:
            raise ValueError(
                f"Expected {self.config.in_features} input features "
                f"(use_due_dates={self.config.use_due_dates}), got {x_features.shape[-1]}"
            )
        if conflict_mask is not None:
            if conflict_mask.shape != x_features.shape[:2]:
                raise ValueError(
                    f"Expected conflict_mask shape {tuple(x_features.shape[:2])}, "
                    f"got {tuple(conflict_mask.shape)}"
                )
            conflict_mask = conflict_mask.to(device=x_features.device, dtype=torch.bool)
        return conflict_mask

    def forward(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute `[B, J]` priority scores; jobs outside `conflict_mask` are set to `-inf`."""
        conflict_mask = self._validate_inputs(x_features, conflict_mask)

        h = self.dropout1(self.act1(self.fc1(x_features)))
        h = self.dropout2(self.act2(self.fc2(h)))
        scores = self.fc3(h).squeeze(-1)  # [B, J]

        if conflict_mask is not None:
            scores = scores.masked_fill(~conflict_mask, float("-inf"))
        return scores

    def dispatch(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return `(winner_job_idx, scores)` with deterministic lowest-index tie-breaking."""
        scores = self.forward(x_features, conflict_mask=conflict_mask)
        return select_job(scores), scores
