"""Tiny Recursive Model (TRM) for static Job Shop Scheduling Problem (JSSP) dispatching.

Implements the architecture from Figure 1 and deep-supervision recursion algorithm
from Figure 3 of "Less is More: Recursive Reasoning with Tiny Networks":
- A single shared tiny Transformer-style network (`net`, default 4 layers) iteratively
  updates a latent reasoning state `z` given `(x, y, z)` for `n` steps and then refines
  the answer state `y` given `(y, z)` (`latent_recursion`).
- `deep_recursion` executes `T - 1` gradient-free cycles followed by `1` gradient cycle,
  detaching `(y, z)` for carryover across up to `N_sup = 16` deep-supervision steps.
- Permutation-equivariant across the `J` jobs (no job-index positional encoding) so the
  same weights generalize across arbitrary job counts `J`.
- All linear projections (`q_proj`, `k_proj`, `v_proj`, `o_proj`, and MLP projections)
  are kept explicit and un-fused so an external Weight Space Programming (WSP) toolkit
  can cleanly inspect, trace, and surgically edit individual weights.
"""

from __future__ import annotations
from typing import Optional
import torch
import torch.nn as nn
from torch import Tensor
from .configs import TRMConfig, TRMForwardOutput, TRMStepOutput
from .layers import MultiHeadSelfAttention, RMSNorm
from .utils import build_mlp, build_norm, select_job


class TRMBlock(nn.Module):
    """Single Self-Attention + Add & Norm + MLP + Add & Norm block (Figure 1)."""

    def __init__(self, config: TRMConfig) -> None:
        super().__init__()
        self.norm_placement = config.norm_placement
        self.attn = MultiHeadSelfAttention(
            d_model=config.d_model,
            n_heads=config.n_heads,
            bias=config.bias,
            dropout=config.dropout,
        )
        self.norm1 = build_norm(config)
        self.mlp = build_mlp(config)
        self.norm2 = build_norm(config)
        self.resid_dropout = nn.Dropout(config.dropout)

    def forward(self, x: Tensor, key_mask: Optional[Tensor] = None) -> Tensor:
        if self.norm_placement == "post":
            x = self.norm1(x + self.resid_dropout(self.attn(x, key_mask=key_mask)))
            x = self.norm2(x + self.resid_dropout(self.mlp(x)))
            return x

        x = x + self.resid_dropout(self.attn(self.norm1(x), key_mask=key_mask))
        x = x + self.resid_dropout(self.mlp(self.norm2(x)))
        return x


class TRMBackbone(nn.Module):
    """Shared `num_layers`-layer tiny network reused across all recursion steps."""

    def __init__(self, config: TRMConfig) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TRMBlock(config) for _ in range(config.num_layers)])

    def forward(self, h: Tensor, key_mask: Optional[Tensor] = None) -> Tensor:
        for block in self.blocks:
            h = block(h, key_mask=key_mask)
        return h


class TinyRecursiveModel(nn.Module):
    """Tiny Recursive Model (TRM) for static JSSP conflict-set job dispatching.

    Args:
        config: `TRMConfig` controlling feature count, backbone width/depth,
            conflict-set conditioning, and recursion/supervision budgets.
    """

    def __init__(self, config: Optional[TRMConfig] = None) -> None:
        super().__init__()
        self.config = config if config is not None else TRMConfig()

        # Input embedding: explicit linear projection from NF scale-free features to d_model.
        self.input_proj = nn.Linear(
            self.config.in_features,
            self.config.d_model,
            bias=self.config.bias,
        )
        self.conflict_embed: Optional[nn.Embedding] = (
            nn.Embedding(2, self.config.d_model)
            if self.config.condition_on_conflict_mask
            else None
        )

        # Permutation-equivariant initial states broadcast across arbitrary J jobs.
        self.y_init = nn.Parameter(torch.empty(1, 1, self.config.d_model))
        self.z_init = nn.Parameter(torch.empty(1, 1, self.config.d_model))

        # Shared tiny recursive network (Figure 1: 4x Self-Attention + Add&Norm + MLP + Add&Norm).
        self.net = TRMBackbone(self.config)

        # Reverse embedding (output_head) and ACT halting head (q_head).
        self.output_head = nn.Linear(self.config.d_model, 1, bias=self.config.bias)
        self.q_head = nn.Linear(self.config.d_model, 1, bias=True)

        self._init_weights()

    def _init_weights(self) -> None:
        std = self.config.init_std
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
            elif isinstance(module, (RMSNorm, nn.LayerNorm)):
                nn.init.ones_(module.weight)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

        nn.init.trunc_normal_(self.y_init, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)
        nn.init.trunc_normal_(self.z_init, mean=0.0, std=std, a=-2.0 * std, b=2.0 * std)

        # Initialize halting head negatively so early stopping starts off until learned.
        nn.init.zeros_(self.q_head.weight)
        nn.init.constant_(self.q_head.bias, self.config.q_head_init_bias)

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

    def init_state(
        self,
        batch_size: int,
        num_jobs: int,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> tuple[Tensor, Tensor]:
        """Return initial `(y, z)` states broadcast to `[B, J, d_model]`."""
        y = self.y_init.to(device=device, dtype=dtype).expand(batch_size, num_jobs, self.config.d_model)
        z = self.z_init.to(device=device, dtype=dtype).expand(batch_size, num_jobs, self.config.d_model)
        return y, z

    def input_embedding(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Project `[B, J, NF]` features into `[B, J, d_model]`."""
        conflict_mask = self._validate_inputs(x_features, conflict_mask)
        x = self.input_proj(x_features)
        if self.conflict_embed is not None:
            if conflict_mask is None:
                mask_idx = torch.ones(
                    x_features.shape[:2], dtype=torch.long, device=x_features.device
                )
            else:
                mask_idx = conflict_mask.to(dtype=torch.long)
            x = x + self.conflict_embed(mask_idx)
        return x

    def project_output(
        self,
        y: Tensor,
        conflict_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Reverse embedding from `y` `[B, J, d_model]` to masked dispatch scores `[B, J]`."""
        scores = self.output_head(y).squeeze(-1)
        if conflict_mask is not None:
            scores = scores.masked_fill(~conflict_mask, float("-inf"))
        return scores

    def project_q(
        self,
        y: Tensor,
        conflict_mask: Optional[Tensor] = None,
    ) -> Tensor:
        """Halting / correctness logit `[B]` via permutation-invariant masked mean pooling."""
        if conflict_mask is not None:
            mask_f = conflict_mask.to(dtype=y.dtype).unsqueeze(-1)
            denom = mask_f.sum(dim=1).clamp_min(1.0)
            pooled = (y * mask_f).sum(dim=1) / denom
        else:
            pooled = y.mean(dim=1)
        return self.q_head(pooled).squeeze(-1)

    def latent_recursion(
        self,
        x: Tensor,
        y: Tensor,
        z: Tensor,
        n: Optional[int] = None,
        key_mask: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor]:
        """Figure 3 `latent_recursion`: update `z` `n` times given `(x, y, z)`, then `y` given `(y, z)`."""
        steps = self.config.n_latent if n is None else n
        for _ in range(steps):
            z = self.net(x + y + z, key_mask=key_mask)
        y = self.net(y + z, key_mask=key_mask)
        return y, z

    def deep_recursion(
        self,
        x: Tensor,
        y: Tensor,
        z: Tensor,
        conflict_mask: Optional[Tensor] = None,
        n: Optional[int] = None,
        T: Optional[int] = None,
    ) -> TRMStepOutput:
        """Figure 3 `deep_recursion`: `T - 1` no-grad cycles + `1` grad cycle, returning detached `(y, z)`."""
        cycles = self.config.T_cycles if T is None else T
        if conflict_mask is not None:
            conflict_mask = conflict_mask.to(device=x.device, dtype=torch.bool)
        key_mask = (
            conflict_mask
            if (self.config.attend_only_conflict and conflict_mask is not None)
            else None
        )

        if cycles > 1:
            with torch.no_grad():
                for _ in range(cycles - 1):
                    y, z = self.latent_recursion(x, y, z, n=n, key_mask=key_mask)

        y, z = self.latent_recursion(x, y, z, n=n, key_mask=key_mask)
        scores = self.project_output(y, conflict_mask=conflict_mask)
        q_logit = self.project_q(y, conflict_mask=conflict_mask)
        return TRMStepOutput(y=y.detach(), z=z.detach(), scores=scores, q_logit=q_logit)

    def forward(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor] = None,
        n_supervision: Optional[int] = None,
        early_stop: bool = True,
        return_all_steps: bool = False,
    ) -> Tensor | TRMForwardOutput:
        """Run up to `n_supervision` refinement steps and return `[B, J]` dispatch scores.

        Args:
            x_features: Scale-free per-job feature tensor of shape `[B, J, NF]`.
            conflict_mask: Optional boolean mask `[B, J]` (`True` = in conflict set).
                Jobs outside the conflict set are overwritten with `-inf`.
            n_supervision: Override for `config.n_supervision` (default `16`).
            early_stop: If `True`, freeze each instance once `q_logit > halt_threshold`
                and exit early when all instances in the batch have halted.
            return_all_steps: If `True`, return a `TRMForwardOutput` containing per-step
                trajectories in addition to final scores.
        """
        conflict_mask = self._validate_inputs(x_features, conflict_mask)
        bsz, num_jobs, _ = x_features.shape
        max_steps = self.config.n_supervision if n_supervision is None else n_supervision

        x = self.input_embedding(x_features, conflict_mask=conflict_mask)
        y, z = self.init_state(bsz, num_jobs, device=x.device, dtype=x.dtype)

        active = torch.ones(bsz, dtype=torch.bool, device=x.device)
        steps_used = torch.zeros(bsz, dtype=torch.long, device=x.device)
        step_scores: list[Tensor] = []
        step_q_logits: list[Tensor] = []

        final_scores: Optional[Tensor] = None
        final_q: Optional[Tensor] = None

        for step in range(max_steps):
            step_out = self.deep_recursion(x, y, z, conflict_mask=conflict_mask)
            steps_used = steps_used + active.to(torch.long)

            if final_scores is None or final_q is None:
                final_scores = step_out.scores
                final_q = step_out.q_logit
            else:
                final_scores = torch.where(active[:, None], step_out.scores, final_scores)
                final_q = torch.where(active, step_out.q_logit, final_q)

            y = torch.where(active[:, None, None], step_out.y, y)
            z = torch.where(active[:, None, None], step_out.z, z)

            if return_all_steps:
                step_scores.append(final_scores)
                step_q_logits.append(final_q)

            if early_stop:
                newly_halted = step_out.q_logit.detach() > self.config.halt_threshold
                active = active & ~newly_halted
                if not active.any():
                    break

        assert final_scores is not None and final_q is not None
        if return_all_steps:
            return TRMForwardOutput(
                scores=final_scores,
                q_logit=final_q,
                steps_used=steps_used,
                step_scores=step_scores,
                step_q_logits=step_q_logits,
            )
        return final_scores

    def dispatch(
        self,
        x_features: Tensor,
        conflict_mask: Optional[Tensor] = None,
        n_supervision: Optional[int] = None,
        early_stop: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Return `(winner_job_idx, scores)` with deterministic lowest-index tie-breaking."""
        scores = self.forward(
            x_features,
            conflict_mask=conflict_mask,
            n_supervision=n_supervision,
            early_stop=early_stop,
            return_all_steps=False,
        )
        assert isinstance(scores, Tensor)
        return select_job(scores), scores

