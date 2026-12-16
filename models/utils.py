from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .configs import TRMConfig, TRMLossOutput
from .layers import GELUMLP, RMSNorm, SwiGLUMLP

if TYPE_CHECKING:
    from .trm import TinyRecursiveModel


def build_norm(config: TRMConfig) -> nn.Module:
    if config.norm_type == "rmsnorm":
        return RMSNorm(config.d_model, eps=config.norm_eps)
    return nn.LayerNorm(config.d_model, eps=config.norm_eps)


def build_mlp(config: TRMConfig) -> nn.Module:
    if config.mlp_type == "swiglu":
        return SwiGLUMLP(config.d_model, config.d_ff, bias=config.bias, dropout=config.dropout)
    return GELUMLP(config.d_model, config.d_ff, bias=config.bias, dropout=config.dropout)



def select_job(scores: Tensor) -> Tensor:
    """Choose the highest-scoring job index along the last dimension.

    Guarantees deterministic tie-breaking toward the lowest job index `0 .. J-1`
    on both CPU and CUDA backends.
    """
    if scores.ndim < 1:
        raise ValueError(f"Expected scores with at least 1 dimension, got shape {tuple(scores.shape)}")
    num_jobs = scores.shape[-1]
    max_vals = scores.max(dim=-1, keepdim=True).values
    is_max = scores == max_vals
    job_idx = torch.arange(num_jobs, device=scores.device, dtype=torch.long).expand_as(scores)
    return torch.where(is_max, job_idx, num_jobs).min(dim=-1).values



def compute_trm_step_loss(
    scores: Tensor,
    q_logit: Tensor,
    target_job: Tensor,
    q_loss_weight: float = 1.0,
    active_mask: Optional[Tensor] = None,
) -> TRMLossOutput:
    """Compute Figure 3 loss for one supervision step: CE on dispatch scores + BCE on halting head.

    Args:
        scores: Dispatch scores `[B, J]` (`-inf` outside conflict set).
        q_logit: Halting / correctness logits `[B]`.
        target_job: Ground-truth job index `[B]` (must lie inside the conflict set).
        q_loss_weight: Scalar multiplier on the `Q_head` BCE loss (Figure 3 uses `1.0`).
        active_mask: Optional boolean mask `[B]` selecting non-halted instances.
    """
    target_job = target_job.to(device=scores.device, dtype=torch.long)

    if active_mask is not None:
        active_mask = active_mask.to(device=scores.device, dtype=torch.bool)
        if not active_mask.any():
            zero = scores.sum() * 0.0
            return TRMLossOutput(loss=zero, ce_loss=zero, q_loss=zero, accuracy=zero)
        scores = scores[active_mask]
        q_logit = q_logit[active_mask]
        target_job = target_job[active_mask]

    ce_loss = F.cross_entropy(scores, target_job)
    pred_job = select_job(scores.detach())
    is_correct = (pred_job == target_job).to(dtype=q_logit.dtype)
    q_loss = F.binary_cross_entropy_with_logits(q_logit, is_correct)
    total_loss = ce_loss + q_loss_weight * q_loss
    accuracy = is_correct.mean()
    return TRMLossOutput(loss=total_loss, ce_loss=ce_loss, q_loss=q_loss, accuracy=accuracy)


def deep_supervision_step(
    model: TinyRecursiveModel,
    optimizer: torch.optim.Optimizer,
    x_features: Tensor,
    target_job: Tensor,
    conflict_mask: Optional[Tensor] = None,
    n_supervision: Optional[int] = None,
    q_loss_weight: float = 1.0,
    early_stop: bool = True,
    max_grad_norm: Optional[float] = None,
) -> dict[str, float]:
    """Execute one Figure 3 Deep Supervision training iteration across up to `N_sup` steps.

    Recomputes `x = model.input_embedding(...)` on each supervision step and runs an
    optimizer update per step while carrying detached `(y, z)` states forward.
    """
    conflict_mask = model._validate_inputs(x_features, conflict_mask)
    bsz, num_jobs, _ = x_features.shape
    max_steps = model.config.n_supervision if n_supervision is None else n_supervision
    target_job = target_job.to(device=x_features.device, dtype=torch.long)

    y, z = model.init_state(bsz, num_jobs, device=x_features.device, dtype=x_features.dtype)
    active = torch.ones(bsz, dtype=torch.bool, device=x_features.device)
    steps_per_item = torch.zeros(bsz, dtype=torch.long, device=x_features.device)
    final_preds = torch.zeros(bsz, dtype=torch.long, device=x_features.device)

    total_loss_sum = 0.0
    ce_loss_sum = 0.0
    q_loss_sum = 0.0
    steps_run = 0

    for _ in range(max_steps):
        if not active.any():
            break

        optimizer.zero_grad(set_to_none=True)
        x = model.input_embedding(x_features, conflict_mask=conflict_mask)
        step_out = model.deep_recursion(x, y, z, conflict_mask=conflict_mask)
        loss_out = compute_trm_step_loss(
            scores=step_out.scores,
            q_logit=step_out.q_logit,
            target_job=target_job,
            q_loss_weight=q_loss_weight,
            active_mask=active,
        )

        loss_out.loss.backward()
        if max_grad_norm is not None:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        steps_run += 1
        steps_per_item = steps_per_item + active.to(torch.long)
        total_loss_sum += float(loss_out.loss.detach().item())
        ce_loss_sum += float(loss_out.ce_loss.detach().item())
        q_loss_sum += float(loss_out.q_loss.detach().item())

        step_preds = select_job(step_out.scores.detach())
        final_preds = torch.where(active, step_preds, final_preds)
        y = torch.where(active[:, None, None], step_out.y, y)
        z = torch.where(active[:, None, None], step_out.z, z)

        if early_stop:
            newly_halted = step_out.q_logit.detach() > model.config.halt_threshold
            active = active & ~newly_halted

    denom = max(steps_run, 1)
    final_accuracy = float((final_preds == target_job).float().mean().item())
    return {
        "loss": total_loss_sum / denom,
        "ce_loss": ce_loss_sum / denom,
        "q_loss": q_loss_sum / denom,
        "final_accuracy": final_accuracy,
        "steps_run": float(steps_run),
        "avg_steps_per_instance": float(steps_per_item.float().mean().item()),
    }
