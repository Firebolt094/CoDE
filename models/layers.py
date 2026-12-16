
from torch import nn, Tensor
import torch
import torch.nn.functional as F
from typing import Optional

class RMSNorm(nn.Module):
    """Explicit Root Mean Square Layer Normalization (compatible across PyTorch 2.x)."""

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: Tensor) -> Tensor:
        x_float = x.float()
        rms = torch.rsqrt(x_float.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_float * rms).to(x.dtype) * self.weight


class MultiHeadSelfAttention(nn.Module):
    """Bidirectional, permutation-equivariant multi-head self-attention with explicit projections."""

    def __init__(self, d_model: int, n_heads: int, bias: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.scale = self.d_head ** -0.5

        # Explicit un-fused projections for transparent weight inspection and editing.
        self.q_proj = nn.Linear(d_model, d_model, bias=bias)
        self.k_proj = nn.Linear(d_model, d_model, bias=bias)
        self.v_proj = nn.Linear(d_model, d_model, bias=bias)
        self.o_proj = nn.Linear(d_model, d_model, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor, key_mask: Optional[Tensor] = None) -> Tensor:
        bsz, num_jobs, _ = x.shape

        q = self.q_proj(x).view(bsz, num_jobs, self.n_heads, self.d_head).transpose(1, 2)
        k = self.k_proj(x).view(bsz, num_jobs, self.n_heads, self.d_head).transpose(1, 2)
        v = self.v_proj(x).view(bsz, num_jobs, self.n_heads, self.d_head).transpose(1, 2)

        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if key_mask is not None:
            # key_mask: [B, J], True = attendable job key
            attn_logits = attn_logits.masked_fill(~key_mask[:, None, None, :], float("-inf"))
            attn_weights = torch.softmax(attn_logits.float(), dim=-1)
            attn_weights = torch.nan_to_num(attn_weights, nan=0.0).to(v.dtype)
        else:
            attn_weights = torch.softmax(attn_logits.float(), dim=-1).to(v.dtype)

        attn_weights = self.attn_dropout(attn_weights)
        out = torch.matmul(attn_weights, v)
        out = out.transpose(1, 2).contiguous().view(bsz, num_jobs, self.d_model)
        return self.o_proj(out)


class SwiGLUMLP(nn.Module):
    """SwiGLU feed-forward block with separate gate, up, and down linear layers."""

    def __init__(self, d_model: int, d_ff: int, bias: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.up_proj = nn.Linear(d_model, d_ff, bias=bias)
        self.down_proj = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        hidden = F.silu(self.gate_proj(x)) * self.up_proj(x)
        return self.down_proj(self.dropout(hidden))


class GELUMLP(nn.Module):
    """Standard two-layer GELU feed-forward block."""

    def __init__(self, d_model: int, d_ff: int, bias: bool = False, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=bias)
        self.fc2 = nn.Linear(d_ff, d_model, bias=bias)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.dropout(F.gelu(self.fc1(x))))

