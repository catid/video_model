"""GMoE routing primitives, auxiliary losses, and loss-free load-balancing controllers.

Adapted from the audited GB300 GMoE kernel suite (`bd54035` / `3fefb1d` / `b6a1e0c`) with:
  - FP64 preservation (`_atleast_fp32`) so CPU `torch.autograd.gradcheck` runs natively in FP64
    while BF16/FP16 inputs are promoted to FP32 for numerically stable routing.
  - LongCat-Flash proportional bias controller (`update_lossfree_bias_prop`, `bias_mode="prop"`).
  - Phase-2 Identity Zero-Expert bounded real-only bias controller (`update_lossfree_bias_prop_idzero`).
  - ST-MoE router z-loss (`router_z_loss`, `router_z_loss_from_lse`).
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .topk_select import topk_select


def _atleast_fp32(t: torch.Tensor) -> torch.Tensor:
    """Promote FP16/BF16 to FP32 while preserving FP32 and FP64."""
    return t if t.dtype in (torch.float32, torch.float64) else t.float()


def _scores(logits: torch.Tensor, kind: str) -> torch.Tensor:
    logits_f = _atleast_fp32(logits)
    if kind == "softmax":
        return F.softmax(logits_f, dim=-1)
    if kind == "sigmoid":
        return torch.sigmoid(logits_f)
    raise ValueError(f"unknown score kind: {kind}")


def _topk_indices(sel: torch.Tensor, k: int) -> torch.Tensor:
    # Triton topk_select is tuned for CUDA FP32; preserve exact deterministic PyTorch topk on CPU/FP64.
    if sel.is_cuda and sel.dtype != torch.float64:
        return topk_select(sel, k)
    return torch.topk(sel, k, dim=-1, sorted=True).indices.to(torch.int32)


def topk_route(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    score: str = "softmax",
    norm_topk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Top-k routing over ``[T, E]`` logits.

    Selection uses ``score(logits) + bias`` (loss-free balancing); returned ``gate`` uses the
    unbiased scores so bias never alters gradient magnitudes.
    """
    probs = _scores(logits, score)
    sel = probs if bias is None else (probs + bias.to(probs.dtype))
    idx = _topk_indices(sel, k)
    gate = probs.gather(-1, idx.long())
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    return idx, gate, probs


def grouped_topk_route(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    score: str = "softmax",
    norm_topk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grouped top-k routing over ``[T, G, N']`` logits.

    Returns ``(flat_idx [T*G, k] int32, gate [T*G, k] fp32/fp64, probs [T, G, N'] fp32/fp64)``
    where ``flat_idx`` indexes into the flat ``G * N'`` expert table (``g * N' + local_i``).
    """
    t, g, n = logits.shape
    probs = _scores(logits, score)
    sel = probs if bias is None else (probs + bias.to(probs.dtype).unsqueeze(0))
    idx_local = _topk_indices(sel.reshape(t * g, n), k).view(t, g, k)
    gate = probs.gather(-1, idx_local.long())
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp(min=1e-9)
    group_off = (torch.arange(g, device=logits.device, dtype=torch.int32) * n).view(1, g, 1)
    flat_idx = (idx_local + group_off).reshape(t * g, k)
    return flat_idx, gate.reshape(t * g, k), probs


def expert_counts(idx: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Count token assignments per expert without host synchronization (CUDA-graph safe)."""
    flat = idx.reshape(-1).long()
    out = torch.zeros(num_experts, device=idx.device, dtype=torch.int64)
    if flat.numel() == 0:
        return out
    valid = (flat >= 0) & (flat < num_experts)
    if valid.dtype == torch.bool:
        safe = flat.clamp(0, max(num_experts - 1, 0))
        out.scatter_add_(0, safe, valid.to(torch.int64))
    return out


def load_balance_aux_loss(probs_mean: torch.Tensor, counts: torch.Tensor, coef: float) -> torch.Tensor:
    """Switch-style auxiliary balance loss: ``coef * N * sum_i f_i P_i`` (summed over groups if 2D)."""
    if coef == 0.0:
        return probs_mean.new_zeros(())
    n = probs_mean.shape[-1]
    total = counts.sum(dim=-1, keepdim=True).clamp(min=1).to(probs_mean.dtype)
    f = counts.to(probs_mean.dtype) / total
    return coef * float(n) * (f * probs_mean).sum()


def router_z_loss(
    logits: torch.Tensor,
    coef: float = 1.0,
    center_n: int | None = None,
) -> torch.Tensor:
    """ST-MoE router z-loss in >=FP32.

    When ``center_n`` is provided (e.g. ``experts_per_group``), computes N-centred
    ``coef * mean((logsumexp(logits, dim=-1) - ln(center_n))^2)`` (`df7e1d9` #1319/#1321),
    which has exact zero value and zero gradient at uniform logits across any router width.
    When ``center_n is None``, computes raw ``coef * mean(logsumexp(logits, dim=-1)^2)``.
    """
    if coef == 0.0 or logits.numel() == 0:
        return _atleast_fp32(logits).new_zeros(())
    lse = torch.logsumexp(_atleast_fp32(logits), dim=-1)
    if center_n is not None and int(center_n) > 0:
        lse = lse - math.log(float(int(center_n)))
    return float(coef) * lse.pow(2).mean()


def router_z_loss_from_lse(
    lse: torch.Tensor,
    coef: float = 1.0,
    center_n: int | None = None,
) -> torch.Tensor:
    """ST-MoE router z-loss from precomputed differentiable ``lse`` (optionally N-centred)."""
    if coef == 0.0 or lse.numel() == 0:
        return _atleast_fp32(lse).new_zeros(())
    lf = _atleast_fp32(lse)
    if center_n is not None and int(center_n) > 0:
        lf = lf - math.log(float(int(center_n)))
    return float(coef) * lf.pow(2).mean()


@torch.no_grad()
def update_lossfree_bias(
    bias: torch.Tensor,
    counts: torch.Tensor,
    rate: float = 1e-3,
    clip: float = 0.0,
) -> None:
    """DeepSeek-V3 sign-based loss-free bias update (per-group if ``bias`` is ``[G, N']``, zero-sync)."""
    if rate == 0.0:
        return
    c = counts.to(bias.dtype)
    total = c.sum(dim=-1, keepdim=True)
    mean = c.mean(dim=-1, keepdim=True)
    delta = torch.where(total > 0, torch.sign(mean - c) * float(rate), torch.zeros_like(c))
    bias.add_(delta)
    if clip > 0.0:
        bias.clamp_(-float(clip), float(clip))


@torch.no_grad()
def update_lossfree_bias_prop(
    bias: torch.Tensor,
    counts: torch.Tensor,
    rate: float = 1e-2,
    clip: float = 0.0,
) -> None:
    """LongCat-Flash proportional bias update: ``delta_i = rate * (1/N - c_i / sum_j c_j)`` (zero-sync).

    Exact zero-sum across the last dimension (`N'`), self-damping near balance, and exact zero
    delta for any skipped layer/group with ``total == 0`` (zero host syncs).
    """
    if rate == 0.0:
        return
    c = counts.to(bias.dtype)
    total = c.sum(dim=-1, keepdim=True)
    n = c.shape[-1]
    frac = torch.where(total > 0, c / total.clamp(min=1.0), torch.full_like(c, 1.0 / float(n)))
    bias.add_((1.0 / float(n) - frac) * float(rate))
    if clip > 0.0:
        bias.clamp_(-float(clip), float(clip))


@torch.no_grad()
def update_lossfree_bias_prop_idzero(
    bias: torch.Tensor,
    counts: torch.Tensor,
    n_real: int,
    ke_over_k: float,
    rate: float = 1e-2,
    mean_clamp: float = 1.0,
    clip: float = 0.0,
) -> None:
    """Phase-2 IdZero bounded real-only proportional bias update (Rev 2 §4.1, zero-sync).

    Updates ONLY real expert slots ``bias[..., :n_real]`` toward target ``ke_over_k / n_real``,
    explicitly zeroes zero-expert slots ``bias[..., n_real:]``, and clamps mean real bias to
    ``[-mean_clamp, +mean_clamp]`` to prevent integral windup on empty/low-salience clips.
    """
    if rate == 0.0:
        return
    c = counts.to(bias.dtype)
    total = c.sum(dim=-1, keepdim=True)
    frac = torch.where(total > 0, c / total.clamp(min=1.0), torch.zeros_like(c))
    target = float(ke_over_k) / float(max(n_real, 1))
    delta = torch.where(
        total > 0,
        (target - frac[..., :n_real]) * float(rate),
        torch.zeros_like(bias[..., :n_real]),
    )
    bias[..., :n_real].add_(delta)
    if bias.shape[-1] > n_real:
        bias[..., n_real:].zero_()
    if mean_clamp > 0.0 and n_real > 0:
        real_mean = bias[..., :n_real].mean(dim=-1, keepdim=True)
        clamped = real_mean.clamp(-float(mean_clamp), float(mean_clamp))
        bias[..., :n_real].add_(clamped - real_mean)
    if clip > 0.0:
        bias[..., :n_real].clamp_(-float(clip), float(clip))


__all__ = [
    "expert_counts",
    "grouped_topk_route",
    "load_balance_aux_loss",
    "router_z_loss",
    "router_z_loss_from_lse",
    "topk_route",
    "update_lossfree_bias",
    "update_lossfree_bias_prop",
    "update_lossfree_bias_prop_idzero",
]
