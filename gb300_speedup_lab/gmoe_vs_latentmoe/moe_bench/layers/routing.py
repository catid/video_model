"""Routing utilities shared by LatentMoE and Grouped MoE (arXiv:2611.36205).

All routing math is FP32. Expert ids returned are int32 *flat* expert ids in
``[0, num_experts_total)``; gates are FP32 and differentiable w.r.t. logits.

Shape conventions
-----------------
* ``S``  : number of *source rows* fed to the expert op.  LatentMoE: S = T tokens.
           GMoE: S = T * G (each token contributes one d/G-dim sub-row per group).
* ``k``  : experts selected per source row.
* ``E``  : total routed experts seen by the expert op (LatentMoE: N; GMoE: G * N).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from ..kernels.topk_select import topk_select


def topk_route(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    score: str = "softmax",
    norm_topk: bool = False,
):
    """Token-choice top-k routing (DeepSeek-V3 / LongCat style).

    Args:
        logits: ``[S, N]`` router logits (any float dtype; promoted to FP32).
        k: experts per row.
        bias: optional ``[N]`` aux-loss-free selection bias (selection only, no grad).
        score: ``"softmax"`` or ``"sigmoid"``.
        norm_topk: renormalize the selected gates to sum to 1.

    Returns:
        idx ``[S, k]`` int32, gate ``[S, k]`` fp32, probs ``[S, N]`` fp32.
    """
    if logits.ndim != 2:
        raise ValueError(f"topk_route expects [S, N] logits, got {tuple(logits.shape)}")
    n = logits.shape[-1]
    if not (1 <= k <= n):
        raise ValueError(f"top-k {k} out of range for {n} experts")
    lf = logits.float()
    probs = torch.softmax(lf, dim=-1) if score == "softmax" else torch.sigmoid(lf)
    idx = topk_select(probs.detach(), k, None if bias is None else bias.detach().float(), 1)
    gate = probs.gather(-1, idx.long())
    if norm_topk:
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-20)
    return idx, gate, probs


def grouped_topk_route(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    score: str = "softmax",
    norm_topk: bool = False,
):
    """Independent per-group routing for GMoE.

    Args:
        logits: ``[T, G, N]`` per-group router logits.
        bias: optional ``[G, N]``.

    Returns:
        flat_idx ``[T*G, k]`` int32 with flat expert id ``g*N + i`` for source row
        ``t*G + g``; gate ``[T*G, k]`` fp32; probs ``[T, G, N]`` fp32.
    """
    t, g, n = logits.shape
    lf = logits.float()
    probs = torch.softmax(lf, dim=-1) if score == "softmax" else torch.sigmoid(lf)
    idx = topk_select(probs.detach().reshape(t * g, n), k,
                      None if bias is None else bias.detach().float().reshape(g, n), g).view(t, g, k).long()
    gate = probs.gather(-1, idx)
    if norm_topk:
        gate = gate / gate.sum(-1, keepdim=True).clamp_min(1e-20)
    offs = (torch.arange(g, device=logits.device, dtype=idx.dtype) * n).view(1, g, 1)
    flat = (idx + offs).to(torch.int32).reshape(t * g, k)
    return flat, gate.reshape(t * g, k), probs


def load_balance_aux_loss(probs: torch.Tensor, idx: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Switch/DeepSeek aux loss ``N * sum_i f_i P_i`` (coefficient applied by caller).

    ``probs`` is ``[S, N]``; ``idx`` is ``[S, k]`` *local* expert ids in [0, N).
    ``f_i`` is normalized so a perfectly uniform router gives loss == k.
    (Matches eq. in Sec. 3 of arXiv:2611.36205 with f_i = (1/T) sum_t 1{i in S(x_t)}.)
    """
    s = probs.shape[0]
    if s == 0:
        return probs.new_zeros((), dtype=torch.float32)
    counts = torch.zeros(num_experts, device=probs.device, dtype=torch.float32)
    counts.scatter_add_(0, idx.reshape(-1).long(), torch.ones(idx.numel(), device=probs.device))
    f = counts / max(s, 1)
    p = probs.float().mean(0)
    return num_experts * (f * p).sum()


@torch.no_grad()
def expert_counts(idx: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Per-expert assignment counts (int64). Host-sync free (unlike torch.bincount)."""
    flat = idx.reshape(-1).long()
    return torch.zeros(num_experts, device=idx.device, dtype=torch.int64).scatter_add_(
        0, flat, torch.ones_like(flat))


@torch.no_grad()
def update_lossfree_bias_prop(bias: torch.Tensor, counts: torch.Tensor, rate: float) -> None:
    """Proportional loss-free balancing on load FRACTIONS (scale-free, cannot bang-bang):
    b_i += rate * (mean_frac - frac_i),  frac_i = counts_i / sum_j counts_j  (per router row)."""
    c = counts.float()
    frac = c / c.sum(-1, keepdim=True).clamp_min(1.0)
    bias.add_(rate * (frac.mean(-1, keepdim=True) - frac))


@torch.no_grad()
def update_lossfree_bias(bias: torch.Tensor, counts: torch.Tensor, rate: float) -> None:
    """Aux-loss-free balancing (Wang et al. 2024): b_i += rate * sign(mean_load - load_i).

    ``bias``/``counts`` may be ``[N]`` or ``[G, N]`` (per-group balancing, GMoE).
    """
    c = counts.float()
    mean = c.mean(-1, keepdim=True)
    bias.add_(rate * torch.sign(mean - c))
