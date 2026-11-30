"""Fast deterministic top-k *selection* for small expert counts (N <= 4096), replacing torch.topk.

torch.topk over [T*G, 256] (GMoE) / [T, 1024] (LatentMoE) was the #1 kernel of the T128 MoE training step
(~16 ms/step).  Selection is non-differentiable: callers keep ``gate = probs.gather(idx)`` in autograd.

Semantics: idx[s, :] = indices of the k largest ``score[s] + bias[s % G]`` (ties -> lowest index first),
returned in descending-score order.  CUDA-graph safe, no host sync.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _topk_select_kernel(score_ptr, bias_ptr, idx_ptr, S, N, G, stride_s,
                        K: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_S: tl.constexpr, BLOCK_N: tl.constexpr):
    pid = tl.program_id(0)
    rows = (pid * BLOCK_S + tl.arange(0, BLOCK_S)).to(tl.int64)
    cols = tl.arange(0, BLOCK_N)
    rm = rows < S
    cm = cols < N
    m = rm[:, None] & cm[None, :]
    v = tl.load(score_ptr + rows[:, None] * stride_s + cols[None, :], mask=m, other=float("-inf")).to(tl.float32)
    if HAS_BIAS:
        grp = rows % G
        b = tl.load(bias_ptr + grp[:, None] * N + cols[None, :], mask=m, other=0.0).to(tl.float32)
        v = v + b
    v = tl.where(v != v, float("-inf"), v)  # NaN -> -inf (never preferred over a finite score)
    live = cm[None, :] & (rows[:, None] >= 0)  # eligible (not yet picked, in range)
    v = tl.where(live, v, float("-inf"))
    big = BLOCK_N
    for j in range(K):
        mx = tl.max(tl.where(live, v, float("-inf")), axis=1)
        # lowest *eligible* column among the maxima: distinct ids even if remaining scores are all -inf
        cand = tl.where(live & (v == mx[:, None]), cols[None, :], big)
        am = tl.minimum(tl.min(cand, axis=1), N - 1)
        tl.store(idx_ptr + rows * K + j, am.to(tl.int32), mask=rm)
        live = live & (cols[None, :] != am[:, None])


def topk_select(score: torch.Tensor, k: int, bias: torch.Tensor | None = None, groups: int = 1) -> torch.Tensor:
    """score [S, N] float (contiguous rows), bias [G, N] or [N] or None (row s uses bias[s % G]) -> idx [S, k] int32."""
    if not (1 <= k <= score.shape[-1]):
        raise ValueError(f"top-k {k} out of range for {score.shape[-1]} experts")
    if not score.is_cuda or score.shape[-1] > 4096:
        sel = score.float()
        if bias is not None:
            sel = (sel.view(-1, groups, sel.shape[-1]) + bias.float().view(1, groups, -1)).view(sel.shape)
        sel = torch.nan_to_num(sel, nan=float("-inf"))  # NaN never preferred (matches CUDA kernel)
        # stable descending sort == lowest-index tie-break, identical to the CUDA kernel
        return torch.argsort(sel, dim=-1, descending=True, stable=True)[..., :k].to(torch.int32)
    s, n = score.shape
    if score.stride(-1) != 1:
        score = score.contiguous()
    idx = torch.empty(s, k, device=score.device, dtype=torch.int32)
    if s == 0:
        return idx
    block_n = triton.next_power_of_2(n)
    # one row per program, warps scaled with N (GB300 sweep: N=1024,k=32 0.77->0.45 ms; N=256,k=8 0.22->0.13 ms)
    block_s = 1
    nw = max(1, min(8, block_n // 128))
    if bias is not None:
        bias = bias.float().reshape(-1, n).contiguous()  # [N] -> [1, N]; row s uses bias[s % G]
        if bias.shape[0] != groups:
            raise ValueError(f"bias has {bias.shape[0]} rows, expected groups={groups}")
    _topk_select_kernel[(triton.cdiv(s, block_s),)](
        score, bias if bias is not None else score, idx, s, n, groups, score.stride(0),
        K=k, HAS_BIAS=bias is not None, BLOCK_S=block_s, BLOCK_N=block_n, num_warps=nw)
    return idx
