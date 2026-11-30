"""Stage-2 sVOS `CorrGDN2-128M` ReLU^2 MoE FFN Modules, `GMoE-FS` (`A1`), & Zero-Experts (`A2`).

Implements the exact architecture specifications from `SPEC_VIDEO_MOE.md` (§2, §7, §8) and
`/dev/shm/moe_2611_36205/tools/video_moe_budget.txt` as zero-confound drop-in replacements for
`VOSHybridBlock.mlp` on Blocks `1..7` (keeping Block `0` dense `VOSMLP`, `17/17` orig
`nn.GroupNorm`, and ZERO edits to `b300_400m_scratch/`):

  - **Strict `#831` §7.2 Drop-In Contract:**
    Outer MoE modules NEVER expose direct `w1`, `w2`, or `w3` children (expert banks live under
    `self.experts.{w1,w2}`, shared dense ReLU^2 FFN under `self.shared.{fc1,fc2}`), ensuring all
    `VOSHybridBlock` fused-MLP checks (`can_use_fused_add_rmsnorm_nvfp4_mlp`, `can_use_fused_add_rmsnorm_mlp`,
    `enable_nvfp4_mlp`, Gen-9 patchers) cleanly fall through to `norm2.add_norm + self.mlp(h2)`.
  - **Exact Ranked Stage-2 Arms (`128.23M` iso-active, `D=1024, L=8, blocks 1..7 MoE, ReLU^2`):**
    * `V0`      : Dense `CorrGDN2-128M` (`d_ff=5376`, `128.23M` total/active)
    * `V1`      : Fine-Grained MoE (`N'=128, k'=12, d_e=256, I_s=2240`, `553.95M` total, `4.32x`)
    * `V2`      : `LatentMoE alpha=4` (`E=512, k=48, l=256, d_e=256, I_s=1792`, `553.95M` total)
    * `V2b`     : `LatentMoE-aligned` (`latent_norm=True, latent_scale=2.0`, `553.96M` total)
    * `V3`      : `GMoE-G4 N'=128` (`4x128 / 4x12, d_sub=256, d_e=256, I_s=1216`, `553.96M` total)
    * `V3_n256` : `GMoE-G4 N'=256` full-routing control (`4x256 / 4x12, I_s=1152`, `1023.72M` total)
    * `A1`      : **`GMoE-G4-FS`** (`N'=256, M=32, I_s=1152`, `1023.72M` total, `0` extra params,
                  strictly frame-local causal `TopM(P_bar + c_g, M)` + frame-level bias `c_g`,
                  matching `Dense-128M` per-frame latency at `512^2` & `640^2`!)
    * `A2`      : **`GMoE-G4 + Zero-Experts`** (`128 FFN + 128 zero` per group, target `8/12`
                  nonzero, exact zero-FLOP zero-expert skipping, target-aware bias balancing,
                  `fg/bg/boundary` zero-expert pick diagnostic!)
    * `V5_g8`   : `GMoE-G8 N'=128` (`8x128 / 8x12, d_sub=128, d_e=256, I_s=1216`, `553.96M` total)
    * `A3`      : Eval-only sticky-subset (`K in {1, 4, 8}`, causal hysteresis) + motion-gated
                  static-patch expert-output reuse on any `A1` checkpoint (`0` training cost).
  - **Zero Host Syncs:** Uses `scatter_add_` exclusively (ZERO `torch.bincount` calls!), FP32
    routers under `torch.amp.autocast(enabled=False)`, and dispatches cleanly to `@moe-kernels`'s
    `moe_sm103::expert_relu2` when installed or falls back to exact PyTorch/`F.grouped_mm`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# 1. Zero-Host-Sync Routing & ReLU^2 Expert Dispatch
# =============================================================================


def _atleast_fp32(t: torch.Tensor) -> torch.Tensor:
    return t.float() if t.dtype in (torch.float16, torch.bfloat16) else t


@torch.no_grad()
def scatter_expert_counts(idx: torch.Tensor, num_slots: int) -> torch.Tensor:
    """Host-sync-free per-slot assignment counts (int64, strictly `scatter_add_`, NEVER `bincount`)."""
    flat = idx.reshape(-1).long()
    counts = torch.zeros(int(num_slots), device=idx.device, dtype=torch.int64)
    if flat.numel() > 0:
        counts.scatter_add_(0, flat, torch.ones_like(flat))
    return counts


# #872/#874/#878: Softmax-calibrated loss-free bias step scale (`u = base_u_128 * (128 / N_slots)`).
# Keep as ONE central constant so Stage-1 T128 u-sweep calibration propagates uniformly across all arms.
DEFAULT_SOFTMAX_BIAS_U128: float = 1.0e-4


def softmax_calibrated_bias_rate(n_slots: int, *, base_u_128: float = DEFAULT_SOFTMAX_BIAS_U128) -> float:
    """Scale loss-free sign-step rate inversely with softmax router slots (`u0 * 128 / N_slots`)."""
    return float(base_u_128) * (128.0 / max(float(n_slots), 1.0))


@torch.no_grad()
def update_lossfree_bias_uniform(bias: torch.Tensor, counts: torch.Tensor, rate: float) -> None:
    """Standard DeepSeek-V3 / GMoE aux-loss-free bias update: `b += rate * sign(mean(c) - c)`."""
    if rate <= 0.0:
        return
    c = counts.float()
    mean = c.mean(dim=-1, keepdim=True)
    bias.add_(float(rate) * torch.sign(mean - c))


@torch.no_grad()
def update_lossfree_bias_eligible(
    bias: torch.Tensor,
    counts: torch.Tensor,
    eligible: torch.Tensor,
    rate: float,
    *,
    target_rate: float | None = None,
) -> None:
    """Eligibility-normalized token-level bias update for `GMoE-FS` (`#878 [P1]`).

    Let `E_i` be the number of tokens in frames whose subset `A` contained expert `i`.
    Then `r_i = c_i / E_i` for `E_i > 0`, and `b_i += rate * sign(ref_r - r_i)`, where
    `ref_r = mean_{E>0}(r)` (standard `A1`) or explicit `target_rate` (stacked `A1 + A2`).
    Strictly SKIPS experts with `E_i == 0` so `b_i` NEVER drifts upward while excluded by `c_g`!
    """
    if rate <= 0.0:
        return
    elig_mask = eligible > 0
    r = torch.where(
        elig_mask,
        counts.float() / eligible.float().clamp_min(1.0),
        torch.zeros_like(counts, dtype=torch.float32),
    )
    if target_rate is None:
        elig_f = elig_mask.float()
        n_elig = elig_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
        ref_r = (r * elig_f).sum(dim=-1, keepdim=True) / n_elig
    else:
        ref_r = float(target_rate)
    delta = torch.where(elig_mask, float(rate) * torch.sign(ref_r - r), torch.zeros_like(r))
    bias.add_(delta)


@torch.no_grad()
def update_lossfree_bias_with_zero_target(
    bias: torch.Tensor,
    counts: torch.Tensor,
    *,
    num_real: int,
    num_zero: int,
    top_k: int,
    target_nonzero: float,
    rate: float,
) -> None:
    """Target-aware aux-loss-free bias update for real + zero experts (`A2`).

    Steers real experts to uniform load summing to `target_nonzero` per token and zero-expert
    slots to uniform load summing to `top_k - target_nonzero` per token (e.g. `8/12` real, `4/12` zero).
    """
    if rate <= 0.0:
        return
    c = counts.float()  # [..., N_real + N_zero]
    total_picks = c.sum(dim=-1, keepdim=True)
    num_tokens = total_picks / max(float(top_k), 1.0)
    t_real = num_tokens * (float(target_nonzero) / max(float(num_real), 1.0))
    t_zero = num_tokens * (max(float(top_k) - float(target_nonzero), 0.0) / max(float(num_zero), 1.0))
    target = torch.empty_like(c)
    target[..., :num_real] = t_real
    target[..., num_real : num_real + num_zero] = t_zero
    bias.add_(float(rate) * torch.sign(target - c))


def topk_route_fp32(
    logits: torch.Tensor,
    k: int,
    bias: torch.Tensor | None = None,
    *,
    score: str = "softmax",
    norm_topk: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """FP32 token-choice top-k routing returning `(idx [S, k] int32, gate [S, k] fp32, probs [S, N] fp32)`."""
    if logits.ndim != 2:
        raise ValueError(f"topk_route_fp32 expects [S, N], got {tuple(logits.shape)}")
    n = int(logits.shape[-1])
    if not (1 <= k <= n):
        raise ValueError(f"top-k {k} out of range for {n} slots")
    lf = logits.float()
    probs = torch.softmax(lf, dim=-1) if score == "softmax" else torch.sigmoid(lf)
    sel = probs.detach() if bias is None else probs.detach() + bias.detach().float()
    idx = torch.topk(sel, k, dim=-1, sorted=False).indices
    gate = probs.gather(-1, idx)
    if norm_topk:
        gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
    return idx.to(torch.int32), gate, probs


def load_balance_aux_loss_fp32(
    probs: torch.Tensor,
    idx_local: torch.Tensor,
    num_experts: int,
) -> torch.Tensor:
    """Switch / DeepSeek / GMoE load-balance aux loss `N * sum_i f_i * P_i` (`scatter_add_`, zero sync)."""
    s = int(probs.shape[0])
    if s == 0:
        return probs.new_zeros((), dtype=torch.float32)
    counts = torch.zeros(num_experts, device=probs.device, dtype=torch.float32)
    flat = idx_local.reshape(-1).long()
    counts.scatter_add_(0, flat, torch.ones(flat.numel(), device=probs.device, dtype=torch.float32))
    f = counts / float(s)
    p = probs.float().mean(dim=0)
    return float(num_experts) * (f * p).sum()


def _try_get_moe_sm103_relu2() -> Callable[..., torch.Tensor] | None:
    """Detect `@moe-kernels`'s fused `moe_sm103` ReLU^2 op (`#842` contract) when installed."""
    try:
        from gb300_speedup_lab.gmoe_vs_latentmoe.moe_bench.kernels import expert_ops as _eo

        fn = getattr(_eo, "expert_relu2", None)
        if callable(fn):
            return fn
        ffn_fn = getattr(_eo, "expert_ffn", None)
        if callable(ffn_fn):
            return lambda x, idx, gate, w1, w2: ffn_fn(x, idx, gate, w1, w2, act="relu2")
    except Exception:
        pass
    ns = getattr(torch.ops, "moe_sm103", None)
    if ns is not None and hasattr(ns, "expert_relu2"):
        return ns.expert_relu2
    return None


def _zero_grad_hook(out: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
    """Attach zero-read autograd dependencies so empty/all-sentinel paths stay differentiable without touching NaNs."""
    if not any(t.requires_grad for t in inputs):
        return out
    zero = out.new_zeros(())
    for t in inputs:
        if t.requires_grad:
            zero = zero + t.narrow(0, 0, 0).sum().to(out.dtype)
    return out + zero


def expert_relu2_reference(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    num_real_experts: int | None = None,
) -> torch.Tensor:
    """Exact differentiable ReLU^2 routed-expert reference (supports FP64/FP32/BF16 & 0-FLOP zero-experts).

    NOTE: Host-synchronizing fallback (uses `.tolist()` per unique active expert); use CUDA `grouped_mm`
    or `moe_sm103` on hot GPU training paths. Any entry with `idx[s, j] >= E_real` (or `< 0`) is treated
    as a paper-native zero-compute identity expert contributing literally `0` with `0` FLOPs!
    """
    s, _d_in = x.shape
    e_real = int(w1.shape[0]) if num_real_experts is None else int(num_real_experts)
    d_out = int(w2.shape[1])
    acc_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    out = torch.zeros((s, d_out), device=x.device, dtype=acc_dtype)
    if s == 0 or idx.numel() == 0:
        return _zero_grad_hook(out.to(x.dtype), x, gate, w1, w2)

    k = int(idx.shape[1])
    flat_idx = idx.reshape(-1).long()
    flat_gate = gate.reshape(-1).to(acc_dtype)
    src_rows = torch.arange(s, device=x.device, dtype=torch.long).repeat_interleave(k)

    # Filter strictly to real experts (`0 <= e < e_real`): zero-expert picks execute 0 FLOPs!
    real_mask = (flat_idx >= 0) & (flat_idx < e_real)
    if not bool(real_mask.any()):
        return _zero_grad_hook(out.to(x.dtype), x, gate, w1, w2)

    r_idx = flat_idx[real_mask]
    r_src = src_rows[real_mask]
    r_gate = flat_gate[real_mask]

    # Stable sort by expert id so each active expert does ONE batched matmul
    order = torch.argsort(r_idx, stable=True)
    s_idx = r_idx[order]
    s_src = r_src[order]
    s_gate = r_gate[order]

    uniq_e, counts = torch.unique_consecutive(s_idx, return_counts=True)
    pos = 0
    for e_t, cnt_t in zip(uniq_e.tolist(), counts.tolist()):
        sl = slice(pos, pos + cnt_t)
        pos += cnt_t
        rows_e = s_src[sl]
        xe = x[rows_e]
        w1e = w1[e_t].to(xe.dtype)
        w2e = w2[e_t].to(xe.dtype)
        h = F.linear(xe, w1e)
        a = F.relu(h)
        a = a * a
        ye = F.linear(a, w2e).to(acc_dtype)
        ye = ye * s_gate[sl].unsqueeze(-1)
        out.index_add_(0, rows_e, ye)

    return out.to(x.dtype)


def expert_relu2_grouped_mm_cuda(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    has_zero_experts: bool = False,
) -> torch.Tensor:
    """Zero-host-sync CUDA BF16 ReLU^2 routed expert op via `F.grouped_mm` + `scatter_add_`.

    When `has_zero_experts=True`, sentinel slots (`idx >= E_real` or `< 0`) sort contiguously to the
    tail past `offs[-1]` (`counts_ext` over `E_real + 1`, `offs = cumsum(counts_ext[:E_real]).int()`),
    skipping zero-expert matmul FLOPs completely with zero host syncs and zero Expert-0 pileup.
    """
    s, k = int(idx.shape[0]), int(idx.shape[1])
    if s == 0:
        return _zero_grad_hook(x.new_zeros((0, int(w2.shape[1]))), x, gate, w1, w2)
    e_real = int(w1.shape[0])
    flat = idx.reshape(-1).long()
    if has_zero_experts:
        flat = torch.where((flat >= 0) & (flat < e_real), flat, torch.full_like(flat, e_real))
        perm = torch.argsort(flat, stable=True)
        counts_ext = scatter_expert_counts(flat, e_real + 1)
        offs = torch.cumsum(counts_ext[:e_real], dim=0).to(torch.int32)
        real_col: torch.Tensor | None = (flat[perm] < e_real).unsqueeze(-1)
    else:
        perm = torch.argsort(flat, stable=True)
        counts = scatter_expert_counts(flat, e_real)
        offs = torch.cumsum(counts, dim=0).to(torch.int32)
        real_col = None
    src = perm // k
    xs = x[src]
    if real_col is not None:
        # #855 IEEE-754 guard #1: zero tail dxs in backward before x[src] scatters into x.grad!
        xs = torch.where(real_col, xs, torch.zeros_like(xs))
    h = F.grouped_mm(xs, w1.transpose(1, 2), offs=offs)
    if real_col is not None:
        # #855 IEEE-754 guard #2: mask uninitialized tail h BEFORE ReLU^2 so mul_bwd never sees 0*NaN!
        h = torch.where(real_col, h, torch.zeros_like(h))
    a = F.relu(h)
    a = a * a
    o = F.grouped_mm(a, w2.transpose(1, 2), offs=offs)
    # CroissAttn F3 + F7 (#852 [P2]): FP32 gate multiply + bitwise-deterministic fixed-k gather-sum (zero atomics!)
    inv = torch.empty(perm.numel(), device=x.device, dtype=torch.long)
    inv[perm] = torch.arange(perm.numel(), device=x.device, dtype=torch.long)
    g_sorted = gate.reshape(-1).float()[perm].unsqueeze(-1)
    if real_col is not None:
        # #855 IEEE-754 guard #3: mask uninitialized tail o.float() BEFORE `* g_sorted` so dgate never sees 0*NaN!
        o_clean = torch.where(real_col, o.float(), torch.zeros((o.shape[0], o.shape[1]), device=x.device, dtype=torch.float32))
        g_clean = torch.where(real_col, g_sorted, torch.zeros_like(g_sorted))
        o_f = o_clean * g_clean
    else:
        o_f = o.float() * g_sorted
    out = o_f[inv].view(s, k, int(w2.shape[1])).sum(dim=1)
    return out.to(x.dtype)


def expert_relu2_dispatch(
    x: torch.Tensor,
    idx: torch.Tensor,
    gate: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    *,
    has_zero_experts: bool = False,
    backend: str = "auto",
) -> torch.Tensor:
    """Dispatch ReLU^2 routed experts (`moe_sm103` -> CUDA `grouped_mm` -> exact reference).

    When `has_zero_experts=True`, any slot with `idx >= w1.shape[0]` is a zero-compute identity
    expert contributing strictly `0` with `0` matmul FLOPs and `0` host syncs.
    """
    e_real = int(w1.shape[0])
    if backend == "reference" or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16):
        return expert_relu2_reference(x, idx, gate, w1, w2, num_real_experts=e_real)

    # Cast weights to match autocast BF16/FP16 input cleanly
    w1_c = w1.to(x.dtype) if w1.dtype != x.dtype else w1
    w2_c = w2.to(x.dtype) if w2.dtype != x.dtype else w2

    # Note (#842 / #851): PyTorch `F.grouped_mm` crashes at `E >= 1024` groups on CUDA;
    # require strict `e_real < 1024`. `@moe-kernels`'s Triton `moe_sm103` engine handles E >= 1024.
    can_gmm = (x.dtype == torch.bfloat16) and hasattr(F, "grouped_mm") and (e_real < 1024)

    if not has_zero_experts:
        if backend in ("auto", "moe_sm103"):
            sm103_fn = _try_get_moe_sm103_relu2()
            if sm103_fn is not None and x.dtype == torch.bfloat16:
                return sm103_fn(x, idx, gate, w1_c, w2_c)
        if backend in ("auto", "grouped_mm") and can_gmm:
            return expert_relu2_grouped_mm_cuda(x, idx, gate, w1_c, w2_c, has_zero_experts=False)
        return expert_relu2_reference(x, idx, gate, w1_c, w2_c, num_real_experts=e_real)

    # Zero-expert path on CUDA: true zero-FLOP sentinel-tail dispatch (never dumps zero-picks on Expert 0!)
    if can_gmm:
        return expert_relu2_grouped_mm_cuda(x, idx, gate, w1_c, w2_c, has_zero_experts=True)

    return expert_relu2_reference(x, idx, gate, w1_c, w2_c, num_real_experts=e_real)


# =============================================================================
# 2. Drop-In ReLU^2 Shared MLP & Routed Expert Bank Modules (`#831` §7.2 Safe)
# =============================================================================


class ReLU2SharedMLP(nn.Module):
    """Dense ReLU^2 shared expert (`fc1 -> ReLU^2 -> fc2`, bias=False).

    Uses `fc1`/`fc2` (never direct `w1`/`w2` on the outer MoE module) to preserve `#831` §7.2.
    """

    def __init__(
        self,
        d_in: int,
        d_ff: int,
        d_out: int | None = None,
        *,
        init_std: float = 0.02,
        out_std: float | None = None,
    ) -> None:
        super().__init__()
        d_out = d_in if d_out is None else d_out
        self.fc1 = nn.Linear(d_in, d_ff, bias=False)
        self.fc2 = nn.Linear(d_ff, d_out, bias=False)
        nn.init.normal_(self.fc1.weight, std=init_std)
        nn.init.normal_(self.fc2.weight, std=init_std if out_std is None else out_std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.fc1(x))
        return self.fc2(h * h)


class ReLU2RoutedExperts(nn.Module):
    """`E` ReLU^2 experts stored as contiguous 3D banks `w1 [E, d_e, d_in]` & `w2 [E, d_out, d_e]`."""

    def __init__(
        self,
        num_experts: int,
        d_in: int,
        expert_ffn: int,
        d_out: int,
        *,
        init_std: float = 0.02,
        out_std: float = 0.02,
        backend: str = "auto",
    ) -> None:
        super().__init__()
        self.num_experts = int(num_experts)
        self.d_in = int(d_in)
        self.expert_ffn = int(expert_ffn)
        self.d_out = int(d_out)
        self.backend = str(backend)
        self.w1 = nn.Parameter(torch.empty(self.num_experts, self.expert_ffn, self.d_in))
        self.w2 = nn.Parameter(torch.empty(self.num_experts, self.d_out, self.expert_ffn))
        nn.init.normal_(self.w1, std=init_std)
        nn.init.normal_(self.w2, std=out_std)

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor,
        gate: torch.Tensor,
        *,
        has_zero_experts: bool = False,
    ) -> torch.Tensor:
        w1, w2 = self.w1, self.w2
        if torch.is_autocast_enabled(x.device.type):
            dt = torch.get_autocast_dtype(x.device.type)
            if x.dtype != dt:
                x = x.to(dt)
            if w1.dtype != dt:
                w1 = w1.to(dt)
            if w2.dtype != dt:
                w2 = w2.to(dt)
        elif w1.dtype != x.dtype:
            w1 = w1.to(x.dtype)
            w2 = w2.to(x.dtype)
        return expert_relu2_dispatch(
            x, idx, gate, w1, w2, has_zero_experts=has_zero_experts, backend=self.backend
        )


# =============================================================================
# 3. `VideoLatentMoE` (covers `V1` FG, `V2` LatentMoE-a4, & `V2b` Aligned)
# =============================================================================


class VideoLatentMoE(nn.Module):
    """ReLU^2 Fine-Grained (`latent_dim == d_model`) & LatentMoE (`V1`, `V2`, `V2b`).

    Maps `[..., d_model] -> [..., d_model]` with zero direct `w1`/`w2`/`w3` children.
    """

    def __init__(
        self,
        d_model: int,
        latent_dim: int,
        num_experts: int,
        top_k: int,
        expert_ffn: int,
        *,
        shared_ffn: int = 0,
        score: str = "softmax",
        norm_topk: bool = False,
        aux_coef: float = 1e-3,
        bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128,
        init_std: float = 0.02,
        out_std: float | None = None,
        latent_norm: bool = False,
        latent_norm_affine: bool = False,
        latent_scale: float = 1.0,
        expert_backend: str = "auto",
    ) -> None:
        super().__init__()
        out_std = init_std if out_std is None else out_std
        self.d_model = int(d_model)
        self.latent_dim = int(latent_dim)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.expert_ffn = int(expert_ffn)
        self.shared_ffn = int(shared_ffn)
        self.score = str(score)
        self.norm_topk = bool(norm_topk)
        self.aux_coef = float(aux_coef)
        self.bias_rate = float(bias_rate)
        self.has_latent = self.latent_dim != self.d_model
        self.latent_norm_affine = bool(latent_norm_affine)
        self.latent_scale = float(latent_scale)

        self.router = nn.Linear(self.d_model, self.num_experts, bias=False)
        nn.init.normal_(self.router.weight, std=init_std)
        if self.has_latent:
            self.down = nn.Linear(self.d_model, self.latent_dim, bias=False)
            self.up = nn.Linear(self.latent_dim, self.d_model, bias=False)
            nn.init.normal_(self.down.weight, std=self.d_model ** -0.5)
            nn.init.normal_(self.up.weight, std=self.latent_dim ** -0.5)
        self.latent_norm = (
            nn.RMSNorm(self.latent_dim, eps=1e-6, elementwise_affine=self.latent_norm_affine)
            if (latent_norm and self.has_latent)
            else None
        )
        self.experts = ReLU2RoutedExperts(
            self.num_experts,
            self.latent_dim,
            self.expert_ffn,
            self.latent_dim,
            init_std=init_std,
            out_std=out_std,
            backend=expert_backend,
        )
        self.shared = (
            ReLU2SharedMLP(self.d_model, self.shared_ffn, init_std=init_std, out_std=out_std)
            if self.shared_ffn > 0
            else None
        )
        self.register_buffer("route_bias", torch.zeros(self.num_experts), persistent=True)
        self.aux_loss: torch.Tensor | None = None
        self.last_counts: torch.Tensor | None = None
        self.last_real_counts: torch.Tensor | None = None
        self._pending_counts: torch.Tensor | None = None
        self.last_mean_pmax: torch.Tensor | None = None
        self.last_router_entropy: torch.Tensor | None = None
        self.last_latent_rms: torch.Tensor | None = None

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # #909 [P2]: Keep loss-free routing bias strictly FP32 across `.bfloat16()` / `.to(dtype=bf16)` calls!
        super()._apply(fn, recurse=recurse)
        if self.route_bias is not None and self.route_bias.dtype != torch.float32:
            self.route_bias = self.route_bias.float()
        return self

    def set_frame_context(self, *, num_frames: int | None = None, num_prefix: int = 0) -> None:
        # Unused by standard token-level LatentMoE; accepted for uniform runner hook interface.
        _ = (num_frames, num_prefix)

    @torch.no_grad()
    def clear_pending_bias_counts(self) -> None:
        self._pending_counts = None

    @torch.no_grad()
    def update_bias(self, counts: torch.Tensor | None = None) -> None:
        if counts is None:
            c = self._pending_counts
            self._pending_counts = None
        else:
            c = counts
            self._pending_counts = None
        if self.bias_rate > 0.0 and c is not None:
            update_lossfree_bias_uniform(self.route_bias, c, self.bias_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat = x.reshape(-1, orig_shape[-1])
        with torch.amp.autocast(x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
        idx, gate, probs = topk_route_fp32(
            logits,
            self.top_k,
            self.route_bias if self.bias_rate > 0.0 else None,
            score=self.score,
            norm_topk=self.norm_topk,
        )
        lat = self.down(flat) if self.has_latent else flat
        if self.latent_norm is not None:
            ldt = lat.dtype
            with torch.amp.autocast(x.device.type, enabled=False):
                lf = _atleast_fp32(lat)
                w_ln = (
                    self.latent_norm.weight.to(lf.dtype)
                    if self.latent_norm.weight is not None
                    else None
                )
                lat = F.rms_norm(
                    lf,
                    (self.latent_dim,),
                    w_ln,
                    self.latent_norm.eps,
                ).to(ldt)
        if self.latent_scale != 1.0:
            lat = lat * self.latent_scale
        with torch.no_grad():
            if self.has_latent:
                self.last_latent_rms = (
                    lat.detach().float().pow(2).mean().sqrt()
                    if lat.numel() > 0
                    else lat.new_zeros((), dtype=torch.float32)
                )
            else:
                self.last_latent_rms = None
        y = self.experts(lat, idx, gate, has_zero_experts=False)
        y = self.up(y) if self.has_latent else y
        if self.shared is not None:
            y = y + self.shared(flat)

        counts = scatter_expert_counts(idx, self.num_experts)
        self.last_counts = counts.detach()
        self.last_real_counts = self.last_counts
        if self.training:
            c_det = counts.detach()
            if self._pending_counts is None or self._pending_counts.device != c_det.device:
                self._pending_counts = c_det.clone()
            else:
                self._pending_counts.add_(c_det)
        with torch.no_grad():
            pf = probs.detach().float()
            self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
            self.last_router_entropy = (
                -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
            )
        if self.training and self.aux_coef > 0.0:
            self.aux_loss = self.aux_coef * load_balance_aux_loss_fp32(probs, idx, self.num_experts)
        else:
            self.aux_loss = probs.new_zeros(())
        return y.reshape(orig_shape)


# =============================================================================
# 4. `VideoGroupedMoE` (covers `V3`, `V3_n256`, `A1` GMoE-FS, `A2` Zero, `A3` Eval, `V5_g8`)
# =============================================================================


class VideoGroupedMoE(nn.Module):
    """Grouped MoE (arXiv:2611.36205) for Video sVOS with `GMoE-FS` (`A1`), Zero-Experts (`A2`), & `A3`.

    Paper-exact GMoE parameterization:
      - `z = RMSNorm(W_proj x) * sqrt(G)` split into `G` groups of `d_sub = d_model // G`.
      - Per-group FP32 routers `router_w [G, N'_total, d_sub]` (`N'_total = N'_ffn + N'_zero`).
      - `W_merge ~ N(0, 1/d_model)`, `aux_coef = aux_coef_base / sqrt(G)`, per-group loss-free bias `b_g`.
    `A1` (`GMoE-FS`, `frame_subset_m = M`, ZERO extra parameters):
      - Strictly frame-local causal affinity `P_bar_{b,f,g} = mean_{t in frame f} p_{b,t,g}`.
      - Frame subset `A_{b,f,g} = TopM(P_bar_{b,f,g} + c_g, M)` (`c_g` = frame-level loss-free bias).
      - Token `TopK(k')` restricted strictly inside `A_{b,f,g}`; gates remain unnormalized `p`.
      - `R` prefix register tokens (if present on `[B, R + T*N_frame, D]`) use Frame 0's subset
        `A_{b,0,g}` (100% causal & streaming-exact for `T=1`!).
    `A2` (Paper-Native Zero-Experts, `num_zero_experts > 0`):
      - Slots `[0, N'_ffn)` are real FFN experts; slots `[N'_ffn, N'_ffn + N'_zero)` are zero-compute
        identity experts (never allocated in `experts.{w1,w2}`, 0 output, target-aware bias balancing
        targeting `target_nonzero` of `k'` real picks per token!).
      - Records detached per-token `last_token_zero_frac` for `fg` vs `bg` vs `boundary` diagnostics.
    `A3` (Eval-only inference ablations, zero training cost):
      - `sticky_subset_k > 1`: causally re-selects `A` every `K` frames with optional `sticky_hysteresis`.
      - `eval_static_patch_tau > 0`: causally reuses frame `f-1`'s routed expert output on static patches.
    """

    def __init__(
        self,
        d_model: int,
        groups: int,
        experts_per_group: int,
        top_k: int,
        expert_ffn: int,
        *,
        shared_ffn: int = 0,
        score: str = "softmax",
        norm_topk: bool = False,
        aux_coef_base: float = 1e-3,
        bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128,
        init_std: float = 0.02,
        out_std: float | None = None,
        forward_scale: bool = True,
        inner_norm: bool = True,
        norm_affine: bool = False,
        merge_init: bool = True,
        recalibrate_aux: bool = True,
        # A1: GMoE-FS (Frame-Subset Routing, ZERO extra params!)
        frame_subset_m: int | None = None,
        frame_bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128 * 0.5,
        # A2: Paper-Native Zero-Experts
        num_zero_experts: int = 0,
        target_nonzero: float | None = None,
        # A3: Eval-only inference hooks
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
        expert_backend: str = "auto",
    ) -> None:
        super().__init__()
        if d_model % groups != 0:
            raise ValueError(f"d_model={d_model} must be divisible by groups={groups}")
        if num_zero_experts < 0:
            raise ValueError(f"num_zero_experts must be >= 0, got {num_zero_experts}")

        out_std = init_std if out_std is None else out_std
        self.d_model = int(d_model)
        self.groups = int(groups)
        self.d_sub = self.d_model // self.groups
        self.n_real = int(experts_per_group)
        self.n_zero = int(num_zero_experts)
        self.n_total = self.n_real + self.n_zero
        self.top_k = int(top_k)
        self.expert_ffn = int(expert_ffn)
        self.shared_ffn = int(shared_ffn)
        self.score = str(score)
        self.norm_topk = bool(norm_topk)
        self.aux_coef = float(aux_coef_base) / math.sqrt(self.groups) if recalibrate_aux else float(aux_coef_base)
        self.bias_rate = float(bias_rate)
        self.scale = math.sqrt(self.groups) if forward_scale else 1.0

        if frame_subset_m is not None:
            m_val = int(frame_subset_m)
            if not (self.top_k <= m_val <= self.n_real):
                raise ValueError(
                    f"frame_subset_m={m_val} must satisfy top_k ({self.top_k}) <= M <= n_real ({self.n_real})"
                )
            self.frame_subset_m: int | None = m_val
        else:
            self.frame_subset_m = None
        self.frame_bias_rate = float(frame_bias_rate)
        self.target_nonzero: float | None = (
            float(target_nonzero) if target_nonzero is not None else (
                float(self.top_k) * (self.n_real / max(self.n_total, 1)) if self.n_zero > 0 else None
            )
        )

        # A3 eval-only runtime knobs
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)

        # Frame-context hint set by model pre-hook for 3-D `[B, R + T*N_frame, D]` blocks
        self._ctx_num_frames: int | None = None
        self._ctx_num_prefix: int = 0

        # Parameters (ZERO direct `w1`/`w2`/`w3` children!)
        # #1009: Default `norm_affine=False` locks `z̃_g` RMS at `sqrt(G)` and prevents the
        # quadratic ReLU^2 `inner_norm.weight` shrinkage -> router-temperature death spiral!
        self.norm_affine = bool(norm_affine)
        self.proj = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.proj.weight, std=self.d_model ** -0.5)
        self.inner_norm = (
            nn.RMSNorm(self.d_model, eps=1e-6, elementwise_affine=self.norm_affine)
            if inner_norm
            else None
        )
        self.router_w = nn.Parameter(torch.empty(self.groups, self.n_total, self.d_sub))
        nn.init.normal_(self.router_w, std=init_std)
        self.experts = ReLU2RoutedExperts(
            self.groups * self.n_real,
            self.d_sub,
            self.expert_ffn,
            self.d_sub,
            init_std=init_std,
            out_std=out_std,
            backend=expert_backend,
        )
        self.merge = nn.Linear(self.d_model, self.d_model, bias=False)
        nn.init.normal_(self.merge.weight, std=(self.d_model ** -0.5) if merge_init else init_std)
        self.shared = (
            ReLU2SharedMLP(self.d_model, self.shared_ffn, init_std=init_std, out_std=out_std)
            if self.shared_ffn > 0
            else None
        )

        self.register_buffer("route_bias", torch.zeros(self.groups, self.n_total), persistent=True)
        if self.frame_subset_m is not None:
            self.register_buffer("frame_route_bias", torch.zeros(self.groups, self.n_real), persistent=True)
        else:
            self.register_buffer("frame_route_bias", None, persistent=False)

        # Runtime diagnostics (all detached GPU tensors — ZERO D2H syncs during training!)
        self.aux_loss: torch.Tensor | None = None
        self.last_counts: torch.Tensor | None = None           # [G, N'_total]
        self.last_real_counts: torch.Tensor | None = None      # [G, N'_real]
        self.last_frame_counts: torch.Tensor | None = None     # [G, N'_real] (when GMoE-FS active)
        self.last_eligible_counts: torch.Tensor | None = None  # [G, N'_total] (#878 [P1] token eligibility E_i)
        # #909 [P1] #8: Separate train-only pending accumulators consumed once per optimizer step!
        self._pending_counts: torch.Tensor | None = None
        self._pending_frame_counts: torch.Tensor | None = None
        self._pending_eligible_counts: torch.Tensor | None = None
        self.last_subset_miss_rate: torch.Tensor | None = None # 0-D FP32
        self.last_subset_churn: torch.Tensor | None = None     # 0-D FP32 (#878 [P2] frame-to-frame A churn)
        self.last_mean_pmax: torch.Tensor | None = None        # 0-D FP32 (#878 [P2] router sharpness)
        self.last_router_entropy: torch.Tensor | None = None   # 0-D FP32 (#878 [P2] router entropy)
        self.last_zero_frac: torch.Tensor | None = None        # 0-D FP32
        self.last_token_zero_frac: torch.Tensor | None = None  # [B, T, N_frame]
        self.last_static_reuse_frac: torch.Tensor | None = None  # 0-D FP32 (A3 eval)
        self.last_zrms_groups: torch.Tensor | None = None      # [G] FP32 post-sqrt(G) RMS (target sqrt(G))

    def _apply(self, fn: Any, recurse: bool = True) -> Any:
        # #909 [P2]: Keep loss-free routing biases strictly FP32 across `.bfloat16()` / `.to(dtype=bf16)` calls!
        super()._apply(fn, recurse=recurse)
        if self.route_bias is not None and self.route_bias.dtype != torch.float32:
            self.route_bias = self.route_bias.float()
        if self.frame_route_bias is not None and self.frame_route_bias.dtype != torch.float32:
            self.frame_route_bias = self.frame_route_bias.float()
        return self

    def set_frame_context(self, *, num_frames: int | None = None, num_prefix: int = 0) -> None:
        self._ctx_num_frames = None if num_frames is None else int(num_frames)
        self._ctx_num_prefix = int(num_prefix)

    def set_a3_eval_options(
        self,
        *,
        sticky_subset_k: int = 1,
        sticky_hysteresis: float = 0.0,
        eval_static_patch_tau: float = 0.0,
    ) -> None:
        self.sticky_subset_k = int(sticky_subset_k)
        self.sticky_hysteresis = float(sticky_hysteresis)
        self.eval_static_patch_tau = float(eval_static_patch_tau)

    @torch.no_grad()
    def clear_pending_bias_counts(self) -> None:
        self._pending_counts = None
        self._pending_frame_counts = None
        self._pending_eligible_counts = None

    @torch.no_grad()
    def update_bias(
        self,
        counts: torch.Tensor | None = None,
        frame_counts: torch.Tensor | None = None,
        eligible_counts: torch.Tensor | None = None,
    ) -> None:
        """Update per-group token loss-free bias `b_g` (and frame-subset bias `c_g` for `GMoE-FS`).

        Under `GMoE-FS` (`#878 [P1]`), normalizes token-level load by frame eligibility `E_i` and
        strictly SKIPS experts with `E_i == 0` so `b_g` and `c_g` never fight each other!
        Consumes & clears `_pending_*` accumulators once per optimizer step (`#909 [P1] #8`).
        """
        c = self._pending_counts if counts is None else counts
        elig = self._pending_eligible_counts if eligible_counts is None else eligible_counts
        fc = self._pending_frame_counts if frame_counts is None else frame_counts
        self.clear_pending_bias_counts()

        if self.bias_rate > 0.0 and c is not None and bool((c > 0).any()):
            if self.frame_subset_m is not None and elig is not None and self.n_zero == 0:
                update_lossfree_bias_eligible(self.route_bias, c, elig, self.bias_rate)
            elif self.n_zero > 0 and self.target_nonzero is not None:
                if self.frame_subset_m is not None and elig is not None:
                    # Eligibility-normalized real experts (targeting target_nonzero / M) + exact zero target
                    update_lossfree_bias_eligible(
                        self.route_bias[:, : self.n_real],
                        c[:, : self.n_real],
                        elig[:, : self.n_real],
                        self.bias_rate,
                        target_rate=float(self.target_nonzero) / max(float(self.frame_subset_m), 1.0),
                    )
                    num_tokens = c.float().sum(dim=-1, keepdim=True) / max(float(self.top_k), 1.0)
                    t_zero = num_tokens * (max(float(self.top_k) - float(self.target_nonzero), 0.0) / max(float(self.n_zero), 1.0))
                    self.route_bias[:, self.n_real :].add_(
                        float(self.bias_rate) * torch.sign(t_zero - c[:, self.n_real :].float())
                    )
                else:
                    update_lossfree_bias_with_zero_target(
                        self.route_bias,
                        c,
                        num_real=self.n_real,
                        num_zero=self.n_zero,
                        top_k=self.top_k,
                        target_nonzero=self.target_nonzero,
                        rate=self.bias_rate,
                    )
            else:
                update_lossfree_bias_uniform(self.route_bias, c, self.bias_rate)

        if self.frame_route_bias is not None and self.frame_bias_rate > 0.0 and fc is not None and bool((fc > 0).any()):
            update_lossfree_bias_uniform(self.frame_route_bias, fc, self.frame_bias_rate)

    def _resolve_frame_geometry(
        self,
        x: torch.Tensor,
        num_frames: int | None,
        num_prefix: int | None,
    ) -> tuple[int, int, int, int]:
        """Resolve `(B, T, N_frame, R_prefix)` for frame-local routing without host syncs."""
        if x.ndim == 5:
            B, T, Hp, Wp, _D = x.shape
            return int(B), int(T), int(Hp * Wp), 0
        if x.ndim == 3:
            B, L_tot, _D = x.shape
            R = self._ctx_num_prefix if num_prefix is None else int(num_prefix)
            T = self._ctx_num_frames if num_frames is None else int(num_frames)
            if T is None or T <= 0:
                # Standalone 3-D test call: treat entire sequence as a single frame (`T=1, R=0`).
                return int(B), 1, int(L_tot), 0
            L_sp = int(L_tot) - R
            if L_sp <= 0 or (L_sp % T) != 0:
                raise ValueError(
                    f"GMoE-FS frame geometry mismatch: L_tot={L_tot}, num_prefix={R}, num_frames={T}"
                )
            return int(B), int(T), L_sp // T, R
        if x.ndim == 2:
            # Flat `[N_tokens, D]` treated as B=1, T=1 single frame
            return 1, 1, int(x.shape[0]), 0
        raise ValueError(f"VideoGroupedMoE expects 2D, 3D, or 5D input, got shape {tuple(x.shape)}")

    def _route_frame_subset(
        self,
        probs_all: torch.Tensor,  # [B, R + T*N_frame, G, N'_total] FP32
        *,
        B: int,
        T: int,
        N_frame: int,
        R: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Exact `GMoE-FS` two-level frame-local causal routing (`SPEC_VIDEO_MOE.md §8.2`).

        Returns:
          - `local_idx`: `[B, L_tot, G, k']` int64 expert slot IDs in `[0, N'_total)`.
          - `gate`: `[B, L_tot, G, k']` FP32 unnormalized softmax gates.
          - `frame_counts`: `[G, N'_real]` int64 frame-level selection counts for bias `c_g`.
          - `subset_miss_rate`: 0-D FP32 diagnostic fraction of spatial tokens whose unrestricted
            top-1 real expert fell outside their frame's M-subset.
        """
        assert self.frame_subset_m is not None
        M = self.frame_subset_m
        G = self.groups
        N_real = self.n_real
        N_tot = self.n_total
        dev = probs_all.device
        L_tot = int(probs_all.shape[1])

        # #909 [P2]: Handle empty sequence cleanly without fabricating frame_counts or NaN miss_rate!
        if B == 0 or L_tot == 0 or N_frame == 0:
            empty_idx = torch.empty((B, L_tot, G, self.top_k), device=dev, dtype=torch.long)
            empty_gate = torch.empty((B, L_tot, G, self.top_k), device=dev, dtype=probs_all.dtype)
            zero_fc = torch.zeros((G, N_real), device=dev, dtype=torch.int64)
            zero_ec = torch.zeros((G, N_tot), device=dev, dtype=torch.int64)
            zero_sc = probs_all.new_zeros((), dtype=torch.float32)
            return empty_idx, empty_gate, zero_fc, zero_ec, zero_sc, zero_sc

        probs_sp = probs_all[:, R:, :, :].reshape(B, T, N_frame, G, N_tot)
        probs_sp_real = probs_sp[..., :N_real]  # [B, T, N_frame, G, N_real]

        # Frame-local affinity: mean strictly over spatial tokens of frame f (NEVER across T or B!)
        p_bar = probs_sp_real.detach().mean(dim=2)  # [B, T, G, N_real]
        c_bias = (
            self.frame_route_bias.detach().float().view(1, 1, G, N_real)
            if (self.frame_route_bias is not None and self.frame_bias_rate > 0.0)
            else None
        )

        # Select frame subset A_{b,f,g} of shape [B, T, G, M]
        if (not self.training) and self.sticky_subset_k > 1 and T > 1:
            K_sticky = self.sticky_subset_k
            hyst = self.sticky_hysteresis
            subsets: list[torch.Tensor] = []
            prev_A: torch.Tensor | None = None
            for f in range(T):
                if f % K_sticky == 0 or prev_A is None:
                    score_f = p_bar[:, f]  # [B, G, N_real]
                    if c_bias is not None:
                        score_f = score_f + c_bias[:, 0]
                    if prev_A is not None and hyst > 0.0:
                        bonus = torch.zeros_like(score_f)
                        bonus.scatter_(2, prev_A, hyst)
                        score_f = score_f + bonus
                    cur_A = torch.topk(score_f, M, dim=-1, sorted=False).indices  # [B, G, M]
                    prev_A = cur_A
                subsets.append(prev_A)
            A = torch.stack(subsets, dim=1)  # [B, T, G, M]
        else:
            score_frame = p_bar if c_bias is None else (p_bar + c_bias)
            A = torch.topk(score_frame, M, dim=-1, sorted=False).indices  # [B, T, G, M]

        # Frame-level selection counts [G, N_real] via scatter_add_ (zero host sync!)
        g_offs = (torch.arange(G, device=dev, dtype=torch.long) * N_real).view(1, 1, G, 1)
        frame_counts = scatter_expert_counts((A + g_offs).reshape(-1), G * N_real).view(G, N_real)

        # #878 [P1]: Exact token-eligibility counts E_i = tokens in frames where expert i was in A!
        # Frame 0 also serves the R prefix tokens (causal & streaming-exact).
        eligible_real = frame_counts * int(N_frame)
        if R > 0:
            f0_counts = scatter_expert_counts((A[:, 0:1] + g_offs).reshape(-1), G * N_real).view(G, N_real)
            eligible_real = eligible_real + f0_counts * int(R)
        if self.n_zero > 0:
            elig_zero = torch.full((G, self.n_zero), int(B * (R + T * N_frame)), device=dev, dtype=torch.int64)
            eligible_counts = torch.cat([eligible_real, elig_zero], dim=-1)
        else:
            eligible_counts = eligible_real

        # Diagnostics: subset-miss rate & frame-to-frame subset churn (#878 [P2], zero host sync!)
        with torch.no_grad():
            unrestricted_top1 = probs_sp_real.argmax(dim=-1, keepdim=True)  # [B, T, N_frame, G, 1]
            in_subset = (unrestricted_top1 == A.unsqueeze(2)).any(dim=-1)  # [B, T, N_frame, G]
            subset_miss_rate = (~in_subset).float().mean()
            if T > 1:
                kept = (A[:, 1:, :, :, None] == A[:, :-1, :, None, :]).any(dim=-1)  # [B, T-1, G, M]
                subset_churn = 1.0 - kept.float().mean()
            else:
                subset_churn = probs_all.new_zeros((), dtype=torch.float32)

        # Restrict candidate pool per frame: M real experts (+ all N_zero slots if A2 stacked)
        if self.n_zero > 0:
            zero_ids = torch.arange(N_real, N_tot, device=dev, dtype=A.dtype).view(1, 1, 1, self.n_zero)
            cand_A = torch.cat([A, zero_ids.expand(B, T, G, self.n_zero)], dim=-1)  # [B, T, G, M + N_zero]
        else:
            cand_A = A  # [B, T, G, M]
        cand_len = int(cand_A.shape[-1])

        b_tok = (
            self.route_bias.detach().float().view(1, 1, G, N_tot).expand(B, T, G, N_tot).gather(-1, cand_A)
            if self.bias_rate > 0.0
            else None
        )  # [B, T, G, cand_len]

        # Spatial token routing strictly inside cand_A
        cand_sp = cand_A.unsqueeze(2).expand(B, T, N_frame, G, cand_len)
        p_sp_sub = probs_sp.gather(-1, cand_sp)  # [B, T, N_frame, G, cand_len]
        sel_sp = p_sp_sub.detach() if b_tok is None else (p_sp_sub.detach() + b_tok.unsqueeze(2))
        loc_sp = torch.topk(sel_sp, self.top_k, dim=-1, sorted=False).indices  # [B, T, N_frame, G, k']
        idx_sp = cand_sp.gather(-1, loc_sp).reshape(B, T * N_frame, G, self.top_k)
        gate_sp = p_sp_sub.gather(-1, loc_sp).reshape(B, T * N_frame, G, self.top_k)

        if R > 0:
            # Causal & streaming-exact: prefix registers use Frame 0's subset cand_A[:, 0]!
            probs_pre = probs_all[:, :R, :, :]  # [B, R, G, N_tot]
            cand_pre = cand_A[:, 0:1, :, :].expand(B, R, G, cand_len)
            p_pre_sub = probs_pre.gather(-1, cand_pre)
            sel_pre = p_pre_sub.detach() if b_tok is None else (p_pre_sub.detach() + b_tok[:, 0:1, :, :])
            loc_pre = torch.topk(sel_pre, self.top_k, dim=-1, sorted=False).indices
            idx_pre = cand_pre.gather(-1, loc_pre)
            gate_pre = p_pre_sub.gather(-1, loc_pre)
            local_idx = torch.cat([idx_pre, idx_sp], dim=1)
            gate = torch.cat([gate_pre, gate_sp], dim=1)
        else:
            local_idx = idx_sp
            gate = gate_sp

        if self.norm_topk:
            gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)

        return local_idx, gate, frame_counts, eligible_counts, subset_miss_rate, subset_churn

    def forward(
        self,
        x: torch.Tensor,
        *,
        num_frames: int | None = None,
        num_prefix: int | None = None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        B, T, N_frame, R = self._resolve_frame_geometry(x, num_frames, num_prefix)
        L_tot = R + T * N_frame
        flat = x.reshape(B * L_tot, self.d_model)
        t_tot = B * L_tot

        z = self.proj(flat)
        zdt = z.dtype
        if self.inner_norm is not None:
            with torch.amp.autocast(x.device.type, enabled=False):
                zf = _atleast_fp32(z)
                w_norm = (
                    self.inner_norm.weight.to(zf.dtype)
                    if self.inner_norm.weight is not None
                    else None
                )
                z = F.rms_norm(zf, (self.d_model,), w_norm, self.inner_norm.eps)
        z = z * self.scale
        zg = z.reshape(t_tot, self.groups, self.d_sub)
        with torch.no_grad():
            self.last_zrms_groups = (
                zg.detach().float().pow(2).mean(dim=(0, 2)).sqrt()
                if t_tot > 0
                else zg.new_zeros((self.groups,), dtype=torch.float32)
            )

        with torch.amp.autocast(x.device.type, enabled=False):
            logits = torch.einsum("tgd,gnd->tgn", zg.float(), self.router_w.float())
            probs = torch.softmax(logits, dim=-1) if self.score == "softmax" else torch.sigmoid(logits)

        with torch.no_grad():
            pf = probs.detach().float()
            self.last_mean_pmax = pf.max(dim=-1).values.mean() if pf.numel() > 0 else pf.new_zeros(())
            self.last_router_entropy = (
                -(pf * pf.clamp_min(1e-20).log()).sum(dim=-1).mean() if pf.numel() > 0 else pf.new_zeros(())
            )

        if self.frame_subset_m is not None:
            probs_4d = probs.view(B, L_tot, self.groups, self.n_total)
            local_idx_4d, gate_4d, frame_counts, eligible_counts, miss_rate, churn = self._route_frame_subset(
                probs_4d, B=B, T=T, N_frame=N_frame, R=R
            )
            local_idx = local_idx_4d.reshape(t_tot, self.groups, self.top_k)
            gate = gate_4d.reshape(t_tot, self.groups, self.top_k)
            self.last_frame_counts = frame_counts.detach()
            self.last_eligible_counts = eligible_counts.detach()
            self.last_subset_miss_rate = miss_rate.detach()
            self.last_subset_churn = churn.detach()
        else:
            b = None if self.bias_rate <= 0.0 else self.route_bias.detach().float().view(1, self.groups, self.n_total)
            sel = probs.detach() if b is None else (probs.detach() + b)
            local_idx = torch.topk(sel, self.top_k, dim=-1, sorted=False).indices  # [t_tot, G, k']
            gate = probs.gather(-1, local_idx)
            if self.norm_topk:
                gate = gate / gate.sum(dim=-1, keepdim=True).clamp_min(1e-20)
            self.last_frame_counts = None
            self.last_eligible_counts = None
            self.last_subset_miss_rate = None
            self.last_subset_churn = None

        # Map local slot IDs -> flat expert IDs in `[0, G * N'_real)` (zero-experts -> sentinel `G * N'_real`)
        g_real_offs = (
            torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_real
        ).view(1, self.groups, 1)
        if self.n_zero > 0:
            is_real = local_idx < self.n_real
            sentinel = self.groups * self.n_real
            flat_expert_idx = torch.where(
                is_real, local_idx + g_real_offs, torch.full_like(local_idx, sentinel)
            ).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            with torch.no_grad():
                tok_zero = (~is_real).float().mean(dim=(1, 2)).view(B, L_tot)
                if tok_zero.numel() == 0:
                    self.last_zero_frac = tok_zero.new_zeros(())
                else:
                    self.last_zero_frac = tok_zero[:, R:].mean() if L_tot > R else tok_zero.mean()
                self.last_token_zero_frac = tok_zero[:, R:].reshape(B, T, N_frame)
        else:
            flat_expert_idx = (local_idx + g_real_offs).to(torch.int32).reshape(t_tot * self.groups, self.top_k)
            self.last_zero_frac = None
            self.last_token_zero_frac = None

        # Routed experts forward (+ true A3 eval-only skip-compute static-patch output reuse!)
        if (not self.training) and self.eval_static_patch_tau > 0.0 and T > 1 and N_frame > 0:
            x_sp = flat.view(B, L_tot, self.d_model)[:, R:].view(B, T, N_frame, self.d_model)
            tau = float(self.eval_static_patch_tau)
            is_static = torch.zeros((B, T, N_frame), device=x.device, dtype=torch.bool)
            for f in range(1, T):
                diff = (x_sp[:, f].float() - x_sp[:, f - 1].float()).norm(dim=-1)
                denom = x_sp[:, f - 1].float().norm(dim=-1).clamp_min(1e-6)
                is_static[:, f] = (diff / denom) < tau
            tok_active = torch.ones((B, L_tot), device=x.device, dtype=torch.bool)
            tok_active[:, R:] = (~is_static).reshape(B, T * N_frame)
            act_idx = tok_active.reshape(t_tot).nonzero(as_tuple=False).squeeze(-1)
            t_act = int(act_idx.numel())
            zg_act = zg[act_idx].reshape(t_act * self.groups, self.d_sub).to(zdt)
            idx_act = flat_expert_idx.view(t_tot, self.groups, self.top_k)[act_idx].reshape(
                t_act * self.groups, self.top_k
            )
            gate_act = gate.reshape(t_tot, self.groups, self.top_k)[act_idx].reshape(
                t_act * self.groups, self.top_k
            )
            y_act = self.experts(zg_act, idx_act, gate_act, has_zero_experts=(self.n_zero > 0))
            y_act = self.merge(y_act.reshape(t_act, self.d_model))
            y_routed = torch.zeros((t_tot, self.d_model), device=x.device, dtype=y_act.dtype)
            y_routed[act_idx] = y_act
            y_4d = y_routed.view(B, L_tot, self.d_model)
            y_sp = y_4d[:, R:].view(B, T, N_frame, self.d_model)
            for f in range(1, T):
                y_sp[:, f] = torch.where(is_static[:, f].unsqueeze(-1), y_sp[:, f - 1], y_sp[:, f])
            y_4d[:, R:] = y_sp.view(B, T * N_frame, self.d_model)
            y_routed = y_4d.view(t_tot, self.d_model)
            self.last_static_reuse_frac = is_static[:, 1:].float().mean().detach()
        else:
            zg_in = zg.reshape(t_tot * self.groups, self.d_sub).to(zdt)
            gate_flat = gate.reshape(t_tot * self.groups, self.top_k)
            y_routed = self.experts(zg_in, flat_expert_idx, gate_flat, has_zero_experts=(self.n_zero > 0))
            y_routed = self.merge(y_routed.reshape(t_tot, self.d_model))
            self.last_static_reuse_frac = None

        y = y_routed + self.shared(flat) if self.shared is not None else y_routed

        # Per-group counts [G, N'_total] via scatter_add_ (zero host sync!)
        g_tot_offs = (
            torch.arange(self.groups, device=x.device, dtype=local_idx.dtype) * self.n_total
        ).view(1, self.groups, 1)
        counts = scatter_expert_counts((local_idx + g_tot_offs).reshape(-1), self.groups * self.n_total).view(
            self.groups, self.n_total
        )
        self.last_counts = counts.detach()
        self.last_real_counts = counts[:, : self.n_real].detach()
        if self.training:
            c_det = counts.detach()
            if self._pending_counts is None or self._pending_counts.device != c_det.device:
                self._pending_counts = c_det.clone()
            else:
                self._pending_counts.add_(c_det)
            if self.last_frame_counts is not None:
                fc_det = self.last_frame_counts
                if self._pending_frame_counts is None or self._pending_frame_counts.device != fc_det.device:
                    self._pending_frame_counts = fc_det.clone()
                else:
                    self._pending_frame_counts.add_(fc_det)
            if self.last_eligible_counts is not None:
                ec_det = self.last_eligible_counts
                if self._pending_eligible_counts is None or self._pending_eligible_counts.device != ec_det.device:
                    self._pending_eligible_counts = ec_det.clone()
                else:
                    self._pending_eligible_counts.add_(ec_det)

        # Aux load-balance loss (GMoE eq.: sum_g N' * sum_i f_i^g * P_i^g, scaled by aux_coef = gamma / sqrt(G)).
        # #909 [P1] #2: With zero experts (`A2`), renormalize `p_real` strictly over real logits so aux loss
        # balances real experts WITHOUT rewarding probability leakage into zero slots!
        if self.training and self.aux_coef > 0.0 and t_tot > 0:
            if self.n_zero > 0:
                f_real = counts[:, : self.n_real].float() / float(t_tot)
                if self.score == "softmax":
                    p_real = logits[:, :, : self.n_real].float().softmax(dim=-1).mean(dim=0)
                else:
                    p_real = probs[:, :, : self.n_real].float().mean(dim=0)
                aux_raw = float(self.n_real) * (f_real * p_real).sum()
            else:
                f_all = counts.float() / float(t_tot)
                p_all = probs.float().mean(dim=0)
                aux_raw = float(self.n_total) * (f_all * p_all).sum()
            self.aux_loss = self.aux_coef * aux_raw
        else:
            self.aux_loss = probs.new_zeros(())

        return y.reshape(orig_shape)


# =============================================================================
# 5. Stage-2 `CorrGDN2-128M` MoE Arm Registry & Model Patching Utilities
# =============================================================================


@dataclass(frozen=True)
class VideoMoEArmSpec:
    """Declarative specification for one iso-active `CorrGDN2-128M` (`128.23M`) sVOS MoE arm."""

    name: str
    short: str
    description: str
    arch_kind: str  # "dense", "fg", "latent", "gmoe"
    # Base CorrGDN2-128M config
    preset: str = "corrgdn2_2h2g4a_asym_mfbank_2tap_2048_l8"
    d_model: int = 1024
    d_ff_dense: int = 5376
    first_k_dense: int = 1  # Block 0 dense; Blocks 1..7 MoE
    use_ptr_dist_bank: bool = False  # False matches exact 128.23M spec; runner flag can enable PtrBank (+0.045M)
    # MoE parameters
    groups: int = 1
    experts_per_group: int = 128
    top_k: int = 12
    latent_dim: int = 1024
    expert_ffn: int = 256
    shared_ffn: int = 1216
    latent_norm: bool = False
    latent_norm_affine: bool = False
    latent_scale: float = 1.0
    norm_affine: bool = False
    aux_coef_base: float = 1e-3
    bias_rate: float = DEFAULT_SOFTMAX_BIAS_U128
    # A1: GMoE-FS
    frame_subset_m: int | None = None
    frame_bias_rate: float = softmax_calibrated_bias_rate(256)
    # A2: Zero-Experts
    num_zero_experts: int = 0
    target_nonzero: float | None = None
    # Spec reference parameter budgets (millions, without PtrBank)
    expected_total_m: float = 128.23
    expected_active_m: float = 128.23


VIDEO_MOE_ARMS: dict[str, VideoMoEArmSpec] = {
    "V0": VideoMoEArmSpec(
        name="V0",
        short="corrgdn2_128m_dense",
        description="Dense CorrGDN2-128M baseline (D=1024, L=8, d_ff=5376, 128.23M total/active).",
        arch_kind="dense",
        expected_total_m=128.23,
        expected_active_m=128.23,
    ),
    "V1": VideoMoEArmSpec(
        name="V1",
        short="corrgdn2_128m_fg_n128",
        description="Fine-Grained MoE (N'=128, k'=12, d_e=256, I_s=2240, 553.95M total / 128.23M active).",
        arch_kind="fg",
        groups=1,
        experts_per_group=128,
        top_k=12,
        latent_dim=1024,
        expert_ffn=256,
        shared_ffn=2240,
        bias_rate=1.0e-4,  # #872/#874: softmax-calibrated u = 1e-4 * (128 / N_slots)
        expected_total_m=553.95,
        expected_active_m=128.23,
    ),
    "V2": VideoMoEArmSpec(
        name="V2",
        short="corrgdn2_128m_latent_a4_n128",
        description="LatentMoE alpha=4 (E=512, k=48, l=256, d_e=256, I_s=1792, 553.95M total / 128.23M active).",
        arch_kind="latent",
        groups=1,
        experts_per_group=512,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1792,
        latent_norm=False,
        latent_scale=1.0,
        bias_rate=2.5e-5,  # #872/#874: u_FG / alpha = 1e-4 / 4 (N_slots=512)
        expected_total_m=553.95,
        expected_active_m=128.23,
    ),
    "V2b": VideoMoEArmSpec(
        name="V2b",
        short="corrgdn2_128m_latent_a4_aligned_n128",
        description="LatentMoE-aligned control (latent_norm=True, latent_scale=sqrt(4)=2.0, 553.96M / 128.23M).",
        arch_kind="latent",
        groups=1,
        experts_per_group=512,
        top_k=48,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1792,
        latent_norm=True,
        latent_scale=2.0,
        bias_rate=2.5e-5,  # #872/#874: u_FG / alpha = 1e-4 / 4 (N_slots=512)
        expected_total_m=553.96,
        expected_active_m=128.23,
    ),
    "V3": VideoMoEArmSpec(
        name="V3",
        short="corrgdn2_128m_gmoe_g4_n128",
        description="Primary GMoE-G4 (4x128 / 4x12, d_sub=256, d_e=256, I_s=1216, 553.96M / 128.24M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=128,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=1.0e-4,  # #872/#874: per-group N'=128 matches FG exactly!
        expected_total_m=553.96,
        expected_active_m=128.24,
    ),
    "V3_n256": VideoMoEArmSpec(
        name="V3_n256",
        short="corrgdn2_128m_gmoe_g4_n256_full",
        description="Full-routing GMoE-G4 N'=256 control for A1 (4x256 / 4x12, I_s=1152, 1023.72M / 128.24M).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,  # #872/#874: 1e-4 * (128 / 256)
        expected_total_m=1023.72,
        expected_active_m=128.24,
    ),
    "A1": VideoMoEArmSpec(
        name="A1",
        short="corrgdn2_128m_gmoe_g4_fs_n256_m32",
        description="Ranked #1 GMoE-G4-FS (N'=256, M=32, I_s=1152, 1023.72M / 128.24M, 0 extra params, Dense-128M latency parity!).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=256,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1152,
        bias_rate=5.0e-5,        # #872/#874: 1e-4 * (128 / 256)
        frame_subset_m=32,
        frame_bias_rate=5.0e-5,  # #874: matches mean P_bar = 1/256!
        expected_total_m=1023.72,
        expected_active_m=128.24,
    ),
    "A2": VideoMoEArmSpec(
        name="A2",
        short="corrgdn2_128m_gmoe_g4_zero_n128",
        description="Ranked #2 GMoE-G4 + Zero-Experts (128 FFN + 128 zero/grp, target 8/12 nonzero, -1/3 routed FLOPs).",
        arch_kind="gmoe",
        groups=4,
        experts_per_group=128,
        top_k=12,
        latent_dim=256,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=5.0e-5,  # #872/#874: 128 real + 128 zero = 256 softmax slots -> 1e-4 * (128 / 256)
        num_zero_experts=128,
        target_nonzero=8.0,
        expected_total_m=554.88,
        expected_active_m=114.48,  # Average active at 8/12 nonzero (max 129.16M at 12/12)
    ),
    "V5_g8": VideoMoEArmSpec(
        name="V5_g8",
        short="corrgdn2_128m_gmoe_g8_n128",
        description="GMoE-G8 sweep (8x128 / 8x12, d_sub=128, d_e=256, I_s=1216, 553.96M / 128.24M).",
        arch_kind="gmoe",
        groups=8,
        experts_per_group=128,
        top_k=12,
        latent_dim=128,
        expert_ffn=256,
        shared_ffn=1216,
        bias_rate=1.0e-4,  # #872/#874: per-group N'=128 matches FG exactly!
        expected_total_m=553.96,
        expected_active_m=128.24,
    ),
}

# Friendly aliases matching SPEC_VIDEO_MOE.md naming
VIDEO_MOE_ARM_ALIASES: dict[str, str] = {
    "V3_fs_n256": "A1",
    "V4": "A2",
    "V4_zero": "A2",
    "dense": "V0",
    "fg": "V1",
    "latent": "V2",
    "latent_aligned": "V2b",
    "gmoe": "V3",
    "gmoe_fs": "A1",
    "gmoe_zero": "A2",
}


def resolve_video_moe_arm(name: str) -> VideoMoEArmSpec:
    key = VIDEO_MOE_ARM_ALIASES.get(name, name)
    if key not in VIDEO_MOE_ARMS:
        raise KeyError(
            f"Unknown Video MoE arm {name!r}. Available: {sorted(VIDEO_MOE_ARMS.keys())} "
            f"(aliases: {sorted(VIDEO_MOE_ARM_ALIASES.keys())})"
        )
    return VIDEO_MOE_ARMS[key]


def build_moe_ffn_module(
    spec: VideoMoEArmSpec,
    *,
    num_layers: int = 8,
    expert_backend: str = "auto",
) -> nn.Module:
    """Instantiate one MoE FFN block module matching `spec` (residual-scaled `out_std`)."""
    init_std = 0.02
    out_std = init_std / math.sqrt(2.0 * max(int(num_layers), 1))
    if spec.arch_kind in ("fg", "latent"):
        return VideoLatentMoE(
            d_model=spec.d_model,
            latent_dim=spec.latent_dim,
            num_experts=spec.experts_per_group,
            top_k=spec.top_k,
            expert_ffn=spec.expert_ffn,
            shared_ffn=spec.shared_ffn,
            aux_coef=spec.aux_coef_base,
            bias_rate=spec.bias_rate,
            init_std=init_std,
            out_std=out_std,
            latent_norm=spec.latent_norm,
            latent_norm_affine=spec.latent_norm_affine,
            latent_scale=spec.latent_scale,
            expert_backend=expert_backend,
        )
    if spec.arch_kind == "gmoe":
        return VideoGroupedMoE(
            d_model=spec.d_model,
            groups=spec.groups,
            experts_per_group=spec.experts_per_group,
            top_k=spec.top_k,
            expert_ffn=spec.expert_ffn,
            shared_ffn=spec.shared_ffn,
            aux_coef_base=spec.aux_coef_base,
            bias_rate=spec.bias_rate,
            init_std=init_std,
            out_std=out_std,
            forward_scale=True,
            inner_norm=True,
            norm_affine=spec.norm_affine,
            merge_init=True,
            recalibrate_aux=True,
            frame_subset_m=spec.frame_subset_m,
            frame_bias_rate=spec.frame_bias_rate,
            num_zero_experts=spec.num_zero_experts,
            target_nonzero=spec.target_nonzero,
            expert_backend=expert_backend,
        )
    raise ValueError(f"build_moe_ffn_module called for non-MoE arch_kind={spec.arch_kind!r}")


def _unwrap_model(model: nn.Module) -> nn.Module:
    """Unwrap nested DDP (`.module`) and `torch.compile` (`._orig_mod`) wrappers cleanly."""
    cur: Any = model
    for _ in range(8):
        if hasattr(cur, "module") and isinstance(cur.module, nn.Module):
            cur = cur.module
        elif hasattr(cur, "_orig_mod") and isinstance(cur._orig_mod, nn.Module):
            cur = cur._orig_mod
        else:
            break
    return cur


def iter_moe_ffn_modules(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Return `(block_idx, moe_module)` for all MoE blocks installed in `model` (DDP & compile safe)."""
    vos = _unwrap_model(model)
    out: list[tuple[int, nn.Module]] = []
    for i, blk in enumerate(getattr(vos, "blocks", [])):
        blk_u = _unwrap_model(blk)
        mlp = getattr(blk_u, "mlp", None)
        mlp_u = _unwrap_model(mlp) if isinstance(mlp, nn.Module) else mlp
        if isinstance(mlp_u, (VideoLatentMoE, VideoGroupedMoE)):
            out.append((i, mlp_u))
    return out


def patch_corrgdn2_with_moe_ffn(
    model: nn.Module,
    spec: VideoMoEArmSpec,
    *,
    expert_backend: str = "auto",
) -> dict[str, Any]:
    """Swap `blocks[first_k_dense..L-1].mlp` to MoE FFN & install causal frame-context hook.

    Leaves `blocks[0..first_k_dense-1].mlp` as dense `VOSMLP` and preserves all `nn.GroupNorm` layers.
    """
    vos = _unwrap_model(model)
    if spec.arch_kind == "dense":
        return {"arm": spec.name, "moe_blocks": [], "first_k_dense": len(getattr(vos, "blocks", []))}

    blocks = getattr(vos, "blocks", None)
    if blocks is None or len(blocks) <= spec.first_k_dense:
        raise ValueError(f"Model has insufficient blocks for first_k_dense={spec.first_k_dense}")

    ref_p = next(vos.parameters())
    dev, dt = ref_p.device, ref_p.dtype
    n_layers = len(blocks)
    swapped: list[int] = []

    for idx in range(spec.first_k_dense, n_layers):
        blk = getattr(blocks[idx], "_orig_mod", blocks[idx])
        if dev.type == "meta":
            with torch.device("meta"):
                moe_mod = build_moe_ffn_module(spec, num_layers=n_layers, expert_backend=expert_backend)
        else:
            moe_mod = build_moe_ffn_module(spec, num_layers=n_layers, expert_backend=expert_backend).to(
                device=dev, dtype=dt
            )
        # Hard `#831` §7.2 contract check: no direct w1/w2/w3 children!
        for forbidden in ("w1", "w2", "w3"):
            if hasattr(moe_mod, forbidden):
                raise AssertionError(f"MoE module violates #831 §7.2: exposes direct {forbidden!r}")
        blk.mlp = moe_mod
        swapped.append(idx)

    # Install lightweight forward pre-hook so 3-D `[B, R + T*N_frame, D]` blocks know `(T, R)` for GMoE-FS!
    old_handle = getattr(vos, "_moe_frame_ctx_hook_handle", None)
    if old_handle is not None:
        old_handle.remove()

    def _frame_ctx_pre_hook(mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        frames = args[0] if len(args) > 0 else kwargs.get("frames_rgb")
        if not isinstance(frames, torch.Tensor) or frames.ndim < 4:
            return
        t_frames = int(frames.shape[1]) if frames.ndim == 5 else 1
        n_reg = int(getattr(mod, "num_registers", getattr(mod, "n_registers", 0)) or 0)
        if n_reg == 0 and hasattr(mod, "registers") and isinstance(mod.registers, torch.Tensor):
            n_reg = int(mod.registers.shape[1])
        # #909 [P0] #1: CorrGDN2 prepends BOTH prompt anchor tokens (4) AND register tokens (4) -> n_prefix = 8!
        n_anc = int(getattr(getattr(mod, "anchor_tok", None), "num_anchors", 0) or 0)
        n_prefix = n_reg + n_anc
        for _bi, moe_m in iter_moe_ffn_modules(mod):
            moe_m.set_frame_context(num_frames=t_frames, num_prefix=n_prefix)

    vos._moe_frame_ctx_hook_handle = vos.register_forward_pre_hook(_frame_ctx_pre_hook, with_kwargs=True)
    return {
        "arm": spec.name,
        "moe_blocks": swapped,
        "first_k_dense": spec.first_k_dense,
        "num_layers": n_layers,
    }


def compute_moe_param_breakdown(model: nn.Module, spec: VideoMoEArmSpec) -> dict[str, Any]:
    """Compute exact total, active (average & max), routed, shared, and router parameter counts."""
    vos = _unwrap_model(model)
    total_params = sum(p.numel() for p in vos.parameters())
    routed_total = 0
    routed_active_avg = 0.0
    routed_active_max = 0
    router_total = 0
    shared_total = 0

    for _bi, moe_m in iter_moe_ffn_modules(vos):
        e_p = sum(p.numel() for p in moe_m.experts.parameters())
        routed_total += e_p
        if isinstance(moe_m, VideoGroupedMoE):
            per_expert_p = e_p // max(moe_m.groups * moe_m.n_real, 1)
            k_avg = moe_m.target_nonzero if (moe_m.n_zero > 0 and moe_m.target_nonzero is not None) else float(moe_m.top_k)
            routed_active_avg += moe_m.groups * k_avg * per_expert_p
            routed_active_max += moe_m.groups * moe_m.top_k * per_expert_p
            router_total += moe_m.router_w.numel()
        else:
            per_expert_p = e_p // max(moe_m.num_experts, 1)
            routed_active_avg += moe_m.top_k * per_expert_p
            routed_active_max += moe_m.top_k * per_expert_p
            router_total += moe_m.router.weight.numel()
        if moe_m.shared is not None:
            shared_total += sum(p.numel() for p in moe_m.shared.parameters())

    non_routed = total_params - routed_total
    active_avg = int(round(non_routed + routed_active_avg))
    active_max = non_routed + routed_active_max
    return {
        "arm": spec.name,
        "total_params": total_params,
        "total_m": round(total_params / 1e6, 3),
        "active_params": active_avg,
        "active_m": round(active_avg / 1e6, 3),
        "active_max_params": active_max,
        "active_max_m": round(active_max / 1e6, 3),
        "routed_params": routed_total,
        "routed_m": round(routed_total / 1e6, 3),
        "shared_params": shared_total,
        "router_params": router_total,
        "capacity_ratio": round(total_params / max(active_avg, 1), 3),
    }


def collect_moe_aux_loss(model: nn.Module, *, device: torch.device | None = None) -> torch.Tensor:
    """Sum `blk.mlp.aux_loss` across all MoE blocks (returns 0-D FP32 tensor)."""
    losses: list[torch.Tensor] = []
    for _bi, moe_m in iter_moe_ffn_modules(model):
        al = getattr(moe_m, "aux_loss", None)
        if al is not None:
            losses.append(al.float())
    if not losses:
        dev = device if device is not None else next(model.parameters()).device
        return torch.zeros((), device=dev, dtype=torch.float32)
    out = losses[0]
    for l in losses[1:]:
        out = out + l
    return out


@torch.no_grad()
def clear_all_moe_pending_counts(model: nn.Module) -> int:
    """Discard pending training routing counts across all MoE blocks (e.g. on skipped nonfinite step)."""
    cleared = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        fn = getattr(moe_m, "clear_pending_bias_counts", None)
        if callable(fn):
            fn()
            cleared += 1
    return cleared


@torch.no_grad()
def prepare_moe_for_bf16_inference(model: nn.Module) -> int:
    """Cast routed expert weight banks to BF16 for inference (keeps FP32 routing biases & avoids full-bank autocast cast)."""
    cnt = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        moe_m.experts.to(torch.bfloat16)
        cnt += 1
    return cnt


@torch.no_grad()
def update_all_moe_biases(
    model: nn.Module,
    *,
    ddp_all_reduce: bool = False,
) -> int:
    """Apply loss-free bias updates across all MoE blocks from pending train counts (with optional DDP reduce)."""
    updated = 0
    use_dist = (
        ddp_all_reduce
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
    )
    for _bi, moe_m in iter_moe_ffn_modules(model):
        counts = getattr(moe_m, "_pending_counts", None)
        if counts is None:
            continue
        c_use = counts.clone() if use_dist else counts
        if use_dist:
            torch.distributed.all_reduce(c_use, op=torch.distributed.ReduceOp.SUM)
        if isinstance(moe_m, VideoGroupedMoE):
            fc = getattr(moe_m, "_pending_frame_counts", None)
            fc_use = fc.clone() if (use_dist and fc is not None) else fc
            if use_dist and fc_use is not None:
                torch.distributed.all_reduce(fc_use, op=torch.distributed.ReduceOp.SUM)
            ec = getattr(moe_m, "_pending_eligible_counts", None)
            ec_use = ec.clone() if (use_dist and ec is not None) else ec
            if use_dist and ec_use is not None:
                torch.distributed.all_reduce(ec_use, op=torch.distributed.ReduceOp.SUM)
            moe_m.update_bias(counts=c_use, frame_counts=fc_use, eligible_counts=ec_use)
        else:
            moe_m.update_bias(counts=c_use)
        updated += 1
    return updated


@torch.no_grad()
def collect_moe_routing_stats(model: nn.Module) -> dict[str, Any]:
    """Collect per-layer token & frame `MaxVio`, `pmax`, entropy, `GMoE-FS` miss/churn, & `A2` zero frac."""
    per_layer: list[dict[str, Any]] = []
    max_vios: list[float] = []
    frame_max_vios: list[float] = []
    pmax_vals: list[float] = []
    ent_vals: list[float] = []
    miss_rates: list[float] = []
    churn_vals: list[float] = []
    zero_fracs: list[float] = []
    static_reuses: list[float] = []
    zrms_vals: list[float] = []
    latent_rms_vals: list[float] = []

    for bi, moe_m in iter_moe_ffn_modules(model):
        rc = getattr(moe_m, "last_real_counts", getattr(moe_m, "last_counts", None))
        if rc is None:
            continue
        cf = rc.float()
        if cf.ndim == 2:
            # Per-group MaxVio averaged across groups (matches arXiv:2611.36205 & #872/#873)
            g_mean = cf.mean(dim=-1)
            g_max = cf.max(dim=-1).values
            max_vio = float(torch.where(g_mean > 0.0, g_max / g_mean.clamp_min(1e-12) - 1.0, torch.zeros_like(g_mean)).mean().item())
        else:
            mean_c = float(cf.mean().item())
            max_c = float(cf.max().item())
            max_vio = (max_c / mean_c - 1.0) if mean_c > 0.0 else 0.0
        mean_c = float(cf.mean().item())
        dead_frac = float((rc == 0).float().mean().item())
        entry: dict[str, Any] = {
            "block": bi,
            "max_vio": round(max_vio, 4),
            "dead_frac": round(dead_frac, 4),
            "mean_tokens_per_expert": round(mean_c, 2),
        }
        max_vios.append(max_vio)

        fc = getattr(moe_m, "last_frame_counts", None)
        if fc is not None:
            fcf = fc.float()
            fm = fcf.mean(dim=-1)
            fx = fcf.max(dim=-1).values
            f_mv = float(torch.where(fm > 0.0, fx / fm.clamp_min(1e-12) - 1.0, torch.zeros_like(fm)).mean().item())
            entry["frame_max_vio"] = round(f_mv, 4)
            frame_max_vios.append(f_mv)

        pm = getattr(moe_m, "last_mean_pmax", None)
        if pm is not None:
            pmv = float(pm.item())
            entry["mean_pmax"] = round(pmv, 4)
            pmax_vals.append(pmv)
        ent = getattr(moe_m, "last_router_entropy", None)
        if ent is not None:
            entv = float(ent.item())
            entry["router_entropy"] = round(entv, 4)
            ent_vals.append(entv)
        mr = getattr(moe_m, "last_subset_miss_rate", None)
        if mr is not None:
            mrv = float(mr.item())
            entry["subset_miss_rate"] = round(mrv, 4)
            miss_rates.append(mrv)
        ch = getattr(moe_m, "last_subset_churn", None)
        if ch is not None:
            chv = float(ch.item())
            entry["subset_churn"] = round(chv, 4)
            churn_vals.append(chv)
        zf = getattr(moe_m, "last_zero_frac", None)
        if zf is not None:
            zfv = float(zf.item())
            entry["zero_frac"] = round(zfv, 4)
            zero_fracs.append(zfv)
        sr = getattr(moe_m, "last_static_reuse_frac", None)
        if sr is not None:
            srv = float(sr.item())
            entry["static_reuse_frac"] = round(srv, 4)
            static_reuses.append(srv)
        zrg = getattr(moe_m, "last_zrms_groups", None)
        if zrg is not None and zrg.numel() > 0:
            z_list = [round(float(v), 4) for v in zrg.detach().float().tolist()]
            entry["zrms_groups"] = z_list
            zrms_vals.append(sum(z_list) / len(z_list))
        lrms = getattr(moe_m, "last_latent_rms", None)
        if lrms is not None:
            lrv = float(lrms.item())
            entry["latent_rms"] = round(lrv, 4)
            latent_rms_vals.append(lrv)
        per_layer.append(entry)

    return {
        "num_moe_layers": len(per_layer),
        "mean_max_vio": round(sum(max_vios) / max(len(max_vios), 1), 4) if max_vios else 0.0,
        "worst_max_vio": round(max(max_vios), 4) if max_vios else 0.0,
        "mean_frame_max_vio": round(sum(frame_max_vios) / max(len(frame_max_vios), 1), 4) if frame_max_vios else None,
        "mean_pmax": round(sum(pmax_vals) / max(len(pmax_vals), 1), 4) if pmax_vals else None,
        "mean_router_entropy": round(sum(ent_vals) / max(len(ent_vals), 1), 4) if ent_vals else None,
        "mean_subset_miss_rate": round(sum(miss_rates) / max(len(miss_rates), 1), 4) if miss_rates else None,
        "mean_subset_churn": round(sum(churn_vals) / max(len(churn_vals), 1), 4) if churn_vals else None,
        "mean_zero_frac": round(sum(zero_fracs) / max(len(zero_fracs), 1), 4) if zero_fracs else None,
        "mean_static_reuse_frac": round(sum(static_reuses) / max(len(static_reuses), 1), 4) if static_reuses else None,
        "mean_zrms": round(sum(zrms_vals) / max(len(zrms_vals), 1), 4) if zrms_vals else None,
        "mean_latent_rms": round(sum(latent_rms_vals) / max(len(latent_rms_vals), 1), 4) if latent_rms_vals else None,
        "layers": per_layer,
    }


@torch.no_grad()
def compute_fg_vs_bg_zero_expert_stats(
    model: nn.Module,
    target_masks: torch.Tensor,
) -> dict[str, float]:
    """Compute foreground vs boundary vs background zero-expert pick rate for `A2` (`SPEC_VIDEO_MOE.md §8.3`).

    Args:
        model: `CorrGDN2` with `A2` zero-expert `VideoGroupedMoE` blocks (after a forward pass).
        target_masks: `[B, T, 1, H, W]` or `[B, T, H, W]` binary foreground target masks.
    """
    m = target_masks.float()
    if m.ndim == 4:
        m = m.unsqueeze(2)
    B, T, _C, _H, _W = m.shape

    fg_vals: list[float] = []
    bg_vals: list[float] = []
    bnd_vals: list[float] = []
    all_vals: list[float] = []

    for _bi, moe_m in iter_moe_ffn_modules(model):
        tz = getattr(moe_m, "last_token_zero_frac", None)
        if tz is None or tz.ndim != 3:
            continue
        b_z, t_z, n_frame = tz.shape
        if b_z != B or t_z != T:
            continue
        # Resolve exact (Hp, Wp) for both square and non-square val frames (e.g. 1080p, 480x854)
        h_in, w_in = int(m.shape[-2]), int(m.shape[-1])
        hp = int(round(math.sqrt(n_frame * (float(h_in) / max(float(w_in), 1.0)))))
        wp = n_frame // max(hp, 1)
        if hp * wp != n_frame:
            # Search exact divisor closest to input aspect ratio
            best_pair: tuple[int, int] | None = None
            best_err = float("inf")
            target_ar = float(h_in) / max(float(w_in), 1.0)
            for cand_h in range(1, int(math.isqrt(n_frame)) + 1):
                if n_frame % cand_h == 0:
                    cand_w = n_frame // cand_h
                    for ph, pw in ((cand_h, cand_w), (cand_w, cand_h)):
                        err = abs((ph / pw) - target_ar)
                        if err < best_err:
                            best_err = err
                            best_pair = (ph, pw)
            if best_pair is None:
                continue
            hp, wp = best_pair
        m_patch = F.interpolate(
            m.reshape(B * T, 1, h_in, w_in),
            size=(hp, wp),
            mode="area",
        ).view(B, T, n_frame).to(device=tz.device)

        is_fg = m_patch >= 0.5
        is_bg = m_patch <= 0.05
        is_bnd = (m_patch > 0.05) & (m_patch < 0.95)
        all_vals.append(float(tz.mean().item()))
        if bool(is_fg.any()):
            fg_vals.append(float(tz[is_fg].mean().item()))
        if bool(is_bg.any()):
            bg_vals.append(float(tz[is_bg].mean().item()))
        if bool(is_bnd.any()):
            bnd_vals.append(float(tz[is_bnd].mean().item()))

    def _avg(xs: list[float]) -> float:
        return round(sum(xs) / len(xs), 4) if xs else float("nan")

    fg_r = _avg(fg_vals)
    bg_r = _avg(bg_vals)
    return {
        "overall_zero_frac": _avg(all_vals),
        "fg_zero_frac": fg_r,
        "boundary_zero_frac": _avg(bnd_vals),
        "bg_zero_frac": bg_r,
        "bg_minus_fg_zero_delta": round(bg_r - fg_r, 4) if (not math.isnan(fg_r) and not math.isnan(bg_r)) else float("nan"),
    }


def set_a3_eval_mode(
    model: nn.Module,
    *,
    sticky_subset_k: int = 1,
    sticky_hysteresis: float = 0.0,
    eval_static_patch_tau: float = 0.0,
) -> int:
    """Configure `A3` eval-only sticky-subset & static-patch reuse across all `VideoGroupedMoE` blocks."""
    cnt = 0
    for _bi, moe_m in iter_moe_ffn_modules(model):
        if isinstance(moe_m, VideoGroupedMoE):
            moe_m.set_a3_eval_options(
                sticky_subset_k=sticky_subset_k,
                sticky_hysteresis=sticky_hysteresis,
                eval_static_patch_tau=eval_static_patch_tau,
            )
            cnt += 1
    return cnt
