"""8-GPU B300 DDP Video Object Segmentation (sVOS) Training & Evaluation Harness.

Supports all ~400M Hybrid HyenaND-3D + FlashAttention-3D VOS model families (`models.py`)
and all registered 2D-matrix optimizers (`adamw`, `muon`, `normuon`, `okls_fast`,
`okls_cans`, `shampoo_fast`, `kfac_fast`) with:
  - 8-GPU DDP (`NCCL_NVLS_ENABLE=0`, BF16 gradient compression hook, `static_graph=True`)
    + balanced ZeRO-1 2D matrix sharding (`build_sharding_plan`) with async overlapped
    `all_gather` parameter sync and 4-group HyenaND auxiliary AdamW (`aux_siren_pos`
    with `lr_scale = 1/(2*pi*omega_0_max)`, `aux_no_wd`, `aux_film_wd=5e-3`, `aux_decay`).
  - Zero-copy memmap `VOSMemmapDataset` + triple-buffered `AsyncVOSBatchPrefetcher`
    (plus `--synthetic-smoke` mode for fast kernel/throughput tests).
  - Fixed wall-clock budget (`--time-budget-s 600.0`) & deterministic step calibration
    (`--calibrate-steps-for-budget 600.0`), strictly excluding validation pauses from
    cumulative training wall-clock time.
  - Cosine & WSD LR schedules, multi-decay bias-corrected Model Weight EMA (`0.985,0.99,0.995`),
    EoMT mask annealing, streaming scheduled sampling, and DDP-synced frozen-val evaluation
    of BOTH Raw and EMA macro J&F (`J`, `F`, `J_and_F`, `DAVIS17`, `SA-V`, `LVOS_v2`, `occ_acc`).
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import inspect
import json
import math
import os
import random
import resource
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence

import numpy as np

# Per-rank persistent Inductor/Triton caches (`#612`): prevents 8-rank lock contention on `/tmp/torchinductor`
# and preserves warm Inductor caches across sequential runs (never overrides explicit user env vars).
_local_rank_env = os.environ.get("LOCAL_RANK", "0")
_vos_cache_root = Path(__file__).resolve().parents[3] / ".cache"
os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_vos_cache_root / f"inductor_r{_local_rank_env}"))
os.environ.setdefault("TRITON_CACHE_DIR", str(_vos_cache_root / f"triton_r{_local_rank_env}"))
os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")

if __name__ == "__main__":
    sys.modules.setdefault("second_opt.vos.train_vos", sys.modules[__name__])

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_default_hooks
from torch.nn.parallel import DistributedDataParallel as DDP

from second_opt.distributed import (
    DistContext,
    RunningStats,
    ShardingPlan,
    broadcast_model_state,
    build_sharding_plan,
    cleanup_distributed,
    setup_distributed,
)
from second_opt.model import ParameterPartition
from second_opt.optimizers.common import build_aux_param_groups
from second_opt.train import (
    _HAS_TRITON as _TRAIN_HAS_TRITON,
    TIMING_KEYS,
    HybridOptimizer,
    ManagedOptimizer,
    ModelEMA,
    TrainResult,
    collect_env_metadata,
    create_optimizer,
    get_git_commit,
    lr_multiplier,
    manual_allreduce_grads,
    parse_ema_decays,
    set_lr_scale,
)
if _TRAIN_HAS_TRITON:
    import triton
    from second_opt.train import _dual_ema_kernel, _triple_ema_kernel
else:
    triton = None  # type: ignore[assignment]
    _dual_ema_kernel = None  # type: ignore[assignment]
    _triple_ema_kernel = None  # type: ignore[assignment]
from second_opt.vos.data import (
    AsyncVOSBatchPrefetcher,
    DistributedVOSLoader,
    FixedVOSValidationLoader,
    VOSBatch,
    VOSMemmapDataset,
    compute_v4_balanced_hard_weights,
    compute_v6_natocc_balanced_weights,
    compute_v6b_lvos_balanced_weights,
    compute_v8_clean_balanced_weights,
    compute_v9_mevis_lvis_longsav_balanced_weights,
    compute_v9_sav_long_balanced_v2_weights,
)
from second_opt.vos.fp8_linear import (
    FP8Config,
    convert_vos_trunk_to_fp8,
    set_fp8_enabled,
)
from second_opt.vos.ema_clip import (
    FusedGPUZClip,
    ShardedPowerModelEMA,
    attach_clip_scale_to_optimizer,
    edm2_sigma_to_gamma as _ema_clip_sigma_to_gamma,
    parse_swa_tail_fracs,
)
try:
    from second_opt.vos.ema_clip import (
        DDPBF16ZClipHookState,
        bf16_zclip_comm_hook,
    )
except ImportError:  # pragma: no cover
    DDPBF16ZClipHookState = None  # type: ignore[assignment,misc]
    bf16_zclip_comm_hook = None  # type: ignore[assignment]
try:
    from second_opt.vos.ema_clip import register_bf16_zclip_comm_hook
except ImportError:  # pragma: no cover
    register_bf16_zclip_comm_hook = None  # type: ignore[assignment]
from second_opt.vos import metrics as _vos_metrics
from second_opt.vos.metrics import (
    GTBoundaryCache,
    VOSLoss,
    VOSMetricAccumulator,
    build_gt_boundary_cache,
    compute_vos_frame_jf_packed_sweeps,
    compute_vos_frame_jf_torch,
)
from second_opt.vos.models import (
    VOS_PRESETS,
    VOSModelConfig,
    build_vos_model,
    partition_vos_model,
    unwrap_vos_model,
)
from second_opt.vos.regional_compile import (
    CompilableVOSLoss,
    apply_regional_compile,
    configure_dynamo_for_regional_compile,
    eval_eager_guard,
    invalidate_eval_filter_cache,
    make_compilable_vos_loss,
)

_HOOK_KEYS = ("hook_fwd_ms", "hook_bwd_ms", "hook_ms")

DEFAULT_DATASET_SAMPLING_WEIGHTS: dict[str, float] = {
    "sav": 0.50,
    "mosev2": 0.20,
    "lvvis": 0.15,
    "pvsg": 0.08,
    "burst": 0.05,
    "davis2017": 0.02,
}


def resolve_dataset_sampling_weights(
    spec: str,
    dataset_counts: dict[str, int] | None = None,
) -> dict[str, float] | str | None:
    """Resolve CLI `--dataset-weights` specification into weights for `DistributedVOSLoader`.

    Supported specs:
      - `""`, `"natural"`, `"none"`: exact natural clip proportions (`None`).
      - `"v0_default"`: legacy v0 6-dataset balanced weights (`DEFAULT_DATASET_SAMPLING_WEIGHTS`).
      - `"temp:<alpha>"`: temperature-smoothed proportions `p_d proportional to N_d^alpha`
        (e.g., `"temp:0.75"`, `"temp:0.5"`).
      - JSON dict string: explicit per-dataset weights; any unlisted dataset present in
        `dataset_counts` falls back to its natural clip share (`N_d / N_total`), never `1.0`.
    """
    raw = str(spec or "").strip()
    low = raw.lower()
    if low in ("", "natural", "none"):
        return None
    if low == "v4_balanced_hard":
        if not dataset_counts:
            return "v4_balanced_hard"
        return compute_v4_balanced_hard_weights(dataset_counts)
    if low == "v6_natocc_balanced":
        if not dataset_counts:
            return "v6_natocc_balanced"
        return compute_v6_natocc_balanced_weights(dataset_counts)
    if low == "v6b_lvos_balanced":
        if not dataset_counts:
            return "v6b_lvos_balanced"
        return compute_v6b_lvos_balanced_weights(dataset_counts)
    if low == "v8_clean_balanced":
        if not dataset_counts:
            return "v8_clean_balanced"
        return compute_v8_clean_balanced_weights(dataset_counts)
    if low == "v9_mevis_lvis_longsav_balanced":
        if not dataset_counts:
            return "v9_mevis_lvis_longsav_balanced"
        return compute_v9_mevis_lvis_longsav_balanced_weights(dataset_counts)
    if low == "v9_sav_long_balanced_v2":
        if not dataset_counts:
            return "v9_sav_long_balanced_v2"
        return compute_v9_sav_long_balanced_v2_weights(dataset_counts)
    if low == "v0_default":
        base = dict(DEFAULT_DATASET_SAMPLING_WEIGHTS)
    elif low.startswith("temp:"):
        alpha_str = raw.split(":", 1)[1].strip()
        alpha = float(alpha_str)
        if not math.isfinite(alpha) or alpha < 0.0:
            raise ValueError(f"Invalid temperature alpha in --dataset-weights={raw!r}")
        if not dataset_counts:
            return f"temp:{alpha:g}"
        weights = {name: float(cnt) ** alpha for name, cnt in dataset_counts.items() if cnt > 0}
        tot = sum(weights.values())
        if tot <= 0.0:
            return None
        return {k: v / tot for k, v in weights.items()}
    else:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise ValueError(f"--dataset-weights JSON must decode to a dict, got {type(parsed).__name__}")
        base = {str(k): float(v) for k, v in parsed.items()}

    # Ensure unlisted datasets fall back to natural clip share (N_d / N_total), never 1.0!
    if dataset_counts:
        total_clips = sum(cnt for cnt in dataset_counts.values() if cnt > 0)
        if total_clips > 0:
            resolved: dict[str, float] = {}
            for name, cnt in dataset_counts.items():
                if cnt <= 0:
                    continue
                if name in base:
                    resolved[name] = float(base[name])
                else:
                    resolved[name] = float(cnt) / float(total_clips)
            return resolved
    return base


# =============================================================================
# Optimizer Construction (4-Group HyenaND Aux AdamW Parity Across All Optimizers)
# =============================================================================


def create_vos_optimizer(
    name: str,
    partition: ParameterPartition,
    sharding: ShardingPlan | None,
    *,
    lr: float,
    aux_lr: float,
    weight_decay: float,
    embed_weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    shard_optimizer: bool,
    kwargs: dict[str, Any],
) -> ManagedOptimizer:
    """Create any registered optimizer while enforcing the exact 4-group HyenaND aux AdamW split.

    For non-AdamW optimizers (`muon`, `normuon`, `okls_fast`, `okls_cans`, `shampoo_fast`,
    `kfac_fast`), `build_hybrid_matrix_optimizer()` already routes `partition` through
    `build_aux_param_groups()`. For `adamw`, we build the identical 4-group `aux_opt` here
    so `aux_siren_pos` (`lr_scale = 1/(2*pi*omega_0_max)`, `wd=0`), `aux_no_wd` (`wd=0`),
    `aux_film_wd` (`wd=5e-3`), and `aux_decay` (`embed_weight_decay`) are treated identically
    across all optimizers without double-scaling `_lr_scale`.
    """
    key = name.lower()
    if key == "adamw":
        matrix_params = (
            sharding.owned_params
            if (shard_optimizer and sharding is not None)
            else partition.matrix_tensors
        )
        bapg_sig = inspect.signature(build_aux_param_groups).parameters
        bapg_kw: dict[str, Any] = {}
        if "router_lr" in bapg_sig and ("router_lr" in kwargs or "gmoe_router_lr" in kwargs):
            _rlr = kwargs.get("router_lr", kwargs.get("gmoe_router_lr"))
            if _rlr is not None:
                bapg_kw["router_lr"] = float(_rlr)
        if "expert_wd" in bapg_sig and ("expert_wd" in kwargs or "gmoe_expert_wd" in kwargs):
            _ewd = kwargs.get("expert_wd", kwargs.get("gmoe_expert_wd"))
            if _ewd is not None:
                bapg_kw["expert_wd"] = float(_ewd)
        if "expert_lr" in bapg_sig and ("expert_lr" in kwargs or "gmoe_expert_lr" in kwargs):
            _elr = kwargs.get("expert_lr", kwargs.get("gmoe_expert_lr"))
            if _elr is not None:
                bapg_kw["expert_lr"] = float(_elr)
        aux_groups = build_aux_param_groups(
            partition, lr=aux_lr, embed_weight_decay=embed_weight_decay, **bapg_kw
        )
        all_aux_params = [p for g in aux_groups for p in g["params"]]
        use_fused = bool(
            kwargs.get(
                "fused",
                torch.cuda.is_available()
                and all(p.is_cuda for p in matrix_params + all_aux_params),
            )
        )
        matrix_opt: torch.optim.Optimizer | None = None
        if matrix_params:
            matrix_opt = torch.optim.AdamW(
                [
                    {
                        "params": matrix_params,
                        "lr": lr,
                        "weight_decay": weight_decay,
                        "group_name": "matrix_2d",
                        "is_aux": False,
                    }
                ],
                betas=betas,
                eps=eps,
                fused=use_fused,
            )
        aux_opt = (
            torch.optim.AdamW(aux_groups, betas=betas, eps=eps, fused=use_fused)
            if aux_groups
            else None
        )
        opt = HybridOptimizer(
            matrix_opt=matrix_opt,
            aux_opt=aux_opt,
            partition=partition,
            sharding=sharding,
            shard_optimizer=shard_optimizer,
            handles_own_sync=False,
        )
        for g in opt.param_groups:
            g.setdefault("base_lr", float(g["lr"]))
        return opt

    return create_optimizer(
        name=name,
        partition=partition,
        sharding=sharding,
        lr=lr,
        aux_lr=aux_lr,
        weight_decay=weight_decay,
        embed_weight_decay=embed_weight_decay,
        betas=betas,
        eps=eps,
        shard_optimizer=shard_optimizer,
        kwargs=kwargs,
    )


# =============================================================================
# Karras EDM2 Power-Function EMA (Fast Post-Hoc Multi-Sigma via _foreach_lerp_)
# =============================================================================


def edm2_sigma_to_gamma(sigma_rel: float) -> float:
    """Invert Karras EDM2 Eq. (17): sigma_rel^2 = (gamma + 1) / ((gamma + 2)^2 * (gamma + 3)).

    For continuous power-function EMA p(u) = (gamma + 1) * u^gamma on u in [0, 1],
    Var(u) = (gamma + 1) / ((gamma + 2)^2 * (gamma + 3)) is strictly decreasing for gamma > 0
    with maximum 1/12 (sigma_rel_max = 1/sqrt(12) ~= 0.288675).
    """
    s = float(sigma_rel)
    max_s = 1.0 / math.sqrt(12.0)
    if not (0.0 < s < max_s):
        raise ValueError(f"EDM2 sigma_rel must lie in (0, {max_s:.6f}), got {sigma_rel}")
    target = s * s
    lo, hi = 0.0, 1.0
    while (hi + 1.0) / (((hi + 2.0) ** 2) * (hi + 3.0)) > target:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        val = (mid + 1.0) / (((mid + 2.0) ** 2) * (mid + 3.0))
        if val > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def parse_power_ema_sigmas(spec: str) -> list[float]:
    raw = str(spec or "").strip()
    if not raw or raw.lower() in ("none", "off", "0"):
        return []
    out: list[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if v <= 0.0:
            continue
        if v not in out:
            out.append(v)
    return out


class PowerModelEMA:
    """Multi-sigma Karras EDM2 Power-Function EMA using fused `torch._foreach_lerp_`.

    Maintains deduplicated shadow parameter lists for multiple relative standard deviations
    `sigma_rel` (e.g. `0.015, 0.02, 0.03, 0.05, 0.08`). At training step `t >= 1` (with
    cadence `k = update_every`), uses exact EDM2 decay:
        beta(t) = (1 - k / t)^(gamma + 1)   for t > k,  else 0.0
    giving exact zero initialization bias at `t <= k` and scale-invariant smoothing windows
    across both short `90-120s` screens and `600s` (`2,500-8,000` step) runs.
    """

    def __init__(
        self,
        model: nn.Module,
        sigmas: list[float],
        *,
        update_every: int = 1,
    ) -> None:
        if not sigmas:
            raise ValueError("PowerModelEMA requires at least one positive sigma_rel value")
        if update_every < 1:
            raise ValueError(f"ema_update_every must be >= 1, got {update_every}")
        self.decays: list[float] = [float(s) for s in sigmas]
        self.sigmas: list[float] = list(self.decays)
        self.gammas: dict[float, float] = {s: edm2_sigma_to_gamma(s) for s in self.sigmas}
        self.update_every = int(update_every)

        seen: set[int] = set()
        self._params: list[torch.Tensor] = []
        for p in model.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                self._params.append(p.data)

        self.shadows: dict[float, list[torch.Tensor]] = {
            s: [p.detach().clone() for p in self._params] for s in self.sigmas
        }
        self._same_dtype = all(p.dtype == self.shadows[self.sigmas[0]][i].dtype for i, p in enumerate(self._params))
        self._use_fused_triton = (
            _TRAIN_HAS_TRITON
            and self._same_dtype
            and len(self.sigmas) in (2, 3)
            and bool(self._params)
            and all(p.is_cuda for p in self._params)
        )

    def effective_decay(self, sigma: float, step: int) -> float:
        t = int(step)
        k = self.update_every
        if t <= k:
            return 0.0
        gamma = self.gammas[float(sigma)]
        return float((1.0 - float(k) / float(t)) ** (gamma + 1.0))

    @torch.no_grad()
    def update(self, step: int) -> bool:
        if step % self.update_every != 0:
            return False
        weights = [1.0 - self.effective_decay(s, step) for s in self.sigmas]
        if all(w >= 1.0 - 1e-12 for w in weights):
            for s in self.sigmas:
                torch._foreach_copy_(self.shadows[s], self._params)
            return True

        if self._use_fused_triton and len(self.sigmas) in (2, 3):
            block = 4096
            if len(self.sigmas) == 3:
                sh0, sh1, sh2 = (self.shadows[s] for s in self.sigmas)
                w0, w1, w2 = weights[0], weights[1], weights[2]
                for p, s0, s1, s2 in zip(self._params, sh0, sh1, sh2):
                    if p.is_contiguous() and s0.is_contiguous() and s1.is_contiguous() and s2.is_contiguous():
                        n = p.numel()
                        _triple_ema_kernel[(triton.cdiv(n, block),)](
                            p, s0, s1, s2, n, w0, w1, w2, BLOCK=block
                        )
                    else:
                        s0.lerp_(p, w0)
                        s1.lerp_(p, w1)
                        s2.lerp_(p, w2)
            else:
                sh0, sh1 = (self.shadows[s] for s in self.sigmas)
                w0, w1 = weights[0], weights[1]
                for p, s0, s1 in zip(self._params, sh0, sh1):
                    if p.is_contiguous() and s0.is_contiguous() and s1.is_contiguous():
                        n = p.numel()
                        _dual_ema_kernel[(triton.cdiv(n, block),)](
                            p, s0, s1, n, w0, w1, BLOCK=block
                        )
                    else:
                        s0.lerp_(p, w0)
                        s1.lerp_(p, w1)
            return True

        for s, weight in zip(self.sigmas, weights):
            sh = self.shadows[s]
            if weight >= 1.0 - 1e-12:
                torch._foreach_copy_(sh, self._params)
            elif self._same_dtype:
                torch._foreach_lerp_(sh, self._params, weight)
            else:
                for dst, src in zip(sh, self._params):
                    dst.lerp_(src.to(dtype=dst.dtype), weight)
        return True

    @contextlib.contextmanager
    def swap_in(self, sigma: float) -> Iterator[None]:
        key = float(sigma)
        if key not in self.shadows:
            raise KeyError(f"Unknown PowerModelEMA sigma={sigma!r}; available={self.sigmas}")
        backup = [p.detach().clone() for p in self._params]
        try:
            sh = self.shadows[key]
            if self._same_dtype:
                torch._foreach_copy_(self._params, sh)
            else:
                for dst, src in zip(self._params, sh):
                    dst.copy_(src.to(dtype=dst.dtype))
            yield
        finally:
            torch._foreach_copy_(self._params, backup)


# =============================================================================
# Zero-Sync GPU ZClip Adaptive Gradient Clipping & Progressive Resolution Resize
# =============================================================================


class GPUZClip:
    """Zero-CPU-sync ZClip adaptive gradient clipping (Kumar et al., 2025).

    Tracks an FP32 GPU-resident EMA of `log(||g||_2)` and clips strictly when
    `log(||g||_2) > mu + zmax * std` (capped at `max_norm`), avoiding permanent
    clipping under static `grad_clip=1.0` while catching 100% of real spikes.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        zmax: float = 2.5,
        alpha: float = 0.97,
        max_norm: float = 5.0,
        min_norm: float = 0.5,
        warmup_steps: int = 20,
    ) -> None:
        self.device = torch.device(device)
        self.zmax = float(zmax)
        self.alpha = float(alpha)
        self.max_norm = float(max_norm)
        self.min_norm = float(min_norm)
        self.warmup_steps = int(warmup_steps)
        self._step = 0
        self._mu = torch.zeros((), device=self.device, dtype=torch.float32)
        self._var = torch.full((), 0.25, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def clip(self, parameters: Any) -> torch.Tensor:
        grads = [p.grad for p in parameters if p.grad is not None]
        if not grads:
            return torch.zeros((), device=self.device, dtype=torch.float32)
        per_norms = torch._foreach_norm(grads)
        total_norm = torch.linalg.vector_norm(torch.stack([n.float() for n in per_norms]))

        self._step += 1
        log_gn = torch.log(total_norm.clamp_min(1e-8))
        if self._step == 1:
            self._mu.copy_(log_gn)
            dyn_clip = torch.full((), min(self.max_norm, 2.5), device=self.device, dtype=torch.float32)
        elif self._step <= self.warmup_steps:
            dyn_clip = torch.full((), min(self.max_norm, 2.5), device=self.device, dtype=torch.float32)
            diff = log_gn - self._mu
            self._mu.add_((1.0 - self.alpha) * diff)
            self._var.mul_(self.alpha).add_((1.0 - self.alpha) * diff * diff)
        else:
            std = torch.sqrt(self._var.clamp_min(1e-6))
            dyn_clip = torch.exp(self._mu + self.zmax * std).clamp(min=self.min_norm, max=self.max_norm)
            # Update EMA with clipped log-norm so transient outlier spikes never poison statistics
            capped_log = torch.minimum(log_gn, torch.log(dyn_clip.clamp_min(1e-8)))
            diff = capped_log - self._mu
            self._mu.add_((1.0 - self.alpha) * diff)
            self._var.mul_(self.alpha).add_((1.0 - self.alpha) * diff * diff)

        scale = (dyn_clip / total_norm.clamp_min(1e-12)).clamp(max=1.0)
        torch._foreach_mul_(grads, scale)
        return total_norm


@torch.no_grad()
def resize_vos_batch_gpu(batch: VOSBatch, target_hw: int) -> VOSBatch:
    """Small-object-preserving on-GPU resize for progressive resolution (`256^2 -> 512^2 -> 640^2`)."""
    B, T, C, H, W = batch.frames.shape
    th = int(target_hw)
    if H == th and W == th:
        return batch
    is_upsample = th > H or th > W

    frames_in = batch.frames.reshape(B * T, C, H, W)
    frames_out = F.interpolate(
        frames_in.float(), size=(th, th), mode="bilinear", align_corners=False, antialias=not is_upsample
    ).to(dtype=batch.frames.dtype).view(B, T, C, th, th)

    def _resize_binary_mask(m_4d: torch.Tensor) -> torch.Tensor:
        mf = m_4d.float()
        if is_upsample:
            return (F.interpolate(mf, size=(th, th), mode="nearest") > 0.5).to(dtype=m_4d.dtype)
        if H % th == 0 and W % th == 0:
            kh, kw = H // th, W // th
            avg = F.avg_pool2d(mf, kernel_size=(kh, kw), stride=(kh, kw))
            mx = F.max_pool2d(mf, kernel_size=(kh, kw), stride=(kh, kw))
        else:
            avg = F.interpolate(mf, size=(th, th), mode="area")
            mx = F.adaptive_max_pool2d(mf, (th, th))
        keep_avg = avg >= 0.25
        # Rescue tiny <4px targets that would vanish completely under avg >= 0.25!
        lost_target = (mx.amax(dim=(-2, -1), keepdim=True) > 0.5) & (keep_avg.sum(dim=(-2, -1), keepdim=True) < 0.5)
        out = torch.where(lost_target, mx > 0.5, keep_avg)
        return out.to(dtype=m_4d.dtype)

    prompt_out = _resize_binary_mask(batch.prompt_mask)
    masks_out = _resize_binary_mask(batch.target_masks.reshape(B * T, 1, H, W)).view(B, T, 1, th, th)
    prompt_masks_k_out: torch.Tensor | None = None
    target_masks_k_out: torch.Tensor | None = None
    if batch.prompt_masks_k is not None:
        prompt_masks_k_out = _resize_binary_mask(batch.prompt_masks_k)
    if batch.target_masks_k is not None:
        k_mo = int(batch.target_masks_k.shape[2])
        target_masks_k_out = _resize_binary_mask(
            batch.target_masks_k.reshape(B * T, k_mo, H, W)
        ).view(B, T, k_mo, th, th)

    if batch.ignore_pixel_mask is not None:
        ign_4d = batch.ignore_pixel_mask.reshape(B * T, 1, H, W).float()
        if is_upsample:
            ign_out = (F.interpolate(ign_4d, size=(th, th), mode="nearest") > 0.5).view(B, T, 1, th, th)
        elif H % th == 0 and W % th == 0:
            kh, kw = H // th, W // th
            ign_out = (F.max_pool2d(ign_4d, kernel_size=(kh, kw), stride=(kh, kw)) > 0.5).view(B, T, 1, th, th)
        else:
            ign_out = (F.adaptive_max_pool2d(ign_4d, (th, th)) > 0.5).view(B, T, 1, th, th)
        ign_out = ign_out.to(dtype=batch.ignore_pixel_mask.dtype)
    else:
        ign_out = None

    if batch.distractor_mask is not None:
        dist_4d = batch.distractor_mask.reshape(B * T, 1, H, W).float()
        if is_upsample:
            dist_out = (F.interpolate(dist_4d, size=(th, th), mode="nearest") > 0.5).view(B, T, 1, th, th)
        elif H % th == 0 and W % th == 0:
            kh, kw = H // th, W // th
            dist_out = (F.max_pool2d(dist_4d, kernel_size=(kh, kw), stride=(kh, kw)) > 0.5).view(B, T, 1, th, th)
        else:
            dist_out = (F.adaptive_max_pool2d(dist_4d, (th, th)) > 0.5).view(B, T, 1, th, th)
        dist_out = dist_out.to(dtype=batch.distractor_mask.dtype)
    else:
        dist_out = None

    return VOSBatch(
        frames=frames_out,
        prompt_mask=prompt_out,
        target_masks=masks_out,
        valid_frame_mask=batch.valid_frame_mask,
        present_mask=batch.present_mask,
        ignore_pixel_mask=ign_out,
        sample_weights=batch.sample_weights,
        dataset_ids=batch.dataset_ids,
        is_pad=batch.is_pad,
        distractor_mask=dist_out,
        prompt_masks_k=prompt_masks_k_out,
        target_masks_k=target_masks_k_out,
        valid_objects=batch.valid_objects,
        present_masks_k=batch.present_masks_k,
    )


# =============================================================================
# Optional Prompt Mask Jitter Augmentation (GPU-side, <0.05 ms)
# =============================================================================


@torch.no_grad()
def apply_prompt_mask_jitter(
    prompt_mask: torch.Tensor,
    *,
    prob: float = 0.0,
    max_radius: int = 2,
) -> torch.Tensor:
    """Apply lightweight random morphological erosion/dilation to `t=0` prompt mask.

    `prompt_mask`: `(B, 1, H, W)` float32 in `{0, 1}`. Guarantees non-empty prompt masks
    never collapse to all-zero after erosion.
    """
    if prob <= 0.0 or max_radius <= 0:
        return prompt_mask.contiguous()
    bsz = prompt_mask.shape[0]
    device = prompt_mask.device
    draw = torch.rand((bsz,), device=device)
    do_jitter = draw < prob

    k = 2 * int(max_radius) + 1
    dilated = F.max_pool2d(prompt_mask, kernel_size=k, stride=1, padding=max_radius)
    eroded = -F.max_pool2d(-prompt_mask, kernel_size=k, stride=1, padding=max_radius)
    # Keep eroded only if >= 8 foreground pixels remain (100% branchless, zero D2H sync, contiguous!)
    erode_ok = eroded.sum(dim=(1, 2, 3)) >= 8.0
    use_dilate = (torch.rand((bsz,), device=device) < 0.5) | (~erode_ok)
    jittered = torch.where(use_dilate.view(bsz, 1, 1, 1), dilated, eroded)
    return torch.where(do_jitter.view(bsz, 1, 1, 1), jittered, prompt_mask).contiguous()


# =============================================================================
# Synthetic Smoke Data Generators (For Fast Kernel / Throughput Benchmarking)
# =============================================================================


class SyntheticVOSPrefetcher:
    """Zero-I/O synthetic sVOS clip generator with moving circular blobs for smoke/benchmark tests."""

    def __init__(
        self,
        batch_size: int,
        t_len: int,
        height: int,
        width: int,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 42,
        dataset_names: tuple[str, ...] = ("davis2017", "sav", "lvos_v2"),
        multi_obj_k: int = 1,
    ) -> None:
        self.batch_size = int(batch_size)
        self._base_batch_size = int(batch_size)
        self.t_len = int(t_len)
        self.height = int(height)
        self.width = int(width)
        self._base_height = int(height)
        self._base_width = int(width)
        self.device = torch.device(device)
        self.dtype = dtype
        self.dataset_names = list(dataset_names)
        # Gen 10B (`#979`): optional K-object synthetic clips (K == 1 keeps the exact legacy RNG stream).
        self.multi_obj_k = max(1, int(multi_obj_k))
        self._batch_idx = 0
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(int(seed))
        # Precompute normalized spatial grid once
        yy = torch.linspace(-1.0, 1.0, self.height, device=self.device, dtype=torch.float32)
        xx = torch.linspace(-1.0, 1.0, self.width, device=self.device, dtype=torch.float32)
        self._gy, self._gx = torch.meshgrid(yy, xx, indexing="ij")

    def set_batch_size(self, batch_size: int | None) -> None:
        self.batch_size = (
            int(batch_size) if (batch_size is not None and int(batch_size) > 0) else self._base_batch_size
        )

    def get_batch_size(self) -> int:
        return int(self.batch_size)

    def set_target_size(self, hw: int | None) -> None:
        new_h = int(hw) if (hw is not None and int(hw) > 0) else self._base_height
        new_w = int(hw) if (hw is not None and int(hw) > 0) else self._base_width
        if new_h != self.height or new_w != self.width:
            self.height = new_h
            self.width = new_w
            yy = torch.linspace(-1.0, 1.0, self.height, device=self.device, dtype=torch.float32)
            xx = torch.linspace(-1.0, 1.0, self.width, device=self.device, dtype=torch.float32)
            self._gy, self._gx = torch.meshgrid(yy, xx, indexing="ij")

    def get_target_size(self) -> int | None:
        return None if (self.height == self._base_height and self.width == self._base_width) else int(self.height)

    def flush_gpu_queue(self) -> int:
        return 0

    def state_dict(self) -> dict[str, Any]:
        """Serialize deterministic synthetic RNG + batch counter (`[GB-P1-8]`, `weights_only=True`-safe)."""
        return {
            "batch_idx": int(self._batch_idx),
            "gen": self._gen.get_state().to(device="cpu", dtype=torch.uint8, copy=True),
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> bool:
        """Restore synthetic RNG + batch counter on fork resume (`[GB-P1-8]`)."""
        if not isinstance(state, dict):
            return False
        if "batch_idx" in state and state["batch_idx"] is not None:
            self._batch_idx = int(state["batch_idx"])
        g_st = state.get("gen")
        if isinstance(g_st, torch.Tensor):
            self._gen.set_state(g_st.to(device="cpu", dtype=torch.uint8))
            return True
        return "batch_idx" in state

    def _next_batch_multi_obj(self) -> VOSBatch:
        b, t, h, w, k = self.batch_size, self.t_len, self.height, self.width, self.multi_obj_k
        dev = self.device
        cx0 = torch.empty((b, 1, k, 1, 1), device=dev).uniform_(-0.55, 0.55, generator=self._gen)
        cy0 = torch.empty((b, 1, k, 1, 1), device=dev).uniform_(-0.55, 0.55, generator=self._gen)
        vx = torch.empty((b, 1, k, 1, 1), device=dev).uniform_(-0.05, 0.05, generator=self._gen)
        vy = torch.empty((b, 1, k, 1, 1), device=dev).uniform_(-0.05, 0.05, generator=self._gen)
        rad = torch.empty((b, 1, k, 1, 1), device=dev).uniform_(0.10, 0.20, generator=self._gen)
        ts = torch.arange(t, device=dev, dtype=torch.float32).view(1, t, 1, 1, 1)
        cx = (cx0 + vx * ts).clamp(-0.8, 0.8)
        cy = (cy0 + vy * ts).clamp(-0.8, 0.8)
        dist_sq = (self._gx.view(1, 1, 1, h, w) - cx).square() + (self._gy.view(1, 1, 1, h, w) - cy).square()
        raw_k = (dist_sq <= rad.square()).to(torch.float32)  # (B, T, K, H, W)
        # Exclusive ownership (earlier objects occlude later ones) so per-pixel labels are well defined.
        excl = torch.cumsum(raw_k, dim=2) - raw_k
        masks_k = raw_k * (excl < 0.5).to(torch.float32)
        valid_obj = torch.ones((b, k), dtype=torch.bool, device=dev)
        if b > 1 and k > 1:
            valid_obj[1, k - 1] = False  # exercise padded-object path
        masks_k = masks_k * valid_obj.view(b, 1, k, 1, 1).to(torch.float32)

        bg = torch.randn((b, t, 3, h, w), device=dev, dtype=torch.float32, generator=self._gen) * 0.35
        fg_col = torch.empty((b, 1, k, 3, 1, 1), device=dev).uniform_(0.6, 1.4, generator=self._gen)
        fg = (fg_col * masks_k.unsqueeze(3)).sum(dim=2)  # (B, T, 3, H, W)
        any_fg = masks_k.sum(dim=2, keepdim=True).clamp(max=1.0)  # (B, T, 1, H, W)
        frames = (bg * (1.0 - any_fg) + fg).to(self.dtype)

        valid = torch.ones((b, t), dtype=torch.bool, device=dev)
        target0 = masks_k[:, :, 0:1]
        present = (target0.sum(dim=(2, 3, 4)) > 0.5) & valid
        present_k = (masks_k.sum(dim=(3, 4)) > 0.5) & valid.unsqueeze(-1) & valid_obj.unsqueeze(1)
        ignore = torch.zeros((b, t, 1, h, w), dtype=torch.bool, device=dev)
        weights = torch.ones((b,), dtype=torch.float32, device=dev)
        ds_ids = (self._batch_idx * b + torch.arange(b, device=dev, dtype=torch.int64)) % len(self.dataset_names)
        self._batch_idx += 1
        return VOSBatch(
            frames=frames,
            prompt_mask=target0[:, 0],
            target_masks=target0,
            valid_frame_mask=valid,
            present_mask=present,
            ignore_pixel_mask=ignore,
            sample_weights=weights,
            dataset_ids=ds_ids,
            is_pad=None,
            prompt_masks_k=masks_k[:, 0].contiguous(),
            target_masks_k=masks_k.contiguous(),
            valid_objects=valid_obj,
            present_masks_k=present_k,
        )

    def next_batch(self) -> VOSBatch:
        if self.multi_obj_k > 1:
            return self._next_batch_multi_obj()
        b, t, h, w = self.batch_size, self.t_len, self.height, self.width
        dev = self.device
        # Random moving object center + radius per clip
        cx0 = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.45, 0.45, generator=self._gen)
        cy0 = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.45, 0.45, generator=self._gen)
        vx = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.06, 0.06, generator=self._gen)
        vy = torch.empty((b, 1, 1, 1), device=dev).uniform_(-0.06, 0.06, generator=self._gen)
        rad = torch.empty((b, 1, 1, 1), device=dev).uniform_(0.14, 0.30, generator=self._gen)

        ts = torch.arange(t, device=dev, dtype=torch.float32).view(1, t, 1, 1)
        cx = (cx0 + vx * ts).clamp(-0.8, 0.8)
        cy = (cy0 + vy * ts).clamp(-0.8, 0.8)
        dist_sq = (self._gx.view(1, 1, h, w) - cx).square() + (self._gy.view(1, 1, h, w) - cy).square()
        masks = (dist_sq <= rad.square()).to(torch.float32).unsqueeze(2)  # (B, T, 1, H, W)

        # Render distinct RGB texture inside mask + noisy background
        bg = torch.randn((b, t, 3, h, w), device=dev, dtype=torch.float32, generator=self._gen) * 0.35
        fg_col = torch.empty((b, 1, 3, 1, 1), device=dev).uniform_(0.6, 1.4, generator=self._gen)
        frames = (bg * (1.0 - masks) + fg_col * masks).to(self.dtype)

        valid = torch.ones((b, t), dtype=torch.bool, device=dev)
        present = (masks.sum(dim=(2, 3, 4)) > 0.5) & valid
        ignore = torch.zeros((b, t, 1, h, w), dtype=torch.bool, device=dev)
        weights = torch.ones((b,), dtype=torch.float32, device=dev)
        ds_ids = (self._batch_idx * b + torch.arange(b, device=dev, dtype=torch.int64)) % len(self.dataset_names)
        self._batch_idx += 1
        return VOSBatch(
            frames=frames,
            prompt_mask=masks[:, 0],
            target_masks=masks,
            valid_frame_mask=valid,
            present_mask=present,
            ignore_pixel_mask=ignore,
            sample_weights=weights,
            dataset_ids=ds_ids,
            is_pad=None,
        )

    def close(self) -> None:
        pass


class SyntheticVOSValLoader:
    """Deterministic synthetic validation loader for smoke tests."""

    def __init__(
        self,
        num_batches: int,
        batch_size: int,
        t_len: int,
        height: int,
        width: int,
        device: torch.device | str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        seed: int = 12345,
    ) -> None:
        self.num_batches = max(1, int(num_batches))
        self.batch_size = int(batch_size)
        self.t_len = int(t_len)
        self.height = int(height)
        self.width = int(width)
        self.device = torch.device(device)
        self.dtype = dtype
        self.seed = int(seed)
        self.dataset_names = ["davis2017", "sav", "lvos_v2"]

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self) -> Iterator[VOSBatch]:
        gen = SyntheticVOSPrefetcher(
            self.batch_size,
            self.t_len,
            self.height,
            self.width,
            self.device,
            dtype=self.dtype,
            seed=self.seed,
            dataset_names=tuple(self.dataset_names),
        )
        for _ in range(self.num_batches):
            yield gen.next_batch()


# =============================================================================
# Validation Evaluation (DDP-Synced Raw & Multi-Decay EMA J, F, J&F)
# =============================================================================


def parse_occ_gate_sweep(spec: str) -> list[float]:
    """Parse comma-separated occlusion gate sweep thresholds, e.g. '0.35,0.45,0.50,0.55,0.65'."""
    out: list[float] = []
    for tok in str(spec or "").split(","):
        s = tok.strip()
        if not s:
            continue
        v = float(s)
        if 0.0 < v < 1.0 and v not in out:
            out.append(v)
    return out


def _enrich_corr_aux_bwd_warp(
    corr_aux_payload: list[dict[str, Any]] | dict[str, Any],
    target_masks: torch.Tensor,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Attach zero-HBM `p_bwd` via `triton_anchor_bwd_warp` when Flash `AllPairsAnchorCostVolumeV2` omitted `sim`."""
    try:
        from second_opt.vos.corr_kernels import triton_anchor_bwd_warp  # type: ignore[import-not-found]
    except Exception:
        return corr_aux_payload

    B, T = int(target_masks.shape[0]), int(target_masks.shape[1])
    h_in, w_in = int(target_masks.shape[-2]), int(target_masks.shape[-1])
    ds_cache: dict[tuple[int, int], torch.Tensor] = {}

    def _maybe_enrich(st: dict[str, Any]) -> dict[str, Any]:
        if (
            "p_bwd" in st
            or "sim" in st
            or st.get("q") is None
            or st.get("k") is None
            or st.get("logit_scale") is None
        ):
            return st
        hw = st.get("hw")
        if hw is None:
            return st
        q_t = st["q"]
        if int(q_t.shape[0]) != B or int(q_t.shape[1]) != T:
            raise ValueError(
                f"_enrich_corr_aux_bwd_warp batch/time mismatch: st['q'].shape={tuple(q_t.shape)} "
                f"vs target_masks.shape={tuple(target_masks.shape)} (expected B={B}, T={T})"
            )
        hp, wp = int(hw[0]), int(hw[1])
        key = (hp, wp)
        yt_ds = ds_cache.get(key)
        if yt_ds is None:
            yt_ds = F.interpolate(
                target_masks.reshape(B * T, 1, h_in, w_in).float(),
                size=(hp, wp),
                mode="area",
            ).view(B, T, hp * wp)
            ds_cache[key] = yt_ds
        enriched = dict(st)
        enriched["p_bwd"] = triton_anchor_bwd_warp(
            q_t, st["k"], yt_ds, st["logit_scale"], lse_col=st.get("lse_col")
        )
        return enriched

    if isinstance(corr_aux_payload, list):
        return [_maybe_enrich(x) if isinstance(x, dict) else x for x in corr_aux_payload]
    if isinstance(corr_aux_payload, dict):
        if any(k in corr_aux_payload for k in ("q", "sim", "p_fwd", "hw")):
            return _maybe_enrich(corr_aux_payload)
        return {k: (_maybe_enrich(v) if isinstance(v, dict) else v) for k, v in corr_aux_payload.items()}
    return corr_aux_payload


def _compute_corr_aux_loss_dispatch(
    corr_aux_list: list[dict[str, Any]],
    target_masks: torch.Tensor,
    valid_frame_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """R5-4 free-transpose bidirectional cost-volume aux loss (`A_{t->0} m0 ~ y_t` & `A_{0->t}^T y_t ~ m0`).

    Delegates to `second_opt.vos.metrics.compute_corr_aux_loss` when available, with an exact
    empty-safe, zero-D2H-sync PyTorch fallback.
    """
    from second_opt.vos import metrics as _vos_metrics

    # [AMP-P2-4] Keep bidirectional cost-volume aux loss (incl. fallback matmul) strictly in FP32
    # even when invoked inside an outer BF16 autocast context.
    with torch.amp.autocast(device_type=target_masks.device.type, enabled=False):
        # Visible mask on t >= 1 (gt_vis == 1 strictly; zero gradient on absent/padded frames!)
        B, T = target_masks.shape[0], target_masks.shape[1]
        gt_fg_sum = target_masks.float().sum(dim=(-3, -2, -1))  # (B, T)
        gt_vis = (gt_fg_sum > 0.5).float()
        if valid_frame_mask is not None:
            gt_vis = gt_vis * valid_frame_mask.float()
        gt_vis_prop = gt_vis.clone()
        gt_vis_prop[:, 0] = 0.0  # supervise t >= 1 propagation frames only

        fn = getattr(_vos_metrics, "compute_corr_aux_loss", None)
        if fn is not None:
            sig = inspect.signature(fn).parameters
            terms: list[torch.Tensor] = []
            for caux in corr_aux_list:
                kw: dict[str, Any] = {}
                if "valid_frame_mask" in sig:
                    kw["valid_frame_mask"] = valid_frame_mask
                terms.append(fn(caux, target_masks, gt_vis_prop, **kw))
            return torch.stack(terms).mean() if terms else target_masks.new_zeros((), dtype=torch.float32)

        # Exact fallback matching docs/gen5_recipe_spec.md §2 R5-4
        eps = 1e-5
        total = target_masks.new_zeros((), dtype=torch.float32)
        count = 0
        for caux in corr_aux_list:
            p_fwd = caux.get("p_fwd")
            if p_fwd is None:
                continue
            Hp, Wp = int(p_fwd.shape[-2]), int(p_fwd.shape[-1])
            N = Hp * Wp
            y_down = F.interpolate(
                target_masks.reshape(B * T, 1, target_masks.shape[-2], target_masks.shape[-1]).float(),
                size=(Hp, Wp),
                mode="area",
            ).view(B, T, Hp, Wp)
            m0_down = caux.get("m0_area")
            if m0_down is None:
                m0_down = y_down[:, 0]  # (B, Hp, Wp)

            vis_w = gt_vis_prop  # (B, T)
            vis_denom = vis_w.sum().clamp_min(1.0)
            any_vis = (vis_w.sum() > 0.5).float()

            # Forward warp loss: p_fwd ~ y_down
            pf = p_fwd.float().clamp(eps, 1.0 - eps)
            bce_f = -(y_down * torch.log(pf) + (1.0 - y_down) * torch.log(1.0 - pf)).mean(dim=(-2, -1))
            inter_f = (pf * y_down).sum(dim=(-2, -1))
            dice_f = 1.0 - (2.0 * inter_f + 1.0) / (pf.sum(dim=(-2, -1)) + y_down.sum(dim=(-2, -1)) + 1.0)
            l_fwd = ((bce_f + dice_f) * vis_w).sum() / vis_denom

            # Free-transpose backward warp loss: A_{0->t}^T y_t ~ m0_down
            a_rev = caux.get("a_rev")
            sim = caux.get("sim")
            if a_rev is None and sim is not None:
                a_rev = torch.softmax(sim.float(), dim=-2)
            if a_rev is not None:
                y_flat = y_down.reshape(B, T, N, 1)
                p_bwd = torch.matmul(a_rev.float().transpose(-1, -2), y_flat).view(B, T, Hp, Wp).clamp(eps, 1.0 - eps)
                m0_exp = m0_down.float().unsqueeze(1).expand(B, T, Hp, Wp)
                bce_b = -(m0_exp * torch.log(p_bwd) + (1.0 - m0_exp) * torch.log(1.0 - p_bwd)).mean(dim=(-2, -1))
                inter_b = (p_bwd * m0_exp).sum(dim=(-2, -1))
                dice_b = 1.0 - (2.0 * inter_b + 1.0) / (p_bwd.sum(dim=(-2, -1)) + m0_exp.sum(dim=(-2, -1)) + 1.0)
                l_bwd = ((bce_b + dice_b) * vis_w).sum() / vis_denom
                l_term = 0.5 * (l_fwd + l_bwd) * any_vis
            else:
                l_term = l_fwd * any_vis
            total = total + l_term
            count += 1
        return total / float(max(1, count))


def _parse_positive_float_list(spec: str) -> list[float]:
    raw = str(spec or "").strip()
    if not raw or raw.lower() in ("none", "off", "0"):
        return []
    out: list[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        v = float(tok)
        if v > 0.0 and v not in out:
            out.append(v)
    return out


def _compute_pointrend_loss_dispatch(
    point_logits: torch.Tensor,
    point_coords: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    gt_vis: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    point_valid: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Delegate to `second_opt.vos.metrics.compute_pointrend_loss` when available, else balanced Focal-BCE + Soft-Dice on gt_vis==1."""
    import second_opt.vos.metrics as _vos_metrics

    fn = getattr(_vos_metrics, "compute_pointrend_loss", None)
    if fn is not None:
        sig = inspect.signature(fn).parameters
        kw: dict[str, Any] = {}
        if "gt_vis" in sig and gt_vis is not None:
            kw["gt_vis"] = gt_vis
        if "valid_frame_mask" in sig:
            kw["valid_frame_mask"] = valid_frame_mask
        if "ignore_pixel_mask" in sig:
            kw["ignore_pixel_mask"] = ignore_pixel_mask
        if "point_valid" in sig and point_valid is not None:
            kw["point_valid"] = point_valid
        if "sample_weights" in sig:
            kw["sample_weights"] = sample_weights
        return fn(point_logits, point_coords, target_masks, **kw)

    B, T, K = point_logits.shape
    H, W = target_masks.shape[-2], target_masks.shape[-1]
    t0 = 1 if T > 1 else 0
    pl = point_logits[:, t0:].float()  # (B, Ts, K)
    pc = point_coords[:, t0:].float()  # (B, Ts, K, 2)
    tm = target_masks[:, t0:].float()  # (B, Ts, 1, H, W)
    if tm.ndim == 4:
        tm = tm.unsqueeze(2)
    Ts = pl.shape[1]
    grid = pc.reshape(B * Ts, K, 1, 2)
    with torch.no_grad():
        gt_pts = F.grid_sample(
            tm.reshape(B * Ts, 1, H, W), grid, mode="nearest", padding_mode="border", align_corners=False
        ).view(B, Ts, K)
        target_has_fg = (tm.sum(dim=(-3, -2, -1)) > 0.5).float()  # (B, Ts)

    pt_valid = torch.ones_like(pl)
    if ignore_pixel_mask is not None:
        with torch.no_grad():
            ign_t = ignore_pixel_mask[:, t0:].float()
            if ign_t.ndim == 4:
                ign_t = ign_t.unsqueeze(2)
            ign = F.grid_sample(
                ign_t.reshape(B * Ts, 1, H, W),
                grid,
                mode="nearest",
                padding_mode="zeros",
                align_corners=False,
            ).view(B, Ts, K)
            pt_valid = pt_valid * (ign < 0.5).float()
    if point_valid is not None:
        with torch.no_grad():
            pv = point_valid.to(device=pl.device, dtype=torch.float32)
            if pv.ndim == 4 and pv.shape[2] == 1:
                pv = pv.squeeze(2)
            pv_sub = pv[:, t0:] if pv.shape[1] == T else pv
            pt_valid = pt_valid * (pv_sub > 0.5).float()

    bce = F.binary_cross_entropy_with_logits(pl, gt_pts, reduction="none")
    fg_mask = (gt_pts > 0.5).float()
    with torch.no_grad():
        n_pos = (fg_mask * pt_valid).sum(dim=-1)
        n_neg = ((1.0 - fg_mask) * pt_valid).sum(dim=-1)
        has_pos = (n_pos > 0.0).float()
        pos_w = (n_neg / n_pos.clamp(min=1.0)).clamp(min=1.0, max=4.0)
        pos_w = torch.where(has_pos > 0.5, pos_w, torch.ones_like(pos_w)).unsqueeze(-1)
        pt_cls_w = torch.where(fg_mask > 0.5, pos_w, torch.ones_like(gt_pts)) * pt_valid
    pt_prob = torch.exp(-bce)
    focal_mod = (1.0 - pt_prob).clamp(min=0.0)
    frame_bce = (bce * focal_mod * pt_cls_w).sum(dim=-1) / pt_cls_w.sum(dim=-1).clamp_min(1.0)
    probs_pt = torch.sigmoid(pl) * pt_valid
    gt_v = fg_mask * pt_valid
    frame_dice = 1.0 - (2.0 * (probs_pt * gt_v).sum(dim=-1) + 1.0) / (probs_pt.sum(dim=-1) + gt_v.sum(dim=-1) + 1.0)
    frame_loss = 0.5 * frame_bce + 0.5 * frame_dice * has_pos

    fw = (pt_valid.sum(dim=-1) > 0.0).float() * target_has_fg
    if valid_frame_mask is not None:
        vf_sub = valid_frame_mask[:, t0:] if valid_frame_mask.shape[1] == T else valid_frame_mask
        fw = fw * vf_sub.float()
    if gt_vis is not None:
        gv_sub = gt_vis[:, t0:] if gt_vis.shape[1] == T else gt_vis
        fw = fw * gv_sub.float()
    if sample_weights is not None:
        fw = fw * sample_weights.float().view(B, 1)
    any_valid = (fw.sum() > 0.0).float()
    return (frame_loss * fw).sum() / fw.sum().clamp_min(1.0) * any_valid


def _parse_cpulist(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in str(spec or "").strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.extend(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.append(int(part))
    return cpus


def _select_numa_cpus_for_rank(
    local_rank: int,
    local_world_size: int,
    *,
    allowed_cpus: set[int] | None = None,
    gpu_cpulists: dict[int, list[int]] | None = None,
) -> list[int]:
    """Select disjoint PCIe-local NUMA CPUs for `local_rank` (`#670` F1, strictly non-privileged)."""
    if allowed_cpus is None:
        try:
            allowed_cpus = set(os.sched_getaffinity(0))
        except Exception:
            return []
    if not allowed_cpus or local_world_size <= 1:
        return sorted(allowed_cpus)

    if gpu_cpulists is None:
        gpu_cpulists = {}
        try:
            import subprocess

            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=index,pci.bus_id", "--format=csv,noheader"],
                text=True,
                timeout=3.0,
            )
            vis_env = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
            vis_ids = [int(x.strip()) for x in vis_env.split(",") if x.strip().isdigit()] if vis_env else None
            phys_map: dict[int, list[int]] = {}
            for line in out.strip().splitlines():
                parts = [x.strip() for x in line.split(",")]
                if len(parts) != 2:
                    continue
                g_idx, bus = int(parts[0]), parts[1].lower()
                if len(bus.split(":")[0]) == 8:
                    bus = bus[4:]
                cp_path = Path(f"/sys/bus/pci/devices/{bus}/local_cpulist")
                if cp_path.is_file():
                    phys_map[g_idx] = _parse_cpulist(cp_path.read_text())
            if vis_ids is not None:
                for lr_i, phys_i in enumerate(vis_ids):
                    if phys_i in phys_map:
                        gpu_cpulists[lr_i] = phys_map[phys_i]
            else:
                gpu_cpulists = phys_map
        except Exception:
            gpu_cpulists = {}

    my_node_cpus = [c for c in gpu_cpulists.get(int(local_rank), []) if c in allowed_cpus]
    if my_node_cpus:
        my_key = tuple(sorted(set(my_node_cpus)))
        peers = sorted(
            r
            for r in range(int(local_world_size))
            if tuple(sorted(set(c for c in gpu_cpulists.get(r, []) if c in allowed_cpus))) == my_key
        )
        if not peers or int(local_rank) not in peers:
            peers = [int(local_rank)]
        slot = peers.index(int(local_rank))
        n_peers = len(peers)
        # Split contiguous ranges cleanly (preserves HT sibling pairs on dual-socket Xeon!)
        sorted_c = list(my_key)
        # Group into contiguous blocks (e.g. [0..31], [128..159]) and take slice `slot/n_peers` from each block
        blocks: list[list[int]] = []
        for c in sorted_c:
            if not blocks or c != blocks[-1][-1] + 1:
                blocks.append([c])
            else:
                blocks[-1].append(c)
        chosen: list[int] = []
        for blk in blocks:
            chunk = max(1, len(blk) // n_peers)
            lo = slot * chunk
            hi = len(blk) if slot == n_peers - 1 else min(len(blk), (slot + 1) * chunk)
            chosen.extend(blk[lo:hi])
        if chosen:
            return sorted(set(chosen))

    # Uniform disjoint fallback across allowed_cpus
    all_sorted = sorted(allowed_cpus)
    chunk = max(1, len(all_sorted) // int(local_world_size))
    lo = int(local_rank) * chunk
    hi = len(all_sorted) if int(local_rank) == int(local_world_size) - 1 else min(len(all_sorted), (int(local_rank) + 1) * chunk)
    return all_sorted[lo:hi] or all_sorted


def _pin_rank_cpu_affinity(local_rank: int, local_world_size: int) -> list[int]:
    """Bind current rank process to its PCIe-local NUMA CPU slice (`#670` F1, non-privileged)."""
    if local_world_size <= 1 or not hasattr(os, "sched_setaffinity"):
        return []
    try:
        cpus = _select_numa_cpus_for_rank(local_rank, local_world_size)
        if cpus:
            os.sched_setaffinity(0, set(cpus))
        return cpus
    except Exception:
        return []


def _pin_main_thread_single_core(cpus: list[int]) -> int | None:
    """F1b (`#698`): Pin ONLY the Python main launch thread to 1 dedicated physical core (`cpus[0]`).

    Prevents Linux CFS migration to cold 800-2300 MHz sibling cores under `powersave` while
    leaving `cpus[1:]` for `AsyncVOSBatchPrefetcher`, `DistributedVOSLoader`, `OMP`, and NCCL threads!
    """
    if not cpus or len(cpus) < 2 or not hasattr(os, "sched_setaffinity"):
        return None
    try:
        import threading

        tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
        core = int(cpus[0])
        os.sched_setaffinity(tid, {core})
        return core
    except Exception:
        return None


def _pin_rank_threads_f1c(cpus: list[int], prefetcher: Any = None) -> dict[str, Any]:
    """Gen 9 A1 (`#808` §2): Post-Step-1 `.backward()` split-core pinning (`F1c`).

    Eliminates F1b's bug where `pt_autograd_*` inherited `main`'s 1-core mask after `backward()`:
      - `cpus[0]`: Python main launch thread
      - `cpus[1]`: C++ `pt_autograd_*` thread(s) discovered via `/proc/self/task/*/comm`
      - `cpus[2]` (if available, else `cpus[1]`): `prefetcher._thread`
    """
    info: dict[str, Any] = {"main": None, "autograd": None, "autograd_tids": [], "prefetch": None}
    if not cpus or len(cpus) < 2 or not hasattr(os, "sched_setaffinity"):
        return info
    import threading

    main_core = int(cpus[0])
    ag_core = int(cpus[1])
    pf_core = int(cpus[2]) if len(cpus) >= 3 else ag_core
    try:
        main_tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
        os.sched_setaffinity(main_tid, {main_core})
        info["main"] = main_core
    except Exception:
        main_tid = 0

    # Discover live PyTorch C++ autograd worker threads via /proc/self/task/*/comm
    ag_tids: list[int] = []
    task_root = Path("/proc/self/task")
    if task_root.is_dir():
        for entry in task_root.iterdir():
            if not entry.name.isdigit():
                continue
            tid_i = int(entry.name)
            if tid_i == main_tid:
                continue
            try:
                comm = (entry / "comm").read_text(encoding="utf-8", errors="ignore").strip().lower()
            except Exception:
                continue
            if "autograd" in comm:
                try:
                    os.sched_setaffinity(tid_i, {ag_core})
                    ag_tids.append(tid_i)
                except Exception:
                    pass
    if ag_tids:
        info["autograd"] = ag_core
        info["autograd_tids"] = ag_tids

    # Pin prefetcher worker thread to dedicated cpu2 when available
    pf_thr = getattr(prefetcher, "_thread", None) if prefetcher is not None else None
    pf_tid = getattr(pf_thr, "native_id", None) if pf_thr is not None else None
    if pf_tid is not None and int(pf_tid) != main_tid:
        try:
            os.sched_setaffinity(int(pf_tid), {pf_core})
            info["prefetch"] = pf_core
        except Exception:
            pass
    return info


def _clear_vos_q4_caches_safe(criterion: Any = None) -> int:
    """Safely clear Gen 9 Q4 VOS loss caches on ProgRes switches & before `_run_full_eval` (`#808` §4.1)."""
    cleared = 0
    if criterion is not None:
        for attr in ("clear_caches", "clear_cache", "reset_caches"):
            fn = getattr(criterion, attr, None)
            if callable(fn):
                try:
                    fn()
                    cleared += 1
                    break
                except Exception:
                    pass
    try:
        from second_opt.vos import loss_kernels_q4 as _lkq4  # type: ignore[import-not-found]

        for attr in ("clear_vos_q4_caches", "clear_caches"):
            fn = getattr(_lkq4, attr, None)
            if callable(fn):
                fn()
                cleared += 1
                break
    except Exception:
        pass
    return cleared


def _flush_optimizer_curvature(optimizer: Any) -> int:
    """Invoke `on_precision_switch()` / `request_refresh()` across all sub-optimizers cleanly."""
    flushed = 0
    visited: set[int] = set()
    stack: list[Any] = [optimizer]
    while stack:
        cur = stack.pop()
        if cur is None or id(cur) in visited:
            continue
        visited.add(id(cur))
        if hasattr(cur, "on_precision_switch") and callable(cur.on_precision_switch):
            cur.on_precision_switch()
            flushed += 1
        elif hasattr(cur, "request_refresh") and callable(cur.request_refresh):
            cur.request_refresh()
            flushed += 1
        for attr in ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt", "inner", "optimizer", "_optimizer"):
            sub = getattr(cur, attr, None)
            if sub is not None:
                stack.append(sub)
        subs = getattr(cur, "optimizers", None) or getattr(cur, "sub_optimizers", None)
        if isinstance(subs, (list, tuple)):
            stack.extend(subs)
    return flushed


def _scheduled_okls_rf(
    schedule: Sequence[tuple[float, int]],
    progress: float,
    cur_rf: int | None,
) -> int:
    """Gen 10B (`#967`): phase-annealed OKLS `refresh_freq` that is monotone NON-DECREASING.

    C2/C3 can raise `total_steps` mid-run, which moves `progress = (step-1)/total_steps` backwards;
    clamping to `max(scheduled, cur_rf)` makes `24 -> 32 -> 24 -> 32` bounces impossible.
    """
    target = int(schedule[0][1])
    for frac, val in schedule:
        if float(progress) >= float(frac):
            target = int(val)
    if cur_rf is not None:
        target = max(target, int(cur_rf))
    return target


# -----------------------------------------------------------------------------
# Gen 10B Fork-After-Rewind (`#979` item 4): `--save-fork-frac` / `--resume-from-fork`
# -----------------------------------------------------------------------------

_FORK_FORMAT_VERSION = 1
_FORK_CHILD_ATTRS: tuple[str, ...] = (
    "matrix_opt",
    "aux_opt",
    "post_aux_conv_opt",
    "attn_opt",
    "mlp_opt",
    "inner",
    "optimizer",
    "_optimizer",
)


def _iter_stateful_optimizer_leaves(optimizer: Any) -> list[tuple[str, Any]]:
    """Deterministic DFS over the optimizer tree returning `(path, torch.optim.Optimizer)` nodes.

    Composite wrappers (`HybridOptimizer`, `CompositeMatrixOptimizer`) are traversed but not saved
    themselves; every `torch.optim.Optimizer` node (incl. `aux_opt` with a `post_aux_conv_opt` child)
    is saved under a unique dotted path so per-rank ZeRO-1 shards round-trip exactly.
    """
    out: list[tuple[str, Any]] = []
    visited: set[int] = set()

    def _walk(node: Any, path: str) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        if isinstance(node, torch.optim.Optimizer):
            out.append((path or "root", node))
        for attr in _FORK_CHILD_ATTRS:
            child = getattr(node, attr, None)
            if child is not None and child is not node:
                _walk(child, f"{path}.{attr}" if path else attr)
        subs = getattr(node, "sub_optimizers", None)
        if not isinstance(subs, (list, tuple)):
            subs = getattr(node, "optimizers", None)
        if isinstance(subs, (list, tuple)):
            for i, child in enumerate(subs):
                _walk(child, f"{path}.sub{i}" if path else f"sub{i}")

    _walk(optimizer, "")
    return out


def _to_cpu_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", copy=True)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {k: _to_cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_tree(v) for v in obj)
    return obj


class _GMoEBufferShadow:
    """Shadows persistent GMoE controller buffers (`route_bias`) in lockstep with EMA/SWA/ShadowSoup (`#1182`)."""

    def __init__(self, ema: Any, gmoe_layers: Sequence[Any]) -> None:
        self._ema = ema
        self.buffers: list[torch.Tensor] = []
        for layer in gmoe_layers:
            for attr in ("route_bias", "b_bg", "c_fg"):
                buf = getattr(layer, attr, None)
                if isinstance(buf, torch.Tensor):
                    self.buffers.append(buf)
        ema_shadows = getattr(ema, "shadows", {}) or {}
        ema_swa_shadows = getattr(ema, "swa_shadows", {}) or {}
        self.shadows: dict[float, list[torch.Tensor]] = {
            float(k): [b.detach().float().clone() for b in self.buffers] for k in ema_shadows.keys()
        }
        self.swa_shadows: dict[str, list[torch.Tensor]] = {
            str(k): [b.detach().float().clone() for b in self.buffers] for k in ema_swa_shadows.keys()
        }
        cur_swa = getattr(ema, "swa_counts", {}) or {}
        self._last_swa_counts: dict[str, int] = {str(k): int(cur_swa.get(k, 0)) for k in self.swa_shadows.keys()}

    @torch.no_grad()
    def sync_step(self, step: int) -> None:
        """Apply the exact same EMA/SWA step weights to shadowed controller buffers (0-step lag after bias update)."""
        if not self.buffers:
            return
        ema = self._ema
        step_i = int(step)
        upd_every = max(1, int(getattr(ema, "update_every", 1)))
        if (step_i % upd_every) == 0 and self.shadows:
            is_power = isinstance(ema, (ShardedPowerModelEMA, PowerModelEMA))
            n_upd = int(getattr(ema, "num_updates", step_i))
            for k, sh_list in self.shadows.items():
                if hasattr(ema, "effective_decay"):
                    decay = float(ema.effective_decay(k, step_i if is_power else n_upd))
                    w = 1.0 - decay
                else:
                    w = 1.0 - float(k)
                if w >= 1.0 - 1e-12:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                elif w > 0.0:
                    for dst, src in zip(sh_list, self.buffers):
                        dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), w)

        cur_swa = getattr(ema, "swa_counts", None)
        if isinstance(cur_swa, dict) and self.swa_shadows:
            for k, sh_list in self.swa_shadows.items():
                c_now = int(cur_swa.get(k, 0))
                c_prev = int(self._last_swa_counts.get(k, 0))
                if c_now > c_prev:
                    self._last_swa_counts[k] = c_now
                    swa_w = 1.0 / float(c_now)
                    if swa_w >= 1.0 - 1e-12:
                        for dst, src in zip(sh_list, self.buffers):
                            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    else:
                        for dst, src in zip(sh_list, self.buffers):
                            dst.lerp_(src.to(device=dst.device, dtype=dst.dtype), swa_w)

    def resolve_shadow(self, key: float | str) -> list[torch.Tensor] | None:
        if isinstance(key, str):
            ks = key.strip()
            if ks in self.swa_shadows:
                return self.swa_shadows[ks]
            if ks.lower() in self.swa_shadows:
                return self.swa_shadows[ks.lower()]
            try:
                fk = float(ks)
            except ValueError:
                return None
        else:
            fk = float(key)
        if fk in self.shadows:
            return self.shadows[fk]
        for k_exist, val in self.shadows.items():
            if abs(float(k_exist) - fk) <= 1e-9:
                return val
        return None


def _attach_gmoe_buffer_shadow(ema: Any, gmoe_layers: Sequence[Any]) -> _GMoEBufferShadow | None:
    """Attach `_GMoEBufferShadow` onto `ema` and wrap `ema.swap_in` preserving exact signature (`#1182`)."""
    if ema is None or not gmoe_layers:
        return None
    shadow = _GMoEBufferShadow(ema, gmoe_layers)
    if not shadow.buffers:
        return None
    ema._gmoe_buf_shadow = shadow
    orig_swap_in = ema.swap_in

    @functools.wraps(orig_swap_in)
    @contextlib.contextmanager
    def _gmoe_swap_in(key: float | str, *a: Any, **kw: Any) -> Iterator[None]:
        sh_bufs = shadow.resolve_shadow(key)
        buf_backup = [b.detach().clone() for b in shadow.buffers] if sh_bufs is not None else None
        with orig_swap_in(key, *a, **kw):
            if sh_bufs is not None:
                with torch.no_grad():
                    for dst, src in zip(shadow.buffers, sh_bufs):
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
            try:
                yield
            finally:
                if buf_backup is not None:
                    with torch.no_grad():
                        for dst, src in zip(shadow.buffers, buf_backup):
                            dst.copy_(src)

    ema.swap_in = _gmoe_swap_in  # type: ignore[method-assign]
    return shadow


def _ema_fork_state(ema: Any) -> dict[str, Any] | None:
    """Capture this rank's (possibly ZeRO-sharded) EMA / SWA shadows + counters + GMoE controller buffers."""
    if ema is None:
        return None
    st: dict[str, Any] = {"class": type(ema).__name__}
    for name in ("shadows", "swa_shadows"):
        val = getattr(ema, name, None)
        if isinstance(val, dict):
            st[name] = {k: _to_cpu_tree(v) for k, v in val.items()}
    for name in ("swa_counts", "_swa_started"):
        val = getattr(ema, name, None)
        if isinstance(val, dict):
            st[name] = dict(val)
    for name in ("num_updates", "_num_updates", "_step", "step_count"):
        val = getattr(ema, name, None)
        if isinstance(val, (int, float)):
            st[name] = val
    buf_sh = getattr(ema, "_gmoe_buf_shadow", None)
    if buf_sh is not None and getattr(buf_sh, "buffers", None):
        st["gmoe_buf_shadows"] = {k: _to_cpu_tree(v) for k, v in buf_sh.shadows.items()}
        st["gmoe_buf_swa_shadows"] = {k: _to_cpu_tree(v) for k, v in buf_sh.swa_shadows.items()}
        st["gmoe_buf_last_swa_counts"] = dict(buf_sh._last_swa_counts)
    return st


def _copy_into_tree(dst: Any, src: Any, path: str) -> int:
    """In-place copy `src` into existing `dst` tensors (preserving Triton pointer plans). Returns #tensors."""
    if isinstance(dst, torch.Tensor):
        if not isinstance(src, torch.Tensor) or tuple(src.shape) != tuple(dst.shape):
            raise ValueError(f"fork EMA shape mismatch at {path}: {getattr(src, 'shape', None)} vs {tuple(dst.shape)}")
        with torch.no_grad():
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        return 1
    if isinstance(dst, dict):
        n = 0
        for k, v in dst.items():
            if k not in src:
                raise ValueError(f"fork EMA missing key {path}.{k}")
            n += _copy_into_tree(v, src[k], f"{path}.{k}")
        return n
    if isinstance(dst, (list, tuple)):
        if len(dst) != len(src):
            raise ValueError(f"fork EMA length mismatch at {path}: {len(src)} vs {len(dst)}")
        return sum(_copy_into_tree(d, s, f"{path}[{i}]") for i, (d, s) in enumerate(zip(dst, src)))
    return 0


def _load_ema_fork_state(ema: Any, st: dict[str, Any] | None) -> int:
    if ema is None or not st:
        return 0
    n = 0
    for name in ("shadows", "swa_shadows"):
        dst = getattr(ema, name, None)
        if isinstance(dst, dict) and name in st:
            n += _copy_into_tree(dst, st[name], name)
    for name in ("swa_counts", "_swa_started"):
        dst = getattr(ema, name, None)
        if isinstance(dst, dict) and name in st:
            dst.update(st[name])
    for name in ("num_updates", "_num_updates", "_step", "step_count"):
        if name in st and hasattr(ema, name):
            setattr(ema, name, st[name])
    buf_sh = getattr(ema, "_gmoe_buf_shadow", None)
    if buf_sh is not None and getattr(buf_sh, "buffers", None):
        if "gmoe_buf_shadows" not in st:
            raise ValueError("fork EMA state missing required 'gmoe_buf_shadows' for GMoE model")
        n += _copy_into_tree(buf_sh.shadows, st["gmoe_buf_shadows"], "gmoe_buf_shadows")
        if buf_sh.swa_shadows:
            if "gmoe_buf_swa_shadows" not in st:
                raise ValueError("fork EMA state missing required 'gmoe_buf_swa_shadows' for GMoE model")
            n += _copy_into_tree(buf_sh.swa_shadows, st["gmoe_buf_swa_shadows"], "gmoe_buf_swa_shadows")
        cur_swa = getattr(ema, "swa_counts", {}) or {}
        buf_sh._last_swa_counts = {str(k): int(cur_swa.get(k, 0)) for k in buf_sh.swa_shadows.keys()}
    return n


_ZCLIP_FORK_ATTRS: tuple[str, ...] = ("_step", "_step_buf", "_mu", "_var")


def _zclip_fork_state(zclip: Any) -> dict[str, Any] | None:
    if zclip is None:
        return None
    st: dict[str, Any] = {}
    for name in _ZCLIP_FORK_ATTRS:
        val = getattr(zclip, name, None)
        if isinstance(val, torch.Tensor):
            st[name] = val.detach().to("cpu", copy=True)
        elif isinstance(val, (int, float)):
            st[name] = val
    return st


def _load_zclip_fork_state(zclip: Any, st: dict[str, Any] | None) -> None:
    if zclip is None or not st:
        return
    for name, val in st.items():
        cur = getattr(zclip, name, None)
        if isinstance(cur, torch.Tensor) and isinstance(val, torch.Tensor):
            with torch.no_grad():
                cur.copy_(val.to(device=cur.device, dtype=cur.dtype))
        elif isinstance(val, (int, float)) and hasattr(zclip, name):
            setattr(zclip, name, type(cur)(val) if isinstance(cur, (int, float)) else val)


def _optimizer_fork_state(optimizer: Any) -> dict[str, Any]:
    leaves: dict[str, Any] = {}
    for path, leaf in _iter_stateful_optimizer_leaves(optimizer):
        try:
            leaves[path] = _to_cpu_tree(leaf.state_dict())
        except Exception as exc:  # pragma: no cover - defensive (e.g. exotic custom optimizers)
            leaves[path] = {"__fork_error__": repr(exc)}
    return leaves


def _refresh_optimizer_param_groups(optimizer: Any) -> None:
    """Bottom-up refresh of composite optimizer wrapper `param_groups` so `set_lr_scale` hits live leaf dicts (`CARBON P0-1`)."""
    visited: set[int] = set()

    def _walk(node: Any) -> None:
        if node is None or id(node) in visited:
            return
        visited.add(id(node))
        children: list[Any] = []
        for attr in _FORK_CHILD_ATTRS:
            child = getattr(node, attr, None)
            if child is not None and child is not node:
                children.append(child)
        subs = getattr(node, "sub_optimizers", None)
        if not isinstance(subs, (list, tuple)):
            subs = getattr(node, "optimizers", None)
        if isinstance(subs, (list, tuple)):
            for child in subs:
                if child is not None and child is not node:
                    children.append(child)
        for child in children:
            _walk(child)
        ref_fn = getattr(node, "_refresh_param_groups", None)
        if callable(ref_fn):
            ref_fn()
            return
        if (not isinstance(node, torch.optim.Optimizer)) and hasattr(node, "param_groups"):
            rebuilt: list[dict[str, Any]] = []
            seen_ids: set[int] = set()
            if isinstance(subs, (list, tuple)) and subs:
                sources: list[Any] = list(subs)
            else:
                sources = [
                    getattr(node, a, None)
                    for a in ("matrix_opt", "aux_opt", "attn_opt", "mlp_opt", "inner", "optimizer", "_optimizer")
                ]
            for src in sources:
                if src is None:
                    continue
                for g in getattr(src, "param_groups", ()):
                    if id(g) not in seen_ids:
                        seen_ids.add(id(g))
                        rebuilt.append(g)
            if rebuilt:
                node.param_groups[:] = rebuilt

    _walk(optimizer)


def _load_optimizer_fork_state(optimizer: Any, leaves: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Load per-leaf optimizer state; keeps the branch's CLI hyperparameters (`lr`, `base_lr`, `wd`, ...).

    Preserves each leaf's `param_groups` dict identity in-place AND refreshes composite wrapper
    `param_groups` so `set_lr_scale(optimizer, scale)` always mutates the exact dicts read by
    every leaf `.step()` (`CARBON P0-1`).

    Returns `(loaded_paths, fresh_paths)`; leaves that fail to load keep fresh state (a curvature flush),
    which is always safe because OKLS/Muon rebuild plans from step 0.
    """
    loaded: list[str] = []
    fresh: list[str] = []
    for path, leaf in _iter_stateful_optimizer_leaves(optimizer):
        sd = leaves.get(path)
        if not isinstance(sd, dict) or "__fork_error__" in sd or "state" not in sd:
            fresh.append(path)
            continue
        orig_groups = list(leaf.param_groups)
        hp_before = [{k: v for k, v in g.items() if k != "params"} for g in orig_groups]
        try:
            leaf.load_state_dict(sd)
        except Exception as exc:
            warnings.warn(f"[fork] optimizer leaf {path!r} kept fresh state ({exc!r})", RuntimeWarning, stacklevel=2)
            fresh.append(path)
            continue
        if len(orig_groups) == len(leaf.param_groups):
            rebound: list[dict[str, Any]] = []
            for orig_g, new_g, hp in zip(orig_groups, leaf.param_groups, hp_before):
                if orig_g is not new_g:
                    orig_g.clear()
                    orig_g.update(new_g)
                orig_g.update(hp)
                rebound.append(orig_g)
            leaf.param_groups[:] = rebound
        loaded.append(path)
    _refresh_optimizer_param_groups(optimizer)
    return loaded, fresh


def _rng_fork_state(
    device: torch.device,
    *,
    extra_generators: dict[str, torch.Generator] | None = None,
) -> dict[str, Any]:
    """Capture `weights_only=True`-safe Python, NumPy, Torch CPU/CUDA, and extra Generator RNG states (`ASTRA P1-6`)."""
    np_st = np.random.get_state()
    st: dict[str, Any] = {
        "py": random.getstate(),
        "np": (
            str(np_st[0]),
            [int(x) for x in np_st[1].tolist()],
            int(np_st[2]),
            int(np_st[3]),
            float(np_st[4]),
        ),
        "torch_cpu": torch.get_rng_state().to(device="cpu", dtype=torch.uint8, copy=True),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        st["torch_cuda"] = torch.cuda.get_rng_state(device).to(device="cpu", dtype=torch.uint8, copy=True)
    if extra_generators:
        st["generators"] = {
            k: g.get_state().to(device="cpu", dtype=torch.uint8, copy=True)
            for k, g in extra_generators.items()
            if g is not None
        }
    return st


def _load_rng_fork_state(
    st: dict[str, Any] | None,
    device: torch.device,
    *,
    extra_generators: dict[str, torch.Generator] | None = None,
) -> bool:
    """Restore rank-local Python, NumPy, Torch CPU/CUDA, and extra Generator RNG states (`ASTRA P1-6`)."""
    if not isinstance(st, dict) or not st:
        return False
    py_st = st.get("py")
    if py_st is not None:
        if isinstance(py_st, list):
            py_st = (int(py_st[0]), tuple(int(x) for x in py_st[1]), py_st[2])
        random.setstate(py_st)
    np_st = st.get("np")
    if np_st is not None and len(np_st) == 5:
        arr = np.asarray(np_st[1], dtype=np.uint32)
        np.random.set_state((str(np_st[0]), arr, int(np_st[2]), int(np_st[3]), float(np_st[4])))
    t_cpu = st.get("torch_cpu")
    if isinstance(t_cpu, torch.Tensor):
        torch.set_rng_state(t_cpu.to(device="cpu", dtype=torch.uint8))
    t_cuda = st.get("torch_cuda")
    if isinstance(t_cuda, torch.Tensor) and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(t_cuda.to(device="cpu", dtype=torch.uint8), device=device)
    gens_st = st.get("generators")
    if isinstance(gens_st, dict) and extra_generators:
        for k, g_st in gens_st.items():
            g_obj = extra_generators.get(k)
            if g_obj is not None and isinstance(g_st, torch.Tensor):
                g_obj.set_state(g_st.to(device="cpu", dtype=torch.uint8))
    return True


def _s15_fork_state(raw_model: nn.Module) -> Any | None:
    """Export S15 FP8 SDPA delayed-amax scaling history via `getattr`-safe hook (`ASTRA P1-5/P1-6`)."""
    try:
        from second_opt.vos import attention_3d as _a3d_mod
    except Exception:
        return None
    fn = getattr(_a3d_mod, "export_s15_state", None)
    if not callable(fn):
        return None
    try:
        try:
            m_unwrapped: nn.Module = unwrap_vos_model(raw_model)
        except TypeError:
            m_unwrapped = raw_model
        return _to_cpu_tree(fn(m_unwrapped))
    except Exception as exc:
        warnings.warn(f"[fork] export_s15_state failed ({exc!r})", RuntimeWarning, stacklevel=2)
        return None


def _load_s15_fork_state(raw_model: nn.Module, state: Any) -> bool:
    """Restore S15 FP8 SDPA delayed-amax scaling history via `getattr`-safe hook (`ASTRA P1-5/P1-6`)."""
    if state is None:
        return False
    try:
        from second_opt.vos import attention_3d as _a3d_mod
    except Exception:
        return False
    fn = getattr(_a3d_mod, "restore_s15_state", None)
    if not callable(fn):
        return False
    try:
        try:
            m_unwrapped: nn.Module = unwrap_vos_model(raw_model)
        except TypeError:
            m_unwrapped = raw_model
        fn(m_unwrapped, state)
        return True
    except Exception as exc:
        warnings.warn(f"[fork] restore_s15_state failed ({exc!r})", RuntimeWarning, stacklevel=2)
        return False


def _canonical_fork_module_name(name: str) -> str:
    """Strip `_orig_mod` and leading DDP `module.` wrappers for stable fork state keys."""
    parts = [p for p in str(name).split(".") if p and p != "_orig_mod"]
    if parts and parts[0] == "module":
        parts = parts[1:]
    return ".".join(parts)


def _nvfp4_fork_state(raw_model: nn.Module) -> dict[str, Any] | None:
    """Export NVFP4 delayed-amax rings, seeded bitmasks, and SR step counter (`[GB-P1-8]`, `weights_only=True`-safe)."""
    try:
        from second_opt.vos import nvfp4_mlp as _nv  # type: ignore[import-not-found]
    except Exception:
        return None
    try:
        m_unwrapped: nn.Module = unwrap_vos_model(raw_model)
    except TypeError:
        m_unwrapped = raw_model
    rings: dict[str, dict[str, Any]] = {}
    seen_ids: set[int] = set()
    first_dev: torch.device | None = None
    for name, mod in m_unwrapped.named_modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        canon = _canonical_fork_module_name(name)
        for attr in ("_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring"):
            ring = getattr(orig, attr, None)
            if isinstance(ring, torch.Tensor) and id(ring) not in seen_ids:
                seen_ids.add(id(ring))
                if first_dev is None:
                    first_dev = ring.device
                rk = _nv._ring_key(ring)
                seeded_mask = int(_nv._RING_SEEDED_MASK.get(rk, 0))
                key = f"{canon}.{attr}" if canon else attr
                rings[key] = {
                    "tensor": ring.detach().to(device="cpu", copy=True),
                    "seeded_mask": seeded_mask,
                }
    if not rings:
        return None
    gpu_sr_seed: torch.Tensor | None = None
    if first_dev is not None and first_dev.type == "cuda":
        dev_idx = 0 if first_dev.index is None else int(first_dev.index)
        buf = getattr(_nv, "_GPU_SR_SEED_BUFS", {}).get(dev_idx)
        if isinstance(buf, torch.Tensor):
            gpu_sr_seed = buf.detach().to(device="cpu", copy=True)
    return {
        "sr_step_counter": int(getattr(_nv, "_SR_STEP_COUNTER", 1337)),
        "gpu_sr_seed": gpu_sr_seed,
        "rings": rings,
    }


def _load_nvfp4_fork_state(raw_model: nn.Module, state: Any) -> bool:
    """Restore NVFP4 delayed-amax rings, seeded bitmasks, and SR step counter (`[GB-P1-8]`)."""
    if not isinstance(state, dict):
        return False
    try:
        from second_opt.vos import nvfp4_mlp as _nv  # type: ignore[import-not-found]
    except Exception:
        return False
    if "sr_step_counter" in state and state["sr_step_counter"] is not None:
        _nv._SR_STEP_COUNTER = int(state["sr_step_counter"])
    try:
        m_unwrapped: nn.Module = unwrap_vos_model(raw_model)
    except TypeError:
        m_unwrapped = raw_model
    rings_in = state.get("rings")
    if not isinstance(rings_in, dict) or not rings_in:
        return False
    n_loaded = 0
    first_dev: torch.device | None = None
    seen_ids: set[int] = set()
    for name, mod in m_unwrapped.named_modules():
        orig = mod
        while hasattr(orig, "_orig_mod"):
            orig = getattr(orig, "_orig_mod")
        canon = _canonical_fork_module_name(name)
        for attr in ("_nvfp4_amax_ring", "_nvfp4_qkv_amax_ring"):
            ring = getattr(orig, attr, None)
            if not isinstance(ring, torch.Tensor) or id(ring) in seen_ids:
                continue
            key = f"{canon}.{attr}" if canon else attr
            entry = rings_in.get(key)
            if not isinstance(entry, dict):
                continue
            t = entry.get("tensor")
            if not isinstance(t, torch.Tensor):
                continue
            seen_ids.add(id(ring))
            if first_dev is None:
                first_dev = ring.device
            with torch.no_grad():
                ring.copy_(t.to(device=ring.device, dtype=ring.dtype))
            mask = int(entry.get("seeded_mask", 0))
            if mask != 0:
                _nv.mark_nvfp4_amax_ring_seeded(ring, mask)
            else:
                rk = _nv._ring_key(ring)
                _nv._RING_SEEDED_MASK.pop(rk, None)
                ck_map = getattr(_nv, "_RING_CKPT_REPLAY", None)
                if isinstance(ck_map, dict):
                    for k_rm in [k for k in ck_map if k[0] == rk]:
                        ck_map.pop(k_rm, None)
            n_loaded += 1
    gpu_sr_seed = state.get("gpu_sr_seed")
    if (
        isinstance(gpu_sr_seed, torch.Tensor)
        and first_dev is not None
        and first_dev.type == "cuda"
        and callable(getattr(_nv, "_get_gpu_sr_seed_buf", None))
    ):
        with torch.no_grad():
            buf = _nv._get_gpu_sr_seed_buf(first_dev)
            buf.copy_(gpu_sr_seed.to(device=buf.device, dtype=buf.dtype))
    return n_loaded > 0


def _resolve_fork_dir(path_str: str) -> Path:
    p = Path(path_str).expanduser()
    if p.is_file():
        p = p.parent
    if not (p / "model.pt").is_file():
        raise FileNotFoundError(f"--resume-from-fork: no model.pt under {p}")
    return p


def _remap_fork_stage_ends(
    saved_ends: Sequence[int] | None,
    prog_stages_3d: Sequence[tuple[int, int, float]],
    fork_step: int,
    total_steps: int,
    *,
    saved_stages_3d: Sequence[Sequence[Any]] | None = None,
) -> list[int]:
    """Reuse saved pinned stage ends only when stage count & specs match, else re-derive from fracs (`ASTRA P2-9`)."""
    n = len(prog_stages_3d)
    specs_match = True
    if saved_stages_3d is not None:
        if len(saved_stages_3d) != n:
            specs_match = False
        else:
            for s_old, (hw_n, t_n, cum_n) in zip(saved_stages_3d, prog_stages_3d):
                if len(s_old) < 3:
                    specs_match = False
                    break
                if (
                    int(s_old[0]) != int(hw_n)
                    or int(s_old[1]) != int(t_n)
                    or abs(float(s_old[2]) - float(cum_n)) > 1e-4
                ):
                    specs_match = False
                    break
    if saved_ends is not None and len(saved_ends) == n and specs_match:
        ends = [int(e) for e in saved_ends]
    else:
        ends = [int(round(float(total_steps) * float(cum))) for _, _, cum in prog_stages_3d]
    ends[-1] = int(total_steps)
    for i in range(n - 2, -1, -1):
        ends[i] = min(ends[i], ends[i + 1] - 1)
    for i in range(1, n):
        ends[i] = max(ends[i], ends[i - 1] + 1)
    _ = fork_step
    return ends


def _align_k1_bt1_tensor(t: torch.Tensor, bsz: int, t_len: int) -> torch.Tensor:
    """Align `[B, T, 1]`, `[B, 1, T]`, or `[B, T]` cleanly to `[B, T, 1]`."""
    if t.ndim == 2 and tuple(t.shape) == (bsz, t_len):
        return t.unsqueeze(-1)
    if t.ndim == 3:
        if tuple(t.shape) == (bsz, t_len, 1):
            return t
        if tuple(t.shape) == (bsz, 1, t_len):
            return t.transpose(1, 2)
    raise ValueError(
        f"Expected K=1 quality tensor of shape ({bsz}, {t_len}, 1), ({bsz}, 1, {t_len}), or ({bsz}, {t_len}), "
        f"got {tuple(t.shape)}"
    )


def _compute_k1_mem_quality_loss(
    mask_logits: torch.Tensor,
    target_masks: torch.Tensor,
    *,
    pred_iou: torch.Tensor | None = None,
    pred_occ: torch.Tensor | None = None,
    valid_frame_mask: torch.Tensor | None = None,
    ignore_pixel_mask: torch.Tensor | None = None,
    sample_weights: torch.Tensor | None = None,
    iou_weight: float = 0.20,
    occ_weight: float = 0.25,
    occ_focal_gamma: float = 1.5,
    occ_brier_weight: float = 0.25,
) -> torch.Tensor:
    """Standalone K=1 Term-4 `MemQualityHead` loss matching `VOSMultiObjLossQ4` (`CARBON P1-1 / ASTRA P1-3`).

    Computes with 0 host syncs:
      - `iou_weight * SmoothL1(pred_iou, detached_iou_gt, beta=0.1)` on valid visible propagation frames
        (respecting `ignore_pixel_mask` & `sample_weights`).
      - `occ_weight * (FocalBCE(gamma=1.5) + occ_brier_weight * Brier)` on valid propagation frames.
    """
    logits_5d = mask_logits.unsqueeze(2) if mask_logits.ndim == 4 else mask_logits
    targets_5d = target_masks.unsqueeze(2) if target_masks.ndim == 4 else target_masks
    B, T, K, H, W = targets_5d.shape
    if K != 1 or int(logits_5d.shape[2]) != 1:
        raise ValueError(
            f"_compute_k1_mem_quality_loss expects K=1 tensors, got logits={tuple(logits_5d.shape)}, "
            f"targets={tuple(targets_5d.shape)}"
        )
    dev = logits_5d.device
    total = logits_5d.reshape(-1)[:1].sum().float() * 0.0
    want_iou = (pred_iou is not None) and (float(iou_weight) > 0.0)
    want_occ = (pred_occ is not None) and (float(occ_weight) > 0.0)
    if not (want_iou or want_occ):
        if pred_iou is not None:
            total = total + 0.0 * pred_iou.float().sum()
        if pred_occ is not None:
            total = total + 0.0 * pred_occ.float().sum()
        return total

    with torch.no_grad():
        l_det = logits_5d.detach().float()
        if l_det.shape[-2:] != (H, W):
            l_det = F.interpolate(
                l_det.reshape(B * T, 1, l_det.shape[-2], l_det.shape[-1]),
                size=(H, W),
                mode="bilinear",
                align_corners=False,
            ).reshape(B, T, 1, H, W)
        y_f = targets_5d.detach().float()
        if ignore_pixel_mask is not None:
            ign_5d = ignore_pixel_mask.unsqueeze(2) if ignore_pixel_mask.ndim == 4 else ignore_pixel_mask
            if ign_5d.shape[-2:] != (H, W):
                ign_5d = F.interpolate(
                    ign_5d.detach().float().reshape(B * T, 1, ign_5d.shape[-2], ign_5d.shape[-1]),
                    size=(H, W),
                    mode="nearest",
                ).reshape(B, T, 1, H, W)
            is_valid_pix = ign_5d.to(device=dev) <= 0.5
        else:
            is_valid_pix = None

        pred_pos = l_det > 0.0
        gt_pos = y_f > 0.5
        if is_valid_pix is not None:
            pred_pos = pred_pos & is_valid_pix
            gt_pos = gt_pos & is_valid_pix
        inter = (pred_pos & gt_pos).float().sum(dim=(-2, -1))  # [B, T, 1]
        union = (pred_pos | gt_pos).float().sum(dim=(-2, -1))  # [B, T, 1]
        gt_area = gt_pos.float().sum(dim=(-2, -1))             # [B, T, 1]
        iou_gt = inter / (union + 1e-4)                        # [B, T, 1]
        gt_vis = gt_area > 0.5                                 # [B, T, 1] bool

        vf_bt = (
            torch.ones((B, T), dtype=torch.float32, device=dev)
            if valid_frame_mask is None
            else valid_frame_mask.to(device=dev, dtype=torch.float32).reshape(B, T)
        )
        sw_b = (
            torch.ones((B,), dtype=torch.float32, device=dev)
            if sample_weights is None
            else sample_weights.to(device=dev, dtype=torch.float32).reshape(B)
        )
        t_start = 1 if T > 1 else 0
        base_w = (vf_bt[:, t_start:, None] > 0.5).float() * sw_b[:, None, None]  # [B, T_eval, 1]

    if want_iou:
        assert pred_iou is not None
        piou = _align_k1_bt1_tensor(pred_iou, B, T).float()[:, t_start:, :]
        vis_w = base_w * gt_vis[:, t_start:, :].float()
        iou_elem = F.smooth_l1_loss(piou, iou_gt[:, t_start:, :], beta=0.1, reduction="none")
        loss_iou = (iou_elem * vis_w).sum() / vis_w.sum().clamp_min(1e-6)
        total = total + float(iou_weight) * loss_iou
    elif pred_iou is not None:
        total = total + 0.0 * pred_iou.float().sum()

    if want_occ:
        assert pred_occ is not None
        pocc = _align_k1_bt1_tensor(pred_occ, B, T).float()[:, t_start:, :]
        y_occ = gt_vis[:, t_start:, :].float()
        bce_o = F.binary_cross_entropy_with_logits(pocc, y_occ, reduction="none")
        p_o = torch.sigmoid(pocc)
        pt_o = torch.where(y_occ > 0.5, p_o, 1.0 - p_o)
        focal_o = ((1.0 - pt_o).clamp_min(0.0) ** float(occ_focal_gamma)) * bce_o
        brier_o = (p_o - y_occ).square()
        occ_elem = focal_o + float(occ_brier_weight) * brier_o
        loss_occ = (occ_elem * base_w).sum() / base_w.sum().clamp_min(1e-6)
        total = total + float(occ_weight) * loss_occ
    elif pred_occ is not None:
        total = total + 0.0 * pred_occ.float().sum()

    return total


def _build_t16_prefetcher_kwargs(
    args: argparse.Namespace,
    *,
    t16_pf_sig: Any,
    input_dtype: torch.dtype,
    t16_occ_aug_prob: float,
    worker_cpus: Any,
    use_distractor_loss: bool,
    b1_paste_to_distractor_eff: bool,
    b1_skip_datasets_tuple: tuple[str, ...],
    base_b1_longstride: float,
    base_b1_occ: float,
    base_b1_dist_paste: float,
    base_b1_mo_paste: float,
    base_zoom_out_mean_pad: bool,
    base_scale_jitter_range: tuple[float, float],
    temporal_stride_mode_arg: str,
    gpu_aug_backend_eff: str,
    multi_obj_k: int,
    target_hw: int | None = None,
) -> dict[str, Any]:
    """Construct native `T=16` `AsyncVOSBatchPrefetcher` kwargs mirroring primary augs + explicit T=16 overrides (`ASTRA P2-5`)."""
    t16_pf_kw: dict[str, Any] = {
        "dtype": input_dtype,
        "training": True,
        "augment": bool(args.augment),
        "n_slots": 8,
        "gpu_queue_depth": 2,
        "occ_aug_prob": float(t16_occ_aug_prob),
    }
    if target_hw is not None and "target_hw" in t16_pf_sig:
        t16_pf_kw["target_hw"] = int(target_hw)
    if worker_cpus is not None and "worker_cpus" in t16_pf_sig:
        t16_pf_kw["worker_cpus"] = worker_cpus
    if (use_distractor_loss or b1_paste_to_distractor_eff) and "load_distractors" in t16_pf_sig:
        t16_pf_kw["load_distractors"] = True
    if "gpu_aug_backend" in t16_pf_sig:
        t16_pf_kw["gpu_aug_backend"] = gpu_aug_backend_eff
    if "multi_obj_k" in t16_pf_sig:
        t16_pf_kw["multi_obj_k"] = multi_obj_k
    if getattr(args, "compile_gpu_aug", None) is not None and "compile_gpu_aug" in t16_pf_sig:
        t16_pf_kw["compile_gpu_aug"] = bool(args.compile_gpu_aug)
    if base_b1_mo_paste > 0.0 and "b1_mo_paste_prob" in t16_pf_sig:
        t16_pf_kw["b1_mo_paste_prob"] = base_b1_mo_paste
    if b1_skip_datasets_tuple and "b1_skip_datasets" in t16_pf_sig:
        t16_pf_kw["b1_skip_datasets"] = b1_skip_datasets_tuple

    aug_extra: dict[str, Any] = {
        "prompt_jitter_prob": float(getattr(args, "prompt_jitter_prob", 0.0)),
        "prompt_jitter_radius": int(getattr(args, "prompt_jitter_radius", 2)),
        # ASTRA P2-16: native T=16 prefetcher is strictly forward-only (never default to temporal_reverse_prob=0.25!).
        "temporal_reverse_prob": 0.0,
    }
    if bool(getattr(args, "occ_aug_v2", False)):
        aug_extra["occ_aug_v2"] = True
    occ_max_f = int(getattr(args, "occ_max_frames", 3))
    if occ_max_f != 3 or bool(getattr(args, "occ_aug_v2", False)):
        aug_extra["occ_max_frames"] = occ_max_f
    for flag_name in (
        "copy_paste_prob",
        "hard_distractor_prob",
        "frame_photo_drift_prob",
        "frame_blur_prob",
        "tiny_zoom_prob",
        "anchor_swap_prob",
        "temporal_stride_prob",
        "prompt_part_drop_prob",
        "tiny_zoom_in_prob",
        "scale_jitter_prob",
        "occluder_sweep_prob",
        "camera_affine_prob",
    ):
        val = float(getattr(args, flag_name, 0.0))
        if val > 0.0:
            aug_extra[flag_name] = val
    if bool(getattr(args, "aug_downscale_aa", False)):
        aug_extra["aug_downscale_aa"] = True
    if float(getattr(args, "scale_jitter_prob", 0.0)) > 0.0:
        aug_extra["scale_jitter_range"] = base_scale_jitter_range
    if base_zoom_out_mean_pad:
        aug_extra["zoom_out_mean_pad"] = True
    if base_b1_longstride > 0.0:
        aug_extra["b1_longstride_prob"] = base_b1_longstride
        aug_extra["b1_occ_prob"] = base_b1_occ
        aug_extra["b1_dist_paste_prob"] = base_b1_dist_paste
    if b1_paste_to_distractor_eff:
        aug_extra["b1_paste_to_distractor"] = True
    aniso_ar_val = float(getattr(args, "aspect_ratio_jitter", 0.0))
    if aniso_ar_val > 0.0:
        if "aniso_ar_prob" in t16_pf_sig:
            aug_extra["aniso_ar_prob"] = aniso_ar_val
        else:
            aug_extra["aspect_ratio_jitter"] = aniso_ar_val
    anc_mono = getattr(args, "anchor_swap_monotonic", None)
    if anc_mono is not None:
        aug_extra["anchor_swap_monotonic"] = bool(anc_mono)
    if float(getattr(args, "temporal_stride_prob", 0.0)) > 0.0:
        aug_extra["temporal_stride_mode"] = temporal_stride_mode_arg
        if bool(getattr(args, "temporal_stride_v2", False)) and temporal_stride_mode_arg == "legacy_v2":
            aug_extra["temporal_stride_v2"] = True

    rem_aug: dict[str, Any] = {}
    for k, v in aug_extra.items():
        if k in t16_pf_sig:
            t16_pf_kw[k] = v
        else:
            rem_aug[k] = v
    if rem_aug and "aug_kwargs" in t16_pf_sig:
        t16_pf_kw["aug_kwargs"] = rem_aug
    return t16_pf_kw


def _reset_nvfp4_amax_rings_safe(raw_model: nn.Module) -> int:
    """Safely reset Wave-6A/S14 NVFP4 delayed-amax history rings on ProgRes/horizon switches (`#731` P1-1, `#769` P0-4)."""
    n_reset = 0
    try:
        from second_opt.vos import nvfp4_mlp as _nvfp4_mod  # type: ignore[import-not-found]

        fn = getattr(_nvfp4_mod, "reset_nvfp4_amax_rings", None)
        if callable(fn):
            n_reset += int(fn(raw_model) or 0)
    except Exception:
        pass
    return n_reset


def _reset_s15_amax_rings_safe(raw_model: nn.Module) -> int:
    """Safely reset S15 FP8 SDPA delayed-amax history rings on ProgRes/horizon/mbs switches (`[GB-P2-9]`)."""
    n_reset = 0
    try:
        from second_opt.vos import attention_3d as _a3d_mod  # type: ignore[import-not-found]

        fn = getattr(_a3d_mod, "reset_s15_amax_rings", None)
        if callable(fn):
            try:
                m_unwrapped: nn.Module = unwrap_vos_model(raw_model)
            except TypeError:
                m_unwrapped = raw_model
            n_reset += int(fn(m_unwrapped) or 0)
    except Exception:
        pass
    return n_reset


def _parse_scale_range_pair(spec: Any, default: tuple[float, float] = (0.70, 1.65)) -> tuple[float, float]:
    """Parse `'0.70,1.65'` or `(0.70, 1.65)` into a validated `(lo, hi)` float pair."""
    if spec is None:
        return default
    if isinstance(spec, (list, tuple)) and len(spec) == 2:
        lo, hi = float(spec[0]), float(spec[1])
    else:
        raw = str(spec).strip()
        if not raw:
            return default
        parts = [p.strip() for p in raw.split(",") if p.strip()]
        if len(parts) != 2:
            raise ValueError(f"Expected 2 comma-separated floats for scale_jitter_range, got {spec!r}")
        lo, hi = float(parts[0]), float(parts[1])
    if lo <= 0.0 or hi < lo:
        raise ValueError(f"Invalid scale_jitter_range ({lo}, {hi}); expected 0 < lo <= hi")
    return (lo, hi)


def _compute_extra_val_summary_stats(extra_dict: dict[str, Any]) -> tuple[float | None, int, float | None]:
    """Compute `(multi_clip_macro_jf, n_multi_clip_domains, micro_clip_jf)` from `per_dataset`."""
    pds = extra_dict.get("per_dataset")
    if not isinstance(pds, dict) or not pds:
        return (None, 0, None)
    multi_vals: list[float] = []
    tot_clips = 0
    weighted_sum = 0.0
    for info in pds.values():
        if not isinstance(info, dict):
            continue
        jf_v = info.get("JF")
        if jf_v is None:
            continue
        nc = int(info.get("n_clips", 0))
        jf_f = float(jf_v)
        if nc > 1:
            multi_vals.append(jf_f)
        if nc > 0:
            tot_clips += nc
            weighted_sum += float(nc) * jf_f
    m_macro = round(sum(multi_vals) / float(len(multi_vals)), 6) if multi_vals else None
    micro = round(weighted_sum / float(tot_clips), 6) if tot_clips > 0 else None
    return (m_macro, len(multi_vals), micro)


def parse_prog_res_horizon_stages(
    stages_spec: str,
    prog_res_frac: float,
    prog_res_size: int,
    full_size: int,
    *,
    default_t_len: int = 8,
) -> list[tuple[int, int, float]]:
    """Parse 2-field `SIZE:FRAC` or 3-field `SIZE:T:FRAC` stages into `(hw, t_len, cum_end_frac)` (`#668`).

    Examples:
      - `"256:0.15,384:0.35,512:0.50"` -> `[(256, 8, 0.15), (384, 8, 0.50), (512, 8, 1.0)]`
      - `"256:8:0.15,384:8:0.25,512:8:0.40,512:16:0.20"` -> `[(256, 8, 0.15), (384, 8, 0.40), (512, 8, 0.80), (512, 16, 1.0)]`
    """
    full_hw = int(full_size)
    base_t = int(default_t_len)
    raw = str(stages_spec or "").strip()
    if raw:
        parsed: list[tuple[int, int, float]] = []
        for tok in raw.split(","):
            tok = tok.strip()
            if not tok:
                continue
            parts = [x.strip() for x in tok.split(":")]
            if len(parts) == 2:
                hw = int(parts[0])
                t_st = base_t
                fr = float(parts[1])
            elif len(parts) == 3:
                hw = int(parts[0])
                t_st = int(parts[1])
                fr = float(parts[2])
            else:
                raise ValueError(
                    f"Invalid --prog-res-stages token {tok!r}; expected 'SIZE:FRAC' or 'SIZE:T:FRAC'"
                )
            if hw <= 0 or t_st <= 0 or fr <= 0.0:
                continue
            parsed.append((hw, t_st, fr))
        if parsed:
            tot_f = sum(fr for _, _, fr in parsed)
            if tot_f <= 0.0:
                return [(full_hw, base_t, 1.0)]
            cum = 0.0
            out: list[tuple[int, int, float]] = []
            for idx, (hw, t_st, fr) in enumerate(parsed):
                cum += fr / tot_f
                out.append((hw, t_st, 1.0 if idx == len(parsed) - 1 else min(0.999999, cum)))
            return out
    pf = float(prog_res_frac or 0.0)
    ps = int(prog_res_size or full_hw)
    if pf > 0.0 and ps < full_hw:
        if pf >= 1.0:
            return [(ps, base_t, 1.0)]
        return [(ps, base_t, pf), (full_hw, base_t, 1.0)]
    return [(full_hw, base_t, 1.0)]


def parse_prog_res_stages(
    stages_spec: str,
    prog_res_frac: float,
    prog_res_size: int,
    full_size: int,
) -> list[tuple[int, float]]:
    """Parse 2-stage or 3-stage ProgRes spec into `(hw, cum_end_frac)` stages (backward-compatible)."""
    stages_3d = parse_prog_res_horizon_stages(
        stages_spec, prog_res_frac, prog_res_size, full_size, default_t_len=8
    )
    return [(hw, cum) for hw, _, cum in stages_3d]


def parse_prog_res_mbs(
    mbs_spec: str,
    num_stages: int,
    base_mbs: int,
) -> list[int]:
    """Parse comma-separated per-stage micro-batch sizes (e.g. `'16,8,4'` or `'16,8,8'`).

    Empty string returns constant `[base_mbs] * num_stages` (100% legacy parity).
    Each stage `mbs` must be a positive multiple of `base_mbs` so one single `DataLoader(batch_size=base_mbs)`
    can stack `k = stage_mbs // base_mbs` micro-batches on-GPU with zero worker rebuilds or FD leaks.
    """
    base = int(base_mbs)
    if base <= 0:
        raise ValueError(f"base_mbs must be > 0, got {base_mbs!r}")
    n_st = max(1, int(num_stages))
    spec = str(mbs_spec or "").strip()
    if not spec:
        return [base] * n_st
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return [base] * n_st
    vals: list[int] = []
    for tok in tokens:
        try:
            v = int(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid integer {tok!r} in --prog-res-mbs={mbs_spec!r}") from exc
        if v < base or (v % base) != 0:
            raise ValueError(
                f"--prog-res-mbs entry {v} must be >= base --micro-batch-size={base} and an exact multiple "
                f"of {base} (required for single-DataLoader on-GPU stacking; got {mbs_spec!r})"
            )
        vals.append(v)
    if len(vals) == 1 and n_st > 1:
        return [vals[0]] * n_st
    if len(vals) != n_st:
        raise ValueError(
            f"--prog-res-mbs={mbs_spec!r} has {len(vals)} entries, expected {n_st} to match ProgRes stages"
        )
    return vals


def parse_prog_res_lr_mults(
    mults_spec: str,
    num_stages: int,
) -> list[float]:
    """Parse comma-separated per-stage LR multipliers (e.g. `'1.50,1.30,1.00'`).

    Empty string returns `[1.0] * num_stages` (100% legacy parity).
    """
    n_st = max(1, int(num_stages))
    spec = str(mults_spec or "").strip()
    if not spec:
        return [1.0] * n_st
    tokens = [tok.strip() for tok in spec.split(",") if tok.strip()]
    if not tokens:
        return [1.0] * n_st
    vals: list[float] = []
    for tok in tokens:
        try:
            v = float(tok)
        except ValueError as exc:
            raise ValueError(f"Invalid float {tok!r} in --prog-res-lr-mults={mults_spec!r}") from exc
        if (not math.isfinite(v)) or v <= 0.0:
            raise ValueError(f"--prog-res-lr-mults entry {v!r} must be finite and > 0 (got {mults_spec!r})")
        vals.append(v)
    if len(vals) == 1 and n_st > 1:
        return [vals[0]] * n_st
    if len(vals) != n_st:
        raise ValueError(
            f"--prog-res-lr-mults={mults_spec!r} has {len(vals)} entries, expected {n_st} to match ProgRes stages"
        )
    return vals


@dataclass
class SelfCalibratingStepBudget:
    """In-loop self-calibrating step budget keyed by `(hw, T, mbs, sprint)` with rank-0 `dist.broadcast`,
    tightened `F5` outlier filtering (`max(450, 2.5*min)`), pinned stage transitions, & Check-3 Stage-4 `T=16` (`#591/#612/#668/#670/#1098`).
    """

    target_budget_s: float = 598.0
    stages: list[Any] = None  # type: ignore[assignment]
    stage_mbs: list[int] | None = None
    base_mbs: int = 4
    fp8_cooldown_frac: float = 0.10
    bf16_cooldown_slowdown: float = 1.045
    sprint_dense_cooldown_frac: float = 0.0
    sprint_dense_slowdown: float = 1.18
    is_asym_kv: bool = False
    is_sprint: bool = False
    t16_t8_interleave_prob: float = 0.0
    check1_step: int = 25
    # Gen 10B / `#1081` / `#1098`: C2 fires 60 steps into the final stage (6 entry + ~38 post-switch settle
    # + clean 16-step mean window) to prevent premature post-switch jitter from under-booking the final budget.
    check2_offset_steps: int = 60
    check2_window: int = 16
    check3_offset_steps: int = 10
    entry_steps_per_stage: int = 6
    jit_spike_mult: float = 2.5

    stage_end_steps: list[int] | None = None
    final_total_steps: int | None = None
    check1_done: bool = False
    check2_done: bool = False
    check3_done: bool = False
    _stages_3d: list[tuple[int, int, float]] = field(default_factory=list)
    _stage_mbs: list[int] = field(default_factory=list)
    _step_records: list[tuple[int, tuple[int, int, int, int], float, int]] = field(default_factory=list)
    _stage_counts: dict[tuple[int, int, int, int], int] = field(default_factory=dict)
    _steady_ms_by_key: dict[tuple[int, int, int, int], list[float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.stages:
            self.stages = [(512, 1.0)]
        norm: list[tuple[int, int, float]] = []
        for item in self.stages:
            if len(item) == 3:
                norm.append((int(item[0]), int(item[1]), float(item[2])))
            else:
                norm.append((int(item[0]), 8, float(item[1])))
        self._stages_3d = norm
        base_m = max(1, int(self.base_mbs))
        if self.stage_mbs is None or len(self.stage_mbs) == 0:
            self._stage_mbs = [base_m] * len(norm)
        elif len(self.stage_mbs) == 1 and len(norm) > 1:
            self._stage_mbs = [max(1, int(self.stage_mbs[0]))] * len(norm)
        elif len(self.stage_mbs) == len(norm):
            self._stage_mbs = [max(1, int(m)) for m in self.stage_mbs]
        else:
            raise ValueError(
                f"SelfCalibratingStepBudget.stage_mbs length {len(self.stage_mbs)} != stages length {len(norm)}"
            )

    @staticmethod
    def _res_prior_ratio(hw_from: int, hw_to: int) -> float:
        if hw_from == hw_to or hw_from <= 0 or hw_to <= 0:
            return 1.0
        # Empirical B300 step-time scaling after F1-F5 (`#670`) + Gen 9 `640^2` Polish (`#808` §4.3)
        table = {
            (256, 384): 1.16,
            (384, 512): 1.58,
            (256, 512): 1.84,
            (512, 640): 1.44,
            (384, 640): 2.27,
            (256, 640): 2.65,
            (640, 512): 1.0 / 1.44,
        }
        if (hw_from, hw_to) in table:
            return table[(hw_from, hw_to)]
        return float((float(hw_to) / float(hw_from)) ** 1.15)

    @staticmethod
    def _b300_hw_mbs_ms_prior(hw: int, mbs: int) -> float:
        """Empirical B300 overlap step-time prior across `(hw, mbs)` (`#1095` / `#1098`).

        Captures fixed per-step DDP/optimizer/CPU overhead overlapped with `O(mbs * hw^2)` compute so
        `256^2 mbs=16 (~110 ms) -> 512^2 mbs=4 (~103 ms)` predicts `< 1.0x` (~`0.935x`) and
        `256^2 mbs=16 -> 512^2 mbs=8 (~162 ms)` predicts `~1.47x`, strictly monotone in `hw` and `mbs`.
        """
        t_ovh = 71.0 + 0.8 * float(max(1, int(mbs)))
        t_comp = 71.0 * ((float(max(1, int(hw))) / 512.0) ** 2) * (float(max(1, int(mbs))) / 4.0)
        return float(math.hypot(t_ovh, t_comp))

    def _stage_prior_ratio(self, from_hw_t: tuple[int, ...], to_hw_t: tuple[int, ...]) -> float:
        hw_from, t_from = int(from_hw_t[0]), int(from_hw_t[1])
        hw_to, t_to = int(to_hw_t[0]), int(to_hw_t[1])
        mbs_from = int(from_hw_t[2]) if len(from_hw_t) >= 3 else int(self.base_mbs)
        mbs_to = int(to_hw_t[2]) if len(to_hw_t) >= 3 else int(self.base_mbs)
        if (mbs_from == mbs_to == int(self.base_mbs)) or mbs_from <= 0 or mbs_to <= 0:
            r_sp = self._res_prior_ratio(hw_from, hw_to)
        else:
            r_sp = self._b300_hw_mbs_ms_prior(hw_to, mbs_to) / max(
                1e-6, self._b300_hw_mbs_ms_prior(hw_from, mbs_from)
            )
        if t_from == t_to or t_from <= 0 or t_to <= 0:
            r_t = 1.0
        elif t_from == 8 and t_to == 16:
            if self.is_sprint:
                r_t_pure = 1.62
            elif self.is_asym_kv:
                r_t_pure = 1.74
            else:
                r_t_pure = 2.00
            p_inter = max(0.0, min(1.0, float(self.t16_t8_interleave_prob)))
            r_t = p_inter * 1.0 + (1.0 - p_inter) * r_t_pure
        else:
            r_t = float((float(t_to) / float(t_from)) ** 0.95)
        return r_sp * r_t

    def stage_fracs(self) -> list[tuple[int, float]]:
        out: list[tuple[int, float]] = []
        prev = 0.0
        for hw, _, cum in self._stages_3d:
            out.append((hw, max(0.0, float(cum) - prev)))
            prev = float(cum)
        return out

    def stage_fracs_3d(self) -> list[tuple[int, int, float]]:
        out: list[tuple[int, int, float]] = []
        prev = 0.0
        for hw, t_st, cum in self._stages_3d:
            out.append((hw, t_st, max(0.0, float(cum) - prev)))
            prev = float(cum)
        return out

    def record_step(
        self,
        step: int,
        target_hw: int,
        step_ms: float,
        *,
        target_t: int = 8,
        target_mbs: int | None = None,
        sprint_active: bool = False,
    ) -> None:
        """Record one completed step's wall time and `(hw, T, mbs, sprint)` key for active vs JIT separation."""
        mbs_i = int(target_mbs) if (target_mbs is not None and int(target_mbs) > 0) else int(self.base_mbs)
        key = (int(target_hw), int(target_t), mbs_i, 1 if sprint_active else 0)
        ms = max(0.0, float(step_ms))
        cnt = self._stage_counts.get(key, 0) + 1
        self._stage_counts[key] = cnt
        self._step_records.append((int(step), key, ms, cnt))
        if cnt > self.entry_steps_per_stage:
            self._steady_ms_by_key.setdefault(key, []).append(ms)

    @staticmethod
    def _robust_median(samples: list[float]) -> float:
        """Tightened `#670` F5 outlier filter: excludes warm recompiles & CG spikes (`> max(450, 2.5*min)`)."""
        min_s = min(samples)
        cap_ms = max(450.0, 2.5 * float(min_s))
        clean = [x for x in samples if x <= cap_ms]
        use = sorted(clean if clean else samples)
        return float(use[len(use) // 2])

    def _matching_keys(
        self,
        hw: int,
        t_i: int,
        *,
        target_mbs: int | None = None,
        sprint_active: bool | None = None,
    ) -> list[tuple[int, int, int, int]]:
        mbs_i = int(target_mbs) if (target_mbs is not None and int(target_mbs) > 0) else None
        sp_i = (1 if sprint_active else 0) if sprint_active is not None else None
        return [
            k
            for k in self._steady_ms_by_key
            if k[0] == hw
            and k[1] == t_i
            and (mbs_i is None or k[2] == mbs_i)
            and (sp_i is None or k[3] == sp_i)
        ]

    def steady_ms_for_key(
        self,
        target_hw: int,
        target_t: int = 8,
        *,
        target_mbs: int | None = None,
        sprint_active: bool | None = None,
        default_ms: float = 150.0,
        window: int = 15,
    ) -> float:
        """Return robust median steady step time (ms) for `(target_hw, target_t, target_mbs, sprint_active)`."""
        hw, t_i = int(target_hw), int(target_t)
        mbs_i = int(target_mbs) if (target_mbs is not None and int(target_mbs) > 0) else None
        sp_i = (1 if sprint_active else 0) if sprint_active is not None else None
        keys = self._matching_keys(hw, t_i, target_mbs=mbs_i, sprint_active=sprint_active)
        samples: list[float] = []
        for k in keys:
            samples.extend(self._steady_ms_by_key.get(k, []))
        if samples:
            tail = samples[max(0, len(samples) - max(1, int(window))) :]
            return self._robust_median(tail)
        all_k = [
            ms
            for _, k, ms, _ in self._step_records
            if k[0] == hw
            and k[1] == t_i
            and (mbs_i is None or k[2] == mbs_i)
            and (sp_i is None or k[3] == sp_i)
        ]
        if all_k:
            return self._robust_median(all_k)
        return float(default_ms)

    def steady_ms_mean_for_key(
        self,
        target_hw: int,
        target_t: int = 8,
        *,
        target_mbs: int | None = None,
        sprint_active: bool | None = None,
        default_ms: float = 150.0,
        window: int = 16,
        outlier_mult: float = 1.75,
    ) -> float:
        """Outlier-trimmed MEAN of the last `window` steady samples for `(hw, T, mbs, sprint)` (Gen 10B C2, `#967`).

        A median over a short window reads periodic costs (e.g. 1-in-4 `Recycled-Top2`) and post-switch
        jitter wrong; a mean over a multiple-of-4 window prices periodic work exactly, while samples above
        `outlier_mult * median` (CUDA-graph capture, JIT, GC spikes) are dropped before averaging.
        """
        hw, t_i = int(target_hw), int(target_t)
        keys = self._matching_keys(hw, t_i, target_mbs=target_mbs, sprint_active=sprint_active)
        samples: list[float] = []
        for k in keys:
            samples.extend(self._steady_ms_by_key.get(k, []))
        if not samples:
            return self.steady_ms_for_key(
                hw, t_i, target_mbs=target_mbs, sprint_active=sprint_active, default_ms=default_ms, window=window
            )
        tail = samples[max(0, len(samples) - max(1, int(window))) :]
        srt = sorted(tail)
        med = float(srt[len(srt) // 2])
        cap = max(1e-6, float(outlier_mult) * med)
        clean = [x for x in tail if x <= cap]
        use = clean if clean else tail
        return float(sum(use) / len(use))

    def steady_ms_for_hw(self, target_hw: int, *, default_ms: float = 150.0, window: int = 15) -> float:
        """Backward-compatible wrapper returning robust steady step time (ms) for `target_hw`."""
        hw = int(target_hw)
        samples: list[float] = []
        for k, vals in self._steady_ms_by_key.items():
            if k[0] == hw:
                samples.extend(vals)
        if samples:
            tail = samples[max(0, len(samples) - max(1, int(window))) :]
            return self._robust_median(tail)
        all_hw = [ms for _, k, ms, _ in self._step_records if k[0] == hw]
        if all_hw:
            return self._robust_median(all_hw)
        return float(default_ms)

    def compute_active_and_jit(self) -> tuple[float, float]:
        """Split total recorded wall time into `(active_compute_s, compile_jit_s)` (`#612`/`#668`/`#1098`)."""
        if not self._step_records:
            return 0.0, 0.0
        steady_cache: dict[tuple[int, int, int, int], float] = {}
        active_ms = 0.0
        jit_ms = 0.0
        for st, key, ms, cnt in self._step_records:
            st_ms = steady_cache.get(key)
            if st_ms is None:
                st_ms = self.steady_ms_for_key(
                    key[0], key[1], target_mbs=key[2], sprint_active=bool(key[3]), default_ms=200.0
                )
                steady_cache[key] = st_ms
            is_entry = (st <= 2) or (cnt <= self.entry_steps_per_stage)
            if is_entry and ms > max(350.0, self.jit_spike_mult * st_ms):
                active_ms += st_ms
                jit_ms += ms - st_ms
            elif ms > max(2000.0, 5.0 * st_ms):
                active_ms += st_ms
                jit_ms += ms - st_ms
            else:
                active_ms += ms
        return active_ms / 1000.0, jit_ms / 1000.0

    def update_check1(
        self,
        *,
        step: int,
        elapsed_wall_s: float | None = None,
        ms_s1: float | None = None,
        min_steps: int = 60,
    ) -> tuple[int, list[int]]:
        """Estimate preliminary `(total_steps, stage_end_steps)` at Check 1 (rank 0)."""
        s1_hw, s1_t, _ = self._stages_3d[0]
        s1_mbs = self._stage_mbs[0]
        if elapsed_wall_s is None:
            elapsed_wall_s, _ = self.compute_active_and_jit()
        if ms_s1 is None:
            ms_s1 = self.steady_ms_for_key(s1_hw, s1_t, target_mbs=s1_mbs, default_ms=150.0)
        s1_s = max(1e-4, float(ms_s1) / 1000.0)
        actual_warmup_s = max(0.0, float(elapsed_wall_s) - float(step) * s1_s)
        capped_warmup_s = min(actual_warmup_s, min(15.0, float(self.target_budget_s) * 0.15))
        steady_budget_s = max(5.0, float(self.target_budget_s) - capped_warmup_s)

        fracs = self.stage_fracs_3d()
        eff_step_s = 0.0
        for idx, (hw, t_st, fr) in enumerate(fracs):
            mbs_idx = self._stage_mbs[idx]
            st_s = s1_s * self._stage_prior_ratio((s1_hw, s1_t, s1_mbs), (hw, t_st, mbs_idx))
            if idx == len(fracs) - 1:
                f_sp = min(fr, float(self.sprint_dense_cooldown_frac)) if self.is_sprint else 0.0
                f_cd = min(fr, float(self.fp8_cooldown_frac))
                # Account for SPRINT->Dense + FP8->BF16 cooldown on final stage
                base_part = max(0.0, fr - max(f_sp, f_cd))
                sp_only = max(0.0, f_sp - f_cd)
                both_part = min(f_sp, f_cd)
                cd_only = max(0.0, f_cd - f_sp)
                eff_step_s += (
                    base_part * st_s
                    + sp_only * st_s * float(self.sprint_dense_slowdown)
                    + cd_only * st_s * float(self.bf16_cooldown_slowdown)
                    + both_part * st_s * float(self.sprint_dense_slowdown) * float(self.bf16_cooldown_slowdown)
                )
            else:
                eff_step_s += fr * st_s

        est_total = max(int(min_steps), int(math.floor(steady_budget_s / max(1e-4, eff_step_s))))
        ends: list[int] = []
        for idx, (_, _, cum) in enumerate(self._stages_3d):
            if idx == len(self._stages_3d) - 1:
                ends.append(est_total)
            else:
                e_st = max(step + 1 if idx == 0 else (ends[-1] + 1), int(round(est_total * cum)))
                ends.append(min(est_total - (len(self._stages_3d) - 1 - idx), e_st))
        self.stage_end_steps = ends
        self.check1_done = True
        return est_total, ends

    def update_check2(
        self,
        *,
        step: int,
        elapsed_wall_s: float | None = None,
        ms_final: float | None = None,
        stage_idx: int | None = None,
    ) -> int:
        """Lock `final_total_steps` once running at full `512^2` spatial resolution (rank 0)."""
        if elapsed_wall_s is None:
            elapsed_wall_s, _ = self.compute_active_and_jit()
        idx_c2 = (len(self._stages_3d) - 1) if stage_idx is None else int(stage_idx)
        c2_hw, c2_t, _ = self._stages_3d[idx_c2]
        c2_mbs = self._stage_mbs[idx_c2]
        if ms_final is None:
            ms_final = self.steady_ms_for_key(c2_hw, c2_t, target_mbs=c2_mbs, default_ms=180.0)
        t_rem = max(0.0, float(self.target_budget_s) - float(elapsed_wall_s))
        s2_s = max(1e-4, float(ms_final) / 1000.0)

        fracs = self.stage_fracs_3d()
        # ASTRA P2-6: subtract current stage's already-consumed fraction before normalizing remaining
        # stages so C2 never steals steps from subsequent stages (e.g. Run 5 Stage-4 T=16) when total_steps is unchanged.
        prev_cum = 0.0 if idx_c2 == 0 else float(self._stages_3d[idx_c2 - 1][2])
        if self.stage_end_steps and len(self.stage_end_steps) == len(fracs):
            prev_end = 0 if idx_c2 == 0 else int(self.stage_end_steps[idx_c2 - 1])
            est_prev_total = float(max(int(step), int(self.stage_end_steps[-1])))
            consumed_c2 = max(0, int(step) - prev_end)
            consumed_frac_c2 = min(float(fracs[idx_c2][2]), float(consumed_c2) / max(1.0, est_prev_total))
        else:
            consumed_frac_c2 = 0.0

        rem_stage_fracs: list[tuple[int, int, int, float]] = []
        for j in range(idx_c2, len(fracs)):
            hw_j, t_j, fr_j = fracs[j]
            mbs_j = self._stage_mbs[j]
            rem_fr_j = max(0.0, float(fr_j) - consumed_frac_c2) if j == idx_c2 else float(fr_j)
            rem_stage_fracs.append((hw_j, t_j, mbs_j, rem_fr_j))
        rem_frac = sum(fr for _, _, _, fr in rem_stage_fracs)
        if rem_frac <= 1e-6:
            rem_stage_fracs = [
                (hw_j, t_j, self._stage_mbs[idx_c2 + k_r], float(fr_j))
                for k_r, (hw_j, t_j, fr_j) in enumerate(fracs[idx_c2:])
            ]
            rem_frac = max(1e-4, sum(fr for _, _, _, fr in rem_stage_fracs))

        eff_rem_s = 0.0
        for rel_idx, (hw_j, t_j, mbs_j, fr_j) in enumerate(rem_stage_fracs):
            j = idx_c2 + rel_idx
            rel_f = fr_j / max(1e-4, rem_frac)
            st_s = s2_s * self._stage_prior_ratio((c2_hw, c2_t, c2_mbs), (hw_j, t_j, mbs_j))
            if j == len(fracs) - 1:
                f_sp = min(rel_f, float(self.sprint_dense_cooldown_frac) / max(1e-4, rem_frac)) if self.is_sprint else 0.0
                f_cd = min(rel_f, float(self.fp8_cooldown_frac) / max(1e-4, rem_frac))
                base_part = max(0.0, rel_f - max(f_sp, f_cd))
                sp_only = max(0.0, f_sp - f_cd)
                cd_only = max(0.0, f_cd - f_sp)
                both_part = min(f_sp, f_cd)
                eff_rem_s += (
                    base_part * st_s
                    + sp_only * st_s * float(self.sprint_dense_slowdown)
                    + cd_only * st_s * float(self.bf16_cooldown_slowdown)
                    + both_part * st_s * float(self.sprint_dense_slowdown) * float(self.bf16_cooldown_slowdown)
                )
            else:
                eff_rem_s += rel_f * st_s

        rem_steps = int(math.floor(t_rem / max(1e-4, eff_rem_s)))
        self.final_total_steps = max(step, step + rem_steps)
        if self.stage_end_steps:
            # Update stage boundaries for remaining stages using consumed-adjusted remaining fractions.
            if idx_c2 < len(self._stages_3d) - 1:
                cum_rem = 0.0
                prev_e = step
                for rel_idx in range(len(self._stages_3d) - 1 - idx_c2):
                    j = idx_c2 + rel_idx
                    cum_rem += rem_stage_fracs[rel_idx][3]
                    rel_cum = cum_rem / max(1e-4, rem_frac)
                    e_j = max(prev_e + 1, int(round(step + rem_steps * rel_cum)))
                    e_j = min(self.final_total_steps - (len(self._stages_3d) - 1 - j), e_j)
                    self.stage_end_steps[j] = e_j
                    prev_e = e_j
            self.stage_end_steps[-1] = self.final_total_steps
        self.check2_done = True
        return self.final_total_steps

    def update_check3(
        self,
        *,
        step: int,
        elapsed_wall_s: float | None = None,
        ms_t16: float | None = None,
        ms_t8: float | None = None,
        ms_stage4: float | None = None,
        already_in_bf16_cd: bool = False,
    ) -> int:
        """Re-lock exact `final_total_steps` into Stage-4 (`T=16` OR `640^2` Polish, `#668`/`#732`/`#808` §4.3)."""
        f_hw, f_t, _ = self._stages_3d[-1]
        f_mbs = self._stage_mbs[-1]
        if elapsed_wall_s is None:
            elapsed_wall_s, _ = self.compute_active_and_jit()
        ms_s4 = ms_stage4 if ms_stage4 is not None else ms_t16
        if ms_s4 is None:
            default_s4 = 280.0 if f_t > 8 else 260.0
            ms_s4 = self.steady_ms_for_key(f_hw, f_t, target_mbs=f_mbs, default_ms=default_s4)
        p_inter = max(0.0, min(1.0, float(self.t16_t8_interleave_prob))) if f_t > 8 else 0.0
        if p_inter > 0.0:
            if ms_t8 is None:
                prior_r = 1.62 if self.is_sprint else (1.74 if self.is_asym_kv else 2.00)
                ms_t8 = self.steady_ms_for_key(f_hw, 8, target_mbs=f_mbs, default_ms=float(ms_s4) / prior_r)
            eff_base_ms = p_inter * float(ms_t8) + (1.0 - p_inter) * float(ms_s4)
        else:
            eff_base_ms = float(ms_s4)
        t_rem = max(0.0, float(self.target_budget_s) - float(elapsed_wall_s))
        s_s4 = max(1e-4, eff_base_ms / 1000.0)
        if already_in_bf16_cd:
            # Stage-4 steady measurement is already in BF16 cooldown; do NOT double-apply slowdown!
            eff_s = s_s4
        else:
            final_stage_frac = self.stage_fracs_3d()[-1][2]
            cd_share = min(1.0, float(self.fp8_cooldown_frac) / max(1e-4, final_stage_frac))
            eff_s = (1.0 - cd_share) * s_s4 + cd_share * s_s4 * float(self.bf16_cooldown_slowdown)
        rem_steps = int(math.floor(t_rem / max(1e-4, eff_s)))
        self.final_total_steps = max(step, step + rem_steps)
        if self.stage_end_steps:
            self.stage_end_steps[-1] = self.final_total_steps
        self.check3_done = True
        return self.final_total_steps


def warmup_prefetcher_pre_barrier(
    prefetcher: Any,
    ctx: DistContext,
) -> None:
    """Prime full `gpu_queue_depth` (`3`) warm GPU batches BEFORE `dist.barrier()` (`#591`/`#670` F3)."""
    if prefetcher is not None:
        if hasattr(prefetcher, "prime") and callable(prefetcher.prime):
            prefetcher.prime()
        elif hasattr(prefetcher, "_build_gpu_batch_async") and callable(prefetcher._build_gpu_batch_async):
            if getattr(prefetcher, "_prefetched", None) is None:
                warm = prefetcher._build_gpu_batch_async(block=True)
                if hasattr(prefetcher, "_prefetched"):
                    prefetcher._prefetched = warm
    if ctx.device.type == "cuda":
        torch.cuda.synchronize()
    if ctx.is_distributed:
        dist.barrier()


def _apply_hmm_bayesian_from_p_hmm(
    mask_logits: torch.Tensor,
    p_hmm: torch.Tensor,
    gamma: float,
    *,
    threshold: float = 0.5,
    tau_vis: float = 1.0,
) -> tuple[torch.Tensor, bool]:
    """Apply Knee-Protected `clamp(p_hmm / tau_vis, max=1.0)^gamma * sigmoid(mask_logits) >= threshold`."""
    import second_opt.vos.metrics as _vos_metrics

    tv = max(1e-6, min(1.0, float(tau_vis)))
    p_eff = (p_hmm.float() / tv).clamp(0.0, 1.0) if tv < 1.0 else p_hmm.float()
    fn = getattr(_vos_metrics, "apply_bayesian_occ_gating", None)
    if fn is not None:
        pred_bool = fn(
            torch.sigmoid(mask_logits.float()),
            p_eff,
            gamma=float(gamma),
            thresh=float(threshold),
            from_logits=False,
            preserve_t0=True,
        )
        return pred_bool, False

    B, T = mask_logits.shape[0], mask_logits.shape[1]
    p_b = p_eff.view(B, T, 1, 1, 1).clamp(min=1e-12, max=1.0)
    p_m = torch.sigmoid(mask_logits.float())
    pred = (p_b.pow(float(gamma)) * p_m) >= float(threshold)
    if T > 1:
        pred[:, 0] = p_m[:, 0] >= float(threshold)
    return pred, False


def _apply_bayesian_occ_gating(
    mask_logits: torch.Tensor,
    occ_logits: torch.Tensor,
    gamma: float,
    *,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, bool]:
    """Exact R6-1 Bayesian prob-product gating (`p_occ^gamma * p_mask >= thresh`).

    Returns `(tensor, from_logits)` ready for `VOSMetricAccumulator.update_batch`.
    Delegates to `second_opt.vos.metrics.apply_bayesian_occ_gating` when available.
    """
    import second_opt.vos.metrics as _vos_metrics

    fn = getattr(_vos_metrics, "apply_bayesian_occ_gating", None)
    if fn is not None:
        pred_bool = fn(
            mask_logits,
            occ_logits,
            gamma=float(gamma),
            thresh=float(threshold),
            from_logits=True,
            preserve_t0=True,
        )
        return pred_bool.to(dtype=torch.float32), False

    if mask_logits.shape[1] <= 1 or gamma <= 0.0:
        return mask_logits, True
    B, T = mask_logits.shape[0], mask_logits.shape[1]
    log_p = (
        (float(gamma) * F.logsigmoid(occ_logits.float())).view(B, T, 1, 1, 1)
        + F.logsigmoid(mask_logits.float())
    ).clamp(max=-1e-6)
    z_joint = (log_p - torch.log((-torch.expm1(log_p)).clamp(min=1e-7))).to(dtype=mask_logits.dtype)
    return torch.cat([mask_logits[:, :1], z_joint[:, 1:]], dim=1), True


@torch.no_grad()
def _apply_viterbi_and_blob_filter(
    mask_logits: torch.Tensor,
    occ_logits: torch.Tensor | None,
    prompt_mask: torch.Tensor,
    *,
    tau_cal: float = 0.0,
    lambda_iou: float = 1.5,
    p_stay: float = 0.85,
) -> torch.Tensor:
    """Gen 6 Mode A: Zero-extra-pass 2-state Viterbi visibility + soft trajectory-consistent distractor filter."""
    import second_opt.vos.metrics as _vos_metrics

    fn = getattr(_vos_metrics, "viterbi_smooth_occ", None)
    B, T, _, H, W = mask_logits.shape
    if occ_logits is None or T <= 1:
        return mask_logits

    probs_bin = (mask_logits.float() > 0.0).float()  # (B, T, 1, H, W)
    # Compute consecutive frame mask IoU (t=0 anchored to prompt_mask)
    prev_m = torch.cat([(prompt_mask.float() > 0.5).float().unsqueeze(1), probs_bin[:, :-1]], dim=1)
    inter = (probs_bin * prev_m).sum(dim=(-3, -2, -1))
    union = (probs_bin + prev_m - probs_bin * prev_m).sum(dim=(-3, -2, -1)).clamp_min(1.0)
    iou_adj = inter / union  # (B, T)

    if fn is not None:
        sig = inspect.signature(fn).parameters
        v_kw: dict[str, Any] = {}
        if "stay_prob" in sig:
            v_kw["stay_prob"] = float(p_stay)
        if "from_logits" in sig:
            v_kw["from_logits"] = True
        if "pin_t0_visible" in sig:
            v_kw["pin_t0_visible"] = True
        if "iou_bonus" in sig:
            v_kw["iou_bonus"] = iou_adj - 0.15
        if "iou_weight" in sig:
            v_kw["iou_weight"] = float(lambda_iou)
        if "thresh_bias" in sig:
            v_kw["thresh_bias"] = float(tau_cal)
        vis_states = fn(occ_logits, **v_kw).to(device=mask_logits.device, dtype=torch.bool)
        if vis_states.ndim == 3:
            vis_states = vis_states.squeeze(-1)
        vis_states[:, 0] = True
    else:
        e_vis = occ_logits.float().squeeze(-1) + float(lambda_iou) * (iou_adj - 0.15) - float(tau_cal)  # (B, T)
        log_pv = F.logsigmoid(e_vis)
        log_po = F.logsigmoid(-e_vis)
        log_stay = math.log(max(1e-4, min(1.0 - 1e-4, float(p_stay))))
        log_sw = math.log(max(1e-4, 1.0 - float(p_stay)))

        # dp[..., 0] = occ, dp[..., 1] = vis; pin t=0 to vis
        dp = mask_logits.new_full((B, T, 2), -1e9, dtype=torch.float32)
        ptr = torch.zeros((B, T, 2), device=mask_logits.device, dtype=torch.long)
        dp[:, 0, 1] = 0.0
        for t in range(1, T):
            # Transition into state 0 (occ)
            c0_from_0 = dp[:, t - 1, 0] + log_stay
            c0_from_1 = dp[:, t - 1, 1] + log_sw
            take1_for_0 = c0_from_1 > c0_from_0
            dp[:, t, 0] = torch.where(take1_for_0, c0_from_1, c0_from_0) + log_po[:, t]
            ptr[:, t, 0] = take1_for_0.long()
            # Transition into state 1 (vis)
            c1_from_0 = dp[:, t - 1, 0] + log_sw
            c1_from_1 = dp[:, t - 1, 1] + log_stay
            take1_for_1 = c1_from_1 > c1_from_0
            dp[:, t, 1] = torch.where(take1_for_1, c1_from_1, c1_from_0) + log_pv[:, t]
            ptr[:, t, 1] = take1_for_1.long()

        states = torch.zeros((B, T), device=mask_logits.device, dtype=torch.long)
        states[:, T - 1] = (dp[:, T - 1, 1] >= dp[:, T - 1, 0]).long()
        for t in range(T - 1, 0, -1):
            states[:, t - 1] = ptr[:, t].gather(1, states[:, t : t + 1]).squeeze(1)
        vis_states = states.bool()
        vis_states[:, 0] = True

    # Soft distractor blob suppression on continuous visible frames (computed on lightweight 64x64 grid)
    out_logits = mask_logits.clone()
    hs, ws = min(64, H), min(64, W)
    ys = torch.linspace(-1.0, 1.0, hs, device=mask_logits.device, dtype=torch.float32)
    xs = torch.linspace(-1.0, 1.0, ws, device=mask_logits.device, dtype=torch.float32)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    p_lo = F.interpolate(
        torch.sigmoid(mask_logits.float()).reshape(B * T, 1, H, W), size=(hs, ws), mode="area"
    ).view(B, T, hs, ws)
    p0_lo = F.interpolate(prompt_mask.float(), size=(hs, ws), mode="area").squeeze(1)
    p_lo[:, 0] = p0_lo

    c_prev = torch.zeros((B, 2), device=mask_logits.device, dtype=torch.float32)
    c_prev2 = torch.zeros((B, 2), device=mask_logits.device, dtype=torch.float32)
    sig_prev = torch.full((B,), 0.25, device=mask_logits.device, dtype=torch.float32)
    m0 = p0_lo.sum(dim=(-2, -1))
    has0 = m0 > 1e-3
    m0_s = m0.clamp_min(1e-4)
    c0_y = torch.where(has0, (p0_lo * yy).sum(dim=(-2, -1)) / m0_s, torch.zeros_like(m0))
    c0_x = torch.where(has0, (p0_lo * xx).sum(dim=(-2, -1)) / m0_s, torch.zeros_like(m0))
    c_prev = torch.stack([c0_y, c0_x], dim=-1)
    c_prev2 = c_prev.clone()
    v0_std = torch.sqrt(
        (((yy - c0_y[:, None, None]).square() + (xx - c0_x[:, None, None]).square()) * p0_lo).sum(dim=(-2, -1))
        / m0_s
    ).clamp(0.08, 0.45)
    sig_prev = torch.where(has0, v0_std, sig_prev)
    prev_vis = has0

    for t in range(1, T):
        vel = (c_prev - c_prev2).clamp(-0.35, 0.35)
        c_hat = (c_prev + vel).clamp(-1.0, 1.0)
        dist = torch.sqrt(
            (yy.unsqueeze(0) - c_hat[:, 0:1, None]).square() + (xx.unsqueeze(0) - c_hat[:, 1:2, None]).square()
        )
        r_safe = torch.maximum(torch.full_like(sig_prev, 0.45), 3.0 * sig_prev).view(B, 1, 1)
        excess = (dist - r_safe).clamp_min(0.0)
        pen_lo = -1.5 * (excess / 0.35).square()  # (B, hs, ws), <= 0
        pen_hi = F.interpolate(pen_lo.unsqueeze(1), size=(H, W), mode="bilinear", align_corners=False)  # (B, 1, H, W)
        # Apply ONLY on continuous visible frames to low/moderate-margin distant blobs (never kill crisp fast jumps!)
        cont_vis = (prev_vis & vis_states[:, t]).view(B, 1, 1, 1)
        lt = out_logits[:, t]
        low_margin = lt.float() < 2.5
        out_logits[:, t] = torch.where(cont_vis & low_margin, lt + pen_hi.to(dtype=lt.dtype), lt)

        pt = torch.sigmoid(out_logits[:, t].float())
        pt_lo = F.interpolate(pt, size=(hs, ws), mode="area").squeeze(1)
        mt = pt_lo.sum(dim=(-2, -1))
        ok_t = vis_states[:, t] & (mt > 1e-3)
        mt_s = mt.clamp_min(1e-4)
        cy_t = (pt_lo * yy).sum(dim=(-2, -1)) / mt_s
        cx_t = (pt_lo * xx).sum(dim=(-2, -1)) / mt_s
        c_t = torch.stack([cy_t, cx_t], dim=-1)
        st_t = torch.sqrt(
            (((yy - cy_t[:, None, None]).square() + (xx - cx_t[:, None, None]).square()) * pt_lo).sum(dim=(-2, -1))
            / mt_s
        ).clamp(0.08, 0.45)
        c_prev2 = torch.where(ok_t.unsqueeze(-1), c_prev, c_prev2)
        c_prev = torch.where(ok_t.unsqueeze(-1), c_t, c_prev)
        sig_prev = torch.where(ok_t, st_t, sig_prev)
        prev_vis = ok_t

    neg_fill = torch.full_like(out_logits, -20.0)
    return torch.where(vis_states.view(B, T, 1, 1, 1), out_logits, neg_fill)


def _combine_binary_hflip_tta(
    logits_orig: torch.Tensor,
    logits_flip_raw: torch.Tensor,
    *,
    spatial_unflip: bool = True,
    eps: float = 1e-6,
    fusion_mode: str = "prob_mean",
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
) -> torch.Tensor:
    """Strictly-causal H-Flip TTA logit fusion (`#763` §1.1 & Gen 9 `#808` §5.3).

    Supported `fusion_mode` values:
      - `"prob_mean"` (default, exact Gen 8B compat): `logit(0.5 * (sigmoid(z1) + sigmoid(z2)))`
      - `"conf_clamped"` (Gen 9 Eval-v3): confidence-weighted clamped-logit fusion
        `w_k = 1 + beta * |sigmoid(z_k) - 0.5|`, `(w1 * clamp(z1, -C, C) + w2 * clamp(z2, -C, C)) / (w1 + w2)`
      - `"avg"`: simple `0.5 * (z1 + z2)`
    """
    z1 = logits_orig.float()
    z2 = torch.flip(logits_flip_raw, dims=(-1,)).float() if spatial_unflip else logits_flip_raw.float()
    mode_l = str(fusion_mode or "prob_mean").strip().lower()
    if mode_l == "conf_clamped":
        c = max(1e-3, float(clamp_val))
        beta = max(0.0, float(conf_beta))
        z1c = z1.clamp(min=-c, max=c)
        z2c = z2.clamp(min=-c, max=c)
        w1 = 1.0 + beta * (torch.sigmoid(z1) - 0.5).abs()
        w2 = 1.0 + beta * (torch.sigmoid(z2) - 0.5).abs()
        return (w1 * z1c + w2 * z2c) / (w1 + w2).clamp_min(1e-6)
    if mode_l == "avg":
        return 0.5 * (z1 + z2)
    p_avg = 0.5 * (torch.sigmoid(z1) + torch.sigmoid(z2))
    p_clamped = p_avg.clamp(min=float(eps), max=1.0 - float(eps))
    return torch.log(p_clamped) - torch.log1p(-p_clamped)


@torch.inference_mode()
def _eval_model_forward_tta(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    amp_ctx_factory: Callable[[], Any],
    *,
    tta_hflip: bool = False,
    batch_2x: bool = False,
    max_batch: int = 8,
    fusion_mode: str = "prob_mean",
    clamp_val: float = 5.0,
    conf_beta: float = 2.0,
    orig_out: tuple[torch.Tensor, torch.Tensor | None] | None = None,
    return_flip: bool = False,
) -> Any:
    """Run `eval_model` forward (optionally with `2xB` batched H-Flip TTA & `orig_out` zero-recompute bypass).

    Default return: `(mask_logits_eff, occ_logits_eff, mask_logits_orig, occ_logits_orig)`.
    When `return_flip=True`: returns 5-tuple `(..., mask_logits_flip_unflipped)`.
    """
    B = int(frames.shape[0])
    if not tta_hflip:
        if orig_out is not None:
            z1, o1 = orig_out
        else:
            with amp_ctx_factory():
                out1 = eval_model(frames, prompt, return_aux=False)
            z1 = out1["mask_logits"]
            o1 = out1.get("occ_logits")
        if return_flip:
            return z1, o1, z1, o1, z1
        return z1, o1, z1, o1

    mb = max(1, int(max_batch))
    if orig_out is not None:
        z1, o1 = orig_out
        # Zero-recompute bypass (`#808` §5.2): run ONLY the flipped pass!
        if B <= mb:
            frames_f = torch.flip(frames, dims=(-1,)).contiguous()
            prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
            with amp_ctx_factory():
                out2 = eval_model(frames_f, prompt_f, return_aux=False)
            z2 = out2["mask_logits"]
            o2 = out2.get("occ_logits")
            del frames_f, prompt_f, out2
        else:
            z2_chunks: list[torch.Tensor] = []
            o2_chunks: list[torch.Tensor] = []
            has_o2 = True
            for i0 in range(0, B, mb):
                i1 = min(B, i0 + mb)
                ff = torch.flip(frames[i0:i1], dims=(-1,)).contiguous()
                pf = torch.flip(prompt[i0:i1], dims=(-1,)).contiguous()
                with amp_ctx_factory():
                    oc = eval_model(ff, pf, return_aux=False)
                z2_chunks.append(oc["mask_logits"])
                o_c = oc.get("occ_logits")
                if o_c is None:
                    has_o2 = False
                else:
                    o2_chunks.append(o_c)
                del ff, pf, oc
            z2 = torch.cat(z2_chunks, dim=0)
            o2 = torch.cat(o2_chunks, dim=0) if (has_o2 and o2_chunks) else None
    elif batch_2x and B > 0:
        # Gen 9 Eval-v3 (`#808` §5.1): Single batched `2*chunk` forward packing `[orig, flip]`
        z1_chunks: list[torch.Tensor] = []
        z2_chunks_b: list[torch.Tensor] = []
        o1_chunks: list[torch.Tensor] = []
        o2_chunks_b: list[torch.Tensor] = []
        has_o_b = True
        for i0 in range(0, B, mb):
            i1 = min(B, i0 + mb)
            k = i1 - i0
            fr_s = frames[i0:i1]
            pm_s = prompt[i0:i1]
            fr_cat = torch.cat([fr_s, torch.flip(fr_s, dims=(-1,))], dim=0).contiguous()
            pm_cat = torch.cat([pm_s, torch.flip(pm_s, dims=(-1,))], dim=0).contiguous()
            with amp_ctx_factory():
                out_cat = eval_model(fr_cat, pm_cat, return_aux=False)
            zc = out_cat["mask_logits"]
            oc_t = out_cat.get("occ_logits")
            z1_chunks.append(zc[:k])
            z2_chunks_b.append(zc[k:])
            if oc_t is None:
                has_o_b = False
            else:
                o1_chunks.append(oc_t[:k])
                o2_chunks_b.append(oc_t[k:])
            del fr_cat, pm_cat, out_cat
        z1 = z1_chunks[0] if len(z1_chunks) == 1 else torch.cat(z1_chunks, dim=0)
        z2 = z2_chunks_b[0] if len(z2_chunks_b) == 1 else torch.cat(z2_chunks_b, dim=0)
        if has_o_b and o1_chunks:
            o1 = o1_chunks[0] if len(o1_chunks) == 1 else torch.cat(o1_chunks, dim=0)
            o2 = o2_chunks_b[0] if len(o2_chunks_b) == 1 else torch.cat(o2_chunks_b, dim=0)
        else:
            o1, o2 = None, None
    else:
        with amp_ctx_factory():
            out1 = eval_model(frames, prompt, return_aux=False)
        z1 = out1["mask_logits"]
        o1 = out1.get("occ_logits")
        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
        prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
        with amp_ctx_factory():
            out2 = eval_model(frames_f, prompt_f, return_aux=False)
        z2 = out2["mask_logits"]
        o2 = out2.get("occ_logits")
        del frames_f, prompt_f, out1, out2

    z_tta = _combine_binary_hflip_tta(
        z1,
        z2,
        spatial_unflip=True,
        fusion_mode=fusion_mode,
        clamp_val=clamp_val,
        conf_beta=conf_beta,
    ).to(dtype=z1.dtype)
    o_tta = (
        _combine_binary_hflip_tta(
            o1,
            o2,
            spatial_unflip=False,
            fusion_mode=fusion_mode,
            clamp_val=clamp_val,
            conf_beta=conf_beta,
        ).to(dtype=o1.dtype)
        if (o1 is not None and o2 is not None)
        else o1
    )
    if return_flip:
        return z_tta, o_tta, z1, o1, torch.flip(z2, dims=(-1,))
    return z_tta, o_tta, z1, o1


# =============================================================================
# Gen 9 Eval-v3: Strictly-Causal Adaptive HMM-Bayes-v2 & Pass-1-Tracked ROI-Zoom-v3
# =============================================================================


@torch.inference_mode()
def _compute_causal_adj_frame_corr(frames: torch.Tensor) -> torch.Tensor:
    """Strictly-causal exposure-invariant adjacent-frame centered cosine similarity `c_adj(b, t)` (`#813` §2.1, `ASTRA P2-11`).

    Subtracts per-frame spatial+RGB mean before L2 normalization so global brightness shifts cancel identically;
    defines two constant adjacent frames as `1.0` (continuous) and constant<->textured as `0.0` (cut).
    `c_adj[:, 0] = 1.0`, and `c_adj[:, t]` depends strictly on `(frames[:, t-1], frames[:, t])` (0 future peeking!).
    """
    B, T, C, H, W = frames.shape
    if T <= 1:
        return torch.ones((B, T), device=frames.device, dtype=torch.float32)
    f4 = frames.reshape(B * T, C, H, W)
    if H >= 32 and W >= 32:
        hp, wp = H // 32, W // 32
        pooled = (
            f4[:, :, : hp * 32, : wp * 32]
            .reshape(B * T, C, hp, 32, wp, 32)
            .mean(dim=(3, 5), dtype=torch.float64)
        )
    else:
        pooled = F.adaptive_avg_pool2d(f4.to(dtype=torch.float64), (min(H, 16), min(W, 16)))
    vec = pooled.reshape(B, T, -1)
    vec = vec - vec.mean(dim=-1, keepdim=True)
    norms = vec.norm(dim=-1, keepdim=True)
    is_const = norms < 1e-6  # (B, T, 1)
    vec_unit = vec / norms.clamp_min(1e-6)
    c_adj = torch.ones((B, T), device=frames.device, dtype=torch.float32)
    raw_cos = (vec_unit[:, 1:] * vec_unit[:, :-1]).sum(dim=-1).clamp(-1.0, 1.0).to(dtype=torch.float32)
    both_const = is_const[:, 1:, 0] & is_const[:, :-1, 0]
    one_const = is_const[:, 1:, 0] ^ is_const[:, :-1, 0]
    c_adj[:, 1:] = torch.where(
        both_const,
        torch.ones_like(raw_cos),
        torch.where(one_const, torch.zeros_like(raw_cos), raw_cos),
    )
    return c_adj


@torch.inference_mode()
def _hmm_filter_occ_adaptive(
    occ_logits: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    pin_t0_visible: bool = True,
) -> torch.Tensor:
    """Gen 9 Eval-v3 (`#813` §2.1): Strictly-causal Forward-Only correlation-adaptive 2-state HMM filter.

    Zero backward smoothing pass -> guaranteed 100% strictly causal!
    Adapts self-transition stay probabilities per `(b, t)` from `c_adj(b, t)`:
      - `u = clamp((c_adj - 0.55) / 0.35, 0, 1)`
      - `stay_vis = 0.50 + 0.38 * u` in `[0.50, 0.88]` (low across SA-V jumps / scene cuts, high on smooth video)
      - `stay_abs = 0.50 + 0.25 * u` in `[0.50, 0.75]`
    """
    occ_2d = occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits
    B, T = int(occ_2d.shape[0]), int(occ_2d.shape[1])
    p_raw = torch.sigmoid(occ_2d.float()).clamp(1e-5, 1.0 - 1e-5)
    u = ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    stay_vis = 0.50 + 0.38 * u
    stay_abs = 0.50 + 0.25 * u

    p_hmm = torch.empty((B, T), device=occ_logits.device, dtype=torch.float32)
    p_prev = torch.ones((B,), device=occ_logits.device, dtype=torch.float32) if pin_t0_visible else p_raw[:, 0]
    p_hmm[:, 0] = p_prev
    for t in range(1, T):
        sv_t = stay_vis[:, t]
        sa_t = stay_abs[:, t]
        prior_v = p_prev * sv_t + (1.0 - p_prev) * (1.0 - sa_t)
        e_t = p_raw[:, t]
        num = prior_v * e_t
        den = num + (1.0 - prior_v) * (1.0 - e_t)
        p_prev = (num / den.clamp_min(1e-12)).clamp(0.0, 1.0)
        p_hmm[:, t] = p_prev
    return p_hmm


@torch.inference_mode()
def _apply_hmm_bayes_v2_gate(
    mask_logits: torch.Tensor,
    p_hmm: torch.Tensor,
    c_adj: torch.Tensor,
    *,
    gamma: float = 0.35,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Gen 9 Eval-v3 (`#813` §2.2-2.3 + `#853` smooth-clip guard): Strictly-causal Adaptive Empty Gate + Knee-HMM.

    Gates the Dual-Evidence Hard-Empty rule strictly on cut/jump steps (`u < 0.55`).
    On smooth steps (`u >= 0.55`, e.g. 98.8%-visible Custom Val), falls cleanly to standard
    Knee-HMM (`tau_vis = 0.70`, zero hard-empty deletions).
    """
    B, T, _, H, W = mask_logits.shape
    p_mask = torch.sigmoid(mask_logits.float())
    u = ((c_adj.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    is_jump = u < 0.55
    tau_vis = torch.where(is_jump, 0.85 - 0.15 * u, torch.full_like(u, 0.70))
    tau_hard = 0.52 - 0.14 * u     # 0.44..0.52 on jump steps (u < 0.55)

    k_peak = min(16, max(1, H * W))
    p_peak = p_mask.reshape(B, T, H * W).topk(k_peak, dim=-1).values.mean(dim=-1)  # (B, T)
    is_empty = is_jump & ((p_hmm < tau_hard) | ((p_hmm < 0.58) & (p_peak < 0.82)))
    if T > 0:
        is_empty[:, 0] = False

    knee = (p_hmm / tau_vis.clamp_min(1e-6)).clamp(0.0, 1.0).pow(float(gamma))
    pred = ((knee.view(B, T, 1, 1, 1) * p_mask) >= float(threshold)) & (~is_empty.view(B, T, 1, 1, 1))
    if T > 0:
        pred[:, 0] = p_mask[:, 0] >= float(threshold)
    return pred


@torch.inference_mode()
def _eval_sam2long_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,
    mask_logits_1: torch.Tensor,
    occ_logits_1: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    min_area: float = 64.0,
    min_fg_conf: float = 0.72,
    min_occ: float = 0.80,
    return_occ: bool = False,
    tta_hflip: bool = False,
    tta_batch_2x: bool = False,
    tta_max_batch: int = 8,
    tta_fusion: str = "prob_mean",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor | None]:
    """Gen 6D Mode B: Vectorized 2-pass `SAM2Long-v2` mid-clip re-anchor + `B_tree=2` path-scored rollout (`#563` 1F + `#582`).

    Fixes `#582` A & B:
      - Raises tiny-mask re-anchor floor `16 -> 64 px` + requires `fg_conf >= 0.72` and `occ_p1 >= 0.80`.
      - Vectorizes candidate anchor selection to ONE `(B,)` D2H read (eliminating `144` `.item()` syncs at `B=16`).
      - Blends Pass-2 `occ_2` with Pass-1 `occ_1` using the exact same path weight `w2` when `return_occ=True`.
    """
    B, T, _, H, W = mask_logits_1.shape
    if T < 4:
        return (mask_logits_1, occ_logits_1) if return_occ else mask_logits_1

    probs_1 = torch.sigmoid(mask_logits_1.float())  # (B, T, 1, H, W)
    if occ_logits_1 is not None:
        occ_p1 = torch.sigmoid(occ_logits_1.float()).squeeze(-1)  # (B, T)
    else:
        occ_p1 = torch.ones((B, T), device=mask_logits_1.device, dtype=torch.float32)

    cand_ts = [t for t in (2, 3, 4) if t <= T - 2]
    if not cand_ts:
        return (mask_logits_1, occ_logits_1) if return_occ else mask_logits_1

    # Vectorized candidate scoring across all B clips and candidate mid-frames (1 tiny D2H copy!)
    cand_idx_t = torch.tensor(cand_ts, device=frames.device, dtype=torch.long)
    pm_cand = probs_1.index_select(1, cand_idx_t)[:, :, 0]        # (B, C, H, W)
    op_cand = occ_p1.index_select(1, cand_idx_t)                  # (B, C)
    fg_cand = pm_cand >= 0.5
    area_cand = fg_cand.sum(dim=(-2, -1)).float()                 # (B, C)
    fg_conf_cand = (pm_cand * fg_cand.float()).sum(dim=(-2, -1)) / area_cand.clamp_min(1.0)
    peak_cand = pm_cand.amax(dim=(-2, -1))
    valid_cand = (op_cand >= float(min_occ)) & (area_cand >= float(min_area)) & (fg_conf_cand >= float(min_fg_conf))
    scores = torch.where(valid_cand, op_cand * peak_cand, torch.full_like(op_cand, -1.0))
    best_sc, best_ci = scores.max(dim=1)                          # (B,)
    best_t_vec = torch.where(best_sc >= 0.0, cand_idx_t[best_ci], torch.full_like(best_ci, -1))
    best_t_cpu = best_t_vec.cpu().tolist()

    groups: dict[int, list[int]] = {}
    for b, tc in enumerate(best_t_cpu):
        if tc > 0:
            groups.setdefault(int(tc), []).append(b)

    if not groups:
        return (mask_logits_1, occ_logits_1) if return_occ else mask_logits_1

    out_logits = mask_logits_1.clone()
    out_occ = occ_logits_1.clone() if (return_occ and occ_logits_1 is not None) else None
    for t_mid, b_list in groups.items():
        idx_t = torch.tensor(b_list, device=frames.device, dtype=torch.long)
        fr_sub = frames.index_select(0, idx_t)[:, t_mid:].contiguous()  # (K, T - t_mid, 3, H, W)
        pm_sub = (probs_1.index_select(0, idx_t)[:, t_mid] >= 0.5).to(dtype=frames.dtype).contiguous()
        logits_2, occ_2, _, _ = _eval_model_forward_tta(
            eval_model,
            fr_sub,
            pm_sub,
            amp_ctx_factory,
            tta_hflip=tta_hflip,
            batch_2x=tta_batch_2x,
            max_batch=tta_max_batch,
            fusion_mode=tta_fusion,
            clamp_val=tta_clamp,
            conf_beta=tta_conf_beta,
        )
        probs_2 = torch.sigmoid(logits_2.float())
        occ_p2 = (
            torch.sigmoid(occ_2.float()).squeeze(-1)
            if occ_2 is not None
            else torch.ones((len(b_list), T - t_mid), device=frames.device, dtype=torch.float32)
        )

        # B_tree=2 cumulative path score: sum_{t=t_mid+1..T-1} occ_prob_t * soft_IoU(p_{t-1}, p_t)
        p1_sub = probs_1.index_select(0, idx_t)[:, t_mid:]  # (K, T - t_mid, 1, H, W)
        op1_sub = occ_p1.index_select(0, idx_t)[:, t_mid:]

        def _path_score(p_seq: torch.Tensor, op_seq: torch.Tensor) -> torch.Tensor:
            if p_seq.shape[1] <= 1:
                return torch.zeros(p_seq.shape[0], device=p_seq.device, dtype=torch.float32)
            a = p_seq[:, :-1]
            b_ = p_seq[:, 1:]
            inter = (a * b_).sum(dim=(-3, -2, -1))
            union = (a + b_ - a * b_).sum(dim=(-3, -2, -1)).clamp_min(1e-4)
            return (op_seq[:, 1:] * (inter / union)).sum(dim=1)

        s1 = _path_score(p1_sub, op1_sub)
        s2 = _path_score(probs_2, occ_p2)
        w2_base = torch.sigmoid(2.0 * (s2 - s1))
        w2 = w2_base.view(len(b_list), 1, 1, 1, 1).to(dtype=out_logits.dtype)
        l1_tail = mask_logits_1.index_select(0, idx_t)[:, t_mid + 1 :]
        l2_tail = logits_2[:, 1:].to(dtype=out_logits.dtype)
        blended = (1.0 - w2) * l1_tail + w2 * l2_tail
        out_logits[idx_t, t_mid + 1 :] = blended
        if out_occ is not None and occ_2 is not None and occ_logits_1 is not None:
            o1_tail = occ_logits_1.index_select(0, idx_t)[:, t_mid + 1 :]
            o2_tail = occ_2[:, 1:].to(dtype=out_occ.dtype)
            w2_occ = w2_base.view(len(b_list), *([1] * (o1_tail.ndim - 1))).to(dtype=out_occ.dtype)
            out_occ[idx_t, t_mid + 1 :] = (1.0 - w2_occ) * o1_tail + w2_occ * o2_tail
    return (out_logits, out_occ) if return_occ else out_logits


def _swa_key_to_frac(
    key: str | None,
    swa_start_fracs: dict[str, float] | None = None,
) -> tuple[float | None, float | None]:
    """Convert SWA key (e.g. `'swa_90'`) into `(start_frac, tail_frac)` (e.g. `(0.90, 0.10)`)."""
    if not key:
        return None, None
    if swa_start_fracs and key in swa_start_fracs:
        sf = float(swa_start_fracs[key])
        return round(sf, 6), round(1.0 - sf, 6)
    if isinstance(key, str) and key.startswith("swa_"):
        suffix = key[4:].strip()
        try:
            sf = float(suffix)
            if sf > 1.0:
                sf = sf / 100.0
            if 0.0 < sf < 1.0:
                return round(sf, 6), round(1.0 - sf, 6)
        except ValueError:
            return None, None
    return None, None


def _mask_bbox_and_center(mask_hw: torch.Tensor) -> tuple[int, int, int, int, float, float] | None:
    ys, xs = torch.where(mask_hw)
    if ys.numel() == 0:
        return None
    y0 = int(ys.min().item())
    y1 = int(ys.max().item())
    x0 = int(xs.min().item())
    x1 = int(xs.max().item())
    cy = float(ys.float().mean().item())
    cx = float(xs.float().mean().item())
    return (y0, y1, x0, x1, cy, cx)


def _compute_roi_crop_box(
    cy: float,
    cx: float,
    bh: int,
    bw: int,
    base_size: int,
    H: int,
    W: int,
) -> tuple[int, int, int, int]:
    """Compute a square `[y0, y1) x [x0, x1)` ROI crop clamped to `[0, H] x [0, W]`."""
    min_hw = min(int(H), int(W))
    need_s = int(math.ceil((2.5 * float(max(1, bh, bw))) / 16.0) * 16)
    s = max(int(base_size), need_s, 32)
    s = int(math.ceil(s / 16.0) * 16)
    s = min(s, min_hw)
    y0 = int(round(cy - float(s) / 2.0))
    x0 = int(round(cx - float(s) / 2.0))
    y0 = max(0, min(int(H) - s, y0))
    x0 = max(0, min(int(W) - s, x0))
    return (y0, y0 + s, x0, x0 + s)


def _make_cosine_feather_2d(
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    H: int,
    W: int,
    feather_px: int,
    device: torch.device,
) -> torch.Tensor:
    """Build `(y1-y0, x1-x0)` cosine feather mask tapering only interior crop seams."""
    sh = y1 - y0
    sw = x1 - x0
    wy = torch.ones(sh, device=device, dtype=torch.float32)
    wx = torch.ones(sw, device=device, dtype=torch.float32)
    fy = min(max(0, int(feather_px)), sh // 4)
    fx = min(max(0, int(feather_px)), sw // 4)
    if fy > 0:
        ramp_y = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(fy, device=device, dtype=torch.float32) + 0.5) / float(fy)))
        if y0 > 0:
            wy[:fy] = ramp_y
        if y1 < H:
            wy[sh - fy :] = ramp_y.flip(0)
    if fx > 0:
        ramp_x = 0.5 * (1.0 - torch.cos(math.pi * (torch.arange(fx, device=device, dtype=torch.float32) + 0.5) / float(fx)))
        if x0 > 0:
            wx[:fx] = ramp_x
        if x1 < W:
            wx[sw - fx :] = ramp_x.flip(0)
    return wy[:, None] * wx[None, :]


def _upsample_prompt_crop(prompt_crop_11hw: torch.Tensor, target_hw: tuple[int, int]) -> torch.Tensor:
    """Upsample a `(1, 1, sh, sw)` binary prompt crop to `(1, H, W)` without dropping 1-pixel masks."""
    up = F.interpolate(prompt_crop_11hw.float(), size=target_hw, mode="bilinear", align_corners=False)
    up_bin = (up >= 0.5).to(dtype=prompt_crop_11hw.dtype)
    if float(prompt_crop_11hw.sum().item()) >= 0.5 and float(up_bin.sum().item()) < 0.5:
        up_nn = F.interpolate(prompt_crop_11hw.float(), size=target_hw, mode="nearest")
        up_bin = (up_nn >= 0.5).to(dtype=prompt_crop_11hw.dtype)
    return up_bin[0]


@torch.inference_mode()
def _eval_roi_zoom_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    mode: str = "causal_chunked",
    area_thresh: float = 0.005,
    crop_size_tiny: int = 256,
    crop_size_ultra: int = 192,
    ultra_area_thresh: float = 0.0005,
    blend_alpha: float = 0.85,
    border_reject_frac: float = 0.35,
    feather_px: int = 8,
    return_occ: bool = True,
    return_debug: bool = False,
    use_v2_tiers: bool = False,
    use_v2_chunk2_anchor: bool = False,
    c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    orig_c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None,
    tta_hflip: bool = False,
    tta_batch_2x: bool = False,
    tta_max_batch: int = 8,
    tta_fusion: str = "prob_mean",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
    guard4_iou_thresh: float = 0.0,
) -> Any:
    """Training-free strictly-causal tiny-object `ROI-Zoom` / `ROI-Zoom-v2` eval pass (`#644` §1.2, `#722` Pillar 1).

    Triggers strictly from the `t=0` prompt mask (`0 < area_frac < area_thresh`, default `0.5%`),
    runs a strictly causal 2-chunk zoom (`[0..3]` from `t=0` prompt, then re-centered `[4..T-1]`
    from causal `t <= 3` predictions ONLY — zero peeking at `t' > t`), and pastes back via
    frame-wise `ROI-Guard` (border-touch, out-of-box jump, and false-occlusion rejection) with
    8px cosine feathering. Never mutates `base_mask_logits` or `base_occ_logits`.

    When `use_v2_tiers=True`, uses 3-tier adaptive crop size & blend alpha from `t=0` area:
      - `af < ultra_area_thresh` (default `0.0020`): `(192, 0.85)`
      - `af < 0.0050`: `(256, 0.85)`
      - `af < 0.0100`: `(320, 0.70)`
      - `af >= 0.0100`: `(352, 0.60)`
    When `use_v2_chunk2_anchor=True`, scores `cand_t in {1..t_split}` via `occ_p * peak_prob`
    (`occ_p >= 0.70, fg_conf >= 0.65, area >= 8`) and falls back to `t=0` GT prompt + `1.25x`
    expanded `c1_box` when occluded across Chunk 1.
    When `c1_cache` is provided, reuses identical `(b, box1)` Chunk-1 outputs without running
    duplicate forwards.
    """
    B, T, _, H, W = base_mask_logits.shape
    if B == 0 or T < 2:
        if return_debug:
            return (
                base_mask_logits,
                base_occ_logits,
                {"chunk1_boxes": {}, "chunk2_boxes": {}, "accepted": {}, "c1_cache_hits": 0, "c2_anchor_t": {}},
            )
        return (base_mask_logits, base_occ_logits) if return_occ else base_mask_logits

    mode_l = str(mode or "causal_chunked").strip().lower()
    if mode_l not in ("causal_chunked", "causal_coarse_guided"):
        raise ValueError(f"Unsupported roi_zoom_mode={mode!r}; expected 'causal_chunked' or 'causal_coarse_guided'")

    prompt_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_bool = prompt_4d[:, 0] > 0.5  # (B, H, W)
    area_px = p0_bool.sum(dim=(-2, -1)).float()
    area_frac = area_px / float(max(1, H * W))
    active_mask = (area_px >= 1.0) & (area_frac < float(area_thresh))
    active_indices: list[int] = [int(i) for i in active_mask.nonzero(as_tuple=False).flatten().cpu().tolist()]

    debug_info: dict[str, Any] = {
        "chunk1_boxes": {},
        "chunk2_boxes": {},
        "accepted": {},
        "c1_cache_hits": 0,
        "c2_anchor_t": {},
    }
    if not active_indices:
        if return_debug:
            return (base_mask_logits, base_occ_logits, debug_info)
        return (base_mask_logits, base_occ_logits) if return_occ else base_mask_logits

    out_logits = base_mask_logits.clone()
    out_occ = base_occ_logits.clone() if (return_occ and base_occ_logits is not None) else None
    t_split = min(3, T - 1)

    def _occ_prob_scalar(occ_t: torch.Tensor | None, b_idx: int, t_idx: int) -> float:
        if occ_t is None:
            return 1.0
        val = occ_t[b_idx, t_idx]
        return float(torch.sigmoid(val.float().reshape(())).item())

    def _paste_roi_frame(
        b_idx: int,
        t_idx: int,
        box: tuple[int, int, int, int],
        roi_logits_11hw: torch.Tensor,
        roi_occ_logit: float | None,
        *,
        alpha_override: float | None = None,
    ) -> bool:
        y0, y1, x0, x1 = box
        sh, sw = y1 - y0, x1 - x0
        roi_crop = F.interpolate(
            roi_logits_11hw.float(), size=(sh, sw), mode="bilinear", align_corners=False
        )[0, 0]
        roi_bin = roi_crop > 0.0
        roi_area = float(roi_bin.sum().item())

        # Guard 1: reject crops where >35% of predicted foreground sits on an interior crop border
        if roi_area > 0.0:
            bw_strip = min(2, sh, sw)
            bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
            if y0 > 0:
                bmask[:bw_strip, :] = True
            if y1 < H:
                bmask[sh - bw_strip :, :] = True
            if x0 > 0:
                bmask[:, :bw_strip] = True
            if x1 < W:
                bmask[:, sw - bw_strip :] = True
            if bool(bmask.any().item()):
                border_fg = float((roi_bin & bmask).sum().item())
                if (border_fg / roi_area) > float(border_reject_frac):
                    return False

        # Guard 2: reject when Pass-1 full-frame confidently tracks the object OUTSIDE the ROI box
        base_bin = base_mask_logits[b_idx, t_idx, 0] > 0.0
        base_total = float(base_bin.sum().item())
        base_inside = float(base_bin[y0:y1, x0:x1].sum().item())
        if base_total >= 16.0 and (base_inside / base_total) < 0.25:
            return False

        # Guard 3: false-occlusion guard (Pass-1 sees visible object inside box, ROI predicts empty)
        base_occ_p = _occ_prob_scalar(base_occ_logits, b_idx, t_idx)
        if base_occ_p >= 0.65 and base_inside >= 4.0 and roi_area == 0.0:
            return False

        eff_alpha = float(blend_alpha if alpha_override is None else alpha_override)
        w2d = _make_cosine_feather_2d(y0, y1, x0, x1, H, W, feather_px, frames.device)
        eff_w = eff_alpha * w2d
        base_crop = base_mask_logits[b_idx, t_idx, 0, y0:y1, x0:x1].float()
        blended = (1.0 - eff_w) * base_crop + eff_w * roi_crop
        out_logits[b_idx, t_idx, 0, y0:y1, x0:x1] = blended.to(dtype=out_logits.dtype)
        if out_occ is not None and roi_occ_logit is not None and base_occ_logits is not None:
            w_occ = 0.5 * eff_alpha
            b_occ_f = base_occ_logits[b_idx, t_idx].float()
            out_occ[b_idx, t_idx] = ((1.0 - w_occ) * b_occ_f + w_occ * float(roi_occ_logit)).to(dtype=out_occ.dtype)
        return True

    # ---- Chunk 1: strictly frames [0 .. t_split], crop box strictly from t=0 prompt ONLY! ----
    c1_boxes: dict[int, tuple[int, int, int, int]] = {}
    c1_base_s: dict[int, int] = {}
    c1_alpha: dict[int, float] = {}
    c1_miss_frames_list: list[torch.Tensor] = []
    c1_miss_prompt_list: list[torch.Tensor] = []
    c1_miss_b: list[int] = []
    c1_valid_b: list[int] = []
    c1_results: dict[int, tuple[torch.Tensor, torch.Tensor | None]] = {}

    for b in active_indices:
        bb = _mask_bbox_and_center(p0_bool[b])
        if bb is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb
        af = float(area_frac[b].item())
        if use_v2_tiers:
            if af < float(ultra_area_thresh):
                base_s, alpha_b = int(crop_size_ultra), 0.85
            elif af < 0.0050:
                base_s, alpha_b = int(crop_size_tiny), 0.85
            elif af < 0.0100:
                base_s, alpha_b = 320, 0.70
            else:
                base_s, alpha_b = 352, 0.60
        else:
            base_s = int(crop_size_ultra) if af < float(ultra_area_thresh) else int(crop_size_tiny)
            alpha_b = float(blend_alpha)
        box1 = _compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        y0, y1, x0, x1 = box1
        c1_boxes[b] = box1
        c1_base_s[b] = base_s
        c1_alpha[b] = alpha_b
        debug_info["chunk1_boxes"][b] = box1
        c1_valid_b.append(b)

        cache_key: Any = (b, box1, "tta_hflip") if tta_hflip else (b, box1)
        if c1_cache is not None and cache_key in c1_cache:
            c1_results[b] = c1_cache[cache_key]
            debug_info["c1_cache_hits"] = int(debug_info["c1_cache_hits"]) + 1
            continue

        fr_crop = frames[b, : t_split + 1, :, y0:y1, x0:x1]  # (t_split+1, 3, sh, sw)
        fr_up = F.interpolate(fr_crop.float(), size=(H, W), mode="bilinear", align_corners=False).to(dtype=frames.dtype)
        pm_crop = prompt_4d[b : b + 1, :, y0:y1, x0:x1]
        pm_up = _upsample_prompt_crop(pm_crop, (H, W)).to(dtype=frames.dtype)
        c1_miss_frames_list.append(fr_up)
        c1_miss_prompt_list.append(pm_up)
        c1_miss_b.append(b)

    if not c1_valid_b:
        if return_debug:
            return (base_mask_logits, base_occ_logits, debug_info)
        return (base_mask_logits, base_occ_logits) if return_occ else base_mask_logits

    if c1_miss_b:
        # Gen 9 (`#808` §5.2): Split Chunk-1 misses into those with warm `orig_c1_cache` (50% fewer calls!) vs cold misses
        orig_hit_pos: list[int] = []
        cold_pos: list[int] = []
        for idx_m, b in enumerate(c1_miss_b):
            if tta_hflip and orig_c1_cache is not None and (b, c1_boxes[b]) in orig_c1_cache:
                orig_hit_pos.append(idx_m)
            else:
                cold_pos.append(idx_m)
        if orig_hit_pos:
            fr_oh = torch.stack([c1_miss_frames_list[p] for p in orig_hit_pos], dim=0).contiguous()
            pm_oh = torch.stack([c1_miss_prompt_list[p] for p in orig_hit_pos], dim=0).contiguous()
            assert orig_c1_cache is not None
            orig_z_list = [orig_c1_cache[(c1_miss_b[p], c1_boxes[c1_miss_b[p]])][0] for p in orig_hit_pos]
            orig_o_list = [orig_c1_cache[(c1_miss_b[p], c1_boxes[c1_miss_b[p]])][1] for p in orig_hit_pos]
            orig_z_t = torch.stack(orig_z_list, dim=0)
            orig_o_t = torch.stack(orig_o_list, dim=0) if all(o is not None for o in orig_o_list) else None
            logits_oh, occ_oh, _, _ = _eval_model_forward_tta(
                eval_model,
                fr_oh,
                pm_oh,
                amp_ctx_factory,
                tta_hflip=True,
                batch_2x=tta_batch_2x,
                max_batch=tta_max_batch,
                fusion_mode=tta_fusion,
                clamp_val=tta_clamp,
                conf_beta=tta_conf_beta,
                orig_out=(orig_z_t, orig_o_t),
            )
            debug_info["c1_cache_hits"] = int(debug_info["c1_cache_hits"]) + len(orig_hit_pos)
            for k_idx, p in enumerate(orig_hit_pos):
                b = c1_miss_b[p]
                res_pair = (
                    logits_oh[k_idx].detach(),
                    occ_oh[k_idx].detach() if occ_oh is not None else None,
                )
                c1_results[b] = res_pair
                if c1_cache is not None:
                    c1_cache[(b, c1_boxes[b], "tta_hflip")] = res_pair
        if cold_pos:
            fr_c1 = torch.stack([c1_miss_frames_list[p] for p in cold_pos], dim=0).contiguous()
            pm_c1 = torch.stack([c1_miss_prompt_list[p] for p in cold_pos], dim=0).contiguous()
            logits_c1, occ_c1, _, _ = _eval_model_forward_tta(
                eval_model,
                fr_c1,
                pm_c1,
                amp_ctx_factory,
                tta_hflip=tta_hflip,
                batch_2x=tta_batch_2x,
                max_batch=tta_max_batch,
                fusion_mode=tta_fusion,
                clamp_val=tta_clamp,
                conf_beta=tta_conf_beta,
            )
            for k_idx, p in enumerate(cold_pos):
                b = c1_miss_b[p]
                res_pair = (
                    logits_c1[k_idx].detach(),
                    occ_c1[k_idx].detach() if occ_c1 is not None else None,
                )
                c1_results[b] = res_pair
                if c1_cache is not None:
                    c1_cache[(b, c1_boxes[b], "tta_hflip") if tta_hflip else (b, c1_boxes[b])] = res_pair

    for b in c1_valid_b:
        b_logits_c1, b_occ_c1 = c1_results[b]
        acc_frames: list[int] = []
        for t in range(1, t_split + 1):
            roi_occ_v = (
                float(b_occ_c1[t].float().reshape(()).item())
                if b_occ_c1 is not None
                else None
            )
            if _paste_roi_frame(
                b,
                t,
                c1_boxes[b],
                b_logits_c1[t : t + 1],
                roi_occ_v,
                alpha_override=c1_alpha[b],
            ):
                acc_frames.append(t)
        debug_info["accepted"][b] = acc_frames

    # ---- Chunk 2: frames [t_split+1 .. T-1], box re-centered strictly from t <= t_split ONLY! ----
    if T > t_split + 1:
        c2_boxes: dict[int, tuple[int, int, int, int]] = {}
        c2_frames_list: list[torch.Tensor] = []
        c2_prompt_list: list[torch.Tensor] = []
        c2_valid_b: list[int] = []
        tail_ts = list(range(t_split + 1, T))

        for b in c1_valid_b:
            # Causal re-center strictly from frames <= t_split (NEVER inspecting t > t_split!)
            src_logits = out_logits if mode_l == "causal_chunked" else base_mask_logits
            src_occ = out_occ if (mode_l == "causal_chunked" and out_occ is not None) else base_occ_logits
            anchor_t = 0
            anchor_bb: tuple[int, int, int, int, float, float] | None = None
            if use_v2_chunk2_anchor:
                best_sc = -1.0
                for cand_t in range(1, t_split + 1):
                    occ_p = _occ_prob_scalar(src_occ, b, cand_t)
                    if occ_p < 0.70:
                        continue
                    pm_c = torch.sigmoid(src_logits[b, cand_t, 0].float())
                    fg_c = pm_c >= 0.5
                    area_c = float(fg_c.sum().item())
                    if area_c < 8.0:
                        continue
                    fg_conf_c = float((pm_c * fg_c.float()).sum().item()) / area_c
                    if fg_conf_c < 0.65:
                        continue
                    peak_c = float(pm_c.amax().item())
                    sc_c = occ_p * peak_c
                    if sc_c > best_sc:
                        cand_bb = _mask_bbox_and_center(fg_c)
                        if cand_bb is not None:
                            best_sc = sc_c
                            anchor_t = cand_t
                            anchor_bb = cand_bb
            else:
                for cand_t in range(t_split, 0, -1):
                    if _occ_prob_scalar(src_occ, b, cand_t) < 0.5:
                        continue
                    cand_mask = src_logits[b, cand_t, 0] > 0.0
                    if float(cand_mask.sum().item()) >= 4.0:
                        anchor_bb = _mask_bbox_and_center(cand_mask)
                        if anchor_bb is not None:
                            anchor_t = cand_t
                            break

            if anchor_bb is not None:
                ay0, ay1, ax0, ax1, acy, acx = anchor_bb
                box2 = _compute_roi_crop_box(acy, acx, ay1 - ay0 + 1, ax1 - ax0 + 1, c1_base_s[b], H, W)
            elif use_v2_chunk2_anchor:
                # Occluded across Chunk 1: fall back cleanly to t=0 GT prompt with 1.25x expanded c1_box!
                cy0_1, cy1_1, cx0_1, cx1_1 = c1_boxes[b]
                c_y = 0.5 * float(cy0_1 + cy1_1)
                c_x = 0.5 * float(cx0_1 + cx1_1)
                exp_s = min(min(int(H), int(W)), int(math.ceil((1.25 * float(cy1_1 - cy0_1)) / 16.0) * 16))
                box2 = _compute_roi_crop_box(c_y, c_x, 1, 1, exp_s, H, W)
            else:
                box2 = c1_boxes[b]
            y0, y1, x0, x1 = box2
            c2_boxes[b] = box2
            debug_info["chunk2_boxes"][b] = box2
            debug_info["c2_anchor_t"][b] = int(anchor_t)

            # Prefer clean t=0 GT prompt whenever >=90% of t=0 prompt lies inside box2; else causal anchor_t mask!
            p0_tot = float(p0_bool[b].sum().item())
            p0_in = float(p0_bool[b, y0:y1, x0:x1].sum().item())
            if anchor_t == 0 or (p0_in >= 1.0 and p0_in >= 0.90 * p0_tot):
                anc_frame_crop = frames[b, 0:1, :, y0:y1, x0:x1]
                anc_prompt_crop = prompt_4d[b : b + 1, :, y0:y1, x0:x1]
            else:
                anc_frame_crop = frames[b, anchor_t : anchor_t + 1, :, y0:y1, x0:x1]
                anc_prompt_crop = (src_logits[b : b + 1, anchor_t, :, y0:y1, x0:x1] > 0.0).to(dtype=frames.dtype)

            tail_crop = frames[b, t_split + 1 :, :, y0:y1, x0:x1]
            seq_crop = torch.cat([anc_frame_crop, tail_crop], dim=0)  # (1 + len(tail_ts), 3, sh, sw)
            seq_up = F.interpolate(seq_crop.float(), size=(H, W), mode="bilinear", align_corners=False).to(
                dtype=frames.dtype
            )
            pm2_up = _upsample_prompt_crop(anc_prompt_crop, (H, W)).to(dtype=frames.dtype)
            c2_frames_list.append(seq_up)
            c2_prompt_list.append(pm2_up)
            c2_valid_b.append(b)

        if c2_valid_b:
            fr_c2 = torch.stack(c2_frames_list, dim=0).contiguous()
            pm_c2 = torch.stack(c2_prompt_list, dim=0).contiguous()
            logits_c2, occ_c2, _, _ = _eval_model_forward_tta(
                eval_model,
                fr_c2,
                pm_c2,
                amp_ctx_factory,
                tta_hflip=tta_hflip,
                batch_2x=tta_batch_2x,
                max_batch=tta_max_batch,
                fusion_mode=tta_fusion,
                clamp_val=tta_clamp,
                conf_beta=tta_conf_beta,
            )

            for k_idx, b in enumerate(c2_valid_b):
                for j_idx, t in enumerate(tail_ts):
                    roi_occ_v = (
                        float(occ_c2[k_idx, 1 + j_idx].float().reshape(()).item())
                        if occ_c2 is not None
                        else None
                    )
                    if _paste_roi_frame(
                        b,
                        t,
                        c2_boxes[b],
                        logits_c2[k_idx : k_idx + 1, 1 + j_idx],
                        roi_occ_v,
                        alpha_override=c1_alpha[b],
                    ):
                        debug_info["accepted"][b].append(t)

    if return_debug:
        return (out_logits, out_occ, debug_info)
    return (out_logits, out_occ) if return_occ else out_logits


@torch.inference_mode()
def _eval_roi_zoom_v3_batch(
    eval_model: nn.Module,
    frames: torch.Tensor,
    prompt: torch.Tensor,
    base_mask_logits: torch.Tensor,
    base_occ_logits: torch.Tensor | None,
    amp_ctx_factory: Callable[[], Any],
    *,
    mode: str = "causal_chunked",
    area_thresh: float | None = None,
    smooth_area_thresh: float = 0.005,
    jump_area_thresh: float = 0.010,
    smooth_u_thresh: float = 0.55,
    c_adj: torch.Tensor | None = None,
    ultra_area_thresh: float = 0.0005,
    mid_area_thresh: float = 0.0050,
    border_reject_frac: float = 0.35,
    feather_px: int = 8,
    tta_hflip: bool = False,
    tta_batch_2x: bool = True,
    tta_max_batch: int = 8,
    tta_fusion: str = "conf_clamped",
    tta_clamp: float = 5.0,
    tta_conf_beta: float = 2.0,
    guard4_iou_thresh: float = 0.20,
    return_occ: bool = True,
    return_debug: bool = False,
) -> Any:
    """Gen 9 Eval-v3 (`#813` §3 + `#853` + `ASTRA P1-8`): Strictly-Causal Pass-1-Tracked `ROI-Zoom-v3`.

    Keeps `a0 < 0.005` on smooth steps (`u >= 0.55`), widening to `a0 < 0.010` strictly on
    cut/jump steps (`u < 0.55`), preserving 100% strict causality (frame `t`'s crop box, route
    selection, & paste gate depend ONLY on `t=0` GT prompt, adjacent-frame `(t-1, t)` correlation,
    & Pass-1 at `<= t`; under `mode="causal_chunked"`, blind fallback only activates for `t >= t_c1_end + 1`
    and never retroactively overwrites `t = 1..t_c1_end`).
    """
    B, T, _, H, W = base_mask_logits.shape
    debug_info: dict[str, Any] = {
        "boxes": {},
        "snapped": {},
        "accepted": {},
        "guard4_halved": 0,
        "guard5_rejected": 0,
    }
    if B == 0 or T < 2:
        if return_debug:
            return (base_mask_logits, base_occ_logits, debug_info)
        return (base_mask_logits, base_occ_logits) if return_occ else base_mask_logits

    eff_jump_thresh = float(jump_area_thresh if area_thresh is None else area_thresh)
    eff_smooth_thresh = min(float(smooth_area_thresh), eff_jump_thresh)
    c_adj_eff = c_adj if c_adj is not None else _compute_causal_adj_frame_corr(frames)
    u_bt = ((c_adj_eff.float() - 0.55) / 0.35).clamp(0.0, 1.0)
    u_bt_cpu = u_bt.detach().cpu()

    prompt_4d = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
    p0_bool = prompt_4d[:, 0] > 0.5  # (B, H, W)
    area_px = p0_bool.sum(dim=(-2, -1)).float()
    area_frac = area_px / float(max(1, H * W))
    has_jump_clip = (u_bt[:, 1:] < float(smooth_u_thresh)).any(dim=1)
    active_mask = (area_px >= 1.0) & (
        (area_frac < eff_smooth_thresh) | ((area_frac < eff_jump_thresh) & has_jump_clip)
    )
    active_indices: list[int] = [int(i) for i in active_mask.nonzero(as_tuple=False).flatten().cpu().tolist()]
    if not active_indices:
        if return_debug:
            return (base_mask_logits, base_occ_logits, debug_info)
        return (base_mask_logits, base_occ_logits) if return_occ else base_mask_logits

    out_logits = base_mask_logits.clone()
    out_occ = base_occ_logits.clone() if (return_occ and base_occ_logits is not None) else None

    def _occ_p_scalar(occ_t: torch.Tensor | None, b_idx: int, t_idx: int) -> float:
        if occ_t is None:
            return 1.0
        return float(torch.sigmoid(occ_t[b_idx, t_idx].float().reshape(())).item())

    valid_b: list[int] = []
    blind_fallback_b: list[int] = []
    tube_frames_list: list[torch.Tensor] = []
    tube_prompts_list: list[torch.Tensor] = []
    boxes_by_b: dict[int, list[tuple[int, int, int, int]]] = {}
    snapped_by_b: dict[int, list[bool]] = {}
    alpha_by_b: dict[int, float] = {}
    af_by_b: dict[int, float] = {}
    t_c1_end = min(3, T - 1)

    for b in active_indices:
        bb0 = _mask_bbox_and_center(p0_bool[b])
        if bb0 is None:
            continue
        by0, by1, bx0, bx1, cy0, cx0 = bb0
        af = float(area_frac[b].item())
        af_by_b[b] = af
        if af < float(ultra_area_thresh):
            base_s, alpha_b = 192, 0.85
        elif af < float(mid_area_thresh):
            base_s, alpha_b = 256, 0.85
        else:
            base_s, alpha_b = 320, 0.70
        box0 = _compute_roi_crop_box(cy0, cx0, by1 - by0 + 1, bx1 - bx0 + 1, base_s, H, W)
        last_box = box0
        b_boxes: list[tuple[int, int, int, int]] = [box0]
        b_snapped: list[bool] = [False]
        max_peak_c1 = 0.0

        # Strictly-causal per-frame box tracking from Pass-1 outputs at <= t (`#865` 5-line cure: 0 scale-jump!)
        for t in range(1, T):
            occ_p = _occ_p_scalar(base_occ_logits, b, t)
            pm_t = torch.sigmoid(base_mask_logits[b, t, 0].float())
            peak_t = float(pm_t.amax().item())
            if t <= t_c1_end and peak_t > max_peak_c1:
                max_peak_c1 = peak_t
            if occ_p >= 0.65 and peak_t >= 0.55:
                cand_bb = _mask_bbox_and_center(pm_t >= 0.50)
                if cand_bb is not None:
                    ty0, ty1, tx0, tx1, tcy, tcx = cand_bb
                    lcy = 0.5 * float(last_box[0] + last_box[1])
                    lcx = 0.5 * float(last_box[2] + last_box[3])
                    dist = math.hypot(tcy - lcy, tcx - lcx)
                    if dist > 0.35 * float(base_s):
                        new_box = _compute_roi_crop_box(tcy, tcx, ty1 - ty0 + 1, tx1 - tx0 + 1, base_s, H, W)
                        last_box = new_box
                        b_boxes.append(new_box)
                        b_snapped.append(True)
                    else:
                        b_boxes.append(last_box)
                        b_snapped.append(False)
                else:
                    b_boxes.append(last_box)
                    b_snapped.append(False)
            else:
                # Constant zoom scale inside T-frame tube (`#865` Bug #1 cure: zero 1.25x mid-tube scale-jump!)
                b_boxes.append(last_box)
                b_snapped.append(False)

        # Strictly-causal blind-Pass-1 fallback (`#865` §3.3 + `ASTRA P1-8`):
        # Evidence spans `t = 1..t_c1_end`, so under `mode="causal_chunked"` we NEVER retroactively
        # switch or overwrite `t = 1..t_c1_end` — every active clip stays on the tracked-tube route
        # through `t_c1_end`, and blind fallback only activates for `t >= t_c1_end + 1`!
        is_causal_mode = str(mode or "causal_chunked").strip().lower() == "causal_chunked"
        is_blind_fb = (not any(b_snapped[1 : t_c1_end + 1])) and max_peak_c1 < 0.50
        if is_blind_fb and (not is_causal_mode):
            blind_fallback_b.append(b)
            debug_info["boxes"][b] = b_boxes
            debug_info["snapped"][b] = b_snapped
            continue
        if is_blind_fb and is_causal_mode and (t_c1_end + 1 < T):
            blind_fallback_b.append(b)

        # Build single T-frame zoomed tube for clip b
        fr_t_list: list[torch.Tensor] = []
        for t in range(T):
            y0, y1, x0, x1 = b_boxes[t]
            fc = frames[b, t : t + 1, :, y0:y1, x0:x1]
            fu = F.interpolate(fc.float(), size=(H, W), mode="bilinear", align_corners=False).to(dtype=frames.dtype)
            fr_t_list.append(fu[0])
        y0_0, y1_0, x0_0, x1_0 = box0
        pm_up = _upsample_prompt_crop(prompt_4d[b : b + 1, :, y0_0:y1_0, x0_0:x1_0], (H, W)).to(dtype=frames.dtype)

        valid_b.append(b)
        tube_frames_list.append(torch.stack(fr_t_list, dim=0))
        tube_prompts_list.append(pm_up)
        boxes_by_b[b] = b_boxes
        snapped_by_b[b] = b_snapped
        alpha_by_b[b] = alpha_b
        debug_info["boxes"][b] = b_boxes
        debug_info["snapped"][b] = b_snapped

    is_causal_mode = str(mode or "causal_chunked").strip().lower() == "causal_chunked"
    blind_fallback_set = set(blind_fallback_b)

    if valid_b:
        fr_tube = torch.stack(tube_frames_list, dim=0).contiguous()  # (K, T, 3, H, W)
        pm_tube = torch.stack(tube_prompts_list, dim=0).contiguous()  # (K, 1, H, W)
        logits_tube, occ_tube, z1_tube, _, z2_unflip_tube = _eval_model_forward_tta(
            eval_model,
            fr_tube,
            pm_tube,
            amp_ctx_factory,
            tta_hflip=tta_hflip,
            batch_2x=tta_batch_2x,
            max_batch=tta_max_batch,
            fusion_mode=tta_fusion,
            clamp_val=tta_clamp,
            conf_beta=tta_conf_beta,
            return_flip=True,
        )

        for k_idx, b in enumerate(valid_b):
            acc_frames: list[int] = []
            b_boxes = boxes_by_b[b]
            b_snapped = snapped_by_b[b]
            alpha_b = alpha_by_b[b]
            af_b = af_by_b[b]
            t_tracked_end = (t_c1_end + 1) if (is_causal_mode and b in blind_fallback_set) else T
            for t in range(1, t_tracked_end):
                # Strictly-causal per-frame smooth vs jump area gate (`#853`: 0.005 smooth / 0.010 jump)
                u_bt_val = float(u_bt_cpu[b, t].item())
                frame_a0_thresh = eff_smooth_thresh if u_bt_val >= float(smooth_u_thresh) else eff_jump_thresh
                if af_b >= frame_a0_thresh:
                    continue
                y0, y1, x0, x1 = b_boxes[t]
                sh, sw = y1 - y0, x1 - x0
                roi_crop = F.interpolate(
                    logits_tube[k_idx : k_idx + 1, t].float(), size=(sh, sw), mode="bilinear", align_corners=False
                )[0, 0]
                roi_bin = roi_crop > 0.0
                roi_area = float(roi_bin.sum().item())

                # Guard 1: interior crop border-touch reject (>35%)
                if roi_area > 0.0:
                    bw_strip = min(2, sh, sw)
                    bmask = torch.zeros((sh, sw), device=roi_bin.device, dtype=torch.bool)
                    if y0 > 0:
                        bmask[:bw_strip, :] = True
                    if y1 < H:
                        bmask[sh - bw_strip :, :] = True
                    if x0 > 0:
                        bmask[:, :bw_strip] = True
                    if x1 < W:
                        bmask[:, sw - bw_strip :] = True
                    if bool(bmask.any().item()):
                        border_fg = float((roi_bin & bmask).sum().item())
                        if (border_fg / roi_area) > float(border_reject_frac):
                            continue

                # Guard 2: Pass-1 full-frame confidently tracks target OUTSIDE box
                base_bin = base_mask_logits[b, t, 0] > 0.0
                base_total = float(base_bin.sum().item())
                base_inside = float(base_bin[y0:y1, x0:x1].sum().item())
                if base_total >= 16.0 and (base_inside / base_total) < 0.25:
                    continue

                # Guard 3: false-occlusion guard
                base_occ_p = _occ_p_scalar(base_occ_logits, b, t)
                if base_occ_p >= 0.65 and base_inside >= 4.0 and roi_area == 0.0:
                    continue

                # Guard 5: snapped-tube central-70% FG consistency (`#813` §3.4)
                if b_snapped[t] and roi_area > 0.0:
                    cy_lo, cy_hi = int(round(0.15 * sh)), int(round(0.85 * sh))
                    cx_lo, cx_hi = int(round(0.15 * sw)), int(round(0.85 * sw))
                    if cy_hi > cy_lo and cx_hi > cx_lo:
                        center_fg = float(roi_bin[cy_lo:cy_hi, cx_lo:cx_hi].sum().item())
                        if (center_fg / roi_area) < 0.50:
                            debug_info["guard5_rejected"] = int(debug_info["guard5_rejected"]) + 1
                            continue

                eff_alpha = float(alpha_b)
                # Guard 4: H-Flip crop agreement (`#808` §5.2 & `#813` §3.4)
                if tta_hflip and float(guard4_iou_thresh) > 0.0:
                    b1_c = z1_tube[k_idx, t, 0] > 0.0
                    b2_c = z2_unflip_tube[k_idx, t, 0] > 0.0
                    inter_c = float((b1_c & b2_c).sum().item())
                    union_c = float((b1_c | b2_c).sum().item())
                    if union_c > 0.0 and (inter_c / union_c) < float(guard4_iou_thresh):
                        eff_alpha *= 0.5
                        debug_info["guard4_halved"] = int(debug_info["guard4_halved"]) + 1

                w2d = _make_cosine_feather_2d(y0, y1, x0, x1, H, W, feather_px, frames.device)
                eff_w = eff_alpha * w2d
                base_crop = base_mask_logits[b, t, 0, y0:y1, x0:x1].float()
                out_logits[b, t, 0, y0:y1, x0:x1] = ((1.0 - eff_w) * base_crop + eff_w * roi_crop).to(
                    dtype=out_logits.dtype
                )
                if out_occ is not None and occ_tube is not None and base_occ_logits is not None:
                    w_occ = 0.5 * eff_alpha
                    roi_occ_v = float(occ_tube[k_idx, t].float().reshape(()).item())
                    b_occ_f = base_occ_logits[b, t].float()
                    out_occ[b, t] = ((1.0 - w_occ) * b_occ_f + w_occ * roi_occ_v).to(dtype=out_occ.dtype)
                acc_frames.append(t)
            debug_info["accepted"][b] = acc_frames

    if blind_fallback_b:
        t_bf_start = (t_c1_end + 1) if is_causal_mode else 1
        if t_bf_start < T:
            bf_idx = torch.tensor(blind_fallback_b, device=frames.device, dtype=torch.long)
            bf_occ_in = base_occ_logits.index_select(0, bf_idx) if base_occ_logits is not None else None
            # Reuse Call-1 tracked-tube prefix [0..t_c1_end] via `c1_cache` (0 redundant Chunk-1 model calls;
            # box[0..t_c1_end] == box0 because blind fallback requires 0 snaps in 1..t_c1_end -> exact 2 calls!).
            bf_c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] | None = None
            if is_causal_mode and valid_b:
                bf_c1_cache = {}
                valid_pos_by_b = {b_v: k_v for k_v, b_v in enumerate(valid_b)}
                for k_bf, b in enumerate(blind_fallback_b):
                    k_v = valid_pos_by_b[b]
                    box0_b = boxes_by_b[b][0]
                    ck: Any = (k_bf, box0_b, "tta_hflip") if tta_hflip else (k_bf, box0_b)
                    bf_c1_cache[ck] = (
                        logits_tube[k_v, : t_c1_end + 1].detach(),
                        occ_tube[k_v, : t_c1_end + 1].detach() if occ_tube is not None else None,
                    )
            bf_out = _eval_roi_zoom_batch(
                eval_model,
                frames.index_select(0, bf_idx),
                prompt_4d.index_select(0, bf_idx),
                base_mask_logits.index_select(0, bf_idx),
                bf_occ_in,
                amp_ctx_factory,
                mode="causal_chunked",
                area_thresh=eff_jump_thresh,
                ultra_area_thresh=float(ultra_area_thresh),
                border_reject_frac=border_reject_frac,
                feather_px=feather_px,
                return_occ=True,
                use_v2_tiers=True,
                use_v2_chunk2_anchor=True,
                tta_hflip=tta_hflip,
                tta_batch_2x=tta_batch_2x,
                tta_max_batch=tta_max_batch,
                tta_fusion=tta_fusion,
                tta_clamp=tta_clamp,
                tta_conf_beta=tta_conf_beta,
                c1_cache=bf_c1_cache,
                return_debug=True,
            )
            bf_logits, bf_occ, bf_dbg = bf_out
            for k_bf, b in enumerate(blind_fallback_b):
                af_b = af_by_b[b]
                acc_bf: list[int] = list(debug_info["accepted"].get(b, []))
                bf_acc_set = set(bf_dbg.get("accepted", {}).get(k_bf, []))
                for t in range(t_bf_start, T):
                    u_bt_val = float(u_bt_cpu[b, t].item())
                    frame_a0_thresh = eff_smooth_thresh if u_bt_val >= float(smooth_u_thresh) else eff_jump_thresh
                    if af_b >= frame_a0_thresh:
                        continue
                    out_logits[b, t] = bf_logits[k_bf, t]
                    if out_occ is not None and bf_occ is not None:
                        out_occ[b, t] = bf_occ[k_bf, t]
                    if t in bf_acc_set:
                        acc_bf.append(t)
                debug_info["accepted"][b] = acc_bf

    if return_debug:
        return (out_logits, out_occ, debug_info)
    return (out_logits, out_occ) if return_occ else out_logits


@torch.inference_mode()
def evaluate_vos_validation(
    model: nn.Module,
    val_loader: FixedVOSValidationLoader | SyntheticVOSValLoader,
    criterion: VOSLoss,
    ctx: DistContext,
    amp_dtype: torch.dtype | None,
    *,
    dataset_names: list[str],
    threshold: float = 0.5,
    occ_gate_threshold: float = 0.0,
    occ_gate_sweep: Sequence[float] = (),
    occ_joint_gamma_sweep: Sequence[float] = (),
    eval_viterbi: bool = False,
    eval_hmm_bayes: bool = False,
    hmm_bayes_stay: float = 0.80,
    hmm_bayes_stay_vis: float | None = None,
    hmm_bayes_stay_abs: float | None = None,
    hmm_bayes_tau_vis: float = 1.0,
    hmm_bayes_gamma_sweep: Sequence[float] = (0.25, 0.35, 0.50, 0.75),
    eval_sam2long: bool = False,
    eval_roi_zoom: bool = False,
    roi_zoom_mode: str = "causal_chunked",
    roi_zoom_area_thresh: float = 0.005,
    eval_composed_s2l_rz: bool = False,
    composed_rz_area_thresh: float | None = None,
    composed_rz_ultra_thresh: float = 0.0020,
    composed_s2l_min_area: float = 256.0,
    eval_tta_hflip: bool = False,
    eval_tta_hflip_mode: str = "base",
    eval_v3: bool = False,
    eval_tta_fusion: str = "prob_mean",
    eval_tta_clamp: float = 5.0,
    eval_tta_conf_beta: float = 2.0,
    eval_tta_batch_2x: bool = False,
    eval_tta_max_batch: int = 8,
    eval_roi_guard4_iou_thresh: float = 0.20,
    eval_multiscale_640: bool = False,
    eval_ms640_weight: float = 0.65,
    eval_ms640_max_batch: int = 4,
    eval_slim_best: bool = False,
) -> dict[str, Any]:
    """Bit-exact `3.5-4.5x` fast Dual-Val (`#563` Pillars 1A-1F) + Composed `SAM2Long + Knee-HMM-Bayes` (`#582`).

    Uses `eval_eager_guard(eval_model)`, per-batch `GTBoundaryCache` (`18x -> 1x` GT convs), closed-form
    scalar bypass for all frame-level binary gates, single packed delta-skip `F.conv2d` for all pixel-level
    sweeps, GPU-resident `VOSMetricAccumulator` (`17,280 -> 1` D2H syncs), and 1 batched DDP `all_reduce`.
    """
    import second_opt.vos.metrics as _vos_metrics

    was_training = model.training
    eval_model = model.module if isinstance(model, DDP) else model
    eval_model.eval()

    acc = VOSMetricAccumulator(dataset_names, threshold=threshold)
    acc_gated = VOSMetricAccumulator(dataset_names, threshold=threshold) if occ_gate_threshold > 0.0 else None
    sweep_thresholds = [float(t) for t in occ_gate_sweep if 0.0 < float(t) < 1.0]
    acc_sweep: dict[float, VOSMetricAccumulator] = {
        th: VOSMetricAccumulator(dataset_names, threshold=threshold) for th in sweep_thresholds
    }
    joint_gammas = [float(g) for g in occ_joint_gamma_sweep if float(g) > 0.0]
    acc_joint: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in joint_gammas
    }
    hmm_gammas = [float(g) for g in hmm_bayes_gamma_sweep if float(g) > 0.0] if eval_hmm_bayes else []
    acc_hmm_bayes: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in hmm_gammas
    }
    acc_viterbi = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_viterbi else None
    acc_sam2long = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_sam2long else None
    s2l_hmm_gammas = list(hmm_gammas) if (eval_sam2long and hmm_gammas) else ([0.35, 0.50, 0.75] if eval_sam2long else [])
    acc_sam2long_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in s2l_hmm_gammas
    }
    acc_roi_zoom = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_roi_zoom else None
    rz_hmm_gammas = list(hmm_gammas) if (eval_roi_zoom and hmm_gammas) else ([0.35, 0.50, 0.75] if eval_roi_zoom else [])
    acc_roi_zoom_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in rz_hmm_gammas
    }
    acc_composed_s2l_rz = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_composed_s2l_rz else None
    comp_hmm_gammas = (
        list(hmm_gammas)
        if (eval_composed_s2l_rz and hmm_gammas)
        else ([0.25, 0.35, 0.50, 0.75] if eval_composed_s2l_rz else [])
    )
    acc_composed_s2l_rz_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in comp_hmm_gammas
    }
    eff_comp_rz_area = (
        float(composed_rz_area_thresh)
        if composed_rz_area_thresh is not None
        else float(roi_zoom_area_thresh)
    )
    tta_mode_l = str(eval_tta_hflip_mode or "base").strip().lower()
    if eval_tta_hflip and tta_mode_l not in ("base", "full"):
        raise ValueError(f"Unsupported eval_tta_hflip_mode={eval_tta_hflip_mode!r}; expected 'base' or 'full'")
    acc_tta_hflip = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_tta_hflip else None
    tta_hmm_gammas = (
        list(hmm_gammas)
        if (eval_tta_hflip and hmm_gammas)
        else ([0.25, 0.35, 0.50, 0.75] if eval_tta_hflip else [])
    )
    acc_tta_hflip_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in tta_hmm_gammas
    }
    acc_tta_comp = (
        VOSMetricAccumulator(dataset_names, threshold=threshold)
        if (eval_tta_hflip and eval_composed_s2l_rz)
        else None
    )
    tta_comp_hmm_gammas = list(comp_hmm_gammas) if (eval_tta_hflip and eval_composed_s2l_rz) else []
    acc_tta_comp_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in tta_comp_hmm_gammas
    }
    # Gen 9 Eval-v3 (`#808` §5 + `#813` §2-3): strictly separate keys, 0 mutation of legacy metrics!
    v3_gammas = list(hmm_gammas) if (eval_v3 and hmm_gammas) else ([0.25, 0.35, 0.50] if eval_v3 else [])
    acc_v3_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in v3_gammas
    }
    acc_v3_roi = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_v3 else None
    acc_v3_comp = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_v3 else None
    acc_v3_comp_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in v3_gammas
    }
    acc_v3_tta = VOSMetricAccumulator(dataset_names, threshold=threshold) if (eval_v3 and eval_tta_hflip) else None
    acc_v3_tta_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in (v3_gammas if (eval_v3 and eval_tta_hflip) else [])
    }
    acc_v3_tta_comp = VOSMetricAccumulator(dataset_names, threshold=threshold) if (eval_v3 and eval_tta_hflip) else None
    acc_v3_tta_comp_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in (v3_gammas if (eval_v3 and eval_tta_hflip) else [])
    }
    acc_ms640_tta = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_multiscale_640 else None
    acc_ms640_comp = VOSMetricAccumulator(dataset_names, threshold=threshold) if eval_multiscale_640 else None
    ms640_gammas = list(v3_gammas) if (eval_multiscale_640 and v3_gammas) else ([0.25, 0.35, 0.50] if eval_multiscale_640 else [])
    acc_ms640_comp_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in ms640_gammas
    }
    acc_ms640_comp_std_hmm: dict[float, VOSMetricAccumulator] = {
        g: VOSMetricAccumulator(dataset_names, threshold=threshold) for g in ms640_gammas
    }
    v3_tta_fusion_l = (
        str(eval_tta_fusion or "conf_clamped").strip().lower()
        if eval_v3 and str(eval_tta_fusion or "").strip().lower() == "prob_mean"
        else str(eval_tta_fusion or "prob_mean").strip().lower()
    )
    loss_sum = torch.zeros(1, device=ctx.device, dtype=torch.float64)
    n_batches = 0

    logit_th = math.log(float(threshold) / max(1e-7, 1.0 - float(threshold)))
    amp_ctx_factory: Callable[[], Any] = (
        (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
        if (amp_dtype is not None and ctx.device.type == "cuda")
        else contextlib.nullcontext
    )

    try:
        with eval_eager_guard(eval_model):
            for batch in val_loader:
                frames = batch.frames.to(ctx.device, non_blocking=True)
                prompt = batch.prompt_mask.to(ctx.device, non_blocking=True).contiguous()
                targets = batch.target_masks.to(ctx.device, non_blocking=True)
                valid = batch.valid_frame_mask.to(ctx.device, non_blocking=True)
                ignore = (
                    batch.ignore_pixel_mask.to(ctx.device, non_blocking=True)
                    if batch.ignore_pixel_mask is not None
                    else None
                )
                weights = batch.sample_weights.to(ctx.device, non_blocking=True)
                if batch.is_pad is not None:
                    is_pad_dev: torch.Tensor | None = batch.is_pad.to(ctx.device, non_blocking=True)
                    eff_weights = weights * (~is_pad_dev).to(torch.float32)
                else:
                    is_pad_dev = None
                    eff_weights = weights
                ds_ids_dev = (
                    batch.dataset_ids.to(ctx.device, non_blocking=True)
                    if isinstance(batch.dataset_ids, torch.Tensor)
                    else batch.dataset_ids
                )

                # Gen 8B/9 (`#763` §1 & `#808` §5): Pass-1 + optional H-Flip Pass-2 (val_loss & all legacy keys unmutated!)
                z2_f_raw: torch.Tensor | None = None
                o2_f_raw: torch.Tensor | None = None
                if eval_tta_hflip and eval_tta_batch_2x:
                    B_p1 = int(frames.shape[0])
                    mb_p1 = max(1, int(eval_tta_max_batch))
                    z1_l: list[torch.Tensor] = []
                    z2_l: list[torch.Tensor] = []
                    o1_l: list[torch.Tensor] = []
                    o2_l: list[torch.Tensor] = []
                    has_o_p1 = True
                    for i0 in range(0, B_p1, mb_p1):
                        i1 = min(B_p1, i0 + mb_p1)
                        k = i1 - i0
                        fr_s = frames[i0:i1]
                        pm_s = prompt[i0:i1]
                        fr_c = torch.cat([fr_s, torch.flip(fr_s, dims=(-1,))], dim=0).contiguous()
                        pm_c = torch.cat([pm_s, torch.flip(pm_s, dims=(-1,))], dim=0).contiguous()
                        with amp_ctx_factory():
                            oc_p1 = eval_model(fr_c, pm_c, return_aux=False)
                        zc_p1 = oc_p1["mask_logits"]
                        ot_p1 = oc_p1.get("occ_logits")
                        z1_l.append(zc_p1[:k])
                        z2_l.append(zc_p1[k:])
                        if ot_p1 is None:
                            has_o_p1 = False
                        else:
                            o1_l.append(ot_p1[:k])
                            o2_l.append(ot_p1[k:])
                        del fr_c, pm_c, oc_p1
                    mask_logits = z1_l[0] if len(z1_l) == 1 else torch.cat(z1_l, dim=0)
                    z2_f_raw = z2_l[0] if len(z2_l) == 1 else torch.cat(z2_l, dim=0)
                    if has_o_p1 and o1_l:
                        occ_logits = o1_l[0] if len(o1_l) == 1 else torch.cat(o1_l, dim=0)
                        o2_f_raw = o2_l[0] if len(o2_l) == 1 else torch.cat(o2_l, dim=0)
                    else:
                        occ_logits = None
                        o2_f_raw = None
                else:
                    with amp_ctx_factory():
                        out = eval_model(frames, prompt, return_aux=False)
                        mask_logits = out["mask_logits"]
                        occ_logits = out.get("occ_logits")

                loss, _ = criterion(
                    mask_logits,
                    targets,
                    occ_logits=occ_logits,
                    valid_frame_mask=valid,
                    ignore_pixel_mask=ignore,
                    sample_weights=eff_weights,
                    return_metrics=False,
                )
                loss_sum += loss.detach().to(torch.float64)
                n_batches += 1

                if mask_logits.shape[1] <= 1 or mask_logits.shape[0] == 0:
                    continue

                # Gen 8B (`#763` §1) + Gen 9 Eval-v3 (`#808` §5.3): H-Flip TTA logits (zero extra Pass-2 forward!)
                z_tta: torch.Tensor | None = None
                o_tta: torch.Tensor | None = None
                z_tta_v3: torch.Tensor | None = None
                o_tta_v3: torch.Tensor | None = None
                if eval_tta_hflip:
                    if z2_f_raw is None:
                        frames_f = torch.flip(frames, dims=(-1,)).contiguous()
                        prompt_f = torch.flip(prompt, dims=(-1,)).contiguous()
                        with amp_ctx_factory():
                            out_f = eval_model(frames_f, prompt_f, return_aux=False)
                        z2_f_raw = out_f["mask_logits"]
                        o2_f_raw = out_f.get("occ_logits")
                        del frames_f, prompt_f, out_f
                    z_tta = _combine_binary_hflip_tta(
                        mask_logits, z2_f_raw, spatial_unflip=True, fusion_mode="prob_mean"
                    ).to(dtype=mask_logits.dtype)
                    o_tta = (
                        _combine_binary_hflip_tta(
                            occ_logits, o2_f_raw, spatial_unflip=False, fusion_mode="prob_mean"
                        ).to(dtype=occ_logits.dtype)
                        if (occ_logits is not None and o2_f_raw is not None)
                        else occ_logits
                    )
                    if eval_v3:
                        z_tta_v3 = _combine_binary_hflip_tta(
                            mask_logits,
                            z2_f_raw,
                            spatial_unflip=True,
                            fusion_mode=v3_tta_fusion_l,
                            clamp_val=eval_tta_clamp,
                            conf_beta=eval_tta_conf_beta,
                        ).to(dtype=mask_logits.dtype)
                        o_tta_v3 = (
                            _combine_binary_hflip_tta(
                                occ_logits,
                                o2_f_raw,
                                spatial_unflip=False,
                                fusion_mode=v3_tta_fusion_l,
                                clamp_val=eval_tta_clamp,
                                conf_beta=eval_tta_conf_beta,
                            ).to(dtype=occ_logits.dtype)
                            if (occ_logits is not None and o2_f_raw is not None)
                            else occ_logits
                        )

                # --- Bit-exact fast GPU path (Pillars 1A + 1B + 1C + 1D) ---
                if mask_logits.is_cuda:
                    pred_raw_b = mask_logits[:, 1:, 0] > logit_th
                    gt_eval_b = targets[:, 1:, 0] > 0.5
                    gt_cache = build_gt_boundary_cache(gt_eval_b, bound_th=acc.bound_th)
                    j_raw, f_raw, pred_any_raw, gt_any_raw = compute_vos_frame_jf_torch(
                        pred_raw_b, gt_eval_b, bound_th=acc.bound_th, gt_cache=gt_cache
                    )
                    occ_vis_t: torch.Tensor | None = None
                    if occ_logits is not None:
                        occ_2d = occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits
                        occ_vis_t = occ_2d[:, 1:] > 0.0
                    pred_vis_base = occ_vis_t if occ_vis_t is not None else pred_any_raw

                    acc.update_batch_from_jf(
                        j_raw,
                        f_raw,
                        gt_any_raw,
                        pred_vis_base,
                        ds_ids_dev,
                        valid_frame_mask=valid,
                        is_pad=is_pad_dev,
                    )

                    # Fix 1A: Closed-form scalar bypass for all frame-level binary gates (0 pixel ops, 0.0 ULP!)
                    empty_jf = (~gt_any_raw).to(torch.float64)
                    occ_prob_prop: torch.Tensor | None = None
                    if (acc_gated is not None or acc_sweep) and occ_logits is not None:
                        occ_2d_f = (occ_logits[:, :, 0] if occ_logits.ndim == 3 else occ_logits).float()
                        occ_prob_prop = torch.sigmoid(occ_2d_f[:, 1:])

                    if acc_gated is not None:
                        if occ_prob_prop is not None:
                            vg = occ_prob_prop >= float(occ_gate_threshold)
                            j_g = torch.where(vg, j_raw, empty_jf)
                            f_g = torch.where(vg, f_raw, empty_jf)
                            pv_g = occ_vis_t if occ_vis_t is not None else (pred_any_raw & vg)
                        else:
                            j_g, f_g, pv_g = j_raw, f_raw, pred_vis_base
                        acc_gated.update_batch_from_jf(
                            j_g, f_g, gt_any_raw, pv_g, ds_ids_dev, valid_frame_mask=valid, is_pad=is_pad_dev
                        )

                    for th, acc_th in acc_sweep.items():
                        if occ_prob_prop is not None:
                            vg_th = occ_prob_prop >= th
                            j_th = torch.where(vg_th, j_raw, empty_jf)
                            f_th = torch.where(vg_th, f_raw, empty_jf)
                            pv_th = occ_vis_t if occ_vis_t is not None else (pred_any_raw & vg_th)
                        else:
                            j_th, f_th, pv_th = j_raw, f_raw, pred_vis_base
                        acc_th.update_batch_from_jf(
                            j_th, f_th, gt_any_raw, pv_th, ds_ids_dev, valid_frame_mask=valid, is_pad=is_pad_dev
                        )

                    # Fix 1C: Collect ALL pixel-level sweeps into ONE delta-skip packed F.conv2d!
                    packed_accs: list[VOSMetricAccumulator] = []
                    packed_preds: list[torch.Tensor] = []
                    packed_occ_vis: list[torch.Tensor | None] = []

                    # 1. Bayesian probability-product sweep
                    for g_val, acc_g in acc_joint.items():
                        if occ_logits is not None:
                            eval_g, fl_g = _apply_bayesian_occ_gating(
                                mask_logits, occ_logits, g_val, threshold=threshold
                            )
                            pb_g = (
                                eval_g[:, 1:, 0]
                                if eval_g.dtype == torch.bool
                                else ((eval_g[:, 1:, 0] > logit_th) if fl_g else (eval_g[:, 1:, 0] > threshold))
                            )
                        else:
                            pb_g = pred_raw_b
                        packed_accs.append(acc_g)
                        packed_preds.append(pb_g)
                        packed_occ_vis.append(occ_vis_t)

                    # 2. Forward-Backward HMM-Bayes sweep (classic or Knee-Protected Asymmetric!)
                    if acc_hmm_bayes:
                        p_hmm_cached: torch.Tensor | None = None
                        if occ_logits is not None:
                            p_hmm_cached = _vos_metrics.hmm_smooth_occ_posterior(
                                occ_logits,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=hmm_bayes_stay_vis,
                                stay_abs=hmm_bayes_stay_abs,
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                        for g_val, acc_hb in acc_hmm_bayes.items():
                            if p_hmm_cached is not None:
                                eval_hb, fl_hb = _apply_hmm_bayesian_from_p_hmm(
                                    mask_logits,
                                    p_hmm_cached,
                                    g_val,
                                    threshold=threshold,
                                    tau_vis=float(hmm_bayes_tau_vis),
                                )
                                pb_hb = (
                                    eval_hb[:, 1:, 0]
                                    if eval_hb.dtype == torch.bool
                                    else ((eval_hb[:, 1:, 0] > logit_th) if fl_hb else (eval_hb[:, 1:, 0] > threshold))
                                )
                            else:
                                pb_hb = pred_raw_b
                            packed_accs.append(acc_hb)
                            packed_preds.append(pb_hb)
                            packed_occ_vis.append(occ_vis_t)

                    # 3. Viterbi + trajectory blob filter
                    if acc_viterbi is not None:
                        vit_logits = _apply_viterbi_and_blob_filter(mask_logits, occ_logits, prompt)
                        packed_accs.append(acc_viterbi)
                        packed_preds.append(vit_logits[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(occ_vis_t)

                    # 4. SAM2Long-v2 + Composed SAM2Long-v2 + Knee-Protected Asymmetric HMM-Bayes (`#582`)
                    s2l_logits_cached: torch.Tensor | None = None
                    s2l_occ_cached: torch.Tensor | None = None
                    rz_c1_cache: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
                    if acc_sam2long is not None:
                        s2l_out = _eval_sam2long_batch(
                            eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                        )
                        assert isinstance(s2l_out, tuple)
                        s2l_logits, s2l_occ = s2l_out
                        s2l_logits_cached, s2l_occ_cached = s2l_logits, s2l_occ
                        s2l_occ_vis: torch.Tensor | None = None
                        if s2l_occ is not None:
                            so2 = s2l_occ[:, :, 0] if s2l_occ.ndim == 3 else s2l_occ
                            s2l_occ_vis = so2[:, 1:] > 0.0
                        else:
                            s2l_occ_vis = occ_vis_t
                        packed_accs.append(acc_sam2long)
                        packed_preds.append(s2l_logits[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(s2l_occ_vis)

                        if acc_sam2long_hmm:
                            eff_occ_s2l = s2l_occ if s2l_occ is not None else occ_logits
                            p_hmm_s2l: torch.Tensor | None = None
                            if eff_occ_s2l is not None:
                                eff_sv = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                eff_sa = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                p_hmm_s2l = _vos_metrics.hmm_smooth_occ_posterior(
                                    eff_occ_s2l,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=eff_sv,
                                    stay_abs=eff_sa,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                            eff_tau = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                            for g_val, acc_sh in acc_sam2long_hmm.items():
                                if p_hmm_s2l is not None:
                                    eval_sh, fl_sh = _apply_hmm_bayesian_from_p_hmm(
                                        s2l_logits,
                                        p_hmm_s2l,
                                        g_val,
                                        threshold=threshold,
                                        tau_vis=eff_tau,
                                    )
                                    pb_sh = (
                                        eval_sh[:, 1:, 0]
                                        if eval_sh.dtype == torch.bool
                                        else ((eval_sh[:, 1:, 0] > logit_th) if fl_sh else (eval_sh[:, 1:, 0] > threshold))
                                    )
                                else:
                                    pb_sh = s2l_logits[:, 1:, 0] > logit_th
                                packed_accs.append(acc_sh)
                                packed_preds.append(pb_sh)
                                packed_occ_vis.append(s2l_occ_vis)

                    # 5. Strictly-causal tiny-object ROI-Zoom (`#644` §1.2; separate keys, never mutates baseline!)
                    if acc_roi_zoom is not None:
                        rz_out = _eval_roi_zoom_batch(
                            eval_model,
                            frames,
                            prompt,
                            mask_logits,
                            occ_logits,
                            amp_ctx_factory,
                            mode=str(roi_zoom_mode),
                            area_thresh=float(roi_zoom_area_thresh),
                            return_occ=True,
                            c1_cache=rz_c1_cache,
                        )
                        rz_logits, rz_occ = rz_out
                        rz_occ_vis: torch.Tensor | None = None
                        if rz_occ is not None:
                            ro2 = rz_occ[:, :, 0] if rz_occ.ndim == 3 else rz_occ
                            rz_occ_vis = ro2[:, 1:] > 0.0
                        else:
                            rz_occ_vis = occ_vis_t
                        packed_accs.append(acc_roi_zoom)
                        packed_preds.append(rz_logits[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(rz_occ_vis)

                        if acc_roi_zoom_hmm:
                            eff_occ_rz = rz_occ if rz_occ is not None else occ_logits
                            p_hmm_rz: torch.Tensor | None = None
                            if eff_occ_rz is not None:
                                eff_sv_rz = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                eff_sa_rz = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                p_hmm_rz = _vos_metrics.hmm_smooth_occ_posterior(
                                    eff_occ_rz,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=eff_sv_rz,
                                    stay_abs=eff_sa_rz,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                            eff_tau_rz = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                            for g_val, acc_rzh in acc_roi_zoom_hmm.items():
                                if p_hmm_rz is not None:
                                    eval_rzh, fl_rzh = _apply_hmm_bayesian_from_p_hmm(
                                        rz_logits,
                                        p_hmm_rz,
                                        g_val,
                                        threshold=threshold,
                                        tau_vis=eff_tau_rz,
                                    )
                                    pb_rzh = (
                                        eval_rzh[:, 1:, 0]
                                        if eval_rzh.dtype == torch.bool
                                        else ((eval_rzh[:, 1:, 0] > logit_th) if fl_rzh else (eval_rzh[:, 1:, 0] > threshold))
                                    )
                                else:
                                    pb_rzh = rz_logits[:, 1:, 0] > logit_th
                                packed_accs.append(acc_rzh)
                                packed_preds.append(pb_rzh)
                                packed_occ_vis.append(rz_occ_vis)

                    # 6. Gen 8 (`#722` Pillar 1): Strictly-Causal Composed SAM2Long-v2 -> 3-Tier ROI-Zoom-v2 -> Knee-HMM
                    if acc_composed_s2l_rz is not None:
                        if s2l_logits_cached is None:
                            s2l_comp_out = _eval_sam2long_batch(
                                eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                            )
                            assert isinstance(s2l_comp_out, tuple)
                            s2l_logits_cached, s2l_occ_cached = s2l_comp_out
                        p0_comp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                        p0_area_comp = (p0_comp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
                        use_s2l_b = p0_area_comp >= float(composed_s2l_min_area)
                        comp_base_logits = torch.where(
                            use_s2l_b.view(-1, 1, 1, 1, 1), s2l_logits_cached, mask_logits
                        )
                        if occ_logits is not None and s2l_occ_cached is not None:
                            use_s2l_occ = use_s2l_b.view(-1, *([1] * (occ_logits.ndim - 1)))
                            comp_base_occ = torch.where(use_s2l_occ, s2l_occ_cached, occ_logits)
                        else:
                            comp_base_occ = s2l_occ_cached if s2l_occ_cached is not None else occ_logits

                        comp_out = _eval_roi_zoom_batch(
                            eval_model,
                            frames,
                            prompt,
                            comp_base_logits,
                            comp_base_occ,
                            amp_ctx_factory,
                            mode=str(roi_zoom_mode),
                            area_thresh=eff_comp_rz_area,
                            ultra_area_thresh=float(composed_rz_ultra_thresh),
                            return_occ=True,
                            use_v2_tiers=True,
                            use_v2_chunk2_anchor=True,
                            c1_cache=rz_c1_cache,
                        )
                        comp_logits, comp_occ = comp_out
                        comp_occ_vis: torch.Tensor | None = None
                        if comp_occ is not None:
                            co2 = comp_occ[:, :, 0] if comp_occ.ndim == 3 else comp_occ
                            comp_occ_vis = co2[:, 1:] > 0.0
                        else:
                            comp_occ_vis = occ_vis_t
                        packed_accs.append(acc_composed_s2l_rz)
                        packed_preds.append(comp_logits[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(comp_occ_vis)

                        if acc_composed_s2l_rz_hmm:
                            eff_occ_comp = comp_occ if comp_occ is not None else comp_base_occ
                            p_hmm_comp: torch.Tensor | None = None
                            if eff_occ_comp is not None:
                                eff_sv_c = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                eff_sa_c = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                p_hmm_comp = _vos_metrics.hmm_smooth_occ_posterior(
                                    eff_occ_comp,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=eff_sv_c,
                                    stay_abs=eff_sa_c,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                            eff_tau_c = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                            for g_val, acc_ch in acc_composed_s2l_rz_hmm.items():
                                if p_hmm_comp is not None:
                                    eval_ch, fl_ch = _apply_hmm_bayesian_from_p_hmm(
                                        comp_logits,
                                        p_hmm_comp,
                                        g_val,
                                        threshold=threshold,
                                        tau_vis=eff_tau_c,
                                    )
                                    pb_ch = (
                                        eval_ch[:, 1:, 0]
                                        if eval_ch.dtype == torch.bool
                                        else ((eval_ch[:, 1:, 0] > logit_th) if fl_ch else (eval_ch[:, 1:, 0] > threshold))
                                    )
                                else:
                                    pb_ch = comp_logits[:, 1:, 0] > logit_th
                                packed_accs.append(acc_ch)
                                packed_preds.append(pb_ch)
                                packed_occ_vis.append(comp_occ_vis)

                    # 7. Gen 8B (`#763` §1): Strictly-Causal Training-Free H-Flip TTA (separate keys, 0 mutation!)
                    if acc_tta_hflip is not None and z_tta is not None:
                        tta_occ_vis: torch.Tensor | None = None
                        if o_tta is not None:
                            to2 = o_tta[:, :, 0] if o_tta.ndim == 3 else o_tta
                            tta_occ_vis = to2[:, 1:] > 0.0
                        else:
                            tta_occ_vis = occ_vis_t
                        packed_accs.append(acc_tta_hflip)
                        packed_preds.append(z_tta[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(tta_occ_vis)

                        if acc_tta_hflip_hmm:
                            p_hmm_tta: torch.Tensor | None = None
                            if o_tta is not None:
                                p_hmm_tta = _vos_metrics.hmm_smooth_occ_posterior(
                                    o_tta,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=hmm_bayes_stay_vis,
                                    stay_abs=hmm_bayes_stay_abs,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                            for g_val, acc_thb in acc_tta_hflip_hmm.items():
                                if p_hmm_tta is not None:
                                    eval_thb, fl_thb = _apply_hmm_bayesian_from_p_hmm(
                                        z_tta,
                                        p_hmm_tta,
                                        g_val,
                                        threshold=threshold,
                                        tau_vis=float(hmm_bayes_tau_vis),
                                    )
                                    pb_thb = (
                                        eval_thb[:, 1:, 0]
                                        if eval_thb.dtype == torch.bool
                                        else (
                                            (eval_thb[:, 1:, 0] > logit_th)
                                            if fl_thb
                                            else (eval_thb[:, 1:, 0] > threshold)
                                        )
                                    )
                                else:
                                    pb_thb = z_tta[:, 1:, 0] > logit_th
                                packed_accs.append(acc_thb)
                                packed_preds.append(pb_thb)
                                packed_occ_vis.append(tta_occ_vis)

                        if acc_tta_comp is not None:
                            tta_inner = tta_mode_l == "full"
                            tta_rz_c1_cache: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
                            tta_s2l_out = _eval_sam2long_batch(
                                eval_model,
                                frames,
                                z_tta,
                                o_tta,
                                amp_ctx_factory,
                                return_occ=True,
                                tta_hflip=tta_inner,
                                tta_batch_2x=eval_tta_batch_2x,
                                tta_max_batch=eval_tta_max_batch,
                            )
                            assert isinstance(tta_s2l_out, tuple)
                            tta_s2l_logits, tta_s2l_occ = tta_s2l_out
                            p0_tcomp = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                            p0_area_tcomp = (p0_tcomp[:, 0] > 0.5).sum(dim=(-2, -1)).float()
                            use_ts2l_b = p0_area_tcomp >= float(composed_s2l_min_area)
                            tta_comp_base_logits = torch.where(
                                use_ts2l_b.view(-1, 1, 1, 1, 1), tta_s2l_logits, z_tta
                            )
                            if o_tta is not None and tta_s2l_occ is not None:
                                use_ts2l_occ = use_ts2l_b.view(-1, *([1] * (o_tta.ndim - 1)))
                                tta_comp_base_occ = torch.where(use_ts2l_occ, tta_s2l_occ, o_tta)
                            else:
                                tta_comp_base_occ = tta_s2l_occ if tta_s2l_occ is not None else o_tta

                            tta_comp_out = _eval_roi_zoom_batch(
                                eval_model,
                                frames,
                                prompt,
                                tta_comp_base_logits,
                                tta_comp_base_occ,
                                amp_ctx_factory,
                                mode=str(roi_zoom_mode),
                                area_thresh=eff_comp_rz_area,
                                ultra_area_thresh=float(composed_rz_ultra_thresh),
                                return_occ=True,
                                use_v2_tiers=True,
                                use_v2_chunk2_anchor=True,
                                c1_cache=tta_rz_c1_cache,
                                orig_c1_cache=rz_c1_cache,
                                tta_hflip=tta_inner,
                                tta_batch_2x=eval_tta_batch_2x,
                                tta_max_batch=eval_tta_max_batch,
                            )
                            tta_comp_logits, tta_comp_occ = tta_comp_out
                            tta_comp_occ_vis: torch.Tensor | None = None
                            if tta_comp_occ is not None:
                                tco2 = tta_comp_occ[:, :, 0] if tta_comp_occ.ndim == 3 else tta_comp_occ
                                tta_comp_occ_vis = tco2[:, 1:] > 0.0
                            else:
                                tta_comp_occ_vis = tta_occ_vis
                            packed_accs.append(acc_tta_comp)
                            packed_preds.append(tta_comp_logits[:, 1:, 0] > logit_th)
                            packed_occ_vis.append(tta_comp_occ_vis)

                            if acc_tta_comp_hmm:
                                eff_occ_tcomp = tta_comp_occ if tta_comp_occ is not None else tta_comp_base_occ
                                p_hmm_tcomp: torch.Tensor | None = None
                                if eff_occ_tcomp is not None:
                                    eff_sv_tc = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                    eff_sa_tc = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                    p_hmm_tcomp = _vos_metrics.hmm_smooth_occ_posterior(
                                        eff_occ_tcomp,
                                        stay_prob=float(hmm_bayes_stay),
                                        stay_vis=eff_sv_tc,
                                        stay_abs=eff_sa_tc,
                                        from_logits=True,
                                        pin_t0_visible=True,
                                    )
                                eff_tau_tc = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                                for g_val, acc_tch in acc_tta_comp_hmm.items():
                                    if p_hmm_tcomp is not None:
                                        eval_tch, fl_tch = _apply_hmm_bayesian_from_p_hmm(
                                            tta_comp_logits,
                                            p_hmm_tcomp,
                                            g_val,
                                            threshold=threshold,
                                            tau_vis=eff_tau_tc,
                                        )
                                        pb_tch = (
                                            eval_tch[:, 1:, 0]
                                            if eval_tch.dtype == torch.bool
                                            else (
                                                (eval_tch[:, 1:, 0] > logit_th)
                                                if fl_tch
                                                else (eval_tch[:, 1:, 0] > threshold)
                                            )
                                        )
                                    else:
                                        pb_tch = tta_comp_logits[:, 1:, 0] > logit_th
                                    packed_accs.append(acc_tch)
                                    packed_preds.append(pb_tch)
                                    packed_occ_vis.append(tta_comp_occ_vis)

                    # 8. Gen 9 Eval-v3 (`#808` §5 + `#813` §2-3): Strictly-Causal Adaptive HMM-Bayes-v2 + ROI-Zoom-v3 + MS-640
                    c_adj_v3: torch.Tensor | None = None
                    if eval_v3 or eval_multiscale_640:
                        c_adj_v3 = _compute_causal_adj_frame_corr(frames)
                    if eval_v3 and c_adj_v3 is not None:
                        # 8a. Pass-1 Adaptive Forward-Only HMM-Bayes-v2
                        if acc_v3_hmm:
                            p_hmm_v2 = (
                                _hmm_filter_occ_adaptive(occ_logits, c_adj_v3, pin_t0_visible=True)
                                if occ_logits is not None
                                else None
                            )
                            for g_val, acc_vh in acc_v3_hmm.items():
                                pb_vh = (
                                    _apply_hmm_bayes_v2_gate(
                                        mask_logits, p_hmm_v2, c_adj_v3, gamma=g_val, threshold=threshold
                                    )[:, 1:, 0]
                                    if p_hmm_v2 is not None
                                    else pred_raw_b
                                )
                                packed_accs.append(acc_vh)
                                packed_preds.append(pb_vh)
                                packed_occ_vis.append(occ_vis_t)

                        # 8b. Pass-1 ROI-Zoom-v3 (0.005 smooth / 0.010 jump, single T-frame zoomed tube)
                        if acc_v3_roi is not None:
                            v3_rz_logits, v3_rz_occ = _eval_roi_zoom_v3_batch(
                                eval_model,
                                frames,
                                prompt,
                                mask_logits,
                                occ_logits,
                                amp_ctx_factory,
                                c_adj=c_adj_v3,
                                tta_hflip=False,
                                guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                                return_occ=True,
                            )
                            v3_rz_ov = (
                                ((v3_rz_occ[:, :, 0] if v3_rz_occ.ndim == 3 else v3_rz_occ)[:, 1:] > 0.0)
                                if v3_rz_occ is not None
                                else occ_vis_t
                            )
                            packed_accs.append(acc_v3_roi)
                            packed_preds.append(v3_rz_logits[:, 1:, 0] > logit_th)
                            packed_occ_vis.append(v3_rz_ov)

                        # 8c. Composed S2L-v2 -> ROI-Zoom-v3 -> HMM-Bayes-v2
                        if acc_v3_comp is not None:
                            if s2l_logits_cached is None:
                                s2l_v3_out = _eval_sam2long_batch(
                                    eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                                )
                                assert isinstance(s2l_v3_out, tuple)
                                s2l_logits_cached, s2l_occ_cached = s2l_v3_out
                            p0_v3 = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                            use_s2l_v3 = (p0_v3[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= float(composed_s2l_min_area)
                            v3_base_l = torch.where(use_s2l_v3.view(-1, 1, 1, 1, 1), s2l_logits_cached, mask_logits)
                            if occ_logits is not None and s2l_occ_cached is not None:
                                v3_base_o = torch.where(
                                    use_s2l_v3.view(-1, *([1] * (occ_logits.ndim - 1))), s2l_occ_cached, occ_logits
                                )
                            else:
                                v3_base_o = s2l_occ_cached if s2l_occ_cached is not None else occ_logits
                            v3_comp_l, v3_comp_o = _eval_roi_zoom_v3_batch(
                                eval_model,
                                frames,
                                prompt,
                                v3_base_l,
                                v3_base_o,
                                amp_ctx_factory,
                                c_adj=c_adj_v3,
                                tta_hflip=False,
                                guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                                return_occ=True,
                            )
                            eff_v3_co = v3_comp_o if v3_comp_o is not None else v3_base_o
                            v3_co_ov = (
                                ((eff_v3_co[:, :, 0] if eff_v3_co.ndim == 3 else eff_v3_co)[:, 1:] > 0.0)
                                if eff_v3_co is not None
                                else occ_vis_t
                            )
                            packed_accs.append(acc_v3_comp)
                            packed_preds.append(v3_comp_l[:, 1:, 0] > logit_th)
                            packed_occ_vis.append(v3_co_ov)
                            if acc_v3_comp_hmm:
                                p_hmm_v3c = (
                                    _hmm_filter_occ_adaptive(eff_v3_co, c_adj_v3, pin_t0_visible=True)
                                    if eff_v3_co is not None
                                    else None
                                )
                                for g_val, acc_vch in acc_v3_comp_hmm.items():
                                    pb_vch = (
                                        _apply_hmm_bayes_v2_gate(
                                            v3_comp_l, p_hmm_v3c, c_adj_v3, gamma=g_val, threshold=threshold
                                        )[:, 1:, 0]
                                        if p_hmm_v3c is not None
                                        else (v3_comp_l[:, 1:, 0] > logit_th)
                                    )
                                    packed_accs.append(acc_vch)
                                    packed_preds.append(pb_vch)
                                    packed_occ_vis.append(v3_co_ov)

                        # 8d. Eval-v3 Conf-Clamped TTA + Composed S2L-v2 -> ROI-Zoom-v3 (w/ Guard 4 & 5) -> HMM-Bayes-v2
                        if acc_v3_tta is not None and z_tta_v3 is not None:
                            v3_t_ov = (
                                ((o_tta_v3[:, :, 0] if o_tta_v3.ndim == 3 else o_tta_v3)[:, 1:] > 0.0)
                                if o_tta_v3 is not None
                                else occ_vis_t
                            )
                            packed_accs.append(acc_v3_tta)
                            packed_preds.append(z_tta_v3[:, 1:, 0] > logit_th)
                            packed_occ_vis.append(v3_t_ov)
                            if acc_v3_tta_hmm:
                                p_hmm_v3t = (
                                    _hmm_filter_occ_adaptive(o_tta_v3, c_adj_v3, pin_t0_visible=True)
                                    if o_tta_v3 is not None
                                    else None
                                )
                                for g_val, acc_vth in acc_v3_tta_hmm.items():
                                    pb_vth = (
                                        _apply_hmm_bayes_v2_gate(
                                            z_tta_v3, p_hmm_v3t, c_adj_v3, gamma=g_val, threshold=threshold
                                        )[:, 1:, 0]
                                        if p_hmm_v3t is not None
                                        else (z_tta_v3[:, 1:, 0] > logit_th)
                                    )
                                    packed_accs.append(acc_vth)
                                    packed_preds.append(pb_vth)
                                    packed_occ_vis.append(v3_t_ov)
                            if acc_v3_tta_comp is not None:
                                v3_inner_tta = tta_mode_l == "full"
                                v3_ts2l_out = _eval_sam2long_batch(
                                    eval_model,
                                    frames,
                                    z_tta_v3,
                                    o_tta_v3,
                                    amp_ctx_factory,
                                    return_occ=True,
                                    tta_hflip=v3_inner_tta,
                                    tta_batch_2x=eval_tta_batch_2x,
                                    tta_max_batch=eval_tta_max_batch,
                                    tta_fusion=v3_tta_fusion_l,
                                    tta_clamp=eval_tta_clamp,
                                    tta_conf_beta=eval_tta_conf_beta,
                                )
                                assert isinstance(v3_ts2l_out, tuple)
                                v3_ts2l_l, v3_ts2l_o = v3_ts2l_out
                                p0_vt = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                                use_ts2l_vt = (p0_vt[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= float(composed_s2l_min_area)
                                vt_base_l = torch.where(use_ts2l_vt.view(-1, 1, 1, 1, 1), v3_ts2l_l, z_tta_v3)
                                if o_tta_v3 is not None and v3_ts2l_o is not None:
                                    vt_base_o = torch.where(
                                        use_ts2l_vt.view(-1, *([1] * (o_tta_v3.ndim - 1))), v3_ts2l_o, o_tta_v3
                                    )
                                else:
                                    vt_base_o = v3_ts2l_o if v3_ts2l_o is not None else o_tta_v3
                                v3_tc_l, v3_tc_o = _eval_roi_zoom_v3_batch(
                                    eval_model,
                                    frames,
                                    prompt,
                                    vt_base_l,
                                    vt_base_o,
                                    amp_ctx_factory,
                                    c_adj=c_adj_v3,
                                    tta_hflip=v3_inner_tta,
                                    tta_batch_2x=eval_tta_batch_2x,
                                    tta_max_batch=eval_tta_max_batch,
                                    tta_fusion=v3_tta_fusion_l,
                                    tta_clamp=eval_tta_clamp,
                                    tta_conf_beta=eval_tta_conf_beta,
                                    guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                                    return_occ=True,
                                )
                                eff_v3_tco = v3_tc_o if v3_tc_o is not None else vt_base_o
                                v3_tco_ov = (
                                    ((eff_v3_tco[:, :, 0] if eff_v3_tco.ndim == 3 else eff_v3_tco)[:, 1:] > 0.0)
                                    if eff_v3_tco is not None
                                    else v3_t_ov
                                )
                                packed_accs.append(acc_v3_tta_comp)
                                packed_preds.append(v3_tc_l[:, 1:, 0] > logit_th)
                                packed_occ_vis.append(v3_tco_ov)
                                if acc_v3_tta_comp_hmm:
                                    p_hmm_v3tc = (
                                        _hmm_filter_occ_adaptive(eff_v3_tco, c_adj_v3, pin_t0_visible=True)
                                        if eff_v3_tco is not None
                                        else None
                                    )
                                    for g_val, acc_vtch in acc_v3_tta_comp_hmm.items():
                                        pb_vtch = (
                                            _apply_hmm_bayes_v2_gate(
                                                v3_tc_l, p_hmm_v3tc, c_adj_v3, gamma=g_val, threshold=threshold
                                            )[:, 1:, 0]
                                            if p_hmm_v3tc is not None
                                            else (v3_tc_l[:, 1:, 0] > logit_th)
                                        )
                                        packed_accs.append(acc_vtch)
                                        packed_preds.append(pb_vtch)
                                        packed_occ_vis.append(v3_tco_ov)

                    # 9. Gen 9 Opt-In Causal `512^2 + 640^2` Multi-Scale TTA (`#808` §5.4, strictly separate keys!)
                    if eval_multiscale_640 and acc_ms640_tta is not None and c_adj_v3 is not None:
                        B_ms, T_ms, C_ms, H_ms, W_ms = frames.shape
                        ms_hw = 640 if max(H_ms, W_ms) >= 256 else int(round(max(H_ms, W_ms) * 1.25 / 16.0) * 16)
                        ms_hw = max(ms_hw, max(H_ms, W_ms))
                        fr_640 = F.interpolate(
                            frames.reshape(B_ms * T_ms, C_ms, H_ms, W_ms).float(),
                            size=(ms_hw, ms_hw),
                            mode="bilinear",
                            align_corners=False,
                        ).to(dtype=frames.dtype).reshape(B_ms, T_ms, C_ms, ms_hw, ms_hw)
                        pm_4d_ms = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                        pm_640 = (
                            F.interpolate(pm_4d_ms.float(), size=(ms_hw, ms_hw), mode="nearest") > 0.5
                        ).to(dtype=prompt.dtype)
                        z_640_raw, o_640_raw, _, _ = _eval_model_forward_tta(
                            eval_model,
                            fr_640,
                            pm_640,
                            amp_ctx_factory,
                            tta_hflip=eval_tta_hflip,
                            batch_2x=eval_tta_batch_2x,
                            max_batch=eval_ms640_max_batch,
                            fusion_mode=v3_tta_fusion_l if eval_v3 else "prob_mean",
                            clamp_val=eval_tta_clamp,
                            conf_beta=eval_tta_conf_beta,
                        )
                        del fr_640, pm_640
                        z_640_dn = F.interpolate(
                            z_640_raw.reshape(B_ms * T_ms, 1, ms_hw, ms_hw).float(),
                            size=(H_ms, W_ms),
                            mode="bilinear",
                            align_corners=False,
                        ).reshape(B_ms, T_ms, 1, H_ms, W_ms)
                        w_ms = max(0.0, min(1.0, float(eval_ms640_weight)))
                        z_512_ref = z_tta_v3 if z_tta_v3 is not None else (z_tta if z_tta is not None else mask_logits)
                        o_512_ref = o_tta_v3 if o_tta_v3 is not None else (o_tta if o_tta is not None else occ_logits)
                        z_ms = ((1.0 - w_ms) * z_512_ref.float() + w_ms * z_640_dn).to(dtype=mask_logits.dtype)
                        o_ms = (
                            ((1.0 - w_ms) * o_512_ref.float() + w_ms * o_640_raw.float()).to(dtype=o_512_ref.dtype)
                            if (o_512_ref is not None and o_640_raw is not None)
                            else o_512_ref
                        )
                        ms_ov = (
                            ((o_ms[:, :, 0] if o_ms.ndim == 3 else o_ms)[:, 1:] > 0.0)
                            if o_ms is not None
                            else occ_vis_t
                        )
                        packed_accs.append(acc_ms640_tta)
                        packed_preds.append(z_ms[:, 1:, 0] > logit_th)
                        packed_occ_vis.append(ms_ov)
                        if acc_ms640_comp is not None:
                            ms_c_l, ms_c_o = _eval_roi_zoom_v3_batch(
                                eval_model,
                                frames,
                                prompt,
                                z_ms,
                                o_ms,
                                amp_ctx_factory,
                                c_adj=c_adj_v3,
                                tta_hflip=(eval_tta_hflip and tta_mode_l == "full"),
                                tta_batch_2x=eval_tta_batch_2x,
                                tta_max_batch=eval_tta_max_batch,
                                tta_fusion=v3_tta_fusion_l if eval_v3 else "prob_mean",
                                tta_clamp=eval_tta_clamp,
                                tta_conf_beta=eval_tta_conf_beta,
                                guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                                return_occ=True,
                            )
                            eff_ms_o = ms_c_o if ms_c_o is not None else o_ms
                            ms_co_ov = (
                                ((eff_ms_o[:, :, 0] if eff_ms_o.ndim == 3 else eff_ms_o)[:, 1:] > 0.0)
                                if eff_ms_o is not None
                                else ms_ov
                            )
                            packed_accs.append(acc_ms640_comp)
                            packed_preds.append(ms_c_l[:, 1:, 0] > logit_th)
                            packed_occ_vis.append(ms_co_ov)
                            if acc_ms640_comp_hmm:
                                p_hmm_ms = (
                                    _hmm_filter_occ_adaptive(eff_ms_o, c_adj_v3, pin_t0_visible=True)
                                    if eff_ms_o is not None
                                    else None
                                )
                                for g_val, acc_msh in acc_ms640_comp_hmm.items():
                                    pb_msh = (
                                        _apply_hmm_bayes_v2_gate(
                                            ms_c_l, p_hmm_ms, c_adj_v3, gamma=g_val, threshold=threshold
                                        )[:, 1:, 0]
                                        if p_hmm_ms is not None
                                        else (ms_c_l[:, 1:, 0] > logit_th)
                                    )
                                    packed_accs.append(acc_msh)
                                    packed_preds.append(pb_msh)
                                    packed_occ_vis.append(ms_co_ov)
                            if acc_ms640_comp_std_hmm:
                                eff_sv_ms = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                eff_sa_ms = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                eff_tau_ms = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                                p_hmm_ms_std = (
                                    _vos_metrics.hmm_smooth_occ_posterior(
                                        eff_ms_o,
                                        stay_prob=float(hmm_bayes_stay),
                                        stay_vis=eff_sv_ms,
                                        stay_abs=eff_sa_ms,
                                        from_logits=True,
                                        pin_t0_visible=True,
                                    )
                                    if eff_ms_o is not None
                                    else None
                                )
                                for g_val, acc_msh_std in acc_ms640_comp_std_hmm.items():
                                    if p_hmm_ms_std is not None:
                                        ev_ms_s, fl_ms_s = _apply_hmm_bayesian_from_p_hmm(
                                            ms_c_l,
                                            p_hmm_ms_std,
                                            g_val,
                                            threshold=threshold,
                                            tau_vis=eff_tau_ms,
                                        )
                                        pb_msh_s = (
                                            ev_ms_s[:, 1:, 0]
                                            if ev_ms_s.dtype == torch.bool
                                            else ((ev_ms_s[:, 1:, 0] > logit_th) if fl_ms_s else (ev_ms_s[:, 1:, 0] > threshold))
                                        )
                                    else:
                                        pb_msh_s = ms_c_l[:, 1:, 0] > logit_th
                                    packed_accs.append(acc_msh_std)
                                    packed_preds.append(pb_msh_s)
                                    packed_occ_vis.append(ms_co_ov)

                    if packed_preds:
                        j_list, f_list, pany_list = compute_vos_frame_jf_packed_sweeps(
                            pred_raw_b, packed_preds, gt_cache, j_raw, f_raw
                        )
                        for acc_k, j_k, f_k, pany_k, ov_k in zip(
                            packed_accs, j_list, f_list, pany_list, packed_occ_vis
                        ):
                            acc_k.update_batch_from_jf(
                                j_k,
                                f_k,
                                gt_any_raw,
                                ov_k if ov_k is not None else pany_k,
                                ds_ids_dev,
                                valid_frame_mask=valid,
                                is_pad=is_pad_dev,
                            )
                    continue

                # --- CPU exact fallback path (unit tests on CPU) ---
                acc.update_batch(
                    mask_logits,
                    targets,
                    batch.dataset_ids,
                    valid_frame_mask=valid,
                    occ_logits=occ_logits,
                    is_pad=batch.is_pad,
                    from_logits=True,
                )
                occ_prob_cached: torch.Tensor | None = None
                neg_fill: torch.Tensor | None = None
                if (acc_gated is not None or acc_sweep) and occ_logits is not None and mask_logits.shape[1] > 1:
                    occ_prob_cached = torch.sigmoid(occ_logits.float())
                    neg_fill = torch.full_like(mask_logits, -20.0)
                if acc_gated is not None:
                    eval_logits = mask_logits
                    if occ_prob_cached is not None and neg_fill is not None:
                        vis_gate = occ_prob_cached >= float(occ_gate_threshold)
                        vis_gate[:, 0:1] = True
                        eval_logits = torch.where(
                            vis_gate.view(mask_logits.shape[0], mask_logits.shape[1], 1, 1, 1),
                            mask_logits,
                            neg_fill,
                        )
                    acc_gated.update_batch(
                        eval_logits, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=True,
                    )
                for th, acc_th in acc_sweep.items():
                    eval_logits_th = mask_logits
                    if occ_prob_cached is not None and neg_fill is not None:
                        vis_gate_th = occ_prob_cached >= th
                        vis_gate_th[:, 0:1] = True
                        eval_logits_th = torch.where(
                            vis_gate_th.view(mask_logits.shape[0], mask_logits.shape[1], 1, 1, 1),
                            mask_logits,
                            neg_fill,
                        )
                    acc_th.update_batch(
                        eval_logits_th, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=True,
                    )
                for g_val, acc_g in acc_joint.items():
                    if occ_logits is not None:
                        eval_g, from_logits_g = _apply_bayesian_occ_gating(
                            mask_logits, occ_logits, g_val, threshold=threshold
                        )
                    else:
                        eval_g, from_logits_g = mask_logits, True
                    acc_g.update_batch(
                        eval_g, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=from_logits_g,
                    )
                if acc_hmm_bayes:
                    p_hmm_c: torch.Tensor | None = None
                    if occ_logits is not None and mask_logits.shape[1] > 1:
                        p_hmm_c = _vos_metrics.hmm_smooth_occ_posterior(
                            occ_logits,
                            stay_prob=float(hmm_bayes_stay),
                            stay_vis=hmm_bayes_stay_vis,
                            stay_abs=hmm_bayes_stay_abs,
                            from_logits=True,
                            pin_t0_visible=True,
                        )
                    for g_val, acc_hb in acc_hmm_bayes.items():
                        if p_hmm_c is not None:
                            eval_hb, fl_hb = _apply_hmm_bayesian_from_p_hmm(
                                mask_logits, p_hmm_c, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                            )
                        else:
                            eval_hb, fl_hb = mask_logits, True
                        acc_hb.update_batch(
                            eval_hb, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=fl_hb,
                        )
                if acc_viterbi is not None:
                    vit_logits = _apply_viterbi_and_blob_filter(mask_logits, occ_logits, prompt)
                    acc_viterbi.update_batch(
                        vit_logits, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=True,
                    )
                s2l_logits_cpu: torch.Tensor | None = None
                s2l_occ_cpu: torch.Tensor | None = None
                rz_c1_cache_cpu: dict[tuple[int, tuple[int, int, int, int]], tuple[torch.Tensor, torch.Tensor | None]] = {}
                if acc_sam2long is not None:
                    s2l_out = _eval_sam2long_batch(
                        eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                    )
                    assert isinstance(s2l_out, tuple)
                    s2l_logits, s2l_occ = s2l_out
                    s2l_logits_cpu, s2l_occ_cpu = s2l_logits, s2l_occ
                    acc_sam2long.update_batch(
                        s2l_logits, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=s2l_occ if s2l_occ is not None else occ_logits,
                        is_pad=batch.is_pad, from_logits=True,
                    )
                    if acc_sam2long_hmm:
                        eff_occ_s2l = s2l_occ if s2l_occ is not None else occ_logits
                        p_hmm_s2l_c: torch.Tensor | None = None
                        if eff_occ_s2l is not None:
                            eff_sv = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                            eff_sa = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                            p_hmm_s2l_c = _vos_metrics.hmm_smooth_occ_posterior(
                                eff_occ_s2l,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=eff_sv,
                                stay_abs=eff_sa,
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                        eff_tau = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                        for g_val, acc_sh in acc_sam2long_hmm.items():
                            if p_hmm_s2l_c is not None:
                                eval_sh, fl_sh = _apply_hmm_bayesian_from_p_hmm(
                                    s2l_logits, p_hmm_s2l_c, g_val, threshold=threshold, tau_vis=eff_tau
                                )
                            else:
                                eval_sh, fl_sh = s2l_logits, True
                            acc_sh.update_batch(
                                eval_sh, targets, batch.dataset_ids,
                                valid_frame_mask=valid, occ_logits=eff_occ_s2l,
                                is_pad=batch.is_pad, from_logits=fl_sh,
                            )
                if acc_roi_zoom is not None:
                    rz_out = _eval_roi_zoom_batch(
                        eval_model,
                        frames,
                        prompt,
                        mask_logits,
                        occ_logits,
                        amp_ctx_factory,
                        mode=str(roi_zoom_mode),
                        area_thresh=float(roi_zoom_area_thresh),
                        return_occ=True,
                        c1_cache=rz_c1_cache_cpu,
                    )
                    rz_logits, rz_occ = rz_out
                    eff_occ_rz = rz_occ if rz_occ is not None else occ_logits
                    acc_roi_zoom.update_batch(
                        rz_logits, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=eff_occ_rz,
                        is_pad=batch.is_pad, from_logits=True,
                    )
                    if acc_roi_zoom_hmm:
                        p_hmm_rz_c: torch.Tensor | None = None
                        if eff_occ_rz is not None:
                            eff_sv_rz = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                            eff_sa_rz = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                            p_hmm_rz_c = _vos_metrics.hmm_smooth_occ_posterior(
                                eff_occ_rz,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=eff_sv_rz,
                                stay_abs=eff_sa_rz,
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                        eff_tau_rz = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                        for g_val, acc_rzh in acc_roi_zoom_hmm.items():
                            if p_hmm_rz_c is not None:
                                eval_rzh, fl_rzh = _apply_hmm_bayesian_from_p_hmm(
                                    rz_logits, p_hmm_rz_c, g_val, threshold=threshold, tau_vis=eff_tau_rz
                                )
                            else:
                                eval_rzh, fl_rzh = rz_logits, True
                            acc_rzh.update_batch(
                                eval_rzh, targets, batch.dataset_ids,
                                valid_frame_mask=valid, occ_logits=eff_occ_rz,
                                is_pad=batch.is_pad, from_logits=fl_rzh,
                            )
                if acc_composed_s2l_rz is not None:
                    if s2l_logits_cpu is None:
                        s2l_comp_c = _eval_sam2long_batch(
                            eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                        )
                        assert isinstance(s2l_comp_c, tuple)
                        s2l_logits_cpu, s2l_occ_cpu = s2l_comp_c
                    p0_comp_c = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                    p0_area_c = (p0_comp_c[:, 0] > 0.5).sum(dim=(-2, -1)).float()
                    use_s2l_c = p0_area_c >= float(composed_s2l_min_area)
                    comp_base_logits_c = torch.where(
                        use_s2l_c.view(-1, 1, 1, 1, 1), s2l_logits_cpu, mask_logits
                    )
                    if occ_logits is not None and s2l_occ_cpu is not None:
                        use_s2l_occ_c = use_s2l_c.view(-1, *([1] * (occ_logits.ndim - 1)))
                        comp_base_occ_c = torch.where(use_s2l_occ_c, s2l_occ_cpu, occ_logits)
                    else:
                        comp_base_occ_c = s2l_occ_cpu if s2l_occ_cpu is not None else occ_logits
                    comp_out_c = _eval_roi_zoom_batch(
                        eval_model,
                        frames,
                        prompt,
                        comp_base_logits_c,
                        comp_base_occ_c,
                        amp_ctx_factory,
                        mode=str(roi_zoom_mode),
                        area_thresh=eff_comp_rz_area,
                        ultra_area_thresh=float(composed_rz_ultra_thresh),
                        return_occ=True,
                        use_v2_tiers=True,
                        use_v2_chunk2_anchor=True,
                        c1_cache=rz_c1_cache_cpu,
                    )
                    comp_logits_c, comp_occ_c = comp_out_c
                    eff_occ_comp_c = comp_occ_c if comp_occ_c is not None else comp_base_occ_c
                    acc_composed_s2l_rz.update_batch(
                        comp_logits_c, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=eff_occ_comp_c,
                        is_pad=batch.is_pad, from_logits=True,
                    )
                    if acc_composed_s2l_rz_hmm:
                        p_hmm_comp_c: torch.Tensor | None = None
                        if eff_occ_comp_c is not None:
                            eff_sv_cc = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                            eff_sa_cc = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                            p_hmm_comp_c = _vos_metrics.hmm_smooth_occ_posterior(
                                eff_occ_comp_c,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=eff_sv_cc,
                                stay_abs=eff_sa_cc,
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                        eff_tau_cc = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                        for g_val, acc_ch in acc_composed_s2l_rz_hmm.items():
                            if p_hmm_comp_c is not None:
                                eval_ch, fl_ch = _apply_hmm_bayesian_from_p_hmm(
                                    comp_logits_c, p_hmm_comp_c, g_val, threshold=threshold, tau_vis=eff_tau_cc
                                )
                            else:
                                eval_ch, fl_ch = comp_logits_c, True
                            acc_ch.update_batch(
                                eval_ch, targets, batch.dataset_ids,
                                valid_frame_mask=valid, occ_logits=eff_occ_comp_c,
                                is_pad=batch.is_pad, from_logits=fl_ch,
                            )
                if acc_tta_hflip is not None and z_tta is not None:
                    acc_tta_hflip.update_batch(
                        z_tta, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=o_tta,
                        is_pad=batch.is_pad, from_logits=True,
                    )
                    if acc_tta_hflip_hmm:
                        p_hmm_tta_c: torch.Tensor | None = None
                        if o_tta is not None:
                            p_hmm_tta_c = _vos_metrics.hmm_smooth_occ_posterior(
                                o_tta,
                                stay_prob=float(hmm_bayes_stay),
                                stay_vis=hmm_bayes_stay_vis,
                                stay_abs=hmm_bayes_stay_abs,
                                from_logits=True,
                                pin_t0_visible=True,
                            )
                        for g_val, acc_thb in acc_tta_hflip_hmm.items():
                            if p_hmm_tta_c is not None:
                                eval_thb, fl_thb = _apply_hmm_bayesian_from_p_hmm(
                                    z_tta, p_hmm_tta_c, g_val, threshold=threshold, tau_vis=float(hmm_bayes_tau_vis)
                                )
                            else:
                                eval_thb, fl_thb = z_tta, True
                            acc_thb.update_batch(
                                eval_thb, targets, batch.dataset_ids,
                                valid_frame_mask=valid, occ_logits=o_tta,
                                is_pad=batch.is_pad, from_logits=fl_thb,
                            )
                    if acc_tta_comp is not None:
                        tta_inner_c = tta_mode_l == "full"
                        tta_rz_c1_cache_c: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = {}
                        tta_s2l_c = _eval_sam2long_batch(
                            eval_model, frames, z_tta, o_tta, amp_ctx_factory, return_occ=True, tta_hflip=tta_inner_c
                        )
                        assert isinstance(tta_s2l_c, tuple)
                        tta_s2l_logits_c, tta_s2l_occ_c = tta_s2l_c
                        p0_tcomp_c = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                        p0_area_tc = (p0_tcomp_c[:, 0] > 0.5).sum(dim=(-2, -1)).float()
                        use_ts2l_c = p0_area_tc >= float(composed_s2l_min_area)
                        tta_comp_base_logits_c = torch.where(
                            use_ts2l_c.view(-1, 1, 1, 1, 1), tta_s2l_logits_c, z_tta
                        )
                        if o_tta is not None and tta_s2l_occ_c is not None:
                            use_ts2l_occ_c = use_ts2l_c.view(-1, *([1] * (o_tta.ndim - 1)))
                            tta_comp_base_occ_c = torch.where(use_ts2l_occ_c, tta_s2l_occ_c, o_tta)
                        else:
                            tta_comp_base_occ_c = tta_s2l_occ_c if tta_s2l_occ_c is not None else o_tta
                        tta_comp_out_c = _eval_roi_zoom_batch(
                            eval_model,
                            frames,
                            prompt,
                            tta_comp_base_logits_c,
                            tta_comp_base_occ_c,
                            amp_ctx_factory,
                            mode=str(roi_zoom_mode),
                            area_thresh=eff_comp_rz_area,
                            ultra_area_thresh=float(composed_rz_ultra_thresh),
                            return_occ=True,
                            use_v2_tiers=True,
                            use_v2_chunk2_anchor=True,
                            c1_cache=tta_rz_c1_cache_c,
                            orig_c1_cache=rz_c1_cache_cpu,
                            tta_hflip=tta_inner_c,
                            tta_batch_2x=eval_tta_batch_2x,
                            tta_max_batch=eval_tta_max_batch,
                        )
                        tta_comp_logits_c, tta_comp_occ_c = tta_comp_out_c
                        eff_occ_tcomp_c = tta_comp_occ_c if tta_comp_occ_c is not None else tta_comp_base_occ_c
                        acc_tta_comp.update_batch(
                            tta_comp_logits_c, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=eff_occ_tcomp_c,
                            is_pad=batch.is_pad, from_logits=True,
                        )
                        if acc_tta_comp_hmm:
                            p_hmm_tcomp_c: torch.Tensor | None = None
                            if eff_occ_tcomp_c is not None:
                                eff_sv_tcc = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                                eff_sa_tcc = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                                p_hmm_tcomp_c = _vos_metrics.hmm_smooth_occ_posterior(
                                    eff_occ_tcomp_c,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=eff_sv_tcc,
                                    stay_abs=eff_sa_tcc,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                            eff_tau_tcc = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                            for g_val, acc_tch in acc_tta_comp_hmm.items():
                                if p_hmm_tcomp_c is not None:
                                    eval_tch, fl_tch = _apply_hmm_bayesian_from_p_hmm(
                                        tta_comp_logits_c, p_hmm_tcomp_c, g_val, threshold=threshold, tau_vis=eff_tau_tcc
                                    )
                                else:
                                    eval_tch, fl_tch = tta_comp_logits_c, True
                                acc_tch.update_batch(
                                    eval_tch, targets, batch.dataset_ids,
                                    valid_frame_mask=valid, occ_logits=eff_occ_tcomp_c,
                                    is_pad=batch.is_pad, from_logits=fl_tch,
                                )

                # CPU fallback for Gen 9 Eval-v3 & MS-640 (strictly separate keys!)
                c_adj_cpu: torch.Tensor | None = None
                if eval_v3 or eval_multiscale_640:
                    c_adj_cpu = _compute_causal_adj_frame_corr(frames)
                if eval_v3 and c_adj_cpu is not None:
                    if acc_v3_hmm:
                        p_hmm_v2_c = (
                            _hmm_filter_occ_adaptive(occ_logits, c_adj_cpu, pin_t0_visible=True)
                            if occ_logits is not None
                            else None
                        )
                        for g_val, acc_vh in acc_v3_hmm.items():
                            if p_hmm_v2_c is not None:
                                pb_vh_c = _apply_hmm_bayes_v2_gate(
                                    mask_logits, p_hmm_v2_c, c_adj_cpu, gamma=g_val, threshold=threshold
                                ).float()
                                acc_vh.update_batch(
                                    pb_vh_c, targets, batch.dataset_ids,
                                    valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=False,
                                )
                            else:
                                acc_vh.update_batch(
                                    mask_logits, targets, batch.dataset_ids,
                                    valid_frame_mask=valid, occ_logits=occ_logits, is_pad=batch.is_pad, from_logits=True,
                                )
                    if acc_v3_roi is not None:
                        v3_rz_l_c, v3_rz_o_c = _eval_roi_zoom_v3_batch(
                            eval_model, frames, prompt, mask_logits, occ_logits, amp_ctx_factory,
                            c_adj=c_adj_cpu, tta_hflip=False, guard4_iou_thresh=eval_roi_guard4_iou_thresh, return_occ=True,
                        )
                        acc_v3_roi.update_batch(
                            v3_rz_l_c, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=v3_rz_o_c if v3_rz_o_c is not None else occ_logits,
                            is_pad=batch.is_pad, from_logits=True,
                        )
                    if acc_v3_comp is not None:
                        if s2l_logits_cpu is None:
                            s2l_v3_c = _eval_sam2long_batch(
                                eval_model, frames, mask_logits, occ_logits, amp_ctx_factory, return_occ=True
                            )
                            assert isinstance(s2l_v3_c, tuple)
                            s2l_logits_cpu, s2l_occ_cpu = s2l_v3_c
                        p0_v3c = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                        use_s2l_v3c = (p0_v3c[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= float(composed_s2l_min_area)
                        v3_bl_c = torch.where(use_s2l_v3c.view(-1, 1, 1, 1, 1), s2l_logits_cpu, mask_logits)
                        if occ_logits is not None and s2l_occ_cpu is not None:
                            v3_bo_c = torch.where(
                                use_s2l_v3c.view(-1, *([1] * (occ_logits.ndim - 1))), s2l_occ_cpu, occ_logits
                            )
                        else:
                            v3_bo_c = s2l_occ_cpu if s2l_occ_cpu is not None else occ_logits
                        v3_cl_c, v3_co_c = _eval_roi_zoom_v3_batch(
                            eval_model, frames, prompt, v3_bl_c, v3_bo_c, amp_ctx_factory,
                            c_adj=c_adj_cpu, tta_hflip=False, guard4_iou_thresh=eval_roi_guard4_iou_thresh, return_occ=True,
                        )
                        eff_v3_co_c = v3_co_c if v3_co_c is not None else v3_bo_c
                        acc_v3_comp.update_batch(
                            v3_cl_c, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=eff_v3_co_c, is_pad=batch.is_pad, from_logits=True,
                        )
                        if acc_v3_comp_hmm:
                            p_hmm_v3c_c = (
                                _hmm_filter_occ_adaptive(eff_v3_co_c, c_adj_cpu, pin_t0_visible=True)
                                if eff_v3_co_c is not None
                                else None
                            )
                            for g_val, acc_vch in acc_v3_comp_hmm.items():
                                if p_hmm_v3c_c is not None:
                                    acc_vch.update_batch(
                                        _apply_hmm_bayes_v2_gate(
                                            v3_cl_c, p_hmm_v3c_c, c_adj_cpu, gamma=g_val, threshold=threshold
                                        ).float(),
                                        targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_v3_co_c, is_pad=batch.is_pad, from_logits=False,
                                    )
                                else:
                                    acc_vch.update_batch(
                                        v3_cl_c, targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_v3_co_c, is_pad=batch.is_pad, from_logits=True,
                                    )
                    if acc_v3_tta is not None and z_tta_v3 is not None:
                        acc_v3_tta.update_batch(
                            z_tta_v3, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=o_tta_v3, is_pad=batch.is_pad, from_logits=True,
                        )
                        if acc_v3_tta_hmm:
                            p_hmm_v3t_c = (
                                _hmm_filter_occ_adaptive(o_tta_v3, c_adj_cpu, pin_t0_visible=True)
                                if o_tta_v3 is not None
                                else None
                            )
                            for g_val, acc_vth in acc_v3_tta_hmm.items():
                                if p_hmm_v3t_c is not None:
                                    acc_vth.update_batch(
                                        _apply_hmm_bayes_v2_gate(
                                            z_tta_v3, p_hmm_v3t_c, c_adj_cpu, gamma=g_val, threshold=threshold
                                        ).float(),
                                        targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=o_tta_v3, is_pad=batch.is_pad, from_logits=False,
                                    )
                                else:
                                    acc_vth.update_batch(
                                        z_tta_v3, targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=o_tta_v3, is_pad=batch.is_pad, from_logits=True,
                                    )
                        if acc_v3_tta_comp is not None:
                            v3_in_c = tta_mode_l == "full"
                            v3_ts2l_c = _eval_sam2long_batch(
                                eval_model, frames, z_tta_v3, o_tta_v3, amp_ctx_factory,
                                return_occ=True, tta_hflip=v3_in_c, tta_batch_2x=eval_tta_batch_2x,
                                tta_max_batch=eval_tta_max_batch, tta_fusion=v3_tta_fusion_l,
                                tta_clamp=eval_tta_clamp, tta_conf_beta=eval_tta_conf_beta,
                            )
                            assert isinstance(v3_ts2l_c, tuple)
                            v3_ts2l_lc, v3_ts2l_oc = v3_ts2l_c
                            p0_vtc = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                            use_ts2l_vtc = (p0_vtc[:, 0] > 0.5).sum(dim=(-2, -1)).float() >= float(composed_s2l_min_area)
                            vt_bl_c = torch.where(use_ts2l_vtc.view(-1, 1, 1, 1, 1), v3_ts2l_lc, z_tta_v3)
                            if o_tta_v3 is not None and v3_ts2l_oc is not None:
                                vt_bo_c = torch.where(
                                    use_ts2l_vtc.view(-1, *([1] * (o_tta_v3.ndim - 1))), v3_ts2l_oc, o_tta_v3
                                )
                            else:
                                vt_bo_c = v3_ts2l_oc if v3_ts2l_oc is not None else o_tta_v3
                            v3_tcl_c, v3_tco_c = _eval_roi_zoom_v3_batch(
                                eval_model, frames, prompt, vt_bl_c, vt_bo_c, amp_ctx_factory,
                                c_adj=c_adj_cpu, tta_hflip=v3_in_c, tta_batch_2x=eval_tta_batch_2x, tta_max_batch=eval_tta_max_batch,
                                tta_fusion=v3_tta_fusion_l, tta_clamp=eval_tta_clamp, tta_conf_beta=eval_tta_conf_beta,
                                guard4_iou_thresh=eval_roi_guard4_iou_thresh, return_occ=True,
                            )
                            eff_v3_tco_c = v3_tco_c if v3_tco_c is not None else vt_bo_c
                            acc_v3_tta_comp.update_batch(
                                v3_tcl_c, targets, batch.dataset_ids,
                                valid_frame_mask=valid, occ_logits=eff_v3_tco_c, is_pad=batch.is_pad, from_logits=True,
                            )
                            if acc_v3_tta_comp_hmm:
                                p_hmm_v3tc_c = (
                                    _hmm_filter_occ_adaptive(eff_v3_tco_c, c_adj_cpu, pin_t0_visible=True)
                                    if eff_v3_tco_c is not None
                                    else None
                                )
                                for g_val, acc_vtch in acc_v3_tta_comp_hmm.items():
                                    if p_hmm_v3tc_c is not None:
                                        acc_vtch.update_batch(
                                            _apply_hmm_bayes_v2_gate(
                                                v3_tcl_c, p_hmm_v3tc_c, c_adj_cpu, gamma=g_val, threshold=threshold
                                            ).float(),
                                            targets, batch.dataset_ids,
                                            valid_frame_mask=valid, occ_logits=eff_v3_tco_c, is_pad=batch.is_pad, from_logits=False,
                                        )
                                    else:
                                        acc_vtch.update_batch(
                                            v3_tcl_c, targets, batch.dataset_ids,
                                            valid_frame_mask=valid, occ_logits=eff_v3_tco_c, is_pad=batch.is_pad, from_logits=True,
                                        )
                if eval_multiscale_640 and acc_ms640_tta is not None and c_adj_cpu is not None:
                    B_ms, T_ms, C_ms, H_ms, W_ms = frames.shape
                    ms_hw = 640 if max(H_ms, W_ms) >= 256 else int(round(max(H_ms, W_ms) * 1.25 / 16.0) * 16)
                    ms_hw = max(ms_hw, max(H_ms, W_ms))
                    fr_640_c = F.interpolate(
                        frames.reshape(B_ms * T_ms, C_ms, H_ms, W_ms).float(),
                        size=(ms_hw, ms_hw), mode="bilinear", align_corners=False,
                    ).to(dtype=frames.dtype).reshape(B_ms, T_ms, C_ms, ms_hw, ms_hw)
                    pm_4d_msc = prompt if prompt.ndim == 4 else prompt.unsqueeze(1)
                    pm_640_c = (F.interpolate(pm_4d_msc.float(), size=(ms_hw, ms_hw), mode="nearest") > 0.5).to(dtype=prompt.dtype)
                    z_640_c, o_640_c, _, _ = _eval_model_forward_tta(
                        eval_model, fr_640_c, pm_640_c, amp_ctx_factory,
                        tta_hflip=eval_tta_hflip, batch_2x=eval_tta_batch_2x, max_batch=eval_ms640_max_batch,
                        fusion_mode=v3_tta_fusion_l if eval_v3 else "prob_mean",
                        clamp_val=eval_tta_clamp, conf_beta=eval_tta_conf_beta,
                    )
                    z_640_dnc = F.interpolate(
                        z_640_c.reshape(B_ms * T_ms, 1, ms_hw, ms_hw).float(),
                        size=(H_ms, W_ms), mode="bilinear", align_corners=False,
                    ).reshape(B_ms, T_ms, 1, H_ms, W_ms)
                    w_ms = max(0.0, min(1.0, float(eval_ms640_weight)))
                    z_ref_c = z_tta_v3 if z_tta_v3 is not None else (z_tta if z_tta is not None else mask_logits)
                    o_ref_c = o_tta_v3 if o_tta_v3 is not None else (o_tta if o_tta is not None else occ_logits)
                    z_ms_c = ((1.0 - w_ms) * z_ref_c.float() + w_ms * z_640_dnc).to(dtype=mask_logits.dtype)
                    o_ms_c = (
                        ((1.0 - w_ms) * o_ref_c.float() + w_ms * o_640_c.float()).to(dtype=o_ref_c.dtype)
                        if (o_ref_c is not None and o_640_c is not None)
                        else o_ref_c
                    )
                    acc_ms640_tta.update_batch(
                        z_ms_c, targets, batch.dataset_ids,
                        valid_frame_mask=valid, occ_logits=o_ms_c, is_pad=batch.is_pad, from_logits=True,
                    )
                    if acc_ms640_comp is not None:
                        ms_cl_c, ms_co_c = _eval_roi_zoom_v3_batch(
                            eval_model, frames, prompt, z_ms_c, o_ms_c, amp_ctx_factory,
                            c_adj=c_adj_cpu, tta_hflip=(eval_tta_hflip and tta_mode_l == "full"),
                            tta_batch_2x=eval_tta_batch_2x, tta_max_batch=eval_tta_max_batch,
                            tta_fusion=v3_tta_fusion_l if eval_v3 else "prob_mean",
                            tta_clamp=eval_tta_clamp, tta_conf_beta=eval_tta_conf_beta,
                            guard4_iou_thresh=eval_roi_guard4_iou_thresh, return_occ=True,
                        )
                        eff_ms_oc = ms_co_c if ms_co_c is not None else o_ms_c
                        acc_ms640_comp.update_batch(
                            ms_cl_c, targets, batch.dataset_ids,
                            valid_frame_mask=valid, occ_logits=eff_ms_oc, is_pad=batch.is_pad, from_logits=True,
                        )
                        if acc_ms640_comp_hmm:
                            p_hmm_msc = (
                                _hmm_filter_occ_adaptive(eff_ms_oc, c_adj_cpu, pin_t0_visible=True)
                                if eff_ms_oc is not None
                                else None
                            )
                            for g_val, acc_msh in acc_ms640_comp_hmm.items():
                                if p_hmm_msc is not None:
                                    acc_msh.update_batch(
                                        _apply_hmm_bayes_v2_gate(
                                            ms_cl_c, p_hmm_msc, c_adj_cpu, gamma=g_val, threshold=threshold
                                        ).float(),
                                        targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_ms_oc, is_pad=batch.is_pad, from_logits=False,
                                    )
                                else:
                                    acc_msh.update_batch(
                                        ms_cl_c, targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_ms_oc, is_pad=batch.is_pad, from_logits=True,
                                    )
                        if acc_ms640_comp_std_hmm:
                            eff_sv_msc = 0.85 if hmm_bayes_stay_vis is None else float(hmm_bayes_stay_vis)
                            eff_sa_msc = 0.72 if hmm_bayes_stay_abs is None else float(hmm_bayes_stay_abs)
                            eff_tau_msc = float(hmm_bayes_tau_vis) if float(hmm_bayes_tau_vis) < 1.0 else 0.70
                            p_hmm_ms_stdc = (
                                _vos_metrics.hmm_smooth_occ_posterior(
                                    eff_ms_oc,
                                    stay_prob=float(hmm_bayes_stay),
                                    stay_vis=eff_sv_msc,
                                    stay_abs=eff_sa_msc,
                                    from_logits=True,
                                    pin_t0_visible=True,
                                )
                                if eff_ms_oc is not None
                                else None
                            )
                            for g_val, acc_msh_std in acc_ms640_comp_std_hmm.items():
                                if p_hmm_ms_stdc is not None:
                                    ev_msc_s, fl_msc_s = _apply_hmm_bayesian_from_p_hmm(
                                        ms_cl_c, p_hmm_ms_stdc, g_val, threshold=threshold, tau_vis=eff_tau_msc
                                    )
                                    acc_msh_std.update_batch(
                                        ev_msc_s.float() if ev_msc_s.dtype == torch.bool else ev_msc_s,
                                        targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_ms_oc, is_pad=batch.is_pad,
                                        from_logits=bool(fl_msc_s and ev_msc_s.dtype != torch.bool),
                                    )
                                else:
                                    acc_msh_std.update_batch(
                                        ms_cl_c, targets, batch.dataset_ids,
                                        valid_frame_mask=valid, occ_logits=eff_ms_oc, is_pad=batch.is_pad, from_logits=True,
                                    )

        # Single batched DDP all-reduce + single D2H transfer across ALL accumulators (`18+ -> 1`, `#563` 1D)!
        all_accs: list[VOSMetricAccumulator] = [acc]
        if acc_gated is not None:
            all_accs.append(acc_gated)
        all_accs.extend(acc_sweep.values())
        all_accs.extend(acc_joint.values())
        all_accs.extend(acc_hmm_bayes.values())
        if acc_viterbi is not None:
            all_accs.append(acc_viterbi)
        if acc_sam2long is not None:
            all_accs.append(acc_sam2long)
        all_accs.extend(acc_sam2long_hmm.values())
        if acc_roi_zoom is not None:
            all_accs.append(acc_roi_zoom)
        all_accs.extend(acc_roi_zoom_hmm.values())
        if acc_composed_s2l_rz is not None:
            all_accs.append(acc_composed_s2l_rz)
        all_accs.extend(acc_composed_s2l_rz_hmm.values())
        if acc_tta_hflip is not None:
            all_accs.append(acc_tta_hflip)
        all_accs.extend(acc_tta_hflip_hmm.values())
        if acc_tta_comp is not None:
            all_accs.append(acc_tta_comp)
        all_accs.extend(acc_tta_comp_hmm.values())
        all_accs.extend(acc_v3_hmm.values())
        if acc_v3_roi is not None:
            all_accs.append(acc_v3_roi)
        if acc_v3_comp is not None:
            all_accs.append(acc_v3_comp)
        all_accs.extend(acc_v3_comp_hmm.values())
        if acc_v3_tta is not None:
            all_accs.append(acc_v3_tta)
        all_accs.extend(acc_v3_tta_hmm.values())
        if acc_v3_tta_comp is not None:
            all_accs.append(acc_v3_tta_comp)
        all_accs.extend(acc_v3_tta_comp_hmm.values())
        if acc_ms640_tta is not None:
            all_accs.append(acc_ms640_tta)
        if acc_ms640_comp is not None:
            all_accs.append(acc_ms640_comp)
        all_accs.extend(acc_ms640_comp_hmm.values())
        all_accs.extend(acc_ms640_comp_std_hmm.values())
        VOSMetricAccumulator.sync_many_distributed(all_accs, ctx.device)

        if ctx.is_distributed:
            mean_loss = loss_sum / max(1, n_batches)
            dist.all_reduce(mean_loss, op=dist.ReduceOp.AVG)
            val_loss = float(mean_loss.item())
        else:
            val_loss = float((loss_sum / max(1, n_batches)).item())

        summary = acc.summarize()
        summary["val_loss"] = round(val_loss, 6)
        if acc_gated is not None:
            gated_summary = acc_gated.summarize()
            gated_summary["val_loss"] = round(val_loss, 6)
            summary["occ_gated"] = gated_summary
            summary["occ_gated_jf"] = gated_summary["J_and_F"]
        if acc_sweep:
            sweep_by_th: dict[str, dict[str, Any]] = {}
            best_th = sweep_thresholds[0]
            best_th_jf = -1.0
            for th, acc_th in acc_sweep.items():
                s_th = acc_th.summarize()
                s_th["val_loss"] = round(val_loss, 6)
                sweep_by_th[f"{th:g}"] = s_th
                if float(s_th["J_and_F"]) > best_th_jf:
                    best_th_jf = float(s_th["J_and_F"])
                    best_th = th
            summary["occ_gated_by_thresh"] = sweep_by_th
            summary["best_occ_gate_thresh"] = best_th
            summary["best_occ_gated_jf"] = best_th_jf
        if acc_joint:
            joint_by_g: dict[str, dict[str, Any]] = {}
            best_g = joint_gammas[0]
            best_g_jf = -1.0
            for g_val, acc_g in acc_joint.items():
                s_g = acc_g.summarize()
                s_g["val_loss"] = round(val_loss, 6)
                joint_by_g[f"{g_val:g}"] = s_g
                if float(s_g["J_and_F"]) > best_g_jf:
                    best_g_jf = float(s_g["J_and_F"])
                    best_g = g_val
            summary["joint_gated_by_gamma"] = joint_by_g
            summary["best_joint_gamma"] = best_g
            summary["best_joint_gated_jf"] = best_g_jf
        if acc_hmm_bayes:
            hb_by_g: dict[str, dict[str, Any]] = {}
            best_hb_g = hmm_gammas[0]
            best_hb_jf = -1.0
            for g_val, acc_hb in acc_hmm_bayes.items():
                s_hb = acc_hb.summarize()
                s_hb["val_loss"] = round(val_loss, 6)
                hb_by_g[f"{g_val:g}"] = s_hb
                if float(s_hb["J_and_F"]) > best_hb_jf:
                    best_hb_jf = float(s_hb["J_and_F"])
                    best_hb_g = g_val
            summary["hmm_bayes_stay"] = float(hmm_bayes_stay)
            if hmm_bayes_stay_vis is not None:
                summary["hmm_bayes_stay_vis"] = float(hmm_bayes_stay_vis)
            if hmm_bayes_stay_abs is not None:
                summary["hmm_bayes_stay_abs"] = float(hmm_bayes_stay_abs)
            if float(hmm_bayes_tau_vis) < 1.0:
                summary["hmm_bayes_tau_vis"] = float(hmm_bayes_tau_vis)
            summary["hmm_bayes_by_gamma"] = hb_by_g
            summary["hmm_bayes_best_gamma"] = best_hb_g
            summary["hmm_bayes_best_jf"] = best_hb_jf
        if acc_viterbi is not None:
            vit_s = acc_viterbi.summarize()
            vit_s["val_loss"] = round(val_loss, 6)
            summary["viterbi"] = vit_s
            summary["viterbi_jf"] = vit_s["J_and_F"]
        if acc_sam2long is not None:
            s2l_s = acc_sam2long.summarize()
            s2l_s["val_loss"] = round(val_loss, 6)
            summary["sam2long"] = s2l_s
            summary["sam2long_jf"] = s2l_s["J_and_F"]
        if acc_sam2long_hmm:
            sh_by_g: dict[str, dict[str, Any]] = {}
            best_sh_g = s2l_hmm_gammas[0]
            best_sh_jf = -1.0
            best_sh_s: dict[str, Any] | None = None
            for g_val, acc_sh in acc_sam2long_hmm.items():
                s_sh = acc_sh.summarize()
                s_sh["val_loss"] = round(val_loss, 6)
                sh_by_g[f"{g_val:g}"] = s_sh
                if float(s_sh["J_and_F"]) > best_sh_jf:
                    best_sh_jf = float(s_sh["J_and_F"])
                    best_sh_g = g_val
                    best_sh_s = s_sh
            summary["sam2long_hmm_bayes_by_gamma"] = sh_by_g
            summary["sam2long_hmm_bayes_best_gamma"] = best_sh_g
            summary["sam2long_hmm_bayes_jf"] = best_sh_jf
            if best_sh_s is not None:
                summary["sam2long_hmm_bayes"] = best_sh_s
        if acc_roi_zoom is not None:
            rz_s = acc_roi_zoom.summarize()
            rz_s["val_loss"] = round(val_loss, 6)
            summary["roi_zoom"] = rz_s
            summary["roi_zoom_jf"] = rz_s["J_and_F"]
            summary["roi_zoom_mode"] = str(roi_zoom_mode)
        if acc_roi_zoom_hmm:
            rzh_by_g: dict[str, dict[str, Any]] = {}
            best_rzh_g = rz_hmm_gammas[0]
            best_rzh_jf = -1.0
            best_rzh_s: dict[str, Any] | None = None
            for g_val, acc_rzh in acc_roi_zoom_hmm.items():
                s_rzh = acc_rzh.summarize()
                s_rzh["val_loss"] = round(val_loss, 6)
                rzh_by_g[f"{g_val:g}"] = s_rzh
                if float(s_rzh["J_and_F"]) > best_rzh_jf:
                    best_rzh_jf = float(s_rzh["J_and_F"])
                    best_rzh_g = g_val
                    best_rzh_s = s_rzh
            summary["roi_zoom_hmm_bayes_by_gamma"] = rzh_by_g
            summary["roi_zoom_hmm_bayes_best_gamma"] = best_rzh_g
            summary["roi_zoom_hmm_bayes_jf"] = best_rzh_jf
            if best_rzh_s is not None:
                summary["roi_zoom_hmm_bayes"] = best_rzh_s
        if acc_composed_s2l_rz is not None:
            comp_s = acc_composed_s2l_rz.summarize()
            comp_s["val_loss"] = round(val_loss, 6)
            summary["composed_s2l_rz"] = comp_s
            summary["composed_s2l_rz_jf"] = comp_s["J_and_F"]
            summary["composed_s2l_rz_area_thresh"] = eff_comp_rz_area
            summary["composed_s2l_rz_s2l_min_area"] = float(composed_s2l_min_area)
        if acc_composed_s2l_rz_hmm:
            ch_by_g: dict[str, dict[str, Any]] = {}
            best_ch_g = comp_hmm_gammas[0]
            best_ch_jf = -1.0
            best_ch_s: dict[str, Any] | None = None
            for g_val, acc_ch in acc_composed_s2l_rz_hmm.items():
                s_ch = acc_ch.summarize()
                s_ch["val_loss"] = round(val_loss, 6)
                ch_by_g[f"{g_val:g}"] = s_ch
                if float(s_ch["J_and_F"]) > best_ch_jf:
                    best_ch_jf = float(s_ch["J_and_F"])
                    best_ch_g = g_val
                    best_ch_s = s_ch
            summary["composed_s2l_rz_hmm_bayes_by_gamma"] = ch_by_g
            summary["composed_s2l_rz_hmm_bayes_best_gamma"] = best_ch_g
            summary["composed_s2l_rz_hmm_bayes_jf"] = best_ch_jf
            if best_ch_s is not None:
                summary["composed_s2l_rz_hmm_bayes"] = best_ch_s
        if acc_tta_hflip is not None:
            tta_s = acc_tta_hflip.summarize()
            tta_s["val_loss"] = round(val_loss, 6)
            summary["tta_hflip"] = tta_s
            summary["tta_hflip_jf"] = tta_s["J_and_F"]
            summary["tta_hflip_mode"] = tta_mode_l
        if acc_tta_hflip_hmm:
            thb_by_g: dict[str, dict[str, Any]] = {}
            best_thb_g = tta_hmm_gammas[0]
            best_thb_jf = -1.0
            best_thb_s: dict[str, Any] | None = None
            for g_val, acc_thb in acc_tta_hflip_hmm.items():
                s_thb = acc_thb.summarize()
                s_thb["val_loss"] = round(val_loss, 6)
                thb_by_g[f"{g_val:g}"] = s_thb
                if float(s_thb["J_and_F"]) > best_thb_jf:
                    best_thb_jf = float(s_thb["J_and_F"])
                    best_thb_g = g_val
                    best_thb_s = s_thb
            summary["tta_hflip_hmm_bayes_by_gamma"] = thb_by_g
            summary["tta_hflip_hmm_bayes_best_gamma"] = best_thb_g
            summary["tta_hflip_hmm_bayes_jf"] = best_thb_jf
            if best_thb_s is not None:
                summary["tta_hflip_hmm_bayes"] = best_thb_s
        if acc_tta_comp is not None:
            tc_s = acc_tta_comp.summarize()
            tc_s["val_loss"] = round(val_loss, 6)
            summary["tta_hflip_composed_s2l_rz"] = tc_s
            summary["tta_hflip_composed_s2l_rz_jf"] = tc_s["J_and_F"]
        if acc_tta_comp_hmm:
            tch_by_g: dict[str, dict[str, Any]] = {}
            best_tch_g = tta_comp_hmm_gammas[0]
            best_tch_jf = -1.0
            best_tch_s: dict[str, Any] | None = None
            for g_val, acc_tch in acc_tta_comp_hmm.items():
                s_tch = acc_tch.summarize()
                s_tch["val_loss"] = round(val_loss, 6)
                tch_by_g[f"{g_val:g}"] = s_tch
                if float(s_tch["J_and_F"]) > best_tch_jf:
                    best_tch_jf = float(s_tch["J_and_F"])
                    best_tch_g = g_val
                    best_tch_s = s_tch
            summary["tta_hflip_composed_s2l_rz_hmm_bayes_by_gamma"] = tch_by_g
            summary["tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"] = best_tch_g
            summary["tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = best_tch_jf
            if best_tch_s is not None:
                summary["tta_hflip_composed_s2l_rz_hmm_bayes"] = best_tch_s

        # Gen 9 Eval-v3 & MS-640 summary keys (strictly separate from all legacy keys!)
        if acc_v3_hmm:
            v3h_by_g: dict[str, dict[str, Any]] = {}
            best_v3h_g = v3_gammas[0]
            best_v3h_jf = -1.0
            best_v3h_s: dict[str, Any] | None = None
            for g_val, acc_vh in acc_v3_hmm.items():
                s_vh = acc_vh.summarize()
                s_vh["val_loss"] = round(val_loss, 6)
                v3h_by_g[f"{g_val:g}"] = s_vh
                if float(s_vh["J_and_F"]) > best_v3h_jf:
                    best_v3h_jf = float(s_vh["J_and_F"])
                    best_v3h_g = g_val
                    best_v3h_s = s_vh
            summary["eval_v3_hmm_v2_by_gamma"] = v3h_by_g
            summary["eval_v3_hmm_v2_best_gamma"] = best_v3h_g
            summary["eval_v3_hmm_v2_jf"] = best_v3h_jf
            if best_v3h_s is not None:
                summary["eval_v3_hmm_v2"] = best_v3h_s
        if acc_v3_roi is not None:
            v3r_s = acc_v3_roi.summarize()
            v3r_s["val_loss"] = round(val_loss, 6)
            summary["eval_v3_roi_v3"] = v3r_s
            summary["eval_v3_roi_v3_jf"] = v3r_s["J_and_F"]
        if acc_v3_comp is not None:
            v3c_s = acc_v3_comp.summarize()
            v3c_s["val_loss"] = round(val_loss, 6)
            summary["eval_v3_composed_raw"] = v3c_s
            summary["eval_v3_composed_raw_jf"] = v3c_s["J_and_F"]
        if acc_v3_comp_hmm:
            v3ch_by_g: dict[str, dict[str, Any]] = {}
            best_v3ch_g = v3_gammas[0]
            best_v3ch_jf = -1.0
            best_v3ch_s: dict[str, Any] | None = None
            for g_val, acc_vch in acc_v3_comp_hmm.items():
                s_vch = acc_vch.summarize()
                s_vch["val_loss"] = round(val_loss, 6)
                v3ch_by_g[f"{g_val:g}"] = s_vch
                if float(s_vch["J_and_F"]) > best_v3ch_jf:
                    best_v3ch_jf = float(s_vch["J_and_F"])
                    best_v3ch_g = g_val
                    best_v3ch_s = s_vch
            summary["eval_v3_composed_by_gamma"] = v3ch_by_g
            summary["eval_v3_composed_best_gamma"] = best_v3ch_g
            summary["eval_v3_composed_jf"] = best_v3ch_jf
            if best_v3ch_s is not None:
                summary["eval_v3_composed"] = best_v3ch_s
        if acc_v3_tta is not None:
            v3t_s = acc_v3_tta.summarize()
            v3t_s["val_loss"] = round(val_loss, 6)
            summary["eval_v3_tta"] = v3t_s
            summary["eval_v3_tta_jf"] = v3t_s["J_and_F"]
            summary["eval_v3_tta_fusion"] = v3_tta_fusion_l
        if acc_v3_tta_hmm:
            v3th_by_g: dict[str, dict[str, Any]] = {}
            best_v3th_g = v3_gammas[0]
            best_v3th_jf = -1.0
            best_v3th_s: dict[str, Any] | None = None
            for g_val, acc_vth in acc_v3_tta_hmm.items():
                s_vth = acc_vth.summarize()
                s_vth["val_loss"] = round(val_loss, 6)
                v3th_by_g[f"{g_val:g}"] = s_vth
                if float(s_vth["J_and_F"]) > best_v3th_jf:
                    best_v3th_jf = float(s_vth["J_and_F"])
                    best_v3th_g = g_val
                    best_v3th_s = s_vth
            summary["eval_v3_tta_hmm_v2_by_gamma"] = v3th_by_g
            summary["eval_v3_tta_hmm_v2_best_gamma"] = best_v3th_g
            summary["eval_v3_tta_hmm_v2_jf"] = best_v3th_jf
            if best_v3th_s is not None:
                summary["eval_v3_tta_hmm_v2"] = best_v3th_s
        if acc_v3_tta_comp is not None:
            v3tc_s = acc_v3_tta_comp.summarize()
            v3tc_s["val_loss"] = round(val_loss, 6)
            summary["eval_v3_tta_composed_raw"] = v3tc_s
            summary["eval_v3_tta_composed_raw_jf"] = v3tc_s["J_and_F"]
        if acc_v3_tta_comp_hmm:
            v3tch_by_g: dict[str, dict[str, Any]] = {}
            best_v3tch_g = v3_gammas[0]
            best_v3tch_jf = -1.0
            best_v3tch_s: dict[str, Any] | None = None
            for g_val, acc_vtch in acc_v3_tta_comp_hmm.items():
                s_vtch = acc_vtch.summarize()
                s_vtch["val_loss"] = round(val_loss, 6)
                v3tch_by_g[f"{g_val:g}"] = s_vtch
                if float(s_vtch["J_and_F"]) > best_v3tch_jf:
                    best_v3tch_jf = float(s_vtch["J_and_F"])
                    best_v3tch_g = g_val
                    best_v3tch_s = s_vtch
            summary["eval_v3_tta_composed_by_gamma"] = v3tch_by_g
            summary["eval_v3_tta_composed_best_gamma"] = best_v3tch_g
            summary["eval_v3_tta_composed_jf"] = best_v3tch_jf
            if best_v3tch_s is not None:
                summary["eval_v3_tta_composed"] = best_v3tch_s
        if acc_ms640_tta is not None:
            ms_s = acc_ms640_tta.summarize()
            ms_s["val_loss"] = round(val_loss, 6)
            summary["ms640_tta"] = ms_s
            summary["ms640_tta_jf"] = ms_s["J_and_F"]
        if acc_ms640_comp is not None:
            msc_s = acc_ms640_comp.summarize()
            msc_s["val_loss"] = round(val_loss, 6)
            summary["ms640_tta_composed"] = msc_s
            summary["ms640_tta_composed_jf"] = msc_s["J_and_F"]
        if acc_ms640_comp_hmm:
            msh_by_g: dict[str, dict[str, Any]] = {}
            best_msh_g = ms640_gammas[0]
            best_msh_jf = -1.0
            best_msh_s: dict[str, Any] | None = None
            for g_val, acc_msh in acc_ms640_comp_hmm.items():
                s_msh = acc_msh.summarize()
                s_msh["val_loss"] = round(val_loss, 6)
                msh_by_g[f"{g_val:g}"] = s_msh
                if float(s_msh["J_and_F"]) > best_msh_jf:
                    best_msh_jf = float(s_msh["J_and_F"])
                    best_msh_g = g_val
                    best_msh_s = s_msh
            summary["ms640_tta_composed_by_gamma"] = msh_by_g
            summary["ms640_tta_composed_best_gamma"] = best_msh_g
            summary["ms640_tta_composed_s2l_rz_hmm_best"] = best_msh_jf
            summary["eval_v3_ms640_hmm_v2_jf"] = best_msh_jf
            summary["eval_v3_ms640_hmm_v2_best_gamma"] = best_msh_g
            summary["eval_v3_ms640_hmm_v2_by_gamma"] = msh_by_g
            if best_msh_s is not None:
                summary["ms640_tta_composed_hmm"] = best_msh_s
                summary["eval_v3_ms640_hmm_v2"] = best_msh_s
        if acc_ms640_comp_std_hmm:
            msh_std_by_g: dict[str, dict[str, Any]] = {}
            best_msh_std_g = ms640_gammas[0]
            best_msh_std_jf = -1.0
            best_msh_std_s: dict[str, Any] | None = None
            for g_val, acc_msh_std in acc_ms640_comp_std_hmm.items():
                s_msh_std = acc_msh_std.summarize()
                s_msh_std["val_loss"] = round(val_loss, 6)
                msh_std_by_g[f"{g_val:g}"] = s_msh_std
                if float(s_msh_std["J_and_F"]) > best_msh_std_jf:
                    best_msh_std_jf = float(s_msh_std["J_and_F"])
                    best_msh_std_g = g_val
                    best_msh_std_s = s_msh_std
            summary["eval_v3_ms640_std_hmm_by_gamma"] = msh_std_by_g
            summary["eval_v3_ms640_std_hmm_best_gamma"] = best_msh_std_g
            summary["eval_v3_ms640_std_hmm_jf"] = best_msh_std_jf
            if best_msh_std_s is not None:
                summary["eval_v3_ms640_std_hmm"] = best_msh_std_s
        return summary
    finally:
        eval_model.train(was_training)
        model.train(was_training)


# =============================================================================
# Pending Step Record (Zero Mid-Step Syncs!)
# =============================================================================


@dataclass
class _PendingVOSStep:
    step: int
    cur_lr: float
    is_profile_allreduce: bool
    is_log_step: bool
    cpu_data_ms: float
    data_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    fwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    bwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]]
    opt_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    step_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None
    cpu_fwd_ms: float
    cpu_bwd_ms: float
    cpu_opt_ms: float
    cpu_ema_ms: float
    cpu_step_ms: float
    standalone_ar_ms: float | None
    loss_tensor: torch.Tensor
    grad_norm_tensor: torch.Tensor | None
    update_rms_tensor: torch.Tensor | None
    opt_resolver: Callable[[], dict[str, float]]
    target_hw: int = 512
    target_t: int = 8
    target_mbs: int = 4
    step_clips: int = 0
    step_frames: int = 0
    sprint_active: bool = False
    has_detailed_timing: bool = True
    is_profiled_opt: bool = True
    gmoe_telemetry: dict[str, float] | None = None
    gmoe_zloss_tensor: torch.Tensor | None = None
    gmoe_telemetry_only: bool = False


# =============================================================================
# CLI Argument Parser
# =============================================================================


def build_vos_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="8-GPU B300 Hybrid HyenaND+FA VOS Training Harness")
    p.add_argument("--run-name", type=str, required=True)
    p.add_argument("--output-dir", type=Path, default=Path("/home/catid/second/results_vos"))

    # Dataset manifests (versioned train + immutable frozen val)
    p.add_argument(
        "--train-manifest",
        type=Path,
        default=Path("/home/catid/second/data/manifests/latest_train_manifest.json"),
    )
    p.add_argument(
        "--val-manifest",
        type=Path,
        default=Path("/home/catid/second/data/manifests/val_videos.json"),
    )
    p.add_argument(
        "--extra-val-manifest",
        type=str,
        default="",
        help=(
            "Optional extra frozen validation manifest (e.g. custom_val_videos.json) evaluated once "
            "at end of training strictly outside active_train_time_s"
        ),
    )
    p.add_argument("--cache-root", type=Path, default=None)
    p.add_argument("--verify-val-sha256", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--dataset-weights",
        type=str,
        default="natural",
        help=(
            "Dataset sampling weights: 'natural'/'none' (exact natural proportions, default), "
            "'v4_balanced_hard' (Gen 4 R4 sav>=0.28 + 2x hard/tail boost + <=5x cap), "
            "'v6_natocc_balanced' (Gen 6E natural-occ capped), 'v6b_lvos_balanced' (Gen 6E v6b lvos_v2=7%%), "
            "'v8_clean_balanced' (Gen 8 clean 0%% pvsg + mots20/vkitti2/mevisv2), "
            "'v9_mevis_lvis_longsav_balanced' (Gen 9 13.5%% sav + 13.5%% sav_long + capped pseudo-video), "
            "'v9_sav_long_balanced_v2' (Gen 9B 17%% sav + 8%% sav_long + full DAVIS/Custom share), "
            "'v0_default' (legacy 6-source weights), 'temp:<alpha>' (p_d ~ N_d^alpha), or JSON dict"
        ),
    )
    p.add_argument("--num-loader-threads", type=int, default=4)
    p.add_argument("--prefetch-slots", type=int, default=12)
    p.add_argument(
        "--gpu-queue-depth",
        type=int,
        default=4,
        help="Gen 9 A4 (#808): GPU prefetcher queue depth on _copy_stream (default: 4)",
    )
    p.add_argument(
        "--fadvise-lookahead",
        type=int,
        default=8,
        help="Gen 9 A4 (#808): POSIX_FADV_WILLNEED batch read-ahead window (default: 8)",
    )
    p.add_argument(
        "--gate-aug-on-bwd",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 A2 (#808/#853): Two-phase H2D -> post-bwd ev_bwd_done GPU aug gate (default: False; avoids opt contention)",
    )
    p.add_argument(
        "--gate-aug-on-trunk-ready",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9B A2-v2 (#866/#879): Gate _copy_stream GPU aug on ev_trunk_ready (default: False; avoids fwd SM contention)",
    )
    p.add_argument(
        "--launch-depth-cap",
        type=int,
        default=0,
        help="Gen 9B (#879): Max steps host CPU may run ahead of GPU via CUDA event ring (default: 0 disabled)",
    )
    p.add_argument("--val-cache", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--prompt-jitter-prob", type=float, default=0.0)
    p.add_argument("--prompt-jitter-radius", type=int, default=2)
    # Gen 3/4/5 GPU augmentation knobs (#310/#313/#358/#409, forwarded to AsyncVOSBatchPrefetcher)
    p.add_argument("--occ-aug-prob", type=float, default=0.0)
    p.add_argument(
        "--occ-aug-v2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 5 R5-1: Enable 3-way realistic occlusion (sweeping donor + cut-away/pan + scene patch)",
    )
    p.add_argument(
        "--occ-max-frames",
        type=int,
        default=3,
        help="Maximum consecutive occluded propagation frames in occ_aug (Gen 5 R5-1: 3-4)",
    )
    p.add_argument("--copy-paste-prob", type=float, default=0.0)
    p.add_argument(
        "--hard-distractor-prob",
        type=float,
        default=0.0,
        help="Gen 5 R5-2: Self-Clone ('Evil Twin') hard look-alike distractor probability (annealed in cooldown)",
    )
    p.add_argument(
        "--frame-photo-drift-prob",
        type=float,
        default=0.0,
        help="Gen 5 R5-4: Per-frame t>=1 channel gain/contrast photometric drift probability (annealed in cooldown)",
    )
    p.add_argument(
        "--frame-blur-prob",
        type=float,
        default=0.0,
        help="Gen 5 R5-4: Per-frame t>=1 mild blur probability simulating motion blur/defocus (annealed in cooldown)",
    )
    p.add_argument("--tiny-zoom-prob", type=float, default=0.0)
    p.add_argument("--anchor-swap-prob", type=float, default=0.0)
    p.add_argument("--temporal-stride-prob", type=float, default=0.0)
    # Gen 6 R6 GPU augmentation knobs (#480, forwarded to AsyncVOSBatchPrefetcher & annealed in cooldown)
    p.add_argument(
        "--anchor-swap-monotonic",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 6 R6-2: Fix anchor_swap zig-zag to monotonic-branch permutation (default: None -> data.py True)",
    )
    p.add_argument(
        "--temporal-stride-v2",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6 R6-2: Legacy 3-way temporal jump mixture (superseded by --temporal-stride-mode monotonic in Gen 9)",
    )
    p.add_argument(
        "--temporal-stride-mode",
        type=str,
        default="monotonic",
        choices=["monotonic", "legacy_v2", "off"],
        help="Gen 9 Fix 3 (#808): Temporal stride mode ('monotonic' strictly forward + invalid repeated tails; default: monotonic)",
    )
    p.add_argument(
        "--long-span-stride-prob",
        type=float,
        default=0.0,
        help="Gen 9 Fix 3 (#808): Host-side monotonic wide-span frame-index sampling probability (default: 0.0)",
    )
    p.add_argument(
        "--mono-multistride-t16-prob",
        type=float,
        default=0.0,
        help="Gen 9 Fix 3 (#808): Rank-synced probability of drawing monotonic T=16->8 multi-stride clips from --t16-manifest (default: 0.0)",
    )
    # Gen 9 B1 (`#814` §4): SymInt-compiled GPU Long-Stride SA-V Simulator (0 recompiles across 256/384/512/640)
    p.add_argument(
        "--b1-longstride-prob",
        type=float,
        default=0.0,
        help="Gen 9 B1 (#814): Per-clip probability of GPU long-stride simulation (jump+reappear+paste; 0.0 disables, Gen 9: 0.30)",
    )
    p.add_argument(
        "--b1-occ-prob",
        type=float,
        default=0.65,
        help="Gen 9 B1 (#814): Interior reappearance occlusion prob on B1 clips (default: 0.65)",
    )
    p.add_argument(
        "--b1-dist-paste-prob",
        type=float,
        default=0.55,
        help="Gen 9 B1 (#814): Distinct-clip (b+1)%%B distractor paste prob on B1 clips (default: 0.55)",
    )
    p.add_argument(
        "--b1-paste-to-distractor",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 9 B1 (#814 §4.4): Union pasted distractors into distractor_mask for L_dist supervision (default: True)",
    )
    p.add_argument(
        "--b1-skip-datasets",
        type=str,
        default="sav_long,lvos_v2",
        help="Gen 9 B1 (#814): Comma-separated native long-stride datasets skipped by B1 (default: 'sav_long,lvos_v2')",
    )
    p.add_argument(
        "--b1-longstride-cooldown-floor",
        type=float,
        default=0.05,
        help="Gen 9 B1 (#814): Minimum b1_longstride_prob floor at end of WSD aug cooldown (default: 0.05)",
    )
    p.add_argument(
        "--b1-occ-cooldown-floor",
        type=float,
        default=0.20,
        help="Gen 9 B1 (#814): Minimum b1_occ_prob floor at end of WSD aug cooldown (default: 0.20)",
    )
    p.add_argument(
        "--b1-dist-paste-cooldown-floor",
        type=float,
        default=0.15,
        help="Gen 9 B1 (#814): Minimum b1_dist_paste_prob floor at end of WSD aug cooldown (default: 0.15)",
    )
    p.add_argument(
        "--prompt-part-drop-prob",
        type=float,
        default=0.0,
        help="Gen 6 R6-2: Tiny-guarded (area>=512px) t=0 prompt part-drop probability (annealed in cooldown)",
    )
    p.add_argument(
        "--tiny-zoom-in-prob",
        type=float,
        default=0.0,
        help="Gen 6 R6-3: Target-centered tiny-object zoom-in (1.35-1.80x) probability (annealed in cooldown)",
    )
    p.add_argument(
        "--aspect-ratio-jitter",
        "--aniso-ar-prob",
        dest="aspect_ratio_jitter",
        type=float,
        default=0.0,
        help="Gen 6 R6-3: Area-preserving anisotropic aspect-ratio jitter strength/prob (e.g. 0.12, annealed in cooldown)",
    )
    # Gen 8B (`#763` §2 / `#770` §4.1): Causal R14 Scale-Jitter, Mean-Pad Zoom-Out Border, & Compiled GPU Aug
    p.add_argument(
        "--scale-jitter-prob",
        type=float,
        default=0.0,
        help="Gen 8B R14 (#763): Causal all-size t=0 bbox-preserving ROI scale-jitter probability (e.g. 0.25, annealed in cooldown)",
    )
    p.add_argument(
        "--scale-jitter-range",
        type=str,
        default="0.70,1.65",
        help="Gen 8B R14 (#763): Scale-jitter (lo,hi) range (default: '0.70,1.65'; tiny t=0 targets clamped >=1.0)",
    )
    p.add_argument(
        "--zoom-out-mean-pad",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 8B R14 (#763): Pad zoom-out OOB RGB pixels with ImageNet mean instead of reflection (eliminates ghost targets/siblings)",
    )
    p.add_argument(
        "--compile-gpu-aug",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 8B (#770 §4.1): Compile GPU augmentation pipeline in AsyncVOSBatchPrefetcher (default: None -> auto True on >=256^2 CUDA)",
    )
    p.add_argument(
        "--gpu-aug-backend",
        type=str,
        default="triton",
        choices=["triton", "compiled", "eager"],
        help="Gen 10A (#893/#901): GPU augmentation backend ('triton' single-pass 0-compile default, 'compiled', or 'eager')",
    )
    p.add_argument(
        "--multi-obj-k",
        type=int,
        default=1,
        choices=[1, 3],
        help="Gen 10A (#889/#894): Simultaneous multi-object tracks per clip via zero-rebuild 5-tuple CSR loader (1=legacy, 3=K3)",
    )
    p.add_argument(
        "--b1-mo-paste-prob",
        type=float,
        default=0.0,
        help="Gen 10A (#893): Probability of pasting (b+1)%%B donor object into empty k>=1 slot when --multi-obj-k 3 (default: 0.0)",
    )
    p.add_argument(
        "--occluder-sweep-prob",
        type=float,
        default=0.0,
        help="Pro6k transfer (#1116): Fused same-clip moving occluder sweep probability in vos_aug_triton (default: 0.0, test: 0.25)",
    )
    p.add_argument(
        "--camera-affine-prob",
        type=float,
        default=0.0,
        help="Pro6k transfer (#1116): Smooth temporal camera-trajectory affine probability in vos_aug_triton (default: 0.0, test: 0.35)",
    )
    p.add_argument(
        "--aug-downscale-aa",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Pro6k transfer W22-AUG-1 (#1116): 2x2 supersampled bilinear antialiasing in vos_aug_triton when J_step > 1.20 (default: False)",
    )
    p.add_argument(
        "--aug-cooldown-frac",
        type=float,
        default=0.0,
        help="Fraction of steps to linearly anneal GPU augmentations & empty-logit penalty (Gen 4 R4: 0.25)",
    )
    p.add_argument(
        "--aug-cooldown-end-frac",
        type=float,
        default=1.0,
        help="Gen 9 Fix 1 (#808): Progress fraction where aug cooldown reaches floor (default: 1.0; Gen 9: 0.90 so BF16 CD is stationary)",
    )
    p.add_argument(
        "--occ-cooldown-floor",
        type=float,
        default=0.15,
        help="Minimum occ_aug_prob floor at end of WSD augmentation cooldown (Gen 4 R4: 0.15)",
    )
    p.add_argument(
        "--empty-logit-cooldown-floor",
        type=float,
        default=0.10,
        help="Minimum empty_max_logit_weight floor at end of WSD cooldown (Gen 4 R4: 0.10)",
    )
    p.add_argument("--prog-res-frac", type=float, default=0.0, help="Fraction of steps at --prog-res-size before 512^2")
    p.add_argument("--prog-res-size", type=int, default=384, help="Stage-1 progressive spatial resolution (Gen 4: 384)")
    p.add_argument(
        "--prog-res-stages",
        type=str,
        default="",
        help="Optional multi-stage ProgRes schedule (e.g. '256:0.15,384:0.35,512:0.50'); overrides --prog-res-frac/size",
    )
    p.add_argument(
        "--prog-res-mbs",
        type=str,
        default="",
        help=(
            "Optional comma-separated per-stage micro-batch sizes (e.g. '16,8,4' or '16,8,8'); "
            "each entry must be a multiple of --micro-batch-size (stacked on-GPU via one DataLoader). "
            "Empty = constant --micro-batch-size."
        ),
    )
    p.add_argument(
        "--prog-res-lr-mults",
        type=str,
        default="",
        help=(
            "Optional comma-separated per-stage LR multipliers (e.g. '1.50,1.30,1.00') applied alongside "
            "the LR schedule. Empty = 1.0 across all stages."
        ),
    )
    p.add_argument(
        "--fov-norm-rope",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable FOV-normalized spatial RoPE across resolutions (default: auto-enabled when ProgRes is active)",
    )

    # Synthetic smoke test mode (zero disk dependency)
    p.add_argument("--synthetic-smoke", action="store_true", default=False)
    p.add_argument("--synthetic-t", type=int, default=8)
    p.add_argument("--synthetic-h", type=int, default=512)
    p.add_argument("--synthetic-w", type=int, default=512)
    p.add_argument("--synthetic-val-batches", type=int, default=2)

    # Model configuration
    p.add_argument(
        "--model-preset",
        type=str,
        default="iso_bal_1408_3to1",
        choices=sorted(VOS_PRESETS.keys()),
    )
    p.add_argument("--model-kwargs", type=str, default="{}")
    p.add_argument(
        "--hyena-backend",
        type=str,
        default="auto",
        choices=["auto", "triton", "pytorch"],
        help="HyenaND 3D FFT-conv backend ('auto' selects B300 Triton on CUDA, PyTorch on CPU)",
    )
    p.add_argument(
        "--film-mode",
        type=str,
        default="auto",
        choices=["auto", "none", "patch_mean", "prompt_fg"],
        help="HyenaND FiLM conditioning mode ('auto' uses per-family default; 'none' uses fast shared kernels)",
    )
    p.add_argument("--t-len", type=int, default=None, help="Override clip length T for l_cache")
    p.add_argument("--img-size", type=int, default=None, help="Override spatial H=W for l_cache")
    p.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--drop-path", type=float, default=0.0, help="Linear stochastic depth rate across trunk layers")
    p.add_argument(
        "--occ-detach-trunk",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6 R6-1: Detach trunk f16 features entering occ_head (keeps occ_stats end-to-end trainable)",
    )
    p.add_argument(
        "--occ-gate-thresh",
        "--occ-gate-threshold",
        dest="occ_gate_threshold",
        type=float,
        default=0.0,
        help="Optional eval-time occlusion probability gate (0.0 disables; reports BOTH ungated and occ-gated J&F!)",
    )
    p.add_argument(
        "--occ-gate-sweep",
        type=str,
        default="",
        help="Gen 5 R5-1: Comma-separated eval-time occlusion gate thresholds (e.g. '0.35,0.45,0.50,0.55,0.65')",
    )
    p.add_argument(
        "--occ-joint-gamma-sweep",
        type=str,
        default="",
        help="Gen 6 R6-1: Comma-separated Bayesian prob-product gammas (e.g. '0.5,0.75,1.0,1.25,1.5')",
    )
    p.add_argument(
        "--eval-viterbi",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6 Mode A: Zero-extra-pass 2-state Viterbi visibility + trajectory blob filter eval metric",
    )
    p.add_argument(
        "--eval-hmm-bayes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 6C/7 R7-4: Single-pass Forward-Backward HMM-Bayes soft occlusion posterior sweep (0 ms train)",
    )
    p.add_argument(
        "--hmm-bayes-stay",
        "--hmm-stay-prob",
        dest="hmm_bayes_stay",
        type=float,
        default=0.80,
        help="Gen 6C/7 R7-4: 2-state HMM self-transition stay probability P(s_t == s_{t-1}) (default: 0.80)",
    )
    p.add_argument(
        "--hmm-bayes-stay-vis",
        type=float,
        default=0.85,
        help="Gen 6D (#582): Asymmetric visible self-transition P(vis->vis) (default: 0.85)",
    )
    p.add_argument(
        "--hmm-bayes-stay-abs",
        type=float,
        default=0.72,
        help="Gen 6D (#582): Asymmetric absent self-transition P(abs->abs) (default: 0.72)",
    )
    p.add_argument(
        "--hmm-bayes-tau-vis",
        type=float,
        default=0.70,
        help="Gen 6D (#582): Visibility knee threshold clamp(p_hmm / tau_vis, max=1.0) (default: 0.70; 1.0 disables knee)",
    )
    p.add_argument(
        "--hmm-bayes-gamma-sweep",
        "--hmm-gamma-sweep",
        dest="hmm_bayes_gamma_sweep",
        type=str,
        default="0.25,0.35,0.50,0.75",
        help="Gen 6C/7 R7-4: Comma-separated HMM-Bayes gammas (default: '0.25,0.35,0.50,0.75')",
    )
    p.add_argument(
        "--eval-sam2long",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6 Mode B: Opt-in 2-pass SAM2Long mid-clip re-anchor + B_tree=2 rollout eval metric",
    )
    p.add_argument(
        "--eval-sam2long-best-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6E: Run 2-pass SAM2Long/ROI-Zoom strictly on Raw + #1 BestEMA/SWA instead of all shadows (~3x faster Dual-Val)",
    )
    p.add_argument(
        "--eval-roi-zoom",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6E/7 (#644): Training-free strictly-causal tiny-object (<0.5%% prompt) ROI-Zoom eval pass (separate keys)",
    )
    p.add_argument(
        "--roi-zoom-mode",
        type=str,
        default="causal_chunked",
        choices=["causal_chunked", "causal_coarse_guided"],
        help="Strictly-causal ROI-Zoom chunking mode (default: causal_chunked; zero future peeking)",
    )
    p.add_argument(
        "--roi-zoom-area-thresh",
        type=float,
        default=0.005,
        help="t=0 prompt area fraction threshold triggering ROI-Zoom (default: 0.005 = 0.5%% of H*W)",
    )
    # Gen 8 (`#722` Pillar 1): Training-free strictly-causal Composed SAM2Long-v2 + 3-Tier ROI-Zoom-v2 + Knee-HMM
    p.add_argument(
        "--eval-composed-s2l-rz",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 8 (#722): Strictly-causal composed SAM2Long-v2 -> 3-Tier ROI-Zoom-v2 -> Knee-HMM eval (separate keys, 0 ms train)",
    )
    p.add_argument(
        "--composed-rz-area-thresh",
        type=float,
        default=None,
        help="Optional ROI-Zoom-v2 area threshold for --eval-composed-s2l-rz (default: None -> --roi-zoom-area-thresh)",
    )
    p.add_argument(
        "--composed-rz-ultra-thresh",
        type=float,
        default=0.0020,
        help="Tier-1 ultra-tiny area threshold (crop=192) for Composed ROI-Zoom-v2 (default: 0.0020 = 0.20%%)",
    )
    p.add_argument(
        "--composed-s2l-min-area",
        type=float,
        default=256.0,
        help="Minimum t=0 prompt pixels for Stage-A SAM2Long-v2 inside Composed eval (default: 256.0 px)",
    )
    # Gen 8B (`#763` §1): Training-free strictly-causal Horizontal-Flip TTA eval (separate keys, 0 mutation!)
    p.add_argument(
        "--eval-tta-hflip",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 8B (#763): Strictly-causal probability-mean log-odds H-Flip TTA eval (emits separate tta_hflip_* keys; 0 ms train)",
    )
    p.add_argument(
        "--eval-tta-hflip-best-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 8B (#763): Run H-Flip TTA strictly on #1 BestEMA/SWA (default: True; +5.3s base / +9.0s full across Dual-Val)",
    )
    p.add_argument(
        "--eval-tta-hflip-mode",
        type=str,
        default="base",
        choices=["base", "full"],
        help="Gen 8B (#763): 'base' applies TTA to Pass-1 only (+5.3s); 'full' wraps Pass-1 + S2L + ROI-Zoom-v2 crops (+9.0s)",
    )
    # Gen 9 Eval-v3 (`#808` §5 + `#813` §2-3): Strictly-Causal Adaptive HMM-Bayes-v2, ROI-Zoom-v3, Conf-Clamped TTA & MS-640
    p.add_argument(
        "--eval-v3",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 Eval-v3 (#808/#813): Strictly-causal Adaptive HMM-Bayes-v2 + ROI-Zoom-v3 + Conf-Clamped TTA (separate eval_v3_* keys!)",
    )
    p.add_argument(
        "--eval-tta-fusion",
        type=str,
        default="prob_mean",
        choices=["prob_mean", "conf_clamped", "avg"],
        help="Gen 9 Eval-v3 (#808 §5.3): H-Flip TTA fusion ('prob_mean' legacy, 'conf_clamped' Eval-v3, 'avg')",
    )
    p.add_argument("--eval-tta-clamp", type=float, default=5.0, help="Gen 9 Eval-v3: Logit clamp C for conf_clamped TTA (default: 5.0)")
    p.add_argument("--eval-tta-conf-beta", type=float, default=2.0, help="Gen 9 Eval-v3: Confidence weight beta for conf_clamped TTA (default: 2.0)")
    p.add_argument(
        "--eval-tta-batch-2x",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 Eval-v3 (#808 §5.1): Pack [orig, flip] into 2xB batched eval forwards (default: False)",
    )
    p.add_argument("--eval-tta-max-batch", type=int, default=8, help="Gen 9 Eval-v3: Max per-pass B for 2xB TTA chunking (default: 8)")
    p.add_argument(
        "--eval-roi-guard4-iou-thresh",
        type=float,
        default=0.20,
        help="Gen 9 Eval-v3 (#808 §5.2/#813 §3.4): ROI-Guard 4 H-Flip crop IoU threshold below which alpha halves (default: 0.20)",
    )
    p.add_argument(
        "--eval-multiscale-640",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 Eval-v3 (#808 §5.4): Opt-in BestEMA-only causal 512^2 + 640^2 multi-scale TTA (separate ms640_* keys!)",
    )
    p.add_argument("--eval-ms640-weight", type=float, default=0.65, help="Gen 9 Eval-v3: 640^2 logit blend weight in MS-TTA (default: 0.65)")
    p.add_argument("--eval-ms640-max-batch", type=int, default=4, help="Gen 9 Eval-v3: Max chunk batch size at 640^2 MS-TTA (default: 4)")
    p.add_argument(
        "--eval-slim-best",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 Eval-v3: Skip redundant non-TTA intermediate sweep passes on BestEMA re-pass (default: False)",
    )
    p.add_argument(
        "--eval-only-checkpoint",
        type=str,
        default="",
        help="Gen 9: Optional path to saved checkpoint.pt to run eval-only (0 train steps) and write summary.json",
    )

    # Loss configuration
    p.add_argument("--loss-version", type=str, default="v1", choices=["v1", "v2"])
    p.add_argument("--loss-kwargs", type=str, default="{}")
    p.add_argument("--bce-weight", type=float, default=1.0)
    p.add_argument("--focal-weight", type=float, default=2.0)
    p.add_argument("--dice-weight", type=float, default=1.0)
    p.add_argument(
        "--boundary-weight",
        type=float,
        default=None,
        help="Boundary loss weight (default: None -> 0.5 for v1, 0.25 for v2).",
    )
    p.add_argument(
        "--boundary-tversky-weight",
        type=float,
        default=0.0,
        help="Gen 5 R5-3: Boundary-band Tversky loss weight reusing boundary band (R5 default: 0.25)",
    )
    p.add_argument(
        "--lovasz-error-ordered",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Optional override for VOSLoss v2.3 signed error-ordered Lovasz Pool-2 sampling",
    )
    p.add_argument("--occ-weight", type=float, default=0.5)
    p.add_argument(
        "--occ-focal-gamma",
        type=float,
        default=0.0,
        help="Gen 6 R6-1: Focal exponent on occ_head BCE loss (0.0 disables; R6 default: 1.5)",
    )
    p.add_argument(
        "--occ-pos-weight",
        type=float,
        default=1.0,
        help="Gen 6 R6-1: Prior-calibrated positive weight on occ_head loss (1.0 default; R6: 0.50)",
    )
    p.add_argument(
        "--joint-empty-weight",
        type=float,
        default=0.0,
        help="Gen 6 R6-1: Differentiable joint p_occ*p_mask empty-frame suppression weight (R6: 0.15)",
    )
    p.add_argument(
        "--empty-max-logit-weight",
        type=float,
        default=None,
        help="Gen 6 R6-4: Explicit VOSLoss empty_max_logit_weight override (default: None -> VOSLoss 0.25)",
    )
    p.add_argument(
        "--pointrend-weight",
        type=float,
        default=0.25,
        help="Gen 6: Sampled-point PointRend BCE loss weight when model emits point_logits (default: 0.25; 0 disables)",
    )
    p.add_argument(
        "--unc-weight",
        "--unc-loss-weight",
        dest="unc_weight",
        type=float,
        default=0.15,
        help="Gen 7 (#667): Boundary-weighted FocalBCE uncertainty weight for DecoderIterCorr2Pass unc_logits (0 disables)",
    )
    p.add_argument(
        "--pass1-aux-weight",
        type=float,
        default=0.25,
        help="Gen 7 (#667): Lightweight s=4 supervision weight for DecoderIterCorr2Pass pass1_mask_logits_s4 (0 disables)",
    )
    # Gen 8 (`#724` Item 2): Zero-rebuild same-video sibling distractor negative-mask loss L_dist
    p.add_argument(
        "--distractor-loss-weight",
        type=float,
        default=0.0,
        help="Gen 8 (#724): Zero-rebuild same-video sibling distractor focal-softplus loss weight (default: 0.0; Gen 8A: 0.20)",
    )
    p.add_argument(
        "--distractor-margin",
        type=float,
        default=0.5,
        help="Gen 8 (#724): Logit margin m_d in p^gamma * softplus(z + m_d) for sibling L_dist (default: 0.5)",
    )
    p.add_argument(
        "--distractor-gamma",
        type=float,
        default=1.0,
        help="Gen 8 (#724): Focal exponent gamma_d for sibling L_dist (default: 1.0)",
    )
    p.add_argument(
        "--distractor-guard-radius",
        type=int,
        default=2,
        help="Gen 8 (#724): Target-mask dilation exclusion halo radius in pixels around GT target (default: 2 -> 5x5 max_pool)",
    )
    p.add_argument(
        "--distractor-cooldown-floor",
        type=float,
        default=-1.0,
        help="Gen 8 (#724): Optional WSD cooldown floor for distractor_loss_weight (<0 keeps weight constant)",
    )
    p.add_argument(
        "--distractor-stage1-weight",
        type=float,
        default=-1.0,
        help="Gen 9 Fix 2 (#808): Stage-1 L_dist weight (<0 disables ramp and uses constant --distractor-loss-weight; Gen 9: 0.0)",
    )
    p.add_argument(
        "--distractor-ramp-start-stage",
        type=int,
        default=1,
        help="Gen 9 Fix 2 (#808): 0-indexed ProgRes stage where L_dist ramps up (default: 1 = 384^2)",
    )
    p.add_argument(
        "--distractor-ramp-steps",
        type=int,
        default=200,
        help="Gen 9 Fix 2 (#808): Linear ramp duration in steps from stage1 weight to full L_dist weight (default: 200)",
    )
    p.add_argument(
        "--distractor-topk-pixels",
        type=int,
        default=0,
        help="Gen 9 (#808 §4.2): Top-K hardest sibling distractor pixels per frame for L_dist v2 (0 disables)",
    )
    p.add_argument(
        "--distractor-topk-blend",
        type=float,
        default=0.5,
        help="Gen 9 (#808 §4.2): Blend weight for Top-K term in L_dist v2 (default: 0.5)",
    )
    p.add_argument(
        "--proto-loss-weight",
        type=float,
        default=0.0,
        help="Gen 9 (#808 §4.2): Object-prototype contrastive consistency loss L_proto weight (0.0 disables)",
    )
    p.add_argument("--proto-margin-same", type=float, default=0.70, help="Gen 9 L_proto same-object cosine margin (default: 0.70)")
    p.add_argument("--proto-margin-anc", type=float, default=0.50, help="Gen 9 L_proto anchor-reappear cosine margin (default: 0.50)")
    p.add_argument(
        "--flicker-loss-weight",
        type=float,
        default=0.0,
        help="Gen 9 (#808 §4.2): Temporal boundary/logit flicker-suppression loss weight (0.0 disables)",
    )
    p.add_argument(
        "--flicker-occ-weight",
        type=float,
        default=0.0,
        help="Gen 9 (#808 §4.2): Temporal occ-logit smoothness weight inside L_flicker (0.0 disables)",
    )
    p.add_argument(
        "--occ-brier-weight",
        type=float,
        default=0.0,
        help="Gen 9 (#811/#819): Calibrated occ_logits Brier score loss weight (0.0 disables)",
    )
    p.add_argument(
        "--vos-loss-backend",
        type=str,
        default="compilable",
        choices=["auto", "q4", "compilable", "eager"],
        help="Gen 9 (#808/#853): VOS loss execution backend (default: 'compilable' 1.95 ms Inductor-compiled path; 'q4' opt-in)",
    )
    p.add_argument(
        "--q8-aux-weight",
        type=float,
        default=0.15,
        help="Gen 9B (#866): Auxiliary s=4 supervision weight for CausalObjDistQ8Triton q8_bias_s4 (default: 0.15)",
    )
    p.add_argument(
        "--q8-dist-weight",
        type=float,
        default=0.10,
        help="Gen 9B (#866): Competitive distractor s=4 weight for CausalObjDistQ8Triton q8_bg_lse_s4 (default: 0.10)",
    )
    p.add_argument(
        "--gluon-gdn2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 9B (#866): Optional override for Blackwell sm_103 Gluon GDN2 core (None leaves preset default)",
    )
    p.add_argument(
        "--gluon-nvfp4-mlp-bwd",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 9B (#866): Optional override for Blackwell sm_103 Gluon NVFP4 MLP backward (None leaves module default)",
    )
    # Gen 12 GMoE-G4 (`#1182`, Rev 2 integration plan & `#1178` experiment matrix)
    p.add_argument(
        "--gmoe-routed-scale",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Override routed_scale gamma (e.g. 4.0, 8.0, 16.0; None uses preset default)",
    )
    p.add_argument(
        "--gmoe-w2-mult",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Override Step-0 experts.w2 init multiplier (e.g. 4.0, 2.1, 3.3; None uses preset default)",
    )
    p.add_argument(
        "--gmoe-router-z-loss-coef",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Override ST-MoE router z-loss coef (default preset 1e-3; 0.0 disables)",
    )
    p.add_argument(
        "--gmoe-router-lr",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Explicit router_w LR (e.g. 2.0e-3; never scaled by DynMBS stage LR mult)",
    )
    p.add_argument(
        "--gmoe-expert-wd",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Explicit decoupled CautiousAdamW weight decay for aux_experts",
    )
    p.add_argument(
        "--gmoe-expert-lr",
        type=float,
        default=None,
        help="Gen 12B GMoE-G4: Explicit CautiousAdamW learning rate for aux_experts (None uses aux_lr)",
    )
    p.add_argument(
        "--gmoe-aux-coef",
        type=float,
        default=None,
        help="Gen 12B GMoE-G4: Override Switch load-balance aux_coef (None uses preset default 0.0)",
    )
    p.add_argument(
        "--gmoe-norm-affine",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 12B GMoE-G4: Learnable inner RMSNorm affine gain (5e3ce65 wake-affine recipe; None uses preset default)",
    )
    p.add_argument(
        "--gmoe-router-init-std",
        type=float,
        default=None,
        help="Gen 12B GMoE-G4: Override router_w init std (default 0.02; e.g. 0.012 for d_g=512)",
    )
    p.add_argument(
        "--gmoe-bias-rate",
        type=float,
        default=None,
        help="Gen 12 GMoE-G4: Base proportional bias controller rate u_0 (coupled as u_0 * lr_scale(t), frozen at progress >= 0.90)",
    )
    p.add_argument(
        "--gmoe-use-gluon-fc2-combine-tma",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 12 GMoE-G4: Opt-in Blackwell tcgen05 Gluon fc2+combine_tma expert kernel (default: None -> False)",
    )
    p.add_argument("--prompt-recon-weight", type=float, default=0.05)
    p.add_argument("--aux-loss-weight", type=float, default=0.0)
    p.add_argument(
        "--aux-loss-min-weight",
        type=float,
        default=-1.0,
        help="Final cosine-annealed aux loss weight (<0 keeps --aux-loss-weight constant; e.g. 0.10 with 0.35 start)",
    )
    p.add_argument(
        "--corr-aux-weight",
        type=float,
        default=0.0,
        help="Gen 5 R5-4: Free-transpose bidirectional cost-volume aux loss start weight (e.g. 0.15; 0 disables)",
    )
    p.add_argument(
        "--corr-aux-weight-end",
        type=float,
        default=-1.0,
        help="Gen 5 R5-4: Final cosine-annealed corr_aux weight (<0 keeps --corr-aux-weight constant; e.g. 0.05)",
    )
    p.add_argument(
        "--ohem-anneal-start",
        "--ohem-top-start",
        dest="ohem_anneal_start",
        type=float,
        default=-1.0,
        help="Initial OHEM top fraction for VOSLoss v2 linear annealing (e.g. 0.35; <0 disables)",
    )
    p.add_argument(
        "--ohem-anneal-end",
        "--ohem-top-end",
        dest="ohem_anneal_end",
        type=float,
        default=-1.0,
        help="Final OHEM top fraction for VOSLoss v2 linear annealing (e.g. 0.15; <0 disables)",
    )
    p.add_argument(
        "--lovasz-weight",
        type=float,
        default=None,
        help="Optional Lovasz hinge loss weight override for VOSLoss v2 (default: None -> VOSLoss default 0.35)",
    )

    # Family-specific training schedules (EoMT mask annealing / StreamHyena scheduled sampling)
    p.add_argument("--eomt-anneal-frac", type=float, default=0.6)
    p.add_argument("--teacher-force-start", type=float, default=0.5)
    p.add_argument("--teacher-force-frac", type=float, default=0.5)

    # Optimizer & schedule configuration
    p.add_argument("--optimizer", type=str, default="normuon")
    p.add_argument("--optimizer-kwargs", type=str, default="{}")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--aux-lr", type=float, default=None)
    p.add_argument("--min-lr-ratio", type=float, default=0.05)
    p.add_argument("--lr-schedule", type=str, default="cosine", choices=["cosine", "wsd"])
    p.add_argument("--wsd-decay-frac", type=float, default=0.2)
    p.add_argument("--wsd-decay-type", type=str, default="sqrt", choices=["sqrt", "linear", "cosine"])
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--embed-weight-decay", type=float, default=0.02)
    p.add_argument("--beta1", type=float, default=0.9)
    p.add_argument("--beta2", type=float, default=0.95)
    p.add_argument("--eps", type=float, default=1e-8)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--zclip", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fused-zclip", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--zclip-zmax", type=float, default=2.5)
    p.add_argument("--zclip-alpha", type=float, default=0.97)
    p.add_argument("--zclip-max-norm", type=float, default=5.0)
    p.add_argument("--shard-optimizer", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--okls-rf-anneal",
        type=str,
        default="",
        help="Gen 10A (#888/#895): Phase-annealed OKLS refresh_freq schedule (e.g. '0.0:24,0.40:32,0.70:48'; '' disables)",
    )

    # Model Weight EMA (multi-decay fixed OR Karras EDM2 power-function EMA + Sharded Late-Tail SWA)
    p.add_argument("--ema-mode", type=str, default="fixed", choices=["fixed", "power"])
    p.add_argument("--sharded-ema", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--ema-decay", type=float, default=0.0)
    p.add_argument("--ema-decays", type=str, default="0.985,0.99,0.995")
    p.add_argument("--ema-power-sigmas", type=str, default="0.015,0.025,0.045")
    p.add_argument(
        "--swa-tail-fracs",
        type=str,
        default="",
        help="Gen 6D Late-Tail SWA tail fractions (e.g. '0.05,0.10,0.15' -> swa_95, swa_90, swa_85; '' disables)",
    )
    p.add_argument("--ema-warmup", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--ema-warmup-mode",
        type=str,
        default="short",
        choices=["legacy", "short", "fast", "bias_corrected"],
    )
    p.add_argument("--ema-update-every", type=int, default=4)
    p.add_argument(
        "--ema-prox-gamma",
        type=float,
        default=0.0,
        help="Gen 6: Final-15%% cooldown fast-weight pull strength toward fastest EMA shadow (0.0 disables; e.g. 0.003)",
    )
    p.add_argument(
        "--in-eval-shadow-soup",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 10A (#888 §1.4): Zero-disk in-eval co-basin PowerEMA+SWA soup & EDM2 synthesis under separate shadow_soup_* keys",
    )

    # DDP & B300 performance flags
    p.add_argument("--bf16-allreduce", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument(
        "--fused-ddp-zclip-hook",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 9 A5 (#808): Fuse DDP BF16 AllReduce unpack with FusedGPUZClip L2 norm^2 via DDPBF16ZClipHookState (default: True)",
    )
    p.add_argument(
        "--cpp-ddp-zclip-hook",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 10A A5-cpp (#895): Prefer zero-GIL C++ c10d::CppCommHookInterface BF16+ZClip hook with Triton fallback (default: True)",
    )
    p.add_argument(
        "--nccl-nvls-enable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 A5 (#808): Opt-in NCCL NVLS multicast (default: False -> keeps safe NCCL_NVLS_ENABLE=0)",
    )
    p.add_argument("--bucket-cap-mb", "--ddp-bucket-cap-mb", dest="bucket_cap_mb", type=int, default=128)
    p.add_argument("--static-graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--compile-conv-heads",
        "--compile-regions",
        dest="compile_regions",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument(
        "--fused-vos-loss",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in eager Triton FusedVOSLossV2 fallback when --no-compile-regions (default: False; --compile-regions uses CompilableVOSLoss)",
    )
    p.add_argument(
        "--channels-last-2d",
        "--channels-last-conv",
        dest="channels_last_conv",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    p.add_argument(
        "--sm103-loss-corr-pack",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable audited Blackwell sm_103 lossless loss_corr 5-pack (stem DW3x3+GN+widePW, ConvNeXt tcgen05 PW, HyenaND Toeplitz-GEMM, IC2 fused proto-margin, ACV Q2 tcgen05-bmm)",
    )
    p.add_argument(
        "--overlap-trunk-opt",
        "--stem-opt-overlap",
        dest="overlap_trunk_opt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 6E W3-4 (#648): Overlap trunk matrix optimizer step/all_gather with step t+1 stem+patch_embed",
    )
    p.add_argument("--compile-mode", type=str, default="default")
    p.add_argument(
        "--cudnn-benchmark",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable cuDNN exhaustive autotuning (disabled by default: saves 33-70s warmup/run on B300 with 0%% steady-state loss)",
    )
    p.add_argument("--dtype", type=str, default="bf16", choices=["bf16", "fp32"])
    # Gen 4 Blackwell native FP8 / MXFP8 trunk linear layers (strictly opt-in!)
    p.add_argument(
        "--fp8-linear",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Convert trunk 2D bias=False nn.Linear layers to Blackwell FP8Linear before partitioning/DDP/EMA",
    )
    p.add_argument("--fp8-recipe", type=str, default="rowwise", choices=["rowwise", "mxfp8"])
    p.add_argument("--fp8-min-m", type=int, default=4096)
    p.add_argument(
        "--fp8-min-features",
        type=int,
        default=0,
        help="Gen 6C: Minimum in_features & out_features for FP8Linear conversion (0=model min_matrix_dim; e.g. 1024 skips dim=512 hi_blocks)",
    )
    p.add_argument("--fp8-grad-dtype", type=str, default="e4m3fn", choices=["e4m3fn", "e5m2"])
    p.add_argument(
        "--fp8-bf16-cooldown-frac",
        type=float,
        default=0.0,
        help="Disable FP8Linear (BF16 cooldown) during final fraction of steps (e.g. 0.10; 0.0 keeps FP8 throughout)",
    )
    # Gen 7/7B (`#668`/`#674`/`#676`/`#693`/`#700`): S9 Fused GN+GELU, NVFP4 MLPs, cuDNN FP8 SDPA, SPRINT-VOS, & Stage-4 T=16
    p.add_argument(
        "--fused-gn-gelu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Gen 7B S9 (#693): Enable native lossless Triton fused GroupNorm+GELU (17/17 orig GN intact; default: True)",
    )
    p.add_argument(
        "--nvfp4-mlp",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 7B (#693/#700): Enable opt-in native Blackwell NVFP4[0..6] RHT+SR MLPs (block 7 MXFP8; BF16 CD auto-off)",
    )
    p.add_argument(
        "--nvfp4-min-m",
        type=int,
        default=10000,
        help="Gen 7B (#693): Minimum token rows M for NVFP4 MLP dispatch (default: 10000 -> MXFP8 @ 256^2, NVFP4 @ 384^2/512^2/T=16)",
    )
    p.add_argument(
        "--nvfp4-skip-last-n",
        type=int,
        default=1,
        help="Gen 7B (#693): Number of final trunk blocks kept in MXFP8 under --nvfp4-mlp (default: 1 -> block 7 MXFP8)",
    )
    p.add_argument(
        "--nvfp4-qkv",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 8B S14 Q1 (#769): Enable opt-in interior NVFP4 shared-QKV/O on blocks[skip_first..n-skip_last-1] (default: False)",
    )
    p.add_argument(
        "--nvfp4-qkv-min-m",
        type=int,
        default=None,
        help="Gen 8B S14 Q1 (#769): Minimum token rows M for NVFP4 QKV/O dispatch (default: None -> --nvfp4-min-m)",
    )
    p.add_argument(
        "--nvfp4-qkv-skip-first-n",
        type=int,
        default=1,
        help="Gen 8B S14 Q1 (#769): Number of leading trunk blocks kept in MXFP8 under --nvfp4-qkv (default: 1 -> block 0 MXFP8)",
    )
    p.add_argument(
        "--nvfp4-qkv-skip-last-n",
        type=int,
        default=1,
        help="Gen 8B S14 Q1 (#769): Number of trailing trunk blocks kept in MXFP8 under --nvfp4-qkv (default: 1 -> last block MXFP8)",
    )
    p.add_argument(
        "--nvfp4-qkv-hybrid-hg-only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 9 B2 Q1-v2 (#820): Keep Attention (A) blocks in MXFP8 while running H/G interior blocks in NVFP4 (default: False)",
    )
    p.add_argument(
        "--crossblock-l2",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Gen 8B S14 L2 (#769): Toggle cross-block deferred residual path when supported (default: None -> model default)",
    )
    p.add_argument(
        "--fp8-sdpa",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 7: Enable opt-in cuDNN FP8 SDPA inside FlashAttention3D (strictly NO RMSNorm2D; auto-disabled in BF16 CD/eval)",
    )
    p.add_argument(
        "--fp8-sdpa-allow-asym-t8",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Gen 7B (#693/#700): Unlock cuDNN FP8 SDPA on 512^2 T=8 AsymKV (8200, 2824) plan when --fp8-sdpa is active",
    )
    p.add_argument(
        "--fp8-cd-flush-okls",
        type=str,
        default="auto",
        choices=["auto", "always", "never"],
        help="Gen 7B (#697/#700): Step-90%% FP8/NVFP4->BF16 OKLS curvature flush policy ('auto': flush iff progress<=0.91 and rem_steps>=200)",
    )
    p.add_argument(
        "--sprint-dense-cooldown-frac",
        type=float,
        default=0.20,
        help="Gen 7: Final fraction of steps to run SPRINT-VOS models in 100%% dense mode (default: 0.20)",
    )
    p.add_argument(
        "--sprint-keep-ratio",
        type=float,
        default=None,
        help="Gen 7: Optional override for SPRINT-VOS t>0 kept token fraction (default: preset 0.50)",
    )
    p.add_argument(
        "--t16-manifest",
        "--t16-real-manifest",
        dest="t16_manifest",
        type=str,
        default="",
        help="Gen 7: Optional real native forward-only T=16 manifest (e.g. train_manifest_v7_t16_real.json) for Stage-4 T=16",
    )
    p.add_argument(
        "--t16-real-mix-prob",
        type=float,
        default=0.70,
        help="Gen 7 (#674): Probability of sampling a real native T=16 batch vs GPU Synthetic-T16 in Stage 4 (default: 0.70)",
    )
    p.add_argument(
        "--synthetic-t16-mode",
        type=str,
        default="gen7_safe",
        choices=["gen7_safe", "default_r7", "balanced_eval_density", "hard_reappear", "t12_fast"],
        help="Gen 7: GPU Synthetic-T16 clip mixture preset (reversed clean_long capped <=0.15 per #674 Rule #1)",
    )
    p.add_argument(
        "--t16-occ-aug-prob",
        type=float,
        default=0.0,
        help="Gen 7: T=8 occ_aug_prob applied to Stage-4 T=16 source clips (default: 0.0 to avoid double-stacking gaps)",
    )
    p.add_argument(
        "--t16-t8-interleave-prob",
        type=float,
        default=0.0,
        help="Gen 7B (#680/#700): Rank-synchronized probability in Stage-4 T=16 of drawing a native forward T=8 batch (e.g. 0.50)",
    )

    # Training horizon, iso-time calibration & evaluation cadence
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--warmup-steps", type=int, default=100)
    p.add_argument("--time-budget-s", type=float, default=0.0)
    p.add_argument("--calibrate-steps-for-budget", type=float, default=0.0)
    p.add_argument(
        "--self-calibrate-budget",
        type=float,
        default=0.0,
        help="Gen 6D (#591): In-loop self-calibrating step budget in seconds (e.g. 120.0 or 600.0; 0.0 disables)",
    )
    p.add_argument("--micro-batch-size", type=int, default=4)
    p.add_argument("--val-batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--skip-init-eval", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--skip-final-eval", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--warmup-timing-steps", type=int, default=10)
    p.add_argument("--profile-allreduce-every", type=int, default=0)
    p.add_argument("--save-checkpoint", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--save-fork-frac",
        type=float,
        default=0.0,
        help=(
            "Gen 10B Fork-After-Rewind (#979): save a resumable fork (model + EMA + per-rank optimizer + ZClip + "
            "schedule state) under <run_dir>/fork_step<N>/ once progress >= this fraction (0 disables, e.g. 0.55)"
        ),
    )
    p.add_argument(
        "--resume-from-fork",
        type=str,
        default="",
        help=(
            "Gen 10B Fork-After-Rewind (#979): resume a branch from a fork dir saved by --save-fork-frac, continuing "
            "at fork_step+1 on the SAME total_steps / LR schedule; data/aug/seed/prog-res CLI flags may differ"
        ),
    )
    p.add_argument("--seed", type=int, default=42)
    return p


# =============================================================================
# Main Training & Evaluation Function
# =============================================================================


def _parse_okls_rf_anneal(spec: str) -> list[tuple[float, int]]:
    """Parse `--okls-rf-anneal` (e.g. '0.0:24,0.40:32,0.70:48') into sorted `(progress, rf)` phases."""
    raw = str(spec or "").strip()
    if not raw or raw.lower() in ("none", "off", "0"):
        return []
    out: list[tuple[float, int]] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Expected '<frac>:<rf>' entry in --okls-rf-anneal, got {tok!r}")
        f_s, rf_s = tok.split(":", 1)
        frac = max(0.0, min(1.0, float(f_s.strip())))
        rf = max(1, int(rf_s.strip()))
        out.append((frac, rf))
    out.sort(key=lambda x: x[0])
    return out


def _resolve_ema_shadow_tensors(ema: Any, key: float | str) -> list[torch.Tensor] | None:
    """Resolve parameter-aligned shadow list for an EMA sigma or SWA key (zero edits to `ema_clip.py`)."""
    if isinstance(key, str):
        ks = key.strip()
        swa_map = getattr(ema, "swa_shadows", None)
        if isinstance(swa_map, dict):
            if ks in swa_map:
                return swa_map[ks]
            if ks.lower() in swa_map:
                return swa_map[ks.lower()]
        try:
            key = float(ks)
        except ValueError:
            return None
    sh_map = getattr(ema, "shadows", None)
    if isinstance(sh_map, dict):
        fk = float(key)
        if fk in sh_map:
            return sh_map[fk]
        for k_exist, val in sh_map.items():
            if isinstance(k_exist, (int, float)) and abs(float(k_exist) - fk) <= 1e-9:
                return val
    return None


@contextlib.contextmanager
def _swap_in_ema_linear_combination(
    ema: Any,
    weighted_keys: Sequence[tuple[float | str, float]],
    *,
    invalidate_cache_fn: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Zero-disk exact FP32 linear combination of existing EMA/SWA shadows (`#888` §1.4).

    Works natively with `ShardedPowerModelEMA` (reconstructing non-owned matrices across all
    ranks in exact FP32 via `_sync_sharded_params_fp32()`), `PowerModelEMA`, and `ModelEMA`.
    """
    resolved: list[tuple[list[torch.Tensor], float]] = []
    for k, w in weighted_keys:
        if abs(float(w)) <= 1e-12:
            continue
        sh = _resolve_ema_shadow_tensors(ema, k)
        if sh is None:
            raise KeyError(f"Shadow key {k!r} not found in EMA instance {type(ema).__name__}")
        resolved.append((sh, float(w)))
    if not resolved:
        raise ValueError("weighted_keys must contain at least one non-zero weight")

    if hasattr(ema, "_refresh_plan_ptrs_if_needed"):
        ema._refresh_plan_ptrs_if_needed(check_all=True)

    all_params: list[torch.Tensor] = list(getattr(ema, "_all_params", getattr(ema, "_params", [])))
    local_params: list[torch.Tensor] = list(getattr(ema, "_local_params", all_params))
    is_sharded = bool(getattr(ema, "shard_ema", False))
    buf_shadow = getattr(ema, "_gmoe_buf_shadow", None)
    resolved_bufs: list[tuple[list[torch.Tensor], float]] = []
    if buf_shadow is not None and getattr(buf_shadow, "buffers", None):
        for k, w in weighted_keys:
            if abs(float(w)) <= 1e-12:
                continue
            bsh = buf_shadow.resolve_shadow(k)
            if bsh is not None:
                resolved_bufs.append((bsh, float(w)))

    backup = [p.detach().clone() for p in all_params]
    buf_backup = (
        [b.detach().clone() for b in buf_shadow.buffers]
        if (buf_shadow is not None and resolved_bufs)
        else None
    )
    try:
        with torch.no_grad():
            for idx, p in enumerate(local_params):
                acc: torch.Tensor | None = None
                for sh_list, w in resolved:
                    term = sh_list[idx].to(device=p.device, dtype=torch.float32)
                    acc = term * w if acc is None else (acc + term * w)
                assert acc is not None
                p.copy_(acc.to(dtype=p.dtype))
            if is_sharded and hasattr(ema, "_sync_sharded_params_fp32"):
                ema._sync_sharded_params_fp32()
            if buf_shadow is not None and resolved_bufs:
                for b_idx, b_dst in enumerate(buf_shadow.buffers):
                    b_acc: torch.Tensor | None = None
                    for bsh_list, w in resolved_bufs:
                        b_term = bsh_list[b_idx].to(device=b_dst.device, dtype=torch.float32)
                        b_acc = b_term * w if b_acc is None else (b_acc + b_term * w)
                    assert b_acc is not None
                    b_dst.copy_(b_acc.to(dtype=b_dst.dtype))
        if hasattr(ema, "_invalidate_model_eval_cache"):
            ema._invalidate_model_eval_cache(invalidate_cache_fn)
        elif invalidate_cache_fn is not None:
            invalidate_cache_fn()
        yield
    finally:
        with torch.no_grad():
            if all_params:
                torch._foreach_copy_(all_params, backup)
            if buf_shadow is not None and buf_backup is not None:
                for b_dst, b_src in zip(buf_shadow.buffers, buf_backup):
                    b_dst.copy_(b_src)
        if hasattr(ema, "_invalidate_model_eval_cache"):
            ema._invalidate_model_eval_cache(invalidate_cache_fn)
        elif invalidate_cache_fn is not None:
            invalidate_cache_fn()


def train_vos(args: argparse.Namespace) -> TrainResult:
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    os.environ.setdefault("TORCH_INDUCTOR_COMPILE_THREADS", "4")
    # Gen 9 A5 (`#808` §2): Opt-in NCCL NVLS multicast (default False keeps safe NCCL_NVLS_ENABLE=0)
    if bool(getattr(args, "nccl_nvls_enable", False)):
        os.environ["NCCL_NVLS_ENABLE"] = "1"
    try:
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_nofile = min(hard_nofile, 65536) if hard_nofile > 0 else 65536
        if soft_nofile < target_nofile:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target_nofile, hard_nofile))
    except Exception:
        pass
    ctx = setup_distributed()
    pinned_cpus: list[int] = []
    worker_cpus: set[int] | None = None
    main_core_pinned: int | None = None
    if ctx.world_size > 1:
        local_ws = int(os.environ.get("LOCAL_WORLD_SIZE", str(ctx.world_size)))
        pinned_cpus = _pin_rank_cpu_affinity(ctx.local_rank, local_ws)
        if len(pinned_cpus) > 3:
            worker_cpus = set(pinned_cpus[3:])
        elif len(pinned_cpus) > 1:
            worker_cpus = set(pinned_cpus[1:])
        if ctx.is_main and pinned_cpus:
            print(
                f"[init] F1/F1c-v2 NUMA CPU affinity pinned: rank0 -> {len(pinned_cpus)} CPUs "
                f"(main={pinned_cpus[0]}, autograd/prefetch={pinned_cpus[1:3]}, workers={len(worker_cpus or ())} cores)",
                flush=True,
            )
    run_dir = Path(args.output_dir) / args.run_name
    metrics_path = run_dir / "metrics.jsonl"
    summary_path = run_dir / "summary.json"

    prefetcher: AsyncVOSBatchPrefetcher | SyntheticVOSPrefetcher | None = None
    real_t16_prefetcher: AsyncVOSBatchPrefetcher | None = None
    mono_t16_to_t8_prefetcher: AsyncVOSBatchPrefetcher | None = None
    ddp_hook_state: Any = None
    optimizer: ManagedOptimizer | None = None
    raw_model: nn.Module | None = None
    _fallback_trunk_hook_handle: Any = None
    trunk_opt_pending = False
    had_exception = False

    try:
        if ctx.is_main:
            run_dir.mkdir(parents=True, exist_ok=True)
            if metrics_path.exists():
                metrics_path.unlink()
        if ctx.is_distributed:
            dist.barrier()

        torch.manual_seed(int(args.seed))
        if ctx.device.type == "cuda":
            torch.cuda.manual_seed_all(int(args.seed))
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = bool(getattr(args, "cudnn_benchmark", False))
            torch.set_float32_matmul_precision("high")

        amp_dtype: torch.dtype | None = (
            torch.bfloat16 if (args.dtype == "bf16" and ctx.device.type == "cuda") else None
        )
        input_dtype = amp_dtype if amp_dtype is not None else torch.float32

        # 1. Build training & frozen validation loaders
        dataset_version = "synthetic_smoke"
        train_manifest_sha256: str | None = None
        val_manifest_sha256: str | None = None
        val_loader: FixedVOSValidationLoader | SyntheticVOSValLoader
        val_dataset_names: list[str]
        train_clips_count = 0
        val_clips_count = 0
        extra_val_loader: FixedVOSValidationLoader | SyntheticVOSValLoader | None = None
        extra_val_dataset_names: list[str] = []
        extra_val_manifest_path: str | None = None
        extra_val_manifest_sha256: str | None = None
        extra_val_clips_count = 0
        distractor_loss_weight = float(getattr(args, "distractor_loss_weight", 0.0) or 0.0)
        distractor_margin = float(getattr(args, "distractor_margin", 0.5))
        distractor_gamma = float(getattr(args, "distractor_gamma", 1.0))
        distractor_guard_radius = int(getattr(args, "distractor_guard_radius", 2))
        distractor_cooldown_floor = float(getattr(args, "distractor_cooldown_floor", -1.0))
        distractor_stage1_weight = float(getattr(args, "distractor_stage1_weight", -1.0))
        distractor_ramp_start_stage = int(getattr(args, "distractor_ramp_start_stage", 1))
        distractor_ramp_steps = max(1, int(getattr(args, "distractor_ramp_steps", 200)))
        distractor_topk_pixels = int(getattr(args, "distractor_topk_pixels", 0))
        distractor_topk_blend = float(getattr(args, "distractor_topk_blend", 0.5))
        use_distractor_loss = distractor_loss_weight > 0.0
        proto_loss_weight = float(getattr(args, "proto_loss_weight", 0.0) or 0.0)
        proto_margin_same = float(getattr(args, "proto_margin_same", 0.70))
        proto_margin_anc = float(getattr(args, "proto_margin_anc", 0.50))
        use_proto_loss = proto_loss_weight > 0.0
        flicker_loss_weight = float(getattr(args, "flicker_loss_weight", 0.0) or 0.0)
        flicker_occ_weight = float(getattr(args, "flicker_occ_weight", 0.0) or 0.0)
        occ_brier_weight = float(getattr(args, "occ_brier_weight", 0.0) or 0.0)
        use_flicker_loss = (flicker_loss_weight > 0.0) or (flicker_occ_weight > 0.0)
        base_b1_longstride = float(getattr(args, "b1_longstride_prob", 0.0) or 0.0)
        base_b1_occ = float(getattr(args, "b1_occ_prob", 0.65))
        base_b1_dist_paste = float(getattr(args, "b1_dist_paste_prob", 0.55))
        base_b1_mo_paste = float(getattr(args, "b1_mo_paste_prob", 0.0) or 0.0)
        multi_obj_k = max(1, int(getattr(args, "multi_obj_k", 1) or 1))
        gpu_aug_backend_req = str(getattr(args, "gpu_aug_backend", "triton") or "triton").strip().lower()
        compile_gpu_aug_flag = getattr(args, "compile_gpu_aug", None)
        if compile_gpu_aug_flag is False and gpu_aug_backend_req == "triton" and multi_obj_k == 1:
            gpu_aug_backend_eff = "eager"
        elif compile_gpu_aug_flag is True and gpu_aug_backend_req == "triton" and multi_obj_k == 1 and "--gpu-aug-backend" not in sys.argv:
            gpu_aug_backend_eff = "compiled"
        else:
            gpu_aug_backend_eff = gpu_aug_backend_req
        b1_paste_to_distractor_eff = bool(
            getattr(args, "b1_paste_to_distractor", True) and (use_distractor_loss or base_b1_longstride > 0.0)
        )
        b1_skip_datasets_tuple = tuple(
            s.strip() for s in str(getattr(args, "b1_skip_datasets", "sav_long,lvos_v2") or "").split(",") if s.strip()
        )
        temporal_stride_mode_arg = str(getattr(args, "temporal_stride_mode", "monotonic") or "monotonic").strip().lower()
        long_span_stride_prob_arg = float(getattr(args, "long_span_stride_prob", 0.0) or 0.0)
        mono_multistride_t16_prob = max(0.0, min(1.0, float(getattr(args, "mono_multistride_t16_prob", 0.0) or 0.0)))
        sibling_cov_stats: dict[str, Any] | None = None
        need_siblings_ds = bool(use_distractor_loss or multi_obj_k > 1)

        prog_res_frac = float(getattr(args, "prog_res_frac", 0.0))
        prog_res_size = int(getattr(args, "prog_res_size", 384))
        prog_res_stages_str = str(getattr(args, "prog_res_stages", "") or "").strip()
        prog_res_mbs_str = str(getattr(args, "prog_res_mbs", "") or "").strip()
        prog_res_lr_mults_str = str(getattr(args, "prog_res_lr_mults", "") or "").strip()

        if args.synthetic_smoke:
            clip_t = int(args.t_len or args.synthetic_t)
            clip_h = int(args.img_size or args.synthetic_h)
            clip_w = int(args.img_size or args.synthetic_w)
            prog_stages_3d = parse_prog_res_horizon_stages(
                prog_res_stages_str, prog_res_frac, prog_res_size, clip_h, default_t_len=clip_t
            )
            prog_stage_mbs = parse_prog_res_mbs(prog_res_mbs_str, len(prog_stages_3d), int(args.micro_batch_size))
            prog_stage_lr_mults = parse_prog_res_lr_mults(prog_res_lr_mults_str, len(prog_stages_3d))
            max_stage_mbs = max(prog_stage_mbs)
            prefetcher = SyntheticVOSPrefetcher(
                args.micro_batch_size,
                clip_t,
                clip_h,
                clip_w,
                ctx.device,
                dtype=input_dtype,
                seed=int(args.seed) + ctx.rank * 997,
                multi_obj_k=max(1, int(getattr(args, "multi_obj_k", 1) or 1)),
            )
            prefetcher.set_batch_size(prog_stage_mbs[0])
            val_loader = SyntheticVOSValLoader(
                args.synthetic_val_batches,
                args.val_batch_size,
                clip_t,
                clip_h,
                clip_w,
                ctx.device,
                dtype=input_dtype,
                seed=12345 + ctx.rank * 131,
            )
            val_dataset_names = list(val_loader.dataset_names)
            train_clips_count = args.steps * args.micro_batch_size * args.grad_accum * ctx.world_size
            val_clips_count = args.synthetic_val_batches * args.val_batch_size * ctx.world_size
        else:
            ds_init_sig = inspect.signature(VOSMemmapDataset.__init__).parameters
            train_ds_kw: dict[str, Any] = {
                "verify_sha256": False,
                "cache_root": args.cache_root,
            }
            if need_siblings_ds and "load_siblings" in ds_init_sig:
                train_ds_kw["load_siblings"] = True
            train_ds = VOSMemmapDataset(
                args.train_manifest,
                **train_ds_kw,
            )
            if need_siblings_ds and hasattr(train_ds, "sibling_coverage_stats"):
                sibling_cov_stats = train_ds.sibling_coverage_stats()
                if ctx.is_main:
                    print(
                        f"[init] Zero-rebuild sibling CSR active (multi_obj_k={multi_obj_k}, "
                        f"L_dist={use_distractor_loss}, w={distractor_loss_weight:g}): "
                        f"coverage={sibling_cov_stats['clips_with_siblings']:,}/"
                        f"{sibling_cov_stats['total_clips']:,} ({sibling_cov_stats['coverage_pct']:.2f}%)",
                        flush=True,
                    )
            val_ds = VOSMemmapDataset(
                args.val_manifest,
                verify_sha256=bool(args.verify_val_sha256),
                cache_root=args.cache_root,
            )
            dataset_version = train_ds.manifest_version
            train_manifest_sha256 = train_ds.manifest_sha256
            val_manifest_sha256 = val_ds.manifest_sha256
            clip_t = int(args.t_len or train_ds.t_len)
            clip_h = int(args.img_size or train_ds.height)
            clip_w = int(args.img_size or train_ds.width)
            prog_stages_3d = parse_prog_res_horizon_stages(
                prog_res_stages_str, prog_res_frac, prog_res_size, clip_h, default_t_len=clip_t
            )
            prog_stage_mbs = parse_prog_res_mbs(prog_res_mbs_str, len(prog_stages_3d), int(args.micro_batch_size))
            prog_stage_lr_mults = parse_prog_res_lr_mults(prog_res_lr_mults_str, len(prog_stages_3d))
            max_stage_mbs = max(prog_stage_mbs)
            train_clips_count = len(train_ds)
            val_clips_count = len(val_ds)

            ds_weights = resolve_dataset_sampling_weights(
                args.dataset_weights,
                dataset_counts=train_ds.dataset_counts(),
            )

            loader_sig = inspect.signature(DistributedVOSLoader.__init__).parameters
            loader_kw: dict[str, Any] = {
                "rank": ctx.rank,
                "world_size": ctx.world_size,
                "seed": int(args.seed),
                "shuffle": True,
                "dataset_sampling_weights": ds_weights,
                "num_threads": int(args.num_loader_threads),
            }
            if worker_cpus is not None and "worker_cpus" in loader_sig:
                loader_kw["worker_cpus"] = worker_cpus
            if multi_obj_k > 1 and "multi_obj_k" in loader_sig:
                loader_kw["multi_obj_k"] = multi_obj_k
            # Single persistent DataLoader at base `--micro-batch-size` (0 rebuilds, 0 FD leaks);
            # larger per-stage `--prog-res-mbs` values stack cleanly on-GPU inside AsyncVOSBatchPrefetcher!
            train_loader = DistributedVOSLoader(
                train_ds,
                args.micro_batch_size,
                **loader_kw,
            )
            # Delegate prompt-mask jitter directly to AsyncVOSBatchPrefetcher's branchless
            # GPU `_copy_stream` kernel (zero D2H sync & constant contiguous strides for compile!).
            prefetch_sig = inspect.signature(AsyncVOSBatchPrefetcher.__init__).parameters
            prefetch_kwargs: dict[str, Any] = {
                "dtype": input_dtype,
                "training": True,
                "augment": bool(args.augment),
                "n_slots": int(args.prefetch_slots),
            }
            if "target_batch_size" in prefetch_sig:
                prefetch_kwargs["target_batch_size"] = int(prog_stage_mbs[0])
            if "max_batch_size" in prefetch_sig:
                prefetch_kwargs["max_batch_size"] = int(max_stage_mbs)
            if "gpu_queue_depth" in prefetch_sig:
                prefetch_kwargs["gpu_queue_depth"] = max(1, int(getattr(args, "gpu_queue_depth", 4)))
            if "fadvise_lookahead" in prefetch_sig:
                prefetch_kwargs["fadvise_lookahead"] = max(1, int(getattr(args, "fadvise_lookahead", 8)))
            req_gate_bwd = bool(getattr(args, "gate_aug_on_bwd", False))
            req_gate_trunk_ready = bool(getattr(args, "gate_aug_on_trunk_ready", False)) and (not req_gate_bwd)
            if "gate_aug_on_bwd" in prefetch_sig:
                prefetch_kwargs["gate_aug_on_bwd"] = req_gate_bwd
            if "gate_aug_on_trunk_ready" in prefetch_sig:
                prefetch_kwargs["gate_aug_on_trunk_ready"] = req_gate_trunk_ready
            if long_span_stride_prob_arg > 0.0 and "long_span_stride_prob" in prefetch_sig:
                prefetch_kwargs["long_span_stride_prob"] = long_span_stride_prob_arg
            if worker_cpus is not None and "worker_cpus" in prefetch_sig:
                prefetch_kwargs["worker_cpus"] = worker_cpus
            if (use_distractor_loss or b1_paste_to_distractor_eff) and "load_distractors" in prefetch_sig:
                prefetch_kwargs["load_distractors"] = True
            aug_extra: dict[str, Any] = {
                "prompt_jitter_prob": float(args.prompt_jitter_prob),
                "prompt_jitter_radius": int(args.prompt_jitter_radius),
            }
            if bool(getattr(args, "occ_aug_v2", False)):
                aug_extra["occ_aug_v2"] = True
            occ_max_f = int(getattr(args, "occ_max_frames", 3))
            if occ_max_f != 3 or bool(getattr(args, "occ_aug_v2", False)):
                aug_extra["occ_max_frames"] = occ_max_f
            for flag_name in (
                "occ_aug_prob",
                "copy_paste_prob",
                "hard_distractor_prob",
                "frame_photo_drift_prob",
                "frame_blur_prob",
                "tiny_zoom_prob",
                "anchor_swap_prob",
                "temporal_stride_prob",
                "prompt_part_drop_prob",
                "tiny_zoom_in_prob",
                "scale_jitter_prob",
                "occluder_sweep_prob",
                "camera_affine_prob",
            ):
                val = float(getattr(args, flag_name, 0.0))
                if val > 0.0:
                    aug_extra[flag_name] = val
            if bool(getattr(args, "aug_downscale_aa", False)):
                aug_extra["aug_downscale_aa"] = True
            if float(getattr(args, "scale_jitter_prob", 0.0)) > 0.0:
                aug_extra["scale_jitter_range"] = _parse_scale_range_pair(
                    getattr(args, "scale_jitter_range", "0.70,1.65")
                )
            if bool(getattr(args, "zoom_out_mean_pad", False)):
                aug_extra["zoom_out_mean_pad"] = True
            if base_b1_longstride > 0.0:
                aug_extra["b1_longstride_prob"] = base_b1_longstride
                aug_extra["b1_occ_prob"] = base_b1_occ
                aug_extra["b1_dist_paste_prob"] = base_b1_dist_paste
            if base_b1_mo_paste > 0.0 and "b1_mo_paste_prob" in prefetch_sig:
                prefetch_kwargs["b1_mo_paste_prob"] = base_b1_mo_paste
            if b1_paste_to_distractor_eff:
                aug_extra["b1_paste_to_distractor"] = True
            if b1_skip_datasets_tuple and "b1_skip_datasets" in prefetch_sig:
                prefetch_kwargs["b1_skip_datasets"] = b1_skip_datasets_tuple
            compile_gpu_aug_arg = getattr(args, "compile_gpu_aug", None)
            if compile_gpu_aug_arg is not None and "compile_gpu_aug" in prefetch_sig:
                prefetch_kwargs["compile_gpu_aug"] = bool(compile_gpu_aug_arg)
            if "gpu_aug_backend" in prefetch_sig:
                prefetch_kwargs["gpu_aug_backend"] = gpu_aug_backend_eff
            if "multi_obj_k" in prefetch_sig:
                prefetch_kwargs["multi_obj_k"] = multi_obj_k
            aniso_ar_val = float(getattr(args, "aspect_ratio_jitter", 0.0))
            if aniso_ar_val > 0.0:
                if "aniso_ar_prob" in prefetch_sig:
                    aug_extra["aniso_ar_prob"] = aniso_ar_val
                else:
                    aug_extra["aspect_ratio_jitter"] = aniso_ar_val
            anc_mono = getattr(args, "anchor_swap_monotonic", None)
            if anc_mono is not None:
                aug_extra["anchor_swap_monotonic"] = bool(anc_mono)
            if float(getattr(args, "temporal_stride_prob", 0.0)) > 0.0:
                aug_extra["temporal_stride_mode"] = temporal_stride_mode_arg
                if bool(getattr(args, "temporal_stride_v2", False)) and temporal_stride_mode_arg == "legacy_v2":
                    aug_extra["temporal_stride_v2"] = True
            rem_aug: dict[str, Any] = {}
            for k, v in aug_extra.items():
                if k in prefetch_sig:
                    prefetch_kwargs[k] = v
                else:
                    rem_aug[k] = v
            if rem_aug and "aug_kwargs" in prefetch_sig:
                prefetch_kwargs["aug_kwargs"] = rem_aug
            prefetcher = AsyncVOSBatchPrefetcher(
                train_loader,
                ctx.device,
                **prefetch_kwargs,
            )
            use_train_loop_prompt_jitter = False
            use_val_cache = bool(getattr(args, "val_cache", True))
            val_loader = FixedVOSValidationLoader(
                val_ds,
                args.val_batch_size,
                rank=ctx.rank,
                world_size=ctx.world_size,
                device=ctx.device,
                dtype=input_dtype,
                cache_shard=use_val_cache,
            )
            val_dataset_names = list(val_ds.dataset_names)

        extra_val_arg = str(getattr(args, "extra_val_manifest", "") or "").strip()
        if extra_val_arg:
            if args.synthetic_smoke and extra_val_arg.lower() == "synthetic":
                extra_val_manifest_path = "synthetic"
                extra_val_manifest_sha256 = "synthetic_extra_val"
                extra_val_loader = SyntheticVOSValLoader(
                    args.synthetic_val_batches,
                    args.val_batch_size,
                    clip_t,
                    clip_h,
                    clip_w,
                    ctx.device,
                    dtype=input_dtype,
                    seed=54321 + ctx.rank * 131,
                )
                extra_val_dataset_names = list(extra_val_loader.dataset_names)
                extra_val_clips_count = args.synthetic_val_batches * args.val_batch_size * ctx.world_size
            else:
                extra_path = Path(extra_val_arg).expanduser()
                extra_val_ds = VOSMemmapDataset(
                    extra_path,
                    verify_sha256=bool(args.verify_val_sha256),
                    cache_root=args.cache_root,
                )
                extra_val_manifest_path = str(extra_path)
                extra_val_manifest_sha256 = extra_val_ds.manifest_sha256
                extra_val_clips_count = len(extra_val_ds)
                extra_val_loader = FixedVOSValidationLoader(
                    extra_val_ds,
                    args.val_batch_size,
                    rank=ctx.rank,
                    world_size=ctx.world_size,
                    device=ctx.device,
                    dtype=input_dtype,
                    cache_shard=bool(getattr(args, "val_cache", True)),
                )
                extra_val_dataset_names = list(extra_val_ds.dataset_names)

        # 2. Build ~400M hybrid VOS model & broadcast bit-identical init across ranks
        # (prog_stages_3d, prog_stage_mbs, prog_stage_lr_mults were parsed above before prefetcher creation.)
        prog_stages = [(hw, cum) for hw, _, cum in prog_stages_3d]
        has_prog_res = any(hw != clip_h for hw, _, _ in prog_stages_3d)
        has_dynamic_mbs = any(m != int(args.micro_batch_size) for m in prog_stage_mbs)
        has_dynamic_lr_mults = any(abs(m - 1.0) > 1e-9 for m in prog_stage_lr_mults)
        has_t16_stage = any(t_st > clip_t for _, t_st, _ in prog_stages_3d)
        has_640_polish_stage = any(hw > clip_h for hw, _, _ in prog_stages_3d)
        has_stage4_c3 = has_t16_stage or has_640_polish_stage
        fov_norm_flag = getattr(args, "fov_norm_rope", None)
        use_fov_norm_rope = bool(fov_norm_flag) if fov_norm_flag is not None else has_prog_res

        extra_model_kwargs = json.loads(args.model_kwargs) if args.model_kwargs.strip() else {}
        model_cfg_fields = set(getattr(VOSModelConfig, "__dataclass_fields__", {}).keys())
        if "film_mode" not in extra_model_kwargs and getattr(args, "film_mode", "auto") != "auto":
            extra_model_kwargs["film_mode"] = args.film_mode
        if "drop_path_rate" not in extra_model_kwargs and float(getattr(args, "drop_path", 0.0)) > 0.0:
            extra_model_kwargs["drop_path_rate"] = float(args.drop_path)
        if "fov_norm_rope" not in extra_model_kwargs and use_fov_norm_rope:
            extra_model_kwargs["fov_norm_rope"] = True
        if "occ_detach_trunk" not in extra_model_kwargs and bool(getattr(args, "occ_detach_trunk", False)):
            extra_model_kwargs["occ_detach_trunk"] = True
        req_fp8_sdpa = bool(getattr(args, "fp8_sdpa", False))
        if req_fp8_sdpa and "use_fp8_sdpa" in model_cfg_fields and "use_fp8_sdpa" not in extra_model_kwargs:
            extra_model_kwargs["use_fp8_sdpa"] = True
        sprint_kr_arg = getattr(args, "sprint_keep_ratio", None)
        if sprint_kr_arg is not None and "sprint_keep_ratio" in model_cfg_fields and "sprint_keep_ratio" not in extra_model_kwargs:
            extra_model_kwargs["sprint_keep_ratio"] = float(sprint_kr_arg)
        gluon_gdn2_arg = getattr(args, "gluon_gdn2", None)
        if gluon_gdn2_arg is not None and "use_gluon_gdn2" in model_cfg_fields and "use_gluon_gdn2" not in extra_model_kwargs:
            extra_model_kwargs["use_gluon_gdn2"] = bool(gluon_gdn2_arg)
        gluon_nvfp4_bwd_arg = getattr(args, "gluon_nvfp4_mlp_bwd", None)
        if gluon_nvfp4_bwd_arg is not None and "use_gluon_nvfp4_bwd" in model_cfg_fields and "use_gluon_nvfp4_bwd" not in extra_model_kwargs:
            extra_model_kwargs["use_gluon_nvfp4_bwd"] = bool(gluon_nvfp4_bwd_arg)
        # Gen 12 GMoE-G4 (`#1182`) model config overrides
        for _cli_attr, _cfg_field, _cast in (
            ("gmoe_routed_scale", "gmoe_routed_scale", float),
            ("gmoe_w2_mult", "gmoe_w2_mult", float),
            ("gmoe_router_z_loss_coef", "gmoe_router_z_loss_coef", float),
            ("gmoe_aux_coef", "gmoe_aux_coef", float),
            ("gmoe_norm_affine", "gmoe_norm_affine", bool),
            ("gmoe_router_init_std", "gmoe_router_init_std", float),
            ("gmoe_bias_rate", "gmoe_bias_rate", float),
            ("gmoe_use_gluon_fc2_combine_tma", "gmoe_use_gluon_fc2_combine_tma", bool),
        ):
            _g_val = getattr(args, _cli_attr, None)
            if _g_val is not None and _cfg_field in model_cfg_fields and _cfg_field not in extra_model_kwargs:
                extra_model_kwargs[_cfg_field] = _cast(_g_val)
        hyena_backend = args.hyena_backend
        if hyena_backend == "auto":
            hyena_backend = "triton" if ctx.device.type == "cuda" else "pytorch"

        raw_model = build_vos_model(
            args.model_preset,
            t_len=clip_t,
            img_size=clip_h,
            hyena_backend=hyena_backend,
            grad_checkpoint=bool(args.grad_checkpoint),
            **extra_model_kwargs,
        ).to(ctx.device)
        broadcast_model_state(raw_model, src=0)

        # Gen 12 GMoE-G4 (`#1182`): discover VideoGroupedMoE layers, apply defensive CLI overrides & alloc packed counts
        try:
            from second_opt.vos.gmoe import (
                accumulate_gmoe_packed_counts,
                alloc_gmoe_packed_counts,
                collect_gmoe_layers,
                compute_gmoe_telemetry,
                gmoe_aux_z_loss_scope,
                pop_gmoe_aux_z_loss,
                update_route_biases,
                zero_gmoe_step_counts,
            )

            gmoe_layers = collect_gmoe_layers(raw_model)
        except ImportError:
            gmoe_layers = []
            accumulate_gmoe_packed_counts = None  # type: ignore[assignment]
            alloc_gmoe_packed_counts = None  # type: ignore[assignment]
            compute_gmoe_telemetry = None  # type: ignore[assignment]
            gmoe_aux_z_loss_scope = None  # type: ignore[assignment]
            pop_gmoe_aux_z_loss = None  # type: ignore[assignment]
            update_route_biases = None  # type: ignore[assignment]
            zero_gmoe_step_counts = None  # type: ignore[assignment]

        has_gmoe = bool(gmoe_layers)
        if has_gmoe:
            _g_rs = getattr(args, "gmoe_routed_scale", None)
            _g_zl = getattr(args, "gmoe_router_z_loss_coef", None)
            _g_br = getattr(args, "gmoe_bias_rate", None)
            _g_gl = getattr(args, "gmoe_use_gluon_fc2_combine_tma", None)
            for _gl in gmoe_layers:
                if _g_rs is not None:
                    _gl.routed_scale = float(_g_rs)
                if _g_zl is not None:
                    _gl.router_z_loss_coef = float(_g_zl)
                if _g_br is not None:
                    _gl.bias_rate = float(_g_br)
                if _g_gl is not None:
                    _gl.use_gluon_fc2_combine_tma = bool(_g_gl)
                    if hasattr(_gl, "experts"):
                        _gl.experts.use_gluon_fc2_combine_tma = bool(_g_gl)
            gmoe_base_bias_rate = (
                float(_g_br) if _g_br is not None else float(getattr(gmoe_layers[0], "bias_rate", 0.01))
            )
            _gmoe_counts_template = alloc_gmoe_packed_counts(gmoe_layers, device=ctx.device)
            _gmoe_counts_shape = tuple(_gmoe_counts_template.shape)
            _gmoe_counts_numel = int(_gmoe_counts_template.numel())
            # `[G12-P2-2]`: append 1 trailing `int64` bad-rank flag into ONE contiguous 1D all-reduce buffer
            # (`gmoe_packed_counts` is a zero-copy view of `gmoe_packed_ar_buf[:-1]`) so any partial-rank NaN
            # zeroes all ranks' counts on-device in the exact same single `all_reduce(SUM)` (0 extra syncs!).
            gmoe_packed_ar_buf: torch.Tensor | None = torch.zeros(
                (_gmoe_counts_numel + 1,), device=ctx.device, dtype=torch.int64
            )
            gmoe_packed_counts: torch.Tensor | None = gmoe_packed_ar_buf[:-1].view(_gmoe_counts_shape)
            gmoe_window_counts: torch.Tensor | None = torch.zeros_like(gmoe_packed_counts)
        else:
            gmoe_base_bias_rate = 0.0
            gmoe_packed_ar_buf = None
            gmoe_packed_counts = None
            gmoe_window_counts = None

        model_cfg: VOSModelConfig = raw_model.config
        # Gen 7B S9 (`#693`): Native lossless Triton fused GroupNorm+GELU toggle (17/17 orig GN intact!)
        req_fused_gn = bool(getattr(args, "fused_gn_gelu", True))
        try:
            from second_opt.vos import fused_gn_gelu as _fgn_mod  # type: ignore[import-not-found]

            if hasattr(_fgn_mod, "set_fused_gn_gelu_enabled"):
                _fgn_n = int(_fgn_mod.set_fused_gn_gelu_enabled(raw_model, req_fused_gn))
                if ctx.is_main:
                    print(f"[init] Gen 7B S9 fused_gn_gelu={req_fused_gn} (toggled={_fgn_n})", flush=True)
        except ImportError:
            pass
        except Exception:
            pass

        # Gen 4 Blackwell FP8/MXFP8 trunk conversion MUST occur BEFORE NVFP4/partition/DDP/EMA!
        fp8_enabled = bool(getattr(args, "fp8_linear", False))
        fp8_cooldown_frac = float(getattr(args, "fp8_bf16_cooldown_frac", 0.0))
        fp8_min_features = int(getattr(args, "fp8_min_features", 0) or 0)
        eff_fp8_min_dim = (
            max(int(model_cfg.min_matrix_dim), fp8_min_features)
            if fp8_min_features > 0
            else int(model_cfg.min_matrix_dim)
        )
        req_fp8_min_m = int(getattr(args, "fp8_min_m", 4096))
        # `#621` Cause 3: AsymKV-FA3D at 256^2 has M_kv = 2,848 < 4,096 -> auto-clamp to 2048 so wk/wv stay MXFP8!
        eff_fp8_min_m = (
            2048
            if (bool(getattr(model_cfg, "asym_kv_pool", False)) and req_fp8_min_m == 4096)
            else req_fp8_min_m
        )
        fp8_stats: dict[str, Any] = {
            "enabled": fp8_enabled,
            "recipe": str(getattr(args, "fp8_recipe", "rowwise")),
            "min_m": eff_fp8_min_m,
            "min_features": fp8_min_features,
            "effective_min_dim": eff_fp8_min_dim,
            "grad_dtype": str(getattr(args, "fp8_grad_dtype", "e4m3fn")),
            "bf16_cooldown_frac": fp8_cooldown_frac,
            "converted_layers": 0,
            "skipped_layers": 0,
        }
        if fp8_enabled:
            import second_opt.vos.fp8_linear as _fp8_mod

            fp8_cfg_kw: dict[str, Any] = {
                "enabled": True,
                "recipe": fp8_stats["recipe"],
                "min_m": fp8_stats["min_m"],
                "min_dim": eff_fp8_min_dim,
                "grad_dtype": fp8_stats["grad_dtype"],
                "fp8_eval": False,
            }
            if "min_in_features" in inspect.signature(FP8Config).parameters:
                fp8_cfg_kw["min_in_features"] = fp8_min_features
            fp8_cfg = FP8Config(**fp8_cfg_kw)
            replace_fn = getattr(_fp8_mod, "replace_linear_with_fp8", None)
            if replace_fn is not None:
                rf_params = inspect.signature(replace_fn).parameters
                rf_kw: dict[str, Any] = {}
                if "min_in_features" in rf_params:
                    rf_kw["min_in_features"] = fp8_min_features
                conv_info = replace_fn(raw_model, fp8_cfg, **rf_kw)
            else:
                cv_params = inspect.signature(convert_vos_trunk_to_fp8).parameters
                cv_kw: dict[str, Any] = {}
                if "min_in_features" in cv_params:
                    cv_kw["min_in_features"] = fp8_min_features
                conv_info = convert_vos_trunk_to_fp8(raw_model, fp8_cfg, **cv_kw)
            fp8_stats["converted_layers"] = int(conv_info.get("converted", 0))
            fp8_stats["skipped_layers"] = int(conv_info.get("skipped", 0))

        # Gen 7B/8B (`#693` / `#700` / `#769`): Opt-in native Blackwell NVFP4 MLPs & S14 Q1 Shared-QKV/O (zero subclassing!)
        nvfp4_enabled = False
        nvfp4_mlp_enabled = False
        nvfp4_qkv_enabled = False
        req_nvfp4_mlp = bool(getattr(args, "nvfp4_mlp", False))
        req_nvfp4_qkv = bool(getattr(args, "nvfp4_qkv", False))
        nvfp4_qkv_min_m = int(
            getattr(args, "nvfp4_qkv_min_m", None)
            if getattr(args, "nvfp4_qkv_min_m", None) is not None
            else getattr(args, "nvfp4_min_m", 10000)
        )
        nvfp4_qkv_skip_first = int(getattr(args, "nvfp4_qkv_skip_first_n", 1))
        nvfp4_qkv_skip_last = int(getattr(args, "nvfp4_qkv_skip_last_n", 1))
        req_crossblock_l2 = getattr(args, "crossblock_l2", None)
        if req_nvfp4_mlp or req_nvfp4_qkv:
            try:
                from second_opt.vos import nvfp4_mlp as _nvfp4_mod  # type: ignore[import-not-found]

                if hasattr(_nvfp4_mod, "seed_nvfp4_sr_rank"):
                    _nvfp4_mod.seed_nvfp4_sr_rank(int(ctx.rank), int(args.seed))
            except ImportError:
                pass
        if req_nvfp4_mlp:
            try:
                from second_opt.vos import nvfp4_mlp as _nvfp4_mod  # type: ignore[import-not-found]

                _en_nv4 = getattr(_nvfp4_mod, "enable_nvfp4_mlp", None)
                if callable(_en_nv4):
                    nv4_params = inspect.signature(_en_nv4).parameters
                    nv4_kw: dict[str, Any] = {}
                    if "min_m" in nv4_params:
                        nv4_kw["min_m"] = int(getattr(args, "nvfp4_min_m", 10000))
                    if "skip_last_n_blocks" in nv4_params:
                        nv4_kw["skip_last_n_blocks"] = int(getattr(args, "nvfp4_skip_last_n", 1))
                    if gluon_nvfp4_bwd_arg is not None:
                        if "use_gluon_bwd" in nv4_params:
                            nv4_kw["use_gluon_bwd"] = bool(gluon_nvfp4_bwd_arg)
                        elif "use_gluon_nvfp4_bwd" in nv4_params:
                            nv4_kw["use_gluon_nvfp4_bwd"] = bool(gluon_nvfp4_bwd_arg)
                    nv4_info = _en_nv4(raw_model, **nv4_kw)
                    nvfp4_enabled = True
                    nvfp4_mlp_enabled = True
                    fp8_stats["nvfp4_mlp"] = nv4_info if isinstance(nv4_info, dict) else {"enabled": int(nv4_info or 0)}
                    if ctx.is_main:
                        print(
                            f"[init] Gen 7B --nvfp4-mlp enabled (min_m={getattr(args, 'nvfp4_min_m', 10000)}, "
                            f"skip_last_n={getattr(args, 'nvfp4_skip_last_n', 1)}, info={fp8_stats['nvfp4_mlp']})",
                            flush=True,
                        )
            except ImportError:
                if ctx.is_main:
                    print("[init] WARNING: --nvfp4-mlp requested but second_opt.vos.nvfp4_mlp not available yet", flush=True)
        if req_nvfp4_qkv:
            try:
                from second_opt.vos import nvfp4_qkv as _nvfp4_qkv_mod  # type: ignore[import-not-found]

                _en_qkv = getattr(_nvfp4_qkv_mod, "enable_nvfp4_qkv", None)
                if callable(_en_qkv):
                    qkv_params = inspect.signature(_en_qkv).parameters
                    qkv_kw: dict[str, Any] = {}
                    if "min_m" in qkv_params:
                        qkv_kw["min_m"] = nvfp4_qkv_min_m
                    if "skip_first_n_blocks" in qkv_params:
                        qkv_kw["skip_first_n_blocks"] = nvfp4_qkv_skip_first
                    if "skip_last_n_blocks" in qkv_params:
                        qkv_kw["skip_last_n_blocks"] = nvfp4_qkv_skip_last
                    if "hybrid_hg_only" in qkv_params and bool(getattr(args, "nvfp4_qkv_hybrid_hg_only", False)):
                        qkv_kw["hybrid_hg_only"] = True
                    qkv_info = _en_qkv(raw_model, **qkv_kw)
                    nvfp4_enabled = True
                    nvfp4_qkv_enabled = True
                    fp8_stats["nvfp4_qkv"] = qkv_info if isinstance(qkv_info, dict) else {"enabled": int(qkv_info or 0)}
                    if ctx.is_main:
                        print(
                            f"[init] Gen 8B S14 --nvfp4-qkv enabled (min_m={nvfp4_qkv_min_m}, "
                            f"skip_first={nvfp4_qkv_skip_first}, skip_last={nvfp4_qkv_skip_last}, "
                            f"info={fp8_stats['nvfp4_qkv']})",
                            flush=True,
                        )
            except ImportError:
                if ctx.is_main:
                    print("[init] WARNING: --nvfp4-qkv requested but second_opt.vos.nvfp4_qkv not available yet", flush=True)
        if req_crossblock_l2 is not None:
            _l2_set = False
            try:
                from second_opt.vos import nvfp4_qkv as _nvfp4_qkv_mod  # type: ignore[import-not-found]

                _l2_fn = getattr(_nvfp4_qkv_mod, "set_crossblock_l2_enabled", None)
                if callable(_l2_fn):
                    _l2_fn(raw_model, bool(req_crossblock_l2))
                    _l2_set = True
            except ImportError:
                pass
            if not _l2_set:
                for _attr_l2 in ("enable_crossblock_l2", "_enable_crossblock_l2", "use_crossblock_l2"):
                    if hasattr(raw_model, _attr_l2):
                        setattr(raw_model, _attr_l2, bool(req_crossblock_l2))
                        _l2_set = True
            fp8_stats["crossblock_l2"] = bool(req_crossblock_l2)
            if ctx.is_main:
                print(f"[init] Gen 8B S14 --crossblock-l2={bool(req_crossblock_l2)} (applied={_l2_set})", flush=True)

        req_fp8_sdpa_asym = bool(getattr(args, "fp8_sdpa_allow_asym_t8", False))
        if req_fp8_sdpa:
            # Defensively enable cuDNN FP8 SDPA on FlashAttention3D modules (strictly NO RMSNorm2D!)
            _fp8_sdpa_enabled_n = 0
            try:
                from second_opt.vos import attention_3d as _a3d_mod

                _en_fn = getattr(_a3d_mod, "enable_cudnn_fp8_sdpa", None) or getattr(_a3d_mod, "set_fp8_sdpa_enabled", None)
                if callable(_en_fn):
                    _en_params = inspect.signature(_en_fn).parameters
                    if "allow_asym_t8" in _en_params:
                        _en_fn(raw_model, True, allow_asym_t8=req_fp8_sdpa_asym)
                    else:
                        _en_fn(raw_model, True)
                    _fp8_sdpa_enabled_n = 1
            except Exception:
                pass
            if _fp8_sdpa_enabled_n == 0:
                try:
                    from second_opt.vos import cudnn_fp8_sdpa as _cfp8_mod  # type: ignore[import-not-found]

                    if hasattr(_cfp8_mod, "enable_cudnn_fp8_sdpa"):
                        _cfp8_mod.enable_cudnn_fp8_sdpa(raw_model, enabled=True)
                        _fp8_sdpa_enabled_n = 1
                except Exception:
                    pass
            if _fp8_sdpa_enabled_n == 0:
                for _m in raw_model.modules():
                    if hasattr(_m, "use_fp8_sdpa"):
                        setattr(_m, "use_fp8_sdpa", True)
                        _fp8_sdpa_enabled_n += 1
            if ctx.is_main:
                print(
                    f"[init] Gen 7/7B --fp8-sdpa requested (applied_hooks={_fp8_sdpa_enabled_n}, "
                    f"allow_asym_t8={req_fp8_sdpa_asym})",
                    flush=True,
                )

        total_params = sum(p.numel() for p in raw_model.parameters())

        # Partition BEFORE torch.compile/DDP (exact 100% coverage & 4-group HyenaND aux split!)
        partition = partition_vos_model(raw_model)
        matrix_param_count = sum(spec.numel for spec in partition.matrix_params)
        shard_opt = bool(args.shard_optimizer and ctx.world_size > 1)
        sharding = build_sharding_plan(partition.matrix_params, ctx.rank, ctx.world_size)

        # Compute exact sharding balance stats
        rank_cubic = [
            sum(float(s.shape[0] ** 3 + s.shape[1] ** 3) for s in specs)
            for specs in sharding.specs_by_rank
        ]
        rank_numel = [sum(s.numel for s in specs) for specs in sharding.specs_by_rank]
        cubic_imbal = (
            max(rank_cubic) / min(rank_cubic)
            if (rank_cubic and min(rank_cubic) > 0.0)
            else 1.0
        )
        numel_imbal = (
            max(rank_numel) / min(rank_numel)
            if (rank_numel and min(rank_numel) > 0)
            else 1.0
        )

        # Optional channels_last (NHWC) on high-res conv stems/decoders (now includes 1x1 convs -> 0 reducer warnings!)
        if getattr(args, "channels_last_conv", False) and hasattr(raw_model, "enable_channels_last_conv"):
            raw_model.enable_channels_last_conv()

        # Optional audited Blackwell sm_103 lossless loss_corr 5-pack (strictly BEFORE regional_compile & DDP!)
        sm103_pack_report: dict[str, Any] | None = None
        if getattr(args, "sm103_loss_corr_pack", False):
            from second_opt.vos.sm103_speedups import apply_sm103_loss_corr_pack

            sm103_pack_report = apply_sm103_loss_corr_pack(raw_model)
            if ctx.is_main:
                print(f"[init] sm_103 loss_corr 5-pack enabled: {sm103_pack_report}", flush=True)

        # Optional selective regional torch.compile STRICTLY BEFORE DDP (`#591` lifecycle, zero `_orig_mod.` drift!)
        use_regional_compile = bool(getattr(args, "compile_regions", False))
        if use_regional_compile:
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(_vos_cache_root / f"inductor_r{ctx.local_rank}"))
            os.environ.setdefault("TRITON_CACHE_DIR", str(_vos_cache_root / f"triton_r{ctx.local_rank}"))
            os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
            os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
            configure_dynamo_for_regional_compile(
                cache_size_limit=64,
                recompile_limit=64,
                accumulated_cache_size_limit=512,
                optimize_ddp=False,
            )
            apply_regional_compile(
                raw_model,
                criterion=None,
                mode=str(args.compile_mode),
                dynamic=False,
                fullgraph=True,
            )
        elif args.compile and hasattr(raw_model, "compile_blocks"):
            configure_dynamo_for_regional_compile(
                cache_size_limit=64,
                recompile_limit=64,
                accumulated_cache_size_limit=512,
                optimize_ddp=False,
            )
            raw_model.compile_blocks(mode=args.compile_mode)

        use_bf16_allreduce = (
            bool(args.bf16_allreduce)
            if args.bf16_allreduce is not None
            else (args.dtype == "bf16" and ctx.device.type == "cuda")
        )
        # Auto-disable DDP static_graph whenever model.no_sync() OR SPRINT sparse->dense switch will execute (`#575/#591/#668`!)
        will_use_no_sync = (int(args.grad_accum) > 1) or (int(args.profile_allreduce_every) > 0)
        has_sprint_vos = bool(getattr(raw_model, "sprint_fusion", None) is not None)
        eff_static_graph = bool(args.static_graph) and (not will_use_no_sync) and (not has_sprint_vos)
        if has_sprint_vos and bool(args.static_graph) and ctx.is_main:
            print("[init] DDP static_graph forced False for SPRINT-VOS sparse->dense cooldown transition", flush=True)
        model: nn.Module = raw_model
        if ctx.is_distributed:
            ddp_kwargs: dict[str, Any] = {
                "gradient_as_bucket_view": True,
                "bucket_cap_mb": int(args.bucket_cap_mb),
                "static_graph": eff_static_graph,
            }
            if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
                ddp_kwargs["forward_sync_buffers"] = False
            else:
                ddp_kwargs["broadcast_buffers"] = False
            if ctx.device.type == "cuda":
                ddp_kwargs["device_ids"] = [ctx.local_rank]
                ddp_kwargs["output_device"] = ctx.local_rank
            model = DDP(raw_model, **ddp_kwargs)
            if use_bf16_allreduce:
                use_fused_ddp_zclip = bool(
                    getattr(args, "fused_ddp_zclip_hook", True)
                    and bool(getattr(args, "zclip", False))
                    and bool(getattr(args, "fused_zclip", True))
                    and ctx.device.type == "cuda"
                    and DDPBF16ZClipHookState is not None
                    and bf16_zclip_comm_hook is not None
                )
                if use_fused_ddp_zclip:
                    exp_trainable_numel = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
                    if register_bf16_zclip_comm_hook is not None:
                        ddp_hook_state = register_bf16_zclip_comm_hook(
                            model,
                            expected_trainable_numel=exp_trainable_numel,
                            prefer_cpp=bool(getattr(args, "cpp_ddp_zclip_hook", True)),
                        )
                    else:
                        ddp_hook_state = DDPBF16ZClipHookState(
                            expected_trainable_numel=exp_trainable_numel,
                        )
                        model.register_comm_hook(state=ddp_hook_state, hook=bf16_zclip_comm_hook)
                else:
                    model.register_comm_hook(state=None, hook=ddp_default_hooks.bf16_compress_hook)

        # 3. Build optimizer & multi-decay EMA / ShardedPowerModelEMA + Late-Tail SWA
        opt_kwargs = json.loads(args.optimizer_kwargs) if args.optimizer_kwargs.strip() else {}
        if getattr(args, "gmoe_router_lr", None) is not None:
            opt_kwargs["router_lr"] = float(args.gmoe_router_lr)
        if getattr(args, "gmoe_expert_wd", None) is not None:
            opt_kwargs["expert_wd"] = float(args.gmoe_expert_wd)
        if getattr(args, "gmoe_expert_lr", None) is not None:
            opt_kwargs["expert_lr"] = float(args.gmoe_expert_lr)
        opt_key = args.optimizer.lower()
        if "kfac" in opt_key:
            opt_kwargs.setdefault("grad_accum", int(args.grad_accum))
            opt_kwargs.setdefault("seed", int(args.seed))
        elif "shampoo" in opt_key:
            opt_kwargs.setdefault("seed", int(args.seed))
        elif "okls" in opt_key:
            opt_kwargs.setdefault("sketch_seed", int(args.seed))
        aux_lr = float(args.aux_lr) if args.aux_lr is not None else float(args.lr)
        optimizer = create_vos_optimizer(
            name=args.optimizer,
            partition=partition,
            sharding=sharding,
            lr=float(args.lr),
            aux_lr=aux_lr,
            weight_decay=float(args.weight_decay),
            embed_weight_decay=float(args.embed_weight_decay),
            betas=(float(args.beta1), float(args.beta2)),
            eps=float(args.eps),
            shard_optimizer=shard_opt,
            kwargs=opt_kwargs,
        )
        # Upgrade sharding + optimizer with native B300 speedups (`#599`: SplitPhaseShardingPlan,
        # dual-stream MLP||Attn, NorMuon CG, BF16 pipelined all_gather, transient FP32 sync).
        if ctx.device.type == "cuda":
            try:
                from second_opt.optimizers import enable_optimizer_speedups

                sharding = enable_optimizer_speedups(
                    optimizer,
                    sharding,
                    enable_mlp_cudagraph=True,
                    enable_dual_stream=True,
                    enable_bf16_pipelined_sync=bool(shard_opt and sharding is not None and sharding.world_size > 1),
                    schur_min_block=256,
                )
            except Exception as _opt_sp_exc:
                if ctx.is_main:
                    print(f"[vos-train] enable_optimizer_speedups skipped: {_opt_sp_exc}", flush=True)

        ema_mode = str(getattr(args, "ema_mode", "fixed")).lower()
        ema_prox_gamma = float(getattr(args, "ema_prox_gamma", 0.0))
        swa_tail_fracs_str = str(getattr(args, "swa_tail_fracs", "") or "").strip()
        swa_tail_fracs_list = parse_swa_tail_fracs(swa_tail_fracs_str) if swa_tail_fracs_str else []
        use_sharded_ema = bool(getattr(args, "sharded_ema", True))
        ema_decays: list[float]
        ema: ModelEMA | PowerModelEMA | ShardedPowerModelEMA | None
        if ema_mode == "power":
            ema_decays = parse_power_ema_sigmas(getattr(args, "ema_power_sigmas", "0.015,0.025,0.045"))
            if ema_decays:
                if use_sharded_ema or swa_tail_fracs_list:
                    ema = ShardedPowerModelEMA(
                        raw_model,
                        ema_decays,
                        update_every=int(args.ema_update_every),
                        sharding=sharding,
                        shard_ema=bool(shard_opt and use_sharded_ema and ema_prox_gamma == 0.0),
                        swa_tail_fracs=swa_tail_fracs_list if swa_tail_fracs_list else None,
                        swa_update_every=1,
                    )
                else:
                    ema = PowerModelEMA(
                        raw_model,
                        ema_decays,
                        update_every=int(args.ema_update_every),
                    )
            else:
                ema = None
        else:
            ema_decays = parse_ema_decays(args.ema_decay, args.ema_decays)
            ema = (
                ModelEMA(
                    raw_model,
                    ema_decays,
                    warmup=bool(args.ema_warmup),
                    warmup_mode=str(args.ema_warmup_mode),
                    update_every=int(args.ema_update_every),
                )
                if ema_decays
                else None
            )
        gmoe_buf_shadow: _GMoEBufferShadow | None = (
            _attach_gmoe_buffer_shadow(ema, gmoe_layers) if (ema is not None and has_gmoe) else None
        )

        loss_sig = inspect.signature(VOSLoss.__init__).parameters
        loss_extra = json.loads(args.loss_kwargs) if str(getattr(args, "loss_kwargs", "{}")).strip() else {}
        loss_version = str(getattr(args, "loss_version", "v1")).lower()
        criterion_kwargs: dict[str, Any] = {
            "bce_weight": float(args.bce_weight),
            "focal_weight": float(args.focal_weight),
            "dice_weight": float(args.dice_weight),
            "occ_weight": float(args.occ_weight),
            "prompt_recon_weight": float(args.prompt_recon_weight),
            "aux_weight": float(args.aux_loss_weight),
        }
        if args.boundary_weight is not None:
            criterion_kwargs["boundary_weight"] = float(args.boundary_weight)
        if "loss_version" in loss_sig:
            criterion_kwargs["loss_version"] = loss_version
        for k, v in loss_extra.items():
            if k in loss_sig:
                criterion_kwargs[k] = v
        lovasz_w_arg = getattr(args, "lovasz_weight", None)
        if lovasz_w_arg is not None and "lovasz_weight" in loss_sig:
            criterion_kwargs["lovasz_weight"] = float(lovasz_w_arg)
        bd_tversky_w = float(getattr(args, "boundary_tversky_weight", 0.0))
        if bd_tversky_w > 0.0 and "boundary_tversky_weight" in loss_sig:
            criterion_kwargs["boundary_tversky_weight"] = bd_tversky_w
        lovasz_eo_arg = getattr(args, "lovasz_error_ordered", None)
        if lovasz_eo_arg is not None and "lovasz_error_ordered" in loss_sig:
            criterion_kwargs["lovasz_error_ordered"] = bool(lovasz_eo_arg)
        corr_aux_start = float(getattr(args, "corr_aux_weight", 0.0))
        corr_aux_end = float(getattr(args, "corr_aux_weight_end", -1.0))
        use_corr_aux = corr_aux_start > 0.0
        if use_corr_aux and "corr_aux_weight" in loss_sig:
            criterion_kwargs["corr_aux_weight"] = corr_aux_start
        # Gen 6 R6-1 / R6-4 / PointRend loss knobs
        occ_focal_gamma = float(getattr(args, "occ_focal_gamma", 0.0))
        if occ_focal_gamma > 0.0 and "occ_focal_gamma" in loss_sig:
            criterion_kwargs["occ_focal_gamma"] = occ_focal_gamma
        occ_pos_weight = float(getattr(args, "occ_pos_weight", 1.0))
        if abs(occ_pos_weight - 1.0) > 1e-9 and "occ_pos_weight" in loss_sig:
            criterion_kwargs["occ_pos_weight"] = occ_pos_weight
        joint_empty_weight = float(getattr(args, "joint_empty_weight", 0.0))
        if joint_empty_weight > 0.0 and "joint_empty_weight" in loss_sig:
            criterion_kwargs["joint_empty_weight"] = joint_empty_weight
        empty_max_logit_arg = getattr(args, "empty_max_logit_weight", None)
        if empty_max_logit_arg is not None and "empty_max_logit_weight" in loss_sig:
            criterion_kwargs["empty_max_logit_weight"] = float(empty_max_logit_arg)
        pointrend_weight = float(getattr(args, "pointrend_weight", 0.25))
        if pointrend_weight > 0.0 and "pointrend_weight" in loss_sig:
            criterion_kwargs["pointrend_weight"] = pointrend_weight
        unc_weight = float(getattr(args, "unc_weight", 0.15))
        if unc_weight > 0.0 and "unc_weight" in loss_sig:
            criterion_kwargs["unc_weight"] = unc_weight
        pass1_aux_weight = float(getattr(args, "pass1_aux_weight", 0.25))
        if pass1_aux_weight > 0.0 and "pass1_aux_weight" in loss_sig:
            criterion_kwargs["pass1_aux_weight"] = pass1_aux_weight
        if use_distractor_loss and "distractor_loss_weight" in loss_sig:
            init_dist_w = distractor_stage1_weight if distractor_stage1_weight >= 0.0 else distractor_loss_weight
            # Keep non-zero sticky weight during init if distractor_stage1_weight==0 so VOSLoss compiles distractor branch once!
            criterion_kwargs["distractor_loss_weight"] = distractor_loss_weight if init_dist_w <= 0.0 else init_dist_w
            if "distractor_margin" in loss_sig:
                criterion_kwargs["distractor_margin"] = distractor_margin
            if "distractor_gamma" in loss_sig:
                criterion_kwargs["distractor_gamma"] = distractor_gamma
            if "distractor_guard_radius" in loss_sig:
                criterion_kwargs["distractor_guard_radius"] = distractor_guard_radius
            if distractor_topk_pixels > 0 and "distractor_topk_pixels" in loss_sig:
                criterion_kwargs["distractor_topk_pixels"] = distractor_topk_pixels
            if distractor_topk_pixels > 0 and "distractor_topk_blend" in loss_sig:
                criterion_kwargs["distractor_topk_blend"] = distractor_topk_blend
        if use_proto_loss and "proto_loss_weight" in loss_sig:
            criterion_kwargs["proto_loss_weight"] = proto_loss_weight
            if "proto_margin_same" in loss_sig:
                criterion_kwargs["proto_margin_same"] = proto_margin_same
            if "proto_margin_anc" in loss_sig:
                criterion_kwargs["proto_margin_anc"] = proto_margin_anc
        if use_flicker_loss:
            if flicker_loss_weight > 0.0 and "flicker_loss_weight" in loss_sig:
                criterion_kwargs["flicker_loss_weight"] = flicker_loss_weight
            if flicker_occ_weight > 0.0 and "flicker_occ_weight" in loss_sig:
                criterion_kwargs["flicker_occ_weight"] = flicker_occ_weight
        if occ_brier_weight > 0.0 and "occ_brier_weight" in loss_sig:
            criterion_kwargs["occ_brier_weight"] = occ_brier_weight
        base_criterion = VOSLoss(**criterion_kwargs)
        aux_loss_start = float(args.aux_loss_weight)
        aux_loss_min = float(getattr(args, "aux_loss_min_weight", -1.0))
        use_aux_sup = aux_loss_start > 0.0
        base_empty_max_logit_weight = float(getattr(base_criterion, "empty_max_logit_weight", 0.25))
        ohem_anneal_start = float(getattr(args, "ohem_anneal_start", -1.0))
        ohem_anneal_end = float(getattr(args, "ohem_anneal_end", -1.0))
        use_ohem_anneal = ohem_anneal_start > 0.0 and ohem_anneal_end > 0.0

        # Wrap criterion: Gen 9 `--vos-loss-backend {auto,q4,compilable,eager}` (`#808` §4.1 + `#853`/`#854`)
        vos_loss_backend_req = str(getattr(args, "vos_loss_backend", "compilable") or "compilable").strip().lower()
        vos_loss_backend_active = "eager"
        criterion: Any = base_criterion
        use_occ_brier_loss = occ_brier_weight > 0.0
        gen9_loss_extras: tuple[tuple[str, Any], ...] = (
            ("enable_distractor_schedule", use_distractor_loss),
            ("enable_proto_schedule", use_proto_loss),
            ("enable_flicker_schedule", use_flicker_loss),
            ("enable_occ_brier_schedule", use_occ_brier_loss),
            ("distractor_topk_pixels", distractor_topk_pixels),
            ("distractor_topk_blend", distractor_topk_blend),
            ("proto_loss_weight", proto_loss_weight),
            ("proto_margin_same", proto_margin_same),
            ("proto_margin_anc", proto_margin_anc),
            ("flicker_loss_weight", flicker_loss_weight),
            ("flicker_occ_weight", flicker_occ_weight),
            ("occ_brier_weight", occ_brier_weight),
        )
        has_gen9_extra_losses = (
            (distractor_topk_pixels > 0) or use_proto_loss or use_flicker_loss or use_occ_brier_loss
        )
        if (
            multi_obj_k > 1
            and ctx.device.type == "cuda"
            and loss_version == "v2"
        ):
            try:
                from second_opt.vos.loss_kernels_q4 import make_vos_multi_obj_loss_q4  # type: ignore[import-not-found]

                mo_q4_sig = inspect.signature(make_vos_multi_obj_loss_q4).parameters
                mo_q4_kw: dict[str, Any] = {}
                if "device" in mo_q4_sig:
                    mo_q4_kw["device"] = ctx.device
                if "ohem_max_frac" in mo_q4_sig and use_ohem_anneal:
                    mo_q4_kw["ohem_max_frac"] = max(ohem_anneal_start, ohem_anneal_end)
                for _qk, _qv in gen9_loss_extras:
                    if _qk in mo_q4_sig:
                        mo_q4_kw[_qk] = _qv
                criterion = make_vos_multi_obj_loss_q4(base_criterion, **mo_q4_kw)
                vos_loss_backend_active = "multi_obj_q4"
            except Exception:
                criterion = base_criterion
        if (
            vos_loss_backend_active == "eager"
            and ctx.device.type == "cuda"
            and loss_version == "v2"
            and vos_loss_backend_req == "q4"
        ):
            try:
                from second_opt.vos.loss_kernels_q4 import make_vos_loss_q4  # type: ignore[import-not-found]

                q4_sig = inspect.signature(make_vos_loss_q4).parameters
                q4_kw: dict[str, Any] = {}
                if "device" in q4_sig:
                    q4_kw["device"] = ctx.device
                if "ohem_max_frac" in q4_sig and use_ohem_anneal:
                    q4_kw["ohem_max_frac"] = max(ohem_anneal_start, ohem_anneal_end)
                for _qk, _qv in gen9_loss_extras:
                    if _qk in q4_sig:
                        q4_kw[_qk] = _qv
                criterion = make_vos_loss_q4(base_criterion, **q4_kw)
                vos_loss_backend_active = "q4"
            except Exception:
                criterion = base_criterion
        if (
            vos_loss_backend_active == "eager"
            and ctx.device.type == "cuda"
            and loss_version == "v2"
            and vos_loss_backend_req in ("auto", "compilable", "q4")
            and (use_regional_compile or (vos_loss_backend_req == "compilable" and has_gen9_extra_losses))
        ):
            ohem_max_f = max(ohem_anneal_start, ohem_anneal_end) if use_ohem_anneal else None
            comp_sig = inspect.signature(make_compilable_vos_loss).parameters
            comp_kw: dict[str, Any] = {
                "device": ctx.device,
                "mode": str(args.compile_mode),
                "dynamic": False,
                "fullgraph": True,
                "ohem_max_frac": ohem_max_f,
                "compile_core": bool(use_regional_compile),
            }
            for _ck, _cv in gen9_loss_extras:
                if _ck in comp_sig:
                    comp_kw[_ck] = _cv
            criterion = make_compilable_vos_loss(base_criterion, **comp_kw)
            vos_loss_backend_active = "compilable"
        elif (
            vos_loss_backend_active == "eager"
            and bool(getattr(args, "fused_vos_loss", False))
            and ctx.device.type == "cuda"
            and loss_version == "v2"
        ):
            try:
                from second_opt.vos.loss_kernels import patch_vos_loss_v2

                criterion = patch_vos_loss_v2(base_criterion, lovasz_mode="hist_exact", device=ctx.device)
                vos_loss_backend_active = "fused_eager"
            except Exception:
                criterion = base_criterion

        # Apply initial Stage-1 L_dist weight AFTER criterion wrap so graph keeps distractor branch live with 0 recompiles!
        if use_distractor_loss and distractor_stage1_weight >= 0.0 and hasattr(criterion, "set_distractor_loss_weight"):
            criterion.set_distractor_loss_weight(distractor_stage1_weight)

        model_fwd_sig = inspect.signature(raw_model.forward).parameters
        model_accepts_valid_objects = "valid_objects" in model_fwd_sig
        criterion_fwd_sig = inspect.signature(criterion.forward).parameters
        criterion_accepts_corr_aux = "corr_aux_dict" in criterion_fwd_sig
        criterion_accepts_pointrend = "point_logits" in criterion_fwd_sig and "point_coords" in criterion_fwd_sig
        criterion_accepts_iter_corr = ("unc_logits" in criterion_fwd_sig) and ("pass1_mask_logits_s4" in criterion_fwd_sig)
        criterion_accepts_distractor = "distractor_mask" in criterion_fwd_sig
        criterion_accepts_proto = ("aux_f16" in criterion_fwd_sig) or ("f16" in criterion_fwd_sig)
        criterion_accepts_valid_objects = "valid_objects" in criterion_fwd_sig
        criterion_accepts_pred_iou = "pred_iou" in criterion_fwd_sig
        criterion_accepts_pred_occ = "pred_occ" in criterion_fwd_sig
        criterion_accepts_present_k = "present_masks_k" in criterion_fwd_sig
        proto_f16_arg_name = "aux_f16" if "aux_f16" in criterion_fwd_sig else "f16"
        occ_gate_sweep = parse_occ_gate_sweep(str(getattr(args, "occ_gate_sweep", "") or ""))
        occ_joint_gamma_sweep = _parse_positive_float_list(str(getattr(args, "occ_joint_gamma_sweep", "") or ""))
        eval_viterbi = bool(getattr(args, "eval_viterbi", False))
        eval_hmm_bayes = bool(getattr(args, "eval_hmm_bayes", True))
        hmm_bayes_stay = float(getattr(args, "hmm_bayes_stay", 0.80))
        hmm_bayes_stay_vis = float(getattr(args, "hmm_bayes_stay_vis", 0.85))
        hmm_bayes_stay_abs = float(getattr(args, "hmm_bayes_stay_abs", 0.72))
        hmm_bayes_tau_vis = float(getattr(args, "hmm_bayes_tau_vis", 0.70))
        hmm_bayes_gamma_sweep = _parse_positive_float_list(
            str(getattr(args, "hmm_bayes_gamma_sweep", "0.25,0.35,0.50,0.75") or "")
        )
        if eval_hmm_bayes and not hmm_bayes_gamma_sweep:
            hmm_bayes_gamma_sweep = [0.25, 0.35, 0.50, 0.75]
        eval_sam2long = bool(getattr(args, "eval_sam2long", False))
        eval_sam2long_best_only = bool(getattr(args, "eval_sam2long_best_only", False))
        eval_roi_zoom = bool(getattr(args, "eval_roi_zoom", False))
        roi_zoom_mode = str(getattr(args, "roi_zoom_mode", "causal_chunked") or "causal_chunked")
        roi_zoom_area_thresh = float(getattr(args, "roi_zoom_area_thresh", 0.005))
        eval_composed_s2l_rz = bool(getattr(args, "eval_composed_s2l_rz", False))
        composed_rz_area_thresh = getattr(args, "composed_rz_area_thresh", None)
        if composed_rz_area_thresh is not None:
            composed_rz_area_thresh = float(composed_rz_area_thresh)
        composed_rz_ultra_thresh = float(getattr(args, "composed_rz_ultra_thresh", 0.0020))
        composed_s2l_min_area = float(getattr(args, "composed_s2l_min_area", 256.0))
        eval_tta_hflip = bool(getattr(args, "eval_tta_hflip", False))
        eval_tta_hflip_best_only = bool(getattr(args, "eval_tta_hflip_best_only", True))
        eval_tta_hflip_mode = str(getattr(args, "eval_tta_hflip_mode", "base") or "base").strip().lower()
        eval_v3 = bool(getattr(args, "eval_v3", False))
        eval_tta_fusion = str(getattr(args, "eval_tta_fusion", "prob_mean") or "prob_mean").strip().lower()
        eval_tta_clamp = float(getattr(args, "eval_tta_clamp", 5.0))
        eval_tta_conf_beta = float(getattr(args, "eval_tta_conf_beta", 2.0))
        eval_tta_batch_2x = bool(getattr(args, "eval_tta_batch_2x", False))
        eval_tta_max_batch = max(1, int(getattr(args, "eval_tta_max_batch", 8)))
        eval_roi_guard4_iou_thresh = float(getattr(args, "eval_roi_guard4_iou_thresh", 0.20))
        eval_multiscale_640 = bool(getattr(args, "eval_multiscale_640", False))
        eval_ms640_weight = float(getattr(args, "eval_ms640_weight", 0.65))
        eval_ms640_max_batch = max(1, int(getattr(args, "eval_ms640_max_batch", 4)))
        eval_slim_best = bool(getattr(args, "eval_slim_best", False))

        # Gen 4/5/6/6D/8B/9 WSD augmentation cooldown + ProgRes guards (incl. 640^2 Polish!)
        aug_cooldown_frac = float(getattr(args, "aug_cooldown_frac", 0.0))
        aug_cooldown_end_frac = float(max(0.05, min(1.0, float(getattr(args, "aug_cooldown_end_frac", 1.0)))))
        occ_cooldown_floor = float(getattr(args, "occ_cooldown_floor", 0.15))
        empty_logit_cooldown_floor = float(getattr(args, "empty_logit_cooldown_floor", 0.10))
        b1_longstride_cooldown_floor = float(getattr(args, "b1_longstride_cooldown_floor", 0.05))
        b1_occ_cooldown_floor = float(getattr(args, "b1_occ_cooldown_floor", 0.20))
        b1_dist_paste_cooldown_floor = float(getattr(args, "b1_dist_paste_cooldown_floor", 0.15))
        base_occ_aug = float(getattr(args, "occ_aug_prob", 0.0))
        base_copy_paste = float(getattr(args, "copy_paste_prob", 0.0))
        base_hard_distractor = float(getattr(args, "hard_distractor_prob", 0.0))
        base_frame_photo_drift = float(getattr(args, "frame_photo_drift_prob", 0.0))
        base_frame_blur = float(getattr(args, "frame_blur_prob", 0.0))
        base_tiny_zoom = float(getattr(args, "tiny_zoom_prob", 0.0))
        base_anchor_swap = float(getattr(args, "anchor_swap_prob", 0.0))
        base_temporal_stride = float(getattr(args, "temporal_stride_prob", 0.0))
        base_prompt_jitter = float(getattr(args, "prompt_jitter_prob", 0.0))
        base_prompt_jitter_radius = int(getattr(args, "prompt_jitter_radius", 2))
        base_prompt_part_drop = float(getattr(args, "prompt_part_drop_prob", 0.0))
        base_tiny_zoom_in = float(getattr(args, "tiny_zoom_in_prob", 0.0))
        base_scale_jitter = float(getattr(args, "scale_jitter_prob", 0.0))
        base_scale_jitter_range = _parse_scale_range_pair(getattr(args, "scale_jitter_range", "0.70,1.65"))
        base_zoom_out_mean_pad = bool(getattr(args, "zoom_out_mean_pad", False))
        base_aniso_ar = float(getattr(args, "aspect_ratio_jitter", 0.0))
        base_occluder_sweep = float(getattr(args, "occluder_sweep_prob", 0.0) or 0.0)
        base_camera_affine = float(getattr(args, "camera_affine_prob", 0.0) or 0.0)
        base_aug_downscale_aa = bool(getattr(args, "aug_downscale_aa", False))
        set_aug_sig = (
            inspect.signature(prefetcher.set_aug_probs).parameters
            if (prefetcher is not None and hasattr(prefetcher, "set_aug_probs"))
            else {}
        )

        def _apply_stage_aug_guards(
            target_hw_val: int,
            target_t_val: int = 8,
            target_mbs_val: int | None = None,
        ) -> None:
            if prefetcher is None:
                return
            eff_target_hw = target_hw_val if target_hw_val != clip_h else None
            if hasattr(prefetcher, "set_target_size"):
                prefetcher.set_target_size(eff_target_hw)
            if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "set_target_size"):
                mono_t16_to_t8_prefetcher.set_target_size(eff_target_hw)
            if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "set_target_size"):
                real_t16_prefetcher.set_target_size(eff_target_hw)
            if target_mbs_val is not None:
                eff_mbs = int(target_mbs_val)
                if hasattr(prefetcher, "set_batch_size"):
                    prefetcher.set_batch_size(eff_mbs)
                if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "set_batch_size"):
                    mono_t16_to_t8_prefetcher.set_batch_size(eff_mbs)
                if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "set_batch_size"):
                    real_t16_prefetcher.set_batch_size(eff_mbs)
            if not hasattr(prefetcher, "set_aug_probs"):
                return
            upd: dict[str, Any] = {}
            is_low_res = target_hw_val < clip_h
            is_256 = target_hw_val <= 256
            t16_occ_val = float(getattr(args, "t16_occ_aug_prob", 0.0))
            if target_t_val > clip_t:
                # Stage-4 T=16 (`#668`): disable T=8 occ_aug_v2 on source clips to prevent double-stacking gaps!
                upd["occ_aug_prob"] = t16_occ_val
            if base_tiny_zoom > 0.0:
                upd["tiny_zoom_prob"] = 0.0 if is_low_res else base_tiny_zoom
            if base_tiny_zoom_in > 0.0 and "tiny_zoom_in_prob" in set_aug_sig:
                # Guard #2 (`#563`): boost tiny_zoom_in -> 0.35 at 256^2 so small targets render at ~410^2-equiv!
                upd["tiny_zoom_in_prob"] = max(base_tiny_zoom_in, 0.35) if is_256 else base_tiny_zoom_in
            if "prompt_jitter_radius" in set_aug_sig:
                # Guard #3 (`#563`): scale prompt_jitter_radius to 1 px at 256^2 (= 2 px at 512^2)
                upd["prompt_jitter_radius"] = min(base_prompt_jitter_radius, 1) if is_256 else base_prompt_jitter_radius
            if upd:
                prefetcher.set_aug_probs(**upd)
                if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "set_aug_probs"):
                    mono_t16_to_t8_prefetcher.set_aug_probs(**upd)
                if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "set_aug_probs"):
                    t16_upd = dict(upd)
                    t16_upd["occ_aug_prob"] = t16_occ_val
                    real_t16_prefetcher.set_aug_probs(**t16_upd)

        _apply_stage_aug_guards(prog_stages_3d[0][0], prog_stages_3d[0][1], prog_stage_mbs[0])

        # Gen 9 Fix 3 (`#808` §3): Optional monotonic T=16->T=8 multi-stride prefetcher from --t16-manifest
        t16_manifest_arg = str(getattr(args, "t16_manifest", "") or "").strip()
        mono_t16_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 73919)
        if (not args.synthetic_smoke) and mono_multistride_t16_prob > 0.0 and t16_manifest_arg:
            m_t16_path = Path(t16_manifest_arg).expanduser()
            if m_t16_path.is_file():
                m_ds_kw: dict[str, Any] = {"verify_sha256": False, "cache_root": args.cache_root}
                if need_siblings_ds and "load_siblings" in inspect.signature(VOSMemmapDataset.__init__).parameters:
                    m_ds_kw["load_siblings"] = True
                m_t16_ds = VOSMemmapDataset(m_t16_path, **m_ds_kw)
                m_t16_weights = resolve_dataset_sampling_weights(
                    args.dataset_weights, dataset_counts=m_t16_ds.dataset_counts()
                )
                m_loader_sig = inspect.signature(DistributedVOSLoader.__init__).parameters
                m_loader_kw: dict[str, Any] = {
                    "rank": ctx.rank,
                    "world_size": ctx.world_size,
                    "seed": int(args.seed) + 193,
                    "shuffle": True,
                    "dataset_sampling_weights": m_t16_weights,
                    "num_threads": max(2, int(args.num_loader_threads) // 2),
                }
                if worker_cpus is not None and "worker_cpus" in m_loader_sig:
                    m_loader_kw["worker_cpus"] = worker_cpus
                if multi_obj_k > 1 and "multi_obj_k" in m_loader_sig:
                    m_loader_kw["multi_obj_k"] = multi_obj_k
                m_t16_loader = DistributedVOSLoader(m_t16_ds, args.micro_batch_size, **m_loader_kw)
                m_pf_sig = inspect.signature(AsyncVOSBatchPrefetcher.__init__).parameters
                m_pf_kw: dict[str, Any] = {
                    "dtype": input_dtype,
                    "training": True,
                    "augment": bool(args.augment),
                    "n_slots": 6,
                    "gpu_queue_depth": 2,
                    "target_hw": prog_stages_3d[0][0] if prog_stages_3d[0][0] != clip_h else None,
                    "target_t_len": clip_t,
                    "long_span_stride_prob": max(0.50, long_span_stride_prob_arg),
                    "gate_aug_on_bwd": False,
                    "occ_aug_prob": base_occ_aug,
                    "occ_aug_v2": bool(getattr(args, "occ_aug_v2", False)),
                    "copy_paste_prob": base_copy_paste,
                    "hard_distractor_prob": base_hard_distractor,
                    "scale_jitter_prob": base_scale_jitter,
                    "scale_jitter_range": base_scale_jitter_range,
                    "zoom_out_mean_pad": base_zoom_out_mean_pad,
                }
                if worker_cpus is not None:
                    m_pf_kw["worker_cpus"] = worker_cpus
                if use_distractor_loss or b1_paste_to_distractor_eff:
                    m_pf_kw["load_distractors"] = True
                if b1_paste_to_distractor_eff:
                    m_pf_kw["b1_paste_to_distractor"] = True
                if "gpu_aug_backend" in m_pf_sig:
                    m_pf_kw["gpu_aug_backend"] = gpu_aug_backend_eff
                if "multi_obj_k" in m_pf_sig:
                    m_pf_kw["multi_obj_k"] = multi_obj_k
                if base_b1_mo_paste > 0.0 and "b1_mo_paste_prob" in m_pf_sig:
                    m_pf_kw["b1_mo_paste_prob"] = base_b1_mo_paste
                if base_occluder_sweep > 0.0 and "occluder_sweep_prob" in m_pf_sig:
                    m_pf_kw["occluder_sweep_prob"] = base_occluder_sweep
                if base_camera_affine > 0.0 and "camera_affine_prob" in m_pf_sig:
                    m_pf_kw["camera_affine_prob"] = base_camera_affine
                if base_aug_downscale_aa and "aug_downscale_aa" in m_pf_sig:
                    m_pf_kw["aug_downscale_aa"] = True
                if "target_batch_size" in m_pf_sig:
                    m_pf_kw["target_batch_size"] = int(prog_stage_mbs[0])
                if "max_batch_size" in m_pf_sig:
                    m_pf_kw["max_batch_size"] = int(max_stage_mbs)
                mono_t16_to_t8_prefetcher = AsyncVOSBatchPrefetcher(m_t16_loader, ctx.device, **m_pf_kw)
                if ctx.is_main:
                    print(
                        f"[init] Gen 9 monotonic T=16->{clip_t} multi-stride prefetcher ready "
                        f"(p={mono_multistride_t16_prob:.2f}, clips={len(m_t16_ds):,})",
                        flush=True,
                    )

        # Gen 7 Stage-4 Real+Synth T=16 adapter (`#668` / `#674` Laws #1 & #2)
        t16_adapter: Any | None = None
        t16_real_mix_prob = float(getattr(args, "t16_real_mix_prob", 0.70))
        t16_occ_aug_prob = float(getattr(args, "t16_occ_aug_prob", 0.0))
        synth_t16_mode = str(getattr(args, "synthetic_t16_mode", "gen7_safe") or "gen7_safe")
        if has_t16_stage:
            if multi_obj_k > 1:
                raise ValueError(
                    f"[CARBON-GB-P1-5 / GB-P1-1] --multi-obj-k {multi_obj_k} is incompatible with T>{clip_t} "
                    f"ProgRes stages ({prog_stages_3d!r}): synthetic T=16 synthesis & per-rank real/synth draws "
                    "are K=1-only and would drop K>1 supervision or desync DDP ranks."
                )
            from second_opt.vos.synthetic_t16 import (
                SyntheticT16BatchAdapter,
                validate_mxfp8_t16_geometry,
            )

            n_pref = int(getattr(model_cfg, "delta_num_anchors", 4)) + int(getattr(model_cfg, "num_registers", 4))
            for st_idx_v, (st_hw, st_t, _) in enumerate(prog_stages_3d):
                if st_t > clip_t:
                    validate_mxfp8_t16_geometry(
                        int(prog_stage_mbs[st_idx_v]),
                        int(st_hw),
                        int(st_t),
                        patch_size=int(getattr(model_cfg, "patch_size", 16)),
                        n_prefix=n_pref,
                        fp8_enabled=fp8_enabled,
                    )
            if (not args.synthetic_smoke) and t16_manifest_arg and t16_real_mix_prob > 0.0:
                t16_path = Path(t16_manifest_arg).expanduser()
                if t16_path.is_file():
                    t16_ds_kw: dict[str, Any] = {"verify_sha256": False, "cache_root": args.cache_root}
                    if need_siblings_ds and "load_siblings" in inspect.signature(VOSMemmapDataset.__init__).parameters:
                        t16_ds_kw["load_siblings"] = True
                    t16_ds = VOSMemmapDataset(t16_path, **t16_ds_kw)
                    t16_ds_weights = resolve_dataset_sampling_weights(
                        args.dataset_weights, dataset_counts=t16_ds.dataset_counts()
                    )
                    t16_loader_sig = inspect.signature(DistributedVOSLoader.__init__).parameters
                    t16_loader_kw: dict[str, Any] = {
                        "rank": ctx.rank,
                        "world_size": ctx.world_size,
                        "seed": int(args.seed) + 77,
                        "shuffle": True,
                        "dataset_sampling_weights": t16_ds_weights,
                        "num_threads": int(args.num_loader_threads),
                    }
                    if worker_cpus is not None and "worker_cpus" in t16_loader_sig:
                        t16_loader_kw["worker_cpus"] = worker_cpus
                    if multi_obj_k > 1 and "multi_obj_k" in t16_loader_sig:
                        t16_loader_kw["multi_obj_k"] = multi_obj_k
                    t16_loader = DistributedVOSLoader(
                        t16_ds,
                        args.micro_batch_size,
                        **t16_loader_kw,
                    )
                    t16_pf_sig = inspect.signature(AsyncVOSBatchPrefetcher.__init__).parameters
                    t16_pf_kw = _build_t16_prefetcher_kwargs(
                        args,
                        t16_pf_sig=t16_pf_sig,
                        input_dtype=input_dtype,
                        t16_occ_aug_prob=t16_occ_aug_prob,
                        worker_cpus=worker_cpus,
                        use_distractor_loss=use_distractor_loss,
                        b1_paste_to_distractor_eff=b1_paste_to_distractor_eff,
                        b1_skip_datasets_tuple=b1_skip_datasets_tuple,
                        base_b1_longstride=base_b1_longstride,
                        base_b1_occ=base_b1_occ,
                        base_b1_dist_paste=base_b1_dist_paste,
                        base_b1_mo_paste=base_b1_mo_paste,
                        base_zoom_out_mean_pad=base_zoom_out_mean_pad,
                        base_scale_jitter_range=base_scale_jitter_range,
                        temporal_stride_mode_arg=temporal_stride_mode_arg,
                        gpu_aug_backend_eff=gpu_aug_backend_eff,
                        multi_obj_k=multi_obj_k,
                        target_hw=prog_stages_3d[0][0] if prog_stages_3d[0][0] != clip_h else None,
                    )
                    if "target_batch_size" in t16_pf_sig:
                        t16_pf_kw["target_batch_size"] = int(prog_stage_mbs[0])
                    if "max_batch_size" in t16_pf_sig:
                        t16_pf_kw["max_batch_size"] = int(max_stage_mbs)
                    real_t16_prefetcher = AsyncVOSBatchPrefetcher(t16_loader, ctx.device, **t16_pf_kw)
                    if ctx.is_main:
                        print(
                            f"[init] Gen 7/7B Stage-4 Real+Synth T=16 ready: real={t16_path.name} "
                            f"({len(t16_ds)} clips, weights={args.dataset_weights}, mix={t16_real_mix_prob:.2f}) "
                            f"+ synth={synth_t16_mode} (clean_long<=0.15, t8_interleave={float(getattr(args, 't16_t8_interleave_prob', 0.0) or 0.0):.2f})",
                            flush=True,
                        )
            t16_adapter = SyntheticT16BatchAdapter(
                config=synth_t16_mode,
                real_t16_prefetcher=real_t16_prefetcher,
                real_t16_mix_prob=t16_real_mix_prob,
                use_second_batch=False,
                seed=int(args.seed),
                rank=ctx.rank,
                enforce_clean_long_cap=True,
            )
        # [CARBON-GB-P1-5] Re-apply Stage-0 guards after secondary prefetchers are constructed so
        # mono_t16_to_t8_prefetcher and real_t16_prefetcher also receive Stage-0 256^2 aug/size/mbs guards.
        if mono_t16_to_t8_prefetcher is not None or real_t16_prefetcher is not None:
            _apply_stage_aug_guards(prog_stages_3d[0][0], prog_stages_3d[0][1], prog_stage_mbs[0])
        t16_t8_interleave_prob = max(0.0, min(1.0, float(getattr(args, "t16_t8_interleave_prob", 0.0) or 0.0)))
        # Strictly identical seed across all 8 DDP ranks so every rank draws T=8 vs T=16 in lockstep!
        t16_interleave_gen = torch.Generator(device="cpu").manual_seed(int(args.seed) + 51407)

        zclip: GPUZClip | FusedGPUZClip | None
        zclip_pass1_fused = False
        zclip_accepts_hook_state = False
        if bool(getattr(args, "zclip", False)):
            if bool(getattr(args, "fused_zclip", True)) and ctx.device.type == "cuda":
                zclip = FusedGPUZClip(
                    ctx.device,
                    zmax=float(getattr(args, "zclip_zmax", 2.5)),
                    alpha=float(getattr(args, "zclip_alpha", 0.97)),
                    max_norm=float(getattr(args, "zclip_max_norm", 5.0)),
                    apply_scale=False,
                    guard_nonfinite=True,
                )
                zclip_pass1_fused = bool(attach_clip_scale_to_optimizer(optimizer, zclip))
                if ddp_hook_state is not None:
                    ddp_hook_state.zclip = zclip
                zclip_accepts_hook_state = "hook_state" in inspect.signature(zclip.clip).parameters
            else:
                zclip = GPUZClip(
                    ctx.device,
                    zmax=float(getattr(args, "zclip_zmax", 2.5)),
                    alpha=float(getattr(args, "zclip_alpha", 0.97)),
                    max_norm=float(getattr(args, "zclip_max_norm", 5.0)),
                )
        else:
            zclip = None

        clips_per_step = int(args.micro_batch_size) * int(args.grad_accum) * ctx.world_size
        frames_per_step = clips_per_step * clip_t
        est_fwd_flops_per_clip = float(raw_model.estimate_fwd_flops(clip_t, clip_h, clip_w))
        flops_per_step_per_gpu = (
            3.0 * est_fwd_flops_per_clip * int(args.micro_batch_size) * int(args.grad_accum)
        )

        def _append_jsonl(record: dict[str, Any]) -> None:
            if ctx.is_main:
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(record) + "\n")

        if ctx.is_main:
            aux_group_info = [
                f"{g.get('group_name', 'aux')}(n={len(g['params'])},lr={g['lr']:.2e},wd={g['weight_decay']:g})"
                for g in optimizer.param_groups
            ]
            print(
                f"[init] run={args.run_name} preset={args.model_preset} ({model_cfg.family}) "
                f"params={total_params/1e6:.2f}M (2D-opt={matrix_param_count/1e6:.2f}M, "
                f"{100.0*matrix_param_count/max(1,total_params):.1f}%, {len(partition.matrix_params)} mats, "
                f"sharding c={cubic_imbal:.2f}x n={numel_imbal:.2f}x) "
                f"opt={args.optimizer} clip={clip_t}x{clip_h}x{clip_w} "
                f"bs_global={clips_per_step} ({frames_per_step} fr/st) "
                f"dataset={dataset_version} ({train_clips_count} train / {val_clips_count} val)",
                flush=True,
            )
            print(f"[init] param_groups: {', '.join(aux_group_info)}", flush=True)
            if has_dynamic_mbs or has_dynamic_lr_mults:
                print(
                    f"[init] dynamic ProgRes: stages={prog_stages_3d} base_mbs={args.micro_batch_size} "
                    f"stage_mbs={prog_stage_mbs} stage_lr_mults={prog_stage_lr_mults}",
                    flush=True,
                )

        def _invalidate_all_eval_caches() -> None:
            invalidate_eval_filter_cache(raw_model)
            try:
                from second_opt.vos.hyena_nd import invalidate_eval_filter_cache as _hyena_inv

                _hyena_inv(raw_model)
            except Exception:
                pass

        def _drain_deferred_trunk(*, zero_matrix_grads: bool = True) -> None:
            nonlocal trunk_opt_pending
            if trunk_opt_pending and optimizer is not None and hasattr(optimizer, "wait_trunk_ready"):
                optimizer.wait_trunk_ready(zero_matrix_grads=zero_matrix_grads)  # type: ignore[attr-defined]
                trunk_opt_pending = False

        # Validation helper (strictly excluded from cum_train_wall_s)
        def _run_full_eval(
            eval_step: int,
            clips_seen: int,
            wall_s: float,
            *,
            frames_seen: int | None = None,
            loader: FixedVOSValidationLoader | SyntheticVOSValLoader | None = None,
            ds_names: list[str] | None = None,
            event_name: str = "eval",
            tag: str = "eval",
            clear_cache_after: bool = False,
        ) -> dict[str, Any]:
            _drain_deferred_trunk(zero_matrix_grads=False)
            _clear_vos_q4_caches_safe(criterion)
            eval_loader = val_loader if loader is None else loader
            eval_ds_names = val_dataset_names if ds_names is None else ds_names
            if ctx.device.type == "cuda":
                torch.cuda.synchronize()
            t_eval0 = time.perf_counter()
            _invalidate_all_eval_caches()
            occ_gate_th = float(getattr(args, "occ_gate_threshold", 0.0))
            val_crit = base_criterion
            has_ema_shadows = bool(ema is not None and eval_step > 0)
            raw_tta_hflip = bool(eval_tta_hflip and (not eval_tta_hflip_best_only or not has_ema_shadows))
            raw_eval_v3 = bool(eval_v3 and not has_ema_shadows)
            raw_ms640 = bool(eval_multiscale_640 and not has_ema_shadows)
            raw_metrics = evaluate_vos_validation(
                model,
                eval_loader,
                val_crit,
                ctx,
                amp_dtype,
                dataset_names=eval_ds_names,
                occ_gate_threshold=occ_gate_th,
                occ_gate_sweep=occ_gate_sweep,
                occ_joint_gamma_sweep=occ_joint_gamma_sweep,
                eval_viterbi=eval_viterbi,
                eval_hmm_bayes=eval_hmm_bayes,
                hmm_bayes_stay=hmm_bayes_stay,
                hmm_bayes_stay_vis=hmm_bayes_stay_vis,
                hmm_bayes_stay_abs=hmm_bayes_stay_abs,
                hmm_bayes_tau_vis=hmm_bayes_tau_vis,
                hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
                eval_sam2long=eval_sam2long,
                eval_roi_zoom=eval_roi_zoom,
                roi_zoom_mode=roi_zoom_mode,
                roi_zoom_area_thresh=roi_zoom_area_thresh,
                eval_composed_s2l_rz=eval_composed_s2l_rz,
                composed_rz_area_thresh=composed_rz_area_thresh,
                composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                composed_s2l_min_area=composed_s2l_min_area,
                eval_tta_hflip=raw_tta_hflip,
                eval_tta_hflip_mode=eval_tta_hflip_mode,
                eval_v3=raw_eval_v3,
                eval_tta_fusion=eval_tta_fusion,
                eval_tta_clamp=eval_tta_clamp,
                eval_tta_conf_beta=eval_tta_conf_beta,
                eval_tta_batch_2x=eval_tta_batch_2x,
                eval_tta_max_batch=eval_tta_max_batch,
                eval_roi_guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                eval_multiscale_640=raw_ms640,
                eval_ms640_weight=eval_ms640_weight,
                eval_ms640_max_batch=eval_ms640_max_batch,
                eval_slim_best=False,
            )
            entry: dict[str, Any] = {
                "event": event_name,
                "step": eval_step,
                "clips_seen": clips_seen,
                "frames_seen": int(frames_seen) if frames_seen is not None else clips_seen * clip_t,
                "wall_clock_s": round(wall_s, 4),
                "raw": raw_metrics,
                "val_jf": raw_metrics["J_and_F"],
                "val_j": raw_metrics["J"],
                "val_f": raw_metrics["F"],
                "val_loss": raw_metrics["val_loss"],
                "val_occ_acc": raw_metrics["occ_acc"],
            }
            if has_ema_shadows:
                assert ema is not None
                ema_by_decay: dict[str, dict[str, Any]] = {}
                swa_by_key: dict[str, dict[str, Any]] = {}
                best_jf = -1.0
                best_decay: float | str | None = None
                best_metrics: dict[str, Any] | None = None
                best_swa_jf = -1.0
                best_swa_key: str | None = None
                eval_keys = list(getattr(ema, "eval_keys", ema.decays))
                swap_sig = inspect.signature(ema.swap_in).parameters
                swap_has_inv = "invalidate_cache_fn" in swap_sig
                shadow_s2l = bool(eval_sam2long and not eval_sam2long_best_only)
                shadow_rz = bool(eval_roi_zoom and not eval_sam2long_best_only)
                shadow_comp = bool(eval_composed_s2l_rz and not eval_sam2long_best_only)
                shadow_tta = bool(eval_tta_hflip and not eval_tta_hflip_best_only)
                for d in eval_keys:
                    k_str = f"{d:g}" if isinstance(d, float) else str(d)
                    swap_cm = (
                        ema.swap_in(d, invalidate_cache_fn=_invalidate_all_eval_caches)
                        if swap_has_inv
                        else ema.swap_in(d)
                    )
                    with swap_cm:
                        if not swap_has_inv:
                            _invalidate_all_eval_caches()
                        em = evaluate_vos_validation(
                            model,
                            eval_loader,
                            val_crit,
                            ctx,
                            amp_dtype,
                            dataset_names=eval_ds_names,
                            occ_gate_threshold=occ_gate_th,
                            occ_gate_sweep=occ_gate_sweep,
                            occ_joint_gamma_sweep=occ_joint_gamma_sweep,
                            eval_viterbi=eval_viterbi,
                            eval_hmm_bayes=eval_hmm_bayes,
                            hmm_bayes_stay=hmm_bayes_stay,
                            hmm_bayes_stay_vis=hmm_bayes_stay_vis,
                            hmm_bayes_stay_abs=hmm_bayes_stay_abs,
                            hmm_bayes_tau_vis=hmm_bayes_tau_vis,
                            hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
                            eval_sam2long=shadow_s2l,
                            eval_roi_zoom=shadow_rz,
                            roi_zoom_mode=roi_zoom_mode,
                            roi_zoom_area_thresh=roi_zoom_area_thresh,
                            eval_composed_s2l_rz=shadow_comp,
                            composed_rz_area_thresh=composed_rz_area_thresh,
                            composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                            composed_s2l_min_area=composed_s2l_min_area,
                            eval_tta_hflip=shadow_tta,
                            eval_tta_hflip_mode=eval_tta_hflip_mode,
                        )
                    if not swap_has_inv:
                        _invalidate_all_eval_caches()
                    ema_by_decay[k_str] = em
                    if isinstance(d, str) and d.startswith("swa"):
                        swa_by_key[k_str] = em
                        if float(em["J_and_F"]) > best_swa_jf:
                            best_swa_jf = float(em["J_and_F"])
                            best_swa_key = k_str
                    if float(em["J_and_F"]) > best_jf:
                        best_jf = float(em["J_and_F"])
                        best_decay = d
                        best_metrics = em
                assert best_metrics is not None and best_decay is not None
                # Gen 6E/8/8B/9: run 2-pass SAM2Long / ROI-Zoom / Composed / H-Flip TTA / Eval-v3 / MS-640 strictly on #1 BestEMA/SWA!
                need_best_repass = bool(
                    ((eval_sam2long or eval_roi_zoom or eval_composed_s2l_rz) and eval_sam2long_best_only)
                    or (eval_tta_hflip and eval_tta_hflip_best_only)
                    or eval_v3
                    or eval_multiscale_640
                )
                if need_best_repass:
                    best_k_str = f"{best_decay:g}" if isinstance(best_decay, float) else str(best_decay)
                    swap_best = (
                        ema.swap_in(best_decay, invalidate_cache_fn=_invalidate_all_eval_caches)
                        if swap_has_inv
                        else ema.swap_in(best_decay)
                    )
                    with swap_best:
                        if not swap_has_inv:
                            _invalidate_all_eval_caches()
                        best_metrics = evaluate_vos_validation(
                            model,
                            eval_loader,
                            val_crit,
                            ctx,
                            amp_dtype,
                            dataset_names=eval_ds_names,
                            occ_gate_threshold=occ_gate_th,
                            occ_gate_sweep=occ_gate_sweep,
                            occ_joint_gamma_sweep=occ_joint_gamma_sweep,
                            eval_viterbi=eval_viterbi,
                            eval_hmm_bayes=eval_hmm_bayes,
                            hmm_bayes_stay=hmm_bayes_stay,
                            hmm_bayes_stay_vis=hmm_bayes_stay_vis,
                            hmm_bayes_stay_abs=hmm_bayes_stay_abs,
                            hmm_bayes_tau_vis=hmm_bayes_tau_vis,
                            hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
                            eval_sam2long=eval_sam2long,
                            eval_roi_zoom=eval_roi_zoom,
                            roi_zoom_mode=roi_zoom_mode,
                            roi_zoom_area_thresh=roi_zoom_area_thresh,
                            eval_composed_s2l_rz=eval_composed_s2l_rz,
                            composed_rz_area_thresh=composed_rz_area_thresh,
                            composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                            composed_s2l_min_area=composed_s2l_min_area,
                            eval_tta_hflip=eval_tta_hflip,
                            eval_tta_hflip_mode=eval_tta_hflip_mode,
                            eval_v3=eval_v3,
                            eval_tta_fusion=eval_tta_fusion,
                            eval_tta_clamp=eval_tta_clamp,
                            eval_tta_conf_beta=eval_tta_conf_beta,
                            eval_tta_batch_2x=eval_tta_batch_2x,
                            eval_tta_max_batch=eval_tta_max_batch,
                            eval_roi_guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                            eval_multiscale_640=eval_multiscale_640,
                            eval_ms640_weight=eval_ms640_weight,
                            eval_ms640_max_batch=eval_ms640_max_batch,
                            eval_slim_best=eval_slim_best,
                        )
                    if not swap_has_inv:
                        _invalidate_all_eval_caches()
                    ema_by_decay[best_k_str] = best_metrics
                    if isinstance(best_decay, str) and best_decay.startswith("swa"):
                        swa_by_key[best_k_str] = best_metrics
                entry["ema"] = best_metrics
                entry["ema_val_jf"] = best_metrics["J_and_F"]
                entry["ema_val_j"] = best_metrics["J"]
                entry["ema_val_f"] = best_metrics["F"]
                entry["ema_val_loss"] = best_metrics["val_loss"]
                entry["best_ema_decay"] = best_decay
                entry["ema_val_by_decay"] = ema_by_decay
                if swa_by_key:
                    best_swa_frac, best_swa_tail_frac = _swa_key_to_frac(
                        best_swa_key, getattr(ema, "swa_start_fracs", None)
                    )
                    entry["swa_val_by_key"] = swa_by_key
                    entry["best_swa_jf"] = best_swa_jf
                    entry["best_swa_key"] = best_swa_key
                    entry["best_swa_frac"] = best_swa_frac
                    if best_swa_tail_frac is not None:
                        entry["best_swa_tail_frac"] = best_swa_tail_frac

                # Gen 10A (`#888` §1.4): Zero-disk in-eval co-basin PowerEMA+SWA soup & EDM2 synthesis
                # Strictly logged under separate `shadow_soup_*` keys (zero mutation of legacy EMA keys!)
                if bool(getattr(args, "in_eval_shadow_soup", False)):
                    power_keys_eval = sorted(
                        [k for k in eval_keys if isinstance(k, (int, float))],
                        key=lambda x: float(x),
                    )
                    best_power_key: float | None = None
                    best_power_jf_val = -1.0
                    for pk in power_keys_eval:
                        pk_s = f"{float(pk):g}"
                        if pk_s in ema_by_decay and float(ema_by_decay[pk_s]["J_and_F"]) > best_power_jf_val:
                            best_power_jf_val = float(ema_by_decay[pk_s]["J_and_F"])
                            best_power_key = float(pk)
                    soup_recipes: list[tuple[str, list[tuple[float | str, float]]]] = []
                    if best_power_key is not None and best_swa_key is not None:
                        soup_recipes.append(
                            ("soup_power_swa_50_50", [(best_power_key, 0.5), (best_swa_key, 0.5)])
                        )
                    if len(power_keys_eval) >= 2:
                        soup_recipes.append(
                            ("edm2_interp_55_45", [(float(power_keys_eval[0]), 0.55), (float(power_keys_eval[1]), 0.45)])
                        )
                        soup_recipes.append(
                            ("edm2_sharpened_125_m25", [(float(power_keys_eval[0]), 1.25), (float(power_keys_eval[-1]), -0.25)])
                        )
                    if soup_recipes:
                        soup_by_name: dict[str, dict[str, Any]] = {}
                        best_soup_name: str | None = None
                        best_soup_jf = -1.0
                        best_soup_metrics: dict[str, Any] | None = None
                        best_soup_recipe: list[tuple[float | str, float]] | None = None
                        for s_name, s_weights in soup_recipes:
                            with _swap_in_ema_linear_combination(
                                ema, s_weights, invalidate_cache_fn=_invalidate_all_eval_caches
                            ):
                                sm = evaluate_vos_validation(
                                    model,
                                    eval_loader,
                                    val_crit,
                                    ctx,
                                    amp_dtype,
                                    dataset_names=eval_ds_names,
                                    occ_gate_threshold=occ_gate_th,
                                    occ_gate_sweep=occ_gate_sweep,
                                    occ_joint_gamma_sweep=occ_joint_gamma_sweep,
                                    eval_viterbi=eval_viterbi,
                                    eval_hmm_bayes=eval_hmm_bayes,
                                    hmm_bayes_stay=hmm_bayes_stay,
                                    hmm_bayes_stay_vis=hmm_bayes_stay_vis,
                                    hmm_bayes_stay_abs=hmm_bayes_stay_abs,
                                    hmm_bayes_tau_vis=hmm_bayes_tau_vis,
                                    hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
                                    eval_sam2long=shadow_s2l,
                                    eval_roi_zoom=shadow_rz,
                                    roi_zoom_mode=roi_zoom_mode,
                                    roi_zoom_area_thresh=roi_zoom_area_thresh,
                                    eval_composed_s2l_rz=shadow_comp,
                                    composed_rz_area_thresh=composed_rz_area_thresh,
                                    composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                                    composed_s2l_min_area=composed_s2l_min_area,
                                    eval_tta_hflip=shadow_tta,
                                    eval_tta_hflip_mode=eval_tta_hflip_mode,
                                )
                            soup_by_name[s_name] = sm
                            if float(sm["J_and_F"]) > best_soup_jf:
                                best_soup_jf = float(sm["J_and_F"])
                                best_soup_name = s_name
                                best_soup_metrics = sm
                                best_soup_recipe = s_weights
                        if need_best_repass and best_soup_recipe is not None and best_soup_name is not None and best_soup_jf > best_jf:
                            with _swap_in_ema_linear_combination(
                                ema, best_soup_recipe, invalidate_cache_fn=_invalidate_all_eval_caches
                            ):
                                best_soup_metrics = evaluate_vos_validation(
                                    model,
                                    eval_loader,
                                    val_crit,
                                    ctx,
                                    amp_dtype,
                                    dataset_names=eval_ds_names,
                                    occ_gate_threshold=occ_gate_th,
                                    occ_gate_sweep=occ_gate_sweep,
                                    occ_joint_gamma_sweep=occ_joint_gamma_sweep,
                                    eval_viterbi=eval_viterbi,
                                    eval_hmm_bayes=eval_hmm_bayes,
                                    hmm_bayes_stay=hmm_bayes_stay,
                                    hmm_bayes_stay_vis=hmm_bayes_stay_vis,
                                    hmm_bayes_stay_abs=hmm_bayes_stay_abs,
                                    hmm_bayes_tau_vis=hmm_bayes_tau_vis,
                                    hmm_bayes_gamma_sweep=hmm_bayes_gamma_sweep,
                                    eval_sam2long=eval_sam2long,
                                    eval_roi_zoom=eval_roi_zoom,
                                    roi_zoom_mode=roi_zoom_mode,
                                    roi_zoom_area_thresh=roi_zoom_area_thresh,
                                    eval_composed_s2l_rz=eval_composed_s2l_rz,
                                    composed_rz_area_thresh=composed_rz_area_thresh,
                                    composed_rz_ultra_thresh=composed_rz_ultra_thresh,
                                    composed_s2l_min_area=composed_s2l_min_area,
                                    eval_tta_hflip=eval_tta_hflip,
                                    eval_tta_hflip_mode=eval_tta_hflip_mode,
                                    eval_v3=eval_v3,
                                    eval_tta_fusion=eval_tta_fusion,
                                    eval_tta_clamp=eval_tta_clamp,
                                    eval_tta_conf_beta=eval_tta_conf_beta,
                                    eval_tta_batch_2x=eval_tta_batch_2x,
                                    eval_tta_max_batch=eval_tta_max_batch,
                                    eval_roi_guard4_iou_thresh=eval_roi_guard4_iou_thresh,
                                    eval_multiscale_640=eval_multiscale_640,
                                    eval_ms640_weight=eval_ms640_weight,
                                    eval_ms640_max_batch=eval_ms640_max_batch,
                                    eval_slim_best=eval_slim_best,
                                )
                            soup_by_name[best_soup_name] = best_soup_metrics
                        if best_soup_name is not None and best_soup_metrics is not None:
                            entry["shadow_soup_by_name"] = soup_by_name
                            entry["shadow_soup_best_name"] = best_soup_name
                            entry["shadow_soup_best_jf"] = float(best_soup_metrics["J_and_F"])
                            entry["shadow_soup_best_metrics"] = best_soup_metrics
                            if best_soup_recipe is not None:
                                entry["shadow_soup_best_recipe"] = [
                                    [k, float(w)] for k, w in best_soup_recipe
                                ]

            if clear_cache_after and hasattr(eval_loader, "clear_cache"):
                eval_loader.clear_cache()

            if ctx.device.type == "cuda":
                torch.cuda.synchronize()
            val_wall_s = round(time.perf_counter() - t_eval0, 3)
            entry["val_wall_s"] = val_wall_s

            _append_jsonl(entry)
            if ctx.is_main:
                ds_bits = " ".join(
                    f"{k}={raw_metrics[k]:.4f}"
                    for k in ("DAVIS17", "SA-V", "LVOS_v2")
                    if k in raw_metrics
                )
                ema_msg = ""
                if "ema_val_jf" in entry:
                    bd = entry["best_ema_decay"]
                    bd_s = f"{bd:g}" if isinstance(bd, float) else str(bd)
                    ema_msg = (
                        f" | ema_J&F={entry['ema_val_jf']:.4f} "
                        f"(J={entry['ema_val_j']:.4f} F={entry['ema_val_f']:.4f} d={bd_s})"
                    )
                print(
                    f"[{tag}] step={eval_step} clips={clips_seen:,} wall_s={wall_s:.1f} "
                    f"val_wall={val_wall_s:.2f}s "
                    f"raw_J&F={raw_metrics['J_and_F']:.4f} "
                    f"(J={raw_metrics['J']:.4f} F={raw_metrics['F']:.4f} "
                    f"loss={raw_metrics['val_loss']:.4f} occ={raw_metrics['occ_acc']:.3f}"
                    f"{(' ' + ds_bits) if ds_bits else ''})"
                    f"{ema_msg}",
                    flush=True,
                )
            return entry

        val_history: list[dict[str, Any]] = []
        last_eval_entry: dict[str, Any] | None = None
        if not args.skip_init_eval:
            last_eval_entry = _run_full_eval(0, 0, 0.0)
            val_history.append({k: v for k, v in last_eval_entry.items() if k != "event"})

        timing_stats = RunningStats()
        calibrate_budget_s = float(args.calibrate_steps_for_budget or 0.0)
        is_short_calib_probe = (
            calibrate_budget_s > 0.0 and bool(args.skip_final_eval) and int(args.steps) <= 30
        )
        warmup_timing = min(int(args.warmup_timing_steps), max(0, int(args.steps) // 2))
        if is_short_calib_probe and int(args.steps) >= 10:
            # SuperBkt+CG captures CUDA graphs on steps 2 & 4 with trailing sync on steps 3 & 5;
            # skip steps 1..5 in short probes (e.g. 12-step s1r384) so steady_ms is uncorrupted.
            warmup_timing = max(warmup_timing, 5)
        profile_steps: set[int] = set()
        if args.profile_allreduce_every > 0 and ctx.is_distributed:
            for s in range(args.profile_allreduce_every, args.steps + 1, args.profile_allreduce_every):
                profile_steps.add(s)

        cum_train_wall_s = 0.0
        warmup_wall_s = 0.0
        completed_steps = 0
        stopped_by_time_budget = False
        per_step_budget_poll = False
        time_budget_s = float(args.time_budget_s or 0.0)
        last_train_loss = float("nan")

        grad_clip_hits = 0
        grad_clip_total = 0
        loss_spike_count = 0
        running_loss_ema: float | None = None
        update_rms_samples: list[float] = []
        sample_matrix_param = (
            sharding.owned_params[0]
            if sharding.owned_params
            else (partition.matrix_tensors[0] if partition.matrix_tensors else None)
        )

        amp_ctx_factory = (
            (lambda: torch.amp.autocast("cuda", dtype=amp_dtype))
            if (amp_dtype is not None and ctx.device.type == "cuda")
            else contextlib.nullcontext
        )
        use_cuda = ctx.device.type == "cuda"
        has_step_async = hasattr(optimizer, "step_async")
        step_async_params = (
            inspect.signature(optimizer.step_async).parameters if has_step_async else {}
        )
        step_async_accepts_ema = "ema" in step_async_params
        step_async_accepts_defer = "defer_trunk_wait" in step_async_params
        has_set_profile_timings = hasattr(optimizer, "set_profile_timings") and callable(
            getattr(optimizer, "set_profile_timings")
        )
        okls_rf_schedule = _parse_okls_rf_anneal(str(getattr(args, "okls_rf_anneal", "") or ""))
        set_okls_rf_fn = (
            getattr(optimizer, "set_okls_refresh_freq", None)
            or getattr(optimizer, "set_refresh_freq", None)
        )
        if not callable(set_okls_rf_fn):
            set_okls_rf_fn = None
        cur_okls_rf: int | None = None
        ema_update_accepts_progress = (
            ema is not None and ("progress" in inspect.signature(ema.update).parameters)
        )
        can_overlap_ema = (
            step_async_accepts_ema
            and ema is not None
            and (bool(getattr(ema, "is_sharded", False)) or (not ctx.is_distributed))
            and ema_prox_gamma == 0.0
            and bool(getattr(ema, "is_ema_prox_safe_for_overlap", lambda g: g == 0.0)(ema_prox_gamma))
        )
        req_overlap_trunk_opt = bool(getattr(args, "overlap_trunk_opt", False))
        ddp_broadcast_bufs = isinstance(model, DDP) and bool(getattr(model, "broadcast_buffers", False))
        has_pre_trunk_hook = bool(
            (hasattr(raw_model, "set_pre_trunk_wait_fn") and callable(getattr(raw_model, "set_pre_trunk_wait_fn")))
            or hasattr(raw_model, "_pre_trunk_wait_fn")
        )

        def _set_pre_trunk_hook(fn: Callable[[], None] | None) -> None:
            if raw_model is None:
                return
            if hasattr(raw_model, "set_pre_trunk_wait_fn") and callable(raw_model.set_pre_trunk_wait_fn):
                raw_model.set_pre_trunk_wait_fn(fn)
            elif hasattr(raw_model, "_pre_trunk_wait_fn"):
                raw_model._pre_trunk_wait_fn = fn  # type: ignore[attr-defined]

        can_overlap_trunk_opt = bool(
            req_overlap_trunk_opt
            and use_cuda
            and has_step_async
            and step_async_accepts_defer
            and hasattr(optimizer, "wait_trunk_ready")
            and hasattr(optimizer, "zero_grad_aux_only")
            and has_pre_trunk_hook
            and int(args.grad_accum) == 1
            and ema_prox_gamma == 0.0
            and (not ddp_broadcast_bufs)
            and (ema is None or can_overlap_ema)
        )
        req_gate_bwd_flag = bool(getattr(args, "gate_aug_on_bwd", False))
        eff_gate_trunk_ready = bool(
            use_cuda
            and bool(getattr(args, "gate_aug_on_trunk_ready", False))
            and (not req_gate_bwd_flag)
            and prefetcher is not None
            and hasattr(prefetcher, "trigger_post_trunk_ready_aug")
            and bool(getattr(prefetcher, "_gate_aug_on_trunk_ready", False))
        )
        _trunk_ready_ring: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False) for _ in range(4)] if (use_cuda and eff_gate_trunk_ready) else []
        )
        _trunk_ev_counter = [0]
        has_launch_bg_refresh = bool(
            use_cuda and callable(getattr(optimizer, "launch_pending_bg_refresh", None))
        )
        _bg_pre_trunk_ring: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False) for _ in range(4)]
            if (has_launch_bg_refresh and not _trunk_ready_ring)
            else []
        )
        _bg_ev_counter = [0]
        _fallback_trunk_hook_handle: Any = None

        def _trigger_a2_v2_trunk_ready() -> torch.cuda.Event | None:
            if (
                eff_gate_trunk_ready
                and raw_model is not None
                and raw_model.training
                and _trunk_ready_ring
                and prefetcher is not None
            ):
                ev_tr = _trunk_ready_ring[_trunk_ev_counter[0] & 3]
                _trunk_ev_counter[0] += 1
                ev_tr.record()
                prefetcher.set_trunk_ready_event(ev_tr)  # type: ignore[union-attr]
                prefetcher.trigger_post_trunk_ready_aug()  # type: ignore[union-attr]
                return ev_tr
            return None

        def _trigger_g9_s3c_bg_refresh(ev_tr: torch.cuda.Event | None) -> None:
            if has_launch_bg_refresh and raw_model is not None and raw_model.training:
                ev_bg_after = ev_tr
                if ev_bg_after is None and _bg_pre_trunk_ring:
                    ev_bg_after = _bg_pre_trunk_ring[_bg_ev_counter[0] & 3]
                    _bg_ev_counter[0] += 1
                    ev_bg_after.record()
                optimizer.launch_pending_bg_refresh(after_event=ev_bg_after)  # type: ignore[union-attr]

        def _on_pre_trunk() -> None:
            if can_overlap_trunk_opt:
                _drain_deferred_trunk(zero_matrix_grads=True)
            ev_tr = _trigger_a2_v2_trunk_ready()
            # Gen 10A G9-S3c (`#895` §1.5): Launch pending BG Cholesky refresh strictly AFTER deferred drain!
            _trigger_g9_s3c_bg_refresh(ev_tr)

        if can_overlap_trunk_opt or (eff_gate_trunk_ready and has_pre_trunk_hook) or (has_launch_bg_refresh and has_pre_trunk_hook):
            _set_pre_trunk_hook(_on_pre_trunk)
            if ctx.is_main and can_overlap_trunk_opt:
                print(
                    f"[init] W3-4 stem-opt overlap enabled (--overlap-trunk-opt, defer_trunk_wait=True"
                    f"{', A2-v2 ev_trunk_ready aug gate=True' if eff_gate_trunk_ready else ''}"
                    f"{', G9-S3c BG refresh=True' if has_launch_bg_refresh else ''})",
                    flush=True,
                )
            elif ctx.is_main and (eff_gate_trunk_ready or has_launch_bg_refresh):
                print(
                    f"[init] Pre-trunk hook enabled (A2-v2={eff_gate_trunk_ready}, G9-S3c BG refresh={has_launch_bg_refresh})",
                    flush=True,
                )
        else:
            if req_overlap_trunk_opt and ctx.is_main:
                print(
                    f"[init] W3-4 stem-opt overlap requested but inactive "
                    f"(cuda={use_cuda}, defer_api={step_async_accepts_defer}, "
                    f"wait_api={hasattr(optimizer, 'wait_trunk_ready')}, "
                    f"hook_api={has_pre_trunk_hook}, "
                    f"grad_accum={args.grad_accum}, ema_prox={ema_prox_gamma}, can_ema={can_overlap_ema})",
                    flush=True,
                )
            if eff_gate_trunk_ready or has_launch_bg_refresh:
                blocks_attr = getattr(raw_model, "blocks", None)
                if isinstance(blocks_attr, (nn.ModuleList, list, tuple)) and len(blocks_attr) > 0:
                    _fallback_trunk_hook_handle = blocks_attr[0].register_forward_pre_hook(
                        lambda _mod, _inp: _trigger_g9_s3c_bg_refresh(_trigger_a2_v2_trunk_ready())
                    )
                    if ctx.is_main:
                        print(
                            f"[init] Pre-trunk blocks[0] hook enabled (A2-v2={eff_gate_trunk_ready}, G9-S3c={has_launch_bg_refresh})",
                            flush=True,
                        )
                else:
                    eff_gate_trunk_ready = False
                    if prefetcher is not None:
                        setattr(prefetcher, "_gate_aug_on_trunk_ready", False)
                        setattr(prefetcher, "_use_gated_aug", bool(getattr(prefetcher, "_gate_aug_on_bwd", False)))
        sprint_cd_frac = float(getattr(args, "sprint_dense_cooldown_frac", 0.20) or 0.0) if has_sprint_vos else 0.0
        self_calib_budget_s = float(getattr(args, "self_calibrate_budget", 0.0) or 0.0)
        # Gen 9 (`#808` §4.3) + Gen 12 (`#1178` §2.1): BF16 CD slowdown (GMoE experts already BF16 -> 1.14x vs 1.24x)
        eff_bf16_cd_slowdown = (1.14 if has_gmoe else 1.24) if nvfp4_enabled else (1.12 if fp8_enabled else 1.0)
        self_calib = (
            SelfCalibratingStepBudget(
                target_budget_s=max(10.0, self_calib_budget_s - 2.0),
                stages=prog_stages_3d,
                stage_mbs=prog_stage_mbs,
                base_mbs=int(args.micro_batch_size),
                fp8_cooldown_frac=fp8_cooldown_frac if fp8_enabled else 0.0,
                bf16_cooldown_slowdown=eff_bf16_cd_slowdown,
                sprint_dense_cooldown_frac=sprint_cd_frac,
                is_asym_kv=bool(getattr(model_cfg, "asym_kv_pool", False)),
                is_sprint=has_sprint_vos,
                t16_t8_interleave_prob=t16_t8_interleave_prob,
            )
            if self_calib_budget_s > 0.0
            else None
        )
        jit_tracker = (
            self_calib
            if self_calib is not None
            else SelfCalibratingStepBudget(
                target_budget_s=max(10.0, float(args.time_budget_s or 600.0)),
                stages=prog_stages_3d,
                stage_mbs=prog_stage_mbs,
                base_mbs=int(args.micro_batch_size),
                fp8_cooldown_frac=fp8_cooldown_frac if fp8_enabled else 0.0,
                bf16_cooldown_slowdown=eff_bf16_cd_slowdown,
                sprint_dense_cooldown_frac=sprint_cd_frac,
                is_asym_kv=bool(getattr(model_cfg, "asym_kv_pool", False)),
                is_sprint=has_sprint_vos,
                t16_t8_interleave_prob=t16_t8_interleave_prob,
            )
        )
        # F6c (`#698`) + Gen 9B A4 (`#866`/`#870`): pending_max=50 on >=100s runs!
        pending_max = 50 if (time_budget_s >= 100.0 or self_calib_budget_s >= 100.0) else 10
        launch_depth_cap = max(0, int(getattr(args, "launch_depth_cap", 0)))
        _step_done_ring: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False) for _ in range(max(2, launch_depth_cap + 1))]
            if (use_cuda and launch_depth_cap > 0)
            else []
        )
        _bwd_done_ring: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False) for _ in range(2)] if use_cuda else []
        )
        # F6a (`#698`/`#712`): pre-allocate zero-alloc CUDA event rings for ALL 6 timing phases
        # (0 cudaEventCreate/step AND exact identical sample counts -> sum_ratio in [0.996, 1.000]!)
        _ev_ring_size = pending_max + 4
        _ga_ring = max(1, int(args.grad_accum))
        _step_ev_ring: list[tuple[torch.cuda.Event, torch.cuda.Event]] = (
            [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ev_ring_size)]
            if use_cuda
            else []
        )
        _opt_ev_ring: list[tuple[torch.cuda.Event, torch.cuda.Event]] = (
            [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ev_ring_size)]
            if use_cuda
            else []
        )
        _ema_ev_ring: list[tuple[torch.cuda.Event, torch.cuda.Event]] = (
            [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ev_ring_size)]
            if use_cuda
            else []
        )
        _data_ev_ring: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = (
            [
                [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ga_ring)]
                for _ in range(_ev_ring_size)
            ]
            if use_cuda
            else []
        )
        _fwd_ev_ring: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = (
            [
                [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ga_ring)]
                for _ in range(_ev_ring_size)
            ]
            if use_cuda
            else []
        )
        _bwd_ev_ring: list[list[tuple[torch.cuda.Event, torch.cuda.Event]]] = (
            [
                [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(_ga_ring)]
                for _ in range(_ev_ring_size)
            ]
            if use_cuda
            else []
        )
        _ev_ring_idx = 0
        # ASTRA P1-2: pre-allocated per-pending-step grad_norm ring (0 allocs, 0 syncs) so
        # `FusedGPUZClip._total_norm_buf` in-place updates never overwrite earlier deferred records.
        _grad_norm_ring = torch.zeros((_ev_ring_size,), device=ctx.device, dtype=torch.float32)
        cum_clips_seen = 0
        cum_frames_seen = 0
        recent_step_ms_by_hw: dict[int, list[float]] = {}
        total_steps = int(args.steps)
        pending: list[_PendingVOSStep] = []
        last_gmoe_telemetry: dict[str, float] | None = None

        def _flush_pending(seg_elapsed_s: float) -> None:
            nonlocal cum_train_wall_s, warmup_wall_s, completed_steps, last_train_loss, cum_clips_seen, cum_frames_seen
            nonlocal grad_clip_hits, grad_clip_total, loss_spike_count, running_loss_ema, last_gmoe_telemetry

            if not pending:
                return

            loss_vec = torch.stack([p.loss_tensor.reshape(()) for p in pending])
            # Single-sync symmetric DDP finite guard (`#575` A6 + `ASTRA P1-2`): stack per-slot
            # snapshotted grad norms and check every deferred step in one batched D2H transfer!
            has_any_gn = any(p.grad_norm_tensor is not None for p in pending)
            if has_any_gn:
                gn_zero = loss_vec.new_zeros(())
                gn_vec = torch.stack(
                    [
                        (p.grad_norm_tensor.detach().to(device=loss_vec.device, dtype=torch.float32).reshape(()))
                        if p.grad_norm_tensor is not None
                        else gn_zero
                        for p in pending
                    ]
                )
                local_finite = bool((torch.isfinite(loss_vec).all() & torch.isfinite(gn_vec).all()).item())
            else:
                gn_vec = None
                local_finite = bool(torch.isfinite(loss_vec).all().item())
            if ctx.is_distributed:
                fin_flag = torch.tensor(1 if local_finite else 0, device=ctx.device, dtype=torch.int32)
                dist.all_reduce(fin_flag, op=dist.ReduceOp.MIN)
                if int(fin_flag.item()) == 0:
                    raise RuntimeError(
                        f"Symmetric DDP finite guard triggered around step {pending[-1].step} (local_finite={local_finite})"
                    )
                dist.all_reduce(loss_vec, op=dist.ReduceOp.AVG)
            elif not local_finite:
                raise RuntimeError(f"Non-finite VOS loss or grad_norm around step {pending[-1].step}")
            loss_vals = loss_vec.detach().cpu().tolist()
            gn_vals = gn_vec.detach().cpu().tolist() if gn_vec is not None else [0.0] * len(pending)

            raw_step_ms: list[float] = []
            for p in pending:
                if use_cuda and p.step_evs is not None:
                    raw_step_ms.append(float(p.step_evs[0].elapsed_time(p.step_evs[1])))
                else:
                    raw_step_ms.append(float(p.cpu_step_ms))

            raw_sum_s = sum(raw_step_ms) / 1000.0
            if len(pending) == 1:
                wall_step_ms_list = [seg_elapsed_s * 1000.0]
            elif raw_sum_s > 1e-9:
                scale_w = seg_elapsed_s / raw_sum_s
                wall_step_ms_list = [ms * scale_w for ms in raw_step_ms]
            else:
                wall_step_ms_list = [(seg_elapsed_s * 1000.0) / len(pending)] * len(pending)

            if use_cuda:
                peak_alloc_gb = torch.cuda.max_memory_allocated(ctx.device) / (1024**3)
                peak_res_gb = torch.cuda.max_memory_reserved(ctx.device) / (1024**3)
            else:
                peak_alloc_gb = 0.0
                peak_res_gb = 0.0

            for idx, p in enumerate(pending):
                step_total_ms = wall_step_ms_list[idx]
                cum_train_wall_s += step_total_ms / 1000.0
                if p.step <= warmup_timing:
                    warmup_wall_s += step_total_ms / 1000.0
                completed_steps = p.step
                recent_step_ms_by_hw.setdefault(int(p.target_hw), []).append(step_total_ms)
                jit_tracker.record_step(
                    p.step,
                    int(p.target_hw),
                    step_total_ms,
                    target_t=int(p.target_t),
                    target_mbs=int(p.target_mbs),
                    sprint_active=bool(p.sprint_active),
                )

                train_loss = float(loss_vals[idx])
                last_train_loss = train_loss
                if not math.isfinite(train_loss):
                    raise RuntimeError(f"Non-finite VOS training loss at step {p.step}: {train_loss}")

                if running_loss_ema is None:
                    running_loss_ema = train_loss
                else:
                    if p.step > 20 and train_loss > max(running_loss_ema * 1.6, running_loss_ema + 0.5):
                        loss_spike_count += 1
                    running_loss_ema = 0.95 * running_loss_ema + 0.05 * train_loss

                grad_norm = float(gn_vals[idx]) if p.grad_norm_tensor is not None else 0.0
                eff_clip_thresh = (
                    float(getattr(args, "zclip_max_norm", 5.0))
                    if zclip is not None
                    else float(args.grad_clip)
                )
                if eff_clip_thresh > 0.0:
                    grad_clip_total += 1
                    if grad_norm > eff_clip_thresh:
                        grad_clip_hits += 1

                update_rms_ratio: float | None = None
                if p.update_rms_tensor is not None:
                    val_r = float(p.update_rms_tensor.item())
                    if math.isfinite(val_r):
                        update_rms_ratio = val_r
                        update_rms_samples.append(val_r)

                if use_cuda:
                    # Measure strictly non-overlapping CUDA stream time (avoid CPU+GPU overlap double-count)
                    data_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in p.data_evs)
                    fwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in p.fwd_evs)
                    bwd_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in p.bwd_evs)
                    if p.standalone_ar_ms is not None:
                        bwd_ms += p.standalone_ar_ms
                    opt_total_ms = (
                        float(p.opt_evs[0].elapsed_time(p.opt_evs[1])) if p.opt_evs is not None else 0.0
                    )
                    ema_ms = (
                        float(p.ema_evs[0].elapsed_time(p.ema_evs[1])) if p.ema_evs is not None else 0.0
                    )
                else:
                    data_ms = p.cpu_data_ms
                    fwd_ms = p.cpu_fwd_ms
                    bwd_ms = p.cpu_bwd_ms + (p.standalone_ar_ms or 0.0)
                    opt_total_ms = p.cpu_opt_ms
                    ema_ms = p.cpu_ema_ms

                opt_ret = p.opt_resolver()
                opt_sub = {k: 0.0 for k in TIMING_KEYS}
                if isinstance(opt_ret, dict):
                    for k in TIMING_KEYS:
                        if k in opt_ret:
                            opt_sub[k] = float(opt_ret[k])
                    hf = float(opt_ret.get("hook_fwd_ms", 0.0))
                    hb = float(opt_ret.get("hook_bwd_ms", 0.0))
                    if hf == 0.0 and hb == 0.0 and "hook_ms" in opt_ret:
                        hb = float(opt_ret["hook_ms"])
                    if hf > 0.0 or hb > 0.0:
                        fwd_ms = max(0.0, fwd_ms - hf)
                        bwd_ms = max(0.0, bwd_ms - hb)
                        opt_total_ms += hf + hb
                else:
                    opt_sub["apply_ms"] = opt_total_ms

                step_s = max(step_total_ms / 1000.0, 1e-9)
                p_clips = int(p.step_clips) if int(p.step_clips) > 0 else clips_per_step
                p_frames = int(p.step_frames) if int(p.step_frames) > 0 else (p_clips * int(p.target_t))
                cum_clips_seen += p_clips
                cum_frames_seen += p_frames
                clips_per_s = p_clips / step_s
                frames_per_s = p_frames / step_s
                hw_scale_sq = (float(p.target_hw) / float(max(1, clip_h))) ** 2
                t_scale = float(p.target_t) / float(max(1, clip_t))
                mbs_scale = float(p_clips) / float(max(1, clips_per_step))
                step_flops_gpu = flops_per_step_per_gpu * mbs_scale * hw_scale_sq * t_scale
                tflops_gpu = (step_flops_gpu / step_s) / 1e12

                timing_record: dict[str, float] = {
                    "data_ms": data_ms,
                    "fwd_ms": fwd_ms,
                    "bwd_allreduce_ms": bwd_ms,
                    "opt_total_ms": opt_total_ms,
                    "t_ema_ms": ema_ms,
                    "step_total_ms": step_total_ms,
                    "clips_per_sec": clips_per_s,
                    "frames_per_sec": frames_per_s,
                    "tflops_per_gpu": tflops_gpu,
                }
                # W3-1a + Gen 9 A4: Only record CUDA-event optimizer sub-timings on profiled steps so RunningStats
                # averages genuine measurements rather than skipped non-profiled zeros.
                if p.is_profiled_opt or (not has_set_profile_timings):
                    timing_record["opt_stats_ms"] = opt_sub["stats_ms"]
                    timing_record["opt_decomp_ms"] = opt_sub["decomp_ms"]
                    timing_record["opt_apply_ms"] = opt_sub["apply_ms"]
                    timing_record["opt_sync_ms"] = opt_sub["sync_ms"]
                    timing_record["opt_aux_ms"] = opt_sub["aux_ms"]
                if p.standalone_ar_ms is not None:
                    timing_record["allreduce_standalone_ms"] = p.standalone_ar_ms

                if p.step > warmup_timing:
                    if p.is_profile_allreduce:
                        if p.standalone_ar_ms is not None:
                            timing_stats.add({"allreduce_standalone_ms": p.standalone_ar_ms})
                    else:
                        timing_stats.add(timing_record)

                gmoe_tel_rec: dict[str, float] | None = None
                if p.gmoe_telemetry is not None or p.gmoe_zloss_tensor is not None:
                    gmoe_tel_rec = dict(p.gmoe_telemetry or {})
                    if p.gmoe_zloss_tensor is not None:
                        gmoe_tel_rec["gmoe_zloss"] = float(p.gmoe_zloss_tensor.item())
                    last_gmoe_telemetry = dict(gmoe_tel_rec)

                if p.is_log_step:
                    rec: dict[str, Any] = {
                        "event": "train",
                        "step": p.step,
                        "clips_seen": cum_clips_seen,
                        "frames_seen": cum_frames_seen,
                        "wall_clock_s": round(cum_train_wall_s, 4),
                        "train_loss": train_loss,
                        "lr": p.cur_lr,
                        "grad_norm": grad_norm,
                        "clips_per_sec": clips_per_s,
                        "frames_per_sec": frames_per_s,
                        "tflops_per_gpu": tflops_gpu,
                        "peak_vram_allocated_gb": peak_alloc_gb,
                        "peak_vram_reserved_gb": peak_res_gb,
                        "timing_ms": {k: v for k, v in timing_record.items() if k.endswith("_ms")},
                    }
                    if update_rms_ratio is not None:
                        rec["update_rms_ratio"] = update_rms_ratio
                    if gmoe_tel_rec:
                        rec.update(gmoe_tel_rec)
                    _append_jsonl(rec)
                    if ctx.is_main:
                        gmoe_msg = ""
                        if gmoe_tel_rec:
                            gmoe_msg = (
                                f" gmoe(pmax={gmoe_tel_rec.get('gmoe_pmax', 0.0):.3f} "
                                f"H={gmoe_tel_rec.get('gmoe_entropy', 0.0):.3f} "
                                f"vio={gmoe_tel_rec.get('gmoe_maxvio', 0.0):.2f} "
                                f"dead={gmoe_tel_rec.get('gmoe_dead_pct', 0.0):.1f}% "
                                f"bmax={gmoe_tel_rec.get('gmoe_bmax', 0.0):.3f} "
                                f"z={gmoe_tel_rec.get('gmoe_zloss', 0.0):.4f})"
                            )
                        print(
                            f"[step {p.step:4d}/{total_steps}] loss={train_loss:.4f} "
                            f"lr={p.cur_lr:.2e} gnorm={grad_norm:.2f} "
                            f"step={step_total_ms:.1f}ms (data={data_ms:.1f} fwd={fwd_ms:.1f} "
                            f"bwd+ar={bwd_ms:.1f} opt={opt_total_ms:.1f} "
                            f"[dec={opt_sub['decomp_ms']:.1f} sync={opt_sub['sync_ms']:.1f}]) "
                            f"clips/s={clips_per_s:.1f} ({frames_per_s:.0f} fr/s, {tflops_gpu:.0f} TF/G) "
                            f"vram={peak_alloc_gb:.1f}GB wall={cum_train_wall_s:.1f}s{gmoe_msg}",
                            flush=True,
                        )
                elif p.gmoe_telemetry_only and gmoe_tel_rec:
                    _append_jsonl(
                        {
                            "event": "gmoe_telemetry",
                            "step": p.step,
                            "wall_clock_s": round(cum_train_wall_s, 4),
                            **gmoe_tel_rec,
                        }
                    )
            pending.clear()

        # Optional standalone --eval-only-checkpoint mode (0 train steps; runs primary + extra val & saves summary!)
        eval_only_ckpt = str(getattr(args, "eval_only_checkpoint", "") or "").strip()
        if eval_only_ckpt:
            ckpt_p = Path(eval_only_ckpt).expanduser()
            ckpt_obj = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            sd_load = ckpt_obj.get("ema_state_dict") or ckpt_obj.get("model_state_dict") or ckpt_obj
            unwrap_vos_model(raw_model).load_state_dict(sd_load, strict=True)
            broadcast_model_state(raw_model, src=0)
            ema = None  # Evaluate loaded weights directly via raw path (with Eval-v3 & MS-640 active!)
            last_eval_entry = _run_full_eval(
                int(ckpt_obj.get("step", 0) or 0),
                0,
                0.0,
                frames_seen=0,
                clear_cache_after=True,
            )
            val_history.append({k: v for k, v in last_eval_entry.items() if k != "event"})
            total_steps = 0

        # Monotonic stage index & pinned boundary steps (`#591` fix c + `#668` Stage-4 T=16 + `#808` Stage-4 640^2 + `#1098` dynamic mbs)
        cur_stage_idx = 0
        pinned_stage_ends: list[int] | None = None
        cur_target_hw = prog_stages_3d[0][0]
        prev_target_hw = cur_target_hw
        cur_target_t = prog_stages_3d[0][1]
        prev_target_t = cur_target_t
        cur_target_mbs = prog_stage_mbs[0]
        prev_target_mbs = cur_target_mbs
        c2_stage_idx = next(
            (i for i, (hw_i, _, _) in enumerate(prog_stages_3d) if hw_i >= clip_h),
            len(prog_stages_3d) - 1,
        )
        final_stage_start_step: int | None = None
        c3_stage_start_step: int | None = None
        dist_ramp_start_step: int | None = None
        fork_active_s_offset = 0.0
        fork_jit_s_offset = 0.0
        fork_step_r = 0

        # Gen 10B Fork-After-Rewind (`#979` item 4 + `CARBON P0-1/P1-2` + `ASTRA P1-6` + `#1016`): `--save-fork-frac` + `--resume-from-fork`
        save_fork_frac = float(getattr(args, "save_fork_frac", 0.0) or 0.0)
        fork_saved = False
        resume_fork_meta: dict[str, Any] | None = None

        def _save_fork_now(fork_step: int, fork_total: int) -> Path:
            """Collective: drain W3-4, exact-FP32 param sync, rank-0 model + per-rank opt/EMA/ZClip/RNG/S15 shards."""
            _drain_deferred_trunk(zero_matrix_grads=False)
            if use_cuda:
                torch.cuda.synchronize()
            if shard_opt and sharding is not None and hasattr(sharding, "sync_parameters"):
                try:
                    sharding.sync_parameters(comm_dtype=torch.float32)
                except TypeError:
                    sharding.sync_parameters()
            if use_cuda:
                torch.cuda.synchronize()
            fork_dir = run_dir / f"fork_step{int(fork_step)}"
            if ctx.is_main:
                fork_dir.mkdir(parents=True, exist_ok=True)
            if ctx.is_distributed:
                dist.barrier()
            active_s_cur, jit_s_cur = jit_tracker.compute_active_and_jit()
            active_s_f = float(active_s_cur) + float(fork_active_s_offset)
            jit_s_f = float(jit_s_cur) + float(fork_jit_s_offset)
            meta: dict[str, Any] = {
                "format_version": _FORK_FORMAT_VERSION,
                "fork_step": int(fork_step),
                "fork_total_steps": int(fork_total),
                "fork_progress": float(fork_step) / float(max(1, fork_total)),
                "fork_active_s": float(active_s_f),
                "fork_jit_s": float(jit_s_f),
                "fork_cum_train_wall_s": float(cum_train_wall_s),
                "fork_cum_clips_seen": int(cum_clips_seen),
                "fork_cum_frames_seen": int(cum_frames_seen),
                "pinned_stage_ends": list(pinned_stage_ends) if pinned_stage_ends is not None else None,
                "prog_stages_3d": [list(s) for s in prog_stages_3d],
                "prog_stage_mbs": list(prog_stage_mbs),
                "prog_stage_lr_mults": list(prog_stage_lr_mults),
                "final_stage_start_step": final_stage_start_step,
                "c3_stage_start_step": c3_stage_start_step,
                "dist_ramp_start_step": dist_ramp_start_step,
                "cur_okls_rf": cur_okls_rf,
                "world_size": int(ctx.world_size),
                "model_preset": args.model_preset,
                "multi_obj_k": int(multi_obj_k),
                "seed": int(args.seed),
                "lr": float(args.lr),
                "lr_schedule": str(args.lr_schedule),
                "warmup_steps": int(args.warmup_steps),
                "self_calib_check_done": (
                    [bool(self_calib.check1_done), bool(self_calib.check2_done), bool(self_calib.check3_done)]
                    if self_calib is not None
                    else None
                ),
            }
            if ctx.is_main:
                torch.save(
                    {
                        "meta": meta,
                        "model_config": _to_cpu_tree(model_cfg.to_dict()),
                        "model_state_dict": _to_cpu_tree(unwrap_vos_model(raw_model).state_dict()),
                    },
                    fork_dir / "model.pt",
                )
                with open(fork_dir / "fork_meta.json", "w") as f_meta:
                    json.dump(meta, f_meta, indent=2, default=str)
            rng_payload = _rng_fork_state(
                ctx.device,
                extra_generators={
                    "t16_interleave": t16_interleave_gen,
                    "mono_t16": mono_t16_gen,
                },
            )
            s15_payload = _s15_fork_state(raw_model)
            nvfp4_payload = _nvfp4_fork_state(raw_model)
            synth_loader_payload = (
                prefetcher.state_dict()
                if isinstance(prefetcher, SyntheticVOSPrefetcher)
                else None
            )
            t16_adapter_payload = (
                t16_adapter.state_dict()
                if (t16_adapter is not None and hasattr(t16_adapter, "state_dict"))
                else None
            )
            torch.save(
                {
                    "rank": int(ctx.rank),
                    "world_size": int(ctx.world_size),
                    "fork_step": int(fork_step),
                    "optimizer": _optimizer_fork_state(optimizer),
                    "ema": _ema_fork_state(ema),
                    "zclip": _zclip_fork_state(zclip),
                    "rng": rng_payload,
                    "s15_state": s15_payload,
                    "nvfp4_state": nvfp4_payload,
                    "synthetic_loader_state": synth_loader_payload,
                    "t16_adapter_state": t16_adapter_payload,
                },
                fork_dir / f"rank{int(ctx.rank)}.pt",
            )
            if ctx.is_distributed:
                dist.barrier()
            if ctx.is_main:
                print(
                    f"[fork] saved step={fork_step}/{fork_total} ({meta['fork_progress']:.3f}) "
                    f"active={active_s_f:.1f}s -> {fork_dir}",
                    flush=True,
                )
            return fork_dir

        step = 1
        resume_fork_path = str(getattr(args, "resume_from_fork", "") or "").strip()
        if resume_fork_path and total_steps > 0:
            fork_dir_r = _resolve_fork_dir(resume_fork_path)
            model_blob = torch.load(fork_dir_r / "model.pt", map_location="cpu", weights_only=True)
            resume_fork_meta = dict(model_blob["meta"])
            if int(resume_fork_meta.get("world_size", ctx.world_size)) != int(ctx.world_size):
                raise ValueError(
                    f"--resume-from-fork world_size mismatch: fork={resume_fork_meta.get('world_size')} "
                    f"vs current={ctx.world_size} (ZeRO-1 optimizer/EMA shards are per-rank)"
                )
            if str(resume_fork_meta.get("model_preset")) != str(args.model_preset):
                raise ValueError(
                    f"--resume-from-fork model_preset mismatch: fork={resume_fork_meta.get('model_preset')} "
                    f"vs current={args.model_preset}"
                )
            unwrap_vos_model(raw_model).load_state_dict(model_blob["model_state_dict"], strict=True)
            del model_blob
            rank_blob = torch.load(
                fork_dir_r / f"rank{int(ctx.rank)}.pt", map_location=ctx.device, weights_only=True
            )
            opt_loaded, opt_fresh = _load_optimizer_fork_state(optimizer, rank_blob.get("optimizer") or {})
            n_ema = _load_ema_fork_state(ema, rank_blob.get("ema"))
            _load_zclip_fork_state(zclip, rank_blob.get("zclip"))
            s15_restored = _load_s15_fork_state(raw_model, rank_blob.get("s15_state"))
            nvfp4_restored = _load_nvfp4_fork_state(raw_model, rank_blob.get("nvfp4_state"))
            rng_restored = False
            synth_loader_restored = False
            t16_adapter_restored = False
            if int(args.seed) == int(resume_fork_meta.get("seed", -1)):
                rng_restored = _load_rng_fork_state(
                    rank_blob.get("rng"),
                    ctx.device,
                    extra_generators={
                        "t16_interleave": t16_interleave_gen,
                        "mono_t16": mono_t16_gen,
                    },
                )
                if isinstance(prefetcher, SyntheticVOSPrefetcher):
                    synth_loader_restored = prefetcher.load_state_dict(rank_blob.get("synthetic_loader_state"))
                if t16_adapter is not None and hasattr(t16_adapter, "load_state_dict"):
                    t16_adapter_restored = bool(t16_adapter.load_state_dict(rank_blob.get("t16_adapter_state")))
            del rank_blob
            resume_fork_meta["opt_loaded"] = opt_loaded
            resume_fork_meta["opt_fresh"] = opt_fresh
            resume_fork_meta["ema_tensors_loaded"] = int(n_ema)
            resume_fork_meta["rng_restored"] = bool(rng_restored)
            resume_fork_meta["s15_restored"] = bool(s15_restored)
            resume_fork_meta["nvfp4_restored"] = bool(nvfp4_restored)
            resume_fork_meta["synthetic_loader_restored"] = bool(synth_loader_restored)
            resume_fork_meta["t16_adapter_restored"] = bool(t16_adapter_restored)

            # Continue at fork_step+1 on the SAME total_steps / cosWSD LR schedule; self-calib is frozen.
            # CARBON P1-2: advance stage, prefetcher target_hw/augs, and cur_okls_rf BEFORE warmup_prefetcher_pre_barrier!
            fork_step_r = int(resume_fork_meta["fork_step"])
            total_steps = int(resume_fork_meta["fork_total_steps"])
            step = fork_step_r + 1
            completed_steps = fork_step_r
            cum_train_wall_s = float(resume_fork_meta.get("fork_cum_train_wall_s", 0.0) or 0.0)
            fork_active_s_offset = float(resume_fork_meta.get("fork_active_s", 0.0) or 0.0)
            fork_jit_s_offset = float(resume_fork_meta.get("fork_jit_s", 0.0) or 0.0)
            saved_clips = resume_fork_meta.get("fork_cum_clips_seen")
            cum_clips_seen = int(saved_clips) if saved_clips is not None else int(fork_step_r * clips_per_step)
            saved_frames = resume_fork_meta.get("fork_cum_frames_seen")
            cum_frames_seen = int(saved_frames) if saved_frames is not None else int(fork_step_r * frames_per_step)
            pinned_stage_ends = _remap_fork_stage_ends(
                resume_fork_meta.get("pinned_stage_ends"),
                prog_stages_3d,
                fork_step_r,
                total_steps,
                saved_stages_3d=resume_fork_meta.get("prog_stages_3d"),
            )
            final_stage_start_step = resume_fork_meta.get("final_stage_start_step")
            c3_stage_start_step = resume_fork_meta.get("c3_stage_start_step")
            dist_ramp_start_step = resume_fork_meta.get("dist_ramp_start_step")
            if self_calib is not None:
                self_calib.check1_done = True
                self_calib.check2_done = True
                self_calib.check3_done = True
                self_calib.stage_end_steps = list(pinned_stage_ends)
                self_calib.final_total_steps = total_steps
            if save_fork_frac > 0.0 and save_fork_frac <= float(fork_step_r) / float(max(1, total_steps)):
                fork_saved = True  # never re-save the fork we just resumed from

            resume_progress = float(step - 1) / float(max(1, total_steps))
            while cur_stage_idx < len(prog_stages_3d) - 1:
                if pinned_stage_ends is not None:
                    if step > pinned_stage_ends[cur_stage_idx]:
                        cur_stage_idx += 1
                    else:
                        break
                elif resume_progress >= prog_stages_3d[cur_stage_idx][2]:
                    cur_stage_idx += 1
                else:
                    break
            cur_target_hw = prog_stages_3d[cur_stage_idx][0]
            prev_target_hw = cur_target_hw
            cur_target_t = prog_stages_3d[cur_stage_idx][1]
            prev_target_t = cur_target_t
            cur_target_mbs = prog_stage_mbs[cur_stage_idx]
            prev_target_mbs = cur_target_mbs
            _apply_stage_aug_guards(cur_target_hw, cur_target_t, cur_target_mbs)
            if prefetcher is not None and hasattr(prefetcher, "flush_gpu_queue"):
                prefetcher.flush_gpu_queue()
            if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "flush_gpu_queue"):
                mono_t16_to_t8_prefetcher.flush_gpu_queue()
            if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "flush_gpu_queue"):
                real_t16_prefetcher.flush_gpu_queue()

            saved_okls_rf = resume_fork_meta.get("cur_okls_rf")
            if saved_okls_rf is not None:
                cur_okls_rf = int(saved_okls_rf)
                if set_okls_rf_fn is not None:
                    set_okls_rf_fn(int(cur_okls_rf))
            elif okls_rf_schedule and set_okls_rf_fn is not None:
                cur_okls_rf = int(_scheduled_okls_rf(okls_rf_schedule, resume_progress, None))
                set_okls_rf_fn(int(cur_okls_rf))

            if use_cuda:
                torch.cuda.synchronize()
            if ctx.is_distributed:
                dist.barrier()
            if ctx.is_main:
                print(
                    f"[fork] resumed from {fork_dir_r} at step={fork_step_r + 1}/"
                    f"{total_steps} stage={cur_stage_idx} ({cur_target_hw}x{cur_target_t}) "
                    f"(opt loaded={opt_loaded}, fresh={opt_fresh}, ema_tensors={n_ema}, "
                    f"okls_rf={cur_okls_rf}, rng={rng_restored}, s15={s15_restored})",
                    flush=True,
                )

        # 4. Main Training Loop (Pre-barrier full-queue warmup + `while step <= total_steps:` + SelfCalib C1/C2/C3!)
        model.train()
        if total_steps > 0:
            warmup_prefetcher_pre_barrier(prefetcher, ctx)
            if mono_t16_to_t8_prefetcher is not None:
                mono_t16_to_t8_prefetcher.prime(2)
        # Gen 9 A1 (`#808` §2): F1c post-Step-1 `.backward()` split-core pinning supersedes pre-backward `_pin_main_thread_single_core`
        # so C++ `pt_autograd_*` threads never inherit `main`'s 1-core mask (`cpu0=main, cpu1=autograd, cpu2=prefetch`).
        f1c_pinned = False
        seg_wall_start = time.perf_counter()
        fp8_active = fp8_enabled
        sprint_active = has_sprint_vos
        fp8_cd_flush_mode = str(getattr(args, "fp8_cd_flush_okls", "auto") or "auto").strip().lower()
        # F6b (`#698`): hoist per-step hasattr checks outside the hot step loop!
        has_crit_set_aux = hasattr(criterion, "set_aux_weight")
        has_crit_set_corr = hasattr(criterion, "set_corr_aux_weight")
        has_crit_set_ohem = hasattr(criterion, "set_ohem_top_frac")
        has_crit_set_empty = hasattr(criterion, "set_empty_max_logit_weight")
        has_crit_set_dist = hasattr(criterion, "set_distractor_loss_weight")
        has_model_mask_anneal = hasattr(raw_model, "set_mask_anneal_prob")
        has_model_tf = hasattr(raw_model, "set_teacher_force_prob")
        has_pref_set_aug = prefetcher is not None and hasattr(prefetcher, "set_aug_probs")
        has_pref_bwd_gate = prefetcher is not None and hasattr(prefetcher, "trigger_post_bwd_aug")

        def _set_sprint_active_safe(active: bool) -> None:
            try:
                from second_opt.vos.sprint_vos import set_sprint_active as _ssa  # type: ignore[import-not-found]

                _ssa(raw_model, bool(active))
                return
            except Exception:
                pass
            cfg_sp = getattr(raw_model, "_sprint_cfg", None)
            if cfg_sp is not None and hasattr(cfg_sp, "active"):
                cfg_sp.active = bool(active)

        if self_calib is not None and resume_fork_meta is None and total_steps > 0 and total_steps <= self_calib.check1_step:
            total_steps = max(total_steps, 200)
        while step <= total_steps:
            # Gen 9 A2 (`#808` §2): Cap CPU launch queue depth via lightweight 2-slot CUDA event ring
            if _step_done_ring and step > launch_depth_cap:
                _step_done_ring[(step - 1 - launch_depth_cap) % len(_step_done_ring)].synchronize()

            progress = float(step - 1) / float(max(1, total_steps))
            # Monotonic 1/2/3/4-stage ProgRes + Stage-4 T=16 + dynamic mbs schedule
            # (advanced BEFORE `set_lr_scale` so per-stage `--prog-res-lr-mults` applies on the exact first step!)
            while cur_stage_idx < len(prog_stages_3d) - 1:
                if pinned_stage_ends is not None:
                    if step > pinned_stage_ends[cur_stage_idx]:
                        cur_stage_idx += 1
                    else:
                        break
                elif progress >= prog_stages_3d[cur_stage_idx][2]:
                    cur_stage_idx += 1
                else:
                    break
            cur_target_hw = prog_stages_3d[cur_stage_idx][0]
            cur_target_t = prog_stages_3d[cur_stage_idx][1]
            cur_target_mbs = prog_stage_mbs[cur_stage_idx]
            cur_stage_lr_mult = float(prog_stage_lr_mults[cur_stage_idx])
            stage_switched = (cur_target_hw, cur_target_t, cur_target_mbs) != (
                prev_target_hw,
                prev_target_t,
                prev_target_mbs,
            )

            scale = lr_multiplier(
                step - 1,
                total_steps,
                int(args.warmup_steps),
                float(args.min_lr_ratio),
                schedule=str(args.lr_schedule),
                wsd_decay_frac=float(args.wsd_decay_frac),
                wsd_decay_type=str(args.wsd_decay_type),
            )
            cur_lr = set_lr_scale(optimizer, scale * cur_stage_lr_mult)
            if has_gmoe and abs(cur_stage_lr_mult - 1.0) > 1e-9:
                # `#1178` §1.2: NEVER scale `aux_router` LR by DynMBS stage LR mult (`router_lr` stays `base_lr * scale`)!
                for _pg in optimizer.param_groups:
                    if str(_pg.get("group_name", "")) == "aux_router":
                        _pg["lr"] = float(_pg["base_lr"]) * float(scale)

            is_stage_entry_step = (
                (step <= 2)
                or stage_switched
                or (resume_fork_meta is not None and step == (fork_step_r + 1))
            )

            # Optional Blackwell FP8/NVFP4 -> BF16 cooldown transition (zero recompilation + `#697`/`#700` flush guard!)
            if (
                fp8_active
                and fp8_cooldown_frac > 0.0
                and not is_short_calib_probe
                and progress >= (1.0 - fp8_cooldown_frac)
            ):
                _drain_deferred_trunk(zero_matrix_grads=True)
                set_fp8_enabled(raw_model, False)
                if nvfp4_enabled:
                    try:
                        from second_opt.vos import nvfp4_mlp as _nvfp4_mod  # type: ignore[import-not-found]

                        if hasattr(_nvfp4_mod, "set_nvfp4_enabled"):
                            _nvfp4_mod.set_nvfp4_enabled(raw_model, False)
                    except Exception:
                        pass
                    if nvfp4_qkv_enabled:
                        for _m_qkv in raw_model.modules():
                            if getattr(_m_qkv, "_nvfp4_qkv_active", False):
                                setattr(_m_qkv, "_nvfp4_qkv_active", False)
                if req_fp8_sdpa:
                    try:
                        from second_opt.vos import attention_3d as _a3d_mod

                        _dis_fn = getattr(_a3d_mod, "enable_cudnn_fp8_sdpa", None) or getattr(_a3d_mod, "set_fp8_sdpa_enabled", None)
                        if callable(_dis_fn):
                            _dis_fn(raw_model, False)
                    except Exception:
                        pass
                    for _mod_sdpa in raw_model.modules():
                        if hasattr(_mod_sdpa, "use_fp8_sdpa"):
                            try:
                                setattr(_mod_sdpa, "use_fp8_sdpa", False)
                            except Exception:
                                pass
                fp8_active = False
                # `#697` / `#700` Step-90% OKLS Flush Rule:
                #   - "auto": fires on 600s (`progress <= 0.91 and rem_steps >= 200`, ~410-645 steps left),
                #             skips on 120s (`rem_steps < 120`, strictly preserving `#674` Rule #2!).
                rem_steps = int(total_steps - step)
                if fp8_cd_flush_mode == "always":
                    did_flush_fp8 = rem_steps >= 100
                elif fp8_cd_flush_mode == "never":
                    did_flush_fp8 = False
                else:
                    did_flush_fp8 = bool(progress <= 0.91 and rem_steps >= 200)
                if did_flush_fp8:
                    _flush_optimizer_curvature(optimizer)
                if ctx.is_main:
                    print(
                        f"[fp8-cd] step={step}/{total_steps} ({progress:.3f}) FP8/NVFP4->BF16 "
                        f"(rem={rem_steps}, curv_flush={did_flush_fp8})",
                        flush=True,
                    )

            # Optional Gen 7 SPRINT-VOS -> 100% dense cooldown switch (`#668`, W3-4 & DDP safe!)
            if (
                has_sprint_vos
                and sprint_active
                and sprint_cd_frac > 0.0
                and not is_short_calib_probe
                and progress >= (1.0 - sprint_cd_frac)
            ):
                _drain_deferred_trunk(zero_matrix_grads=True)
                if pending:
                    if use_cuda:
                        torch.cuda.synchronize()
                    seg_elapsed = time.perf_counter() - seg_wall_start
                    _flush_pending(seg_elapsed)
                    seg_wall_start = time.perf_counter()
                _set_sprint_active_safe(False)
                sprint_active = False
                is_stage_entry_step = True
                if ctx.is_main:
                    print(f"[sprint] step={step}/{total_steps} ({progress:.3f}) -> dense cooldown active", flush=True)

            # F6b (`#698`): throttle scalar GPU `.fill_()` loss-schedule updates to every 4 steps (0 accuracy drift)
            do_scalar_sched_update = (step == 1) or (step % 4 == 0) or is_stage_entry_step
            # Optional cosine schedule for deep auxiliary supervision weight (e.g. 0.35 -> 0.10)
            if use_aux_sup and aux_loss_min >= 0.0 and do_scalar_sched_update:
                cos_f = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
                cur_aux_w = aux_loss_min + (aux_loss_start - aux_loss_min) * cos_f
                if has_crit_set_aux:
                    criterion.set_aux_weight(cur_aux_w)
                else:
                    criterion.aux_weight = cur_aux_w

            # Gen 5 R5-4: Optional cosine schedule for free-transpose cost-volume aux weight (e.g. 0.15 -> 0.05)
            cur_corr_aux_w = corr_aux_start
            if use_corr_aux and corr_aux_end >= 0.0:
                cos_c = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
                cur_corr_aux_w = corr_aux_end + (corr_aux_start - corr_aux_end) * cos_c
            if use_corr_aux and has_crit_set_corr and do_scalar_sched_update:
                criterion.set_corr_aux_weight(cur_corr_aux_w)

            # Gen 4 R4: Linear OHEM top_frac annealing (e.g. 0.35 -> 0.15)
            if use_ohem_anneal and has_crit_set_ohem and do_scalar_sched_update:
                cur_ohem = ohem_anneal_start + (ohem_anneal_end - ohem_anneal_start) * min(1.0, max(0.0, progress))
                criterion.set_ohem_top_frac(cur_ohem)

            if cur_stage_idx >= c2_stage_idx and final_stage_start_step is None:
                final_stage_start_step = step
            if (cur_target_t > clip_t or cur_target_hw > clip_h) and c3_stage_start_step is None:
                c3_stage_start_step = step
            if use_distractor_loss and distractor_stage1_weight >= 0.0 and cur_stage_idx >= distractor_ramp_start_stage and dist_ramp_start_step is None:
                dist_ramp_start_step = step

            in_low_res = cur_target_hw < clip_h
            is_256_stage = cur_target_hw <= 256
            eff_tiny_zoom = 0.0 if in_low_res else base_tiny_zoom
            eff_tiny_zoom_in = (
                max(base_tiny_zoom_in, 0.35) if (is_256_stage and base_tiny_zoom_in > 0.0) else base_tiny_zoom_in
            )
            eff_pj_radius = min(base_prompt_jitter_radius, 1) if is_256_stage else base_prompt_jitter_radius
            cur_prompt_jitter_prob = base_prompt_jitter

            if stage_switched:
                _drain_deferred_trunk(zero_matrix_grads=True)
                _clear_vos_q4_caches_safe(criterion)
                # Flush prior-stage steps before resolution/horizon/mbs switch so cold-compile spikes never smear!
                if pending:
                    if use_cuda:
                        torch.cuda.synchronize()
                    seg_elapsed = time.perf_counter() - seg_wall_start
                    _flush_pending(seg_elapsed)
                    seg_wall_start = time.perf_counter()
                if cur_target_t != prev_target_t:
                    # `#697` / `#674` Rule #2: flush curvature on T=8->16 ONLY if progress <= 0.85 (avoid premature double-flush right before Step-90%!)
                    did_flush_t16 = bool(progress <= 0.85)
                    if did_flush_t16:
                        _flush_optimizer_curvature(optimizer)
                    if ctx.is_main:
                        print(
                            f"[horizon] step={step}/{total_steps} ({progress:.3f}) "
                            f"T={prev_target_t}->{cur_target_t} @ {cur_target_hw}^2 mbs={cur_target_mbs} "
                            f"(occ_aug={t16_occ_aug_prob if cur_target_t > clip_t else base_occ_aug:.2f}, "
                            f"t8_interleave={t16_t8_interleave_prob:.2f}, curv_flush={did_flush_t16})",
                            flush=True,
                        )
                elif cur_target_mbs != prev_target_mbs and ctx.is_main:
                    print(
                        f"[prog-res] step={step}/{total_steps} ({progress:.3f}) "
                        f"{prev_target_hw}^2(mbs={prev_target_mbs}) -> {cur_target_hw}^2(mbs={cur_target_mbs}) "
                        f"lr_mult={cur_stage_lr_mult:.3g}",
                        flush=True,
                    )
                if nvfp4_enabled and fp8_active:
                    n_rings_reset = _reset_nvfp4_amax_rings_safe(raw_model)
                    if ctx.is_main and n_rings_reset > 0:
                        print(
                            f"[nvfp4] step={step}/{total_steps} reset {n_rings_reset} delayed-amax rings on "
                            f"{prev_target_hw}x{prev_target_t}x{prev_target_mbs} -> "
                            f"{cur_target_hw}x{cur_target_t}x{cur_target_mbs}",
                            flush=True,
                        )
                if req_fp8_sdpa and fp8_active:
                    n_s15_reset = _reset_s15_amax_rings_safe(raw_model)
                    if ctx.is_main and n_s15_reset > 0:
                        print(
                            f"[s15] step={step}/{total_steps} reset {n_s15_reset} delayed-amax rings on "
                            f"{prev_target_hw}x{prev_target_t}x{prev_target_mbs} -> "
                            f"{cur_target_hw}x{cur_target_t}x{cur_target_mbs}",
                            flush=True,
                        )
                _apply_stage_aug_guards(cur_target_hw, cur_target_t, cur_target_mbs)
                # CARBON P1-2 + `#1098`: flush staged GPU queue on ANY (hw, T, mbs) stage transition!
                if prefetcher is not None and hasattr(prefetcher, "flush_gpu_queue"):
                    prefetcher.flush_gpu_queue()
                if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "flush_gpu_queue"):
                    mono_t16_to_t8_prefetcher.flush_gpu_queue()
                if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "flush_gpu_queue"):
                    real_t16_prefetcher.flush_gpu_queue()
                prev_target_hw = cur_target_hw
                prev_target_t = cur_target_t
                prev_target_mbs = cur_target_mbs
                is_stage_entry_step = True

            # Gen 9 Fix 1 (`#808` §3): aug cooldown finishes at `aug_cooldown_end_frac` (0.90 -> BF16 CD stationary!)
            cd_start = max(0.0, aug_cooldown_end_frac - aug_cooldown_frac)
            cd_span = max(1e-6, aug_cooldown_end_frac - cd_start)
            in_aug_cd = aug_cooldown_frac > 0.0 and progress >= cd_start
            cd_remain = (
                1.0 - min(1.0, max(0.0, (progress - cd_start) / cd_span))
                if in_aug_cd
                else 1.0
            )
            if in_aug_cd:
                remain = cd_remain
                occ_floor = min(base_occ_aug, occ_cooldown_floor)
                cur_occ_aug = (
                    t16_occ_aug_prob
                    if cur_target_t > clip_t
                    else (occ_floor + (base_occ_aug - occ_floor) * remain)
                )
                cur_prompt_jitter_prob = base_prompt_jitter * remain
                if has_pref_set_aug and do_scalar_sched_update:
                    cd_kwargs: dict[str, Any] = {
                        "occ_aug_prob": cur_occ_aug,
                        "copy_paste_prob": base_copy_paste * remain,
                        "tiny_zoom_prob": eff_tiny_zoom * remain,
                        "anchor_swap_prob": base_anchor_swap * remain,
                        "temporal_stride_prob": base_temporal_stride * remain,
                        "prompt_jitter_prob": cur_prompt_jitter_prob,
                    }
                    if "prompt_jitter_radius" in set_aug_sig:
                        cd_kwargs["prompt_jitter_radius"] = eff_pj_radius
                    if "hard_distractor_prob" in set_aug_sig:
                        cd_kwargs["hard_distractor_prob"] = base_hard_distractor * remain
                    if "frame_photo_drift_prob" in set_aug_sig:
                        cd_kwargs["frame_photo_drift_prob"] = base_frame_photo_drift * remain
                    if "frame_blur_prob" in set_aug_sig:
                        cd_kwargs["frame_blur_prob"] = base_frame_blur * remain
                    if "prompt_part_drop_prob" in set_aug_sig:
                        cd_kwargs["prompt_part_drop_prob"] = base_prompt_part_drop * remain
                    if "tiny_zoom_in_prob" in set_aug_sig:
                        cd_kwargs["tiny_zoom_in_prob"] = eff_tiny_zoom_in * remain
                    if "scale_jitter_prob" in set_aug_sig:
                        cd_kwargs["scale_jitter_prob"] = base_scale_jitter * remain
                    if "aniso_ar_prob" in set_aug_sig:
                        cd_kwargs["aniso_ar_prob"] = base_aniso_ar * remain
                    elif "aspect_ratio_jitter" in set_aug_sig:
                        cd_kwargs["aspect_ratio_jitter"] = base_aniso_ar * remain
                    if base_b1_longstride > 0.0 and "b1_longstride_prob" in set_aug_sig:
                        b1_fl = min(base_b1_longstride, b1_longstride_cooldown_floor)
                        b1_occ_fl = min(base_b1_occ, b1_occ_cooldown_floor)
                        b1_dp_fl = min(base_b1_dist_paste, b1_dist_paste_cooldown_floor)
                        cd_kwargs["b1_longstride_prob"] = b1_fl + (base_b1_longstride - b1_fl) * remain
                        cd_kwargs["b1_occ_prob"] = b1_occ_fl + (base_b1_occ - b1_occ_fl) * remain
                        cd_kwargs["b1_dist_paste_prob"] = b1_dp_fl + (base_b1_dist_paste - b1_dp_fl) * remain
                    if base_b1_mo_paste > 0.0 and "b1_mo_paste_prob" in set_aug_sig:
                        cd_kwargs["b1_mo_paste_prob"] = base_b1_mo_paste * remain
                    if "occluder_sweep_prob" in set_aug_sig:
                        cd_kwargs["occluder_sweep_prob"] = base_occluder_sweep * remain
                    if "camera_affine_prob" in set_aug_sig:
                        cd_kwargs["camera_affine_prob"] = base_camera_affine * remain
                    prefetcher.set_aug_probs(**cd_kwargs)  # type: ignore[union-attr]
                    if mono_t16_to_t8_prefetcher is not None and hasattr(mono_t16_to_t8_prefetcher, "set_aug_probs"):
                        mono_t16_to_t8_prefetcher.set_aug_probs(**cd_kwargs)
                    if real_t16_prefetcher is not None and hasattr(real_t16_prefetcher, "set_aug_probs"):
                        # ASTRA P2-5: keep native T=16 prefetcher synced with aug cooldown while preserving T=16 occ override!
                        t16_cd_kwargs = dict(cd_kwargs)
                        t16_cd_kwargs["occ_aug_prob"] = t16_occ_aug_prob
                        real_t16_prefetcher.set_aug_probs(**t16_cd_kwargs)
                if has_crit_set_empty and do_scalar_sched_update:
                    emp_floor = min(base_empty_max_logit_weight, empty_logit_cooldown_floor)
                    criterion.set_empty_max_logit_weight(
                        emp_floor + (base_empty_max_logit_weight - emp_floor) * remain
                    )

            # Gen 9 Fix 2 (`#808` §3): L_dist Stage-1 ramp (`stage1_weight` -> full over `ramp_steps`) + cosine cooldown!
            if use_distractor_loss and has_crit_set_dist and do_scalar_sched_update:
                if distractor_stage1_weight >= 0.0:
                    if dist_ramp_start_step is None:
                        cur_dist_w = distractor_stage1_weight
                    else:
                        ramp_u = min(1.0, max(0.0, float(step - dist_ramp_start_step) / float(distractor_ramp_steps)))
                        cur_dist_w = distractor_stage1_weight + (distractor_loss_weight - distractor_stage1_weight) * ramp_u
                    if in_aug_cd and distractor_cooldown_floor >= 0.0:
                        d_floor = min(cur_dist_w, distractor_cooldown_floor)
                        cos_d = 0.5 * (1.0 + math.cos(math.pi * (1.0 - cd_remain)))
                        cur_dist_w = d_floor + (cur_dist_w - d_floor) * cos_d
                    criterion.set_distractor_loss_weight(cur_dist_w)
                elif in_aug_cd and distractor_cooldown_floor >= 0.0:
                    d_floor = min(distractor_loss_weight, distractor_cooldown_floor)
                    criterion.set_distractor_loss_weight(
                        d_floor + (distractor_loss_weight - d_floor) * cd_remain
                    )

            # Gen 10A (`#888` / `#895`): Phase-annealed OKLS refresh_freq (`24 -> 32 -> 48`, 0 CG recapture!)
            if okls_rf_schedule and set_okls_rf_fn is not None:
                # Gen 10B (`#967`): monotone non-decreasing refresh_freq, so a C2/C3 `total_steps` increase
                # (which moves `progress` backwards) can never bounce `24 -> 32 -> 24 -> 32`.
                target_rf = _scheduled_okls_rf(okls_rf_schedule, progress, cur_okls_rf)
                if target_rf != cur_okls_rf:
                    set_okls_rf_fn(int(target_rf))
                    cur_okls_rf = int(target_rf)
                    if ctx.is_main:
                        print(
                            f"[sched] step={step} progress={progress:.3f} -> OKLS refresh_freq={cur_okls_rf}",
                            flush=True,
                        )

            # Optional family-specific progressive training schedules (EoMT / StreamHyena-Mem)
            if has_model_mask_anneal:
                anneal_frac = max(1e-6, float(args.eomt_anneal_frac))
                p_mask = max(0.0, 1.0 - progress / anneal_frac)
                raw_model.set_mask_anneal_prob(p_mask)
            if has_model_tf:
                tf_frac = max(1e-6, float(args.teacher_force_frac))
                tf_p = max(0.0, float(args.teacher_force_start) * (1.0 - progress / tf_frac))
                raw_model.set_teacher_force_prob(tf_p)

            is_self_calib_c1 = (
                self_calib is not None and (not self_calib.check1_done) and step == self_calib.check1_step
            )
            is_self_calib_c2 = (
                self_calib is not None
                and self_calib.check1_done
                and (not self_calib.check2_done)
                and final_stage_start_step is not None
                and step
                == max(
                    self_calib.check1_step + 15,
                    final_stage_start_step + self_calib.check2_offset_steps,
                )
            )
            eff_c3_offset = (
                max(self_calib.check3_offset_steps, 16)
                if (self_calib is not None and has_t16_stage and t16_t8_interleave_prob > 0.0)
                else (self_calib.check3_offset_steps if self_calib is not None else 10)
            )
            is_self_calib_c3 = (
                self_calib is not None
                and has_stage4_c3
                and self_calib.check1_done
                and (not self_calib.check3_done)
                and c3_stage_start_step is not None
                and step == (c3_stage_start_step + eff_c3_offset)
            )
            is_profile_allreduce = step in profile_steps
            is_log_step = step == 1 or step % int(args.log_every) == 0 or step == total_steps
            should_eval = (
                (args.eval_every > 0 and step % int(args.eval_every) == 0)
                or (step == total_steps and not args.skip_final_eval)
            )

            if is_profile_allreduce:
                _drain_deferred_trunk(zero_matrix_grads=True)
            if is_profile_allreduce and pending:
                if use_cuda:
                    torch.cuda.synchronize()
                seg_elapsed = time.perf_counter() - seg_wall_start
                _flush_pending(seg_elapsed)
                seg_wall_start = time.perf_counter()

            # F6a (`#698`/`#712`): zero-alloc CUDA event rings for ALL 6 timing phases on EVERY step!
            ev_slot = _ev_ring_idx % _ev_ring_size
            _ev_ring_idx += 1

            step_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            t_cpu_step0 = time.perf_counter()
            if use_cuda:
                se0, se1 = _step_ev_ring[ev_slot]
                se0.record()
                step_evs = (se0, se1)

            if trunk_opt_pending:
                optimizer.zero_grad_aux_only(set_to_none=True)  # type: ignore[attr-defined]
            else:
                optimizer.zero_grad(set_to_none=True)
            ga_int = int(args.grad_accum)
            loss_accum: torch.Tensor | None = None if ga_int == 1 else torch.zeros(1, device=ctx.device, dtype=torch.float32)

            cpu_data_ms = 0.0
            cpu_fwd_ms = 0.0
            cpu_bwd_ms = 0.0
            data_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            fwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            bwd_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
            standalone_ar_ms: float | None = None

            # Gen 7B (`#680`/`#700`): rank-synchronized Stage-4 forward T=8 / T=16 interleave decision
            use_t16_this_step = bool(cur_target_t > clip_t and t16_adapter is not None)
            if use_t16_this_step and t16_t8_interleave_prob > 0.0:
                if float(torch.rand((), generator=t16_interleave_gen).item()) < t16_t8_interleave_prob:
                    use_t16_this_step = False
            use_mono_t16_t8_this_step = bool(
                (not use_t16_this_step)
                and mono_t16_to_t8_prefetcher is not None
                and mono_multistride_t16_prob > 0.0
                and float(torch.rand((), generator=mono_t16_gen).item()) < mono_multistride_t16_prob
            )
            if ddp_hook_state is not None:
                ddp_hook_state.reset_step()

            assert prefetcher is not None
            step_clips = 0
            step_frames = 0
            is_gmoe_tel_step = bool(
                has_gmoe and (step == 1 or step % 50 == 0 or step == total_steps or (is_log_step and pending_max < 50))
            )
            gmoe_zloss_accum: torch.Tensor | None = None
            if has_gmoe:
                for _gl in gmoe_layers:
                    _gl.capture_router_telemetry = is_gmoe_tel_step
                assert zero_gmoe_step_counts is not None
                zero_gmoe_step_counts(gmoe_layers, gmoe_packed_counts)
            for micro_step in range(ga_int):
                t_d0 = time.perf_counter()
                if use_cuda:
                    d0, d1 = _data_ev_ring[ev_slot][micro_step]
                    d0.record()
                    if use_t16_this_step:
                        batch = t16_adapter.next_batch(  # type: ignore[union-attr]
                            prefetcher,
                            target_hw=cur_target_hw,
                            target_t=cur_target_t,
                            resize_fn=resize_vos_batch_gpu,
                        )
                    elif use_mono_t16_t8_this_step and mono_t16_to_t8_prefetcher is not None:
                        batch = mono_t16_to_t8_prefetcher.next_batch()
                    else:
                        batch = prefetcher.next_batch()
                    d1.record()
                    data_evs.append((d0, d1))
                else:
                    if use_t16_this_step:
                        batch = t16_adapter.next_batch(  # type: ignore[union-attr]
                            prefetcher,
                            target_hw=cur_target_hw,
                            target_t=cur_target_t,
                            resize_fn=resize_vos_batch_gpu,
                        )
                    elif use_mono_t16_t8_this_step and mono_t16_to_t8_prefetcher is not None:
                        batch = mono_t16_to_t8_prefetcher.next_batch()
                    else:
                        batch = prefetcher.next_batch()
                cpu_data_ms += (time.perf_counter() - t_d0) * 1000.0

                # Pre-aug resize already ran on `_copy_stream`; only resize on main stream as fallback (e.g. synthetic)
                if batch.frames.shape[-1] != cur_target_hw or batch.frames.shape[-2] != cur_target_hw:
                    batch = resize_vos_batch_gpu(batch, cur_target_hw)
                cur_b_actual = int(batch.frames.shape[0])
                cur_t_actual = int(batch.frames.shape[1])
                step_clips += cur_b_actual * ctx.world_size
                step_frames += cur_b_actual * cur_t_actual * ctx.world_size

                use_mo_step = bool(
                    multi_obj_k > 1
                    and batch.prompt_masks_k is not None
                    and batch.target_masks_k is not None
                )
                if use_mo_step:
                    assert batch.prompt_masks_k is not None
                    prompt_in = batch.prompt_masks_k.contiguous()
                    target_masks_in = batch.target_masks_k
                else:
                    prompt_in = (
                        apply_prompt_mask_jitter(
                            batch.prompt_mask,
                            prob=float(cur_prompt_jitter_prob),
                            max_radius=eff_pj_radius,
                        )
                        if (args.synthetic_smoke and cur_prompt_jitter_prob > 0.0)
                        else batch.prompt_mask.contiguous()
                    )
                    target_masks_in = batch.target_masks

                # `[GMOE-P1-6]`: wrap BOTH forward and backward inside `model.no_sync()` on non-final microbatches
                # (DDP inspects `require_backward_grad_sync` during `model.forward()`!).
                suppress_sync = bool(
                    ctx.is_distributed
                    and hasattr(model, "no_sync")
                    and (is_profile_allreduce or micro_step < ga_int - 1)
                )
                sync_ctx = model.no_sync() if suppress_sync else contextlib.nullcontext()

                with sync_ctx:
                    if use_cuda:
                        f0, f1 = _fwd_ev_ring[ev_slot][micro_step]
                        f0.record()
                    else:
                        tf0 = time.perf_counter()

                    _gmoe_aux_loss_micro: torch.Tensor | None = None
                    _gmoe_zloss_micro: torch.Tensor | None = None
                    with amp_ctx_factory():
                        model_extra: dict[str, Any] = {}
                        if use_mo_step and model_accepts_valid_objects and batch.valid_objects is not None:
                            model_extra["valid_objects"] = batch.valid_objects
                        if has_gmoe and gmoe_aux_z_loss_scope is not None:
                            with gmoe_aux_z_loss_scope() as _gmoe_acc:
                                out = model(
                                    batch.frames,
                                    prompt_in,
                                    return_aux=(use_aux_sup or use_corr_aux or use_proto_loss),
                                    **model_extra,
                                )
                        else:
                            _gmoe_acc = None
                            out = model(
                                batch.frames,
                                prompt_in,
                                return_aux=(use_aux_sup or use_corr_aux or use_proto_loss),
                                **model_extra,
                            )
                        if has_gmoe:
                            assert accumulate_gmoe_packed_counts is not None and gmoe_packed_counts is not None
                            accumulate_gmoe_packed_counts(gmoe_layers, gmoe_packed_counts)
                            _gmoe_n_layers = float(
                                max(1, (_gmoe_acc.count if _gmoe_acc is not None else 0) or len(gmoe_layers))
                            )
                            if _gmoe_acc is not None and _gmoe_acc.total is not None:
                                _gmoe_aux_loss_micro = _gmoe_acc.total / _gmoe_n_layers
                                if _gmoe_acc.z_loss_total is not None:
                                    _gmoe_zloss_micro = _gmoe_acc.z_loss_total.detach().to(torch.float32) / _gmoe_n_layers
                                else:
                                    _gmoe_zloss_micro = _gmoe_aux_loss_micro.detach().to(torch.float32)
                            elif pop_gmoe_aux_z_loss is not None:
                                _popped_aux = pop_gmoe_aux_z_loss(gmoe_layers, device=ctx.device)
                                if _popped_aux.requires_grad:
                                    _gmoe_aux_loss_micro = _popped_aux / _gmoe_n_layers
                                    _gmoe_zloss_micro = _gmoe_aux_loss_micro.detach().to(torch.float32)
                        crit_extra: dict[str, Any] = {}
                        if use_mo_step:
                            # CARBON P0-2 / ASTRA P1-4: supervise only the model's post-drop `valid_objects`!
                            eff_valid_loss = out.get("valid_objects")
                            if eff_valid_loss is None:
                                eff_valid_loss = batch.valid_objects
                            if criterion_accepts_valid_objects and eff_valid_loss is not None:
                                crit_extra["valid_objects"] = eff_valid_loss
                            if criterion_accepts_present_k and batch.present_masks_k is not None:
                                crit_extra["present_masks_k"] = batch.present_masks_k
                            if criterion_accepts_pred_iou and out.get("pred_iou") is not None:
                                crit_extra["pred_iou"] = out["pred_iou"]
                            if criterion_accepts_pred_occ and out.get("pred_occ") is not None:
                                crit_extra["pred_occ"] = out["pred_occ"]
                        # Gen 10B (`#969`): K=3 `corr_aux` is (B*K)-aligned and enriched inside `VOSMultiObjLossQ4`
                        # (`_prepare_mo_corr_aux`), so only the K=1 `p_bwd` enrichment below stays K=1-only.
                        corr_aux_payload = out.get("corr_aux") if (use_corr_aux or use_proto_loss) else None
                        if corr_aux_payload and use_corr_aux and (not use_mo_step):
                            corr_aux_payload = _enrich_corr_aux_bwd_warp(corr_aux_payload, batch.target_masks)
                        if criterion_accepts_corr_aux and corr_aux_payload:
                            crit_extra["corr_aux_dict"] = corr_aux_payload
                            crit_extra["corr_aux_weight"] = cur_corr_aux_w
                        point_logits = out.get("point_logits")
                        point_coords = out.get("point_coords")
                        point_valid = out.get("point_valid")
                        use_pr_step = (
                            point_logits is not None
                            and point_coords is not None
                            and pointrend_weight > 0.0
                            and (not use_mo_step)
                        )
                        if use_pr_step and criterion_accepts_pointrend:
                            crit_extra["point_logits"] = point_logits
                            crit_extra["point_coords"] = point_coords
                            if point_valid is not None and "point_valid" in criterion_fwd_sig:
                                crit_extra["point_valid"] = point_valid
                            crit_extra["pointrend_weight"] = pointrend_weight
                        unc_logits = out.get("unc_logits")
                        pass1_s4 = out.get("pass1_mask_logits_s4")
                        if criterion_accepts_iter_corr and (unc_logits is not None or pass1_s4 is not None):
                            if unc_logits is not None:
                                crit_extra["unc_logits"] = unc_logits
                                crit_extra["unc_weight"] = unc_weight
                            if pass1_s4 is not None:
                                crit_extra["pass1_mask_logits_s4"] = pass1_s4
                                crit_extra["pass1_aux_weight"] = pass1_aux_weight
                        if use_distractor_loss and criterion_accepts_distractor:
                            crit_extra["distractor_mask"] = batch.distractor_mask
                        if use_proto_loss and criterion_accepts_proto:
                            f16_t = out.get("aux_f16")
                            if f16_t is None:
                                f16_t = out.get("f16")
                            if f16_t is not None:
                                crit_extra[proto_f16_arg_name] = f16_t
                        loss, _ = criterion(
                            out["mask_logits"],
                            target_masks_in,
                            occ_logits=out.get("occ_logits"),
                            valid_frame_mask=batch.valid_frame_mask,
                            ignore_pixel_mask=batch.ignore_pixel_mask,
                            sample_weights=batch.sample_weights,
                            aux_mask_logits=out.get("aux_mask_logits") if use_aux_sup else None,
                            return_metrics=False,
                            **crit_extra,
                        )
                        if (not criterion_accepts_corr_aux) and (not use_mo_step) and corr_aux_payload and cur_corr_aux_w > 0.0:
                            loss = loss + cur_corr_aux_w * _compute_corr_aux_loss_dispatch(
                                corr_aux_payload,
                                batch.target_masks,
                                valid_frame_mask=batch.valid_frame_mask,
                            )
                        if use_pr_step and (not criterion_accepts_pointrend):
                            loss = loss + pointrend_weight * _compute_pointrend_loss_dispatch(
                                point_logits,
                                point_coords,
                                batch.target_masks,
                                valid_frame_mask=batch.valid_frame_mask,
                                ignore_pixel_mask=batch.ignore_pixel_mask,
                                point_valid=point_valid,
                                sample_weights=batch.sample_weights,
                            )
                        elif point_logits is not None and not use_pr_step:
                            # Keep pointrend_head params attached to graph for DDP static_graph=True if pointrend_weight==0
                            loss = loss + 0.0 * point_logits.sum()
                        if unc_logits is not None and (unc_weight <= 0.0 or not criterion_accepts_iter_corr):
                            loss = loss + 0.0 * unc_logits.sum()
                        if pass1_s4 is not None and (pass1_aux_weight <= 0.0 or not criterion_accepts_iter_corr):
                            loss = loss + 0.0 * pass1_s4.sum()
                        q8_bias_s4 = out.get("q8_bias_s4")
                        q8_bg_lse_s4 = out.get("q8_bg_lse_s4")
                        if q8_bias_s4 is not None and q8_bg_lse_s4 is not None:
                            _q8_aux_w = float(getattr(args, "q8_aux_weight", 0.15) or 0.0)
                            _q8_dist_w = float(getattr(args, "q8_dist_weight", 0.10) or 0.0)
                            _q8_fn = getattr(_vos_metrics, "compute_causal_obj_dist_q8_loss", None)
                            if callable(_q8_fn) and (not use_mo_step) and (_q8_aux_w > 0.0 or _q8_dist_w > 0.0):
                                _q8_loss, _ = _q8_fn(
                                    q8_bias_s4,
                                    q8_bg_lse_s4,
                                    batch.target_masks,
                                    distractor_mask=batch.distractor_mask,
                                    valid_frame_mask=batch.valid_frame_mask,
                                    ignore_pixel_mask=batch.ignore_pixel_mask,
                                    aux_weight=_q8_aux_w,
                                    dist_weight=_q8_dist_w,
                                    return_metrics=False,
                                )
                                loss = loss + _q8_loss
                            else:
                                # Keep DDP(static_graph=True) happy when Q8 weights are 0.0!
                                loss = loss + 0.0 * (q8_bias_s4.sum() + q8_bg_lse_s4.sum())
                        # CARBON P1-1 / ASTRA P1-3: Standalone K=1 Term-4 `MemQualityHead` supervision (`pred_iou` + `pred_occ`).
                        pred_iou_k1 = out.get("pred_iou")
                        pred_occ_k1 = out.get("pred_occ")
                        if (not use_mo_step) and (pred_iou_k1 is not None or pred_occ_k1 is not None):
                            if (not criterion_accepts_pred_iou) or (not criterion_accepts_pred_occ):
                                loss = loss + _compute_k1_mem_quality_loss(
                                    out["mask_logits"],
                                    batch.target_masks,
                                    pred_iou=pred_iou_k1 if (not criterion_accepts_pred_iou) else None,
                                    pred_occ=pred_occ_k1 if (not criterion_accepts_pred_occ) else None,
                                    valid_frame_mask=batch.valid_frame_mask,
                                    ignore_pixel_mask=batch.ignore_pixel_mask,
                                    sample_weights=batch.sample_weights,
                                )
                        if _gmoe_aux_loss_micro is not None:
                            loss = loss + _gmoe_aux_loss_micro.to(dtype=loss.dtype)
                        scaled_loss = loss if ga_int == 1 else (loss / float(ga_int))

                    if use_cuda:
                        f1.record()
                        fwd_evs.append((f0, f1))
                    else:
                        cpu_fwd_ms += (time.perf_counter() - tf0) * 1000.0
                    if ga_int == 1:
                        loss_accum = loss.detach().to(torch.float32)
                    else:
                        assert loss_accum is not None
                        loss_accum += loss.detach().to(torch.float32) / float(ga_int)
                    if _gmoe_zloss_micro is not None:
                        _z_part = _gmoe_zloss_micro if ga_int == 1 else (_gmoe_zloss_micro / float(ga_int))
                        gmoe_zloss_accum = _z_part if gmoe_zloss_accum is None else (gmoe_zloss_accum + _z_part)

                    if use_cuda:
                        b0, b1 = _bwd_ev_ring[ev_slot][micro_step]
                        b0.record()
                    else:
                        tb0 = time.perf_counter()

                    scaled_loss.backward()

                    if use_cuda:
                        b1.record()
                        bwd_evs.append((b0, b1))
                    else:
                        cpu_bwd_ms += (time.perf_counter() - tb0) * 1000.0
            assert loss_accum is not None

            # Gen 9 A1 (`#808` §2): F1c post-Step-1 `.backward()` split-core pinning (`cpu0=main, cpu1=autograd, cpu2=prefetch`)
            if (not f1c_pinned) and pinned_cpus:
                f1c_info = _pin_rank_threads_f1c(pinned_cpus, prefetcher=prefetcher)
                main_core_pinned = f1c_info.get("main")
                f1c_pinned = True
                if ctx.is_main:
                    print(
                        f"[init] Gen 9 F1c post-bwd split-core pinned: main={f1c_info['main']} "
                        f"autograd={f1c_info['autograd']} (n_tids={len(f1c_info['autograd_tids'])}) "
                        f"prefetch={f1c_info['prefetch']}",
                        flush=True,
                    )

            # Gen 9 A2 (`#808` §2): Gate GPU aug on post-backward event so `_copy_stream` runs inside AllReduce/Opt bubble!
            if use_cuda and has_pref_bwd_gate and _bwd_done_ring:
                ev_bwd = _bwd_done_ring[step & 1]
                ev_bwd.record()
                prefetcher.set_bwd_done_event(ev_bwd)  # type: ignore[union-attr]
                prefetcher.trigger_post_bwd_aug()  # type: ignore[union-attr]

            if is_profile_allreduce and ctx.is_distributed:
                standalone_ar_ms = manual_allreduce_grads(
                    raw_model, ctx.world_size, bf16_compress=use_bf16_allreduce
                )

            grad_norm_t: torch.Tensor | None = None
            if zclip is not None:
                if ddp_hook_state is not None and zclip_accepts_hook_state:
                    grad_norm_t = zclip.clip(
                        raw_model.parameters(),
                        hook_state=ddp_hook_state,
                        allow_hook=(not is_profile_allreduce),
                    )
                else:
                    grad_norm_t = zclip.clip(raw_model.parameters())
            elif args.grad_clip > 0.0:
                grad_norm_t = torch.nn.utils.clip_grad_norm_(
                    raw_model.parameters(), float(args.grad_clip)
                )
            # ASTRA P1-2: copy scalar grad norm into this step's dedicated ring slot (0 allocs, 0 host syncs)
            # so later steps overwriting `FusedGPUZClip._total_norm_buf` never alias earlier pending entries.
            grad_norm_slot: torch.Tensor | None = None
            if grad_norm_t is not None:
                grad_norm_slot = _grad_norm_ring[ev_slot]
                grad_norm_slot.copy_(grad_norm_t.detach().reshape(()))

            # Gen 12 GMoE-G4 (`#1182` + `[G12-P2-2]`): single packed `[L*G*N' + 1]` `int64` async `all_reduce(SUM)`
            # (trailing slot = local bad-rank flag) overlapped with `optimizer.step_async()`, 0 host syncs.
            gmoe_ar_work = None
            if has_gmoe and gmoe_packed_counts is not None and gmoe_packed_ar_buf is not None:
                _gmoe_ok = torch.isfinite(loss_accum.reshape(()))
                if grad_norm_slot is not None:
                    _gmoe_ok = _gmoe_ok & torch.isfinite(grad_norm_slot.reshape(()))
                if bool(getattr(zclip, "last_step_skipped", False)):
                    _gmoe_ok = torch.zeros((), device=ctx.device, dtype=torch.bool)
                gmoe_packed_counts.mul_(_gmoe_ok.to(dtype=gmoe_packed_counts.dtype))
                gmoe_packed_ar_buf[-1:].copy_((~_gmoe_ok).to(dtype=torch.int64).reshape(1))
                if ctx.is_distributed and dist.is_initialized():
                    gmoe_ar_work = dist.all_reduce(gmoe_packed_ar_buf, op=dist.ReduceOp.SUM, async_op=True)

            w_before: torch.Tensor | None = None
            if is_log_step and sample_matrix_param is not None:
                w_before = sample_matrix_param.data.detach().clone()

            # Pre-compute flush condition before optimizer.step_async so W3-4 (`defer_trunk_wait`)
            # NEVER defers on a flush/log/eval/profile/stage-entry/final step (`#648` Trap #3)!
            # Gen 9 A4 (`#808` §2): decouple `is_log_step` from `should_flush` when `pending_max >= 50`!
            flush_on_log = is_log_step if pending_max < 50 else (step == 1 or step == total_steps)
            # Gen 10B (`#979`): force a flush (and no W3-4 deferral) on the fork-save step.
            is_fork_save_step = bool(
                save_fork_frac > 0.0
                and (not fork_saved)
                and step < total_steps
                and (float(step) / float(max(1, total_steps))) >= save_fork_frac
            )
            should_flush = (
                flush_on_log
                or is_gmoe_tel_step
                or should_eval
                or is_profile_allreduce
                or is_stage_entry_step
                or is_self_calib_c1
                or is_self_calib_c2
                or is_self_calib_c3
                or (len(pending) + 1) >= pending_max
                or per_step_budget_poll
                or is_fork_save_step
            )
            ddp_rebuilt = (not isinstance(model, DDP)) or bool(getattr(model, "_has_rebuilt_buckets", True))
            defer_this_step = bool(
                can_overlap_trunk_opt
                and step >= 3
                and step < total_steps
                and (not should_flush)
                and ddp_rebuilt
            )
            profile_opt_this_step = bool(should_flush or step == 4)
            if has_set_profile_timings:
                # F4 (`#670`) + Gen 9 A4 (`#808`): pre-capture W3-1a timed CG on step == 4 & profile on flush steps!
                optimizer.set_profile_timings(profile_opt_this_step)  # type: ignore[attr-defined]

            opt_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            cpu_opt_ms = 0.0
            ema_updated_in_opt = False
            if use_cuda:
                o0, o1 = _opt_ev_ring[ev_slot]
                o0.record()
                if has_step_async:
                    step_async_kw: dict[str, Any] = {}
                    if can_overlap_ema:
                        step_async_kw.update(
                            ema=ema,
                            ema_step=step,
                            ema_progress=progress,
                            ema_prox_gamma=ema_prox_gamma,
                        )
                        ema_updated_in_opt = True
                    if step_async_accepts_defer:
                        step_async_kw["defer_trunk_wait"] = defer_this_step
                    opt_resolver = optimizer.step_async(**step_async_kw)  # type: ignore[attr-defined]
                    trunk_opt_pending = bool(getattr(optimizer, "_trunk_pending", defer_this_step))
                else:
                    _ret = optimizer.step()
                    opt_resolver = lambda r=_ret: r  # type: ignore[misc]
                o1.record()
                opt_evs = (o0, o1)
            else:
                to0 = time.perf_counter()
                _ret = optimizer.step()
                cpu_opt_ms = (time.perf_counter() - to0) * 1000.0
                opt_resolver = lambda r=_ret: r  # type: ignore[misc]

            update_rms_t: torch.Tensor | None = None
            if w_before is not None and sample_matrix_param is not None:
                with torch.no_grad():
                    diff_norm = (sample_matrix_param.data - w_before).norm()
                    w_norm = w_before.norm().clamp_min(1e-12)
                    update_rms_t = diff_norm / w_norm

            # Gen 12 GMoE-G4 (`#1182` + `[G12-P2-2]`): wait single async packed count+bad_rank all-reduce,
            # zero all ranks on-device if any rank was non-finite (`bad_ranks > 0`), & apply cooldown-coupled
            # proportional bias update `u(t) = bias_rate * lr_scale(t)` with hard freeze at `progress >= 0.90` BF16-CD!
            gmoe_tel_step: dict[str, float] | None = None
            if has_gmoe and gmoe_packed_counts is not None and gmoe_packed_ar_buf is not None:
                if gmoe_ar_work is not None:
                    gmoe_ar_work.wait()
                _gmoe_all_ok = (gmoe_packed_ar_buf[-1] == 0).to(dtype=gmoe_packed_counts.dtype)
                gmoe_packed_counts.mul_(_gmoe_all_ok)
                if gmoe_window_counts is not None:
                    gmoe_window_counts.add_(gmoe_packed_counts)
                gmoe_freeze_bias = bool((progress >= 0.90) or (fp8_enabled and not fp8_active))
                gmoe_eff_bias_rate = float(gmoe_base_bias_rate) * float(scale)
                assert update_route_biases is not None
                update_route_biases(
                    gmoe_layers,
                    gmoe_packed_counts,
                    bias_rate=gmoe_eff_bias_rate,
                    freeze=gmoe_freeze_bias,
                )

            ema_evs: tuple[torch.cuda.Event, torch.cuda.Event] | None = None
            cpu_ema_ms = 0.0
            if ema is not None and not ema_updated_in_opt:
                def _apply_ema_prox_and_update() -> None:
                    # Gen 6: Optional final-15% cooldown fast-weight pull toward fastest EMA shadow
                    if ema_prox_gamma > 0.0 and progress >= 0.85 and step > 1 and ema.decays:
                        w_pull = min(0.05, max(0.0, ema_prox_gamma * (1.0 - float(scale))))
                        if w_pull > 0.0:
                            if hasattr(ema, "apply_ema_prox_"):
                                ema.apply_ema_prox_(w_pull)
                            else:
                                fast_key = min(ema.decays)
                                fast_shadow = ema.shadows[fast_key]
                                with torch.no_grad():
                                    if getattr(ema, "_same_dtype", True):
                                        torch._foreach_lerp_(ema._params, fast_shadow, w_pull)
                                    else:
                                        for p_data, sh_t in zip(ema._params, fast_shadow):
                                            p_data.lerp_(sh_t.to(dtype=p_data.dtype), w_pull)
                    if ema_update_accepts_progress:
                        ema.update(step, progress=progress)  # type: ignore[call-arg]
                    else:
                        ema.update(step)

                if use_cuda:
                    e0, e1 = _ema_ev_ring[ev_slot]
                    e0.record()
                    _apply_ema_prox_and_update()
                    e1.record()
                    ema_evs = (e0, e1)
                else:
                    te0 = time.perf_counter()
                    _apply_ema_prox_and_update()
                    cpu_ema_ms = (time.perf_counter() - te0) * 1000.0
            if gmoe_buf_shadow is not None:
                gmoe_buf_shadow.sync_step(step)

            # `[GMOE-GB-P2-3]`: record end-of-step event & `cpu_step_ms` BEFORE telemetry `.item()` readback
            # so `cpu_step_ms` stays purely host-enqueue-only.
            if use_cuda and step_evs is not None:
                step_evs[1].record()
            if _step_done_ring:
                _step_done_ring[(step - 1) % len(_step_done_ring)].record()
            cpu_step_ms = (time.perf_counter() - t_cpu_step0) * 1000.0

            if is_gmoe_tel_step and gmoe_packed_counts is not None:
                assert compute_gmoe_telemetry is not None
                gmoe_tel_step = compute_gmoe_telemetry(gmoe_layers, gmoe_packed_counts)
                if gmoe_window_counts is not None and gmoe_window_counts.numel() > 0:
                    _wc = gmoe_window_counts.float()
                    _wact = _wc.sum(dim=-1) > 0
                    if bool(_wact.any().item()):
                        gmoe_tel_step["gmoe_window_dead_pct"] = float(
                            100.0 * (_wc == 0).float().mean(dim=-1)[_wact].mean().item()
                        )
                    if step % 50 == 0:
                        gmoe_window_counts.zero_()
                if gmoe_zloss_accum is None:
                    gmoe_tel_step.setdefault("gmoe_zloss", 0.0)

            pending.append(
                _PendingVOSStep(
                    step=step,
                    cur_lr=cur_lr,
                    is_profile_allreduce=is_profile_allreduce,
                    is_log_step=is_log_step,
                    cpu_data_ms=cpu_data_ms,
                    data_evs=data_evs,
                    fwd_evs=fwd_evs,
                    bwd_evs=bwd_evs,
                    opt_evs=opt_evs,
                    ema_evs=ema_evs,
                    step_evs=step_evs,
                    cpu_fwd_ms=cpu_fwd_ms,
                    cpu_bwd_ms=cpu_bwd_ms,
                    cpu_opt_ms=cpu_opt_ms,
                    cpu_ema_ms=cpu_ema_ms,
                    cpu_step_ms=cpu_step_ms,
                    standalone_ar_ms=standalone_ar_ms,
                    loss_tensor=loss_accum,
                    grad_norm_tensor=grad_norm_slot,
                    update_rms_tensor=update_rms_t,
                    opt_resolver=opt_resolver,
                    target_hw=int(cur_target_hw),
                    target_t=int(cur_target_t if use_t16_this_step else clip_t),
                    target_mbs=int(cur_target_mbs),
                    step_clips=int(step_clips),
                    step_frames=int(step_frames),
                    sprint_active=bool(sprint_active),
                    has_detailed_timing=True,
                    is_profiled_opt=profile_opt_this_step,
                    gmoe_telemetry=gmoe_tel_step,
                    gmoe_zloss_tensor=(gmoe_zloss_accum if is_gmoe_tel_step else None),
                    gmoe_telemetry_only=bool(is_gmoe_tel_step and not is_log_step),
                )
            )

            # Fix #309 per-step CUDA-sync + NCCL barrier bug: only flush on log/eval/profile/self_calib/batch-10
            # until rank 0 broadcasts `per_step_budget_poll=True` inside the final ~3-5s of `time_budget_s`!
            # (`should_flush` was pre-computed above before optimizer.step_async for W3-4 safety!)
            if should_flush:
                if use_cuda:
                    torch.cuda.synchronize()
                seg_elapsed = time.perf_counter() - seg_wall_start
                _flush_pending(seg_elapsed)

                # In-loop SelfCalibratingStepBudget Check 1 & Check 2 with rank-0 `dist.broadcast` (`#591` / `#612`)!
                # Uses `active_s` (excluding one-time cold Inductor JIT spikes) so 30s/120s/600s budgets never starve!
                if is_self_calib_c1 and self_calib is not None:
                    n_st = len(prog_stages_3d)
                    bcast_vec = torch.zeros(n_st + 1, device=ctx.device, dtype=torch.int64)
                    active_s_c1 = 0.0
                    jit_s_c1 = 0.0
                    med_ms_s1 = 150.0
                    if ctx.is_main:
                        active_s_c1, jit_s_c1 = self_calib.compute_active_and_jit()
                        med_ms_s1 = self_calib.steady_ms_for_key(
                            prog_stages_3d[0][0],
                            prog_stages_3d[0][1],
                            target_mbs=prog_stage_mbs[0],
                            default_ms=150.0,
                            window=15,
                        )
                        est_tot, ends_list = self_calib.update_check1(
                            step=step, elapsed_wall_s=active_s_c1, ms_s1=med_ms_s1
                        )
                        bcast_vec[0] = int(est_tot)
                        for idx_e, ev_st in enumerate(ends_list):
                            bcast_vec[1 + idx_e] = int(ev_st)
                    if ctx.is_distributed:
                        dist.broadcast(bcast_vec, src=0)
                    total_steps = int(bcast_vec[0].item())
                    pinned_stage_ends = [int(bcast_vec[1 + i].item()) for i in range(n_st)]
                    self_calib.stage_end_steps = list(pinned_stage_ends)
                    self_calib.check1_done = True
                    if ctx.is_main:
                        print(
                            f"[self-calib C1] step={step} active={active_s_c1:.1f}s jit={jit_s_c1:.1f}s "
                            f"wall={cum_train_wall_s:.1f}s ms_s1={med_ms_s1:.1f}ms -> "
                            f"total_steps={total_steps} stage_ends={pinned_stage_ends}",
                            flush=True,
                        )
                    if step == total_steps and not args.skip_final_eval:
                        should_eval = True

                if is_self_calib_c2 and self_calib is not None:
                    n_st_c2 = len(prog_stages_3d)
                    bcast_c2 = torch.zeros(n_st_c2 + 1, device=ctx.device, dtype=torch.int64)
                    active_s_c2 = 0.0
                    jit_s_c2 = 0.0
                    med_ms_f = 180.0
                    if ctx.is_main:
                        f_hw, f_t, _ = prog_stages_3d[c2_stage_idx]
                        active_s_c2, jit_s_c2 = self_calib.compute_active_and_jit()
                        med_ms_f = self_calib.steady_ms_mean_for_key(
                            f_hw,
                            f_t,
                            target_mbs=prog_stage_mbs[c2_stage_idx],
                            default_ms=180.0,
                            window=self_calib.check2_window,
                        )
                        locked_tot = self_calib.update_check2(
                            step=step, elapsed_wall_s=active_s_c2, ms_final=med_ms_f, stage_idx=c2_stage_idx
                        )
                        bcast_c2[0] = int(locked_tot)
                        ends_c2 = self_calib.stage_end_steps or [int(locked_tot)] * n_st_c2
                        for idx_e, ev_st in enumerate(ends_c2[:n_st_c2]):
                            bcast_c2[1 + idx_e] = int(ev_st)
                    if ctx.is_distributed:
                        dist.broadcast(bcast_c2, src=0)
                    total_steps = int(bcast_c2[0].item())
                    pinned_stage_ends = [int(bcast_c2[1 + i].item()) for i in range(n_st_c2)]
                    self_calib.stage_end_steps = list(pinned_stage_ends)
                    self_calib.final_total_steps = total_steps
                    self_calib.check2_done = True
                    if ctx.is_main:
                        print(
                            f"[self-calib C2] step={step} active={active_s_c2:.1f}s jit={jit_s_c2:.1f}s "
                            f"wall={cum_train_wall_s:.1f}s ms_final={med_ms_f:.1f}ms -> "
                            f"locked final_total_steps={total_steps} stage_ends={pinned_stage_ends}",
                            flush=True,
                        )
                    if step >= total_steps and not args.skip_final_eval:
                        should_eval = True

                if is_self_calib_c3 and self_calib is not None:
                    bcast_c3 = torch.zeros(1, device=ctx.device, dtype=torch.int64)
                    active_s_c3 = 0.0
                    jit_s_c3 = 0.0
                    med_ms_s4 = 280.0
                    med_ms_t8: float | None = None
                    if ctx.is_main:
                        f_hw3, f_t3, _ = prog_stages_3d[-1]
                        active_s_c3, jit_s_c3 = self_calib.compute_active_and_jit()
                        med_ms_s4 = self_calib.steady_ms_for_key(
                            f_hw3,
                            f_t3,
                            target_mbs=prog_stage_mbs[-1],
                            default_ms=(280.0 if f_t3 > clip_t else 260.0),
                            window=8,
                        )
                        if f_t3 > clip_t and t16_t8_interleave_prob > 0.0:
                            med_ms_t8 = self_calib.steady_ms_for_key(
                                f_hw3,
                                int(clip_t),
                                target_mbs=prog_stage_mbs[-1],
                                default_ms=med_ms_s4 / 1.74,
                                window=10,
                            )
                        locked_c3 = self_calib.update_check3(
                            step=step,
                            elapsed_wall_s=active_s_c3,
                            ms_stage4=med_ms_s4,
                            ms_t8=med_ms_t8,
                            already_in_bf16_cd=bool(fp8_enabled and not fp8_active),
                        )
                        bcast_c3[0] = int(locked_c3)
                    if ctx.is_distributed:
                        dist.broadcast(bcast_c3, src=0)
                    total_steps = int(bcast_c3[0].item())
                    if pinned_stage_ends is not None:
                        pinned_stage_ends[-1] = total_steps
                    self_calib.final_total_steps = total_steps
                    self_calib.check3_done = True
                    if ctx.is_main:
                        t8_msg = (
                            f" ms_t8={med_ms_t8:.1f}ms (p_inter={t16_t8_interleave_prob:.2f})"
                            if med_ms_t8 is not None
                            else ""
                        )
                        print(
                            f"[self-calib C3] step={step} active={active_s_c3:.1f}s jit={jit_s_c3:.1f}s "
                            f"wall={cum_train_wall_s:.1f}s ms_s4={med_ms_s4:.1f}ms{t8_msg} -> "
                            f"locked final_total_steps={total_steps}",
                            flush=True,
                        )
                    if step >= total_steps and not args.skip_final_eval:
                        should_eval = True

                budget_hit = False
                if time_budget_s > 0.0 and step < total_steps:
                    if ctx.is_main:
                        is_hit = cum_train_wall_s >= time_budget_s
                        flush_span = max(1, min(10, int(args.log_every)))
                        step_s_est = cum_train_wall_s / max(1, completed_steps)
                        ts_cur = timing_stats.summarize()
                        if "step_total_ms" in ts_cur and "mean" in ts_cur["step_total_ms"]:
                            step_s_est = float(ts_cur["step_total_ms"]["mean"]) / 1000.0
                        poll_margin_s = max(5.0, 2.5 * flush_span * max(step_s_est, 0.02))
                        is_near = (cum_train_wall_s + poll_margin_s) >= time_budget_s
                        budget_flags = torch.tensor(
                            [1 if is_hit else 0, 1 if is_near else 0],
                            device=ctx.device,
                            dtype=torch.int32,
                        )
                    else:
                        budget_flags = torch.zeros(2, device=ctx.device, dtype=torch.int32)
                    if ctx.is_distributed:
                        dist.broadcast(budget_flags, src=0)
                    budget_hit = bool(budget_flags[0].item())
                    per_step_budget_poll = bool(budget_flags[1].item())
                    if budget_hit:
                        stopped_by_time_budget = True
                        if not args.skip_final_eval:
                            should_eval = True

                if should_eval:
                    is_final_eval_now = bool(budget_hit or step >= total_steps)
                    last_eval_entry = _run_full_eval(
                        step,
                        cum_clips_seen,
                        cum_train_wall_s,
                        frames_seen=cum_frames_seen,
                        clear_cache_after=is_final_eval_now,
                    )
                    val_history.append({k: v for k, v in last_eval_entry.items() if k != "event"})
                    if use_cuda:
                        torch.cuda.synchronize()
                    if ctx.is_distributed:
                        dist.barrier()

                if budget_hit:
                    if ctx.is_main:
                        print(
                            f"[budget] reached time_budget_s={time_budget_s:.2f}s at "
                            f"step={step}/{total_steps} (wall_s={cum_train_wall_s:.2f}s)",
                            flush=True,
                        )
                    break

                # Gen 10B Fork-After-Rewind (`#979`): save a resumable fork (excluded from train wall).
                if (
                    is_fork_save_step
                    and (not fork_saved)
                    and step < total_steps
                    and (float(step) / float(max(1, total_steps))) >= save_fork_frac
                ):
                    _save_fork_now(step, total_steps)
                    fork_saved = True

                seg_wall_start = time.perf_counter()

            step += 1

        # Ensure any deferred W3-4 trunk optimizer step is drained before final aggregation/eval/checkpoint
        _drain_deferred_trunk(zero_matrix_grads=False)

        # 5. Aggregate peak VRAM & build summary
        if use_cuda:
            vram_vec = torch.tensor(
                [
                    torch.cuda.max_memory_allocated(ctx.device) / (1024**3),
                    torch.cuda.max_memory_reserved(ctx.device) / (1024**3),
                ],
                device=ctx.device,
                dtype=torch.float64,
            )
            if ctx.is_distributed:
                dist.all_reduce(vram_vec, op=dist.ReduceOp.MAX)
            max_alloc_gb = float(vram_vec[0].item())
            max_res_gb = float(vram_vec[1].item())
        else:
            max_alloc_gb = 0.0
            max_res_gb = 0.0

        timing_summary = timing_stats.summarize()
        iso_calibration: dict[str, Any] | None = None
        if calibrate_budget_s > 0.0 and "step_total_ms" in timing_summary:
            st_stats = timing_summary["step_total_ms"]
            steady_ms = float(st_stats.get("p50", st_stats["mean"]))
            steady_s = max(steady_ms / 1000.0, 1e-6)
            warmup_overhead_s = max(0.0, warmup_wall_s - warmup_timing * steady_s)
            avail_s = max(steady_s, calibrate_budget_s - warmup_overhead_s)
            rec_steps = max(1, int(math.floor(avail_s / steady_s)))
            iso_calibration = {
                "target_budget_s": calibrate_budget_s,
                "steady_step_ms": steady_ms,
                "steady_step_mean_ms": float(st_stats["mean"]),
                "warmup_timing_steps": warmup_timing,
                "warmup_overhead_s": warmup_overhead_s,
                "recommended_steps": rec_steps,
                "projected_clips": rec_steps * clips_per_step,
                "projected_frames": rec_steps * frames_per_step,
            }
            if ctx.is_main:
                print(
                    f"[calibrate] target_budget={calibrate_budget_s:.1f}s "
                    f"steady={steady_ms:.2f}ms warmup_overhead={warmup_overhead_s:.2f}s "
                    f"-> recommended_steps={rec_steps} ({rec_steps * clips_per_step:,} clips)",
                    flush=True,
                )

        # Optional end-of-training evaluation on extra frozen validation manifest (strictly outside cum_train_wall_s!)
        extra_eval_entry: dict[str, Any] | None = None
        if extra_val_loader is not None and not args.skip_final_eval:
            extra_eval_entry = _run_full_eval(
                completed_steps,
                cum_clips_seen,
                cum_train_wall_s,
                frames_seen=cum_frames_seen,
                loader=extra_val_loader,
                ds_names=extra_val_dataset_names,
                event_name="extra_eval",
                tag="extra_eval",
                clear_cache_after=True,
            )
            if use_cuda:
                torch.cuda.synchronize()
            if ctx.is_distributed:
                dist.barrier()

        if args.save_checkpoint:
            # Ensure exact FP32 master weights on all ranks before saving raw rank-0 state_dict (`#599`),
            # and execute sharded `ema.swap_in()` collectively across all ranks to avoid any DDP barrier mismatch!
            if shard_opt and sharding is not None and hasattr(sharding, "sync_parameters"):
                try:
                    sharding.sync_parameters(comm_dtype=torch.float32)
                except TypeError:
                    sharding.sync_parameters()
            ckpt_payload: dict[str, Any] | None = None
            if ctx.is_main:
                ckpt_payload = {
                    "model_preset": args.model_preset,
                    "model_config": model_cfg.to_dict(),
                    "model_state_dict": unwrap_vos_model(raw_model).state_dict(),
                    "step": completed_steps,
                    "dataset_version": dataset_version,
                }
            if ema is not None and last_eval_entry is not None and "best_ema_decay" in last_eval_entry:
                best_d = last_eval_entry["best_ema_decay"]
                best_ind_jf = float(last_eval_entry.get("ema_val_jf", -1.0))
                best_soup_jf = last_eval_entry.get("shadow_soup_best_jf")
                best_soup_recipe_raw = last_eval_entry.get("shadow_soup_best_recipe")
                # `[G12-P1-2]`: export winning shadow soup (weights + `_GMoEBufferShadow` `route_bias`)
                # collectively across all ranks whenever `in_eval_shadow_soup` beats the best individual EMA/SWA!
                use_soup_ckpt = bool(
                    best_soup_recipe_raw
                    and best_soup_jf is not None
                    and float(best_soup_jf) > best_ind_jf
                )
                if use_soup_ckpt:
                    soup_recipe = [(k, float(w)) for k, w in best_soup_recipe_raw]
                    export_ctx = _swap_in_ema_linear_combination(ema, soup_recipe)
                else:
                    export_ctx = ema.swap_in(best_d)
                with export_ctx:
                    if ctx.is_main and ckpt_payload is not None:
                        ckpt_payload["best_ema_decay"] = (
                            str(last_eval_entry.get("shadow_soup_best_name", "shadow_soup"))
                            if use_soup_ckpt
                            else best_d
                        )
                        if use_soup_ckpt:
                            ckpt_payload["best_ema_individual_decay"] = best_d
                            ckpt_payload["shadow_soup_best_recipe"] = best_soup_recipe_raw
                        ckpt_payload["ema_state_dict"] = {
                            k: v.detach().to("cpu", copy=True) for k, v in unwrap_vos_model(raw_model).state_dict().items()
                        }
            if ctx.is_main and ckpt_payload is not None:
                torch.save(ckpt_payload, run_dir / "checkpoint.pt")

        grad_clip_frac = float(grad_clip_hits) / float(grad_clip_total) if grad_clip_total > 0 else 0.0
        mean_upd_rms = (
            float(sum(update_rms_samples) / len(update_rms_samples)) if update_rms_samples else None
        )

        active_train_wall_s, compile_jit_s = jit_tracker.compute_active_and_jit()
        active_train_wall_s = float(active_train_wall_s) + float(fork_active_s_offset)
        compile_jit_s = float(compile_jit_s) + float(fork_jit_s_offset)
        results_dict: dict[str, Any] = {
            "final_train_loss": last_train_loss,
            "train_wall_clock_s": round(cum_train_wall_s, 4),
            "active_train_wall_s": round(active_train_wall_s, 4),
            "compile_jit_s": round(compile_jit_s, 4),
            "completed_steps": completed_steps,
            "stopped_by_time_budget": stopped_by_time_budget,
            "peak_vram_allocated_gb": round(max_alloc_gb, 3),
            "peak_vram_reserved_gb": round(max_res_gb, 3),
            "val_history": val_history,
            "loss_spike_count": int(loss_spike_count),
            "grad_clip_frac": grad_clip_frac,
            "update_rms_ratio": mean_upd_rms,
        }
        if last_gmoe_telemetry is not None:
            results_dict["gmoe_telemetry"] = dict(last_gmoe_telemetry)
        if last_eval_entry is not None:
            results_dict["final_val_raw"] = last_eval_entry["raw"]
            results_dict["final_val_jf"] = last_eval_entry["val_jf"]
            results_dict["final_val_j"] = last_eval_entry["val_j"]
            results_dict["final_val_f"] = last_eval_entry["val_f"]
            results_dict["final_val_loss"] = last_eval_entry["val_loss"]
            if "val_wall_s" in last_eval_entry:
                results_dict["final_val_wall_s"] = last_eval_entry["val_wall_s"]
            if "occ_gated_jf" in last_eval_entry["raw"]:
                results_dict["final_val_occ_gated_jf"] = last_eval_entry["raw"]["occ_gated_jf"]
            if "best_occ_gated_jf" in last_eval_entry["raw"]:
                results_dict["final_val_best_occ_gate_thresh"] = last_eval_entry["raw"]["best_occ_gate_thresh"]
                results_dict["final_val_best_occ_gated_jf"] = last_eval_entry["raw"]["best_occ_gated_jf"]
            if "best_joint_gated_jf" in last_eval_entry["raw"]:
                results_dict["final_val_best_joint_gamma"] = last_eval_entry["raw"]["best_joint_gamma"]
                results_dict["final_val_best_joint_gated_jf"] = last_eval_entry["raw"]["best_joint_gated_jf"]
                results_dict["final_val_joint_gated_by_gamma"] = {
                    k: v["J_and_F"] for k, v in last_eval_entry["raw"]["joint_gated_by_gamma"].items()
                }
            if "hmm_bayes_best_jf" in last_eval_entry["raw"]:
                results_dict["final_val_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["hmm_bayes_best_gamma"]
                results_dict["final_val_hmm_bayes_best_jf"] = last_eval_entry["raw"]["hmm_bayes_best_jf"]
                results_dict["final_val_hmm_bayes_by_gamma"] = {
                    k: v["J_and_F"] for k, v in last_eval_entry["raw"]["hmm_bayes_by_gamma"].items()
                }
                results_dict["hmm_bayes_best_gamma"] = last_eval_entry["raw"]["hmm_bayes_best_gamma"]
                results_dict["hmm_bayes_best_jf"] = last_eval_entry["raw"]["hmm_bayes_best_jf"]
            if "viterbi_jf" in last_eval_entry["raw"]:
                results_dict["final_val_viterbi_jf"] = last_eval_entry["raw"]["viterbi_jf"]
            if "sam2long_jf" in last_eval_entry["raw"]:
                results_dict["final_val_sam2long_jf"] = last_eval_entry["raw"]["sam2long_jf"]
            if "sam2long_hmm_bayes_jf" in last_eval_entry["raw"]:
                results_dict["final_val_sam2long_hmm_bayes_jf"] = last_eval_entry["raw"]["sam2long_hmm_bayes_jf"]
                results_dict["final_val_sam2long_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["sam2long_hmm_bayes_best_gamma"]
            if "roi_zoom_jf" in last_eval_entry["raw"]:
                results_dict["final_val_roi_zoom_jf"] = last_eval_entry["raw"]["roi_zoom_jf"]
            if "roi_zoom_hmm_bayes_jf" in last_eval_entry["raw"]:
                results_dict["final_val_roi_zoom_hmm_bayes_jf"] = last_eval_entry["raw"]["roi_zoom_hmm_bayes_jf"]
                results_dict["final_val_roi_zoom_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["roi_zoom_hmm_bayes_best_gamma"]
            if "composed_s2l_rz_jf" in last_eval_entry["raw"]:
                results_dict["final_val_composed_s2l_rz_jf"] = last_eval_entry["raw"]["composed_s2l_rz_jf"]
            if "composed_s2l_rz_hmm_bayes_jf" in last_eval_entry["raw"]:
                results_dict["final_val_composed_s2l_rz_hmm_bayes_jf"] = last_eval_entry["raw"]["composed_s2l_rz_hmm_bayes_jf"]
                results_dict["final_val_composed_s2l_rz_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["composed_s2l_rz_hmm_bayes_best_gamma"]
            if "tta_hflip_jf" in last_eval_entry["raw"]:
                results_dict["final_val_tta_hflip_jf"] = last_eval_entry["raw"]["tta_hflip_jf"]
            if "tta_hflip_hmm_bayes_jf" in last_eval_entry["raw"]:
                results_dict["final_val_tta_hflip_hmm_bayes_jf"] = last_eval_entry["raw"]["tta_hflip_hmm_bayes_jf"]
                results_dict["final_val_tta_hflip_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["tta_hflip_hmm_bayes_best_gamma"]
            if "tta_hflip_composed_s2l_rz_jf" in last_eval_entry["raw"]:
                results_dict["final_val_tta_hflip_composed_s2l_rz_jf"] = last_eval_entry["raw"]["tta_hflip_composed_s2l_rz_jf"]
            if "tta_hflip_composed_s2l_rz_hmm_bayes_jf" in last_eval_entry["raw"]:
                results_dict["final_val_tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = last_eval_entry["raw"]["tta_hflip_composed_s2l_rz_hmm_bayes_jf"]
                results_dict["final_val_tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"] = last_eval_entry["raw"]["tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"]
            for _v3_k in (
                "eval_v3_hmm_v2_jf",
                "eval_v3_roi_v3_jf",
                "eval_v3_composed_jf",
                "eval_v3_tta_jf",
                "eval_v3_tta_hmm_v2_jf",
                "eval_v3_tta_composed_jf",
                "ms640_tta_jf",
                "ms640_tta_composed_jf",
                "ms640_tta_composed_s2l_rz_hmm_best",
                "eval_v3_ms640_hmm_v2_jf",
                "eval_v3_ms640_std_hmm_jf",
            ):
                if _v3_k in last_eval_entry["raw"]:
                    results_dict[f"final_val_{_v3_k}"] = last_eval_entry["raw"][_v3_k]
            if "ema" in last_eval_entry:
                results_dict["final_val_ema"] = last_eval_entry["ema"]
                results_dict["final_ema_val_jf"] = last_eval_entry["ema_val_jf"]
                results_dict["final_ema_val_j"] = last_eval_entry["ema_val_j"]
                results_dict["final_ema_val_f"] = last_eval_entry["ema_val_f"]
                results_dict["final_ema_val_loss"] = last_eval_entry["ema_val_loss"]
                results_dict["best_ema_decay"] = last_eval_entry["best_ema_decay"]
                if "swa_val_by_key" in last_eval_entry:
                    results_dict["final_swa_val_by_key"] = {
                        k: v["J_and_F"] for k, v in last_eval_entry["swa_val_by_key"].items()
                    }
                    results_dict["best_swa_jf"] = last_eval_entry["best_swa_jf"]
                    results_dict["best_swa_key"] = last_eval_entry["best_swa_key"]
                    results_dict["best_swa_frac"] = last_eval_entry.get("best_swa_frac")
                    if "best_swa_tail_frac" in last_eval_entry:
                        results_dict["best_swa_tail_frac"] = last_eval_entry["best_swa_tail_frac"]
                if "occ_gated_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_occ_gated_jf"] = last_eval_entry["ema"]["occ_gated_jf"]
                if "best_occ_gated_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_best_occ_gate_thresh"] = last_eval_entry["ema"]["best_occ_gate_thresh"]
                    results_dict["final_ema_best_occ_gated_jf"] = last_eval_entry["ema"]["best_occ_gated_jf"]
                    results_dict["final_ema_occ_gated_by_thresh"] = {
                        k: v["J_and_F"] for k, v in last_eval_entry["ema"]["occ_gated_by_thresh"].items()
                    }
                if "best_joint_gated_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_best_joint_gamma"] = last_eval_entry["ema"]["best_joint_gamma"]
                    results_dict["final_ema_best_joint_gated_jf"] = last_eval_entry["ema"]["best_joint_gated_jf"]
                    results_dict["final_ema_joint_gated_by_gamma"] = {
                        k: v["J_and_F"] for k, v in last_eval_entry["ema"]["joint_gated_by_gamma"].items()
                    }
                if "hmm_bayes_best_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["hmm_bayes_best_gamma"]
                    results_dict["final_ema_hmm_bayes_best_jf"] = last_eval_entry["ema"]["hmm_bayes_best_jf"]
                    results_dict["final_ema_hmm_bayes_by_gamma"] = {
                        k: v["J_and_F"] for k, v in last_eval_entry["ema"]["hmm_bayes_by_gamma"].items()
                    }
                    results_dict["hmm_bayes_best_gamma"] = last_eval_entry["ema"]["hmm_bayes_best_gamma"]
                    results_dict["hmm_bayes_best_jf"] = last_eval_entry["ema"]["hmm_bayes_best_jf"]
                if "viterbi_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_viterbi_jf"] = last_eval_entry["ema"]["viterbi_jf"]
                if "sam2long_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_sam2long_jf"] = last_eval_entry["ema"]["sam2long_jf"]
                if "sam2long_hmm_bayes_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_sam2long_hmm_bayes_jf"] = last_eval_entry["ema"]["sam2long_hmm_bayes_jf"]
                    results_dict["final_ema_sam2long_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["sam2long_hmm_bayes_best_gamma"]
                if "roi_zoom_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_roi_zoom_jf"] = last_eval_entry["ema"]["roi_zoom_jf"]
                if "roi_zoom_hmm_bayes_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_roi_zoom_hmm_bayes_jf"] = last_eval_entry["ema"]["roi_zoom_hmm_bayes_jf"]
                    results_dict["final_ema_roi_zoom_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["roi_zoom_hmm_bayes_best_gamma"]
                if "composed_s2l_rz_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_composed_s2l_rz_jf"] = last_eval_entry["ema"]["composed_s2l_rz_jf"]
                if "composed_s2l_rz_hmm_bayes_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_composed_s2l_rz_hmm_bayes_jf"] = last_eval_entry["ema"]["composed_s2l_rz_hmm_bayes_jf"]
                    results_dict["final_ema_composed_s2l_rz_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["composed_s2l_rz_hmm_bayes_best_gamma"]
                if "tta_hflip_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_tta_hflip_jf"] = last_eval_entry["ema"]["tta_hflip_jf"]
                if "tta_hflip_hmm_bayes_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_tta_hflip_hmm_bayes_jf"] = last_eval_entry["ema"]["tta_hflip_hmm_bayes_jf"]
                    results_dict["final_ema_tta_hflip_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["tta_hflip_hmm_bayes_best_gamma"]
                if "tta_hflip_composed_s2l_rz_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_tta_hflip_composed_s2l_rz_jf"] = last_eval_entry["ema"]["tta_hflip_composed_s2l_rz_jf"]
                if "tta_hflip_composed_s2l_rz_hmm_bayes_jf" in last_eval_entry["ema"]:
                    results_dict["final_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = last_eval_entry["ema"]["tta_hflip_composed_s2l_rz_hmm_bayes_jf"]
                    results_dict["final_ema_tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"] = last_eval_entry["ema"]["tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"]
                for _v3_k in (
                    "eval_v3_hmm_v2_jf",
                    "eval_v3_roi_v3_jf",
                    "eval_v3_composed_jf",
                    "eval_v3_tta_jf",
                    "eval_v3_tta_hmm_v2_jf",
                    "eval_v3_tta_composed_jf",
                    "ms640_tta_jf",
                    "ms640_tta_composed_jf",
                    "ms640_tta_composed_s2l_rz_hmm_best",
                    "eval_v3_ms640_hmm_v2_jf",
                    "eval_v3_ms640_std_hmm_jf",
                ):
                    if _v3_k in last_eval_entry["ema"]:
                        results_dict[f"final_ema_{_v3_k}"] = last_eval_entry["ema"][_v3_k]
                if "shadow_soup_best_jf" in last_eval_entry:
                    results_dict["shadow_soup_best_name"] = last_eval_entry["shadow_soup_best_name"]
                    results_dict["shadow_soup_best_jf"] = last_eval_entry["shadow_soup_best_jf"]
                    results_dict["shadow_soup_best_metrics"] = last_eval_entry["shadow_soup_best_metrics"]
                    results_dict["shadow_soup_by_name"] = {
                        k: v["J_and_F"] for k, v in last_eval_entry["shadow_soup_by_name"].items()
                    }
        if iso_calibration is not None:
            results_dict["iso_time_calibration"] = iso_calibration
        if extra_eval_entry is not None:
            _scalar_val_keys = {
                "J",
                "F",
                "J_and_F",
                "occ_acc",
                "occ_f1",
                "val_loss",
                "num_clips",
                "num_frames",
                "per_dataset",
                "occ_gated",
                "occ_gated_jf",
                "occ_gated_by_thresh",
                "best_occ_gate_thresh",
                "best_occ_gated_jf",
                "joint_gated_by_gamma",
                "best_joint_gamma",
                "best_joint_gated_jf",
                "hmm_bayes_stay",
                "hmm_bayes_stay_vis",
                "hmm_bayes_stay_abs",
                "hmm_bayes_tau_vis",
                "hmm_bayes_by_gamma",
                "hmm_bayes_best_gamma",
                "hmm_bayes_best_jf",
                "viterbi",
                "viterbi_jf",
                "sam2long",
                "sam2long_jf",
                "sam2long_hmm_bayes",
                "sam2long_hmm_bayes_jf",
                "sam2long_hmm_bayes_best_gamma",
                "sam2long_hmm_bayes_by_gamma",
                "roi_zoom",
                "roi_zoom_jf",
                "roi_zoom_mode",
                "roi_zoom_hmm_bayes",
                "roi_zoom_hmm_bayes_jf",
                "roi_zoom_hmm_bayes_best_gamma",
                "roi_zoom_hmm_bayes_by_gamma",
                "composed_s2l_rz",
                "composed_s2l_rz_jf",
                "composed_s2l_rz_area_thresh",
                "composed_s2l_rz_s2l_min_area",
                "composed_s2l_rz_hmm_bayes",
                "composed_s2l_rz_hmm_bayes_jf",
                "composed_s2l_rz_hmm_bayes_best_gamma",
                "composed_s2l_rz_hmm_bayes_by_gamma",
                "tta_hflip",
                "tta_hflip_jf",
                "tta_hflip_mode",
                "tta_hflip_hmm_bayes",
                "tta_hflip_hmm_bayes_jf",
                "tta_hflip_hmm_bayes_best_gamma",
                "tta_hflip_hmm_bayes_by_gamma",
                "tta_hflip_composed_s2l_rz",
                "tta_hflip_composed_s2l_rz_jf",
                "tta_hflip_composed_s2l_rz_hmm_bayes",
                "tta_hflip_composed_s2l_rz_hmm_bayes_jf",
                "tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma",
                "tta_hflip_composed_s2l_rz_hmm_bayes_by_gamma",
                "eval_v3_hmm_v2",
                "eval_v3_hmm_v2_jf",
                "eval_v3_hmm_v2_best_gamma",
                "eval_v3_hmm_v2_by_gamma",
                "eval_v3_roi_v3",
                "eval_v3_roi_v3_jf",
                "eval_v3_composed_raw",
                "eval_v3_composed_raw_jf",
                "eval_v3_composed",
                "eval_v3_composed_jf",
                "eval_v3_composed_best_gamma",
                "eval_v3_composed_by_gamma",
                "eval_v3_tta",
                "eval_v3_tta_jf",
                "eval_v3_tta_fusion",
                "eval_v3_tta_hmm_v2",
                "eval_v3_tta_hmm_v2_jf",
                "eval_v3_tta_hmm_v2_best_gamma",
                "eval_v3_tta_hmm_v2_by_gamma",
                "eval_v3_tta_composed_raw",
                "eval_v3_tta_composed_raw_jf",
                "eval_v3_tta_composed",
                "eval_v3_tta_composed_jf",
                "eval_v3_tta_composed_best_gamma",
                "eval_v3_tta_composed_by_gamma",
                "ms640_tta",
                "ms640_tta_jf",
                "ms640_tta_composed",
                "ms640_tta_composed_jf",
                "ms640_tta_composed_hmm",
                "ms640_tta_composed_by_gamma",
                "ms640_tta_composed_best_gamma",
                "ms640_tta_composed_s2l_rz_hmm_best",
                "eval_v3_ms640_hmm_v2",
                "eval_v3_ms640_hmm_v2_jf",
                "eval_v3_ms640_hmm_v2_best_gamma",
                "eval_v3_ms640_hmm_v2_by_gamma",
                "eval_v3_ms640_std_hmm",
                "eval_v3_ms640_std_hmm_jf",
                "eval_v3_ms640_std_hmm_best_gamma",
                "eval_v3_ms640_std_hmm_by_gamma",
            }
            extra_raw = extra_eval_entry["raw"]
            results_dict["extra_val_manifest"] = extra_val_manifest_path
            results_dict["extra_val_sha256"] = extra_val_manifest_sha256
            results_dict["extra_val_raw"] = extra_raw
            results_dict["extra_val_raw_jf"] = extra_eval_entry["val_jf"]
            results_dict["extra_val_raw_j"] = extra_eval_entry["val_j"]
            if "val_wall_s" in extra_eval_entry:
                results_dict["extra_val_wall_s"] = extra_eval_entry["val_wall_s"]
            results_dict["extra_val_raw_f"] = extra_eval_entry["val_f"]
            results_dict["extra_val_loss"] = extra_eval_entry["val_loss"]
            results_dict["extra_val_per_domain_raw"] = {
                k: v for k, v in extra_raw.items() if k not in _scalar_val_keys
            }
            if "hmm_bayes_best_jf" in extra_raw:
                results_dict["extra_val_raw_hmm_bayes_best_gamma"] = extra_raw["hmm_bayes_best_gamma"]
                results_dict["extra_val_raw_hmm_bayes_best_jf"] = extra_raw["hmm_bayes_best_jf"]
                results_dict["extra_val_raw_hmm_bayes_by_gamma"] = {
                    k: v["J_and_F"] for k, v in extra_raw["hmm_bayes_by_gamma"].items()
                }
            if "sam2long_hmm_bayes_jf" in extra_raw:
                results_dict["extra_val_raw_sam2long_hmm_bayes_jf"] = extra_raw["sam2long_hmm_bayes_jf"]
            if "roi_zoom_jf" in extra_raw:
                results_dict["extra_val_raw_roi_zoom_jf"] = extra_raw["roi_zoom_jf"]
            if "roi_zoom_hmm_bayes_jf" in extra_raw:
                results_dict["extra_val_raw_roi_zoom_hmm_bayes_jf"] = extra_raw["roi_zoom_hmm_bayes_jf"]
            if "composed_s2l_rz_jf" in extra_raw:
                results_dict["extra_val_raw_composed_s2l_rz_jf"] = extra_raw["composed_s2l_rz_jf"]
            if "composed_s2l_rz_hmm_bayes_jf" in extra_raw:
                results_dict["extra_val_raw_composed_s2l_rz_hmm_bayes_jf"] = extra_raw["composed_s2l_rz_hmm_bayes_jf"]
            if "tta_hflip_jf" in extra_raw:
                results_dict["extra_val_raw_tta_hflip_jf"] = extra_raw["tta_hflip_jf"]
            if "tta_hflip_hmm_bayes_jf" in extra_raw:
                results_dict["extra_val_raw_tta_hflip_hmm_bayes_jf"] = extra_raw["tta_hflip_hmm_bayes_jf"]
            if "tta_hflip_composed_s2l_rz_jf" in extra_raw:
                results_dict["extra_val_raw_tta_hflip_composed_s2l_rz_jf"] = extra_raw["tta_hflip_composed_s2l_rz_jf"]
            if "tta_hflip_composed_s2l_rz_hmm_bayes_jf" in extra_raw:
                results_dict["extra_val_raw_tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = extra_raw["tta_hflip_composed_s2l_rz_hmm_bayes_jf"]
            if "ema" in extra_eval_entry:
                extra_ema = extra_eval_entry["ema"]
                results_dict["extra_val_ema"] = extra_ema
                results_dict["extra_val_ema_jf"] = extra_eval_entry["ema_val_jf"]
                results_dict["extra_val_ema_j"] = extra_eval_entry["ema_val_j"]
                results_dict["extra_val_ema_f"] = extra_eval_entry["ema_val_f"]
                results_dict["extra_val_ema_loss"] = extra_eval_entry["ema_val_loss"]
                results_dict["extra_val_best_ema_decay"] = extra_eval_entry["best_ema_decay"]
                results_dict["extra_val_ema_by_decay"] = extra_eval_entry["ema_val_by_decay"]
                results_dict["extra_val_per_domain_ema"] = {
                    k: v for k, v in extra_ema.items() if k not in _scalar_val_keys
                }
                _m_macro_jf, _m_n_doms, _micro_jf = _compute_extra_val_summary_stats(extra_ema)
                if _m_macro_jf is not None:
                    results_dict["extra_val_ema_m24_jf"] = _m_macro_jf
                    results_dict["extra_val_ema_multi_clip_macro_jf"] = _m_macro_jf
                    results_dict["extra_val_ema_multi_clip_n_domains"] = _m_n_doms
                if _micro_jf is not None:
                    results_dict["extra_val_ema_micro_jf"] = _micro_jf
                if "best_joint_gated_jf" in extra_ema:
                    results_dict["extra_val_ema_best_joint_gamma"] = extra_ema["best_joint_gamma"]
                    results_dict["extra_val_ema_best_joint_gated_jf"] = extra_ema["best_joint_gated_jf"]
                    results_dict["extra_val_ema_joint_gated_by_gamma"] = {
                        k: v["J_and_F"] for k, v in extra_ema["joint_gated_by_gamma"].items()
                    }
                if "hmm_bayes_best_jf" in extra_ema:
                    results_dict["extra_val_ema_hmm_bayes_best_gamma"] = extra_ema["hmm_bayes_best_gamma"]
                    results_dict["extra_val_ema_hmm_bayes_best_jf"] = extra_ema["hmm_bayes_best_jf"]
                    results_dict["extra_val_ema_hmm_bayes_by_gamma"] = {
                        k: v["J_and_F"] for k, v in extra_ema["hmm_bayes_by_gamma"].items()
                    }
                    # Custom parity evaluated at Primary's best HMM-Bayes gamma
                    pri_hb_g = results_dict.get("hmm_bayes_best_gamma")
                    if pri_hb_g is not None:
                        gk = f"{float(pri_hb_g):g}"
                        if gk in extra_ema["hmm_bayes_by_gamma"]:
                            c_at_pg = float(extra_ema["hmm_bayes_by_gamma"][gk]["J_and_F"])
                            results_dict["extra_val_ema_hmm_bayes_at_primary_gamma_jf"] = c_at_pg
                            results_dict["extra_val_ema_hmm_bayes_delta_vs_ungated"] = round(
                                c_at_pg - float(extra_eval_entry["ema_val_jf"]), 6
                            )
                if "viterbi_jf" in extra_ema:
                    results_dict["extra_val_ema_viterbi_jf"] = extra_ema["viterbi_jf"]
                if "sam2long_jf" in extra_ema:
                    results_dict["extra_val_ema_sam2long_jf"] = extra_ema["sam2long_jf"]
                if "sam2long_hmm_bayes_jf" in extra_ema:
                    results_dict["extra_val_ema_sam2long_hmm_bayes_jf"] = extra_ema["sam2long_hmm_bayes_jf"]
                    results_dict["extra_val_ema_sam2long_hmm_bayes_best_gamma"] = extra_ema["sam2long_hmm_bayes_best_gamma"]
                if "roi_zoom_jf" in extra_ema:
                    results_dict["extra_val_ema_roi_zoom_jf"] = extra_ema["roi_zoom_jf"]
                if "roi_zoom_hmm_bayes_jf" in extra_ema:
                    results_dict["extra_val_ema_roi_zoom_hmm_bayes_jf"] = extra_ema["roi_zoom_hmm_bayes_jf"]
                    results_dict["extra_val_ema_roi_zoom_hmm_bayes_best_gamma"] = extra_ema["roi_zoom_hmm_bayes_best_gamma"]
                if "composed_s2l_rz_jf" in extra_ema:
                    results_dict["extra_val_ema_composed_s2l_rz_jf"] = extra_ema["composed_s2l_rz_jf"]
                if "composed_s2l_rz_hmm_bayes_jf" in extra_ema:
                    results_dict["extra_val_ema_composed_s2l_rz_hmm_bayes_jf"] = extra_ema["composed_s2l_rz_hmm_bayes_jf"]
                    results_dict["extra_val_ema_composed_s2l_rz_hmm_bayes_best_gamma"] = extra_ema["composed_s2l_rz_hmm_bayes_best_gamma"]
                if "tta_hflip_jf" in extra_ema:
                    results_dict["extra_val_ema_tta_hflip_jf"] = extra_ema["tta_hflip_jf"]
                if "tta_hflip_hmm_bayes_jf" in extra_ema:
                    results_dict["extra_val_ema_tta_hflip_hmm_bayes_jf"] = extra_ema["tta_hflip_hmm_bayes_jf"]
                    results_dict["extra_val_ema_tta_hflip_hmm_bayes_best_gamma"] = extra_ema["tta_hflip_hmm_bayes_best_gamma"]
                if "tta_hflip_composed_s2l_rz_jf" in extra_ema:
                    results_dict["extra_val_ema_tta_hflip_composed_s2l_rz_jf"] = extra_ema["tta_hflip_composed_s2l_rz_jf"]
                if "tta_hflip_composed_s2l_rz_hmm_bayes_jf" in extra_ema:
                    results_dict["extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_jf"] = extra_ema["tta_hflip_composed_s2l_rz_hmm_bayes_jf"]
                    results_dict["extra_val_ema_tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"] = extra_ema["tta_hflip_composed_s2l_rz_hmm_bayes_best_gamma"]
                for _v3_k in (
                    "eval_v3_hmm_v2_jf",
                    "eval_v3_roi_v3_jf",
                    "eval_v3_composed_jf",
                    "eval_v3_tta_jf",
                    "eval_v3_tta_hmm_v2_jf",
                    "eval_v3_tta_composed_jf",
                    "ms640_tta_jf",
                    "ms640_tta_composed_jf",
                    "ms640_tta_composed_s2l_rz_hmm_best",
                    "eval_v3_ms640_hmm_v2_jf",
                    "eval_v3_ms640_std_hmm_jf",
                ):
                    if _v3_k in extra_ema:
                        results_dict[f"extra_val_ema_{_v3_k}"] = extra_ema[_v3_k]
                if "shadow_soup_best_jf" in extra_eval_entry:
                    results_dict["extra_val_shadow_soup_best_name"] = extra_eval_entry["shadow_soup_best_name"]
                    results_dict["extra_val_shadow_soup_best_jf"] = extra_eval_entry["shadow_soup_best_jf"]
                    results_dict["extra_val_shadow_soup_best_metrics"] = extra_eval_entry["shadow_soup_best_metrics"]
                    results_dict["extra_val_shadow_soup_by_name"] = {
                        k: v["J_and_F"] for k, v in extra_eval_entry["shadow_soup_by_name"].items()
                    }
                if last_eval_entry is not None and "best_ema_decay" in last_eval_entry:
                    p_bd = last_eval_entry["best_ema_decay"]
                    pkey = f"{float(p_bd):g}" if isinstance(p_bd, (int, float)) else str(p_bd)
                    if pkey in extra_eval_entry["ema_val_by_decay"]:
                        pm = extra_eval_entry["ema_val_by_decay"][pkey]
                        results_dict["extra_val_ema_at_primary_decay"] = pm
                        results_dict["extra_val_ema_at_primary_decay_jf"] = pm["J_and_F"]

        summary: dict[str, Any] = {
            "run_name": args.run_name,
            "task": "sVOS",
            "model_preset": args.model_preset,
            "model_family": model_cfg.family,
            "model_config": model_cfg.to_dict(),
            "hyena_backend": hyena_backend,
            "optimizer": args.optimizer,
            "optimizer_kwargs": opt_kwargs,
            "shard_optimizer": shard_opt,
            "compile": bool(args.compile),
            "compile_mode": args.compile_mode if args.compile else None,
            "dtype": args.dtype,
            "fp8_linear": fp8_stats,
            "seed": int(args.seed),
            "git_commit": get_git_commit(Path("/home/catid/second")),
            "env": collect_env_metadata(ctx),
            "dataset": {
                "dataset_version": dataset_version,
                "dataset_weights": str(args.dataset_weights),
                "train_manifest": None if args.synthetic_smoke else str(args.train_manifest),
                "train_manifest_sha256": train_manifest_sha256,
                "val_manifest": None if args.synthetic_smoke else str(args.val_manifest),
                "val_manifest_sha256": val_manifest_sha256,
                "extra_val_manifest": extra_val_manifest_path,
                "extra_val_sha256": extra_val_manifest_sha256,
                "train_clips": train_clips_count,
                "val_clips": val_clips_count,
                "extra_val_clips": extra_val_clips_count,
                "clip_shape": [clip_t, clip_h, clip_w],
            },
            "model_params": {
                "total": total_params,
                "matrix_2d": matrix_param_count,
                "matrix_share_pct": round(100.0 * matrix_param_count / max(1, total_params), 2),
                "num_2d_matrices": len(partition.matrix_params),
                "owned_matrices_per_rank": [len(s) for s in sharding.specs_by_rank],
                "sharding_cubic_imbalance": round(cubic_imbal, 4),
                "sharding_numel_imbalance": round(numel_imbal, 4),
                "est_fwd_gflops_per_clip": round(est_fwd_flops_per_clip / 1e9, 2),
            },
            "training_config": {
                "steps": total_steps,
                "completed_steps": completed_steps,
                "warmup_steps": int(args.warmup_steps),
                "time_budget_s": time_budget_s,
                "self_calibrate_budget": self_calib_budget_s,
                "prog_res_stages": prog_res_stages_str or None,
                "prog_res_mbs": prog_res_mbs_str or None,
                "prog_stage_mbs": list(prog_stage_mbs),
                "prog_res_lr_mults": prog_res_lr_mults_str or None,
                "prog_stage_lr_mults": list(prog_stage_lr_mults),
                "swa_tail_fracs": swa_tail_fracs_list,
                "sharded_ema": bool(isinstance(ema, ShardedPowerModelEMA) and ema.is_sharded),
                "fused_zclip_pass1": zclip_pass1_fused,
                "compilable_vos_loss": isinstance(criterion, CompilableVOSLoss),
                "hmm_bayes_stay_vis": hmm_bayes_stay_vis,
                "hmm_bayes_stay_abs": hmm_bayes_stay_abs,
                "hmm_bayes_tau_vis": hmm_bayes_tau_vis,
                "static_graph_effective": eff_static_graph,
                "micro_batch_size": int(args.micro_batch_size),
                "grad_accum": int(args.grad_accum),
                "clips_per_step": clips_per_step,
                "frames_per_step": frames_per_step,
                "total_clips_seen": cum_clips_seen,
                "total_frames_seen": cum_frames_seen,
                "lr": float(args.lr),
                "aux_lr": aux_lr,
                "min_lr_ratio": float(args.min_lr_ratio),
                "lr_schedule": str(args.lr_schedule),
                "wsd_decay_frac": float(args.wsd_decay_frac),
                "wsd_decay_type": str(args.wsd_decay_type),
                "weight_decay": float(args.weight_decay),
                "embed_weight_decay": float(args.embed_weight_decay),
                "betas": [float(args.beta1), float(args.beta2)],
                "eps": float(args.eps),
                "grad_clip": float(args.grad_clip),
                "zclip": bool(getattr(args, "zclip", False)),
                "zclip_zmax": float(getattr(args, "zclip_zmax", 2.5)),
                "drop_path": float(getattr(args, "drop_path", 0.0)),
                "occ_detach_trunk": bool(getattr(args, "occ_detach_trunk", False)),
                "occ_gate_threshold": float(getattr(args, "occ_gate_threshold", 0.0)),
                "occ_gate_sweep": occ_gate_sweep,
                "occ_joint_gamma_sweep": occ_joint_gamma_sweep,
                "eval_viterbi": eval_viterbi,
                "eval_hmm_bayes": eval_hmm_bayes,
                "hmm_bayes_stay": hmm_bayes_stay,
                "hmm_bayes_gamma_sweep": hmm_bayes_gamma_sweep,
                "eval_sam2long": eval_sam2long,
                "eval_sam2long_best_only": eval_sam2long_best_only,
                "eval_roi_zoom": eval_roi_zoom,
                "roi_zoom_mode": roi_zoom_mode,
                "roi_zoom_area_thresh": roi_zoom_area_thresh,
                "eval_composed_s2l_rz": eval_composed_s2l_rz,
                "composed_rz_area_thresh": composed_rz_area_thresh if composed_rz_area_thresh is not None else roi_zoom_area_thresh,
                "composed_rz_ultra_thresh": composed_rz_ultra_thresh,
                "composed_s2l_min_area": composed_s2l_min_area,
                "eval_tta_hflip": eval_tta_hflip,
                "eval_tta_hflip_best_only": eval_tta_hflip_best_only,
                "eval_tta_hflip_mode": eval_tta_hflip_mode,
                "eval_v3": eval_v3,
                "eval_tta_fusion": eval_tta_fusion,
                "eval_tta_batch_2x": eval_tta_batch_2x,
                "eval_multiscale_640": eval_multiscale_640,
                "vos_loss_backend": vos_loss_backend_active,
                "gpu_aug_backend": gpu_aug_backend_eff,
                "multi_obj_k": multi_obj_k,
                "b1_mo_paste_prob": base_b1_mo_paste,
                "occluder_sweep_prob": base_occluder_sweep,
                "camera_affine_prob": base_camera_affine,
                "aug_downscale_aa": base_aug_downscale_aa,
                "in_eval_shadow_soup": bool(getattr(args, "in_eval_shadow_soup", False)),
                "okls_rf_anneal": str(getattr(args, "okls_rf_anneal", "") or "") or None,
                "fused_ddp_zclip_hook_active": ddp_hook_state is not None,
                "cpp_ddp_zclip_hook_active": bool(getattr(ddp_hook_state, "is_cpp_hook", False)),
                "g9_s3c_bg_refresh_active": has_launch_bg_refresh,
                "launch_depth_cap": launch_depth_cap,
                "gate_aug_on_bwd": bool(getattr(args, "gate_aug_on_bwd", False)),
                "gate_aug_on_trunk_ready": eff_gate_trunk_ready,
                "aug_cooldown_end_frac": aug_cooldown_end_frac,
                "temporal_stride_mode": temporal_stride_mode_arg,
                "b1_longstride_prob": base_b1_longstride,
                "b1_occ_prob": base_b1_occ,
                "b1_dist_paste_prob": base_b1_dist_paste,
                "b1_paste_to_distractor": b1_paste_to_distractor_eff,
                "distractor_stage1_weight": distractor_stage1_weight,
                "distractor_ramp_start_stage": distractor_ramp_start_stage,
                "distractor_ramp_steps": distractor_ramp_steps,
                "proto_loss_weight": proto_loss_weight,
                "flicker_loss_weight": flicker_loss_weight,
                "flicker_occ_weight": flicker_occ_weight,
                "has_640_polish_stage": has_640_polish_stage,
                "distractor_loss_weight": distractor_loss_weight,
                "distractor_margin": distractor_margin,
                "distractor_gamma": distractor_gamma,
                "distractor_guard_radius": distractor_guard_radius,
                "distractor_cooldown_floor": distractor_cooldown_floor,
                "sibling_coverage": sibling_cov_stats,
                "overlap_trunk_opt": req_overlap_trunk_opt,
                "overlap_trunk_opt_active": can_overlap_trunk_opt,
                "fused_gn_gelu": req_fused_gn,
                "nvfp4_mlp": nvfp4_mlp_enabled,
                "nvfp4_min_m": int(getattr(args, "nvfp4_min_m", 10000)) if nvfp4_mlp_enabled else None,
                "nvfp4_skip_last_n": int(getattr(args, "nvfp4_skip_last_n", 1)) if nvfp4_mlp_enabled else None,
                "nvfp4_qkv": nvfp4_qkv_enabled,
                "nvfp4_qkv_min_m": nvfp4_qkv_min_m if nvfp4_qkv_enabled else None,
                "nvfp4_qkv_skip_first_n": nvfp4_qkv_skip_first if nvfp4_qkv_enabled else None,
                "has_gmoe": bool(has_gmoe),
                "gmoe_num_layers": int(len(gmoe_layers)),
                "gmoe_routed_scale": getattr(args, "gmoe_routed_scale", None),
                "gmoe_w2_mult": getattr(args, "gmoe_w2_mult", None),
                "gmoe_router_z_loss_coef": getattr(args, "gmoe_router_z_loss_coef", None),
                "gmoe_router_lr": getattr(args, "gmoe_router_lr", None),
                "gmoe_expert_wd": getattr(args, "gmoe_expert_wd", None),
                "gmoe_expert_lr": getattr(args, "gmoe_expert_lr", None),
                "gmoe_aux_coef": getattr(args, "gmoe_aux_coef", None),
                "gmoe_norm_affine": getattr(args, "gmoe_norm_affine", None),
                "gmoe_router_init_std": getattr(args, "gmoe_router_init_std", None),
                "gmoe_bias_rate": getattr(args, "gmoe_bias_rate", None),
                "gmoe_use_gluon_fc2_combine_tma": getattr(args, "gmoe_use_gluon_fc2_combine_tma", None),
                "nvfp4_qkv_skip_last_n": nvfp4_qkv_skip_last if nvfp4_qkv_enabled else None,
                "crossblock_l2": req_crossblock_l2,
                "fp8_sdpa": req_fp8_sdpa,
                "fp8_sdpa_allow_asym_t8": req_fp8_sdpa_asym if req_fp8_sdpa else False,
                "fp8_cd_flush_okls": fp8_cd_flush_mode,
                "has_sprint_vos": has_sprint_vos,
                "sprint_dense_cooldown_frac": sprint_cd_frac,
                "has_t16_stage": has_t16_stage,
                "t16_manifest": t16_manifest_arg or None,
                "t16_real_mix_prob": t16_real_mix_prob if has_t16_stage else None,
                "synthetic_t16_mode": synth_t16_mode if has_t16_stage else None,
                "t16_t8_interleave_prob": t16_t8_interleave_prob if has_t16_stage else None,
                "occ_aug_v2": bool(getattr(args, "occ_aug_v2", False)),
                "occ_max_frames": int(getattr(args, "occ_max_frames", 3)),
                "hard_distractor_prob": base_hard_distractor,
                "frame_photo_drift_prob": base_frame_photo_drift,
                "frame_blur_prob": base_frame_blur,
                "anchor_swap_monotonic": getattr(args, "anchor_swap_monotonic", None),
                "temporal_stride_prob": base_temporal_stride,
                "temporal_stride_v2": bool(getattr(args, "temporal_stride_v2", False)),
                "prompt_part_drop_prob": base_prompt_part_drop,
                "tiny_zoom_in_prob": base_tiny_zoom_in,
                "scale_jitter_prob": base_scale_jitter,
                "scale_jitter_range": list(base_scale_jitter_range),
                "zoom_out_mean_pad": base_zoom_out_mean_pad,
                "compile_gpu_aug": bool(getattr(prefetcher, "compile_gpu_aug", False)) if prefetcher is not None else False,
                "aniso_ar_prob": base_aniso_ar,
                "prog_res_frac": prog_res_frac,
                "prog_res_size": prog_res_size,
                "fov_norm_rope": use_fov_norm_rope,
                "aug_cooldown_frac": aug_cooldown_frac,
                "occ_cooldown_floor": occ_cooldown_floor,
                "empty_logit_cooldown_floor": empty_logit_cooldown_floor,
                "ohem_anneal_start": ohem_anneal_start,
                "ohem_anneal_end": ohem_anneal_end,
                "channels_last_2d": bool(getattr(args, "channels_last_conv", False)),
                "compile_conv_heads": bool(getattr(args, "compile_regions", False)),
                "sm103_loss_corr_pack": bool(getattr(args, "sm103_loss_corr_pack", False)),
                "loss_version": loss_version,
                "bf16_allreduce": use_bf16_allreduce,
                "bucket_cap_mb": int(args.bucket_cap_mb),
                "static_graph": bool(args.static_graph),
                "ema_mode": ema_mode,
                "ema_decays": ema_decays,
                "ema_power_sigmas": ema_decays if ema_mode == "power" else [],
                "ema_warmup": bool(args.ema_warmup),
                "ema_warmup_mode": str(args.ema_warmup_mode),
                "ema_update_every": int(args.ema_update_every),
                "ema_prox_gamma": ema_prox_gamma,
                "loss_weights": {
                    "bce": float(args.bce_weight),
                    "focal": float(args.focal_weight),
                    "dice": float(args.dice_weight),
                    "lovasz": float(getattr(criterion, "lovasz_weight", 0.0)),
                    "lovasz_error_ordered": bool(getattr(criterion, "lovasz_error_ordered", True)),
                    "boundary": float(criterion.boundary_weight),
                    "boundary_tversky": float(getattr(criterion, "boundary_tversky_weight", 0.0)),
                    "occ": float(args.occ_weight),
                    "occ_focal_gamma": float(getattr(criterion, "occ_focal_gamma", occ_focal_gamma)),
                    "occ_pos_weight": float(getattr(criterion, "occ_pos_weight", occ_pos_weight) or 1.0),
                    "joint_empty": float(getattr(criterion, "joint_empty_weight", joint_empty_weight)),
                    "empty_max_logit": float(base_empty_max_logit_weight),
                    "pointrend": float(pointrend_weight),
                    "unc": float(unc_weight),
                    "pass1_aux": float(pass1_aux_weight),
                    "distractor": float(distractor_loss_weight),
                    "prompt_recon": float(args.prompt_recon_weight),
                    "aux": float(args.aux_loss_weight),
                    "aux_min": float(aux_loss_min),
                    "corr_aux": float(corr_aux_start),
                    "corr_aux_end": float(corr_aux_end),
                },
            },
            "results": results_dict,
            "timing_summary": timing_summary,
        }

        if ctx.is_main:
            summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

        return TrainResult(summary=summary, metrics_path=metrics_path, summary_path=summary_path)
    except BaseException:
        had_exception = True
        import traceback

        print(f"[rank{ctx.rank}] FATAL exception in train_vos:", file=sys.stderr, flush=True)
        traceback.print_exc(file=sys.stderr)
        sys.stderr.flush()
        raise
    finally:
        if trunk_opt_pending and optimizer is not None and hasattr(optimizer, "wait_trunk_ready"):
            try:
                optimizer.wait_trunk_ready(zero_matrix_grads=False)  # type: ignore[attr-defined]
            except Exception:
                pass
            trunk_opt_pending = False
        if _fallback_trunk_hook_handle is not None:
            try:
                _fallback_trunk_hook_handle.remove()
            except Exception:
                pass
        if raw_model is not None:
            if hasattr(raw_model, "set_pre_trunk_wait_fn") and callable(raw_model.set_pre_trunk_wait_fn):
                try:
                    raw_model.set_pre_trunk_wait_fn(None)
                except Exception:
                    pass
            elif hasattr(raw_model, "_pre_trunk_wait_fn"):
                try:
                    raw_model._pre_trunk_wait_fn = None  # type: ignore[attr-defined]
                except Exception:
                    pass
        if main_core_pinned is not None and pinned_cpus and hasattr(os, "sched_setaffinity"):
            try:
                import threading

                tid = threading.get_native_id() if hasattr(threading, "get_native_id") else 0
                os.sched_setaffinity(tid, set(pinned_cpus))
            except Exception:
                pass
        if prefetcher is not None:
            prefetcher.close()
        if real_t16_prefetcher is not None:
            real_t16_prefetcher.close()
        if mono_t16_to_t8_prefetcher is not None:
            mono_t16_to_t8_prefetcher.close()
        if optimizer is not None and hasattr(optimizer, "close"):
            optimizer.close()
        if not had_exception:
            cleanup_distributed(ctx, barrier=True)


def main(argv: list[str] | None = None) -> None:
    parser = build_vos_arg_parser()
    args = parser.parse_args(argv)
    train_vos(args)


if __name__ == "__main__":
    main()
