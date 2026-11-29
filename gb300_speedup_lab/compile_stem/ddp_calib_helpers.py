"""DDP bucketing, calibration cache key filtering, pre-barrier prefetcher warmup,
and self-calibrating step-budget helpers (`P0-2`, `P1-1`).

Zero modifications to `b300_400m_scratch/`; drop-in utilities for `train_vos.py`
and `run_vos_study.py` consumers.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import torch
import torch.nn as nn

# Optimizer kwargs that strictly affect optimization math/LR/WD/seed, NOT step timing.
NON_TIMING_OPT_KWARG_KEYS: frozenset[str] = frozenset(
    {
        "lr",
        "aux_lr",
        "mlp_lr",
        "mlp_wd",
        "weight_decay",
        "wd",
        "embed_weight_decay",
        "aux_conv_lr",
        "aux_conv_wd",
        "aux_corr_lr_scale",
        "nesterov_alpha",
        "mup_gamma",
        "sketch_seed",
        "seed",
        "beta1",
        "beta2",
        "betas",
        "eps",
        "momentum",
        "mars_gamma",
        "damping",
        "clip_norm",
        "warmup_steps",
        "min_lr_ratio",
        "wsd_decay_frac",
        "lr_scale",
    }
)


@dataclass
class DDPBucketPlan:
    bucket_cap_mb: int
    n_buckets: int
    total_fp32_mb: float
    total_bf16_wire_mb: float
    bucket_fp32_mb: list[float]
    bucket_bf16_wire_mb: list[float]
    tail_bf16_wire_mb: float


def estimate_ddp_bucket_plan(
    model: nn.Module,
    bucket_cap_mb: int = 128,
    *,
    first_bucket_cap_mb: float = 1.0,
) -> DDPBucketPlan:
    """Simulate PyTorch DDP reverse-parameter-order FP32 bucket packing + BF16 wire sizes."""
    cap_bytes = max(1, int(bucket_cap_mb)) * 1024 * 1024
    first_cap_bytes = max(1, int(round(float(first_bucket_cap_mb) * 1024 * 1024)))

    # PyTorch DDP builds buckets in reverse order of model.parameters() for grad-ready overlap.
    params = [p for p in model.parameters() if p.requires_grad]
    rev_params = list(reversed(params))

    buckets_bytes: list[int] = []
    cur_bytes = 0
    cur_limit = first_cap_bytes
    for p in rev_params:
        p_bytes = p.numel() * p.element_size()
        if cur_bytes > 0 and cur_bytes + p_bytes > cur_limit:
            buckets_bytes.append(cur_bytes)
            cur_bytes = 0
            cur_limit = cap_bytes
        cur_bytes += p_bytes
        if cur_bytes >= cur_limit:
            buckets_bytes.append(cur_bytes)
            cur_bytes = 0
            cur_limit = cap_bytes
    if cur_bytes > 0:
        buckets_bytes.append(cur_bytes)

    mb_div = float(1024 * 1024)
    bucket_fp32_mb = [round(b / mb_div, 3) for b in buckets_bytes]
    # bf16_compress_hook halves FP32 storage payload on wire
    bucket_bf16_mb = [round(b / (2.0 * mb_div), 3) for b in buckets_bytes]
    total_fp32_mb = round(sum(buckets_bytes) / mb_div, 3)
    total_bf16_mb = round(sum(buckets_bytes) / (2.0 * mb_div), 3)
    tail_bf16_mb = bucket_bf16_mb[-1] if bucket_bf16_mb else 0.0
    return DDPBucketPlan(
        bucket_cap_mb=int(bucket_cap_mb),
        n_buckets=len(buckets_bytes),
        total_fp32_mb=total_fp32_mb,
        total_bf16_wire_mb=total_bf16_mb,
        bucket_fp32_mb=bucket_fp32_mb,
        bucket_bf16_wire_mb=bucket_bf16_mb,
        tail_bf16_wire_mb=tail_bf16_mb,
    )


def recommended_ddp_bucket_cap_mb(
    model: nn.Module,
    *,
    target_buckets: int = 14,
    candidates: tuple[int, ...] = (128, 256, 64),
    min_mb: int = 128,
    max_mb: int = 256,
) -> int:
    """Choose NV18-optimal `bucket_cap_mb` (128 or 256 MB) minimizing NCCL launches without tail stalls.

    On `corrgdn2_v2_2048_l8` (`396.59M` FP32 = `1,586 MB`), `64 MB` creates `27` small buckets
    because every `2048x7680` MLP weight is `62.9 MB`. Raising to `128 MB` cuts launches to
    `~14` (`-1.5 ms/step`, tail wire `~0.18 ms`); `256 MB` cuts to `~8` (`-2.2 ms/step`).
    """
    valid = [c for c in candidates if min_mb <= c <= max_mb]
    if not valid:
        return int(min_mb)
    best_cap = valid[0]
    best_dist = float("inf")
    for cap in valid:
        plan = estimate_ddp_bucket_plan(model, bucket_cap_mb=cap)
        dist = abs(plan.n_buckets - int(target_buckets))
        if dist < best_dist:
            best_dist = dist
            best_cap = cap
    return int(best_cap)


def build_ddp_kwargs(
    model: nn.Module,
    *,
    bucket_cap_mb: int | None = None,
    static_graph: bool = True,
    device_id: int | None = None,
) -> dict[str, Any]:
    """Build B300/GB300-optimized `DistributedDataParallel` kwargs matching `train_vos.py:2415-2429`."""
    from torch.nn.parallel import DistributedDataParallel as DDP

    cap_mb = int(bucket_cap_mb) if bucket_cap_mb is not None else recommended_ddp_bucket_cap_mb(model)
    ddp_kwargs: dict[str, Any] = {
        "gradient_as_bucket_view": True,
        "bucket_cap_mb": cap_mb,
        "static_graph": bool(static_graph),
    }
    if "forward_sync_buffers" in inspect.signature(DDP.__init__).parameters:
        ddp_kwargs["forward_sync_buffers"] = False
    else:
        ddp_kwargs["broadcast_buffers"] = False
    if device_id is not None:
        ddp_kwargs["device_ids"] = [int(device_id)]
        ddp_kwargs["output_device"] = int(device_id)
    return ddp_kwargs


def strip_non_timing_opt_kwargs(
    opt_kwargs: Mapping[str, Any] | None,
    *,
    extra_strip_keys: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Filter out scalar LR/WD/alpha/seed optimizer kwargs that have zero effect on step timing."""
    if not opt_kwargs:
        return {}
    strip = NON_TIMING_OPT_KWARG_KEYS | extra_strip_keys
    return {k: v for k, v in opt_kwargs.items() if k not in strip}


def clean_calib_cache_key(
    spec: Any,
    nproc: int,
    *,
    stage1_size: int | None = None,
    extra_strip_opt_keys: frozenset[str] = frozenset(),
) -> str:
    """Drop-in timing-only replacement for `run_vos_study._calib_cache_key`.

    Accepts either a `VOSRunSpec`-like object (attribute access) or a dict payload.
    Strips pure LR/WD/alpha/seed keys from `opt_kw` so hyperparameter sweeps hit
    the calibration cache cleanly instead of re-spawning 3.5-min cold calibration runs.
    """
    def _get(key: str, default: Any = None) -> Any:
        if isinstance(spec, Mapping):
            return spec.get(key, default)
        return getattr(spec, key, default)

    raw_opt_kw = _get("optimizer_kwargs", _get("opt_kw", {}))
    clean_opt_kw = strip_non_timing_opt_kwargs(raw_opt_kw, extra_strip_keys=extra_strip_opt_keys)

    compile_model = bool(_get("compile_model", _get("compile", False)))
    payload: dict[str, Any] = {
        "preset": _get("model_preset", _get("preset")),
        "opt": _get("optimizer", _get("opt")),
        "bs": _get("micro_batch_size", _get("bs")),
        "ga": _get("grad_accum", _get("ga", 1)),
        "compile": compile_model,
        "compile_mode": _get("compile_mode") if compile_model else None,
        "film_mode": _get("film_mode", "auto"),
        "opt_kw": clean_opt_kw,
        "mod_kw": _get("model_kwargs", _get("mod_kw", {})),
        "nproc": int(nproc),
        "extra": list(_get("extra_args", _get("extra", [])) or []),
    }

    ema_mode = str(_get("ema_mode", "fixed")).lower()
    loss_version = str(_get("loss_version", "v1")).lower()
    fp8_linear = bool(_get("fp8_linear", False))
    corr_aux_w = _get("corr_aux_weight", None)
    drop_path = float(_get("drop_path", 0.0) or 0.0)

    gen3_extras: dict[str, Any] = {
        "channels_last_2d": _get("channels_last_2d") or None,
        "compile_conv_heads": _get("compile_conv_heads") or None,
        "hyena_backend": _get("hyena_backend", "auto"),
        "ema_mode": ema_mode if ema_mode != "fixed" else None,
        "ema_power_sigmas": _get("ema_power_sigmas") if ema_mode != "fixed" else None,
        "loss_version": loss_version if loss_version != "v1" else None,
        "loss_kwargs": _get("loss_kwargs") or None,
        "aux_loss_weight": _get("aux_loss_weight"),
        "drop_path": drop_path if drop_path > 0.0 else None,
        "prog_res_stage1_size": int(stage1_size) if stage1_size is not None else None,
        "occ_aug_prob": _get("occ_aug_prob") if float(_get("occ_aug_prob", 0.0) or 0.0) > 0.0 else None,
        "copy_paste_prob": _get("copy_paste_prob") if float(_get("copy_paste_prob", 0.0) or 0.0) > 0.0 else None,
        "tiny_zoom_prob": _get("tiny_zoom_prob") if float(_get("tiny_zoom_prob", 0.0) or 0.0) > 0.0 else None,
        "anchor_swap_prob": _get("anchor_swap_prob") if float(_get("anchor_swap_prob", 0.0) or 0.0) > 0.0 else None,
        "temporal_stride_prob": (
            _get("temporal_stride_prob") if float(_get("temporal_stride_prob", 0.0) or 0.0) > 0.0 else None
        ),
        "corr_aux_active": True if (corr_aux_w is not None and float(corr_aux_w) > 0.0) else None,
        "fp8_linear": True if fp8_linear else None,
        "fp8_recipe": str(_get("fp8_recipe")) if fp8_linear else None,
        "fp8_min_m": int(_get("fp8_min_m")) if (fp8_linear and _get("fp8_min_m") is not None) else None,
        "fp8_min_features": (
            int(_get("fp8_min_features"))
            if (fp8_linear and _get("fp8_min_features") is not None and int(_get("fp8_min_features")) > 0)
            else None
        ),
        "fp8_grad_dtype": str(_get("fp8_grad_dtype")) if (fp8_linear and _get("fp8_grad_dtype") is not None) else None,
        "bucket_cap_mb": _get("bucket_cap_mb"),
    }
    for gk, gv in gen3_extras.items():
        if gv is not None:
            payload[gk] = gv

    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


def warmup_prefetcher_pre_barrier(
    prefetcher: Any,
    *,
    is_distributed: bool = False,
    barrier_fn: Callable[[], None] | None = None,
    sync_cuda: bool = True,
) -> Any:
    """Pull & stage 1 warm batch BEFORE `dist.barrier()` / `seg_wall_start` (Fix 4B).

    Eliminates cold OS page-cache faults + `_copy_stream` GPU-aug JIT (`6.9-17.8 s`)
    from polluting step-1 wall clock and calibration warmup budgets.

    If `prefetcher` exposes `_build_gpu_batch_async(block=True)` and `_prefetched`
    (the exact `AsyncVOSBatchPrefetcher` contract), the warm batch is pre-staged
    into `prefetcher._prefetched` so zero training data is discarded! Otherwise
    falls back gracefully to `warmup()` or a single `next()` call.
    """
    warmed_batch: Any = None
    if prefetcher is not None:
        if hasattr(prefetcher, "_build_gpu_batch_async") and callable(prefetcher._build_gpu_batch_async):
            existing = getattr(prefetcher, "_prefetched", None)
            if existing is None:
                warmed_batch = prefetcher._build_gpu_batch_async(block=True)
                if hasattr(prefetcher, "_prefetched"):
                    prefetcher._prefetched = warmed_batch
            else:
                warmed_batch = existing
        elif hasattr(prefetcher, "warmup") and callable(prefetcher.warmup):
            warmed_batch = prefetcher.warmup()
        elif hasattr(prefetcher, "next_batch") and callable(prefetcher.next_batch):
            warmed_batch = prefetcher.next_batch()

    if sync_cuda and torch.cuda.is_available():
        torch.cuda.synchronize()
    if is_distributed:
        if barrier_fn is not None:
            barrier_fn()
        elif torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.barrier()
    return warmed_batch


@dataclass
class SelfCalibratingStepBudget:
    """In-loop self-calibrating step-budget lock (Fix 4D, `speedup_trunk_ddp_compile.md`).

    Eliminates separate `_calib_*` spawns and recovers ~25.8 s (+128 steps) per 600 s run
    while preserving unbroken WSD decay (locks final `total_steps` at ~42% budget, well
    before the 78% WSD decay onset).
    """

    target_budget_s: float = 598.0
    stage1_frac: float = 0.40
    fp8_cooldown_frac: float = 0.10
    bf16_cooldown_slowdown: float = 1.045
    stage2_to_stage1_prior: float = 1.38
    check1_step: int = 25
    check2_offset_steps: int = 15

    stage1_end_step: int | None = None
    final_total_steps: int | None = None

    def update_check1(
        self,
        *,
        step: int,
        elapsed_wall_s: float,
        ms_s1: float,
        min_steps: int = 100,
    ) -> tuple[int, int]:
        """At Check 1 (step 25), estimate preliminary `(total_steps, stage1_end_step)`."""
        s1_s = max(1e-4, float(ms_s1) / 1000.0)
        s2_s = s1_s * float(self.stage2_to_stage1_prior)
        actual_warmup_s = max(0.0, float(elapsed_wall_s) - float(step) * s1_s)
        steady_budget_s = max(10.0, float(self.target_budget_s) - actual_warmup_s)
        f1 = float(self.stage1_frac)
        f2 = 1.0 - f1
        f_cd = min(f2, float(self.fp8_cooldown_frac))
        eff_step_s = f1 * s1_s + (f2 - f_cd) * s2_s + f_cd * s2_s * float(self.bf16_cooldown_slowdown)
        est_total = max(int(min_steps), int(math.floor(steady_budget_s / max(1e-4, eff_step_s))))
        s1_end = max(step + 1, int(round(est_total * f1)))
        self.stage1_end_step = s1_end
        return est_total, s1_end

    def update_check2(
        self,
        *,
        step: int,
        elapsed_wall_s: float,
        ms_s2: float,
    ) -> int:
        """At Check 2 (`stage1_end_step + 15`), lock exact `final_total_steps`."""
        t_rem = max(0.0, float(self.target_budget_s) - float(elapsed_wall_s))
        s2_s = max(1e-4, float(ms_s2) / 1000.0)
        # Remaining Stage 2 fraction that runs in BF16 cooldown (~10% of total ~ 17% of remaining 58%)
        cd_share = min(1.0, float(self.fp8_cooldown_frac) / max(1e-4, 1.0 - float(self.stage1_frac)))
        ms_s2_eff_s = (1.0 - cd_share) * s2_s + cd_share * s2_s * float(self.bf16_cooldown_slowdown)
        rem_steps = int(math.floor(t_rem / max(1e-4, ms_s2_eff_s)))
        self.final_total_steps = max(step, step + rem_steps)
        return self.final_total_steps
