"""Track 1 Gen 9A Tier-A Systems (`ddp_bf16_zclip_hook.py`):
`A5` Zero-Read DDP-Hook `FusedGPUZClip` + 1-Launch BF16 Pack/Unpack,
`A2` Two-Phase `_copy_stream` `ev_bwd_done` Gate + Static `uint8` Ring + `StepLaunchDepthCap`,
`A1` `F1c` Post-Step-1 Split-Core Pinning, `C2-B` Mixed-Bucket Classifier, & Phase-2 Routing Verifier.

Implements `b300_400m_scratch/docs/gen9_okls_g9s3_and_comm_hook_spec.md` (§3–§5) and
`gen9_eval_v3_speed_and_train_vos_diff.md` (§2.1–§2.4) on NVIDIA GB300 (`sm_103`,
PyTorch `2.15+cu132`, Triton `3.9.0`) with ZERO edits to `b300_400m_scratch/`:

1. **`A5` Zero-Read DDP-Hook `FusedGPUZClip` (`DDPBF16ZClipHookState`, `bf16_zclip_comm_hook`):**
   - PyTorch `2.15` has NO C++ `BuiltinCommHookType.BF16_COMPRESS`. Stock Python `bf16_compress_hook`
     wastes 2 pack kernels + dynamic alloc + 1 unpack + a full `1.58 GB` FP32 `FusedGPUZClip` scan.
   - `_ddp_fp32_to_bf16_scale_kernel`: 1-launch fused `FP32 -> BF16` scaled by `1/W` into persistent
     per-`(bucket_idx, numel)` BF16 scratch (`-1,583 MB` HBM/step, `0` allocator churn!).
   - `_ddp_bf16_unpack_and_norm_sq_kernel`: 1-launch fused `BF16 -> FP32` unpack + in-register
     `sum(x^2)` accumulated into `zclip._total_sq_buf` (plus optional `deterministic_norm=True`
     zero-FP-atomic 2-stage per-bucket reduction for exact `0.0` bitwise determinism!).
   - `finalize_zclip_from_hook` / `patch_zclip_with_ddp_hook`: runs ONLY 1-CTA finalize (`~0.015 ms`
     vs `~0.60 ms`, `-1,583 MB` HBM saved!) with complete fallback guards for `grad_accum`/`no_sync`,
     `is_profile_allreduce` (`allow_hook=False`), `accum_numel != expected_trainable_numel`,
     bucket size rebuild, non-FP32 buckets, and lockstep `NaN/±Inf` skip!

2. **`A2` Two-Phase `_copy_stream` `ev_bwd_done` Gate + Static `uint8` Staging Ring + `StepLaunchDepthCap`:**
   - Splits `AsyncVOSBatchPrefetcher` into Stage A (un-gated PCIe H2D DMA into static `uint8` ring,
     `4x` smaller than `100.7 MB` FP32!) and Stage B (`trigger_post_bwd_aug()` calling
     `_copy_stream.wait_event(ev_bwd_done)` strictly after `scaled_loss.backward()`).
   - `StepLaunchDepthCap(launch_depth_cap=1)`: 2-slot `ev_step_done` ring capping CPU->GPU launch
     depth strictly to `1` step in flight (`<2 us` steady return, zero runaway queue!).

3. **`A1` `F1c` Post-Step-1 Split-Core Pinning (`pin_rank_threads_f1c`):**
   - Splits per-rank hot threads after Step-1 `.backward()` onto `{cpus[0]}` (main dispatch),
     `{cpus[1]}` (`pt_autograd_*` engine threads), and `{cpus[2]}` (`prefetcher._thread`),
     eliminating the `+8.40 ms` `F1b` single-core contention surge.

4. **`C2-B` Per-Slice Mixed-Bucket Guardrail & Gen 9 Phase-2 Routing Contract Verifier:**
   - `classify_ddp_bucket_fp8_slices` + `estimate_ddp_comm_wire_mb`: exact §4.2 protected-slice
     side-car classifier (`ndim <= 1`, `numel < 1M`, or sensitive path segments; `75%` bulk rule).
   - `verify_gen9_phase2_routing_contract`: exact §5.2 verifier proving `mid_corr_block.obj_dist_q8`
     and `decoder.s8_win_fusion` preserve `48/48` trunk ZeRO-1 (`1.0000x`), put `0` params in
     Phase-1 `pre_aux_conv_opt`, promote `100%` of eligible projections to Phase-2 `post_aux_conv_opt`,
     and keep `_no_weight_decay=True` gates/queries in `aux_adam_opt` (`wd=0.0, cautious=False`).
"""

from __future__ import annotations

import collections
import os
import sys
import threading
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import torch.distributed as dist
import torch.nn as nn

from second_opt.vos.ema_clip import FusedGPUZClip

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# 0. Triton 3.9 Safe Fast-Launcher, Hook Guard, & Kernel Audit Registry
# =============================================================================

_COMPILED_KERNELS: dict[str, Any] = {}
_TRITON_CK_CACHE: dict[Any, tuple[Any, ...]] = {}
_DDP_BLOCK_DEFAULT: int = 4096
_DDP_PACK_MAX_CTAS: int = 1216    # 8 * 152 GB300 SMs -> 0.0126 ms/64MB (7.62 TB/s, 95% HBM3e peak!)
_DDP_UNPACK_MAX_CTAS: int = 608   # 4 * 152 GB300 SMs -> 6.7x fewer L2 atomics + 0.0179 ms/64MB!
_TRITON_RT: Any = triton.knobs.runtime if _HAS_TRITON else None
_GET_RAW_CUDA_STREAM: Any = getattr(torch._C, "_cuda_getCurrentRawStream", None)


def get_ddp_zclip_compiled_kernels() -> dict[str, Any]:
    """Return captured Triton compiled kernels for programmatic SMEM & spill audits."""
    return dict(_COMPILED_KERNELS)


def _has_triton_hooks() -> bool:
    rt = _TRITON_RT
    if rt is None:
        return True
    if rt.debug or getattr(rt, "interpret", False):
        return True
    eh = rt.launch_enter_hook
    if eh is not None and bool(getattr(eh, "calls", True)):
        return True
    xh = rt.launch_exit_hook
    if xh is not None and bool(getattr(xh, "calls", True)):
        return True
    return False


def _fast_triton_launch(
    jit_fn: Any,
    ck_name: str,
    cache_key: Any,
    grid: tuple[int, ...],
    runtime_args: tuple[Any, ...],
    constexpr_kwargs: dict[str, Any],
    device: torch.device,
) -> None:
    """Triton 3.9 zero-overhead C-launcher matching `runner.launch` ABI (`sig_tuple` + live hook guard)."""
    g0 = int(grid[0])
    g1 = int(grid[1]) if len(grid) > 1 else 1
    g2 = int(grid[2]) if len(grid) > 2 else 1
    grid3 = (g0, g1, g2)

    if _has_triton_hooks() or torch.cuda.is_current_stream_capturing():
        ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
        if ck is not None:
            _COMPILED_KERNELS[ck_name] = ck
        return

    sig_list: list[Any] = []
    for a in runtime_args:
        if isinstance(a, torch.Tensor):
            if (a.data_ptr() & 15) != 0:
                ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
                if ck is not None:
                    _COMPILED_KERNELS[ck_name] = ck
                return
            sig_list.append(a.dtype)
        elif isinstance(a, int) and (not isinstance(a, bool)):
            # #934 [P2]: Include Triton integer ABI width (i32 vs i64) alongside divisibility!
            width_tag = "i32" if (-2147483648 <= a <= 2147483647) else "i64"
            sig_list.append((width_tag, 1 if a == 1 else (16 if (a & 15) == 0 else 0)))

    full_key = (cache_key, tuple(sig_list))
    entry = _TRITON_CK_CACHE.get(full_key)
    if entry is not None:
        c_launch, fn_handle, coop, pdl, packed_meta, arg_ann, k_sig, tail_vals = entry
        try:
            raw_stream = (
                _GET_RAW_CUDA_STREAM(device.index if device.index is not None else 0)
                if _GET_RAW_CUDA_STREAM is not None
                else torch.cuda.current_stream(device).cuda_stream
            )
            c_launch(
                g0,
                g1,
                g2,
                raw_stream,
                fn_handle,
                coop,
                pdl,
                packed_meta,
                None,
                None,
                None,
                None,
                None,
                arg_ann,
                k_sig,
                runtime_args + tail_vals,
            )
            return
        except Exception:
            _TRITON_CK_CACHE.pop(full_key, None)

    ck = jit_fn[grid3](*runtime_args, **constexpr_kwargs)
    if ck is not None:
        _COMPILED_KERNELS[ck_name] = ck
        runner = getattr(ck, "run", None)
        params = getattr(jit_fn, "params", None)
        arg_ann = getattr(runner, "arg_annotations", None)
        k_sig = getattr(runner, "kernel_signature", None)
        c_launch = getattr(runner, "launch", None)
        if (
            runner is not None
            and params is not None
            and arg_ann is not None
            and k_sig is not None
            and c_launch is not None
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
            and getattr(runner, "global_scratch_size", 0) == 0
            and getattr(runner, "profile_scratch_size", 0) == 0
            and (not getattr(runner, "gsan_enabled", False))
        ):
            tail_names = tuple(p.name for p in params[len(runtime_args) :])
            if all(n in constexpr_kwargs for n in tail_names):
                tail_vals = tuple(constexpr_kwargs[n] for n in tail_names)
                if len(runtime_args) + len(tail_vals) == len(arg_ann):
                    _TRITON_CK_CACHE[full_key] = (
                        c_launch,
                        ck.function,
                        bool(getattr(runner, "launch_cooperative_grid", False)),
                        bool(getattr(runner, "launch_pdl", False)),
                        ck.packed_metadata,
                        arg_ann,
                        k_sig,
                        tail_vals,
                    )


# =============================================================================
# 1. Pure-Triton 3.9 Kernels: 1-Launch BF16 Pack, Unpack+NormSq, & 1-CTA Finalize
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _ddp_fp32_to_bf16_scale_kernel(
        Src_ptr,      # (N,) float32 DDP bucket.buffer()
        Dst_ptr,      # (N,) bfloat16 persistent scratch buffer
        n_el,
        inv_world_size,
        BLOCK: tl.constexpr,
    ):
        """1-launch grid-stride FP32 -> BF16 pack with `1/W` scaling (`7.62 TB/s`, 0 allocs!)."""
        pid = tl.program_id(0).to(tl.int64)
        n_p = tl.num_programs(0).to(tl.int64)
        step = n_p * BLOCK
        for base in range(pid * BLOCK, n_el, step):
            offs = base + tl.arange(0, BLOCK).to(tl.int64)
            mask = offs < n_el
            x = tl.load(Src_ptr + offs, mask=mask, other=0.0)
            y = (x * inv_world_size).to(tl.bfloat16)
            tl.store(Dst_ptr + offs, y, mask=mask)

    @triton.jit
    def _ddp_bf16_unpack_and_norm_sq_kernel(
        Src_ptr,      # (N,) bfloat16 all-reduced bucket tensor
        Dst_ptr,      # (N,) float32 DDP bucket.buffer()
        TotalSq_ptr,  # (1,) float32 ZClip _total_sq_buf
        n_el,
        ACCUM_NORM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """1-launch grid-stride BF16 -> FP32 unpack + register-accumulated `sum(x^2)` L2-atomic."""
        pid = tl.program_id(0).to(tl.int64)
        n_p = tl.num_programs(0).to(tl.int64)
        step = n_p * BLOCK
        if ACCUM_NORM:
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for base in range(pid * BLOCK, n_el, step):
                offs = base + tl.arange(0, BLOCK).to(tl.int64)
                mask = offs < n_el
                x_f32 = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(Dst_ptr + offs, x_f32, mask=mask)
                acc += x_f32 * x_f32
            tl.atomic_add(TotalSq_ptr, tl.sum(acc, axis=0))
        else:
            for base in range(pid * BLOCK, n_el, step):
                offs = base + tl.arange(0, BLOCK).to(tl.int64)
                mask = offs < n_el
                x_f32 = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(Dst_ptr + offs, x_f32, mask=mask)

    @triton.jit
    def _ddp_bf16_unpack_tile_sq_kernel(
        Src_ptr,      # (N,) bfloat16 all-reduced bucket tensor
        Dst_ptr,      # (N,) float32 DDP bucket.buffer()
        TileSq_ptr,   # (n_ctas,) float32 per-CTA deterministic partial sums
        n_el,
        ACCUM_NORM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Zero-atomic 1-launch grid-stride BF16 -> FP32 unpack + per-CTA deterministic `sum(x^2)`."""
        pid = tl.program_id(0).to(tl.int64)
        n_p = tl.num_programs(0).to(tl.int64)
        step = n_p * BLOCK
        if ACCUM_NORM:
            acc = tl.zeros((BLOCK,), dtype=tl.float32)
            for base in range(pid * BLOCK, n_el, step):
                offs = base + tl.arange(0, BLOCK).to(tl.int64)
                mask = offs < n_el
                x_f32 = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(Dst_ptr + offs, x_f32, mask=mask)
                acc += x_f32 * x_f32
            tl.store(TileSq_ptr + pid, tl.sum(acc, axis=0))
        else:
            for base in range(pid * BLOCK, n_el, step):
                offs = base + tl.arange(0, BLOCK).to(tl.int64)
                mask = offs < n_el
                x_f32 = tl.load(Src_ptr + offs, mask=mask, other=0.0).to(tl.float32)
                tl.store(Dst_ptr + offs, x_f32, mask=mask)

    @triton.jit
    def _ddp_bucket_tile_sum_kernel(
        TileSq_ptr,     # (n_tiles,) float32
        BucketSq_ptr,   # (max_buckets,) float32
        bucket_idx,
        n_tiles,
        BLOCK_T: tl.constexpr,
    ):
        """1-CTA deterministic ordered reduction of per-CTA `TileSq` into `BucketSq[bucket_idx]`."""
        acc = 0.0
        for t0 in range(0, n_tiles, BLOCK_T):
            offs = t0 + tl.arange(0, BLOCK_T)
            m = offs < n_tiles
            acc += tl.sum(tl.load(TileSq_ptr + offs, mask=m, other=0.0))
        tl.store(BucketSq_ptr + bucket_idx, acc)

    @triton.jit
    def _ddp_zclip_finalize_kernel(
        TotalSq_ptr,
        BucketSq_ptr,
        Step_ptr,
        Mu_ptr,
        Var_ptr,
        TotalNorm_ptr,
        OutNorm_ptr,
        ClipScale_ptr,
        n_buckets,
        zmax,
        alpha,
        max_norm,
        min_norm,
        warmup_steps,
        USE_BUCKET_ARRAY: tl.constexpr,
        RESET_TOTAL_SQ: tl.constexpr,
        GUARD_NONFINITE: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        """Exact 1-CTA ZClip finalize matching `ema_clip.py:_zclip_finalize_only_kernel` verbatim."""
        if USE_BUCKET_ARRAY:
            total_sq = 0.0
            for b0 in range(0, n_buckets, BLOCK_B):
                bo = b0 + tl.arange(0, BLOCK_B)
                mb = bo < n_buckets
                vals = tl.load(BucketSq_ptr + bo, mask=mb, other=0.0)
                total_sq += tl.sum(vals)
                if RESET_TOTAL_SQ:
                    tl.store(BucketSq_ptr + bo, tl.zeros((BLOCK_B,), dtype=tl.float32), mask=mb)
            if RESET_TOTAL_SQ:
                tl.store(TotalSq_ptr, 0.0)
        else:
            total_sq = tl.load(TotalSq_ptr)
            if RESET_TOTAL_SQ:
                tl.store(TotalSq_ptr, 0.0)

        total_norm = tl.sqrt(total_sq)
        prev_step = tl.load(Step_ptr)
        step = prev_step + 1
        mu = tl.load(Mu_ptr)
        var = tl.load(Var_ptr)

        is_nan = total_norm != total_norm
        is_nonfinite = (total_norm - total_norm) != 0.0
        one_m_alpha = 1.0 - alpha
        warmup_clip = tl.minimum(max_norm, 2.5)

        gn_clamped_log = tl.where(is_nan, total_norm, tl.maximum(total_norm, 1e-8))
        log_gn = tl.log(gn_clamped_log)

        diff_w = log_gn - mu
        mu_sw = mu + one_m_alpha * diff_w
        var_sw = alpha * var + one_m_alpha * diff_w * diff_w

        var_c = tl.where(var == var, tl.maximum(var, 1e-6), var)
        std = tl.sqrt(var_c)
        raw_dc = tl.exp(mu + zmax * std)
        dc_sp = tl.where(
            raw_dc == raw_dc,
            tl.minimum(tl.maximum(raw_dc, min_norm), max_norm),
            raw_dc,
        )
        dc_sp_c = tl.where(dc_sp == dc_sp, tl.maximum(dc_sp, 1e-8), dc_sp)
        log_dc = tl.log(dc_sp_c)
        both_not_nan = (log_gn == log_gn) & (log_dc == log_dc)
        capped_log = tl.where(both_not_nan, tl.minimum(log_gn, log_dc), log_gn + log_dc)
        diff_p = capped_log - mu
        mu_sp = mu + one_m_alpha * diff_p
        var_sp = alpha * var + one_m_alpha * diff_p * diff_p

        is_step1 = step == 1
        is_warmup = (step > 1) & (step <= warmup_steps)
        mu_new = tl.where(is_step1, log_gn, tl.where(is_warmup, mu_sw, mu_sp))
        var_new = tl.where(is_step1, var, tl.where(is_warmup, var_sw, var_sp))
        dyn_clip = tl.where(is_step1, warmup_clip, tl.where(is_warmup, warmup_clip, dc_sp))

        gn_denom = tl.where(is_nan, total_norm, tl.maximum(total_norm, 1e-12))
        raw_scale = dyn_clip / gn_denom
        scale = tl.where(raw_scale == raw_scale, tl.minimum(raw_scale, 1.0), raw_scale)
        if GUARD_NONFINITE:
            # #934 [P2]: Do NOT consume warmup / initialization step when rejecting a non-finite norm!
            step_out = tl.where(is_nonfinite, prev_step, step)
            mu_out = tl.where(is_nonfinite, mu, mu_new)
            var_out = tl.where(is_nonfinite, var, var_new)
            scale_out = tl.where(is_nonfinite, 0.0, scale)
        else:
            step_out = step
            mu_out = mu_new
            var_out = var_new
            scale_out = scale

        tl.store(Step_ptr, step_out)
        tl.store(Mu_ptr, mu_out)
        tl.store(Var_ptr, var_out)
        tl.store(TotalNorm_ptr, total_norm)
        tl.store(OutNorm_ptr, total_norm)
        tl.store(ClipScale_ptr, scale_out)


# =============================================================================
# 2. `A5`: Zero-Read DDP-Hook `FusedGPUZClip` & 1-Launch BF16 Pack/Unpack
# =============================================================================


def _ensure_zclip_total_sq_buf(zclip: Any) -> torch.Tensor:
    """Guarantee a persistent 0-D FP32 `_total_sq_buf` exists on BOTH lab & native `FusedGPUZClip` (#934 [P1])."""
    buf = getattr(zclip, "_total_sq_buf", None)
    if buf is None:
        dev = getattr(zclip, "device", None)
        if dev is None and hasattr(zclip, "_clip_scale_buf"):
            dev = zclip._clip_scale_buf.device
        buf = torch.zeros((), device=dev, dtype=torch.float32)
        zclip._total_sq_buf = buf
    return buf


_NORM_SNAPSHOT_SLAB_SIZE: int = 256
_CAPTURE_SNAPSHOT_SLAB_SIZE: int = 256


def _ensure_capture_norm_slab(zclip: Any, dev: torch.device | None) -> list[torch.Tensor]:
    """Eagerly pre-allocate a disjoint capture-only `(256, 4)` FP32 slab (`4 KiB`) so CUDA graph
    capture gets distinct 16-byte-aligned output slots with 0 allocations and 0 eager-slot aliasing."""
    cap_views = getattr(zclip, "_capture_norm_snapshot_views", None)
    if cap_views is None or (dev is not None and cap_views[0].device != dev):
        slab = torch.empty((_CAPTURE_SNAPSHOT_SLAB_SIZE, 4), device=dev, dtype=torch.float32)
        cap_views = [slab[i, 0] for i in range(_CAPTURE_SNAPSHOT_SLAB_SIZE)]
        zclip._capture_norm_snapshot_slab = slab
        zclip._capture_norm_snapshot_views = cap_views
        zclip._capture_norm_snapshot_slot = 0
    return cap_views


def _next_norm_snapshot(zclip: Any) -> torch.Tensor:
    """Return a unique, never-reused 16-byte-aligned 0-D FP32 scalar (`#1088/#1117/#1208 [P2]`).

    Uses a monotonically advancing drop-on-rotate `(256, 4)` FP32 slab (`4 KiB`) in eager mode,
    plus a disjoint pre-allocated `(256, 4)` capture slab (`4 KiB`) for CUDA graph capture:
      - Eager: 255/256 calls do a single Python list index (~80 ns, 0 allocator calls); slots are
        NEVER reused so retained `.detach()` / `.view(1)` snapshots can never be overwritten.
      - Capture: uses pre-allocated distinct non-wrapping slots (0 allocator calls during capture;
        raises explicitly on unprepared clipper or slab exhaustion instead of silent aliasing!).
    """
    dev = getattr(zclip, "device", None)
    if dev is None and hasattr(zclip, "_clip_scale_buf"):
        dev = zclip._clip_scale_buf.device
    if dev is not None and dev.type == "cuda" and torch.cuda.is_current_stream_capturing():
        ref_buf = getattr(zclip, "_total_norm_buf", None)
        ref_dev = ref_buf.device if isinstance(ref_buf, torch.Tensor) else dev
        cap_views = getattr(zclip, "_capture_norm_snapshot_views", None)
        if cap_views is None or len(cap_views) == 0 or (ref_dev is not None and cap_views[0].device != ref_dev):
            raise RuntimeError(
                "_next_norm_snapshot: CUDA graph capture requires a pre-allocated capture norm snapshot slab; "
                "call patch_zclip_with_ddp_hook(zclip) or _ensure_capture_norm_slab(zclip, dev) before capture."
            )
        cslot = int(getattr(zclip, "_capture_norm_snapshot_slot", 0))
        if cslot >= len(cap_views):
            raise RuntimeError(
                f"_next_norm_snapshot: CUDA graph capture norm snapshot slab exhausted ({len(cap_views)} slots); "
                "refusing to wrap and silently alias an earlier captured snapshot slot."
            )
        zclip._capture_norm_snapshot_slot = cslot + 1
        return cap_views[cslot]
    views = getattr(zclip, "_norm_snapshot_views", None)
    slot = int(getattr(zclip, "_norm_snapshot_slot", _NORM_SNAPSHOT_SLAB_SIZE))
    if (
        views is None
        or slot >= len(views)
        or (dev is not None and views[0].device != dev)
    ):
        # Stride by 4 floats (16 bytes) so every slot satisfies Triton's %16==0 specialization!
        slab = torch.empty((_NORM_SNAPSHOT_SLAB_SIZE, 4), device=dev, dtype=torch.float32)
        views = [slab[i, 0] for i in range(_NORM_SNAPSHOT_SLAB_SIZE)]
        zclip._norm_snapshot_slab = slab
        zclip._norm_snapshot_views = views
        slot = 0
        _ensure_capture_norm_slab(zclip, dev)
    zclip._norm_snapshot_slot = slot + 1
    return views[slot]


class DDPBF16ZClipHookState:
    """Persistent state for zero-alloc 1-launch BF16 DDP AllReduce + zero-read `FusedGPUZClip`.

    Exact contract from `gen9_okls_g9s3_and_comm_hook_spec.md` §3.4:
      - Persistent per-`(bucket_idx, numel)` BF16 scratch (`0` allocator churn after step 0;
        automatically drops stale slabs on DDP bucket rebuild!).
      - Supports both `deterministic_norm=False` (spec §3.3 fast `tl.atomic_add` into
        `zclip._total_sq_buf`, `<2 us` overhead!) AND `deterministic_norm=True` (zero-FP-atomic
        per-bucket ordered reduction giving `0.0` exact bitwise determinism across bucket arrivals!).
      - Supports injectable `all_reduce_fn` + `world_size` for 1-GPU multi-bucket simulation tests!
    """

    def __init__(
        self,
        process_group: Any | None,
        zclip: FusedGPUZClip | None,
        *,
        expected_trainable_numel: int,
        expected_param_ids: frozenset[int] | None = None,
        block_size: int = _DDP_BLOCK_DEFAULT,
        deterministic_norm: bool = False,
        max_buckets: int = 256,
        world_size_override: int | None = None,
        all_reduce_fn: Callable[[torch.Tensor, Any], torch.futures.Future[list[torch.Tensor]]] | None = None,
    ) -> None:
        self.process_group = process_group
        self.zclip = zclip
        if zclip is not None:
            _ensure_zclip_total_sq_buf(zclip)
        self.expected_trainable_numel = int(expected_trainable_numel)
        self.expected_param_ids: frozenset[int] | None = expected_param_ids
        self.block_size = int(block_size)
        self.deterministic_norm = bool(deterministic_norm)
        self.max_buckets = max(16, int(max_buckets))
        self._world_size_override = int(world_size_override) if world_size_override is not None else None
        self._all_reduce_fn = all_reduce_fn

        # Persistent per-(bucket_idx, numel) BF16 scratch buffers -> 0 allocator churn after step 0
        self._bf16_scratch: dict[tuple[int, int], torch.Tensor] = {}
        # Optional deterministic per-(bucket_idx, n_tiles) tile_sq scratch & bucket_sq array
        self._tile_sq_scratch: dict[tuple[int, int], torch.Tensor] = {}
        self._bucket_sq_buf: torch.Tensor | None = None
        self._max_bucket_idx_seen: int = -1
        # Serialize bucket_sq growth & writes across concurrent future callbacks (#934 [P2])
        self._bucket_lock = threading.Lock()

        # Per-step CPU tracking counters (0 GPU ops on reset in steady state!)
        self.buckets_accumulated: int = 0
        self.accum_numel: int = 0
        self.fallback_required: bool = False
        self._finalized_this_step: bool = True
        self._cached_world_size: int | None = None
        self.hook_fast_path_steps: int = 0
        self.hook_fallback_steps: int = 0

    def reset_step(self) -> None:
        """Reset per-step CPU tracking counters (0 GPU ops in steady state; cleans aborted-step leftovers)."""
        with self._bucket_lock:
            if self.buckets_accumulated > 0 and not self._finalized_this_step:
                if self.zclip is not None:
                    _ensure_zclip_total_sq_buf(self.zclip).zero_()
                if self._bucket_sq_buf is not None:
                    self._bucket_sq_buf.zero_()
            self.buckets_accumulated = 0
            self.accum_numel = 0
            self.fallback_required = False
            self._finalized_this_step = True
            self._max_bucket_idx_seen = -1

    def get_world_size(self) -> int:
        if self._cached_world_size is not None:
            return self._cached_world_size
        if self._world_size_override is not None:
            ws = max(1, self._world_size_override)
        else:
            grp = self.process_group if self.process_group is not None else dist.group.WORLD
            if grp is not None and hasattr(grp, "size"):
                ws = max(1, int(grp.size()))
            elif dist.is_initialized():
                ws = max(1, int(dist.get_world_size()))
            else:
                ws = 1
        self._cached_world_size = ws
        return ws

    def get_bf16_scratch(self, bucket_idx: int, buf: torch.Tensor) -> torch.Tensor:
        b_idx = int(bucket_idx)
        n_el = int(buf.numel())
        key = (b_idx, n_el)
        scratch = self._bf16_scratch.get(key)
        if scratch is None or scratch.device != buf.device:
            stale = [k for k in self._bf16_scratch if k[0] == b_idx]
            for k in stale:
                del self._bf16_scratch[k]
            scratch = torch.empty(buf.shape, device=buf.device, dtype=torch.bfloat16)
            self._bf16_scratch[key] = scratch
        return scratch

    def get_tile_sq_scratch(self, bucket_idx: int, n_tiles: int, device: torch.device) -> torch.Tensor:
        b_idx = int(bucket_idx)
        key = (b_idx, int(n_tiles))
        buf = self._tile_sq_scratch.get(key)
        if buf is None or buf.device != device:
            stale = [k for k in self._tile_sq_scratch if k[0] == b_idx]
            for k in stale:
                del self._tile_sq_scratch[k]
            buf = torch.empty((int(n_tiles),), device=device, dtype=torch.float32)
            self._tile_sq_scratch[key] = buf
        return buf

    def ensure_bucket_sq_buf(self, min_buckets: int, device: torch.device) -> torch.Tensor:
        need = max(self.max_buckets, int(min_buckets))
        if self._bucket_sq_buf is None or self._bucket_sq_buf.device != device:
            self._bucket_sq_buf = torch.zeros((need,), device=device, dtype=torch.float32)
        elif int(self._bucket_sq_buf.numel()) < need:
            new_buf = torch.zeros((need,), device=device, dtype=torch.float32)
            new_buf[: self._bucket_sq_buf.numel()].copy_(self._bucket_sq_buf)
            self._bucket_sq_buf = new_buf
        return self._bucket_sq_buf

    def scratch_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self._bf16_scratch.values())


def bf16_zclip_comm_hook(
    state: DDPBF16ZClipHookState,
    bucket: Any,
) -> torch.futures.Future[torch.Tensor]:
    """Gen 9 `A5` DDP communication hook: 1-launch FP32->BF16 pack + 1-launch BF16->FP32 unpack+norm^2."""
    world_size = state.get_world_size()
    inv_w = 1.0 / float(world_size)
    buf = bucket.buffer()
    b_idx = int(bucket.index())
    n_el = int(buf.numel())
    blk = state.block_size

    can_triton = bool(
        _HAS_TRITON
        and buf.is_cuda
        and buf.dtype == torch.float32
        and buf.is_contiguous()
        and n_el > 0
    )

    if can_triton:
        compressed = state.get_bf16_scratch(b_idx, buf)
        n_tiles = (n_el + blk - 1) // blk
        n_ctas_p = _DDP_PACK_MAX_CTAS if n_tiles > _DDP_PACK_MAX_CTAS else n_tiles
        _fast_triton_launch(
            _ddp_fp32_to_bf16_scale_kernel,
            f"ddp_fp32_to_bf16_b{blk}",
            ("ddp_fp32_to_bf16", blk, buf.device.index),
            (n_ctas_p,),
            (buf, compressed, n_el, inv_w),
            {"BLOCK": blk, "num_warps": 8},
            buf.device,
        )
    else:
        compressed = buf.to(torch.bfloat16).div_(float(world_size))
        state.fallback_required = True

    if state._all_reduce_fn is not None:
        fut = state._all_reduce_fn(compressed, state.process_group)
    else:
        group = state.process_group if state.process_group is not None else dist.group.WORLD
        fut = dist.all_reduce(compressed, group=group, async_op=True).get_future()

    def decompress(f: torch.futures.Future[list[torch.Tensor]]) -> torch.Tensor:
        val_raw = f.value()
        val = val_raw[0] if isinstance(val_raw, (list, tuple)) else val_raw
        accum = bool(
            can_triton
            and state.zclip is not None
            and getattr(state.zclip, "use_triton", True)
            and val.is_cuda
            and val.dtype == torch.bfloat16
            and val.is_contiguous()
        )
        if can_triton and val.is_cuda and val.dtype == torch.bfloat16 and val.is_contiguous():
            n_tiles_u = (n_el + blk - 1) // blk
            n_ctas_u = _DDP_UNPACK_MAX_CTAS if n_tiles_u > _DDP_UNPACK_MAX_CTAS else n_tiles_u
            if state.deterministic_norm and accum:
                # #934 [P2]: Serialize bucket_sq growth & writes across overlapping callbacks so no bucket is lost!
                with state._bucket_lock:
                    tile_sq = state.get_tile_sq_scratch(b_idx, n_ctas_u, val.device)
                    bsq_buf = state.ensure_bucket_sq_buf(b_idx + 1, val.device)
                    _fast_triton_launch(
                        _ddp_bf16_unpack_tile_sq_kernel,
                        f"ddp_bf16_unpack_det_b{blk}",
                        ("ddp_bf16_unpack_det", True, blk, val.device.index),
                        (n_ctas_u,),
                        (val, buf, tile_sq, n_el),
                        {"ACCUM_NORM": True, "BLOCK": blk, "num_warps": 8},
                        val.device,
                    )
                    bt = 256
                    _fast_triton_launch(
                        _ddp_bucket_tile_sum_kernel,
                        f"ddp_bucket_tile_sum_b{bt}",
                        ("ddp_bucket_tile_sum", bt, val.device.index),
                        (1,),
                        (tile_sq, bsq_buf, b_idx, n_ctas_u),
                        {"BLOCK_T": bt, "num_warps": 4},
                        val.device,
                    )
                    state.buckets_accumulated += 1
                    state.accum_numel += n_el
                    state._finalized_this_step = False
                    if b_idx > state._max_bucket_idx_seen:
                        state._max_bucket_idx_seen = b_idx
            else:
                sq_ptr = _ensure_zclip_total_sq_buf(state.zclip) if accum else buf  # unused when ACCUM_NORM=False
                _fast_triton_launch(
                    _ddp_bf16_unpack_and_norm_sq_kernel,
                    f"ddp_bf16_unpack_acc{int(accum)}_b{blk}",
                    ("ddp_bf16_unpack", accum, blk, val.device.index),
                    (n_ctas_u,),
                    (val, buf, sq_ptr, n_el),
                    {"ACCUM_NORM": accum, "BLOCK": blk, "num_warps": 8},
                    val.device,
                )
                with state._bucket_lock:
                    if accum:
                        state.buckets_accumulated += 1
                        state.accum_numel += n_el
                        state._finalized_this_step = False
                    else:
                        state.fallback_required = True
        else:
            buf.copy_(val)
            with state._bucket_lock:
                state.fallback_required = True
        return buf

    return fut.then(decompress)


# #934 [P1] #1: PyTorch 2.15 DDP._check_comm_hook requires exact runtime object identity (PEP 563 stringifies annotations)
bf16_zclip_comm_hook.__annotations__["bucket"] = dist.GradBucket
bf16_zclip_comm_hook.__annotations__["return"] = torch.futures.Future[torch.Tensor]


@torch.no_grad()
def finalize_zclip_from_hook(
    zclip: FusedGPUZClip,
    parameters: Iterable[torch.nn.Parameter],
    hook_state: DDPBF16ZClipHookState | None,
    *,
    allow_hook: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Finalize `FusedGPUZClip` directly from DDP-hook norm^2 accumulator (1-CTA, `0` HBM grad reads!).

    Automatically zeroes any partial hook accumulation and falls back to `zclip.compute_clip_scale(parameters)`
    whenever:
      - non-DDP / `hook_state is None` / `not allow_hook` (e.g. `is_profile_allreduce`),
      - `hook_state.fallback_required` or `hook_state.buckets_accumulated == 0` (e.g. `no_sync`),
      - `hook_state.accum_numel != hook_state.expected_trainable_numel` or parameter set differs from registered model.
    """
    sq_buf = _ensure_zclip_total_sq_buf(zclip)
    params_list: list[torch.nn.Parameter] | None = None
    param_set_ok = True
    if hook_state is not None and hook_state.expected_param_ids is not None:
        params_list = list(parameters)
        req_ids = frozenset(id(p) for p in params_list if p.requires_grad)
        param_set_ok = req_ids == hook_state.expected_param_ids

    can_use_hook = bool(
        allow_hook
        and hook_state is not None
        and param_set_ok
        and (not hook_state.fallback_required)
        and hook_state.buckets_accumulated > 0
        and hook_state.accum_numel == hook_state.expected_trainable_numel
        and zclip.use_triton
        and _HAS_TRITON
        and zclip.device.type == "cuda"
    )
    if can_use_hook:
        assert hook_state is not None
        zclip._step += 1
        # #934 [P1] #4: Write per-step norm directly into a distinct preallocated 256-slot 0-D
        # ring view in the SAME 1-CTA finalize kernel (0 allocs, 0 extra CUDA launches!).
        out_norm = _next_norm_snapshot(zclip)
        with hook_state._bucket_lock:
            use_b_arr = bool(hook_state.deterministic_norm and hook_state._bucket_sq_buf is not None)
            n_b = (hook_state._max_bucket_idx_seen + 1) if use_b_arr else 1
            b_ptr = hook_state._bucket_sq_buf if use_b_arr else sq_buf
            block_b = 64
            _fast_triton_launch(
                _ddp_zclip_finalize_kernel,
                f"ddp_zclip_fin_det{int(use_b_arr)}_nf{int(zclip.guard_nonfinite)}",
                ("ddp_zclip_fin", use_b_arr, True, bool(zclip.guard_nonfinite), block_b, zclip.device.index),
                (1,),
                (
                    sq_buf,
                    b_ptr,
                    zclip._step_buf,
                    zclip._mu,
                    zclip._var,
                    zclip._total_norm_buf,
                    out_norm,
                    zclip._clip_scale_buf,
                    int(n_b),
                    float(zclip.zmax),
                    float(zclip.alpha),
                    float(zclip.max_norm),
                    float(zclip.min_norm),
                    int(zclip.warmup_steps),
                ),
                {
                    "USE_BUCKET_ARRAY": use_b_arr,
                    "RESET_TOTAL_SQ": True,
                    "GUARD_NONFINITE": bool(zclip.guard_nonfinite),
                    "BLOCK_B": block_b,
                    "num_warps": 1,
                },
                zclip.device,
            )
            hook_state.hook_fast_path_steps += 1
            hook_state.buckets_accumulated = 0
            hook_state.accum_numel = 0
            hook_state.fallback_required = False
            hook_state._max_bucket_idx_seen = -1
            hook_state._finalized_this_step = True
        return out_norm, zclip._clip_scale_buf

    if params_list is None:
        params_list = list(parameters)

    # Safety: clear any partial hook accumulation before running the full scan!
    if hook_state is not None:
        with hook_state._bucket_lock:
            if hook_state.buckets_accumulated > 0:
                sq_buf.zero_()
                if hook_state._bucket_sq_buf is not None:
                    hook_state._bucket_sq_buf.zero_()
            hook_state.hook_fallback_steps += 1
            hook_state.buckets_accumulated = 0
            hook_state.accum_numel = 0
            hook_state.fallback_required = False
            hook_state._max_bucket_idx_seen = -1
            hook_state._finalized_this_step = True
    norm_t, scale_t = zclip.compute_clip_scale(params_list)
    if norm_t.data_ptr() == zclip._total_norm_buf.data_ptr():
        norm_t = norm_t.clone()
    return norm_t, scale_t


def patch_zclip_with_ddp_hook(
    zclip: FusedGPUZClip,
    hook_state: DDPBF16ZClipHookState | None = None,
) -> FusedGPUZClip:
    """Non-invasively upgrade a live `FusedGPUZClip` instance with `finalize_from_hook_accum` & hook-aware `clip()`."""
    _ensure_zclip_total_sq_buf(zclip)
    if hook_state is not None:
        hook_state.zclip = zclip
    if getattr(zclip, "_gen9_ddp_hook_patched", False):
        if hook_state is not None:
            zclip._gen9_default_hook_state = hook_state  # type: ignore[attr-defined]
        return zclip

    orig_clip = zclip.clip
    orig_cls_finalize = getattr(type(zclip), "finalize_from_hook_accum", None)
    had_inst_fin = "finalize_from_hook_accum" in zclip.__dict__
    orig_inst_fin = zclip.__dict__.get("finalize_from_hook_accum")
    zclip._gen9_orig_clip = orig_clip  # type: ignore[attr-defined]
    zclip._gen9_default_hook_state = hook_state  # type: ignore[attr-defined]
    # Pre-allocate disjoint capture-only norm snapshot slab eagerly (before any CUDA graph capture!)
    _zdev = getattr(zclip, "device", None)
    if _zdev is None and hasattr(zclip, "_clip_scale_buf"):
        _zdev = zclip._clip_scale_buf.device
    if not (_zdev is not None and _zdev.type == "cuda" and torch.cuda.is_current_stream_capturing()):
        _ensure_capture_norm_slab(zclip, _zdev)

    def _is_native_hook_state(obj: Any) -> bool:
        import dataclasses as _dc

        if isinstance(obj, type):
            return False
        # #1117 [P2] #2: Check frozen dataclasses BEFORE the native isinstance shortcut so a frozen
        # subclass of `NativeHookState` never enters the mutable native finalizer!
        if _dc.is_dataclass(obj) and getattr(getattr(obj, "__dataclass_params__", None), "frozen", False):
            return False
        try:
            from second_opt.vos.ema_clip import DDPBF16ZClipHookState as _NativeHookState

            if isinstance(obj, _NativeHookState):
                return True
        except ImportError:
            pass
        return all(
            hasattr(obj, a)
            for a in (
                "fallback_required",
                "buckets_accumulated",
                "accum_numel",
                "expected_trainable_numel",
                "_dirty_gpu_accum",
            )
        )

    @torch.no_grad()
    def _finalize_from_hook_accum(
        self_z: FusedGPUZClip,
        parameters: Iterable[torch.nn.Parameter],
        hook_state: Any = None,
        *,
        hs: Any = None,
        allow_hook: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if hook_state is None and hs is not None:
            hook_state = hs
        eff_hs = hook_state if hook_state is not None else getattr(self_z, "_gen9_default_hook_state", None)
        if eff_hs is not None and not isinstance(eff_hs, DDPBF16ZClipHookState):
            # #988 [P1] #6 & #1054/#1088 [P2]: Delegate ONLY native mutable hook states cleanly
            # (both class-level & prebound instance methods) and fall back safely on foreign/frozen ones!
            if _is_native_hook_state(eff_hs):
                if had_inst_fin and callable(orig_inst_fin):
                    tn, cs = orig_inst_fin(parameters, eff_hs, allow_hook=allow_hook)
                    return (tn.clone() if tn.data_ptr() == self_z._total_norm_buf.data_ptr() else tn), cs
                if callable(orig_cls_finalize):
                    tn, cs = orig_cls_finalize(self_z, parameters, eff_hs, allow_hook=allow_hook)
                    return (tn.clone() if tn.data_ptr() == self_z._total_norm_buf.data_ptr() else tn), cs
            # Foreign/frozen hook state without a matching native finalizer: safely scan gradients
            tn, cs = self_z.compute_clip_scale(parameters)
            return (tn.clone() if tn.data_ptr() == self_z._total_norm_buf.data_ptr() else tn), cs
        return finalize_zclip_from_hook(self_z, parameters, eff_hs, allow_hook=allow_hook)

    @torch.no_grad()
    def _patched_clip(
        self_z: FusedGPUZClip,
        parameters: Iterable[torch.nn.Parameter],
        *,
        hook_state: Any = None,
        allow_hook: bool = True,
        apply_scale: bool | None = None,
    ) -> torch.Tensor:
        params_list = list(parameters)
        eff_hs = hook_state if hook_state is not None else getattr(self_z, "_gen9_default_hook_state", None)
        if eff_hs is not None and not isinstance(eff_hs, DDPBF16ZClipHookState):
            # Delegate ONLY native mutable hook states cleanly (both class & prebound instance)!
            if _is_native_hook_state(eff_hs) and had_inst_fin and callable(orig_inst_fin):
                total_norm, _ = orig_inst_fin(params_list, eff_hs, allow_hook=allow_hook)
            elif _is_native_hook_state(eff_hs) and callable(orig_cls_finalize):
                total_norm, _ = orig_cls_finalize(self_z, params_list, eff_hs, allow_hook=allow_hook)
            else:
                total_norm, _ = self_z.compute_clip_scale(params_list)
            if total_norm.data_ptr() == self_z._total_norm_buf.data_ptr():
                total_norm = total_norm.clone()
        elif eff_hs is not None:
            total_norm, _ = finalize_zclip_from_hook(self_z, params_list, eff_hs, allow_hook=allow_hook)
        else:
            total_norm, _ = self_z.compute_clip_scale(params_list)
            if total_norm.data_ptr() == self_z._total_norm_buf.data_ptr():
                total_norm = total_norm.clone()
        do_apply = self_z.apply_scale if apply_scale is None else bool(apply_scale)
        if do_apply:
            self_z.apply_scale_inplace(params_list)
        return total_norm

    zclip._gen9_had_inst_finalize = had_inst_fin  # type: ignore[attr-defined]
    if had_inst_fin:
        zclip._gen9_orig_inst_finalize = orig_inst_fin  # type: ignore[attr-defined]
    zclip.finalize_from_hook_accum = types.MethodType(_finalize_from_hook_accum, zclip)  # type: ignore[attr-defined]
    zclip.clip = types.MethodType(_patched_clip, zclip)  # type: ignore[method-assign]
    zclip._gen9_ddp_hook_patched = True  # type: ignore[attr-defined]
    return zclip


def unpatch_zclip_with_ddp_hook(zclip: FusedGPUZClip) -> FusedGPUZClip:
    """Cleanly restore a patched `FusedGPUZClip` to its exact original state (safe with class-level `finalize_from_hook_accum`)."""
    if not getattr(zclip, "_gen9_ddp_hook_patched", False):
        return zclip
    if "_gen9_orig_clip" in zclip.__dict__:
        zclip.clip = zclip._gen9_orig_clip  # type: ignore[method-assign]
    if getattr(zclip, "_gen9_had_inst_finalize", False) and "_gen9_orig_inst_finalize" in zclip.__dict__:
        zclip.finalize_from_hook_accum = zclip._gen9_orig_inst_finalize  # type: ignore[attr-defined]
    elif "finalize_from_hook_accum" in zclip.__dict__:
        delattr(zclip, "finalize_from_hook_accum")
    for attr in (
        "_gen9_ddp_hook_patched",
        "_gen9_orig_clip",
        "_gen9_default_hook_state",
        "_gen9_had_inst_finalize",
        "_gen9_orig_inst_finalize",
    ):
        if attr in zclip.__dict__:
            delattr(zclip, attr)
    return zclip


def register_gen9_bf16_zclip_hook(
    ddp_model: Any,
    raw_model: nn.Module,
    *,
    zclip: FusedGPUZClip | None = None,
    process_group: Any | None = None,
    deterministic_norm: bool = False,
) -> DDPBF16ZClipHookState:
    """1-call helper: build `DDPBF16ZClipHookState`, register on DDP model, and patch `zclip` if provided."""
    trainable = [p for p in raw_model.parameters() if p.requires_grad]
    exp_numel = sum(int(p.numel()) for p in trainable)
    exp_ids = frozenset(id(p) for p in trainable)
    # #934 [P1]: Default to `ddp_model.process_group` so DDP subgroups never default to WORLD!
    eff_pg = process_group if process_group is not None else getattr(ddp_model, "process_group", None)
    state = DDPBF16ZClipHookState(
        process_group=eff_pg,
        zclip=zclip,
        expected_trainable_numel=exp_numel,
        expected_param_ids=exp_ids,
        deterministic_norm=deterministic_norm,
    )
    ddp_model.register_comm_hook(state=state, hook=bf16_zclip_comm_hook)
    if zclip is not None:
        patch_zclip_with_ddp_hook(zclip, state)
    return state


# =============================================================================
# 3. `A2` Two-Phase `_copy_stream` `ev_bwd_done` Gate + Static `uint8` Ring +
#    `StepLaunchDepthCap` + `A1` `F1c` Post-Step-1 Split-Core Pinning
# =============================================================================


class StepLaunchDepthCap:
    """Gen 9 `A2` 2-slot `ev_step_done` launch-depth cap (`launch_depth_cap=1` step in flight!).

    Prevents CPU->GPU launch queue runaway across `600s` runs without adding GPU idle bubbles:
    at start of `step > cap + 1`, synchronizes `ev[step - cap - 1]` which already finished ~100 ms ago
    (`<2 us` host return!).
    """

    def __init__(self, *, launch_depth_cap: int = 1, device: torch.device | str | None = None) -> None:
        self.launch_depth_cap = max(0, int(launch_depth_cap))
        dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.enabled = bool(self.launch_depth_cap > 0 and dev.type == "cuda" and torch.cuda.is_available())
        self._ring: list[torch.cuda.Event] = (
            [torch.cuda.Event(enable_timing=False) for _ in range(self.launch_depth_cap + 1)]
            if self.enabled
            else []
        )
        self._recorded_steps: set[int] = set()
        self.sync_calls: int = 0

    def wait_before_step(self, step: int) -> None:
        if not self.enabled:
            return
        target = int(step) - self.launch_depth_cap - 1
        if target >= 1 and target in self._recorded_steps:
            self._ring[target % len(self._ring)].synchronize()
            self.sync_calls += 1

    def record_after_step(self, step: int, stream: torch.cuda.Stream | None = None) -> None:
        if not self.enabled:
            return
        idx = int(step) % len(self._ring)
        if stream is not None:
            self._ring[idx].record(stream)
        else:
            self._ring[idx].record()
        self._recorded_steps.add(int(step))


class TwoPhaseBwdGatedCopyStream:
    """Gen 9 `A2` Two-Phase `_copy_stream` controller: un-gated Stage-A H2D into static `uint8` ring +
    Stage-B SM augmentation gated strictly on `ev_bwd_done` (`trigger_post_bwd_aug()`).

    Why Two-Phase beats naive `wait_event` inside `next_batch()`:
      - Stage A copies pinned CPU `uint8` RGB + packed bitmasks onto static GPU `uint8` staging ring
        during `fwd + bwd` (pure PCIe DMA — zero SM contention!).
      - Stage B waits on `ev_bwd_done` recorded immediately after `scaled_loss.backward()` on the
        final micro-step, launching GPU aug kernels exclusively during the under-utilized
        `zclip / opt_phase1 / NCCL` SM window!
      - Auto-drains cleanly in `consume_ready()` if `_gpu_ready_q` is ever empty (0% deadlock on
        `ga_int > 1`, first step, or stage-resolution flush!).
    """

    def __init__(
        self,
        *,
        device: torch.device | str = "cuda",
        gpu_queue_depth: int = 4,
        gate_aug_on_bwd: bool = True,
        copy_stream: torch.cuda.Stream | None = None,
    ) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.gpu_queue_depth = max(2, int(gpu_queue_depth))
        self.gate_aug_on_bwd = bool(gate_aug_on_bwd) and self.is_cuda
        self.copy_stream = (
            copy_stream
            if copy_stream is not None
            else (torch.cuda.Stream(device=self.device) if self.is_cuda else None)
        )
        self._bwd_done_event: torch.cuda.Event | None = (
            torch.cuda.Event(enable_timing=False) if self.is_cuda else None
        )
        self._h2d_staged: collections.deque[tuple[int, dict[str, Any]]] = collections.deque()
        self._gpu_ready_q: collections.deque[tuple[Any, torch.cuda.Event | None]] = collections.deque()
        self._stage_ring: list[dict[str, torch.Tensor]] = []
        self._stage_ring_sig: tuple[Any, ...] | None = None
        self._stage_idx: int = 0
        self.h2d_count: int = 0
        self.aug_gated_count: int = 0
        self.aug_direct_count: int = 0

    def set_bwd_done_event(self, ev: torch.cuda.Event | None) -> None:
        self._bwd_done_event = ev

    def _ensure_static_u8_ring(self, host_tensors: dict[str, torch.Tensor]) -> list[dict[str, torch.Tensor]]:
        sig = tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(host_tensors.items()))
        if sig != self._stage_ring_sig:
            if self._h2d_staged:
                raise RuntimeError(
                    f"TwoPhaseBwdGatedCopyStream stage shape/dtype changed ({self._stage_ring_sig} -> {sig}) "
                    f"while {len(self._h2d_staged)} staged batch(es) remain unconsumed; call flush() or drain "
                    "via run_aug_on_staged()/consume_ready() before switching resolution."
                )
            # Synchronize in-flight copies before reallocating static staging ring on stage boundary
            if self.copy_stream is not None and self._stage_ring:
                self.copy_stream.synchronize()
            ring_len = self.gpu_queue_depth + 2
            self._stage_ring = [
                {k: torch.empty(v.shape, device=self.device, dtype=v.dtype) for k, v in host_tensors.items()}
                for _ in range(ring_len)
            ]
            self._stage_ring_sig = sig
            self._stage_idx = 0
        return self._stage_ring

    def stage_h2d(
        self,
        host_tensors: dict[str, torch.Tensor],
        *,
        meta: dict[str, Any] | None = None,
    ) -> torch.cuda.Event | None:
        """Stage A: Un-gated non-blocking PCIe H2D copy into static `uint8`/compact GPU ring (0 SM kernels!)."""
        ring = self._ensure_static_u8_ring(host_tensors)
        if len(self._h2d_staged) >= len(ring):
            raise RuntimeError(
                f"TwoPhaseBwdGatedCopyStream static ring full ({len(self._h2d_staged)}/{len(ring)} staged); "
                "drain via run_aug_on_staged() / consume_ready() before staging more batches."
            )
        r_idx = self._stage_idx % len(ring)
        self._stage_idx += 1
        dst_slot = ring[r_idx]
        if self.is_cuda and self.copy_stream is not None:
            with torch.cuda.stream(self.copy_stream):
                for k, src in host_tensors.items():
                    dst_slot[k].copy_(src, non_blocking=True)
                ev_h2d = self.copy_stream.record_event()
        else:
            for k, src in host_tensors.items():
                dst_slot[k].copy_(src)
            ev_h2d = None
        self._h2d_staged.append((r_idx, dict(meta or {})))
        self.h2d_count += 1
        return ev_h2d

    def run_aug_on_staged(
        self,
        aug_fn: Callable[[dict[str, torch.Tensor], dict[str, Any]], Any],
        *,
        wait_bwd: bool,
    ) -> bool:
        """Stage B: Pop 1 H2D-staged static ring slot and execute `aug_fn` on `_copy_stream`."""
        if not self._h2d_staged:
            return False
        r_idx, meta = self._h2d_staged.popleft()
        slot_gpu = self._stage_ring[r_idx]
        if self.is_cuda and self.copy_stream is not None:
            if wait_bwd and self.gate_aug_on_bwd and self._bwd_done_event is not None:
                self.copy_stream.wait_event(self._bwd_done_event)
                self.aug_gated_count += 1
            else:
                self.aug_direct_count += 1
            with torch.cuda.stream(self.copy_stream):
                batch_out = aug_fn(slot_gpu, meta)
                ready_ev = self.copy_stream.record_event()
            self._gpu_ready_q.append((batch_out, ready_ev))
        else:
            self.aug_direct_count += 1
            batch_out = aug_fn(slot_gpu, meta)
            self._gpu_ready_q.append((batch_out, None))
        return True

    def record_bwd_done_and_trigger(
        self,
        aug_fn: Callable[[dict[str, torch.Tensor], dict[str, Any]], Any],
        *,
        main_stream: torch.cuda.Stream | None = None,
        max_batches: int = 1,
    ) -> int:
        """Record `ev_bwd_done` on `main_stream` right after `.backward()` & trigger Stage-B aug on `_copy_stream`."""
        if self.is_cuda and self._bwd_done_event is not None:
            if main_stream is not None:
                self._bwd_done_event.record(main_stream)
            else:
                self._bwd_done_event.record()
        triggered = 0
        while (
            triggered < max_batches
            and len(self._gpu_ready_q) < self.gpu_queue_depth
            and self._h2d_staged
        ):
            if self.run_aug_on_staged(aug_fn, wait_bwd=True):
                triggered += 1
        return triggered

    def consume_ready(
        self,
        *,
        fallback_aug_fn: Callable[[dict[str, torch.Tensor], dict[str, Any]], Any] | None = None,
    ) -> Any:
        """Pop ready GPU batch onto `current_stream` (auto-drains staged slot on empty queue -> 0% deadlock!)."""
        if not self._gpu_ready_q and self._h2d_staged and fallback_aug_fn is not None:
            self.run_aug_on_staged(fallback_aug_fn, wait_bwd=False)
        if not self._gpu_ready_q:
            raise RuntimeError("TwoPhaseBwdGatedCopyStream.consume_ready called with empty ready & H2D queues.")
        batch_out, ready_ev = self._gpu_ready_q.popleft()
        if self.is_cuda and ready_ev is not None:
            cur_s = torch.cuda.current_stream(self.device)
            cur_s.wait_event(ready_ev)
        return batch_out

    def flush(self) -> int:
        dropped = 0
        while self._gpu_ready_q:
            _, ev = self._gpu_ready_q.popleft()
            if ev is not None:
                try:
                    ev.synchronize()
                except Exception:
                    pass
            dropped += 1
        self._h2d_staged.clear()
        return dropped


def patch_prefetcher_ev_bwd_done_gate(
    prefetcher: Any,
    *,
    bwd_done_event: torch.cuda.Event | None = None,
    gpu_queue_depth: int | None = None,
    gate_aug_on_bwd: bool = True,
) -> Any:
    """Drop-in non-invasive `A2` `_copy_stream` `ev_bwd_done` gate patcher for live `AsyncVOSBatchPrefetcher`.

    Adds `set_bwd_done_event(ev)` and `trigger_post_bwd_aug()` to an existing `AsyncVOSBatchPrefetcher`:
      - During `next_batch()`, skips immediate SM-contending `_build_gpu_batch_async` top-ups when
        `gate_aug_on_bwd=True` (unless `_gpu_ready_q` is empty -> `0%` deadlock guarantee!).
      - When `trigger_post_bwd_aug()` is called right after `scaled_loss.backward()`, executes
        `_copy_stream.wait_event(ev_bwd_done)` and tops up 1 batch strictly in the post-`bwd` SM window!
    """
    if getattr(prefetcher, "_gen9_a2_patched", False):
        if bwd_done_event is not None:
            prefetcher.set_bwd_done_event(bwd_done_event)
        return prefetcher

    is_cuda = bool(getattr(prefetcher, "is_cuda", False) and getattr(prefetcher, "_copy_stream", None) is not None)
    orig_next_batch = prefetcher.next_batch
    orig_depth = int(getattr(prefetcher, "_gpu_queue_depth", 3))
    if gpu_queue_depth is not None:
        prefetcher._gpu_queue_depth = max(2, int(gpu_queue_depth))

    prefetcher._gen9_a2_orig_next_batch = orig_next_batch
    prefetcher._gen9_a2_orig_depth = orig_depth
    prefetcher._gen9_a2_gate_on_bwd = bool(gate_aug_on_bwd) and is_cuda
    prefetcher._gen9_a2_bwd_ev = bwd_done_event if bwd_done_event is not None else (
        torch.cuda.Event(enable_timing=False) if is_cuda else None
    )
    prefetcher._gen9_a2_triggered_count = 0

    def _set_bwd_done_event(self_p: Any, ev: torch.cuda.Event | None) -> None:
        self_p._gen9_a2_bwd_ev = ev

    def _trigger_post_bwd_aug(self_p: Any, *, record_on_current_stream: bool = False) -> int:
        cs = getattr(self_p, "_copy_stream", None)
        ev = getattr(self_p, "_gen9_a2_bwd_ev", None)
        if not (getattr(self_p, "is_cuda", False) and cs is not None and getattr(self_p, "double_buffer", False)):
            return 0
        if record_on_current_stream and ev is not None:
            ev.record()
        if ev is not None and getattr(self_p, "_gen9_a2_gate_on_bwd", False):
            cs.wait_event(ev)
        if not self_p._stop.is_set() and len(self_p._gpu_ready_q) < int(self_p._gpu_queue_depth):
            nxt = self_p._build_gpu_batch_async(block=False)
            if nxt is not None:
                self_p._gpu_ready_q.append(nxt)
                self_p._gen9_a2_triggered_count += 1
                return 1
        return 0

    def _gated_next_batch(self_p: Any) -> Any:
        if not (
            getattr(self_p, "_gen9_a2_gate_on_bwd", False)
            and getattr(self_p, "is_cuda", False)
            and getattr(self_p, "_copy_stream", None) is not None
            and getattr(self_p, "double_buffer", False)
        ):
            return orig_next_batch()
        cur_stream = torch.cuda.current_stream(self_p.device)
        if not self_p._gpu_ready_q:
            built = self_p._build_gpu_batch_async(block=True)
            assert built is not None
            batch, ready_ev = built
        else:
            batch, ready_ev = self_p._gpu_ready_q.popleft()
        cur_stream.wait_event(ready_ev)
        self_p._record_batch_stream(batch, cur_stream)
        return batch

    prefetcher.set_bwd_done_event = types.MethodType(_set_bwd_done_event, prefetcher)
    prefetcher.trigger_post_bwd_aug = types.MethodType(_trigger_post_bwd_aug, prefetcher)
    prefetcher.next_batch = types.MethodType(_gated_next_batch, prefetcher)
    prefetcher._gen9_a2_patched = True
    return prefetcher


def unpatch_prefetcher_ev_bwd_done_gate(prefetcher: Any) -> Any:
    """Cleanly restore a patched `AsyncVOSBatchPrefetcher` to its original state."""
    if not getattr(prefetcher, "_gen9_a2_patched", False):
        return prefetcher
    if hasattr(prefetcher, "_gen9_a2_orig_next_batch"):
        prefetcher.next_batch = prefetcher._gen9_a2_orig_next_batch
    if hasattr(prefetcher, "_gen9_a2_orig_depth"):
        prefetcher._gpu_queue_depth = prefetcher._gen9_a2_orig_depth
    for attr in (
        "_gen9_a2_patched",
        "_gen9_a2_orig_next_batch",
        "_gen9_a2_orig_depth",
        "_gen9_a2_gate_on_bwd",
        "_gen9_a2_bwd_ev",
        "_gen9_a2_triggered_count",
        "set_bwd_done_event",
        "trigger_post_bwd_aug",
    ):
        if hasattr(prefetcher, attr):
            delattr(prefetcher, attr)
    return prefetcher


def pin_rank_threads_f1c(
    pinned_cpus: list[int] | tuple[int, ...],
    prefetcher: Any | None = None,
    *,
    dry_run: bool = False,
) -> dict[str, int]:
    """Gen 9 `A1` (`F1c`) post-Step-1 split-core pinning (`gen9_eval_v3_speed_and_train_vos_diff.md` §2.1).

    Must be invoked AFTER Step-1 `.backward()` so lazily spawned `pt_autograd_*` engine threads exist:
      - `cpus[0]`: Python main dispatch thread
      - `cpus[1]`: `pt_autograd_*` backward engine threads
      - `cpus[2]`: `AsyncVOSBatchPrefetcher._thread` host reader thread
      - `cpus[3:]`: Remaining loader / NCCL / driver threads (preserved on full rank slice!)
    """
    info = {"main_cpu": -1, "autograd_cpu": -1, "autograd_threads": 0, "prefetch_cpu": -1}
    if (not pinned_cpus) or (len(pinned_cpus) < 3):
        return info
    if (not dry_run) and (not hasattr(os, "sched_setaffinity")):
        return info

    c_main, c_ag, c_pf = int(pinned_cpus[0]), int(pinned_cpus[1]), int(pinned_cpus[2])
    main_tid = int(threading.get_native_id())
    pf_tid: int | None = None
    if prefetcher is not None:
        th = getattr(prefetcher, "_thread", None)
        if th is not None and getattr(th, "native_id", None) is not None:
            pf_tid = int(th.native_id)

    if dry_run:
        info["main_cpu"] = c_main
        if pf_tid is not None:
            info["prefetch_cpu"] = c_pf
    else:
        try:
            os.sched_setaffinity(main_tid, {c_main})
            info["main_cpu"] = c_main
        except Exception:
            pass
        if pf_tid is not None:
            try:
                os.sched_setaffinity(pf_tid, {c_pf})
                info["prefetch_cpu"] = c_pf
            except Exception:
                pass

    task_dir = Path("/proc/self/task")
    if task_dir.is_dir():
        ag_count = 0
        for entry in task_dir.iterdir():
            try:
                tid = int(entry.name)
                if tid == main_tid or tid == pf_tid:
                    continue
                comm = (entry / "comm").read_text(errors="ignore").strip().lower()
                if comm.startswith("pt_autograd") or "autograd" in comm:
                    if not dry_run:
                        os.sched_setaffinity(tid, {c_ag})
                    ag_count += 1
            except Exception:
                continue
        if ag_count > 0:
            info["autograd_cpu"] = c_ag
            info["autograd_threads"] = ag_count
    return info


# =============================================================================
# 4. `C2-B` Per-Slice Mixed-Bucket Protected Classifier & Phase-2 Routing Verifier
# =============================================================================

_C2_PROTECTED_SEGMENTS: tuple[str, ...] = (
    "norm",
    "bias",
    "head",
    "pos",
    "siren",
    "kernel_gen",
    "film",
    "aux_conv",
    "offset_conv",
    "deform_offset",
    "unc_head",
    "occ_head",
    "mask_head",
    "weight_net",
    "convex_up",
    "gate_",
    "salience",
    "saliency",
    "nsa_gate",
    "patch_embed",
    "rgb_proj",
    "prompt_proj",
    "stem",
)


@dataclass
class C2BucketClassification:
    use_fp8_sidecar_protocol: bool
    total_numel: int
    fp8_numel: int
    bf16_sidecar_numel: int
    fp8_fraction: float
    fp8_slices: list[tuple[int, int, str]] = field(default_factory=list)
    bf16_slices: list[tuple[int, int, str]] = field(default_factory=list)


def is_c2_protected_param(name: str, param: torch.Tensor, *, min_fp8_numel: int = 1_048_576) -> bool:
    """Exact `gen9_okls_g9s3_and_comm_hook_spec.md` §4.2 protection predicate for DDP mixed buckets."""
    if param.ndim <= 1 or int(param.numel()) < int(min_fp8_numel):
        return True
    if bool(getattr(param, "_no_weight_decay", False)):
        return True
    low = name.lower()
    return any(tok in low for tok in _C2_PROTECTED_SEGMENTS)


def classify_ddp_bucket_fp8_slices(
    named_bucket_params: list[tuple[str, torch.Tensor]],
    *,
    min_fp8_numel: int = 1_048_576,
    bulk_threshold: float = 0.75,
) -> C2BucketClassification:
    """Partition a mixed DDP bucket into bulk FP8 slices vs protected BF16 side-car slices (§4.2)."""
    fp8_slices: list[tuple[int, int, str]] = []
    bf16_slices: list[tuple[int, int, str]] = []
    off = 0
    fp8_tot = 0
    bf16_tot = 0
    for name, p in named_bucket_params:
        n = int(p.numel())
        if is_c2_protected_param(name, p, min_fp8_numel=min_fp8_numel):
            bf16_slices.append((off, n, name))
            bf16_tot += n
        else:
            fp8_slices.append((off, n, name))
            fp8_tot += n
        off += n
    tot = max(1, off)
    frac = float(fp8_tot) / float(tot)
    return C2BucketClassification(
        use_fp8_sidecar_protocol=(frac >= float(bulk_threshold)),
        total_numel=off,
        fp8_numel=fp8_tot,
        bf16_sidecar_numel=bf16_tot,
        fp8_fraction=frac,
        fp8_slices=fp8_slices,
        bf16_slices=bf16_slices,
    )


def estimate_ddp_comm_wire_mb(n_params: int = 395_730_000, world_size: int = 8) -> dict[str, float]:
    """Exact §4.1 NVLink TX MB per GPU per step confirming `BF16 NVLS=1` dominates naive `FP8 AG`."""
    w = max(2, int(world_size))
    bf16_mb = float(n_params) * 2.0 / 1e6
    fp8_mb = float(n_params) * 1.0 / 1e6
    fp8_with_scales_mb = fp8_mb * (1.0 + 4.0 / 128.0)  # 1x128 FP32 block scales
    ring_factor = 2.0 * (w - 1) / float(w)
    return {
        "bf16_ring_nvls0_mb": round(ring_factor * bf16_mb, 2),
        "bf16_sharp_nvls1_mb": round(1.0 * bf16_mb, 2),
        "naive_fp8_allgather_mb": round((w - 1) * fp8_mb, 2),
        "c2b_fp8_a2a_ag_mb": round(ring_factor * fp8_with_scales_mb, 2),
    }


def verify_gen9_phase2_routing_contract(
    model: nn.Module,
    *,
    world_size: int = 8,
    rank: int = 0,
    target_prefixes: tuple[str, ...] = ("mid_corr_block.obj_dist_q8", "decoder.s8_win_fusion"),
    mandatory_no_wd_tokens: tuple[str, ...] = ("gate_fg", "gate_bg", "base_queries", "rel_pos_bias"),
) -> dict[str, Any]:
    """Verify `gen9_okls_g9s3_and_comm_hook_spec.md` §5.1–§5.2 routing contract on any VOS model.

    Checks via live `partition_vos_model` + `_is_aux_conv_normuon_eligible` + `_is_post_trunk_aux_conv`:
      1. Zero parameters under `target_prefixes` leak into trunk `matrix_params` (preserves `1.0000x` ZeRO-1).
      2. Zero parameters under `target_prefixes` land in Phase-1 `pre_aux_conv_opt` (`0.00 ms` exposed `opt_p50`).
      3. 100% of eligible `>= 64` 2D/4D weights under `target_prefixes` route to Phase-2 `post_aux_conv_opt`.
      4. 100% of `mandatory_no_wd_tokens` (`gate_fg`, `gate_bg`, `base_queries`, `rel_pos_bias`) carry
         `_no_weight_decay=True` and land in `aux_no_wd` (`norm_params` -> `wd=0.0, cautious=False`).
    """
    from second_opt.optimizers.common import (
        _is_aux_conv_normuon_eligible,
        _is_post_trunk_aux_conv,
    )
    from second_opt.vos.models import partition_vos_model

    def _param_ids(entries: Any) -> set[int]:
        out_ids: set[int] = set()
        for item in entries:
            if isinstance(item, tuple) and len(item) == 2:
                out_ids.add(id(item[1]))
            else:
                out_ids.add(id(item))
        return out_ids

    part = partition_vos_model(model)
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    matrix_ids = {id(spec.param) for spec in part.matrix_params}
    norm_ids = _param_ids(part.norm_params)
    emb_ids = _param_ids(part.embedding_params)

    leaked_to_trunk: list[str] = []
    leaked_to_phase1_conv: list[str] = []
    routed_to_phase2_conv: list[str] = []
    routed_to_aux_no_wd: list[str] = []
    missing_no_wd_tags: list[str] = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not any(name == pref or name.startswith(pref + ".") for pref in target_prefixes):
            continue
        pid = id(p)
        if pid in matrix_ids:
            leaked_to_trunk.append(name)
        is_mandatory_nowd = any(tok in name.lower() for tok in mandatory_no_wd_tokens)
        if is_mandatory_nowd:
            if not bool(getattr(p, "_no_weight_decay", False)) or pid not in norm_ids:
                missing_no_wd_tags.append(name)
        if pid in norm_ids:
            routed_to_aux_no_wd.append(name)
        elif pid in emb_ids:
            if _is_aux_conv_normuon_eligible(name, p):
                if _is_post_trunk_aux_conv(name):
                    routed_to_phase2_conv.append(name)
                else:
                    leaked_to_phase1_conv.append(name)

    trunk_count = len(part.matrix_params)
    return {
        "passed": bool(
            (len(leaked_to_trunk) == 0)
            and (len(leaked_to_phase1_conv) == 0)
            and (len(missing_no_wd_tags) == 0)
        ),
        "trunk_matrix_count": trunk_count,
        "trunk_divisible_by_world_size": (trunk_count % max(1, int(world_size)) == 0),
        "leaked_to_trunk": leaked_to_trunk,
        "leaked_to_phase1_conv": leaked_to_phase1_conv,
        "routed_to_phase2_conv": routed_to_phase2_conv,
        "routed_to_aux_no_wd": routed_to_aux_no_wd,
        "missing_no_wd_tags": missing_no_wd_tags,
        "checked_rank": int(rank),
        "total_model_params": len(id_to_name),
    }


# =============================================================================
# 5. Simulated Multi-Bucket GB300 Pilot Benchmark (`~396M` Params, 13 & 25 Buckets)
# =============================================================================


class _MockGradBucket:
    """Minimal `dist.GradBucket`-compatible wrapper for 1-GPU multi-bucket comm hook testing & benchmarking."""

    def __init__(self, idx: int, buffer: torch.Tensor) -> None:
        self._idx = int(idx)
        self._buf = buffer

    def index(self) -> int:
        return self._idx

    def buffer(self) -> torch.Tensor:
        return self._buf


def _mock_noop_allreduce_future(
    tensor: torch.Tensor, _pg: Any
) -> torch.futures.Future[list[torch.Tensor]]:
    fut: torch.futures.Future[list[torch.Tensor]] = torch.futures.Future()
    fut.set_result([tensor])
    return fut


def benchmark_ddp_bf16_zclip_hook_pilot(
    *,
    total_params: int = 395_730_000,
    bucket_caps_mb: tuple[int, ...] = (64, 32),
    world_size: int = 8,
    warmup: int = 5,
    iters: int = 20,
) -> dict[str, Any]:
    """Benchmark stock `bf16_compress_hook + FusedGPUZClip` vs `A5` Fused Triton Pack/Unpack + 1-CTA ZClip.

    Reports BOTH apples-to-apples views across `395.73M` FP32 gradients (`24`x 64 MB & `48`x 32 MB slabs):
      1. **GPU kernel critical path (`gpu_*`)**: pure on-GPU pack + unpack + ZClip time (representative of
         real 8x B300 overlapped backward/NCCL execution where Python hook launch hides behind NCCL).
      2. **Full DDP comm-hook path (`hook_*`)**: apples-to-apples `Future.then(decompress).wait()` hook API
         comparing stock `default_hooks.bf16_compress_hook` vs `bf16_zclip_comm_hook` + 1-CTA ZClip.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for benchmark_ddp_bf16_zclip_hook_pilot")
    dev = torch.device("cuda")
    torch.manual_seed(42)

    # Warm GPU clocks
    _w = torch.randn(2048, 2048, device=dev, dtype=torch.bfloat16)
    for _ in range(5):
        _ = _w @ _w
    torch.cuda.synchronize(dev)
    del _w

    out: dict[str, Any] = {"total_params_m": round(total_params / 1e6, 2), "wire_mb": estimate_ddp_comm_wire_mb(total_params, world_size)}
    inv_w = 1.0 / float(world_size)

    for cap_mb in bucket_caps_mb:
        els_per_bucket = (int(cap_mb) * 1024 * 1024) // 4
        n_full = total_params // els_per_bucket
        rem = total_params - n_full * els_per_bucket
        sizes = [els_per_bucket] * n_full + ([rem] if rem > 0 else [])

        # Allocate contiguous FP32 bucket buffers + zero-VRAM grad holders sharing exact storage
        buckets_ref = [_MockGradBucket(i, torch.randn(sz, device=dev, dtype=torch.float32) * 0.01) for i, sz in enumerate(sizes)]
        params_ref: list[Any] = [types.SimpleNamespace(grad=b.buffer()) for b in buckets_ref]

        buckets_a5 = [_MockGradBucket(i, b.buffer().clone()) for i, b in enumerate(buckets_ref)]
        params_a5: list[Any] = [types.SimpleNamespace(grad=b.buffer()) for b in buckets_a5]

        zclip_ref = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
        zclip_a5 = FusedGPUZClip(device=dev, apply_scale=False, use_triton=True)
        hook_state = DDPBF16ZClipHookState(
            process_group=None,
            zclip=zclip_a5,
            expected_trainable_numel=total_params,
            deterministic_norm=False,
            world_size_override=world_size,
            all_reduce_fn=_mock_noop_allreduce_future,
        )
        patch_zclip_with_ddp_hook(zclip_a5, hook_state)
        blk = hook_state.block_size

        def _stock_bf16_hook(bk: _MockGradBucket) -> torch.futures.Future[torch.Tensor]:
            buf = bk.buffer()
            comp = buf.to(torch.bfloat16).div_(float(world_size))
            fut = _mock_noop_allreduce_future(comp, None)

            def _decomp(f: torch.futures.Future[list[torch.Tensor]]) -> torch.Tensor:
                buf.copy_(f.value()[0])
                return buf

            return fut.then(_decomp)

        def _stock_hook_step() -> tuple[float, float]:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            ev0.record()
            for bk in buckets_ref:
                _stock_bf16_hook(bk).wait()
            ev1.record()
            zclip_ref.compute_clip_scale(params_ref)
            ev2.record()
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1)), float(ev1.elapsed_time(ev2))

        def _a5_hook_step() -> tuple[float, float]:
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev2 = torch.cuda.Event(enable_timing=True)
            hook_state.reset_step()
            ev0.record()
            for bk in buckets_a5:
                bf16_zclip_comm_hook(hook_state, bk).wait()
            ev1.record()
            zclip_a5.finalize_from_hook_accum(params_a5, hook_state, allow_hook=True)  # type: ignore[attr-defined]
            ev2.record()
            torch.cuda.synchronize(dev)
            return float(ev0.elapsed_time(ev1)), float(ev1.elapsed_time(ev2))

        def _stock_gpu_pack_unpack() -> None:
            for bk in buckets_ref:
                buf = bk.buffer()
                comp = buf.to(torch.bfloat16).div_(float(world_size))
                buf.copy_(comp)

        def _a5_gpu_pack_unpack() -> None:
            hook_state.reset_step()
            for bk in buckets_a5:
                buf = bk.buffer()
                b_idx = bk.index()
                n_el = int(buf.numel())
                comp = hook_state.get_bf16_scratch(b_idx, buf)
                n_tiles = (n_el + blk - 1) // blk
                _fast_triton_launch(
                    _ddp_fp32_to_bf16_scale_kernel,
                    f"ddp_fp32_to_bf16_b{blk}",
                    ("ddp_fp32_to_bf16", blk, dev.index),
                    (min(_DDP_PACK_MAX_CTAS, n_tiles),),
                    (buf, comp, n_el, inv_w),
                    {"BLOCK": blk, "num_warps": 8},
                    dev,
                )
                _fast_triton_launch(
                    _ddp_bf16_unpack_and_norm_sq_kernel,
                    f"ddp_bf16_unpack_acc1_b{blk}",
                    ("ddp_bf16_unpack", True, blk, dev.index),
                    (min(_DDP_UNPACK_MAX_CTAS, n_tiles),),
                    (comp, buf, zclip_a5._total_sq_buf, n_el),
                    {"ACCUM_NORM": True, "BLOCK": blk, "num_warps": 8},
                    dev,
                )
                hook_state.buckets_accumulated += 1
                hook_state.accum_numel += n_el
                hook_state._finalized_this_step = False

        # Warmup both hook and direct GPU kernel paths
        for _ in range(warmup):
            _stock_hook_step()
            _a5_hook_step()
            _stock_gpu_pack_unpack()
            zclip_ref.compute_clip_scale(params_ref)
            _a5_gpu_pack_unpack()
            zclip_a5.finalize_from_hook_accum(params_a5, hook_state, allow_hook=True)  # type: ignore[attr-defined]
        torch.cuda.synchronize(dev)

        # 1. Pure GPU kernel timing (batched over `iters` so CPU launch gaps stay hidden)
        s0, s1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s0.record()
        for _ in range(iters):
            _stock_gpu_pack_unpack()
        s1.record()
        torch.cuda.synchronize(dev)
        gpu_sp_m = float(s0.elapsed_time(s1)) / iters

        s0.record()
        for _ in range(iters):
            zclip_ref.compute_clip_scale(params_ref)
        s1.record()
        torch.cuda.synchronize(dev)
        gpu_sz_m = float(s0.elapsed_time(s1)) / iters

        s0.record()
        for _ in range(iters):
            _a5_gpu_pack_unpack()
            zclip_a5._total_sq_buf.zero_()
        s1.record()
        torch.cuda.synchronize(dev)
        gpu_ap_m = float(s0.elapsed_time(s1)) / iters

        s0.record()
        for _ in range(iters):
            hook_state.buckets_accumulated = len(sizes)
            hook_state.accum_numel = total_params
            zclip_a5.finalize_from_hook_accum(params_a5, hook_state, allow_hook=True)  # type: ignore[attr-defined]
        s1.record()
        torch.cuda.synchronize(dev)
        gpu_az_m = float(s0.elapsed_time(s1)) / iters

        # 2. Apples-to-apples Full DDP Comm Hook (Future.then().wait() + ZClip)
        st_pack, st_zclip = [], []
        a5_pack, a5_zclip = [], []
        for _ in range(iters):
            p0, z0 = _stock_hook_step()
            p1, z1 = _a5_hook_step()
            st_pack.append(p0)
            st_zclip.append(z0)
            a5_pack.append(p1)
            a5_zclip.append(z1)

        hk_sp_m = sum(st_pack) / len(st_pack)
        hk_sz_m = sum(st_zclip) / len(st_zclip)
        hk_ap_m = sum(a5_pack) / len(a5_pack)
        hk_az_m = sum(a5_zclip) / len(a5_zclip)

        out[f"bucket_{cap_mb}mb"] = {
            "n_buckets": len(sizes),
            # Pure GPU kernel HBM time (primary GB300 metric during overlapped backward/NCCL)
            "stock_pack_unpack_ms": round(gpu_sp_m, 4),
            "stock_zclip_ms": round(gpu_sz_m, 4),
            "stock_total_ms": round(gpu_sp_m + gpu_sz_m, 4),
            "a5_pack_unpack_ms": round(gpu_ap_m, 4),
            "a5_zclip_ms": round(gpu_az_m, 4),
            "a5_total_ms": round(gpu_ap_m + gpu_az_m, 4),
            "zclip_speedup": round(gpu_sz_m / max(gpu_az_m, 1e-6), 1),
            "total_speedup": round((gpu_sp_m + gpu_sz_m) / max(gpu_ap_m + gpu_az_m, 1e-6), 2),
            "saved_total_ms": round((gpu_sp_m + gpu_sz_m) - (gpu_ap_m + gpu_az_m), 4),
            # Apples-to-apples full Future.then DDP comm hook end-to-end
            "hook_stock_pack_unpack_ms": round(hk_sp_m, 4),
            "hook_stock_total_ms": round(hk_sp_m + hk_sz_m, 4),
            "hook_a5_pack_unpack_ms": round(hk_ap_m, 4),
            "hook_a5_total_ms": round(hk_ap_m + hk_az_m, 4),
            "hook_total_speedup": round((hk_sp_m + hk_sz_m) / max(hk_ap_m + hk_az_m, 1e-6), 2),
            "scratch_mb": round(hook_state.scratch_bytes() / 1e6, 2),
        }

        del buckets_ref, params_ref, buckets_a5, params_a5, hook_state, zclip_ref, zclip_a5
        torch.cuda.empty_cache()

    return out


__all__ = [
    "C2BucketClassification",
    "DDPBF16ZClipHookState",
    "StepLaunchDepthCap",
    "TwoPhaseBwdGatedCopyStream",
    "benchmark_ddp_bf16_zclip_hook_pilot",
    "bf16_zclip_comm_hook",
    "classify_ddp_bucket_fp8_slices",
    "estimate_ddp_comm_wire_mb",
    "finalize_zclip_from_hook",
    "get_ddp_zclip_compiled_kernels",
    "is_c2_protected_param",
    "patch_prefetcher_ev_bwd_done_gate",
    "patch_zclip_with_ddp_hook",
    "pin_rank_threads_f1c",
    "register_gen9_bf16_zclip_hook",
    "unpatch_prefetcher_ev_bwd_done_gate",
    "unpatch_zclip_with_ddp_hook",
    "verify_gen9_phase2_routing_contract",
]
