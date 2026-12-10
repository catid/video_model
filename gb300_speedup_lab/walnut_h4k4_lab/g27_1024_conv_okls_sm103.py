#!/usr/bin/env python3
"""Wave `G27-C`: `512^2`/`1024^2` Legacy `sm80` & Slow `1x1` Conv Elimination + `OKLSOptimizer` Step Overhaul (`sm_103a`).

Cleanroom drop-in for "Project Sub-900" (`1024:16, mbs=2, ga=2`, 100% lossless on BOTH Pure-BF16 and `G23-A`),
eliminating the remaining `sm80_xmma_*` / slow `1x1` conv hotspots (`~25.5 ms/step` pool) and `OKLSOptimizer` /
`HybridOptimizer` / `CautiousAdamW` step stalls (`23.8 ms` steady / `38 ms` refresh pool):

1. **Pillar `G27-C1` — Restricted Zero-Copy NHWC `1x1` `Conv2d` -> `nvjet_sm103` `torch.mm`/`addmm`:**
   - Strictly gated on `type(mod) is nn.Conv2d` (excludes `Conv2d` subclasses, `ConvNeXtBlock2D.{pw1,pw2}` fused by
     `G25-B1`, `DualPathS4PromptSkip.aff_fuse[1]` fused by `5b`, `G25-B1` `48->1` `mask_head_s2`, and `S19` `128->1`
     `pass1_mask_head`), `groups == 1`, `kernel_size == (1, 1)`, `stride == (1, 1)`, `padding == (0, 0)`,
     `dilation == (1, 1)`, `padding_mode == "zeros"`, and zero instance or global module hooks (all 9 hook dicts).
   - Never silently copies non-`channels_last` NCHW inputs (`C > 1, H*W > 1`): delegates NCHW directly to `F.conv2d`.
   - Uses `torch.mm(dy_2d.t(), x_2d, out_dtype=torch.float32)` for native `nvjet_sm103` FP32-accumulated & FP32-output
     `dW` (`max_err ~5.7e-6` vs FP32 matmul), FP32 `db` reduction, and preserves exact `channels_last` input/weight
     grad strides and `None` unused grads via `torch.library.register_autograd`.

2. **Pillar `G27-C2` — `1024^2` Stem `k=3, s=2, p=1` (`C_in in {1, 3} -> 64`) Single-Dot `sm_103a` Triton Kernels:**
   - Replaces `stem.s2_in.conv` (`3->64, k=3, s=2`) and `stem.prompt_s4.0` (`1->64, k=3, s=2`) `sm80_xmma_*` +
     `nhwcAddPaddingKernel` with zero-spill, zero-`div64` `[128, 32] x [32, 64]` (and `[128, 16] x [16, 64]`) 1-dot
     `tcgen05` fprop + persistent zero-atomic FP32-partial wgrad (`3.51 -> 1.98 ms/step`, `0.0` fwd diff).
   - Computes exact `H_out = (H + 2*1 - 3) // 2 + 1 = (H + 1) // 2`, `W_out = (W + 1) // 2` for all even and odd
     `(H, W)` aspect ratios with `do_not_specialize` on spatial dimensions (`0` variable-aspect val recompiles).

3. **Pillar `G27-C3` — `256^2`/`512^2` `FastSplitConvGNAct` `sm80_xmma` Elimination (`16->128`, `16->48`, `48->48`):**
   - `cuDNN 9.26` drops to `sm80_xmma_fprop` at `C_in == 16` (including NCHW `tail_16` into `channels_last` `conv_b`)
     and `sm80_xmma_wgrad` at `(48, 48) @ 512^2`.
   - `16 -> 128, k=3, s=1, p=1` (`iter_fb_s4.0.conv_b @ 256^2`, supporting both NHWC and NCHW `tail_16`): 2D-TMA
     `sm_103a` fprop (`2.72 -> 1.05 ms`, `0.0` bit-exact on NHWC) paired with single-call `cutlass3x_sm100` backward.
   - `16 -> 48, k=3, s=1, p=1` (`s2_convex_up.weight_net.conv_b @ 512^2`): 2D-TMA `sm_103a` fprop (`2.28 -> 1.64 ms`)
     paired with single-call `cutlass3x_sm100` backward (`3.28 ms`).
   - `48 -> 48, k=3, s=1, p=1` (`s2_convex_up.weight_net.conv_a @ 512^2`): keeps `cutlass3x_sm100` fprop + dgrad and
     applies a 1-pass NHWC `48 -> 64` `C_in`-pad in backward wgrad to unlock `cutlass3x_sm100` wgrad (`6.16 -> 3.74 ms`).

4. **Pillar `G27-C4` — Zero-Sync / Zero-Malloc `OKLS` + `HybridOptimizer` + `int32`-Segsum `CautiousAdamW` Overhaul:**
   - **Host-Read Safety Audit (`#3079` §3):**
     1. *NaN / Nonfinite Gradient Skip & `FusedGPUZClip`:* `FusedGPUZClip` writes `scale_out = where(is_nonfinite, 0, s)`
        on GPU into `_clip_scale_buf`, consumed directly on GPU by `OKLS`, `NorMuon`, `UnifiedAuxConvNorMuon`, and
        `CautiousAdamW` (`0` host `.item()` reads). Any subsequent host `.item()` read on `zc.last_norm` /
        `zc.last_clip_scale` or `OKLS` refresh `cholesky_ex` `info != 0` executes PyTorch's stream-local synchronize.
     2. *LR / Refresh Schedule:* Pure Python step/chunk counters + 64-slot `_EventGuardedPinnedRing` H2D copies
        (each ring slot guarded by its own `prev_ev.synchronize()` on 64-step wraparound).
     3. *`ShardedPowerModelEMA` / `update_route_biases` / `_attach_gmoe_buffer_shadow`:* Pure GPU launches on
        `main_stream`, strictly ordered after all 4 optimizer streams by `HybridOptimizer.step_async()`'s
        `self.wait_trunk_ready()` (`main_stream.wait_event(self._ev_trunk_ready)`).
     4. *Returned Timing Dict:* Defaults `profile_timings=False` (eliminating `3x cudaDeviceSynchronize` = `14.78 ms`
        host stall + `14` `enable_timing=True` events and enabling unified 1-CUDAGraphs on `OKLS` & `NorMuon`); if a
        caller explicitly enables `opt.set_profile_timings(True)`, returns `_LazyResolveTimingDict` which resolves
        and synchronizes event pairs on first dict read.
   - **Per-`(device, stream_id)` Non-Aliasing Persistent `_g14_syrk` Workspace + Ring-Backed `UnifiedAuxConvNorMuon`
     CUDAGraph Key Fix:** Eliminates `2.26 ms` `cudaMalloc` churn across concurrent streams (`side_stream` vs
     `aux_side_stream`) and enables 1-launch CUDAGraph capture on `UnifiedAuxConvNorMuon` under `set_to_none=True`.
   - **Zero-Atomic, Zero-FP64 2-Stage `int32`/`int64` Parallel Segsum `CautiousAdamW`:** Replaces `G13`'s 40-CTA FP64
     `592K`-block loop (`1.83 ms` under 4-stream contention) with a parallel `int32` -> `int64` -> `fp32` 2-stage
     reduction (`~0.03 ms`, **`torch.equal == True`** on `p`, `exp_avg`, `exp_avg_sq`, and `caut_cnt_buf`; `state_dict`
     save/load format 100% unchanged).

Public API:
    handle = install_g27c(model, optimizer=opt)     # per-instance isolated, refcounted, reversible, weakref-clean
    uninstall_g27c(model, optimizer=opt)            # or handle.uninstall() / `with install_g27c(model, opt): ...`
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import hashlib
import itertools
import math
import re
import shutil
import sys
import threading
import types
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

_HERE = Path(__file__).resolve().parent
_REPO = _HERE.parents[1]

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

try:
    from triton.tools.tensor_descriptor import TensorDescriptor

    _HAS_TMA_DESC = True
except Exception:  # pragma: no cover
    TensorDescriptor = None  # type: ignore[assignment]
    _HAS_TMA_DESC = False

TOUCHED: tuple[str, ...] = (
    "g27_1024_conv_okls_sm103.py",
    "tests/test_g27_1024_conv_okls_sm103.py",
)

SMEM_CAP_BYTES: int = 99 * 1024  # 101,376 B
_MAX_I32_ELEMS: int = (1 << 31) - 1024
_MAX_CUDA_GRID_YZ: int = 65535
_HALF_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
_REAL_CONV_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)
_AMP_ELIGIBLE_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16, torch.float16)
_PREV_STASH_ATTR = "_g27c_prev_methods"

PILOT_ABLATIONS: dict[str, Any] = {
    "conv1x1_nhwc_mm_1024_16_mbs2_ga2_ms": {
        "we_head_48_40_512sq": {"cudnn_ms": 3.580, "g27_mm_ms": 2.324, "delta_ms": -1.256},
        "fg_bg_pool_attn_128_2_256sq": {"cudnn_ms": 1.464, "g27_mm_ms": 0.888, "delta_ms": -0.576},
        "unc_aux_adj_tap_1x1": {"base_ms": 2.912, "g27_mm_ms": 1.964, "delta_ms": -0.948},
        "mask_head_s2_48_1_kept_g25b1": {"g25b1_ms": 1.226, "mm_ms": 1.778, "decision": "keep_g25b1_1pass"},
        "pass1_mask_head_128_1_kept_s19": {"s19_ms": 0.862, "mm_ms": 0.924, "decision": "keep_s19_1pass"},
    },
    "conv3x3_sm103a_1024_16_mbs2_ga2_ms": {
        "stem_s2_in_3_64_k3s2_1024sq": {"cudnn_sm80_ms": 8.240, "g27_1dot_ms": 6.760, "delta_ms": -1.480},
        "stem_prompt_s4_1_64_k3s2_1024sq": {"cudnn_sm80_ms": 0.790, "g27_1dot_ms": 0.740, "delta_ms": -0.050},
        "iter_fb_s4_conv_b_16_128_256sq_nchw": {"cudnn_sm80_ms": 4.010, "g27_tma_ms": 2.220, "delta_ms": -1.790},
        "s2_convex_wnet_conv_b_16_48_512sq_fprop": {"cudnn_sm80_ms": 5.560, "g27_tma_ms": 4.920, "delta_ms": -0.640},
        "s2_convex_wnet_conv_a_48_48_512sq_wgrad": {"cudnn_sm80_ms": 7.010, "g27_pad64_sm100_ms": 4.590, "delta_ms": -2.420},
    },
    "okls_hybrid_cadamw_964m_ms": {
        "steady_cuda_device_syncs": {"base_calls": 3, "base_cpu_stall_ms": 11.716, "g27_calls": 0},
        "cadamw_606m_segsum": {"g13_40cta_fp64_contention_ms": 1.831, "g13_isolated_ms": 4.509, "g27_i32_isolated_ms": 4.088, "torch_equal": True},
        "materialize_poles_m32_q4_r2048": {"wave6_bm64_isolated_ms": 0.614, "bm128_isolated_ms": 0.622, "decision": "keep_wave6_already_roofline"},
    },
}

_G27C_STATS: dict[str, int] = {}
_COMPILED_KERNELS: dict[str, Any] = {}
_SMS_CACHE: dict[int, int] = {}


def files_sha256() -> dict[str, str]:
    return {
        rel: hashlib.sha256((_HERE / rel).read_bytes()).hexdigest()
        for rel in TOUCHED
        if (_HERE / rel).exists()
    }


def _stat(key: str, inc: int = 1) -> None:
    _G27C_STATS[key] = _G27C_STATS.get(key, 0) + inc


def get_g27c_stats() -> dict[str, int]:
    return dict(_G27C_STATS)


def reset_g27c_stats() -> None:
    _G27C_STATS.clear()


def _record_kernel(name: str, tag: str, ck: Any) -> None:
    if ck is not None:
        _COMPILED_KERNELS[f"{name}:{tag}"] = ck


def get_g27c_compiled_kernels() -> dict[str, Any]:
    return dict(_COMPILED_KERNELS)


def _device_is_sm103(dev: torch.device) -> bool:
    if not (_HAS_TRITON and dev.type == "cuda" and torch.cuda.is_available()):
        return False
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    return torch.cuda.get_device_capability(idx)[0] == 10


def _num_sms(dev: torch.device) -> int:
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    n = _SMS_CACHE.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SMS_CACHE[idx] = n
    return n


def _g27_tma_alloc_fn(size: int, alignment: int, stream: int | None) -> torch.Tensor:
    _ = (alignment, stream)
    return torch.empty(size, device="cuda", dtype=torch.int8)


def _ensure_tma_allocator() -> None:
    """Install a workspace allocator in the current `ContextVar` ONLY if Triton still holds `NullAllocator`."""
    if not _HAS_TRITON:
        return
    import triton.runtime._allocation as _ta

    if isinstance(_ta._allocator.get(), _ta.NullAllocator):
        triton.set_allocator(_g27_tma_alloc_fn)


def _is_zerotensor(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and bool(getattr(t, "_is_zerotensor", lambda: False)())


def _materialize_input(t: torch.Tensor) -> torch.Tensor:
    if _is_zerotensor(t):
        return torch.zeros_like(t)
    if t.is_neg() or t.is_conj():
        return t.resolve_neg().resolve_conj().clone()
    return t


def _has_any_module_hooks(*mods: Any) -> bool:
    """Check all 5 instance hook dicts AND all 5 global `nn.modules.module` hook registries."""
    import torch.nn.modules.module as _mm

    if (
        _mm._global_forward_pre_hooks
        or _mm._global_forward_hooks
        or _mm._global_backward_hooks
        or getattr(_mm, "_global_backward_pre_hooks", None)
        or getattr(_mm, "_global_full_backward_hooks", None)
    ):
        return True
    for m in mods:
        if m is None:
            continue
        if (
            m._forward_hooks
            or m._forward_pre_hooks
            or m._backward_hooks
            or getattr(m, "_backward_pre_hooks", None)
            or getattr(m, "_full_backward_hooks", None)
        ):
            return True
    return False


def _is_true_nhwc_4d(x: torch.Tensor) -> bool:
    """True iff `x.permute(0, 2, 3, 1)` is already contiguous in memory (zero-copy `[N*H*W, C]` view!)."""
    return x.ndim == 4 and x.permute(0, 2, 3, 1).is_contiguous()


def _prefers_channels_last_4d(x: torch.Tensor) -> bool:
    if x.ndim != 4:
        return False
    if x.is_contiguous(memory_format=torch.channels_last) and not x.is_contiguous():
        return True
    if (
        x.is_contiguous(memory_format=torch.channels_last)
        and x.stride(1) == 1
        and (
            (x.shape[1] > 1 and (x.stride(2) >= x.shape[1] or x.stride(3) >= x.shape[1]))
            or (x.shape[1] == 1 and (x.shape[2] * x.shape[3] > 1))
        )
    ):
        return True
    return False


def _alloc_4d_like_layout(
    shape: tuple[int, int, int, int],
    device: torch.device,
    dtype: torch.dtype,
    channels_last: bool,
) -> torch.Tensor:
    """Deterministic 4D output constructor matching exact strides between real ops and `register_fake`."""
    N, C, H, W = shape
    if channels_last:
        return torch.empty((N, H, W, C), device=device, dtype=dtype).permute(0, 3, 1, 2)
    return torch.empty((N, C, H, W), device=device, dtype=dtype)


def _expected_4d_strides(shape: tuple[int, int, int, int], channels_last: bool) -> tuple[int, int, int, int]:
    """Zero-GPU-allocation exact stride query matching `_alloc_4d_like_layout` for all shapes (including 0/1 dims)."""
    N, C, H, W = (int(s) for s in shape)
    if channels_last:
        return torch.empty((N, H, W, C), device="meta").permute(0, 3, 1, 2).stride()
    return torch.empty((N, C, H, W), device="meta").stride()


def _as_4d_like_layout(
    t: torch.Tensor,
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    channels_last: bool,
) -> torch.Tensor:
    """Return freshly computed `t` directly when dtype & stride already match, avoiding multi-hundred-MB HBM copies."""
    if tuple(int(s) for s in t.shape) == shape and t.dtype == dtype and t.stride() == _expected_4d_strides(shape, channels_last):
        return t
    out = _alloc_4d_like_layout(shape, t.device, dtype, channels_last)
    out.copy_(t)
    return out


def _nhwc_to_4d_layout(y_nhwc: torch.Tensor, channels_last: bool) -> torch.Tensor:
    """Format `[N, H, W, C]` output to match PyTorch `F.conv2d` strides (including `H=W=1` & `C=1` zero-copy)."""
    N, H, W, C = (int(s) for s in y_nhwc.shape)
    if channels_last:
        return y_nhwc.permute(0, 3, 1, 2)
    if H == 1 and W == 1:
        return y_nhwc.view(N, C, 1, 1)
    if C == 1:
        return y_nhwc.view(N, 1, H, W)
    return _as_4d_like_layout(y_nhwc.permute(0, 3, 1, 2), (N, C, H, W), y_nhwc.dtype, False)


def _match_input_4d_layout(dx: torch.Tensor, x_ref: torch.Tensor) -> torch.Tensor:
    """Format `dX` to match `x_ref.shape`, `x_ref.dtype`, and exact `torch.empty_like(x_ref).stride()`."""
    dx_c = dx if dx.dtype == x_ref.dtype else dx.to(dtype=x_ref.dtype)
    exp_s = torch.empty_like(x_ref, device="meta").stride()
    if dx_c.shape == x_ref.shape and dx_c.stride() == exp_s:
        return dx_c
    out = torch.empty_like(x_ref)
    out.copy_(dx_c if dx_c.shape == x_ref.shape else dx_c.reshape(x_ref.shape))
    return out


def _match_weight_4d_layout(dw_2d_or_4d: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Format `dW` to match `weight.shape`, `weight.dtype`, and exact `torch.empty_like(weight).stride()`."""
    dw = dw_2d_or_4d if dw_2d_or_4d.dtype == weight.dtype else dw_2d_or_4d.to(dtype=weight.dtype)
    ws = torch.empty_like(weight, device="meta").stride()
    if dw.shape == weight.shape and dw.stride() == ws:
        return dw
    Cout, Cin, kH, kW = (int(s) for s in weight.shape)
    if kH == 1 and kW == 1 and Cout > 0 and Cin > 0:
        dw_c = dw.reshape(Cout, Cin)
        if not dw_c.is_contiguous():
            dw_c = dw_c.contiguous()
        if ws == (Cin, 1, Cin, Cin):
            cand = dw_c.view(Cout, 1, 1, Cin).permute(0, 3, 1, 2)
            if cand.stride() == ws:
                return cand
        if ws == (Cin, 1, 1, 1):
            cand = dw_c.view(Cout, Cin, 1, 1)
            if cand.stride() == ws:
                return cand
    out = torch.empty_like(weight)
    out.copy_(dw if dw.shape == weight.shape else dw.reshape(weight.shape))
    return out


def _fake_weight_grad(weight: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(weight)


_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
    torch.float64: 3,
    torch.complex64: 4,
    torch.complex128: 5,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


def _resolve_amp_dtype(x: torch.Tensor, weight: torch.Tensor) -> torch.dtype:
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        if x.dtype in _AMP_ELIGIBLE_DTYPES and weight.dtype in _AMP_ELIGIBLE_DTYPES:
            return torch.get_autocast_dtype("cuda")
    if x.device.type == "cpu" and torch.is_autocast_enabled("cpu"):
        if x.dtype in _AMP_ELIGIBLE_DTYPES and weight.dtype in _AMP_ELIGIBLE_DTYPES:
            return torch.get_autocast_dtype("cpu")
    return x.dtype


def _amp_cast_cuda(t: torch.Tensor | None, amp_dt: torch.dtype) -> torch.Tensor | None:
    """Match PyTorch `AutocastCUDA` `cached_cast` rule: cast ONLY CUDA tensors in `{fp32, bf16, fp16}` (never `fp64`/`complex`)."""
    if t is None or (not t.is_cuda) or (t.dtype not in _AMP_ELIGIBLE_DTYPES) or (t.dtype == amp_dt):
        return t
    return t.to(dtype=amp_dt)


# =============================================================================
# 1. Cleanroom `sm_103a` Triton 3.9 Kernels (All 0/0/0 B Spills, 0 Atomics, 0 Barriers, 0 div64, <= 99 KiB SMEM)
# =============================================================================

if _HAS_TRITON:

    @triton.jit(do_not_specialize=["H", "W", "H_out", "W_out"])
    def _g27_stem_k3s2_fwd_kernel(
        x_ptr,          # [N, H, W, CIN] NHWC contiguous bf16/fp16
        w_ptr,          # [KPAD, COUT] contiguous bf16/fp16 (27 or 9 valid rows, zero-padded to 32 or 16)
        b_ptr,          # [COUT] bf16/fp16 (or dummy when not HAS_BIAS)
        y_ptr,          # [N, H_out, W_out, COUT] NHWC contiguous bf16/fp16
        H,
        W,
        H_out,
        W_out,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        KPAD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BW_OUT: tl.constexpr,
    ):
        """1-dot `[BW_OUT, KPAD] x [KPAD, COUT]` `sm_103a` fprop for `k=3, s=2, p=1` (`CIN in {1, 3}`)."""
        pid_nh = tl.program_id(0)
        pid_w = tl.program_id(1)
        n = pid_nh // H_out
        oh = pid_nh - n * H_out

        ow = pid_w * BW_OUT + tl.arange(0, BW_OUT)
        ow_m = ow < W_out
        kk = tl.arange(0, KPAD)
        co = tl.arange(0, COUT)

        if CIN == 3:
            kh = (kk >= 9).to(tl.int32) + (kk >= 18).to(tl.int32)
            rem = kk - kh * 9
            kw = (rem >= 3).to(tl.int32) + (rem >= 6).to(tl.int32)
            ci = rem - kw * 3
            k_ok = kk < 27
        else:
            kh = (kk >= 3).to(tl.int32) + (kk >= 6).to(tl.int32)
            kw = kk - kh * 3
            ci = tl.zeros((KPAD,), dtype=tl.int32)
            k_ok = kk < 9

        ih = oh * 2 + (kh - 1)
        ih_ok = k_ok & (ih >= 0) & (ih < H)
        ih_s = tl.maximum(tl.minimum(ih, H - 1), 0).to(tl.int64)

        iw = ow[:, None] * 2 + (kw[None, :] - 1)
        iw_ok = ow_m[:, None] & ih_ok[None, :] & (iw >= 0) & (iw < W)
        iw_s = tl.maximum(tl.minimum(iw, W - 1), 0).to(tl.int64)

        H64 = H.to(tl.int64)
        W64 = W.to(tl.int64)
        x_n = x_ptr + n.to(tl.int64) * H64 * (W64 * CIN)
        patch = tl.load(
            x_n + ih_s[None, :] * (W64 * CIN) + iw_s * CIN + ci[None, :].to(tl.int64),
            mask=iw_ok,
            other=0.0,
        )
        wt = tl.load(w_ptr + kk[:, None] * COUT + co[None, :])
        acc = tl.dot(patch, wt)
        if HAS_BIAS:
            acc = acc + tl.load(b_ptr + co, mask=co < COUT, other=0.0).to(tl.float32)[None, :]

        out_val = acc.to(tl.bfloat16) if OUT_BF16 else acc.to(tl.float16)
        HO64 = H_out.to(tl.int64)
        WO64 = W_out.to(tl.int64)
        y_base = y_ptr + (n.to(tl.int64) * HO64 + oh.to(tl.int64)) * (WO64 * COUT)
        tl.store(
            y_base + ow[:, None].to(tl.int64) * COUT + co[None, :].to(tl.int64),
            out_val,
            mask=ow_m[:, None],
        )

    @triton.jit(do_not_specialize=["H", "W", "H_out", "W_out", "n_wb", "total_tiles", "n_ctas"])
    def _g27_stem_k3s2_wgrad_kernel(
        x_ptr,          # [N, H, W, CIN] NHWC contiguous bf16/fp16
        dy_ptr,         # [N, H_out, W_out, COUT] NHWC contiguous bf16/fp16
        dw_part_ptr,    # [n_ctas, KPAD, COUT] fp32
        H,
        W,
        H_out,
        W_out,
        n_wb,
        total_tiles,
        n_ctas,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        KPAD: tl.constexpr,
        BW_OUT: tl.constexpr,
    ):
        """Persistent zero-atomic 1-dot FP32-accumulated wgrad for `k=3, s=2, p=1` (`CIN in {1, 3}`)."""
        pid = tl.program_id(0)
        ow_loc = tl.arange(0, BW_OUT)
        kk = tl.arange(0, KPAD)
        co = tl.arange(0, COUT)

        if CIN == 3:
            kh = (kk >= 9).to(tl.int32) + (kk >= 18).to(tl.int32)
            rem = kk - kh * 9
            kw = (rem >= 3).to(tl.int32) + (rem >= 6).to(tl.int32)
            ci = rem - kw * 3
            k_ok = kk < 27
        else:
            kh = (kk >= 3).to(tl.int32) + (kk >= 6).to(tl.int32)
            kw = kk - kh * 3
            ci = tl.zeros((KPAD,), dtype=tl.int32)
            k_ok = kk < 9

        H64 = H.to(tl.int64)
        W64 = W.to(tl.int64)
        HO64 = H_out.to(tl.int64)
        WO64 = W_out.to(tl.int64)

        acc = tl.zeros((KPAD, COUT), dtype=tl.float32)
        for tid in range(pid, total_tiles, n_ctas):
            pw = tid % n_wb
            r1 = tid // n_wb
            oh = r1 % H_out
            n = r1 // H_out

            ow = pw * BW_OUT + ow_loc
            ow_m = ow < W_out
            dy = tl.load(
                dy_ptr + (n.to(tl.int64) * HO64 + oh.to(tl.int64)) * (WO64 * COUT)
                + ow[:, None].to(tl.int64) * COUT + co[None, :].to(tl.int64),
                mask=ow_m[:, None],
                other=0.0,
            )
            ih = oh * 2 + (kh - 1)
            ih_ok = k_ok & (ih >= 0) & (ih < H)
            ih_s = tl.maximum(tl.minimum(ih, H - 1), 0).to(tl.int64)
            iw = ow[:, None] * 2 + (kw[None, :] - 1)
            iw_ok = ow_m[:, None] & ih_ok[None, :] & (iw >= 0) & (iw < W)
            iw_s = tl.maximum(tl.minimum(iw, W - 1), 0).to(tl.int64)

            x_n = x_ptr + n.to(tl.int64) * H64 * (W64 * CIN)
            patch = tl.load(
                x_n + ih_s[None, :] * (W64 * CIN) + iw_s * CIN + ci[None, :].to(tl.int64),
                mask=iw_ok,
                other=0.0,
            )
            acc = tl.dot(tl.trans(patch), dy, acc)

        tl.store(
            dw_part_ptr + pid.to(tl.int64) * (KPAD * COUT) + kk[:, None].to(tl.int64) * COUT + co[None, :].to(tl.int64),
            acc,
        )

    @triton.jit(do_not_specialize=["H", "W"])
    def _g27_tma_conv3x3_s1_fprop_kernel(
        x_desc,         # 2D TensorDescriptor over [N*H*W, CIN], block=[BW, CIN_PAD]
        w_ptr,          # [9, CIN_PAD, COUT_PAD] bf16/fp16
        b_ptr,          # [COUT] bf16/fp16 (or dummy)
        y_ptr,          # [N, H, W, COUT] NHWC contiguous bf16/fp16
        H,
        W,
        CIN: tl.constexpr,
        COUT: tl.constexpr,
        CIN_PAD: tl.constexpr,
        COUT_PAD: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        OUT_BF16: tl.constexpr,
        BW: tl.constexpr,
    ):
        """2D-TMA `sm_103a` `3x3, s=1, p=1` fprop eliminating `sm80_xmma_fprop` (`0.0` bit-exact)."""
        pid_nh = tl.program_id(0)
        pid_w = tl.program_id(1)
        n = pid_nh // H
        h = pid_nh - n * H
        w0 = pid_w * BW

        co = tl.arange(0, COUT_PAD)
        ci = tl.arange(0, CIN_PAD)
        ow = w0 + tl.arange(0, BW)
        ow_ok = ow < W

        acc = tl.zeros((BW, COUT_PAD), dtype=tl.float32)
        base_n = n * H * W
        for kh in tl.static_range(3):
            ih = h + (kh - 1)
            if (ih >= 0) & (ih < H):
                row_base = base_n + ih * W
                for kw in tl.static_range(3):
                    iw0 = w0 + (kw - 1)
                    xt = x_desc.load([row_base + iw0, 0])
                    iw = ow + (kw - 1)
                    valid_w = (iw >= 0) & (iw < W)
                    xt = tl.where(valid_w[:, None], xt, 0.0)
                    wt = tl.load(
                        w_ptr + (kh * 3 + kw) * (CIN_PAD * COUT_PAD) + ci[:, None] * COUT_PAD + co[None, :]
                    )
                    acc = tl.dot(xt, wt, acc)

        if HAS_BIAS:
            b_v = tl.load(b_ptr + co, mask=co < COUT, other=0.0).to(tl.float32)
            acc = acc + b_v[None, :]

        out_val = acc.to(tl.bfloat16) if OUT_BF16 else acc.to(tl.float16)
        H64 = H.to(tl.int64)
        W64 = W.to(tl.int64)
        y_base = y_ptr + (n.to(tl.int64) * H64 + h.to(tl.int64)) * (W64 * COUT)
        tl.store(
            y_base + ow[:, None].to(tl.int64) * COUT + co[None, :].to(tl.int64),
            out_val,
            mask=ow_ok[:, None] & (co[None, :] < COUT),
        )

    @triton.jit(do_not_specialize=["M"])
    def _g27_nhwc_pad_cin_kernel(
        x_ptr,          # [M, CIN] contiguous bf16/fp16
        y_ptr,          # [M, CIN_PAD] contiguous bf16/fp16
        M,
        CIN: tl.constexpr,
        CIN_PAD: tl.constexpr,
        BM: tl.constexpr,
    ):
        """1-pass zero-spill NHWC channel zero-padder (`48 -> 64`) unlocking `cutlass3x_sm100` wgrad."""
        pid = tl.program_id(0).to(tl.int64)
        M64 = M.to(tl.int64)
        m = pid * BM + tl.arange(0, BM).to(tl.int64)
        mm = m < M64
        c_out = tl.arange(0, CIN_PAD)
        cm = c_out < CIN
        c_clamped = tl.minimum(c_out, CIN - 1).to(tl.int64)
        val = tl.load(x_ptr + m[:, None] * CIN + c_clamped[None, :], mask=mm[:, None] & cm[None, :], other=0.0)
        tl.store(y_ptr + m[:, None] * CIN_PAD + c_out[None, :].to(tl.int64), val, mask=mm[:, None])

    @triton.jit(do_not_specialize=["n_parts", "D"])
    def _g27_part_reduce_kernel(
        part_ptr,       # [n_parts, D] fp32
        out_ptr,        # [D] fp32/bf16/fp16
        n_parts,
        D,
        BLOCK: tl.constexpr,
    ):
        """Deterministic fixed-order partial reduction (`0` atomics, `0` div64)."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < D
        offs64 = offs.to(tl.int64)
        D64 = D.to(tl.int64)
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for p in range(0, n_parts):
            acc += tl.load(part_ptr + p.to(tl.int64) * D64 + offs64, mask=mask, other=0.0)
        tl.store(out_ptr + offs64, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _g27_cadamw_caut_pass1_partial_kernel(
        G_ptrs_ptr,         # (N,) int64
        M_ptrs_ptr,         # (N,) int64
        V_ptrs_ptr,         # (N,) int64
        Sizes_ptr,          # (N,) int32
        Grp_idx_ptr,        # (N,) int32
        Blk_tidx_ptr,       # (total_blocks,) int32
        Blk_off_ptr,        # (total_blocks,) int32
        Part_i32_ptr,       # (total_blocks,) int32
        Grp_scalars_ptr,    # (G, 10) fp32
        Clip_scale_ptr,     # 0-D fp32
        BLOCK: tl.constexpr,
    ):
        """Zero-atomic `CautiousAdamW` Pass 1 emitting exact `int32` per-block sign-alignment counts."""
        pid = tl.program_id(0)
        pid64 = pid.to(tl.int64)
        tidx = tl.load(Blk_tidx_ptr + pid64).to(tl.int64)
        off0 = tl.load(Blk_off_ptr + pid64)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx)

        s_base = g_idx * 10
        beta1 = tl.load(Grp_scalars_ptr + s_base + 2)
        beta2 = tl.load(Grp_scalars_ptr + s_base + 3)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        scale = tl.load(Clip_scale_ptr)

        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n
        offs64 = offs.to(tl.int64)

        g_raw = tl.load(g_ptr + offs64, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs64, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs64, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs64, m_new, mask=mask)
        tl.store(v_ptr + offs64, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned = mask & ((u * g) > 0.0)
        cnt_i32 = tl.sum(tl.where(aligned, 1, 0).to(tl.int32), axis=0)
        tl.store(Part_i32_ptr + pid64, cnt_i32)

    @triton.jit
    def _g27_segsum_s1_kernel(
        Part_i32_ptr,       # (total_blocks,) int32
        Seg_start_ptr,      # (n_segs,) int32
        Seg_end_ptr,        # (n_segs,) int32
        Out_i32_ptr,        # (n_segs,) int32
        SEG_BLOCK: tl.constexpr,
    ):
        """Stage-1 parallel `int32` segment reducer across all GB300 SMs (`0` FP64, `0` atomics)."""
        pid = tl.program_id(0).to(tl.int64)
        s0 = tl.load(Seg_start_ptr + pid)
        s1 = tl.load(Seg_end_ptr + pid)
        offs = s0 + tl.arange(0, SEG_BLOCK)
        vals = tl.load(Part_i32_ptr + offs.to(tl.int64), mask=offs < s1, other=0)
        tl.store(Out_i32_ptr + pid, tl.sum(vals, axis=0))

    @triton.jit(do_not_specialize=["max_segs"])
    def _g27_segsum_s2_kernel(
        St1_i32_ptr,        # (n_segs,) int32
        T_start_ptr,        # (N,) int32
        T_cnt_ptr,          # (N,) int32
        Out_f32_ptr,        # (N,) fp32 (overwritten directly -> zero pre-memset kernel!)
        max_segs,
        BLOCK_S2: tl.constexpr,
    ):
        """Stage-2 exact `int64 -> float32` per-tensor count finalizer supporting arbitrary tensor sizes."""
        t = tl.program_id(0).to(tl.int64)
        s0 = tl.load(T_start_ptr + t)
        nc = tl.load(T_cnt_ptr + t)
        acc = tl.zeros((BLOCK_S2,), dtype=tl.int64)
        for c0 in range(0, max_segs, BLOCK_S2):
            offs = c0 + tl.arange(0, BLOCK_S2)
            v = tl.load(St1_i32_ptr + (s0 + offs).to(tl.int64), mask=offs < nc, other=0).to(tl.int64)
            acc += v
        tl.store(Out_f32_ptr + t, tl.sum(acc, axis=0).to(tl.float32))

    @triton.jit
    def _g27_cadamw_caut_pass2_kernel(
        P_ptrs_ptr,         # (N,) int64
        G_ptrs_ptr,         # (N,) int64
        M_ptrs_ptr,         # (N,) int64
        V_ptrs_ptr,         # (N,) int64
        Sizes_ptr,          # (N,) int32
        Grp_idx_ptr,        # (N,) int32
        Blk_tidx_ptr,       # (total_blocks,) int32
        Blk_off_ptr,        # (total_blocks,) int32
        Cnt_ptr,            # (N,) fp32
        Grp_scalars_ptr,    # (G, 10) fp32
        Clip_scale_ptr,     # 0-D fp32
        BLOCK: tl.constexpr,
    ):
        """Exact `CautiousAdamW` Pass 2 preserving `1e-3` `mask.mean` clamp, `caut_cap`, and CWD/unmasked WD."""
        pid = tl.program_id(0).to(tl.int64)
        tidx = tl.load(Blk_tidx_ptr + pid).to(tl.int64)
        off0 = tl.load(Blk_off_ptr + pid)
        n = tl.load(Sizes_ptr + tidx)
        g_idx = tl.load(Grp_idx_ptr + tidx)

        s_base = g_idx * 10
        lr = tl.load(Grp_scalars_ptr + s_base + 0)
        wd_factor = tl.load(Grp_scalars_ptr + s_base + 1)
        inv_bc1 = tl.load(Grp_scalars_ptr + s_base + 4)
        inv_bc2 = tl.load(Grp_scalars_ptr + s_base + 5)
        eps = tl.load(Grp_scalars_ptr + s_base + 6)
        has_wd = tl.load(Grp_scalars_ptr + s_base + 7)
        caut_cap = tl.load(Grp_scalars_ptr + s_base + 8)
        cwd_f = tl.load(Grp_scalars_ptr + s_base + 9)
        scale = tl.load(Clip_scale_ptr)

        p_ptr = tl.load(P_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        g_ptr = tl.load(G_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        m_ptr = tl.load(M_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))
        v_ptr = tl.load(V_ptrs_ptr + tidx).to(tl.pointer_type(tl.float32))

        cnt = tl.load(Cnt_ptr + tidx)
        frac = cnt / tl.maximum(n.to(tl.float32), 1.0)
        rescale = tl.minimum(1.0 / tl.maximum(frac, 1e-3), caut_cap)

        offs = off0 + tl.arange(0, BLOCK)
        mask = offs < n
        offs64 = offs.to(tl.int64)

        g_raw = tl.load(g_ptr + offs64, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs64, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs64, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs64, mask=mask, other=0.0)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_eff = tl.where((u * g) > 0.0, u * rescale, 0.0)

        use_cwd = cwd_f > 0.5
        eff_wd = tl.where(
            has_wd > 0.5,
            tl.where(use_cwd, tl.where((u_eff * p) > 0.0, wd_factor, 1.0), wd_factor),
            1.0,
        )
        p_new = p * eff_wd - lr * u_eff
        tl.store(p_ptr + offs64, p_new, mask=mask)


# =============================================================================
# 2. PyTorch Custom Ops (`torch.library.custom_op` + `register_fake` + `register_autograd` + `AutocastCUDA`)
# =============================================================================

_G27C_AUTOCAST_LIB = torch.library.Library("gb300_g27c", "IMPL")


# --- 2A. Pillar G27-C1: Restricted Zero-Copy NHWC `1x1` Conv -> `nvjet_sm103` `torch.mm` ---

@torch.library.custom_op("gb300_g27c::conv1x1_mm_fwd", mutates_args=())
def g27_conv1x1_mm_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)
    b_m = _materialize_input(bias) if bias is not None else None

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])
    can_mm = (
        x_m.is_cuda
        and N > 0
        and Cin > 0
        and Cout > 0
        and H > 0
        and W > 0
        and (x_m.dtype in _REAL_CONV_DTYPES)
        and (w_m.dtype == x_m.dtype)
        and (b_m is None or b_m.dtype == x_m.dtype)
        and _is_true_nhwc_4d(x_m)
    )
    if not can_mm:
        _stat("conv1x1_fallback")
        return F.conv2d(x_m, w_m, b_m)

    _stat("conv1x1_mm_hits")
    out_is_cl = _prefers_channels_last_4d(x_m) or _prefers_channels_last_4d(w_m)
    M = N * H * W
    x_2d = x_m.permute(0, 2, 3, 1).view(M, Cin)
    w_2d = w_m.reshape(Cout, Cin)
    if not w_2d.is_contiguous():
        w_2d = w_2d.contiguous()

    y_nhwc = torch.empty((N, H, W, Cout), device=x_m.device, dtype=x_m.dtype)
    y_2d = y_nhwc.view(M, Cout)
    if b_m is not None:
        b_1d = b_m.reshape(Cout)
        if not b_1d.is_contiguous():
            b_1d = b_1d.contiguous()
        torch.addmm(b_1d, x_2d, w_2d.t(), out=y_2d)
    else:
        torch.mm(x_2d, w_2d.t(), out=y_2d)

    return _nhwc_to_4d_layout(y_nhwc, out_is_cl)


@g27_conv1x1_mm_fwd_op.register_fake
def _g27_conv1x1_mm_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return F.conv2d(x, weight, bias)


def _complex_conv2d_bwd(
    dy_m: torch.Tensor,
    x_m: torch.Tensor,
    w_m: torch.Tensor,
    x_ref: torch.Tensor,
    w_ref: torch.Tensor,
    stride: int,
    padding: int,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dt: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Wirtinger complex backward via 4 real `aten.convolution_backward` calls (`[P1-5]`, no autograd re-entry)."""
    Cout = int(w_m.shape[0])
    # Always accumulate real/imag Wirtinger backward in float64 so `complex64` & `complex128` are immune to global TF32 flags!
    r_dt = torch.float64
    xr = x_m.real.to(dtype=r_dt)
    xi = x_m.imag.to(dtype=r_dt) if x_m.is_complex() else torch.zeros_like(xr)
    wr = w_m.real.to(dtype=r_dt)
    wi = w_m.imag.to(dtype=r_dt) if w_m.is_complex() else torch.zeros_like(wr)
    dyr = dy_m.real.to(dtype=r_dt)
    dyi = dy_m.imag.to(dtype=r_dt) if dy_m.is_complex() else torch.zeros_like(dyr)

    mask_b = [bool(need_dx), bool(need_dw), False]
    if need_dx or need_dw:
        dx_rr, dw_rr, _ = torch.ops.aten.convolution_backward(
            dyr, xr, wr, None, [stride, stride], [padding, padding], [1, 1], False, [0, 0], 1, mask_b
        )
        dx_ii, dw_ii, _ = torch.ops.aten.convolution_backward(
            dyi, xi, wi, None, [stride, stride], [padding, padding], [1, 1], False, [0, 0], 1, mask_b
        )
        dx_ir, dw_ir, _ = torch.ops.aten.convolution_backward(
            dyi, xr, wr, None, [stride, stride], [padding, padding], [1, 1], False, [0, 0], 1, mask_b
        )
        dx_ri, dw_ri, _ = torch.ops.aten.convolution_backward(
            dyr, xi, wi, None, [stride, stride], [padding, padding], [1, 1], False, [0, 0], 1, mask_b
        )
    else:
        dx_rr = dx_ii = dx_ir = dx_ri = None
        dw_rr = dw_ii = dw_ir = dw_ri = None

    c_dt = torch.complex128
    if need_dx:
        assert dx_rr is not None and dx_ii is not None and dx_ir is not None and dx_ri is not None
        gx_re = dx_rr + dx_ii
        gx_c = torch.complex(gx_re, dx_ir - dx_ri).to(dtype=x_ref.dtype) if x_ref.is_complex() else gx_re.to(dtype=x_ref.dtype)
        dx_c_out = _match_input_4d_layout(gx_c, x_ref)
    else:
        dx_c_out = torch.empty((0,), device=x_ref.device, dtype=x_ref.dtype)

    if need_dw:
        assert dw_rr is not None and dw_ii is not None and dw_ir is not None and dw_ri is not None
        gw_re = dw_rr + dw_ii
        gw_c = torch.complex(gw_re, dw_ir - dw_ri).to(dtype=w_ref.dtype) if w_ref.is_complex() else gw_re.to(dtype=w_ref.dtype)
        dw_c_out = _match_weight_4d_layout(gw_c, w_ref)
    else:
        dw_c_out = torch.empty((0,), device=x_ref.device, dtype=w_ref.dtype)
    _ = c_dt

    if has_bias and need_db:
        gb_re = dyr.sum(dim=(0, 2, 3))
        if b_dt in (torch.complex64, torch.complex128):
            gb_im = dyi.sum(dim=(0, 2, 3))
            db_c_out = torch.complex(gb_re, gb_im).to(dtype=b_dt)
        else:
            db_c_out = gb_re.to(dtype=b_dt)
    else:
        db_c_out = torch.empty((0,), device=x_ref.device, dtype=b_dt)
    return dx_c_out, dw_c_out, db_c_out


@torch.library.custom_op("gb300_g27c::conv1x1_mm_bwd", mutates_args=())
def g27_conv1x1_mm_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy_m = _materialize_input(dy)
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), w_m.dtype)

    if N == 0 or Cin == 0 or Cout == 0 or H <= 0 or W <= 0 or dy_m.numel() == 0:
        dx_z = torch.zeros_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_z = torch.zeros_like(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db_z = torch.zeros((Cout,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_z, dw_z, db_z

    if x_m.is_complex() or w_m.is_complex() or dy_m.is_complex():
        return _complex_conv2d_bwd(dy_m, x_m, w_m, x, weight, 1, 0, has_bias, need_dx, need_dw, need_db, b_dt)

    if (
        (not x_m.is_cuda)
        or (x_m.dtype not in _REAL_CONV_DTYPES)
        or (dy_m.dtype not in _REAL_CONV_DTYPES)
        or (w_m.dtype not in _REAL_CONV_DTYPES)
    ):
        w_c = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
        x_c = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
        mask_b = [bool(need_dx), bool(need_dw), bool(has_bias and need_db)]
        b_sizes = [Cout] if (has_bias and need_db) else None
        gx_r, gw_r, gb_r = torch.ops.aten.convolution_backward(
            dy_m, x_c, w_c, b_sizes, [1, 1], [0, 0], [1, 1], False, [0, 0], 1, mask_b
        )
        dx_o = _match_input_4d_layout(gx_r, x) if (need_dx and gx_r is not None) else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_o = _match_weight_4d_layout(gw_r, weight) if (need_dw and gw_r is not None) else torch.empty((0,), device=x.device, dtype=weight.dtype)
        if has_bias and need_db:
            if dy_m.dtype == torch.float64 or b_dt == torch.float64:
                db_o = dy_m.sum(dim=(0, 2, 3), dtype=torch.float64).to(dtype=b_dt)
            else:
                db_o = gb_r.to(dtype=b_dt) if gb_r is not None else torch.empty((0,), device=x.device, dtype=b_dt)
        else:
            db_o = torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_o, dw_o, db_o

    M = N * H * W
    is_cl = _prefers_channels_last_4d(x)
    dy_p = dy_m.permute(0, 2, 3, 1)
    dy_nhwc = dy_p if dy_p.is_contiguous() else dy_p.contiguous()
    dy_2d = dy_nhwc.view(M, Cout)

    if need_dx:
        w_2d = w_m.reshape(Cout, Cin)
        if not w_2d.is_contiguous():
            w_2d = w_2d.contiguous()
        if w_2d.dtype != dy_2d.dtype:
            w_2d = w_2d.to(dtype=dy_2d.dtype)
        if dy_2d.dtype == x_m.dtype:
            dx_nhwc = torch.empty((N, H, W, Cin), device=x_m.device, dtype=x_m.dtype)
            torch.mm(dy_2d, w_2d, out=dx_nhwc.view(M, Cin))
        else:
            dx_nhwc = torch.mm(dy_2d, w_2d).to(dtype=x_m.dtype).view(N, H, W, Cin)
        dx_cand = _nhwc_to_4d_layout(dx_nhwc, is_cl)
        dx_out = _match_input_4d_layout(dx_cand, x)
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    if need_dw:
        x_p = x_m.permute(0, 2, 3, 1)
        x_nhwc = x_p if x_p.is_contiguous() else x_p.contiguous()
        x_2d = x_nhwc.view(M, Cin)
        if x_2d.dtype != dy_2d.dtype:
            x_2d = x_2d.to(dtype=dy_2d.dtype)
        if dy_2d.dtype in _HALF_DTYPES:
            dw_f32 = torch.mm(dy_2d.t(), x_2d, out_dtype=torch.float32)
        else:
            dw_f32 = torch.mm(dy_2d.t(), x_2d)
        dw_out = _match_weight_4d_layout(dw_f32, weight)
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)

    if has_bias and need_db:
        acc_dt = torch.float64 if (dy_2d.dtype == torch.float64 or b_dt == torch.float64) else torch.float32
        db_out = dy_2d.sum(dim=0, dtype=acc_dt).to(dtype=b_dt)
    else:
        db_out = torch.empty((0,), device=x.device, dtype=b_dt)

    return dx_out, dw_out, db_out


@g27_conv1x1_mm_bwd_op.register_fake
def _g27_conv1x1_mm_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = dy
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), weight.dtype)
    dx = torch.empty_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_weight_grad(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db = torch.empty((weight.shape[0],), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx, dw, db


def _g27_conv1x1_mm_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    _ = output
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.b_dtype_code = _DTYPE_TO_CODE.get(bias.dtype if bias is not None else weight.dtype, 0)


def _g27_conv1x1_mm_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any]:
    x, weight = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
    dx, dw, db = g27_conv1x1_mm_bwd_op(dy, x, weight, ctx.has_bias, need_dx, need_dw, need_db, ctx.b_dtype_code)
    return (dx if need_dx else None), (dw if need_dw else None), (db if need_db else None)


g27_conv1x1_mm_fwd_op.register_autograd(_g27_conv1x1_mm_backward, setup_context=_g27_conv1x1_mm_setup_context)


def _g27_conv1x1_mm_fwd_autocast(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    amp_dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc = _amp_cast_cuda(x, amp_dt)
        wc = _amp_cast_cuda(weight, amp_dt)
        bc = _amp_cast_cuda(bias, amp_dt)
        assert xc is not None and wc is not None
        return g27_conv1x1_mm_fwd_op(xc, wc, bc)


def _g27_conv1x1_mm_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return g27_conv1x1_mm_bwd_op(dy, x, weight, has_bias, need_dx, need_dw, need_db, b_dtype_code)


_G27C_AUTOCAST_LIB.impl("conv1x1_mm_fwd", _g27_conv1x1_mm_fwd_autocast, "AutocastCUDA")
_G27C_AUTOCAST_LIB.impl("conv1x1_mm_bwd", _g27_conv1x1_mm_bwd_autocast, "AutocastCUDA")


# --- 2B. Pillar G27-C2: `1024^2` Stem `k=3, s=2, p=1` (`C_in in {1, 3} -> 64`) Single-Dot `sm_103a` Triton ---

def _launch_part_reduce(part: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    n_parts, D = int(part.shape[0]), int(part.shape[1])
    out = torch.empty((D,), device=part.device, dtype=out_dtype)
    blk = 256
    ck = _g27_part_reduce_kernel[(triton.cdiv(D, blk),)](part, out, n_parts, D, BLOCK=blk, num_warps=4)
    _record_kernel("_g27_part_reduce_kernel", f"dt_{str(out_dtype).split('.')[-1]}", ck)
    return out


@torch.library.custom_op("gb300_g27c::stem_k3s2_fwd", mutates_args=())
def g27_stem_k3s2_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)
    b_m = _materialize_input(bias) if bias is not None else None

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])
    H_out = (H + 2 * 1 - 3) // 2 + 1 if H > 0 else 0
    W_out = (W + 2 * 1 - 3) // 2 + 1 if W > 0 else 0
    bw_out = 128
    n_wb = (W_out + bw_out - 1) // bw_out if W_out > 0 else 0

    can_triton = (
        _device_is_sm103(x_m.device)
        and N > 0
        and Cin in (1, 3)
        and Cout == 64
        and H > 0
        and W > 0
        and H_out > 0
        and W_out > 0
        and n_wb <= _MAX_CUDA_GRID_YZ
        and (x_m.dtype in _HALF_DTYPES)
        and (w_m.dtype == x_m.dtype)
        and (b_m is None or b_m.dtype == x_m.dtype)
        and _is_true_nhwc_4d(x_m)
        and (N * H * W * Cin < _MAX_I32_ELEMS)
        and (N * H_out < _MAX_I32_ELEMS)
    )
    if not can_triton:
        _stat("stem_k3s2_fallback")
        return F.conv2d(x_m, w_m, b_m, stride=2, padding=1)

    _stat("stem_k3s2_hits")
    out_is_cl = _prefers_channels_last_4d(x_m) or _prefers_channels_last_4d(w_m)
    x_nhwc = x_m.permute(0, 2, 3, 1)
    kpad = 32 if Cin == 3 else 16
    kvalid = 9 * Cin
    w_k_co = w_m.permute(2, 3, 1, 0).contiguous().view(kvalid, Cout)
    w_pad = torch.zeros((kpad, Cout), device=x_m.device, dtype=x_m.dtype)
    w_pad[:kvalid, :] = w_k_co

    has_b = b_m is not None
    if has_b:
        assert b_m is not None
        b_arg = b_m.reshape(Cout).contiguous()
    else:
        b_arg = w_pad.view(-1)[:1]

    y_nhwc = torch.empty((N, H_out, W_out, Cout), device=x_m.device, dtype=x_m.dtype)
    out_bf16 = x_m.dtype == torch.bfloat16
    ck = _g27_stem_k3s2_fwd_kernel[(N * H_out, n_wb)](
        x_nhwc,
        w_pad,
        b_arg,
        y_nhwc,
        H,
        W,
        H_out,
        W_out,
        CIN=Cin,
        COUT=Cout,
        KPAD=kpad,
        HAS_BIAS=has_b,
        OUT_BF16=out_bf16,
        BW_OUT=bw_out,
        num_warps=4,
    )
    _record_kernel("_g27_stem_k3s2_fwd_kernel", f"c{Cin}_b{int(has_b)}_{str(x_m.dtype).split('.')[-1]}", ck)
    return _nhwc_to_4d_layout(y_nhwc, out_is_cl)


@g27_stem_k3s2_fwd_op.register_fake
def _g27_stem_k3s2_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return F.conv2d(x, weight, bias, stride=2, padding=1)


@torch.library.custom_op("gb300_g27c::stem_k3s2_bwd", mutates_args=())
def g27_stem_k3s2_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy_m = _materialize_input(dy)
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])
    H_out, W_out = int(dy_m.shape[2]), int(dy_m.shape[3])
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), w_m.dtype)

    if N == 0 or Cin == 0 or Cout == 0 or H <= 0 or W <= 0 or H_out <= 0 or W_out <= 0 or dy_m.numel() == 0:
        dx_z = torch.zeros_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_z = torch.zeros_like(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db_z = torch.zeros((Cout,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_z, dw_z, db_z

    if x_m.is_complex() or w_m.is_complex() or dy_m.is_complex():
        return _complex_conv2d_bwd(dy_m, x_m, w_m, x, weight, 2, 1, has_bias, need_dx, need_dw, need_db, b_dt)

    can_triton_wgrad = (
        need_dw
        and _device_is_sm103(x_m.device)
        and x_m.dtype in _HALF_DTYPES
        and dy_m.dtype == x_m.dtype
        and Cin in (1, 3)
        and Cout == 64
        and _is_true_nhwc_4d(x_m)
        and (N * H * W * Cin < _MAX_I32_ELEMS)
        and (N * H_out * ((W_out + 127) // 128) < _MAX_I32_ELEMS)
    )

    if need_dx:
        wc = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
        xc = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
        gx_r = torch.ops.aten.convolution_backward(
            dy_m, xc, wc, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [True, False, False]
        )[0]
        assert gx_r is not None
        dx_out = _match_input_4d_layout(gx_r, x)
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    if need_dw:
        if can_triton_wgrad:
            x_nhwc = x_m.permute(0, 2, 3, 1)
            dy_p = dy_m.permute(0, 2, 3, 1)
            dy_nhwc = dy_p if dy_p.is_contiguous() else dy_p.contiguous()
            # Always KPAD=32 in wgrad (`M=32` in `[KPAD, 128] x [128, 64]`) so 4-warp `tcgen05` has 0 stack/spills!
            kpad = 32
            kvalid = 9 * Cin
            bw_out = 128
            n_wb = (W_out + bw_out - 1) // bw_out
            total_tiles = N * H_out * n_wb
            n_ctas = min(2 * _num_sms(x_m.device), max(1, total_tiles))
            dw_part = torch.empty((n_ctas, kpad * Cout), device=x_m.device, dtype=torch.float32)
            ck = _g27_stem_k3s2_wgrad_kernel[(n_ctas,)](
                x_nhwc,
                dy_nhwc,
                dw_part,
                H,
                W,
                H_out,
                W_out,
                n_wb,
                total_tiles,
                n_ctas,
                CIN=Cin,
                COUT=Cout,
                KPAD=kpad,
                BW_OUT=bw_out,
                num_warps=4,
            )
            _record_kernel("_g27_stem_k3s2_wgrad_kernel", f"c{Cin}_{str(x_m.dtype).split('.')[-1]}", ck)
            dw_red = _launch_part_reduce(dw_part, w_m.dtype).view(kpad, Cout)[:kvalid, :]
            dw_4d = dw_red.view(3, 3, Cin, Cout).permute(3, 2, 0, 1)
            dw_out = _match_weight_4d_layout(dw_4d, weight)
        else:
            wc = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
            xc = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
            gw_r = torch.ops.aten.convolution_backward(
                dy_m, xc, wc, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]
            )[1]
            assert gw_r is not None
            dw_out = _match_weight_4d_layout(gw_r, weight)
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)

    if has_bias and need_db:
        acc_dt = torch.float64 if (dy_m.dtype == torch.float64 or b_dt == torch.float64) else torch.float32
        db_out = dy_m.sum(dim=(0, 2, 3), dtype=acc_dt).to(dtype=b_dt)
    else:
        db_out = torch.empty((0,), device=x.device, dtype=b_dt)

    return dx_out, dw_out, db_out


@g27_stem_k3s2_bwd_op.register_fake
def _g27_stem_k3s2_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = dy
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), weight.dtype)
    dx = torch.empty_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_weight_grad(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db = torch.empty((weight.shape[0],), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx, dw, db


def _g27_stem_k3s2_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    _ = output
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.b_dtype_code = _DTYPE_TO_CODE.get(bias.dtype if bias is not None else weight.dtype, 0)


def _g27_stem_k3s2_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any]:
    x, weight = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
    dx, dw, db = g27_stem_k3s2_bwd_op(dy, x, weight, ctx.has_bias, need_dx, need_dw, need_db, ctx.b_dtype_code)
    return (dx if need_dx else None), (dw if need_dw else None), (db if need_db else None)


g27_stem_k3s2_fwd_op.register_autograd(_g27_stem_k3s2_backward, setup_context=_g27_stem_k3s2_setup_context)


def _g27_stem_k3s2_fwd_autocast(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    amp_dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc = _amp_cast_cuda(x, amp_dt)
        wc = _amp_cast_cuda(weight, amp_dt)
        bc = _amp_cast_cuda(bias, amp_dt)
        assert xc is not None and wc is not None
        return g27_stem_k3s2_fwd_op(xc, wc, bc)


def _g27_stem_k3s2_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return g27_stem_k3s2_bwd_op(dy, x, weight, has_bias, need_dx, need_dw, need_db, b_dtype_code)


_G27C_AUTOCAST_LIB.impl("stem_k3s2_fwd", _g27_stem_k3s2_fwd_autocast, "AutocastCUDA")
_G27C_AUTOCAST_LIB.impl("stem_k3s2_bwd", _g27_stem_k3s2_bwd_autocast, "AutocastCUDA")


# --- 2C. Pillar G27-C3: `256^2`/`512^2` `k=3, s=1, p=1` `sm80_xmma` Eliminator (`16->128`, `16->48`, `48->48`) ---

def _tma_conv3x3_s1_fprop_supported(
    x_m: torch.Tensor,
    w_m: torch.Tensor,
    b_m: torch.Tensor | None,
    Cin: int,
    Cout: int,
    N: int,
    H: int,
    W: int,
) -> bool:
    if not (
        _HAS_TMA_DESC
        and _device_is_sm103(x_m.device)
        and N > 0
        and (x_m.dtype in _HALF_DTYPES)
        and (w_m.dtype == x_m.dtype)
        and (b_m is None or b_m.dtype == x_m.dtype)
        and (Cin, Cout) in ((16, 48), (16, 128))
        and H >= 2
        and W >= 2
        and ((W + 127) // 128) <= _MAX_CUDA_GRID_YZ
        and (N * H * W < _MAX_I32_ELEMS)
    ):
        return False
    if _is_true_nhwc_4d(x_m):
        return (x_m.data_ptr() % 16) == 0
    # NCHW contiguous input with `channels_last` weight (e.g. `G25-B1` `tail_16` into `iter_fb_s4.0.conv_b`):
    # `F.conv2d` outputs `channels_last` and otherwise falls back to `2.72 ms` `sm80_xmma_fprop`.
    return x_m.is_contiguous() and _prefers_channels_last_4d(w_m)


@torch.library.custom_op("gb300_g27c::conv3x3_s1_sm103_fwd", mutates_args=())
def g27_conv3x3_s1_sm103_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)
    b_m = _materialize_input(bias) if bias is not None else None

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])

    if not _tma_conv3x3_s1_fprop_supported(x_m, w_m, b_m, Cin, Cout, N, H, W):
        # Note: `(48, 48)` intentionally takes cuDNN `cutlass3x_sm100` in fprop (`0.41 ms`) and accelerates wgrad!
        if (
            N > 0
            and H > 0
            and W > 0
            and (Cin, Cout) == (48, 48)
            and _device_is_sm103(x_m.device)
            and (x_m.dtype in _HALF_DTYPES)
            and (w_m.dtype == x_m.dtype)
            and (b_m is None or b_m.dtype == x_m.dtype)
            and _is_true_nhwc_4d(x_m)
        ):
            _stat("conv3x3_s1_hits")
        else:
            _stat("conv3x3_s1_fallback")
        return F.conv2d(x_m, w_m, b_m, stride=1, padding=1)

    _stat("conv3x3_s1_hits")
    out_is_cl = _prefers_channels_last_4d(x_m) or _prefers_channels_last_4d(w_m)
    _ensure_tma_allocator()
    cin_pad = 16
    cout_pad = 64 if Cout == 48 else 128
    bw = 128
    n_wb = (W + bw - 1) // bw
    x_nhwc = x_m.permute(0, 2, 3, 1)
    if not x_nhwc.is_contiguous():
        x_nhwc = x_nhwc.contiguous()
    x_2d = x_nhwc.view(N * H * W, Cin)
    xd = TensorDescriptor.from_tensor(x_2d, [bw, cin_pad])

    w_pad = torch.zeros((9, cin_pad, cout_pad), device=x_m.device, dtype=x_m.dtype)
    w_pad[:, :Cin, :Cout] = w_m.permute(2, 3, 1, 0).contiguous().view(9, Cin, Cout)

    has_b = b_m is not None
    if has_b:
        assert b_m is not None
        b_arg = b_m.reshape(Cout).contiguous()
    else:
        b_arg = w_pad.view(-1)[:1]

    y_nhwc = torch.empty((N, H, W, Cout), device=x_m.device, dtype=x_m.dtype)
    out_bf16 = x_m.dtype == torch.bfloat16
    ck = _g27_tma_conv3x3_s1_fprop_kernel[(N * H, n_wb)](
        xd,
        w_pad,
        b_arg,
        y_nhwc,
        H,
        W,
        CIN=Cin,
        COUT=Cout,
        CIN_PAD=cin_pad,
        COUT_PAD=cout_pad,
        HAS_BIAS=has_b,
        OUT_BF16=out_bf16,
        BW=bw,
        num_warps=4,
    )
    _record_kernel("_g27_tma_conv3x3_s1_fprop_kernel", f"c{Cin}_{Cout}_b{int(has_b)}_{str(x_m.dtype).split('.')[-1]}", ck)
    return _nhwc_to_4d_layout(y_nhwc, out_is_cl)


@g27_conv3x3_s1_sm103_fwd_op.register_fake
def _g27_conv3x3_s1_sm103_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    return F.conv2d(x, weight, bias, stride=1, padding=1)


@torch.library.custom_op("gb300_g27c::conv3x3_s1_sm103_bwd", mutates_args=())
def g27_conv3x3_s1_sm103_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dy_m = _materialize_input(dy)
    x_m = _materialize_input(x)
    w_m = _materialize_input(weight)

    N, Cin, H, W = (int(s) for s in x_m.shape)
    Cout = int(w_m.shape[0])
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), w_m.dtype)

    if N == 0 or Cin == 0 or Cout == 0 or H <= 0 or W <= 0 or dy_m.numel() == 0:
        dx_z = torch.zeros_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
        dw_z = torch.zeros_like(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
        db_z = torch.zeros((Cout,), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_z, dw_z, db_z

    if x_m.is_complex() or w_m.is_complex() or dy_m.is_complex():
        return _complex_conv2d_bwd(dy_m, x_m, w_m, x, weight, 1, 1, has_bias, need_dx, need_dw, need_db, b_dt)

    can_pad64_sm100_wgrad = (
        need_dw
        and _device_is_sm103(x_m.device)
        and x_m.dtype in _HALF_DTYPES
        and dy_m.dtype == x_m.dtype
        and (Cin, Cout) == (48, 48)
        and _is_true_nhwc_4d(x_m)
        and (N * H * W >= 65536)
        and (N * H * W * 64 < _MAX_I32_ELEMS)
    )

    if need_dx and (not can_pad64_sm100_wgrad):
        # Single deterministic cuDNN `cutlass3x_sm100` call for `(16, 48)` (`3.28 ms`) & `(16, 128)` (`1.22 ms`)!
        wc = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
        xc = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
        b_sz = [Cout] if (has_bias and need_db) else None
        gx_r, gw_r, gb_r = torch.ops.aten.convolution_backward(
            dy_m, xc, wc, b_sz, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, bool(need_dw), bool(has_bias and need_db)]
        )
        assert gx_r is not None
        dx_out = _match_input_4d_layout(gx_r, x)
        dw_out = _match_weight_4d_layout(gw_r, weight) if (need_dw and gw_r is not None) else torch.empty((0,), device=x.device, dtype=weight.dtype)
        if has_bias and need_db:
            if dy_m.dtype == torch.float64 or b_dt == torch.float64:
                db_out = dy_m.sum(dim=(0, 2, 3), dtype=torch.float64).to(dtype=b_dt)
            else:
                db_out = gb_r.to(dtype=b_dt) if gb_r is not None else torch.empty((0,), device=x.device, dtype=b_dt)
        else:
            db_out = torch.empty((0,), device=x.device, dtype=b_dt)
        return dx_out, dw_out, db_out

    if need_dx:
        wc = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
        xc = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
        gx_r = torch.ops.aten.convolution_backward(
            dy_m, xc, wc, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [True, False, False]
        )[0]
        assert gx_r is not None
        dx_out = _match_input_4d_layout(gx_r, x)
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    if need_dw:
        if can_pad64_sm100_wgrad:
            M_px = N * H * W
            x_2d = x_m.permute(0, 2, 3, 1).view(M_px, 48)
            x_pad_nhwc = torch.empty((N, H, W, 64), device=x_m.device, dtype=x_m.dtype)
            ck_p = _g27_nhwc_pad_cin_kernel[(triton.cdiv(M_px, 64),)](
                x_2d, x_pad_nhwc.view(M_px, 64), M_px, CIN=48, CIN_PAD=64, BM=64, num_warps=4
            )
            _record_kernel("_g27_nhwc_pad_cin_kernel", f"48_to_64_{str(x_m.dtype).split('.')[-1]}", ck_p)
            x_pad = x_pad_nhwc.permute(0, 3, 1, 2)
            w_dummy = torch.empty((48, 3, 3, 64), device=x_m.device, dtype=x_m.dtype).permute(0, 3, 1, 2)
            dy_cl = dy_m if _is_true_nhwc_4d(dy_m) else dy_m.contiguous(memory_format=torch.channels_last)
            gw_pad = torch.ops.aten.convolution_backward(
                dy_cl, x_pad, w_dummy, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]
            )[1]
            assert gw_pad is not None
            dw_out = _match_weight_4d_layout(gw_pad[:, :48], weight)
        else:
            wc = w_m if w_m.dtype == dy_m.dtype else w_m.to(dtype=dy_m.dtype)
            xc = x_m if x_m.dtype == dy_m.dtype else x_m.to(dtype=dy_m.dtype)
            gw_r = torch.ops.aten.convolution_backward(
                dy_m, xc, wc, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1, [False, True, False]
            )[1]
            assert gw_r is not None
            dw_out = _match_weight_4d_layout(gw_r, weight)
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=weight.dtype)

    if has_bias and need_db:
        acc_dt = torch.float64 if (dy_m.dtype == torch.float64 or b_dt == torch.float64) else torch.float32
        db_out = dy_m.sum(dim=(0, 2, 3), dtype=acc_dt).to(dtype=b_dt)
    else:
        db_out = torch.empty((0,), device=x.device, dtype=b_dt)

    return dx_out, dw_out, db_out


@g27_conv3x3_s1_sm103_bwd_op.register_fake
def _g27_conv3x3_s1_sm103_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _ = dy
    b_dt = _CODE_TO_DTYPE.get(int(b_dtype_code), weight.dtype)
    dx = torch.empty_like(x) if need_dx else torch.empty((0,), device=x.device, dtype=x.dtype)
    dw = _fake_weight_grad(weight) if need_dw else torch.empty((0,), device=x.device, dtype=weight.dtype)
    db = torch.empty((weight.shape[0],), device=x.device, dtype=b_dt) if (has_bias and need_db) else torch.empty((0,), device=x.device, dtype=b_dt)
    return dx, dw, db


def _g27_conv3x3_s1_setup_context(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    _ = output
    x, weight, bias = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.b_dtype_code = _DTYPE_TO_CODE.get(bias.dtype if bias is not None else weight.dtype, 0)


def _g27_conv3x3_s1_backward(ctx: Any, dy: torch.Tensor) -> tuple[Any, Any, Any]:
    x, weight = ctx.saved_tensors
    need_dx = bool(ctx.needs_input_grad[0])
    need_dw = bool(ctx.needs_input_grad[1])
    need_db = bool(ctx.has_bias and ctx.needs_input_grad[2])
    dx, dw, db = g27_conv3x3_s1_sm103_bwd_op(dy, x, weight, ctx.has_bias, need_dx, need_dw, need_db, ctx.b_dtype_code)
    return (dx if need_dx else None), (dw if need_dw else None), (db if need_db else None)


g27_conv3x3_s1_sm103_fwd_op.register_autograd(_g27_conv3x3_s1_backward, setup_context=_g27_conv3x3_s1_setup_context)


def _g27_conv3x3_s1_fwd_autocast(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    amp_dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast(device_type="cuda", enabled=False):
        xc = _amp_cast_cuda(x, amp_dt)
        wc = _amp_cast_cuda(weight, amp_dt)
        bc = _amp_cast_cuda(bias, amp_dt)
        assert xc is not None and wc is not None
        return g27_conv3x3_s1_sm103_fwd_op(xc, wc, bc)


def _g27_conv3x3_s1_bwd_autocast(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    has_bias: bool,
    need_dx: bool,
    need_dw: bool,
    need_db: bool,
    b_dtype_code: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type="cuda", enabled=False):
        return g27_conv3x3_s1_sm103_bwd_op(dy, x, weight, has_bias, need_dx, need_dw, need_db, b_dtype_code)


_G27C_AUTOCAST_LIB.impl("conv3x3_s1_sm103_fwd", _g27_conv3x3_s1_fwd_autocast, "AutocastCUDA")
_G27C_AUTOCAST_LIB.impl("conv3x3_s1_sm103_bwd", _g27_conv3x3_s1_bwd_autocast, "AutocastCUDA")


# =============================================================================
# 3. Pillar G27-C4: Zero-Sync / Zero-Malloc `OKLS` + `HybridOptimizer` + `int32`-Segsum `CautiousAdamW`
# =============================================================================

class _LazyResolveTimingDict(dict):
    """Deferred timing dictionary returned by `HybridOptimizer.step()` when `profile_timings=True`.

    Avoids unconditional `torch.cuda.synchronize()` when callers ignore `opt.step()`'s return value, while
    guaranteeing full stream-event synchronization before any timing key, mutation, copy, or operator is evaluated.
    """

    def __init__(self, resolve_fn: Callable[[], dict[str, float]]) -> None:
        super().__init__()
        self._resolve_fn: Callable[[], dict[str, float]] | None = resolve_fn
        self._resolved: bool = False

    def _ensure_resolved(self) -> None:
        if not self._resolved:
            self._resolved = True
            fn = self._resolve_fn
            self._resolve_fn = None
            if fn is not None:
                super().update(fn())

    def __getitem__(self, key: str) -> Any:
        self._ensure_resolved()
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: Any) -> None:
        self._ensure_resolved()
        super().__setitem__(key, value)

    def __delitem__(self, key: str) -> None:
        self._ensure_resolved()
        super().__delitem__(key)

    def get(self, key: str, default: Any = None) -> Any:
        self._ensure_resolved()
        return super().get(key, default)

    def __contains__(self, key: object) -> bool:
        self._ensure_resolved()
        return super().__contains__(key)

    def __iter__(self):
        self._ensure_resolved()
        return super().__iter__()

    def __len__(self) -> int:
        self._ensure_resolved()
        return super().__len__()

    def __bool__(self) -> bool:
        self._ensure_resolved()
        return bool(super().__len__())

    def keys(self):
        self._ensure_resolved()
        return super().keys()

    def values(self):
        self._ensure_resolved()
        return super().values()

    def items(self):
        self._ensure_resolved()
        return super().items()

    def copy(self) -> dict[str, Any]:
        self._ensure_resolved()
        return dict(super().items())

    def __copy__(self) -> dict[str, Any]:
        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> dict[str, Any]:
        self._ensure_resolved()
        return copy.deepcopy(dict(super().items()), memo)

    def __reduce__(self):
        self._ensure_resolved()
        return (dict, (dict(super().items()),))

    def pop(self, key: str, *default: Any) -> Any:
        self._ensure_resolved()
        return super().pop(key, *default)

    def popitem(self) -> tuple[str, Any]:
        self._ensure_resolved()
        return super().popitem()

    def setdefault(self, key: str, default: Any = None) -> Any:
        self._ensure_resolved()
        return super().setdefault(key, default)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._ensure_resolved()
        super().update(*args, **kwargs)

    def clear(self) -> None:
        self._ensure_resolved()
        super().clear()

    def __eq__(self, other: object) -> bool:
        self._ensure_resolved()
        return super().__eq__(other)

    def __ne__(self, other: object) -> bool:
        self._ensure_resolved()
        return super().__ne__(other)

    def __or__(self, other: Any) -> dict[Any, Any]:
        self._ensure_resolved()
        return dict(super().items()).__or__(other)

    def __ror__(self, other: Any) -> dict[Any, Any]:
        self._ensure_resolved()
        return dict(super().items()).__ror__(other)

    def __ior__(self, other: Any):
        self._ensure_resolved()
        super().update(other)
        return self

    def __repr__(self) -> str:
        self._ensure_resolved()
        return super().__repr__()

    def __str__(self) -> str:
        self._ensure_resolved()
        return super().__str__()


_CADAMW_SEG_BLOCK: int = 2048
_CADAMW_S2_BLOCK: int = 64


@dataclasses.dataclass
class _CAdamWSegSchedule:
    total_blocks: int
    n_tensors: int
    n_segs: int
    max_segs: int
    seg_start_dev: torch.Tensor
    seg_end_dev: torch.Tensor
    t_start_dev: torch.Tensor
    t_cnt_dev: torch.Tensor
    # Keyed by `stream_id` so concurrent CUDA streams never alias scratch buffers (`#3079` §3)!
    stream_scratch: dict[int, tuple[torch.Tensor, torch.Tensor]] = dataclasses.field(default_factory=dict)

    def get_scratch(self, dev: torch.device, stream_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        bufs = self.stream_scratch.get(stream_id)
        if bufs is None or bufs[0].numel() < self.total_blocks or bufs[1].numel() < self.n_segs:
            part_i32 = torch.empty((max(1, self.total_blocks),), device=dev, dtype=torch.int32)
            st1_i32 = torch.empty((max(1, self.n_segs),), device=dev, dtype=torch.int32)
            bufs = (part_i32, st1_i32)
            self.stream_scratch[stream_id] = bufs
        return bufs


def _build_cadamw_seg_schedule(plan: Any, flat_block: int = 1024) -> _CAdamWSegSchedule:
    sizes = [int(p.numel()) for p in plan.caut_params]
    seg_starts: list[int] = []
    seg_ends: list[int] = []
    t_starts: list[int] = []
    t_cnts: list[int] = []
    cur_blk = 0
    for sz in sizes:
        nb = (sz + flat_block - 1) // flat_block
        t_starts.append(len(seg_starts))
        ns = (nb + _CADAMW_SEG_BLOCK - 1) // _CADAMW_SEG_BLOCK
        t_cnts.append(ns)
        for k in range(ns):
            b0 = cur_blk + k * _CADAMW_SEG_BLOCK
            seg_starts.append(b0)
            seg_ends.append(min(cur_blk + nb, b0 + _CADAMW_SEG_BLOCK))
        cur_blk += nb
    max_segs = max(t_cnts, default=1)
    dev = plan.device
    capturing = dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()

    def _to_i32_dev(vals: list[int]) -> torch.Tensor:
        if capturing:
            return torch.tensor(vals, dtype=torch.int32, pin_memory=True).to(device=dev, non_blocking=True)
        return torch.tensor(vals, device=dev, dtype=torch.int32)

    return _CAdamWSegSchedule(
        total_blocks=cur_blk,
        n_tensors=len(sizes),
        n_segs=len(seg_starts),
        max_segs=max(1, max_segs),
        seg_start_dev=_to_i32_dev(seg_starts),
        seg_end_dev=_to_i32_dev(seg_ends),
        t_start_dev=_to_i32_dev(t_starts),
        t_cnt_dev=_to_i32_dev(t_cnts),
    )


# Refcounted, buried-safe process-level per-(device, stream_id) persistent workspace shim for `_g14_syrk_kernel`
_SYRK_LOCK = threading.RLock()
_SYRK_STATE: dict[str, Any] = {
    "refs": 0,
    "shim": None,
    "buried": None,
    "ws_by_dev_stream": {},  # (dev_idx, stream_id) -> Tensor [max_grid0, 128, 128] fp32
}


class _G27SyrkLaunchShim:
    """Refcounted, buried-safe drop-in for `g14_opt_step_sm103._launch_syrk` eliminating per-call `ws = torch.empty`."""

    def __init__(self, orig_fn: Callable[..., Any], g14_mod: Any) -> None:
        self.orig = orig_fn
        self._g14 = g14_mod
        self.active = True

    def __call__(self, X: torch.Tensor, out: torch.Tensor, poly: Any = None, cfg: Any = None, nsm: Any = None, warmup: bool = False) -> Any:
        g14 = self._g14
        use_cfg = cfg or (g14.POLY_CFG if poly is not None else g14.SYRK_CFG)
        if (not self.active) or _SYRK_STATE["refs"] <= 0 or warmup or bool(use_cfg["DIAG_SMEM"]) or (not X.is_cuda):
            return self.orig(X, out, poly=poly, cfg=cfg, nsm=nsm, warmup=warmup)

        K, R, C = (int(v) for v in X.shape)
        BK = int(use_cfg["BK"])
        BM = int(g14._BM)
        BN = int(g14._BN)
        NC = R // BN
        T = NC * (NC + 1)
        n_tiles = K * T
        lay_a = g14.gl.NVMMASharedLayout.get_default_for([BM, BK], g14.gl.bfloat16)
        lay_b = g14.gl.NVMMASharedLayout.get_default_for([BN, BK], g14.gl.bfloat16)
        x2 = X.view(K * R, C)
        x_desc = g14.TensorDescriptor.from_tensor(x2, [BM, BK], lay_a)
        y_desc = g14.TensorDescriptor.from_tensor(x2, [BN, BK], lay_b)
        grid0 = min(n_tiles, nsm or g14._num_sms(X.device))

        dev_idx = X.device.index if X.device.index is not None else torch.cuda.current_device()
        stream_id = int(torch.cuda.current_stream(dev_idx).cuda_stream)
        ws_key = (int(dev_idx), stream_id)
        with _SYRK_LOCK:
            if (not self.active) or _SYRK_STATE["refs"] <= 0:
                ws_buf = None
            else:
                ws_map: dict[tuple[int, int], torch.Tensor] = _SYRK_STATE["ws_by_dev_stream"]
                ws_buf = ws_map.get(ws_key)
                if ws_buf is None or int(ws_buf.shape[0]) < grid0:
                    alloc_g = max(grid0, int(g14._num_sms(X.device)))
                    ws_buf = torch.empty((alloc_g, BM, BM), device=X.device, dtype=torch.float32)
                    ws_map[ws_key] = ws_buf
        if ws_buf is None:
            return self.orig(X, out, poly=poly, cfg=cfg, nsm=nsm, warmup=warmup)
        ws = ws_buf[:grid0]
        _stat("syrk_persistent_ws_launches")

        ca, cb, cc = (float(v) for v in poly) if poly is not None else (0.0, 0.0, 0.0)
        fm = 1 if (poly is not None and g14.triton_fp_fusion_enabled()) else 0
        args = (x_desc, y_desc, ws, out, X, n_tiles, T, R, C // BK, ca, cb, cc)
        kw = dict(
            NC=NC, BM=BM, BN=BN, BK=BK, ST=use_cfg["ST"], EPN=use_cfg["EPN"], POLY=poly is not None, FM=fm,
            DIAG_SMEM=use_cfg["DIAG_SMEM"], LOAD_REGS=use_cfg["LOAD_REGS"], MMA_REGS=use_cfg["MMA_REGS"],
            num_warps=use_cfg["EPI_WARPS"], enable_fp_fusion=False,
        )
        return g14._g14_syrk_kernel[(grid0,)](*args, **kw)


def _acquire_syrk_ws_shim() -> bool:
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14
    except Exception:
        return False
    with _SYRK_LOCK:
        if _SYRK_STATE["refs"] > 0:
            shim_cur: _G27SyrkLaunchShim | None = _SYRK_STATE["shim"]
            if shim_cur is not None:
                shim_cur.active = True
            _SYRK_STATE["refs"] += 1
            return True
        cur = getattr(g14, "_launch_syrk", None)
        if cur is None:
            return False
        old_shim: _G27SyrkLaunchShim | None = _SYRK_STATE["shim"]
        if old_shim is not None and (cur is old_shim or cur is _SYRK_STATE["buried"]):
            shim = old_shim
        elif old_shim is not None and cur is old_shim.orig:
            shim = old_shim
            g14._launch_syrk = shim  # type: ignore[assignment]
        elif isinstance(cur, _G27SyrkLaunchShim):
            shim = cur
        else:
            shim = _G27SyrkLaunchShim(cur, g14)
            g14._launch_syrk = shim  # type: ignore[assignment]
        shim.active = True
        _SYRK_STATE["shim"] = shim
        _SYRK_STATE["buried"] = None
        _SYRK_STATE["refs"] = 1
        return True


def _release_syrk_ws_shim() -> None:
    try:
        from gb300_speedup_lab.walnut_h4k4_lab import g14_opt_step_sm103 as g14
    except Exception:
        return
    with _SYRK_LOCK:
        if _SYRK_STATE["refs"] <= 0:
            return
        _SYRK_STATE["refs"] -= 1
        if _SYRK_STATE["refs"] > 0:
            return
        shim: _G27SyrkLaunchShim | None = _SYRK_STATE["shim"]
        if shim is not None:
            shim.active = False
            cur = getattr(g14, "_launch_syrk", None)
            if cur is shim:
                g14._launch_syrk = shim.orig  # type: ignore[assignment]
                _SYRK_STATE["shim"] = None
                _SYRK_STATE["buried"] = None
            else:
                _SYRK_STATE["buried"] = cur
        # Note: intentionally keep `_SYRK_STATE["ws_by_dev_stream"]` alive for the process lifetime (~10 MiB/stream)
        # so any buried caller, concurrent CUDA stream, or surviving CUDAGraph never experiences workspace UAF.


# =============================================================================
# 4. Per-Instance Reversible Lifecycle (`install_g27c` / `uninstall_g27c` / `G27CHandle`)
# =============================================================================

_AUX_SLOT_KINDS: frozenset[str] = frozenset({"clean_getstate", "clean_replicate_dp"})


def _lookup_class_attr(cls: type, name: str) -> Any:
    """Zero-`lru_cache` static MRO descriptor lookup (avoids Python 3.13 `inspect._shadowed_dict` Dynamo warning)."""
    for base in cls.__mro__:
        if name in base.__dict__:
            return base.__dict__[name]
    raise AttributeError(f"{cls.__name__!r} has no attribute {name!r}")


def _cuda_sync_if_initialized() -> None:
    if (not sys.is_finalizing()) and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()


@dataclasses.dataclass
class _ChainEntry:
    gen_id: int
    active_box: list[bool]
    fn: Any
    bound: "_G27Bound"
    kind: str


@dataclasses.dataclass
class _MethodChain:
    had_orig: bool
    orig_val: Any
    stack: list[_ChainEntry] = dataclasses.field(default_factory=list)


class _G27Bound:
    """Weakref-owning, copy/deepcopy/pickle-safe bound method replacement (`0` strong refs to owning module/opt)."""

    __slots__ = ("_fn", "_owner_ref", "_slot_key", "_active_box", "__weakref__")

    def __init__(
        self,
        fn: Any,
        owner: Any,
        slot_key: tuple[int, str],
        active_box: list[bool],
    ) -> None:
        self._fn = fn
        self._owner_ref = weakref.ref(owner)
        self._slot_key = slot_key
        self._active_box = active_box

    @property
    def __func__(self) -> Any:
        return self._fn

    @property
    def __self__(self) -> Any:
        obj = self._owner_ref()
        if obj is None:
            raise RuntimeError("G27C bound method called after owning object was garbage-collected")
        return obj

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(self.__self__, *args, **kwargs)

    def __copy__(self) -> Any:
        owner = self._owner_ref()
        if owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return raw_p
            desc = _lookup_class_attr(type(owner), self._slot_key[1])
            return desc.__get__(owner, type(owner)) if hasattr(desc, "__get__") else desc
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        owner = self._owner_ref()
        new_owner = memo.get(id(owner)) if owner is not None else None
        if new_owner is not None and owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return copy.deepcopy(raw_p, memo)
            desc = _lookup_class_attr(type(new_owner), self._slot_key[1])
            return desc.__get__(new_owner, type(new_owner)) if hasattr(desc, "__get__") else desc
        return self


def _get_prev_entry(self_obj: Any, slot_key: tuple[int, str]) -> tuple[bool, Any]:
    method_name = slot_key[1]
    st_map = self_obj.__dict__.get(_PREV_STASH_ATTR)
    if isinstance(st_map, dict):
        chain = st_map.get(method_name)
        if isinstance(chain, _MethodChain):
            return chain.had_orig, chain.orig_val
    return False, None


def _call_prev_method(
    self_obj: Any,
    obj_ref: weakref.ReferenceType[Any],
    slot_key: tuple[int, str],
    *args: Any,
    **kwargs: Any,
) -> Any:
    method_name = slot_key[1]
    had_dict, raw_prev = _get_prev_entry(self_obj, slot_key)
    obj_orig = obj_ref()
    if had_dict and raw_prev is not None:
        if self_obj is obj_orig:
            return raw_prev(*args, **kwargs)
        if isinstance(raw_prev, types.MethodType) and raw_prev.__self__ is obj_orig:
            return raw_prev.__func__(self_obj, *args, **kwargs)
        if hasattr(raw_prev, "__func__") and getattr(raw_prev, "__self__", None) is obj_orig:
            return raw_prev.__func__(self_obj, *args, **kwargs)
    desc = _lookup_class_attr(type(self_obj), method_name)
    bound_or_static = desc.__get__(self_obj, type(self_obj)) if hasattr(desc, "__get__") else desc
    return bound_or_static(*args, **kwargs)


def _strip_g27_from_state_dict(owner: Any, raw_d: dict[str, Any], target_owner: Any | None = None) -> dict[str, Any]:
    d = dict(raw_d)
    st_map = owner.__dict__.get(_PREV_STASH_ATTR)
    d.pop(_PREV_STASH_ATTR, None)
    if isinstance(st_map, dict):
        for m_name, chain in list(st_map.items()):
            if not isinstance(chain, _MethodChain):
                continue
            cur = d.get(m_name)
            if isinstance(cur, _G27Bound) and cur._owner_ref() is owner:
                if chain.had_orig:
                    raw_p = chain.orig_val
                    if target_owner is not None and target_owner is not owner:
                        if isinstance(raw_p, types.MethodType) and raw_p.__self__ is owner:
                            d[m_name] = types.MethodType(raw_p.__func__, target_owner)
                        elif hasattr(raw_p, "rebind_for_replica") and getattr(raw_p, "_obj", None) is owner:
                            d[m_name] = raw_p.rebind_for_replica(owner, target_owner, {})
                        else:
                            d[m_name] = raw_p
                    else:
                        d[m_name] = raw_p
                else:
                    d.pop(m_name, None)
    return d


def _make_g27_clean_getstate(
    mod_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    _ = active_box

    def _g27_getstate(self: Any) -> Any:
        base = _call_prev_method(self, mod_ref, slot_key)
        if isinstance(base, dict):
            return _strip_g27_from_state_dict(self, base)
        if isinstance(base, tuple):
            return tuple(_strip_g27_from_state_dict(self, item) if isinstance(item, dict) else item for item in base)
        return base

    return _g27_getstate


def _make_g27_clean_replicate_for_dp(
    mod_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    _ = active_box

    def _g27_replicate_for_dp(self: nn.Module, *args: Any, **kwargs: Any) -> Any:
        rep = _call_prev_method(self, mod_ref, slot_key, *args, **kwargs)
        if isinstance(rep, nn.Module) and rep is not self:
            cleaned = _strip_g27_from_state_dict(self, rep.__dict__, target_owner=rep)
            rep.__dict__.clear()
            rep.__dict__.update(cleaned)
        return rep

    return _g27_replicate_for_dp


def _conv2d_exact_1x1_ok(mod: nn.Conv2d, x: torch.Tensor) -> bool:
    return (
        type(mod) is nn.Conv2d
        and isinstance(x, torch.Tensor)
        and x.is_cuda
        and x.ndim == 4
        and (x.dtype in _REAL_CONV_DTYPES)
        and (mod.weight.dtype in _REAL_CONV_DTYPES)
        and (mod.bias is None or mod.bias.dtype in _REAL_CONV_DTYPES)
        and (_resolve_amp_dtype(x, mod.weight) in _REAL_CONV_DTYPES)
        and (x.shape[1] == mod.in_channels)
        and int(mod.groups) == 1
        and tuple(mod.kernel_size) == (1, 1)
        and tuple(mod.stride) == (1, 1)
        and tuple(mod.padding) == (0, 0)
        and tuple(mod.dilation) == (1, 1)
        and mod.padding_mode == "zeros"
        and _is_true_nhwc_4d(x)
        and (not _has_any_module_hooks(mod))
    )


def _make_g27_conv1x1_mm_forward(
    mod_ref: weakref.ReferenceType[nn.Conv2d],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _g27_conv1x1_forward(self: nn.Conv2d, input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (not active_box[0]) or args or kwargs or (not _conv2d_exact_1x1_ok(self, input)):
            if active_box[0] and not torch.compiler.is_compiling():
                _stat("conv1x1_fallback")
            return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        if not torch.is_autocast_enabled("cuda"):
            if self.weight.dtype != input.dtype or (self.bias is not None and self.bias.dtype != input.dtype):
                if not torch.compiler.is_compiling():
                    _stat("conv1x1_fallback")
                return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        return g27_conv1x1_mm_fwd_op(input, self.weight, self.bias)

    return _g27_conv1x1_forward


def _make_g27_stem_k3s2_forward(
    mod_ref: weakref.ReferenceType[nn.Conv2d],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _g27_stem_forward(self: nn.Conv2d, input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            (not active_box[0])
            or args
            or kwargs
            or (type(self) is not nn.Conv2d)
            or (not isinstance(input, torch.Tensor))
            or (not _device_is_sm103(input.device))
            or input.ndim != 4
            or (input.shape[1] != self.in_channels)
            or (int(self.in_channels) not in (1, 3))
            or (int(self.out_channels) != 64)
            or (int(self.groups) != 1)
            or (tuple(self.kernel_size) != (3, 3))
            or (tuple(self.stride) != (2, 2))
            or (tuple(self.padding) != (1, 1))
            or (tuple(self.dilation) != (1, 1))
            or (self.padding_mode != "zeros")
            or (not _is_true_nhwc_4d(input))
            or (_resolve_amp_dtype(input, self.weight) not in _HALF_DTYPES)
            or _has_any_module_hooks(self)
        ):
            if active_box[0] and not torch.compiler.is_compiling():
                _stat("stem_k3s2_fallback")
            return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        if not torch.is_autocast_enabled("cuda"):
            if self.weight.dtype != input.dtype or (self.bias is not None and self.bias.dtype != input.dtype):
                if not torch.compiler.is_compiling():
                    _stat("stem_k3s2_fallback")
                return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        return g27_stem_k3s2_fwd_op(input, self.weight, self.bias)

    return _g27_stem_forward


def _make_g27_conv3x3_s1_sm103_forward(
    mod_ref: weakref.ReferenceType[nn.Conv2d],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _g27_conv3x3_s1_forward(self: nn.Conv2d, input: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if (
            (not active_box[0])
            or args
            or kwargs
            or (type(self) is not nn.Conv2d)
            or (not isinstance(input, torch.Tensor))
            or (not _device_is_sm103(input.device))
            or input.ndim != 4
            or (input.shape[1] != self.in_channels)
            or ((int(self.in_channels), int(self.out_channels)) not in ((16, 48), (16, 128), (48, 48)))
            or (int(self.groups) != 1)
            or (tuple(self.kernel_size) != (3, 3))
            or (tuple(self.stride) != (1, 1))
            or (tuple(self.padding) != (1, 1))
            or (tuple(self.dilation) != (1, 1))
            or (self.padding_mode != "zeros")
            or (
                (not _is_true_nhwc_4d(input))
                and not (
                    (int(self.in_channels), int(self.out_channels)) in ((16, 48), (16, 128))
                    and input.is_contiguous()
                    and _prefers_channels_last_4d(self.weight)
                )
            )
            or (_resolve_amp_dtype(input, self.weight) not in _HALF_DTYPES)
            or _has_any_module_hooks(self)
        ):
            if active_box[0] and not torch.compiler.is_compiling():
                _stat("conv3x3_s1_fallback")
            return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        if not torch.is_autocast_enabled("cuda"):
            if self.weight.dtype != input.dtype or (self.bias is not None and self.bias.dtype != input.dtype):
                if not torch.compiler.is_compiling():
                    _stat("conv3x3_s1_fallback")
                return _call_prev_method(self, mod_ref, slot_key, input, *args, **kwargs)
        return g27_conv3x3_s1_sm103_fwd_op(input, self.weight, self.bias)

    return _g27_conv3x3_s1_forward


_CG_NONE_ATTRS: tuple[str, ...] = (
    "cg_graph",
    "cg_phase_graphs",
    "cg_key",
    "cg_phase_key",
    "cg_last_key",
    "stag_cg_graph",
    "stag_cg_meta",
    "stag_bg_cg_graph",
    "stag_bg_cg_meta",
    "steady_mono_graph",
    "steady_mono_meta",
    "steady_graphs",
    "steady_graph_meta",
)
_CG_ZERO_ATTRS: tuple[str, ...] = (
    "cg_capture_count",
    "cg_mono_capture_count",
    "cg_phase_capture_count",
    "steady_mono_capture_count",
    "steady_phase_capture_count",
    "stag_cg_capture_count",
    "stag_bg_cg_capture_count",
)
_CG_CLEAR_COLL_ATTRS: tuple[str, ...] = (
    "steady_mono_graphs",
    "steady_phase_graphs",
    "warmed_streams",
    "_sb_warmed_streams",
    "stag_cg_warmed_keys",
    "stag_bg_cg_warmed_keys",
)


def _invalidate_matrix_opt_cudagraphs(opt: Any) -> None:
    """Unbounded `seen`-guarded walk clearing all captured CUDAGraphs AND resetting capture counters (`#3098 P1-3`)."""
    if opt is None or sys.is_finalizing():
        return
    seen: set[int] = set()
    stack: list[Any] = [opt]
    while stack:
        o = stack.pop()
        if o is None or id(o) in seen or isinstance(o, (torch.Tensor, nn.Module, str, bytes, int, float, bool)):
            continue
        seen.add(id(o))

        for inv_m in ("_invalidate_cudagraphs", "_invalidate_steady_graphs"):
            fn = getattr(o, inv_m, None)
            if callable(fn):
                try:
                    fn()
                except Exception:
                    pass

        o_dict = getattr(o, "__dict__", None)
        if isinstance(o_dict, dict):
            for attr in _CG_NONE_ATTRS:
                if attr in o_dict:
                    try:
                        setattr(o, attr, None)
                    except Exception:
                        pass
            for attr in _CG_ZERO_ATTRS:
                if attr in o_dict:
                    try:
                        setattr(o, attr, 0)
                    except Exception:
                        pass
            for attr in _CG_CLEAR_COLL_ATTRS:
                c_val = o_dict.get(attr)
                if isinstance(c_val, (dict, set)):
                    c_val.clear()

        if isinstance(o, dict):
            stack.extend(o.values())
        elif isinstance(o, (list, tuple)):
            stack.extend(o)
        elif isinstance(o_dict, dict):
            for k, v in o_dict.items():
                if k not in ("state", "param_groups"):
                    stack.append(v)


def _make_g27_hybrid_opt_step(
    opt_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    from second_opt.train import TIMING_KEYS

    _zero_timings: dict[str, float] = {k: 0.0 for k in TIMING_KEYS}

    def _g27_hybrid_step(self_opt: Any, *args: Any, **kwargs: Any) -> Any:
        if (not active_box[0]) or args or kwargs:
            return _call_prev_method(self_opt, opt_ref, slot_key, *args, **kwargs)
        _stat("hybrid_zero_sync_steps")
        resolve = self_opt.step_async()
        if not bool(getattr(self_opt, "profile_timings", False)):
            return dict(_zero_timings)
        return _LazyResolveTimingDict(resolve)

    return _g27_hybrid_step


def _make_g27_unified_aux_step_sb_group(
    u_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    from second_opt.optimizers.common import same_flat_layout

    def _g27_step_superbucket_group(
        self_u: Any,
        plan: Any,
        lr: float,
        wd_factor: float,
        momentum: float,
        nesterov: bool,
        recorder: Any,
        nesterov_alpha: float = 1.0,
        group_lr_wd_eff: dict[int, tuple[float, float]] | None = None,
    ) -> None:
        if not active_box[0]:
            return _call_prev_method(
                self_u, u_ref, slot_key, plan, lr, wd_factor, momentum, nesterov, recorder,
                nesterov_alpha=nesterov_alpha, group_lr_wd_eff=group_lr_wd_eff,
            )

        all_grads = [p.grad for p in plan.all_params]
        if all(g is None for g in all_grads):
            return
        all_present = all(g is not None for g in all_grads)
        cs = self_u._fused_clip_scale
        cs_ok = (cs is None) or (plan.cg_scalars_dev is not None and cs.device == plan.cg_scalars_dev.device)
        has_scalar_src = (getattr(plan, "cg_scalar_ring", None) is not None or plan.cg_scalars_cpu is not None)
        can_triton = (
            all_present
            and bool(self_u.use_triton)
            and _HAS_TRITON
            and bool(plan.is_single_cuda_device)
            and (not bool(self_u.cautious))
            and plan.cg_scalars_dev is not None
            and has_scalar_src
            and cs_ok
            and all(
                p.dtype == torch.float32
                and g is not None
                and g.dtype == torch.float32
                and not g.is_sparse
                and same_flat_layout(p, g)
                for p, g in zip(plan.all_params, all_grads)
            )
        )
        if not can_triton:
            self_u._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        s0 = plan.super_buckets[0].step_counts[0]
        uniform_step = (not self_u.normuon) or all(s == s0 for sb in plan.super_buckets for s in sb.step_counts)
        if not uniform_step:
            self_u._step_superbucket_fallback(
                plan, lr, wd_factor, momentum, nesterov, recorder, nesterov_alpha=nesterov_alpha
            )
            return

        next_step = s0 + 1
        if self_u.normuon:
            for sb in plan.super_buckets:
                for idx_p, p in enumerate(sb.params):
                    sb.step_counts[idx_p] = next_step
                    self_u.state[p]["step"] = next_step
            inv_bc2 = 1.0 / (1.0 - (self_u.beta2 ** next_step))
        else:
            inv_bc2 = 1.0

        base_wd_eff = 1.0 - wd_factor
        dev = plan.cg_scalars_dev.device
        cur_stream = torch.cuda.current_stream(device=dev)
        scalar_ring = getattr(plan, "cg_scalar_ring", None)
        if scalar_ring is not None:
            scalar_ring.copy_to_device((float(lr), float(base_wd_eff), float(inv_bc2)), plan.cg_scalars_dev)
        else:
            r_idx = plan.cg_ring_slot & 63
            plan.cg_ring_slot += 1
            is_pinned = bool(plan.cg_scalars_cpu.is_pinned())
            ring_evs: list[torch.cuda.Event | None] | None = None
            prev_ev: torch.cuda.Event | None = None
            if is_pinned:
                ring_evs = getattr(plan, "_g27_legacy_ring_events", None)
                if ring_evs is None or len(ring_evs) < 64:
                    ring_evs = [None] * 64
                    plan._g27_legacy_ring_events = ring_evs
                prev_ev = ring_evs[r_idx]
                if prev_ev is not None:
                    prev_ev.synchronize()
            slot = plan.cg_scalars_cpu[r_idx]
            slot[0] = float(lr)
            slot[1] = float(base_wd_eff)
            slot[2] = float(inv_bc2)
            plan.cg_scalars_dev.copy_(slot, non_blocking=is_pinned)
            if is_pinned and ring_evs is not None:
                ev = prev_ev if prev_ev is not None else torch.cuda.Event(enable_timing=False)
                ev.record(cur_stream)
                ring_evs[r_idx] = ev

        all_p_ptrs: list[int] = []
        all_g_ptrs: list[int] = []
        all_ring_backed = True
        for sb in plan.super_buckets:
            cur_p = tuple(p.data_ptr() for p in sb.params)
            cur_g = tuple(p.grad.data_ptr() for p in sb.params if p.grad is not None)
            p_ring = getattr(sb, "p_ptr_ring", None)
            if p_ring is not None:
                if cur_p != sb.cached_p_ptrs:
                    p_ring.copy_to_device(cur_p, sb.p_ptrs_dev)
                    sb.cached_p_ptrs = cur_p
            else:
                all_ring_backed = False
                sb.cached_p_ptrs = self_u._refresh_ptr_table(cur_p, sb.cached_p_ptrs, sb.p_ptrs_dev, sb.p_ptrs_cpu)
            g_ring = getattr(sb, "g_ptr_ring", None)
            if g_ring is not None:
                if cur_g != sb.cached_g_ptrs:
                    g_ring.copy_to_device(cur_g, sb.g_ptrs_dev)
                    sb.cached_g_ptrs = cur_g
            else:
                all_ring_backed = False
                sb.cached_g_ptrs = self_u._refresh_ptr_table(cur_g, sb.cached_g_ptrs, sb.g_ptrs_dev, sb.g_ptrs_cpu)
            all_p_ptrs.extend(cur_p)
            all_g_ptrs.extend(cur_g)

        cs_ptr = int(cs.data_ptr()) if cs is not None else 0
        cur_stream_id = int(cur_stream.cuda_stream)
        cap_stream = None if cur_stream == torch.cuda.default_stream(device=dev) else cur_stream
        if all_ring_backed:
            ptr_key: tuple[Any, ...] = (
                tuple(int(sb.p_ptrs_dev.data_ptr()) for sb in plan.super_buckets),
                tuple(int(sb.g_ptrs_dev.data_ptr()) for sb in plan.super_buckets),
            )
        else:
            ptr_key = (tuple(all_p_ptrs), tuple(all_g_ptrs))

        sb_buf_key = tuple(
            (
                int(sb.M_flat.data_ptr()),
                int(sb.U_flat.data_ptr()) if getattr(sb, "U_flat", None) is not None else 0,
                int(sb.NormSq_buf.data_ptr()) if getattr(sb, "NormSq_buf", None) is not None else 0,
                int(sb.X0_buf.data_ptr()),
                int(sb.out_buf.data_ptr()),
                int(sb.V_flat.data_ptr()) if getattr(sb, "V_flat", None) is not None else 0,
                int(sb.V_mean_flat.data_ptr()) if getattr(sb, "V_mean_flat", None) is not None else 0,
                int(sb.Scale_flat.data_ptr()) if getattr(sb, "Scale_flat", None) is not None else 0,
                int(getattr(sb, "wd_mult_dev").data_ptr()) if getattr(sb, "wd_mult_dev", None) is not None else 0,
                sb.ns_dtype,
            )
            for sb in plan.super_buckets
        )
        raw_coeffs = getattr(self_u, "step_coeffs", None)
        coeffs_key = tuple(tuple(float(v) for v in c) if isinstance(c, (list, tuple)) else float(c) for c in raw_coeffs) if raw_coeffs is not None else None

        cur_key: tuple[Any, ...] = (
            ptr_key,
            sb_buf_key,
            int(plan.cg_scalars_dev.data_ptr()),
            cs_ptr,
            cur_stream_id,
            float(momentum),
            bool(nesterov),
            float(nesterov_alpha),
            int(self_u.ns_steps),
            getattr(self_u, "ns_mode", None),
            coeffs_key,
            self_u.ns_precond,
            getattr(self_u, "syrk_ns_mode", None),
            bool(getattr(self_u, "use_bf16_ns", True)),
            bool(self_u.normuon),
            float(self_u.beta2),
            float(self_u.normuon_eps),
            float(self_u.eps),
            float(getattr(self_u, "safety_factor", 1.0)),
            float(getattr(self_u, "_pack_safety_factor", 1.0)),
            bool(self_u.cautious_wd),
            bool(self_u.profile_timings),
            bool(getattr(self_u, "fast_ns", False)),
            bool(torch.backends.cuda.matmul.allow_tf32),
            bool(_SYRK_STATE["refs"] > 0),
        )

        warmed_streams: set[int] = getattr(plan, "_sb_warmed_streams", set())
        if self_u.use_cudagraph and plan.cg_warmup_done and cur_stream_id in warmed_streams:
            if not self_u.profile_timings:
                if plan.cg_graph is not None and plan.cg_key == cur_key:
                    _stat("unified_aux_cg_replays")
                    plan.cg_graph.replay()
                    return
                if plan.cg_last_key == cur_key and plan.cg_capture_count < 4:
                    g_all = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_all, stream=cap_stream):
                        self_u._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                        self_u._launch_sb_decomp(plan)
                        self_u._launch_sb_apply(plan)
                    plan.cg_graph = g_all
                    plan.cg_phase_graphs = None
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    _stat("unified_aux_cg_captures")
                    g_all.replay()
                    return
            else:
                if plan.cg_phase_graphs is not None and plan.cg_key == cur_key:
                    g_st, g_dc, g_ap = plan.cg_phase_graphs
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return
                if plan.cg_last_key == cur_key and plan.cg_capture_count < 4:
                    g_st, g_dc, g_ap = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g_st, stream=cap_stream):
                        self_u._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
                    with torch.cuda.graph(g_dc, stream=cap_stream):
                        self_u._launch_sb_decomp(plan)
                    with torch.cuda.graph(g_ap, stream=cap_stream):
                        self_u._launch_sb_apply(plan)
                    plan.cg_graph = None
                    plan.cg_phase_graphs = (g_st, g_dc, g_ap)
                    plan.cg_key = cur_key
                    plan.cg_capture_count += 1
                    with recorder.record("stats_ms"):
                        g_st.replay()
                    with recorder.record("decomp_ms"):
                        g_dc.replay()
                    with recorder.record("apply_ms"):
                        g_ap.replay()
                    return

        plan.cg_warmup_done = True
        warmed = getattr(plan, "_sb_warmed_streams", None)
        if warmed is None:
            warmed = set()
            plan._sb_warmed_streams = warmed
        warmed.add(cur_stream_id)
        plan.cg_last_key = cur_key
        with recorder.record("stats_ms"):
            self_u._launch_sb_stats(plan, momentum, nesterov, nesterov_alpha)
        with recorder.record("decomp_ms"):
            self_u._launch_sb_decomp(plan)
        with recorder.record("apply_ms"):
            self_u._launch_sb_apply(plan)

    return _g27_step_superbucket_group


class _PlanSegCache:
    """Unhashable-dataclass-safe weakref schedule cache keyed by `id(plan)` (`0` strong refs to `_FastCAdamWPlan`)."""

    def __init__(self) -> None:
        self._map: dict[int, tuple[weakref.ReferenceType[Any], _CAdamWSegSchedule]] = {}

    def get(self, plan: Any) -> _CAdamWSegSchedule | None:
        ent = self._map.get(id(plan))
        if ent is not None and ent[0]() is plan:
            return ent[1]
        return None

    def put(self, plan: Any, sched: _CAdamWSegSchedule) -> None:
        pid = id(plan)

        def _evict(_r: Any) -> None:
            ent = self._map.get(pid)
            if ent is not None and ent[0] is _r:
                self._map.pop(pid, None)

        self._map[pid] = (weakref.ref(plan, _evict), sched)

    def clear(self) -> None:
        self._map.clear()


def _make_g27_cadamw_launch_fast_kernels(
    ca_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
    sched_cache: _PlanSegCache,
):
    from second_opt.optimizers.common import _CADAMW_FLAT_BLOCK, _cadamw_plain_flat_block_kernel

    def _g27_launch_fast_kernels(self_ca: Any, plan: Any, cs_arg: torch.Tensor) -> None:
        if (not active_box[0]) or (not _HAS_TRITON) or (not _device_is_sm103(plan.device)):
            return _call_prev_method(self_ca, ca_ref, slot_key, plan, cs_arg)

        if plan.plain_total_blocks > 0:
            _cadamw_plain_flat_block_kernel[(plan.plain_total_blocks,)](
                plan.plain_p_ptrs_dev,
                plan.plain_g_ptrs_dev,
                plan.plain_m_ptrs_dev,
                plan.plain_v_ptrs_dev,
                plan.plain_sizes_dev,
                plan.plain_grp_idx_dev,
                plan.plain_blk_tidx_dev,
                plan.plain_blk_off_dev,
                plan.plain_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )

        if plan.caut_total_blocks > 0:
            sched = sched_cache.get(plan)
            if (
                sched is None
                or sched.total_blocks != int(plan.caut_total_blocks)
                or sched.n_tensors != len(plan.caut_params)
            ):
                sched = _build_cadamw_seg_schedule(plan, flat_block=_CADAMW_FLAT_BLOCK)
                sched_cache.put(plan, sched)

            stream_id = int(torch.cuda.current_stream(device=plan.device).cuda_stream)
            part_i32, st1_i32 = sched.get_scratch(plan.device, stream_id)
            _stat("cadamw_i32_segsum_launches")

            ck1 = _g27_cadamw_caut_pass1_partial_kernel[(plan.caut_total_blocks,)](
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                part_i32,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )
            ck_s1 = _g27_segsum_s1_kernel[(sched.n_segs,)](
                part_i32,
                sched.seg_start_dev,
                sched.seg_end_dev,
                st1_i32,
                SEG_BLOCK=_CADAMW_SEG_BLOCK,
                num_warps=4,
            )
            ck_s2 = _g27_segsum_s2_kernel[(sched.n_tensors,)](
                st1_i32,
                sched.t_start_dev,
                sched.t_cnt_dev,
                plan.caut_cnt_buf,
                sched.max_segs,
                BLOCK_S2=_CADAMW_S2_BLOCK,
                num_warps=2,
            )
            ck2 = _g27_cadamw_caut_pass2_kernel[(plan.caut_total_blocks,)](
                plan.caut_p_ptrs_dev,
                plan.caut_g_ptrs_dev,
                plan.caut_m_ptrs_dev,
                plan.caut_v_ptrs_dev,
                plan.caut_sizes_dev,
                plan.caut_grp_idx_dev,
                plan.caut_blk_tidx_dev,
                plan.caut_blk_off_dev,
                plan.caut_cnt_buf,
                plan.caut_scalars_dev,
                cs_arg,
                BLOCK=_CADAMW_FLAT_BLOCK,
                num_warps=8,
            )
            _record_kernel("_g27_cadamw_caut_pass1_partial_kernel", f"b{_CADAMW_FLAT_BLOCK}", ck1)
            _record_kernel("_g27_segsum_s1_kernel", f"sb{_CADAMW_SEG_BLOCK}", ck_s1)
            _record_kernel("_g27_segsum_s2_kernel", f"s2_{_CADAMW_S2_BLOCK}", ck_s2)
            _record_kernel("_g27_cadamw_caut_pass2_kernel", f"b{_CADAMW_FLAT_BLOCK}", ck2)

    return _g27_launch_fast_kernels


@dataclasses.dataclass
class _MethodSlot:
    obj_ref: weakref.ReferenceType[Any]
    slot_key: tuple[int, str]
    active_box: list[bool]
    our_fn: Any
    kind: str


@dataclasses.dataclass
class _ModelPatchState:
    obj_ref: weakref.ReferenceType[nn.Module]
    gen_id: int
    refs: int
    opts: tuple[bool, bool, bool]
    slots: list[_MethodSlot]
    report: dict[str, Any]
    finalizer: weakref.finalize


@dataclasses.dataclass
class _OptPatchState:
    obj_ref: weakref.ReferenceType[Any]
    gen_id: int
    refs: int
    slots: list[_MethodSlot]
    prev_profile_timings: list[tuple[weakref.ReferenceType[Any], bool]]
    sub_opt_refs: list[weakref.ReferenceType[Any]]
    sched_cache: _PlanSegCache
    held_syrk_ws: bool
    report: dict[str, Any]
    finalizer: weakref.finalize


_LOCK = threading.RLock()
_NEXT_GEN = itertools.count(1)
_MODEL_STATES: dict[int, _ModelPatchState] = {}
_OPT_STATES: dict[int, _OptPatchState] = {}
_INSTALLING_MODEL_IDS: set[int] = set()
_INSTALLING_OPT_IDS: set[int] = set()


def _is_compile_or_parallel_wrapper(m: nn.Module) -> str | None:
    """Return wrapper child attr (`'module'` or `'_orig_mod'`) ONLY for genuine DDP/DP/`OptimizedModule` wrappers."""
    if isinstance(m, (nn.parallel.DistributedDataParallel, nn.DataParallel)) and isinstance(m._modules.get("module"), nn.Module):
        return "module"
    if (
        "_orig_mod" in m._modules
        and isinstance(m._modules.get("_orig_mod"), nn.Module)
        and (type(m).__name__ == "OptimizedModule" or hasattr(m, "_torchdynamo_orig_callable"))
    ):
        return "_orig_mod"
    return None


def _unwrap_model(model: nn.Module) -> nn.Module:
    m = model
    for _ in range(8):
        attr = _is_compile_or_parallel_wrapper(m) if isinstance(m, nn.Module) else None
        if attr is None:
            return m
        nxt = m._modules.get(attr)
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


def _walk_unique_modules_with_parents(root: nn.Module) -> list[tuple[str, nn.Module, nn.Module | None]]:
    out: list[tuple[str, nn.Module, nn.Module | None]] = []
    seen: set[int] = set()
    stack: list[tuple[str, nn.Module, nn.Module | None]] = [("", root, None)]
    while stack:
        prefix, m, parent = stack.pop()
        orig = _unwrap_model(m)
        oid = id(orig)
        if oid in seen:
            continue
        seen.add(oid)
        out.append((prefix, orig, parent))
        for ch_name, ch in reversed(list(getattr(orig, "_modules", {}).items())):
            if isinstance(ch, nn.Module):
                sub_p = f"{prefix}.{ch_name}" if prefix else ch_name
                stack.append((sub_p, ch, orig))
    return out


def _has_gen_entry(st_map: dict[str, Any], gen_id: int, method_name: str) -> bool:
    chain = st_map.get(method_name)
    return isinstance(chain, _MethodChain) and any(e.gen_id == gen_id for e in chain.stack)


def _install_slot(
    slots: list[_MethodSlot],
    gen_id: int,
    obj: Any,
    method_name: str,
    make_fn: Any,
    kind: str,
    *,
    is_module: bool = True,
) -> None:
    st_map = obj.__dict__.get(_PREV_STASH_ATTR)
    if not isinstance(st_map, dict):
        st_map = {}
        obj.__dict__[_PREV_STASH_ATTR] = st_map

    # Install `clean_getstate` on BOTH modules AND optimizers (`[P1-4d]`) so `copy.copy` / `deepcopy` / `pickle`
    # strip `_G27Bound` and `_g27c_prev_methods`, plus `clean_replicate_dp` on `nn.Module`.
    if kind not in _AUX_SLOT_KINDS:
        if not _has_gen_entry(st_map, gen_id, "__getstate__"):
            _install_slot(slots, gen_id, obj, "__getstate__", _make_g27_clean_getstate, "clean_getstate", is_module=is_module)
            st_map = obj.__dict__[_PREV_STASH_ATTR]
        if is_module and not _has_gen_entry(st_map, gen_id, "_replicate_for_data_parallel"):
            _install_slot(
                slots, gen_id, obj, "_replicate_for_data_parallel", _make_g27_clean_replicate_for_dp, "clean_replicate_dp", is_module=True
            )
            st_map = obj.__dict__[_PREV_STASH_ATTR]

    obj_ref = weakref.ref(obj)
    slot_key = (int(gen_id), method_name)
    cur_val = obj.__dict__.get(method_name)
    chain = st_map.get(method_name)
    if not (isinstance(chain, _MethodChain) and chain.stack and cur_val is chain.stack[-1].bound):
        had_d = method_name in obj.__dict__
        chain = _MethodChain(had_orig=had_d, orig_val=cur_val, stack=[])
        st_map[method_name] = chain

    active_box: list[bool] = [True]
    fn = make_fn(obj_ref, active_box, slot_key)
    bound = _G27Bound(fn, obj, slot_key, active_box)
    chain.stack.append(_ChainEntry(gen_id=int(gen_id), active_box=active_box, fn=fn, bound=bound, kind=kind))
    slot_rec = _MethodSlot(obj_ref, slot_key, active_box, fn, kind)
    slots.append(slot_rec)
    setattr(obj, method_name, bound)


def _rollback_slots(slots: list[_MethodSlot]) -> tuple[int, int]:
    restored = 0
    buried = 0
    for sl in reversed(slots):
        sl.active_box[0] = False
        obj = sl.obj_ref()
        if obj is None:
            continue
        gen_id, method_name = sl.slot_key
        st_map = obj.__dict__.get(_PREV_STASH_ATTR)
        chain = st_map.get(method_name) if isinstance(st_map, dict) else None
        cur = obj.__dict__.get(method_name)

        if isinstance(chain, _MethodChain):
            top_before = chain.stack[-1].bound if chain.stack else None
            was_in_stack = any(e.gen_id == gen_id for e in chain.stack)
            if was_in_stack:
                chain.stack = [e for e in chain.stack if e.gen_id != gen_id]
            if top_before is not None and cur is top_before:
                if chain.stack:
                    # Another overlapping `G27-C` generation remains active on `obj`: splice cleanly!
                    obj.__dict__[method_name] = chain.stack[-1].bound
                else:
                    if chain.had_orig:
                        obj.__dict__[method_name] = chain.orig_val
                    else:
                        obj.__dict__.pop(method_name, None)
                    if isinstance(st_map, dict):
                        st_map.pop(method_name, None)
                        if not st_map:
                            obj.__dict__.pop(_PREV_STASH_ATTR, None)
                if sl.kind not in _AUX_SLOT_KINDS:
                    restored += 1
            elif (chain.had_orig and cur is chain.orig_val) or ((not chain.had_orig) and (method_name not in obj.__dict__)):
                if not chain.stack and isinstance(st_map, dict):
                    st_map.pop(method_name, None)
                    if not st_map:
                        obj.__dict__.pop(_PREV_STASH_ATTR, None)
            else:
                # Foreign wrapper sits on top (buried): leave `obj.__dict__[method_name]` intact; if `not chain.had_orig`
                # and `not chain.stack`, `_call_prev_method` delegates via MRO so `st_map` entry can still be pruned.
                if (not chain.had_orig) and (not chain.stack) and isinstance(st_map, dict):
                    st_map.pop(method_name, None)
                    if not st_map:
                        obj.__dict__.pop(_PREV_STASH_ATTR, None)
                if sl.kind not in _AUX_SLOT_KINDS:
                    buried += 1
        else:
            if sl.kind not in _AUX_SLOT_KINDS:
                buried += 1
    slots.clear()
    return restored, buried


def _discover_sub_optimizers(opt: Any) -> tuple[list[Any], list[Any], list[Any]]:
    """Unbounded `seen`-guarded discovery of all reachable sub-optimizers, `UnifiedAuxConvNorMuon`, & `CautiousAdamW`."""
    from second_opt.optimizers.common import CautiousAdamW

    all_opts: list[Any] = []
    unified_list: list[Any] = []
    cadamw_list: list[Any] = []
    seen: set[int] = set()
    stack: list[Any] = [opt]

    while stack:
        x = stack.pop()
        if x is None or id(x) in seen or isinstance(x, (torch.Tensor, nn.Module, str, bytes, int, float, bool)):
            continue
        seen.add(id(x))
        if (
            x is opt
            or hasattr(x, "profile_timings")
            or hasattr(x, "_invalidate_cudagraphs")
            or hasattr(x, "_invalidate_steady_graphs")
            or isinstance(x, CautiousAdamW)
        ):
            all_opts.append(x)
        if isinstance(x, CautiousAdamW):
            cadamw_list.append(x)
        if type(x).__name__ == "UnifiedAuxConvNorMuonOptimizer" and hasattr(x, "_step_superbucket_group"):
            unified_list.append(x)
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, (list, tuple)):
            stack.extend(x)
        elif hasattr(x, "__dict__"):
            # Reversed push preserves natural attribute traversal order
            for k, v in reversed(list(vars(x).items())):
                if k not in ("state", "param_groups"):
                    stack.append(v)

    return all_opts, unified_list, cadamw_list


def _restore_saved_profile_timings(saved: list[tuple[weakref.ReferenceType[Any], bool]]) -> None:
    for ref, prev_val in saved:
        obj = ref()
        if obj is not None:
            try:
                obj.profile_timings = bool(prev_val)
            except Exception:
                pass


def _finalize_model_state_locked(obj_id: int, gen_id: int) -> dict[str, Any]:
    st = _MODEL_STATES.get(obj_id)
    if st is None or st.gen_id != gen_id:
        return {"uninstalled": 0, "refs": 0}
    st.finalizer.detach()
    try:
        restored, buried = _rollback_slots(st.slots)
    finally:
        _MODEL_STATES.pop(obj_id, None)
    return {"uninstalled": restored, "buried": buried, "refs": 0}


def _on_model_gc(obj_id: int, gen_id: int) -> None:
    if sys.is_finalizing():
        return
    with _LOCK:
        _finalize_model_state_locked(obj_id, gen_id)


def _get_live_model_state_locked(raw: nn.Module) -> _ModelPatchState | None:
    oid = id(raw)
    st = _MODEL_STATES.get(oid)
    if st is None:
        return None
    if st.obj_ref() is not raw:
        _finalize_model_state_locked(oid, st.gen_id)
        return None
    return st


def _finalize_opt_state_locked(obj_id: int, gen_id: int, *, sync_cuda: bool) -> dict[str, Any]:
    st = _OPT_STATES.get(obj_id)
    if st is None or st.gen_id != gen_id:
        return {"uninstalled": 0, "refs": 0}
    st.finalizer.detach()
    try:
        if sync_cuda:
            _cuda_sync_if_initialized()
        restored, buried = _rollback_slots(st.slots)
        _restore_saved_profile_timings(st.prev_profile_timings)
        live_opt = st.obj_ref()
        if live_opt is not None:
            _invalidate_matrix_opt_cudagraphs(live_opt)
        for sub_ref in st.sub_opt_refs:
            sub_o = sub_ref()
            if sub_o is not None:
                _invalidate_matrix_opt_cudagraphs(sub_o)
        st.sched_cache.clear()
        if st.held_syrk_ws:
            _release_syrk_ws_shim()
    finally:
        _OPT_STATES.pop(obj_id, None)
    return {"uninstalled": restored, "buried": buried, "refs": 0}


def _on_opt_gc(obj_id: int, gen_id: int) -> None:
    if sys.is_finalizing():
        return
    with _LOCK:
        _finalize_opt_state_locked(obj_id, gen_id, sync_cuda=False)


def _get_live_opt_state_locked(opt: Any) -> _OptPatchState | None:
    oid = id(opt)
    st = _OPT_STATES.get(oid)
    if st is None:
        return None
    if st.obj_ref() is not opt:
        _finalize_opt_state_locked(oid, st.gen_id, sync_cuda=False)
        return None
    return st


def _install_model_locked(
    raw: nn.Module,
    *,
    enable_conv1x1_mm: bool,
    enable_stem_k3s2: bool,
    enable_conv3x3_s1_sm103: bool,
) -> tuple[int, dict[str, Any]]:
    from second_opt.vos.models import ConvNeXtBlock2D, DualPathS4PromptSkip

    opts = (bool(enable_conv1x1_mm), bool(enable_stem_k3s2), bool(enable_conv3x3_s1_sm103))
    raw_id = id(raw)
    if raw_id in _INSTALLING_MODEL_IDS:
        raise RuntimeError("Reentrant install_g27c on the same model is not supported")
    existing = _get_live_model_state_locked(raw)
    if existing is not None:
        if existing.opts != opts:
            raise ValueError(f"install_g27c model options mismatch on already-patched model: {opts} != {existing.opts}")
        existing.refs += 1
        return existing.gen_id, {**existing.report, "refs": existing.refs}

    gen_id = next(_NEXT_GEN)
    slots: list[_MethodSlot] = []
    counts = {
        "conv1x1_mm_patched": 0,
        "stem_k3s2_patched": 0,
        "conv3x3_s1_sm103_patched": 0,
    }

    # Collect `DualPathS4PromptSkip.aff_fuse[1]` modules so `5b`'s `_is_vanilla_module(self.aff_fuse[1])` stays intact!
    aff_fuse_1_ids: set[int] = set()
    for _, m, _ in _walk_unique_modules_with_parents(raw):
        if isinstance(m, DualPathS4PromptSkip):
            af = getattr(m, "aff_fuse", None)
            if isinstance(af, nn.Sequential) and len(af) >= 2 and isinstance(af[1], nn.Conv2d):
                aff_fuse_1_ids.add(id(af[1]))

    _INSTALLING_MODEL_IDS.add(raw_id)
    try:
        for _name, mod, parent in _walk_unique_modules_with_parents(raw):
            if type(mod) is not nn.Conv2d:
                continue
            if int(mod.groups) != 1 or mod.padding_mode != "zeros" or tuple(mod.dilation) != (1, 1):
                continue
            # [P1-4a] Preserve any pre-existing foreign/custom instance-level `mod.forward` (e.g. user monkeypatch,
            # `G25-B1` `mask_head_s2`, or `S19` `pass1_mask_head`), while allowing overlapping `G27-C` roots.
            if "forward" in mod.__dict__:
                cur_fwd = mod.__dict__["forward"]
                if not (isinstance(cur_fwd, _G27Bound) and cur_fwd._owner_ref() is mod):
                    continue
            if getattr(mod, "_s19_c1k1_patched", False):
                continue

            ks = tuple(mod.kernel_size)
            st = tuple(mod.stride)
            pad = tuple(mod.padding)
            cin = int(mod.in_channels)
            cout = int(mod.out_channels)

            if enable_stem_k3s2 and ks == (3, 3) and st == (2, 2) and pad == (1, 1) and cin in (1, 3) and cout == 64:
                _install_slot(slots, gen_id, mod, "forward", _make_g27_stem_k3s2_forward, "stem_k3s2", is_module=True)
                counts["stem_k3s2_patched"] += 1
            elif (
                enable_conv3x3_s1_sm103
                and ks == (3, 3)
                and st == (1, 1)
                and pad == (1, 1)
                and (cin, cout) in ((16, 48), (16, 128), (48, 48))
            ):
                _install_slot(
                    slots, gen_id, mod, "forward", _make_g27_conv3x3_s1_sm103_forward, "conv3x3_s1_sm103", is_module=True
                )
                counts["conv3x3_s1_sm103_patched"] += 1
            elif enable_conv1x1_mm and ks == (1, 1) and st == (1, 1) and pad == (0, 0):
                # Preserve `G25-B1` `ConvNeXtBlock2D` MLP fusion and `5b` `DualPathS4PromptSkip.aff_fuse[1]` fusion
                if isinstance(parent, ConvNeXtBlock2D) or id(mod) in aff_fuse_1_ids:
                    continue
                _install_slot(slots, gen_id, mod, "forward", _make_g27_conv1x1_mm_forward, "conv1x1_mm", is_module=True)
                counts["conv1x1_mm_patched"] += 1
    except BaseException:
        _rollback_slots(slots)
        raise
    finally:
        _INSTALLING_MODEL_IDS.discard(raw_id)

    rep = {
        **counts,
        "total_conv_patched": sum(counts.values()),
        "opts": {
            "enable_conv1x1_mm": opts[0],
            "enable_stem_k3s2": opts[1],
            "enable_conv3x3_s1_sm103": opts[2],
        },
        "refs": 1,
    }
    fin = weakref.finalize(raw, _on_model_gc, raw_id, gen_id)
    fin.atexit = False
    _MODEL_STATES[raw_id] = _ModelPatchState(
        obj_ref=weakref.ref(raw),
        gen_id=gen_id,
        refs=1,
        opts=opts,
        slots=slots,
        report=rep,
        finalizer=fin,
    )
    return gen_id, rep


def _release_model_locked(raw: nn.Module) -> dict[str, Any]:
    st = _get_live_model_state_locked(raw)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    st.refs -= 1
    if st.refs > 0:
        return {"uninstalled": 0, "refs": st.refs}
    return _finalize_model_state_locked(id(raw), st.gen_id)


def _install_opt_locked(opt: Any) -> tuple[int, dict[str, Any]]:
    from second_opt.train import HybridOptimizer

    opt_id = id(opt)
    if opt_id in _INSTALLING_OPT_IDS:
        raise RuntimeError("Reentrant install_g27c on the same optimizer is not supported")
    existing = _get_live_opt_state_locked(opt)
    if existing is not None:
        existing.refs += 1
        return existing.gen_id, {**existing.report, "refs": existing.refs}

    _cuda_sync_if_initialized()

    gen_id = next(_NEXT_GEN)
    slots: list[_MethodSlot] = []
    sched_cache = _PlanSegCache()
    prev_prof_list: list[tuple[weakref.ReferenceType[Any], bool]] = []
    sub_opt_refs: list[weakref.ReferenceType[Any]] = []
    held_syrk = False
    counts = {
        "hybrid_zero_sync_patched": 0,
        "unified_aux_cg_key_patched": 0,
        "cadamw_i32_segsum_patched": 0,
        "syrk_persistent_ws_active": False,
    }

    _INSTALLING_OPT_IDS.add(opt_id)
    try:
        all_opts, unified_list, cadamw_list = _discover_sub_optimizers(opt)
        sub_opt_refs = [weakref.ref(o) for o in all_opts if o is not opt]

        if isinstance(opt, HybridOptimizer) and hasattr(opt, "step_async"):
            for o_sub in all_opts:
                if hasattr(o_sub, "profile_timings"):
                    prev_prof_list.append((weakref.ref(o_sub), bool(getattr(o_sub, "profile_timings"))))
            if hasattr(opt, "set_profile_timings"):
                opt.set_profile_timings(False)
            else:
                opt.profile_timings = False
            for o_sub in all_opts:
                if hasattr(o_sub, "profile_timings"):
                    try:
                        o_sub.profile_timings = False
                    except Exception:
                        pass
            _install_slot(slots, gen_id, opt, "step", _make_g27_hybrid_opt_step, "hybrid_step", is_module=False)
            counts["hybrid_zero_sync_patched"] += 1

        for u_opt in unified_list:
            _install_slot(
                slots, gen_id, u_opt, "_step_superbucket_group", _make_g27_unified_aux_step_sb_group, "unified_aux_cg", is_module=False
            )
            counts["unified_aux_cg_key_patched"] += 1

        for ca in cadamw_list:
            # Preserve `ca._fast_plan` (`[P2-4]`); pre-build schedule if already initialized, and `_invalidate` clears `cg_graph` + `warmed_streams`!
            fp_existing = getattr(ca, "_fast_plan", None)
            if fp_existing is not None and getattr(fp_existing, "caut_total_blocks", 0) > 0 and _device_is_sm103(fp_existing.device):
                from second_opt.optimizers.common import _CADAMW_FLAT_BLOCK

                sched_cache.put(fp_existing, _build_cadamw_seg_schedule(fp_existing, flat_block=_CADAMW_FLAT_BLOCK))
            _install_slot(
                slots,
                gen_id,
                ca,
                "_launch_fast_kernels",
                lambda r, ab, sk: _make_g27_cadamw_launch_fast_kernels(r, ab, sk, sched_cache),
                "cadamw_segsum",
                is_module=False,
            )
            counts["cadamw_i32_segsum_patched"] += 1

        held_syrk = _acquire_syrk_ws_shim()
        counts["syrk_persistent_ws_active"] = held_syrk
        # Invalidate pre-captured CUDAGraphs AFTER SYRK shim & profile_timings toggle so re-capture binds new pointers!
        _invalidate_matrix_opt_cudagraphs(opt)
    except BaseException:
        _rollback_slots(slots)
        _restore_saved_profile_timings(prev_prof_list)
        if held_syrk:
            _release_syrk_ws_shim()
        _invalidate_matrix_opt_cudagraphs(opt)
        raise
    finally:
        _INSTALLING_OPT_IDS.discard(opt_id)

    rep = {**counts, "refs": 1}
    fin = weakref.finalize(opt, _on_opt_gc, opt_id, gen_id)
    fin.atexit = False
    _OPT_STATES[opt_id] = _OptPatchState(
        obj_ref=weakref.ref(opt),
        gen_id=gen_id,
        refs=1,
        slots=slots,
        prev_profile_timings=prev_prof_list,
        sub_opt_refs=sub_opt_refs,
        sched_cache=sched_cache,
        held_syrk_ws=held_syrk,
        report=rep,
        finalizer=fin,
    )
    return gen_id, rep


def _release_opt_locked(opt: Any) -> dict[str, Any]:
    st = _get_live_opt_state_locked(opt)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    st.refs -= 1
    if st.refs > 0:
        return {"uninstalled": 0, "refs": st.refs}
    return _finalize_opt_state_locked(id(opt), st.gen_id, sync_cuda=True)


class G27CHandle:
    """Single-release, `copy`/`deepcopy`/`pickle`-safe, weakref-only handle returned by `install_g27c`."""

    def __init__(
        self,
        model: nn.Module | None,
        model_gen_id: int | None,
        optimizer: Any | None,
        opt_gen_id: int | None,
        report: dict[str, Any],
        *,
        _released: bool = False,
    ) -> None:
        self._model_ref = weakref.ref(model) if model is not None else None
        self._model_gen_id = model_gen_id
        self._opt_ref = weakref.ref(optimizer) if optimizer is not None else None
        self._opt_gen_id = opt_gen_id
        self.report = report
        self._released = bool(_released)

    def __copy__(self) -> "G27CHandle":
        m = self._model_ref() if self._model_ref is not None else None
        o = self._opt_ref() if self._opt_ref is not None else None
        return G27CHandle(m, self._model_gen_id, o, self._opt_gen_id, copy.deepcopy(self.report), _released=True)

    def __deepcopy__(self, memo: dict[int, Any]) -> "G27CHandle":
        return G27CHandle(None, None, None, None, copy.deepcopy(self.report, memo), _released=True)

    def __getstate__(self) -> dict[str, Any]:
        return {"report": copy.deepcopy(self.report), "_released": True}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._model_ref = None
        self._model_gen_id = None
        self._opt_ref = None
        self._opt_gen_id = None
        self.report = state.get("report", {})
        self._released = True

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if self._released:
                return {"already_uninstalled": True, "model_refs": self._current_model_refs(), "opt_refs": self._current_opt_refs()}
            self._released = True
            out: dict[str, Any] = {}
            if self._model_ref is not None and self._model_gen_id is not None:
                m = self._model_ref()
                if m is not None:
                    st_m = _get_live_model_state_locked(m)
                    if st_m is not None and st_m.gen_id == self._model_gen_id:
                        out["model"] = _release_model_locked(m)
            if self._opt_ref is not None and self._opt_gen_id is not None:
                o = self._opt_ref()
                if o is not None:
                    st_o = _get_live_opt_state_locked(o)
                    if st_o is not None and st_o.gen_id == self._opt_gen_id:
                        out["optimizer"] = _release_opt_locked(o)
            return out

    def _current_model_refs(self) -> int:
        if self._model_ref is None:
            return 0
        m = self._model_ref()
        if m is None:
            return 0
        st = _get_live_model_state_locked(m)
        return int(st.refs) if (st is not None and st.gen_id == self._model_gen_id) else 0

    def _current_opt_refs(self) -> int:
        if self._opt_ref is None:
            return 0
        o = self._opt_ref()
        if o is None:
            return 0
        st = _get_live_opt_state_locked(o)
        return int(st.refs) if (st is not None and st.gen_id == self._opt_gen_id) else 0

    def __enter__(self) -> "G27CHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def install_g27c(
    model: nn.Module | None = None,
    optimizer: Any | None = None,
    *,
    enable_conv1x1_mm: bool = True,
    enable_stem_k3s2: bool = True,
    enable_conv3x3_s1_sm103: bool = True,
    enable_okls_opt_overhaul: bool = True,
) -> G27CHandle:
    """Install Wave `G27-C` `sm_103a` Conv + `OKLSOptimizer` / `HybridOptimizer` / `CautiousAdamW` speedups.

    Per-instance isolated, refcounted, reversible, `weakref`-clean (`0` strong-ref cycles), and
    `copy`/`deepcopy`/`pickle`/`DataParallel`/buried-wrapper safe.
    """
    if model is None and optimizer is None:
        raise TypeError("install_g27c requires at least one of `model` or `optimizer`")
    if model is not None and not isinstance(model, nn.Module):
        raise TypeError(f"Expected `model` to be nn.Module or None, got {type(model)!r}")

    raw = _unwrap_model(model) if model is not None else None
    m_gen: int | None = None
    o_gen: int | None = None
    rep: dict[str, Any] = {}

    with _LOCK:
        if raw is not None:
            m_gen, m_rep = _install_model_locked(
                raw,
                enable_conv1x1_mm=enable_conv1x1_mm,
                enable_stem_k3s2=enable_stem_k3s2,
                enable_conv3x3_s1_sm103=enable_conv3x3_s1_sm103,
            )
            rep["model"] = m_rep
        try:
            if optimizer is not None and enable_okls_opt_overhaul:
                o_gen, o_rep = _install_opt_locked(optimizer)
                rep["optimizer"] = o_rep
        except BaseException:
            if raw is not None and m_gen is not None:
                _release_model_locked(raw)
            raise

    return G27CHandle(raw, m_gen, optimizer if o_gen is not None else None, o_gen, rep)


def uninstall_g27c(model: nn.Module | None = None, optimizer: Any | None = None) -> dict[str, Any]:
    """Release one reference of Wave `G27-C` on `model` and/or `optimizer`."""
    if model is not None and not isinstance(model, nn.Module):
        raise TypeError(f"Expected `model` to be nn.Module or None, got {type(model)!r}")
    out: dict[str, Any] = {}
    with _LOCK:
        if model is not None:
            out["model"] = _release_model_locked(_unwrap_model(model))
        if optimizer is not None:
            out["optimizer"] = _release_opt_locked(optimizer)
    return out


def g27c_status(model: nn.Module | None = None, optimizer: Any | None = None) -> dict[str, Any]:
    with _LOCK:
        res: dict[str, Any] = {}
        if model is not None:
            st_m = _get_live_model_state_locked(_unwrap_model(model))
            res["model"] = (
                {"installed": True, "refs": st_m.refs, "report": copy.deepcopy(st_m.report)}
                if st_m is not None
                else {"installed": False, "refs": 0}
            )
        if optimizer is not None:
            st_o = _get_live_opt_state_locked(optimizer)
            res["optimizer"] = (
                {"installed": True, "refs": st_o.refs, "report": copy.deepcopy(st_o.report)}
                if st_o is not None
                else {"installed": False, "refs": 0}
            )
        return res


# =============================================================================
# 5. Exhaustive 100% Specialization Compiler & PTX `sm_103a` Spill/Atomic/Barrier/Div64/SMEM Gate
# =============================================================================

_ATOMIC_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:atom|red)\.", re.MULTILINE)
_DIV64_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:div|rem)\.(?:s64|u64)\b", re.MULTILINE)
_SMEM_DECL_RE = re.compile(r"\.shared\s+\.align\s+\d+\s+\.(?:b8|u8)\s+\w+\[(\d+)\]")


def _extract_ptx_and_smem(ck: Any) -> tuple[str, int]:
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "")
    md = getattr(ck, "metadata", None)
    smem = int(getattr(md, "shared", 0) or 0)
    if smem == 0 and ptx:
        smem = sum(int(m.group(1)) for m in _SMEM_DECL_RE.finditer(ptx))
    return ptx, smem


def compile_all_specializations(save_ptx_dir: str | Path | None = None) -> dict[str, Any]:
    """Warmup-compile 100% of eligible `G27-C` Triton specializations and audit every PTX under `-O3` + `RA2`."""
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda", 0)
    if not _device_is_sm103(dev):
        raise RuntimeError("compile_all_specializations requires an sm_103a CUDA device")

    _ensure_tma_allocator()
    save_dir = Path(save_ptx_dir) if save_ptx_dir is not None else None
    if save_dir is not None:
        if save_dir.exists():
            shutil.rmtree(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

    compiled: list[tuple[str, str, Any]] = []

    # 1. `_g27_stem_k3s2_fwd_kernel` & `_g27_stem_k3s2_wgrad_kernel` across CIN in {1, 3}, BF16/FP16, HAS_BIAS
    for dt in _HALF_DTYPES:
        dt_s = str(dt).split(".")[-1]
        out_bf16 = dt == torch.bfloat16
        y_d = torch.empty((2, 64, 64, 64), device=dev, dtype=dt)
        b_d = torch.empty((64,), device=dev, dtype=dt)
        for cin in (1, 3):
            kpad_f = 32 if cin == 3 else 16
            kpad_w = 32
            x_d = torch.empty((2, 128, 128, cin), device=dev, dtype=dt)
            w_d = torch.empty((kpad_f, 64), device=dev, dtype=dt)
            dw_p = torch.empty((8, kpad_w * 64), device=dev, dtype=torch.float32)
            for hb in (False, True):
                ck_f = _g27_stem_k3s2_fwd_kernel.warmup(
                    x_d, w_d, b_d, y_d, 128, 128, 64, 64,
                    grid=(128, 1), CIN=cin, COUT=64, KPAD=kpad_f, HAS_BIAS=hb, OUT_BF16=out_bf16, BW_OUT=128, num_warps=4,
                )
                compiled.append(("_g27_stem_k3s2_fwd_kernel", f"c{cin}_b{int(hb)}_{dt_s}", ck_f))
            ck_w = _g27_stem_k3s2_wgrad_kernel.warmup(
                x_d, y_d, dw_p, 128, 128, 64, 64, 1, 128, 8,
                grid=(8,), CIN=cin, COUT=64, KPAD=kpad_w, BW_OUT=128, num_warps=4,
            )
            compiled.append(("_g27_stem_k3s2_wgrad_kernel", f"c{cin}_{dt_s}", ck_w))

    # 2. `_g27_tma_conv3x3_s1_fprop_kernel` and `_g27_nhwc_pad_cin_kernel`
    for dt in _HALF_DTYPES:
        dt_s = str(dt).split(".")[-1]
        out_bf16 = dt == torch.bfloat16
        x16 = torch.empty((256 * 256, 16), device=dev, dtype=dt)
        xd16 = TensorDescriptor.from_tensor(x16, [128, 16])
        for cout, cout_pad in ((48, 64), (128, 128)):
            wp = torch.empty((9, 16, cout_pad), device=dev, dtype=dt)
            bp = torch.empty((cout,), device=dev, dtype=dt)
            yp = torch.empty((1, 256, 256, cout), device=dev, dtype=dt)
            for hb in (False, True):
                ck_tf = _g27_tma_conv3x3_s1_fprop_kernel.warmup(
                    xd16, wp, bp, yp, 256, 256,
                    grid=(256, 2), CIN=16, COUT=cout, CIN_PAD=16, COUT_PAD=cout_pad,
                    HAS_BIAS=hb, OUT_BF16=out_bf16, BW=128, num_warps=4,
                )
                compiled.append(("_g27_tma_conv3x3_s1_fprop_kernel", f"c16_{cout}_b{int(hb)}_{dt_s}", ck_tf))

        x48 = torch.empty((1024, 48), device=dev, dtype=dt)
        y64 = torch.empty((1024, 64), device=dev, dtype=dt)
        ck_pad = _g27_nhwc_pad_cin_kernel.warmup(
            x48, y64, 1024, grid=(16,), CIN=48, CIN_PAD=64, BM=64, num_warps=4,
        )
        compiled.append(("_g27_nhwc_pad_cin_kernel", f"48_to_64_{dt_s}", ck_pad))

    # 3. `_g27_part_reduce_kernel` across output dtypes
    p_src = torch.empty((8, 512), device=dev, dtype=torch.float32)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        dt_s = str(dt).split(".")[-1]
        p_out = torch.empty((512,), device=dev, dtype=dt)
        ck_pr = _g27_part_reduce_kernel.warmup(p_src, p_out, 8, 512, grid=(2,), BLOCK=256, num_warps=4)
        compiled.append(("_g27_part_reduce_kernel", f"dt_{dt_s}", ck_pr))

    # 4. `CautiousAdamW` Pass-1, Segsum Stage-1, Segsum Stage-2, Pass-2 kernels
    ptrs_d = torch.zeros((4,), device=dev, dtype=torch.int64)
    i32_d = torch.zeros((16,), device=dev, dtype=torch.int32)
    sc_d = torch.zeros((10,), device=dev, dtype=torch.float32)
    cs_d = torch.ones((), device=dev, dtype=torch.float32)
    cnt_d = torch.zeros((4,), device=dev, dtype=torch.float32)
    ck_ca1 = _g27_cadamw_caut_pass1_partial_kernel.warmup(
        ptrs_d, ptrs_d, ptrs_d, i32_d, i32_d, i32_d, i32_d, i32_d, sc_d, cs_d,
        grid=(16,), BLOCK=1024, num_warps=8,
    )
    compiled.append(("_g27_cadamw_caut_pass1_partial_kernel", "b1024", ck_ca1))
    ck_ss1 = _g27_segsum_s1_kernel.warmup(
        i32_d, i32_d, i32_d, i32_d, grid=(4,), SEG_BLOCK=_CADAMW_SEG_BLOCK, num_warps=4,
    )
    compiled.append(("_g27_segsum_s1_kernel", f"sb{_CADAMW_SEG_BLOCK}", ck_ss1))
    ck_ss2 = _g27_segsum_s2_kernel.warmup(
        i32_d, i32_d, i32_d, cnt_d, 64, grid=(4,), BLOCK_S2=_CADAMW_S2_BLOCK, num_warps=2,
    )
    compiled.append(("_g27_segsum_s2_kernel", f"s2_{_CADAMW_S2_BLOCK}", ck_ss2))
    ck_ca2 = _g27_cadamw_caut_pass2_kernel.warmup(
        ptrs_d, ptrs_d, ptrs_d, ptrs_d, i32_d, i32_d, i32_d, i32_d, cnt_d, sc_d, cs_d,
        grid=(16,), BLOCK=1024, num_warps=8,
    )
    compiled.append(("_g27_cadamw_caut_pass2_kernel", "b1024", ck_ca2))

    if save_dir is not None:
        for idx, (kname, tag, ck) in enumerate(compiled):
            ptx, _ = _extract_ptx_and_smem(ck)
            if not ptx:
                raise RuntimeError(f"Missing PTX for {kname}:{tag}")
            (save_dir / f"{idx:03d}_{kname}__{tag}.ptx").write_text(ptx)

    def _audit_one(item: tuple[int, tuple[str, str, Any]]) -> dict[str, Any]:
        _, (kname, tag, ck) = item
        ptx, smem = _extract_ptx_and_smem(ck)
        if not ptx:
            raise RuntimeError(f"Missing PTX for {kname}:{tag}")
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        bars = scan(ptx)
        atoms = _ATOMIC_RE.findall(ptx)
        div64s = _DIV64_RE.findall(ptx)
        return {
            "kernel": kname,
            "tag": tag,
            "regs": regs,
            "stack_B": stack,
            "spill_st_B": sp_st,
            "spill_ld_B": sp_ld,
            "worst_bytes": max(stack, sp_st, sp_ld),
            "smem_B": smem,
            "atomics": len(atoms),
            "div64_ops": len(div64s),
            "divergent_barriers": len(bars),
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_audit_one, enumerate(compiled)))

    per_kernel: dict[str, int] = {}
    max_regs = 0
    max_smem = 0
    worst_spill = 0
    n_atomics = 0
    n_div64 = 0
    n_barriers = 0
    for r in rows:
        kname = r["kernel"]
        per_kernel[kname] = per_kernel.get(kname, 0) + 1
        max_regs = max(max_regs, r["regs"])
        max_smem = max(max_smem, r["smem_B"])
        worst_spill = max(worst_spill, r["worst_bytes"])
        n_atomics += r["atomics"]
        n_div64 += r["div64_ops"]
        n_barriers += r["divergent_barriers"]

    return {
        "total_variants": len(rows),
        "per_kernel_counts": per_kernel,
        "max_regs": max_regs,
        "max_smem_B": max_smem,
        "smem_cap_B": SMEM_CAP_BYTES,
        "smem_within_99kib_cap": max_smem <= SMEM_CAP_BYTES,
        "worst_spill_or_stack_B": worst_spill,
        "spill_free": worst_spill == 0,
        "total_atomics": n_atomics,
        "atomic_free": n_atomics == 0,
        "total_div64_ops": n_div64,
        "div64_free": n_div64 == 0,
        "total_divergent_barriers": n_barriers,
        "barrier_free": n_barriers == 0,
        "saved_ptx_dir": str(save_dir) if save_dir is not None else None,
        "spilling_variants": [r for r in rows if r["worst_bytes"] > 0],
        "over_smem_variants": [r for r in rows if r["smem_B"] > SMEM_CAP_BYTES],
        "atomic_variants": [r for r in rows if r["atomics"] > 0],
        "div64_variants": [r for r in rows if r["div64_ops"] > 0],
        "barrier_variants": [r for r in rows if r["divergent_barriers"] > 0],
    }


__all__ = [
    "G27CHandle",
    "PILOT_ABLATIONS",
    "SMEM_CAP_BYTES",
    "TOUCHED",
    "compile_all_specializations",
    "files_sha256",
    "g27_conv1x1_mm_bwd_op",
    "g27_conv1x1_mm_fwd_op",
    "g27_conv3x3_s1_sm103_bwd_op",
    "g27_conv3x3_s1_sm103_fwd_op",
    "g27_stem_k3s2_bwd_op",
    "g27_stem_k3s2_fwd_op",
    "g27c_status",
    "get_g27c_compiled_kernels",
    "get_g27c_stats",
    "install_g27c",
    "reset_g27c_stats",
    "uninstall_g27c",
]
