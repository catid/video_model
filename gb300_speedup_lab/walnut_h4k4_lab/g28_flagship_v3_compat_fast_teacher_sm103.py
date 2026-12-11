"""Wave `G28-A1` (`sm_103a` GB300): Walnut `Flagship v3` Compatibility Drop-In + `G28FastFlagshipV3Teacher`.

Closes all 4 upstream `Flagship v3` / PyTorch 2.15 bugs (`U-FV3-1..4`) via strictly reversible,
refcounted shims (`0` edits to `walnut_fv3_src/` or `b300_400m_scratch/`), reconciles all 6
`G25..G27` x `Flagship v3` compatibility seams (`Seam A1..A6`), and ships `G28FastFlagshipV3Teacher`
for `512:16` & `1024:16` frozen-teacher online Self-KD:

1. **`U-FV3-1..4` Reversible Upstream Shims (`install_g28a_flagship_v3_compat`):**
   - `U-FV3-1`: `VOSHybridBlock._get_block_causal_mask` `AsymKV` key length `R + HW + (T - 1) * khw`
     for all `T >= 1` (fixing `[1, 1, R + T*HW, R + T*khw]` mismatch on `128M` causal `AsymKV`, plus
     odd-sized spatial ceil-pooled `L_kv` reconciliation at `FlashAttention3D._forward_from_qkv`).
   - `U-FV3-2` & `U-FV3-3`: `DecoderIterCorr2Pass` & `SelfBootstrappedMultiFrameBank`
     `set_mem_corrupt_prob` (`0` `KeyError` after `mem_corrupt_prob=0.0` init, preserved initial
     `prob == 0.0` `causal_best=False` leave-one-out routing, `0` eager CUDA host syncs via `id(buf)` +
     `_version` tracking, `1` compiled graph with `0` Dynamo recompiles across `0.0 -> 0.35 -> 0.0`,
     and `0` eager or compiled RNG consumption when `prob == 0.0`).
   - `U-FV3-4`: `second_opt.vos.gdn2` (`_gdn2_core_fwd_impl` & `_gdn2_core_w6_fwd_impl`) PyTorch 2.15
     custom-op output non-aliasing shim when `has_init=True` and `R == 0` (`eff_init` fresh storage,
     supporting both positional and keyword `init_state`).

2. **`Seam A1..A6` `sm_103a` Kernel Fusions & Stack Bridges (`0/0/0 B` spills, `0` atomics, `0` `div64`):**
   - `Seam A1`: Single-pass `sm_103a` Triton `g28a_v_rmsnorm` (`gb300_g28a::v_rmsnorm_fwd` /
     `gb300_g28a::v_rmsnorm_bwd`) parameter-free per-head V-RMSNorm wired order-independently across
     native `_apply_v_rmsnorm`, `FusedPrepFlashAttention3D`, `AsymKVFlashAttention3D`,
     `FusedAsymKVFlashAttention3D`, `S15`, and `G26-A` (`0` omissions, `0` double-normalization on
     `B * n_heads > 65535` fallback, normalized strictly before `v0_resid`), plus strictly opt-in
     `fp8_sdpa_eval=True` frozen-teacher FP8-SDPA dispatch.
   - `Seam A2` & `Seam A3`: `VideoGroupedMoE` `G26-C` router GEMM unlock on `walnut_fv3_src`
     (supporting training, `.eval()` with or without autograd, and `return_aux=True` `z_loss` in
     `.eval()` / `no_grad()`, while honoring `use_fused_router`) + `stabilize_v2` `1 / scale_g` +
     single-pass `sm_103a` Triton `g28a_yg_softcap` (`gb300_g28a::yg_softcap_fwd` /
     `gb300_g28a::yg_softcap_bwd`) + 7-tuple `_internal_fresh_route_token` stamping.
   - `Seam A4`: Order-independent `G25-B1` `DecoderIterCorr2Pass` chunked-BMM fastpath with
     `_corrupt_ic2_pass1_probs` restored on `t >= 1` training frames.
   - `Seam A5`: Reversible `alf_and_query_mask_dropin.build_walnut_h4k4_gen20d_criterion(device)` shim
     preserving locked R6* `VOSLoss(v2)` (`build_walnut_vos_criterion`) and routing to
     `second_opt.vos.loss_kernels_q4_gen20d.VOSLossQ4Gen20D` on `walnut_fv3_src`.
   - `Seam A6`: Zero-`__dict__`-conflict `G27-A` `SwiGLUMLP` `_nvfp4_enabled and _nvfp4_active` honor +
     order-independent `G27-C` / `Flagship v3` `CautiousAdamW` `0`-atomic `2-int32`
     `[aligned_cnt, nz_blk_cnt]` segmented reduction supporting both rank-2 matrices and expanded
     packed 3-D `RoutedExperts` slices (`plan.caut_slice_counts`) bit-for-bit (`torch.equal == True`).

3. **`G28FastFlagshipV3Teacher` (`512:16` & `1024:16` Frozen `Flagship v3` Teacher Fastpath):**
   - Full `SelfKDTeacherHandle` drop-in (`cfg`, `meta`, `attach_student_hook`, `capture_student_feat`,
     `forward_teacher`, `retire`, `close`) with weakref-only hook closures, non-sharing `__deepcopy__`,
     `pickle` support, and transactional caller-model restoration on `close()`.
   - Teacher-owned static `(w_fp8, w_scale_e8m0)` MXFP8 weight cache, teacher-wide `(param + buffer)`
     dependency signature invalidating `HyenaND3D._eval_filter_cache` / `RoutedExperts` shadows /
     `_mxfp8_cache` / stream-local `CUDAGraph`s on in-place EMA `copy_()` / `load_state_dict()` /
     buffer rebinding / `_apply()`, and strict student RNG / `gmoe_aux` TLS isolation.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import contextlib
import copy
import dataclasses
import enum
import gc
import hashlib
import inspect
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import threading
import types
from typing import Any, Callable, Iterator
import weakref

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


NS = "gb300_g28a"
SMEM_CAP_BYTES = 99 * 1024  # 101,376 B strict sm_103a single-CTA non-dynamic SMEM ceiling
_HALF_DTYPES = (torch.bfloat16, torch.float16)
_REAL_FLOAT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_MAX_I32_ROWS = (1 << 31) - 1
_MAX_CAUSAL_CACHE_BYTES = 64 * 1024 * 1024  # 64 MiB cap so 1.3 GiB 1024:16 dense masks are not pinned forever

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.bfloat16: 0,
    torch.float16: 1,
    torch.float32: 2,
    torch.float64: 3,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

TOUCHED: tuple[str, ...] = (
    "gb300_speedup_lab/walnut_h4k4_lab/g28_flagship_v3_compat_fast_teacher_sm103.py",
    "gb300_speedup_lab/walnut_h4k4_lab/tests/test_g28_flagship_v3_compat_fast_teacher_sm103.py",
)

_LOCK = threading.RLock()
_NEXT_GEN = itertools.count(1)
_TLS = threading.local()

_STATS_LOCK = threading.Lock()
_G28A_STATS: dict[str, int] = {
    "v_rmsnorm_triton_fwd": 0,
    "v_rmsnorm_triton_bwd": 0,
    "v_rmsnorm_fallback_fwd": 0,
    "v_rmsnorm_fallback_bwd": 0,
    "yg_softcap_triton_fwd": 0,
    "yg_softcap_triton_bwd": 0,
    "yg_softcap_fallback_fwd": 0,
    "yg_softcap_fallback_bwd": 0,
    "gmoe_train_fast": 0,
    "gmoe_infer_fast": 0,
    "gmoe_router_gemm_fused": 0,
    "gmoe_fallback": 0,
    "fa3d_s15_vnorm_pre": 0,
    "fa3d_eval_fp8_sdpa": 0,
    "fa3d_asym_mask_reconciled": 0,
    "iter_corr_corrupt_applied": 0,
    "cadamw_nz2_launches": 0,
    "gdn2_eff_init_cloned": 0,
    "static_mxfp8_hits": 0,
    "static_mxfp8_misses": 0,
    "static_mxfp8_packed2_hits": 0,
    "static_mxfp8_packed2_misses": 0,
    "teacher_forwards": 0,
    "teacher_cudagraph_captures": 0,
    "teacher_cudagraph_replays": 0,
}

_COMPILED_KERNELS_LOCK = threading.Lock()
_G28A_COMPILED_KERNELS: dict[tuple[str, str], Any] = {}


def _stat(name: str, delta: int = 1) -> None:
    if torch.compiler.is_compiling():
        return
    with _STATS_LOCK:
        _G28A_STATS[name] = _G28A_STATS.get(name, 0) + int(delta)


def get_g28a_stats() -> dict[str, int]:
    with _STATS_LOCK:
        return dict(_G28A_STATS)


def reset_g28a_stats() -> None:
    with _STATS_LOCK:
        for k in list(_G28A_STATS):
            _G28A_STATS[k] = 0


def _is_cuda_stream_capturing(dev: torch.device | None = None) -> bool:
    if not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return False
    if dev is not None:
        if dev.type != "cuda":
            return False
        if dev.index is not None and int(dev.index) != int(torch.cuda.current_device()):
            with torch.cuda.device(dev):
                return bool(torch.cuda.is_current_stream_capturing())
    return bool(torch.cuda.is_current_stream_capturing())


def _record_kernel(kname: str, tag: str, ck: Any) -> None:
    if ck is None or not hasattr(ck, "asm"):
        return
    if _is_cuda_stream_capturing():
        return
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "") if isinstance(asm, dict) else ""
    key_tag = f"{tag}__{hashlib.sha256(ptx.encode('utf-8')).hexdigest()[:16]}" if ptx else tag
    with _COMPILED_KERNELS_LOCK:
        _G28A_COMPILED_KERNELS[(kname, key_tag)] = ck


def get_g28a_compiled_kernels() -> dict[tuple[str, str], Any]:
    with _COMPILED_KERNELS_LOCK:
        return dict(_G28A_COMPILED_KERNELS)


def files_sha256(repo_root: str | Path | None = None) -> dict[str, str]:
    root = Path(repo_root) if repo_root is not None else Path(__file__).resolve().parents[2]
    out: dict[str, str] = {}
    for rel in TOUCHED:
        p = root / rel
        if p.is_file():
            out[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def _canonical_device_index(dev: torch.device) -> int | None:
    if dev.type == "cuda":
        if dev.index is not None:
            return int(dev.index)
        if torch.cuda.is_available():
            return int(torch.cuda.current_device())
        return 0
    return dev.index


def _device_is_sm103(dev: torch.device) -> bool:
    if not _HAS_TRITON or dev.type != "cuda" or not torch.cuda.is_available():
        return False
    idx = _canonical_device_index(dev)
    if idx is None or idx < 0 or idx >= torch.cuda.device_count():
        return False
    return torch.cuda.get_device_capability(idx) == (10, 3)


def _num_sms(dev: torch.device) -> int:
    if dev.type != "cuda" or not torch.cuda.is_available():
        return 152
    idx = _canonical_device_index(dev)
    if idx is None or idx < 0 or idx >= torch.cuda.device_count():
        return 152
    return int(torch.cuda.get_device_properties(idx).multi_processor_count)


def _is_fake_or_meta(t: torch.Tensor) -> bool:
    return bool(t.is_meta or isinstance(t, torch._subclasses.FakeTensor))


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (int(n) - 1).bit_length()


def _cuda_sync_if_initialized() -> None:
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        if not torch.cuda.is_current_stream_capturing():
            torch.cuda.synchronize()


def _has_any_module_hooks(mod: nn.Module | None) -> bool:
    if mod is None:
        return False
    return bool(
        mod._forward_hooks
        or mod._forward_pre_hooks
        or mod._backward_hooks
        or mod._backward_pre_hooks
    )


def _callable_accepts_kwarg(fn: Any, kw: str) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return kw in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())


# =============================================================================
# 1. `sm_103a` 0-Spill / 0-Atomic / 0-`div64` Triton Kernels & Custom Ops
# =============================================================================

_V_RMSNORM_BLOCKS: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
_YG_SOFTCAP_BLOCKS: tuple[int, ...] = (32, 64, 128, 256, 512, 1024)


def _select_v_block_d(d: int) -> int:
    return max(16, _next_pow2(d))


def _select_yg_block_dg(dg: int) -> int:
    return max(32, _next_pow2(dg))


def _clean_special_tensor(x: torch.Tensor) -> torch.Tensor:
    """Materialize `ZeroTensor`, `_neg_view`, `conj`, or negative-stride views while preserving autograd."""
    if bool(getattr(x, "_is_zerotensor", lambda: False)()):
        z = torch.zeros(tuple(int(s) for s in x.shape), device=x.device, dtype=x.dtype)
        return (z + x) if (torch.is_grad_enabled() and x.requires_grad) else z
    if x.is_neg():
        x = x.resolve_neg()
    if x.is_conj():
        x = x.resolve_conj()
    if not _is_fake_or_meta(x) and any(int(st) < 0 for st in x.stride()):
        x = x.clone(memory_format=torch.contiguous_format)
    return x


def _clone_contiguous(x: torch.Tensor, *, dtype: torch.dtype | None = None) -> torch.Tensor:
    """Return a fresh dense tensor whose strides match FakeTensor `torch.empty(x.shape)` (even for `shape[0] == 1` slices)."""
    x = _clean_special_tensor(x)
    dt = x.dtype if dtype is None else dtype
    if x.dtype != dt:
        return x.to(dtype=dt).clone(memory_format=torch.contiguous_format)
    return x.clone(memory_format=torch.contiguous_format)


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["stride_vr", "stride_yr", "n_rows", "d_val"])
    def _g28_v_rmsnorm_fwd_kernel(
        V_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_vr,
        stride_yr,
        n_rows,
        d_val,
        inv_d,
        eps,
        BLOCK_D: tl.constexpr,
        SAVE_RSTD: tl.constexpr,
        OUT_CODE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """1D 64-bit persistent row-major parameter-free RMSNorm (`grid.y == 1 <= 65535`, 0 atomics, 0 div64, 0 spills)."""
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        n_rows64 = tl.full((), n_rows, tl.int64)
        d_i32 = tl.full((), d_val, tl.int32)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d_i32
        sr_v = tl.full((), stride_vr, tl.int64)
        sr_y = tl.full((), stride_yr, tl.int64)

        while row < n_rows64:
            vf = tl.load(V_ptr + row * sr_v + cols, mask=mask, other=0.0).to(tl.float32)
            ms = tl.sum(vf * vf, axis=0) * inv_d
            rstd = tl.rsqrt(ms + eps)
            if SAVE_RSTD:
                tl.store(Rstd_ptr + row, rstd)
            yf = vf * rstd
            if OUT_CODE == 0:
                y_out = yf.to(tl.bfloat16)
            elif OUT_CODE == 1:
                y_out = yf.to(tl.float16)
            else:
                y_out = yf
            tl.store(Y_ptr + row * sr_y + cols, y_out, mask=mask)
            row += step

    @triton.jit(do_not_specialize=["stride_dyr", "stride_vr", "stride_dvr", "n_rows", "d_val"])
    def _g28_v_rmsnorm_bwd_kernel(
        DY_ptr,
        V_ptr,
        Rstd_ptr,
        DV_ptr,
        stride_dyr,
        stride_vr,
        stride_dvr,
        n_rows,
        d_val,
        inv_d,
        BLOCK_D: tl.constexpr,
        OUT_CODE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """1D 64-bit persistent parameter-free RMSNorm backward matching `(vf * rsqrt(mean(vf^2) + eps)).to(v.dtype)`."""
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        n_rows64 = tl.full((), n_rows, tl.int64)
        d_i32 = tl.full((), d_val, tl.int32)
        cols = tl.arange(0, BLOCK_D)
        mask = cols < d_i32
        sr_dy = tl.full((), stride_dyr, tl.int64)
        sr_v = tl.full((), stride_vr, tl.int64)
        sr_dv = tl.full((), stride_dvr, tl.int64)

        while row < n_rows64:
            dyf = tl.load(DY_ptr + row * sr_dy + cols, mask=mask, other=0.0).to(tl.float32)
            vf = tl.load(V_ptr + row * sr_v + cols, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd_ptr + row)
            y_hat = vf * rstd
            c_dot = tl.sum(dyf * y_hat, axis=0) * inv_d
            dvf = rstd * (dyf - y_hat * c_dot)
            if OUT_CODE == 0:
                dv_out = dvf.to(tl.bfloat16)
            elif OUT_CODE == 1:
                dv_out = dvf.to(tl.float16)
            else:
                dv_out = dvf
            tl.store(DV_ptr + row * sr_dv + cols, dv_out, mask=mask)
            row += step

    @triton.jit(do_not_specialize=["stride_xr", "stride_yr", "n_rows", "dg_val"])
    def _g28_yg_softcap_fwd_kernel(
        X_ptr,
        Y_ptr,
        Scale_ptr,
        stride_xr,
        stride_yr,
        n_rows,
        dg_val,
        inv_dg_c2,
        BLOCK_DG: tl.constexpr,
        SAVE_SCALE: tl.constexpr,
        OUT_CODE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """1D 64-bit persistent `yg = yg_g * rsqrt(1 + mean(yg_g.float()^2) / c^2).to(yg.dtype)` (`layers.py:978-986`)."""
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        n_rows64 = tl.full((), n_rows, tl.int64)
        dg_i32 = tl.full((), dg_val, tl.int32)
        cols = tl.arange(0, BLOCK_DG)
        mask = cols < dg_i32
        sr_x = tl.full((), stride_xr, tl.int64)
        sr_y = tl.full((), stride_yr, tl.int64)

        while row < n_rows64:
            x_raw = tl.load(X_ptr + row * sr_x + cols, mask=mask, other=0.0)
            xf = x_raw.to(tl.float32)
            s_f = tl.rsqrt(1.0 + tl.sum(xf * xf, axis=0) * inv_dg_c2)
            if SAVE_SCALE:
                tl.store(Scale_ptr + row, s_f)
            if OUT_CODE == 0:
                s_dt = s_f.to(tl.bfloat16).to(tl.float32)
                y_out = (xf * s_dt).to(tl.bfloat16)
            elif OUT_CODE == 1:
                s_dt = s_f.to(tl.float16).to(tl.float32)
                y_out = (xf * s_dt).to(tl.float16)
            else:
                y_out = xf * s_f
            tl.store(Y_ptr + row * sr_y + cols, y_out, mask=mask)
            row += step

    @triton.jit(do_not_specialize=["stride_dyr", "stride_xr", "stride_dxr", "n_rows", "dg_val"])
    def _g28_yg_softcap_bwd_kernel(
        DY_ptr,
        X_ptr,
        Scale_ptr,
        DX_ptr,
        stride_dyr,
        stride_xr,
        stride_dxr,
        n_rows,
        dg_val,
        inv_c2,
        inv_dg_c2,
        BLOCK_DG: tl.constexpr,
        OUT_CODE: tl.constexpr,  # 0=bf16, 1=fp16, 2=fp32
    ):
        """1D 64-bit persistent `yg_softcap` backward matching `yg_g * rsqrt(1 + mean(yg_g.float()^2) / c^2).to(yg.dtype)`."""
        row = tl.program_id(0).to(tl.int64)
        step = tl.num_programs(0).to(tl.int64)
        n_rows64 = tl.full((), n_rows, tl.int64)
        dg_i32 = tl.full((), dg_val, tl.int32)
        dg_f = dg_i32.to(tl.float32)
        cols = tl.arange(0, BLOCK_DG)
        mask = cols < dg_i32
        sr_dy = tl.full((), stride_dyr, tl.int64)
        sr_x = tl.full((), stride_xr, tl.int64)
        sr_dx = tl.full((), stride_dxr, tl.int64)

        while row < n_rows64:
            dyf = tl.load(DY_ptr + row * sr_dy + cols, mask=mask, other=0.0).to(tl.float32)
            xf = tl.load(X_ptr + row * sr_x + cols, mask=mask, other=0.0).to(tl.float32)
            s_f = tl.load(Scale_ptr + row)
            if OUT_CODE == 0:
                s3_coef = s_f * s_f * s_f * inv_dg_c2
                s_dt = s_f.to(tl.bfloat16).to(tl.float32)
                prod_bf = (dyf * xf).to(tl.bfloat16).to(tl.float32)
                ds_f = tl.sum(prod_bf, axis=0).to(tl.bfloat16).to(tl.float32)
                dx1 = (dyf * s_dt).to(tl.bfloat16)
                dx2 = (-ds_f * s3_coef * xf).to(tl.bfloat16)
                dx_out = (dx1.to(tl.float32) + dx2.to(tl.float32)).to(tl.bfloat16)
            elif OUT_CODE == 1:
                s3_coef = s_f * s_f * s_f * inv_dg_c2
                s_dt = s_f.to(tl.float16).to(tl.float32)
                prod_h = (dyf * xf).to(tl.float16).to(tl.float32)
                ds_f = tl.sum(prod_h, axis=0).to(tl.float16).to(tl.float32)
                dx1 = (dyf * s_dt).to(tl.float16)
                dx2 = (-ds_f * s3_coef * xf).to(tl.float16)
                dx_out = (dx1.to(tl.float32) + dx2.to(tl.float32)).to(tl.float16)
            else:
                ds_f = tl.sum(dyf * xf, axis=0)
                d_sq = ((-0.5 * ds_f * (s_f * s_f * s_f)) * inv_c2) / dg_f
                dx_out = dyf * s_f + (2.0 * xf) * d_sq
            tl.store(DX_ptr + row * sr_dx + cols, dx_out, mask=mask)
            row += step

    @triton.jit
    def _g28_cadamw_caut_pass1_nz_kernel(
        G_ptrs_ptr,
        M_ptrs_ptr,
        V_ptrs_ptr,
        Sizes_ptr,
        Grp_idx_ptr,
        Blk_tidx_ptr,
        Blk_off_ptr,
        Part2_i32_ptr,  # (2 * total_blocks,) int32 interleaved [aligned_cnt, has_nz_g_blk]
        Grp_scalars_ptr,
        Clip_scale_ptr,
        BLOCK: tl.constexpr,
    ):
        """0-atomic Pass-1 CautiousAdamW updating `(m, v)` and writing per-block `(aligned_cnt, has_nz_g)` `int32`."""
        pid = tl.program_id(0).to(tl.int64)
        tidx = tl.load(Blk_tidx_ptr + pid).to(tl.int64)
        off0 = tl.load(Blk_off_ptr + pid).to(tl.int64)
        n = tl.load(Sizes_ptr + tidx).to(tl.int64)
        g_idx = tl.load(Grp_idx_ptr + tidx).to(tl.int64)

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

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)

        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * (g * g)
        tl.store(m_ptr + offs, m_new, mask=mask)
        tl.store(v_ptr + offs, v_new, mask=mask)

        u = (m_new * inv_bc1) / (tl.sqrt(v_new * inv_bc2) + eps)
        aligned_i32 = tl.sum(tl.where(mask & ((u * g) > 0.0), 1, 0), axis=0).to(tl.int32)
        has_nz_i32 = tl.where(tl.sum(tl.where(mask & (g != 0.0), 1, 0), axis=0) > 0, 1, 0).to(tl.int32)
        tl.store(Part2_i32_ptr + 2 * pid, aligned_i32)
        tl.store(Part2_i32_ptr + 2 * pid + 1, has_nz_i32)

    @triton.jit
    def _g28_segsum2_s1_kernel(
        Part2_i32_ptr,
        Seg_start_ptr,
        Seg_end_ptr,
        St1_2_i32_ptr,
        SEG_BLOCK: tl.constexpr,
    ):
        """Stage-1 0-atomic segmented sum over interleaved `(aligned_cnt, nz_blk_cnt)` `int32` pairs."""
        pid = tl.program_id(0).to(tl.int64)
        b0 = tl.load(Seg_start_ptr + pid).to(tl.int64)
        b1 = tl.load(Seg_end_ptr + pid).to(tl.int64)
        offs = b0 + tl.arange(0, SEG_BLOCK).to(tl.int64)
        m = offs < b1
        v_al = tl.load(Part2_i32_ptr + 2 * offs, mask=m, other=0)
        v_nz = tl.load(Part2_i32_ptr + 2 * offs + 1, mask=m, other=0)
        tl.store(St1_2_i32_ptr + 2 * pid, tl.sum(v_al, axis=0).to(tl.int32))
        tl.store(St1_2_i32_ptr + 2 * pid + 1, tl.sum(v_nz, axis=0).to(tl.int32))

    @triton.jit(do_not_specialize=["max_segs"])
    def _g28_segsum2_s2_kernel(
        St1_2_i32_ptr,
        T_start_ptr,
        T_cnt_ptr,
        Cnt2_f32_ptr,
        max_segs,
        BLOCK_S2: tl.constexpr,
    ):
        """Stage-2 0-atomic reduction writing `(Cnt[2*tidx], Cnt[2*tidx+1])` in `float32` (`common.py:1531`).

        Intentional precision design: accumulates exact `int32` counts up to `2^31 - 1` and performs a single
        `int32 -> float32` conversion at the end (eliminating unordered FP32 `atomicAdd` mantissa loss above `2^24`,
        while matching FP32 block addition bit-for-bit for all tensors with `<= 2^24` = `16,777,216` elements).
        """
        pid = tl.program_id(0).to(tl.int64)
        s0 = tl.load(T_start_ptr + pid).to(tl.int64)
        ns = tl.load(T_cnt_ptr + pid).to(tl.int64)
        ms64 = tl.full((), max_segs, tl.int64)
        acc_al = tl.zeros((), dtype=tl.int32)
        acc_nz = tl.zeros((), dtype=tl.int32)
        k = tl.zeros((), dtype=tl.int64)
        while k < ms64:
            offs = k + tl.arange(0, BLOCK_S2).to(tl.int64)
            m = offs < ns
            idx = s0 + offs
            v_al = tl.load(St1_2_i32_ptr + 2 * idx, mask=m, other=0)
            v_nz = tl.load(St1_2_i32_ptr + 2 * idx + 1, mask=m, other=0)
            acc_al += tl.sum(v_al, axis=0).to(tl.int32)
            acc_nz += tl.sum(v_nz, axis=0).to(tl.int32)
            k += BLOCK_S2
        tl.store(Cnt2_f32_ptr + 2 * pid, acc_al.to(tl.float32))
        tl.store(Cnt2_f32_ptr + 2 * pid + 1, acc_nz.to(tl.float32))

    @triton.jit
    def _g28_cadamw_caut_pass2_nz_kernel(
        P_ptrs_ptr,
        G_ptrs_ptr,
        M_ptrs_ptr,
        V_ptrs_ptr,
        Sizes_ptr,
        Grp_idx_ptr,
        Blk_tidx_ptr,
        Blk_off_ptr,
        Cnt2_f32_ptr,
        Grp_scalars_ptr,
        Clip_scale_ptr,
        BLOCK: tl.constexpr,
    ):
        """Pass-2 CautiousAdamW matching `walnut_fv3_src/second_opt/optimizers/common.py:1576-1583` bit-for-bit."""
        pid = tl.program_id(0).to(tl.int64)
        tidx = tl.load(Blk_tidx_ptr + pid).to(tl.int64)
        off0 = tl.load(Blk_off_ptr + pid).to(tl.int64)
        n = tl.load(Sizes_ptr + tidx).to(tl.int64)
        g_idx = tl.load(Grp_idx_ptr + tidx).to(tl.int64)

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

        cnt = tl.load(Cnt2_f32_ptr + 2 * tidx)
        nz_g_cnt = tl.load(Cnt2_f32_ptr + 2 * tidx + 1)
        frac = cnt / tl.maximum(n.to(tl.float32), 1.0)
        rescale = tl.minimum(1.0 / tl.maximum(frac, 1e-3), caut_cap)

        offs = off0 + tl.arange(0, BLOCK).to(tl.int64)
        mask = offs < n

        g_raw = tl.load(g_ptr + offs, mask=mask, other=0.0)
        g = tl.where(scale == 0.0, 0.0, g_raw * scale)
        m = tl.load(m_ptr + offs, mask=mask, other=0.0)
        v = tl.load(v_ptr + offs, mask=mask, other=0.0)
        p = tl.load(p_ptr + offs, mask=mask, other=0.0)

        u = (m * inv_bc1) / (tl.sqrt(v * inv_bc2) + eps)
        u_eff = tl.where((u * g) > 0.0, u * rescale, 0.0)

        use_cwd = cwd_f > 0.5
        eff_wd = tl.where(
            has_wd > 0.5,
            tl.where(use_cwd, tl.where(((u_eff * p) > 0.0) | (nz_g_cnt == 0.0), wd_factor, 1.0), wd_factor),
            1.0,
        )
        p_new = p * eff_wd - lr * u_eff
        tl.store(p_ptr + offs, p_new, mask=mask)


# -----------------------------------------------------------------------------
# Reference Fallbacks & `opcheck`-Clean `torch.library.custom_op` Registrations
# -----------------------------------------------------------------------------


def _validate_v_rmsnorm_fwd_meta(v: torch.Tensor) -> None:
    if v.ndim < 1:
        raise ValueError(f"v_rmsnorm_fwd expects ndim >= 1, got shape {tuple(v.shape)}")
    if v.is_complex() or not v.is_floating_point():
        raise TypeError(f"v_rmsnorm_fwd expects real floating-point tensor, got dtype={v.dtype}")


def _validate_v_rmsnorm_bwd_meta(dy: torch.Tensor, v: torch.Tensor, rstd: torch.Tensor) -> None:
    if v.ndim < 1 or dy.ndim < 1:
        raise ValueError(f"v_rmsnorm_bwd expects ndim >= 1, got v={tuple(v.shape)} dy={tuple(dy.shape)}")
    if v.is_complex() or dy.is_complex() or (not v.is_floating_point()) or (not dy.is_floating_point()):
        raise TypeError(f"v_rmsnorm_bwd expects real floating-point tensors, got v={v.dtype}, dy={dy.dtype}")
    if dy.shape != v.shape:
        raise ValueError(f"v_rmsnorm_bwd shape mismatch: dy={tuple(dy.shape)} vs v={tuple(v.shape)}")
    if dy.device != v.device or rstd.device != v.device:
        raise ValueError(f"v_rmsnorm_bwd device mismatch: dy={dy.device}, v={v.device}, rstd={rstd.device}")
    if rstd.ndim != 1 or rstd.dtype != torch.float32:
        raise ValueError(f"v_rmsnorm_bwd expects 1D float32 rstd, got shape={tuple(rstd.shape)} dtype={rstd.dtype}")
    d = int(v.shape[-1])
    n_rows = (v.numel() // d) if d > 0 else 0
    if int(rstd.numel()) not in (0, n_rows):
        raise ValueError(f"v_rmsnorm_bwd expects rstd.numel() in {{0, {n_rows}}}, got {int(rstd.numel())}")


def _validate_yg_softcap_fwd_meta(x: torch.Tensor) -> None:
    if x.ndim < 1:
        raise ValueError(f"yg_softcap_fwd expects ndim >= 1, got shape {tuple(x.shape)}")
    if x.is_complex() or not x.is_floating_point():
        raise TypeError(f"yg_softcap_fwd expects real floating-point tensor, got dtype={x.dtype}")


def _validate_yg_softcap_bwd_meta(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor) -> None:
    if x.ndim < 1 or dy.ndim < 1:
        raise ValueError(f"yg_softcap_bwd expects ndim >= 1, got x={tuple(x.shape)} dy={tuple(dy.shape)}")
    if x.is_complex() or dy.is_complex() or (not x.is_floating_point()) or (not dy.is_floating_point()):
        raise TypeError(f"yg_softcap_bwd expects real floating-point tensors, got x={x.dtype}, dy={dy.dtype}")
    if dy.shape != x.shape:
        raise ValueError(f"yg_softcap_bwd shape mismatch: dy={tuple(dy.shape)} vs x={tuple(x.shape)}")
    if dy.device != x.device or scale.device != x.device:
        raise ValueError(f"yg_softcap_bwd device mismatch: dy={dy.device}, x={x.device}, scale={scale.device}")
    if scale.ndim != 1 or scale.dtype != torch.float32:
        raise ValueError(f"yg_softcap_bwd expects 1D float32 scale, got shape={tuple(scale.shape)} dtype={scale.dtype}")
    dg = int(x.shape[-1])
    n_rows = (x.numel() // dg) if dg > 0 else 0
    if int(scale.numel()) not in (0, n_rows):
        raise ValueError(f"yg_softcap_bwd expects scale.numel() in {{0, {n_rows}}}, got {int(scale.numel())}")


def _v_rmsnorm_fwd_eager(v: torch.Tensor, eps: float, save_rstd: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Match upstream `attention_3d._apply_v_rmsnorm` (`vf = v.float()` across all real float dtypes)."""
    v = _clean_special_tensor(v)
    vf = v.float()
    rstd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + float(eps))
    y = _clone_contiguous((vf * rstd).to(dtype=v.dtype))
    if save_rstd:
        rstd_flat = rstd.squeeze(-1).to(dtype=torch.float32).reshape(-1).contiguous().clone()
    else:
        rstd_flat = torch.empty((0,), device=v.device, dtype=torch.float32)
    return y, rstd_flat


def _v_rmsnorm_bwd_eager(
    dy: torch.Tensor,
    v: torch.Tensor,
    eps: float,
    rstd: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact derivative of `(v.float() * rsqrt(v.float().square().mean(-1, True) + eps)).to(v.dtype)`.

    Honors a supplied non-empty `rstd` auxiliary tensor identically across CPU/fallback and Triton backends,
    recomputing `rsqrt(...)` only for the documented `0`-length sentinel (or `rstd=None` higher-order autograd).
    """
    v = _clean_special_tensor(v)
    dy = _clean_special_tensor(dy)
    vf = v.float()
    dyf = dy.to(dtype=v.dtype).float()
    d = int(v.shape[-1])
    n_rows = (v.numel() // d) if d > 0 else 0
    if isinstance(rstd, torch.Tensor) and int(rstd.numel()) == n_rows and n_rows > 0:
        rstd_nd = _clean_special_tensor(rstd).to(dtype=vf.dtype).reshape(*v.shape[:-1], 1)
    else:
        rstd_nd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + float(eps))
    y_hat = vf * rstd_nd
    c_dot = (dyf * y_hat).mean(dim=-1, keepdim=True)
    dv = (rstd_nd * (dyf - y_hat * c_dot)).to(dtype=v.dtype)
    return _clone_contiguous(dv)


def _as_2d_last_contig(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Flatten `x [..., D]` to `(x_2d [n_rows, D], stride_row)` with `:16` base alignment and `int32` `stride_row`."""
    x = _clean_special_tensor(x)
    d = int(x.shape[-1])
    n_rows = x.numel() // max(d, 1)
    if (
        x.ndim == 2
        and x.stride(-1) == 1
        and d <= int(x.stride(0)) <= _MAX_I32_ROWS
        and (_is_fake_or_meta(x) or (int(x.data_ptr()) % 16 == 0))
    ):
        return x, int(x.stride(0))
    xc = x.contiguous().view(n_rows, d)
    if (not _is_fake_or_meta(xc)) and (int(xc.data_ptr()) % 16 != 0):
        xc = xc.clone(memory_format=torch.contiguous_format)
    return xc, int(xc.stride(0))


@torch.library.custom_op(f"{NS}::v_rmsnorm_fwd", mutates_args=())
def g28_v_rmsnorm_fwd_op(v: torch.Tensor, eps: float, save_rstd: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_v_rmsnorm_fwd_meta(v)
    d = int(v.shape[-1])
    if d <= 0 or v.numel() == 0:
        rstd_z = torch.empty((0,), device=v.device, dtype=torch.float32)
        return _clone_contiguous(v), rstd_z
    n_rows = v.numel() // d
    block_d = _select_v_block_d(d)
    can_triton = (
        _device_is_sm103(v.device)
        and (v.dtype in _REAL_FLOAT_DTYPES)
        and (block_d in _V_RMSNORM_BLOCKS)
        and (1 <= d <= 512)
        and (0 < n_rows <= _MAX_I32_ROWS)
    )
    if not can_triton:
        _stat("v_rmsnorm_fallback_fwd")
        return _v_rmsnorm_fwd_eager(v, float(eps), bool(save_rstd))

    _stat("v_rmsnorm_triton_fwd")
    v_2d, sr_v = _as_2d_last_contig(v)
    y_2d = torch.empty((n_rows, d), device=v.device, dtype=v.dtype)
    rstd = (
        torch.empty((n_rows,), device=v.device, dtype=torch.float32)
        if save_rstd
        else torch.empty((0,), device=v.device, dtype=torch.float32)
    )
    rstd_arg = rstd if save_rstd else torch.empty((1,), device=v.device, dtype=torch.float32)
    out_code = _DTYPE_TO_CODE[v.dtype]
    nw = 4 if block_d <= 256 else 8
    n_ctas = min(n_rows, max(1, 8 * _num_sms(v.device)))
    with torch.cuda.device(v.device):
        ck = _g28_v_rmsnorm_fwd_kernel[(n_ctas,)](
            v_2d,
            y_2d,
            rstd_arg,
            sr_v,
            int(y_2d.stride(0)),
            n_rows,
            d,
            1.0 / float(d),
            float(eps),
            BLOCK_D=block_d,
            SAVE_RSTD=bool(save_rstd),
            OUT_CODE=out_code,
            num_warps=nw,
        )
    _record_kernel("_g28_v_rmsnorm_fwd_kernel", f"bd{block_d}_s{int(save_rstd)}_dt{out_code}", ck)
    return y_2d.view(v.shape), rstd


@g28_v_rmsnorm_fwd_op.register_fake
def _g28_v_rmsnorm_fwd_fake(v: torch.Tensor, eps: float, save_rstd: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _ = eps
    _validate_v_rmsnorm_fwd_meta(v)
    d = int(v.shape[-1])
    if d <= 0 or v.numel() == 0 or not save_rstd:
        rstd = torch.empty((0,), device=v.device, dtype=torch.float32)
    else:
        n_rows = v.numel() // d
        rstd = torch.empty((n_rows,), device=v.device, dtype=torch.float32)
    return torch.empty(v.shape, device=v.device, dtype=v.dtype), rstd


@torch.library.custom_op(f"{NS}::v_rmsnorm_bwd", mutates_args=())
def g28_v_rmsnorm_bwd_op(dy: torch.Tensor, v: torch.Tensor, rstd: torch.Tensor, eps: float) -> torch.Tensor:
    _validate_v_rmsnorm_bwd_meta(dy, v, rstd)
    d = int(v.shape[-1])
    if d <= 0 or v.numel() == 0 or dy.numel() == 0:
        return torch.zeros(v.shape, device=v.device, dtype=v.dtype)
    n_rows = v.numel() // d
    block_d = _select_v_block_d(d)
    can_triton = (
        _device_is_sm103(v.device)
        and (v.dtype in _REAL_FLOAT_DTYPES)
        and (dy.dtype in _REAL_FLOAT_DTYPES)
        and (rstd.numel() == n_rows)
        and (block_d in _V_RMSNORM_BLOCKS)
        and (1 <= d <= 512)
        and (0 < n_rows <= _MAX_I32_ROWS)
    )
    if not can_triton:
        _stat("v_rmsnorm_fallback_bwd")
        return _v_rmsnorm_bwd_eager(dy, v, float(eps), rstd=rstd)

    _stat("v_rmsnorm_triton_bwd")
    dy_cast = dy if dy.dtype == v.dtype else dy.to(dtype=v.dtype)
    dy_2d, sr_dy = _as_2d_last_contig(dy_cast)
    v_2d, sr_v = _as_2d_last_contig(v)
    rstd_c = _clean_special_tensor(rstd).contiguous()
    dv_2d = torch.empty((n_rows, d), device=v.device, dtype=v.dtype)
    out_code = _DTYPE_TO_CODE[v.dtype]
    nw = 4 if block_d <= 256 else 8
    n_ctas = min(n_rows, max(1, 8 * _num_sms(v.device)))
    with torch.cuda.device(v.device):
        ck = _g28_v_rmsnorm_bwd_kernel[(n_ctas,)](
            dy_2d,
            v_2d,
            rstd_c,
            dv_2d,
            sr_dy,
            sr_v,
            int(dv_2d.stride(0)),
            n_rows,
            d,
            1.0 / float(d),
            BLOCK_D=block_d,
            OUT_CODE=out_code,
            num_warps=nw,
        )
    _record_kernel("_g28_v_rmsnorm_bwd_kernel", f"bd{block_d}_dt{out_code}", ck)
    return dv_2d.view(v.shape)


@g28_v_rmsnorm_bwd_op.register_fake
def _g28_v_rmsnorm_bwd_fake(dy: torch.Tensor, v: torch.Tensor, rstd: torch.Tensor, eps: float) -> torch.Tensor:
    _ = eps
    _validate_v_rmsnorm_bwd_meta(dy, v, rstd)
    return torch.empty(v.shape, device=v.device, dtype=v.dtype)


def _is_runtime_inference_tensor(t: torch.Tensor) -> bool:
    return (not torch.compiler.is_compiling()) and (not _is_fake_or_meta(t)) and bool(t.is_inference())


def _g28_v_rmsnorm_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    v, eps, _save_rstd = inputs
    _y, rstd = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(rstd)
    v_save = v
    rstd_save = rstd
    if torch.is_grad_enabled():
        if _is_runtime_inference_tensor(v_save):
            with torch.inference_mode(False):
                v_save = v_save.detach().clone()
        if _is_runtime_inference_tensor(rstd_save):
            with torch.inference_mode(False):
                rstd_save = rstd_save.detach().clone()
    ctx.save_for_backward(v_save, rstd_save)
    ctx.eps = float(eps)


def _g28_v_rmsnorm_autograd_bwd(ctx: Any, dy: torch.Tensor | None, _drstd: torch.Tensor | None) -> tuple[Any, None, None]:
    if dy is None or (not ctx.needs_input_grad[0]):
        return None, None, None
    v, rstd = ctx.saved_tensors
    if torch.is_grad_enabled() and (dy.requires_grad or v.requires_grad):
        return _v_rmsnorm_bwd_eager(dy, v, float(ctx.eps)), None, None
    return g28_v_rmsnorm_bwd_op(dy, v, rstd, float(ctx.eps)), None, None


g28_v_rmsnorm_fwd_op.register_autograd(_g28_v_rmsnorm_autograd_bwd, setup_context=_g28_v_rmsnorm_setup_ctx)


def g28a_v_rmsnorm(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Parameter-free per-head RMSNorm matching `walnut_fv3_src` `_apply_v_rmsnorm(v, eps)`."""
    if v.ndim < 1:
        raise ValueError(f"g28a_v_rmsnorm expects ndim >= 1, got shape {tuple(v.shape)}")
    if v.is_complex() or (not v.is_floating_point()):
        orig_dtype = v.dtype
        vf = v.float()
        rstd = torch.rsqrt(vf.square().mean(dim=-1, keepdim=True) + float(eps))
        return (vf * rstd).to(orig_dtype)
    save_rstd = bool(torch.is_grad_enabled() and v.requires_grad)
    with torch.amp.autocast("cuda", enabled=False):
        y, _ = g28_v_rmsnorm_fwd_op(v, float(eps), save_rstd)
    return y


def _yg_softcap_fwd_eager(x: torch.Tensor, softcap_c: float, save_scale: bool) -> tuple[torch.Tensor, torch.Tensor]:
    """Match upstream `VideoGroupedMoE` `yg_g * rsqrt(1 + _atleast_fp32(yg_g)^2.mean(-1, True) / c^2).to(yg.dtype)`."""
    x = _clean_special_tensor(x)
    c_val = float(softcap_c)
    if not (c_val > 0.0):
        return _clone_contiguous(x), torch.empty((0,), device=x.device, dtype=torch.float32)
    inv_c2 = 1.0 / (c_val * c_val)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(dtype=acc_dt)
    sf = torch.rsqrt(1.0 + xf.square().mean(dim=-1, keepdim=True) * inv_c2)
    y = _clone_contiguous(x * sf.to(dtype=x.dtype))
    sc = (
        sf.squeeze(-1).to(dtype=torch.float32).reshape(-1).contiguous().clone()
        if save_scale
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return y, sc


def _yg_softcap_bwd_eager(
    dy: torch.Tensor,
    x: torch.Tensor,
    softcap_c: float,
    scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact backward matching PyTorch autograd rounding on `x * sf.to(x.dtype)` across BF16/FP16/FP32/FP64.

    Consumes a supplied non-empty `scale` auxiliary tensor consistently with Triton, recomputing `rsqrt(...)`
    only for the `0`-length sentinel (or `scale=None` higher-order autograd).
    """
    x = _clean_special_tensor(x)
    dy = _clean_special_tensor(dy)
    c_val = float(softcap_c)
    if not (c_val > 0.0):
        return _clone_contiguous(dy, dtype=x.dtype)
    dg = max(1, int(x.shape[-1]))
    n_rows = x.numel() // dg
    inv_c2 = 1.0 / (c_val * c_val)
    inv_dg_c2 = inv_c2 / float(dg)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    xf = x.to(dtype=acc_dt)
    dy_x = dy.to(dtype=x.dtype)
    dyf = dy_x.to(dtype=acc_dt)
    if isinstance(scale, torch.Tensor) and int(scale.numel()) == n_rows and n_rows > 0:
        sf = _clean_special_tensor(scale).to(dtype=acc_dt).reshape(*x.shape[:-1], 1)
    else:
        sf = torch.rsqrt(1.0 + xf.square().mean(dim=-1, keepdim=True) * inv_c2)
    if x.dtype in _HALF_DTYPES:
        s_dt = sf.to(dtype=x.dtype).to(dtype=acc_dt)
        ds_f = (dy_x * x).float().sum(dim=-1, keepdim=True).to(dtype=x.dtype).to(dtype=acc_dt)
        dx1 = (dyf * s_dt).to(dtype=x.dtype)
        dx2 = (-ds_f * (sf * sf * sf * inv_dg_c2) * xf).to(dtype=x.dtype)
        return _clone_contiguous(dx1 + dx2)
    ds_f = (dyf * xf).sum(dim=-1, keepdim=True)
    d_sq = ((-0.5 * ds_f * (sf * sf * sf)) * inv_c2) / float(dg)
    dx = (dyf * sf + (2.0 * xf) * d_sq).to(dtype=x.dtype)
    return _clone_contiguous(dx)


@torch.library.custom_op(f"{NS}::yg_softcap_fwd", mutates_args=())
def g28_yg_softcap_fwd_op(x: torch.Tensor, softcap_c: float, save_scale: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_yg_softcap_fwd_meta(x)
    dg = int(x.shape[-1])
    c_val = float(softcap_c)
    if dg <= 0 or x.numel() == 0 or (not (c_val > 0.0)):
        return _clone_contiguous(x), torch.empty((0,), device=x.device, dtype=torch.float32)
    n_rows = x.numel() // dg
    block_dg = _select_yg_block_dg(dg)
    can_triton = (
        _device_is_sm103(x.device)
        and (x.dtype in _REAL_FLOAT_DTYPES)
        and (block_dg in _YG_SOFTCAP_BLOCKS)
        and (1 <= dg <= 1024)
        and (0 < n_rows <= _MAX_I32_ROWS)
    )
    if not can_triton:
        _stat("yg_softcap_fallback_fwd")
        return _yg_softcap_fwd_eager(x, c_val, bool(save_scale))

    _stat("yg_softcap_triton_fwd")
    x_2d, sr_x = _as_2d_last_contig(x)
    y_2d = torch.empty((n_rows, dg), device=x.device, dtype=x.dtype)
    sc = (
        torch.empty((n_rows,), device=x.device, dtype=torch.float32)
        if save_scale
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    sc_arg = sc if save_scale else torch.empty((1,), device=x.device, dtype=torch.float32)
    out_code = _DTYPE_TO_CODE[x.dtype]
    nw = 4 if block_dg <= 512 else 8
    n_ctas = min(n_rows, max(1, 8 * _num_sms(x.device)))
    inv_dg_c2 = 1.0 / (float(dg) * c_val * c_val)
    with torch.cuda.device(x.device):
        ck = _g28_yg_softcap_fwd_kernel[(n_ctas,)](
            x_2d,
            y_2d,
            sc_arg,
            sr_x,
            int(y_2d.stride(0)),
            n_rows,
            dg,
            inv_dg_c2,
            BLOCK_DG=block_dg,
            SAVE_SCALE=bool(save_scale),
            OUT_CODE=out_code,
            num_warps=nw,
        )
    _record_kernel("_g28_yg_softcap_fwd_kernel", f"bd{block_dg}_s{int(save_scale)}_dt{out_code}", ck)
    return y_2d.view(x.shape), sc


@g28_yg_softcap_fwd_op.register_fake
def _g28_yg_softcap_fwd_fake(x: torch.Tensor, softcap_c: float, save_scale: bool) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_yg_softcap_fwd_meta(x)
    dg = int(x.shape[-1])
    c_val = float(softcap_c)
    if dg <= 0 or x.numel() == 0 or (not (c_val > 0.0)) or (not save_scale):
        sc = torch.empty((0,), device=x.device, dtype=torch.float32)
    else:
        n_rows = x.numel() // dg
        sc = torch.empty((n_rows,), device=x.device, dtype=torch.float32)
    return torch.empty(x.shape, device=x.device, dtype=x.dtype), sc


@torch.library.custom_op(f"{NS}::yg_softcap_bwd", mutates_args=())
def g28_yg_softcap_bwd_op(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, softcap_c: float) -> torch.Tensor:
    _validate_yg_softcap_bwd_meta(dy, x, scale)
    dg = int(x.shape[-1])
    c_val = float(softcap_c)
    if dg <= 0 or x.numel() == 0 or dy.numel() == 0:
        return torch.zeros(x.shape, device=x.device, dtype=x.dtype)
    if not (c_val > 0.0):
        return _clone_contiguous(dy, dtype=x.dtype)
    n_rows = x.numel() // dg
    block_dg = _select_yg_block_dg(dg)
    can_triton = (
        _device_is_sm103(x.device)
        and (x.dtype in (torch.float16, torch.bfloat16, torch.float32))
        and (dy.dtype in _REAL_FLOAT_DTYPES)
        and (scale.numel() == n_rows)
        and (block_dg in _YG_SOFTCAP_BLOCKS)
        and (1 <= dg <= 1024)
        and (0 < n_rows <= _MAX_I32_ROWS)
    )
    if not can_triton:
        _stat("yg_softcap_fallback_bwd")
        return _yg_softcap_bwd_eager(dy, x, c_val, scale=(None if x.dtype == torch.float64 else scale))

    _stat("yg_softcap_triton_bwd")
    dy_cast = dy if dy.dtype == x.dtype else dy.to(dtype=x.dtype)
    dy_2d, sr_dy = _as_2d_last_contig(dy_cast)
    x_2d, sr_x = _as_2d_last_contig(x)
    sc_c = _clean_special_tensor(scale).contiguous()
    dx_2d = torch.empty((n_rows, dg), device=x.device, dtype=x.dtype)
    out_code = _DTYPE_TO_CODE[x.dtype]
    nw = 4 if block_dg <= 512 else 8
    n_ctas = min(n_rows, max(1, 8 * _num_sms(x.device)))
    inv_c2 = 1.0 / (c_val * c_val)
    inv_dg_c2 = inv_c2 / float(dg)
    with torch.cuda.device(x.device):
        ck = _g28_yg_softcap_bwd_kernel[(n_ctas,)](
            dy_2d,
            x_2d,
            sc_c,
            dx_2d,
            sr_dy,
            sr_x,
            int(dx_2d.stride(0)),
            n_rows,
            dg,
            inv_c2,
            inv_dg_c2,
            BLOCK_DG=block_dg,
            OUT_CODE=out_code,
            num_warps=nw,
        )
    _record_kernel("_g28_yg_softcap_bwd_kernel", f"bd{block_dg}_dt{out_code}", ck)
    return dx_2d.view(x.shape)


@g28_yg_softcap_bwd_op.register_fake
def _g28_yg_softcap_bwd_fake(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, softcap_c: float) -> torch.Tensor:
    _ = softcap_c
    _validate_yg_softcap_bwd_meta(dy, x, scale)
    return torch.empty(x.shape, device=x.device, dtype=x.dtype)


def _g28_yg_softcap_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, softcap_c, _save_scale = inputs
    _y, sc = output
    ctx.set_materialize_grads(False)
    ctx.mark_non_differentiable(sc)
    x_save = x
    sc_save = sc
    if torch.is_grad_enabled():
        if _is_runtime_inference_tensor(x_save):
            with torch.inference_mode(False):
                x_save = x_save.detach().clone()
        if _is_runtime_inference_tensor(sc_save):
            with torch.inference_mode(False):
                sc_save = sc_save.detach().clone()
    ctx.save_for_backward(x_save, sc_save)
    ctx.softcap_c = float(softcap_c)


def _g28_yg_softcap_autograd_bwd(ctx: Any, dy: torch.Tensor | None, _dsc: torch.Tensor | None) -> tuple[Any, None, None]:
    if dy is None or (not ctx.needs_input_grad[0]):
        return None, None, None
    x, sc = ctx.saved_tensors
    if x.dtype == torch.float64 or (torch.is_grad_enabled() and (dy.requires_grad or x.requires_grad)):
        return _yg_softcap_bwd_eager(dy, x, float(ctx.softcap_c), scale=None), None, None
    return g28_yg_softcap_bwd_op(dy, x, sc, float(ctx.softcap_c)), None, None


g28_yg_softcap_fwd_op.register_autograd(_g28_yg_softcap_autograd_bwd, setup_context=_g28_yg_softcap_setup_ctx)


def g28a_yg_softcap(yg_3d: torch.Tensor, softcap_c: float) -> torch.Tensor:
    """Fused 1-pass `yg = yg_g * rsqrt(1 + mean(yg_g^2)/c^2)` matching `walnut_fv3_src` `VideoGroupedMoE`.

    Matches PyTorch eager autograd bit-for-bit on CPU FP32/FP64 and within `<= 1 FP32 ULP` (`~1.19e-7`) on parallel
    warp tree-reduction / GPU FMA contraction.
    """
    if yg_3d.ndim < 1:
        raise ValueError(f"g28a_yg_softcap expects ndim >= 1, got shape {tuple(yg_3d.shape)}")
    c_val = float(softcap_c)
    if not (c_val > 0.0):
        return _clone_contiguous(yg_3d)
    if yg_3d.is_complex() or (not yg_3d.is_floating_point()):
        inv_c2 = 1.0 / (c_val * c_val)
        xf = yg_3d if yg_3d.dtype in (torch.float32, torch.float64) else yg_3d.float()
        return yg_3d * torch.rsqrt(1.0 + xf.pow(2).mean(dim=-1, keepdim=True) * inv_c2).to(yg_3d.dtype)
    save_sc = bool(torch.is_grad_enabled() and yg_3d.requires_grad)
    with torch.amp.autocast("cuda", enabled=False):
        y, _ = g28_yg_softcap_fwd_op(yg_3d, c_val, save_sc)
    return y


_G28_AUTOCAST_LIB = torch.library.Library(NS, "IMPL")


def _ac_v_rmsnorm_fwd(v: torch.Tensor, eps: float, save_rstd: bool):
    with torch.amp.autocast("cuda", enabled=False):
        return g28_v_rmsnorm_fwd_op(v, eps, save_rstd)


def _ac_v_rmsnorm_bwd(dy: torch.Tensor, v: torch.Tensor, rstd: torch.Tensor, eps: float):
    with torch.amp.autocast("cuda", enabled=False):
        return g28_v_rmsnorm_bwd_op(dy, v, rstd, eps)


def _ac_yg_softcap_fwd(x: torch.Tensor, softcap_c: float, save_scale: bool):
    with torch.amp.autocast("cuda", enabled=False):
        return g28_yg_softcap_fwd_op(x, softcap_c, save_scale)


def _ac_yg_softcap_bwd(dy: torch.Tensor, x: torch.Tensor, scale: torch.Tensor, softcap_c: float):
    with torch.amp.autocast("cuda", enabled=False):
        return g28_yg_softcap_bwd_op(dy, x, scale, softcap_c)


_G28_AUTOCAST_LIB.impl("v_rmsnorm_fwd", _ac_v_rmsnorm_fwd, "AutocastCUDA")
_G28_AUTOCAST_LIB.impl("v_rmsnorm_bwd", _ac_v_rmsnorm_bwd, "AutocastCUDA")
_G28_AUTOCAST_LIB.impl("yg_softcap_fwd", _ac_yg_softcap_fwd, "AutocastCUDA")
_G28_AUTOCAST_LIB.impl("yg_softcap_bwd", _ac_yg_softcap_bwd, "AutocastCUDA")


# =============================================================================
# 2. Reversible, Refcounted Slot Infrastructure & Global Module Shims
# =============================================================================

_PREV_STASH_ATTR = "_g28a_prev_methods_v1"
_AUX_SLOT_KINDS = frozenset({"clean_getstate", "clean_replicate_dp"})


class _G28Bound:
    """Weakref-owning, `copy`/`deepcopy`/`pickle`/`DataParallel`-safe bound method descriptor (`0` strong cycles)."""

    _is_g28a_bound: bool = True
    __slots__ = ("_fn", "_owner_ref", "_slot_key", "_active_box", "__weakref__")

    def __init__(self, fn: Any, owner: Any, slot_key: tuple[int, str], active_box: list[bool]) -> None:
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
            raise RuntimeError("G28-A1 bound method called after owning object was garbage-collected")
        return obj

    def rebind_for_replica(self, orig_owner: Any, replica_owner: Any, _memo: Any = None) -> "_G28Bound":
        if self._owner_ref() is orig_owner and self._active_box[0]:
            return _G28Bound(self._fn, replica_owner, self._slot_key, self._active_box)
        return self

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._fn(self.__self__, *args, **kwargs)

    def __copy__(self) -> Any:
        owner = self._owner_ref()
        if owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return raw_p
            return getattr(type(owner), self._slot_key[1]).__get__(owner, type(owner))
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> Any:
        owner = self._owner_ref()
        new_owner = memo.get(id(owner)) if owner is not None else None
        if new_owner is not None and owner is not None:
            had_d, raw_p = _get_prev_entry(owner, self._slot_key)
            if had_d and raw_p is not None:
                return copy.deepcopy(raw_p, memo)
            return getattr(type(new_owner), self._slot_key[1]).__get__(new_owner, type(new_owner))
        return self


def _get_prev_entry(self_obj: Any, slot_key: tuple[int, str]) -> tuple[bool, Any]:
    st_map = getattr(self_obj, "__dict__", {}).get(_PREV_STASH_ATTR)
    if isinstance(st_map, dict) and slot_key in st_map:
        return st_map[slot_key]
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
        bound_self = getattr(raw_prev, "__self__", None)
        if bound_self is self_obj:
            return raw_prev(*args, **kwargs)
        if isinstance(raw_prev, types.MethodType) and bound_self is obj_orig:
            return raw_prev.__func__(self_obj, *args, **kwargs)
        if hasattr(raw_prev, "__func__") and bound_self is obj_orig:
            return raw_prev.__func__(self_obj, *args, **kwargs)
        if bound_self is None and callable(raw_prev):
            return raw_prev(self_obj, *args, **kwargs)
    if torch.compiler.is_compiling():
        cls_attr = getattr(type(self_obj), method_name)
        if getattr(cls_attr, "__self__", None) is not None:
            return cls_attr(*args, **kwargs)
        return cls_attr(self_obj, *args, **kwargs)
    for cls in type(self_obj).__mro__:
        if method_name in cls.__dict__:
            desc = cls.__dict__[method_name]
            bound = desc.__get__(self_obj, type(self_obj)) if hasattr(desc, "__get__") else desc
            return bound(*args, **kwargs)
    return getattr(type(self_obj), method_name)(self_obj, *args, **kwargs)


# -----------------------------------------------------------------------------
# Identity-Keyed 0-Sync Memory-Corruption Bookkeeping & Per-Module Refcounted Leases
# -----------------------------------------------------------------------------

# Push-only authoritative host mirror `id(buf) -> (weakref_finalize, auth_version, auth_data_ptr, prob_float)`
# synchronized ONLY at `set_mem_corrupt_prob` & DDP broadcast boundaries (`0` pull `.cpu()` copies! `Astra P1 #6, #7`):
_AUTH_PROB_BY_ID: dict[int, tuple[Any, int, int, float]] = {}
# `id(buf) -> weakref.ref(buf)` for buffers explicitly leased by `install_g28a_flagship_v3_compat` (`Astra P1-6` isolation!)
_LEASED_PROB_BUFS: dict[int, weakref.ReferenceType[torch.Tensor]] = {}


def _register_leased_prob_buf(buf: torch.Tensor) -> None:
    bid = id(buf)

    def _evict(_r: Any, _bid: int = bid) -> None:
        cur = _LEASED_PROB_BUFS.get(_bid)
        if cur is _r:
            _LEASED_PROB_BUFS.pop(_bid, None)

    _LEASED_PROB_BUFS[bid] = weakref.ref(buf, _evict)


def _unregister_leased_prob_buf(buf: torch.Tensor | None) -> None:
    if isinstance(buf, torch.Tensor):
        cur = _LEASED_PROB_BUFS.get(id(buf))
        if cur is not None and cur() is buf:
            _LEASED_PROB_BUFS.pop(id(buf), None)


def _is_leased_prob_buf(prob_buf: Any) -> bool:
    if int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0:
        return True
    if not isinstance(prob_buf, torch.Tensor):
        return False
    ref = _LEASED_PROB_BUFS.get(id(prob_buf))
    return bool(ref is not None and ref() is prob_buf)


@contextlib.contextmanager
def _corrupt_owner_scope(owned: bool) -> Iterator[None]:
    stack: list[bool] | None = getattr(_TLS, "corrupt_owner_stack", None)
    if stack is None:
        stack = []
        _TLS.corrupt_owner_stack = stack
    stack.append(bool(owned))
    try:
        yield
    finally:
        stack.pop()


def _is_corrupt_call_owned(prob_buf: Any) -> bool:
    if int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0:
        return True
    stack: list[bool] | None = getattr(_TLS, "corrupt_owner_stack", None)
    if stack:
        return bool(stack[-1])
    if (not torch.compiler.is_compiling()) and isinstance(prob_buf, torch.Tensor) and (not _is_fake_or_meta(prob_buf)):
        return _is_leased_prob_buf(prob_buf)
    return False


def _set_auth_prob_side(buf: torch.Tensor, prob: float) -> None:
    if _is_fake_or_meta(buf) or buf.is_inference():
        _pop_prob_side(buf)
        return
    bid = id(buf)
    ver = int(buf._version)
    ptr = int(buf.data_ptr())
    old = _AUTH_PROB_BY_ID.get(bid)
    if old is not None and old[0] is not None:
        with contextlib.suppress(BaseException):
            old[0].detach()

    def _cleanup(_bid: int = bid) -> None:
        _AUTH_PROB_BY_ID.pop(_bid, None)

    fin = weakref.finalize(buf, _cleanup)
    fin.atexit = False
    _AUTH_PROB_BY_ID[bid] = (fin, ver, ptr, float(prob))


def _pop_prob_side(buf: torch.Tensor | None) -> None:
    if not isinstance(buf, torch.Tensor):
        return
    ent = _AUTH_PROB_BY_ID.pop(id(buf), None)
    if ent is not None and ent[0] is not None:
        with contextlib.suppress(BaseException):
            ent[0].detach()


def _is_multi_rank_dist() -> bool:
    return bool(dist.is_available() and dist.is_initialized() and int(dist.get_world_size()) > 1)


def _sync_leased_prob_buf_at_broadcast_boundary(buf: Any, *, force_drop: bool = False) -> None:
    """Update CPU host mirror or route CUDA buffer to 0-sync device-side selection at DDP broadcast boundary (`0` `.cpu()`!)."""
    if not isinstance(buf, torch.Tensor) or _is_fake_or_meta(buf):
        return
    ref = _LEASED_PROB_BUFS.get(id(buf))
    if ref is None or ref() is not buf:
        return
    if force_drop or buf.is_inference():
        _pop_prob_side(buf)
        return
    if buf.device.type == "cpu":
        _set_auth_prob_side(buf, float(buf.detach().item()))
        return
    # On CUDA, drop host-side cache so post-broadcast steps execute 0-sync device-side selection (`0` `.cpu()` copies!):
    _pop_prob_side(buf)


def _lookup_eager_prob_is_zero(
    prob_buf: torch.Tensor | float | int | None,
    *,
    exec_device: torch.device | None = None,
) -> bool | None:
    """Return `True` (`prob <= 0`), `False` (`prob > 0`), or `None` (externally mutable / multi-rank CUDA -> device selection).

    Closes `Astra v3 P1 #6, #7` & `#3172 P2`:
    - `0` `.cpu()` copies anywhere (single-rank, multi-rank, broadcast boundary, or `sync_debug_mode`)!
    - CPU buffers read `.item()` directly from CPU storage (fresh across `gloo` broadcast, `inference_mode` `.fill_()`,
      and raw storage writes, with `0` CUDA API calls even when `exec_device` is capturing!).
    - Multi-rank CUDA (`world_size > 1`) and externally mutable / pre-existing / `fill_()`-mutated / `is_inference()`
      CUDA buffers return `None` -> pure device-side tensor selection (`0` D2H sync, `0` `aten::item`, `100%` fresh!).
    - Single-rank authoritative private CUDA buffers set via `set_mem_corrupt_prob` answer in `O(1)` host time even
      during CUDA stream capture (so `IC2` at `p == 0` advances RNG by `0`!).
    """
    _ = exec_device
    if prob_buf is None:
        return True
    if isinstance(prob_buf, (int, float)):
        return not (float(prob_buf) > 0.0)
    if not isinstance(prob_buf, torch.Tensor) or _is_fake_or_meta(prob_buf):
        return None
    if prob_buf.device.type == "cpu":
        val = float(prob_buf.detach().item())
        return not (val > 0.0)
    if prob_buf.device.type == "cuda":
        if prob_buf.is_inference() or _is_multi_rank_dist():
            return None
        ent = _AUTH_PROB_BY_ID.get(id(prob_buf))
        if ent is not None and ent[1] == int(prob_buf._version) and ent[2] == int(prob_buf.data_ptr()):
            return not (ent[3] > 0.0)
        return None
    return None


@dataclasses.dataclass
class _MemCorruptModuleLease:
    mod_ref: weakref.ReferenceType[nn.Module]
    refs: int
    had_dict_attr: bool
    prev_dict_val: Any
    had_buffer: bool
    had_in_non_persistent: bool
    orig_buffer: torch.Tensor | None  # strongly held so `.double()` / `.to()` never loses original buffer identity
    prev_buffer_val: float
    prev_enabled: bool


_MEM_CORRUPT_LEASES: dict[int, _MemCorruptModuleLease] = {}


def _acquire_mem_corrupt_lease_locked(mod: nn.Module) -> int:
    """Transactional, refcounted buffer preparation for overlapping roots & inference-tensor safety."""
    from second_opt.vos.models import SelfBootstrappedMultiFrameBank

    mid = id(mod)
    ex = _MEM_CORRUPT_LEASES.get(mid)
    if ex is not None and ex.mod_ref() is mod:
        ex.refs += 1
        return mid

    had_dict = "_mem_corrupt_prob_buf" in mod.__dict__
    prev_dict_val = mod.__dict__.get("_mem_corrupt_prob_buf")
    had_buf = "_mem_corrupt_prob_buf" in mod._buffers
    prev_buf = mod._buffers.get("_mem_corrupt_prob_buf")
    non_pers_set = getattr(mod, "_non_persistent_buffers_set", set())
    had_non_pers = "_mem_corrupt_prob_buf" in non_pers_set
    prev_en = bool(getattr(mod, "_mem_corrupt_enabled", False))
    prev_bval = (
        float(prev_buf.detach().cpu().item())
        if (isinstance(prev_buf, torch.Tensor) and not _is_fake_or_meta(prev_buf))
        else 0.0
    )

    # Transactional preparation: build/clone buffer BEFORE mutating `mod.__dict__` or `mod._buffers`!
    with torch.inference_mode(False):
        if isinstance(prev_buf, torch.Tensor):
            work_buf = prev_buf.detach().clone() if prev_buf.is_inference() else prev_buf
            p_init = prev_bval
        else:
            p_init = 0.0
            try:
                dev = next(mod.parameters()).device
            except StopIteration:
                dev = torch.device("cpu")
            work_buf = torch.tensor(p_init, dtype=torch.float32, device=dev)

        # Preserve `SelfBootstrappedMultiFrameBank(causal_best=False, mem_corrupt_prob=0.0)` leave-one-out routing
        # before the first positive `set_mem_corrupt_prob(p > 0.0)` (`#3133` P1-4)!
        is_non_causal_mfbank = isinstance(mod, SelfBootstrappedMultiFrameBank) and (
            not bool(getattr(mod, "causal_best", False))
        )
        new_en = True if (prev_en or (p_init > 0.0) or (not is_non_causal_mfbank)) else False

        if isinstance(prev_buf, torch.Tensor):
            if work_buf is not prev_buf:
                mod._buffers["_mem_corrupt_prob_buf"] = work_buf
        else:
            saved_dict_had = had_dict
            if saved_dict_had:
                mod.__dict__.pop("_mem_corrupt_prob_buf", None)
            try:
                mod.register_buffer("_mem_corrupt_prob_buf", work_buf, persistent=False)
            except BaseException:
                if saved_dict_had:
                    mod.__dict__["_mem_corrupt_prob_buf"] = prev_dict_val
                raise
        _register_leased_prob_buf(work_buf)
        if not isinstance(prev_buf, torch.Tensor):
            _set_auth_prob_side(work_buf, p_init)
        mod._mem_corrupt_enabled = new_en  # type: ignore[attr-defined]

    _MEM_CORRUPT_LEASES[mid] = _MemCorruptModuleLease(
        mod_ref=weakref.ref(mod),
        refs=1,
        had_dict_attr=had_dict,
        prev_dict_val=prev_dict_val,
        had_buffer=had_buf,
        had_in_non_persistent=had_non_pers,
        orig_buffer=prev_buf if isinstance(prev_buf, torch.Tensor) else None,
        prev_buffer_val=prev_bval,
        prev_enabled=prev_en,
    )
    return mid


def _release_mem_corrupt_leases_locked(mod_ids: list[int]) -> None:
    while mod_ids:
        mid = mod_ids[-1]
        lease = _MEM_CORRUPT_LEASES.get(mid)
        if lease is None:
            mod_ids.pop()
            continue
        if lease.refs > 1:
            lease.refs -= 1
            mod_ids.pop()
            continue
        mod = lease.mod_ref()
        if mod is not None:
            cur_buf = mod._buffers.get("_mem_corrupt_prob_buf")
            _unregister_leased_prob_buf(cur_buf)
            _pop_prob_side(cur_buf)
            non_pers = getattr(mod, "_non_persistent_buffers_set", None)
            if lease.had_buffer and isinstance(lease.orig_buffer, torch.Tensor):
                orig_b = lease.orig_buffer
                if (not _is_fake_or_meta(orig_b)) and (not orig_b.is_inference()):
                    with torch.inference_mode(False), torch.no_grad():
                        orig_b.fill_(lease.prev_buffer_val)
                mod._buffers["_mem_corrupt_prob_buf"] = orig_b
                if isinstance(non_pers, set):
                    if lease.had_in_non_persistent:
                        non_pers.add("_mem_corrupt_prob_buf")
                    else:
                        non_pers.discard("_mem_corrupt_prob_buf")
            else:
                mod._buffers.pop("_mem_corrupt_prob_buf", None)
                if isinstance(non_pers, set) and not lease.had_in_non_persistent:
                    non_pers.discard("_mem_corrupt_prob_buf")
            if lease.had_dict_attr:
                mod.__dict__["_mem_corrupt_prob_buf"] = lease.prev_dict_val
            else:
                mod.__dict__.pop("_mem_corrupt_prob_buf", None)
            mod._mem_corrupt_enabled = lease.prev_enabled  # type: ignore[attr-defined]
        _MEM_CORRUPT_LEASES.pop(mid, None)
        mod_ids.pop()


def _restore_unpatched_mem_corrupt_in_copied_state(owner: Any, d: dict[str, Any]) -> None:
    """Ensure `copy.copy` / `copy.deepcopy` / `pickle` of a patched corruption module yields coherent unpatched state."""
    lease = _MEM_CORRUPT_LEASES.get(id(owner))
    if lease is None or lease.mod_ref() is not owner:
        return
    d["_mem_corrupt_enabled"] = lease.prev_enabled
    bufs = d.get("_buffers")
    if isinstance(bufs, dict):
        bufs_c = dict(bufs)
        if lease.had_buffer and isinstance(lease.orig_buffer, torch.Tensor):
            with torch.inference_mode(False):
                b_cp = lease.orig_buffer.detach().clone()
                if not _is_fake_or_meta(b_cp):
                    b_cp.fill_(lease.prev_buffer_val)
            bufs_c["_mem_corrupt_prob_buf"] = b_cp
        else:
            bufs_c.pop("_mem_corrupt_prob_buf", None)
        d["_buffers"] = bufs_c
    nps = d.get("_non_persistent_buffers_set")
    if isinstance(nps, set):
        nps_c = set(nps)
        if lease.had_in_non_persistent:
            nps_c.add("_mem_corrupt_prob_buf")
        else:
            nps_c.discard("_mem_corrupt_prob_buf")
        d["_non_persistent_buffers_set"] = nps_c
    if lease.had_dict_attr:
        d["_mem_corrupt_prob_buf"] = lease.prev_dict_val
    else:
        d.pop("_mem_corrupt_prob_buf", None)


def _strip_g28a_from_dict(owner: Any, raw_d: dict[str, Any], *, for_dp_replica: Any = None) -> dict[str, Any]:
    d = dict(raw_d)
    st_map = owner.__dict__.get(_PREV_STASH_ATTR)
    if for_dp_replica is not None and for_dp_replica is not owner:
        # For `DataParallel` replicas, keep `G28-A1` wrappers LIVE on `for_dp_replica` tied to live source lease (`Astra P1 #9`)!
        if isinstance(for_dp_replica, nn.Module) and isinstance(owner, nn.Module) and _is_g28a_module_installed(owner):
            src_ref = _INSTALLED_DP_REPLICA_SOURCES.get(owner, weakref.ref(owner))
            _INSTALLED_DP_REPLICA_SOURCES[for_dp_replica] = src_ref
        if isinstance(st_map, dict):
            new_st: dict[Any, Any] = {}
            for sk, (had_d, raw_p) in st_map.items():
                if had_d and isinstance(raw_p, types.MethodType) and raw_p.__self__ is owner:
                    new_st[sk] = (True, types.MethodType(raw_p.__func__, for_dp_replica))
                elif had_d and hasattr(raw_p, "rebind_for_replica"):
                    new_st[sk] = (True, raw_p.rebind_for_replica(owner, for_dp_replica, {}))
                else:
                    new_st[sk] = (had_d, raw_p)
            d[_PREV_STASH_ATTR] = new_st
            for (_gid, m_name) in list(st_map.keys()):
                cur = d.get(m_name)
                if isinstance(cur, _G28Bound) and cur._owner_ref() is owner:
                    d[m_name] = cur.rebind_for_replica(owner, for_dp_replica)
                elif isinstance(cur, types.MethodType) and cur.__self__ is owner:
                    d[m_name] = types.MethodType(cur.__func__, for_dp_replica)
        return d

    d.pop(_PREV_STASH_ATTR, None)
    if isinstance(st_map, dict):
        for (_gid, m_name), (had_d, raw_p) in reversed(list(st_map.items())):
            cur = d.get(m_name)
            if isinstance(cur, _G28Bound) and cur._owner_ref() is owner:
                if had_d:
                    d[m_name] = raw_p
                else:
                    d.pop(m_name, None)
    _restore_unpatched_mem_corrupt_in_copied_state(owner, d)
    return d


def _make_g28a_clean_getstate(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _clean_getstate(self_m: nn.Module) -> dict[str, Any]:
        raw_state = _call_prev_method(self_m, mod_ref, slot_key)
        if not active_box[0] or not isinstance(raw_state, dict):
            return raw_state
        return _strip_g28a_from_dict(self_m, raw_state)

    return _clean_getstate


def _make_g28a_clean_replicate_for_dp(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _clean_rep_dp(self_m: nn.Module, *args: Any, **kwargs: Any) -> nn.Module:
        rep = _call_prev_method(self_m, mod_ref, slot_key, *args, **kwargs)
        if active_box[0] and isinstance(rep, nn.Module) and rep is not self_m:
            cleaned = _strip_g28a_from_dict(self_m, rep.__dict__, for_dp_replica=rep)
            rep.__dict__.clear()
            rep.__dict__.update(cleaned)
        return rep

    return _clean_rep_dp


@dataclasses.dataclass
class _MethodSlot:
    obj_ref: weakref.ReferenceType[Any]
    slot_key: tuple[int, str]
    active_box: list[bool]
    our_fn: Any
    kind: str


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
    if is_module and kind not in _AUX_SLOT_KINDS:
        if (gen_id, "__getstate__") not in st_map:
            _install_slot(slots, gen_id, obj, "__getstate__", _make_g28a_clean_getstate, "clean_getstate", is_module=True)
            st_map = obj.__dict__.get(_PREV_STASH_ATTR)
        if (gen_id, "_replicate_for_data_parallel") not in st_map:
            _install_slot(
                slots, gen_id, obj, "_replicate_for_data_parallel", _make_g28a_clean_replicate_for_dp, "clean_replicate_dp", is_module=True
            )
            st_map = obj.__dict__.get(_PREV_STASH_ATTR)

    obj_ref = weakref.ref(obj)
    slot_key = (int(gen_id), method_name)
    had_d = method_name in obj.__dict__
    raw_p = obj.__dict__.get(method_name)
    st_map[slot_key] = (had_d, raw_p)
    active_box: list[bool] = [True]
    fn = make_fn(obj_ref, active_box, slot_key)
    bound = _G28Bound(fn, obj, slot_key, active_box)
    slots.append(_MethodSlot(obj_ref, slot_key, active_box, fn, kind))
    setattr(obj, method_name, bound)


def _extract_g25_sstate(fn_obj: Any) -> list[Any] | None:
    """If `fn_obj` is a `G25-B1` bound `MethodType`, return its `[unbound_prev, is_active]` `sstate` list."""
    fn = fn_obj.__func__ if isinstance(fn_obj, types.MethodType) else None
    if fn is None:
        return None
    fn_mod = getattr(fn, "__module__", "") or ""
    if not fn_mod.endswith("g25_1024_decoder_stem_fusions_sm103"):
        return None
    for cell in getattr(fn, "__closure__", None) or ():
        try:
            val = cell.cell_contents
        except ValueError:
            continue
        if isinstance(val, list) and len(val) == 2 and callable(val[0]) and isinstance(val[1], bool):
            return val
    return None


def _unwrap_dead_companion_prev(obj: Any, method_name: str, had_d: bool, raw_p: Any) -> tuple[bool, Any]:
    """Unwrap already-uninstalled `G25`/`G26`/`G27` wrappers so out-of-order uninstall leaves `0` orphan keys."""
    for _ in range(8):
        if not had_d or raw_p is None:
            return False, None
        # 1. Deactivated `G26` / `G27` `_MethodChain` bound wrapper (`_active_box == [False]`)
        ab = getattr(raw_p, "_active_box", None)
        sk = getattr(raw_p, "_slot_key", None)
        if isinstance(ab, list) and len(ab) == 1 and (ab[0] is False) and isinstance(sk, tuple) and len(sk) == 2:
            for stash_nm in ("_g27a_prev_methods", "_g27c_prev_methods", "_g26a_prev_methods", "_g26b_prev_methods", "_g26c_prev_methods"):
                c_map = obj.__dict__.get(stash_nm)
                chain = c_map.get(method_name) if isinstance(c_map, dict) else None
                stack = getattr(chain, "stack", None)
                if isinstance(stack, list):
                    stack[:] = [e for e in stack if getattr(e, "active_box", [True])[0]]
                    if not stack:
                        had_orig = bool(getattr(chain, "had_orig", False))
                        orig_raw = getattr(chain, "orig_raw", None)
                        c_map.pop(method_name, None)
                        if not c_map:
                            obj.__dict__.pop(stash_nm, None)
                        had_d, raw_p = had_orig, orig_raw
                        break
            else:
                break
            continue
        # 2. Deactivated `G25-B1` bound `MethodType` (`sstate[1] is False`)
        sstate = _extract_g25_sstate(raw_p)
        if sstate is not None and (sstate[1] is False):
            unbound_prev = sstate[0]
            cls_fn = getattr(type(obj), method_name, None)
            if unbound_prev is cls_fn or _unwrap_known_class_shims(unbound_prev) is _unwrap_known_class_shims(cls_fn):
                return False, None
            return True, types.MethodType(unbound_prev, obj)
        break
    return had_d, raw_p


def _splice_out_of_companion_stashes(obj: Any, method_name: str, our_fn: Any, had_d: bool, raw_p: Any) -> bool:
    """When `A1` is uninstalled BEFORE an outer `G26`/`G27` wrapper, splice `(had_d, raw_p)` into outer `_MethodChain`."""
    spliced_any = False
    for stash_nm in ("_g27a_prev_methods", "_g27c_prev_methods", "_g26a_prev_methods", "_g26b_prev_methods", "_g26c_prev_methods"):
        c_map = obj.__dict__.get(stash_nm)
        chain = c_map.get(method_name) if isinstance(c_map, dict) else None
        if chain is None:
            continue
        orig_raw = getattr(chain, "orig_raw", None)
        if isinstance(orig_raw, _G28Bound) and orig_raw._fn is our_fn and orig_raw._owner_ref() is obj:
            chain.had_orig = bool(had_d)
            chain.orig_raw = raw_p
            spliced_any = True
        for ent in getattr(chain, "stack", ()) or ():
            pr = getattr(ent, "prev_raw", None)
            if isinstance(pr, _G28Bound) and pr._fn is our_fn and pr._owner_ref() is obj:
                ent.had_prev = bool(had_d)
                ent.prev_raw = raw_p
                spliced_any = True
    return spliced_any


def _rollback_slots(slots: list[_MethodSlot]) -> tuple[int, int]:
    restored = 0
    buried = 0
    while slots:
        sl = slots[-1]
        obj = sl.obj_ref()
        if obj is None:
            sl.active_box[0] = False
            slots.pop()
            continue
        method_name = sl.slot_key[1]
        st_map = obj.__dict__.get(_PREV_STASH_ATTR)
        had_d, raw_p = st_map.get(sl.slot_key, (False, None)) if isinstance(st_map, dict) else (False, None)
        had_d, raw_p = _unwrap_dead_companion_prev(obj, method_name, had_d, raw_p)
        cur = obj.__dict__.get(method_name)
        if isinstance(cur, _G28Bound) and cur._fn is sl.our_fn and cur._owner_ref() is obj:
            if had_d:
                obj.__dict__[method_name] = raw_p
            else:
                obj.__dict__.pop(method_name, None)
            if isinstance(st_map, dict):
                st_map.pop(sl.slot_key, None)
                if not st_map:
                    obj.__dict__.pop(_PREV_STASH_ATTR, None)
            if sl.kind not in _AUX_SLOT_KINDS:
                restored += 1
        elif (had_d and cur is raw_p) or ((not had_d) and (method_name not in obj.__dict__)):
            if isinstance(st_map, dict):
                st_map.pop(sl.slot_key, None)
                if not st_map:
                    obj.__dict__.pop(_PREV_STASH_ATTR, None)
        else:
            spliced = False
            if isinstance(st_map, dict):
                for k_other, (had_o, prev_o) in list(st_map.items()):
                    if (
                        k_other != sl.slot_key
                        and k_other[1] == method_name
                        and had_o
                        and isinstance(prev_o, _G28Bound)
                        and prev_o._fn is sl.our_fn
                        and prev_o._owner_ref() is obj
                    ):
                        st_map[k_other] = (had_d, raw_p)
                        spliced = True
                        break
            if not spliced:
                spliced = _splice_out_of_companion_stashes(obj, method_name, sl.our_fn, had_d, raw_p)
            if spliced and isinstance(st_map, dict):
                st_map.pop(sl.slot_key, None)
                if not st_map:
                    obj.__dict__.pop(_PREV_STASH_ATTR, None)
                if sl.kind not in _AUX_SLOT_KINDS:
                    restored += 1
            elif not spliced and sl.kind not in _AUX_SLOT_KINDS:
                buried += 1
        sl.active_box[0] = False
        slots.pop()
    return restored, buried


def _unwrap_model(model: nn.Module) -> nn.Module:
    m: Any = model
    for _ in range(8):
        nxt = None
        if isinstance(m, nn.Module):
            orig_mod = m._modules.get("_orig_mod")
            if isinstance(orig_mod, nn.Module) and (
                type(m).__name__ == "OptimizedModule" or hasattr(m, "_torchdynamo_orig_callable")
            ):
                nxt = orig_mod
            elif isinstance(m, (nn.parallel.DistributedDataParallel, nn.DataParallel)) or type(m).__module__.startswith(
                ("torch.nn.parallel", "torch.distributed.fsdp")
            ):
                nxt = m._modules.get("module")
        if not isinstance(nxt, nn.Module):
            return m
        m = nxt
    return m


def _walk_unique_modules(root: nn.Module) -> list[nn.Module]:
    out: list[nn.Module] = []
    seen: set[int] = set()
    stack: list[nn.Module] = [root]
    while stack:
        cur = stack.pop()
        cid = id(cur)
        if cid in seen:
            continue
        seen.add(cid)
        out.append(cur)
        for ch in reversed(list(getattr(cur, "_modules", {}).values())):
            if isinstance(ch, nn.Module):
                stack.append(ch)
    return out


# -----------------------------------------------------------------------------
# Whitelist Guards for Pre-Existing Instance & Subclass Overrides (`#3122`, `#3133`)
# -----------------------------------------------------------------------------

_KNOWN_LAB_MODULE_PREFIXES: tuple[str, ...] = (
    "second_opt.",
    "gb300_speedup_lab.",
)


def _unwrap_known_class_shims(fn: Any) -> Any:
    cur = fn
    for _ in range(8):
        if getattr(cur, "_is_g28a_global_shim", False) and hasattr(cur, "_g28a_orig"):
            cur = cur._g28a_orig
            continue
        if hasattr(cur, "_g28a2_orig"):
            cur = cur._g28a2_orig
            continue
        break
    return cur


def _is_original_upstream_function(fn: Any, owner_cls: type, method_name: str) -> bool:
    """Verify `fn` is the genuine function defined in `owner_cls.__module__` (rejects foreign class monkeypatches)."""
    raw = _unwrap_known_class_shims(fn)
    if isinstance(raw, staticmethod):
        raw = raw.__func__
    mod = sys.modules.get(owner_cls.__module__)
    code = getattr(raw, "__code__", None)
    return bool(
        type(raw) is types.FunctionType
        and (not hasattr(raw, "__wrapped__"))
        and getattr(raw, "__qualname__", None) == f"{owner_cls.__qualname__}.{method_name}"
        and getattr(raw, "__module__", None) == owner_cls.__module__
        and code is not None
        and code.co_name == method_name
        and mod is not None
        and getattr(mod, "__file__", None) is not None
        and os.path.abspath(code.co_filename) == os.path.abspath(mod.__file__)
    )


def _is_known_class_method_definer(obj: Any, method_name: str, allowed_classes: tuple[type, ...]) -> bool:
    """Return True iff `type(obj)` resolves `method_name` from one of `allowed_classes` with pristine upstream bytecode."""
    for c in type(obj).__mro__:
        if method_name in c.__dict__:
            if c not in allowed_classes:
                return False
            return _is_original_upstream_function(c.__dict__[method_name], c, method_name)
    return False


def _is_whitelisted_instance_override(mod: Any, attr_name: str, depth: int = 0) -> bool:
    """Return True iff `mod.__dict__[attr_name]` is absent or belongs strictly to known `second_opt` / `gb300_speedup_lab` wrappers."""
    if depth > 16:
        return False
    if attr_name not in getattr(mod, "__dict__", {}):
        return True
    cur = mod.__dict__[attr_name]
    if isinstance(cur, _G28Bound) and cur._owner_ref() is mod:
        had_d, raw_p = _get_prev_entry(mod, cur._slot_key)
        return (not had_d) or _is_whitelisted_callable_obj(mod, raw_p, depth + 1)
    return _is_whitelisted_callable_obj(mod, cur, depth + 1)


def _is_whitelisted_callable_obj(mod: Any, fn_obj: Any, depth: int) -> bool:
    if depth > 16 or fn_obj is None:
        return False
    if isinstance(fn_obj, _G28Bound):
        return fn_obj._owner_ref() is mod
    if hasattr(fn_obj, "__wrapped__"):
        return False
    cls_t = type(fn_obj)
    cls_mod = getattr(cls_t, "__module__", "") or ""
    if cls_mod.startswith("gb300_speedup_lab."):
        return True
    fn = fn_obj.__func__ if isinstance(fn_obj, types.MethodType) else fn_obj
    if hasattr(fn, "__wrapped__"):
        return False
    fn_mod = getattr(fn, "__module__", "") or ""
    if any(fn_mod.startswith(pfx) for pfx in _KNOWN_LAB_MODULE_PREFIXES):
        return True
    return False


# -----------------------------------------------------------------------------
# Call-Scoped Single-Execution `V-RMSNorm` Gate (`Seam A1`: 0 Tensor-ID Inspection, `make_fx` & `fullgraph=True` Clean!)
# -----------------------------------------------------------------------------


@contextlib.contextmanager
def _suspend_vnorm_gate_scope() -> Iterator[None]:
    """Push an uninstalled sentinel onto `_TLS.vnorm_call_stack` so nested uninstalled modules still normalize (`Astra P1 #2`)."""
    stack: list[tuple[int, list[bool] | None]] | None = getattr(_TLS, "vnorm_call_stack", None)
    if not stack or stack[-1][1] is None:
        yield
        return
    stack.append((0, None))
    try:
        yield
    finally:
        stack.pop()


def _wrap_bhld_wo_fn_vnorm_safe(bhld_wo_fn: Any) -> Any:
    if bhld_wo_fn is None or not callable(bhld_wo_fn):
        return bhld_wo_fn

    def _safe_bhld_wo(*a: Any, **kw: Any):
        with _suspend_vnorm_gate_scope():
            return bhld_wo_fn(*a, **kw)

    return _safe_bhld_wo


@contextlib.contextmanager
def _vnorm_call_gate(mod: Any, v: torch.Tensor, *, B: int, L_kv: int) -> Iterator[torch.Tensor]:
    """Normalize `v` via `g28a_v_rmsnorm` once per attention call without inspecting tensor identity or `is_inference()`."""
    stack: list[tuple[int, list[bool] | None]] | None = getattr(_TLS, "vnorm_call_stack", None)
    if stack is None:
        stack = []
        _TLS.vnorm_call_stack = stack
    mid = id(mod)
    top_box = stack[-1][1] if stack else None
    is_outer = (not stack) or (top_box is None) or (stack[-1][0] != mid) or top_box[1]
    if is_outer:
        box: list[bool] = [False, False]
        stack.append((mid, box))
    else:
        assert top_box is not None
        box = top_box
    try:
        if (not bool(getattr(mod, "use_v_rmsnorm", False))) or box[0]:
            yield v
            return
        box[0] = True
        is_4d = v.ndim == 4
        v4 = v if is_4d else v.view(B, L_kv, int(mod.n_kv_heads), int(mod.head_dim))
        v4_n = g28a_v_rmsnorm(v4, float(getattr(mod, "rms_norm_eps", 1e-6)))
        v_out = v4_n if is_4d else v4_n.view(v.shape)
        yield v_out
    finally:
        if is_outer:
            stack.pop()


# Trusted block-causal mask provenance (`Astra v4 P1 #2` + `P2 #1`: version-bound provenance for FakeTensor/make_fx
# PLUS runtime `torch.library.custom_op` byte validation for `torch.compile(..., fullgraph=True)` so `.zero_()` or
# untrusted masks ALWAYS raise exact `ValueError` at trace/runtime with `0` graph breaks!)
_TRUSTED_BCM_ATTR = "_g28a_trusted_bcm"


def _mark_trusted_block_causal_mask(mask: Any) -> Any:
    if isinstance(mask, torch.Tensor):
        with contextlib.suppress(AttributeError, RuntimeError, TypeError):
            if torch.compiler.is_compiling():
                setattr(mask, _TRUSTED_BCM_ATTR, ("compiling", tuple(int(s) for s in mask.shape)))
            elif mask.is_inference():
                setattr(mask, _TRUSTED_BCM_ATTR, ("inf", int(mask.data_ptr()), tuple(int(s) for s in mask.shape)))
            else:
                ptr_v = -1 if _is_fake_or_meta(mask) else int(mask.data_ptr())
                setattr(mask, _TRUSTED_BCM_ATTR, ("ver", int(mask._version), ptr_v, tuple(int(s) for s in mask.shape)))
    return mask


def _is_unmutated_trusted_fake_or_real_mask(mask: Any) -> bool:
    """Verify `mask` carries `_g28a_trusted_bcm` AND has NOT been mutated in-place (`.zero_()`) (`Astra v4 P1 #2`)."""
    if not isinstance(mask, torch.Tensor):
        return False
    tag = getattr(mask, _TRUSTED_BCM_ATTR, None)
    if not isinstance(tag, tuple) or not tag:
        return False
    cur_shape = tuple(int(s) for s in mask.shape)
    kind = tag[0]
    if kind == "ver" and len(tag) == 4:
        if cur_shape != tag[3]:
            return False
        if mask.is_inference():
            return False
        if int(mask._version) != int(tag[1]):
            return False
        if (not _is_fake_or_meta(mask)) and int(tag[2]) != -1 and int(mask.data_ptr()) != int(tag[2]):
            return False
        return True
    if kind == "inf" and len(tag) == 3:
        return bool(mask.is_inference() and (not _is_fake_or_meta(mask)) and int(mask.data_ptr()) == int(tag[1]) and cur_shape == tag[2])
    return False


def _build_ufv3_1_asym_causal_mask(T: int, HW: int, khw: int, R: int, device: torch.device) -> torch.Tensor:
    """Exact `U-FV3-1` dense causal mask `[1, 1, R + T*HW, R + HW + (T - 1)*khw]` for all `T >= 1`."""
    with torch.inference_mode(False):
        tq = torch.arange(T, device=device, dtype=torch.long).repeat_interleave(HW)
        if T > 1:
            tk = torch.cat(
                [
                    torch.zeros(HW, device=device, dtype=torch.long),
                    torch.arange(1, T, device=device, dtype=torch.long).repeat_interleave(khw),
                ],
                dim=0,
            )
        else:
            tk = torch.zeros(HW, device=device, dtype=torch.long)
        if R > 0:
            zp = torch.zeros(R, device=device, dtype=torch.long)
            tq = torch.cat([zp, tq], dim=0)
            tk = torch.cat([zp, tk], dim=0)
        l_kv = R + HW + (T - 1) * khw
        return _mark_trusted_block_causal_mask((tq[:, None] >= tk[None, :]).view(1, 1, R + T * HW, l_kv))


def _build_upstream_sym_wrong_causal_mask(T: int, HW: int, khw: int, R: int, device: torch.device) -> torch.Tensor:
    """Upstream pre-`U-FV3-1` symmetric `[1, 1, R + T*HW, R + T*khw]` formula (`models.py:9055-9064`)."""
    with torch.inference_mode(False):
        tq = torch.arange(T, device=device, dtype=torch.long).repeat_interleave(HW)
        tk = torch.arange(T, device=device, dtype=torch.long).repeat_interleave(khw)
        if R > 0:
            zp = torch.zeros(R, device=device, dtype=torch.long)
            tq = torch.cat([zp, tq], dim=0)
            tk = torch.cat([zp, tk], dim=0)
        return _mark_trusted_block_causal_mask((tq[:, None] >= tk[None, :]).view(1, 1, R + T * HW, R + T * khw))


def _is_canonical_wrong_width_block_causal_mask_bytes(
    attn_mask: torch.Tensor,
    *,
    Ti: int,
    HWi: int,
    R: int,
) -> bool:
    """Validate actual runtime boolean entries against canonical `U-FV3-1` or upstream symmetric causal masks."""
    if tuple(int(s) for s in attn_mask.shape[:2]) != (1, 1) or Ti <= 1 or HWi <= 0 or R < 0:
        return False
    cur_lkv = int(attn_mask.shape[-1])
    rem_asym = cur_lkv - R - HWi
    cand_asym_khw = (rem_asym // (Ti - 1)) if (rem_asym >= 0 and (rem_asym % (Ti - 1) == 0)) else None
    rem_sym = cur_lkv - R
    cand_sym_khw = (rem_sym // Ti) if (rem_sym >= 0 and (rem_sym % Ti == 0)) else None
    if cand_asym_khw is None and cand_sym_khw is None:
        return False
    if cand_asym_khw is not None:
        exp_a = _build_ufv3_1_asym_causal_mask(Ti, HWi, cand_asym_khw, R, attn_mask.device)
        if tuple(exp_a.shape) == tuple(attn_mask.shape) and bool(torch.equal(attn_mask, exp_a)):
            return True
    if cand_sym_khw is not None:
        exp_s = _build_upstream_sym_wrong_causal_mask(Ti, HWi, cand_sym_khw, R, attn_mask.device)
        if tuple(exp_s.shape) == tuple(attn_mask.shape) and bool(torch.equal(attn_mask, exp_s)):
            return True
    return False


def _reconcile_block_causal_mask_eager_impl(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    if attn_mask.dtype != torch.bool or attn_mask.ndim != 4:
        raise ValueError(
            f"Expected 4D torch.bool attn_mask, got dtype={attn_mask.dtype}, shape={tuple(attn_mask.shape)}"
        )
    if (
        int(attn_mask.shape[0]) != 1
        or int(attn_mask.shape[1]) != 1
        or int(attn_mask.shape[2]) != int(L_q)
        or int(L_kv) < 0
    ):
        raise ValueError(
            f"Causal/attention mask shape {tuple(attn_mask.shape)} incompatible with L_q={L_q}, L_kv={L_kv}"
        )
    cur_lkv = int(attn_mask.shape[-1])
    if cur_lkv == L_kv:
        # `Astra v6 P1 #1`: Always return contiguous `(1, 1, L_q, L_kv)` so eager, fake, & `aot_eager` strides match!
        return attn_mask.clone(memory_format=torch.contiguous_format)
    rem = L_kv - R - HWi
    if (
        Ti > 1
        and HWi > 0
        and R >= 0
        and L_q == R + Ti * HWi
        and rem > 0
        and (rem % (Ti - 1) == 0)
        and _is_canonical_wrong_width_block_causal_mask_bytes(attn_mask, Ti=Ti, HWi=HWi, R=R)
    ):
        _stat("fa3d_asym_mask_reconciled")
        return _build_ufv3_1_asym_causal_mask(Ti, HWi, rem // (Ti - 1), R, attn_mask.device)
    raise ValueError(f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}")


def _reconcile_block_causal_mask_fake_impl(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    if attn_mask.dtype != torch.bool or attn_mask.ndim != 4:
        raise ValueError(
            f"Expected 4D torch.bool attn_mask, got dtype={attn_mask.dtype}, ndim={attn_mask.ndim}"
        )
    if L_q < 0 or L_kv < 0:
        raise ValueError(f"Invalid L_q={L_q}, L_kv={L_kv}")
    if not torch.compiler.is_compiling():
        if attn_mask.shape[0] != 1 or attn_mask.shape[1] != 1 or attn_mask.shape[2] != L_q:
            raise ValueError(
                f"Causal/attention mask shape {tuple(attn_mask.shape)} incompatible with L_q={L_q}, L_kv={L_kv}"
            )
        cur_lkv = attn_mask.shape[-1]
        if cur_lkv == L_kv:
            return attn_mask.new_empty((1, 1, L_q, L_kv))
        rem = L_kv - R - HWi
        rem_asym = cur_lkv - R - HWi
        cand_asym = (rem_asym >= 0) and (Ti > 1) and (rem_asym % (Ti - 1) == 0)
        rem_sym = cur_lkv - R
        cand_sym = (rem_sym >= 0) and (Ti > 1) and (rem_sym % Ti == 0)
        if not (
            Ti > 1
            and HWi > 0
            and R >= 0
            and L_q == R + Ti * HWi
            and rem > 0
            and (rem % (Ti - 1) == 0)
            and (cand_asym or cand_sym)
        ):
            raise ValueError(f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}")
        # `Astra v5 P1 #2`: Validate concrete `constant` tensors or explicitly builder-tagged FakeTensors right at trace
        # time, while inferring `(1, 1, L_q, L_kv)` for abstract external FakeTensors (`opcheck` & `make_fx`)!
        const_val = getattr(attn_mask, "constant", None)
        if isinstance(const_val, torch.Tensor) and not _is_fake_or_meta(const_val):
            if not _is_canonical_wrong_width_block_causal_mask_bytes(const_val, Ti=Ti, HWi=HWi, R=R):
                raise ValueError(f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}")
        elif getattr(attn_mask, _TRUSTED_BCM_ATTR, None) is not None:
            if not _is_unmutated_trusted_fake_or_real_mask(attn_mask):
                raise ValueError(f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}")
    return attn_mask.new_empty((1, 1, L_q, L_kv))


@torch.library.custom_op(f"{NS}::reconcile_block_causal_mask", mutates_args=())
def g28_reconcile_block_causal_mask_op(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    return _reconcile_block_causal_mask_eager_impl(attn_mask, Ti, HWi, L_q, L_kv, R)


@g28_reconcile_block_causal_mask_op.register_fake
def _g28_reconcile_block_causal_mask_fake(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    return _reconcile_block_causal_mask_fake_impl(attn_mask, Ti, HWi, L_q, L_kv, R)


@torch.library.custom_op("g28::reconcile_block_causal_mask", mutates_args=())
def _g28_alias_reconcile_block_causal_mask_op(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    return _reconcile_block_causal_mask_eager_impl(attn_mask, Ti, HWi, L_q, L_kv, R)


@_g28_alias_reconcile_block_causal_mask_op.register_fake
def _g28_alias_reconcile_block_causal_mask_fake(
    attn_mask: torch.Tensor,
    Ti: int,
    HWi: int,
    L_q: int,
    L_kv: int,
    R: int,
) -> torch.Tensor:
    return _reconcile_block_causal_mask_fake_impl(attn_mask, Ti, HWi, L_q, L_kv, R)


def _reconcile_asym_causal_mask(
    attn_mask: Any,
    *,
    L_q: int,
    L_kv: int,
    thw: tuple[int, int, int] | None,
    n_prefix_tokens: int,
    device: torch.device,
) -> Any:
    """Close `#3133` P1-10 + `Astra P1-2` + `Astra v4 P1 #2` + `P2 #1` mask validation & reconciliation safely."""
    _ = device
    if attn_mask is None:
        return None
    R = int(n_prefix_tokens)
    if isinstance(attn_mask, torch.Tensor):
        if attn_mask.ndim == 4 and attn_mask.dtype == torch.bool and int(attn_mask.shape[-2]) == L_q:
            cur_lkv = int(attn_mask.shape[-1])
            if cur_lkv != L_kv:
                if thw is None:
                    raise ValueError(
                        f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}"
                    )
                Ti, Hi, Wi = int(thw[0]), int(thw[1]), int(thw[2])
                if (not torch.compiler.is_compiling()) and (not _is_fake_or_meta(attn_mask)):
                    from torch.utils._mode_utils import no_dispatch

                    with no_dispatch():
                        ok_bytes = _is_canonical_wrong_width_block_causal_mask_bytes(
                            attn_mask, Ti=Ti, HWi=Hi * Wi, R=R
                        )
                    if not ok_bytes:
                        raise ValueError(
                            f"Causal/attention mask width {cur_lkv} does not match projected K length {L_kv}"
                        )
                return g28_reconcile_block_causal_mask_op(attn_mask, Ti, Hi * Wi, int(L_q), int(L_kv), R)
        return attn_mask
    if type(attn_mask).__name__ == "StaircaseMask" and hasattr(attn_mask, "shape"):
        cur_lkv = int(attn_mask.shape[-1])
        if cur_lkv != L_kv:
            Ti, HWi, Ri = int(attn_mask.T), int(attn_mask.HW), int(attn_mask.R)
            if Ti == 1 and L_q == Ri + HWi and L_kv == Ri + HWi:
                _stat("fa3d_asym_mask_reconciled")
                attn_mask = type(attn_mask)(1, HWi, HWi, Ri, (1, 1, L_q, L_kv))
            else:
                rem = L_kv - Ri - HWi
                if Ti > 1 and L_q == Ri + Ti * HWi and rem > 0 and (rem % (Ti - 1) == 0):
                    khw_actual = rem // (Ti - 1)
                    _stat("fa3d_asym_mask_reconciled")
                    attn_mask = type(attn_mask)(Ti, HWi, khw_actual, Ri, (1, 1, L_q, L_kv))
            if int(attn_mask.shape[-1]) != L_kv:
                raise ValueError(
                    f"StaircaseMask width {int(attn_mask.shape[-1])} does not match projected K length {L_kv}"
                )
    return attn_mask


# -----------------------------------------------------------------------------
# Zero-`__dict__` Companion Registries (`SwiGLUMLP` `G27-A` & `IC2` `G25-B1`)
# -----------------------------------------------------------------------------

# `id(swiglu_mod) -> [refs_forcing_nvfp4]` (zero attributes added to `SwiGLUMLP.__dict__`!)
_SWIGLU_NVFP4_GUARD_REFS: dict[int, tuple[weakref.ReferenceType[nn.Module], int]] = {}
# `dp_replica_mod -> weakref.ref(root_guarded_swiglu)` (`Astra P1-8`: propagates & releases lease with replica!)
_SWIGLU_DP_REPLICA_SOURCES: weakref.WeakKeyDictionary[nn.Module, weakref.ReferenceType[nn.Module]] = (
    weakref.WeakKeyDictionary()
)
# `id(ic2_mod) -> [refs_enabling_g25_corrupt]`
_IC2_G25_CORRUPT_REFS: dict[int, tuple[weakref.ReferenceType[nn.Module], int]] = {}
# `id(mod) -> [refs_installed_in_g28a]` (`0` `__dict__` edits; isolates uninstalled models while teacher is alive!)
_INSTALLED_MOD_REFS: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
# `id(cadamw) -> [refs_installed_in_g28a]`
_INSTALLED_CADAMW_REFS: dict[int, tuple[weakref.ReferenceType[Any], int]] = {}
# `dp_replica_mod -> weakref.ref(root_source_mod)` (`Astra v3 P1 #9`: replica membership tied to live source lease!)
_INSTALLED_DP_REPLICA_SOURCES: weakref.WeakKeyDictionary[nn.Module, weakref.ReferenceType[nn.Module]] = (
    weakref.WeakKeyDictionary()
)
_DYNAMIC_CHILD_CACHE: weakref.WeakSet[nn.Module] = weakref.WeakSet()
_UNINSTALLED_MOD_CACHE: weakref.WeakSet[nn.Module] = weakref.WeakSet()
_ALL_ASYM_TLS_DICTS: list[dict[int, list[tuple[tuple[int, int, int], Any]]]] = []
_ALL_ASYM_PUSH_ORDERS: list[list[int]] = []


def _get_thread_asym_thw_table() -> dict[int, list[tuple[tuple[int, int, int], Any]]]:
    tbl = getattr(_TLS, "last_asym_thw_by_mixer", None)
    if tbl is None:
        tbl = {}
        _TLS.last_asym_thw_by_mixer = tbl
        with _LOCK:
            _ALL_ASYM_TLS_DICTS.append(tbl)
    return tbl


def _get_thread_asym_push_order() -> list[int]:
    order: list[int] | None = getattr(_TLS, "asym_thw_push_order", None)
    if order is None:
        order = []
        _TLS.asym_thw_push_order = order
        with _LOCK:
            _ALL_ASYM_PUSH_ORDERS.append(order)
    return order


class _AsymFrameToken:
    """Zero-retention PEP 667 frame activation token (`#3206 P1-1` + `#3205 P3`: `0` strong `PyFrameObject` refs, `0` `frm.clear()`)."""

    __slots__ = ("__weakref__",)


_ASYM_FRAME_TOK_KEY = "_g28a_asym_frame_tok"


def _attach_live_frame_token(owner_f: Any) -> _AsymFrameToken | None:
    """Attach a weakref-able token to `owner_f.f_locals` without retaining `owner_f`, `self`, or activations."""
    if owner_f is None or torch.compiler.is_compiling():
        return None
    with contextlib.suppress(Exception):
        loc = owner_f.f_locals
        if loc is owner_f.f_globals:
            return None
        tok = loc.get(_ASYM_FRAME_TOK_KEY)
        if not isinstance(tok, _AsymFrameToken):
            tok = _AsymFrameToken()
            loc[_ASYM_FRAME_TOK_KEY] = tok
        return tok
    return None


def _capture_live_frame_tokens(skip_frames: int = 1) -> set[_AsymFrameToken]:
    """Collect active `_AsymFrameToken`s along the live ancestor call stack (`0` frame retention, immune to ID recycling)."""
    if torch.compiler.is_compiling():
        return set()
    live: set[_AsymFrameToken] = set()
    with contextlib.suppress(Exception):
        frm: Any = sys._getframe(skip_frames)
        depth = 0
        while frm is not None and depth < 96:
            loc = frm.f_locals
            if loc is not frm.f_globals:
                tok = loc.get(_ASYM_FRAME_TOK_KEY)
                if isinstance(tok, _AsymFrameToken):
                    live.add(tok)
            frm = frm.f_back
            depth += 1
    return live


def _push_asym_thw_for_mixer(
    mx: Any,
    thw_val: tuple[int, int, int],
    owner_tok: _AsymFrameToken | None,
) -> None:
    tbl = _get_thread_asym_thw_table()
    order = _get_thread_asym_push_order()
    if len(tbl) > 256:
        tbl.clear()
        order.clear()
    mid = id(mx)
    stk = tbl.get(mid)
    if stk is None:
        stk = []
        tbl[mid] = stk
    else:
        stk[:] = [(t_v, r_v) for t_v, r_v in stk if (r_v is None or r_v() is not None)]
    if len(stk) >= 64:
        stk.pop(0)

    tok_ref: weakref.ReferenceType[_AsymFrameToken] | None = None
    if owner_tok is not None:

        def _evict_dead_tok(
            _r: Any,
            _tbl: dict[int, list[tuple[tuple[int, int, int], Any]]] = tbl,
            _ord: list[int] = order,
            _mid: int = mid,
        ) -> None:
            cur_stk = _tbl.get(_mid)
            if cur_stk is not None:
                before_n = len(cur_stk)
                cur_stk[:] = [it for it in cur_stk if it[1] is not _r]
                removed = before_n - len(cur_stk)
                if not cur_stk:
                    _tbl.pop(_mid, None)
                for _ in range(max(0, removed)):
                    for i_o in range(len(_ord) - 1, -1, -1):
                        if _ord[i_o] == _mid:
                            _ord.pop(i_o)
                            break

        tok_ref = weakref.ref(owner_tok, _evict_dead_tok)

    stk.append((thw_val, tok_ref))
    if len(order) >= 128:
        order.pop(0)
    order.append(mid)


def _pop_live_asym_thw_for_mixer(
    mx: Any,
    skip_frames: int = 2,
) -> tuple[int, int, int] | None:
    tbl: dict[int, list[tuple[tuple[int, int, int], Any]]] | None = getattr(_TLS, "last_asym_thw_by_mixer", None)
    if tbl is None or mx is None or not tbl:
        return None
    mid = id(mx)
    stk = tbl.get(mid)
    if not stk:
        tbl.pop(mid, None)
        return None
    live_toks = _capture_live_frame_tokens(skip_frames)
    order: list[int] | None = getattr(_TLS, "asym_thw_push_order", None)
    while stk:
        thw_v, tok_ref = stk.pop()
        if order:
            for idx in range(len(order) - 1, -1, -1):
                if order[idx] == mid:
                    order.pop(idx)
                    break
        if tok_ref is None:
            if not stk:
                tbl.pop(mid, None)
            return thw_v
        tok_obj = tok_ref()
        if tok_obj is not None and (not live_toks or tok_obj in live_toks):
            if not stk:
                tbl.pop(mid, None)
            return thw_v
    tbl.pop(mid, None)
    return None


def _discard_last_pushed_asym_thw_on_error() -> None:
    order: list[int] | None = getattr(_TLS, "asym_thw_push_order", None)
    tbl: dict[int, list[Any]] | None = getattr(_TLS, "last_asym_thw_by_mixer", None)
    if not order or tbl is None:
        return
    mid = order.pop()
    stk = tbl.get(mid)
    if stk:
        stk.pop()
        if not stk:
            tbl.pop(mid, None)


def _prune_asym_thw_tls_for_mod_ids_locked(mids: list[int] | None = None, *, clear_all: bool = False) -> None:
    drop_set = set(mids) if mids else set()
    for d in _ALL_ASYM_TLS_DICTS:
        if clear_all:
            d.clear()
        else:
            for mid in drop_set:
                d.pop(mid, None)
    for ord_l in _ALL_ASYM_PUSH_ORDERS:
        if clear_all:
            ord_l.clear()
        elif drop_set:
            ord_l[:] = [m for m in ord_l if m not in drop_set]


def _register_weak_mod_ref(table: dict[int, tuple[weakref.ReferenceType[Any], int]], mod: Any) -> int:
    mid = id(mod)
    ent = table.get(mid)
    if ent is not None and ent[0]() is mod:
        table[mid] = (ent[0], ent[1] + 1)
        return mid

    def _evict(_r: Any, _mid: int = mid) -> None:
        cur = table.get(_mid)
        if cur is not None and cur[0] is _r:
            table.pop(_mid, None)

    table[mid] = (weakref.ref(mod, _evict), 1)
    return mid


def _unregister_weak_mod_refs(table: dict[int, tuple[weakref.ReferenceType[Any], int]], mids: list[int]) -> None:
    while mids:
        mid = mids[-1]
        ent = table.get(mid)
        if ent is not None:
            if ent[1] <= 1:
                table.pop(mid, None)
            else:
                table[mid] = (ent[0], ent[1] - 1)
        mids.pop()


def _is_swiglu_nvfp4_guarded(mod: Any) -> bool:
    if not isinstance(mod, nn.Module):
        return False
    if not (bool(getattr(mod, "_nvfp4_enabled", False)) and bool(getattr(mod, "_nvfp4_active", False))):
        return False
    ent = _SWIGLU_NVFP4_GUARD_REFS.get(id(mod))
    if ent is not None and ent[0]() is mod and ent[1] > 0:
        return True
    src_ref = _SWIGLU_DP_REPLICA_SOURCES.get(mod)
    if src_ref is not None:
        src = src_ref()
        if src is not None:
            s_ent = _SWIGLU_NVFP4_GUARD_REFS.get(id(src))
            return bool(s_ent is not None and s_ent[0]() is src and s_ent[1] > 0)
    return False


def _is_ic2_g25_corrupt_guarded(mod: Any) -> bool:
    ent = _IC2_G25_CORRUPT_REFS.get(id(mod))
    return bool(ent is not None and ent[0]() is mod and ent[1] > 0)


def _invalidate_installed_mod_lookup_caches() -> None:
    _DYNAMIC_CHILD_CACHE.clear()
    _UNINSTALLED_MOD_CACHE.clear()


def _is_g28a_module_installed(mod: Any) -> bool:
    if int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0:
        return True
    if not isinstance(mod, nn.Module):
        return False
    ent = _INSTALLED_MOD_REFS.get(id(mod))
    if ent is not None and ent[0]() is mod and ent[1] > 0:
        return True
    rep_src_ref = _INSTALLED_DP_REPLICA_SOURCES.get(mod)
    if rep_src_ref is not None:
        rep_src = rep_src_ref()
        return bool(rep_src is not None and rep_src is not mod and _is_g28a_module_installed(rep_src))
    if mod in _DYNAMIC_CHILD_CACHE:
        return True
    if mod in _UNINSTALLED_MOD_CACHE:
        return False
    for st in list(_MODEL_STATES.values()):
        root = st.obj_ref()
        if root is not None and st.refs > 0:
            for sub in root.modules():
                if sub is mod:
                    _DYNAMIC_CHILD_CACHE.add(mod)
                    return True
    _UNINSTALLED_MOD_CACHE.add(mod)
    return False


def _is_g28a_cadamw_installed(ca: Any) -> bool:
    if int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0:
        return True
    ent = _INSTALLED_CADAMW_REFS.get(id(ca))
    return bool(ent is not None and ent[0]() is ca and ent[1] > 0)


# -----------------------------------------------------------------------------
# Process-Wide Refcounted Reversible Shims (`U-FV3-1..4`, `Seam A1`, `A4`, `A5`, `A6`)
# -----------------------------------------------------------------------------


@dataclasses.dataclass
class _GlobalHookEntry:
    target_obj: Any
    attr_name: str
    prev_val: Any
    our_val: Any
    active_box: list[bool]


_GLOBAL_SHIMS: dict[str, Any] = {
    "refs": 0,
    "wildcard_refs": 0,
    "entries": [],
    "causal_cache_refs": {},
}


def _clone_if_aliases_input(out_t: Any, in_t: Any) -> Any:
    if not isinstance(out_t, torch.Tensor) or not isinstance(in_t, torch.Tensor):
        return out_t
    if out_t is in_t:
        _stat("gdn2_eff_init_cloned")
        return out_t.clone()
    if (
        not _is_fake_or_meta(out_t)
        and not _is_fake_or_meta(in_t)
        and out_t.numel() > 0
        and in_t.numel() > 0
        and out_t.device == in_t.device
        and out_t.untyped_storage().data_ptr() == in_t.untyped_storage().data_ptr()
    ):
        _stat("gdn2_eff_init_cloned")
        return out_t.clone()
    return out_t


def _is_fv3_two_lane_plan(plan: Any) -> bool:
    sizes_dev = getattr(plan, "caut_sizes_dev", None)
    cnt_buf = getattr(plan, "caut_cnt_buf", None)
    if not isinstance(sizes_dev, torch.Tensor) or not isinstance(cnt_buf, torch.Tensor):
        return False
    n_logical = int(sizes_dev.numel())
    return n_logical > 0 and int(cnt_buf.numel()) == 2 * n_logical


def _acquire_global_compat_shims_locked() -> dict[str, bool]:
    if _GLOBAL_SHIMS["refs"] > 0:
        _GLOBAL_SHIMS["refs"] += 1
        return {f"{type(e.target_obj).__name__}.{e.attr_name}": True for e in _GLOBAL_SHIMS["entries"]}

    entries: list[_GlobalHookEntry] = []
    installed_flags: dict[str, bool] = {}

    def _attach(target: Any, attr: str, our_fn: Any, flag_name: str, ab: list[bool]) -> None:
        prev = getattr(target, attr)
        our_fn._is_g28a_global_shim = True  # type: ignore[attr-defined]
        our_fn._g28a_orig = prev  # type: ignore[attr-defined]
        setattr(target, attr, our_fn)
        entries.append(_GlobalHookEntry(target, attr, prev, our_fn, ab))
        installed_flags[flag_name] = True

    try:
        # 1. `U-FV3-4`: `second_opt.vos.gdn2` `_gdn2_core_w6_fwd_impl` & `_gdn2_core_fwd_impl` `eff_init` non-aliasing
        try:
            from second_opt.vos import gdn2 as _gdn2_mod
        except Exception:
            _gdn2_mod = None  # type: ignore[assignment]

        if _gdn2_mod is not None:
            for impl_nm in ("_gdn2_core_fwd_impl", "_gdn2_core_w6_fwd_impl"):
                prev_impl = getattr(_gdn2_mod, impl_nm, None)
                if callable(prev_impl):
                    ab_g = [True]
                    try:
                        gdn_sig = inspect.signature(prev_impl)
                    except (TypeError, ValueError):
                        gdn_sig = None

                    def _make_gdn2_shim(p_fn: Any, a_box: list[bool], sig_obj: inspect.Signature | None):
                        def _gdn2_shim(*args: Any, **kwargs: Any):
                            res = p_fn(*args, **kwargs)
                            if (not a_box[0]) or (not isinstance(res, tuple)) or len(res) < 9:
                                return res
                            init_st = args[11] if len(args) >= 12 else kwargs.get("init_state")
                            if init_st is None and sig_obj is not None:
                                with contextlib.suppress(TypeError):
                                    ba = sig_obj.bind_partial(*args, **kwargs)
                                    for cand_nm in ("init_state", "init_st"):
                                        if cand_nm in ba.arguments:
                                            init_st = ba.arguments[cand_nm]
                                            break
                            if init_st is None:
                                return res
                            eff_init = res[8]
                            fixed = _clone_if_aliases_input(eff_init, init_st)
                            if fixed is eff_init:
                                return res
                            return (*res[:8], fixed, *res[9:])

                        return _gdn2_shim

                    _attach(_gdn2_mod, impl_nm, _make_gdn2_shim(prev_impl, ab_g, gdn_sig), f"gdn2.{impl_nm}", ab_g)

        # 2. `Seam A1` Universal Order-Independent `V-RMSNorm`:
        #    Hook `attention_3d._apply_v_rmsnorm` (skipping when already normalized in `_TLS.vnorm_done_stack`),
        #    PLUS `FusedPrepFlashAttention3D`, `AsymKVFlashAttention3D`, `FusedAsymKVFlashAttention3D`,
        #    `S15`, and `G26-A` so every raw-V consumer normalizes V ONCE before `v0_resid` in ANY install order!
        try:
            from second_opt.vos import attention_3d as _a3d_mod
        except Exception:
            _a3d_mod = None  # type: ignore[assignment]

        if _a3d_mod is not None and callable(getattr(_a3d_mod, "_apply_v_rmsnorm", None)):
            prev_vnorm = _a3d_mod._apply_v_rmsnorm
            ab_vn = [True]

            def _vnorm_shim(v: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
                if not ab_vn[0]:
                    return prev_vnorm(v, eps)
                stack: list[tuple[int, list[bool] | None]] | None = getattr(_TLS, "vnorm_call_stack", None)
                if stack:
                    box = stack[-1][1]
                    if box is None:
                        return prev_vnorm(v, eps)
                    if box[0]:
                        box[1] = True
                        return v
                    box[0] = True
                    box[1] = True
                    if v.is_complex() or (not v.is_floating_point()):
                        return prev_vnorm(v, eps)
                    return g28a_v_rmsnorm(v, float(eps))
                if int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) <= 0:
                    return prev_vnorm(v, eps)
                if v.is_complex() or (not v.is_floating_point()):
                    return prev_vnorm(v, eps)
                return g28a_v_rmsnorm(v, float(eps))

            _attach(_a3d_mod, "_apply_v_rmsnorm", _vnorm_shim, "attention_3d._apply_v_rmsnorm", ab_vn)

            fa_base_cls = getattr(_a3d_mod, "FlashAttention3D", None)
            prev_base_qkv = fa_base_cls.__dict__.get("_forward_from_qkv") if isinstance(fa_base_cls, type) else None
            if fa_base_cls is not None and callable(prev_base_qkv):
                ab_bqkv = [True]

                def _base_fa3d_qkv_uninstalled_guard(self_fa: Any, *a: Any, **kw: Any):
                    if (
                        not ab_bqkv[0]
                        or int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0
                        or _is_g28a_module_installed(self_fa)
                    ):
                        return prev_base_qkv(self_fa, *a, **kw)
                    with _suspend_vnorm_gate_scope():
                        return prev_base_qkv(self_fa, *a, **kw)

                _attach(
                    fa_base_cls,
                    "_forward_from_qkv",
                    _base_fa3d_qkv_uninstalled_guard,
                    "FlashAttention3D._forward_from_qkv",
                    ab_bqkv,
                )

        # `Astra v3 P1 #1`: `AsymKVFlashAttention3D.forward` projects & consumes `v` directly in `forward` (no `_forward_from_asym_qkv`)!
        try:
            from gb300_speedup_lab.compile_stem import arch_speedups as _arch_mod

            _asym_cls = getattr(_arch_mod, "AsymKVFlashAttention3D", None)
        except Exception:
            _arch_mod = None  # type: ignore[assignment]
            _asym_cls = None

        if isinstance(_asym_cls, type) and "forward" in _asym_cls.__dict__:
            prev_asym_fwd = _asym_cls.__dict__["forward"]
            ab_asym_fwd = [True]

            def _asymkv_fa3d_vnorm_forward(
                self_fa: Any,
                x: torch.Tensor,
                *,
                grid_thw: tuple[int, int, int] | None = None,
                is_causal: bool | None = None,
                attn_mask: torch.Tensor | None = None,
                n_prefix_tokens: int = 0,
                external_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
                return_kv: bool = False,
                v0_resid: torch.Tensor | None = None,
                v_resid_lambda: torch.Tensor | float | None = None,
            ):
                if (
                    (not ab_asym_fwd[0])
                    or (type(self_fa) is not _asym_cls)
                    or (not _is_g28a_module_installed(self_fa))
                    or (not bool(getattr(self_fa, "use_v_rmsnorm", False)))
                ):
                    return prev_asym_fwd(
                        self_fa,
                        x,
                        grid_thw=grid_thw,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        n_prefix_tokens=n_prefix_tokens,
                        external_kv=external_kv,
                        return_kv=return_kv,
                        v0_resid=v0_resid,
                        v_resid_lambda=v_resid_lambda,
                    )
                is_5d = x.ndim == 5
                if is_5d:
                    B, T, H, W, C_in = x.shape
                    L = T * H * W
                    x_flat = x.reshape(B, L, C_in)
                    thw: tuple[int, int, int] | None = (T, H, W)
                elif x.ndim == 3:
                    B, L, C_in = x.shape
                    thw = grid_thw
                    x_flat = x
                else:
                    raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got {tuple(x.shape)}")
                causal_flag = self_fa.is_causal if is_causal is None else bool(is_causal)
                if (
                    external_kv is not None
                    or thw is None
                    or thw[0] <= 1
                    or thw[1] < 2
                    or thw[2] < 2
                    or causal_flag
                    or attn_mask is not None
                ):
                    return prev_asym_fwd(
                        self_fa,
                        x,
                        grid_thw=grid_thw,
                        is_causal=is_causal,
                        attn_mask=attn_mask,
                        n_prefix_tokens=n_prefix_tokens,
                        external_kv=external_kv,
                        return_kv=return_kv,
                        v0_resid=v0_resid,
                        v_resid_lambda=v_resid_lambda,
                    )
                if C_in != self_fa.d_in:
                    raise ValueError(f"Expected input channels C_in={self_fa.d_in}, got {C_in}")
                Ti, Hi, Wi = int(thw[0]), int(thw[1]), int(thw[2])
                R = int(n_prefix_tokens)
                if L != R + Ti * Hi * Wi:
                    raise ValueError(f"L={L} does not match n_prefix_tokens={R} + grid_thw={thw}")
                if self_fa.wk is None or self_fa.wv is None:
                    raise ValueError("external_kv=(k, v) is required when has_kv_proj=False")
                use_triton = (self_fa.backend != "pytorch") and bool(getattr(_arch_mod, "_ATTN_HAS_TRITON", False)) and x_flat.is_cuda
                norm_rope_fn = getattr(_arch_mod, "_apply_norm_and_3d_rope")

                q = self_fa.wq(x_flat).view(B, L, self_fa.n_heads, self_fa.head_dim)
                x_sp = (x_flat[:, R:] if R > 0 else x_flat).view(B, Ti, Hi, Wi, C_in)
                x_t0 = x_sp[:, 0].reshape(B, Hi * Wi, C_in)
                x_rest_pooled, H_kv, W_kv = self_fa._pool_rest_frames(x_sp[:, 1:])
                if R > 0:
                    x_kv = torch.cat([x_flat[:, :R], x_t0, x_rest_pooled], dim=1).contiguous()
                else:
                    x_kv = torch.cat([x_t0, x_rest_pooled], dim=1).contiguous()
                L_kv = int(x_kv.shape[1])

                k = self_fa.wk(x_kv).view(B, L_kv, self_fa.n_kv_heads, self_fa.head_dim)
                v = self_fa.wv(x_kv).view(B, L_kv, self_fa.n_kv_heads, self_fa.head_dim)

                if self_fa.use_3d_rope:
                    cos_q, sin_q = self_fa._get_rope((Ti, Hi, Wi), x_flat.device, t_offset=0)
                    cos_k, sin_k = self_fa._get_asym_kv_rope((Ti, Hi, Wi), (H_kv, W_kv), x_flat.device)
                    q = norm_rope_fn(q, self_fa.q_norm_w, cos_q, sin_q, self_fa.rms_norm_eps, use_triton, R)
                    k = norm_rope_fn(k, self_fa.k_norm_w, cos_k, sin_k, self_fa.rms_norm_eps, use_triton, R)
                elif self_fa.use_qk_norm:
                    q = norm_rope_fn(q, self_fa.q_norm_w, None, None, self_fa.rms_norm_eps, use_triton)
                    k = norm_rope_fn(k, self_fa.k_norm_w, None, None, self_fa.rms_norm_eps, use_triton)

                # Normalize `v` ONCE BEFORE `v0_resid` mixing (`Astra v3 P1 #1`)!
                v = g28a_v_rmsnorm(v, float(getattr(self_fa, "rms_norm_eps", 1e-6)))
                _stat("fa3d_s15_vnorm_pre")

                if v0_resid is not None:
                    if v_resid_lambda is None:
                        v = (0.5 * v.float() + 0.5 * v0_resid.float()).to(v.dtype)
                    else:
                        if isinstance(v_resid_lambda, torch.Tensor):
                            lam = torch.sigmoid(v_resid_lambda.float())
                            if lam.ndim == 0:
                                lam = lam.view(1, 1, 1, 1)
                            elif lam.ndim == 1:
                                if lam.shape[0] == self_fa.n_kv_heads:
                                    lam = lam.view(1, 1, self_fa.n_kv_heads, 1)
                                elif lam.shape[0] == 1:
                                    lam = lam.view(1, 1, 1, 1)
                                else:
                                    raise ValueError(
                                        f"v_resid_lambda 1D length {lam.shape[0]} must be 1 or n_kv_heads={self_fa.n_kv_heads}"
                                    )
                        else:
                            lam = torch.sigmoid(
                                torch.tensor(float(v_resid_lambda), device=v.device, dtype=torch.float32)
                            ).view(1, 1, 1, 1)
                        v = ((1.0 - lam) * v.float() + lam * v0_resid.float()).to(v.dtype)

                attn_out = F.scaled_dot_product_attention(
                    q.transpose(1, 2),
                    k.transpose(1, 2),
                    v.transpose(1, 2),
                    attn_mask=None,
                    is_causal=False,
                    enable_gqa=self_fa.enable_gqa,
                )
                attn_out = attn_out.transpose(1, 2).reshape(B, L, self_fa.d_attn)
                out = self_fa.wo(attn_out) if self_fa.wo is not None else attn_out
                if is_5d:
                    out_dim = self_fa.d_model if self_fa.wo is not None else self_fa.d_attn
                    out = out.view(B, Ti, Hi, Wi, out_dim)
                if return_kv:
                    return out, (k, v)
                return out

            _attach(_asym_cls, "forward", _asymkv_fa3d_vnorm_forward, "AsymKVFlashAttention3D.forward", ab_asym_fwd)

        for cls_mod_nm, cls_nm, meth_nm, is_asym_m in (
            ("gb300_speedup_lab.fp8_trunk.fa3d_fused_prep", "FusedPrepFlashAttention3D", "_forward_from_qkv", False),
            ("gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8", "FusedAsymKVFlashAttention3D", "_forward_from_asym_qkv", True),
        ):
            try:
                c_mod = __import__(cls_mod_nm, fromlist=[cls_nm])
                c_cls = getattr(c_mod, cls_nm, None)
            except Exception:
                c_cls = None
            if c_cls is not None and meth_nm in c_cls.__dict__:
                prev_m = c_cls.__dict__[meth_nm]
                ab_cm = [True]

                def _make_cls_vnorm_wrap(p_fn: Any, a_box: list[bool], asym_flag: bool):
                    if not asym_flag:
                        def _wrapped_qkv(
                            self_fa: Any,
                            q_flat: torch.Tensor,
                            k_flat: torch.Tensor,
                            v_flat: torch.Tensor,
                            *,
                            B: int,
                            L: int,
                            thw: tuple[int, int, int] | None = None,
                            attn_mask: Any = None,
                            n_prefix_tokens: int = 0,
                            **kw: Any,
                        ):
                            if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                                return p_fn(
                                    self_fa, q_flat, k_flat, v_flat,
                                    B=B, L=L, thw=thw, attn_mask=attn_mask, n_prefix_tokens=n_prefix_tokens, **kw
                                )
                            if "bhld_wo_fn" in kw and kw["bhld_wo_fn"] is not None:
                                kw = dict(kw)
                                kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw["bhld_wo_fn"])
                            am = _reconcile_asym_causal_mask(
                                attn_mask, L_q=int(L), L_kv=int(k_flat.shape[1]), thw=thw,
                                n_prefix_tokens=n_prefix_tokens, device=q_flat.device
                            )
                            with _vnorm_call_gate(self_fa, v_flat, B=int(B), L_kv=int(k_flat.shape[1])) as v_eff:
                                return p_fn(
                                    self_fa, q_flat, k_flat, v_eff,
                                    B=B, L=L, thw=thw, attn_mask=am, n_prefix_tokens=n_prefix_tokens, **kw
                                )
                        return _wrapped_qkv

                    def _wrapped_asym(
                        self_fa: Any,
                        q: torch.Tensor,
                        k: torch.Tensor,
                        v: torch.Tensor,
                        *,
                        B: int,
                        **kw: Any,
                    ):
                        if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                            return p_fn(self_fa, q, k, v, B=B, **kw)
                        if "bhld_wo_fn" in kw and kw["bhld_wo_fn"] is not None:
                            kw = dict(kw)
                            kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw["bhld_wo_fn"])
                        with _vnorm_call_gate(self_fa, v, B=int(B), L_kv=int(k.shape[1])) as v_eff:
                            return p_fn(self_fa, q, k, v_eff, B=B, **kw)

                    return _wrapped_asym

                _attach(
                    c_cls,
                    meth_nm,
                    _make_cls_vnorm_wrap(prev_m, ab_cm, is_asym_m),
                    f"{cls_nm}.{meth_nm}",
                    ab_cm,
                )

        # Hook `S15` & `G26-A` builders preserving exact `(q, k, v)` / `(q_in, k_in, v_in)` signatures (`Astra v3 P1 #3`)!
        try:
            from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15_mod
        except Exception:
            _s15_mod = None  # type: ignore[assignment]

        if _s15_mod is not None:
            for s15_nm, is_asym_s in (("_s15_generic_forward_from_qkv", False), ("_s15_asym_forward_from_qkv", True)):
                if callable(getattr(_s15_mod, s15_nm, None)):
                    prev_s15 = getattr(_s15_mod, s15_nm)
                    ab_s15 = [True]

                    def _make_s15_wrap(p_fn: Any, a_box: list[bool], asym_f: bool):
                        if asym_f:
                            def _s15_asym_wrapped(
                                self_fa: Any,
                                q: torch.Tensor,
                                k: torch.Tensor,
                                v: torch.Tensor,
                                *args: Any,
                                **kw: Any,
                            ):
                                if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                                    return p_fn(self_fa, q, k, v, *args, **kw)
                                if "bhld_wo_fn" in kw and kw["bhld_wo_fn"] is not None:
                                    kw = dict(kw)
                                    kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw["bhld_wo_fn"])
                                Bi = int(kw.get("B", q.shape[0]))
                                with _vnorm_call_gate(self_fa, v, B=Bi, L_kv=int(k.shape[1])) as v_eff:
                                    if v_eff is not v:
                                        _stat("fa3d_s15_vnorm_pre")
                                    return p_fn(self_fa, q, k, v_eff, *args, **kw)

                            return _s15_asym_wrapped

                        def _s15_gen_wrapped(
                            self_fa: Any,
                            q_in: torch.Tensor,
                            k_in: torch.Tensor,
                            v_in: torch.Tensor,
                            *args: Any,
                            **kw: Any,
                        ):
                            if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                                return p_fn(self_fa, q_in, k_in, v_in, *args, **kw)
                            kw_c = dict(kw)
                            if "bhld_wo_fn" in kw_c and kw_c["bhld_wo_fn"] is not None:
                                kw_c["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw_c["bhld_wo_fn"])
                            Bi = int(kw_c.get("B", q_in.shape[0]))
                            if "attn_mask" in kw_c:
                                kw_c["attn_mask"] = _reconcile_asym_causal_mask(
                                    kw_c.get("attn_mask"),
                                    L_q=int(kw_c.get("L", q_in.shape[1])),
                                    L_kv=int(k_in.shape[1]),
                                    thw=kw_c.get("thw"),
                                    n_prefix_tokens=int(kw_c.get("n_prefix_tokens", 0)),
                                    device=q_in.device,
                                )
                            with _vnorm_call_gate(self_fa, v_in, B=Bi, L_kv=int(k_in.shape[1])) as v_eff:
                                if v_eff is not v_in:
                                    _stat("fa3d_s15_vnorm_pre")
                                return p_fn(self_fa, q_in, k_in, v_eff, *args, **kw_c)

                        return _s15_gen_wrapped

                    _attach(_s15_mod, s15_nm, _make_s15_wrap(prev_s15, ab_s15, is_asym_s), f"s15.{s15_nm}", ab_s15)

        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_fp8sdpa_bwd_pad128_sm103 as _g26a_mod
        except Exception:
            _g26a_mod = None  # type: ignore[assignment]

        if _g26a_mod is not None:
            for g26_nm, is_asym_g in (
                ("_make_g26_fa3d_forward_from_qkv", False),
                ("_make_g26_asym_fa3d_forward_from_qkv", True),
            ):
                if callable(getattr(_g26a_mod, g26_nm, None)):
                    prev_mk = getattr(_g26a_mod, g26_nm)
                    ab_g26 = [True]

                    def _make_g26_factory_wrap(p_mk: Any, a_box: list[bool], asym_f: bool):
                        def _factory(*f_args: Any, **f_kw: Any):
                            inner_fn = p_mk(*f_args, **f_kw)

                            if asym_f:
                                def _g26_asym_vnorm_aware(
                                    self_fa: Any,
                                    q: torch.Tensor,
                                    k: torch.Tensor,
                                    v: torch.Tensor,
                                    *args: Any,
                                    **kw: Any,
                                ):
                                    if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                                        return inner_fn(self_fa, q, k, v, *args, **kw)
                                    if "bhld_wo_fn" in kw and kw["bhld_wo_fn"] is not None:
                                        kw = dict(kw)
                                        kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw["bhld_wo_fn"])
                                    Bi = int(kw.get("B", q.shape[0]))
                                    with _vnorm_call_gate(self_fa, v, B=Bi, L_kv=int(k.shape[1])) as v_eff:
                                        if v_eff is not v:
                                            _stat("fa3d_s15_vnorm_pre")
                                        return inner_fn(self_fa, q, k, v_eff, *args, **kw)

                                return _g26_asym_vnorm_aware

                            def _g26_gen_vnorm_aware(
                                self_fa: Any,
                                q_in: torch.Tensor,
                                k_in: torch.Tensor,
                                v_in: torch.Tensor,
                                *args: Any,
                                **kw: Any,
                            ):
                                if (not a_box[0]) or (not _is_g28a_module_installed(self_fa)):
                                    return inner_fn(self_fa, q_in, k_in, v_in, *args, **kw)
                                kw_c = dict(kw)
                                if "bhld_wo_fn" in kw_c and kw_c["bhld_wo_fn"] is not None:
                                    kw_c["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(kw_c["bhld_wo_fn"])
                                Bi = int(kw_c.get("B", q_in.shape[0]))
                                if "attn_mask" in kw_c:
                                    kw_c["attn_mask"] = _reconcile_asym_causal_mask(
                                        kw_c.get("attn_mask"),
                                        L_q=int(kw_c.get("L", q_in.shape[1])),
                                        L_kv=int(k_in.shape[1]),
                                        thw=kw_c.get("thw"),
                                        n_prefix_tokens=int(kw_c.get("n_prefix_tokens", 0)),
                                        device=q_in.device,
                                    )
                                with _vnorm_call_gate(self_fa, v_in, B=Bi, L_kv=int(k_in.shape[1])) as v_eff:
                                    if v_eff is not v_in:
                                        _stat("fa3d_s15_vnorm_pre")
                                    return inner_fn(self_fa, q_in, k_in, v_eff, *args, **kw_c)

                            return _g26_gen_vnorm_aware

                        return _factory

                    _attach(_g26a_mod, g26_nm, _make_g26_factory_wrap(prev_mk, ab_g26, is_asym_g), f"g26a.{g26_nm}", ab_g26)

        # 3. `U-FV3-2/3` + `U-FV3-1` on `second_opt.vos.models`:
        try:
            from second_opt.vos import models as _vos_models
        except Exception:
            _vos_models = None  # type: ignore[assignment]

        if _vos_models is not None:
            # Pre-warm lazy `_FUSED_GN_CHECKED` / `_CORR_KERNELS_CHECKED` booleans so cold `torch.compile` never recompiles!
            for warm_nm in ("_get_fused_gn", "_get_corr_kernels"):
                w_fn = getattr(_vos_models, warm_nm, None)
                if callable(w_fn):
                    with contextlib.suppress(Exception):
                        w_fn()

            for c_cls_nm in ("DecoderIterCorr2Pass", "SelfBootstrappedMultiFrameBank"):
                c_mod_cls = getattr(_vos_models, c_cls_nm, None)
                prev_c_fwd = getattr(c_mod_cls, "forward", None) if c_mod_cls is not None else None
                if c_mod_cls is not None and callable(prev_c_fwd):
                    ab_cfwd = [True]

                    def _make_corrupt_cls_fwd(p_fwd: Any, a_box: list[bool]):
                        def _corrupt_cls_fwd(self_cm: Any, *a: Any, **kw: Any):
                            if not a_box[0]:
                                return p_fwd(self_cm, *a, **kw)
                            with _corrupt_owner_scope(_is_g28a_module_installed(self_cm)):
                                return p_fwd(self_cm, *a, **kw)

                        return _corrupt_cls_fwd

                    _attach(c_mod_cls, "forward", _make_corrupt_cls_fwd(prev_c_fwd, ab_cfwd), f"{c_cls_nm}.forward", ab_cfwd)

            prev_ic2_c = getattr(_vos_models, "_corrupt_ic2_pass1_probs", None)
            if callable(prev_ic2_c):
                ab_ic2 = [True]

                def _ic2_corrupt_shim(
                    p1_bt: torch.Tensor,
                    prob_buf: torch.Tensor | float | None,
                    *,
                    noise_std: float = 1.0,
                ) -> torch.Tensor:
                    if (not ab_ic2[0]) or (not _is_corrupt_call_owned(prob_buf)):
                        return prev_ic2_c(p1_bt, prob_buf, noise_std=noise_std)
                    if prob_buf is None or int(p1_bt.shape[1]) <= 1:
                        return prev_ic2_c(p1_bt, None, noise_std=noise_std)
                    if not torch.compiler.is_compiling():
                        is_z = _lookup_eager_prob_is_zero(prob_buf, exec_device=p1_bt.device)
                        if is_z is True:
                            return prev_ic2_c(p1_bt, None, noise_std=noise_std)
                        # Both `is_z is False` and `is_z is None` (externally mutable / sync-debug / capture) use
                        # pure device-side tensor selection (`0` `torch.cond`, `0` `aten::item`! `Astra v3 P1 #6, #7`):
                        return prev_ic2_c(p1_bt, prob_buf, noise_std=noise_std)
                    if isinstance(prob_buf, (int, float)):
                        if not (float(prob_buf) > 0.0):
                            return prev_ic2_c(p1_bt, None, noise_std=noise_std)
                        return prev_ic2_c(p1_bt, prob_buf, noise_std=noise_std)
                    # `torch.compile` branch: `torch.cond` under `no_grad()` -> 1 graph, 0 RNG at `prob == 0`!
                    # Normalize all branch inputs & outputs to `contiguous_format` so `B=1` `channels_last` singleton-channel
                    # strides `(T*H*W, H*W, 1, W, 1)` match `torch.cat` strides `(T*H*W, H*W, H*W, W, 1)`!
                    with torch.no_grad():
                        p1_clean = p1_bt.detach().float().clone(memory_format=torch.contiguous_format)
                        pb_in = prob_buf.detach().to(device=p1_bt.device, dtype=torch.float32).reshape(()).clone()
                        pred = pb_in > 0.0

                        def _t_ic2(x_c: torch.Tensor, pb_c: torch.Tensor) -> torch.Tensor:
                            return prev_ic2_c(x_c, pb_c, noise_std=float(noise_std)).clone(
                                memory_format=torch.contiguous_format
                            )

                        def _f_ic2(x_c: torch.Tensor, _pb_c: torch.Tensor) -> torch.Tensor:
                            return x_c.clone(memory_format=torch.contiguous_format)

                        return torch.cond(pred, _t_ic2, _f_ic2, (p1_clean, pb_in))

                _attach(_vos_models, "_corrupt_ic2_pass1_probs", _ic2_corrupt_shim, "models._corrupt_ic2_pass1_probs", ab_ic2)

            prev_mf_c = getattr(_vos_models, "_corrupt_mfbank_memory", None)
            if callable(prev_mf_c):
                ab_mfc = [True]

                def _mf_corrupt_shim(
                    mid_mask_logits: torch.Tensor,
                    m0_area: torch.Tensor,
                    m0_max: torch.Tensor,
                    conf: torch.Tensor,
                    t_prev_idx: torch.Tensor,
                    t_best_idx: torch.Tensor,
                    prob_buf: torch.Tensor | float | None,
                    *,
                    grid_yx: torch.Tensor,
                    noise_std: float = 1.0,
                    fp_blob_prob: float = 0.25,
                    return_keep_prev: bool = False,
                ):
                    if (not ab_mfc[0]) or (not _is_corrupt_call_owned(prob_buf)):
                        return prev_mf_c(
                            mid_mask_logits, m0_area, m0_max, conf, t_prev_idx, t_best_idx, prob_buf,
                            grid_yx=grid_yx, noise_std=noise_std, fp_blob_prob=fp_blob_prob,
                            return_keep_prev=return_keep_prev,
                        )
                    B_i, T_i = int(mid_mask_logits.shape[0]), int(mid_mask_logits.shape[1])
                    if prob_buf is None or T_i <= 1:
                        return prev_mf_c(
                            mid_mask_logits, m0_area, m0_max, conf, t_prev_idx, t_best_idx, None,
                            grid_yx=grid_yx, noise_std=noise_std, fp_blob_prob=fp_blob_prob,
                            return_keep_prev=return_keep_prev,
                        )
                    if not torch.compiler.is_compiling():
                        is_z = _lookup_eager_prob_is_zero(prob_buf, exec_device=mid_mask_logits.device)
                        if is_z is True:
                            return prev_mf_c(
                                mid_mask_logits, m0_area, m0_max, conf, t_prev_idx, t_best_idx, None,
                                grid_yx=grid_yx, noise_std=noise_std, fp_blob_prob=fp_blob_prob,
                                return_keep_prev=return_keep_prev,
                            )
                        return prev_mf_c(
                            mid_mask_logits, m0_area, m0_max, conf, t_prev_idx, t_best_idx, prob_buf,
                            grid_yx=grid_yx, noise_std=noise_std, fp_blob_prob=fp_blob_prob,
                            return_keep_prev=return_keep_prev,
                        )
                    if isinstance(prob_buf, (int, float)):
                        eff_pb = None if (not (float(prob_buf) > 0.0)) else prob_buf
                        return prev_mf_c(
                            mid_mask_logits, m0_area, m0_max, conf, t_prev_idx, t_best_idx, eff_pb,
                            grid_yx=grid_yx, noise_std=noise_std, fp_blob_prob=fp_blob_prob,
                            return_keep_prev=return_keep_prev,
                        )
                    # `torch.compile` branch: detached `torch.cond` + differentiable `conf.dtype`-preserving gather (`Astra P1-5`)!
                    with torch.no_grad():
                        ml_in = mid_mask_logits.detach().clone(memory_format=torch.contiguous_format)
                        m0_pair = torch.stack([m0_area.detach(), m0_max.detach()], dim=1).clone(
                            memory_format=torch.contiguous_format
                        )
                        cf_ones = torch.ones((B_i, T_i), device=mid_mask_logits.device, dtype=torch.float32)
                        tp_in = t_prev_idx.detach().clone(memory_format=torch.contiguous_format)
                        tb_in = t_best_idx.detach().clone(memory_format=torch.contiguous_format)
                        pb_in = prob_buf.detach().to(device=mid_mask_logits.device, dtype=torch.float32).reshape(()).clone()
                        gyx_in = grid_yx.detach().clone(memory_format=torch.contiguous_format)
                        pred = pb_in > 0.0

                        def _t_mf(ml: torch.Tensor, mp: torch.Tensor, c1: torch.Tensor, tp: torch.Tensor, tb: torch.Tensor, pb: torch.Tensor, gyx: torch.Tensor):
                            m_m, t_p, t_b, kp, kb, _ = prev_mf_c(
                                ml, mp[:, 0], mp[:, 1], c1, tp, tb, pb,
                                grid_yx=gyx, noise_std=float(noise_std), fp_blob_prob=float(fp_blob_prob), return_keep_prev=True,
                            )
                            return (
                                m_m.clone(memory_format=torch.contiguous_format),
                                t_p.clone(memory_format=torch.contiguous_format),
                                t_b.clone(memory_format=torch.contiguous_format),
                                kp.clone(memory_format=torch.contiguous_format),
                                kb.clone(memory_format=torch.contiguous_format),
                            )

                        def _f_mf(ml: torch.Tensor, mp: torch.Tensor, c1: torch.Tensor, tp: torch.Tensor, tb: torch.Tensor, _pb: torch.Tensor, gyx: torch.Tensor):
                            m_m, t_p, t_b, kp, kb, _ = prev_mf_c(
                                ml, mp[:, 0], mp[:, 1], c1, tp, tb, None,
                                grid_yx=gyx, noise_std=float(noise_std), fp_blob_prob=float(fp_blob_prob), return_keep_prev=True,
                            )
                            return (
                                m_m.clone(memory_format=torch.contiguous_format),
                                t_p.clone(memory_format=torch.contiguous_format),
                                t_b.clone(memory_format=torch.contiguous_format),
                                kp.clone(memory_format=torch.contiguous_format),
                                kb.clone(memory_format=torch.contiguous_format),
                            )

                        m_mem, t_prev_out, t_best_out, keep_prev, keep_best = torch.cond(
                            pred, _t_mf, _f_mf, (ml_in, m0_pair, cf_ones, tp_in, tb_in, pb_in, gyx_in)
                        )
                    w_prev = torch.gather(conf, 1, t_prev_out).square().view(B_i, T_i, 1, 1) * keep_prev.to(dtype=conf.dtype)
                    w_best = torch.gather(conf, 1, t_best_out).square().view(B_i, T_i, 1, 1) * keep_best.to(dtype=conf.dtype)
                    if return_keep_prev:
                        return m_mem, t_prev_out, t_best_out, w_prev, w_best, keep_prev
                    return m_mem, t_prev_out, t_best_out, w_prev, w_best

                _attach(_vos_models, "_corrupt_mfbank_memory", _mf_corrupt_shim, "models._corrupt_mfbank_memory", ab_mfc)

            # `U-FV3-1`: Class-level refcounted shim on `VOSHybridBlock._get_block_causal_mask`
            vhb_cls = getattr(_vos_models, "VOSHybridBlock", None)
            prev_bcm = getattr(vhb_cls, "_get_block_causal_mask", None) if vhb_cls is not None else None
            if vhb_cls is not None and callable(prev_bcm):
                ab_bcm = [True]
                bcm_has_n_prefix = _callable_accepts_kwarg(prev_bcm, "n_prefix_tokens")
                bcm_has_kv_hw = _callable_accepts_kwarg(prev_bcm, "kv_hw")

                def _call_prev_bcm(b_obj: Any, t_v: int, hw_v: int, d_v: Any, r_v: int, k_v: int | None) -> Any:
                    kw_b: dict[str, Any] = {}
                    if bcm_has_n_prefix:
                        kw_b["n_prefix_tokens"] = r_v
                    elif int(r_v) != 0 and int(t_v) >= 1:
                        khw_fb = int(hw_v) if k_v is None else int(k_v)
                        return _build_ufv3_1_asym_causal_mask(int(t_v), int(hw_v), khw_fb, int(r_v), torch.device(d_v))
                    if bcm_has_kv_hw:
                        kw_b["kv_hw"] = k_v
                    return prev_bcm(b_obj, t_v, hw_v, d_v, **kw_b)

                def _vhb_block_causal_mask_shim(
                    self_blk: Any,
                    T: int,
                    HW: int,
                    device: torch.device | str,
                    *,
                    n_prefix_tokens: int = 0,
                    kv_hw: int | None = None,
                ) -> torch.Tensor:
                    dev_obj = torch.device(device)
                    if (
                        (not ab_bcm[0])
                        or (type(self_blk) is not vhb_cls)
                        or (
                            not _is_g28a_module_installed(self_blk)
                            and not _is_g28a_module_installed(getattr(self_blk, "mixer", None))
                        )
                    ):
                        return _call_prev_bcm(self_blk, T, HW, dev_obj, n_prefix_tokens, kv_hw)
                    Ti, HWi, R = int(T), int(HW), int(n_prefix_tokens)
                    khw = HWi if kv_hw is None else int(kv_hw)
                    if Ti < 1:
                        return _mark_trusted_block_causal_mask(
                            _call_prev_bcm(self_blk, T, HW, dev_obj, n_prefix_tokens, kv_hw)
                        )
                    from torch._guards import detect_fake_mode

                    in_fake_or_compile = torch.compiler.is_compiling() or (detect_fake_mode() is not None)
                    # `Astra v3 P1 #5`: Check `FakeTensorMode` / `is_compiling` BEFORE delegating symmetric masks to `prev_bcm`!
                    if in_fake_or_compile:
                        return _build_ufv3_1_asym_causal_mask(Ti, HWi, khw, R, dev_obj)
                    mx_bcm = getattr(self_blk, "mixer", None)
                    if mx_bcm is not None:
                        _ = _pop_live_asym_thw_for_mixer(mx_bcm, skip_frames=2)
                    if kv_hw is None or khw == HWi:
                        sym_mask = _call_prev_bcm(self_blk, T, HW, dev_obj, n_prefix_tokens, kv_hw)
                        # `Astra v6 P1 #8` + `Astra v7 P1-2` (`#3206`): Validate BOTH tagged AND pre-install untagged
                        # symmetric cache entries against `.zero_()` in-place mutations BEFORE stamping trusted provenance!
                        if isinstance(sym_mask, torch.Tensor) and (not _is_fake_or_meta(sym_mask)):
                            if not _is_unmutated_trusted_fake_or_real_mask(sym_mask):
                                exp_sym = _build_ufv3_1_asym_causal_mask(Ti, HWi, HWi, R, dev_obj)
                                if (
                                    tuple(sym_mask.shape) != tuple(exp_sym.shape)
                                    or sym_mask.dtype != torch.bool
                                    or (not bool(torch.equal(sym_mask, exp_sym)))
                                ):
                                    sym_cache = getattr(self_blk, "_causal_mask_cache", None)
                                    if isinstance(sym_cache, dict):
                                        for k_s in [k for k, v in list(sym_cache.items()) if v is sym_mask]:
                                            sym_cache.pop(k_s, None)
                                    sym_mask = _call_prev_bcm(self_blk, T, HW, dev_obj, n_prefix_tokens, kv_hw)
                                    if (
                                        not isinstance(sym_mask, torch.Tensor)
                                        or tuple(sym_mask.shape) != tuple(exp_sym.shape)
                                        or sym_mask.dtype != torch.bool
                                        or (not bool(torch.equal(sym_mask, exp_sym)))
                                    ):
                                        sym_mask = exp_sym
                                _mark_trusted_block_causal_mask(sym_mask)
                        return sym_mask

                    dev_idx = _canonical_device_index(dev_obj)
                    key = ("g28a_asym", Ti, HWi, khw, R, dev_obj.type, dev_idx)
                    cache = getattr(self_blk, "_causal_mask_cache", None)
                    cacheable = isinstance(cache, dict)
                    mask = cache.get(key) if cacheable else None
                    # `Astra v5 P1 #1`: Validate saved provenance version on cache hits; rebuild fresh if mutated (`.zero_()`)!
                    if mask is not None and not _is_unmutated_trusted_fake_or_real_mask(mask):
                        if isinstance(cache, dict):
                            cache.pop(key, None)
                        mask = None
                    if mask is None:
                        mask = _build_ufv3_1_asym_causal_mask(Ti, HWi, khw, R, dev_obj)
                        if (
                            cacheable
                            and isinstance(cache, dict)
                            and (not _is_fake_or_meta(mask))
                            and (mask.numel() * mask.element_size() <= _MAX_CAUSAL_CACHE_BYTES)
                        ):
                            for old_k in [k for k in list(cache.keys()) if isinstance(k, tuple) and k[:1] == ("g28a_asym",)]:
                                cache.pop(old_k, None)
                            cache[key] = mask
                            with contextlib.suppress(TypeError):
                                refs_d: dict[int, tuple[weakref.ReferenceType[Any], Any]] = _GLOBAL_SHIMS["causal_cache_refs"]
                                bid = id(self_blk)

                                def _drop_blk_ref(_r: Any, _bid: int = bid) -> None:
                                    cur_e = refs_d.get(_bid)
                                    if cur_e is not None and cur_e[0] is _r:
                                        refs_d.pop(_bid, None)

                                refs_d[bid] = (weakref.ref(self_blk, _drop_blk_ref), key)
                    return mask

                _attach(vhb_cls, "_get_block_causal_mask", _vhb_block_causal_mask_shim, "VOSHybridBlock._get_block_causal_mask", ab_bcm)

        # 4. `Seam A5`: Preserve `build_walnut_h4k4_gen20d_criterion(device)` positional/keyword API & locked R6* `VOSLoss(v2)`!
        try:
            from second_opt.vos import loss_kernels_q4 as _lk_q4
            from second_opt.vos import loss_kernels_q4_gen20d as _so_g20d
            from gb300_speedup_lab.walnut_h4k4_lab import alf_and_query_mask_dropin as _alf_dropin

            q4_arg_names = tuple(getattr(_lk_q4._q4_band_vert_kernel, "arg_names", ()))
            needs_fv3_g20d = ("HAS_IGN" in q4_arg_names) and hasattr(_so_g20d, "VOSLossQ4Gen20D")
        except ImportError:
            _alf_dropin = None  # type: ignore[assignment]
            _so_g20d = None  # type: ignore[assignment]
            needs_fv3_g20d = False

        if needs_fv3_g20d and _alf_dropin is not None and _so_g20d is not None:
            prev_build_crit = getattr(_alf_dropin, "build_walnut_h4k4_gen20d_criterion", None)
            if callable(prev_build_crit):
                ab_crit = [True]

                def _fv3_build_gen20d_criterion(
                    device: torch.device | str = "cuda",
                    *,
                    base_criterion: nn.Module | None = None,
                ):
                    if not ab_crit[0]:
                        return prev_build_crit(device) if base_criterion is None else prev_build_crit(device, base_criterion=base_criterion)
                    from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion

                    dev_eff = torch.device(device)
                    base_c = (
                        base_criterion.to(dev_eff)
                        if base_criterion is not None
                        else build_walnut_vos_criterion(dev_eff)
                    )
                    return _so_g20d.VOSLossQ4Gen20D(base_c, device=dev_eff)

                _attach(
                    _alf_dropin,
                    "build_walnut_h4k4_gen20d_criterion",
                    _fv3_build_gen20d_criterion,
                    "alf_dropin.build_walnut_h4k4_gen20d_criterion",
                    ab_crit,
                )

        # 5. Companion order-independence hooks (`G27-A` `SwiGLUMLP`, `G25-B1` `IterCorr`, `G27-C` `CautiousAdamW`):
        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as _g27a_cmod
        except Exception:
            _g27a_cmod = None  # type: ignore[assignment]

        if _g27a_cmod is not None and callable(getattr(_g27a_cmod, "_has_any_hooks", None)):
            prev_g27a_hooks = _g27a_cmod._has_any_hooks
            ab_g27a_h = [True]

            def _g27a_nvfp4_aware_has_any_hooks(mod: nn.Module | None) -> bool:
                if ab_g27a_h[0] and mod is not None and _is_swiglu_nvfp4_guarded(mod):
                    return True
                return bool(prev_g27a_hooks(mod))

            _attach(_g27a_cmod, "_has_any_hooks", _g27a_nvfp4_aware_has_any_hooks, "g27a._has_any_hooks", ab_g27a_h)

        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as _g25_cmod
        except Exception:
            _g25_cmod = None  # type: ignore[assignment]

        if _g25_cmod is not None and callable(getattr(_g25_cmod, "_make_iter_corr_forward", None)):
            prev_g25_mk = _g25_cmod._make_iter_corr_forward
            ab_g25_mk = [True]

            def _g25_corrupt_aware_make_iter_corr(slot_state: list[Any], prev_is_g9: bool = False):
                orig_g25_fwd = prev_g25_mk(slot_state, prev_is_g9)

                def _g25_iter_corr_with_corrupt(
                    self_ic: Any,
                    f4_1: torch.Tensor,
                    prompt_mask: torch.Tensor | None,
                    occ_logits: torch.Tensor,
                    *,
                    B: int,
                    T: int,
                    ring_proto_fn: Any | None = None,
                ):
                    kw_ic: dict[str, Any] = {"B": B, "T": T}
                    if ring_proto_fn is not None:
                        kw_ic["ring_proto_fn"] = ring_proto_fn
                    if (
                        ab_g25_mk[0]
                        and bool(slot_state[1])
                        and _is_ic2_g25_corrupt_guarded(self_ic)
                        and int(T) > 1
                    ):
                        return _run_g28a_g25_iter_corr_fast(
                            self_ic,
                            f4_1,
                            prompt_mask,
                            occ_logits,
                            B=B,
                            T=T,
                            ring_proto_fn=ring_proto_fn,
                            fallback_fn=lambda: (
                                slot_state[0](self_ic, f4_1, prompt_mask, occ_logits, **kw_ic)
                                if (torch.compiler.is_compiling() and callable(slot_state[0]))
                                else orig_g25_fwd(self_ic, f4_1, prompt_mask, occ_logits, **kw_ic)
                            ),
                        )
                    if torch.compiler.is_compiling() and callable(slot_state[0]):
                        return slot_state[0](self_ic, f4_1, prompt_mask, occ_logits, **kw_ic)
                    return orig_g25_fwd(self_ic, f4_1, prompt_mask, occ_logits, **kw_ic)

                return _g25_iter_corr_with_corrupt

            _attach(_g25_cmod, "_make_iter_corr_forward", _g25_corrupt_aware_make_iter_corr, "g25._make_iter_corr_forward", ab_g25_mk)

        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_conv_okls_sm103 as _g27c_cmod
        except Exception:
            _g27c_cmod = None  # type: ignore[assignment]

        if _g27c_cmod is not None and callable(getattr(_g27c_cmod, "_make_g27_cadamw_launch_fast_kernels", None)):
            prev_g27c_mk = _g27c_cmod._make_g27_cadamw_launch_fast_kernels
            ab_g27c_mk = [True]

            def _g27c_fv3_aware_make_cadamw(ca_ref: Any, active_box: Any, slot_key: Any, sched_cache: Any):
                orig_g27c_fn = prev_g27c_mk(ca_ref, active_box, slot_key, sched_cache)

                def _g27c_fv3_aware_launch(self_ca: Any, plan: Any, *extra_args: Any, **extra_kw: Any) -> None:
                    if (
                        ab_g27c_mk[0]
                        and bool(active_box[0])
                        and _is_g28a_cadamw_installed(self_ca)
                        and _is_fv3_two_lane_plan(plan)
                    ):
                        # Delegate 2-lane FV3 plans down `_g27c._call_prev_method` (to `G28-A1`'s 2-lane kernel or native FV3)!
                        return _g27c_cmod._call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)
                    return orig_g27c_fn(self_ca, plan, *extra_args, **extra_kw)

                return _g27c_fv3_aware_launch

            _attach(
                _g27c_cmod,
                "_make_g27_cadamw_launch_fast_kernels",
                _g27c_fv3_aware_make_cadamw,
                "g27c._make_g27_cadamw_launch_fast_kernels",
                ab_g27c_mk,
            )

        # 6. `Astra P1-2`, `Astra v4 P1 #3`, & `Astra v5 P2`: `G28-A2` `_BlockMaskShim.__call__` + `_staircase_dispatch`
        # + LIFO stack-tracked `(T, H, W)` (`mixer=` & `fa=` kwargs, single-push re-entrancy guard, exception & uninstall cleanup!):
        for asym_mod_nm, asym_fn_nm in (
            ("second_opt.vos.nvfp4_qkv", "can_use_l2_rmsnorm_asym_qkv"),
            ("second_opt.vos.fp8_fused", "can_use_fused_rmsnorm_asym_qkv"),
        ):
            try:
                _asym_qkv_mod = __import__(asym_mod_nm, fromlist=[asym_fn_nm])
                _prev_can_asym = getattr(_asym_qkv_mod, asym_fn_nm, None)
            except Exception:
                _asym_qkv_mod = None
                _prev_can_asym = None
            if _asym_qkv_mod is not None and callable(_prev_can_asym):
                ab_caq = [True]

                def _make_can_asym_wrap(p_fn: Any, a_box: list[bool]):
                    def _can_asym_wrapped(*a: Any, **kw: Any):
                        call_kw = kw
                        if "fa" in kw and "mixer" not in kw and len(a) < 2:
                            call_kw = dict(kw)
                            call_kw["mixer"] = call_kw.pop("fa")
                        if not a_box[0]:
                            return p_fn(*a, **call_kw)
                        depth = int(getattr(_TLS, "asym_can_use_depth", 0))
                        _TLS.asym_can_use_depth = depth + 1
                        try:
                            res = p_fn(*a, **call_kw)
                        finally:
                            _TLS.asym_can_use_depth = depth
                        if depth == 0:
                            mx_arg = a[1] if len(a) >= 2 else call_kw.get("mixer")
                            thw_arg = call_kw.get("thw") if "thw" in call_kw else (a[3] if len(a) >= 4 else None)
                            if (
                                mx_arg is not None
                                and _is_g28a_module_installed(mx_arg)
                                and isinstance(thw_arg, (tuple, list))
                                and len(thw_arg) >= 3
                            ):
                                ti_p, gh_p, gw_p = int(thw_arg[0]), int(thw_arg[1]), int(thw_arg[2])
                                s_est_p = max(1, int(getattr(mx_arg, "asym_kv_stride", 2)))
                                # `#3206 P1-1`: ONLY push when `Ti > 1` AND `(gh // s_est) * (gw // s_est) == 0`
                                # (`kv_hw == 0` degenerate axis), so `0` entries are EVER pushed on positive-width steps!
                                push_ok = (ti_p > 1) and (gh_p > 0) and (gw_p > 0) and ((gh_p // s_est_p) * (gw_p // s_est_p) == 0)
                                owner_tok: _AsymFrameToken | None = None
                                if push_ok and not torch.compiler.is_compiling():
                                    with contextlib.suppress(Exception):
                                        caller_f: Any = sys._getframe(1)
                                        if caller_f is not None and caller_f.f_code.co_name == "_run_norm1_qkv_pending":
                                            blk_self = caller_f.f_locals.get("self")
                                            if (not bool(res)) or (
                                                blk_self is not None and not bool(getattr(blk_self, "causal_temporal", True))
                                            ):
                                                push_ok = False
                                            else:
                                                owner_tok = _attach_live_frame_token(caller_f.f_back)
                                        else:
                                            owner_tok = _attach_live_frame_token(caller_f)
                                if push_ok:
                                    _push_asym_thw_for_mixer(
                                        mx_arg,
                                        (ti_p, gh_p, gw_p),
                                        owner_tok,
                                    )
                        return res

                    return _can_asym_wrapped

                _attach(_asym_qkv_mod, asym_fn_nm, _make_can_asym_wrap(_prev_can_asym, ab_caq), f"{asym_mod_nm}.{asym_fn_nm}", ab_caq)

        for fused_mod_nm, fused_fn_nm in (
            ("second_opt.vos.nvfp4_qkv", "fused_add_rmsnorm_asym_q_nvfp4_kv_mxfp8"),
            ("second_opt.vos.nvfp4_qkv", "fused_add_rmsnorm_asym_kv_qkv_mxfp8"),
        ):
            try:
                _fq_mod = __import__(fused_mod_nm, fromlist=[fused_fn_nm])
                _prev_fq = getattr(_fq_mod, fused_fn_nm, None)
            except Exception:
                _fq_mod = None
                _prev_fq = None
            if _fq_mod is not None and callable(_prev_fq):
                ab_fq = [True]

                def _make_fused_asym_err_guard(p_fn: Any, a_box: list[bool]):
                    def _fused_asym_guarded(*a: Any, **kw: Any):
                        if not a_box[0]:
                            return p_fn(*a, **kw)
                        try:
                            return p_fn(*a, **kw)
                        except BaseException:
                            _discard_last_pushed_asym_thw_on_error()
                            raise

                    return _fused_asym_guarded

                _attach(_fq_mod, fused_fn_nm, _make_fused_asym_err_guard(_prev_fq, ab_fq), f"{fused_mod_nm}.{fused_fn_nm}", ab_fq)

        try:
            from gb300_speedup_lab.walnut_h4k4_lab import g28_live_kd_loss_and_128m_causal_sm103 as _g28a2_cmod
        except Exception:
            _g28a2_cmod = None  # type: ignore[assignment]

        prev_stair_disp = getattr(_g28a2_cmod, "_staircase_dispatch", None) if _g28a2_cmod is not None else None
        if _g28a2_cmod is not None and callable(prev_stair_disp):
            ab_sdisp = [True]

            def _g28a_staircase_dispatch_shim(
                mod_fa: Any,
                orig_sdpa: Any,
                q_sdpa: torch.Tensor,
                k_sdpa: torch.Tensor,
                v_sdpa: torch.Tensor,
                desc: Any,
                is_causal: bool,
                extra: dict[str, Any],
            ) -> torch.Tensor:
                if ab_sdisp[0] and _is_g28a_module_installed(mod_fa) and hasattr(desc, "shape"):
                    # Derive exact `khw` from actual projected `k_sdpa` length (`[B, H_kv, L_kv, D]`, `Astra v4 P1 #3`)!
                    desc = _reconcile_asym_causal_mask(
                        desc,
                        L_q=int(q_sdpa.shape[2]),
                        L_kv=int(k_sdpa.shape[2]),
                        thw=None,
                        n_prefix_tokens=int(getattr(desc, "R", 0)),
                        device=q_sdpa.device,
                    )
                return prev_stair_disp(mod_fa, orig_sdpa, q_sdpa, k_sdpa, v_sdpa, desc, is_causal, extra)

            _attach(_g28a2_cmod, "_staircase_dispatch", _g28a_staircase_dispatch_shim, "g28a2._staircase_dispatch", ab_sdisp)

        bms_cls = getattr(_g28a2_cmod, "_BlockMaskShim", None) if _g28a2_cmod is not None else None
        prev_bms_call = bms_cls.__dict__.get("__call__") if isinstance(bms_cls, type) else None
        if bms_cls is not None and callable(prev_bms_call):
            ab_bms = [True]

            def _g28a_bms_call_shim(
                self_shim: Any,
                T: int,
                HW: int,
                device: Any = None,
                *,
                n_prefix_tokens: int = 0,
                kv_hw: int | None = None,
            ) -> Any:
                if not ab_bms[0]:
                    return prev_bms_call(self_shim, T, HW, device, n_prefix_tokens=n_prefix_tokens, kv_hw=kv_hw)
                owner_ref = getattr(self_shim, "_owner", None)
                owner_blk = owner_ref() if callable(owner_ref) else None
                owned = (
                    int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) > 0
                    or (
                        owner_blk is not None
                        and (
                            _is_g28a_module_installed(owner_blk)
                            or _is_g28a_module_installed(getattr(owner_blk, "mixer", None))
                        )
                    )
                )
                mx = getattr(owner_blk, "mixer", None) if owner_blk is not None else None
                popped_live: tuple[int, int, int] | None = None
                if owned and mx is not None:
                    # `#3206 P1-1`: ALWAYS consume pending entry for `mx` on every owned mask dispatch (`ki == 0`, `ki > 0`, `kv_hw=None`)!
                    popped_live = _pop_live_asym_thw_for_mixer(mx, skip_frames=2)
                eff_kv_hw = kv_hw
                if owned and eff_kv_hw is not None:
                    Ti, HWi, Ri, ki = int(T), int(HW), int(n_prefix_tokens), int(eff_kv_hw)
                    if Ti == 1 and HWi >= 1 and Ri >= 0 and ki >= 0:
                        eff_kv_hw = HWi
                    elif Ti > 1 and HWi >= 1 and Ri >= 0 and ki == 0:
                        s_est = max(1, int(getattr(mx, "asym_kv_stride", 2)))
                        # `Astra v4 P1 #3` + `Astra v5 P2` + `Astra v7 P1-1`: Consume LIFO stack entry FIRST!
                        h_axis: int | None = None
                        if (
                            isinstance(popped_live, tuple)
                            and len(popped_live) == 3
                            and popped_live[1] > 0
                            and popped_live[2] > 0
                            and popped_live[1] * popped_live[2] == HWi
                            and ((popped_live[1] // s_est) * (popped_live[2] // s_est) == 0)
                        ):
                            h_axis = int(popped_live[1])
                        if h_axis is None and not torch.compiler.is_compiling():
                            with contextlib.suppress(Exception):
                                # Check `owner_blk`'s own active frame first before general caller frames!
                                for owner_only in (True, False):
                                    if h_axis is not None:
                                        break
                                    frm: Any = sys._getframe(1)
                                    for _ in range(4):
                                        if frm is None:
                                            break
                                        loc = frm.f_locals
                                        if (not owner_only) or (owner_blk is not None and loc.get("self") is owner_blk):
                                            for thw_k in ("grid_thw", "thw"):
                                                tv = loc.get(thw_k)
                                                if isinstance(tv, (tuple, list)) and len(tv) >= 3:
                                                    gh, gw = int(tv[1]), int(tv[2])
                                                    if gh > 0 and gw > 0 and gh * gw == HWi and ((gh // s_est) * (gw // s_est) == 0):
                                                        h_axis = gh
                                                        break
                                            if h_axis is not None:
                                                break
                                            lh, lw = loc.get("H"), loc.get("W")
                                            if isinstance(lh, int) and isinstance(lw, int) and lh > 0 and lw > 0:
                                                if lh * lw == HWi and ((lh // s_est) * (lw // s_est) == 0):
                                                    h_axis = lh
                                                    break
                                        frm = frm.f_back
                        if h_axis is None:
                            for grid_hint in (getattr(mx, "default_grid_thw", None), getattr(owner_blk, "l_cache", None)):
                                if isinstance(grid_hint, (tuple, list)) and len(grid_hint) >= 3:
                                    gh, gw = int(grid_hint[1]), int(grid_hint[2])
                                    if gh > 0 and gw > 0 and gh * gw == HWi and ((gh // s_est) * (gw // s_est) == 0):
                                        h_axis = gh
                                        break
                        if h_axis is None:
                            h_axis = 1
                            for h_cand in range(min(s_est - 1, HWi), 0, -1):
                                if HWi % h_cand == 0:
                                    h_axis = h_cand
                                    break
                        w_axis = HWi // h_axis
                        eff_kv_hw = max(1, ((h_axis + s_est - 1) // s_est) * ((w_axis + s_est - 1) // s_est))
                return prev_bms_call(self_shim, T, HW, device, n_prefix_tokens=n_prefix_tokens, kv_hw=eff_kv_hw)

            _attach(bms_cls, "__call__", _g28a_bms_call_shim, "g28a2._BlockMaskShim.__call__", ab_bms)

        # 7. `Astra v4 P1 #4, #5`: Exact `*a, **kw` forwarding + immediate async broadcast authority invalidation (`0` sync/wait!):
        prev_dist_bcast = getattr(dist, "broadcast", None)
        if callable(prev_dist_bcast):
            ab_db = [True]

            def _g28a_dist_broadcast_shim(*a: Any, **kw: Any):
                t_arg = a[0] if a else kw.get("tensor")
                async_flag = bool(a[3]) if len(a) >= 4 else bool(kw.get("async_op", False))
                if ab_db[0] and async_flag:
                    _sync_leased_prob_buf_at_broadcast_boundary(t_arg, force_drop=True)
                res = prev_dist_bcast(*a, **kw)
                if ab_db[0]:
                    _sync_leased_prob_buf_at_broadcast_boundary(t_arg, force_drop=async_flag)
                return res

            _attach(dist, "broadcast", _g28a_dist_broadcast_shim, "dist.broadcast", ab_db)

        prev_dist_bc_coal = getattr(dist, "_broadcast_coalesced", None)
        if callable(prev_dist_bc_coal):
            ab_dbc = [True]

            def _g28a_dist_broadcast_coalesced_shim(*a: Any, **kw: Any):
                ts_arg = a[1] if len(a) >= 2 else kw.get("tensors")
                res = prev_dist_bc_coal(*a, **kw)
                if ab_dbc[0] and isinstance(ts_arg, (list, tuple)):
                    for t_b in ts_arg:
                        _sync_leased_prob_buf_at_broadcast_boundary(t_b)
                return res

            _attach(dist, "_broadcast_coalesced", _g28a_dist_broadcast_coalesced_shim, "dist._broadcast_coalesced", ab_dbc)

        try:
            from torch.nn.parallel import DistributedDataParallel as _ddp_cls
        except Exception:
            _ddp_cls = None  # type: ignore[assignment]

        prev_ddp_sync_mb = _ddp_cls.__dict__.get("_sync_module_buffers") if isinstance(_ddp_cls, type) else None
        if _ddp_cls is not None and callable(prev_ddp_sync_mb):
            ab_ddp_sb = [True]

            def _g28a_ddp_sync_module_buffers(self_ddp: Any, *a: Any, **kw: Any):
                res = prev_ddp_sync_mb(self_ddp, *a, **kw)
                if ab_ddp_sb[0]:
                    for b_ddp in getattr(self_ddp, "modules_buffers", ()) or ():
                        _sync_leased_prob_buf_at_broadcast_boundary(b_ddp)
                return res

            _attach(_ddp_cls, "_sync_module_buffers", _g28a_ddp_sync_module_buffers, "DDP._sync_module_buffers", ab_ddp_sb)

        # 8. `Astra P1-8` & `v3 P1 #9`: Propagate `SwiGLUMLP` NVFP4 guard & live-lease-tied installed membership across `DataParallel` replicas:
        prev_mod_rep_dp = nn.Module.__dict__.get("_replicate_for_data_parallel")
        if callable(prev_mod_rep_dp):
            ab_rep_dp = [True]

            def _g28a_module_replicate_for_dp(self_m: nn.Module, *a: Any, **kw: Any) -> nn.Module:
                rep = prev_mod_rep_dp(self_m, *a, **kw)
                if ab_rep_dp[0] and isinstance(rep, nn.Module) and rep is not self_m:
                    if _is_g28a_module_installed(self_m):
                        src_ref = _INSTALLED_DP_REPLICA_SOURCES.get(self_m, weakref.ref(self_m))
                        _INSTALLED_DP_REPLICA_SOURCES[rep] = src_ref
                    sw_ent = _SWIGLU_NVFP4_GUARD_REFS.get(id(self_m))
                    if sw_ent is not None and sw_ent[0]() is self_m and sw_ent[1] > 0:
                        _SWIGLU_DP_REPLICA_SOURCES[rep] = sw_ent[0]
                    elif self_m in _SWIGLU_DP_REPLICA_SOURCES:
                        _SWIGLU_DP_REPLICA_SOURCES[rep] = _SWIGLU_DP_REPLICA_SOURCES[self_m]
                return rep

            _attach(
                nn.Module,
                "_replicate_for_data_parallel",
                _g28a_module_replicate_for_dp,
                "nn.Module._replicate_for_data_parallel",
                ab_rep_dp,
            )
    except BaseException:
        for e in reversed(entries):
            e.active_box[0] = False
            with contextlib.suppress(BaseException):
                setattr(e.target_obj, e.attr_name, e.prev_val)
        raise

    _GLOBAL_SHIMS["entries"] = entries
    _GLOBAL_SHIMS["refs"] = 1
    return installed_flags


def _release_global_compat_shims_locked() -> dict[str, int]:
    if _GLOBAL_SHIMS["refs"] <= 0:
        return {"refs": 0, "restored": 0, "buried": 0}
    if _GLOBAL_SHIMS["refs"] > 1:
        _GLOBAL_SHIMS["refs"] -= 1
        return {"refs": int(_GLOBAL_SHIMS["refs"]), "restored": 0, "buried": 0}

    entries: list[_GlobalHookEntry] = _GLOBAL_SHIMS["entries"]
    restored = 0
    buried = 0
    while entries:
        e = entries[-1]
        if getattr(e.target_obj, e.attr_name, None) is e.our_val:
            setattr(e.target_obj, e.attr_name, e.prev_val)
            restored += 1
        else:
            buried += 1
        e.active_box[0] = False
        entries.pop()

    _GLOBAL_SHIMS["wildcard_refs"] = 0
    _INSTALLED_DP_REPLICA_SOURCES.clear()
    _SWIGLU_DP_REPLICA_SOURCES.clear()
    _invalidate_installed_mod_lookup_caches()
    _prune_asym_thw_tls_for_mod_ids_locked(clear_all=True)
    cache_refs_d: dict[int, tuple[weakref.ReferenceType[Any], Any]] = dict(_GLOBAL_SHIMS.get("causal_cache_refs", {}))
    _GLOBAL_SHIMS["causal_cache_refs"] = {}
    for blk_ref, key in cache_refs_d.values():
        blk = blk_ref()
        if blk is not None:
            c_map = getattr(blk, "_causal_mask_cache", None)
            if isinstance(c_map, dict):
                c_map.pop(key, None)
    _GLOBAL_SHIMS["refs"] = 0
    return {"refs": 0, "restored": restored, "buried": buried}


def build_g28a_gen20d_criterion(
    device: torch.device | str | None = None,
    *,
    base_criterion: nn.Module | None = None,
    use_walnut_r6_v2: bool = True,
    **vos_loss_kwargs: Any,
) -> nn.Module:
    """Build locked R6* `VOSLoss(v2)` + `VOSLossQ4Gen20D` across both `walnut_fv3_src` and `b300_400m_scratch`."""
    from second_opt.vos.metrics import VOSLoss

    if isinstance(device, nn.Module) and base_criterion is None:
        # Backward-compat with `build_g28a_gen20d_criterion(base_crit)` positional call
        base_criterion = device
        device = None

    dev = torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if base_criterion is not None:
        base = base_criterion.to(dev)
    elif use_walnut_r6_v2 and not vos_loss_kwargs:
        from gb300_speedup_lab.alf_128m.bench_alf_power_sm103 import build_walnut_vos_criterion

        base = build_walnut_vos_criterion(dev)
    else:
        base = VOSLoss(**vos_loss_kwargs).to(dev)

    has_fv3_g20d = False
    _so_g20d: Any = None
    try:
        from second_opt.vos import loss_kernels_q4 as _lk_q4
        from second_opt.vos import loss_kernels_q4_gen20d as _so_g20d_mod

        _so_g20d = _so_g20d_mod
        has_fv3_g20d = "HAS_IGN" in tuple(getattr(_lk_q4._q4_band_vert_kernel, "arg_names", ()))
    except ImportError:
        has_fv3_g20d = False

    if has_fv3_g20d and _so_g20d is not None:
        return _so_g20d.VOSLossQ4Gen20D(base, device=dev)

    from gb300_speedup_lab.walnut_h4k4_lab.vos_loss_q4_gen20d import VOSLossQ4Gen20D as _LabGen20D

    return _LabGen20D(base, device=dev)


# =============================================================================
# 3. Per-Module Patched Methods (`U-FV3-2..3`, `Seam A1..A4`, `Seam A6`)
# =============================================================================


def _make_g28a_set_mem_corrupt_prob(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    """`U-FV3-2` & `U-FV3-3`: 0-`KeyError`, 0-Dynamo-recompile, inference-buffer-safe `set_mem_corrupt_prob`."""

    def _g28a_set_mem_corrupt_prob(self: nn.Module, prob: float) -> None:
        if not active_box[0]:
            return _call_prev_method(self, mod_ref, slot_key, prob)
        from second_opt.vos.models import SelfBootstrappedMultiFrameBank

        p = max(0.0, min(1.0, float(prob)))
        with torch.inference_mode(False):
            buf = self._buffers.get("_mem_corrupt_prob_buf")
            if isinstance(buf, torch.Tensor):
                if buf.is_inference():
                    _unregister_leased_prob_buf(buf)
                    buf = buf.detach().clone()
                    self._buffers["_mem_corrupt_prob_buf"] = buf
                buf.fill_(p)
                _register_leased_prob_buf(buf)
                _set_auth_prob_side(buf, p)
            else:
                if "_mem_corrupt_prob_buf" in self.__dict__:
                    self.__dict__.pop("_mem_corrupt_prob_buf", None)
                try:
                    dev = next(self.parameters()).device
                except StopIteration:
                    dev = torch.device("cpu")
                new_buf = torch.tensor(p, dtype=torch.float32, device=dev)
                self.register_buffer("_mem_corrupt_prob_buf", new_buf, persistent=False)
                _register_leased_prob_buf(new_buf)
                _set_auth_prob_side(new_buf, p)

            is_non_causal_mfbank = isinstance(self, SelfBootstrappedMultiFrameBank) and (
                not bool(getattr(self, "causal_best", False))
            )
            if p > 0.0 or (not is_non_causal_mfbank):
                self._mem_corrupt_enabled = True  # type: ignore[attr-defined]

    return _g28a_set_mem_corrupt_prob


# -----------------------------------------------------------------------------
# `Seam A1`: `FlashAttention3D` V-RMSNorm + Opt-In Eval `FP8-SDPA`
# -----------------------------------------------------------------------------


def _can_use_eval_fp8_sdpa(
    mod: Any,
    q4: torch.Tensor,
    k4: torch.Tensor,
    v4: torch.Tensor,
    *,
    v0_resid: torch.Tensor | None,
    attn_mask: Any,
    is_causal: bool,
) -> bool:
    """Strict opt-in frozen-teacher `.eval()` `sm_103a` FP8-SDPA guard (`#3122`, `#3133`)."""
    from second_opt.vos.fp8_linear import FP8Linear
    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15

    if mod.training or torch.is_grad_enabled():
        return False
    if not bool(getattr(mod, "use_fp8_sdpa", True)) or not bool(getattr(mod, "s15_fp8_sdpa_active", True)):
        return False
    wo = getattr(mod, "wo", None)
    if isinstance(wo, FP8Linear) and not bool(getattr(wo, "fp8_enabled", True)):
        return False
    if (not q4.is_cuda) or k4.device != q4.device or v4.device != q4.device or (not _device_is_sm103(q4.device)):
        return False
    if q4.is_complex() or k4.is_complex() or v4.is_complex():
        return False
    if q4.dtype not in (torch.bfloat16, torch.float16) or k4.dtype != q4.dtype or v4.dtype != q4.dtype:
        return False
    if getattr(mod, "_sdpa_override", None) is not None or getattr(mod, "backend", None) == "pytorch":
        return False
    if attn_mask is not None or is_causal or bool(getattr(mod, "enable_gqa", False)):
        return False
    if _has_any_module_hooks(mod):
        return False
    for sub_nm in ("q_norm", "k_norm"):
        sub_m = getattr(mod, sub_nm, None)
        if isinstance(sub_m, nn.Module) and (_has_any_module_hooks(sub_m) or "forward" in sub_m.__dict__):
            return False
    if q4.ndim != 4 or k4.ndim != 4 or v4.ndim != 4:
        return False
    B, L_q, H_q, D = (int(s) for s in q4.shape)
    if B <= 0 or L_q <= 0 or H_q <= 0 or int(k4.shape[1]) <= 0:
        return False
    max_h = max(H_q, int(getattr(mod, "n_heads", H_q)), int(getattr(mod, "n_kv_heads", H_q)))
    if B * max_h > 65535:
        return False
    if D != 128 or k4.shape[0] != B or k4.shape[2] != H_q or k4.shape[3] != D or v4.shape != k4.shape:
        return False
    if v0_resid is not None:
        if v0_resid.is_complex() or v0_resid.dtype not in _REAL_FLOAT_DTYPES or v0_resid.device != q4.device:
            return False
        if not _s15._is_broadcastable_to(tuple(v0_resid.shape), tuple(v4.shape)):
            return False
    return bool(_s15.is_cudnn_fp8_sdpa_available(q4.device))


def _make_g28a_fa3d_forward_from_qkv(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    fp8_sdpa_eval_box: list[bool],
):
    def _g28a_fa3d_fwd_from_qkv(
        self: Any,
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        *,
        B: int,
        L: int,
        thw: tuple[int, int, int] | None,
        is_5d: bool,
        is_causal: bool | None = None,
        attn_mask: Any = None,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        kv_cos_sin: tuple[torch.Tensor, torch.Tensor] | None = None,
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        def _delegate(v_arg: torch.Tensor, am_arg: Any):
            kw: dict[str, Any] = dict(
                B=B,
                L=L,
                thw=thw,
                is_5d=is_5d,
                is_causal=is_causal,
                attn_mask=am_arg,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
                kv_cos_sin=kv_cos_sin,
            )
            if bhld_wo_fn is not None:
                kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(bhld_wo_fn)
            if salience_map is not None:
                kw["salience_map"] = salience_map
            return _call_prev_method(self, mod_ref, slot_key, q_flat, k_flat, v_arg, **kw)

        if not active_box[0]:
            return _delegate(v_flat, attn_mask)

        is_4d = q_flat.ndim == 4
        L_kv = int(k_flat.shape[1])
        am_eff = _reconcile_asym_causal_mask(
            attn_mask, L_q=int(L), L_kv=L_kv, thw=thw, n_prefix_tokens=n_prefix_tokens, device=q_flat.device
        )
        causal_flag = (bool(self.is_causal) if is_causal is None else bool(is_causal)) and (am_eff is None) and (int(L) == L_kv)
        rope_ok = (not bool(self.use_3d_rope)) or (int(L) == L_kv) or (kv_cos_sin is not None)

        with _vnorm_call_gate(self, v_flat, B=int(B), L_kv=L_kv) as v_normed:
            if v_normed is not v_flat:
                _stat("fa3d_s15_vnorm_pre")

            if fp8_sdpa_eval_box[0] and rope_ok and (not self.training) and (not torch.is_grad_enabled()):
                q4 = q_flat if is_4d else q_flat.view(B, L, self.n_heads, self.head_dim)
                k4 = k_flat if is_4d else k_flat.view(B, L_kv, self.n_kv_heads, self.head_dim)
                v4 = v_normed if v_normed.ndim == 4 else v_normed.view(B, L_kv, self.n_kv_heads, self.head_dim)
                if _can_use_eval_fp8_sdpa(
                    self, q4, k4, v4, v0_resid=v0_resid, attn_mask=am_eff, is_causal=causal_flag
                ):
                    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15

                    cos_q = sin_q = cos_k = sin_k = None
                    if self.use_3d_rope:
                        assert thw is not None
                        cos_q, sin_q = self._get_rope(thw, q4.device, t_offset=0)
                        cos_k, sin_k = kv_cos_sin if kv_cos_sin is not None else (cos_q, sin_q)
                    _stat("fa3d_eval_fp8_sdpa")
                    res = _s15.s15_fa3d_qkv_prep_fp8_sdpa(
                        q4,
                        k4,
                        v4,
                        q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                        k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                        cos_q=cos_q,
                        sin_q=sin_q,
                        cos_k=cos_k,
                        sin_k=sin_k,
                        v0_resid=v0_resid,
                        v_resid_lambda=v_resid_lambda,
                        amax_ring=None,
                        eps=float(self.rms_norm_eps),
                        ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
                        n_prefix_tokens=int(n_prefix_tokens),
                        out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
                        return_kv=bool(return_kv),
                        use_delayed_amax=False,
                        headrooms=tuple(getattr(self, "_s15_headrooms", _s15.DEFAULT_S15_HEADROOMS)),
                    )
                    attn_out, kv_ret = res if return_kv else (res, None)
                    out = _s15._s15_run_out_proj_safe(
                        self, attn_out, B, L, bhld_wo_fn=_wrap_bhld_wo_fn_vnorm_safe(bhld_wo_fn)
                    )
                    if is_5d:
                        assert thw is not None
                        out_dim = self.d_model if self.wo is not None else self.d_attn
                        out = out.view(B, thw[0], thw[1], thw[2], out_dim)
                    if return_kv:
                        assert kv_ret is not None
                        return out, kv_ret
                    return out

            return _delegate(v_normed, am_eff)

    return _g28a_fa3d_fwd_from_qkv


def _make_g28a_fa3d_asym_forward_from_qkv(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    fp8_sdpa_eval_box: list[bool],
):
    def _g28a_asym_fwd_from_qkv(
        self: Any,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        B: int,
        L_q: int,
        thw: tuple[int, int, int],
        kv_hw: tuple[int, int],
        is_5d: bool,
        n_prefix_tokens: int = 0,
        return_kv: bool = False,
        v0_resid: torch.Tensor | None = None,
        v_resid_lambda: torch.Tensor | float | None = None,
        bhld_wo_fn: Any = None,
        salience_map: torch.Tensor | None = None,
    ) -> Any:
        def _delegate(v_arg: torch.Tensor):
            kw: dict[str, Any] = dict(
                B=B,
                L_q=L_q,
                thw=thw,
                kv_hw=kv_hw,
                is_5d=is_5d,
                n_prefix_tokens=n_prefix_tokens,
                return_kv=return_kv,
                v0_resid=v0_resid,
                v_resid_lambda=v_resid_lambda,
            )
            if bhld_wo_fn is not None:
                kw["bhld_wo_fn"] = _wrap_bhld_wo_fn_vnorm_safe(bhld_wo_fn)
            if salience_map is not None:
                kw["salience_map"] = salience_map
            return _call_prev_method(self, mod_ref, slot_key, q, k, v_arg, **kw)

        if not active_box[0]:
            return _delegate(v)

        need_salience_topk = salience_map is not None and int(getattr(self, "asym_kv_topk_k", 0) or 0) > 0
        with _vnorm_call_gate(self, v, B=int(B), L_kv=int(k.shape[1])) as v_eff:
            if v_eff is not v:
                _stat("fa3d_s15_vnorm_pre")

            if fp8_sdpa_eval_box[0] and (not need_salience_topk) and (not self.training) and (not torch.is_grad_enabled()):
                if _can_use_eval_fp8_sdpa(self, q, k, v_eff, v0_resid=v0_resid, attn_mask=None, is_causal=False):
                    from gb300_speedup_lab.fp8_trunk import fa3d_fused_fp8_sdpa as _s15

                    cos_q = sin_q = cos_k = sin_k = None
                    if self.use_3d_rope:
                        cos_q, sin_q = self._get_rope(thw, q.device, t_offset=0)
                        cos_k, sin_k = self._get_asym_kv_rope(thw, kv_hw, q.device)
                    _stat("fa3d_eval_fp8_sdpa")
                    res = _s15.s15_fa3d_qkv_prep_fp8_sdpa(
                        q,
                        k,
                        v_eff,
                        q_norm_w=self.q_norm_w if self.use_qk_norm else None,
                        k_norm_w=self.k_norm_w if self.use_qk_norm else None,
                        cos_q=cos_q,
                        sin_q=sin_q,
                        cos_k=cos_k,
                        sin_k=sin_k,
                        v0_resid=v0_resid,
                        v_resid_lambda=v_resid_lambda,
                        amax_ring=None,
                        eps=float(self.rms_norm_eps),
                        ds_scale_coef=float(getattr(self, "_s15_ds_scale_coef", 0.25)),
                        n_prefix_tokens=int(n_prefix_tokens),
                        out_bhld=bool(getattr(self, "_prefer_bhld_prep", False)),
                        return_kv=bool(return_kv),
                        use_delayed_amax=False,
                        headrooms=tuple(getattr(self, "_s15_headrooms", _s15.DEFAULT_S15_HEADROOMS)),
                    )
                    attn_out, kv_ret = res if return_kv else (res, None)
                    out = _s15._s15_run_out_proj_safe(
                        self, attn_out, B, L_q, bhld_wo_fn=_wrap_bhld_wo_fn_vnorm_safe(bhld_wo_fn)
                    )
                    if is_5d:
                        out_dim = self.d_model if self.wo is not None else self.d_attn
                        out = out.view(B, thw[0], thw[1], thw[2], out_dim)
                    if return_kv:
                        assert kv_ret is not None
                        return out, kv_ret
                    return out

            return _delegate(v_eff)

    return _g28a_asym_fwd_from_qkv


# -----------------------------------------------------------------------------
# `Seam A2` + `Seam A3`: `VideoGroupedMoE` (`stabilize_v2` + `walnut_fv3_src` Router GEMM + Eval Fastpath)
# -----------------------------------------------------------------------------

_KNOWN_ROUTER_WRAPPER_MODULES: frozenset[str] = frozenset(
    {
        "gb300_speedup_lab.walnut_h4k4_lab.g5_elem_memcpy_fusions",
        "gb300_speedup_lab.walnut_h4k4_lab.g8_router_sort_opt",
        "gb300_speedup_lab.walnut_h4k4_lab.g12_router_epilogue_fusion",
        "gb300_speedup_lab.walnut_h4k4_lab.g13_walnut_fast_stack_v1",
        "gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103",
    }
)


_ORIG_GMOE_ROUTER_LOGITS_BOX: list[Any] = [None]


def _get_pristine_gmoe_router_logits() -> Any:
    cached = _ORIG_GMOE_ROUTER_LOGITS_BOX[0]
    if cached is not None:
        return cached
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    cand = getattr(VideoGroupedMoE, "_router_logits", None)
    if _is_original_upstream_function(cand, VideoGroupedMoE, "_router_logits"):
        _ORIG_GMOE_ROUTER_LOGITS_BOX[0] = cand
        return cand
    return None


def _g28a_classify_router_logits(m: Any) -> str:
    """`Seam A3` (`Astra P1-7`): Strictly classify `m._router_logits`, rejecting any unknown instance OR class replacement."""
    from second_opt.vos.gmoe.layers import VideoGroupedMoE

    inorm = getattr(m, "inner_norm", None)
    if type(inorm) is not nn.RMSNorm or "forward" in inorm.__dict__ or _has_any_module_hooks(inorm):
        return "foreign"

    target = m.__dict__.get("_router_logits") if "_router_logits" in m.__dict__ else getattr(type(m), "_router_logits", None)
    if target is None:
        return "foreign"

    fn = target.__func__ if isinstance(target, types.MethodType) and target.__self__ is m else target
    if hasattr(target, "__wrapped__") or hasattr(fn, "__wrapped__"):
        return "foreign"
    if "_router_logits" in m.__dict__:
        fn_mod = getattr(fn, "__module__", "") or ""
        if fn_mod not in _KNOWN_ROUTER_WRAPPER_MODULES:
            return "foreign"
        return "walnut_stabv1"

    pristine_rtr = _get_pristine_gmoe_router_logits()
    if (
        type(m) is VideoGroupedMoE
        and (pristine_rtr is None or fn is pristine_rtr)
        and _is_original_upstream_function(fn, VideoGroupedMoE, "_router_logits")
    ):
        code = getattr(fn, "__code__", None)
        if code is None:
            return "foreign"
        if "per_group_norm" not in code.co_names and "router_logit_softcap" not in code.co_names:
            return "stock_ae84b63"
        if "per_group_norm" in code.co_names and "router_logit_softcap" in code.co_names and "scale_g" in code.co_names:
            return "walnut_stabv1"
    return "foreign"


def _g28a_gmoe_supported(m: Any, x: torch.Tensor, *, allow_eval_infer: bool) -> bool:
    from second_opt.vos.gmoe.layers import VideoGroupedMoE
    from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as _g26c

    if (
        type(m) is not VideoGroupedMoE
        or not _is_original_upstream_function(getattr(VideoGroupedMoE, "forward", None), VideoGroupedMoE, "forward")
        or _has_any_module_hooks(m)
    ):
        return False
    if not bool(getattr(m, "use_fused_router", True)):
        return False
    if getattr(m, "score", "") != "sigmoid" or float(getattr(m, "aux_coef", 0.0)) != 0.0:
        return False
    if bool(getattr(m, "capture_router_telemetry", False)):
        return False
    if not x.is_cuda or not _device_is_sm103(x.device) or x.is_complex() or x.dtype not in _REAL_FLOAT_DTYPES:
        return False
    if not _g26c.router_shape_supported(int(getattr(m, "experts_per_group", 0)), int(getattr(m, "top_k", 0))):
        return False
    rtr_kind = _g28a_classify_router_logits(m)
    if rtr_kind == "foreign":
        return False
    is_train_grad = bool(m.training and torch.is_grad_enabled())
    if not is_train_grad and not allow_eval_infer:
        return False
    if is_train_grad and rtr_kind == "stock_ae84b63" and not bool(getattr(m, "stabilize_v2", False)):
        return False
    return True


def _make_g28a_gmoe_forward(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
    *,
    allow_eval_infer: bool,
    auto_refresh_bf16_shadows: bool,
):
    def _g28a_gmoe_fwd(
        self: Any,
        x: torch.Tensor,
        *args: Any,
        return_aux: bool = False,
        aux_z_loss: Any = None,
        **kwargs: Any,
    ) -> Any:
        if (not active_box[0]) or args or kwargs or (not _g28a_gmoe_supported(self, x, allow_eval_infer=allow_eval_infer)):
            if active_box[0]:
                _stat("gmoe_fallback")
            return _call_prev_method(self, mod_ref, slot_key, x, *args, return_aux=return_aux, aux_z_loss=aux_z_loss, **kwargs)

        from second_opt.vos.gmoe import layers as GL
        from gb300_speedup_lab.walnut_h4k4_lab import g26_1024_gmoe_dau_swiglu_router_sm103 as _g26c

        orig_shape = x.shape
        if int(orig_shape[-1]) != int(self.d_model):
            raise ValueError(f"VideoGroupedMoE expected last dim {self.d_model}, got {orig_shape[-1]}")

        x2 = x.reshape(-1, self.d_model)
        t = int(x2.shape[0])
        is_train_grad = bool(self.training and torch.is_grad_enabled())

        use_nvfp4_pm = False
        if bool(getattr(self, "_nvfp4_enabled", False)) and bool(getattr(self, "_nvfp4_active", False)) and x2.is_cuda:
            try:
                from second_opt.vos.nvfp4_mlp import can_use_nvfp4_gmoe_proj_merge

                use_nvfp4_pm = bool(can_use_nvfp4_gmoe_proj_merge(self, x2, M=t))
            except Exception:
                use_nvfp4_pm = False

        if use_nvfp4_pm:
            from second_opt.vos.nvfp4_mlp import DEFAULT_SITE_HEADROOMS, SITE_A, SITE_DH, SITE_DY, SITE_W1, SITE_W2, SITE_X
            from second_opt.vos.nvfp4_qkv import nvfp4_linear_q1

            pm_ring = getattr(self, "_nvfp4_amax_ring", None)
            pm_rht = bool(getattr(self, "_nvfp4_use_rht", True))
            pm_sr = bool(getattr(self, "_nvfp4_use_bwd_sr", True))
            z_pre = nvfp4_linear_q1(
                x2,
                self.proj.weight,
                amax_ring=pm_ring,
                rotate_ring=True,
                use_rht=pm_rht,
                use_bwd_sr=pm_sr,
                headrooms=DEFAULT_SITE_HEADROOMS,
                site_x=SITE_X,
                site_w=SITE_W1,
                site_dy=SITE_DH,
            )
        else:
            z_pre = self.proj(x2)

        rtr_kind = _g28a_classify_router_logits(self)
        is_stabv1 = rtr_kind == "walnut_stabv1"
        use_pg_norm = bool(getattr(self, "per_group_norm", False)) if is_stabv1 else False
        l_scale = float(getattr(self, "router_logit_scale", 1.0)) if is_stabv1 else 1.0
        l_cap = float(getattr(self, "router_logit_softcap", 0.0)) if is_stabv1 else 0.0

        had_prev_gmoe, raw_prev_gmoe = _get_prev_entry(self, slot_key)
        prev_gmoe_mod = getattr(getattr(raw_prev_gmoe, "__func__", raw_prev_gmoe), "__module__", "") if had_prev_gmoe else ""
        has_g26c_under = prev_gmoe_mod == "gb300_speedup_lab.walnut_h4k4_lab.g26_1024_gmoe_dau_swiglu_router_sm103"
        use_g26c_bf16_router = bool((not self.training) or has_g26c_under)

        if use_g26c_bf16_router:
            z = _g26c._compute_inner_norm(self, z_pre, use_per_group_norm=use_pg_norm)
        else:
            # Standalone lossless `G28-A1` training arm: match upstream `F.rms_norm` bit-for-bit (`layers.py:785-798`)!
            with torch.amp.autocast(device_type=z_pre.device.type, enabled=False):
                nw = self.inner_norm.weight
                sc_in = float(getattr(self, "scale_g", 1.0))
                if use_pg_norm:
                    z_unit = F.rms_norm(z_pre.view(t, self.groups, self.d_g), (self.d_g,), None, self.inner_norm.eps)
                    if nw is not None:
                        nw_g = (nw.to(z_pre.dtype) * sc_in).view(1, self.groups, self.d_g)
                        z = (z_unit * nw_g).reshape(t, self.d_model)
                    else:
                        z = (z_unit * sc_in).reshape(t, self.d_model)
                elif nw is not None:
                    z = F.rms_norm(z_pre, (self.d_model,), nw.to(z_pre.dtype) * sc_in, self.inner_norm.eps)
                else:
                    z = F.rms_norm(z_pre, (self.d_model,), None, self.inner_norm.eps) * sc_in

        need_router_autograd = bool(torch.is_grad_enabled() and (z.requires_grad or self.router_w.requires_grad))
        strict_fp32_rtr = bool(getattr(self, "strict_fp32_router", False))
        fv3_tf32_gemm = getattr(GL, "fused_router_gemm", None)

        if use_g26c_bf16_router and (not strict_fp32_rtr) and _g26c.router_gemm_supported(z, self.router_w):
            _stat("gmoe_router_gemm_fused")
            if need_router_autograd:
                z_base, raw_logits = _g26c._RouterGemmForkFn.apply(z, self.router_w)
            else:
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    rw_f32 = self.router_w if self.router_w.dtype == torch.float32 else self.router_w.float()
                    raw_logits = _g26c.g26_router_gemm_fwd_op(z, rw_f32)
                z_base = z
        elif (
            is_stabv1
            and callable(fv3_tf32_gemm)
            and (not strict_fp32_rtr)
            and z.is_cuda
            and z.dtype == torch.bfloat16
            and self.router_w.dtype == torch.float32
            and int(self.d_g) >= 16
            and int(self.experts_per_group) >= 16
            and t >= 64
        ):
            # Upstream `walnut_fv3_src` zero-copy TF32 fused router GEMM (`fused_router_sort.py:1584`, `0` top-k flips!)
            _stat("gmoe_router_gemm_fused")
            with torch.amp.autocast(device_type="cuda", enabled=False):
                raw_logits = fv3_tf32_gemm(z.view(t, self.groups, self.d_g), self.router_w)
            z_base = z
        else:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                rin = z.float().view(t, self.groups, self.d_g)
                rw_f = self.router_w.to(rin.dtype)
                if (strict_fp32_rtr or (not is_stabv1)) and rin.dtype == torch.float32:
                    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
                    torch.backends.cuda.matmul.allow_tf32 = False
                    try:
                        raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
                    finally:
                        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
                else:
                    raw_logits = torch.einsum("tgd,gnd->tgn", rin, rw_f)
            z_base = z

        # `#3133` P1-3: Compute `z_loss` whenever `router_z_loss_coef > 0` and `(is_train_grad or return_aux)`!
        want_z_loss = bool(float(self.router_z_loss_coef) > 0.0 and t > 0 and (is_train_grad or bool(return_aux)))
        z_coef = float(self.router_z_loss_coef) if want_z_loss else 0.0
        center = math.log(float(int(self.experts_per_group))) if bool(getattr(self, "z_loss_centered", False)) else 0.0
        r_scale = float(self.routed_scale)
        r_out = _g26c.g26_fused_sigmoid_route(
            raw_logits,
            self.top_k,
            bias=self.route_bias,
            norm_topk=self.norm_topk,
            logit_scale=l_scale,
            softcap=l_cap,
            routed_scale=r_scale,
            z_coef=z_coef,
            z_center=center,
            with_stats=want_z_loss or is_train_grad,
            compute_sort=True,
        )
        flat_idx, gate_eff = r_out["flat_idx"], r_out["gate_eff"]
        z_loss = r_out["z_loss"] if want_z_loss else None
        aux = z_loss if z_loss is not None else raw_logits.new_zeros(())

        if is_train_grad:
            _stat("gmoe_train_fast")
            self.last_counts = r_out["counts"].detach()
            self._step_train_forward_ran = True
        else:
            _stat("gmoe_infer_fast")
            exp_mod = getattr(self, "experts", None)
            if exp_mod is not None:
                ew1 = getattr(exp_mod, "w1", None)
                ew2 = getattr(exp_mod, "w2", None)
                has_inf_ew = (
                    (isinstance(ew1, torch.Tensor) and (_is_fake_or_meta(ew1) or ew1.is_inference()))
                    or (isinstance(ew2, torch.Tensor) and (_is_fake_or_meta(ew2) or ew2.is_inference()))
                )
                if has_inf_ew:
                    if hasattr(exp_mod, "invalidate_bf16_shadows"):
                        exp_mod.invalidate_bf16_shadows()
                elif auto_refresh_bf16_shadows and (not _is_cuda_stream_capturing(z_base.device)):
                    if hasattr(exp_mod, "_get_valid_bf16_shadows") and hasattr(exp_mod, "refresh_bf16_shadows_from_weights"):
                        s1, _s2 = exp_mod._get_valid_bf16_shadows(z_base.device, torch.bfloat16)
                        if s1 is None:
                            with torch.inference_mode(False), torch.no_grad():
                                exp_mod.refresh_bf16_shadows_from_weights()

        route_meta = dict(r_out)
        fresh_tok = getattr(GL, "_INTERNAL_FRESH_ROUTE_TOKEN", None)
        if fresh_tok is not None and (not torch.compiler.is_compiling()):
            route_meta["_internal_fresh_route_token"] = (
                fresh_tok,
                flat_idx,
                r_out["sorted_tok"],
                r_out["sorted_slot"],
                r_out["inv"],
                r_out["offs"],
                int(self.groups * self.experts_per_group),
            )

        stab_v2 = bool(getattr(self, "stabilize_v2", False))
        scale_g = float(getattr(self, "scale_g", 1.0))
        z_exp = (z_base * (1.0 / scale_g)) if (stab_v2 and scale_g != 1.0) else z_base
        yg = self.experts(z_exp.view(t * self.groups, self.d_g), flat_idx, gate_eff, route=route_meta)

        softcap_c = float(getattr(self, "yg_softcap_c", 0.0) or 0.0)
        if stab_v2 and (softcap_c > 0.0):
            yg_2d = g28a_yg_softcap(yg.view(t, self.groups, self.d_g), softcap_c).view(t, self.d_model)
        else:
            yg_2d = yg.view(t, self.d_model)

        s_out = self.shared(x2)
        if use_nvfp4_pm:
            y_merged = nvfp4_linear_q1(
                yg_2d,
                self.merge.weight,
                amax_ring=pm_ring,
                rotate_ring=False,
                use_rht=pm_rht,
                use_bwd_sr=pm_sr,
                headrooms=DEFAULT_SITE_HEADROOMS,
                site_x=SITE_A,
                site_w=SITE_W2,
                site_dy=SITE_DY,
            )
            out = (y_merged + s_out).view(orig_shape)
        else:
            out = _g26c._merge_plus_shared(self.merge, yg_2d, s_out, enable_addmm=True).view(orig_shape)

        has_live_aux = bool(self.aux_coef > 0.0 or self.router_z_loss_coef > 0.0)
        get_acc = getattr(GL, "get_active_gmoe_aux_accumulator", None)
        target_acc = aux_z_loss if aux_z_loss is not None else (get_acc() if callable(get_acc) else None)
        if is_train_grad and target_acc is not None and has_live_aux:
            acc_cls = getattr(GL, "GMoEAuxAccumulator", None)
            if acc_cls is not None and isinstance(target_acc, acc_cls):
                target_acc.add(aux, z_loss=z_loss)
            else:
                target_acc.append(aux)

        if return_aux:
            self.last_aux_loss = None
            self.last_z_loss = None
            return out, aux

        if is_train_grad and has_live_aux and target_acc is None:
            self.last_aux_loss = aux
            self.last_z_loss = z_loss
        else:
            self.last_aux_loss = None
            self.last_z_loss = None
        return out

    return _g28a_gmoe_fwd


# -----------------------------------------------------------------------------
# `Seam A4`: `G25-B1` `DecoderIterCorr2Pass` with `_corrupt_ic2_pass1_probs` Restored
# -----------------------------------------------------------------------------


def _run_g28a_g25_iter_corr_fast(
    self: Any,
    f4_1: torch.Tensor,
    prompt_mask: torch.Tensor | None,
    occ_logits: torch.Tensor,
    *,
    B: int,
    T: int,
    ring_proto_fn: Any | None,
    fallback_fn: Callable[[], Any],
) -> Any:
    from gb300_speedup_lab.walnut_h4k4_lab import g25_1024_decoder_stem_fusions_sm103 as _g25
    from second_opt.vos import models as _vm

    if (
        type(self) is not _vm.DecoderIterCorr2Pass
        or not isinstance(f4_1, torch.Tensor)
        or not f4_1.is_cuda
        or f4_1.ndim != 4
        or f4_1.is_complex()
        or f4_1.dtype == torch.float64
        or int(B) <= 0
        or int(T) <= 1
        or int(f4_1.shape[0]) != int(B) * int(T)
        or _g25._has_any_hooks(
            self,
            getattr(self, "pass1_mask_head", None),
            getattr(self, "unc_head", None),
            getattr(self, "s8_sem_proj", None),
            getattr(self, "adj_s8_conv", None),
            getattr(self, "adj_s8_mlp", None),
            getattr(self, "iter_fb_s4", None),
        )
    ):
        return fallback_fn()

    Bi, Ti = int(B), int(T)
    N, _, H4, W4 = (int(s) for s in f4_1.shape)
    comp_dtype = _vm._autocast_compute_dtype(f4_1)
    f4_1_t = f4_1 if f4_1.dtype == comp_dtype else f4_1.to(dtype=comp_dtype)
    fast_v2 = bool(getattr(self, "fast_v2", False))

    logits_s4_1 = self.pass1_mask_head(f4_1_t)
    p1_raw = torch.sigmoid(logits_s4_1.detach().float())
    p1_ent = p1_raw * (1.0 - p1_raw)
    p1_grad = _vm._spatial_grad_mag(p1_raw)
    if fast_v2:
        p_cues_8 = f4_1_t.new_zeros((N, 8, H4, W4))
        p_cues_8[:, 0:1] = p1_raw.to(dtype=comp_dtype)
        p_cues_8[:, 1:2] = p1_ent.to(dtype=comp_dtype)
        p_cues_8[:, 2:3] = p1_grad.to(dtype=comp_dtype)
        unc_logits_flat = _vm._seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_8)
    else:
        p_cues_3 = torch.cat([p1_raw, p1_ent, p1_grad], dim=1).to(dtype=comp_dtype)
        unc_logits_flat = _vm._seq_forward_zero_cat(self.unc_head, f4_1_t, p_cues_3)
    u1_raw = torch.sigmoid(unc_logits_flat.detach().float())

    occ_p = torch.sigmoid(occ_logits.detach().float()).view(Bi, Ti, 1, 1, 1)
    occ_1 = torch.cat([torch.ones_like(occ_p[:, :1]), occ_p[:, 1:]], dim=1)

    if prompt_mask is not None:
        m0_s4 = _vm._dual_area_max_prompt(prompt_mask, H4, W4).float()[:, 0:1]
    else:
        m0_s4 = p1_raw.view(Bi, Ti, 1, H4, W4)[:, 0]

    p1_bt = p1_raw.view(Bi, Ti, 1, H4, W4)
    u1_bt = u1_raw.view(Bi, Ti, 1, H4, W4)
    if self.training and bool(getattr(self, "_mem_corrupt_enabled", False)) and Ti > 1:
        _stat("iter_corr_corrupt_applied")
        with _corrupt_owner_scope(True):
            p1_bt = _vm._corrupt_ic2_pass1_probs(
                p1_bt,
                self._mem_corrupt_prob_buf,
                noise_std=float(self._mem_corrupt_noise_std),
            )
    p1_eff = torch.cat([m0_s4.unsqueeze(1), p1_bt[:, 1:]], dim=1)
    u1_eff = torch.cat([torch.zeros_like(u1_bt[:, :1]), u1_bt[:, 1:]], dim=1)

    sem_s8 = self.s8_sem_proj(f4_1_t)
    H8, W8 = int(sem_s8.shape[-2]), int(sem_s8.shape[-1])
    c_corr = int(self.c_corr)

    if prompt_mask is not None:
        m_fg0, m_bg0 = _vm._extract_s4_fg_bg_masks(prompt_mask, H8, W8)
    else:
        m_fg0 = sem_s8.new_zeros((Bi, 1, H8, W8), dtype=torch.float32)
        m_bg0 = sem_s8.new_ones((Bi, 1, H8, W8), dtype=torch.float32)

    has_fg0 = m_fg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    has_bg0 = m_bg0.sum(dim=(-2, -1), keepdim=True) > 0.5
    p1_s8 = F.interpolate(p1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)
    u1_s8 = F.interpolate(u1_eff.reshape(N, 1, H4, W4), size=(H8, W8), mode="area").view(Bi, Ti, 1, H8, W8)

    use_bf16_rms_proto = bool(sem_s8.is_cuda and comp_dtype in _HALF_DTYPES)
    if use_bf16_rms_proto:
        sem_nhwc = sem_s8.permute(0, 2, 3, 1)
        if sem_nhwc.dtype != comp_dtype:
            sem_nhwc = sem_nhwc.to(dtype=comp_dtype)
        sem_nhwc = sem_nhwc.contiguous()
        with torch.amp.autocast(device_type="cuda", enabled=False):
            phi_bhwc = (
                F.rms_norm(sem_nhwc, (c_corr,), eps=1e-12 / float(c_corr)) * (float(c_corr) ** -0.5)
            ).view(Bi, Ti, H8, W8, c_corr)
            phi_bhwc_f = phi_bhwc.float()

            m0_2 = torch.cat([m_fg0, m_bg0], dim=1).reshape(Bi, 2, H8 * W8)
            proto0_sum = _g25.chunked_bmm_split_k(m0_2, phi_bhwc_f[:, 0].reshape(Bi, H8 * W8, c_corr))
            e_fg0 = F.normalize(proto0_sum[:, 0] / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg0 = F.normalize(proto0_sum[:, 1] / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            z_aff = phi_bhwc_f.new_zeros((Bi, Ti, 1, H8, W8))

            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(Bi * (Ti - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(Bi, Ti - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest

            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            w_dyn_2 = torch.cat([w_fg, w_bg], dim=2).permute(0, 2, 1, 3, 4).reshape(Bi, 2, (Ti - 1) * H8 * W8)
            proto_dyn_sum = _g25.chunked_bmm_split_k(w_dyn_2, phi_bhwc_f[:, 1:].reshape(Bi, (Ti - 1) * H8 * W8, c_corr))
            e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(Bi, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(Bi, 1, 1, 1, 1) | has_bg0.unsqueeze(1)

            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
            sims4 = _g25.chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat).view(Bi, Ti, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)

            proto_aff_6 = (
                torch.cat([sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2)
                .reshape(N, 6, H8, W8)
                .to(dtype=comp_dtype)
            )
    else:
        with torch.amp.autocast(device_type="cuda", enabled=False):
            phi_s8_f = F.normalize(sem_s8.float(), p=2.0, dim=1, eps=1e-6).view(Bi, Ti, c_corr, H8, W8)
            phi0 = phi_s8_f[:, 0]
            e_fg0 = F.normalize((phi0 * m_fg0).sum(dim=(-2, -1)) / m_fg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg0 = F.normalize((phi0 * m_bg0).sum(dim=(-2, -1)) / m_bg0.sum(dim=(-2, -1)).clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            phi_bhwc_f = phi_s8_f.permute(0, 1, 3, 4, 2).contiguous()
            z_aff = phi_s8_f.new_zeros((Bi, Ti, 1, H8, W8))
            p1_rest = p1_s8[:, 1:]
            cert_rest = 1.0 - u1_s8[:, 1:]
            w_fg = p1_rest * cert_rest * occ_1[:, 1:]
            p1_dil = F.max_pool2d(
                p1_rest.reshape(Bi * (Ti - 1), 1, H8, W8), kernel_size=9, stride=1, padding=4
            ).view(Bi, Ti - 1, 1, H8, W8)
            w_bg = (p1_dil - p1_rest).clamp(0.0, 1.0) * cert_rest
            fg_den = w_fg.sum(dim=(1, 3, 4))
            bg_den = w_bg.sum(dim=(1, 3, 4))
            has_fg_dyn = fg_den > 1e-3
            has_bg_dyn = bg_den > 1e-3
            w_dyn_2 = torch.cat([w_fg, w_bg], dim=2).permute(0, 2, 1, 3, 4).reshape(Bi, 2, (Ti - 1) * H8 * W8)
            proto_dyn_sum = _g25.chunked_bmm_split_k(w_dyn_2, phi_bhwc_f[:, 1:].reshape(Bi, (Ti - 1) * H8 * W8, c_corr))
            e_fg_dyn_raw = F.normalize(proto_dyn_sum[:, 0] / fg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_bg_dyn_raw = F.normalize(proto_dyn_sum[:, 1] / bg_den.clamp_min(1e-4), p=2.0, dim=-1, eps=1e-6)
            e_fg_dyn = torch.where(has_fg_dyn, e_fg_dyn_raw, e_fg0)
            e_bg_dyn = torch.where(has_bg_dyn, e_bg_dyn_raw, e_bg0)
            valid_fg_dyn = has_fg_dyn.view(Bi, 1, 1, 1, 1) | has_fg0.unsqueeze(1)
            valid_bg_dyn = has_bg_dyn.view(Bi, 1, 1, 1, 1) | has_bg0.unsqueeze(1)
            proto_mat = torch.stack([e_fg0, e_bg0, e_fg_dyn, e_bg_dyn], dim=2)
            sims4 = _g25.chunked_bmm_split_m(phi_bhwc_f.reshape(Bi, Ti * H8 * W8, c_corr), proto_mat).view(Bi, Ti, H8, W8, 4)
            sim_fg0 = torch.where(has_fg0.unsqueeze(1), sims4[..., 0].unsqueeze(2), z_aff)
            sim_bg0 = torch.where(has_bg0.unsqueeze(1), sims4[..., 1].unsqueeze(2), z_aff)
            sim_diff0 = torch.where((has_fg0 & has_bg0).unsqueeze(1), sim_fg0 - sim_bg0, z_aff)
            sim_fg_dyn = torch.where(valid_fg_dyn, sims4[..., 2].unsqueeze(2), z_aff)
            sim_bg_dyn = torch.where(valid_bg_dyn, sims4[..., 3].unsqueeze(2), z_aff)
            sim_diff_dyn = torch.where(valid_fg_dyn & valid_bg_dyn, sim_fg_dyn - sim_bg_dyn, z_aff)
            proto_aff_6 = torch.cat(
                [sim_fg0, sim_bg0, sim_diff0, sim_fg_dyn, sim_bg_dyn, sim_diff_dyn], dim=2
            ).reshape(N, 6, H8, W8).to(dtype=comp_dtype)
            phi_bhwc = phi_bhwc_f.to(dtype=comp_dtype)

    phi_prev = torch.cat([phi_bhwc[:, :1], phi_bhwc[:, :-1]], dim=1).contiguous()
    ck = _vm._get_corr_kernels()
    fgn = _vm._get_fused_gn()
    radius = int(self.radius)
    k2 = (2 * radius + 1) ** 2
    if fast_v2:
        if fgn is not None and hasattr(fgn, "triton_local_2d_corr_only") and phi_bhwc.is_cuda:
            c2d = fgn.triton_local_2d_corr_only(phi_bhwc, phi_prev, radius=radius)
        elif ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
            _, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
        else:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
            c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
        c2d_nchw = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2)
        e_adj = self.adj_s8_conv(c2d_nchw).to(dtype=comp_dtype)
    else:
        if ck is not None and hasattr(ck, "triton_local_4d_corr") and phi_bhwc.is_cuda:
            c4d, c2d = ck.triton_local_4d_corr(phi_bhwc, phi_prev, radius=radius, return_c2d=True)
        else:
            with torch.amp.autocast(device_type="cuda", enabled=False):
                pa_n = phi_bhwc.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_n = phi_prev.reshape(N, H8, W8, c_corr).permute(0, 3, 1, 2).float()
                pb_u = F.pad(pb_n, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1)
                c2d_n = torch.einsum("nchw,ncuvhw->nuvhw", pa_n, pb_u).reshape(N, k2, H8, W8).to(dtype=comp_dtype)
            c4d = F.unfold(c2d_n, kernel_size=3, padding=1).transpose(1, 2).reshape(Bi, Ti, H8, W8, 9 * k2)
            c2d = c2d_n.permute(0, 2, 3, 1).contiguous().reshape(Bi, Ti, H8, W8, k2)
        e_adj = self.adj_s8_mlp(c4d).permute(0, 1, 4, 2, 3).reshape(N, 32, H8, W8).to(dtype=comp_dtype)

    if ck is not None and hasattr(ck, "triton_ic2_c2d_stats_warp") and c2d.is_cuda:
        stats_3 = ck.triton_ic2_c2d_stats_warp(c2d, p1_s8, radius=radius, temp=10.0)
    else:
        c2d_f = c2d.reshape(N, H8, W8, k2).permute(0, 3, 1, 2).float()
        top2 = torch.topk(c2d_f, k=2, dim=1).values
        c2d_max = top2[:, 0:1]
        c2d_margin = top2[:, 0:1] - top2[:, 1:2]
        p1_prev_s8 = torch.cat([p1_s8[:, :1], p1_s8[:, :-1]], dim=1).reshape(N, 1, H8, W8)
        p1_prev_u = F.pad(p1_prev_s8, (radius, radius, radius, radius)).unfold(2, H8, 1).unfold(3, W8, 1).reshape(N, k2, H8, W8)
        w_adj = torch.softmax(10.0 * c2d_f, dim=1)
        p1_warp_adj = (w_adj * p1_prev_u).sum(dim=1, keepdim=True)
        stats_3 = torch.cat([p1_warp_adj, c2d_max, c2d_margin], dim=1).to(dtype=comp_dtype)

    if fast_v2:
        cat_s8_41 = torch.cat([e_adj, proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
        if H4 == H8 * 2 and W4 == W8 * 2 and fgn is not None and hasattr(fgn, "triton_bilinear_2x") and cat_s8_41.is_cuda:
            up_41 = fgn.triton_bilinear_2x(cat_s8_41)
        else:
            up_41 = _vm._bilinear_keep_dtype(cat_s8_41, size=(H4, W4))
        e_adj_s4 = up_41[:, :32]
        aux_s4_9 = up_41[:, 32:]
    else:
        e_adj_s4 = _vm._bilinear_keep_dtype(e_adj, size=(H4, W4))
        aux_s8_9 = torch.cat([proto_aff_6.to(dtype=comp_dtype), stats_3.to(dtype=comp_dtype)], dim=1)
        aux_s4_9 = _vm._bilinear_keep_dtype(aux_s8_9, size=(H4, W4))

    p1_eff_flat = p1_eff.reshape(N, 1, H4, W4)
    u1_eff_flat = u1_eff.reshape(N, 1, H4, W4)
    occ_map = occ_1.reshape(N, 1, 1, 1).expand(N, 1, H4, W4)
    s4_cues_5 = torch.cat(
        [p1_eff_flat, p1_eff_flat * (1.0 - p1_eff_flat), u1_eff_flat, _vm._spatial_grad_mag(p1_eff_flat), occ_map],
        dim=1,
    ).to(dtype=comp_dtype)

    delta_ring: torch.Tensor | None = None
    if fast_v2:
        if ring_proto_fn is not None:
            ring_2, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)
            ring_2 = ring_2.to(dtype=comp_dtype)
        else:
            ring_2 = f4_1_t.new_zeros((N, 2, H4, W4))
        tail_16 = torch.cat([aux_s4_9, s4_cues_5, ring_2], dim=1)
        delta_f4 = _vm._seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_16)
    else:
        tail_14 = torch.cat([aux_s4_9, s4_cues_5], dim=1)
        delta_f4 = _vm._seq_forward_zero_cat(self.iter_fb_s4, e_adj_s4, tail_14)
        if ring_proto_fn is not None:
            _, delta_ring = ring_proto_fn(f4_1_t, p1_eff_flat)

    gate_map = (0.25 + 0.75 * u1_eff_flat) * self._pass2_gate
    f4_2 = f4_1 + (gate_map.to(dtype=delta_f4.dtype) * delta_f4).to(dtype=f4_1.dtype)
    if delta_ring is not None:
        f4_2 = f4_2 + delta_ring.to(dtype=f4_1.dtype)
    return f4_2, logits_s4_1.view(Bi, Ti, 1, H4, W4), unc_logits_flat.view(Bi, Ti, 1, H4, W4)


def _has_active_g25_iter_corr_in_dict(mod: nn.Module) -> bool:
    cur = mod.__dict__.get("forward")
    sstate = _extract_g25_sstate(cur)
    return bool(sstate is not None and sstate[1] is True)


def _underlying_g25_is_active(mod: nn.Module, slot_key: tuple[int, str]) -> bool:
    had_d, raw_p = _get_prev_entry(mod, slot_key)
    if not had_d or raw_p is None:
        return False
    sstate = _extract_g25_sstate(raw_p)
    return bool(sstate is not None and sstate[1] is True)


def _make_g28a_iter_corr_forward(
    mod_ref: weakref.ReferenceType[nn.Module],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _g28a_iter_corr_fwd(
        self: Any,
        f4_1: torch.Tensor,
        prompt_mask: torch.Tensor | None,
        occ_logits: torch.Tensor,
        *,
        B: int,
        T: int,
        ring_proto_fn: Any | None = None,
    ) -> Any:
        def _delegate():
            kw: dict[str, Any] = {"B": B, "T": T}
            if ring_proto_fn is not None:
                kw["ring_proto_fn"] = ring_proto_fn
            if torch.compiler.is_compiling():
                had_d, raw_p = _get_prev_entry(self, slot_key)
                if had_d and raw_p is not None:
                    sstate = _extract_g25_sstate(raw_p)
                    if sstate is not None and callable(sstate[0]):
                        return sstate[0](self, f4_1, prompt_mask, occ_logits, **kw)
            return _call_prev_method(self, mod_ref, slot_key, f4_1, prompt_mask, occ_logits, **kw)

        if (not active_box[0]) or (not _underlying_g25_is_active(self, slot_key)) or int(T) <= 1:
            return _delegate()

        return _run_g28a_g25_iter_corr_fast(
            self, f4_1, prompt_mask, occ_logits, B=B, T=T, ring_proto_fn=ring_proto_fn, fallback_fn=_delegate
        )

    return _g28a_iter_corr_fwd


# -----------------------------------------------------------------------------
# `Seam A6`: Packed-3D-Aware `CautiousAdamW` `2-int32` `[cnt, nz_blk_cnt]` (`[P0]` Fixed!)
# -----------------------------------------------------------------------------

_CADAMW_SEG_BLOCK = 2048
_CADAMW_S2_BLOCK = 64

# Pin `(sched, part2_i32, st1_2_i32)` to `plan` lifetime so a live `plan.cg_graph` never outlives scratch tensors!
_PLAN_GRAPH_KEEPALIVE: dict[int, tuple[weakref.ReferenceType[Any], Any]] = {}


def _pin_plan_schedule_keepalive(plan: Any, payload: Any) -> None:
    pid = id(plan)

    def _cleanup(_r: Any, _pid: int = pid) -> None:
        cur = _PLAN_GRAPH_KEEPALIVE.get(_pid)
        if cur is not None and cur[0] is _r:
            _PLAN_GRAPH_KEEPALIVE.pop(_pid, None)

    _PLAN_GRAPH_KEEPALIVE[pid] = (weakref.ref(plan, _cleanup), payload)


@dataclasses.dataclass
class _CAdamWSegSchedule2:
    total_blocks: int
    n_tensors: int
    n_segs: int
    max_segs: int
    seg_start_dev: torch.Tensor
    seg_end_dev: torch.Tensor
    t_start_dev: torch.Tensor
    t_cnt_dev: torch.Tensor
    stream_scratch: dict[int, tuple[torch.Tensor, torch.Tensor]] = dataclasses.field(default_factory=dict)

    def get_scratch(self, dev: torch.device, stream_id: int) -> tuple[torch.Tensor, torch.Tensor]:
        bufs = self.stream_scratch.get(stream_id)
        need_p = 2 * max(1, self.total_blocks)
        need_s = 2 * max(1, self.n_segs)
        if bufs is None or bufs[0].numel() < need_p or bufs[1].numel() < need_s:
            with torch.inference_mode(False):
                part2 = torch.empty((need_p,), device=dev, dtype=torch.int32)
                st1_2 = torch.empty((need_s,), device=dev, dtype=torch.int32)
            bufs = (part2, st1_2)
            self.stream_scratch[stream_id] = bufs
        return bufs


class _PlanSegCache2:
    def __init__(self) -> None:
        self._map: dict[int, tuple[weakref.ReferenceType[Any], _CAdamWSegSchedule2]] = {}

    def get(self, plan: Any) -> _CAdamWSegSchedule2 | None:
        ent = self._map.get(id(plan))
        if ent is not None and ent[0]() is plan:
            return ent[1]
        return None

    def put(self, plan: Any, sched: _CAdamWSegSchedule2) -> None:
        pid = id(plan)

        def _evict(_r: Any) -> None:
            ent = self._map.get(pid)
            if ent is not None and ent[0] is _r:
                self._map.pop(pid, None)

        self._map[pid] = (weakref.ref(plan, _evict), sched)

    def clear(self) -> None:
        self._map.clear()


def _expanded_caut_logical_sizes(plan: Any) -> list[int]:
    """Derive exact logical slice sizes matching `walnut_fv3_src/second_opt/optimizers/common.py:1945-1968` (`[P0]` fix)."""
    caut_params = list(getattr(plan, "caut_params", ()))
    slice_counts = getattr(plan, "caut_slice_counts", None)
    if isinstance(slice_counts, (tuple, list)) and len(slice_counts) == len(caut_params):
        sizes: list[int] = []
        for p, ns_raw in zip(caut_params, slice_counts):
            ns_i = max(1, int(ns_raw))
            slice_numel = int(p.numel()) // ns_i
            sizes.extend([slice_numel] * ns_i)
        return sizes
    return [int(p.numel()) for p in caut_params]


def _build_cadamw_seg_schedule2(plan: Any, flat_block: int = 1024) -> _CAdamWSegSchedule2:
    sizes = _expanded_caut_logical_sizes(plan)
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
    capturing = _is_cuda_stream_capturing(dev)

    def _to_i32_dev(vals: list[int]) -> torch.Tensor:
        with torch.inference_mode(False):
            if capturing:
                return torch.tensor(vals, dtype=torch.int32, pin_memory=True).to(device=dev, non_blocking=True)
            return torch.tensor(vals, device=dev, dtype=torch.int32)

    return _CAdamWSegSchedule2(
        total_blocks=cur_blk,
        n_tensors=len(sizes),
        n_segs=len(seg_starts),
        max_segs=max(1, max_segs),
        seg_start_dev=_to_i32_dev(seg_starts),
        seg_end_dev=_to_i32_dev(seg_ends),
        t_start_dev=_to_i32_dev(t_starts),
        t_cnt_dev=_to_i32_dev(t_cnts),
    )


def _plan_matches_param_group_identities(self_ca: Any, plan: Any) -> bool:
    """`Astra P1-10`: Detect in-place parameter replacement inside `param_groups[g]["params"]` even at equal length."""
    all_params = getattr(plan, "all_params", None)
    if not isinstance(all_params, (list, tuple)):
        return True
    cur_ids = [id(p) for grp in getattr(self_ca, "param_groups", ()) for p in grp.get("params", ())]
    plan_ids = [id(p) for p in all_params]
    return cur_ids == plan_ids


def _make_g28a_cadamw_try_fast_flat_step(
    ca_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
):
    def _g28a_try_fast_flat_step(self_ca: Any, *args: Any, **kwargs: Any) -> Any:
        if active_box[0]:
            plan = getattr(self_ca, "_fast_plan", None)
            if plan is not None and not _plan_matches_param_group_identities(self_ca, plan):
                _invalidate_child_ca_graphs([self_ca])
                self_ca._fast_plan = None
        return _call_prev_method(self_ca, ca_ref, slot_key, *args, **kwargs)

    return _g28a_try_fast_flat_step


def _make_g28a_cadamw_launch_fast_kernels(
    ca_ref: weakref.ReferenceType[Any],
    active_box: list[bool],
    slot_key: tuple[int, str],
    sched_cache: _PlanSegCache2,
):
    from second_opt.optimizers.common import _CADAMW_FLAT_BLOCK, _cadamw_plain_flat_block_kernel

    def _g28a_launch_fast_kernels(self_ca: Any, plan: Any, *extra_args: Any, **extra_kw: Any) -> None:
        if (not active_box[0]) or (not _HAS_TRITON) or (not _device_is_sm103(plan.device)):
            return _call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)

        if hasattr(self_ca, "param_groups") and not _plan_matches_param_group_identities(self_ca, plan):
            _invalidate_child_ca_graphs([self_ca])
            self_ca._fast_plan = None
            return _call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)

        caut_tot = int(getattr(plan, "caut_total_blocks", 0) or 0)
        cs_arg = extra_args[0] if extra_args else extra_kw.get("cs_arg")
        if caut_tot <= 0 or (not _is_fv3_two_lane_plan(plan)) or (not isinstance(cs_arg, torch.Tensor)):
            # `b300_400m_scratch` 1-count / 2-arg layout or 0-cautious plan -> delegate straight to `G27-C` / native!
            return _call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)

        cs_f32 = cs_arg if cs_arg.dtype == torch.float32 else cs_arg.to(dtype=torch.float32)

        sched: _CAdamWSegSchedule2 | None = None
        part2_i32: torch.Tensor | None = None
        st1_2_i32: torch.Tensor | None = None
        if caut_tot > 0:
            n_logical = int(plan.caut_sizes_dev.numel())
            cnt_buf = plan.caut_cnt_buf
            sched = sched_cache.get(plan)
            if sched is None or sched.total_blocks != caut_tot or sched.n_tensors != n_logical:
                sched = _build_cadamw_seg_schedule2(plan, flat_block=_CADAMW_FLAT_BLOCK)
                sched_cache.put(plan, sched)
            # Strict 0-sync pre-launch schedule agreement check (`[P0]` defense-in-depth):
            if (
                sched.n_tensors != n_logical
                or sched.total_blocks != caut_tot
                or int(cnt_buf.numel()) != 2 * sched.n_tensors
                or sched.n_segs <= 0
            ):
                return _call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)
            stream_id = int(torch.cuda.current_stream(device=plan.device).cuda_stream)
            part2_i32, st1_2_i32 = sched.get_scratch(plan.device, stream_id)
            if part2_i32.numel() < 2 * caut_tot or st1_2_i32.numel() < 2 * sched.n_segs:
                return _call_prev_method(self_ca, ca_ref, slot_key, plan, *extra_args, **extra_kw)
            _pin_plan_schedule_keepalive(plan, (sched, part2_i32, st1_2_i32))

        with torch.cuda.device(plan.device):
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
                    cs_f32,
                    BLOCK=_CADAMW_FLAT_BLOCK,
                    num_warps=8,
                )

            if caut_tot > 0:
                assert sched is not None and part2_i32 is not None and st1_2_i32 is not None
                _stat("cadamw_nz2_launches")
                ck1 = _g28_cadamw_caut_pass1_nz_kernel[(caut_tot,)](
                    plan.caut_g_ptrs_dev,
                    plan.caut_m_ptrs_dev,
                    plan.caut_v_ptrs_dev,
                    plan.caut_sizes_dev,
                    plan.caut_grp_idx_dev,
                    plan.caut_blk_tidx_dev,
                    plan.caut_blk_off_dev,
                    part2_i32,
                    plan.caut_scalars_dev,
                    cs_f32,
                    BLOCK=_CADAMW_FLAT_BLOCK,
                    num_warps=8,
                )
                ck_s1 = _g28_segsum2_s1_kernel[(sched.n_segs,)](
                    part2_i32,
                    sched.seg_start_dev,
                    sched.seg_end_dev,
                    st1_2_i32,
                    SEG_BLOCK=_CADAMW_SEG_BLOCK,
                    num_warps=4,
                )
                ck_s2 = _g28_segsum2_s2_kernel[(sched.n_tensors,)](
                    st1_2_i32,
                    sched.t_start_dev,
                    sched.t_cnt_dev,
                    plan.caut_cnt_buf,
                    sched.max_segs,
                    BLOCK_S2=_CADAMW_S2_BLOCK,
                    num_warps=2,
                )
                ck2 = _g28_cadamw_caut_pass2_nz_kernel[(caut_tot,)](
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
                    cs_f32,
                    BLOCK=_CADAMW_FLAT_BLOCK,
                    num_warps=8,
                )
                _record_kernel("_g28_cadamw_caut_pass1_nz_kernel", f"b{_CADAMW_FLAT_BLOCK}", ck1)
                _record_kernel("_g28_segsum2_s1_kernel", f"sb{_CADAMW_SEG_BLOCK}", ck_s1)
                _record_kernel("_g28_segsum2_s2_kernel", f"s2_{_CADAMW_S2_BLOCK}", ck_s2)
                _record_kernel("_g28_cadamw_caut_pass2_nz_kernel", f"b{_CADAMW_FLAT_BLOCK}", ck2)

    return _g28a_launch_fast_kernels


# =============================================================================
# 4. Lifecycle Handle & `install_g28a_flagship_v3_compat` Public Entrypoint
# =============================================================================


@dataclasses.dataclass
class _ModelCompatState:
    obj_ref: weakref.ReferenceType[nn.Module]
    gen_id: int
    refs: int
    opts: tuple[bool, bool, bool, bool]
    slots: list[_MethodSlot]
    installed_mod_ids: list[int]
    mem_corrupt_lease_ids: list[int]
    swiglu_guard_ids: list[int]
    ic2_g25_guard_ids: list[int]
    fp8_sdpa_eval_box: list[bool]
    held_global_shims: bool
    report: dict[str, Any]
    finalizer: Any


@dataclasses.dataclass
class _OptCompatState:
    obj_ref: weakref.ReferenceType[Any]
    gen_id: int
    refs: int
    slots: list[_MethodSlot]
    installed_ca_ids: list[int]
    child_ca_refs: list[weakref.ReferenceType[Any]]
    sched_cache: _PlanSegCache2
    held_global_shims: bool
    report: dict[str, Any]
    finalizer: Any


_MODEL_STATES: dict[int, _ModelCompatState] = {}
_OPT_STATES: dict[int, _OptCompatState] = {}
_INSTALLING_MODEL_IDS: set[int] = set()
_INSTALLING_OPT_IDS: set[int] = set()


def _finalize_model_state_locked(obj_id: int, gen_id: int) -> dict[str, Any]:
    st = _MODEL_STATES.get(obj_id)
    if st is None or st.gen_id != gen_id:
        return {"uninstalled": 0, "refs": 0}
    # `Astra v6 P1 #6`: Pop `_MODEL_STATES` & detach `finalizer` ONLY after every rollback step succeeds!
    st.fp8_sdpa_eval_box[0] = False
    restored, buried = _rollback_slots(st.slots)
    _prune_asym_thw_tls_for_mod_ids_locked(list(st.installed_mod_ids))
    _unregister_weak_mod_refs(_INSTALLED_MOD_REFS, st.installed_mod_ids)
    _unregister_weak_mod_refs(_SWIGLU_NVFP4_GUARD_REFS, st.swiglu_guard_ids)
    _unregister_weak_mod_refs(_IC2_G25_CORRUPT_REFS, st.ic2_g25_guard_ids)
    _release_mem_corrupt_leases_locked(st.mem_corrupt_lease_ids)
    _invalidate_installed_mod_lookup_caches()
    g_rep = {"refs": int(_GLOBAL_SHIMS["refs"]), "restored": 0, "buried": 0}
    if st.held_global_shims:
        g_rep = _release_global_compat_shims_locked()
        st.held_global_shims = False
    st.finalizer.detach()
    _MODEL_STATES.pop(obj_id, None)
    return {"uninstalled": restored, "buried": buried, "global_shims": g_rep, "refs": 0}


def _on_model_gc(obj_id: int, gen_id: int) -> None:
    if sys.is_finalizing():
        return
    with _LOCK:
        try:
            _finalize_model_state_locked(obj_id, gen_id)
        finally:
            st = _MODEL_STATES.get(obj_id)
            if st is not None and st.gen_id == gen_id and st.obj_ref() is None:
                _MODEL_STATES.pop(obj_id, None)


def _get_live_model_state_locked(raw: nn.Module) -> _ModelCompatState | None:
    oid = id(raw)
    st = _MODEL_STATES.get(oid)
    if st is None:
        return None
    if st.obj_ref() is not raw:
        _finalize_model_state_locked(oid, st.gen_id)
        return None
    return st


def _invalidate_child_ca_graphs(ca_list: list[Any]) -> None:
    for ca in ca_list:
        if ca is None:
            continue
        fp = getattr(ca, "_fast_plan", None)
        if fp is not None:
            fp.cg_graph = None
            fp.cg_key = None
            ws = getattr(fp, "warmed_streams", None)
            if isinstance(ws, set):
                ws.clear()
            _PLAN_GRAPH_KEEPALIVE.pop(id(fp), None)


def _finalize_opt_state_locked(obj_id: int, gen_id: int, *, sync_cuda: bool) -> dict[str, Any]:
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import _invalidate_matrix_opt_cudagraphs

    st = _OPT_STATES.get(obj_id)
    if st is None or st.gen_id != gen_id:
        return {"uninstalled": 0, "refs": 0}
    # `Astra v6 P1 #6`: Pop `_OPT_STATES` & detach `finalizer` ONLY after sync & every rollback step succeeds!
    if sync_cuda:
        _cuda_sync_if_initialized()
    restored, buried = _rollback_slots(st.slots)
    _unregister_weak_mod_refs(_INSTALLED_CADAMW_REFS, st.installed_ca_ids)
    # Invalidate EVERY surviving child `CautiousAdamW`'s `plan.cg_graph` BEFORE clearing `sched_cache` (`#3133` P1-6)!
    live_children = [r() for r in st.child_ca_refs]
    _invalidate_child_ca_graphs(live_children)
    st.child_ca_refs.clear()
    live_opt = st.obj_ref()
    if live_opt is not None:
        _invalidate_matrix_opt_cudagraphs(live_opt)
    st.sched_cache.clear()
    g_rep = {"refs": int(_GLOBAL_SHIMS["refs"]), "restored": 0, "buried": 0}
    if st.held_global_shims:
        g_rep = _release_global_compat_shims_locked()
        st.held_global_shims = False
    st.finalizer.detach()
    _OPT_STATES.pop(obj_id, None)
    return {"uninstalled": restored, "buried": buried, "global_shims": g_rep, "refs": 0}


def _on_opt_gc(obj_id: int, gen_id: int) -> None:
    if sys.is_finalizing():
        return
    with _LOCK:
        try:
            _finalize_opt_state_locked(obj_id, gen_id, sync_cuda=False)
        finally:
            st = _OPT_STATES.get(obj_id)
            if st is not None and st.gen_id == gen_id and st.obj_ref() is None:
                _OPT_STATES.pop(obj_id, None)


def _get_live_opt_state_locked(opt: Any) -> _OptCompatState | None:
    oid = id(opt)
    st = _OPT_STATES.get(oid)
    if st is None:
        return None
    if st.obj_ref() is not opt:
        _finalize_opt_state_locked(oid, st.gen_id, sync_cuda=False)
        return None
    return st


def _known_fa3d_qkv_classes() -> tuple[type, ...]:
    from second_opt.vos.attention_3d import FlashAttention3D

    out: list[type] = [FlashAttention3D]
    for m_nm, c_nm in (
        ("gb300_speedup_lab.fp8_trunk.fa3d_fused_prep", "FusedPrepFlashAttention3D"),
        ("gb300_speedup_lab.compile_stem.arch_speedups", "AsymKVFlashAttention3D"),
        ("gb300_speedup_lab.fp8_trunk.asymkv_fused_mxfp8", "FusedAsymKVFlashAttention3D"),
    ):
        with contextlib.suppress(Exception):
            mod = __import__(m_nm, fromlist=[c_nm])
            cls = getattr(mod, c_nm, None)
            if isinstance(cls, type):
                out.append(cls)
    return tuple(out)


def _install_model_compat_locked(
    raw: nn.Module,
    *,
    fp8_sdpa_eval: bool,
    allow_gmoe_eval_infer: bool,
    auto_refresh_bf16_shadows: bool,
    prefer_mxfp8_over_nvfp4_shared: bool,
) -> tuple[int, dict[str, Any]]:
    from second_opt.vos.attention_3d import FlashAttention3D
    from second_opt.vos.gmoe.layers import SwiGLUMLP, VideoGroupedMoE
    from second_opt.vos.models import (
        DecoderIterCorr2Pass,
        SelfBootstrappedMultiFrameBank,
        VOSHybridBlock,
    )

    # Validate weakref support BEFORE mutating any global or instance state (`#3133` P1-6)!
    raw_ref = weakref.ref(raw)

    opts = (
        bool(fp8_sdpa_eval),
        bool(allow_gmoe_eval_infer),
        bool(auto_refresh_bf16_shadows),
        bool(prefer_mxfp8_over_nvfp4_shared),
    )
    raw_id = id(raw)
    if raw_id in _INSTALLING_MODEL_IDS:
        raise RuntimeError("Reentrant install_g28a_flagship_v3_compat on the same model is not supported")
    existing = _get_live_model_state_locked(raw)
    if existing is not None:
        if existing.opts != opts:
            raise ValueError(
                f"install_g28a_flagship_v3_compat options mismatch on already-patched model: {opts} != {existing.opts}"
            )
        existing.refs += 1
        return existing.gen_id, {**existing.report, "refs": existing.refs}

    gen_id = next(_NEXT_GEN)
    slots: list[_MethodSlot] = []
    installed_mids: list[int] = []
    mc_lease_ids: list[int] = []
    swiglu_ids: list[int] = []
    ic2_g25_ids: list[int] = []
    fp8_eval_box: list[bool] = [bool(fp8_sdpa_eval)]
    held_global = False
    fa3d_known = _known_fa3d_qkv_classes()
    counts = {
        "causal_mask_blocks_patched": 0,
        "mem_corrupt_modules_patched": 0,
        "fa3d_vnorm_eval_patched": 0,
        "fa3d_asym_patched": 0,
        "gmoe_stabv2_patched": 0,
        "iter_corr_corrupt_patched": 0,
        "swiglu_nvfp4_guard_patched": 0,
    }

    _INSTALLING_MODEL_IDS.add(raw_id)
    try:
        global_info = _acquire_global_compat_shims_locked()
        held_global = True
        _invalidate_installed_mod_lookup_caches()

        for mod in _walk_unique_modules(raw):
            installed_mids.append(_register_weak_mod_ref(_INSTALLED_MOD_REFS, mod))
            # 1. `U-FV3-1`: `VOSHybridBlock._get_block_causal_mask` covered via refcounted class shim
            if isinstance(mod, VOSHybridBlock) and _is_known_class_method_definer(
                mod, "_get_block_causal_mask", (VOSHybridBlock,)
            ):
                counts["causal_mask_blocks_patched"] += 1

            # 2. `U-FV3-2` & `U-FV3-3`: `DecoderIterCorr2Pass` & `SelfBootstrappedMultiFrameBank` `set_mem_corrupt_prob`
            if (
                isinstance(mod, (DecoderIterCorr2Pass, SelfBootstrappedMultiFrameBank))
                and hasattr(mod, "set_mem_corrupt_prob")
                and _is_known_class_method_definer(
                    mod, "set_mem_corrupt_prob", (DecoderIterCorr2Pass, SelfBootstrappedMultiFrameBank)
                )
                and _is_whitelisted_instance_override(mod, "set_mem_corrupt_prob")
            ):
                mc_lease_ids.append(_acquire_mem_corrupt_lease_locked(mod))
                _install_slot(
                    slots,
                    gen_id,
                    mod,
                    "set_mem_corrupt_prob",
                    _make_g28a_set_mem_corrupt_prob,
                    "set_mem_corrupt",
                    is_module=True,
                )
                counts["mem_corrupt_modules_patched"] += 1

            # 3. `Seam A4`: `DecoderIterCorr2Pass` x `G25-B1` (order-independent!)
            if (
                type(mod) is DecoderIterCorr2Pass
                and _is_known_class_method_definer(mod, "forward", (DecoderIterCorr2Pass,))
                and hasattr(mod, "_mem_corrupt_enabled")
            ):
                if _is_whitelisted_instance_override(mod, "forward"):
                    ic2_g25_ids.append(_register_weak_mod_ref(_IC2_G25_CORRUPT_REFS, mod))
                    if _has_active_g25_iter_corr_in_dict(mod):
                        _install_slot(
                            slots,
                            gen_id,
                            mod,
                            "forward",
                            _make_g28a_iter_corr_forward,
                            "iter_corr_fwd",
                            is_module=True,
                        )
                    counts["iter_corr_corrupt_patched"] += 1

            # 4. `Seam A1`: `FlashAttention3D._forward_from_qkv` (+ `_forward_from_asym_qkv`)
            if isinstance(mod, FlashAttention3D) and hasattr(mod, "_forward_from_qkv"):
                if _is_known_class_method_definer(mod, "_forward_from_qkv", fa3d_known) and _is_whitelisted_instance_override(
                    mod, "_forward_from_qkv"
                ):
                    _install_slot(
                        slots,
                        gen_id,
                        mod,
                        "_forward_from_qkv",
                        lambda r, ab, sk: _make_g28a_fa3d_forward_from_qkv(r, ab, sk, fp8_eval_box),
                        "fa3d_qkv",
                        is_module=True,
                    )
                    counts["fa3d_vnorm_eval_patched"] += 1
                if (
                    hasattr(mod, "_forward_from_asym_qkv")
                    and _is_known_class_method_definer(mod, "_forward_from_asym_qkv", fa3d_known)
                    and _is_whitelisted_instance_override(mod, "_forward_from_asym_qkv")
                ):
                    _install_slot(
                        slots,
                        gen_id,
                        mod,
                        "_forward_from_asym_qkv",
                        lambda r, ab, sk: _make_g28a_fa3d_asym_forward_from_qkv(r, ab, sk, fp8_eval_box),
                        "fa3d_asym_qkv",
                        is_module=True,
                    )
                    counts["fa3d_asym_patched"] += 1

            # 5. `Seam A2` + `Seam A3`: `VideoGroupedMoE.forward`
            if type(mod) is VideoGroupedMoE and _is_known_class_method_definer(mod, "forward", (VideoGroupedMoE,)):
                if _is_whitelisted_instance_override(mod, "forward"):
                    _install_slot(
                        slots,
                        gen_id,
                        mod,
                        "forward",
                        lambda r, ab, sk: _make_g28a_gmoe_forward(
                            r,
                            ab,
                            sk,
                            allow_eval_infer=bool(allow_gmoe_eval_infer),
                            auto_refresh_bf16_shadows=bool(auto_refresh_bf16_shadows),
                        ),
                        "gmoe_fwd",
                        is_module=True,
                    )
                    counts["gmoe_stabv2_patched"] += 1

            # 6. `Seam A6`: `SwiGLUMLP` `_nvfp4_enabled` honor via `_GLOBAL_SHIMS` `_g27a._has_any_hooks` (`0` `__dict__` edits!)
            if type(mod) is SwiGLUMLP and _is_known_class_method_definer(mod, "forward", (SwiGLUMLP,)):
                if not bool(prefer_mxfp8_over_nvfp4_shared):
                    swiglu_ids.append(_register_weak_mod_ref(_SWIGLU_NVFP4_GUARD_REFS, mod))
                counts["swiglu_nvfp4_guard_patched"] += 1

        rep = {
            **counts,
            "global_shims": global_info,
            "opts": {
                "fp8_sdpa_eval": opts[0],
                "allow_gmoe_eval_infer": opts[1],
                "auto_refresh_bf16_shadows": opts[2],
                "prefer_mxfp8_over_nvfp4_shared": opts[3],
            },
            "refs": 1,
        }
        fin = weakref.finalize(raw, _on_model_gc, raw_id, gen_id)
        fin.atexit = False
    except BaseException:
        try:
            _rollback_slots(slots)
            _unregister_weak_mod_refs(_INSTALLED_MOD_REFS, installed_mids)
            _unregister_weak_mod_refs(_SWIGLU_NVFP4_GUARD_REFS, swiglu_ids)
            _unregister_weak_mod_refs(_IC2_G25_CORRUPT_REFS, ic2_g25_ids)
            _release_mem_corrupt_leases_locked(mc_lease_ids)
            _invalidate_installed_mod_lookup_caches()
        finally:
            if held_global:
                _release_global_compat_shims_locked()
        raise
    finally:
        _INSTALLING_MODEL_IDS.discard(raw_id)

    _MODEL_STATES[raw_id] = _ModelCompatState(
        obj_ref=raw_ref,
        gen_id=gen_id,
        refs=1,
        opts=opts,
        slots=slots,
        installed_mod_ids=installed_mids,
        mem_corrupt_lease_ids=mc_lease_ids,
        swiglu_guard_ids=swiglu_ids,
        ic2_g25_guard_ids=ic2_g25_ids,
        fp8_sdpa_eval_box=fp8_eval_box,
        held_global_shims=held_global,
        report=rep,
        finalizer=fin,
    )
    return gen_id, rep


def _release_model_compat_locked(raw: nn.Module) -> dict[str, Any]:
    st = _get_live_model_state_locked(raw)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    if st.refs > 1:
        st.refs -= 1
        return {"uninstalled": 0, "refs": st.refs}
    return _finalize_model_state_locked(id(raw), st.gen_id)


def _install_opt_compat_locked(opt: Any) -> tuple[int, dict[str, Any]]:
    from second_opt.optimizers.common import CautiousAdamW
    from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import (
        _discover_sub_optimizers,
        _invalidate_matrix_opt_cudagraphs,
    )

    # Validate weakref support BEFORE acquiring `_GLOBAL_SHIMS` (`#3133` P1-6: `optimizer=[]` -> `0` leaked refs)!
    opt_ref = weakref.ref(opt)

    opt_id = id(opt)
    if opt_id in _INSTALLING_OPT_IDS:
        raise RuntimeError("Reentrant install_g28a_flagship_v3_compat on the same optimizer is not supported")
    existing = _get_live_opt_state_locked(opt)
    if existing is not None:
        existing.refs += 1
        return existing.gen_id, {**existing.report, "refs": existing.refs}

    _cuda_sync_if_initialized()
    gen_id = next(_NEXT_GEN)
    slots: list[_MethodSlot] = []
    installed_ca_ids: list[int] = []
    child_ca_refs: list[weakref.ReferenceType[Any]] = []
    sched_cache = _PlanSegCache2()
    held_global = False
    counts = {"cadamw_nz2_segsum_patched": 0}

    _INSTALLING_OPT_IDS.add(opt_id)
    try:
        global_info = _acquire_global_compat_shims_locked()
        held_global = True
        _all_opts, _unified_list, cadamw_list = _discover_sub_optimizers(opt)
        for ca in cadamw_list:
            if not _is_known_class_method_definer(ca, "_launch_fast_kernels", (CautiousAdamW,)):
                continue
            if not _is_whitelisted_instance_override(ca, "_launch_fast_kernels"):
                continue
            fp_ex = getattr(ca, "_fast_plan", None)
            if (
                fp_ex is not None
                and getattr(fp_ex, "caut_total_blocks", 0) > 0
                and _device_is_sm103(fp_ex.device)
                and _is_fv3_two_lane_plan(fp_ex)
            ):
                from second_opt.optimizers.common import _CADAMW_FLAT_BLOCK

                sched_cache.put(fp_ex, _build_cadamw_seg_schedule2(fp_ex, flat_block=_CADAMW_FLAT_BLOCK))
            _install_slot(
                slots,
                gen_id,
                ca,
                "_launch_fast_kernels",
                lambda r, ab, sk: _make_g28a_cadamw_launch_fast_kernels(r, ab, sk, sched_cache),
                "cadamw_nz2",
                is_module=False,
            )
            if (
                hasattr(ca, "_try_fast_flat_step")
                and _is_known_class_method_definer(ca, "_try_fast_flat_step", (CautiousAdamW,))
                and _is_whitelisted_instance_override(ca, "_try_fast_flat_step")
            ):
                _install_slot(
                    slots,
                    gen_id,
                    ca,
                    "_try_fast_flat_step",
                    _make_g28a_cadamw_try_fast_flat_step,
                    "cadamw_fast_step_guard",
                    is_module=False,
                )
            installed_ca_ids.append(_register_weak_mod_ref(_INSTALLED_CADAMW_REFS, ca))
            child_ca_refs.append(weakref.ref(ca))
            counts["cadamw_nz2_segsum_patched"] += 1
        _invalidate_child_ca_graphs([r() for r in child_ca_refs])
        _invalidate_matrix_opt_cudagraphs(opt)
        rep = {**counts, "global_shims": global_info, "refs": 1}
        fin = weakref.finalize(opt, _on_opt_gc, opt_id, gen_id)
        fin.atexit = False
    except BaseException:
        try:
            _rollback_slots(slots)
            _unregister_weak_mod_refs(_INSTALLED_CADAMW_REFS, installed_ca_ids)
            _invalidate_child_ca_graphs([r() for r in child_ca_refs])
            _invalidate_matrix_opt_cudagraphs(opt)
        finally:
            if held_global:
                _release_global_compat_shims_locked()
        raise
    finally:
        _INSTALLING_OPT_IDS.discard(opt_id)

    _OPT_STATES[opt_id] = _OptCompatState(
        obj_ref=opt_ref,
        gen_id=gen_id,
        refs=1,
        slots=slots,
        installed_ca_ids=installed_ca_ids,
        child_ca_refs=child_ca_refs,
        sched_cache=sched_cache,
        held_global_shims=held_global,
        report=rep,
        finalizer=fin,
    )
    return gen_id, rep


def _release_opt_compat_locked(opt: Any) -> dict[str, Any]:
    st = _get_live_opt_state_locked(opt)
    if st is None:
        return {"uninstalled": 0, "refs": 0}
    if st.refs > 1:
        st.refs -= 1
        return {"uninstalled": 0, "refs": st.refs}
    return _finalize_opt_state_locked(id(opt), st.gen_id, sync_cuda=True)


def _release_standalone_global_lease(lease_box: list[bool]) -> None:
    if sys.is_finalizing():
        return
    with _LOCK:
        if lease_box[0]:
            lease_box[0] = False
            _GLOBAL_SHIMS["wildcard_refs"] = max(0, int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) - 1)
            _invalidate_installed_mod_lookup_caches()
            _release_global_compat_shims_locked()


class G28AHandle:
    """Single-release, `copy`/`deepcopy`/`pickle`-safe, weakref-only handle returned by `install_g28a_flagship_v3_compat`."""

    def __init__(
        self,
        model: nn.Module | None,
        model_gen_id: int | None,
        optimizer: Any | None,
        opt_gen_id: int | None,
        report: dict[str, Any],
        *,
        _released: bool = False,
        _standalone_lease: list[bool] | None = None,
    ) -> None:
        self._model_ref = weakref.ref(model) if model is not None else None
        self._model_gen_id = model_gen_id
        self._opt_ref = weakref.ref(optimizer) if optimizer is not None else None
        self._opt_gen_id = opt_gen_id
        self.report = copy.deepcopy(report)
        self._released = bool(_released)
        self._standalone_lease = _standalone_lease
        if _standalone_lease is not None and _standalone_lease[0]:
            fin = weakref.finalize(self, _release_standalone_global_lease, _standalone_lease)
            fin.atexit = False
            self._standalone_fin: Any = fin
        else:
            self._standalone_fin = None

    def __copy__(self) -> "G28AHandle":
        m = self._model_ref() if self._model_ref is not None else None
        o = self._opt_ref() if self._opt_ref is not None else None
        return G28AHandle(m, self._model_gen_id, o, self._opt_gen_id, self.report, _released=True)

    def __deepcopy__(self, memo: dict[int, Any]) -> "G28AHandle":
        out = G28AHandle(None, None, None, None, copy.deepcopy(self.report, memo), _released=True)
        memo[id(self)] = out
        return out

    def __getstate__(self) -> dict[str, Any]:
        return {"report": copy.deepcopy(self.report), "_released": True}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._model_ref = None
        self._model_gen_id = None
        self._opt_ref = None
        self._opt_gen_id = None
        self.report = state.get("report", {})
        self._released = True
        self._standalone_lease = None
        self._standalone_fin = None

    def uninstall(self) -> dict[str, Any]:
        with _LOCK:
            if self._released:
                return {"already_uninstalled": True, "global_refs": int(_GLOBAL_SHIMS["refs"])}
            # `Astra v5 P1 #4`: Commit `_released = True` and clear each sub-target ONLY after its own teardown succeeds!
            out: dict[str, Any] = {}
            if self._standalone_lease is not None and self._standalone_lease[0]:
                g_rep = _release_global_compat_shims_locked()
                self._standalone_lease[0] = False
                _GLOBAL_SHIMS["wildcard_refs"] = max(0, int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) - 1)
                _invalidate_installed_mod_lookup_caches()
                if self._standalone_fin is not None:
                    self._standalone_fin.detach()
                    self._standalone_fin = None
                self._standalone_lease = None
                out["global_shims"] = g_rep
            elif self._standalone_fin is not None:
                self._standalone_fin.detach()
                self._standalone_fin = None
            if self._model_ref is not None and self._model_gen_id is not None:
                m = self._model_ref()
                if m is not None:
                    st_m = _get_live_model_state_locked(m)
                    if st_m is not None and st_m.gen_id == self._model_gen_id:
                        out["model"] = _release_model_compat_locked(m)
                self._model_ref = None
                self._model_gen_id = None
            if self._opt_ref is not None and self._opt_gen_id is not None:
                o = self._opt_ref()
                if o is not None:
                    st_o = _get_live_opt_state_locked(o)
                    if st_o is not None and st_o.gen_id == self._opt_gen_id:
                        out["optimizer"] = _release_opt_compat_locked(o)
                self._opt_ref = None
                self._opt_gen_id = None
            self._released = True
            return out

    def __enter__(self) -> "G28AHandle":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.uninstall()


def install_g28a_flagship_v3_compat(
    model: nn.Module | None = None,
    optimizer: Any | None = None,
    *,
    fp8_sdpa_eval: bool = False,
    allow_gmoe_eval_infer: bool = True,
    auto_refresh_bf16_shadows: bool = True,
    prefer_mxfp8_over_nvfp4_shared: bool = False,
) -> G28AHandle:
    """Install Wave `G28-A1` Walnut `Flagship v3` compatibility & `sm_103a` fusion shims.

    Process-wide refcounted shims acquired while at least one `G28AHandle` is live (`#3129` P3-1):
    - `second_opt.vos.gdn2._gdn2_core_{fwd,w6_fwd}_impl` (`U-FV3-4` PyTorch 2.15 `eff_init` non-aliasing)
    - `second_opt.vos.attention_3d._apply_v_rmsnorm` + `FusedPrepFlashAttention3D` / `AsymKVFlashAttention3D` /
      `FusedAsymKVFlashAttention3D` / `S15` / `G26-A` (`Seam A1` single-execution `g28a_v_rmsnorm`)
    - `second_opt.vos.models.VOSHybridBlock._get_block_causal_mask` (`U-FV3-1` `AsymKV` causal mask)
    - `second_opt.vos.models._corrupt_{ic2_pass1_probs,mfbank_memory}` (`U-FV3-2/3` 0-sync / 0-RNG `prob == 0`)
    - `alf_and_query_mask_dropin.build_walnut_h4k4_gen20d_criterion` (`Seam A5` R6* `VOSLoss(v2)` + FV3 Gen20D)
    - `g27a._has_any_hooks`, `g25._make_iter_corr_forward`, `g27c._make_g27_cadamw_launch_fast_kernels`
      (order-independent companion bridges; active strictly on `G28-A1`-registered modules / FV3 2-lane plans)

    Options:
    - `fp8_sdpa_eval`: strictly opt-in (`False` by default per `#3122`); when `True`, allows `.eval()`
      `FlashAttention3D` to execute `sm_103a` `s15_fa3d_qkv_prep_fp8_sdpa` under exact per-tensor amax.
    - `model=None, optimizer=None`: acquires a standalone refcounted lease on the process-wide shims.
    """
    if model is not None and not isinstance(model, nn.Module):
        raise TypeError(f"Expected `model` to be nn.Module or None, got {type(model)!r}")

    raw = _unwrap_model(model) if model is not None else None
    # Validate weakrefability upfront BEFORE acquiring `_LOCK` or `_GLOBAL_SHIMS` (`#3133` P1-6)!
    if raw is not None:
        _ = weakref.ref(raw)
    if optimizer is not None:
        _ = weakref.ref(optimizer)

    with _LOCK:
        if raw is None and optimizer is None:
            lease = [True]
            g_info = _acquire_global_compat_shims_locked()
            _GLOBAL_SHIMS["wildcard_refs"] = int(_GLOBAL_SHIMS.get("wildcard_refs", 0)) + 1
            _invalidate_installed_mod_lookup_caches()
            return G28AHandle(
                None,
                None,
                None,
                None,
                {"global_shims": g_info, "global_refs": int(_GLOBAL_SHIMS["refs"])},
                _standalone_lease=lease,
            )

        m_gen: int | None = None
        o_gen: int | None = None
        rep: dict[str, Any] = {}

        if raw is not None:
            m_gen, m_rep = _install_model_compat_locked(
                raw,
                fp8_sdpa_eval=bool(fp8_sdpa_eval),
                allow_gmoe_eval_infer=bool(allow_gmoe_eval_infer),
                auto_refresh_bf16_shadows=bool(auto_refresh_bf16_shadows),
                prefer_mxfp8_over_nvfp4_shared=bool(prefer_mxfp8_over_nvfp4_shared),
            )
            rep["model"] = m_rep
        try:
            if optimizer is not None:
                o_gen, o_rep = _install_opt_compat_locked(optimizer)
                rep["optimizer"] = o_rep
        except BaseException:
            if raw is not None and m_gen is not None:
                _release_model_compat_locked(raw)
            raise

        return G28AHandle(raw, m_gen, optimizer if o_gen is not None else None, o_gen, rep)


def uninstall_g28a_flagship_v3_compat(
    model_or_handle: nn.Module | G28AHandle | None = None,
    optimizer: Any | None = None,
) -> dict[str, Any]:
    """Release one `G28-A1` reference from `model_or_handle` and/or `optimizer`."""
    if isinstance(model_or_handle, G28AHandle):
        return model_or_handle.uninstall()
    if model_or_handle is not None and not isinstance(model_or_handle, nn.Module):
        raise TypeError(f"Expected nn.Module, G28AHandle, or None, got {type(model_or_handle)!r}")
    out: dict[str, Any] = {}
    with _LOCK:
        if model_or_handle is not None:
            out["model"] = _release_model_compat_locked(_unwrap_model(model_or_handle))
        if optimizer is not None:
            out["optimizer"] = _release_opt_compat_locked(optimizer)
    return out


def g28a_status(model: nn.Module | None = None, optimizer: Any | None = None) -> dict[str, Any]:
    with _LOCK:
        res: dict[str, Any] = {"global_shim_refs": int(_GLOBAL_SHIMS["refs"])}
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
# 5. `G28FastFlagshipV3Teacher` (`512:16` & `1024:16` Frozen Teacher Fastpath)
# =============================================================================


class _StaticMXFP8WeightCache:
    """Strict teacher-owned static `(w_fp8, w_scale_e8m0)` cache (`#3133` P1-7, `Astra P1-18`).

    - Admits ONLY tensors demonstrably owned by this teacher's live `model.parameters()` (rejects foreign
      `nn.Parameter`s even when sharing storage, `G27-A` `is_weight=True` activations, `is_neg()` / `is_conj()`
      views, and cross-device/offset/shape/stride aliases!).
    - Checks `_is_fake_or_meta` and `is_inference()` BEFORE reading `_version`.
    - Materializes all cached tensors under `with torch.inference_mode(False), torch.no_grad():` so `0`
      `is_inference()` tensors ever reside in the cache.
    """

    def __init__(self, on_evict_graphs: Callable[[], None] | None = None) -> None:
        # Maps `key -> ((q_r, s_r, q_c, s_c), [ready_event_or_None], waited_stream_ids, recorded_stream_ids)` (`Astra v4 P1 #18, #19`!)
        self._single: dict[tuple[Any, ...], tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], list[Any], set[int], set[int]]] = {}
        self._packed2: dict[tuple[Any, ...], tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], list[Any], set[int], set[int]]] = {}
        self._owner_by_id: dict[int, tuple[weakref.ReferenceType[nn.Parameter], torch.device, int, tuple[int, ...], tuple[int, ...], torch.dtype]] = {}
        self._on_evict_graphs = on_evict_graphs

    def clear(self) -> None:
        self._single.clear()
        self._packed2.clear()

    def refresh_param_ptrs(self, model: nn.Module | None) -> None:
        by_id: dict[int, tuple[weakref.ReferenceType[nn.Parameter], torch.device, int, tuple[int, ...], tuple[int, ...], torch.dtype]] = {}
        if model is not None:
            for p in model.parameters():
                if _is_fake_or_meta(p) or p.is_inference() or p.is_neg() or p.is_conj():
                    continue
                by_id[id(p)] = (
                    weakref.ref(p),
                    p.device,
                    int(p.storage_offset()),
                    tuple(int(s) for s in p.shape),
                    tuple(int(st) for st in p.stride()),
                    p.dtype,
                )
        self._owner_by_id = by_id

    def _resolve_teacher_owner(self, w: torch.Tensor) -> tuple[int, int] | None:
        if (
            not isinstance(w, torch.Tensor)
            or _is_fake_or_meta(w)
            or w.is_inference()
            or (not w.is_cuda)
            or w.is_neg()
            or w.is_conj()
        ):
            return None
        own = self._owner_by_id.get(id(w))
        if own is not None:
            p_obj = own[0]()
            if (
                p_obj is w
                and w.device == own[1]
                and int(w.storage_offset()) == own[2]
                and tuple(int(s) for s in w.shape) == own[3]
                and tuple(int(st) for st in w.stride()) == own[4]
                and w.dtype == own[5]
            ):
                return (id(p_obj), int(p_obj._version))
            return None
        # Reject ALL foreign `nn.Parameter`s (including storage-sharing aliases!); only admit direct non-Parameter
        # `.detach()` / identity views whose `_base` is an owned teacher `nn.Parameter` with identical metadata!
        if isinstance(w, nn.Parameter):
            return None
        base = w._base
        if base is None:
            return None
        own_b = self._owner_by_id.get(id(base))
        if own_b is None:
            return None
        p_base = own_b[0]()
        if (
            p_base is not base
            or _is_fake_or_meta(p_base)
            or p_base.is_inference()
            or p_base.is_neg()
            or p_base.is_conj()
            or w.device != p_base.device
            or int(w.data_ptr()) != int(p_base.data_ptr())
            or int(w.storage_offset()) != int(p_base.storage_offset())
            or tuple(int(s) for s in w.shape) != tuple(int(s) for s in p_base.shape)
            or tuple(int(st) for st in w.stride()) != tuple(int(st) for st in p_base.stride())
            or w.dtype != p_base.dtype
        ):
            return None
        return (id(p_base), int(p_base._version))

    def all_cached_tensors(self) -> tuple[torch.Tensor, ...]:
        out: list[torch.Tensor] = []
        for tup, _ev, _wsid, _rsid in itertools.chain(self._single.values(), self._packed2.values()):
            for t in tup:
                if isinstance(t, torch.Tensor):
                    out.append(t)
        return tuple(out)

    @staticmethod
    def _record_producer_ready_event(dev: torch.device) -> tuple[bool, list[Any], set[int], set[int]]:
        if dev.type != "cuda":
            return True, [None], set(), set()
        try:
            with torch.cuda.device(dev):
                cur_s = torch.cuda.current_stream(dev)
                sid = int(getattr(cur_s, "cuda_stream", id(cur_s)))
                ev = torch.cuda.Event()
                ev.record(cur_s)
                return True, [ev], {sid}, {sid}
        except Exception:
            # `Astra v4 P1 #19`: Fail closed (do NOT insert into cache without an established producer readiness event)!
            return False, [None], set(), set()

    @staticmethod
    def _record_consumer_lifetime(
        res: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        cur_s: Any,
        cur_sid: int,
        recorded_sids: set[int],
        capturing: bool,
    ) -> bool:
        if capturing and not bool(getattr(_TLS, "in_own_teacher_cudagraph_capture", False)):
            # `Astra v6 P1 #4`: External graph capture (even on a previously warmed stream in `recorded_sids`!) does NOT
            # hold `pinned_deps` across future `invalidate_caches()`/`close()` -> always compute fresh owned tensors!
            return False
        if cur_sid in recorded_sids:
            return True
        if capturing:
            return False
        try:
            for t in res:
                if isinstance(t, torch.Tensor) and t.is_cuda:
                    t.record_stream(cur_s)
        except Exception:
            return False
        recorded_sids.add(cur_sid)
        return True

    @classmethod
    def _ensure_producer_ready_on_current_stream(
        cls,
        res: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ev_box: list[Any],
        waited_sids: set[int],
        recorded_sids: set[int],
        dev: torch.device,
    ) -> bool:
        if dev.type != "cuda":
            return True
        cur_s = torch.cuda.current_stream(dev)
        cur_sid = int(getattr(cur_s, "cuda_stream", id(cur_s)))
        capturing = _is_cuda_stream_capturing(dev)
        ev = ev_box[0] if ev_box else None
        if ev is not None and cur_sid not in waited_sids:
            if capturing:
                # In `cudaStreamCaptureModeGlobal`, BOTH `cudaEventQuery` and `cudaStreamWaitEvent(uncaptured_ev)`
                # invalidate stream capture! Fall back to computing directly on the capturing stream (`0` stale bytes, `0` capture error)!
                return False
            ready_now = False
            with contextlib.suppress(Exception):
                ready_now = bool(ev.query())
            if ready_now:
                ev_box[0] = None
            else:
                cur_s.wait_event(ev)
                waited_sids.add(cur_sid)
        # `Astra v4 P1 #18` & `Astra v5 P1 #10`: Require successful `record_stream` before accepting any foreign-stream hit!
        return bool(cls._record_consumer_lifetime(res, cur_s, cur_sid, recorded_sids, capturing))

    @property
    def num_entries(self) -> int:
        return len(self._single) + len(self._packed2)

    @property
    def cached_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for t in self.all_cached_tensors())

    def get_or_quant_single(
        self,
        w: torch.Tensor,
        *,
        out_is_e5m2: bool,
        need_row: bool,
        need_col: bool,
        round_fp32: bool,
        native_e8m0: bool,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if need_col or out_is_e5m2:
            return compute_fn()
        owner_tok = self._resolve_teacher_owner(w)
        if owner_tok is None:
            return compute_fn()
        key = (
            owner_tok[0],
            owner_tok[1],
            int(w.data_ptr()),
            tuple(w.shape),
            tuple(w.stride()),
            w.dtype,
            w.device.type,
            _canonical_device_index(w.device),
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
            bool(round_fp32),
            bool(native_e8m0),
        )
        hit = self._single.get(key)
        if hit is not None:
            res_hit, ev_box_hit, waited_sids_hit, rec_sids_hit = hit
            if self._ensure_producer_ready_on_current_stream(
                res_hit, ev_box_hit, waited_sids_hit, rec_sids_hit, w.device
            ):
                _stat("static_mxfp8_hits")
                return res_hit
            return compute_fn()
        if _is_cuda_stream_capturing(w.device):
            return compute_fn()
        _stat("static_mxfp8_misses")
        if len(self._single) >= 512:
            if self._on_evict_graphs is not None:
                self._on_evict_graphs()
            self._single.clear()
        with torch.inference_mode(False), torch.no_grad():
            q_r, s_r, q_c, s_c = compute_fn()
            res = (
                q_r.clone() if q_r.is_inference() else q_r,
                s_r.clone() if s_r.is_inference() else s_r,
                q_c.clone() if q_c.is_inference() else q_c,
                s_c.clone() if s_c.is_inference() else s_c,
            )
            ok_ev, ev_new, wsid_new, rsid_new = self._record_producer_ready_event(w.device)
        if ok_ev:
            self._single[key] = (res, ev_new, wsid_new, rsid_new)
        return res

    def get_or_quant_packed2(
        self,
        w0: torch.Tensor,
        w1: torch.Tensor,
        *,
        pack_axis: int,
        out_is_e5m2: bool,
        need_row: bool,
        need_col: bool,
        compute_fn: Callable[[], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if need_col or out_is_e5m2:
            return compute_fn()
        own0 = self._resolve_teacher_owner(w0)
        own1 = self._resolve_teacher_owner(w1)
        if own0 is None or own1 is None:
            return compute_fn()
        key = (
            own0[0],
            own0[1],
            int(w0.data_ptr()),
            tuple(w0.shape),
            tuple(w0.stride()),
            w0.dtype,
            own1[0],
            own1[1],
            int(w1.data_ptr()),
            tuple(w1.shape),
            tuple(w1.stride()),
            w1.dtype,
            w0.device.type,
            _canonical_device_index(w0.device),
            int(pack_axis),
            bool(out_is_e5m2),
            bool(need_row),
            bool(need_col),
        )
        hit = self._packed2.get(key)
        if hit is not None:
            res_hit, ev_box_hit, waited_sids_hit, rec_sids_hit = hit
            if self._ensure_producer_ready_on_current_stream(
                res_hit, ev_box_hit, waited_sids_hit, rec_sids_hit, w0.device
            ):
                _stat("static_mxfp8_packed2_hits")
                return res_hit
            return compute_fn()
        if _is_cuda_stream_capturing(w0.device):
            return compute_fn()
        _stat("static_mxfp8_packed2_misses")
        if len(self._packed2) >= 256:
            if self._on_evict_graphs is not None:
                self._on_evict_graphs()
            self._packed2.clear()
        with torch.inference_mode(False), torch.no_grad():
            q_r, s_r, q_c, s_c = compute_fn()
            res = (
                q_r.clone() if q_r.is_inference() else q_r,
                s_r.clone() if s_r.is_inference() else s_r,
                q_c.clone() if q_c.is_inference() else q_c,
                s_c.clone() if s_c.is_inference() else s_c,
            )
            ok_ev, ev_new, wsid_new, rsid_new = self._record_producer_ready_event(w0.device)
        if ok_ev:
            self._packed2[key] = (res, ev_new, wsid_new, rsid_new)
        return res


_STATIC_MXFP8_HOOK_STATE: dict[str, Any] = {
    "refs": 0,
    "entries": [],
}


def _acquire_static_mxfp8_teacher_hooks_locked() -> None:
    if _STATIC_MXFP8_HOOK_STATE["refs"] > 0:
        _STATIC_MXFP8_HOOK_STATE["refs"] += 1
        return

    from gb300_speedup_lab.fp8_trunk import gluon_mxfp8_s15c_sm103 as _w13
    from gb300_speedup_lab.walnut_h4k4_lab import g27_1024_mxfp8_dualquant_dswiglu_sm103 as _g27a

    entries: list[_GlobalHookEntry] = []
    try:
        prev_w13_q = _w13._impl_w13_mxfp8_quant_tma
        ab_q = [True]

        def _teacher_w13_quant_tma(
            x: torch.Tensor,
            out_is_e5m2: bool,
            need_row: bool,
            need_col: bool,
            is_weight: bool = False,
        ):
            cache: _StaticMXFP8WeightCache | None = getattr(_TLS, "active_teacher_mxfp8_cache", None)
            if (
                ab_q[0]
                and cache is not None
                and bool(is_weight)
                and (not need_col)
                and (not out_is_e5m2)
                and (not torch.is_grad_enabled())
                and (not torch.compiler.is_compiling())
            ):
                return cache.get_or_quant_single(
                    x,
                    out_is_e5m2=bool(out_is_e5m2),
                    need_row=bool(need_row),
                    need_col=bool(need_col),
                    round_fp32=True,
                    native_e8m0=True,
                    compute_fn=lambda: prev_w13_q(x, out_is_e5m2, need_row, need_col, is_weight),
                )
            return prev_w13_q(x, out_is_e5m2, need_row, need_col, is_weight)

        _w13._impl_w13_mxfp8_quant_tma = _teacher_w13_quant_tma
        entries.append(_GlobalHookEntry(_w13, "_impl_w13_mxfp8_quant_tma", prev_w13_q, _teacher_w13_quant_tma, ab_q))

        prev_w13_p2 = _w13._impl_w13_mxfp8_quant_packed2_tma
        ab_p2 = [True]

        def _teacher_w13_quant_packed2_tma(
            x0: torch.Tensor,
            x1: torch.Tensor,
            pack_axis: int,
            out_is_e5m2: bool,
            need_row: bool,
            need_col: bool,
        ):
            cache: _StaticMXFP8WeightCache | None = getattr(_TLS, "active_teacher_mxfp8_cache", None)
            if (
                ab_p2[0]
                and cache is not None
                and int(pack_axis) == 0
                and (not need_col)
                and (not out_is_e5m2)
                and (not torch.is_grad_enabled())
                and (not torch.compiler.is_compiling())
            ):
                return cache.get_or_quant_packed2(
                    x0,
                    x1,
                    pack_axis=int(pack_axis),
                    out_is_e5m2=bool(out_is_e5m2),
                    need_row=bool(need_row),
                    need_col=bool(need_col),
                    compute_fn=lambda: prev_w13_p2(x0, x1, pack_axis, out_is_e5m2, need_row, need_col),
                )
            return prev_w13_p2(x0, x1, pack_axis, out_is_e5m2, need_row, need_col)

        _w13._impl_w13_mxfp8_quant_packed2_tma = _teacher_w13_quant_packed2_tma
        entries.append(
            _GlobalHookEntry(_w13, "_impl_w13_mxfp8_quant_packed2_tma", prev_w13_p2, _teacher_w13_quant_packed2_tma, ab_p2)
        )

        prev_g27_dq = _g27a.launch_g27_mxfp8_tma_dualquant
        ab_dq = [True]

        def _teacher_g27_dualquant(
            x: torch.Tensor,
            *,
            need_row: bool = True,
            need_col: bool = True,
            round_fp32: bool = True,
            native_e8m0: bool = True,
            relu2_fwd: bool = False,
            is_weight: bool = False,
        ):
            cache: _StaticMXFP8WeightCache | None = getattr(_TLS, "active_teacher_mxfp8_cache", None)
            if (
                ab_dq[0]
                and cache is not None
                and bool(is_weight)
                and (not relu2_fwd)
                and (not need_col)
                and (not torch.is_grad_enabled())
                and (not torch.compiler.is_compiling())
            ):
                return cache.get_or_quant_single(
                    x,
                    out_is_e5m2=False,
                    need_row=bool(need_row),
                    need_col=bool(need_col),
                    round_fp32=bool(round_fp32),
                    native_e8m0=bool(native_e8m0),
                    compute_fn=lambda: prev_g27_dq(
                        x,
                        need_row=need_row,
                        need_col=need_col,
                        round_fp32=round_fp32,
                        native_e8m0=native_e8m0,
                        relu2_fwd=relu2_fwd,
                        is_weight=is_weight,
                    ),
                )
            return prev_g27_dq(
                x,
                need_row=need_row,
                need_col=need_col,
                round_fp32=round_fp32,
                native_e8m0=native_e8m0,
                relu2_fwd=relu2_fwd,
                is_weight=is_weight,
            )

        _g27a.launch_g27_mxfp8_tma_dualquant = _teacher_g27_dualquant
        entries.append(_GlobalHookEntry(_g27a, "launch_g27_mxfp8_tma_dualquant", prev_g27_dq, _teacher_g27_dualquant, ab_dq))
    except BaseException:
        for e in reversed(entries):
            e.active_box[0] = False
            with contextlib.suppress(BaseException):
                setattr(e.target_obj, e.attr_name, e.prev_val)
        raise

    _STATIC_MXFP8_HOOK_STATE["entries"] = entries
    _STATIC_MXFP8_HOOK_STATE["refs"] = 1


def _release_static_mxfp8_teacher_hooks_locked() -> dict[str, int]:
    if _STATIC_MXFP8_HOOK_STATE["refs"] <= 0:
        return {"refs": 0, "restored": 0, "buried": 0}
    _STATIC_MXFP8_HOOK_STATE["refs"] -= 1
    if _STATIC_MXFP8_HOOK_STATE["refs"] > 0:
        return {"refs": int(_STATIC_MXFP8_HOOK_STATE["refs"]), "restored": 0, "buried": 0}
    entries: list[_GlobalHookEntry] = list(_STATIC_MXFP8_HOOK_STATE["entries"])
    _STATIC_MXFP8_HOOK_STATE["entries"] = []
    restored = 0
    buried = 0
    for e in reversed(entries):
        e.active_box[0] = False
        if getattr(e.target_obj, e.attr_name, None) is e.our_val:
            setattr(e.target_obj, e.attr_name, e.prev_val)
            restored += 1
        else:
            buried += 1
    return {"refs": 0, "restored": restored, "buried": buried}


# `id(raw_model) -> (weakref.ref(raw_model), owner_token)` preventing overlapping OR closed-predecessor clobbers (`Astra v3 P1 #10, #11`)!
_ACTIVE_TEACHER_MODELS: dict[int, tuple[weakref.ReferenceType[nn.Module], object]] = {}

_LAZY_DERIVED_CACHE_ATTRS: frozenset[str] = frozenset(
    {
        "_rope_tables",
        "_asym_rope_tables",
        "_causal_mask_cache",
        "_eval_filter_cache",
        "_eval_k_fft_cache",
        "_eval_k_fft_key",
        "_eval_t_fft_cache",
        "_eval_t_fft_key",
        "_coord_cache",
        "_ptr_grid_cache",
        "_grid_cache",
        "_scan_mask_cache",
        "_last_sprint_info",
        "last_router_stats",
        "_last_router_stats",
        "_fp8_sdpa_static_ls",
        "_fp8_sdpa_static_kv_ls",
        "_w1_bf16_shadow",
        "_w2_bf16_shadow",
    }
)

_MODULE_INTERNAL_DICT_KEYS: frozenset[str] = frozenset(
    {
        "training",
        "_parameters",
        "_buffers",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_modules",
        "_step_train_forward_ran",
        "_nvfp4_qkv_ring_rotated_this_step",
        "_orig_mod",
        "_torchdynamo_orig_callable",
        "_compile_kwargs",
        "_compiled_call_impl",
        _PREV_STASH_ATTR,
    }
)

_INTERNAL_STASH_PREFIXES: tuple[str, ...] = (
    "_g25",
    "_g26",
    "_g27",
    "_g28",
    "_w13",
    "_s15",
    "_torchdynamo",
)


def _clone_pure_host_attr(
    val: Any,
    memo: dict[int, Any] | None = None,
    _depth: int = 0,
    container_snaps: list[tuple[str, Any, Any]] | None = None,
) -> tuple[bool, Any]:
    """Clone/snapshot pure Python host containers with shared-alias memoization (`Astra v4 P1 #16`, `Astra v5 P1 #9`).

    - Plain untracked `torch.Tensor` attributes return `(False, val)` so CUDAGraph speculation is bypassed BEFORE Warmup #1!
    - When `container_snaps` is supplied, mutable containers (`list`, `dict`, `set`, mutable `dataclass`) keep their exact
      object identity and record `(kind, orig_container, saved_contents)` once per `id(val)` for in-place restoration!
    """
    if _depth > 8:
        return False, val
    if isinstance(
        val,
        (
            bool,
            int,
            float,
            str,
            bytes,
            type(None),
            enum.Enum,
            torch.dtype,
            torch.device,
            torch.memory_format,
            torch.layout,
            weakref.ReferenceType,
        ),
    ):
        return True, val
    if isinstance(val, torch.Tensor):
        return False, val
    if isinstance(val, nn.Module) or callable(val):
        return True, val
    mm = memo if memo is not None else {}
    vid = id(val)
    if vid in mm:
        prev_ok, prev_obj = mm[vid]
        return bool(prev_ok), prev_obj
    if type(val) is list:
        out_l: list[Any] = []
        target_l = val if container_snaps is not None else out_l
        mm[vid] = (True, target_l)
        ok_l = True
        for x in val:
            ox, cx = _clone_pure_host_attr(x, mm, _depth + 1, container_snaps)
            ok_l = ok_l and ox
            out_l.append(cx)
        mm[vid] = (ok_l, target_l)
        if container_snaps is not None:
            container_snaps.append(("list", val, out_l))
        return ok_l, target_l
    if type(val) is tuple:
        ok_t = True
        items_t: list[Any] = []
        for x in val:
            ox, cx = _clone_pure_host_attr(x, mm, _depth + 1, container_snaps)
            ok_t = ok_t and ox
            items_t.append(cx)
        res_t = val if (container_snaps is not None and all(a is b for a, b in zip(val, items_t))) else tuple(items_t)
        mm[vid] = (ok_t, res_t)
        return ok_t, res_t
    if type(val) is set:
        out_s: set[Any] = set()
        target_s = val if container_snaps is not None else out_s
        mm[vid] = (True, target_s)
        ok_s = True
        for x in val:
            ox, cx = _clone_pure_host_attr(x, mm, _depth + 1, container_snaps)
            ok_s = ok_s and ox
            out_s.add(cx)
        mm[vid] = (ok_s, target_s)
        if container_snaps is not None:
            container_snaps.append(("set", val, out_s))
        return ok_s, target_s
    if type(val) is frozenset:
        ok_fs = True
        items_fs: list[Any] = []
        for x in val:
            ox, cx = _clone_pure_host_attr(x, mm, _depth + 1, container_snaps)
            ok_fs = ok_fs and ox
            items_fs.append(cx)
        res_fs = frozenset(items_fs)
        mm[vid] = (ok_fs, res_fs)
        return ok_fs, res_fs
    if type(val) is dict:
        out_d: dict[Any, Any] = {}
        target_d = val if container_snaps is not None else out_d
        mm[vid] = (True, target_d)
        ok_d = True
        for k, v in val.items():
            ok_k, ck = _clone_pure_host_attr(k, mm, _depth + 1, container_snaps)
            ok_v, cv = _clone_pure_host_attr(v, mm, _depth + 1, container_snaps)
            ok_d = ok_d and ok_k and ok_v
            out_d[ck] = cv
        mm[vid] = (ok_d, target_d)
        if container_snaps is not None:
            container_snaps.append(("dict", val, out_d))
        return ok_d, target_d
    if dataclasses.is_dataclass(val) and not isinstance(val, type):
        try:
            dc_params = getattr(val, "__dataclass_params__", None)
            is_frozen = bool(getattr(dc_params, "frozen", False))
            if container_snaps is not None and not is_frozen:
                mm[vid] = (True, val)
            ok_dc = True
            f_map: dict[str, Any] = {}
            for f in dataclasses.fields(val):
                of, cf = _clone_pure_host_attr(getattr(val, f.name), mm, _depth + 1, container_snaps)
                ok_dc = ok_dc and of
                f_map[f.name] = cf
            if container_snaps is not None and not is_frozen:
                mm[vid] = (ok_dc, val)
                container_snaps.append(("dc", val, f_map))
                return ok_dc, val
            res_dc = dataclasses.replace(val, **f_map)
            mm[vid] = (ok_dc, res_dc)
            return ok_dc, res_dc
        except Exception:
            return False, val
    return False, val


def _host_attr_sig(val: Any, _depth: int = 0) -> Any:
    """Compute structural host signature without materializing or copying GPU tensors."""
    if _depth > 8:
        return ("depth_cap", id(val))
    if isinstance(val, (torch.Tensor, nn.Module)) or callable(val):
        return ("obj_id", id(val))
    enc = _encode_dep_cfg_val(val, depth=_depth)
    if enc is not None:
        return enc
    if isinstance(val, list):
        return ("list_mix", tuple(_host_attr_sig(x, _depth + 1) for x in val))
    if isinstance(val, tuple) and type(val) is tuple:
        return ("tuple_mix", tuple(_host_attr_sig(x, _depth + 1) for x in val))
    if isinstance(val, dict) and type(val) is dict:
        return ("dict_mix", tuple(sorted((repr(k), _host_attr_sig(v, _depth + 1)) for k, v in val.items())))
    if isinstance(val, (set, frozenset)):
        return ("set_mix", type(val).__name__, len(val), tuple(sorted(repr(_host_attr_sig(x, _depth + 1)) for x in val)))
    return ("py_id", id(val), repr(type(val)))


def _set_param_requires_grad_safe(p: torch.Tensor, req_g: bool) -> None:
    """Restore `requires_grad` safely on BOTH normal and `inference_mode()`-created parameters (`Astra P1-14`)."""
    if (not _is_fake_or_meta(p)) and p.is_inference():
        with torch.inference_mode():
            p.requires_grad_(bool(req_g))
    else:
        with torch.inference_mode(False):
            p.requires_grad_(bool(req_g))


def _restore_tensor_layout_to_stride(t: torch.Tensor, target_stride: tuple[int, ...] | None) -> torch.Tensor:
    if target_stride is None or _is_fake_or_meta(t) or tuple(int(s) for s in t.stride()) == target_stride:
        return t
    with torch.inference_mode(False), torch.no_grad():
        c_contig = t.detach().contiguous()
        if tuple(int(s) for s in c_contig.stride()) == target_stride:
            return c_contig
        if t.ndim == 4:
            c_cl = t.detach().contiguous(memory_format=torch.channels_last)
            if tuple(int(s) for s in c_cl.stride()) == target_stride:
                return c_cl
        # `Astra v3 P2 #4`: For 1x1 convs `(C_out, C_in, 1, 1)`, BOTH `(C_in, 1, 1, 1)` and `(C_in, 1, C_in, C_in)`
        # satisfy `.is_contiguous()`, so `.contiguous()` is a no-op! Materialize exact `target_stride` via `empty_strided`:
        with contextlib.suppress(RuntimeError):
            out_s = torch.empty_strided(
                tuple(int(s) for s in t.shape), target_stride, device=t.device, dtype=t.dtype
            )
            out_s.copy_(t.detach())
            if tuple(int(s) for s in out_s.stride()) == target_stride:
                return out_s
    return t


def _encode_dep_cfg_val(v: Any, depth: int = 0) -> Any:
    """Recursively encode module config scalars, nested tuples/lists/dicts, & dataclasses (`Astra v3 P1 #14`)."""
    if depth > 5:
        return None
    if v is None:
        return ("none", None)
    if isinstance(v, bool):
        return ("bool", v)
    if isinstance(v, int):
        return ("int", v)
    if isinstance(v, float):
        return ("float", "nan" if v != v else v)
    if isinstance(v, str):
        return ("str", v)
    if isinstance(v, bytes):
        return ("bytes", v)
    if isinstance(v, enum.Enum):
        return ("enum", type(v).__qualname__, v.name)
    if isinstance(v, torch.dtype):
        return ("dtype", str(v))
    if isinstance(v, torch.device):
        return ("device", str(v))
    if isinstance(v, (tuple, list)):
        if len(v) > 64:
            return None
        enc_items: list[Any] = []
        for item in v:
            ev = _encode_dep_cfg_val(item, depth + 1)
            if ev is None:
                return None
            enc_items.append(ev)
        return (type(v).__name__, tuple(enc_items))
    if isinstance(v, (set, frozenset)):
        if len(v) > 64:
            return None
        enc_set_items: list[tuple[str, Any]] = []
        for item in v:
            ev = _encode_dep_cfg_val(item, depth + 1)
            if ev is None:
                return None
            enc_set_items.append((repr(ev), ev))
        enc_set_items.sort(key=lambda pair: pair[0])
        return (type(v).__name__, tuple(ev for _, ev in enc_set_items))
    if isinstance(v, dict):
        if len(v) > 32:
            return None
        # `Astra v4 P1 #9`: Encode dict keys with full type tags (`("int", 1)` vs `("str", "1")`) so `{1: 5}` != `{"1": 5}`!
        enc_kv: list[tuple[str, Any, Any]] = []
        for dk, dv in v.items():
            ek = _encode_dep_cfg_val(dk, depth + 1)
            if ek is None:
                return None
            ev = _encode_dep_cfg_val(dv, depth + 1)
            if ev is None:
                return None
            enc_kv.append((repr(ek), ek, ev))
        enc_kv.sort(key=lambda row: row[0])
        return ("dict", tuple((ek, ev) for _, ek, ev in enc_kv))
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        dc_rows: list[tuple[str, Any]] = []
        for f in dataclasses.fields(v):
            ev = _encode_dep_cfg_val(getattr(v, f.name, None), depth + 1)
            if ev is not None:
                dc_rows.append((f.name, ev))
        return ("dc", type(v).__qualname__, tuple(dc_rows))
    return None


def _compute_module_rope_sig(sub: nn.Module) -> tuple[Any, ...] | None:
    if not (hasattr(sub, "_rope_tables") or hasattr(sub, "_asym_rope_tables") or hasattr(sub, "_default_rope_cos")):
        return None
    return (
        _encode_dep_cfg_val(getattr(sub, "use_3d_rope", None)),
        _encode_dep_cfg_val(getattr(sub, "temporal_rope", None)),
        _encode_dep_cfg_val(getattr(sub, "rope_mode", None)),
        _encode_dep_cfg_val(getattr(sub, "rope_dims", None)),
        _encode_dep_cfg_val(getattr(sub, "rope_theta", None)),
        _encode_dep_cfg_val(getattr(sub, "temporal_theta", None)),
        _encode_dep_cfg_val(getattr(sub, "_fov_norm_rope", None)),
        _encode_dep_cfg_val(getattr(sub, "_rope_ref_hw", None)),
        _encode_dep_cfg_val(getattr(sub, "_default_grid_thw", None)),
        _encode_dep_cfg_val(getattr(sub, "head_dim", None)),
    )


def _rebuild_module_default_rope_buffers(sub: nn.Module) -> bool:
    rt = getattr(sub, "_rope_tables", None)
    if isinstance(rt, dict):
        rt.clear()
    art = getattr(sub, "_asym_rope_tables", None)
    if isinstance(art, dict):
        art.clear()
    dgrid = getattr(sub, "_default_grid_thw", None)
    dcos = getattr(sub, "_default_rope_cos", None)
    dsin = getattr(sub, "_default_rope_sin", None)
    if not (
        isinstance(dgrid, tuple)
        and len(dgrid) == 3
        and isinstance(dcos, torch.Tensor)
        and isinstance(dsin, torch.Tensor)
        and (not _is_fake_or_meta(dcos))
    ):
        return False
    try:
        from second_opt.vos.attention_3d import build_3d_rope_cos_sin as _b_rope

        has_tt_kw = _callable_accepts_kwarg(_b_rope, "temporal_theta")
    except Exception:
        return False
    eff_ref_hw = getattr(sub, "_rope_ref_hw", None) if bool(getattr(sub, "_fov_norm_rope", False)) else None
    norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (int(dgrid[1]), int(dgrid[2]))) else eff_ref_hw
    rope_kw: dict[str, Any] = dict(
        rope_dims=getattr(sub, "rope_dims", None),
        rope_mode=getattr(sub, "rope_mode", "3d"),
        rope_theta=float(getattr(sub, "rope_theta", 10000.0)),
        temporal_rope=bool(getattr(sub, "temporal_rope", True)),
        ref_hw=norm_ref,
        device=dcos.device,
    )
    if has_tt_kw:
        rope_kw["temporal_theta"] = getattr(sub, "temporal_theta", None)
    with contextlib.suppress(Exception), torch.inference_mode(False), torch.no_grad():
        new_cos, new_sin = _b_rope(dgrid, int(getattr(sub, "head_dim")), **rope_kw)
        if new_cos.shape == dcos.shape and new_sin.shape == dsin.shape:
            if dcos.is_inference() or dsin.is_inference():
                with torch.inference_mode():
                    dcos.data.copy_(new_cos)
                    dsin.data.copy_(new_sin)
            else:
                dcos.copy_(new_cos)
                dsin.copy_(new_sin)
            sub._default_rope_ref_hw = norm_ref  # type: ignore[attr-defined]
            return True
    return False


def _restore_caller_model_snapshot(
    raw_ref: weakref.ReferenceType[nn.Module],
    saved_training: list[tuple[weakref.ReferenceType[nn.Module], bool]],
    saved_params: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Parameter, bool, tuple[int, ...] | None]],
    saved_buffers: list[tuple[weakref.ReferenceType[nn.Module], str, torch.Tensor, torch.Tensor | None]],
    saved_cl_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]],
    replaced_modules: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Module]],
    compiled_wrappers: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Module]],
    prev_fp8_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]],
    restored_param_memo: dict[int, nn.Parameter] | None = None,
    init_rope_sigs: dict[int, tuple[Any, ...]] | None = None,
    saved_fp8_sdpa_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]] | None = None,
) -> None:
    """Retry-safe (`peek` -> restore -> `pop`) restoration preserving tied inference weights & RoPE consistency (`Astra v4 P1 #8, #11`)."""
    param_memo = restored_param_memo if restored_param_memo is not None else {}
    rebuilt_rope_mods: set[int] = set()
    while compiled_wrappers:
        parent_ref, ch_name, orig_mod = compiled_wrappers[-1]
        parent = parent_ref()
        if parent is not None and ch_name in parent._modules:
            parent._modules[ch_name] = orig_mod
        compiled_wrappers.pop()
    while prev_fp8_flags:
        sub_ref, prev_en, prev_cfg = prev_fp8_flags[-1]
        sub = sub_ref()
        if sub is not None and hasattr(sub, "fp8_cfg"):
            sub.fp8_cfg = prev_cfg
            if hasattr(sub, "fp8_enabled"):
                sub.fp8_enabled = bool(prev_en)
        prev_fp8_flags.pop()
    while replaced_modules:
        parent_ref, ch_name, orig_lin = replaced_modules[-1]
        parent = parent_ref()
        if parent is not None and ch_name in parent._modules:
            cur_lin = parent._modules[ch_name]
            for attr_nm in ("weight", "bias"):
                orig_t = getattr(orig_lin, attr_nm, None)
                cur_t = getattr(cur_lin, attr_nm, None)
                if isinstance(orig_t, torch.Tensor) and isinstance(cur_t, torch.Tensor) and orig_t is not cur_t:
                    if not orig_t.is_inference():
                        with torch.inference_mode(False), torch.no_grad():
                            orig_t.copy_(cur_t.detach())
                    elif not _is_fake_or_meta(orig_t) and not torch.equal(orig_t.detach().contiguous(), cur_t.detach().contiguous()):
                        # `Astra v4 P1 #8`: Copy final EMA values back into original inference `Parameter` under `inference_mode()`!
                        with torch.inference_mode(False), torch.no_grad():
                            c_src = cur_t.detach().clone()
                        with torch.inference_mode():
                            orig_t.data.copy_(c_src)
                        param_memo[id(orig_t)] = orig_t  # type: ignore[assignment]
            parent._modules[ch_name] = orig_lin
        replaced_modules.pop()
    while saved_buffers:
        sub_ref, b_name, orig_b, orig_b_snap = saved_buffers[-1]
        sub = sub_ref()
        if sub is not None and b_name in sub._buffers:
            cur_b = sub._buffers.get(b_name)
            is_def_rope = b_name in ("_default_rope_cos", "_default_rope_sin")
            rope_cfg_changed = (
                is_def_rope
                and init_rope_sigs is not None
                and (id(sub) in init_rope_sigs)
                and (_compute_module_rope_sig(sub) != init_rope_sigs.get(id(sub)))
            )
            if cur_b is not orig_b:
                if (
                    isinstance(cur_b, torch.Tensor)
                    and (not _is_fake_or_meta(cur_b))
                    and (not _is_fake_or_meta(orig_b))
                    and (not torch.equal(cur_b.detach().contiguous(), orig_b.detach().contiguous()))
                ):
                    if not orig_b.is_inference():
                        with torch.inference_mode(False), torch.no_grad():
                            orig_b.copy_(cur_b.detach())
                    else:
                        with torch.inference_mode(False), torch.no_grad():
                            cb_src = cur_b.detach().clone()
                        with torch.inference_mode():
                            orig_b.data.copy_(cb_src)
                sub._buffers[b_name] = orig_b
            if is_def_rope:
                if rope_cfg_changed:
                    # `Astra v4 P1 #11`: Retained RoPE config changed (e.g. `temporal_theta = 3.0`) -> keep/rebuild matching tables!
                    if id(sub) not in rebuilt_rope_mods:
                        _rebuild_module_default_rope_buffers(sub)
                        rebuilt_rope_mods.add(id(sub))
                elif (
                    orig_b_snap is not None
                    and (not _is_fake_or_meta(orig_b))
                    and not torch.equal(orig_b.detach(), orig_b_snap)
                ):
                    if orig_b.is_inference():
                        with torch.inference_mode():
                            orig_b.data.copy_(orig_b_snap)
                    else:
                        with torch.inference_mode(False), torch.no_grad():
                            orig_b.copy_(orig_b_snap)
        saved_buffers.pop()
    while saved_params:
        sub_ref, p_name, orig_p, req_g, orig_stride = saved_params[-1]
        sub = sub_ref()
        if sub is None:
            saved_params.pop()
            continue
        cur_p = sub._parameters.get(p_name)
        target_p = param_memo.get(id(orig_p))
        if target_p is None:
            target_p = orig_p
            if cur_p is not None and cur_p is not orig_p:
                changed = (
                    (not _is_fake_or_meta(cur_p))
                    and (not _is_fake_or_meta(orig_p))
                    and (not torch.equal(cur_p.detach().contiguous(), orig_p.detach().contiguous()))
                )
                if changed:
                    with torch.inference_mode(False), torch.no_grad():
                        restored_data = _restore_tensor_layout_to_stride(cur_p.detach(), orig_stride).clone()
                    if not orig_p.is_inference():
                        with torch.inference_mode(False), torch.no_grad():
                            orig_p.data = restored_data
                    else:
                        # `Astra v4 P1 #8`: Copy final EMA values straight into original `orig_p` under `inference_mode()`
                        # and rebind every tied slot back to `orig_p` so caller's held `orig_p` reference has exact updated weights!
                        with torch.inference_mode():
                            orig_p.data.copy_(restored_data)
                    target_p = orig_p
            if (not _is_fake_or_meta(target_p)) and (not target_p.is_inference()):
                if orig_stride is not None and tuple(int(s) for s in target_p.stride()) != orig_stride:
                    with torch.inference_mode(False), torch.no_grad():
                        target_p.data = _restore_tensor_layout_to_stride(target_p.detach(), orig_stride)
            param_memo[id(orig_p)] = target_p
        _set_param_requires_grad_safe(target_p, bool(req_g))
        if p_name in sub._parameters:
            sub._parameters[p_name] = target_p
        saved_params.pop()
    while saved_cl_flags:
        sub_ref, had_cl, prev_cl = saved_cl_flags[-1]
        sub = sub_ref()
        if sub is not None:
            if had_cl:
                sub.__dict__["_channels_last_input"] = prev_cl
            else:
                sub.__dict__.pop("_channels_last_input", None)
        saved_cl_flags.pop()
    if saved_fp8_sdpa_flags is not None:
        while saved_fp8_sdpa_flags:
            sub_ref, had_sdpa, prev_sdpa = saved_fp8_sdpa_flags[-1]
            sub = sub_ref()
            if sub is not None:
                if had_sdpa:
                    sub.__dict__["use_fp8_sdpa"] = prev_sdpa
                else:
                    sub.__dict__.pop("use_fp8_sdpa", None)
            saved_fp8_sdpa_flags.pop()
    while saved_training:
        m_ref, tr_flag = saved_training[-1]
        m = m_ref()
        if m is not None:
            m.training = bool(tr_flag)
        saved_training.pop()
    _ = raw_ref


def _release_teacher_ownership_locked(raw: nn.Module | None, owner_box: list[bool], owner_token: object) -> None:
    if not owner_box[0]:
        return
    owner_box[0] = False
    if raw is not None:
        cur = _ACTIVE_TEACHER_MODELS.get(id(raw))
        if cur is not None and (cur[0]() is None or cur[1] is owner_token):
            _ACTIVE_TEACHER_MODELS.pop(id(raw), None)


def _on_teacher_gc(
    owner_box: list[bool],
    owner_token: object,
    lease_box: list[bool],
    handles: list[Any],
    hook_handles: list[Any],
    student_tap_box: list[Any],
    restore_args: tuple[Any, ...],
) -> None:
    if sys.is_finalizing():
        return
    raw_ref = restore_args[0]
    try:
        if student_tap_box[0] is not None:
            with contextlib.suppress(BaseException):
                student_tap_box[0].close()
            student_tap_box[0] = None
        for hh in reversed(hook_handles):
            with contextlib.suppress(BaseException):
                hh.remove()
        hook_handles.clear()
        for h in reversed(handles):
            with contextlib.suppress(BaseException):
                if hasattr(h, "uninstall"):
                    h.uninstall()
                elif callable(h):
                    h()
        handles.clear()
        with contextlib.suppress(BaseException):
            _restore_caller_model_snapshot(*restore_args)
    finally:
        with _LOCK:
            _release_teacher_ownership_locked(raw_ref(), owner_box, owner_token)
            if lease_box[0]:
                lease_box[0] = False
                _release_static_mxfp8_teacher_hooks_locked()


def _make_weak_dec_pre_hook(t_ref: weakref.ReferenceType["G28FastFlagshipV3Teacher"]):
    """Top-level weakref-only decoder pre-hook (`0` strong `self` references -> teacher GCs cleanly!)."""

    def _dec_pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
        t_obj = t_ref()
        if t_obj is None or (not t_obj._tap_active) or (not inputs):
            return
        first = inputs[0]
        if isinstance(first, (list, tuple)) and first and isinstance(first[-1], torch.Tensor):
            t_obj._tap_slot[0] = first[-1]
        elif isinstance(first, torch.Tensor):
            t_obj._tap_slot[0] = first

    return _dec_pre_hook


def _make_weak_post_load_sd_hook(t_ref: weakref.ReferenceType["G28FastFlagshipV3Teacher"]):
    """Top-level weakref-only `load_state_dict` post-hook (`0` strong `self` references!)."""

    def _post_load_sd(_mod: nn.Module, _incomp: Any) -> None:
        t_obj = t_ref()
        if t_obj is not None and not t_obj._suppress_load_sd_hook:
            t_obj.invalidate_caches(refresh_shadows=True)

    return _post_load_sd


class _StudentDecoderTapCapture:
    """1-slot student outer-decoder bottleneck feature capture matching `second_opt.vos.self_kd._DecoderTapCapture`."""

    def __init__(self, raw_student: nn.Module) -> None:
        dec = getattr(raw_student, "decoder", None)
        if not isinstance(dec, nn.Module):
            raise ValueError(f"Self-KD feat_weight > 0 requires model.decoder nn.Module, got {type(dec).__name__}")
        self.holder: list[torch.Tensor | None] = [None]
        self._active: bool = False
        cap_ref = weakref.ref(self)

        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            cap = cap_ref()
            if cap is None or (not cap._active) or (not torch.is_grad_enabled()):
                return
            if args and isinstance(args[0], (list, tuple)) and len(args[0]) > 0:
                t_last = args[0][-1]
                if isinstance(t_last, torch.Tensor):
                    cap.holder[0] = t_last
            elif args and isinstance(args[0], torch.Tensor):
                cap.holder[0] = args[0]

        self._handle: Any = dec.register_forward_pre_hook(_pre_hook)

    def activate(self) -> None:
        self.holder[0] = None
        self._active = True

    def reset(self) -> None:
        self._active = False
        self.holder[0] = None

    def close(self) -> None:
        self._active = False
        self.holder[0] = None
        if self._handle is not None:
            # `Astra v5 P1 #4`: Clear `_handle = None` ONLY after `.remove()` succeeds so transient failures remain retryable!
            self._handle.remove()
            self._handle = None


class _TeacherTapCaptureProxy:
    """Public `teacher_tap_capture` interface matching `second_opt.vos.self_kd._DecoderTapCapture` (`Astra P2-9`)."""

    def __init__(self, t_ref: weakref.ReferenceType["G28FastFlagshipV3Teacher"]) -> None:
        self._t_ref = t_ref

    @property
    def holder(self) -> list[torch.Tensor | None]:
        t = self._t_ref()
        return t._tap_slot if t is not None else [None]

    def activate(self) -> None:
        t = self._t_ref()
        if t is not None:
            t._tap_slot[0] = None
            t._tap_active = True

    def reset(self) -> None:
        t = self._t_ref()
        if t is not None:
            t._tap_active = False
            t._tap_slot[0] = None

    def pop(self) -> torch.Tensor | None:
        t = self._t_ref()
        if t is None:
            return None
        feat = t._tap_slot[0]
        t._tap_active = False
        t._tap_slot[0] = None
        return feat

    def close(self) -> None:
        self.reset()


@dataclasses.dataclass
class _CapturedTeacherGraph:
    graph: torch.cuda.CUDAGraph
    static_frames: torch.Tensor
    static_prompt: torch.Tensor
    static_valid_obj: torch.Tensor | None
    static_out: dict[str, torch.Tensor]
    static_feat: torch.Tensor | None
    dep_sig: tuple[Any, ...]
    pinned_deps: tuple[Any, ...]  # pins quantized weights, params, buffers, & BF16 shadows for graph lifetime!


@contextlib.contextmanager
def _isolated_teacher_globals(device: torch.device, mxfp8_cache: _StaticMXFP8WeightCache | None):
    """Isolate GMoE aux TLS accumulator & thread-local teacher MXFP8 cache without rewinding shared RNG (`Astra P1-17`)."""
    _ = device
    try:
        from second_opt.vos.gmoe import layers as _gl
    except Exception:
        _gl = None  # type: ignore[assignment]

    tls_obj = getattr(_gl, "_AUX_TLS", None) if _gl is not None else None
    had_prev_acc = hasattr(tls_obj, "active") if tls_obj is not None else False
    prev_acc = getattr(tls_obj, "active", None) if tls_obj is not None else None
    if tls_obj is not None and prev_acc is not None:
        tls_obj.active = None

    prev_cache = getattr(_TLS, "active_teacher_mxfp8_cache", None)
    _TLS.active_teacher_mxfp8_cache = mxfp8_cache
    try:
        yield
    finally:
        _TLS.active_teacher_mxfp8_cache = prev_cache
        if tls_obj is not None:
            if had_prev_acc:
                tls_obj.active = prev_acc
            elif hasattr(tls_obj, "active"):
                delattr(tls_obj, "active")


def _clone_non_inference_tensor(t: torch.Tensor) -> torch.Tensor:
    """Materialize a detached, non-`is_inference()`, `requires_grad=False` tensor safe for student autograd losses."""
    with torch.inference_mode(False), torch.no_grad():
        c = t.detach().clone()
    return c


def _promote_inference_params_and_buffers_inplace(root: nn.Module) -> int:
    """Replace any `is_inference()` parameters/buffers on `root` with versioned non-inference clones (`Astra P1-11`)."""
    promoted = 0
    param_memo: dict[int, nn.Parameter] = {}
    buf_memo: dict[int, torch.Tensor] = {}
    with torch.inference_mode(False), torch.no_grad():
        for sub in _walk_unique_modules(root):
            for p_nm, p_val in list(sub._parameters.items()):
                if isinstance(p_val, nn.Parameter) and (not _is_fake_or_meta(p_val)) and p_val.is_inference():
                    new_p = param_memo.get(id(p_val))
                    if new_p is None:
                        new_p = nn.Parameter(p_val.detach().clone(), requires_grad=False)
                        for extra_k, extra_v in p_val.__dict__.items():
                            with contextlib.suppress(BaseException):
                                setattr(new_p, extra_k, extra_v)
                        param_memo[id(p_val)] = new_p
                    sub._parameters[p_nm] = new_p
                    promoted += 1
            for b_nm, b_val in list(sub._buffers.items()):
                if isinstance(b_val, torch.Tensor) and (not _is_fake_or_meta(b_val)) and b_val.is_inference():
                    new_b = buf_memo.get(id(b_val))
                    if new_b is None:
                        new_b = b_val.detach().clone()
                        buf_memo[id(b_val)] = new_b
                    sub._buffers[b_nm] = new_b
                    promoted += 1
    return promoted


def _has_any_unversioned_dep(root: nn.Module | None) -> bool:
    if root is None:
        return False
    for p in root.parameters():
        if (not _is_fake_or_meta(p)) and p.is_inference():
            return True
    for b in root.buffers():
        if isinstance(b, torch.Tensor) and (not _is_fake_or_meta(b)) and b.is_inference():
            return True
    return False


@dataclasses.dataclass
class _FallbackSelfKDConfig:
    weight: float = 1.0
    teacher_ckpt: str = ""
    teacher_which: str = "ema"
    teacher_dtype: str = "bf16"
    feat_weight: float = 0.0


def _make_default_self_kd_cfg(
    *,
    capture_feat_tap: bool,
    teacher_ckpt: str = "",
    teacher_which: str = "ema",
    default_teacher_dtype: str = "bf16",
) -> Any:
    feat_w = 1.0 if capture_feat_tap else 0.0
    t_dt = "fp32" if str(default_teacher_dtype).strip().lower() == "fp32" else "bf16"
    try:
        from second_opt.vos.self_kd import SelfKDConfig

        return SelfKDConfig(
            weight=1.0,
            teacher_ckpt=teacher_ckpt,
            teacher_which=teacher_which,
            teacher_dtype=t_dt,
            feat_weight=feat_w,
        )
    except Exception:
        return _FallbackSelfKDConfig(
            weight=1.0,
            teacher_ckpt=teacher_ckpt,
            teacher_which=teacher_which,
            teacher_dtype=t_dt,
            feat_weight=feat_w,
        )


class G28FastFlagshipV3Teacher(nn.Module):
    """GB300 `sm_103a` Fast Frozen `400M Flagship v3` Teacher & Full `SelfKDTeacherHandle` Drop-In (`#3133` P1-7)."""

    def __init__(
        self,
        model: nn.Module,
        *,
        use_static_mxfp8: bool = True,
        fp8_sdpa_eval: bool = False,
        use_compile: bool = True,
        use_cudagraph: bool = False,
        capture_feat_tap: bool = False,
        use_inference_mode: bool = True,
        max_cudagraph_shapes: int = 4,
        cfg: Any = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(model, nn.Module):
            raise TypeError(f"Expected nn.Module for G28FastFlagshipV3Teacher, got {type(model)!r}")
        raw = _unwrap_model(model)

        # Validate ALL scalar/config arguments BEFORE acquiring `_ACTIVE_TEACHER_MODELS[id(raw)]` (`Astra v3 P1 #10` / `#3172 P3-2`)!
        max_cg_shapes_val = max(1, int(max_cudagraph_shapes))
        use_static_mxfp8_val = bool(use_static_mxfp8)
        fp8_sdpa_eval_val = bool(fp8_sdpa_eval)
        use_compile_val = bool(use_compile)
        use_cudagraph_val = bool(use_cudagraph)
        use_inf_val = bool(use_inference_mode)

        first_raw_p = next(raw.parameters(), None)
        try:
            dev = first_raw_p.device if first_raw_p is not None else next(raw.buffers()).device
        except StopIteration:
            dev = torch.device("cpu")
        inferred_dt = (
            "bf16"
            if (dev.type == "cuda" or first_raw_p is None or first_raw_p.dtype == torch.bfloat16)
            else "fp32"
        )
        cfg_val = (
            cfg
            if cfg is not None
            else _make_default_self_kd_cfg(capture_feat_tap=bool(capture_feat_tap), default_teacher_dtype=inferred_dt)
        )
        eff_tap = bool(capture_feat_tap or float(getattr(cfg_val, "feat_weight", 0.0) or 0.0) > 0.0)
        base_meta: dict[str, Any] = dict(meta) if isinstance(meta, dict) else {}

        self._owner_token = object()
        self._owner_lease: list[bool] = [False]
        self.cfg = cfg_val
        self.use_static_mxfp8 = use_static_mxfp8_val
        self.fp8_sdpa_eval = fp8_sdpa_eval_val
        self.use_compile = use_compile_val
        self.use_cudagraph = use_cudagraph_val
        self.capture_feat_tap = eff_tap
        self.use_inference_mode = use_inf_val
        self.max_cudagraph_shapes = max_cg_shapes_val
        self.retired = False
        self._closed = False
        self._suppress_load_sd_hook = False
        self._exec_lock = threading.RLock()
        self._restored_param_memo: dict[int, nn.Parameter] = {}
        self._init_rope_sigs: dict[int, tuple[Any, ...]] = {}
        self._last_rope_sigs: dict[int, tuple[Any, ...]] = {}

        # Reject overlapping teacher ownership BEFORE mutating `raw` (`Astra P1-15`, `Astra v3 P1 #10, #11`)!
        with _LOCK:
            ex_owner = _ACTIVE_TEACHER_MODELS.get(id(raw))
            if ex_owner is not None and ex_owner[0]() is raw:
                raise RuntimeError(
                    "Another G28FastFlagshipV3Teacher already owns this model instance; "
                    "close() the existing teacher first or pass copy.deepcopy(model)."
                )
            _ACTIVE_TEACHER_MODELS[id(raw)] = (weakref.ref(raw), self._owner_token)
            self._owner_lease[0] = True

        # Initialize all cleanup containers immediately and protect 100% of post-acquisition steps with `close()`!
        self._saved_training: list[tuple[weakref.ReferenceType[nn.Module], bool]] = []
        self._saved_params: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Parameter, bool, tuple[int, ...] | None]] = []
        self._saved_buffers: list[tuple[weakref.ReferenceType[nn.Module], str, torch.Tensor, torch.Tensor | None]] = []
        self._saved_cl_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]] = []
        self._saved_fp8_sdpa_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]] = []
        self._replaced_modules: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Module]] = []
        self._compiled_wrappers: list[tuple[weakref.ReferenceType[nn.Module], str, nn.Module]] = []
        self._prev_fp8_eval_flags: list[tuple[weakref.ReferenceType[nn.Module], bool, Any]] = []
        self._cudagraphs: dict[tuple[Any, ...], _CapturedTeacherGraph] = {}
        self._mxfp8_cache = _StaticMXFP8WeightCache(on_evict_graphs=self._cudagraphs.clear)
        self._installed_handles: list[Any] = []
        self._hook_handles: list[Any] = []
        self._owned_hook_records: list[tuple[Any, int]] = []
        self._student_tap_box: list[_StudentDecoderTapCapture | None] = [None]
        self._static_hook_lease: list[bool] = [False]
        self._tap_active: bool = False
        self._tap_slot: list[torch.Tensor | None] = [None]
        self.teacher_tap_capture: _TeacherTapCaptureProxy | None = None
        self._accepts_valid_objects = False
        self._last_dep_sig: tuple[Any, ...] | None = None
        self.model: nn.Module | None = raw
        self.meta: dict[str, Any] = base_meta

        try:
            all_raw_mods = _walk_unique_modules(raw)
            for sub in all_raw_mods:
                init_rs = _compute_module_rope_sig(sub)
                if init_rs is not None:
                    self._init_rope_sigs[id(sub)] = init_rs
            self._saved_training.extend((weakref.ref(sub), bool(sub.training)) for sub in all_raw_mods)
            self._saved_params.extend(
                (
                    weakref.ref(sub),
                    p_nm,
                    p_val,
                    bool(p_val.requires_grad),
                    None if _is_fake_or_meta(p_val) else tuple(int(st) for st in p_val.stride()),
                )
                for sub in all_raw_mods
                for p_nm, p_val in list(sub._parameters.items())
                if isinstance(p_val, nn.Parameter)
            )
            with torch.inference_mode(False), torch.no_grad():
                self._saved_buffers.extend(
                    (
                        weakref.ref(sub),
                        b_nm,
                        b_val,
                        (
                            b_val.detach().clone()
                            if (b_nm in ("_default_rope_cos", "_default_rope_sin") and not _is_fake_or_meta(b_val))
                            else None
                        ),
                    )
                    for sub in all_raw_mods
                    for b_nm, b_val in list(sub._buffers.items())
                    if isinstance(b_val, torch.Tensor)
                )
            self._saved_cl_flags.extend(
                (weakref.ref(sub), "_channels_last_input" in sub.__dict__, sub.__dict__.get("_channels_last_input"))
                for sub in all_raw_mods
            )
            # `#3207` Astra-6.3 Sweep 4 Production Catch: `self_kd.py:629-630, 747-772` forces `use_fp8_sdpa=False` on
            # loaded teacher checkpoints; record & enable `use_fp8_sdpa=True` on eligible teacher attention modules when
            # `fp8_sdpa_eval=True`, restoring original values on `close()` / GC!
            if self.fp8_sdpa_eval:
                fa3d_classes = _known_fa3d_qkv_classes()
                for sub in all_raw_mods:
                    if (
                        isinstance(sub, fa3d_classes)
                        and (not bool(getattr(sub, "is_causal", False)))
                        and int(getattr(sub, "head_dim", 0) or 0) == 128
                    ):
                        self._saved_fp8_sdpa_flags.append(
                            (weakref.ref(sub), "use_fp8_sdpa" in sub.__dict__, sub.__dict__.get("use_fp8_sdpa"))
                        )
                        sub.use_fp8_sdpa = True  # type: ignore[attr-defined]
                if self.meta.get("fp8_sdpa") is False and dev.type == "cuda" and _device_is_sm103(dev):
                    self.meta["fp8_sdpa"] = True
                    self.meta["fp8_sdpa_reason"] = "g28a1_fp8_sdpa_eval"
            self.teacher_tap_capture = _TeacherTapCaptureProxy(weakref.ref(self)) if eff_tap else None
            self._accepts_valid_objects = _callable_accepts_kwarg(type(raw).forward, "valid_objects")
            self.meta.setdefault("accepts_valid_objects", bool(self._accepts_valid_objects))
            self.meta.setdefault("teacher_dtype", str(getattr(self.cfg, "teacher_dtype", "bf16")))
            self.meta["retired"] = False

            # Promote any `inference_mode()`-created weights/buffers to versioned clones BEFORE `requires_grad_(False)`
            # so teacher weight tracking (`_version`) and `update_from_ema` work 100% while `orig_p` stays pristine!
            _promote_inference_params_and_buffers_inplace(raw)
            raw.eval()
            raw.requires_grad_(False)

            if self.use_static_mxfp8:
                with _LOCK:
                    _acquire_static_mxfp8_teacher_hooks_locked()
                    self._static_hook_lease[0] = True

            # 1. Snapshot child module identities before FP8 conversion so newly converted `FP8Linear`s restore on `close()`
            pre_children: list[tuple[nn.Module, str, nn.Module]] = [
                (p_m, k_m, c_m)
                for p_m in _walk_unique_modules(raw)
                for k_m, c_m in list(p_m._modules.items())
                if isinstance(c_m, nn.Module)
            ]

            if self.use_static_mxfp8 and dev.type == "cuda":
                from second_opt.vos.fp8_linear import FP8Config, FP8Linear, convert_vos_trunk_to_fp8, set_fp8_enabled
                from gb300_speedup_lab.fp8_trunk.gluon_mxfp8_s15c_sm103 import (
                    patch_trunk_wave13_mxfp8_sm103,
                    unpatch_trunk_wave13_mxfp8_sm103,
                )
                from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_mxfp8_dualquant_dswiglu_sm103 import install_g27a
                from gb300_speedup_lab.walnut_h4k4_lab.stack_435353a_on_h4k4 import _convert_gmoe_shared_to_mxfp8

                existing_cfgs = [
                    sub.fp8_cfg
                    for sub in _walk_unique_modules(raw)
                    if isinstance(sub, FP8Linear) and hasattr(sub, "fp8_cfg")
                ]
                eff_min_m = min((int(c.min_m) for c in existing_cfgs), default=4096)
                eff_min_dim = min((int(c.min_dim) for c in existing_cfgs), default=256)
                fp8_cfg_t = FP8Config(
                    recipe="mxfp8", min_m=eff_min_m, min_dim=eff_min_dim, grad_dtype="e4m3fn", fp8_eval=True
                )
                convert_vos_trunk_to_fp8(raw, fp8_cfg_t)
                _convert_gmoe_shared_to_mxfp8(raw, fp8_cfg_t)

                for p_m, k_m, old_c in pre_children:
                    cur_c = p_m._modules.get(k_m)
                    if cur_c is not None and cur_c is not old_c:
                        self._replaced_modules.append((weakref.ref(p_m), k_m, old_c))

                for sub in _walk_unique_modules(raw):
                    if isinstance(sub, FP8Linear) and hasattr(sub, "fp8_cfg"):
                        prev_cfg = sub.fp8_cfg
                        prev_en = bool(getattr(sub, "fp8_enabled", True))
                        self._prev_fp8_eval_flags.append((weakref.ref(sub), prev_en, prev_cfg))
                        if dataclasses.is_dataclass(prev_cfg):
                            sub.fp8_cfg = dataclasses.replace(prev_cfg, fp8_eval=True)
                        else:
                            sub.fp8_cfg.fp8_eval = True
                set_fp8_enabled(raw, True)
                patch_trunk_wave13_mxfp8_sm103(raw)
                self._installed_handles.append(
                    lambda _m=weakref.ref(raw): unpatch_trunk_wave13_mxfp8_sm103(_m()) if _m() is not None else None
                )
                self._installed_handles.append(
                    install_g27a(
                        raw,
                        enable_tma_dualquant=False,  # frozen `.eval()` teacher never runs `need_col` dual-quant (`#3133` P2 student isolation!)
                        enable_hyena_norm1_w13=True,
                        enable_shared_swiglu_mxfp8=True,
                    )
                )

            if dev.type == "cuda":
                from gb300_speedup_lab.compile_stem.regional_compile import patch_channels_last_1x1
                from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_decoder_stem_fusions_sm103 import install_g25b1
                from gb300_speedup_lab.walnut_h4k4_lab.g26_1024_hyena_prefft_bwd_sm103 import install_g26b
                from gb300_speedup_lab.walnut_h4k4_lab.g27_1024_conv_okls_sm103 import install_g27c

                if hasattr(raw, "enable_channels_last_conv"):
                    raw.enable_channels_last_conv()
                patch_channels_last_1x1(raw)

                self._installed_handles.append(install_g25b1(raw))
                self._installed_handles.append(install_g26b(raw))
                self._installed_handles.append(install_g27c(model=raw, enable_okls_opt_overhaul=False))

            self._installed_handles.append(
                install_g28a_flagship_v3_compat(
                    model=raw,
                    fp8_sdpa_eval=self.fp8_sdpa_eval,
                    allow_gmoe_eval_infer=True,
                    auto_refresh_bf16_shadows=True,
                    prefer_mxfp8_over_nvfp4_shared=self.use_static_mxfp8,
                )
            )

            self._refresh_routed_expert_shadows()
            self._mxfp8_cache.refresh_param_ptrs(raw)

            # Weakref-only hooks on `raw` (`0` strong `self` references -> clean teacher GC & pickling!)
            self_ref = weakref.ref(self)
            dec = getattr(raw, "decoder", None)
            if self.capture_feat_tap and isinstance(dec, nn.Module):
                hh_dec = dec.register_forward_pre_hook(_make_weak_dec_pre_hook(self_ref))
                self._hook_handles.append(hh_dec)
                self._owned_hook_records.append((dec._forward_pre_hooks, int(hh_dec.id)))
            hh_lsd = raw.register_load_state_dict_post_hook(_make_weak_post_load_sd_hook(self_ref))
            self._hook_handles.append(hh_lsd)
            self._owned_hook_records.append((raw._load_state_dict_post_hooks, int(hh_lsd.id)))

            if self.use_compile and dev.type == "cuda":
                from gb300_speedup_lab.compile_stem.regional_compile import apply_regional_compile

                pre_comp_children = [
                    (p_m, k_m, c_m)
                    for p_m in _walk_unique_modules(raw)
                    for k_m, c_m in list(p_m._modules.items())
                    if isinstance(c_m, nn.Module)
                ]
                apply_regional_compile(raw, mode="default", dynamic=False)
                for p_m, k_m, old_c in pre_comp_children:
                    cur_c = p_m._modules.get(k_m)
                    if cur_c is not None and cur_c is not old_c and getattr(cur_c, "_orig_mod", None) is old_c:
                        self._compiled_wrappers.append((weakref.ref(p_m), k_m, old_c))

            self._record_current_rope_sigs()
            self._last_dep_sig = self._dependency_signature()
        except BaseException:
            self.close()
            raise

        restore_args = (
            weakref.ref(raw),
            self._saved_training,
            self._saved_params,
            self._saved_buffers,
            self._saved_cl_flags,
            self._replaced_modules,
            self._compiled_wrappers,
            self._prev_fp8_eval_flags,
            self._restored_param_memo,
            self._init_rope_sigs,
            self._saved_fp8_sdpa_flags,
        )
        fin = weakref.finalize(
            self,
            _on_teacher_gc,
            self._owner_lease,
            self._owner_token,
            self._static_hook_lease,
            self._installed_handles,
            self._hook_handles,
            self._student_tap_box,
            restore_args,
        )
        fin.atexit = False
        self._finalizer: Any = fin

    def _require_active_owner(self, op_name: str = "operate on") -> nn.Module:
        """Verify this teacher instance is open, non-retired, and holds the active `_owner_token` (`Astra v3 P1 #11`)."""
        if self._closed or self.retired or self.model is None or (not self._owner_lease[0]):
            raise RuntimeError(f"G28FastFlagshipV3Teacher is closed/retired and cannot {op_name} the model")
        with _LOCK:
            cur = _ACTIVE_TEACHER_MODELS.get(id(self.model))
            if cur is None or cur[0]() is not self.model or cur[1] is not self._owner_token:
                raise RuntimeError(f"G28FastFlagshipV3Teacher no longer owns this model and cannot {op_name} it")
        return self.model

    @property
    def student_tap_capture(self) -> _StudentDecoderTapCapture | None:
        return self._student_tap_box[0]

    def attach_student_hook(self, raw_student: nn.Module) -> None:
        """Drop-in `SelfKDTeacherHandle.attach_student_hook` (`train_vos.py:13861`)."""
        if float(getattr(self.cfg, "feat_weight", 0.0) or 0.0) <= 0.0 and (not self.capture_feat_tap):
            return
        if self._student_tap_box[0] is not None:
            self._student_tap_box[0].close()
        self._student_tap_box[0] = _StudentDecoderTapCapture(_unwrap_model(raw_student))

    @contextlib.contextmanager
    def capture_student_feat(self) -> Iterator[list[torch.Tensor | None]]:
        """Drop-in `SelfKDTeacherHandle.capture_student_feat` (`train_vos.py:18463`)."""
        cap = self._student_tap_box[0]
        if cap is None:
            yield [None]
            return
        cap.activate()
        try:
            yield cap.holder
        finally:
            cap.reset()

    @contextlib.contextmanager
    def _without_teacher_owned_hooks(self) -> Iterator[None]:
        """Temporarily detach ONLY hooks registered by this teacher, preserving 100% of caller hooks (`Astra P1-16`)."""
        assert self.model is not None
        saved_dicts: list[tuple[Any, list[tuple[Any, Any]]]] = []
        owned_by_dict_id: dict[int, set[int]] = {}
        for h_dict, h_id in self._owned_hook_records:
            owned_by_dict_id.setdefault(id(h_dict), set()).add(int(h_id))
        for h_dict, _ in self._owned_hook_records:
            if any(h_dict is prev_d for prev_d, _ in saved_dicts):
                continue
            full_items = list(h_dict.items())
            saved_dicts.append((h_dict, full_items))
            drop_ids = owned_by_dict_id.get(id(h_dict), set())
            for k_id in drop_ids:
                h_dict.pop(k_id, None)
        try:
            yield
        finally:
            for h_dict, full_items in saved_dicts:
                h_dict.clear()
                h_dict.update(full_items)

    def __copy__(self) -> "G28FastFlagshipV3Teacher":
        raise TypeError("Shallow copy of G28FastFlagshipV3Teacher is unsupported; use copy.deepcopy(teacher)")

    def __deepcopy__(self, memo: dict[int, Any]) -> "G28FastFlagshipV3Teacher":
        """Independent deep copy preserving caller hooks WITHOUT firing caller `load_state_dict` hooks (`Astra v3 P1 #19`)."""
        with self._exec_lock:
            raw_src = self._require_active_owner("deepcopy")
            with self._without_teacher_owned_hooks(), torch.inference_mode(False):
                raw_clone = copy.deepcopy(raw_src)
            with torch.inference_mode(False), torch.no_grad():
                _promote_inference_params_and_buffers_inplace(raw_clone)
            new_t = G28FastFlagshipV3Teacher(
                raw_clone,
                use_static_mxfp8=self.use_static_mxfp8,
                fp8_sdpa_eval=self.fp8_sdpa_eval,
                use_compile=self.use_compile,
                use_cudagraph=self.use_cudagraph,
                capture_feat_tap=self.capture_feat_tap,
                use_inference_mode=self.use_inference_mode,
                max_cudagraph_shapes=self.max_cudagraph_shapes,
                cfg=copy.deepcopy(self.cfg, memo),
                meta=copy.deepcopy(self.meta, memo),
            )
            memo[id(self)] = new_t
            return new_t

    def __reduce_ex__(self, protocol: int) -> Any:
        _ = protocol
        with self._exec_lock:
            raw_src = self._require_active_owner("pickle")
            with self._without_teacher_owned_hooks(), torch.inference_mode(False):
                raw_clean = copy.deepcopy(raw_src)
        kw = {
            "use_static_mxfp8": self.use_static_mxfp8,
            "fp8_sdpa_eval": self.fp8_sdpa_eval,
            "use_compile": self.use_compile,
            "use_cudagraph": self.use_cudagraph,
            "capture_feat_tap": self.capture_feat_tap,
            "use_inference_mode": self.use_inference_mode,
            "max_cudagraph_shapes": self.max_cudagraph_shapes,
            "cfg": self.cfg,
            "meta": self.meta,
        }
        return (_unpickle_g28_fast_teacher, (raw_clean, kw))

    @staticmethod
    def _module_rope_sig(sub: nn.Module) -> tuple[Any, ...] | None:
        return _compute_module_rope_sig(sub)

    def _record_current_rope_sigs(self) -> None:
        self._last_rope_sigs.clear()
        if self.model is None:
            return
        for sub in _walk_unique_modules(self.model):
            rs = self._module_rope_sig(sub)
            if rs is not None:
                self._last_rope_sigs[id(sub)] = rs

    def _clear_or_rebuild_rope_caches(self, *, force_all: bool = False) -> int:
        """Clear `_rope_tables` & `_asym_rope_tables` and refresh `_default_rope_cos/sin` on RoPE config edits (`Astra v3 P1 #15`)."""
        if self.model is None:
            return 0
        cleared = 0
        build_rope_fn: Any = None
        has_temporal_theta_kw = False
        try:
            from second_opt.vos.attention_3d import build_3d_rope_cos_sin as _b_rope

            build_rope_fn = _b_rope
            has_temporal_theta_kw = _callable_accepts_kwarg(_b_rope, "temporal_theta")
        except Exception:
            build_rope_fn = None

        for sub in _walk_unique_modules(self.model):
            rs = self._module_rope_sig(sub)
            if rs is None:
                continue
            prev_rs = self._last_rope_sigs.get(id(sub))
            changed = force_all or (prev_rs is None) or (rs != prev_rs)
            if not changed:
                continue
            rt = getattr(sub, "_rope_tables", None)
            if isinstance(rt, dict):
                rt.clear()
            art = getattr(sub, "_asym_rope_tables", None)
            if isinstance(art, dict):
                art.clear()
            dgrid = getattr(sub, "_default_grid_thw", None)
            dcos = getattr(sub, "_default_rope_cos", None)
            dsin = getattr(sub, "_default_rope_sin", None)
            if (
                rs != prev_rs
                and build_rope_fn is not None
                and isinstance(dgrid, tuple)
                and len(dgrid) == 3
                and isinstance(dcos, torch.Tensor)
                and isinstance(dsin, torch.Tensor)
                and (not _is_fake_or_meta(dcos))
                and (not dcos.is_inference())
                and (not dsin.is_inference())
            ):
                eff_ref_hw = getattr(sub, "_rope_ref_hw", None) if bool(getattr(sub, "_fov_norm_rope", False)) else None
                norm_ref = None if (eff_ref_hw is None or eff_ref_hw == (int(dgrid[1]), int(dgrid[2]))) else eff_ref_hw
                rope_kw: dict[str, Any] = dict(
                    rope_dims=getattr(sub, "rope_dims", None),
                    rope_mode=getattr(sub, "rope_mode", "3d"),
                    rope_theta=float(getattr(sub, "rope_theta", 10000.0)),
                    temporal_rope=bool(getattr(sub, "temporal_rope", True)),
                    ref_hw=norm_ref,
                    device=dcos.device,
                )
                if has_temporal_theta_kw:
                    rope_kw["temporal_theta"] = getattr(sub, "temporal_theta", None)
                with contextlib.suppress(Exception), torch.inference_mode(False), torch.no_grad():
                    new_cos, new_sin = build_rope_fn(dgrid, int(getattr(sub, "head_dim")), **rope_kw)
                    if new_cos.shape == dcos.shape and new_sin.shape == dsin.shape:
                        dcos.copy_(new_cos)
                        dsin.copy_(new_sin)
                        sub._default_rope_ref_hw = norm_ref  # type: ignore[attr-defined]
            self._last_rope_sigs[id(sub)] = rs
            cleared += 1
        return cleared

    def _dependency_signature(self) -> tuple[Any, ...]:
        """Teacher-wide `(parameters + buffers + recursive nested module Python config)` signature (`Astra v3 P1 #14, #15`)."""
        if self.model is None:
            return ()
        p_sig = tuple(
            (
                id(p),
                0 if _is_fake_or_meta(p) else int(p.data_ptr()),
                -1 if (_is_fake_or_meta(p) or p.is_inference()) else int(p._version),
                tuple(p.shape),
                tuple(p.stride()) if not _is_fake_or_meta(p) else (),
                p.dtype,
                bool(p.is_neg()),
                bool(p.is_conj()),
            )
            for p in self.model.parameters()
        )
        b_sig = tuple(
            (
                nm,
                id(b),
                0 if _is_fake_or_meta(b) else int(b.data_ptr()),
                -1 if (_is_fake_or_meta(b) or b.is_inference()) else int(b._version),
                tuple(b.shape),
                tuple(b.stride()) if not _is_fake_or_meta(b) else (),
                b.dtype,
            )
            for nm, b in self.model.named_buffers()
            if isinstance(b, torch.Tensor)
        )
        mod_cfg_rows: list[tuple[Any, ...]] = []
        for sub in _walk_unique_modules(self.model):
            attrs: list[tuple[str, Any]] = []
            for k, v in sub.__dict__.items():
                if k in _MODULE_INTERNAL_DICT_KEYS or k in _LAZY_DERIVED_CACHE_ATTRS:
                    continue
                ev = _encode_dep_cfg_val(v)
                if ev is not None:
                    attrs.append((k, ev))
            if attrs:
                attrs.sort(key=lambda kv: kv[0])
                mod_cfg_rows.append((id(sub), tuple(attrs)))
        cfg_sig = (
            bool(self.use_static_mxfp8),
            bool(self.fp8_sdpa_eval),
            bool(self.capture_feat_tap),
            bool(self.use_inference_mode),
            _encode_dep_cfg_val(self.cfg),
            tuple(mod_cfg_rows),
        )
        return (p_sig, b_sig, cfg_sig)

    @staticmethod
    def _collect_nested_tensors(obj: Any, out: list[torch.Tensor], _depth: int = 0) -> None:
        if _depth > 6 or obj is None:
            return
        if isinstance(obj, torch.Tensor):
            out.append(obj)
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                G28FastFlagshipV3Teacher._collect_nested_tensors(x, out, _depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                G28FastFlagshipV3Teacher._collect_nested_tensors(v, out, _depth + 1)

    def _collect_pinned_graph_deps(self) -> tuple[Any, ...]:
        if self.model is None:
            return ()
        deps: list[Any] = list(self.model.parameters())
        deps.extend(b for b in self.model.buffers() if isinstance(b, torch.Tensor))
        deps.extend(self._mxfp8_cache.all_cached_tensors())
        # `Astra v6 P1 #2`: Pin all `torch.Tensor`s inside `HyenaND3D._eval_filter_cache`, RoPE tables, causal mask
        # caches, and `RoutedExperts` BF16 shadows so `invalidate_caches(clear_cudagraphs=False)` on rollback NEVER frees them!
        for sub in _walk_unique_modules(self.model):
            for dep_attr in (
                "_w1_bf16_shadow",
                "_w2_bf16_shadow",
                "_eval_filter_cache",
                "_rope_tables",
                "_asym_rope_tables",
                "_causal_mask_cache",
            ):
                val = getattr(sub, dep_attr, None)
                if val is not None:
                    self._collect_nested_tensors(val, deps)
        return tuple(deps)

    def _invalidate_routed_expert_shadows(self) -> int:
        if self.model is None:
            return 0
        invalidated = 0
        for sub in _walk_unique_modules(self.model):
            if type(sub).__name__ == "RoutedExperts" and hasattr(sub, "invalidate_bf16_shadows"):
                sub.invalidate_bf16_shadows()
                invalidated += 1
        return invalidated

    def _refresh_routed_expert_shadows(self) -> int:
        if self.model is None:
            return 0
        refreshed = 0
        with torch.inference_mode(False), torch.no_grad():
            for sub in _walk_unique_modules(self.model):
                if type(sub).__name__ == "RoutedExperts":
                    w1 = getattr(sub, "w1", None)
                    w2 = getattr(sub, "w2", None)
                    has_unver = (
                        (isinstance(w1, torch.Tensor) and (_is_fake_or_meta(w1) or w1.is_inference()))
                        or (isinstance(w2, torch.Tensor) and (_is_fake_or_meta(w2) or w2.is_inference()))
                    )
                    if has_unver:
                        if hasattr(sub, "invalidate_bf16_shadows"):
                            sub.invalidate_bf16_shadows()
                    elif hasattr(sub, "refresh_bf16_shadows_from_weights") and isinstance(w1, torch.Tensor) and w1.is_cuda:
                        sub.refresh_bf16_shadows_from_weights()
                        refreshed += 1
        return refreshed

    def _clear_hyena_eval_caches_only(self) -> int:
        n_hyena = 0
        if self.model is None:
            return 0
        with contextlib.suppress(Exception):
            from second_opt.vos.hyena_nd import invalidate_eval_filter_cache

            n_hyena = int(invalidate_eval_filter_cache(self.model))
        for sub in _walk_unique_modules(self.model):
            efc = getattr(sub, "_eval_filter_cache", None)
            if isinstance(efc, dict) and efc:
                if callable(getattr(sub, "clear_eval_filter_cache", None)):
                    sub.clear_eval_filter_cache()
                else:
                    efc.clear()
                n_hyena += 1
        return n_hyena

    def invalidate_caches(
        self,
        *,
        refresh_shadows: bool = True,
        clear_cudagraphs: bool = True,
        force_rope: bool = False,
        _check_owner: bool = True,
    ) -> dict[str, int]:
        """Invalidate static MXFP8 weight cache, `HyenaND3D` FFT cache, RoPE tables, & (optionally) CUDAGraphs."""
        with self._exec_lock:
            if _check_owner:
                self._require_active_owner("invalidate_caches on")
            n_fp8 = self._mxfp8_cache.num_entries
            n_cg = len(self._cudagraphs) if clear_cudagraphs else 0
            if clear_cudagraphs:
                self._cudagraphs.clear()
            self._mxfp8_cache.clear()
            self._mxfp8_cache.refresh_param_ptrs(self.model)
            n_hyena = self._clear_hyena_eval_caches_only()
            n_rope = self._clear_or_rebuild_rope_caches(force_all=force_rope)
            if self.model is not None:
                if refresh_shadows:
                    n_sh = self._refresh_routed_expert_shadows()
                else:
                    # `Astra v4 P1 #12`: Always invalidate `RoutedExperts` BF16 shadows when `refresh_shadows=False`
                    # (e.g. external stream capture after an `is_inference()` weight swap) so `_version` is never read!
                    self._invalidate_routed_expert_shadows()
                    n_sh = 0
            else:
                n_sh = 0
            self._last_dep_sig = self._dependency_signature()
            return {
                "cleared_mxfp8": n_fp8,
                "cleared_cudagraphs": n_cg,
                "cleared_hyena": n_hyena,
                "cleared_rope": n_rope,
                "refreshed_shadows": n_sh,
            }

    def refresh_static_fp8_cache(self) -> dict[str, int]:
        """Alias of `invalidate_caches(refresh_shadows=True)` for explicit `.data` / checkpoint swaps."""
        return self.invalidate_caches(refresh_shadows=True)

    @torch.no_grad()
    def update_from_ema(self, source_model_or_sd: nn.Module | dict[str, torch.Tensor], *, strict: bool = True) -> dict[str, int]:
        """Copy weights from an EMA model or `state_dict` safely while enforcing active teacher ownership (`Astra v3 P1 #11`)."""
        with self._exec_lock:
            raw_m = self._require_active_owner("update_from_ema on")
            self._suppress_load_sd_hook = True
            try:
                with torch.inference_mode(False), torch.no_grad():
                    _promote_inference_params_and_buffers_inplace(raw_m)
                    if isinstance(source_model_or_sd, nn.Module):
                        src_raw = _unwrap_model(source_model_or_sd)
                        raw_m.load_state_dict(src_raw.state_dict(), strict=strict)
                    else:
                        raw_m.load_state_dict(source_model_or_sd, strict=strict)
            finally:
                self._suppress_load_sd_hook = False
            return self.invalidate_caches(refresh_shadows=True, force_rope=True)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True):
        # `Astra v4 P1 #6`: Enforce active ownership BEFORE `super()._apply()` so a closed teacher cannot mutate a successor!
        with self._exec_lock:
            self._require_active_owner("apply tensor conversions on")
            res = super()._apply(fn, recurse=recurse)
            if hasattr(self, "_mxfp8_cache"):
                self.invalidate_caches(refresh_shadows=True, force_rope=True, _check_owner=False)
            return res

    def train(self, mode: bool = True) -> "G28FastFlagshipV3Teacher":
        _ = mode
        # `Astra v4 P1 #6`: Enforce active ownership BEFORE touching `self.model` so a closed teacher cannot flip caller `.training`!
        with self._exec_lock:
            raw_m = self._require_active_owner("set training mode on")
            super().train(False)
            raw_m.eval()
            return self

    @property
    def static_mxfp8_cache_entries(self) -> int:
        return self._mxfp8_cache.num_entries

    @property
    def static_mxfp8_cache_bytes(self) -> int:
        return self._mxfp8_cache.cached_bytes

    @property
    def cudagraph_count(self) -> int:
        return len(self._cudagraphs)

    def _exec_eager_or_compiled(
        self,
        t_frames: torch.Tensor,
        t_prompt: torch.Tensor,
        valid_objects: torch.Tensor | None,
        want_tap: bool,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        assert self.model is not None
        extra: dict[str, Any] = {}
        if valid_objects is not None and bool(self.meta.get("accepts_valid_objects", self._accepts_valid_objects)):
            extra["valid_objects"] = valid_objects
        self._tap_slot[0] = None
        self._tap_active = bool(want_tap and self.capture_feat_tap)
        g25b2_ctx: Any = contextlib.nullcontext()
        if t_frames.is_cuda:
            # Scope process-wide `G25-B2` (`corr_kernels`) strictly to teacher execution (`#3133` P2 student isolation!)
            from gb300_speedup_lab.walnut_h4k4_lab.g25_1024_anchorcv_mfbank_sm103 import install_g25b2

            g25b2_ctx = install_g25b2()
        try:
            with g25b2_ctx:
                raw_out = self.model(t_frames, t_prompt, return_aux=False, **extra)
            feat = self._tap_slot[0] if self._tap_active else None
        finally:
            self._tap_active = False
            self._tap_slot[0] = None

        out_dict: dict[str, torch.Tensor] = {}
        for k in ("mask_logits", "occ_logits", "pre_occ_logits", "feat_trunk", "feat_dec"):
            v = raw_out.get(k) if isinstance(raw_out, dict) else None
            if isinstance(v, torch.Tensor):
                out_dict[k] = v
        return out_dict, feat

    @staticmethod
    def _dep_sig_preserves_graph_addresses(old_sig: tuple[Any, ...], new_sig: tuple[Any, ...]) -> bool:
        """Verify every parameter & buffer kept identical `(id, non-zero data_ptr, shape, stride, dtype)` & `cfg_sig` (`Astra v5 P1 #8`)."""
        if len(old_sig) != 3 or len(new_sig) != 3 or old_sig[2] != new_sig[2]:
            return False
        old_p, old_b = old_sig[0], old_sig[1]
        new_p, new_b = new_sig[0], new_sig[1]
        if len(old_p) != len(new_p) or len(old_b) != len(new_b):
            return False
        for rp_o, rp_n in zip(old_p, new_p):
            # Row: `(id(p), data_ptr, version, shape, stride, dtype, is_neg, is_conj)`
            if (rp_o[0], rp_o[1], rp_o[3], rp_o[4], rp_o[5], rp_o[6], rp_o[7]) != (
                rp_n[0],
                rp_n[1],
                rp_n[3],
                rp_n[4],
                rp_n[5],
                rp_n[6],
                rp_n[7],
            ):
                return False
        for rb_o, rb_n in zip(old_b, new_b):
            # Row: `(nm, id(b), data_ptr, version, shape, stride, dtype)`
            if (rb_o[0], rb_o[1], rb_o[2], rb_o[4], rb_o[5], rb_o[6]) != (
                rb_n[0],
                rb_n[1],
                rb_n[2],
                rb_n[4],
                rb_n[5],
                rb_n[6],
            ):
                return False
        return True

    def _snapshot_transactional_model_state(self) -> tuple[list[Any], list[Any], tuple[Any, ...], bool, list[Any], list[Any]]:
        """Snapshot registered `_buffers` (including shared backing `UntypedStorage` & `storage_offset`) + in-place host containers (`Astra v5 P1 #7, #9`)."""
        assert self.model is not None
        buf_state: list[Any] = []
        attr_state: list[Any] = []
        host_sig_rows: list[Any] = []
        all_copyable = True
        clone_memo: dict[int, Any] = {}
        container_snaps: list[tuple[str, Any, Any]] = []
        storage_map: dict[tuple[int, int, str], tuple[Any, int, Any, torch.device]] = {}
        with torch.inference_mode(False), torch.no_grad():
            for sub_m in _walk_unique_modules(self.model):
                non_pers = set(getattr(sub_m, "_non_persistent_buffers_set", set()))
                b_entries: dict[str, tuple[Any, ...]] = {}
                for b_nm, b_t in list(sub_m._buffers.items()):
                    if isinstance(b_t, torch.Tensor) and (not _is_fake_or_meta(b_t)):
                        is_inf = bool(b_t.is_inference())
                        stg = b_t.untyped_storage()
                        stg_nb = int(stg.nbytes())
                        stg_ptr = int(stg.data_ptr()) if stg_nb > 0 else id(stg)
                        stg_key = (stg_ptr, stg_nb, str(b_t.device))
                        if stg_key not in storage_map:
                            storage_map[stg_key] = (
                                stg,
                                stg_nb,
                                stg.clone() if stg_nb > 0 else None,
                                b_t.device,
                            )
                        b_entries[b_nm] = (
                            b_t,
                            -1 if is_inf else int(b_t._version),
                            _clone_non_inference_tensor(b_t),
                            stg,
                            int(stg.data_ptr()),
                            stg_nb,
                            int(b_t.storage_offset()),
                            tuple(int(s) for s in b_t.shape),
                            tuple(int(st) for st in b_t.stride()),
                            b_t.dtype,
                        )
                    else:
                        b_entries[b_nm] = (b_t, -1, None, None, 0, 0, 0, None, None, None)
                buf_state.append((sub_m, b_entries, non_pers))

                sub_keys = set(sub_m.__dict__.keys())
                saved_attrs: dict[str, Any] = {}
                sub_host_sig: list[tuple[str, Any]] = []
                for k_a, v_a in sub_m.__dict__.items():
                    if (
                        k_a in _MODULE_INTERNAL_DICT_KEYS
                        or k_a in _LAZY_DERIVED_CACHE_ATTRS
                        or k_a.startswith(_INTERNAL_STASH_PREFIXES)
                    ):
                        continue
                    sub_host_sig.append((k_a, _host_attr_sig(v_a)))
                    ok_a, cloned_a = _clone_pure_host_attr(v_a, clone_memo, 0, container_snaps)
                    if not ok_a:
                        all_copyable = False
                    saved_attrs[k_a] = cloned_a
                sub_host_sig.sort(key=lambda kv: kv[0])
                host_sig_rows.append((id(sub_m), tuple(sub_host_sig)))
                attr_state.append((sub_m, sub_keys, saved_attrs))
        return buf_state, attr_state, tuple(host_sig_rows), all_copyable, list(storage_map.values()), container_snaps

    @staticmethod
    def _buffers_changed_between_snapshots(
        snap_a: tuple[Any, ...],
        snap_b: tuple[Any, ...],
    ) -> bool:
        """Detect any registered `_buffers` rebinding, storage/offset/shape/stride edit, version bump, or value change (`Astra v4 P1 #13`)."""
        ba, bb = snap_a[0], snap_b[0]
        if len(ba) != len(bb):
            return True
        with torch.inference_mode(False), torch.no_grad():
            for (sub_a, ent_a, np_a), (sub_b, ent_b, np_b) in zip(ba, bb):
                if sub_a is not sub_b or np_a != np_b or list(ent_a.keys()) != list(ent_b.keys()):
                    return True
                for b_nm, row_a in ent_a.items():
                    row_b = ent_b[b_nm]
                    ob_a, ver_a, cl_a, _stg_a, sptr_a, snb_a, off_a, sh_a, st_a, dt_a = row_a
                    ob_b, ver_b, cl_b, _stg_b, sptr_b, snb_b, off_b, sh_b, st_b, dt_b = row_b
                    if (
                        ob_a is not ob_b
                        or ver_a != ver_b
                        or sptr_a != sptr_b
                        or snb_a != snb_b
                        or off_a != off_b
                        or sh_a != sh_b
                        or st_a != st_b
                        or dt_a != dt_b
                    ):
                        return True
                    if (cl_a is None) != (cl_b is None):
                        return True
                    if cl_a is not None and cl_b is not None:
                        if cl_a.dtype != cl_b.dtype or cl_a.device != cl_b.device or (not bool(torch.equal(cl_a, cl_b))):
                            return True
        return False

    @staticmethod
    def _restore_transactional_model_state(snapshot: tuple[Any, ...]) -> None:
        buf_state, attr_state, _hsig, _ok = snapshot[0], snapshot[1], snapshot[2], snapshot[3]
        storage_snaps: list[Any] = snapshot[4] if len(snapshot) > 4 else []
        container_snaps: list[Any] = snapshot[5] if len(snapshot) > 5 else []
        with torch.inference_mode(False), torch.no_grad():
            # 1. `Astra v5 P1 #7`: Restore shared backing `UntypedStorage` sizes & exact byte contents BEFORE rebinding
            # strided/offset views (`base[2::2]` preserves `offset=2`, `stride=(2,)`, values `[2,4,6,8]`, & shared storage!).
            for orig_stg, orig_nb, cloned_stg, stg_dev in storage_snaps:
                need_stg_copy = False
                if int(orig_stg.nbytes()) != int(orig_nb):
                    orig_stg.resize_(int(orig_nb))
                    need_stg_copy = True
                elif orig_nb > 0 and cloned_stg is not None:
                    v_cur = torch.tensor([], dtype=torch.uint8, device=stg_dev).set_(orig_stg)
                    v_exp = torch.tensor([], dtype=torch.uint8, device=stg_dev).set_(cloned_stg)
                    need_stg_copy = not bool(torch.equal(v_cur, v_exp))
                if need_stg_copy and orig_nb > 0 and cloned_stg is not None:
                    orig_stg.copy_(cloned_stg)

            for sub_m, b_entries, non_pers in buf_state:
                for cur_bn in list(sub_m._buffers.keys()):
                    if cur_bn not in b_entries:
                        sub_m._buffers.pop(cur_bn, None)
                for b_nm, row_b in b_entries.items():
                    orig_b, _orig_ver, orig_clone, orig_stg, _sptr, orig_snb, orig_off, orig_shape, orig_stride, orig_dtype = row_b
                    sub_m._buffers[b_nm] = orig_b
                    if isinstance(orig_b, torch.Tensor) and orig_clone is not None and orig_shape is not None and orig_stride is not None:
                        is_inf_b = bool(orig_b.is_inference())
                        with torch.inference_mode(is_inf_b):
                            # `Astra v6 P2 #9` + `Astra v7 P2` (`#3206`): Check `orig_b.dtype != orig_dtype` OUTSIDE
                            # `torch.equal(...)` and restore shared storage, offset, stride, & dtype for BOTH regular & `is_inference()` views!
                            if orig_dtype is not None and orig_b.dtype != orig_dtype:
                                orig_b.data = torch.empty((0,), dtype=orig_dtype, device=orig_clone.device)
                            cur_stg = orig_b.untyped_storage()
                            same_stg = (
                                orig_stg is not None
                                and int(cur_stg.data_ptr()) == int(orig_stg.data_ptr())
                                and int(cur_stg.nbytes()) == int(orig_snb)
                            )
                            cur_off = int(orig_b.storage_offset())
                            cur_shape = tuple(int(s) for s in orig_b.shape)
                            cur_stride = tuple(int(st) for st in orig_b.stride())
                            if orig_stg is not None and (
                                (not same_stg) or (cur_off != orig_off) or (cur_shape != orig_shape) or (cur_stride != orig_stride)
                            ):
                                orig_b.set_(orig_stg, int(orig_off), orig_shape, orig_stride)
                            elif orig_stg is None and tuple(int(s) for s in orig_b.shape) != orig_shape:
                                orig_b.data = orig_clone.clone()
                            if orig_b.dtype != orig_clone.dtype or (not bool(torch.equal(orig_b.detach(), orig_clone))):
                                if is_inf_b:
                                    orig_b.data.copy_(orig_clone)
                                else:
                                    orig_b.copy_(orig_clone)
                if hasattr(sub_m, "_non_persistent_buffers_set") and isinstance(sub_m._non_persistent_buffers_set, set):
                    sub_m._non_persistent_buffers_set.clear()
                    sub_m._non_persistent_buffers_set.update(non_pers)

            # 2. `Astra v5 P1 #9`: Restore mutable containers IN PLACE so external caller aliases (`caller_list`) match!
            for kind_c, orig_c, saved_c in container_snaps:
                if kind_c == "list":
                    orig_c[:] = list(saved_c)
                elif kind_c == "dict":
                    orig_c.clear()
                    orig_c.update(saved_c)
                elif kind_c == "set":
                    orig_c.clear()
                    orig_c.update(saved_c)
                elif kind_c == "dc":
                    for fnm, fval in saved_c.items():
                        object.__setattr__(orig_c, fnm, fval)

            for sub_m, saved_keys, saved_attrs in attr_state:
                for k_cur in list(sub_m.__dict__.keys()):
                    if (
                        k_cur not in saved_keys
                        and k_cur not in _MODULE_INTERNAL_DICT_KEYS
                        and k_cur not in _LAZY_DERIVED_CACHE_ATTRS
                        and not k_cur.startswith(_INTERNAL_STASH_PREFIXES)
                    ):
                        sub_m.__dict__.pop(k_cur, None)
                for k_s, v_s in saved_attrs.items():
                    sub_m.__dict__[k_s] = v_s

    def _run_core(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        valid_objects: torch.Tensor | None = None,
        return_feat_tap: bool = False,
        amp_ctx_factory: Any = None,
        cast_inputs_to_teacher_dtype: bool = False,
        self_kd_output_contract: bool = False,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        with self._exec_lock:
            raw_m = self._require_active_owner("execute forward_teacher() on")
            if raw_m.training:
                raw_m.eval()

            _stat("teacher_forwards")
            dev = frames.device
            capturing_now = _is_cuda_stream_capturing(dev)
            # `Astra v3 P1 #16`: Always run pure-Python unversioned & dependency checks even during external stream capture!
            has_unversioned = _has_any_unversioned_dep(raw_m)
            if has_unversioned:
                # Unversioned post-init inference weight/buffer: disable derived caches so outputs are NEVER stale!
                self.invalidate_caches(refresh_shadows=(not capturing_now), _check_owner=False)
                cur_dep_sig: tuple[Any, ...] = ()
            else:
                cur_dep_sig = self._dependency_signature()
                if self._last_dep_sig is not None and cur_dep_sig != self._last_dep_sig:
                    self.invalidate_caches(refresh_shadows=(not capturing_now), _check_owner=False)
                    cur_dep_sig = self._dependency_signature()
                self._last_dep_sig = cur_dep_sig

            t_frames_in = frames
            t_prompt_in = prompt_mask
            want_bf16_policy = cast_inputs_to_teacher_dtype and (
                str(getattr(self.cfg, "teacher_dtype", "bf16")).strip().lower() == "bf16"
            )
            need_cpu_bf16_autocast = False
            if want_bf16_policy:
                # `Astra v3 P1 #20`: Match `self_kd.py:455-457` input casting identically (`frames.to(bf16)`, `prompt.to(bf16)`)!
                if t_frames_in.dtype != torch.bfloat16:
                    t_frames_in = t_frames_in.to(dtype=torch.bfloat16)
                if t_prompt_in.dtype != torch.bfloat16:
                    t_prompt_in = t_prompt_in.to(dtype=torch.bfloat16)
                first_p = next(raw_m.parameters(), None)
                if (
                    dev.type == "cpu"
                    and (amp_ctx_factory is None)
                    and first_p is not None
                    and first_p.dtype == torch.float32
                    and (not torch.is_autocast_enabled("cpu"))
                ):
                    need_cpu_bf16_autocast = True

            active_cache = (self._mxfp8_cache if (self.use_static_mxfp8 and not has_unversioned) else None)
            if active_cache is not None and (not capturing_now):
                active_cache.refresh_param_ptrs(raw_m)

            grad_ctx = torch.inference_mode() if self.use_inference_mode else torch.no_grad()

            def _make_amp():
                if callable(amp_ctx_factory):
                    return amp_ctx_factory()
                if dev.type == "cuda":
                    return torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if need_cpu_bf16_autocast:
                    return torch.amp.autocast("cpu", dtype=torch.bfloat16)
                return contextlib.nullcontext()

            # `Astra P1-12`: Bypass CUDAGraph replay whenever an unrestricted custom `amp_ctx_factory` is supplied!
            can_cg = (
                self.use_cudagraph
                and (amp_ctx_factory is None)
                and (not has_unversioned)
                and dev.type == "cuda"
                and (not capturing_now)
                and (not torch.compiler.is_compiling())
            )

            with _isolated_teacher_globals(dev, active_cache):
                stateful_s_cap: Any = None
                if can_cg:
                    caller_stream = torch.cuda.current_stream(dev)
                    # `Astra v4 P1 #10`: Include BOTH reduction AND `*_reduced_precision_reduction_split_k` matmul policies!
                    precision_key = (
                        bool(self.use_inference_mode),
                        str(getattr(self.cfg, "teacher_dtype", "bf16")),
                        bool(torch.is_autocast_enabled("cuda")),
                        torch.get_autocast_dtype("cuda"),
                        bool(torch.backends.cuda.matmul.allow_tf32),
                        bool(torch.backends.cudnn.allow_tf32),
                        bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction", True)),
                        bool(getattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction_split_k", True)),
                        bool(getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction", True)),
                        bool(getattr(torch.backends.cuda.matmul, "allow_fp16_reduced_precision_reduction_split_k", True)),
                        bool(getattr(torch.backends.cuda.matmul, "allow_fp16_accumulation", False)),
                        str(torch.get_float32_matmul_precision()),
                    )
                    cg_key = (
                        int(caller_stream.cuda_stream),
                        tuple(t_frames_in.shape),
                        t_frames_in.dtype,
                        tuple(t_prompt_in.shape),
                        t_prompt_in.dtype,
                        tuple(valid_objects.shape) if valid_objects is not None else None,
                        valid_objects.dtype if valid_objects is not None else None,
                        bool(return_feat_tap and self.capture_feat_tap),
                        dev.type,
                        int(_canonical_device_index(dev) or 0),
                        precision_key,
                    )
                    ent = self._cudagraphs.get(cg_key)
                    if ent is not None and ent.dep_sig != cur_dep_sig:
                        self.invalidate_caches(refresh_shadows=True, _check_owner=False)
                        cur_dep_sig = self._dependency_signature()
                        ent = None

                    if ent is None:
                        # `Astra v4 P1 #13..17`: Full transactional snapshot of `_buffers` bindings + geometry + bytes & user Python state!
                        pre_cap_sig = cur_dep_sig
                        snap_s0 = self._snapshot_transactional_model_state()
                        if not snap_s0[3]:
                            # `Astra v4 P1 #16`: Unsupported mutable host state (e.g. `SimpleNamespace`) detected BEFORE
                            # speculative warmups -> bypass capture and execute exactly ONE forward!
                            del snap_s0
                            with grad_ctx, _make_amp():
                                raw_out_d, raw_feat = self._exec_eager_or_compiled(
                                    t_frames_in, t_prompt_in, valid_objects, return_feat_tap
                                )
                            self._last_dep_sig = self._dependency_signature()
                        else:
                            bypassed_stateful = False
                            w1_out_saved: dict[str, torch.Tensor] = {}
                            w1_feat_saved: torch.Tensor | None = None
                            s_cap: Any = None

                            try:
                                with torch.cuda.device(dev), torch.inference_mode(False), torch.no_grad():
                                    st_frames = torch.empty_like(t_frames_in, memory_format=torch.contiguous_format)
                                    st_prompt = torch.empty_like(t_prompt_in, memory_format=torch.contiguous_format)
                                    st_valid = (
                                        torch.empty_like(valid_objects, memory_format=torch.contiguous_format)
                                        if valid_objects is not None
                                        else None
                                    )
                                    st_frames.copy_(t_frames_in)
                                    st_prompt.copy_(t_prompt_in)
                                    if st_valid is not None and valid_objects is not None:
                                        st_valid.copy_(valid_objects)

                                with torch.cuda.device(dev):
                                    s_cap = torch.cuda.Stream(device=dev)
                                    s_cap.wait_stream(caller_stream)
                                    with torch.cuda.stream(s_cap):
                                        with grad_ctx, _make_amp():
                                            w1_out, w1_feat = self._exec_eager_or_compiled(
                                                st_frames, st_prompt, st_valid, return_feat_tap
                                            )
                                        # `Astra v4 P1 #14` + `Astra v5 P1 #6`: Issue warmup #1 output, feature, & buffer
                                        # clones ON `s_cap`, synchronize `s_cap`, AND fence `s_cap.wait_stream(caller_stream)`
                                        # before Warmup #2 so Warmup #2 can NEVER overwrite data ahead of the clones!
                                        with torch.inference_mode(False), torch.no_grad():
                                            w1_out_saved = {k: _clone_non_inference_tensor(v) for k, v in w1_out.items()}
                                            w1_feat_saved = (
                                                _clone_non_inference_tensor(w1_feat)
                                                if isinstance(w1_feat, torch.Tensor)
                                                else None
                                            )
                                            snap_s1 = self._snapshot_transactional_model_state()
                                    s_cap.synchronize()
                                    if not snap_s1[3]:
                                        # `Astra v6 P1 #5`: Warmup #1 lazily created un-snapshotable state (e.g. a plain Tensor
                                        # attribute) -> bypass BEFORE Warmup #2 so lazy state advances ONLY ONCE!
                                        caller_stream.wait_stream(s_cap)
                                        del snap_s1
                                        self._last_dep_sig = self._dependency_signature()
                                        bypassed_stateful = True
                                        stateful_s_cap = s_cap
                                    else:
                                        s_cap.wait_stream(caller_stream)

                                        with torch.cuda.stream(s_cap):
                                            with grad_ctx, _make_amp():
                                                _ = self._exec_eager_or_compiled(
                                                    st_frames, st_prompt, st_valid, return_feat_tap
                                                )
                                            snap_s2 = self._snapshot_transactional_model_state()
                                        s_cap.synchronize()

                                        is_stateful = (
                                            (not snap_s2[3])
                                            or (snap_s1[2] != snap_s2[2])
                                            or self._buffers_changed_between_snapshots(snap_s1, snap_s2)
                                        )
                                        if is_stateful:
                                            # Per-forward buffer or Python host side effect (`self.buf.add_(1)`, `self.counter += 1`):
                                            # restore exact 1-forward state `snap_s1` so side effect ran ONCE, and bypass graph retention!
                                            caller_stream.wait_stream(s_cap)
                                            self._restore_transactional_model_state(snap_s1)
                                            del snap_s1, snap_s2
                                            self._last_dep_sig = self._dependency_signature()
                                            bypassed_stateful = True
                                            stateful_s_cap = s_cap
                                        else:
                                            del snap_s1, snap_s2
                                            w1_out_saved.clear()
                                            w1_feat_saved = None
                                            g = torch.cuda.CUDAGraph()
                                            _TLS.in_own_teacher_cudagraph_capture = True
                                            try:
                                                with torch.cuda.graph(g, stream=s_cap):
                                                    with grad_ctx, _make_amp():
                                                        cap_out, cap_feat = self._exec_eager_or_compiled(
                                                            st_frames, st_prompt, st_valid, return_feat_tap
                                                        )
                                            finally:
                                                _TLS.in_own_teacher_cudagraph_capture = False
                                            caller_stream.wait_stream(s_cap)

                                            pinned = self._collect_pinned_graph_deps()
                                            post_cap_sig = self._dependency_signature()
                                            new_ent = _CapturedTeacherGraph(
                                                graph=g,
                                                static_frames=st_frames,
                                                static_prompt=st_prompt,
                                                static_valid_obj=st_valid,
                                                static_out=cap_out,
                                                static_feat=cap_feat,
                                                dep_sig=post_cap_sig,
                                                pinned_deps=pinned,
                                            )
                                            new_ent.graph.replay()
                            except BaseException:
                                # `Astra v4 P1 #17`: Synchronize/join `s_cap` BEFORE restoring `snap_s0` so queued async writes
                                # on `s_cap` cannot race with and clobber restored buffers!
                                if s_cap is not None:
                                    with contextlib.suppress(BaseException):
                                        s_cap.synchronize()
                                    with contextlib.suppress(BaseException):
                                        caller_stream.wait_stream(s_cap)
                                self._restore_transactional_model_state(snap_s0)
                                self.invalidate_caches(refresh_shadows=True, clear_cudagraphs=False, _check_owner=False)
                                post_rb_sig = self._last_dep_sig or self._dependency_signature()
                                # `Astra v5 P1 #8`: Evict any previously captured graph if parameter/buffer `data_ptr`,
                                # `shape`, `stride`, `dtype`, or `cfg_sig` changed across rollback; only re-certify when
                                # 100% of captured GPU addresses & layouts match!
                                for old_k, old_e in list(self._cudagraphs.items()):
                                    if old_e.dep_sig == pre_cap_sig and self._dep_sig_preserves_graph_addresses(
                                        old_e.dep_sig, post_rb_sig
                                    ):
                                        self._cudagraphs[old_k] = dataclasses.replace(old_e, dep_sig=post_rb_sig)
                                    elif not self._dep_sig_preserves_graph_addresses(old_e.dep_sig, post_rb_sig):
                                        self._cudagraphs.pop(old_k, None)
                                raise

                            del snap_s0
                            if bypassed_stateful:
                                # `Astra v6 P1 #3`: Protect `s_cap`-allocated `w1_out_saved`/`w1_feat_saved` across final
                                # `caller_stream` clones via BOTH `record_stream(caller_stream)` AND post-clone `wait_stream`!
                                for t_w1 in w1_out_saved.values():
                                    if isinstance(t_w1, torch.Tensor) and t_w1.is_cuda:
                                        with contextlib.suppress(Exception):
                                            t_w1.record_stream(caller_stream)
                                if isinstance(w1_feat_saved, torch.Tensor) and w1_feat_saved.is_cuda:
                                    with contextlib.suppress(Exception):
                                        w1_feat_saved.record_stream(caller_stream)
                                raw_out_d, raw_feat = w1_out_saved, w1_feat_saved
                            else:
                                _stat("teacher_cudagraph_captures")
                                self._last_dep_sig = post_cap_sig
                                if cg_key not in self._cudagraphs and len(self._cudagraphs) >= self.max_cudagraph_shapes:
                                    self._cudagraphs.pop(next(iter(self._cudagraphs)))
                                self._cudagraphs[cg_key] = new_ent
                                ent = new_ent
                                raw_out_d, raw_feat = ent.static_out, ent.static_feat
                    else:
                        with torch.cuda.device(dev), torch.inference_mode(False), torch.no_grad():
                            ent.static_frames.copy_(t_frames_in)
                            ent.static_prompt.copy_(t_prompt_in)
                            if ent.static_valid_obj is not None and valid_objects is not None:
                                ent.static_valid_obj.copy_(valid_objects)
                        with torch.cuda.device(dev):
                            _stat("teacher_cudagraph_replays")
                            ent.graph.replay()
                        raw_out_d, raw_feat = ent.static_out, ent.static_feat
                else:
                    with grad_ctx, _make_amp():
                        raw_out_d, raw_feat = self._exec_eager_or_compiled(
                            t_frames_in, t_prompt_in, valid_objects, return_feat_tap
                        )
                    if has_unversioned:
                        self._clear_hyena_eval_caches_only()
                    elif not capturing_now:
                        self._last_dep_sig = self._dependency_signature()

                # `Astra v3 P1 #20`: Materialize ALL returned outputs under `inference_mode(False)` BEFORE releasing `_exec_lock`
                # while preserving exact raw output dtypes (`self_kd.py:460-466`)!
                with torch.inference_mode(False), torch.no_grad():
                    if self_kd_output_contract:
                        clean_out = {}
                        if "mask_logits" in raw_out_d:
                            clean_out["mask_logits"] = _clone_non_inference_tensor(raw_out_d["mask_logits"])
                        if "occ_logits" in raw_out_d:
                            clean_out["occ_logits"] = _clone_non_inference_tensor(raw_out_d["occ_logits"])
                    else:
                        clean_out = {k: _clone_non_inference_tensor(v) for k, v in raw_out_d.items()}
                    clean_feat = _clone_non_inference_tensor(raw_feat) if isinstance(raw_feat, torch.Tensor) else None
                if stateful_s_cap is not None:
                    with contextlib.suppress(Exception):
                        stateful_s_cap.wait_stream(torch.cuda.current_stream(dev))
                return clean_out, clean_feat

    def forward(
        self,
        frames: torch.Tensor,
        prompt_mask: torch.Tensor,
        *,
        valid_objects: torch.Tensor | None = None,
        return_aux: bool = False,
        return_feat_tap: bool = False,
    ) -> dict[str, Any] | tuple[dict[str, Any], torch.Tensor | None]:
        _ = return_aux
        out_d, feat = self._run_core(
            frames, prompt_mask, valid_objects=valid_objects, return_feat_tap=bool(return_feat_tap)
        )
        if return_feat_tap:
            return out_d, feat
        return out_d

    def forward_teacher(
        self,
        frames: torch.Tensor,
        prompt_in: torch.Tensor,
        *,
        amp_ctx_factory: Any = None,
        valid_objects: torch.Tensor | None = None,
    ) -> tuple[dict[str, Any], torch.Tensor | None]:
        """Drop-in replacement for `second_opt.vos.self_kd.SelfKDTeacherHandle.forward_teacher` (`Astra P2-9`)."""
        return self._run_core(
            frames,
            prompt_in,
            valid_objects=valid_objects,
            return_feat_tap=self.capture_feat_tap,
            amp_ctx_factory=amp_ctx_factory,
            cast_inputs_to_teacher_dtype=True,
            self_kd_output_contract=True,
        )

    def close(self) -> None:
        with self._exec_lock:
            if self._closed:
                if self._student_tap_box[0] is not None:
                    self._student_tap_box[0].close()
                    self._student_tap_box[0] = None
                return
            raw_m = self.model
            had_model_now = raw_m is not None
            had_cuda_now = False
            if raw_m is not None:
                with contextlib.suppress(Exception):
                    had_cuda_now = any(p.is_cuda for p in raw_m.parameters())
            self._cudagraphs.clear()
            self._mxfp8_cache.clear()
            self._mxfp8_cache.refresh_param_ptrs(None)
            if self.teacher_tap_capture is not None:
                self.teacher_tap_capture.close()
                self.teacher_tap_capture = None
            if self._student_tap_box[0] is not None:
                self._student_tap_box[0].close()
                self._student_tap_box[0] = None
            # `Astra v4 P1 #7`: Pop `_hook_handles` and `_installed_handles` ONLY after `remove()`/`uninstall()` succeeds,
            # and retain `_ACTIVE_TEACHER_MODELS` ownership whenever cleanup raises!
            while self._hook_handles:
                hh = self._hook_handles[-1]
                hh.remove()
                self._hook_handles.pop()
            self._owned_hook_records.clear()
            while self._installed_handles:
                h = self._installed_handles[-1]
                if hasattr(h, "uninstall"):
                    h.uninstall()
                elif callable(h):
                    h()
                self._installed_handles.pop()
            if self._static_hook_lease[0]:
                with _LOCK:
                    self._static_hook_lease[0] = False
                    _release_static_mxfp8_teacher_hooks_locked()
            # `Astra v3 P1 #12`: `_restore_caller_model_snapshot` pops each record ONLY after restoration succeeds;
            # release `_ACTIVE_TEACHER_MODELS` ownership ONLY after full snapshot restoration completes!
            _restore_caller_model_snapshot(
                weakref.ref(raw_m) if raw_m is not None else (lambda: None),  # type: ignore[arg-type]
                self._saved_training,
                self._saved_params,
                self._saved_buffers,
                self._saved_cl_flags,
                self._replaced_modules,
                self._compiled_wrappers,
                self._prev_fp8_eval_flags,
                self._restored_param_memo,
                self._init_rope_sigs,
                self._saved_fp8_sdpa_flags,
            )
            # `#3194` (`@bug-hunter`) + `Astra v5 P1 #5`: Clear `_restored_param_memo` (`0` retained weight bytes!) and
            # detach `"model"` from `self._modules` (`self.model is None`, `list(self.parameters()) == []`) so a closed
            # teacher can NEVER reach or pin `raw_m` or a live successor teacher!
            self._had_model_before_close = had_model_now
            self._had_cuda_before_close = had_cuda_now
            self._restored_param_memo.clear()
            self._init_rope_sigs.clear()
            self._last_rope_sigs.clear()
            self._last_dep_sig = None
            self._modules.pop("model", None)
            object.__setattr__(self, "model", None)
            if hasattr(self, "_finalizer") and self._finalizer is not None:
                self._finalizer.detach()
                self._finalizer = None
            self._closed = True
            with _LOCK:
                _release_teacher_ownership_locked(raw_m, self._owner_lease, self._owner_token)

    def retire(self) -> bool:
        """Drop-in `SelfKDTeacherHandle.retire()` releasing `self.model` VRAM/RAM (`self_kd.py:479`)."""
        with self._exec_lock:
            if self.retired:
                self.meta["retired"] = True
                return False
            had_model = (self.model is not None) or bool(getattr(self, "_had_model_before_close", False))
            had_cuda = bool(getattr(self, "_had_cuda_before_close", False))
            if self.model is not None:
                with contextlib.suppress(Exception):
                    had_cuda = had_cuda or any(p.is_cuda for p in self.model.parameters())
            self.close()
            self._had_model_before_close = False
            self._had_cuda_before_close = False
            self.retired = True
            self.meta["retired"] = True
            if not had_model:
                return False
            gc.collect()
            if had_cuda and torch.cuda.is_available():
                torch.cuda.empty_cache()
            return True

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        *,
        device: torch.device | str = "cuda",
        teacher_which: str = "ema",
        use_static_mxfp8: bool = True,
        fp8_sdpa_eval: bool = False,
        use_compile: bool = True,
        use_cudagraph: bool = False,
        capture_feat_tap: bool = False,
        use_inference_mode: bool = True,
        max_cudagraph_shapes: int = 4,
        cfg: Any = None,
    ) -> "G28FastFlagshipV3Teacher":
        """Load a Cleanroom Walnut teacher checkpoint via `load_self_kd_teacher` & wrap in `G28FastFlagshipV3Teacher`."""
        return build_g28_fast_fv3_teacher(
            ckpt_path,
            device=device,
            teacher_which=teacher_which,
            use_static_mxfp8=use_static_mxfp8,
            fp8_sdpa_eval=fp8_sdpa_eval,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
            capture_feat_tap=capture_feat_tap,
            use_inference_mode=use_inference_mode,
            max_cudagraph_shapes=max_cudagraph_shapes,
            cfg=cfg,
        )

    def __enter__(self) -> "G28FastFlagshipV3Teacher":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


def _unpickle_g28_fast_teacher(raw_model: nn.Module, kw: dict[str, Any]) -> G28FastFlagshipV3Teacher:
    return G28FastFlagshipV3Teacher(raw_model, **kw)


def build_g28_fast_fv3_teacher(
    model_or_ckpt: nn.Module | str | Path,
    *,
    device: torch.device | str = "cuda",
    teacher_which: str = "ema",
    use_static_mxfp8: bool = True,
    fp8_sdpa_eval: bool = False,
    use_compile: bool = True,
    use_cudagraph: bool = False,
    capture_feat_tap: bool = False,
    use_inference_mode: bool = True,
    max_cudagraph_shapes: int = 4,
    cfg: Any = None,
) -> G28FastFlagshipV3Teacher:
    """Wrap an existing `400M Flagship v3` `nn.Module` OR load a Cleanroom Walnut teacher checkpoint."""
    if isinstance(model_or_ckpt, nn.Module):
        dev = torch.device(device)
        m = model_or_ckpt.to(dev)
        return G28FastFlagshipV3Teacher(
            m,
            use_static_mxfp8=use_static_mxfp8,
            fp8_sdpa_eval=fp8_sdpa_eval,
            use_compile=use_compile,
            use_cudagraph=use_cudagraph,
            capture_feat_tap=capture_feat_tap,
            use_inference_mode=use_inference_mode,
            max_cudagraph_shapes=max_cudagraph_shapes,
            cfg=cfg,
        )

    from second_opt.vos.self_kd import SelfKDConfig, load_self_kd_teacher

    eff_cfg = cfg if cfg is not None else SelfKDConfig(
        weight=1.0,
        teacher_ckpt=str(model_or_ckpt),
        teacher_which=teacher_which,
        teacher_dtype="bf16",
        feat_weight=(1.0 if capture_feat_tap else 0.0),
    )
    th = load_self_kd_teacher(eff_cfg, device=device)
    assert th.model is not None
    t_mod = th.model
    t_meta = dict(th.meta)
    th.close()
    return G28FastFlagshipV3Teacher(
        t_mod,
        use_static_mxfp8=use_static_mxfp8,
        fp8_sdpa_eval=fp8_sdpa_eval,
        use_compile=use_compile,
        use_cudagraph=use_cudagraph,
        capture_feat_tap=bool(capture_feat_tap or float(getattr(eff_cfg, "feat_weight", 0.0) or 0.0) > 0.0),
        use_inference_mode=use_inference_mode,
        max_cudagraph_shapes=max_cudagraph_shapes,
        cfg=eff_cfg,
        meta=t_meta,
    )


# =============================================================================
# 6. Exhaustive 100% Closed-Set Specialization Compiler & Safe Manifest PTX Gate
# =============================================================================

_ATOMIC_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:atom|red)\.", re.MULTILINE)
_DIV64_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?(?:div|rem)\.(?:s64|u64)\b", re.MULTILINE)
_BARRIER_RE = re.compile(r"^\s*(?:@!?[%$a-zA-Z_][%$a-zA-Z0-9_]*\s+)?bar(?:rier)?\.", re.MULTILINE)
_SMEM_DECL_RE = re.compile(r"\.shared\s+\.align\s+\d+\s+\.(?:b8|u8)\s+\w+\[(\d+)\]")
_PTX_MANIFEST_NAME = "g28a1_ptx_manifest.json"
_AT_FDCWD = -100
_RENAME_EXCHANGE = 2


def _extract_ptx_and_smem(ck: Any) -> tuple[str, int]:
    asm = getattr(ck, "asm", {}) or {}
    ptx = asm.get("ptx", "")
    md = getattr(ck, "metadata", None)
    smem = int(getattr(md, "shared", 0) or 0)
    if smem == 0 and ptx:
        smem = sum(int(m.group(1)) for m in _SMEM_DECL_RE.finditer(ptx))
    return ptx, smem


def _hardlink_or_copy_dir_tree(src_dir: Path, dst_dir: Path) -> None:
    """Recursively preserve directory modes, symlinks, and regular-file inodes while rejecting special entries."""
    import stat

    st_src = src_dir.lstat()
    dst_dir.mkdir(parents=True, exist_ok=True)
    os.chmod(dst_dir, stat.S_IMODE(st_src.st_mode))
    for child in src_dir.iterdir():
        st_c = child.lstat()
        dst_c = dst_dir / child.name
        if stat.S_ISLNK(st_c.st_mode):
            os.symlink(os.readlink(child), dst_c)
        elif stat.S_ISREG(st_c.st_mode):
            try:
                os.link(child, dst_c)
            except OSError:
                shutil.copy2(child, dst_c)
        elif stat.S_ISDIR(st_c.st_mode):
            _hardlink_or_copy_dir_tree(child, dst_c)
        else:
            raise ValueError(f"Refusing to exchange directory containing special non-regular entry: {child}")


_PTX_PUBLISH_LOCK = threading.Lock()


def _snapshot_dir_tree_recursive(root_dir: Path) -> dict[str, tuple[Any, ...]]:
    """Recursively snapshot `(S_IFMT, st_ino, [size, mtime_ns | link_target])` across `root_dir` via `lstat()` (`Astra v5 P1 #3`)."""
    import stat

    snap: dict[str, tuple[Any, ...]] = {}

    def _walk(cur_dir: Path, rel_prefix: str) -> None:
        for child in cur_dir.iterdir():
            rel = f"{rel_prefix}/{child.name}" if rel_prefix else child.name
            st_c = child.lstat()
            fmt = stat.S_IFMT(st_c.st_mode)
            if stat.S_ISLNK(st_c.st_mode):
                snap[rel] = (fmt, int(st_c.st_ino), os.readlink(child))
            elif stat.S_ISREG(st_c.st_mode):
                snap[rel] = (fmt, int(st_c.st_ino), int(st_c.st_size), int(st_c.st_mtime_ns))
            elif stat.S_ISDIR(st_c.st_mode):
                snap[rel] = (fmt, int(st_c.st_ino))
                _walk(child, rel)
            else:
                raise ValueError(f"Refusing to exchange directory containing special non-regular entry: {child}")

    _walk(root_dir, "")
    return snap


def _atomic_publish_ptx_directory(save_dir: Path, ptx_texts: list[tuple[str, str]]) -> dict[str, str]:
    """Publish `(filename, ptx_text)` + manifest into `save_dir` via pre-flight verification + 1-syscall `renameat2`.

    Closes `Astra P1-19`, `Astra v3 P1 #22`, `Astra v4 P0 / P1 #1`, & `Astra v5 P1 #3`:
    - Rejects symlinks (`save_dir`, existing manifest, or colliding files) and special entries (FIFOs, sockets, devices).
    - Preserves `save_dir`'s exact POSIX permissions (or `0o777 & ~umask` -> `0o755` for newly created directories).
    - Snapshots `save_dir` recursively BEFORE staging, immediately disarms `stage_dir = None` the instant
      `renameat2(..., RENAME_EXCHANGE)` succeeds so `finally` can NEVER delete the caller's retired directory on error,
      and deletes `retired_dir` ONLY after recursive verification passes (or removes staging only when reverse exchange succeeds).
    """
    import ctypes
    import stat

    with _PTX_PUBLISH_LOCK:
        if save_dir.is_symlink():
            raise ValueError(f"Refusing symlink save_ptx_dir: {save_dir}")
        if save_dir.exists() and not save_dir.is_dir():
            raise NotADirectoryError(f"save_ptx_dir exists and is not a directory: {save_dir}")

        parent_dir = save_dir.resolve().parent if save_dir.exists() else save_dir.expanduser().absolute().parent
        parent_dir.mkdir(parents=True, exist_ok=True)

        old_ptx_map: dict[str, str] = {}
        enumerated_snapshot: dict[str, tuple[Any, ...]] = {}
        dir_existed = save_dir.exists()
        if dir_existed:
            # `Astra v6 P1 #7`: Take initial recursive snapshot BEFORE reading manifest or checking PTX digests so an
            # edit to a managed PTX between digest check and staging is ALWAYS detected by `retired_snapshot != enumerated_snapshot`!
            enumerated_snapshot = _snapshot_dir_tree_recursive(save_dir)
            target_dir_mode = stat.S_IMODE(save_dir.lstat().st_mode)
            manifest_path = save_dir / _PTX_MANIFEST_NAME
            if manifest_path.is_symlink():
                raise ValueError(f"Refusing symlink PTX manifest: {manifest_path}")
            if manifest_path.exists():
                if not manifest_path.is_file():
                    raise ValueError(f"Invalid non-file PTX manifest: {manifest_path}")
                raw_m = json.loads(manifest_path.read_text())
                if not isinstance(raw_m, dict) or not isinstance(raw_m.get("ptx_files"), dict):
                    raise ValueError(f"Malformed PTX manifest: {manifest_path}")
                old_ptx_map = {Path(str(k)).name: str(v) for k, v in raw_m["ptx_files"].items()}
                for old_nm, old_sha in old_ptx_map.items():
                    old_p = save_dir / old_nm
                    if old_p.is_symlink():
                        raise FileExistsError(f"Refusing symlink at manifest-listed PTX path: {old_p}")
                    if old_p.exists():
                        if not old_p.is_file():
                            raise FileExistsError(f"Refusing non-file at manifest-listed PTX path: {old_p}")
                        cur_sha = hashlib.sha256(old_p.read_bytes()).hexdigest()
                        if cur_sha != old_sha:
                            raise FileExistsError(
                                f"Refusing to replace modified file {old_p} (digest {cur_sha} != manifest {old_sha})"
                            )

            for fn_ptx, _ in ptx_texts:
                cand = save_dir / fn_ptx
                if cand.is_symlink() or cand.exists():
                    if cand.is_symlink() or (fn_ptx not in old_ptx_map):
                        raise FileExistsError(f"Refusing to overwrite non-manifest or symlink file: {cand}")
        else:
            cur_umask = os.umask(0o022)
            os.umask(cur_umask)
            target_dir_mode = 0o777 & (~cur_umask)

        stage_prefix = f".{save_dir.name}_ptx_stage_"
        ptx_sha_map: dict[str, str] = {}
        stage_dir: Path | None = Path(tempfile.mkdtemp(prefix=stage_prefix, dir=str(parent_dir)))
        try:
            assert stage_dir is not None
            os.chmod(stage_dir, target_dir_mode)
            if dir_existed:
                owned_old = set(old_ptx_map.keys()) | {_PTX_MANIFEST_NAME}
                for item in save_dir.iterdir():
                    if item.name in owned_old:
                        continue
                    st_it = item.lstat()
                    dst_item = stage_dir / item.name
                    if stat.S_ISLNK(st_it.st_mode):
                        os.symlink(os.readlink(item), dst_item)
                    elif stat.S_ISREG(st_it.st_mode):
                        try:
                            os.link(item, dst_item)
                        except OSError:
                            shutil.copy2(item, dst_item)
                    elif stat.S_ISDIR(st_it.st_mode):
                        _hardlink_or_copy_dir_tree(item, dst_item)
                    else:
                        raise ValueError(f"Refusing to exchange directory containing special non-regular entry: {item}")

            for fn_ptx, ptx_src in ptx_texts:
                out_p = stage_dir / fn_ptx
                data = ptx_src.encode("utf-8")
                out_p.write_bytes(data)
                ptx_sha_map[fn_ptx] = hashlib.sha256(data).hexdigest()

            (stage_dir / _PTX_MANIFEST_NAME).write_text(
                json.dumps({"wave": "G28-A1", "total_variants": len(ptx_texts), "ptx_files": ptx_sha_map}, indent=2) + "\n"
            )

            if not dir_existed:
                os.replace(stage_dir, save_dir)
                stage_dir = None
            else:
                expected_stage_snapshot = _snapshot_dir_tree_recursive(stage_dir)
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                rc = int(
                    libc.renameat2(
                        _AT_FDCWD,
                        os.fsencode(str(stage_dir)),
                        _AT_FDCWD,
                        os.fsencode(str(save_dir)),
                        _RENAME_EXCHANGE,
                    )
                )
                if rc != 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err), str(stage_dir), None, str(save_dir))
                # `Astra v5 P1 #3` & `Astra v6 P1 #7`: Immediately disarm `stage_dir = None` the instant `RENAME_EXCHANGE`
                # succeeds, and after any reverse exchange ONLY delete `retired_dir` if its snapshot STILL equals
                # `expected_stage_snapshot` (never deleting files concurrently created at `save_dir` during the exchange window)!
                retired_dir: Path = stage_dir
                stage_dir = None
                try:
                    retired_snapshot = _snapshot_dir_tree_recursive(retired_dir)
                except BaseException as scan_exc:
                    rc_back_err = int(
                        libc.renameat2(
                            _AT_FDCWD,
                            os.fsencode(str(retired_dir)),
                            _AT_FDCWD,
                            os.fsencode(str(save_dir)),
                            _RENAME_EXCHANGE,
                        )
                    )
                    if rc_back_err == 0:
                        with contextlib.suppress(BaseException):
                            if _snapshot_dir_tree_recursive(retired_dir) == expected_stage_snapshot:
                                stage_dir = retired_dir
                        raise RuntimeError(
                            f"Post-exchange verification failed on {save_dir} ({scan_exc!r}); rolled back cleanly"
                        ) from scan_exc
                    raise RuntimeError(
                        f"Post-exchange verification failed on {save_dir} ({scan_exc!r}) and rollback renameat2 failed; "
                        f"original directory preserved at {retired_dir}"
                    ) from scan_exc

                if retired_snapshot != enumerated_snapshot:
                    rc_back = int(
                        libc.renameat2(
                            _AT_FDCWD,
                            os.fsencode(str(retired_dir)),
                            _AT_FDCWD,
                            os.fsencode(str(save_dir)),
                            _RENAME_EXCHANGE,
                        )
                    )
                    if rc_back != 0:
                        err_back = ctypes.get_errno()
                        raise RuntimeError(
                            f"Concurrent modification detected in {save_dir} and rollback renameat2 failed "
                            f"(errno={err_back}: {os.strerror(err_back)}; original directory preserved at {retired_dir})"
                        )
                    with contextlib.suppress(BaseException):
                        if _snapshot_dir_tree_recursive(retired_dir) == expected_stage_snapshot:
                            stage_dir = retired_dir
                    if stage_dir is None:
                        raise RuntimeError(
                            f"Concurrent modification detected in {save_dir} during atomic PTX publish; rolled back "
                            f"and preserved post-exchange staging writes at {retired_dir}"
                        )
                    raise RuntimeError(
                        f"Concurrent modification detected in {save_dir} during atomic PTX publish; rolled back"
                    )

                # Recursive verification passed 100%: every caller entry in `retired_dir` is preserved in `save_dir`.
                stage_dir = retired_dir
        finally:
            if (
                isinstance(stage_dir, Path)
                and str(stage_dir) not in ("", ".")
                and stage_dir != save_dir
                and stage_dir.parent == parent_dir
                and stage_dir.name.startswith(stage_prefix)
                and stage_dir.exists()
            ):
                shutil.rmtree(stage_dir, ignore_errors=True)

        return ptx_sha_map


def compile_all_specializations(save_ptx_dir: str | Path | None = None) -> dict[str, Any]:
    """Exhaustively compile & audit 100% of reachable `G28-A1` `sm_103a` Triton specializations (`-O3` & `RA2`).

    Covers `BLOCK` x `dtype` x `{div16, non-div16} dim` x `{div16, non-div16} row_stride` x `{aligned-16B, unaligned} ptr`,
    deduplicates byte-distinct PTX texts, cross-checks `get_g28a_compiled_kernels()` (`unverified_runtime_ptx == []`),
    reports `total_barriers` separately from `total_divergent_barriers` (`Astra P2-8`), and publishes `save_ptx_dir`
    atomically ONLY after 100% of `ptxas` & static checks pass (`Astra P1-19`, `Astra P2-7`).
    """
    from gb300_speedup_lab.walnut_h4k4_lab.ptx_barrier_scan import ptxas_stats, scan

    dev = torch.device("cuda", 0)
    if not _device_is_sm103(dev):
        raise RuntimeError("compile_all_specializations requires an sm_103a CUDA device")

    save_dir = Path(save_ptx_dir) if save_ptx_dir is not None else None
    raw_compiled: list[tuple[str, str, Any]] = []
    with torch.cuda.device(dev):
        rstd_d = torch.empty((128,), device=dev, dtype=torch.float32)

        # 1. `_g28_v_rmsnorm_fwd_kernel` & `_g28_v_rmsnorm_bwd_kernel`
        for dt in _REAL_FLOAT_DTYPES:
            out_code = _DTYPE_TO_CODE[dt]
            dt_s = str(dt).split(".")[-1]
            for bd in _V_RMSNORM_BLOCKS:
                nw = 4 if bd <= 256 else 8
                for d_tag, d_rt in (("da16", bd), ("du1", bd - 1)):
                    y_contig = torch.empty((128, d_rt), device=dev, dtype=dt)
                    sr_opts = (
                        ("sa16", ((d_rt + 15) // 16) * 16),
                        ("su4", ((d_rt + 15) // 16) * 16 + 4),
                    )
                    for st_tag, sr_val in sr_opts:
                        base_buf = torch.empty((128 * sr_val + 16,), device=dev, dtype=dt)
                        out_buf = torch.empty((128 * sr_val + 16,), device=dev, dtype=dt)
                        for p_tag, p_off in (("pa16", 0), ("pu1", 1)):
                            v_d = base_buf[p_off : p_off + 128 * sr_val].as_strided((128, d_rt), (sr_val, 1))
                            y_d = out_buf[p_off : p_off + 128 * sr_val].as_strided((128, d_rt), (sr_val, 1))
                            cfg_tag = f"bd{bd}_{d_tag}_{st_tag}_{p_tag}"
                            for sr in (False, True):
                                ck_vf = _g28_v_rmsnorm_fwd_kernel.warmup(
                                    v_d, y_d, rstd_d, sr_val, sr_val, 128, d_rt, 1.0 / float(d_rt), 1e-6,
                                    grid=(16,), BLOCK_D=bd, SAVE_RSTD=sr, OUT_CODE=out_code, num_warps=nw,
                                )
                                raw_compiled.append(("_g28_v_rmsnorm_fwd_kernel", f"{cfg_tag}_s{int(sr)}_{dt_s}", ck_vf))
                                ck_vf_c = _g28_v_rmsnorm_fwd_kernel.warmup(
                                    v_d, y_contig, rstd_d, sr_val, d_rt, 128, d_rt, 1.0 / float(d_rt), 1e-6,
                                    grid=(16,), BLOCK_D=bd, SAVE_RSTD=sr, OUT_CODE=out_code, num_warps=nw,
                                )
                                raw_compiled.append(("_g28_v_rmsnorm_fwd_kernel", f"{cfg_tag}_yc_s{int(sr)}_{dt_s}", ck_vf_c))
                            ck_vb = _g28_v_rmsnorm_bwd_kernel.warmup(
                                y_d, v_d, rstd_d, y_d, sr_val, sr_val, sr_val, 128, d_rt, 1.0 / float(d_rt),
                                grid=(16,), BLOCK_D=bd, OUT_CODE=out_code, num_warps=nw,
                            )
                            raw_compiled.append(("_g28_v_rmsnorm_bwd_kernel", f"{cfg_tag}_{dt_s}", ck_vb))
                    for dy_tag, sr_dy in sr_opts:
                        dy_b = torch.empty((128 * sr_dy,), device=dev, dtype=dt).as_strided((128, d_rt), (sr_dy, 1))
                        for v_tag, sr_v in sr_opts:
                            v_b = torch.empty((128 * sr_v,), device=dev, dtype=dt).as_strided((128, d_rt), (sr_v, 1))
                            ck_vb_m = _g28_v_rmsnorm_bwd_kernel.warmup(
                                dy_b, v_b, rstd_d, y_contig, sr_dy, sr_v, d_rt, 128, d_rt, 1.0 / float(d_rt),
                                grid=(16,), BLOCK_D=bd, OUT_CODE=out_code, num_warps=nw,
                            )
                            raw_compiled.append(
                                ("_g28_v_rmsnorm_bwd_kernel", f"bd{bd}_{d_tag}_{dy_tag}_{v_tag}_dvc_{dt_s}", ck_vb_m)
                            )

        # 2. `_g28_yg_softcap_fwd_kernel` & `_g28_yg_softcap_bwd_kernel`
        for dt in _REAL_FLOAT_DTYPES:
            out_code = _DTYPE_TO_CODE[dt]
            dt_s = str(dt).split(".")[-1]
            for bdg in _YG_SOFTCAP_BLOCKS:
                nw = 4 if bdg <= 512 else 8
                for d_tag, dg_rt in (("da16", bdg), ("du1", bdg - 1)):
                    inv_c2 = 1.0 / 64.0
                    inv_dg_c2 = inv_c2 / float(dg_rt)
                    y_contig = torch.empty((128, dg_rt), device=dev, dtype=dt)
                    sr_opts = (
                        ("sa16", ((dg_rt + 15) // 16) * 16),
                        ("su4", ((dg_rt + 15) // 16) * 16 + 4),
                    )
                    for st_tag, sr_val in sr_opts:
                        base_buf = torch.empty((128 * sr_val + 16,), device=dev, dtype=dt)
                        out_buf = torch.empty((128 * sr_val + 16,), device=dev, dtype=dt)
                        for p_tag, p_off in (("pa16", 0), ("pu1", 1)):
                            x_d = base_buf[p_off : p_off + 128 * sr_val].as_strided((128, dg_rt), (sr_val, 1))
                            y_d = out_buf[p_off : p_off + 128 * sr_val].as_strided((128, dg_rt), (sr_val, 1))
                            cfg_tag = f"bd{bdg}_{d_tag}_{st_tag}_{p_tag}"
                            for ss in (False, True):
                                ck_sf = _g28_yg_softcap_fwd_kernel.warmup(
                                    x_d, y_d, rstd_d, sr_val, sr_val, 128, dg_rt, inv_dg_c2,
                                    grid=(16,), BLOCK_DG=bdg, SAVE_SCALE=ss, OUT_CODE=out_code, num_warps=nw,
                                )
                                raw_compiled.append(("_g28_yg_softcap_fwd_kernel", f"{cfg_tag}_s{int(ss)}_{dt_s}", ck_sf))
                                ck_sf_c = _g28_yg_softcap_fwd_kernel.warmup(
                                    x_d, y_contig, rstd_d, sr_val, dg_rt, 128, dg_rt, inv_dg_c2,
                                    grid=(16,), BLOCK_DG=bdg, SAVE_SCALE=ss, OUT_CODE=out_code, num_warps=nw,
                                )
                                raw_compiled.append(("_g28_yg_softcap_fwd_kernel", f"{cfg_tag}_yc_s{int(ss)}_{dt_s}", ck_sf_c))
                            ck_sb = _g28_yg_softcap_bwd_kernel.warmup(
                                y_d, x_d, rstd_d, y_d, sr_val, sr_val, sr_val, 128, dg_rt, inv_c2, inv_dg_c2,
                                grid=(16,), BLOCK_DG=bdg, OUT_CODE=out_code, num_warps=nw,
                            )
                            raw_compiled.append(("_g28_yg_softcap_bwd_kernel", f"{cfg_tag}_{dt_s}", ck_sb))
                    for dy_tag, sr_dy in sr_opts:
                        dy_b = torch.empty((128 * sr_dy,), device=dev, dtype=dt).as_strided((128, dg_rt), (sr_dy, 1))
                        for x_tag, sr_x in sr_opts:
                            x_b = torch.empty((128 * sr_x,), device=dev, dtype=dt).as_strided((128, dg_rt), (sr_x, 1))
                            ck_sb_m = _g28_yg_softcap_bwd_kernel.warmup(
                                dy_b, x_b, rstd_d, y_contig, sr_dy, sr_x, dg_rt, 128, dg_rt, inv_c2, inv_dg_c2,
                                grid=(16,), BLOCK_DG=bdg, OUT_CODE=out_code, num_warps=nw,
                            )
                            raw_compiled.append(
                                ("_g28_yg_softcap_bwd_kernel", f"bd{bdg}_{d_tag}_{dy_tag}_{x_tag}_dxc_{dt_s}", ck_sb_m)
                            )

        # 3. `CautiousAdamW` 2-int32 `[aligned_cnt, nz_blk_cnt]` 0-atomic Pass-1, Segsum2 S1/S2, Pass-2
        ptrs_d = torch.zeros((4,), device=dev, dtype=torch.int64)
        i32_d = torch.zeros((32,), device=dev, dtype=torch.int32)
        sc_d = torch.zeros((10,), device=dev, dtype=torch.float32)
        cs_d = torch.ones((), device=dev, dtype=torch.float32)
        cnt2_d = torch.zeros((8,), device=dev, dtype=torch.float32)

        ck_ca1 = _g28_cadamw_caut_pass1_nz_kernel.warmup(
            ptrs_d, ptrs_d, ptrs_d, i32_d, i32_d, i32_d, i32_d, i32_d, sc_d, cs_d,
            grid=(16,), BLOCK=1024, num_warps=8,
        )
        raw_compiled.append(("_g28_cadamw_caut_pass1_nz_kernel", "b1024", ck_ca1))
        ck_ss1 = _g28_segsum2_s1_kernel.warmup(
            i32_d, i32_d, i32_d, i32_d,
            grid=(4,), SEG_BLOCK=_CADAMW_SEG_BLOCK, num_warps=4,
        )
        raw_compiled.append(("_g28_segsum2_s1_kernel", f"sb{_CADAMW_SEG_BLOCK}", ck_ss1))
        for ms_tag, ms_val in (("ms16", 64), ("msu1", 65)):
            ck_ss2 = _g28_segsum2_s2_kernel.warmup(
                i32_d, i32_d, i32_d, cnt2_d, ms_val,
                grid=(4,), BLOCK_S2=_CADAMW_S2_BLOCK, num_warps=2,
            )
            raw_compiled.append(("_g28_segsum2_s2_kernel", f"s2_{_CADAMW_S2_BLOCK}_{ms_tag}", ck_ss2))
        ck_ca2 = _g28_cadamw_caut_pass2_nz_kernel.warmup(
            ptrs_d, ptrs_d, ptrs_d, ptrs_d, i32_d, i32_d, i32_d, i32_d, cnt2_d, sc_d, cs_d,
            grid=(16,), BLOCK=1024, num_warps=8,
        )
        raw_compiled.append(("_g28_cadamw_caut_pass2_nz_kernel", "b1024", ck_ca2))

    # Deduplicate byte-identical PTX texts while keeping 100% of distinct PTX assemblies!
    compiled: list[tuple[str, str, Any]] = []
    seen_ptx_hashes: set[str] = set()
    for kname, tag, ck in raw_compiled:
        ptx, _ = _extract_ptx_and_smem(ck)
        if not ptx:
            raise RuntimeError(f"Missing PTX for {kname}:{tag}")
        h_ptx = hashlib.sha256(ptx.encode("utf-8")).hexdigest()
        if h_ptx not in seen_ptx_hashes:
            seen_ptx_hashes.add(h_ptx)
            compiled.append((kname, tag, ck))

    def _scan_unverified_runtime_ptx_items(items_view: Any) -> list[str]:
        unver: list[str] = []
        for (rt_kname, rt_tag), rt_ck in items_view:
            rt_ptx, _ = _extract_ptx_and_smem(rt_ck)
            if rt_ptx:
                rt_sha = hashlib.sha256(rt_ptx.encode("utf-8")).hexdigest()
                if rt_sha not in seen_ptx_hashes:
                    unver.append(f"{rt_kname}:{rt_tag}")
        return unver

    # Cross-check every runtime-compiled kernel recorded in `_G28A_COMPILED_KERNELS` so `unverified_runtime_ptx == []`!
    unverified_runtime_ptx = _scan_unverified_runtime_ptx_items(get_g28a_compiled_kernels().items())

    def _audit_one(item: tuple[int, tuple[str, str, Any]]) -> dict[str, Any]:
        _, (kname, tag, ck) = item
        ptx, smem = _extract_ptx_and_smem(ck)
        if not ptx:
            raise RuntimeError(f"Missing PTX for {kname}:{tag}")
        regs, stack, sp_st, sp_ld = ptxas_stats(ptx, arch="sm_103a")
        o3_regs, o3_stk, o3_st, o3_ld = ptxas_stats(ptx, flag_sets=(("-O3",),), arch="sm_103a")
        ra2_regs, ra2_stk, ra2_st, ra2_ld = ptxas_stats(
            ptx, flag_sets=(("-O3", "-lineinfo", "--regAllocOptLevel=2"),), arch="sm_103a"
        )
        div_bars = scan(ptx)
        all_bars = _BARRIER_RE.findall(ptx)
        atoms = _ATOMIC_RE.findall(ptx)
        div64s = _DIV64_RE.findall(ptx)
        worst_b = max(stack, sp_st, sp_ld, o3_stk, o3_st, o3_ld, ra2_stk, ra2_st, ra2_ld)
        return {
            "kernel": kname,
            "tag": tag,
            "regs_worst": max(regs, o3_regs, ra2_regs),
            "regs_O3": o3_regs,
            "regs_RA2": ra2_regs,
            "stack_B": max(stack, o3_stk, ra2_stk),
            "spill_st_B": max(sp_st, o3_st, ra2_st),
            "spill_ld_B": max(sp_ld, o3_ld, ra2_ld),
            "worst_bytes": worst_b,
            "smem_B": smem,
            "atomics": len(atoms),
            "div64_ops": len(div64s),
            "total_barriers": len(all_bars),
            "divergent_barriers": len(div_bars),
        }

    with ThreadPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_audit_one, enumerate(compiled)))

    per_kernel: dict[str, int] = {}
    max_regs = 0
    max_smem = 0
    worst_spill = 0
    n_atomics = 0
    n_div64 = 0
    n_total_barriers = 0
    n_div_barriers = 0
    for r in rows:
        kname = r["kernel"]
        per_kernel[kname] = per_kernel.get(kname, 0) + 1
        max_regs = max(max_regs, r["regs_worst"])
        max_smem = max(max_smem, r["smem_B"])
        worst_spill = max(worst_spill, r["worst_bytes"])
        n_atomics += r["atomics"]
        n_div64 += r["div64_ops"]
        n_total_barriers += r["total_barriers"]
        n_div_barriers += r["divergent_barriers"]

    ptx_sha_map: dict[str, str] = {}
    # `Astra v4 P1 #21`: Re-check `_G28A_COMPILED_KERNELS` AFTER assembly under `_COMPILED_KERNELS_LOCK`, synchronizing
    # the final runtime-PTX check atomically with `_atomic_publish_ptx_directory` so mid-assembly registrations cannot escape!
    with _COMPILED_KERNELS_LOCK:
        unverified_runtime_ptx = _scan_unverified_runtime_ptx_items(list(_G28A_COMPILED_KERNELS.items()))
        if save_dir is not None:
            if (
                worst_spill > 0
                or max_smem > SMEM_CAP_BYTES
                or n_atomics > 0
                or n_div64 > 0
                or n_div_barriers > 0
                or bool(unverified_runtime_ptx)
            ):
                raise RuntimeError(
                    f"Refusing to publish failing/incomplete PTX set (spills={worst_spill}, smem={max_smem}, "
                    f"atomics={n_atomics}, div64={n_div64}, div_barriers={n_div_barriers}, "
                    f"unverified_runtime_ptx={unverified_runtime_ptx})"
                )
            ptx_items: list[tuple[str, str]] = [
                (f"{idx:03d}_{kname}__{tag}.ptx", _extract_ptx_and_smem(ck)[0])
                for idx, (kname, tag, ck) in enumerate(compiled)
            ]
            ptx_sha_map = _atomic_publish_ptx_directory(save_dir, ptx_items)

    return {
        "closed_set_exhaustive": True,
        "total_signatures_swept": len(raw_compiled),
        "total_variants": len(rows),
        "per_kernel_counts": per_kernel,
        "admitted_v_rmsnorm_blocks": list(_V_RMSNORM_BLOCKS),
        "admitted_yg_softcap_blocks": list(_YG_SOFTCAP_BLOCKS),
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
        "total_barriers": n_total_barriers,
        "barrier_free": n_total_barriers == 0,
        "total_divergent_barriers": n_div_barriers,
        "divergent_barrier_free": n_div_barriers == 0,
        "unverified_runtime_ptx": unverified_runtime_ptx,
        "saved_ptx_dir": str(save_dir) if save_dir is not None else None,
        "ptx_manifest_sha256_count": len(ptx_sha_map),
        "spilling_variants": [r for r in rows if r["worst_bytes"] > 0],
        "over_smem_variants": [r for r in rows if r["smem_B"] > SMEM_CAP_BYTES],
        "atomic_variants": [r for r in rows if r["atomics"] > 0],
        "div64_variants": [r for r in rows if r["div64_ops"] > 0],
        "barrier_variants": [r for r in rows if r["divergent_barriers"] > 0],
    }


__all__ = [
    "G28AHandle",
    "G28FastFlagshipV3Teacher",
    "NS",
    "SMEM_CAP_BYTES",
    "TOUCHED",
    "build_g28_fast_fv3_teacher",
    "build_g28a_gen20d_criterion",
    "compile_all_specializations",
    "files_sha256",
    "g28_v_rmsnorm_bwd_op",
    "g28_v_rmsnorm_fwd_op",
    "g28_yg_softcap_bwd_op",
    "g28_yg_softcap_fwd_op",
    "g28a_status",
    "g28a_v_rmsnorm",
    "g28a_yg_softcap",
    "get_g28a_compiled_kernels",
    "get_g28a_stats",
    "install_g28a_flagship_v3_compat",
    "reset_g28a_stats",
    "uninstall_g28a_flagship_v3_compat",
]
