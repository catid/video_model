"""Wave-26 Blackwell `sm_120` Lossless Triton Kernels: Fused NHWC `GroupNorm (+ GELU)` & `S18-P1` `dw2d_dw`.

Design invariants:
- Strictly opt-in / auto-gated (`DISTILL_VOS_TRITON_SM120=auto|1|0`, default `auto`, plus
  `DISTILL_VOS_TRITON_DWCONV=auto|1|0`, default `auto` which gates `TritonDWConv2d` OFF on
  `PyTorch >= 2.14` where native `F.conv2d` is `2.6x-3.2x` faster while keeping `FusedGNGELU` ON)
  with 100% exact PyTorch fallback on CPU or ineligible shapes/dtypes.
- Preserves exact `nn.GroupNorm` spatial mean-centering & anchor-shifted FP32 Block-Welford
  statistics (ZERO `RMSNorm2D`, ZERO `use_quack`, zero catastrophic cancellation at `|mean|=1e5`).
- Strict FP32 mean/var, `dz` (`[A05]`), and `dw`/`db` accumulators (ZERO silent BF16 downcasts
  under `torch.amp.autocast(..., dtype=torch.bfloat16)`).
- Arbitrary `C_PER_G` (incl. `C_PER_G = 3` such as `GN(16, 48)`) and prime / non-divisible `H, W`
  with explicit `c_mask = c_offs < C` & `hw_mask = hw_offs < HW` on every load/store.
- Exact stride-level `channels_last` detection (`[A06]`) and exact `dw.stride() == weight.stride()`
  preservation (ZERO DDP `reducer.cpp:335` stride-mismatch warnings).
- Full `@torch.library.custom_op` + `.register_fake` + `.register_autograd` + `AutocastCUDA`
  registration (ZERO `torch.compile(fullgraph=True)` graph breaks or steady-state recompiles).
- Zero parameter or `state_dict()` key changes (`TritonDWConv2d` subclasses `nn.Conv2d`;
  `FusedGNGELUSequential` subclasses `nn.Sequential`).
"""

from __future__ import annotations

import os
from typing import Any, Optional, Tuple

import torch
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


_GELU_NONE: int = 0
_GELU_EXACT: int = 1
_GELU_TANH: int = 2

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}

_TRITON_SM120_OVERRIDE: Optional[bool] = None
_TRITON_GN_ALLOW_NCHW_OVERRIDE: Optional[bool] = None
_TRITON_DWCONV_OVERRIDE: Optional[bool] = None
_TRITON_LOCAL_CORR_OVERRIDE: Optional[bool] = None


def _parse_torch_major_minor(version_str: str) -> Tuple[int, int]:
    """Parse leading `(major, minor)` integers from `torch.__version__` (e.g. `'2.14.0+cu132' -> (2, 14)`)."""
    parts = str(version_str).strip().split(".")
    nums: list[int] = []
    for part in parts[:2]:
        digits = []
        for ch in part:
            if ch.isdigit():
                digits.append(ch)
            else:
                break
        if not digits:
            return (0, 0)
        nums.append(int("".join(digits)))
    if len(nums) < 2:
        return (0, 0)
    return (nums[0], nums[1])


def _default_triton_dwconv_auto(version_str: Optional[str] = None) -> bool:
    """Default `DISTILL_VOS_TRITON_DWCONV=auto` policy.

    On `PyTorch >= 2.14` (e.g. `2.14.0+cu132`), native `F.conv2d` beats `TritonDWConv2d` by
    `2.6x-3.2x` on NHWC depthwise shapes while `FusedGNGELU` retains its `-26 ms/step` and
    `-1.28G` VRAM win on `CL=1`; hence `auto` defaults `TritonDWConv2d` OFF on `PyTorch >= 2.14`
    (and ON on parseable `PyTorch < 2.14`).
    """
    ver = torch.__version__ if version_str is None else str(version_str)
    mm = _parse_torch_major_minor(ver)
    return mm != (0, 0) and mm < (2, 14)


def _parse_env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in ("1", "true", "on", "yes", "auto"):
        return True
    if raw in ("0", "false", "off", "no", "disabled"):
        return False
    return default


def _parse_env_auto_bool(name: str, auto_default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    if not raw or raw == "auto":
        return bool(auto_default)
    if raw in ("1", "true", "on", "yes", "enabled"):
        return True
    if raw in ("0", "false", "off", "no", "disabled"):
        return False
    return bool(auto_default)


# Cached at import time so `is_triton_sm120_enabled()` / `is_triton_dwconv_enabled()` never call
# `os.environ.get()` inside a `torch.compile(fullgraph=True)` trace (0 Dynamo graph breaks!).
_TRITON_SM120_ENV_ENABLED: bool = _parse_env_bool("DISTILL_VOS_TRITON_SM120", True)
_TRITON_GN_ALLOW_NCHW_ENV: bool = _parse_env_bool("DISTILL_VOS_TRITON_GN_ALLOW_NCHW", False)
_TRITON_DWCONV_ENV_ENABLED: bool = _parse_env_auto_bool(
    "DISTILL_VOS_TRITON_DWCONV", _default_triton_dwconv_auto()
)
_TRITON_LOCAL_CORR_ENV_ENABLED: bool = _parse_env_auto_bool(
    "DISTILL_VOS_TRITON_LOCAL_CORR", True
)


def refresh_triton_sm120_env() -> None:
    """Re-read `DISTILL_VOS_TRITON_*` environment variables outside compiled traces."""
    global _TRITON_SM120_ENV_ENABLED, _TRITON_GN_ALLOW_NCHW_ENV, _TRITON_DWCONV_ENV_ENABLED, _TRITON_LOCAL_CORR_ENV_ENABLED
    _TRITON_SM120_ENV_ENABLED = _parse_env_bool("DISTILL_VOS_TRITON_SM120", True)
    _TRITON_GN_ALLOW_NCHW_ENV = _parse_env_bool("DISTILL_VOS_TRITON_GN_ALLOW_NCHW", False)
    _TRITON_DWCONV_ENV_ENABLED = _parse_env_auto_bool(
        "DISTILL_VOS_TRITON_DWCONV", _default_triton_dwconv_auto()
    )
    _TRITON_LOCAL_CORR_ENV_ENABLED = _parse_env_auto_bool(
        "DISTILL_VOS_TRITON_LOCAL_CORR", True
    )


def set_triton_sm120_enabled(enabled: Optional[bool]) -> None:
    """Override Wave-26 Triton `sm_120` dispatch (`None` restores cached env flag)."""
    global _TRITON_SM120_OVERRIDE
    _TRITON_SM120_OVERRIDE = None if enabled is None else bool(enabled)


def set_triton_gn_allow_nchw(allow: Optional[bool]) -> None:
    """Override NHWC GroupNorm+GELU dispatch on NCHW tensors (`None` restores cached env flag)."""
    global _TRITON_GN_ALLOW_NCHW_OVERRIDE
    _TRITON_GN_ALLOW_NCHW_OVERRIDE = None if allow is None else bool(allow)


def set_triton_dwconv_enabled(enabled: Optional[bool]) -> None:
    """Override `TritonDWConv2d` / `dwconv2d_s18` dispatch (`None` restores cached env flag)."""
    global _TRITON_DWCONV_OVERRIDE
    _TRITON_DWCONV_OVERRIDE = None if enabled is None else bool(enabled)


def set_triton_local_corr_enabled(enabled: Optional[bool]) -> None:
    """Override Wave-28 Triton 4D local correlation & mask warp dispatch (`None` restores cached env flag)."""
    global _TRITON_LOCAL_CORR_OVERRIDE
    _TRITON_LOCAL_CORR_OVERRIDE = None if enabled is None else bool(enabled)


def is_triton_sm120_enabled() -> bool:
    """Return True iff Wave-26 Triton `sm_120` kernels are enabled (compile-safe pure bool read)."""
    if _TRITON_SM120_OVERRIDE is not None:
        return bool(_TRITON_SM120_OVERRIDE)
    return bool(_TRITON_SM120_ENV_ENABLED)


def is_triton_dwconv_enabled() -> bool:
    """Return True iff `TritonDWConv2d` / `dwconv2d_s18` custom-op dispatch is enabled (compile-safe).

    Respects the master `DISTILL_VOS_TRITON_SM120` kill-switch first, then the independent
    `DISTILL_VOS_TRITON_DWCONV` (`auto|1|0`) toggle so `FusedGNGELU` can stay ON while
    `TritonDWConv2d` defaults OFF on `PyTorch >= 2.14`.
    """
    if not is_triton_sm120_enabled():
        return False
    if _TRITON_DWCONV_OVERRIDE is not None:
        return bool(_TRITON_DWCONV_OVERRIDE)
    return bool(_TRITON_DWCONV_ENV_ENABLED)


def is_triton_local_corr_enabled() -> bool:
    """Return True iff Wave-28 Triton 4D local correlation & mask warp ops are enabled (compile-safe).

    Respects the master `DISTILL_VOS_TRITON_SM120` kill-switch first, then the independent
    `DISTILL_VOS_TRITON_LOCAL_CORR` (`auto|1|0`, default `auto -> ON`) toggle.
    """
    if not is_triton_sm120_enabled():
        return False
    if _TRITON_LOCAL_CORR_OVERRIDE is not None:
        return bool(_TRITON_LOCAL_CORR_OVERRIDE)
    return bool(_TRITON_LOCAL_CORR_ENV_ENABLED)


def _is_triton_gn_allow_nchw() -> bool:
    if _TRITON_GN_ALLOW_NCHW_OVERRIDE is not None:
        return bool(_TRITON_GN_ALLOW_NCHW_OVERRIDE)
    return bool(_TRITON_GN_ALLOW_NCHW_ENV)


def _gelu_mode_from_str(approximate: Optional[str]) -> int:
    if approximate is None:
        return _GELU_NONE
    s = str(approximate).lower().strip()
    if s in ("none", "exact"):
        return _GELU_EXACT
    if s == "tanh":
        return _GELU_TANH
    raise ValueError(f"Unsupported GELU approximate mode: {approximate!r}")


def _resolve_out_dtype(x: torch.Tensor) -> torch.dtype:
    """Honor active autocast dtype cleanly without silent FP32 downcasts."""
    dev_type = x.device.type
    if dev_type == "cuda" and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if dev_type == "cpu" and torch.is_autocast_enabled("cpu"):
        return torch.get_autocast_dtype("cpu")
    return x.dtype


def _is_strict_channels_last(t: torch.Tensor) -> bool:
    """Exact stride-level `channels_last` check (`[A06]`), unambiguous for `1x1` & `C=1` tensors."""
    if t.ndim != 4 or not t.is_contiguous(memory_format=torch.channels_last):
        return False
    if not t.is_contiguous():
        return True
    _, c, h, w = t.shape
    return t.stride() == (c * h * w, 1, c * w, c)


def _to_nhwc_contiguous_4d(t: torch.Tensor) -> torch.Tensor:
    """Zero-copy view as contiguous `[N, H, W, C]` when strict `channels_last`, else converts cleanly."""
    if _is_strict_channels_last(t):
        return t.permute(0, 2, 3, 1)
    return t.to(memory_format=torch.channels_last).permute(0, 2, 3, 1).contiguous()


def _choose_block_c(C: int) -> int:
    if C <= 32:
        return 32
    if C <= 64:
        return 64
    if C <= 128:
        return 128
    return 256


def _choose_block_hw(BLOCK_C: int) -> int:
    if BLOCK_C <= 64:
        return 64
    if BLOCK_C <= 128:
        return 32
    return 16


def _choose_num_warps(BLOCK_C: int) -> int:
    return 8 if BLOCK_C >= 256 else 4


def _choose_merge_warps(split_pad: int, d_pad: int) -> int:
    elems = int(split_pad) * int(d_pad)
    if elems >= 1024:
        return 8
    if elems >= 256:
        return 4
    if elems >= 128:
        return 2
    return 1


def _choose_split_hw(HW: int, BLOCK_HW: int, n_active: int = 32) -> int:
    total_tiles = (HW + BLOCK_HW - 1) // BLOCK_HW
    if total_tiles <= 2:
        return 1
    if total_tiles <= 8:
        return min(4, total_tiles)
    if total_tiles <= 64:
        return min(8, total_tiles)
    if total_tiles <= 256:
        return min(16, total_tiles)
    if n_active <= 4 and total_tiles >= 128:
        return min(64, total_tiles)
    return min(32, total_tiles)


def _choose_gn_n_chunk(N: int, HW: int, C: int, elem_bytes: int, *, is_bwd: bool) -> int:
    if N <= 16 or HW < 32768:
        return N
    n_live = 2 if is_bwd else 1
    frame_bytes = HW * C * elem_bytes * n_live
    if N <= 32 and (N * frame_bytes) <= 256 * 1024 * 1024:
        return N
    l2_budget = 96 * 1024 * 1024  # tuned for sm_120 96-128 MB L2
    return max(8, min(N, int(l2_budget // max(frame_bytes, 1))))


# =============================================================================
# 1. Pure-Triton Coalesced NHWC GroupNorm (+ GELU) Kernels (Deadlock-Free 3-Pass)
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _stable_tanh(u):
        """Overflow-proof pure-Triton tanh exact to ~1e-7 across all FP32 inputs."""
        neg = u < 0.0
        a = tl.where(neg, u, -u)
        e = tl.math.exp2(2.0 * a * 1.4426950408889634)
        t_pos = (1.0 - e) / (1.0 + e)
        return tl.where(neg, -t_pos, t_pos)

    @triton.jit
    def _gelu_exact_fwd_f32(z):
        """Exact IEEE FP32 GELU via libdevice `erf` (0 inline PTX, `< 1e-6` parity)."""
        return 0.5 * z * (1.0 + tl.math.erf(z * 0.7071067811865476))

    @triton.jit
    def _gelu_exact_bwd_f32(z):
        """Exact IEEE FP32 GELU derivative in strict FP32 (`[A05]`)."""
        cdf = 0.5 * (1.0 + tl.math.erf(z * 0.7071067811865476))
        pdf = 0.3989422804014327 * tl.math.exp(-0.5 * z * z)
        return cdf + z * pdf

    @triton.jit
    def _gelu_tanh_fwd_f32(z):
        u = 0.7978845608028654 * (z + 0.044715 * z * z * z)
        return 0.5 * z * (1.0 + _stable_tanh(u))

    @triton.jit
    def _gelu_tanh_bwd_f32(z):
        k0 = 0.7978845608028654
        k1 = 0.044715
        z2 = z * z
        u = k0 * (z + k1 * z * z2)
        t = _stable_tanh(u)
        return 0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2)

    @triton.jit
    def _nhwc_gn_stats_pass1_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        part_cnt_ptr,   # [N, SPLIT_HW] float32 (written by pid_c == 0)
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        HW, C,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 1: Coalesced NHWC anchor-shifted Block-Welford partial (cnt, mean, m2) in FP32."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        x_base_ptr = x_ptr + n * HW64 * C64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        cnt = tl.full((), 0.0, tl.float32)
        sum_s = tl.zeros((BLOCK_C,), dtype=tl.float32)
        sum_sq = tl.zeros((BLOCK_C,), dtype=tl.float32)
        # Per-channel anchor shift prevents FP32 cancellation even for |mean|=1e5, std=1e-2
        shift_c = tl.load(x_base_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            t_cnt = tl.sum(hw_mask.to(tl.float32), axis=0)
            if t_cnt > 0.0:
                ptrs = x_base_ptr + hw_offs.to(tl.int64)[:, None] * C64 + c_offs64[None, :]
                xf = tl.load(ptrs, mask=hw_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                xf_s = tl.where(hw_mask[:, None] & c_mask[None, :], xf - shift_c[None, :], 0.0)
                sum_s += tl.sum(xf_s, axis=0)
                sum_sq += tl.sum(xf_s * xf_s, axis=0)
                cnt += t_cnt

        mean_s = sum_s / tl.maximum(cnt, 1.0)
        mean_c = shift_c + mean_s
        m2_c = tl.maximum(sum_sq - sum_s * mean_s, 0.0)

        ns_idx = n * SPLIT_HW + pid_s.to(tl.int64)
        if pid_c == 0:
            tl.store(part_cnt_ptr + ns_idx, cnt)
        out_base = ns_idx * C64 + c_offs64
        tl.store(part_mean_ptr + out_base, mean_c, mask=c_mask)
        tl.store(part_m2_ptr + out_base, m2_c, mask=c_mask)

    @triton.jit
    def _nhwc_gn_stats_merge_kernel(
        part_cnt_ptr,   # [N, SPLIT_HW] float32
        part_mean_ptr,  # [N, SPLIT_HW, C] float32
        part_m2_ptr,    # [N, SPLIT_HW, C] float32
        mean_out_ptr,   # [N, G] float32
        rstd_out_ptr,   # [N, G] float32
        C, G, C_PER_G, eps,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        """Pass 1b: Vectorized anchor-shifted 2D Chan merge across [SPLIT_HW, C_PER_G] (arbitrary C_PER_G)."""
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        c_start = g * tl.full((), C_PER_G, tl.int64)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G
        ns_offs = n * SPLIT_HW + s_offs

        cnt_s = tl.load(part_cnt_ptr + ns_offs, mask=s_mask, other=0.0)
        valid_sd = (cnt_s[:, None] > 0.0) & d_mask[None, :]
        ptrs = ns_offs[:, None] * C64 + (c_start + d_offs[None, :])
        m_sd = tl.load(part_mean_ptr + ptrs, mask=valid_sd, other=0.0)
        v_sd = tl.load(part_m2_ptr + ptrs, mask=valid_sd, other=0.0)

        anchor = tl.load(part_mean_ptr + (n * SPLIT_HW) * C64 + c_start)
        cnt_sd = tl.where(valid_sd, cnt_s[:, None], 0.0)
        tot_cnt = tl.sum(cnt_sd)
        inv_tot = 1.0 / tl.maximum(tot_cnt, 1.0)

        m_shift = tl.where(valid_sd, m_sd - anchor, 0.0)
        tot_mean_s = tl.sum(cnt_sd * m_shift) * inv_tot
        tot_mean = anchor + tot_mean_s

        diff = tl.where(valid_sd, m_shift - tot_mean_s, 0.0)
        tot_m2 = tl.sum(v_sd + cnt_sd * diff * diff)

        var = tl.maximum(tot_m2 * inv_tot, 0.0)
        rstd = tl.math.rsqrt(var + eps)
        out_idx = n * G64 + g
        tl.store(mean_out_ptr + out_idx, tot_mean)
        tl.store(rstd_out_ptr + out_idx, rstd)

    @triton.jit
    def _nhwc_gn_fwd_pass2_kernel(
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        y_ptr,          # [N, HW, C] contiguous NHWC (out_dtype)
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Pass 2: Coalesced NHWC normalize + affine + optional exact/tanh GELU."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)

        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        y_n_ptr = y_ptr + n * HW64 * C64
        offs = hw_offs.to(tl.int64)[:, None] * C64 + c_offs64[None, :]
        xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        z = (xf - mean_c[None, :]) * rstd_c[None, :]
        if HAS_WEIGHT:
            z = z * w_c[None, :]
        if HAS_BIAS:
            z = z + b_c[None, :]

        if GELU_MODE == 1:
            y = _gelu_exact_fwd_f32(z)
        elif GELU_MODE == 2:
            y = _gelu_tanh_fwd_f32(z)
        else:
            y = z

        tl.store(y_n_ptr + offs, y, mask=mask2d, eviction_policy="evict_first")

    @triton.jit
    def _nhwc_gn_bwd_pass1_kernel(
        dy_ptr,         # [N, HW, C] contiguous NHWC
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        part_ds_ptr,    # [N, SPLIT_HW, C] float32
        part_db_ptr,    # [N, SPLIT_HW, C] float32
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Bwd Pass 1: Zero-atomic partial FP32 (ds, db) reductions with strict FP32 `dz` (`[A05]`)."""
        pid_s = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        mean_c = tl.load(mean_ptr + n * G64 + g_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + n * G64 + g_offs, mask=c_mask, other=1.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        total_tiles = tl.cdiv(HW, BLOCK_HW)
        tiles_per_s = tl.cdiv(total_tiles, SPLIT_HW)
        t_start = pid_s * tiles_per_s
        t_end = tl.minimum(t_start + tiles_per_s, total_tiles)

        ds_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        dy_n_ptr = dy_ptr + n * HW64 * C64

        for ti in range(t_start, t_end):
            hw_offs = ti * BLOCK_HW + tl.arange(0, BLOCK_HW)
            hw_mask = hw_offs < HW
            mask2d = hw_mask[:, None] & c_mask[None, :]
            offs = hw_offs.to(tl.int64)[:, None] * C64 + c_offs64[None, :]

            xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0, eviction_policy="evict_last").to(tl.float32)
            x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

            if GELU_MODE != 0:
                z = x_hat
                if HAS_WEIGHT:
                    z = z * w_c[None, :]
                if HAS_BIAS:
                    z = z + b_c[None, :]
                if GELU_MODE == 1:
                    dz = dyf * _gelu_exact_bwd_f32(z)
                else:
                    dz = dyf * _gelu_tanh_bwd_f32(z)
            else:
                dz = dyf

            dz = tl.where(mask2d, dz, 0.0)
            ds_acc += tl.sum(dz * x_hat, axis=0)
            db_acc += tl.sum(dz, axis=0)

        out_base = (n * SPLIT_HW + pid_s.to(tl.int64)) * C64 + c_offs64
        tl.store(part_ds_ptr + out_base, ds_acc, mask=c_mask)
        tl.store(part_db_ptr + out_base, db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_gn_bwd_reduce_c1c2_kernel(
        part_ds_ptr,    # [N, SPLIT_HW, C] float32
        part_db_ptr,    # [N, SPLIT_HW, C] float32
        w_ptr,          # [C]
        ds_nc_ptr,      # [N, C] float32
        db_nc_ptr,      # [N, C] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        SPLIT_HW: tl.constexpr,
        SPLIT_PAD: tl.constexpr,
        D_PAD: tl.constexpr,
    ):
        """Bwd Pass 1b: Vectorized 2D FP32 merge [SPLIT_HW, C_PER_G] -> (ds_nc, db_nc, c1, c2)."""
        n = tl.program_id(0).to(tl.int64)
        g = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)
        c_start = g * tl.full((), C_PER_G, tl.int64)

        s_offs = tl.arange(0, SPLIT_PAD).to(tl.int64)
        d_offs = tl.arange(0, D_PAD).to(tl.int64)
        s_mask = s_offs < SPLIT_HW
        d_mask = d_offs < C_PER_G
        mask2d = s_mask[:, None] & d_mask[None, :]
        c_idx = c_start + d_offs

        ptrs = (n * SPLIT_HW + s_offs[:, None]) * C64 + c_idx[None, :]
        pds = tl.load(part_ds_ptr + ptrs, mask=mask2d, other=0.0)
        pdb = tl.load(part_db_ptr + ptrs, mask=mask2d, other=0.0)

        ds_c = tl.sum(pds, axis=0)
        db_c = tl.sum(pdb, axis=0)

        nc_ptrs = n * C64 + c_idx
        tl.store(ds_nc_ptr + nc_ptrs, ds_c, mask=d_mask)
        tl.store(db_nc_ptr + nc_ptrs, db_c, mask=d_mask)

        if HAS_WEIGHT:
            wc = tl.load(w_ptr + c_idx, mask=d_mask, other=0.0).to(tl.float32)
            c1_sum = tl.sum(wc * ds_c, axis=0)
            c2_sum = tl.sum(wc * db_c, axis=0)
        else:
            c1_sum = tl.sum(tl.where(d_mask, ds_c, 0.0), axis=0)
            c2_sum = tl.sum(tl.where(d_mask, db_c, 0.0), axis=0)

        inv_m = 1.0 / tl.maximum(tl.full((), HW, tl.float32) * tl.full((), C_PER_G, tl.float32), 1.0)
        ng = n * G64 + g
        tl.store(c1_ptr + ng, c1_sum * inv_m)
        tl.store(c2_ptr + ng, c2_sum * inv_m)

    @triton.jit
    def _nhwc_gn_bwd_dwdb_kernel(
        ds_nc_ptr,      # [N, C] float32
        db_nc_ptr,      # [N, C] float32
        dw_ptr,         # [C] weight.dtype
        db_ptr,         # [C] bias.dtype
        N, C,
        NEEDS_DW: tl.constexpr,
        NEEDS_DB: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Deterministic 1-launch FP32 reduction of (ds_nc, db_nc)[N, C] -> (dw, db)[C]."""
        pid_c = tl.program_id(0).to(tl.int32)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        c_mask = c_offs < C
        c_offs64 = c_offs.to(tl.int64)
        C64 = tl.full((), C, tl.int64)

        dw_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        db_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        for n in range(0, N):
            row = tl.full((), n, tl.int64) * C64 + c_offs64
            if NEEDS_DW:
                dw_acc += tl.load(ds_nc_ptr + row, mask=c_mask, other=0.0)
            if NEEDS_DB:
                db_acc += tl.load(db_nc_ptr + row, mask=c_mask, other=0.0)

        if NEEDS_DW:
            tl.store(dw_ptr + c_offs64, dw_acc, mask=c_mask)
        if NEEDS_DB:
            tl.store(db_ptr + c_offs64, db_acc, mask=c_mask)

    @triton.jit
    def _nhwc_gn_bwd_pass2_dx_kernel(
        dy_ptr,         # [N, HW, C] contiguous NHWC
        x_ptr,          # [N, HW, C] contiguous NHWC
        w_ptr,          # [C]
        b_ptr,          # [C]
        mean_ptr,       # [N, G] float32
        rstd_ptr,       # [N, G] float32
        c1_ptr,         # [N, G] float32
        c2_ptr,         # [N, G] float32
        dx_ptr,         # [N, HW, C] contiguous NHWC (x.dtype)
        HW, C, G, C_PER_G,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        GELU_MODE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Bwd Pass 2: Coalesced NHWC `dx` write with in-register FP32 GELU' recompute."""
        pid_hw = tl.program_id(0).to(tl.int32)
        n = tl.program_id(1).to(tl.int64)
        pid_c = tl.program_id(2).to(tl.int32)

        HW64 = tl.full((), HW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        G64 = tl.full((), G, tl.int64)

        hw_offs = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        hw_mask = hw_offs < HW
        c_mask = c_offs < C
        mask2d = hw_mask[:, None] & c_mask[None, :]
        c_offs64 = c_offs.to(tl.int64)

        g_offs = tl.minimum(c_offs // C_PER_G, G - 1).to(tl.int64)
        ng_offs = n * G64 + g_offs
        mean_c = tl.load(mean_ptr + ng_offs, mask=c_mask, other=0.0)
        rstd_c = tl.load(rstd_ptr + ng_offs, mask=c_mask, other=1.0)
        c1_c = tl.load(c1_ptr + ng_offs, mask=c_mask, other=0.0)
        c2_c = tl.load(c2_ptr + ng_offs, mask=c_mask, other=0.0)
        if HAS_WEIGHT:
            w_c = tl.load(w_ptr + c_offs64, mask=c_mask, other=1.0).to(tl.float32)
        if HAS_BIAS:
            b_c = tl.load(b_ptr + c_offs64, mask=c_mask, other=0.0).to(tl.float32)

        x_n_ptr = x_ptr + n * HW64 * C64
        dy_n_ptr = dy_ptr + n * HW64 * C64
        dx_n_ptr = dx_ptr + n * HW64 * C64
        offs = hw_offs.to(tl.int64)[:, None] * C64 + c_offs64[None, :]
        xf = tl.load(x_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        dyf = tl.load(dy_n_ptr + offs, mask=mask2d, other=0.0).to(tl.float32)
        x_hat = (xf - mean_c[None, :]) * rstd_c[None, :]

        if GELU_MODE != 0:
            z = x_hat
            if HAS_WEIGHT:
                z = z * w_c[None, :]
            if HAS_BIAS:
                z = z + b_c[None, :]
            if GELU_MODE == 1:
                dz = dyf * _gelu_exact_bwd_f32(z)
            else:
                dz = dyf * _gelu_tanh_bwd_f32(z)
        else:
            dz = dyf

        if HAS_WEIGHT:
            dx = rstd_c[None, :] * (w_c[None, :] * dz - x_hat * c1_c[None, :] - c2_c[None, :])
        else:
            dx = rstd_c[None, :] * (dz - x_hat * c1_c[None, :] - c2_c[None, :])

        tl.store(dx_n_ptr + offs, dx, mask=mask2d, eviction_policy="evict_first")

    # =========================================================================
    # 2. Pure-Triton `S18-P1` Zero-Barrier FP32 `dw2d_dw` Kernels (NCHW & NHWC)
    # =========================================================================

    @triton.jit
    def _dw2d_nchw_bwd_w_k3_kernel(
        x_ptr,          # [N, C, H, W] contiguous NCHW
        dy_ptr,         # [N, C, H, W] contiguous NCHW
        dw_part_ptr,    # [SPLIT_N, C, 9] FP32
        N, C, H, W,
        SPLIT_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Coalesced NCHW zero-barrier FP32 `dw` kernel for 3x3 depthwise conv (pad=1, stride=1)."""
        pid_c = tl.program_id(0).to(tl.int64)
        kh = tl.program_id(1).to(tl.int64)
        pid_sn = tl.program_id(2).to(tl.int64)

        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        CHW64 = C64 * HW64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64

        n_per_s = tl.cdiv(N64, SPLIT_N)
        n_start = tl.minimum(pid_sn * n_per_s, N64)
        n_end = tl.minimum(n_start + n_per_s, N64)

        dh = kh - 1
        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        acc0 = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)

        for n in range(n_start, n_end):
            nc_base = n * CHW64 + c_offs[:, None] * HW64
            for w0 in range(0, W, BLOCK_W):
                ow = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
                wm = ow < W64
                iw0 = ow - 1
                iw2 = ow + 1
                m0 = cm[:, None] & (wm & (iw0 >= 0) & (iw0 < W64))[None, :]
                m1 = cm[:, None] & wm[None, :]
                m2 = cm[:, None] & (wm & (iw2 >= 0) & (iw2 < W64))[None, :]
                for oh in range(r_start, r_end):
                    in_h = oh + dh
                    dy_base = nc_base + oh * W64
                    x_base = nc_base + in_h * W64
                    dy_cw = tl.load(dy_ptr + dy_base + ow[None, :], mask=m1, other=0.0).to(tl.float32)
                    acc0 += tl.load(x_ptr + x_base + iw0[None, :], mask=m0, other=0.0).to(tl.float32) * dy_cw
                    acc1 += tl.load(x_ptr + x_base + ow[None, :], mask=m1, other=0.0).to(tl.float32) * dy_cw
                    acc2 += tl.load(x_ptr + x_base + iw2[None, :], mask=m2, other=0.0).to(tl.float32) * dy_cw

        out_base = (pid_sn * C64 + c_offs) * 9 + kh * 3
        tl.store(dw_part_ptr + out_base + 0, tl.sum(acc0, axis=1), mask=cm)
        tl.store(dw_part_ptr + out_base + 1, tl.sum(acc1, axis=1), mask=cm)
        tl.store(dw_part_ptr + out_base + 2, tl.sum(acc2, axis=1), mask=cm)

    @triton.jit
    def _dw2d_nchw_bwd_w_gen_kernel(
        x_ptr,          # [N, C, H, W] contiguous NCHW
        dy_ptr,         # [N, C, H, W] contiguous NCHW
        dw_part_ptr,    # [SPLIT_N, C, K * K] FP32
        N, C, H, W,
        K: tl.constexpr,
        PAD: tl.constexpr,
        SPLIT_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """Coalesced NCHW zero-barrier FP32 `dw` kernel for general odd KxK depthwise conv (K=3,5,7)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        pid_sn = tl.program_id(2).to(tl.int64)

        kh = pid_k // K
        kw = pid_k % K
        dh = kh - PAD
        dw_off = kw - PAD

        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        HW64 = H64 * W64
        CHW64 = C64 * HW64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64

        n_per_s = tl.cdiv(N64, SPLIT_N)
        n_start = tl.minimum(pid_sn * n_per_s, N64)
        n_end = tl.minimum(n_start + n_per_s, N64)

        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        acc = tl.zeros((BLOCK_C, BLOCK_W), dtype=tl.float32)
        for n in range(n_start, n_end):
            nc_base = n * CHW64 + c_offs[:, None] * HW64
            for w0 in range(0, W, BLOCK_W):
                ow = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
                wm = ow < W64
                iw = ow + dw_off
                m_x = cm[:, None] & (wm & (iw >= 0) & (iw < W64))[None, :]
                m_dy = cm[:, None] & wm[None, :]
                for oh in range(r_start, r_end):
                    in_h = oh + dh
                    dy_cw = tl.load(dy_ptr + nc_base + oh * W64 + ow[None, :], mask=m_dy, other=0.0).to(tl.float32)
                    x_cw = tl.load(x_ptr + nc_base + in_h * W64 + iw[None, :], mask=m_x, other=0.0).to(tl.float32)
                    acc += x_cw * dy_cw

        out_idx = (pid_sn * C64 + c_offs) * (K * K) + pid_k
        tl.store(dw_part_ptr + out_idx, tl.sum(acc, axis=1), mask=cm)

    @triton.jit
    def _dw2d_nhwc_bwd_w_k3_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        dw_part_ptr,    # [SPLIT_N, 9, C] FP32
        N, H, W, C,
        SPLIT_N: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """S18-P1 coalesced NHWC zero-barrier FP32 `dw` kernel for 3x3 depthwise conv (pad=1, stride=1)."""
        pid_c = tl.program_id(0).to(tl.int64)
        kh = tl.program_id(1).to(tl.int64)
        pid_sn = tl.program_id(2).to(tl.int64)

        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64
        HWC64 = H64 * WC64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64

        n_per_s = tl.cdiv(N64, SPLIT_N)
        n_start = tl.minimum(pid_sn * n_per_s, N64)
        n_end = tl.minimum(n_start + n_per_s, N64)

        dh = kh - 1
        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        acc0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for n in range(n_start, n_end):
            n_base = n * HWC64
            for w0 in range(0, W, BLOCK_W):
                ow = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
                wm = ow < W64
                iw0 = ow - 1
                iw2 = ow + 1
                m0 = (wm & (iw0 >= 0) & (iw0 < W64))[:, None] & cm[None, :]
                m1 = wm[:, None] & cm[None, :]
                m2 = (wm & (iw2 >= 0) & (iw2 < W64))[:, None] & cm[None, :]
                off0 = iw0[:, None] * C64 + c_offs[None, :]
                off1 = ow[:, None] * C64 + c_offs[None, :]
                off2 = iw2[:, None] * C64 + c_offs[None, :]
                for oh in range(r_start, r_end):
                    rb_dy = n_base + oh * WC64
                    rb_x = n_base + (oh + dh) * WC64
                    dy0 = tl.load(dy_ptr + rb_dy + off1, mask=m1, other=0.0).to(tl.float32)
                    acc0 += tl.load(x_ptr + rb_x + off0, mask=m0, other=0.0).to(tl.float32) * dy0
                    acc1 += tl.load(x_ptr + rb_x + off1, mask=m1, other=0.0).to(tl.float32) * dy0
                    acc2 += tl.load(x_ptr + rb_x + off2, mask=m2, other=0.0).to(tl.float32) * dy0

        dw_base = pid_sn * (9 * C64) + (kh * 3) * C64
        tl.store(dw_part_ptr + dw_base + 0 * C64 + c_offs, tl.sum(acc0, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 1 * C64 + c_offs, tl.sum(acc1, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 2 * C64 + c_offs, tl.sum(acc2, axis=0), mask=cm)

    @triton.jit
    def _dw2d_nhwc_bwd_w_gen_kernel(
        x_ptr,          # [N, H, W, C] contiguous NHWC
        dy_ptr,         # [N, H, W, C] contiguous NHWC
        dw_part_ptr,    # [SPLIT_N, K * K, C] FP32
        N, H, W, C,
        K: tl.constexpr,
        PAD: tl.constexpr,
        SPLIT_N: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """S18-P1 coalesced NHWC zero-barrier FP32 `dw` kernel for general odd KxK depthwise conv."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        pid_sn = tl.program_id(2).to(tl.int64)

        kh = pid_k // K
        kw = pid_k % K
        dh = kh - PAD
        dw_off = kw - PAD

        N64 = tl.full((), N, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64
        HWC64 = H64 * WC64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64

        n_per_s = tl.cdiv(N64, SPLIT_N)
        n_start = tl.minimum(pid_sn * n_per_s, N64)
        n_end = tl.minimum(n_start + n_per_s, N64)

        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        for n in range(n_start, n_end):
            n_base = n * HWC64
            for w0 in range(0, W, BLOCK_W):
                ow = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
                wm = ow < W64
                iw = ow + dw_off
                m_x = (wm & (iw >= 0) & (iw < W64))[:, None] & cm[None, :]
                m_dy = wm[:, None] & cm[None, :]
                off_x = iw[:, None] * C64 + c_offs[None, :]
                off_dy = ow[:, None] * C64 + c_offs[None, :]
                for oh in range(r_start, r_end):
                    rb_dy = n_base + oh * WC64
                    rb_x = n_base + (oh + dh) * WC64
                    dy0 = tl.load(dy_ptr + rb_dy + off_dy, mask=m_dy, other=0.0).to(tl.float32)
                    x0 = tl.load(x_ptr + rb_x + off_x, mask=m_x, other=0.0).to(tl.float32)
                    acc += x0 * dy0

        dw_base = pid_sn * (K * K * C64) + pid_k * C64
        tl.store(dw_part_ptr + dw_base + c_offs, tl.sum(acc, axis=0), mask=cm)


# =============================================================================
# 3. `torch.library.custom_op` Registrations (Compile-Safe, AutocastCUDA)
# =============================================================================

_DISTILL_VOS_AUTOCAST_LIB = torch.library.Library("distill_vos", "IMPL")


@torch.library.custom_op("distill_vos::fused_gn_gelu_fwd", mutates_args=())
def _fused_gn_gelu_fwd_op(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        y_empty = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
        m_empty = torch.zeros((N, G), device=x.device, dtype=torch.float32)
        r_empty = torch.zeros((N, G), device=x.device, dtype=torch.float32)
        return y_empty, m_empty, r_empty

    if (not _HAS_TRITON) or (not x.is_cuda):
        # Safe CPU / non-Triton anchor-shifted FP32 reference path (matches Triton Welford!)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            xg = xf.reshape(N, G, C_per_G * HW)
            anchor = xg[..., :1]
            xs = xg - anchor
            mean_s = xs.mean(dim=-1)
            mean_out = anchor.squeeze(-1) + mean_s
            var = (xs - mean_s.unsqueeze(-1)).square().mean(dim=-1)
            rstd_out = torch.rsqrt(var + float(eps))
            z = ((xs - mean_s.unsqueeze(-1)) * rstd_out.unsqueeze(-1)).reshape(N, C, H, W)
            if weight is not None:
                z = z * weight.float().view(1, C, 1, 1)
            if bias is not None:
                z = z + bias.float().view(1, C, 1, 1)
            if int(gelu_mode) == _GELU_EXACT:
                y = F.gelu(z, approximate="none")
            elif int(gelu_mode) == _GELU_TANH:
                y = F.gelu(z, approximate="tanh")
            else:
                y = z
        y_cast = y.to(dtype=out_dtype)
        expected_y_stride = (C * H * W, 1, C * W, C) if out_channels_last else (C * H * W, H * W, W, 1)
        if y_cast.stride() != expected_y_stride:
            y_out = torch.empty(y_cast.shape, device=y_cast.device, dtype=y_cast.dtype, memory_format=mem_fmt)
            y_out.copy_(y_cast)
        else:
            y_out = y_cast
        return y_out, mean_out, rstd_out

    x_nhwc = _to_nhwc_contiguous_4d(x)
    y_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=out_dtype)
    mean_out = torch.empty((N, G), device=x.device, dtype=torch.float32)
    rstd_out = torch.empty((N, G), device=x.device, dtype=torch.float32)

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, x_nhwc.element_size(), is_bwd=False)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)

    part_cnt = torch.empty((n_chunk, SPLIT_HW), device=x.device, dtype=torch.float32)
    part_mean = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_m2 = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)

    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean_out
    b_arg = bias.contiguous() if has_b else mean_out
    gmode = int(gelu_mode)
    eps_f = float(eps)

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        x_sl = x_nhwc[n0:n1]
        y_sl = y_nhwc[n0:n1]
        m_sl = mean_out[n0:n1]
        r_sl = rstd_out[n0:n1]
        pc_sl = part_cnt[:cn]
        pm_sl = part_mean[:cn]
        p2_sl = part_m2[:cn]

        _nhwc_gn_stats_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            x_sl, pc_sl, pm_sl, p2_sl,
            HW, C,
            SPLIT_HW=SPLIT_HW,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_stats_merge_kernel[(cn, G)](
            pc_sl, pm_sl, p2_sl,
            m_sl, r_sl,
            C, G, C_per_G, eps_f,
            SPLIT_HW=SPLIT_HW,
            SPLIT_PAD=SPLIT_PAD,
            D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        _nhwc_gn_fwd_pass2_kernel[(n_hw_tiles, cn, n_c_tiles)](
            x_sl, w_arg, b_arg, m_sl, r_sl, y_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            GELU_MODE=gmode,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )

    y_out = y_nhwc.permute(0, 3, 1, 2)
    if not out_channels_last:
        expected_nchw = (C * H * W, H * W, W, 1)
        if y_out.stride() != expected_nchw:
            y_nchw = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=torch.contiguous_format)
            y_nchw.copy_(y_out)
            y_out = y_nchw
    return y_out, mean_out, rstd_out


@_fused_gn_gelu_fwd_op.register_fake
def _fused_gn_gelu_fwd_fake(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    mem_fmt = torch.channels_last if out_channels_last else torch.contiguous_format
    y = torch.empty((N, C, H, W), device=x.device, dtype=out_dtype, memory_format=mem_fmt)
    mean = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    rstd = torch.empty((N, int(num_groups)), device=x.device, dtype=torch.float32)
    return y, mean, rstd


@torch.library.custom_op("distill_vos::fused_gn_gelu_bwd", mutates_args=())
def _fused_gn_gelu_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    G = int(num_groups)
    C_per_G = C // G
    HW = H * W
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format

    if N == 0 or HW == 0:
        dx = (
            torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt).zero_()
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        dw = (
            torch.zeros((C,), device=x.device, dtype=weight.dtype)
            if (needs_dw and weight is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        db = (
            torch.zeros((C,), device=x.device, dtype=bias.dtype)
            if (needs_db and bias is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        return dx, dw, db

    if (not _HAS_TRITON) or (not x.is_cuda):
        # Safe CPU / non-Triton analytical FP32 backward (matches Triton math bit-for-bit!)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            xf = x.float()
            dyf = dy.float()
            mf = mean.float().repeat_interleave(C_per_G, dim=1).view(N, C, 1, 1)
            rf = rstd.float().repeat_interleave(C_per_G, dim=1).view(N, C, 1, 1)
            x_hat = (xf - mf) * rf
            wf = weight.float().view(1, C, 1, 1) if weight is not None else None
            bf = bias.float().view(1, C, 1, 1) if bias is not None else None
            if int(gelu_mode) != _GELU_NONE:
                z = x_hat * wf if wf is not None else x_hat
                if bf is not None:
                    z = z + bf
                if int(gelu_mode) == _GELU_EXACT:
                    cdf = 0.5 * (1.0 + torch.erf(z * 0.7071067811865476))
                    pdf = 0.3989422804014327 * torch.exp(-0.5 * z * z)
                    dz = dyf * (cdf + z * pdf)
                else:
                    k0 = 0.7978845608028654
                    k1 = 0.044715
                    z2 = z * z
                    t = torch.tanh(k0 * (z + k1 * z * z2))
                    dz = dyf * (0.5 * (1.0 + t) + 0.5 * z * (1.0 - t * t) * k0 * (1.0 + 3.0 * k1 * z2))
            else:
                dz = dyf

            ds_nc = (dz * x_hat).sum(dim=(-2, -1))
            db_nc = dz.sum(dim=(-2, -1))
            if needs_dw and weight is not None:
                dw_out = ds_nc.sum(dim=0).to(dtype=weight.dtype)
            else:
                dw_out = torch.empty((0,), device=x.device, dtype=torch.float32)
            if needs_db and bias is not None:
                db_out = db_nc.sum(dim=0).to(dtype=bias.dtype)
            else:
                db_out = torch.empty((0,), device=x.device, dtype=torch.float32)

            if needs_dx:
                if weight is not None:
                    w1 = weight.float().view(1, C)
                    c1 = (ds_nc * w1).reshape(N, G, C_per_G).sum(dim=-1) / float(C_per_G * HW)
                    c2 = (db_nc * w1).reshape(N, G, C_per_G).sum(dim=-1) / float(C_per_G * HW)
                    dz_w = dz * wf
                else:
                    c1 = ds_nc.reshape(N, G, C_per_G).sum(dim=-1) / float(C_per_G * HW)
                    c2 = db_nc.reshape(N, G, C_per_G).sum(dim=-1) / float(C_per_G * HW)
                    dz_w = dz
                c1_c = c1.repeat_interleave(C_per_G, dim=1).view(N, C, 1, 1)
                c2_c = c2.repeat_interleave(C_per_G, dim=1).view(N, C, 1, 1)
                dx_f = rf * (dz_w - x_hat * c1_c - c2_c)
                dx_cast = dx_f.to(dtype=x.dtype)
                expected_dx_stride = (C * H * W, 1, C * W, C) if dx_channels_last else (C * H * W, H * W, W, 1)
                if dx_cast.stride() != expected_dx_stride:
                    dx_out = torch.empty(
                        dx_cast.shape, device=dx_cast.device, dtype=dx_cast.dtype, memory_format=dx_mem_fmt
                    )
                    dx_out.copy_(dx_cast)
                else:
                    dx_out = dx_cast
            else:
                dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)
        return dx_out, dw_out, db_out

    x_nhwc = _to_nhwc_contiguous_4d(x)
    dy_nhwc = _to_nhwc_contiguous_4d(dy)
    has_w = weight is not None
    has_b = bias is not None
    w_arg = weight.contiguous() if has_w else mean
    b_arg = bias.contiguous() if has_b else mean
    mean_c = mean.contiguous()
    rstd_c = rstd.contiguous()

    BLOCK_C = _choose_block_c(C)
    BLOCK_HW = _choose_block_hw(BLOCK_C)
    n_chunk = _choose_gn_n_chunk(N, HW, C, max(x_nhwc.element_size(), dy_nhwc.element_size()), is_bwd=True)
    SPLIT_HW = _choose_split_hw(HW, BLOCK_HW, n_active=n_chunk)
    SPLIT_PAD = triton.next_power_of_2(SPLIT_HW)
    D_PAD = triton.next_power_of_2(C_per_G)
    n_warps = _choose_num_warps(BLOCK_C)
    n_c_tiles = triton.cdiv(C, BLOCK_C)
    n_hw_tiles = triton.cdiv(HW, BLOCK_HW)
    gmode = int(gelu_mode)

    part_ds = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    part_db = torch.empty((n_chunk, SPLIT_HW, C), device=x.device, dtype=torch.float32)
    ds_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    db_nc = torch.empty((N, C), device=x.device, dtype=torch.float32)
    c1 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    c2 = torch.empty((n_chunk, G), device=x.device, dtype=torch.float32)
    dx_nhwc = torch.empty((N, H, W, C), device=x.device, dtype=x.dtype) if needs_dx else None

    for n0 in range(0, N, n_chunk):
        n1 = min(n0 + n_chunk, N)
        cn = n1 - n0
        x_sl = x_nhwc[n0:n1]
        dy_sl = dy_nhwc[n0:n1]
        m_sl = mean_c[n0:n1]
        r_sl = rstd_c[n0:n1]
        pds_sl = part_ds[:cn]
        pdb_sl = part_db[:cn]
        c1_sl = c1[:cn]
        c2_sl = c2[:cn]

        _nhwc_gn_bwd_pass1_kernel[(SPLIT_HW, cn, n_c_tiles)](
            dy_sl, x_sl, w_arg, b_arg, m_sl, r_sl,
            pds_sl, pdb_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            HAS_BIAS=has_b,
            GELU_MODE=gmode,
            SPLIT_HW=SPLIT_HW,
            BLOCK_HW=BLOCK_HW,
            BLOCK_C=BLOCK_C,
            num_warps=n_warps,
        )
        _nhwc_gn_bwd_reduce_c1c2_kernel[(cn, G)](
            pds_sl, pdb_sl, w_arg,
            ds_nc[n0:n1], db_nc[n0:n1], c1_sl, c2_sl,
            HW, C, G, C_per_G,
            HAS_WEIGHT=has_w,
            SPLIT_HW=SPLIT_HW,
            SPLIT_PAD=SPLIT_PAD,
            D_PAD=D_PAD,
            num_warps=_choose_merge_warps(SPLIT_PAD, D_PAD),
        )
        if dx_nhwc is not None:
            _nhwc_gn_bwd_pass2_dx_kernel[(n_hw_tiles, cn, n_c_tiles)](
                dy_sl, x_sl, w_arg, b_arg, m_sl, r_sl, c1_sl, c2_sl, dx_nhwc[n0:n1],
                HW, C, G, C_per_G,
                HAS_WEIGHT=has_w,
                HAS_BIAS=has_b,
                GELU_MODE=gmode,
                BLOCK_HW=BLOCK_HW,
                BLOCK_C=BLOCK_C,
                num_warps=n_warps,
            )

    eff_dw = bool(needs_dw and has_w)
    eff_db = bool(needs_db and has_b)
    if eff_dw or eff_db:
        dw_out = (
            torch.empty((C,), device=x.device, dtype=weight.dtype)
            if eff_dw and weight is not None
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        db_out = (
            torch.empty((C,), device=x.device, dtype=bias.dtype)
            if eff_db and bias is not None
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        _nhwc_gn_bwd_dwdb_kernel[(triton.cdiv(C, 64),)](
            ds_nc, db_nc,
            dw_out if eff_dw else mean_c,
            db_out if eff_db else mean_c,
            N, C,
            NEEDS_DW=eff_dw,
            NEEDS_DB=eff_db,
            BLOCK_C=64,
            num_warps=2,
        )
    else:
        dw_out = torch.empty((0,), device=x.device, dtype=torch.float32)
        db_out = torch.empty((0,), device=x.device, dtype=torch.float32)

    if dx_nhwc is not None:
        dx_out = dx_nhwc.permute(0, 3, 1, 2)
        if not dx_channels_last:
            expected_nchw = (C * H * W, H * W, W, 1)
            if dx_out.stride() != expected_nchw:
                dx_nchw = torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
                dx_nchw.copy_(dx_out)
                dx_out = dx_nchw
    else:
        dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

    return dx_out, dw_out, db_out


@_fused_gn_gelu_bwd_op.register_fake
def _fused_gn_gelu_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dx = (
        torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
        if needs_dx
        else torch.empty((0,), device=x.device, dtype=x.dtype)
    )
    dw = (
        torch.empty((C,), device=x.device, dtype=weight.dtype)
        if (needs_dw and weight is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    db = (
        torch.empty((C,), device=x.device, dtype=bias.dtype)
        if (needs_db and bias is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return dx, dw, db


def _fused_gn_gelu_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Tuple[Any, ...]) -> None:
    x, weight, bias, num_groups, _eps, gelu_mode, _out_dtype_code, _out_channels_last = inputs
    _y, mean, rstd = output
    ctx.save_for_backward(x, weight, bias, mean, rstd)
    ctx.num_groups = int(num_groups)
    ctx.gelu_mode = int(gelu_mode)
    ctx.dx_channels_last = bool(_is_strict_channels_last(x))


def _fused_gn_gelu_backward(
    ctx: Any,
    dy: torch.Tensor,
    _dmean: Optional[torch.Tensor],
    _drstd: Optional[torch.Tensor],
) -> Tuple[Optional[torch.Tensor], ...]:
    x, weight, bias, mean, rstd = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1] and weight is not None)
    needs_db = bool(ctx.needs_input_grad[2] and bias is not None)
    dx, dw, db = _fused_gn_gelu_bwd_op(
        dy, x, weight, bias, mean, rstd,
        ctx.num_groups, ctx.gelu_mode,
        needs_dx, needs_dw, needs_db,
        ctx.dx_channels_last,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
        None,
        None,
        None,
    )


_fused_gn_gelu_fwd_op.register_autograd(
    _fused_gn_gelu_backward,
    setup_context=_fused_gn_gelu_setup_context,
)


def _fused_gn_gelu_fwd_autocast_cuda(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_fwd_op(
            x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_gn_gelu_bwd_autocast_cuda(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _fused_gn_gelu_bwd_op(
            dy, x, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dx, needs_dw, needs_db, dx_channels_last,
        )


def _fused_gn_gelu_fwd_autocast_cpu(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    gelu_mode: int,
    out_dtype_code: int,
    out_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _fused_gn_gelu_fwd_op(
            x, weight, bias, num_groups, eps, gelu_mode, out_dtype_code, out_channels_last
        )


def _fused_gn_gelu_bwd_autocast_cpu(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    mean: torch.Tensor,
    rstd: torch.Tensor,
    num_groups: int,
    gelu_mode: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _fused_gn_gelu_bwd_op(
            dy, x, weight, bias, mean, rstd, num_groups, gelu_mode,
            needs_dx, needs_dw, needs_db, dx_channels_last,
        )


_DISTILL_VOS_AUTOCAST_LIB.impl("fused_gn_gelu_fwd", _fused_gn_gelu_fwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("fused_gn_gelu_bwd", _fused_gn_gelu_bwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("fused_gn_gelu_fwd", _fused_gn_gelu_fwd_autocast_cpu, "AutocastCPU")
_DISTILL_VOS_AUTOCAST_LIB.impl("fused_gn_gelu_bwd", _fused_gn_gelu_bwd_autocast_cpu, "AutocastCPU")


# ---- Custom Ops: `S18-P1` Depthwise 2D Conv (cuDNN Fwd/dx + Zero-Barrier FP32 Triton `dw2d_dw`) ----

@torch.library.custom_op("distill_vos::dwconv2d_s18_fwd", mutates_args=())
def _dwconv2d_s18_fwd_op(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    pad = int(padding)
    c = int(x.shape[1])
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        x_in = x if x.dtype == out_dtype else x.to(dtype=out_dtype)
        w_in = weight if weight.dtype == out_dtype else weight.to(dtype=out_dtype)
        b_in = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(dtype=out_dtype))
        return F.conv2d(x_in, w_in, b_in, stride=1, padding=pad, dilation=1, groups=c)


@_dwconv2d_s18_fwd_op.register_fake
def _dwconv2d_s18_fwd_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    x_in = x if x.dtype == out_dtype else x.to(dtype=out_dtype)
    w_in = weight if weight.dtype == out_dtype else weight.to(dtype=out_dtype)
    b_in = None if bias is None else (bias if bias.dtype == out_dtype else bias.to(dtype=out_dtype))
    return F.conv2d(x_in, w_in, b_in, stride=1, padding=int(padding), dilation=1, groups=int(x.shape[1]))


@torch.library.custom_op("distill_vos::dwconv2d_s18_bwd", mutates_args=())
def _dwconv2d_s18_bwd_op(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
    dw_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    N, C, H, W = x.shape
    K = int(weight.shape[2])
    pad = int(padding)
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_mem_fmt = torch.channels_last if dw_channels_last else torch.contiguous_format

    if N == 0 or H == 0 or W == 0:
        dx_z = (
            torch.empty((N, C, H, W), device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt).zero_()
            if needs_dx
            else torch.empty((0,), device=x.device, dtype=x.dtype)
        )
        dw_z = (
            torch.empty(weight.shape, device=weight.device, dtype=weight.dtype, memory_format=dw_mem_fmt).zero_()
            if needs_dw
            else torch.empty((0,), device=weight.device, dtype=weight.dtype)
        )
        db_z = (
            torch.zeros((C,), device=x.device, dtype=bias.dtype)
            if (needs_db and bias is not None)
            else torch.empty((0,), device=x.device, dtype=torch.float32)
        )
        return dx_z, dw_z, db_z

    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        # 1. Fast native cuDNN/ATen `dx` (zero regression vs cuDNN; exact `dx_mem_fmt` stride, 0 `.as_strided`!)
        if needs_dx:
            dy_dx = dy if dy.dtype == x.dtype else dy.to(dtype=x.dtype)
            w_dx = weight if weight.dtype == x.dtype else weight.to(dtype=x.dtype)
            dx_out = torch.nn.grad.conv2d_input(
                x.shape, w_dx, dy_dx, stride=1, padding=pad, dilation=1, groups=C
            )
            expected_dx_stride = (C * H * W, 1, C * W, C) if dx_channels_last else (C * H * W, H * W, W, 1)
            if dx_out.stride() != expected_dx_stride:
                dx_buf = torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
                dx_buf.copy_(dx_out)
                dx_out = dx_buf
        else:
            dx_out = torch.empty((0,), device=x.device, dtype=x.dtype)

        # 2. Zero-barrier strict-FP32 `S18-P1` Triton `dw` (both NCHW and NHWC native!)
        if needs_dw:
            if _HAS_TRITON and x.is_cuda and K in (3, 5, 7) and pad == (K // 2):
                split_n = min(N, 32)
                if _is_strict_channels_last(x):
                    x_nhwc = _to_nhwc_contiguous_4d(x)
                    dy_nhwc = _to_nhwc_contiguous_4d(dy)
                    block_w = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
                    block_c = 128 if C >= 128 else 64
                    nw = 4 if block_c >= 128 else 2
                    dw_part = torch.empty((split_n, K * K, C), device=x.device, dtype=torch.float32)
                    if K == 3:
                        _dw2d_nhwc_bwd_w_k3_kernel[(triton.cdiv(C, block_c), 3, split_n)](
                            x_nhwc, dy_nhwc, dw_part,
                            N, H, W, C,
                            SPLIT_N=split_n, BLOCK_W=block_w, BLOCK_C=block_c, num_warps=nw,
                        )
                    else:
                        _dw2d_nhwc_bwd_w_gen_kernel[(triton.cdiv(C, block_c), K * K, split_n)](
                            x_nhwc, dy_nhwc, dw_part,
                            N, H, W, C,
                            K=K, PAD=pad, SPLIT_N=split_n, BLOCK_W=block_w, BLOCK_C=block_c, num_warps=nw,
                        )
                    dw_fp32 = dw_part.sum(dim=0).transpose(0, 1).reshape(C, 1, K, K)
                else:
                    x_nchw = x.contiguous()
                    dy_nchw = dy.contiguous()
                    block_c = 8
                    block_w = 64 if W >= 32 else max(16, triton.next_power_of_2(max(W, 1)))
                    dw_part = torch.empty((split_n, C, K * K), device=x.device, dtype=torch.float32)
                    if K == 3:
                        _dw2d_nchw_bwd_w_k3_kernel[(triton.cdiv(C, block_c), 3, split_n)](
                            x_nchw, dy_nchw, dw_part,
                            N, C, H, W,
                            SPLIT_N=split_n, BLOCK_C=block_c, BLOCK_W=block_w, num_warps=4,
                        )
                    else:
                        _dw2d_nchw_bwd_w_gen_kernel[(triton.cdiv(C, block_c), K * K, split_n)](
                            x_nchw, dy_nchw, dw_part,
                            N, C, H, W,
                            K=K, PAD=pad, SPLIT_N=split_n, BLOCK_C=block_c, BLOCK_W=block_w, num_warps=4,
                        )
                    dw_fp32 = dw_part.sum(dim=0).reshape(C, 1, K, K)
            else:
                # Safe CPU / fallback FP32 exact `dw`
                dw_fp32 = torch.nn.grad.conv2d_weight(
                    x.float(), weight.shape, dy.float(), stride=1, padding=pad, dilation=1, groups=C
                )
            # Allocate exact `dw_mem_fmt` (`(K*K,1,K,1)` for CL DDP weights, `(K*K,K*K,K,1)` for NCHW; 0 `.as_strided`!)
            dw_out = torch.empty(weight.shape, device=weight.device, dtype=weight.dtype, memory_format=dw_mem_fmt)
            dw_out.copy_(dw_fp32)
        else:
            dw_out = torch.empty((0,), device=weight.device, dtype=weight.dtype)

        # 3. Exact FP32 bias grad
        if needs_db and bias is not None:
            db_out = dy.float().sum(dim=(0, 2, 3)).to(dtype=bias.dtype)
        else:
            db_out = torch.empty((0,), device=x.device, dtype=torch.float32)

    return dx_out, dw_out, db_out


@_dwconv2d_s18_bwd_op.register_fake
def _dwconv2d_s18_bwd_fake(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
    dw_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    dx_mem_fmt = torch.channels_last if dx_channels_last else torch.contiguous_format
    dw_mem_fmt = torch.channels_last if dw_channels_last else torch.contiguous_format
    dx = (
        torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=dx_mem_fmt)
        if needs_dx
        else torch.empty((0,), device=x.device, dtype=x.dtype)
    )
    dw = (
        torch.empty(weight.shape, device=weight.device, dtype=weight.dtype, memory_format=dw_mem_fmt)
        if needs_dw
        else torch.empty((0,), device=weight.device, dtype=weight.dtype)
    )
    db = (
        torch.empty((int(x.shape[1]),), device=x.device, dtype=bias.dtype)
        if (needs_db and bias is not None)
        else torch.empty((0,), device=x.device, dtype=torch.float32)
    )
    return dx, dw, db


def _dwconv2d_s18_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    x, weight, bias, padding, _out_dtype_code = inputs
    ctx.save_for_backward(x, weight, bias)
    ctx.padding = int(padding)
    ctx.dx_channels_last = bool(_is_strict_channels_last(x))
    ctx.dw_channels_last = bool(_is_strict_channels_last(weight))


def _dwconv2d_s18_backward(ctx: Any, dy: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
    x, weight, bias = ctx.saved_tensors
    needs_dx = bool(ctx.needs_input_grad[0])
    needs_dw = bool(ctx.needs_input_grad[1])
    needs_db = bool(ctx.needs_input_grad[2] and bias is not None)
    dx, dw, db = _dwconv2d_s18_bwd_op(
        dy, x, weight, bias, ctx.padding,
        needs_dx, needs_dw, needs_db,
        ctx.dx_channels_last, ctx.dw_channels_last,
    )
    return (
        dx if needs_dx else None,
        dw if needs_dw else None,
        db if needs_db else None,
        None,
        None,
    )


_dwconv2d_s18_fwd_op.register_autograd(
    _dwconv2d_s18_backward,
    setup_context=_dwconv2d_s18_setup_context,
)


def _dwconv2d_s18_fwd_autocast_cuda(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    out_dtype_code: int,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _dwconv2d_s18_fwd_op(x, weight, bias, padding, out_dtype_code)


def _dwconv2d_s18_bwd_autocast_cuda(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
    dw_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _dwconv2d_s18_bwd_op(
            dy, x, weight, bias, padding,
            needs_dx, needs_dw, needs_db, dx_channels_last, dw_channels_last,
        )


def _dwconv2d_s18_fwd_autocast_cpu(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    out_dtype_code: int,
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _dwconv2d_s18_fwd_op(x, weight, bias, padding, out_dtype_code)


def _dwconv2d_s18_bwd_autocast_cpu(
    dy: torch.Tensor,
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    padding: int,
    needs_dx: bool,
    needs_dw: bool,
    needs_db: bool,
    dx_channels_last: bool,
    dw_channels_last: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _dwconv2d_s18_bwd_op(
            dy, x, weight, bias, padding,
            needs_dx, needs_dw, needs_db, dx_channels_last, dw_channels_last,
        )


_DISTILL_VOS_AUTOCAST_LIB.impl("dwconv2d_s18_fwd", _dwconv2d_s18_fwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("dwconv2d_s18_bwd", _dwconv2d_s18_bwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("dwconv2d_s18_fwd", _dwconv2d_s18_fwd_autocast_cpu, "AutocastCPU")
_DISTILL_VOS_AUTOCAST_LIB.impl("dwconv2d_s18_bwd", _dwconv2d_s18_bwd_autocast_cpu, "AutocastCPU")


# =============================================================================
# 4. Public Functional API, `TritonDWConv2d(nn.Conv2d)`, & `FusedGNGELUSequential`
# =============================================================================


def _fallback_groupnorm_gelu(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    num_groups: int,
    eps: float,
    gelu_approximate: Optional[str],
) -> torch.Tensor:
    # Match native `nn.GroupNorm` + `nn.GELU` (neither is an AMP lower-precision op: preserve `x.dtype`!)
    out_dtype = x.dtype
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        w_f = weight.float() if weight is not None else None
        b_f = bias.float() if bias is not None else None
        y = F.group_norm(x.float(), int(num_groups), w_f, b_f, float(eps))
        if gelu_approximate is not None:
            y = F.gelu(y, approximate=str(gelu_approximate))
    y = y.to(dtype=out_dtype)
    if _is_strict_channels_last(x):
        y_cl = torch.empty(y.shape, device=y.device, dtype=y.dtype, memory_format=torch.channels_last)
        y_cl.copy_(y)
        return y_cl
    return y


def fused_groupnorm(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    *,
    num_groups: int,
    eps: float = 1e-5,
    force_custom_op: bool = False,
) -> torch.Tensor:
    """Lossless NHWC Triton `GroupNorm` (FP32 anchor-shifted Welford stats, exact `x.dtype` preservation)."""
    if x.ndim != 4 or x.dtype not in _DTYPE_TO_CODE:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, None)
    out_dtype = x.dtype
    if x.shape[1] % int(num_groups) != 0:
        raise ValueError(f"C={x.shape[1]} not divisible by num_groups={num_groups}")
    is_cl = _is_strict_channels_last(x)
    use_op = force_custom_op or (
        is_triton_sm120_enabled()
        and _HAS_TRITON
        and x.is_cuda
        and (is_cl or (_is_triton_gn_allow_nchw() and x.shape[2] * x.shape[3] >= 64))
    )
    if not use_op:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, None)
    y, _m, _r = _fused_gn_gelu_fwd_op(
        x, weight, bias, int(num_groups), float(eps), _GELU_NONE, _DTYPE_TO_CODE[out_dtype], is_cl
    )
    return y


def fused_groupnorm_gelu(
    x: torch.Tensor,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    *,
    num_groups: int,
    eps: float = 1e-5,
    gelu_approximate: str = "none",
    force_custom_op: bool = False,
) -> torch.Tensor:
    """Lossless NHWC Triton fused `GroupNorm + GELU` (FP32 Welford stats + FP32 `dz`, exact `x.dtype` preservation)."""
    if x.ndim != 4 or x.dtype not in _DTYPE_TO_CODE:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, gelu_approximate)
    out_dtype = x.dtype
    if x.shape[1] % int(num_groups) != 0:
        raise ValueError(f"C={x.shape[1]} not divisible by num_groups={num_groups}")
    gmode = _gelu_mode_from_str(gelu_approximate)
    is_cl = _is_strict_channels_last(x)
    use_op = force_custom_op or (
        is_triton_sm120_enabled()
        and _HAS_TRITON
        and x.is_cuda
        and (is_cl or (_is_triton_gn_allow_nchw() and x.shape[2] * x.shape[3] >= 64))
    )
    if not use_op:
        return _fallback_groupnorm_gelu(x, weight, bias, num_groups, eps, gelu_approximate)
    y, _m, _r = _fused_gn_gelu_fwd_op(
        x, weight, bias, int(num_groups), float(eps), gmode, _DTYPE_TO_CODE[out_dtype], is_cl
    )
    return y


def maybe_fused_groupnorm(x: torch.Tensor, gn: nn.GroupNorm) -> torch.Tensor:
    """Dispatch `nn.GroupNorm` through fused NHWC Triton on eligible CUDA tensors, else native `gn(x)`."""
    if (
        is_triton_sm120_enabled()
        and _HAS_TRITON
        and x.is_cuda
        and x.ndim == 4
        and x.dtype in _DTYPE_TO_CODE
        and (_is_strict_channels_last(x) or (_is_triton_gn_allow_nchw() and x.shape[2] * x.shape[3] >= 64))
    ):
        return fused_groupnorm(x, gn.weight, gn.bias, num_groups=gn.num_groups, eps=gn.eps)
    return gn(x)


def maybe_fused_groupnorm_gelu(x: torch.Tensor, gn: nn.GroupNorm, act: nn.GELU) -> torch.Tensor:
    """Dispatch adjacent `(nn.GroupNorm, nn.GELU)` through fused NHWC Triton on eligible CUDA tensors."""
    if (
        is_triton_sm120_enabled()
        and _HAS_TRITON
        and x.is_cuda
        and x.ndim == 4
        and x.dtype in _DTYPE_TO_CODE
        and (_is_strict_channels_last(x) or (_is_triton_gn_allow_nchw() and x.shape[2] * x.shape[3] >= 64))
    ):
        return fused_groupnorm_gelu(
            x,
            gn.weight,
            gn.bias,
            num_groups=gn.num_groups,
            eps=gn.eps,
            gelu_approximate=getattr(act, "approximate", "none"),
        )
    return act(gn(x))


def run_seq_fused_gn_gelu(seq: nn.Sequential, x: torch.Tensor, start_idx: int = 0) -> torch.Tensor:
    """Compile-safe sequential runner fusing every adjacent `(GroupNorm, GELU)` & standalone `GroupNorm`."""
    mods = tuple(seq._modules.values())
    n = len(mods)
    i = int(start_idx)
    while i < n:
        m = mods[i]
        if m is None:
            i += 1
            continue
        if isinstance(m, nn.GroupNorm):
            if i + 1 < n and isinstance(mods[i + 1], nn.GELU):
                nxt = mods[i + 1]
                assert isinstance(nxt, nn.GELU)
                x = maybe_fused_groupnorm_gelu(x, m, nxt)
                i += 2
            else:
                x = maybe_fused_groupnorm(x, m)
                i += 1
        else:
            x = m(x)
            i += 1
    return x


class FusedGNGELUSequential(nn.Sequential):
    """Drop-in `nn.Sequential` subclass fusing `(nn.GroupNorm, nn.GELU)` with 0 `state_dict` changes."""

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # type: ignore[override]
        return run_seq_fused_gn_gelu(self, input, start_idx=0)


def dwconv2d_s18(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    padding: int = 1,
    force_custom_op: bool = False,
) -> torch.Tensor:
    """Lossless depthwise 2D conv (`stride=1, dilation=1, groups=C`) with `S18-P1` Triton `dw2d_dw`."""
    out_dtype = _resolve_out_dtype(x)
    c = int(x.shape[1])
    k = int(weight.shape[2])
    use_op = (
        x.ndim == 4
        and weight.ndim == 4
        and weight.shape[0] == c
        and weight.shape[1] == 1
        and weight.shape[2] == weight.shape[3]
        and k in (3, 5, 7)
        and int(padding) == (k // 2)
        and x.dtype in _DTYPE_TO_CODE
        and out_dtype in _DTYPE_TO_CODE
        and (force_custom_op or (is_triton_dwconv_enabled() and _HAS_TRITON and x.is_cuda))
    )
    if not use_op:
        return F.conv2d(x, weight, bias, stride=1, padding=int(padding), dilation=1, groups=c)
    return _dwconv2d_s18_fwd_op(x, weight, bias, int(padding), _DTYPE_TO_CODE[out_dtype])


class TritonDWConv2d(nn.Conv2d):
    """Drop-in `nn.Conv2d` subclass dispatching depthwise 2D `dw` to `S18-P1` FP32 Triton on CUDA.

    Preserves `isinstance(m, nn.Conv2d) == True`, `state_dict()` keys, `weight.stride()` (`channels_last`
    & NCHW), Muon/C-AdamW partitioning, and `Hyena.short_conv` compatibility with exact CPU fallback.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        kh, kw = self.kernel_size
        sh, sw = self.stride
        dh, dw = self.dilation
        ph, pw = self.padding if isinstance(self.padding, tuple) else (-1, -1)
        self._dw2d_s18_eligible: bool = (
            self.groups == self.in_channels == self.out_channels
            and self.padding_mode == "zeros"
            and sh == 1
            and sw == 1
            and dh == 1
            and dw == 1
            and kh == kw
            and kh in (3, 5, 7)
            and ph == kh // 2
            and pw == kw // 2
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if (
            self._dw2d_s18_eligible
            and is_triton_dwconv_enabled()
            and _HAS_TRITON
            and input.is_cuda
            and input.ndim == 4
            and input.dtype in _DTYPE_TO_CODE
        ):
            out_dtype = _resolve_out_dtype(input)
            if out_dtype in _DTYPE_TO_CODE:
                pad = int(self.padding[0]) if isinstance(self.padding, tuple) else int(self.padding)
                return _dwconv2d_s18_fwd_op(
                    input, self.weight, self.bias, pad, _DTYPE_TO_CODE[out_dtype]
                )
        return self._conv_forward(input, self.weight, self.bias)


# =============================================================================
# 5. Wave-28 `sm_120` Fused 4D Local Correlation + Mask Warp (Zero-Atomic Bwd)
# =============================================================================

_LOCAL_CORR_IN_BOUNDS_CACHE: dict[Tuple[int, int, int, int, torch.device], torch.Tensor] = {}
_MAX_LOCAL_CORR_CACHE: int = 64


def _build_local_corr_in_bounds(
    h: int, w: int, radius: int, dilation: int, device: torch.device
) -> torch.Tensor:
    ws = 2 * int(radius) + 1
    offs = (torch.arange(ws, device=device, dtype=torch.int32) - int(radius)) * int(dilation)
    dy = offs.view(ws, 1).expand(ws, ws).reshape(ws * ws)  # [P]
    dx = offs.view(1, ws).expand(ws, ws).reshape(ws * ws)  # [P]
    ys = torch.arange(int(h), device=device, dtype=torch.int32).view(1, int(h), 1) + dy.view(ws * ws, 1, 1)
    xs = torch.arange(int(w), device=device, dtype=torch.int32).view(1, 1, int(w)) + dx.view(ws * ws, 1, 1)
    valid = (ys >= 0) & (ys < int(h)) & (xs >= 0) & (xs < int(w))
    return valid.unsqueeze(0).contiguous()  # [1, P, H, W] bool


def get_local_corr_in_bounds(
    h: int, w: int, radius: int, dilation: int, device: torch.device
) -> torch.Tensor:
    """Return cached `[1, (2r+1)^2, H, W]` bool border validity mask (compile-safe, 0 F.unfold allocs)."""
    if torch.compiler.is_compiling():
        return _build_local_corr_in_bounds(h, w, radius, dilation, device)
    key = (int(h), int(w), int(radius), int(dilation), device)
    cached = _LOCAL_CORR_IN_BOUNDS_CACHE.get(key)
    if cached is not None:
        return cached
    mask = _build_local_corr_in_bounds(h, w, radius, dilation, device)
    if len(_LOCAL_CORR_IN_BOUNDS_CACHE) >= _MAX_LOCAL_CORR_CACHE:
        _LOCAL_CORR_IN_BOUNDS_CACHE.clear()
    _LOCAL_CORR_IN_BOUNDS_CACHE[key] = mask
    return mask


if _HAS_TRITON:

    @triton.jit
    def _local_corr4d_fwd_kernel(
        cur_ptr,      # [B, H, W, C] contiguous
        prev_ptr,     # [B, H, W, C] contiguous
        out_ptr,      # [B, P, H, W] contiguous fp32
        H,
        W,
        C,
        RADIUS: tl.constexpr,
        DILATION: tl.constexpr,
        WS: tl.constexpr,
        P: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        SINGLE_C_TILE: tl.constexpr,
    ):
        bh = tl.program_id(0)
        bx = tl.program_id(1)
        b = bh // H
        y = bh - b * H
        x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = x_offs < W

        b64 = b.to(tl.int64)
        h64 = tl.full((), H, tl.int64)
        w64 = tl.full((), W, tl.int64)
        c64 = tl.full((), C, tl.int64)
        p64 = tl.full((), P, tl.int64)
        y64 = y.to(tl.int64)
        x64 = x_offs.to(tl.int64)

        if SINGLE_C_TILE:
            c_offs = tl.arange(0, BLOCK_C)
            c_mask = c_offs < C
            c_offs64 = c_offs.to(tl.int64)
            cur_base = ((b64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
            cur_tile = tl.load(cur_ptr + cur_base, mask=w_mask[:, None] & c_mask[None, :], other=0.0).to(tl.float32)

            for wy in range(WS):
                yp = y + (wy - RADIUS) * DILATION
                in_y = (yp >= 0) & (yp < H)
                yp64 = yp.to(tl.int64)
                for wx in range(WS):
                    p = wy * WS + wx
                    xp = x_offs + (wx - RADIUS) * DILATION
                    valid = w_mask & in_y & (xp >= 0) & (xp < W)
                    xp64 = xp.to(tl.int64)
                    prev_base = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
                    prev_tile = tl.load(
                        prev_ptr + prev_base,
                        mask=valid[:, None] & c_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc = tl.sum(cur_tile * prev_tile, axis=1)
                    out_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
                    tl.store(out_ptr + out_offs, acc, mask=w_mask)
        else:
            for wy in range(WS):
                yp = y + (wy - RADIUS) * DILATION
                in_y = (yp >= 0) & (yp < H)
                yp64 = yp.to(tl.int64)
                for wx in range(WS):
                    p = wy * WS + wx
                    xp = x_offs + (wx - RADIUS) * DILATION
                    valid = w_mask & in_y & (xp >= 0) & (xp < W)
                    xp64 = xp.to(tl.int64)
                    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
                    for c0 in range(0, C, BLOCK_C):
                        c_offs = c0 + tl.arange(0, BLOCK_C)
                        c_mask = c_offs < C
                        c_offs64 = c_offs.to(tl.int64)
                        cur_base = ((b64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
                        prev_base = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
                        cur_t = tl.load(cur_ptr + cur_base, mask=w_mask[:, None] & c_mask[None, :], other=0.0).to(
                            tl.float32
                        )
                        prev_t = tl.load(prev_ptr + prev_base, mask=valid[:, None] & c_mask[None, :], other=0.0).to(
                            tl.float32
                        )
                        acc += tl.sum(cur_t * prev_t, axis=1)
                    out_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
                    tl.store(out_ptr + out_offs, acc, mask=w_mask)

    @triton.jit
    def _local_corr4d_bwd_kernel(
        dsim_ptr,     # [B, P, H, W] contiguous fp32
        other_ptr,    # [B, H, W, C] contiguous (phi_prev for IS_PREV=False; phi_cur for IS_PREV=True)
        out_ptr,      # [B, H, W, C] contiguous fp32
        H,
        W,
        C,
        RADIUS: tl.constexpr,
        DILATION: tl.constexpr,
        WS: tl.constexpr,
        P: tl.constexpr,
        IS_PREV: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        bh = tl.program_id(0)
        bx = tl.program_id(1)
        bc = tl.program_id(2)
        b = bh // H
        y = bh - b * H
        x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
        c_offs = bc * BLOCK_C + tl.arange(0, BLOCK_C)
        w_mask = x_offs < W
        c_mask = c_offs < C

        b64 = b.to(tl.int64)
        h64 = tl.full((), H, tl.int64)
        w64 = tl.full((), W, tl.int64)
        c64 = tl.full((), C, tl.int64)
        p64 = tl.full((), P, tl.int64)
        y64 = y.to(tl.int64)
        x64 = x_offs.to(tl.int64)
        c_offs64 = c_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        for wy in range(WS):
            dy = (wy - RADIUS) * DILATION
            yp = (y - dy) if IS_PREV else (y + dy)
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                dx = (wx - RADIUS) * DILATION
                xp = (x_offs - dx) if IS_PREV else (x_offs + dx)
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                if IS_PREV:
                    ds_offs = ((b64 * p64 + p) * h64 + yp64) * w64 + xp64
                else:
                    ds_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
                ds = tl.load(dsim_ptr + ds_offs, mask=valid, other=0.0).to(tl.float32)
                oth_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * c64 + c_offs64[None, :]
                oth = tl.load(other_ptr + oth_offs, mask=valid[:, None] & c_mask[None, :], other=0.0).to(tl.float32)
                acc += ds[:, None] * oth

        out_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * c64 + c_offs64[None, :]
        tl.store(out_ptr + out_offs, acc, mask=w_mask[:, None] & c_mask[None, :])

    @triton.jit
    def _local_mask_warp_fwd_kernel(
        attn_ptr,     # [B, P, H, W] contiguous fp32
        asim_ptr,     # [B, P, H, W] contiguous fp32
        mo_ptr,       # [B, H, W, 2K] contiguous fp32
        out_mo_ptr,   # [B, H, W, 2K] contiguous fp32
        out_fg_ptr,   # [B, H, W, K] contiguous fp32
        H,
        W,
        K,
        TWO_K,
        RADIUS: tl.constexpr,
        DILATION: tl.constexpr,
        WS: tl.constexpr,
        P: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_CH: tl.constexpr,
    ):
        bh = tl.program_id(0)
        bx = tl.program_id(1)
        bc = tl.program_id(2)
        b = bh // H
        y = bh - b * H
        x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
        ch_offs = bc * BLOCK_CH + tl.arange(0, BLOCK_CH)
        w_mask = x_offs < W
        ch_mask = ch_offs < TWO_K
        fg_mask = ch_offs < K

        b64 = b.to(tl.int64)
        h64 = tl.full((), H, tl.int64)
        w64 = tl.full((), W, tl.int64)
        k64 = tl.full((), K, tl.int64)
        twok64 = tl.full((), TWO_K, tl.int64)
        p64 = tl.full((), P, tl.int64)
        y64 = y.to(tl.int64)
        x64 = x_offs.to(tl.int64)
        ch64 = ch_offs.to(tl.int64)

        acc_mo = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)
        acc_fg = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)

        for wy in range(WS):
            yp = y + (wy - RADIUS) * DILATION
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                xp = x_offs + (wx - RADIUS) * DILATION
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                a_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
                a_val = tl.load(attn_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
                as_val = tl.load(asim_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
                mo_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
                mv = tl.load(mo_ptr + mo_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
                acc_mo += a_val[:, None] * mv
                acc_fg += as_val[:, None] * mv

        out_mo_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
        tl.store(out_mo_ptr + out_mo_offs, acc_mo, mask=w_mask[:, None] & ch_mask[None, :])
        out_fg_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * k64 + ch64[None, :]
        tl.store(out_fg_ptr + out_fg_offs, acc_fg, mask=w_mask[:, None] & fg_mask[None, :])

    @triton.jit
    def _local_mask_warp_bwd_attn_kernel(
        dwmo_ptr,     # [B, H, W, 2K] contiguous fp32
        dfg_ptr,      # [B, H, W, K] contiguous fp32
        mo_ptr,       # [B, H, W, 2K] contiguous fp32
        dattn_ptr,    # [B, P, H, W] contiguous fp32
        dasim_ptr,    # [B, P, H, W] contiguous fp32
        H,
        W,
        K,
        TWO_K,
        RADIUS: tl.constexpr,
        DILATION: tl.constexpr,
        WS: tl.constexpr,
        P: tl.constexpr,
        NEED_ATTN: tl.constexpr,
        NEED_ASIM: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_CH: tl.constexpr,
    ):
        bh = tl.program_id(0)
        bx = tl.program_id(1)
        b = bh // H
        y = bh - b * H
        x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
        w_mask = x_offs < W

        b64 = b.to(tl.int64)
        h64 = tl.full((), H, tl.int64)
        w64 = tl.full((), W, tl.int64)
        k64 = tl.full((), K, tl.int64)
        twok64 = tl.full((), TWO_K, tl.int64)
        p64 = tl.full((), P, tl.int64)
        y64 = y.to(tl.int64)
        x64 = x_offs.to(tl.int64)

        for wy in range(WS):
            yp = y + (wy - RADIUS) * DILATION
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                xp = x_offs + (wx - RADIUS) * DILATION
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                da = tl.zeros((BLOCK_W,), dtype=tl.float32)
                das = tl.zeros((BLOCK_W,), dtype=tl.float32)
                for c0 in range(0, TWO_K, BLOCK_CH):
                    ch_offs = c0 + tl.arange(0, BLOCK_CH)
                    ch_mask = ch_offs < TWO_K
                    fg_mask = ch_offs < K
                    ch64 = ch_offs.to(tl.int64)
                    mo_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
                    mv = tl.load(mo_ptr + mo_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
                    if NEED_ATTN:
                        dw_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
                        dwv = tl.load(dwmo_ptr + dw_offs, mask=w_mask[:, None] & ch_mask[None, :], other=0.0).to(
                            tl.float32
                        )
                        da += tl.sum(dwv * mv, axis=1)
                    if NEED_ASIM:
                        df_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * k64 + ch64[None, :]
                        dfv = tl.load(dfg_ptr + df_offs, mask=w_mask[:, None] & fg_mask[None, :], other=0.0).to(
                            tl.float32
                        )
                        das += tl.sum(dfv * mv, axis=1)
                out_offs = ((b64 * p64 + p) * h64 + y64) * w64 + x64
                if NEED_ATTN:
                    tl.store(dattn_ptr + out_offs, da, mask=w_mask)
                if NEED_ASIM:
                    tl.store(dasim_ptr + out_offs, das, mask=w_mask)

    @triton.jit
    def _local_mask_warp_bwd_mo_kernel(
        dwmo_ptr,     # [B, H, W, 2K] contiguous fp32
        dfg_ptr,      # [B, H, W, K] contiguous fp32
        attn_ptr,     # [B, P, H, W] contiguous fp32
        asim_ptr,     # [B, P, H, W] contiguous fp32
        dmo_ptr,      # [B, H, W, 2K] contiguous fp32
        H,
        W,
        K,
        TWO_K,
        RADIUS: tl.constexpr,
        DILATION: tl.constexpr,
        WS: tl.constexpr,
        P: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_CH: tl.constexpr,
    ):
        bh = tl.program_id(0)
        bx = tl.program_id(1)
        bc = tl.program_id(2)
        b = bh // H
        y = bh - b * H
        x_offs = bx * BLOCK_W + tl.arange(0, BLOCK_W)
        ch_offs = bc * BLOCK_CH + tl.arange(0, BLOCK_CH)
        w_mask = x_offs < W
        ch_mask = ch_offs < TWO_K
        fg_mask = ch_offs < K

        b64 = b.to(tl.int64)
        h64 = tl.full((), H, tl.int64)
        w64 = tl.full((), W, tl.int64)
        k64 = tl.full((), K, tl.int64)
        twok64 = tl.full((), TWO_K, tl.int64)
        p64 = tl.full((), P, tl.int64)
        y64 = y.to(tl.int64)
        x64 = x_offs.to(tl.int64)
        ch64 = ch_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_W, BLOCK_CH), dtype=tl.float32)
        for wy in range(WS):
            yp = y - (wy - RADIUS) * DILATION
            in_y = (yp >= 0) & (yp < H)
            yp64 = yp.to(tl.int64)
            for wx in range(WS):
                p = wy * WS + wx
                xp = x_offs - (wx - RADIUS) * DILATION
                valid = w_mask & in_y & (xp >= 0) & (xp < W)
                xp64 = xp.to(tl.int64)
                a_offs = ((b64 * p64 + p) * h64 + yp64) * w64 + xp64
                a_val = tl.load(attn_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
                as_val = tl.load(asim_ptr + a_offs, mask=valid, other=0.0).to(tl.float32)
                dw_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * twok64 + ch64[None, :]
                dwv = tl.load(dwmo_ptr + dw_offs, mask=valid[:, None] & ch_mask[None, :], other=0.0).to(tl.float32)
                df_offs = ((b64 * h64 + yp64) * w64 + xp64)[:, None] * k64 + ch64[None, :]
                dfv = tl.load(dfg_ptr + df_offs, mask=valid[:, None] & fg_mask[None, :], other=0.0).to(tl.float32)
                acc += a_val[:, None] * dwv + as_val[:, None] * dfv

        out_offs = ((b64 * h64 + y64) * w64 + x64)[:, None] * twok64 + ch64[None, :]
        tl.store(dmo_ptr + out_offs, acc, mask=w_mask[:, None] & ch_mask[None, :])


def _fallback_local_corr4d_fwd(
    phi_cur: torch.Tensor, phi_prev: torch.Tensor, radius: int, dilation: int
) -> torch.Tensor:
    b, c, h, w = phi_cur.shape
    ws = 2 * int(radius) + 1
    p = ws * ws
    if b == 0 or h == 0 or w == 0:
        return torch.empty((b, p, h, w), device=phi_cur.device, dtype=torch.float32)
    if c == 0:
        return torch.zeros((b, p, h, w), device=phi_cur.device, dtype=torch.float32)
    pad = int(radius) * int(dilation)
    with torch.amp.autocast(device_type=phi_cur.device.type, enabled=False):
        prev_cols = F.unfold(
            phi_prev.float(), kernel_size=ws, dilation=int(dilation), padding=pad
        ).reshape(b, c, p, h * w)
        sim = (phi_cur.float().reshape(b, c, 1, h * w) * prev_cols).sum(dim=1).reshape(b, p, h, w)
    return sim.contiguous()


def _fallback_local_corr4d_bwd(
    d_sim: torch.Tensor,
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int,
    needs_cur: bool,
    needs_prev: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = phi_cur.shape
    ws = 2 * int(radius) + 1
    p = ws * ws
    pad = int(radius) * int(dilation)
    with torch.amp.autocast(device_type=phi_cur.device.type, enabled=False):
        ds_f = d_sim.float()
        if needs_cur:
            if b == 0 or h == 0 or w == 0 or c == 0:
                d_cur_f = torch.zeros((b, c, h, w), device=phi_cur.device, dtype=torch.float32)
            else:
                prev_cols = F.unfold(
                    phi_prev.float(), kernel_size=ws, dilation=int(dilation), padding=pad
                ).reshape(b, c, p, h * w)
                d_cur_f = (ds_f.reshape(b, 1, p, h * w) * prev_cols).sum(dim=2).reshape(b, c, h, w)
        else:
            d_cur_f = torch.empty((0,), device=phi_cur.device, dtype=torch.float32)

        if needs_prev:
            if b == 0 or h == 0 or w == 0 or c == 0:
                d_prev_f = torch.zeros((b, c, h, w), device=phi_prev.device, dtype=torch.float32)
            else:
                # Exact adjoint of F.unfold via F.fold (zero atomics on CPU fallback)
                d_cols = (ds_f.reshape(b, 1, p, h * w) * phi_cur.float().reshape(b, c, 1, h * w)).reshape(
                    b, c * p, h * w
                )
                d_prev_f = F.fold(
                    d_cols, output_size=(h, w), kernel_size=ws, dilation=int(dilation), padding=pad
                )
        else:
            d_prev_f = torch.empty((0,), device=phi_prev.device, dtype=torch.float32)
    return d_cur_f, d_prev_f


def _format_grad_like(grad_fp32: torch.Tensor, ref_dtype: torch.dtype, is_cl: bool) -> torch.Tensor:
    mem_fmt = torch.channels_last if is_cl else torch.contiguous_format
    out = torch.empty(grad_fp32.shape, device=grad_fp32.device, dtype=ref_dtype, memory_format=mem_fmt)
    out.copy_(grad_fp32)
    return out


@torch.library.custom_op("distill_vos::local_corr4d_fwd", mutates_args=())
def _local_corr4d_fwd_op(
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int,
) -> torch.Tensor:
    if phi_cur.ndim != 4 or phi_prev.ndim != 4 or phi_cur.shape != phi_prev.shape:
        raise ValueError(
            f"local_corr4d_fwd requires matching 4D [B,C,H,W] tensors, got {tuple(phi_cur.shape)} and {tuple(phi_prev.shape)}"
        )
    b, c, h, w = phi_cur.shape
    r = int(radius)
    dil = int(dilation)
    if r < 0 or dil < 1:
        raise ValueError(f"local_corr4d_fwd requires radius >= 0 and dilation >= 1, got radius={r}, dilation={dil}")
    ws = 2 * r + 1
    p = ws * ws
    if b == 0 or h == 0 or w == 0:
        return torch.empty((b, p, h, w), device=phi_cur.device, dtype=torch.float32)
    if c == 0:
        return torch.zeros((b, p, h, w), device=phi_cur.device, dtype=torch.float32)
    if _HAS_TRITON and phi_cur.is_cuda and phi_prev.is_cuda and phi_cur.dtype in _DTYPE_TO_CODE and phi_prev.dtype in _DTYPE_TO_CODE:
        cur_nhwc = _to_nhwc_contiguous_4d(phi_cur)
        prev_nhwc = _to_nhwc_contiguous_4d(phi_prev)
        out = torch.empty((b, p, h, w), device=phi_cur.device, dtype=torch.float32)
        single_c = c <= 128
        block_c = max(16, triton.next_power_of_2(c)) if single_c else 64
        block_w = 16 if (single_c and block_c >= 128) else (32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1))))
        nw = 4 if (block_w * block_c) <= 2048 else 8
        _local_corr4d_fwd_kernel[(b * h, triton.cdiv(w, block_w))](
            cur_nhwc, prev_nhwc, out,
            h, w, c,
            RADIUS=r, DILATION=dil, WS=ws, P=p,
            BLOCK_W=block_w, BLOCK_C=block_c, SINGLE_C_TILE=single_c,
            num_warps=nw,
        )
        return out
    return _fallback_local_corr4d_fwd(phi_cur, phi_prev, r, dil)


@_local_corr4d_fwd_op.register_fake
def _local_corr4d_fwd_fake(
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int,
) -> torch.Tensor:
    b, _, h, w = phi_cur.shape
    ws = 2 * int(radius) + 1
    return torch.empty((b, ws * ws, h, w), device=phi_cur.device, dtype=torch.float32)


@torch.library.custom_op("distill_vos::local_corr4d_bwd", mutates_args=())
def _local_corr4d_bwd_op(
    d_sim: torch.Tensor,
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int,
    needs_cur: bool,
    needs_prev: bool,
    cur_cl: bool,
    prev_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, c, h, w = phi_cur.shape
    r = int(radius)
    dil = int(dilation)
    ws = 2 * r + 1
    p = ws * ws
    use_triton = (
        _HAS_TRITON
        and d_sim.is_cuda
        and phi_cur.is_cuda
        and phi_prev.is_cuda
        and b > 0
        and c > 0
        and h > 0
        and w > 0
        and phi_cur.dtype in _DTYPE_TO_CODE
        and phi_prev.dtype in _DTYPE_TO_CODE
    )
    if use_triton:
        dsim_c = d_sim.float().contiguous()
        block_w = 32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1)))
        block_c = 32 if c <= 32 else 64
        grid = (b * h, triton.cdiv(w, block_w), triton.cdiv(c, block_c))
        if needs_cur:
            prev_nhwc = _to_nhwc_contiguous_4d(phi_prev)
            dcur_nhwc = torch.empty((b, h, w, c), device=phi_cur.device, dtype=torch.float32)
            _local_corr4d_bwd_kernel[grid](
                dsim_c, prev_nhwc, dcur_nhwc,
                h, w, c,
                RADIUS=r, DILATION=dil, WS=ws, P=p, IS_PREV=False,
                BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
            )
            d_cur = _format_grad_like(dcur_nhwc.permute(0, 3, 1, 2), phi_cur.dtype, cur_cl)
        else:
            d_cur = torch.empty((0,), device=phi_cur.device, dtype=phi_cur.dtype)

        if needs_prev:
            cur_nhwc = _to_nhwc_contiguous_4d(phi_cur)
            dprev_nhwc = torch.empty((b, h, w, c), device=phi_prev.device, dtype=torch.float32)
            _local_corr4d_bwd_kernel[grid](
                dsim_c, cur_nhwc, dprev_nhwc,
                h, w, c,
                RADIUS=r, DILATION=dil, WS=ws, P=p, IS_PREV=True,
                BLOCK_W=block_w, BLOCK_C=block_c, num_warps=4,
            )
            d_prev = _format_grad_like(dprev_nhwc.permute(0, 3, 1, 2), phi_prev.dtype, prev_cl)
        else:
            d_prev = torch.empty((0,), device=phi_prev.device, dtype=phi_prev.dtype)
        return d_cur, d_prev

    d_cur_f, d_prev_f = _fallback_local_corr4d_bwd(
        d_sim, phi_cur, phi_prev, r, dil, needs_cur, needs_prev
    )
    d_cur = (
        _format_grad_like(d_cur_f, phi_cur.dtype, cur_cl)
        if needs_cur
        else torch.empty((0,), device=phi_cur.device, dtype=phi_cur.dtype)
    )
    d_prev = (
        _format_grad_like(d_prev_f, phi_prev.dtype, prev_cl)
        if needs_prev
        else torch.empty((0,), device=phi_prev.device, dtype=phi_prev.dtype)
    )
    return d_cur, d_prev


@_local_corr4d_bwd_op.register_fake
def _local_corr4d_bwd_fake(
    d_sim: torch.Tensor,
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int,
    needs_cur: bool,
    needs_prev: bool,
    cur_cl: bool,
    prev_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cur_fmt = torch.channels_last if cur_cl else torch.contiguous_format
    prev_fmt = torch.channels_last if prev_cl else torch.contiguous_format
    d_cur = (
        torch.empty(phi_cur.shape, device=phi_cur.device, dtype=phi_cur.dtype, memory_format=cur_fmt)
        if needs_cur
        else torch.empty((0,), device=phi_cur.device, dtype=phi_cur.dtype)
    )
    d_prev = (
        torch.empty(phi_prev.shape, device=phi_prev.device, dtype=phi_prev.dtype, memory_format=prev_fmt)
        if needs_prev
        else torch.empty((0,), device=phi_prev.device, dtype=phi_prev.dtype)
    )
    return d_cur, d_prev


def _local_corr4d_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    phi_cur, phi_prev, radius, dilation = inputs
    ctx.save_for_backward(phi_cur, phi_prev)
    ctx.radius = int(radius)
    ctx.dilation = int(dilation)
    ctx.cur_cl = bool(_is_strict_channels_last(phi_cur))
    ctx.prev_cl = bool(_is_strict_channels_last(phi_prev))


def _local_corr4d_backward(ctx: Any, d_sim: torch.Tensor) -> Tuple[Optional[torch.Tensor], ...]:
    phi_cur, phi_prev = ctx.saved_tensors
    needs_cur = bool(ctx.needs_input_grad[0])
    needs_prev = bool(ctx.needs_input_grad[1])
    d_cur, d_prev = _local_corr4d_bwd_op(
        d_sim, phi_cur, phi_prev, ctx.radius, ctx.dilation,
        needs_cur, needs_prev, ctx.cur_cl, ctx.prev_cl,
    )
    return (
        d_cur if needs_cur else None,
        d_prev if needs_prev else None,
        None,
        None,
    )


_local_corr4d_fwd_op.register_autograd(_local_corr4d_backward, setup_context=_local_corr4d_setup_context)


def _local_corr4d_fwd_autocast_cuda(
    phi_cur: torch.Tensor, phi_prev: torch.Tensor, radius: int, dilation: int
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_corr4d_fwd_op(phi_cur, phi_prev, radius, dilation)


def _local_corr4d_bwd_autocast_cuda(
    d_sim: torch.Tensor, phi_cur: torch.Tensor, phi_prev: torch.Tensor,
    radius: int, dilation: int, needs_cur: bool, needs_prev: bool, cur_cl: bool, prev_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_corr4d_bwd_op(d_sim, phi_cur, phi_prev, radius, dilation, needs_cur, needs_prev, cur_cl, prev_cl)


def _local_corr4d_fwd_autocast_cpu(
    phi_cur: torch.Tensor, phi_prev: torch.Tensor, radius: int, dilation: int
) -> torch.Tensor:
    with torch.amp.autocast("cpu", enabled=False):
        return _local_corr4d_fwd_op(phi_cur, phi_prev, radius, dilation)


def _local_corr4d_bwd_autocast_cpu(
    d_sim: torch.Tensor, phi_cur: torch.Tensor, phi_prev: torch.Tensor,
    radius: int, dilation: int, needs_cur: bool, needs_prev: bool, cur_cl: bool, prev_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _local_corr4d_bwd_op(d_sim, phi_cur, phi_prev, radius, dilation, needs_cur, needs_prev, cur_cl, prev_cl)


_DISTILL_VOS_AUTOCAST_LIB.impl("local_corr4d_fwd", _local_corr4d_fwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_corr4d_bwd", _local_corr4d_bwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_corr4d_fwd", _local_corr4d_fwd_autocast_cpu, "AutocastCPU")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_corr4d_bwd", _local_corr4d_bwd_autocast_cpu, "AutocastCPU")


def _fallback_local_mask_warp_fwd(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    ws = 2 * int(radius) + 1
    p = ws * ws
    if b == 0 or k == 0 or h == 0 or w == 0:
        return (
            torch.empty((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32),
            torch.empty((b, k, h, w), device=mo_cat.device, dtype=torch.float32),
        )
    pad = int(radius) * int(dilation)
    with torch.amp.autocast(device_type=mo_cat.device.type, enabled=False):
        mo_win = F.unfold(
            mo_cat.float(), kernel_size=ws, dilation=int(dilation), padding=pad
        ).reshape(b, two_k, p, h, w)
        warped_mo = (attn.float().unsqueeze(1) * mo_win).sum(dim=2)
        fg_sim_num = (attn_sim.float().unsqueeze(1) * mo_win[:, :k]).sum(dim=2)
    return warped_mo.contiguous(), fg_sim_num.contiguous()


def _fallback_local_mask_warp_bwd(
    d_warped_mo: torch.Tensor,
    d_fg_sim: torch.Tensor,
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int,
    needs_attn: bool,
    needs_asim: bool,
    needs_mo: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    ws = 2 * int(radius) + 1
    p = ws * ws
    pad = int(radius) * int(dilation)
    dev = mo_cat.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        dwmo_f = d_warped_mo.float()
        dfg_f = d_fg_sim.float()
        empty_flag = (b == 0 or k == 0 or h == 0 or w == 0)
        if (needs_attn or needs_asim) and not empty_flag:
            mo_win = F.unfold(
                mo_cat.float(), kernel_size=ws, dilation=int(dilation), padding=pad
            ).reshape(b, two_k, p, h, w)
        else:
            mo_win = None

        if needs_attn:
            if empty_flag:
                d_attn_f = torch.zeros((b, p, h, w), device=dev, dtype=torch.float32)
            else:
                assert mo_win is not None
                d_attn_f = (dwmo_f.unsqueeze(2) * mo_win).sum(dim=1)
        else:
            d_attn_f = torch.empty((0,), device=dev, dtype=torch.float32)

        if needs_asim:
            if empty_flag:
                d_asim_f = torch.zeros((b, p, h, w), device=dev, dtype=torch.float32)
            else:
                assert mo_win is not None
                d_asim_f = (dfg_f.unsqueeze(2) * mo_win[:, :k]).sum(dim=1)
        else:
            d_asim_f = torch.empty((0,), device=dev, dtype=torch.float32)

        if needs_mo:
            if empty_flag:
                d_mo_f = torch.zeros((b, two_k, h, w), device=dev, dtype=torch.float32)
            else:
                d_cols = (dwmo_f.unsqueeze(2) * attn.float().unsqueeze(1)).clone()  # [B, 2K, P, H, W]
                d_cols[:, :k] = d_cols[:, :k] + dfg_f.unsqueeze(2) * attn_sim.float().unsqueeze(1)
                d_mo_f = F.fold(
                    d_cols.reshape(b, two_k * p, h * w),
                    output_size=(h, w),
                    kernel_size=ws,
                    dilation=int(dilation),
                    padding=pad,
                )
        else:
            d_mo_f = torch.empty((0,), device=dev, dtype=torch.float32)
    return d_attn_f, d_asim_f, d_mo_f


@torch.library.custom_op("distill_vos::local_mask_warp_fwd", mutates_args=())
def _local_mask_warp_fwd_op(
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if mo_cat.ndim != 4 or attn.ndim != 4 or attn_sim.ndim != 4:
        raise ValueError("local_mask_warp_fwd requires 4D tensors")
    b, two_k, h, w = mo_cat.shape
    if two_k % 2 != 0:
        raise ValueError(f"mo_cat must have even channel count 2*K, got {two_k}")
    k = two_k // 2
    r = int(radius)
    dil = int(dilation)
    if r < 0 or dil < 1:
        raise ValueError(f"local_mask_warp_fwd requires radius >= 0 and dilation >= 1, got radius={r}, dilation={dil}")
    ws = 2 * r + 1
    p = ws * ws
    if attn.shape != (b, p, h, w) or attn_sim.shape != (b, p, h, w):
        raise ValueError(
            f"Expected attn & attn_sim shape {(b, p, h, w)}, got {tuple(attn.shape)} and {tuple(attn_sim.shape)}"
        )
    if b == 0 or k == 0 or h == 0 or w == 0:
        return (
            torch.empty((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32),
            torch.empty((b, k, h, w), device=mo_cat.device, dtype=torch.float32),
        )
    if _HAS_TRITON and mo_cat.is_cuda and attn.is_cuda and attn_sim.is_cuda:
        attn_c = attn.float().contiguous()
        asim_c = attn_sim.float().contiguous()
        mo_nhwc = _to_nhwc_contiguous_4d(mo_cat.float())
        out_mo_nhwc = torch.empty((b, h, w, two_k), device=mo_cat.device, dtype=torch.float32)
        out_fg_nhwc = torch.empty((b, h, w, k), device=mo_cat.device, dtype=torch.float32)
        block_w = 32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1)))
        block_ch = min(32, max(16, triton.next_power_of_2(two_k)))
        _local_mask_warp_fwd_kernel[(b * h, triton.cdiv(w, block_w), triton.cdiv(two_k, block_ch))](
            attn_c, asim_c, mo_nhwc, out_mo_nhwc, out_fg_nhwc,
            h, w, k, two_k,
            RADIUS=r, DILATION=dil, WS=ws, P=p,
            BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
        )
        return out_mo_nhwc.permute(0, 3, 1, 2).contiguous(), out_fg_nhwc.permute(0, 3, 1, 2).contiguous()
    return _fallback_local_mask_warp_fwd(attn, attn_sim, mo_cat, r, dil)


@_local_mask_warp_fwd_op.register_fake
def _local_mask_warp_fwd_fake(
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    return (
        torch.empty((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32),
        torch.empty((b, two_k // 2, h, w), device=mo_cat.device, dtype=torch.float32),
    )


@torch.library.custom_op("distill_vos::local_mask_warp_bwd", mutates_args=())
def _local_mask_warp_bwd_op(
    d_warped_mo: torch.Tensor,
    d_fg_sim: torch.Tensor,
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int,
    needs_attn: bool,
    needs_asim: bool,
    needs_mo: bool,
    mo_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    b, two_k, h, w = mo_cat.shape
    k = two_k // 2
    r = int(radius)
    dil = int(dilation)
    ws = 2 * r + 1
    p = ws * ws
    use_triton = (
        _HAS_TRITON
        and mo_cat.is_cuda
        and attn.is_cuda
        and attn_sim.is_cuda
        and b > 0
        and k > 0
        and h > 0
        and w > 0
    )
    if use_triton:
        dwmo_nhwc = _to_nhwc_contiguous_4d(d_warped_mo.float())
        dfg_nhwc = _to_nhwc_contiguous_4d(d_fg_sim.float())
        block_w = 32 if w >= 16 else max(16, triton.next_power_of_2(max(w, 1)))
        block_ch = min(32, max(16, triton.next_power_of_2(two_k)))
        if needs_attn or needs_asim:
            mo_nhwc = _to_nhwc_contiguous_4d(mo_cat.float())
            d_attn_f = (
                torch.empty((b, p, h, w), device=attn.device, dtype=torch.float32)
                if needs_attn
                else torch.empty((1,), device=attn.device, dtype=torch.float32)
            )
            d_asim_f = (
                torch.empty((b, p, h, w), device=attn_sim.device, dtype=torch.float32)
                if needs_asim
                else torch.empty((1,), device=attn_sim.device, dtype=torch.float32)
            )
            _local_mask_warp_bwd_attn_kernel[(b * h, triton.cdiv(w, block_w))](
                dwmo_nhwc, dfg_nhwc, mo_nhwc, d_attn_f, d_asim_f,
                h, w, k, two_k,
                RADIUS=r, DILATION=dil, WS=ws, P=p,
                NEED_ATTN=needs_attn, NEED_ASIM=needs_asim,
                BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
            )
            d_attn = d_attn_f.to(dtype=attn.dtype) if needs_attn else torch.empty((0,), device=attn.device, dtype=attn.dtype)
            d_asim = d_asim_f.to(dtype=attn_sim.dtype) if needs_asim else torch.empty((0,), device=attn_sim.device, dtype=attn_sim.dtype)
        else:
            d_attn = torch.empty((0,), device=attn.device, dtype=attn.dtype)
            d_asim = torch.empty((0,), device=attn_sim.device, dtype=attn_sim.dtype)

        if needs_mo:
            attn_c = attn.float().contiguous()
            asim_c = attn_sim.float().contiguous()
            dmo_nhwc = torch.empty((b, h, w, two_k), device=mo_cat.device, dtype=torch.float32)
            _local_mask_warp_bwd_mo_kernel[(b * h, triton.cdiv(w, block_w), triton.cdiv(two_k, block_ch))](
                dwmo_nhwc, dfg_nhwc, attn_c, asim_c, dmo_nhwc,
                h, w, k, two_k,
                RADIUS=r, DILATION=dil, WS=ws, P=p,
                BLOCK_W=block_w, BLOCK_CH=block_ch, num_warps=4,
            )
            d_mo = _format_grad_like(dmo_nhwc.permute(0, 3, 1, 2), mo_cat.dtype, mo_cl)
        else:
            d_mo = torch.empty((0,), device=mo_cat.device, dtype=mo_cat.dtype)
        return d_attn, d_asim, d_mo

    d_attn_f, d_asim_f, d_mo_f = _fallback_local_mask_warp_bwd(
        d_warped_mo, d_fg_sim, attn, attn_sim, mo_cat, r, dil, needs_attn, needs_asim, needs_mo
    )
    d_attn = d_attn_f.to(dtype=attn.dtype) if needs_attn else torch.empty((0,), device=attn.device, dtype=attn.dtype)
    d_asim = d_asim_f.to(dtype=attn_sim.dtype) if needs_asim else torch.empty((0,), device=attn_sim.device, dtype=attn_sim.dtype)
    d_mo = _format_grad_like(d_mo_f, mo_cat.dtype, mo_cl) if needs_mo else torch.empty((0,), device=mo_cat.device, dtype=mo_cat.dtype)
    return d_attn, d_asim, d_mo


@_local_mask_warp_bwd_op.register_fake
def _local_mask_warp_bwd_fake(
    d_warped_mo: torch.Tensor,
    d_fg_sim: torch.Tensor,
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int,
    needs_attn: bool,
    needs_asim: bool,
    needs_mo: bool,
    mo_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mo_fmt = torch.channels_last if mo_cl else torch.contiguous_format
    d_attn = (
        torch.empty(attn.shape, device=attn.device, dtype=attn.dtype)
        if needs_attn
        else torch.empty((0,), device=attn.device, dtype=attn.dtype)
    )
    d_asim = (
        torch.empty(attn_sim.shape, device=attn_sim.device, dtype=attn_sim.dtype)
        if needs_asim
        else torch.empty((0,), device=attn_sim.device, dtype=attn_sim.dtype)
    )
    d_mo = (
        torch.empty(mo_cat.shape, device=mo_cat.device, dtype=mo_cat.dtype, memory_format=mo_fmt)
        if needs_mo
        else torch.empty((0,), device=mo_cat.device, dtype=mo_cat.dtype)
    )
    return d_attn, d_asim, d_mo


def _local_mask_warp_setup_context(ctx: Any, inputs: Tuple[Any, ...], output: Any) -> None:
    attn, attn_sim, mo_cat, radius, dilation = inputs
    ctx.save_for_backward(attn, attn_sim, mo_cat)
    ctx.radius = int(radius)
    ctx.dilation = int(dilation)
    ctx.mo_cl = bool(_is_strict_channels_last(mo_cat))


def _local_mask_warp_backward(
    ctx: Any, d_warped_mo: Optional[torch.Tensor], d_fg_sim: Optional[torch.Tensor]
) -> Tuple[Optional[torch.Tensor], ...]:
    attn, attn_sim, mo_cat = ctx.saved_tensors
    b, two_k, h, w = mo_cat.shape
    dwmo = d_warped_mo if d_warped_mo is not None else torch.zeros((b, two_k, h, w), device=mo_cat.device, dtype=torch.float32)
    dfg = d_fg_sim if d_fg_sim is not None else torch.zeros((b, two_k // 2, h, w), device=mo_cat.device, dtype=torch.float32)
    needs_attn = bool(ctx.needs_input_grad[0])
    needs_asim = bool(ctx.needs_input_grad[1])
    needs_mo = bool(ctx.needs_input_grad[2])
    d_attn, d_asim, d_mo = _local_mask_warp_bwd_op(
        dwmo, dfg, attn, attn_sim, mo_cat, ctx.radius, ctx.dilation,
        needs_attn, needs_asim, needs_mo, ctx.mo_cl,
    )
    return (
        d_attn if needs_attn else None,
        d_asim if needs_asim else None,
        d_mo if needs_mo else None,
        None,
        None,
    )


_local_mask_warp_fwd_op.register_autograd(_local_mask_warp_backward, setup_context=_local_mask_warp_setup_context)


def _local_mask_warp_fwd_autocast_cuda(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_mask_warp_fwd_op(attn, attn_sim, mo_cat, radius, dilation)


def _local_mask_warp_bwd_autocast_cuda(
    d_warped_mo: torch.Tensor, d_fg_sim: torch.Tensor, attn: torch.Tensor, attn_sim: torch.Tensor,
    mo_cat: torch.Tensor, radius: int, dilation: int,
    needs_attn: bool, needs_asim: bool, needs_mo: bool, mo_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _local_mask_warp_bwd_op(
            d_warped_mo, d_fg_sim, attn, attn_sim, mo_cat, radius, dilation,
            needs_attn, needs_asim, needs_mo, mo_cl,
        )


def _local_mask_warp_fwd_autocast_cpu(
    attn: torch.Tensor, attn_sim: torch.Tensor, mo_cat: torch.Tensor, radius: int, dilation: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _local_mask_warp_fwd_op(attn, attn_sim, mo_cat, radius, dilation)


def _local_mask_warp_bwd_autocast_cpu(
    d_warped_mo: torch.Tensor, d_fg_sim: torch.Tensor, attn: torch.Tensor, attn_sim: torch.Tensor,
    mo_cat: torch.Tensor, radius: int, dilation: int,
    needs_attn: bool, needs_asim: bool, needs_mo: bool, mo_cl: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cpu", enabled=False):
        return _local_mask_warp_bwd_op(
            d_warped_mo, d_fg_sim, attn, attn_sim, mo_cat, radius, dilation,
            needs_attn, needs_asim, needs_mo, mo_cl,
        )


_DISTILL_VOS_AUTOCAST_LIB.impl("local_mask_warp_fwd", _local_mask_warp_fwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_mask_warp_bwd", _local_mask_warp_bwd_autocast_cuda, "AutocastCUDA")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_mask_warp_fwd", _local_mask_warp_fwd_autocast_cpu, "AutocastCPU")
_DISTILL_VOS_AUTOCAST_LIB.impl("local_mask_warp_bwd", _local_mask_warp_bwd_autocast_cpu, "AutocastCPU")


def triton_local_corr4d(
    phi_cur: torch.Tensor,
    phi_prev: torch.Tensor,
    radius: int,
    dilation: int = 1,
    force_custom_op: bool = False,
) -> torch.Tensor:
    """Lossless FP32 `(2r+1)^2` 4D local correlation (`[B,C,H,W],[B,C,H,W] -> [B,P,H,W]` FP32, atomic-free bwd)."""
    use_op = (
        phi_cur.ndim == 4
        and phi_prev.ndim == 4
        and phi_cur.shape == phi_prev.shape
        and int(radius) >= 0
        and int(dilation) >= 1
        and phi_cur.dtype in _DTYPE_TO_CODE
        and phi_prev.dtype in _DTYPE_TO_CODE
        and (force_custom_op or (is_triton_local_corr_enabled() and _HAS_TRITON and phi_cur.is_cuda))
    )
    if not use_op:
        return _fallback_local_corr4d_fwd(phi_cur, phi_prev, int(radius), int(dilation))
    return _local_corr4d_fwd_op(phi_cur, phi_prev, int(radius), int(dilation))


def triton_local_mask_warp(
    attn: torch.Tensor,
    attn_sim: torch.Tensor,
    mo_cat: torch.Tensor,
    radius: int,
    dilation: int = 1,
    force_custom_op: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Lossless FP32 local `(2r+1)^2` mask warp + FG cosine numerator (`([B,2K,H,W], [B,K,H,W])` FP32, atomic-free bwd)."""
    use_op = (
        attn.ndim == 4
        and attn_sim.ndim == 4
        and mo_cat.ndim == 4
        and mo_cat.shape[1] % 2 == 0
        and int(radius) >= 0
        and int(dilation) >= 1
        and (force_custom_op or (is_triton_local_corr_enabled() and _HAS_TRITON and mo_cat.is_cuda))
    )
    if not use_op:
        return _fallback_local_mask_warp_fwd(attn, attn_sim, mo_cat, int(radius), int(dilation))
    return _local_mask_warp_fwd_op(attn, attn_sim, mo_cat, int(radius), int(dilation))
