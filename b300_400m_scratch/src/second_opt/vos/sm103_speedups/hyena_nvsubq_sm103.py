"""NVIDIA nvSubquadratic speedups & numerical fixes for HyenaND3D on Blackwell (sm_103 / B300 / GB300).

Incorporates verified improvements from ``NVIDIA-BioNeMo/nvSubquadratic`` (and
``subquadratic-ops-torch`` >= 0.3.1) into our ``HyenaND3D`` factorized ``2d_plus_1d``
pipeline while preserving 100% backward compatibility and graceful fallback when
``subquadratic_ops_torch`` is not installed:

1. **Inward-Recovery Boundary Clamp (``clamp_with_inward_grad``):**
   Pure-functional autograd clamp (zero ``.data`` mutation, ``torch.compile`` /
   DDP / CUDA-graph safe) that matches ``x.clamp(lo, hi)`` in forward, blocks
   outward boundary drift in backward, and passes inward recovery gradients so
   clamped ``omega_0_scale``, ``std_param``, and ``std_t`` channels are never
   permanently trapped at bounds.

2. **Zero-Transpose ``BTCHW`` + Center-Tap-Absorbed ``fused_fft_conv2d`` (2D Spatial):**
   - Seam 1 (``hyena_q3_pre_fft_btchw``) emits ``z`` directly in ``[B, T, C, H, W]``
     (zero-copy ``[B*T, C, H, W]`` for cuFFTDx ``fused_fft_conv2d``).
   - Center-tap shortcut absorption (``k_eff[:, crop_h, crop_w] += shortcut``) fused
     with ``group_size`` expansion + ``pad = fft_size // 2 - crop`` realignment in one
     0-spill Triton kernel (eliminates 6 HBM shortcut kernels and gives single-rounding
     FP32 internal accuracy, strictly improving over separate BF16 shortcut addition).
   - Seam 2 (``hyena_q3_post_fft_btchw`` & ``hyena_q3_post_fft_mxfp8_wo_btchw``) reads
     ``h_hw`` directly from ``[B, T, C, H, W]`` into Tensor-Core ``conv1d_t`` + fused
     outer gate + RMSNorm (+ optional fused MXFP8 ``wo``) with ZERO layout transposes.
   - Eval-mode ``fused_rfft2d_fwd`` spectrum caching (``nvsubq_build_eval_kf`` +
     ``nvsubq_eval_fftconv2d_btchw``) runs a single cuFFTDx kernel per layer.
   - Empirically guarded dispatch (``nvsubq_fft2d_eligible``): activates ONLY on shapes
     where ``fused_fft_conv2d`` beats our Triton / Wave-10 Toeplitz kernels (``H, W <= 32``
     and ``60 <= H, W <= 64`` on ``SM >= 9.0``, shared ``Bk == 1``, BF16/FP16,
     ``allow_reduced_precision=True``); keeps Wave-10 for ``40x40 / 48x48 / 56x56`` and
     keeps Triton for FiLM (``Bk > 1``).

3. **Accelerated Long-Horizon 1D-T Temporal Conv (``T > 32``, ``nvsubq_conv1d_t_long``):**
   Replaces the ``_conv1d_t_pytorch`` fallback for ``T > 32`` with:
   - ``explicit_conv1d`` (cc 10.x Toeplitz-GEMM) / ``fft_conv1d`` for bidirectional
     (``10x–48x`` speedup at ``T=64..256``),
   - ``fft_causal_conv1d`` for causal (``2.4x–25x`` speedup at ``T=64..256``),
   with lag-0 temporal shortcut absorption and ``allow_reduced_precision=False`` FP32 mode.

Environment controls:
  - ``SECOND_HYENA_NVSUBQ=0`` disables all ``subquadratic_ops_torch`` acceleration and
    restores the prior Triton/Wave-10/PyTorch dispatch verbatim (useful for A/B sweeps).
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# Feature Toggle & Compiled Kernel Spill Registry
# =============================================================================

_NVSUBQ_ENABLED: bool = os.environ.get("SECOND_HYENA_NVSUBQ", "1") != "0"
_NVSUBQ_COMPILED_KERNELS: dict[str, Any] = {}


def is_nvsubq_enabled() -> bool:
    return _NVSUBQ_ENABLED


def set_nvsubq_enabled(enabled: bool) -> bool:
    """Programmatically toggle nvSubquadratic subq_ops dispatch (returns previous state)."""
    global _NVSUBQ_ENABLED
    prev = _NVSUBQ_ENABLED
    _NVSUBQ_ENABLED = bool(enabled)
    return prev


def _record_nvsubq_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _NVSUBQ_COMPILED_KERNELS[name] = compiled


# =============================================================================
# 1. Pure-Functional Inward-Recovery Boundary Clamp (Compile/DDP/CUDA-Graph Safe)
# =============================================================================


class _InwardClampFn(torch.autograd.Function):
    """Functional clamp with inward-recovery boundary gradients (zero .data mutation)."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
        ctx.save_for_backward(x)
        ctx.lo = float(lo)
        ctx.hi = float(hi)
        return x.clamp(min=lo, max=hi)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):
        (x,) = ctx.saved_tensors
        lo, hi = ctx.lo, ctx.hi
        if lo >= hi:
            return torch.zeros_like(grad_out), None, None
        # Gradient descent steps p <- p - lr * g:
        #   - interior (lo < x < hi): pass g verbatim
        #   - at/below lo: pass g only when g < 0 (pulls x upward into (lo, hi))
        #   - at/above hi: pass g only when g > 0 (pulls x downward into (lo, hi))
        allow = ((x > lo) & (x < hi)) | ((x <= lo) & (grad_out < 0)) | ((x >= hi) & (grad_out > 0))
        return torch.where(allow, grad_out, torch.zeros_like(grad_out)), None, None


def clamp_with_inward_grad(x: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """Clamp ``x`` to ``[lo, hi]`` while allowing inward recovery gradients at bounds."""
    if torch.is_grad_enabled() and x.requires_grad:
        return _InwardClampFn.apply(x, float(lo), float(hi))
    return x.clamp(min=float(lo), max=float(hi))


# =============================================================================
# 2. Lazy Optional Loader & Architecture/Crossover Guards for subquadratic_ops_torch
# =============================================================================

FUSED_FFT_SIZE_128_MIN_ARCH: tuple[int, int] = (9, 0)
_FUSED_FFT_SIZES: tuple[int, ...] = (8, 16, 32, 64, 128)
_EXPLICIT_CONV1D_CAPABILITY_MAJOR: int = 10
_EXPLICIT_CONV1D_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)

_SUBQ_PROBED: bool = False
_SUBQ_AVAILABLE: bool = False
_SUBQ_FUSED_FFT_CONV2D: Any = None
_SUBQ_FUSED_RFFT2D_FWD: Any = None
_SUBQ_FUSED_FFT_CONV2D_FWD: Any = None
_SUBQ_FFT_CONV1D: Any = None
_SUBQ_FFT_CAUSAL_CONV1D: Any = None
_SUBQ_EXPLICIT_CONV1D: Any = None
_SUBQ_EXPLICIT_CONV1D_SEQ_LENS: frozenset[int] = frozenset()


def load_subq_ops_kernels() -> bool:
    """Import & register all ``subquadratic_ops_torch`` custom ops upfront.

    Safe to call when ``subquadratic_ops_torch`` is not installed (returns ``False``).
    Calling this before ``torch.compile`` FX cache restoration guarantees all
    ``torch.ops.subquadratic_ops_torch.*`` namespaces are registered (matching
    ``nvSubquadratic``'s ``load_fused_fft_conv2d`` / ``load_conv1d_kernels`` contract).
    """
    global _SUBQ_PROBED, _SUBQ_AVAILABLE
    global _SUBQ_FUSED_FFT_CONV2D, _SUBQ_FUSED_RFFT2D_FWD, _SUBQ_FUSED_FFT_CONV2D_FWD
    global _SUBQ_FFT_CONV1D, _SUBQ_FFT_CAUSAL_CONV1D
    global _SUBQ_EXPLICIT_CONV1D, _SUBQ_EXPLICIT_CONV1D_SEQ_LENS

    if _SUBQ_PROBED:
        return _SUBQ_AVAILABLE
    _SUBQ_PROBED = True
    try:
        from subquadratic_ops_torch.fft_causal_conv1d import fft_causal_conv1d
        from subquadratic_ops_torch.fft_conv1d import fft_conv1d
        from subquadratic_ops_torch.fused_fft_conv2d import (
            fused_fft_conv2d,
            fused_fft_conv2d_fwd,
            fused_rfft2d_fwd,
        )

        _SUBQ_FUSED_FFT_CONV2D = fused_fft_conv2d
        _SUBQ_FUSED_RFFT2D_FWD = fused_rfft2d_fwd
        _SUBQ_FUSED_FFT_CONV2D_FWD = fused_fft_conv2d_fwd
        _SUBQ_FFT_CONV1D = fft_conv1d
        _SUBQ_FFT_CAUSAL_CONV1D = fft_causal_conv1d
        try:
            from subquadratic_ops_torch.experimental.explicit_conv1d import (
                explicit_conv1d,
                supported_seq_lens,
            )

            _SUBQ_EXPLICIT_CONV1D = explicit_conv1d
            _SUBQ_EXPLICIT_CONV1D_SEQ_LENS = frozenset(int(s) for s in supported_seq_lens())
        except Exception:
            _SUBQ_EXPLICIT_CONV1D = None
            _SUBQ_EXPLICIT_CONV1D_SEQ_LENS = frozenset()
        _SUBQ_AVAILABLE = True
    except Exception:
        _SUBQ_AVAILABLE = False
    return _SUBQ_AVAILABLE


def has_subq_ops() -> bool:
    """Return True iff ``subquadratic_ops_torch`` (>= 0.3.0 fused 2D + 1D) is importable."""
    return load_subq_ops_kernels()


def _next_pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


def resolve_fused_fft_size(h: int, w: int, kh: int, kw: int) -> int | None:
    """Return smallest admissible cuFFTDx tile size in {8, 16, 32, 64, 128}, or None."""
    needed_half = max(int(h), int(w), -(-int(kh) // 2), -(-int(kw) // 2))
    tile = 2 * _next_pow2(needed_half)
    if tile > 128:
        return None
    return max(tile, 8)


@torch._dynamo.assume_constant_result
def _device_capability(device_index: int) -> tuple[int, int]:
    if not torch.cuda.is_available():
        return (0, 0)
    ndev = torch.cuda.device_count()
    if ndev <= 0:
        return (0, 0)
    idx = int(device_index) if 0 <= int(device_index) < ndev else 0
    return tuple(int(v) for v in torch.cuda.get_device_capability(idx))


@torch._dynamo.assume_constant_result
def _device_has_explicit_conv1d(device_index: int) -> bool:
    return _device_capability(device_index)[0] == _EXPLICIT_CONV1D_CAPABILITY_MAJOR


@functools.lru_cache(maxsize=None)
def _explicit_conv1d_applies(device_index: int, dtype: torch.dtype, seq_len: int, kernel_len: int) -> bool:
    return (
        _SUBQ_EXPLICIT_CONV1D is not None
        and _device_has_explicit_conv1d(device_index)
        and dtype in _EXPLICIT_CONV1D_DTYPES
        and seq_len in _SUBQ_EXPLICIT_CONV1D_SEQ_LENS
        and kernel_len <= 2 * seq_len
    )


def nvsubq_fft2d_eligible(
    h: int,
    w: int,
    kh: int,
    kw: int,
    crop_h: int,
    crop_w: int,
    batch_size: int,
    num_frames: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    channels: int = 0,
    bk: int = 1,
    allow_reduced_precision: bool = True,
    is_eval_cached: bool = False,
) -> int | None:
    """Return cuFFTDx ``fft_size`` if ``fused_fft_conv2d`` beats Triton/Wave-10, else ``None``.

    Empirical Blackwell (GB300 sm_103) crossover policy:
      - ``tile <= 64`` (``max(H, W) <= 32``):
        * Training / uncached: always wins (``1.15x–2.68x`` across ``16^2..32^2``;
          ``1.21x–1.30x`` even over Gluon ``tcgen05`` ``fft64``).
        * Eval cached: wins full-layer when ``B * T * C >= 32768`` (``400M W=16``: ``1.18x``);
          smaller eval volumes (e.g. ``128M W=16`` or ``B*T=1``) keep ultra-low-latency ``nyq64``.
      - ``tile == 128`` (``32 < max(H, W) <= 64``, requires ``SM >= 9.0``):
        * Wins for ``H >= 60 and W >= 60`` (``1.49x`` train / ``1.26x–2.55x`` eval at ``64^2``).
        * ``40^2 / 48^2 / 52^2 / 56^2`` keep Wave-10 Toeplitz (avoids 128x128 tile padding tax).
      - FiLM per-sample kernels (``bk > 1``), FP32 inputs, or ``allow_reduced_precision=False``
        return ``None`` so our existing exact paths handle them.
    """
    if not (_NVSUBQ_ENABLED and allow_reduced_precision and bk == 1):
        return None
    if device.type != "cuda" or (not torch.cuda.is_available()) or dtype not in (torch.bfloat16, torch.float16):
        return None
    if not has_subq_ops():
        return None

    tile = resolve_fused_fft_size(h, w, kh, kw)
    if tile is None:
        return None

    half = tile // 2
    pad_h = half - int(crop_h)
    pad_w = half - int(crop_w)
    if pad_h < 0 or pad_w < 0 or (int(kh) + pad_h) > tile or (int(kw) + pad_w) > tile:
        return None
    if not (0 <= int(crop_h) < int(kh) and 0 <= int(crop_w) < int(kw)):
        return None

    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    if tile == 128:
        if _device_capability(dev_idx) < FUSED_FFT_SIZE_128_MIN_ARCH:
            return None
        if h < 60 or w < 60:
            return None
    else:
        if is_eval_cached:
            if int(channels) > 0:
                if (int(batch_size) * int(num_frames) * int(channels)) < 32768:
                    return None
            elif (int(batch_size) * int(num_frames)) < 4:
                return None
    return tile


def nvsubq_conv1d_t_eligible(
    num_frames: int,
    kernel_len: int,
    bk: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    causal: bool,
) -> bool:
    """Return True iff ``subquadratic_ops_torch`` 1D-T long conv handles ``T > 32``."""
    if not (_NVSUBQ_ENABLED and bk == 1 and int(num_frames) > 32):
        return False
    if device.type != "cuda" or (not torch.cuda.is_available()) or dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if not has_subq_ops():
        return False
    if causal:
        return int(kernel_len) == int(num_frames)
    # Non-causal fft_conv1d caps: L <= 8192 on SM90-SM11x, L <= 4096 on SM8x/SM12x (for K=2L-1)
    if int(kernel_len) > 2 * int(num_frames):
        return False
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    major, _ = _device_capability(dev_idx)
    max_t = 8192 if 9 <= major < 12 else 4096
    return int(num_frames) <= max_t


# =============================================================================
# 3. Zero-Spill Triton Kernels (Absorbed Kernel Prep + BTCHW Seam 1 & Seam 2)
# =============================================================================

_DTYPE_TO_CODE: dict[torch.dtype, int] = {
    torch.float32: 0,
    torch.bfloat16: 1,
    torch.float16: 2,
}
_CODE_TO_DTYPE: dict[int, torch.dtype] = {v: k for k, v in _DTYPE_TO_CODE.items()}


if _HAS_TRITON:

    @triton.jit
    def _nvsubq_prep_k2d_absorbed_kernel(
        k_ptr,          # [C_k, KH, KW]
        sc_ptr,         # [C]
        out_ptr,        # [C, OH, OW]
        C, C_k, KH, KW, OH, OW,
        PAD_H, PAD_W, CENTER_H, CENTER_W,
        GROUP_SIZE: tl.constexpr,
        BLOCK_HW: tl.constexpr,
    ):
        """Fused group expansion + top/left crop-realignment pad + center-tap shortcut absorption."""
        pid_hw = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)

        KH64 = tl.full((), KH, tl.int64)
        KW64 = tl.full((), KW, tl.int64)
        OH64 = tl.full((), OH, tl.int64)
        OW64 = tl.full((), OW, tl.int64)
        PAD_H64 = tl.full((), PAD_H, tl.int64)
        PAD_W64 = tl.full((), PAD_W, tl.int64)
        CH64 = tl.full((), CENTER_H, tl.int64)
        CW64 = tl.full((), CENTER_W, tl.int64)

        ck = pid_c // GROUP_SIZE
        sc_val = tl.load(sc_ptr + pid_c).to(tl.float32)

        idx = pid_hw * BLOCK_HW + tl.arange(0, BLOCK_HW).to(tl.int64)
        total_hw = OH64 * OW64
        in_bounds = idx < total_hw
        oh = idx // OW64
        ow = idx % OW64

        in_k = (
            in_bounds
            & (oh >= PAD_H64)
            & (oh < PAD_H64 + KH64)
            & (ow >= PAD_W64)
            & (ow < PAD_W64 + KW64)
        )
        kh = tl.where(in_k, oh - PAD_H64, 0)
        kw = tl.where(in_k, ow - PAD_W64, 0)
        k_off = ck * (KH64 * KW64) + kh * KW64 + kw
        val = tl.load(k_ptr + k_off, mask=in_k, other=0.0).to(tl.float32)

        is_center = in_bounds & (oh == CH64) & (ow == CW64)
        val = tl.where(is_center, val + sc_val, val)
        tl.store(out_ptr + pid_c * total_hw + idx, val, mask=in_bounds)

    @triton.jit
    def _nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        z_ptr,                          # [B*T, C, S] (BTCHW unnorm output!)
        ql2_part_ptr,                   # [B, T, S, n_c] FP32
        u2_part_ptr,                    # [B, T, S, n_c] FP32
        T, S, C, n_c,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused dwconv1d_t(Q, K) + q*silu(k) -> BTCHW [B*T, C, S] + partial norms."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        qv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        kv = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if (t0 >= 0) & (t0 < T64):
            off = (b * T64 + t0) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq0[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk0[None, :]
        if (t1 >= 0) & (t1 < T64):
            off = (b * T64 + t1) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq1[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk1[None, :]
        if (t2 >= 0) & (t2 < T64):
            off = (b * T64 + t2) * SC64 + sc
            qv += tl.load(qs_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtq2[None, :]
            kv += tl.load(ks_ptr + off, mask=m_sc, other=0.0).to(tl.float32) * wtk2[None, :]

        uv = qv * (kv * tl.sigmoid(kv))
        z_off = (pid_bt * C64 + c_offs[:, None]) * S64 + s_offs[None, :]
        tl.store(z_ptr + z_off, tl.trans(uv), mask=m_cs)
        p_off = (pid_bt * S64 + s_offs) * n_c + pid_c
        tl.store(ql2_part_ptr + p_off, tl.sum(tl.where(m_sc, qv * qv, 0.0), axis=1), mask=sm)
        tl.store(u2_part_ptr + p_off, tl.sum(tl.where(m_sc, uv * uv, 0.0), axis=1), mask=sm)

    @triton.jit
    def _nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        inw_ptr,                        # [C]
        dz_ptr,                         # [B, T, C, S] (BTCHW!)
        inv_ql2_ptr, rstd_ptr,          # [B, T*S] FP32
        crms_ptr, dotq_ptr,             # [B, T*S] FP32
        dqs_ptr, dks_ptr,               # [B, T, S, C]
        dwt_part_ptr,                   # [B * n_s, 2, 3, C] FP32
        dinw_part_ptr,                  # [B * n_s, C] FP32
        T, S, C, n_s,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass zero-spill QK inner_gate + dw1d_t bwd reading dz directly from BTCHW [B, T, C, S]."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        CS64 = C64 * S64
        TS64 = T64 * S64
        b_sc_base = pid_b * T64 * SC64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        sm = s_offs < S64
        cm = c_offs < C64
        m_sc = sm[:, None] & cm[None, :]
        m_cs = cm[:, None] & sm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        wtq0 = tl.load(wt_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq1 = tl.load(wt_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtq2 = tl.load(wt_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk0 = tl.load(wt_ptr + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk1 = tl.load(wt_ptr + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wtk2 = tl.load(wt_ptr + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        inw = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)

        dz_b_base = pid_b * T64 * CS64 + c_offs[:, None] * S64 + s_offs[None, :]
        stat_b_base = pid_b * TS64 + s_offs

        dwq0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwq2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dwk2 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dinw = tl.zeros((BLOCK_C,), dtype=tl.float32)

        adqs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adqs_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        adks_cur = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

        if T_SHIFT == 1:
            qs_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_prev = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_cur = tl.load(qs_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)
            ks_cur = tl.load(ks_ptr + b_sc_base + sc, mask=m_sc, other=0.0).to(tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                if t + 1 < T:
                    nxt = b_sc_base + (t64 + 1) * SC64 + sc
                    qs_next = tl.load(qs_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                    ks_next = tl.load(ks_ptr + nxt, mask=m_sc, other=0.0).to(tl.float32)
                else:
                    qs_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
                    ks_next = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

                qv = qs_prev * wtq0[None, :] + qs_cur * wtq1[None, :] + qs_next * wtq2[None, :]
                kv = ks_prev * wtk0[None, :] + ks_cur * wtk1[None, :] + ks_next * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * CS64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_prev, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_next, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_prev, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_next, 0.0), axis=0)

                if t > 0:
                    em = b_sc_base + (t64 - 1) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_prev, qs_cur = qs_cur, qs_next
                ks_prev, ks_cur = ks_cur, ks_next

            em = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em, adqs_prev, mask=m_sc)
            tl.store(dks_ptr + em, adks_prev, mask=m_sc)
        else:
            qs_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            qs_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m2 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            ks_m1 = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)

            for t in range(0, T):
                t64 = tl.full((), 1, tl.int64) * t
                cur = b_sc_base + t64 * SC64 + sc
                qs_cur = tl.load(qs_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)
                ks_cur = tl.load(ks_ptr + cur, mask=m_sc, other=0.0).to(tl.float32)

                qv = qs_m2 * wtq0[None, :] + qs_m1 * wtq1[None, :] + qs_cur * wtq2[None, :]
                kv = ks_m2 * wtk0[None, :] + ks_m1 * wtk1[None, :] + ks_cur * wtk2[None, :]

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * CS64, mask=m_cs, other=0.0).to(tl.float32))
                so = stat_b_base + t64 * S64
                iq = tl.load(inv_ql2_ptr + so, mask=sm, other=0.0)
                rs = tl.load(rstd_ptr + so, mask=sm, other=0.0)
                cr = tl.load(crms_ptr + so, mask=sm, other=0.0)
                dq_s = tl.load(dotq_ptr + so, mask=sm, other=0.0)

                sig = tl.sigmoid(kv)
                sk = kv * sig
                qh = qv * iq[:, None]
                uh = qh * sk * rs[:, None]
                dinw += tl.sum(tl.where(m_sc, dz_sc * uh, 0.0), axis=0)
                du = (dz_sc * inw[None, :] - uh * cr[:, None]) * rs[:, None]
                dq_t = (du * sk - qh * dq_s[:, None]) * iq[:, None]
                dk_t = du * qh * (sig * (1.0 + kv * (1.0 - sig)))

                dwq0 += tl.sum(tl.where(m_sc, dq_t * qs_m2, 0.0), axis=0)
                dwq1 += tl.sum(tl.where(m_sc, dq_t * qs_m1, 0.0), axis=0)
                dwq2 += tl.sum(tl.where(m_sc, dq_t * qs_cur, 0.0), axis=0)
                dwk0 += tl.sum(tl.where(m_sc, dk_t * ks_m2, 0.0), axis=0)
                dwk1 += tl.sum(tl.where(m_sc, dk_t * ks_m1, 0.0), axis=0)
                dwk2 += tl.sum(tl.where(m_sc, dk_t * ks_cur, 0.0), axis=0)

                if t >= 2:
                    em = b_sc_base + (t64 - 2) * SC64 + sc
                    tl.store(dqs_ptr + em, adqs_prev + dq_t * wtq0[None, :], mask=m_sc)
                    tl.store(dks_ptr + em, adks_prev + dk_t * wtk0[None, :], mask=m_sc)
                adqs_prev = adqs_cur + dq_t * wtq1[None, :]
                adqs_cur = dq_t * wtq2[None, :]
                adks_prev = adks_cur + dk_t * wtk1[None, :]
                adks_cur = dk_t * wtk2[None, :]

                qs_m2, qs_m1 = qs_m1, qs_cur
                ks_m2, ks_m1 = ks_m1, ks_cur

            if T >= 2:
                em2 = b_sc_base + (T64 - 2) * SC64 + sc
                tl.store(dqs_ptr + em2, adqs_prev, mask=m_sc)
                tl.store(dks_ptr + em2, adks_prev, mask=m_sc)
            em1 = b_sc_base + (T64 - 1) * SC64 + sc
            tl.store(dqs_ptr + em1, adqs_cur, mask=m_sc)
            tl.store(dks_ptr + em1, adks_cur, mask=m_sc)

        prog_id = pid_b * tl.full((), n_s, tl.int64) + pid_s
        tl.store(dinw_part_ptr + prog_id * C64 + c_offs, dinw, mask=cm)
        dwt_base = prog_id * (6 * C64)
        tl.store(dwt_part_ptr + dwt_base + 0 * C64 + c_offs, dwq0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 1 * C64 + c_offs, dwq1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 2 * C64 + c_offs, dwq2, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 3 * C64 + c_offs, dwk0, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 4 * C64 + c_offs, dwk1, mask=cm)
        tl.store(dwt_part_ptr + dwt_base + 5 * C64 + c_offs, dwk2, mask=cm)

    @triton.jit
    def _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel(
        x_ptr,                          # [B, T, C, S] (BTCHW!)
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        y_ptr,                          # [B, C, T, S] (BHL for outer gate!)
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-transpose 1D-T temporal conv reading BTCHW [B, T, C, S] -> emitting BCTS [B, C, T, S]."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bc = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        T64 = tl.full((), T, tl.int64)
        CS64 = C64 * S64
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        sm = (it[:, None] < T) & (s_offs[None, :] < S64)
        x_base = (b * T64 * C64 + c) * S64
        y_base = pid_bc * T64 * S64
        x_tile = tl.load(x_ptr + x_base + it[:, None].to(tl.int64) * CS64 + s_offs[None, :], mask=sm, other=0.0).to(tl.float32)
        y_tile = tl.dot(M, x_tile, input_precision=PREC)
        tl.store(y_ptr + y_base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)

    @triton.jit
    def _nvsubq_conv1d_t_btcs_bwd_nosp_kernel(
        x_ptr,                          # [B, T, C, S] (BTCHW!)
        dy_ptr,                         # [B, C, T, S] (BCTS from outer gate bwd!)
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        dx_ptr,                         # [B, T, C, S] (BTCHW!)
        dM_out_ptr,                     # [B * C, T, T] FP32
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-split conv1d_t bwd reading x(BTCHW) + dy(BCTS) -> emitting dx(BTCHW) + exact dM."""
        pid_bc = tl.program_id(0).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        T64 = tl.full((), T, tl.int64)
        CS64 = C64 * S64
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        k_base = (bk * Ck64 + ck) * KT
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        s_c = tl.load(st_ptr + c).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)
        M_T = tl.trans(M)

        x_base = (b * T64 * C64 + c) * S64
        y_base = pid_bc * T64 * S64
        ot64 = ot[:, None].to(tl.int64)
        x_row_ptrs = x_ptr + x_base + ot64 * CS64
        dx_row_ptrs = dx_ptr + x_base + ot64 * CS64
        y_row_ptrs = dy_ptr + y_base + ot64 * S64
        t_valid = ot[:, None] < T
        dM_acc = tl.zeros((T_PAD, T_PAD), dtype=tl.float32)
        for s0 in range(0, S, BLOCK_S):
            s_offs = (tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64))[None, :]
            sm = t_valid & (s_offs < S64)
            x_tile = tl.load(x_row_ptrs + s_offs, mask=sm, other=0.0).to(tl.float32)
            dy_tile = tl.load(y_row_ptrs + s_offs, mask=sm, other=0.0).to(tl.float32)
            dx_tile = tl.dot(M_T, dy_tile, input_precision=PREC)
            tl.store(dx_row_ptrs + s_offs, dx_tile, mask=sm)
            dM_acc += tl.dot(dy_tile, tl.trans(x_tile), input_precision=PREC)

        dm_base = pid_bc * (T64 * T64)
        dm_mask = t_valid & (it[None, :] < T)
        tl.store(dM_out_ptr + dm_base + ot64 * T64 + it[None, :].to(tl.int64), dM_acc, mask=dm_mask)


# =============================================================================
# 4. Absorbed 2D Kernel Prep Custom Op + cuFFTDx 2D Spatial Conv (Train & Eval)
# =============================================================================

_NVSUBQ_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")


@torch.library.custom_op("second_opt::hyena_nvsubq_prep_k2d_fwd_v1", mutates_args=())
def _hyena_nvsubq_prep_k2d_fwd_op(
    kern_hw: torch.Tensor,      # [1, C_k, KH, KW]
    shortcut: torch.Tensor,     # [C]
    crop_h: int,
    crop_w: int,
    pad_h: int,
    pad_w: int,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    _, C_k, KH, KW = kern_hw.shape
    C = shortcut.shape[0]
    gs = C // C_k
    OH = KH + int(pad_h)
    OW = KW + int(pad_w)

    if _HAS_TRITON and kern_hw.is_cuda:
        out = torch.empty((1, C, OH, OW), device=kern_hw.device, dtype=out_dtype)
        total_hw = OH * OW
        BLOCK_HW = 512 if total_hw >= 512 else max(64, _next_pow2(total_hw))
        grid = (triton.cdiv(total_hw, BLOCK_HW), C)
        c_k = _nvsubq_prep_k2d_absorbed_kernel[grid](
            kern_hw.contiguous(),
            shortcut.contiguous(),
            out,
            C, C_k, KH, KW, OH, OW,
            int(pad_h), int(pad_w), int(pad_h) + int(crop_h), int(pad_w) + int(crop_w),
            GROUP_SIZE=gs,
            BLOCK_HW=BLOCK_HW,
            num_warps=4,
        )
        _record_nvsubq_kernel("nvsubq_prep_k2d_absorbed", c_k)
        return out

    k_fp32 = kern_hw[0].float()
    k_exp = k_fp32 if gs == 1 else k_fp32.repeat_interleave(gs, dim=0)
    out_f = torch.zeros((1, C, OH, OW), device=kern_hw.device, dtype=torch.float32)
    out_f[0, :, pad_h : pad_h + KH, pad_w : pad_w + KW] = k_exp
    out_f[0, :, pad_h + crop_h, pad_w + crop_w] += shortcut.float()
    return out_f.to(out_dtype).contiguous()


@_hyena_nvsubq_prep_k2d_fwd_op.register_fake
def _hyena_nvsubq_prep_k2d_fwd_fake(
    kern_hw: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    pad_h: int,
    pad_w: int,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
    _, _Ck, KH, KW = kern_hw.shape
    C = shortcut.shape[0]
    return torch.empty((1, C, KH + int(pad_h), KW + int(pad_w)), device=kern_hw.device, dtype=out_dtype)


def _prep_k2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    kern_hw, shortcut, crop_h, crop_w, pad_h, pad_w, _out_dtype_code = inputs
    _, C_k, KH, KW = kern_hw.shape
    C = shortcut.shape[0]
    ctx.meta = (
        C_k, C // C_k, KH, KW,
        int(crop_h), int(crop_w), int(pad_h), int(pad_w),
        kern_hw.dtype, shortcut.dtype,
    )


def _prep_k2d_bwd_dispatch(ctx: Any, dk_pad: torch.Tensor | None):
    if dk_pad is None:
        return (None,) * 7
    C_k, gs, KH, KW, crop_h, crop_w, pad_h, pad_w, k_dtype, sc_dtype = ctx.meta
    # Exact FP32 reduction across group_size (avoids BF16 accumulation loss in repeat_interleave bwd!)
    dsc = dk_pad[0, :, pad_h + crop_h, pad_w + crop_w].float().to(dtype=sc_dtype).contiguous()
    dk_valid = dk_pad[0, :, pad_h : pad_h + KH, pad_w : pad_w + KW]
    if gs == 1:
        dk_hw = dk_valid.unsqueeze(0).to(dtype=k_dtype).contiguous()
    else:
        dk_hw = (
            dk_valid.reshape(C_k, gs, KH, KW)
            .sum(dim=1, dtype=torch.float32)
            .unsqueeze(0)
            .to(dtype=k_dtype)
            .contiguous()
        )
    return dk_hw, dsc, None, None, None, None, None


_hyena_nvsubq_prep_k2d_fwd_op.register_autograd(_prep_k2d_bwd_dispatch, setup_context=_prep_k2d_setup_ctx)


def _prep_k2d_fwd_autocast(kern_hw, shortcut, crop_h, crop_w, pad_h, pad_w, out_dtype_code):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_nvsubq_prep_k2d_fwd_op(kern_hw, shortcut, crop_h, crop_w, pad_h, pad_w, out_dtype_code)


_NVSUBQ_AUTOCAST_LIB.impl("hyena_nvsubq_prep_k2d_fwd_v1", _prep_k2d_fwd_autocast, "AutocastCUDA")


def nvsubq_fused_fftconv2d_btchw(
    z_btchw: torch.Tensor,          # [B, T, C, H, W] (BF16/FP16)
    kern_hw: torch.Tensor,          # [1, C_k, KH, KW]
    shortcut: torch.Tensor,         # [C]
    crop_h: int,
    crop_w: int,
    fft_size: int,
) -> torch.Tensor:
    """Zero-transpose cuFFTDx 2D spatial conv + center-tap-absorbed shortcut on ``[B, T, C, H, W]``."""
    assert has_subq_ops(), "subquadratic_ops_torch is required for nvsubq_fused_fftconv2d_btchw"
    B, T, C, H, W = z_btchw.shape
    half = int(fft_size) // 2
    pad_h = half - int(crop_h)
    pad_w = half - int(crop_w)
    k_pad = _hyena_nvsubq_prep_k2d_fwd_op(
        kern_hw, shortcut, int(crop_h), int(crop_w), pad_h, pad_w, _DTYPE_TO_CODE[z_btchw.dtype]
    )
    z_4d = z_btchw.contiguous().view(B * T, C, H, W)
    # Disable autocast around subquadratic_ops_torch primitives so explicit native dtype is preserved cleanly
    with torch.amp.autocast("cuda", enabled=False):
        y_4d = _SUBQ_FUSED_FFT_CONV2D(z_4d, k_pad, fft_size=int(fft_size))
    return y_4d.view(B, T, C, H, W)


def nvsubq_build_eval_kf(
    kern_hw: torch.Tensor,          # [1, C_k, KH, KW]
    shortcut: torch.Tensor,         # [C]
    crop_h: int,
    crop_w: int,
    fft_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Precompute cuFFTDx frequency-domain filter ``kf`` (with shortcut absorbed) for eval caching."""
    assert has_subq_ops(), "subquadratic_ops_torch is required for nvsubq_build_eval_kf"
    half = int(fft_size) // 2
    pad_h = half - int(crop_h)
    pad_w = half - int(crop_w)
    with torch.no_grad(), torch.amp.autocast("cuda", enabled=False):
        k_pad = _hyena_nvsubq_prep_k2d_fwd_op(
            kern_hw, shortcut, int(crop_h), int(crop_w), pad_h, pad_w, _DTYPE_TO_CODE[out_dtype]
        )
        return _SUBQ_FUSED_RFFT2D_FWD(k_pad, fft_size=int(fft_size)).contiguous()


def nvsubq_eval_fftconv2d_btchw(
    z_btchw: torch.Tensor,          # [B, T, C, H, W]
    kf_cached: torch.Tensor,        # [1, C, fft_size//2 + 1, 2*fft_size]
) -> torch.Tensor:
    """Execute single-launch cached cuFFTDx 2D spatial conv on ``[B, T, C, H, W]``."""
    assert has_subq_ops(), "subquadratic_ops_torch is required for nvsubq_eval_fftconv2d_btchw"
    B, T, C, H, W = z_btchw.shape
    z_4d = z_btchw.contiguous().view(B * T, C, H, W)
    with torch.amp.autocast("cuda", enabled=False):
        y_4d = _SUBQ_FUSED_FFT_CONV2D_FWD(z_4d, kf_cached)
    return y_4d.view(B, T, C, H, W)


# =============================================================================
# 5. Accelerated Long-Horizon 1D-T Temporal Conv (T > 32, Bidir & Causal)
# =============================================================================


class _PrepAbsorbedKernel1DFn(torch.autograd.Function):
    """Expand ``[1, C_k, KT]`` -> ``[C, KT]`` + absorb lag-0 temporal ``shortcut_t`` with FP32 bwd sum."""

    @staticmethod
    def forward(
        ctx: Any,
        kern_t: torch.Tensor,       # [1, C_k, KT]
        shortcut_t: torch.Tensor,   # [C]
        lag0_idx: int,
        out_dtype_code: int,
    ) -> torch.Tensor:
        _, C_k, KT = kern_t.shape
        C = shortcut_t.shape[0]
        gs = C // C_k
        out_dtype = _CODE_TO_DTYPE[int(out_dtype_code)]
        k_fp32 = kern_t[0].float()
        k_eff = k_fp32.clone() if gs == 1 else k_fp32.repeat_interleave(gs, dim=0)
        k_eff[:, int(lag0_idx)] += shortcut_t.float()
        ctx.meta = (C_k, gs, KT, int(lag0_idx), kern_t.dtype, shortcut_t.dtype)
        return k_eff.to(dtype=out_dtype).contiguous()

    @staticmethod
    def backward(ctx: Any, dk_eff: torch.Tensor | None):
        if dk_eff is None:
            return None, None, None, None
        C_k, gs, KT, lag0_idx, k_dtype, sc_dtype = ctx.meta
        dsc = dk_eff[:, lag0_idx].float().to(dtype=sc_dtype).contiguous()
        if gs == 1:
            dk_t = dk_eff.unsqueeze(0).to(dtype=k_dtype).contiguous()
        else:
            dk_t = (
                dk_eff.reshape(C_k, gs, KT)
                .sum(dim=1, dtype=torch.float32)
                .unsqueeze(0)
                .to(dtype=k_dtype)
                .contiguous()
            )
        return dk_t, dsc, None, None


def nvsubq_conv1d_t_long(
    x: torch.Tensor,                # [B, C, T, H, W] if not is_btchw else [B, T, C, H, W]
    kern_t: torch.Tensor,           # [1, C_k, KT]
    shortcut_t: torch.Tensor,       # [C]
    *,
    causal: bool,
    allow_reduced_precision: bool = True,
    is_btchw: bool = False,
) -> torch.Tensor:
    """Accelerated 1D-T temporal conv + shortcut for ``T > 32`` returning ``[B, C, T, H, W]``.

    - Bidirectional (``causal=False``, ``KT = 2T - 1``):
      uses Blackwell ``explicit_conv1d`` (cc 10.x Toeplitz-GEMM) when eligible and
      ``allow_reduced_precision=True``, else ``fft_conv1d``.
    - Causal (``causal=True``, ``KT = T``):
      uses ``fft_causal_conv1d``.
    - When ``allow_reduced_precision=False``:
      runs the 1D conv + lag-0 shortcut in strict FP32 and rounds once to ``x.dtype``.
    """
    assert has_subq_ops(), "subquadratic_ops_torch is required for nvsubq_conv1d_t_long"
    if is_btchw:
        B, T, C, H, W = x.shape
        x_1d = x.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T).contiguous()
    else:
        B, C, T, H, W = x.shape
        x_1d = x.permute(0, 3, 4, 1, 2).reshape(B * H * W, C, T).contiguous()

    orig_dtype = x.dtype
    work_dtype = orig_dtype if allow_reduced_precision else torch.float32
    if x_1d.dtype != work_dtype:
        x_1d = x_1d.to(dtype=work_dtype)

    lag0_idx = 0 if causal else (T - 1)
    k_eff = _PrepAbsorbedKernel1DFn.apply(kern_t, shortcut_t, lag0_idx, _DTYPE_TO_CODE[work_dtype])

    with torch.amp.autocast("cuda", enabled=False):
        if causal:
            y_1d = _SUBQ_FFT_CAUSAL_CONV1D(x_1d, k_eff)
        else:
            dev_idx = x_1d.device.index if x_1d.device.index is not None else torch.cuda.current_device()
            applies_fn = _explicit_conv1d_applies.__wrapped__ if torch.compiler.is_compiling() else _explicit_conv1d_applies
            if allow_reduced_precision and applies_fn(dev_idx, work_dtype, T, kern_t.shape[-1]):
                y_1d = _SUBQ_EXPLICIT_CONV1D(x_1d, k_eff)
            else:
                y_1d = _SUBQ_FFT_CONV1D(x_1d, k_eff)

    if y_1d.dtype != orig_dtype:
        y_1d = y_1d.to(dtype=orig_dtype)
    return y_1d.view(B, H, W, C, T).permute(0, 3, 4, 1, 2).contiguous()


# =============================================================================
# 6. Zero-Transpose BTCHW Seam 1 & Seam 2 Launchers, Custom Ops & Wrappers
# =============================================================================

_Q3_CACHE: dict[str, Any] | None = None


def _get_q3_shared() -> dict[str, Any]:
    """Lazily fetch shared Q3 kernels/helpers from ``hyena_nd`` (avoids circular import)."""
    global _Q3_CACHE
    if _Q3_CACHE is None:
        from second_opt.vos import hyena_nd as hnd

        _Q3_CACHE = {
            "record": hnd._q3_record_kernel,
            "dot_prec": hnd._q3_dot_prec_for_dtype,
            "cast_ac": hnd._q3_cast_cuda_ac,
            "pre_ref_fwd": hnd._q3_pre_fft_ref_fwd,
            "pre_ref_bwd": hnd._q3_pre_fft_ref_bwd,
            "post_ref_fwd": hnd._q3_post_fft_ref_fwd,
            "post_ref_bwd": hnd._q3_post_fft_ref_bwd,
            "dw2d_3stream": getattr(hnd, "_q3_dw2d_qkv_3stream_conv_kernel", None),
            "dw2d_dw": getattr(hnd, "_q3_dw2d_qkv_dw_nobarrier_kernel", None),
            "dw1d_v_fwd": getattr(hnd, "_q3_dw1d_v_fwd_kernel", None),
            "dw1d_v_bwd": getattr(hnd, "_q3_dw1d_v_bwd_fused_kernel", None),
            "in_norm_bhl": getattr(hnd, "_q3_in_norm_bhl_inplace_kernel", None),
            "crms_bhl": getattr(hnd, "_q3_crms_bhl_kernel", None),
            "outer_gate_fwd": getattr(hnd, "_q3_outer_gate_1pass_fwd_kernel", None),
            "outer_gate_bwd": getattr(hnd, "_q3_outer_gate_1pass_bwd_kernel", None),
            "rms_scale_blh": getattr(hnd, "_q3_rms_scale_blh_inplace_kernel", None),
            "crms_blh": getattr(hnd, "_q3_crms_blh_kernel", None),
            "dM_to_dst": getattr(hnd, "_q3_dM_to_dst_kernel", None),
            "dM_to_dkt": getattr(hnd, "_q3_dM_to_dkt_kernel", None),
            "rms_mxfp8": getattr(hnd, "_q3_rms_scale_mxfp8_quant_128x128_kernel", None),
            "quant_mxfp8": hnd.quantize_mxfp8_swizzled,
            "mxfp8_mm_v2": hnd._hyena_mxfp8_mm_v2,
            "pad_up": hnd._pad_up,
            "ceil_div": hnd._ceil_div,
            "fp8_max": hnd.FP8_E4M3_MAX,
        }
    return _Q3_CACHE


def _q3_pre_fft_btchw_fwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        z_bhl, v_blh, inv_ql2, rstd = q3["pre_ref_fwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        return z_bhl.transpose(1, 2).contiguous(), v_blh, inv_ql2, rstd

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    z_btchw = torch.empty((B, T, C, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    nw_qkf = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    c_qk = _nvsubq_dw1d_qk_unnorm_btcs_fwd_kernel[(triton.cdiv(S, BS_QK), n_c_qk, BT)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c,
        z_btchw.view(BT, C, S), ql2_part, u2_part,
        T, S, C, n_c_qk, T_SHIFT=t_shift, BLOCK_S=BS_QK, BLOCK_C=BC_QK, num_warps=nw_qkf,
    )
    _record_nvsubq_kernel("nvsubq_s1_dw1d_qk_btcs_fwd", c_qk)
    q3["record"]("nvsubq_s1_dw1d_qk_btcs_fwd", c_qk)
    del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    q3["dw1d_v_fwd"][(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C), wt_3_3_c[2], v_blh.view(B, T, S, C),
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_V, BLOCK_C=BC_V, num_warps=2,
    )
    del vs

    # Reuse _q3_in_norm_bhl_inplace_kernel directly with B'=BT, N'=S (exact [BT, C, S] match!)
    q3["in_norm_bhl"][(triton.cdiv(S, 32), BT)](
        z_btchw.view(BT, C, S), ql2_part.view(BT, S, n_c_qk), u2_part.view(BT, S, n_c_qk),
        inwc, inv_ql2.view(BT, S), rstd.view(BT, S),
        C, S, n_c_qk, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    return z_btchw, v_blh, inv_ql2, rstd


def _q3_pre_fft_btchw_bwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return q3["pre_ref_bwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            dz_btchw.transpose(1, 2).contiguous(), dv_blh, eps, causal_temporal,
        )

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_btchw.contiguous()
    dzc = dz_btchw.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()

    # Step 1: exact c_rms & dot_q via existing _q3_crms_bhl_kernel with B'=BT, N'=S!
    crms = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    q3["crms_bhl"][(triton.cdiv(S, 32), BT)](
        zc.view(BT, C, S), dzc.view(BT, C, S),
        iqc.view(BT, S), rsc.view(BT, S),
        crms.view(BT, S), dotq.view(BT, S), C, S, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )

    # Step 2: transient recompute of (qs, ks, vs)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)
    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    # Step 3: 1-pass QK inner_gate + dw1d_t bwd reading dz directly from [B, T, C, S]
    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    nw_qkb = 2 if (S % 16 == 0 and C % 16 == 0 and qc.dtype in (torch.bfloat16, torch.float16)) else 4
    c_qkb = _nvsubq_dw1d_qk_gate_1pass_btcs_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c, inwc,
        dzc.view(B, T, C, S), iqc.view(B, N_per_b), rsc.view(B, N_per_b),
        crms.view(B, N_per_b), dotq.view(B, N_per_b),
        dqs.view(B, T, S, C), dks.view(B, T, S, C), dwt_qk_part, dinw_part,
        T, S, C, n_s_b, T_SHIFT=t_shift, BLOCK_S=BS_QK_B, BLOCK_C=BC_QK_B, num_warps=nw_qkb,
    )
    _record_nvsubq_kernel("nvsubq_s1_dw1d_qk_gate_btcs_bwd", c_qkb)
    q3["record"]("nvsubq_s1_dw1d_qk_gate_btcs_bwd", c_qkb)
    del qs, ks, crms, dotq

    # Step 4: V dw1d_t fused bwd
    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    q3["dw1d_v_bwd"][(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C), dvc.view(B, T, S, C), wt_3_3_c[2],
        dvs.view(B, T, S, C), dwt_v_part,
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_VB, BLOCK_C=BC_VB, num_warps=2,
    )
    del vs

    # Step 5: 3-stream dw2d dx + dw_2d
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    q3["dw2d_3stream"][(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs, dks, dvs, w2d_3_9_c, dq_proj, dk_proj, dv_proj,
        BT, H, W, C, nw_2d, SIGN=-1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    BW_DW, BC_DW = 16, 64
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    q3["dw2d_dw"][(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc, kc, vc, dqs, dks, dvs, dw2_part,
        BT, H, W, C, BLOCK_W=BW_DW, BLOCK_C=BC_DW, NS=3, num_warps=2,
    )
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


def _q3_post_fft_btchw_fwd_impl(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and T <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return q3["post_ref_fwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal
        )

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = kern_t.shape[0] > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    c_c1d = _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)
    q3["record"]("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)

    y_blh = torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)

    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    q3["outer_gate_fwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_blh.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    del h_tot

    BC_SC = 128 if C >= 128 else 64
    q3["rms_scale_blh"][(triton.cdiv(N_tot, 16),)](
        y_blh.view(N_tot, C), ms_part, owc, rstd_out.view(N_tot),
        N_tot, C, n_c, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=16, BLOCK_C=BC_SC, num_warps=2,
    )
    return y_blh, rstd_out


def _q3_post_fft_btchw_bwd_impl(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and T <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        dh_bhl, dkt, dst, dv, dow = q3["post_ref_bwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, dy_blh, eps, causal_temporal
        )
        return dh_bhl.transpose(1, 2).contiguous(), dkt, dst, dv, dow

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    Bk = kern_t.shape[0]
    film_batched = Bk > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()
    yc = y_blh.contiguous()
    rsc = rstd_out.contiguous()
    dyc = dy_blh.contiguous()

    # Step 1: exact c_rms directly from saved y_blh
    crms = torch.empty((N_tot,), device=hc.device, dtype=torch.float32)
    is_lowp = out_dtype in (torch.bfloat16, torch.float16)
    BC_CR = (128 if C >= 128 else 64) if is_lowp else 64
    q3["crms_blh"][(triton.cdiv(N_tot, 16),)](
        yc.view(N_tot, C), dyc.view(N_tot, C), crms,
        N_tot, C, BLOCK_N=16, BLOCK_C=BC_CR, num_warps=2,
    )

    # Step 2: recompute transient h_tot [B, C, T, S] directly from hc [B, T, C, S]
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )

    # Step 3: 1-pass outer_gate bwd -> (dh_tot [B, C, T, S], dv_blh, dow_part)
    dh_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    dv_blh = torch.empty_like(vc)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    dow_part = torch.empty((B * n_n, C), device=hc.device, dtype=torch.float32)
    q3["outer_gate_bwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C), owc,
        dyc.view(B, N_per_b, C), rsc.view(B, N_per_b), crms.view(B, N_per_b),
        dh_tot.view(B, C, N_per_b), dv_blh.view(B, N_per_b, C), dow_part,
        C, N_per_b, n_n, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=4,
    )
    del h_tot, crms

    # Step 4: single-split conv1d_t bwd -> (dh_hw [B, T, C, S], dM [B*C, T, T])
    dh_hw = torch.empty_like(hc)
    dM = torch.empty((B * C, T, T), device=hc.device, dtype=torch.float32)
    BS_CT_BWD = BS_CT if is_lowp else min(BS_CT, 32 if T_PAD > 16 else 64)
    nw_c1db = 2 if (is_lowp and T_PAD <= 16) else 4
    c_c1db = _nvsubq_conv1d_t_btcs_bwd_nosp_kernel[(B * C,)](
        hc.view(B, T, C, S), dh_tot, ktc, stc, dh_hw.view(B, T, C, S), dM,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT_BWD, PREC=prec, num_warps=nw_c1db,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_bwd", c_c1db)
    q3["record"]("nvsubq_s2_conv1d_t_btcs_bwd", c_c1db)
    del dh_tot

    # Step 5: zero-atomic dM -> (dkt, dst)
    dst = torch.empty_like(stc)
    q3["dM_to_dst"][(triton.cdiv(C, 64),)](dM, dst, B, C, T=T, BLOCK_C=64, num_warps=2)

    dkt = torch.empty_like(ktc)
    g_pad = max(16, triton.next_power_of_2(G))
    q3["dM_to_dkt"][(KT, C_k, Bk)](
        dM, dkt, B, C, C_k, T=T, KT=KT, CROP_T=crop_t,
        GROUP_SIZE=G, G_PAD=g_pad, FILM_BATCHED=film_batched, num_warps=2,
    )
    del dM

    dow = dow_part.sum(dim=0).to(dtype=out_norm_w.dtype)
    return dh_hw, dkt, dst, dv_blh, dow


# ---- Custom Ops: BTCHW Seam 1 ----


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_btchw_fwd_v1", mutates_args=())
def _hyena_q3_pre_fft_btchw_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_btchw_fwd_impl(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)


@_hyena_q3_pre_fft_btchw_fwd_op.register_fake
def _hyena_q3_pre_fft_btchw_fwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, T, H, W, C = q_proj.shape
    return (
        torch.empty((B, T, C, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_btchw_bwd_v1", mutates_args=())
def _hyena_q3_pre_fft_btchw_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_btchw: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_btchw: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_btchw_bwd_impl(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
    )


@_hyena_q3_pre_fft_btchw_bwd_op.register_fake
def _hyena_q3_pre_fft_btchw_bwd_fake(
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
):
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _q3_pre_fft_btchw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal = inputs
    z_btchw, _v_blh, inv_ql2, rstd = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_pre_fft_btchw_bwd_dispatch(ctx: Any, dz_btchw, dv_blh, _dinv, _drstd):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dz_arg = dz_btchw if dz_btchw is not None else torch.zeros_like(z_btchw)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    # Run PyTorch autograd reference BEFORE entering custom_op (which strips DispatchKey.Autograd in C++)
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        q3 = _get_q3_shared()
        dq, dk, dv, dw2, dwt, dinw = q3["pre_ref_bwd"](
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            dz_arg.transpose(1, 2).contiguous(), dv_arg, eps, causal_temporal,
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None
    dq, dk, dv, dw2, dwt, dinw = _hyena_q3_pre_fft_btchw_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None


_hyena_q3_pre_fft_btchw_fwd_op.register_autograd(
    _q3_pre_fft_btchw_bwd_dispatch, setup_context=_q3_pre_fft_btchw_setup_ctx
)


def _q3_pre_btchw_fwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_btchw_fwd_op(
            cast(q_proj, dt), cast(k_proj, dt), cast(v_proj, dt), w_2d, w_t, in_norm_w, eps, causal_temporal
        )


def _q3_pre_btchw_bwd_ac(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_btchw_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_btchw, inv_ql2, rstd, dz_btchw, dv_blh, eps, causal_temporal
        )


_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_pre_fft_btchw_fwd_v1", _q3_pre_btchw_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_pre_fft_btchw_bwd_v1", _q3_pre_btchw_bwd_ac, "AutocastCUDA")


def hyena_q3_pre_fft_btchw(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-transpose Seam 1 emitting ``z_btchw [B, T, C, H, W]`` and ``v_blh [B, T, H, W, C]``."""
    z_btchw, v_blh, _, _ = _hyena_q3_pre_fft_btchw_fwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
    )
    return z_btchw, v_blh


# ---- Custom Ops: BTCHW Seam 2 (Standard & Fused MXFP8 wo) ----


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_fwd_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_fwd_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _q3_post_fft_btchw_fwd_impl(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)


@_hyena_q3_post_fft_btchw_fwd_op.register_fake
def _hyena_q3_post_fft_btchw_fwd_fake(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal):
    B, T, C, H, W = h_hw_btchw.shape
    return (
        torch.empty((B, T, H, W, C), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype),
        torch.empty((B, T, H * W), device=h_hw_btchw.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_bwd_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_bwd_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    y_blh: torch.Tensor,
    rstd_out: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_post_fft_btchw_bwd_impl(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
    )


@_hyena_q3_post_fft_btchw_bwd_op.register_fake
def _hyena_q3_post_fft_btchw_bwd_fake(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal):
    return (
        torch.empty(h_hw_btchw.shape, device=h_hw_btchw.device, dtype=h_hw_btchw.dtype),
        torch.empty(kern_t.shape, device=kern_t.device, dtype=kern_t.dtype),
        torch.empty(shortcut_t.shape, device=shortcut_t.device, dtype=shortcut_t.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(out_norm_w.shape, device=out_norm_w.device, dtype=out_norm_w.dtype),
    )


def _q3_post_fft_btchw_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal = inputs
    y_blh, rstd_out = output
    ctx.save_for_backward(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_post_fft_btchw_bwd_dispatch(ctx: Any, dy_blh, _drstd):
    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
    # Run PyTorch autograd reference BEFORE entering custom_op (which strips DispatchKey.Autograd in C++)
    if not (
        _HAS_TRITON
        and h_hw_btchw.is_cuda
        and h_hw_btchw.shape[1] <= 32
        and h_hw_btchw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        q3 = _get_q3_shared()
        dh_bhl, dkt, dst, dv, dow = q3["post_ref_bwd"](
            h_hw_btchw.transpose(1, 2).contiguous(), kern_t, shortcut_t, v_blh, out_norm_w, dy_arg, eps, causal_temporal
        )
        return dh_bhl.transpose(1, 2).contiguous(), dkt, dst, dv, dow, None, None
    dh, dkt, dst, dv, dow = _hyena_q3_post_fft_btchw_bwd_op(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
    )
    return dh, dkt, dst, dv, dow, None, None


_hyena_q3_post_fft_btchw_fwd_op.register_autograd(
    _q3_post_fft_btchw_bwd_dispatch, setup_context=_q3_post_fft_btchw_setup_ctx
)


def _q3_post_btchw_fwd_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_fwd_op(
            cast(h_hw_btchw, dt), cast(kern_t, dt), shortcut_t, cast(v_blh, dt), out_norm_w, eps, causal_temporal
        )


def _q3_post_btchw_bwd_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_bwd_op(
            h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
        )


_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_post_fft_btchw_fwd_v1", _q3_post_btchw_fwd_ac, "AutocastCUDA")
_NVSUBQ_AUTOCAST_LIB.impl("hyena_q3_post_fft_btchw_bwd_v1", _q3_post_btchw_bwd_ac, "AutocastCUDA")


def hyena_q3_post_fft_btchw(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Zero-transpose Seam 2 reading ``h_hw_btchw [B, T, C, H, W]`` -> ``y_blh [B, T, H, W, C]``."""
    y_blh, _ = _hyena_q3_post_fft_btchw_fwd_op(
        h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, float(eps), bool(causal_temporal)
    )
    return y_blh


@torch.library.custom_op("second_opt::hyena_q3_post_fft_btchw_mxfp8_quant_v1", mutates_args=())
def _hyena_q3_post_fft_btchw_mxfp8_quant_op(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_y_bf16: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 SWIZZLE_32_4_4``."""
    q3 = _get_q3_shared()
    B, T, C, H, W = h_hw_btchw.shape
    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    N_pad = q3["pad_up"](N_tot, 32)
    out_dtype = h_hw_btchw.dtype
    C_k = kern_t.shape[1]
    G = C // C_k
    KT = kern_t.shape[2]
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = kern_t.shape[0] > 1
    prec = q3["dot_prec"](out_dtype)

    hc = h_hw_btchw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    bs_cap = 64 if T_PAD > 16 else 128
    BS_CT = bs_cap if S >= bs_cap else max(16, triton.next_power_of_2(max(S, 1)))
    nw_c1df = 4 if T_PAD > 16 else 2
    c_c1d = _nvsubq_conv1d_t_btcs_to_bcts_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, T, C, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=nw_c1df,
    )
    _record_nvsubq_kernel("nvsubq_s2_conv1d_t_btcs_fwd", c_c1d)

    y_pre = torch.empty((N_tot, C), device=hc.device, dtype=out_dtype)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    q3["outer_gate_fwd"][(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_pre.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    del h_tot

    num_r_tiles = q3["ceil_div"](N_pad, 128)
    num_c_tiles = q3["ceil_div"](C, 128)
    y_out = (
        torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
        if save_y_bf16
        else torch.empty((0,), device=hc.device, dtype=out_dtype)
    )
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=hc.device, dtype=torch.float8_e4m3fn)
    s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

    q3["rms_mxfp8"][(num_r_tiles, num_c_tiles)](
        y_pre, ms_part, owc,
        y_out.view(N_tot, C) if save_y_bf16 else y_pre,
        rstd_out.view(N_tot),
        q_row, s_row_u8.view(-1),
        q_col_t if dual_axis else q_row,
        s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
        N_tot, N_pad, C, n_c, num_r_tiles, num_c_tiles,
        NC_PAD=nc_pad, eps=float(eps), FP8_MAX=q3["fp8_max"],
        SAVE_Y_BF16=bool(save_y_bf16), DUAL_AXIS=bool(dual_axis),
        num_warps=4,
    )
    del y_pre, ms_part
    return y_out, rstd_out, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)


@_hyena_q3_post_fft_btchw_mxfp8_quant_op.register_fake
def _(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis):
    B, T, C, H, W = h_hw_btchw.shape
    N_tot = B * T * H * W
    N_pad = ((N_tot + 31) // 32) * 32
    num_r_tiles = (N_pad + 127) // 128
    num_c_tiles = (C + 127) // 128
    y_out = (
        torch.empty((B, T, H, W, C), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype)
        if save_y_bf16
        else torch.empty((0,), device=h_hw_btchw.device, dtype=h_hw_btchw.dtype)
    )
    rstd_out = torch.empty((B, T, H * W), device=h_hw_btchw.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=h_hw_btchw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((0,), device=h_hw_btchw.device, dtype=torch.float8_e8m0fnu)
    return y_out, rstd_out, q_row, s_row, q_col_t, s_col


def _q3_post_btchw_mxfp8_quant_ac(h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis):
    dt = torch.get_autocast_dtype("cuda")
    cast = _get_q3_shared()["cast_ac"]
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_btchw_mxfp8_quant_op(
            cast(h_hw_btchw, dt), cast(kern_t, dt), shortcut_t, cast(v_blh, dt),
            out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis,
        )


_NVSUBQ_AUTOCAST_LIB.impl(
    "hyena_q3_post_fft_btchw_mxfp8_quant_v1", _q3_post_btchw_mxfp8_quant_ac, "AutocastCUDA"
)


class _HyenaQ3PostFFTBtchwMXFP8WoFn(torch.autograd.Function):
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 wo``."""

    @staticmethod
    def forward(
        ctx: Any,
        h_hw_btchw: torch.Tensor,
        kern_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        v_blh: torch.Tensor,
        out_norm_w: torch.Tensor,
        wo: torch.Tensor,
        eps: float,
        causal_temporal: bool,
        need_in_grads: bool,
        need_dw: bool,
    ) -> torch.Tensor:
        q3 = _get_q3_shared()
        B, T, C, H, W = h_hw_btchw.shape
        N_tot = B * T * H * W
        need_bwd = bool(need_in_grads or need_dw)
        with torch.amp.autocast("cuda", enabled=False):
            y_blh, rstd_out, a_row, sa_row, a_col_t, sa_col = _hyena_q3_post_fft_btchw_mxfp8_quant_op(
                h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w,
                float(eps), bool(causal_temporal), bool(need_in_grads), bool(need_dw),
            )
            w_row, sw_row, w_col_t, sw_col = q3["quant_mxfp8"](wo, False, bool(need_in_grads))
            out_2d = q3["mxfp8_mm_v2"](a_row, w_row.t(), sa_row, sw_row, torch.bfloat16)
            if out_2d.shape[0] != N_tot:
                out_2d = out_2d.narrow(0, 0, N_tot)
            out_5d = out_2d.view(B, T, H, W, wo.shape[0])

        if need_bwd:
            empty = h_hw_btchw.new_empty((0,))
            ctx.save_for_backward(
                h_hw_btchw if need_in_grads else empty,
                kern_t if need_in_grads else empty,
                shortcut_t if need_in_grads else empty,
                v_blh if need_in_grads else empty,
                out_norm_w if need_in_grads else empty,
                y_blh if need_in_grads else empty,
                rstd_out if need_in_grads else empty,
                a_col_t if need_dw else empty,
                sa_col if need_dw else empty,
                w_col_t if need_in_grads else empty,
                sw_col if need_in_grads else empty,
            )
            ctx.meta = (B, T, H, W, C, float(eps), bool(causal_temporal), h_hw_btchw.dtype, wo.dtype)
        return out_5d

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 10
        need_in_grads = any(ctx.needs_input_grad[i] for i in range(5))
        need_dw = bool(ctx.needs_input_grad[5])
        if not (need_in_grads or need_dw):
            return (None,) * 10

        q3 = _get_q3_shared()
        (
            h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out,
            a_col_t, sa_col, w_col_t, sw_col,
        ) = ctx.saved_tensors
        B, T, H, W, C, eps, causal_temporal, x_dtype, w_dtype = ctx.meta
        N_tot = B * T * H * W
        dy_out_2d = grad_out.reshape(N_tot, grad_out.shape[-1]).contiguous()

        dh = dkt = dst = dv = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = q3["quant_mxfp8"](dy_out_2d, False, need_dw)
            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dwo = q3["mxfp8_mm_v2"](dy_col_t, a_col_t.t(), sdy_col, sa_col, out_dt)
                if dwo.dtype != w_dtype:
                    dwo = dwo.to(dtype=w_dtype)
            if need_in_grads:
                dy_blh_2d = q3["mxfp8_mm_v2"](dy_row, w_col_t.t(), sdy_row, sw_col, torch.bfloat16)
                if dy_blh_2d.shape[0] != N_tot:
                    dy_blh_2d = dy_blh_2d.narrow(0, 0, N_tot)
                if dy_blh_2d.dtype != x_dtype:
                    dy_blh_2d = dy_blh_2d.to(dtype=x_dtype)
                dy_blh = dy_blh_2d.view(B, T, H, W, C)
                dh, dkt, dst, dv, dow = _hyena_q3_post_fft_btchw_bwd_op(
                    h_hw_btchw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
                )

        return (
            dh if ctx.needs_input_grad[0] else None,
            dkt if ctx.needs_input_grad[1] else None,
            dst if ctx.needs_input_grad[2] else None,
            dv if ctx.needs_input_grad[3] else None,
            dow if ctx.needs_input_grad[4] else None,
            dwo if need_dw else None,
            None, None, None, None,
        )


def hyena_q3_post_fft_mxfp8_wo_btchw(
    h_hw_btchw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Fused BTCHW Seam 2 ``conv1d_t + outer_gate + RMSNorm -> MXFP8 wo``."""
    q3 = _get_q3_shared()
    if h_hw_btchw.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        cast = q3["cast_ac"]
        h_in = cast(h_hw_btchw, dt)
        kt_in = cast(kern_t, dt)
        v_in = cast(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw_btchw, kern_t, v_blh
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    need_in = bool(grad_en and any(t.requires_grad for t in (h_in, kt_in, shortcut_t, v_in, out_norm_w)))
    need_dw = bool(grad_en and woc.requires_grad)
    return _HyenaQ3PostFFTBtchwMXFP8WoFn.apply(
        h_in, kt_in, shortcut_t, v_in, out_norm_w, woc,
        float(eps), bool(causal_temporal), need_in, need_dw,
    )


__all__ = [
    "FUSED_FFT_SIZE_128_MIN_ARCH",
    "_NVSUBQ_COMPILED_KERNELS",
    "clamp_with_inward_grad",
    "has_subq_ops",
    "hyena_q3_post_fft_btchw",
    "hyena_q3_post_fft_mxfp8_wo_btchw",
    "hyena_q3_pre_fft_btchw",
    "is_nvsubq_enabled",
    "load_subq_ops_kernels",
    "nvsubq_build_eval_kf",
    "nvsubq_conv1d_t_eligible",
    "nvsubq_conv1d_t_long",
    "nvsubq_eval_fftconv2d_btchw",
    "nvsubq_fft2d_eligible",
    "nvsubq_fused_fftconv2d_btchw",
    "resolve_fused_fft_size",
    "set_nvsubq_enabled",
]
