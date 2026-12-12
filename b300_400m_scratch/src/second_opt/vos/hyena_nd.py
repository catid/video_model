"""B300-optimized 3D HyenaND multi-dimensional subquadratic mixer (arXiv:2607.19378v3).

Implements NVIDIA's HyenaND operator ("Native Multi-Dimensional Subquadratic Operators
via Input Dependent Long Convolutions") tailored for 3D spatio-temporal Video Object
Segmentation `(B, T, H, W, C)` on 8x NVIDIA B300 (`sm_103`):

  1. Exact mathematical formulation (Section 2-7 of `docs/nvidia_mixer_spec.md`):
     - Separate 2D `nn.Linear` projections (`wq, wk, wv, wo`, bias=False) matching
       `FlashAttention3D` shape buckets for Muon / NorMuon / OKLS / Shampoo / K-FAC.
     - Short depthwise 3D convolution (`Conv3d(3C, 3C, k=3, groups=3C, bias=False)`),
       supporting both bidirectional and causal-temporal padding.
     - Inner gate + stabilization: `z = RMSNorm(L2Norm(q) * SiLU(k))` (fixing CUDA
       autocast `F.normalize` FP32 promotion leak).
     - Joint 3D block-diagonal learnable-omega_0 3-layer SIREN (`K=8` blocks,
       `off_block_scale=0.1`, Wang `1/sqrt(T*H*W)` output scaling) + factorized
       block-aligned learnable Gaussian window + identity-initialized FiLM conditioning
       supporting global `patch_mean`, optional sVOS `t=0` foreground prompt summary
       `z_fg`, or external conditioning vector.
     - Global 3D FFT linear convolution + algebraic shortcut `h = (K(x) * z) + s * z`.
     - Outer bounded gate + output norm: `y = wo(RMSNorm(Sigmoid(v) * h))`.

  2. B300 (`sm_103`) Accelerated Triton Backend (`backend="triton"`):
     - Fused factorized FP32 SIREN first-layer positional embedding + optional FiLM
       (zero 3D coordinate meshgrid allocation in HBM).
     - Fused factorized 1D-product Gaussian mask + BLH->BHL kernel transpose (zero 3D
       mask tensor, zero 3D `exp()` calls, zero separate transpose copy).
     - Fused BHL inner gate (`L2Norm(q) * SiLU(k) -> RMSNorm`) reading directly from
       `short_conv` `[B, 3C, N]` output (zero `.split().contiguous()` copies).
     - 3-Stage Axis-Decomposed 3D FFT-Conv (zero Python loops over `T, H, W`):
         * Stage 1: Spatial 2D RFFT on ONLY the `T` valid frames of `z` (and `KT` of `k`)
           — single-CTA Triton Matrix-DFT 2D RFFT for `H, W <= 32` (`FH, FW <= 64`,
           zero `complex64` tensors!), or batched cuFFT `rfft2` for `H, W > 32`.
         * Stage 2: Fused Triton Temporal Matrix-DFT -> Spectral ComplexMul -> Cropped
           Inverse Matrix-DFT in FP32 registers (`tl.dot(..., input_precision="ieee")`),
           eliminating `(FT, FH, FW//2+1)` HBM materialization and supporting both
           shared (`Bk=1`, zero-atomic batch loop) and FiLM per-sample (`Bk=B`) kernels.
         * Stage 3: Spatial 2D IRFFT + crop on ONLY the `T` output frames — single-CTA
           Triton Matrix-DFT 2D IRFFT for `H, W <= 32` or batched cuFFT `irfft2`.
     - Fused BHL->BLH outer gate + algebraic shortcut + RMSNorm writing directly in
       channels-last layout for `wo`.
     - All custom ops registered via `torch.library.custom_op` + `register_fake` +
       `register_autograd`, keeping `torch.compile` free of Inductor `complex64` breaks.
"""

from __future__ import annotations

import math
import os
from typing import Any, Callable, Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from second_opt.vos.fp8_linear import (
    FP8_E4M3_MAX,
    FP8Linear,
    _ceil_div,
    _pad_up,
    quantize_mxfp8_swizzled,
)
from second_opt.vos.sm103_speedups.hyena_nvsubq_sm103 import (
    clamp_with_inward_grad,
    hyena_q3_post_fft_btchw,
    hyena_q3_post_fft_mxfp8_wo_btchw,
    hyena_q3_pre_fft_btchw,
    nvsubq_build_eval_kf,
    nvsubq_conv1d_t_eligible,
    nvsubq_conv1d_t_long,
    nvsubq_eval_fftconv2d_btchw,
    nvsubq_fft2d_eligible,
    nvsubq_fused_fftconv2d_btchw,
)

try:
    from second_opt.vos.nvfp4_mlp import _is_checkpoint_recomputing
except Exception:  # pragma: no cover

    def _is_checkpoint_recomputing() -> bool:
        return False


_HYENA_MXFP8_BLOCKWISE_1X32: int = 3
_HYENA_MXFP8_SWIZZLE_32_4_4: int = 1
_HYENA_HAS_SCALED_MM_V2: bool = hasattr(torch, "_scaled_mm_v2")


def _hyena_has_module_hooks(mod: nn.Module) -> bool:
    return bool(
        getattr(mod, "_forward_pre_hooks", None)
        or getattr(mod, "_forward_hooks", None)
        or getattr(mod, "_backward_pre_hooks", None)
        or getattr(mod, "_backward_hooks", None)
        or getattr(mod, "_full_backward_pre_hooks", None)
        or getattr(mod, "_full_backward_hooks", None)
    )


def _hyena_mxfp8_mm_v2(
    a: torch.Tensor,
    b_t: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Direct `torch._scaled_mm_v2` MXFP8 GEMM for fused HyenaND post-FFT `wo`."""
    if _HYENA_HAS_SCALED_MM_V2:
        return torch._scaled_mm_v2(
            a,
            b_t,
            [sa],
            [_HYENA_MXFP8_BLOCKWISE_1X32],
            [_HYENA_MXFP8_SWIZZLE_32_4_4],
            [sb],
            [_HYENA_MXFP8_BLOCKWISE_1X32],
            [_HYENA_MXFP8_SWIZZLE_32_4_4],
            None,
            out_dtype,
            [],
            False,
        )
    return F.scaled_mm(
        a,
        b_t,
        sa,
        F.ScalingType.BlockWise1x32,
        sb,
        F.ScalingType.BlockWise1x32,
        swizzle_a=F.SwizzleType.SWIZZLE_32_4_4,
        swizzle_b=F.SwizzleType.SWIZZLE_32_4_4,
        output_dtype=out_dtype,
        use_fast_accum=False,
    )

_HYENA_WAVE3_ENABLED: bool = os.environ.get("SECOND_HYENA_WAVE3", "1") != "0"
# B300 268.6 GiB HBM3e Wave-3 2D FFT spectral cache cap (elements of [N_frames, 64, 32]).
# Prior 320_000_000 disabled caching at 512^2 mbs>=12 (402.7M) & T=16 mbs>=8 (536.9M),
# triggering a +2.9..4.4 ms recompute cliff (#1083/#1090). Overridable via env var.
_HYENA_W3_CACHE_MAX_ELEMS: int = 1_200_000_000


def _hyena_w3_cache_max_elems() -> int:
    """Resolve Wave-3 2D FFT spectral cache element budget (honors `SECOND_OPT_HYENA_W3_CACHE_MAX_ELEMS`)."""
    env = os.environ.get("SECOND_OPT_HYENA_W3_CACHE_MAX_ELEMS")
    if env is not None and env.strip():
        return int(env)
    return _HYENA_W3_CACHE_MAX_ELEMS

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


# =============================================================================
# Precomputed DFT Matrix & Spatial Phase-Shift Helpers (Cached by Shape/Device)
# =============================================================================

_DFT_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}


def _next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


def _get_temporal_dft_tables(
    T: int,
    KT: int,
    FT: int,
    crop_t: int,
    FH: int,
    FW: int,
    crop_h: int,
    crop_w: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build and cache FP32 temporal DFT submatrices and spatial shift phase factors."""
    key = (T, KT, FT, crop_t, FH, FW, crop_h, crop_w, device.type, device.index)
    cached = _DFT_CACHE.get(key)
    if cached is not None:
        return cached

    T_pad = _next_pow2_min16(T)
    KT_pad = _next_pow2_min16(KT)
    FT_pad = _next_pow2_min16(FT)

    with torch.inference_mode(False), torch.no_grad():
        f_col = torch.arange(FT, dtype=torch.float64)[:, None]
        f_row = torch.arange(FT, dtype=torch.float64)[None, :]
        t_row = torch.arange(T, dtype=torch.float64)[None, :]
        kt_row = torch.arange(KT, dtype=torch.float64)[None, :]
        out_col = torch.arange(crop_t, crop_t + T, dtype=torch.float64)[:, None]

        # Forward DFT for x: [FT_pad, T_pad]
        ang_x = -2.0 * math.pi * f_col * t_row / FT
        Wx_re = torch.zeros((FT_pad, T_pad), dtype=torch.float32)
        Wx_im = torch.zeros((FT_pad, T_pad), dtype=torch.float32)
        Wx_re[:FT, :T] = torch.cos(ang_x).float()
        Wx_im[:FT, :T] = torch.sin(ang_x).float()

        # Forward DFT for k: [FT_pad, KT_pad]
        ang_k = -2.0 * math.pi * f_col * kt_row / FT
        Wk_re = torch.zeros((FT_pad, KT_pad), dtype=torch.float32)
        Wk_im = torch.zeros((FT_pad, KT_pad), dtype=torch.float32)
        Wk_re[:FT, :KT] = torch.cos(ang_k).float()
        Wk_im[:FT, :KT] = torch.sin(ang_k).float()

        # Cropped Inverse DFT for y: [T_pad, FT_pad] (includes 1/FT normalization)
        ang_inv = 2.0 * math.pi * out_col * f_row / FT
        Wi_re = torch.zeros((T_pad, FT_pad), dtype=torch.float32)
        Wi_im = torch.zeros((T_pad, FT_pad), dtype=torch.float32)
        Wi_re[:T, :FT] = (torch.cos(ang_inv) / FT).float()
        Wi_im[:T, :FT] = (torch.sin(ang_inv) / FT).float()

        # Backward forward DFT for dy placed at [crop_t : crop_t + T]: [FT_pad, T_pad]
        # Equivalent to conj(Wi)^T * FT (unit magnitude)
        ang_g = -2.0 * math.pi * f_col * (crop_t + t_row) / FT
        Wg_re = torch.zeros((FT_pad, T_pad), dtype=torch.float32)
        Wg_im = torch.zeros((FT_pad, T_pad), dtype=torch.float32)
        Wg_re[:FT, :T] = torch.cos(ang_g).float()
        Wg_im[:FT, :T] = torch.sin(ang_g).float()

        # Backward inverse DFT for dx [0:T]: [T_pad, FT_pad] (includes 1/FT)
        t_col = torch.arange(T, dtype=torch.float64)[:, None]
        ang_dx = 2.0 * math.pi * t_col * f_row / FT
        Wdx_re = torch.zeros((T_pad, FT_pad), dtype=torch.float32)
        Wdx_im = torch.zeros((T_pad, FT_pad), dtype=torch.float32)
        Wdx_re[:T, :FT] = (torch.cos(ang_dx) / FT).float()
        Wdx_im[:T, :FT] = (torch.sin(ang_dx) / FT).float()

        # Backward inverse DFT for dk [0:KT]: [KT_pad, FT_pad] (includes 1/FT)
        kt_col = torch.arange(KT, dtype=torch.float64)[:, None]
        ang_dk = 2.0 * math.pi * kt_col * f_row / FT
        Wdk_re = torch.zeros((KT_pad, FT_pad), dtype=torch.float32)
        Wdk_im = torch.zeros((KT_pad, FT_pad), dtype=torch.float32)
        Wdk_re[:KT, :FT] = (torch.cos(ang_dk) / FT).float()
        Wdk_im[:KT, :FT] = (torch.sin(ang_dk) / FT).float()

        # Spatial phase shift for backward dy placed at (crop_h, crop_w):
        # exp(-i 2pi (fh * crop_h / FH + fw * crop_w / FW)), flattened to [M = FH * (FW//2 + 1)]
        fh = torch.arange(FH, dtype=torch.float64)[:, None]
        fw = torch.arange(FW // 2 + 1, dtype=torch.float64)[None, :]
        ang_sp = -2.0 * math.pi * (fh * crop_h / FH + fw * crop_w / FW)
        Ps_re = torch.cos(ang_sp).reshape(-1).float().contiguous()
        Ps_im = torch.sin(ang_sp).reshape(-1).float().contiguous()

        tables = {
            "Wx_re": Wx_re.to(device),
            "Wx_im": Wx_im.to(device),
            "Wk_re": Wk_re.to(device),
            "Wk_im": Wk_im.to(device),
            "Wi_re": Wi_re.to(device),
            "Wi_im": Wi_im.to(device),
            "Wg_re": Wg_re.to(device),
            "Wg_im": Wg_im.to(device),
            "Wdx_re": Wdx_re.to(device),
            "Wdx_im": Wdx_im.to(device),
            "Wdk_re": Wdk_re.to(device),
            "Wdk_im": Wdk_im.to(device),
            "Ps_re": Ps_re.to(device),
            "Ps_im": Ps_im.to(device),
        }
    _DFT_CACHE[key] = tables
    return tables


_SPATIAL_2D_DFT_CACHE: dict[tuple, dict[str, torch.Tensor]] = {}


def _get_spatial_2d_dft_tables(
    H_in: int,
    W_in: int,
    FH: int,
    FW: int,
    crop_h: int,
    crop_w: int,
    H_out: int,
    W_out: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build and cache FP32 2D Matrix-DFT tables for single-CTA Triton RFFT2/IRFFT2 (FH, FW <= 64)."""
    key = (H_in, W_in, FH, FW, crop_h, crop_w, H_out, W_out, device.type, device.index)
    cached = _SPATIAL_2D_DFT_CACHE.get(key)
    if cached is not None:
        return cached

    FW_half = FW // 2 + 1
    H_in_pad = _next_pow2_min16(H_in)
    W_in_pad = _next_pow2_min16(W_in)
    FH_pad = _next_pow2_min16(FH)
    FWh_pad = _next_pow2_min16(FW_half)
    H_out_pad = _next_pow2_min16(H_out)
    W_out_pad = _next_pow2_min16(W_out)

    with torch.inference_mode(False), torch.no_grad():
        # Forward row RFFT: x [H_in_pad, W_in_pad] @ Wr [W_in_pad, FWh_pad]
        w_idx = torch.arange(W_in, dtype=torch.float64)[:, None]
        fw_idx = torch.arange(FW_half, dtype=torch.float64)[None, :]
        ang_wr = -2.0 * math.pi * w_idx * fw_idx / FW
        Wr_re = torch.zeros((W_in_pad, FWh_pad), dtype=torch.float32)
        Wr_im = torch.zeros((W_in_pad, FWh_pad), dtype=torch.float32)
        Wr_re[:W_in, :FW_half] = torch.cos(ang_wr).float()
        Wr_im[:W_in, :FW_half] = torch.sin(ang_wr).float()

        # Forward col C2C DFT: Wh [FH_pad, H_in_pad] @ X_row [H_in_pad, FWh_pad]
        fh_idx = torch.arange(FH, dtype=torch.float64)[:, None]
        h_idx = torch.arange(H_in, dtype=torch.float64)[None, :]
        ang_wh = -2.0 * math.pi * fh_idx * h_idx / FH
        Wh_re = torch.zeros((FH_pad, H_in_pad), dtype=torch.float32)
        Wh_im = torch.zeros((FH_pad, H_in_pad), dtype=torch.float32)
        Wh_re[:FH, :H_in] = torch.cos(ang_wh).float()
        Wh_im[:FH, :H_in] = torch.sin(ang_wh).float()

        # Inverse col C2C DFT cropped to [crop_h : crop_h + H_out]: IWh [H_out_pad, FH_pad] (includes 1/FH)
        hout_idx = torch.arange(crop_h, crop_h + H_out, dtype=torch.float64)[:, None]
        fh_row = torch.arange(FH, dtype=torch.float64)[None, :]
        ang_iwh = 2.0 * math.pi * hout_idx * fh_row / FH
        IWh_re = torch.zeros((H_out_pad, FH_pad), dtype=torch.float32)
        IWh_im = torch.zeros((H_out_pad, FH_pad), dtype=torch.float32)
        IWh_re[:H_out, :FH] = (torch.cos(ang_iwh) / FH).float()
        IWh_im[:H_out, :FH] = (torch.sin(ang_iwh) / FH).float()

        # Inverse row IRFFT (real output only) cropped to [crop_w : crop_w + W_out]:
        # Real(sum_{fw=0}^{FW-1} Y[fw] e^{+i 2pi fw w / FW}) / FW
        # = (1/FW) * sum_{fw=0}^{FW//2} alpha[fw] * (Yr[fw]*cos(ang) - Yi[fw]*sin(ang))
        # where alpha[0] = 1, alpha[FW//2] = 1 (if FW even), alpha[interior] = 2.
        fw_col = torch.arange(FW_half, dtype=torch.float64)[:, None]
        wout_row = torch.arange(crop_w, crop_w + W_out, dtype=torch.float64)[None, :]
        alpha = torch.full((FW_half, 1), 2.0, dtype=torch.float64)
        alpha[0, 0] = 1.0
        if FW % 2 == 0:
            alpha[FW // 2, 0] = 1.0
        ang_iwr = 2.0 * math.pi * fw_col * wout_row / FW
        IWr_re = torch.zeros((FWh_pad, W_out_pad), dtype=torch.float32)
        IWr_im = torch.zeros((FWh_pad, W_out_pad), dtype=torch.float32)
        IWr_re[:FW_half, :W_out] = (alpha * torch.cos(ang_iwr) / FW).float()
        IWr_im[:FW_half, :W_out] = (alpha * torch.sin(ang_iwr) / FW).float()

        # Backward shifted forward RFFT for dy placed at (crop_h, crop_w):
        # G[fh, fw] = sum_{h, w} dy[h, w] exp(-i 2pi (fh*(crop_h+h)/FH + fw*(crop_w+w)/FW))
        wg_idx = (crop_w + torch.arange(W_in, dtype=torch.float64))[:, None]
        ang_wrg = -2.0 * math.pi * wg_idx * fw_idx / FW
        Wr_g_re = torch.zeros((W_in_pad, FWh_pad), dtype=torch.float32)
        Wr_g_im = torch.zeros((W_in_pad, FWh_pad), dtype=torch.float32)
        Wr_g_re[:W_in, :FW_half] = torch.cos(ang_wrg).float()
        Wr_g_im[:W_in, :FW_half] = torch.sin(ang_wrg).float()

        hg_idx = (crop_h + torch.arange(H_in, dtype=torch.float64))[None, :]
        ang_whg = -2.0 * math.pi * fh_idx * hg_idx / FH
        Wh_g_re = torch.zeros((FH_pad, H_in_pad), dtype=torch.float32)
        Wh_g_im = torch.zeros((FH_pad, H_in_pad), dtype=torch.float32)
        Wh_g_re[:FH, :H_in] = torch.cos(ang_whg).float()
        Wh_g_im[:FH, :H_in] = torch.sin(ang_whg).float()

        tables = {
            "Wr_re": Wr_re.to(device),
            "Wr_im": Wr_im.to(device),
            "Wh_re": Wh_re.to(device),
            "Wh_im": Wh_im.to(device),
            "Wr_g_re": Wr_g_re.to(device),
            "Wr_g_im": Wr_g_im.to(device),
            "Wh_g_re": Wh_g_re.to(device),
            "Wh_g_im": Wh_g_im.to(device),
            "IWh_re": IWh_re.to(device),
            "IWh_im": IWh_im.to(device),
            "IWr_re": IWr_re.to(device),
            "IWr_im": IWr_im.to(device),
        }
        if FH == 64 and FW == 64:
            # 32+1 Nyquist-split tables: cuts 64x64 zero-padded DFT to 64x32 + 1 exact real Nyquist mode!
            w_sign = torch.zeros((W_in_pad,), dtype=torch.float32)
            w_sign[:W_in] = torch.cos(math.pi * torch.arange(W_in, dtype=torch.float64)).float()
            w_sign_g = torch.zeros((W_in_pad,), dtype=torch.float32)
            w_sign_g[:W_in] = torch.cos(math.pi * (crop_w + torch.arange(W_in, dtype=torch.float64))).float()
            w_nyq = torch.zeros((W_out_pad,), dtype=torch.float32)
            w_nyq[:W_out] = (
                torch.cos(math.pi * (crop_w + torch.arange(W_out, dtype=torch.float64))) / 64.0
            ).float()
            tables["Wr_re32"] = Wr_re[:, :32].contiguous().to(device)
            tables["Wr_im32"] = Wr_im[:, :32].contiguous().to(device)
            tables["Wr_g_re32"] = Wr_g_re[:, :32].contiguous().to(device)
            tables["Wr_g_im32"] = Wr_g_im[:, :32].contiguous().to(device)
            tables["w_sign"] = w_sign.to(device)
            tables["w_sign_g"] = w_sign_g.to(device)
            tables["IWr_re32"] = IWr_re[:32, :].contiguous().to(device)
            tables["IWr_im32"] = IWr_im[:32, :].contiguous().to(device)
            tables["w_nyq"] = w_nyq.to(device)
    _SPATIAL_2D_DFT_CACHE[key] = tables
    return tables


_CONV1D_T_DIAG_CACHE: dict[tuple[int, bool, str, int | None], torch.Tensor] = {}


def _get_conv1d_t_diag_proj(T: int, causal: bool, device: torch.device) -> torch.Tensor:
    """Cached [T*T, KT] binary Toeplitz diagonal reduction matrix mapping dM [T, T] -> dk_t [KT]."""
    key = (T, causal, device.type, device.index)
    cached = _CONV1D_T_DIAG_CACHE.get(key)
    if cached is not None:
        return cached
    KT = T if causal else (2 * T - 1)
    crop_t = 0 if causal else (T - 1)
    with torch.inference_mode(False), torch.no_grad():
        proj = torch.zeros((T * T, KT), dtype=torch.float32)
        for ot in range(T):
            for it in range(T):
                lag = crop_t + ot - it
                if 0 <= lag < KT:
                    proj[ot * T + it, lag] = 1.0
        proj = proj.to(device)
    _CONV1D_T_DIAG_CACHE[key] = proj
    return proj


# Public AutocastCUDA implementation library shared across all `second_opt::hyena_*` custom ops.
_HYENA_AUTOCAST_LIB = torch.library.Library("second_opt", "IMPL")

# Compiled Triton kernel handle registry for Gen 8B S12 SMEM / spill audit tests (fixed <= 11 keys).
_Q3_COMPILED_KERNELS: dict[str, Any] = {}


def _q3_record_kernel(name: str, compiled: Any) -> None:
    if compiled is not None:
        _Q3_COMPILED_KERNELS[name] = compiled


def _get_q3_compiled_kernels() -> dict[str, Any]:
    """Return dict of `{name: CompiledKernel}` populated on CUDA launches for S12 audit tests."""
    return dict(_Q3_COMPILED_KERNELS)


def _q3_dot_prec_for_dtype(dtype: torch.dtype) -> str:
    # TF32 Tensor Cores for BF16/FP16 (<3e-3 vs 7.8e-3 BF16 ULP), exact IEEE FP32 FMA for FP32.
    return "tf32" if dtype in (torch.bfloat16, torch.float16) else "ieee"


# =============================================================================
# B300 Triton Kernels
# =============================================================================

if _HAS_TRITON:

    # -------------------------------------------------------------------------
    # Kernel A: Fused Factorized FP32 SIREN Positional Embedding (+ optional FiLM)
    # -------------------------------------------------------------------------
    @triton.jit
    def _siren_pos_embed_fwd_kernel(
        ct_ptr, ch_ptr, cw_ptr,         # [KT], [KH], [KW] FP32 1D coordinates
        w0_ptr, b0_ptr,                 # [Hk, 3], [Hk]
        omega_scale_ptr,                # [Hk]
        gamma_ptr, beta_ptr,            # [B_out, Hk] (used only if HAS_FILM)
        out_ptr,                        # [B_out, G, Hk]
        omega_const,                    # float32 scalar 2*pi*omega_0_max
        KT, KH, KW, G,
        Hk: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_FILM: tl.constexpr,
    ):
        pid_g = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        g_mask = g_offs < G
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < Hk

        # Decode linear grid index -> (t, h, w)
        hw = KH * KW
        t_idx = g_offs // hw
        rem = g_offs % hw
        h_idx = rem // KW
        w_idx = rem % KW

        ct = tl.load(ct_ptr + t_idx, mask=g_mask, other=0.0).to(tl.float32)
        ch = tl.load(ch_ptr + h_idx, mask=g_mask, other=0.0).to(tl.float32)
        cw = tl.load(cw_ptr + w_idx, mask=g_mask, other=0.0).to(tl.float32)

        wt = tl.load(w0_ptr + h_offs * 3 + 0, mask=h_mask, other=0.0).to(tl.float32)
        wh = tl.load(w0_ptr + h_offs * 3 + 1, mask=h_mask, other=0.0).to(tl.float32)
        ww = tl.load(w0_ptr + h_offs * 3 + 2, mask=h_mask, other=0.0).to(tl.float32)
        b0 = tl.load(b0_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        sc = tl.load(omega_scale_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32) * omega_const

        # Strict FP32 pre-activation + sin (immune to BF16 autocast and TF32)
        pre = (
            ct[:, None] * wt[None, :]
            + ch[:, None] * wh[None, :]
            + cw[:, None] * ww[None, :]
            + b0[None, :]
        )
        s = tl.math.sin(pre * sc[None, :])

        if HAS_FILM:
            gam = tl.load(gamma_ptr + pid_b * Hk + h_offs, mask=h_mask, other=1.0).to(tl.float32)
            bet = tl.load(beta_ptr + pid_b * Hk + h_offs, mask=h_mask, other=0.0).to(tl.float32)
            s = s * gam[None, :] + bet[None, :]

        out_base = pid_b * G * Hk + g_offs[:, None] * Hk + h_offs[None, :]
        tl.store(out_ptr + out_base, s, mask=g_mask[:, None] & h_mask[None, :])

    @triton.jit
    def _siren_pos_embed_bwd_kernel(
        ct_ptr, ch_ptr, cw_ptr,
        w0_ptr, b0_ptr,
        omega_scale_ptr,
        gamma_ptr,
        dout_ptr,                       # [B_out, G, Hk]
        dw0_part_ptr,                   # [n_g_progs, Hk, 3]
        db0_part_ptr,                   # [n_g_progs, Hk]
        dsc_part_ptr,                   # [n_g_progs, Hk]
        dgam_part_ptr,                  # [B_out, n_g_progs, Hk] (if HAS_FILM)
        dbet_part_ptr,                  # [B_out, n_g_progs, Hk] (if HAS_FILM)
        omega_const,
        B_out, KT, KH, KW, G,
        n_g_progs,
        Hk: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_FILM: tl.constexpr,
    ):
        pid_g = tl.program_id(0).to(tl.int64)
        g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        g_mask = g_offs < G
        h_offs = tl.arange(0, BLOCK_H)
        h_mask = h_offs < Hk

        hw = KH * KW
        t_idx = g_offs // hw
        rem = g_offs % hw
        h_idx = rem // KW
        w_idx = rem % KW

        ct = tl.load(ct_ptr + t_idx, mask=g_mask, other=0.0).to(tl.float32)
        ch = tl.load(ch_ptr + h_idx, mask=g_mask, other=0.0).to(tl.float32)
        cw = tl.load(cw_ptr + w_idx, mask=g_mask, other=0.0).to(tl.float32)

        wt = tl.load(w0_ptr + h_offs * 3 + 0, mask=h_mask, other=0.0).to(tl.float32)
        wh = tl.load(w0_ptr + h_offs * 3 + 1, mask=h_mask, other=0.0).to(tl.float32)
        ww = tl.load(w0_ptr + h_offs * 3 + 2, mask=h_mask, other=0.0).to(tl.float32)
        b0 = tl.load(b0_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        sc = tl.load(omega_scale_ptr + h_offs, mask=h_mask, other=0.0).to(tl.float32)
        mul = sc * omega_const

        pre = (
            ct[:, None] * wt[None, :]
            + ch[:, None] * wh[None, :]
            + cw[:, None] * ww[None, :]
            + b0[None, :]
        )
        phase = pre * mul[None, :]
        s_val = tl.math.sin(phase)
        c_val = tl.math.cos(phase)

        # Sum ds across batch B_out (and accumulate per-batch dgam, dbet)
        ds_sum = tl.zeros((BLOCK_G, BLOCK_H), dtype=tl.float32)
        m2d = g_mask[:, None] & h_mask[None, :]
        G64 = tl.full((), G, tl.int64)
        Hk64 = tl.full((), Hk, tl.int64)
        ng64 = tl.full((), n_g_progs, tl.int64)
        for b in range(0, B_out):
            b64 = tl.full((), 1, tl.int64) * b
            dout = tl.load(
                dout_ptr + b64 * G64 * Hk64 + g_offs[:, None] * Hk64 + h_offs[None, :],
                mask=m2d,
                other=0.0,
            ).to(tl.float32)
            if HAS_FILM:
                gam = tl.load(gamma_ptr + b64 * Hk64 + h_offs, mask=h_mask, other=1.0).to(tl.float32)
                dgam_b = tl.sum(dout * s_val, axis=0)
                dbet_b = tl.sum(dout, axis=0)
                off_bf = (b64 * ng64 + pid_g) * Hk64 + h_offs
                tl.store(dgam_part_ptr + off_bf, dgam_b, mask=h_mask)
                tl.store(dbet_part_ptr + off_bf, dbet_b, mask=h_mask)
                ds_sum += dout * gam[None, :]
            else:
                ds_sum += dout

        dphase = ds_sum * c_val
        dsc = tl.sum(dphase * pre, axis=0) * omega_const
        dpre = dphase * mul[None, :]

        dwt = tl.sum(dpre * ct[:, None], axis=0)
        dwh = tl.sum(dpre * ch[:, None], axis=0)
        dww = tl.sum(dpre * cw[:, None], axis=0)
        db0 = tl.sum(dpre, axis=0)

        w_base = pid_g * Hk * 3
        tl.store(dw0_part_ptr + w_base + h_offs * 3 + 0, dwt, mask=h_mask)
        tl.store(dw0_part_ptr + w_base + h_offs * 3 + 1, dwh, mask=h_mask)
        tl.store(dw0_part_ptr + w_base + h_offs * 3 + 2, dww, mask=h_mask)
        tl.store(db0_part_ptr + pid_g * Hk + h_offs, db0, mask=h_mask)
        tl.store(dsc_part_ptr + pid_g * Hk + h_offs, dsc, mask=h_mask)

    # -------------------------------------------------------------------------
    # Kernel B: Fused Factorized 3D Gaussian Mask + BLH -> BHL Kernel Transpose
    # -------------------------------------------------------------------------
    @triton.jit
    def _gauss_mask_blh_to_bhl_fwd_kernel(
        kern_blh_ptr,                   # [Bk, KT, KH, KW, C]
        wt_ptr, wh_ptr, ww_ptr,         # [KT, C], [KH, C], [KW, C] FP32
        out_bhl_ptr,                    # [Bk, C, KT, KH, KW]
        Bk, KT, KH, KW, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bth = tl.program_id(2).to(tl.int64)

        b = pid_bth // (KT * KH)
        rem = pid_bth % (KT * KH)
        t = rem // KH
        h = rem % KH

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        wm = w_offs < KW
        cm = c_offs < C
        m2d = wm[:, None] & cm[None, :]

        # Load kernel tile [BLOCK_W, BLOCK_C] (coalesced along C!)
        in_base = ((b * KT + t) * KH + h) * KW * C
        k_tile = tl.load(
            kern_blh_ptr + in_base + w_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64),
            mask=m2d,
            other=0.0,
        ).to(tl.float32)

        # Factorized 1D Gaussian weights: zero exp() calls!
        wt_v = tl.load(wt_ptr + t * C + c_offs, mask=cm, other=0.0).to(tl.float32)
        wh_v = tl.load(wh_ptr + h * C + c_offs, mask=cm, other=0.0).to(tl.float32)
        ww_v = tl.load(
            ww_ptr + w_offs[:, None].to(tl.int64) * C + c_offs[None, :].to(tl.int64),
            mask=m2d,
            other=0.0,
        ).to(tl.float32)
        masked = k_tile * (wt_v * wh_v)[None, :] * ww_v

        # Transpose in registers -> [BLOCK_C, BLOCK_W] and store coalesced along W!
        out_t = tl.trans(masked)
        stride_c = tl.full((), KT, tl.int64) * KH * KW
        C64 = tl.full((), C, tl.int64)
        out_base = b * C64 * stride_c + (t * KH + h) * KW
        tl.store(
            out_bhl_ptr + out_base + c_offs[:, None].to(tl.int64) * stride_c + w_offs[None, :].to(tl.int64),
            out_t,
            mask=cm[:, None] & wm[None, :],
        )

    @triton.jit
    def _gauss_mask_blh_to_bhl_bwd_kernel(
        kern_blh_ptr,                   # [Bk, KT, KH, KW, C]
        wt_ptr, wh_ptr, ww_ptr,         # [KT, C], [KH, C], [KW, C] FP32
        dout_bhl_ptr,                   # [Bk, C, KT, KH, KW]
        dkern_blh_ptr,                  # [Bk, KT, KH, KW, C]
        dwt_part_ptr,                   # [Bk * KT * n_w, C] FP32 (ZERO atomics!)
        dwh_part_ptr,                   # [Bk * KT * n_w, KH, C] FP32 (ZERO atomics!)
        dww_part_ptr,                   # [Bk * KT, KW, C] FP32 (ZERO atomics!)
        Bk, KT, KH, KW, C, n_w,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bt = tl.program_id(2).to(tl.int64)

        KT64 = tl.full((), KT, tl.int64)
        KH64 = tl.full((), KH, tl.int64)
        KW64 = tl.full((), KW, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nw64 = tl.full((), n_w, tl.int64)

        b = pid_bt // KT64
        t = pid_bt % KT64
        part_id = pid_bt * nw64 + pid_w

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        wm = w_offs < KW
        cm = c_offs < C
        m2d = wm[:, None] & cm[None, :]
        stride_c = KT64 * KH64 * KW64

        wt_v = tl.load(wt_ptr + t * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        ww_v = tl.load(
            ww_ptr + w_offs[:, None].to(tl.int64) * C64 + c_offs[None, :].to(tl.int64),
            mask=m2d,
            other=0.0,
        ).to(tl.float32)
        dwt_acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dww_acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for h in range(0, KH):
            wh_v = tl.load(wh_ptr + h * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            out_base = b * C64 * stride_c + (t * KH64 + h) * KW64
            dout_cw = tl.load(
                dout_bhl_ptr + out_base + c_offs[:, None].to(tl.int64) * stride_c + w_offs[None, :].to(tl.int64),
                mask=cm[:, None] & wm[None, :],
                other=0.0,
            ).to(tl.float32)
            dout_wc = tl.trans(dout_cw)

            in_base = ((b * KT64 + t) * KH64 + h) * KW64 * C64
            k_tile = tl.load(
                kern_blh_ptr + in_base + w_offs[:, None].to(tl.int64) * C64 + c_offs[None, :].to(tl.int64),
                mask=m2d,
                other=0.0,
            ).to(tl.float32)

            dk = dout_wc * (wt_v * wh_v)[None, :] * ww_v
            tl.store(
                dkern_blh_ptr + in_base + w_offs[:, None].to(tl.int64) * C64 + c_offs[None, :].to(tl.int64),
                dk,
                mask=m2d,
            )
            prod = dout_wc * k_tile
            dww_acc += prod * (wt_v * wh_v)[None, :]
            sum_w_prod = tl.sum(prod * ww_v, axis=0)
            dwt_acc += sum_w_prod * wh_v
            tl.store(dwh_part_ptr + (part_id * KH64 + h) * C64 + c_offs, sum_w_prod * wt_v, mask=cm)

        tl.store(dwt_part_ptr + part_id * C64 + c_offs, dwt_acc, mask=cm)
        tl.store(
            dww_part_ptr + pid_bt * KW64 * C64 + w_offs[:, None].to(tl.int64) * C64 + c_offs[None, :].to(tl.int64),
            dww_acc,
            mask=m2d,
        )

    # -------------------------------------------------------------------------
    # Kernel C0: Fused B300 Depthwise 3D Conv3x3x3 (BLH -> BLH, 100% coalesced 128B!)
    # Keeps q, k, v in BLH so fwd, bwd_x (SIGN=-1), and PureFMA bwd_w are ALL
    # 100% coalesced along C (2.5-2.8x faster than BHL DWConv3d; zero v transpose!).
    # -------------------------------------------------------------------------
    @triton.jit
    def _dwconv3d_single_blh_conv_kernel(
        x_ptr,                          # [B, T, H, W, C]
        w_ptr,                          # [27, C] (coalesced along C!)
        y_ptr,                          # [B, T, H, W, C]
        T, H, W, C,
        T_SHIFT: tl.constexpr,          # 1 for bidirectional, 2 for causal_temporal
        SIGN: tl.constexpr,             # +1 for forward, -1 for backward_x
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bth = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)

        b = pid_bth // (T64 * H64)
        rem = pid_bth % (T64 * H64)
        t = rem // H64
        h = rem % H64

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        wm = w_offs < W
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)

        iw_m1 = w_offs - SIGN
        iw_0 = w_offs
        iw_p1 = w_offs + SIGN
        m_m1 = ((iw_m1 >= 0) & (iw_m1 < W))[:, None] & cm[None, :]
        m_0 = wm[:, None] & cm[None, :]
        m_p1 = ((iw_p1 >= 0) & (iw_p1 < W))[:, None] & cm[None, :]
        iw_m1_64 = iw_m1.to(tl.int64)
        iw_0_64 = iw_0.to(tl.int64)
        iw_p1_64 = iw_p1.to(tl.int64)

        acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        for kt in tl.static_range(3):
            in_t = t + SIGN * (kt - T_SHIFT)
            if (in_t >= 0) & (in_t < T64):
                for kh in tl.static_range(3):
                    in_h = h + SIGN * (kh - 1)
                    if (in_h >= 0) & (in_h < H64):
                        rb = ((b * T64 + in_t) * H64 + in_h) * W64 * C64
                        tap0 = (kt * 3 + kh) * 3
                        w0 = tl.load(w_ptr + (tap0 + 0) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                        w1 = tl.load(w_ptr + (tap0 + 1) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                        w2 = tl.load(w_ptr + (tap0 + 2) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                        acc += tl.load(x_ptr + rb + iw_m1_64[:, None] * C64 + c64[None, :], mask=m_m1, other=0.0).to(tl.float32) * w0[None, :]
                        acc += tl.load(x_ptr + rb + iw_0_64[:, None] * C64 + c64[None, :], mask=m_0, other=0.0).to(tl.float32) * w1[None, :]
                        acc += tl.load(x_ptr + rb + iw_p1_64[:, None] * C64 + c64[None, :], mask=m_p1, other=0.0).to(tl.float32) * w2[None, :]

        out_base = ((b * T64 + t) * H64 + h) * W64 * C64
        tl.store(y_ptr + out_base + iw_0_64[:, None] * C64 + c64[None, :], acc, mask=m_0)

    @triton.jit
    def _dwconv3d_single_blh_bwd_w_kernel(
        x_blh_ptr,                      # [B, T, H, W, C]
        dy_blh_ptr,                     # [B, T, H, W, C]
        dw_part_ptr,                    # [B * T, C, 27] FP32
        T, H, W, C,
        T_SHIFT: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        # Grid: (cdiv(C, BLOCK_C), B * T, 9) -> pid_ktkh = kt * 3 + kh.
        # Pure FMA accumulation into 3 [BLOCK_W, BLOCK_C] tiles across oh; single tl.sum at end!
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1).to(tl.int64)
        pid_ktkh = tl.program_id(2)
        kt = pid_ktkh // 3
        kh = pid_ktkh % 3

        T64 = tl.full((), T, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)

        b = pid_bt // T64
        ot = pid_bt % T64
        in_t = ot + kt - T_SHIFT

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)
        out_base = (pid_bt * C64 + c64) * 27 + pid_ktkh * 3

        if (in_t < 0) | (in_t >= T64):
            z = tl.zeros((BLOCK_C,), dtype=tl.float32)
            tl.store(dw_part_ptr + out_base + 0, z, mask=cm)
            tl.store(dw_part_ptr + out_base + 1, z, mask=cm)
            tl.store(dw_part_ptr + out_base + 2, z, mask=cm)
            return

        oh_start = 1 if kh == 0 else 0
        oh_end = (H - 1) if kh == 2 else H

        a0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for w0 in range(0, W, BLOCK_W):
            ow = w0 + tl.arange(0, BLOCK_W)
            wm = ow < W
            iw0 = ow - 1
            iw2 = ow + 1
            m0 = ((iw0 >= 0) & (iw0 < W))[:, None] & cm[None, :]
            m1 = wm[:, None] & cm[None, :]
            m2 = ((iw2 < W) & wm)[:, None] & cm[None, :]
            ow64 = ow.to(tl.int64)
            iw0_64 = iw0.to(tl.int64)
            iw2_64 = iw2.to(tl.int64)

            for oh in range(oh_start, oh_end):
                in_h = oh + kh - 1
                dy_rb = ((b * T64 + ot) * H64 + oh) * W64 * C64
                dy_wc = tl.load(
                    dy_blh_ptr + dy_rb + ow64[:, None] * C64 + c64[None, :],
                    mask=m1,
                    other=0.0,
                ).to(tl.float32)
                rb = ((b * T64 + in_t) * H64 + in_h) * W64 * C64
                a0 += tl.load(x_blh_ptr + rb + iw0_64[:, None] * C64 + c64[None, :], mask=m0, other=0.0).to(tl.float32) * dy_wc
                a1 += tl.load(x_blh_ptr + rb + ow64[:, None] * C64 + c64[None, :], mask=m1, other=0.0).to(tl.float32) * dy_wc
                a2 += tl.load(x_blh_ptr + rb + iw2_64[:, None] * C64 + c64[None, :], mask=m2, other=0.0).to(tl.float32) * dy_wc

        tl.store(dw_part_ptr + out_base + 0, tl.sum(a0, axis=0), mask=cm)
        tl.store(dw_part_ptr + out_base + 1, tl.sum(a1, axis=0), mask=cm)
        tl.store(dw_part_ptr + out_base + 2, tl.sum(a2, axis=0), mask=cm)

    # -------------------------------------------------------------------------
    # Kernel C0b: Fast Spatial 1x3x3 & Temporal 3x1x1 Depthwise Convs (BLH->BLH)
    # Used for short_conv_mode in {"spatial_2d", "separable"} (2.4-3.0x faster!)
    # -------------------------------------------------------------------------
    @triton.jit
    def _dwconv2d_single_blh_conv_kernel(
        x_ptr,                          # [B, T, H, W, C]
        w_ptr,                          # [9, C]
        y_ptr,                          # [B, T, H, W, C]
        T, H, W, C,
        SIGN: tl.constexpr,             # +1 for forward, -1 for backward_x
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_w = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bth = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)

        bt = pid_bth // H64
        h = pid_bth % H64

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        wm = w_offs < W
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)

        iw_m1 = w_offs - SIGN
        iw_0 = w_offs
        iw_p1 = w_offs + SIGN
        m_m1 = ((iw_m1 >= 0) & (iw_m1 < W))[:, None] & cm[None, :]
        m_0 = wm[:, None] & cm[None, :]
        m_p1 = ((iw_p1 >= 0) & (iw_p1 < W))[:, None] & cm[None, :]
        iw_m1_64 = iw_m1.to(tl.int64)
        iw_0_64 = iw_0.to(tl.int64)
        iw_p1_64 = iw_p1.to(tl.int64)

        acc = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        for kh in tl.static_range(3):
            in_h = h + SIGN * (kh - 1)
            if (in_h >= 0) & (in_h < H64):
                rb = (bt * H64 + in_h) * W64 * C64
                tap0 = kh * 3
                w0 = tl.load(w_ptr + (tap0 + 0) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                w1 = tl.load(w_ptr + (tap0 + 1) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                w2 = tl.load(w_ptr + (tap0 + 2) * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                acc += tl.load(x_ptr + rb + iw_m1_64[:, None] * C64 + c64[None, :], mask=m_m1, other=0.0).to(tl.float32) * w0[None, :]
                acc += tl.load(x_ptr + rb + iw_0_64[:, None] * C64 + c64[None, :], mask=m_0, other=0.0).to(tl.float32) * w1[None, :]
                acc += tl.load(x_ptr + rb + iw_p1_64[:, None] * C64 + c64[None, :], mask=m_p1, other=0.0).to(tl.float32) * w2[None, :]

        out_base = (bt * H64 + h) * W64 * C64
        tl.store(y_ptr + out_base + iw_0_64[:, None] * C64 + c64[None, :], acc, mask=m_0)

    @triton.jit
    def _dwconv2d_single_blh_bwd_w_kernel(
        x_blh_ptr,                      # [B, T, H, W, C]
        dy_blh_ptr,                     # [B, T, H, W, C]
        dw_part_ptr,                    # [B * T, C, 9] FP32
        T, H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1).to(tl.int64)
        kh = tl.program_id(2)

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)
        out_base = (pid_bt * C64 + c64) * 9 + kh * 3

        oh_start = 1 if kh == 0 else 0
        oh_end = (H - 1) if kh == 2 else H

        a0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        a1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        a2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for w0 in range(0, W, BLOCK_W):
            ow = w0 + tl.arange(0, BLOCK_W)
            wm = ow < W
            iw0 = ow - 1
            iw2 = ow + 1
            m0 = ((iw0 >= 0) & (iw0 < W))[:, None] & cm[None, :]
            m1 = wm[:, None] & cm[None, :]
            m2 = ((iw2 < W) & wm)[:, None] & cm[None, :]
            ow64 = ow.to(tl.int64)
            iw0_64 = iw0.to(tl.int64)
            iw2_64 = iw2.to(tl.int64)

            for oh in range(oh_start, oh_end):
                in_h = oh + kh - 1
                dy_rb = (pid_bt * H64 + oh) * W64 * C64
                dy_wc = tl.load(dy_blh_ptr + dy_rb + ow64[:, None] * C64 + c64[None, :], mask=m1, other=0.0).to(tl.float32)
                rb = (pid_bt * H64 + in_h) * W64 * C64
                a0 += tl.load(x_blh_ptr + rb + iw0_64[:, None] * C64 + c64[None, :], mask=m0, other=0.0).to(tl.float32) * dy_wc
                a1 += tl.load(x_blh_ptr + rb + ow64[:, None] * C64 + c64[None, :], mask=m1, other=0.0).to(tl.float32) * dy_wc
                a2 += tl.load(x_blh_ptr + rb + iw2_64[:, None] * C64 + c64[None, :], mask=m2, other=0.0).to(tl.float32) * dy_wc

        tl.store(dw_part_ptr + out_base + 0, tl.sum(a0, axis=0), mask=cm)
        tl.store(dw_part_ptr + out_base + 1, tl.sum(a1, axis=0), mask=cm)
        tl.store(dw_part_ptr + out_base + 2, tl.sum(a2, axis=0), mask=cm)

    @triton.jit
    def _dwconv1d_t_single_blh_conv_kernel(
        x_ptr,                          # [B, T, S, C]
        w_ptr,                          # [3, C]
        y_ptr,                          # [B, T, S, C]
        T, S, C,
        T_SHIFT: tl.constexpr,          # 1 for bidir, 2 for causal
        SIGN: tl.constexpr,             # +1 for fwd, -1 for bwd_x
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_c = tl.program_id(1)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)

        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        sm = s_offs < S
        cm = c_offs < C
        m = sm[:, None] & cm[None, :]
        s64 = s_offs.to(tl.int64)
        c64 = c_offs.to(tl.int64)

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for kt in tl.static_range(3):
            in_t = t + SIGN * (kt - T_SHIFT)
            if (in_t >= 0) & (in_t < T64):
                wk = tl.load(w_ptr + kt * C64 + c64, mask=cm, other=0.0).to(tl.float32)
                rb = (b * T64 + in_t) * S64 * C64
                xv = tl.load(x_ptr + rb + s64[:, None] * C64 + c64[None, :], mask=m, other=0.0).to(tl.float32)
                acc += xv * wk[None, :]

        out_base = (b * T64 + t) * S64 * C64
        tl.store(y_ptr + out_base + s64[:, None] * C64 + c64[None, :], acc, mask=m)

    @triton.jit
    def _dwconv1d_t_single_blh_bwd_w_kernel(
        x_ptr,                          # [B, T, S, C]
        dy_ptr,                         # [B, T, S, C]
        dw_part_ptr,                    # [B * T, C, 3] FP32
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_c = tl.program_id(0)
        pid_bt = tl.program_id(1).to(tl.int64)
        kt = tl.program_id(2)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)

        b = pid_bt // T64
        ot = pid_bt % T64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        c64 = c_offs.to(tl.int64)
        out_off = (pid_bt * C64 + c64) * 3 + kt

        in_t = ot + kt - T_SHIFT
        if (in_t < 0) | (in_t >= T64):
            tl.store(dw_part_ptr + out_off, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=cm)
            return

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        dy_base = (b * T64 + ot) * S64 * C64
        x_base = (b * T64 + in_t) * S64 * C64
        for s0 in range(0, S, BLOCK_S):
            s_offs = s0 + tl.arange(0, BLOCK_S)
            m = (s_offs < S)[:, None] & cm[None, :]
            s64 = s_offs.to(tl.int64)
            dy_v = tl.load(dy_ptr + dy_base + s64[:, None] * C64 + c64[None, :], mask=m, other=0.0).to(tl.float32)
            x_v = tl.load(x_ptr + x_base + s64[:, None] * C64 + c64[None, :], mask=m, other=0.0).to(tl.float32)
            acc += x_v * dy_v
        tl.store(dw_part_ptr + out_off, tl.sum(acc, axis=0), mask=cm)

    # -------------------------------------------------------------------------
    # Kernel C: Fused BLH -> BHL Inner Gate (L2Norm(q) * SiLU(k) -> RMSNorm)
    # Reads q, k coalesced in BLH [B, N, C] and writes z directly in BHL [B, C, N]!
    # Exact 2-pass backward using dot_q = c_rms * (C * eps * rstd^2) (-33% HBM reads!).
    # -------------------------------------------------------------------------
    @triton.jit
    def _blh_to_bhl_inner_gate_norm_fwd_kernel(
        q_blh_ptr, k_blh_ptr,           # [B, N, C] each
        w_ptr,                          # [C]
        z_bhl_ptr,                      # [B, C, N]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        C, N,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N

        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        blh_base = pid_b * N64 * C64
        bhl_base = pid_b * C64 * N64

        q_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)
        qk_sq = tl.zeros((BLOCK_N,), dtype=tl.float32)

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m = n_mask[:, None] & c_mask[None, :]
            off = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            q = tl.load(q_blh_ptr + off, mask=m, other=0.0).to(tl.float32)
            k = tl.load(k_blh_ptr + off, mask=m, other=0.0).to(tl.float32)
            sk = k * tl.sigmoid(k)
            u_raw = q * sk
            q_sq += tl.sum(q * q, axis=1)
            qk_sq += tl.sum(u_raw * u_raw, axis=1)

        inv_ql2 = 1.0 / tl.maximum(tl.sqrt(q_sq), 1e-12)
        ms = (qk_sq * inv_ql2 * inv_ql2) / C
        rstd = tl.math.rsqrt(ms + eps)
        combined = inv_ql2 * rstd

        bn_off = pid_b * N64 + n_offs
        tl.store(inv_ql2_ptr + bn_off, inv_ql2, mask=n_mask)
        tl.store(rstd_ptr + bn_off, rstd, mask=n_mask)

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            q = tl.load(q_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            k = tl.load(k_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            sk = k * tl.sigmoid(k)
            z_nc = (q * sk) * combined[:, None] * w[None, :]
            z_cn = tl.trans(z_nc)
            tl.store(
                z_bhl_ptr + bhl_base + c_offs[:, None] * N64 + n_offs[None, :],
                z_cn,
                mask=c_mask[:, None] & n_mask[None, :],
            )

    @triton.jit
    def _blh_to_bhl_inner_gate_norm_bwd_kernel(
        q_blh_ptr, k_blh_ptr,           # [B, N, C] each
        w_ptr,                          # [C]
        dz_bhl_ptr,                     # [B, C, N]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        dq_blh_ptr, dk_blh_ptr,         # [B, N, C] each
        dw_part_ptr,                    # [n_progs, C] FP32
        B, C, N,
        n_n_progs,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        prog_id = pid_b * n_n_progs + pid_n

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)
        blh_base = pid_b * N64 * C64
        bhl_base = pid_b * C64 * N64

        bn_off = pid_b * N64 + n_offs
        inv_ql2 = tl.load(inv_ql2_ptr + bn_off, mask=n_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + bn_off, mask=n_mask, other=0.0).to(tl.float32)
        combined = inv_ql2 * rstd

        # Pass 1: accumulate c_rms & dw_part; exact identity dot_q = c_rms * C * eps * rstd^2
        # eliminates Pass 2 completely (-33% HBM reads, zero catastrophic cancellation!).
        c_rms = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            q = tl.load(q_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            k = tl.load(k_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            dz_cn = tl.load(
                dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + n_offs[None, :],
                mask=c_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dz = tl.trans(dz_cn)
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            u_hat = (q * (k * tl.sigmoid(k))) * combined[:, None]
            dw_c = tl.sum(tl.where(m_nc, dz * u_hat, 0.0), axis=0)
            tl.store(dw_part_ptr + prog_id * C64 + c_offs, dw_c, mask=c_mask)
            c_rms += tl.sum(tl.where(m_nc, (dz * w[None, :]) * u_hat, 0.0), axis=1)
        c_rms = c_rms / C
        dot_q = c_rms * (C * eps) * (rstd * rstd)

        # Pass 2: compute exact dq and dk
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            q = tl.load(q_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            k = tl.load(k_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            dz_cn = tl.load(
                dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + n_offs[None, :],
                mask=c_mask[:, None] & n_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dz = tl.trans(dz_cn)
            w = tl.load(w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(k)
            sk = k * sig
            q_hat = q * inv_ql2[:, None]
            u_hat = q_hat * sk * rstd[:, None]
            du = (dz * w[None, :] - u_hat * c_rms[:, None]) * rstd[:, None]
            dq_hat = du * sk
            dq = (dq_hat - q_hat * dot_q[:, None]) * inv_ql2[:, None]
            dk = du * q_hat * (sig * (1.0 + k * (1.0 - sig)))
            tl.store(dq_blh_ptr + off_nc, dq, mask=m_nc)
            tl.store(dk_blh_ptr + off_nc, dk, mask=m_nc)

    # -------------------------------------------------------------------------
    # Kernel D: Fused BHL (h, optional z) + BLH (v) -> BLH Outer Gate + RMSNorm
    # Zero transpose on v in both forward and backward!
    # When USE_SHORTCUT=False (2d_plus_1d_* mode), skips z loads & dz_shortcut writes!
    # -------------------------------------------------------------------------
    @triton.jit
    def _bhl_outer_gate_norm_to_blh_fwd_kernel(
        h_ptr,                          # [B, C, N]
        z_ptr,                          # [B, C, N] (used only if USE_SHORTCUT)
        v_blh_ptr,                      # [B, N, C]
        shortcut_ptr,                   # [C] (used only if USE_SHORTCUT)
        out_w_ptr,                      # [C]
        y_blh_ptr,                      # [B, N, C]
        rstd_ptr,                       # [B, N] FP32
        C, N,
        eps: tl.constexpr,
        USE_SHORTCUT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        bhl_base = pid_b * C64 * N64
        blh_base = pid_b * N64 * C64

        ms = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_cn = c_mask[:, None] & n_mask[None, :]
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_cn = bhl_base + c_offs[:, None] * N64 + n_offs[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
            v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            if USE_SHORTCUT:
                z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                h_tot = h + s[None, :] * z
            else:
                h_tot = h
            y_pre = tl.sigmoid(v) * h_tot
            ms += tl.sum(y_pre * y_pre, axis=1)

        rstd = tl.math.rsqrt(ms / C + eps)
        tl.store(rstd_ptr + pid_b * N64 + n_offs, rstd, mask=n_mask)

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_cn = c_mask[:, None] & n_mask[None, :]
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_cn = bhl_base + c_offs[:, None] * N64 + n_offs[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
            v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(out_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            if USE_SHORTCUT:
                z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                h_tot = h + s[None, :] * z
            else:
                h_tot = h
            y_nc = (tl.sigmoid(v) * h_tot) * rstd[:, None] * ow[None, :]
            tl.store(y_blh_ptr + off_nc, y_nc, mask=m_nc)

    @triton.jit
    def _bhl_outer_gate_norm_to_blh_bwd_kernel(
        h_ptr, z_ptr, v_blh_ptr,
        shortcut_ptr, out_w_ptr,
        dy_blh_ptr,                     # [B, N, C]
        rstd_ptr,                       # [B, N] FP32
        dh_ptr,                         # [B, C, N]
        dz_shortcut_ptr,                # [B, C, N] (used only if USE_SHORTCUT)
        dv_blh_ptr,                     # [B, N, C]
        ds_part_ptr,                    # [n_progs, C] FP32 (used only if USE_SHORTCUT)
        dow_part_ptr,                   # [n_progs, C] FP32
        C, N, n_n_progs,
        USE_SHORTCUT: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        prog_id = pid_b * n_n_progs + pid_n

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        n_mask = n_offs < N
        N64 = tl.full((), N, tl.int64)
        C64 = tl.full((), C, tl.int64)

        bhl_base = pid_b * C64 * N64
        blh_base = pid_b * N64 * C64
        rstd = tl.load(rstd_ptr + pid_b * N64 + n_offs, mask=n_mask, other=0.0).to(tl.float32)

        c_rms = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_cn = c_mask[:, None] & n_mask[None, :]
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_cn = bhl_base + c_offs[:, None] * N64 + n_offs[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
            v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(out_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            if USE_SHORTCUT:
                z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                h_tot = h + s[None, :] * z
            else:
                h_tot = h
            y_hat = (tl.sigmoid(v) * h_tot) * rstd[:, None]
            dow_c = tl.sum(tl.where(m_nc, dy * y_hat, 0.0), axis=0)
            tl.store(dow_part_ptr + prog_id * C64 + c_offs, dow_c, mask=c_mask)
            c_rms += tl.sum(tl.where(m_nc, (dy * ow[None, :]) * y_hat, 0.0), axis=1)
        c_rms = c_rms / C

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_cn = c_mask[:, None] & n_mask[None, :]
            m_nc = n_mask[:, None] & c_mask[None, :]
            off_cn = bhl_base + c_offs[:, None] * N64 + n_offs[None, :]
            off_nc = blh_base + n_offs[:, None] * C64 + c_offs[None, :]
            h = tl.trans(tl.load(h_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
            v = tl.load(v_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(out_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            dy = tl.load(dy_blh_ptr + off_nc, mask=m_nc, other=0.0).to(tl.float32)
            sig_v = tl.sigmoid(v)
            if USE_SHORTCUT:
                z = tl.trans(tl.load(z_ptr + off_cn, mask=m_cn, other=0.0).to(tl.float32))
                s = tl.load(shortcut_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                h_tot = h + s[None, :] * z
            else:
                h_tot = h
            y_hat = (sig_v * h_tot) * rstd[:, None]
            dy_pre = (dy * ow[None, :] - y_hat * c_rms[:, None]) * rstd[:, None]
            dh_tot = dy_pre * sig_v
            dv = dy_pre * h_tot * sig_v * (1.0 - sig_v)
            tl.store(dh_ptr + off_cn, tl.trans(dh_tot), mask=m_cn)
            tl.store(dv_blh_ptr + off_nc, dv, mask=m_nc)
            if USE_SHORTCUT:
                ds_c = tl.sum(tl.where(m_nc, dh_tot * z, 0.0), axis=0)
                tl.store(dz_shortcut_ptr + off_cn, tl.trans(dh_tot * s[None, :]), mask=m_cn)
                tl.store(ds_part_ptr + prog_id * C64 + c_offs, ds_c, mask=c_mask)

    # -------------------------------------------------------------------------
    # Kernel E1 & E2: Single-CTA Triton 2D Matrix-DFT RFFT2 & IRFFT2 (FH, FW <= 64)
    # Operates with ZERO complex64 dtype and ZERO padded HBM buffer!
    # -------------------------------------------------------------------------
    @triton.jit
    def _triton_rfft2_64_nyq_kernel(
        x_ptr,                          # [N_frames, H_in, W_in]
        Wr_re_ptr, Wr_im_ptr,           # [W_in_pad, 32] (fw = 0..31 ONLY!)
        Wh_re_ptr, Wh_im_ptr,           # [64, H_in_pad]
        w_sign_ptr,                     # [W_in_pad] (-1)^w for exact real fw=32 Nyquist!
        out_re_ptr, out_im_ptr,         # [N_frames, 64, 33]
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)

        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        x = tl.load(x_ptr + pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        # Row RFFT for fw=0..31: [H_in_pad, 32] (half the FLOPs & registers vs 64!)
        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)

        # Exact real Nyquist mode fw=32: sum_w x[h,w]*(-1)^w
        ws = tl.load(w_sign_ptr + w_offs)
        nyq_row = tl.sum(x * ws[None, :], axis=1)

        # Deferred load of Wh after x, Wr are dead -> zero register spill!
        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])

        out_r = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        out_i = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
        nyq_r = tl.sum(Wh_r * nyq_row[None, :], axis=1)
        nyq_i = tl.sum(Wh_i * nyq_row[None, :], axis=1)

        out_base = pid * (64 * 33)
        tl.store(out_re_ptr + out_base + fh_offs[:, None] * 33 + fw_offs[None, :], out_r)
        tl.store(out_im_ptr + out_base + fh_offs[:, None] * 33 + fw_offs[None, :], out_i)
        tl.store(out_re_ptr + out_base + fh_offs * 33 + 32, nyq_r)
        tl.store(out_im_ptr + out_base + fh_offs * 33 + 32, nyq_i)

    @triton.jit
    def _triton_irfft2_64_nyq_crop_kernel(
        in_re_ptr, in_im_ptr,           # [N_frames, 64, 33]
        IWh_re_ptr, IWh_im_ptr,         # [H_out_pad, 64]
        IWr_re_ptr, IWr_im_ptr,         # [32, W_out_pad] (fw = 0..31 ONLY!)
        w_nyq_ptr,                      # [W_out_pad] cos(pi * (crop_w + w)) / 64.0
        out_ptr,                        # [N_frames, H_out, W_out]
        H_out: tl.constexpr, W_out: tl.constexpr,
        H_out_pad: tl.constexpr, W_out_pad: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        ho_offs = tl.arange(0, H_out_pad)
        wo_offs = tl.arange(0, W_out_pad)

        in_base = pid * (64 * 33)
        xr = tl.load(in_re_ptr + in_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
        xi = tl.load(in_im_ptr + in_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
        IWh_r = tl.load(IWh_re_ptr + ho_offs[:, None] * 64 + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + ho_offs[:, None] * 64 + fh_offs[None, :])

        col_r = tl.dot(IWh_r, xr, input_precision=PREC) - tl.dot(IWh_i, xi, input_precision=PREC)
        col_i = tl.dot(IWh_r, xi, input_precision=PREC) + tl.dot(IWh_i, xr, input_precision=PREC)

        nr = tl.load(in_re_ptr + in_base + fh_offs * 33 + 32).to(tl.float32)
        ni = tl.load(in_im_ptr + in_base + fh_offs * 33 + 32).to(tl.float32)
        nyq_col_r = tl.sum(IWh_r * nr[None, :] - IWh_i * ni[None, :], axis=1)

        # Deferred load of IWr after xr, xi, IWh are dead -> zero register spill! (3.3x faster!)
        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        wn = tl.load(w_nyq_ptr + wo_offs)

        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]
        om = (ho_offs[:, None] < H_out) & (wo_offs[None, :] < W_out)
        tl.store(out_ptr + pid * (H_out * W_out) + ho_offs[:, None] * W_out + wo_offs[None, :], y, mask=om)

    @triton.jit
    def _crop_cast_2d_frames_kernel(
        src_ptr,                        # [N_frames, FH, FW] FP32
        dst_ptr,                        # [N_frames, H_out, W_out] out_dtype
        FH, FW, crop_h, crop_w, H_out, W_out,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        # Put N_frames on gridDim.x (limit 2^31-1) instead of gridDim.z (limit 65,535):
        # B=4, C=2048, T=8 at 640^2 has N_frames = 65,536 > 65,535!
        pid_f = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        pid_w = tl.program_id(2)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        m = (h_offs[:, None] < H_out) & (w_offs[None, :] < W_out)
        FH64 = tl.full((), FH, tl.int64)
        FW64 = tl.full((), FW, tl.int64)
        HO64 = tl.full((), H_out, tl.int64)
        WO64 = tl.full((), W_out, tl.int64)
        src_base = pid_f * FH64 * FW64
        dst_base = pid_f * HO64 * WO64
        val = tl.load(
            src_ptr + src_base + (h_offs[:, None].to(tl.int64) + crop_h) * FW64 + (w_offs[None, :].to(tl.int64) + crop_w),
            mask=m,
            other=0.0,
        )
        tl.store(
            dst_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            val,
            mask=m,
        )

    @triton.jit
    def _triton_rfft2_2d_kernel(
        x_ptr,                          # [N_frames, H_in, W_in]
        Wr_re_ptr, Wr_im_ptr,           # [W_in_pad, FWh_pad]
        Wh_re_ptr, Wh_im_ptr,           # [FH_pad, H_in_pad]
        out_re_ptr, out_im_ptr,         # [N_frames, FH, FW_half]
        H_in: tl.constexpr, W_in: tl.constexpr,
        FH: tl.constexpr, FW_half: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        FH_pad: tl.constexpr, FWh_pad: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, FH_pad)
        fw_offs = tl.arange(0, FWh_pad)

        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        x_base = pid * (H_in * W_in)
        x = tl.load(x_ptr + x_base + h_offs[:, None] * W_in + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWh_pad + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWh_pad + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)

        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        out_r = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        out_i = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)

        om = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_half)
        out_base = pid * (FH * FW_half)
        tl.store(out_re_ptr + out_base + fh_offs[:, None] * FW_half + fw_offs[None, :], out_r, mask=om)
        tl.store(out_im_ptr + out_base + fh_offs[:, None] * FW_half + fw_offs[None, :], out_i, mask=om)

    @triton.jit
    def _triton_irfft2_2d_crop_kernel(
        in_re_ptr, in_im_ptr,           # [N_frames, FH, FW_half]
        IWh_re_ptr, IWh_im_ptr,         # [H_out_pad, FH_pad]
        IWr_re_ptr, IWr_im_ptr,         # [FWh_pad, W_out_pad]
        out_ptr,                        # [N_frames, H_out, W_out]
        FH: tl.constexpr, FW_half: tl.constexpr,
        H_out: tl.constexpr, W_out: tl.constexpr,
        FH_pad: tl.constexpr, FWh_pad: tl.constexpr,
        H_out_pad: tl.constexpr, W_out_pad: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        fh_offs = tl.arange(0, FH_pad)
        fw_offs = tl.arange(0, FWh_pad)
        ho_offs = tl.arange(0, H_out_pad)
        wo_offs = tl.arange(0, W_out_pad)

        im_mask = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_half)
        in_base = pid * (FH * FW_half)
        xr = tl.load(in_re_ptr + in_base + fh_offs[:, None] * FW_half + fw_offs[None, :], mask=im_mask, other=0.0).to(tl.float32)
        xi = tl.load(in_im_ptr + in_base + fh_offs[:, None] * FW_half + fw_offs[None, :], mask=im_mask, other=0.0).to(tl.float32)

        IWh_r = tl.load(IWh_re_ptr + ho_offs[:, None] * FH_pad + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + ho_offs[:, None] * FH_pad + fh_offs[None, :])
        col_r = tl.dot(IWh_r, xr, input_precision=PREC) - tl.dot(IWh_i, xi, input_precision=PREC)
        col_i = tl.dot(IWh_r, xi, input_precision=PREC) + tl.dot(IWh_i, xr, input_precision=PREC)

        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)

        om = (ho_offs[:, None] < H_out) & (wo_offs[None, :] < W_out)
        out_base = pid * (H_out * W_out)
        tl.store(out_ptr + out_base + ho_offs[:, None] * W_out + wo_offs[None, :], y, mask=om)

    # -------------------------------------------------------------------------
    # Kernel F: Stage 2 Fused Temporal Matrix-DFT -> ComplexMul -> Cropped IDFT
    # Supports both split (re, im) [INTERLEAVED=False] and cuFFT view_as_real
    # interleaved [..., M, 2] [INTERLEAVED=True], plus grouped kernels (GROUP_SIZE)!
    # -------------------------------------------------------------------------
    @triton.jit
    def _temporal_fftconv_fwd_kernel(
        x_re_ptr, x_im_ptr,             # if INTERLEAVED: x_re_ptr is [B, C, T, M, 2], x_im_ptr unused
        k_re_ptr, k_im_ptr,             # if INTERLEAVED: k_re_ptr is [Bk, C_k, KT, M, 2], k_im_ptr unused
        y_re_ptr, y_im_ptr,             # if INTERLEAVED: y_re_ptr is [B, C, T, M, 2], y_im_ptr unused
        Wx_re_ptr, Wx_im_ptr,           # [FT_pad, T_pad]
        Wk_re_ptr, Wk_im_ptr,           # [FT_pad, KT_pad]
        Wi_re_ptr, Wi_im_ptr,           # [T_pad, FT_pad]
        B, C, C_k, M,
        T: tl.constexpr, KT: tl.constexpr, FT: tl.constexpr,
        T_PAD: tl.constexpr, KT_PAD: tl.constexpr, FT_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        t_offs = tl.arange(0, T_PAD).to(tl.int64)
        t_mask = t_offs < T
        kt_offs = tl.arange(0, KT_PAD).to(tl.int64)
        kt_mask = kt_offs < KT
        f_offs = tl.arange(0, FT_PAD).to(tl.int64)

        Wxr = tl.load(Wx_re_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
        Wxi = tl.load(Wx_im_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
        Wkr = tl.load(Wk_re_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
        Wki = tl.load(Wk_im_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
        Wir = tl.load(Wi_re_ptr + t_offs[:, None] * FT_PAD + f_offs[None, :])
        Wii = tl.load(Wi_im_ptr + t_offs[:, None] * FT_PAD + f_offs[None, :])

        xm = t_mask[:, None] & m_mask[None, :]
        km = kt_mask[:, None] & m_mask[None, :]
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b = pid_bck // Ck64
            ck = pid_bck % Ck64
            k_base = (b * Ck64 + ck) * KT * M64
            if INTERLEAVED:
                k_off = (k_base + kt_offs[:, None] * M64 + m_offs[None, :]) * 2
                kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
                ki = tl.load(k_re_ptr + k_off + 1, mask=km, other=0.0).to(tl.float32)
            else:
                k_off = k_base + kt_offs[:, None] * M64 + m_offs[None, :]
                kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + k_off, mask=km, other=0.0).to(tl.float32)

            Khr = tl.dot(Wkr, kr, input_precision=PREC) - tl.dot(Wki, ki, input_precision=PREC)
            Khi = tl.dot(Wkr, ki, input_precision=PREC) + tl.dot(Wki, kr, input_precision=PREC)

            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                x_base = (b * C64 + c) * T * M64
                if INTERLEAVED:
                    x_off = (x_base + t_offs[:, None] * M64 + m_offs[None, :]) * 2
                    xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    xi = tl.load(x_re_ptr + x_off + 1, mask=xm, other=0.0).to(tl.float32)
                else:
                    x_off = x_base + t_offs[:, None] * M64 + m_offs[None, :]
                    xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    xi = tl.load(x_im_ptr + x_off, mask=xm, other=0.0).to(tl.float32)

                Xhr = tl.dot(Wxr, xr, input_precision=PREC) - tl.dot(Wxi, xi, input_precision=PREC)
                Xhi = tl.dot(Wxr, xi, input_precision=PREC) + tl.dot(Wxi, xr, input_precision=PREC)
                Yhr = Xhr * Khr - Xhi * Khi
                Yhi = Xhr * Khi + Xhi * Khr
                Ytr = tl.dot(Wir, Yhr, input_precision=PREC) - tl.dot(Wii, Yhi, input_precision=PREC)
                Yti = tl.dot(Wir, Yhi, input_precision=PREC) + tl.dot(Wii, Yhr, input_precision=PREC)

                if INTERLEAVED:
                    tl.store(y_re_ptr + x_off, Ytr, mask=xm)
                    tl.store(y_re_ptr + x_off + 1, Yti, mask=xm)
                else:
                    tl.store(y_re_ptr + x_off, Ytr, mask=xm)
                    tl.store(y_im_ptr + x_off, Yti, mask=xm)
        else:
            ck = pid_bck
            k_base = ck * KT * M64
            if INTERLEAVED:
                k_off = (k_base + kt_offs[:, None] * M64 + m_offs[None, :]) * 2
                kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
                ki = tl.load(k_re_ptr + k_off + 1, mask=km, other=0.0).to(tl.float32)
            else:
                k_off = k_base + kt_offs[:, None] * M64 + m_offs[None, :]
                kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
                ki = tl.load(k_im_ptr + k_off, mask=km, other=0.0).to(tl.float32)

            Khr = tl.dot(Wkr, kr, input_precision=PREC) - tl.dot(Wki, ki, input_precision=PREC)
            Khi = tl.dot(Wkr, ki, input_precision=PREC) + tl.dot(Wki, kr, input_precision=PREC)

            for b in range(0, B):
                b64 = tl.full((), 1, tl.int64) * b
                for g in range(0, GROUP_SIZE):
                    c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                    x_base = (b64 * C64 + c) * T * M64
                    if INTERLEAVED:
                        x_off = (x_base + t_offs[:, None] * M64 + m_offs[None, :]) * 2
                        xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                        xi = tl.load(x_re_ptr + x_off + 1, mask=xm, other=0.0).to(tl.float32)
                    else:
                        x_off = x_base + t_offs[:, None] * M64 + m_offs[None, :]
                        xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                        xi = tl.load(x_im_ptr + x_off, mask=xm, other=0.0).to(tl.float32)

                    Xhr = tl.dot(Wxr, xr, input_precision=PREC) - tl.dot(Wxi, xi, input_precision=PREC)
                    Xhi = tl.dot(Wxr, xi, input_precision=PREC) + tl.dot(Wxi, xr, input_precision=PREC)
                    Yhr = Xhr * Khr - Xhi * Khi
                    Yhi = Xhr * Khi + Xhi * Khr
                    Ytr = tl.dot(Wir, Yhr, input_precision=PREC) - tl.dot(Wii, Yhi, input_precision=PREC)
                    Yti = tl.dot(Wir, Yhi, input_precision=PREC) + tl.dot(Wii, Yhr, input_precision=PREC)

                    if INTERLEAVED:
                        tl.store(y_re_ptr + x_off, Ytr, mask=xm)
                        tl.store(y_re_ptr + x_off + 1, Yti, mask=xm)
                    else:
                        tl.store(y_re_ptr + x_off, Ytr, mask=xm)
                        tl.store(y_im_ptr + x_off, Yti, mask=xm)

    @triton.jit
    def _temporal_fftconv_bwd_kernel(
        x_re_ptr, x_im_ptr,
        k_re_ptr, k_im_ptr,
        dy_re_ptr, dy_im_ptr,           # spatial RFFT2 of unshifted dy [B, C, T, M]
        dx_re_ptr, dx_im_ptr,           # output spatial spectrum [B, C, T, M]
        dk_re_ptr, dk_im_ptr,           # output spatial spectrum [Bk, C_k, KT, M]
        Wx_re_ptr, Wx_im_ptr,           # [FT_pad, T_pad]
        Wk_re_ptr, Wk_im_ptr,           # [FT_pad, KT_pad]
        Wg_re_ptr, Wg_im_ptr,           # [FT_pad, T_pad]
        Wdx_re_ptr, Wdx_im_ptr,         # [T_pad, FT_pad]
        Wdk_re_ptr, Wdk_im_ptr,         # [KT_pad, FT_pad]
        Ps_re_ptr, Ps_im_ptr,           # [M] spatial phase shift exp(-i 2pi (fh*ch/FH + fw*cw/FW))
        B, C, C_k, M,
        T: tl.constexpr, KT: tl.constexpr, FT: tl.constexpr,
        T_PAD: tl.constexpr, KT_PAD: tl.constexpr, FT_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        INTERLEAVED: tl.constexpr,
        BLOCK_M: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        t_offs = tl.arange(0, T_PAD).to(tl.int64)
        t_mask = t_offs < T
        kt_offs = tl.arange(0, KT_PAD).to(tl.int64)
        kt_mask = kt_offs < KT
        f_offs = tl.arange(0, FT_PAD).to(tl.int64)

        Wxr = tl.load(Wx_re_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
        Wxi = tl.load(Wx_im_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
        Wkr = tl.load(Wk_re_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
        Wki = tl.load(Wk_im_ptr + f_offs[:, None] * KT_PAD + kt_offs[None, :])
        Wgr = tl.load(Wg_re_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])
        Wgi = tl.load(Wg_im_ptr + f_offs[:, None] * T_PAD + t_offs[None, :])

        Psr = tl.load(Ps_re_ptr + m_offs, mask=m_mask, other=1.0).to(tl.float32)
        Psi = tl.load(Ps_im_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)

        xm = t_mask[:, None] & m_mask[None, :]
        km = kt_mask[:, None] & m_mask[None, :]
        M64 = tl.full((), M, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b = pid_bck // Ck64
            ck = pid_bck % Ck64
            k_base = (b * Ck64 + ck) * KT * M64
        else:
            b = tl.full((), 0, tl.int64)
            ck = pid_bck
            k_base = ck * KT * M64

        if INTERLEAVED:
            k_off = (k_base + kt_offs[:, None] * M64 + m_offs[None, :]) * 2
            kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
            ki = tl.load(k_re_ptr + k_off + 1, mask=km, other=0.0).to(tl.float32)
        else:
            k_off = k_base + kt_offs[:, None] * M64 + m_offs[None, :]
            kr = tl.load(k_re_ptr + k_off, mask=km, other=0.0).to(tl.float32)
            ki = tl.load(k_im_ptr + k_off, mask=km, other=0.0).to(tl.float32)

        Khr = tl.dot(Wkr, kr, input_precision=PREC) - tl.dot(Wki, ki, input_precision=PREC)
        Khi = tl.dot(Wkr, ki, input_precision=PREC) + tl.dot(Wki, kr, input_precision=PREC)

        Wdxr = tl.load(Wdx_re_ptr + t_offs[:, None] * FT_PAD + f_offs[None, :])
        Wdxi = tl.load(Wdx_im_ptr + t_offs[:, None] * FT_PAD + f_offs[None, :])
        dKhr_acc = tl.zeros((FT_PAD, BLOCK_M), dtype=tl.float32)
        dKhi_acc = tl.zeros((FT_PAD, BLOCK_M), dtype=tl.float32)

        b_start = b if FILM_BATCHED else tl.full((), 0, tl.int64)
        b_count = 1 if FILM_BATCHED else B
        for bi in range(0, b_count):
            b_cur = b_start + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                x_base = (b_cur * C64 + c) * T * M64
                if INTERLEAVED:
                    x_off = (x_base + t_offs[:, None] * M64 + m_offs[None, :]) * 2
                    xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    xi = tl.load(x_re_ptr + x_off + 1, mask=xm, other=0.0).to(tl.float32)
                    dyr_raw = tl.load(dy_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    dyi_raw = tl.load(dy_re_ptr + x_off + 1, mask=xm, other=0.0).to(tl.float32)
                else:
                    x_off = x_base + t_offs[:, None] * M64 + m_offs[None, :]
                    xr = tl.load(x_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    xi = tl.load(x_im_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    dyr_raw = tl.load(dy_re_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
                    dyi_raw = tl.load(dy_im_ptr + x_off, mask=xm, other=0.0).to(tl.float32)

                dyr = dyr_raw * Psr[None, :] - dyi_raw * Psi[None, :]
                dyi = dyr_raw * Psi[None, :] + dyi_raw * Psr[None, :]

                Xhr = tl.dot(Wxr, xr, input_precision=PREC) - tl.dot(Wxi, xi, input_precision=PREC)
                Xhi = tl.dot(Wxr, xi, input_precision=PREC) + tl.dot(Wxi, xr, input_precision=PREC)
                Ghr = tl.dot(Wgr, dyr, input_precision=PREC) - tl.dot(Wgi, dyi, input_precision=PREC)
                Ghi = tl.dot(Wgr, dyi, input_precision=PREC) + tl.dot(Wgi, dyr, input_precision=PREC)

                dXhr = Ghr * Khr + Ghi * Khi
                dXhi = Ghi * Khr - Ghr * Khi
                dKhr_acc += Ghr * Xhr + Ghi * Xhi
                dKhi_acc += Ghi * Xhr - Ghr * Xhi

                dx_r = tl.dot(Wdxr, dXhr, input_precision=PREC) - tl.dot(Wdxi, dXhi, input_precision=PREC)
                dx_i = tl.dot(Wdxr, dXhi, input_precision=PREC) + tl.dot(Wdxi, dXhr, input_precision=PREC)
                if INTERLEAVED:
                    tl.store(dx_re_ptr + x_off, dx_r, mask=xm)
                    tl.store(dx_re_ptr + x_off + 1, dx_i, mask=xm)
                else:
                    tl.store(dx_re_ptr + x_off, dx_r, mask=xm)
                    tl.store(dx_im_ptr + x_off, dx_i, mask=xm)

        Wdkr = tl.load(Wdk_re_ptr + kt_offs[:, None] * FT_PAD + f_offs[None, :])
        Wdki = tl.load(Wdk_im_ptr + kt_offs[:, None] * FT_PAD + f_offs[None, :])
        dk_r = tl.dot(Wdkr, dKhr_acc, input_precision=PREC) - tl.dot(Wdki, dKhi_acc, input_precision=PREC)
        dk_i = tl.dot(Wdkr, dKhi_acc, input_precision=PREC) + tl.dot(Wdki, dKhr_acc, input_precision=PREC)
        if INTERLEAVED:
            tl.store(dk_re_ptr + k_off, dk_r, mask=km)
            tl.store(dk_re_ptr + k_off + 1, dk_i, mask=km)
        else:
            tl.store(dk_re_ptr + k_off, dk_r, mask=km)
            tl.store(dk_im_ptr + k_off, dk_i, mask=km)

    # -------------------------------------------------------------------------
    # Kernel G: Single-CTA Zero-HBM-Spectrum Fused 2D FFT-Conv (+ Shortcut)
    # Computes y = (K_2D *_{HW} x) + s_hw * x with ZERO (B, C, T, FH, FW//2+1)
    # HBM allocation for H, W <= 32 (and cuFFT+Triton CMul for H, W > 32)!
    # -------------------------------------------------------------------------
    @triton.jit
    def _fused_fftconv2d_64_nyq_fwd_kernel(
        x_ptr,                          # [B * C * T, H, W]
        K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 33] FP32 (fits in B300 L2!)
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr,           # [W_pad, 32]
        Wh_re_ptr, Wh_im_ptr,           # [64, H_pad]
        w_sign_ptr,                     # [W_pad]
        IWh_re_ptr, IWh_im_ptr,         # [H_pad, 64] (at crop_h)
        IWr_re_ptr, IWr_im_ptr,         # [32, W_pad] (at crop_w)
        w_nyq_ptr,                      # [W_pad] (at crop_w)
        out_ptr,                        # [B * C * T, H, W]
        C, C_k, T,
        H: tl.constexpr, W: tl.constexpr,
        H_PAD: tl.constexpr, W_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_PAD)
        w_offs = tl.arange(0, W_PAD)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)

        xm = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        x_off = pid * (H * W) + h_offs[:, None] * W + w_offs[None, :]
        x = tl.load(x_ptr + x_off, mask=xm, other=0.0).to(tl.float32)

        # 1. Row RFFT2 (32+1 Nyquist split)
        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)
        ws = tl.load(w_sign_ptr + w_offs)
        nyq_row = tl.sum(x * ws[None, :], axis=1)

        # 2. Col DFT -> X_hat [64, 32] + Nyquist [64]
        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
        Xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        Xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
        Xnr = tl.sum(Wh_r * nyq_row[None, :], axis=1)
        Xni = tl.sum(Wh_i * nyq_row[None, :], axis=1)

        # 3. Spectral Complex Mul with L2-resident K_hat_2D [64, 33]
        k_base = (bk * Ck64 + ck) * (64 * 33)
        Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
        Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
        Yr = Xr * Kr - Xi * Ki
        Yi = Xr * Ki + Xi * Kr
        Knr = tl.load(K_re_ptr + k_base + fh_offs * 33 + 32).to(tl.float32)
        Kni = tl.load(K_im_ptr + k_base + fh_offs * 33 + 32).to(tl.float32)
        Ynr = Xnr * Knr - Xni * Kni
        Yni = Xnr * Kni + Xni * Knr

        # 4. Cropped Col IDFT (deferred load -> zero spill!)
        IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        col_r = tl.dot(IWh_r, Yr, input_precision=PREC) - tl.dot(IWh_i, Yi, input_precision=PREC)
        col_i = tl.dot(IWh_r, Yi, input_precision=PREC) + tl.dot(IWh_i, Yr, input_precision=PREC)
        nyq_col_r = tl.sum(IWh_r * Ynr[None, :] - IWh_i * Yni[None, :], axis=1)

        # 5. Cropped Row IRFFT + fused algebraic shortcut (reload x from L1!)
        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
        wn = tl.load(w_nyq_ptr + w_offs)
        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]
        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        x_l1 = tl.load(x_ptr + x_off, mask=xm, other=0.0).to(tl.float32)
        tl.store(out_ptr + x_off, y + s_c * x_l1, mask=xm)

    @triton.jit
    def _fused_fftconv2d_64_nyq_bwd_kernel(
        x_ptr, dy_ptr,                  # [B * C * T, H, W]
        K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 33] FP32
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr, w_sign_ptr,
        Wh_re_ptr, Wh_im_ptr,
        Wrg_re_ptr, Wrg_im_ptr, w_sign_g_ptr,
        Whg_re_ptr, Whg_im_ptr,
        IWh_dx_re_ptr, IWh_dx_im_ptr,   # crop=(0,0)
        IWr_dx_re_ptr, IWr_dx_im_ptr, w_nyq_dx_ptr,
        dx_ptr,                         # [B * C * T, H, W]
        dK_re_part_ptr, dK_im_part_ptr, # [N_SPLITS, Bk * C_k, 64, 33] FP32
        ds_part_ptr,                    # [B * C * T] FP32
        B, C, C_k, T, BkCk,
        N_SPLITS,
        H: tl.constexpr, W: tl.constexpr,
        H_PAD: tl.constexpr, W_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bkck = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)

        if FILM_BATCHED:
            bk = pid_bkck // Ck64
            ck = pid_bkck % Ck64
            total_items = GROUP_SIZE * T
        else:
            bk = tl.full((), 0, tl.int64)
            ck = pid_bkck
            total_items = B * GROUP_SIZE * T

        per_split = (total_items + N_SPLITS - 1) // N_SPLITS
        start = pid_s * per_split
        end = tl.minimum(start + per_split, total_items)

        h_offs = tl.arange(0, H_PAD)
        w_offs = tl.arange(0, W_PAD)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H) & (w_offs[None, :] < W)

        dKr_acc = tl.zeros((64, 32), dtype=tl.float32)
        dKi_acc = tl.zeros((64, 32), dtype=tl.float32)
        dKnr_acc = tl.zeros((64,), dtype=tl.float32)
        dKni_acc = tl.zeros((64,), dtype=tl.float32)

        k_base = pid_bkck * (64 * 33)

        for item in range(start, end):
            t = item % T
            rem = item // T
            g = rem % GROUP_SIZE
            b_loc = rem // GROUP_SIZE
            b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
            c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
            frame_id = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
            f_off = frame_id * (H * W) + h_offs[:, None] * W + w_offs[None, :]

            # 1. Shifted RFFT2(dy) -> G_hat
            dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
            Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
            wsg = tl.load(w_sign_g_ptr + w_offs)
            gnyq = tl.sum(dy * wsg[None, :], axis=1)
            Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
            Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)
            Gnr = tl.sum(Whg_r * gnyq[None, :], axis=1)
            Gni = tl.sum(Whg_i * gnyq[None, :], axis=1)

            # 2. RFFT2(x) -> X_hat & accumulate dK_hat += G_hat * conj(X_hat) & ds_hw
            x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(ds_part_ptr + frame_id, tl.sum(dy * x))
            Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            xrow_r = tl.dot(x, Wr_r, input_precision=PREC)
            Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            xrow_i = tl.dot(x, Wr_i, input_precision=PREC)
            ws = tl.load(w_sign_ptr + w_offs)
            xnyq = tl.sum(x * ws[None, :], axis=1)
            Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Xr = tl.dot(Wh_r, xrow_r, input_precision=PREC) - tl.dot(Wh_i, xrow_i, input_precision=PREC)
            Xi = tl.dot(Wh_r, xrow_i, input_precision=PREC) + tl.dot(Wh_i, xrow_r, input_precision=PREC)
            Xnr = tl.sum(Wh_r * xnyq[None, :], axis=1)
            Xni = tl.sum(Wh_i * xnyq[None, :], axis=1)

            dKr_acc += Gr * Xr + Gi * Xi
            dKi_acc += Gi * Xr - Gr * Xi
            dKnr_acc += Gnr * Xnr + Gni * Xni
            dKni_acc += Gni * Xnr - Gnr * Xni

            # 3. dX_hat = G_hat * conj(K_hat) -> Cropped IRFFT2(crop=0,0) + s_c * dy
            Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
            Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 33 + fw_offs[None, :]).to(tl.float32)
            dXr = Gr * Kr + Gi * Ki
            dXi = Gi * Kr - Gr * Ki
            Knr = tl.load(K_re_ptr + k_base + fh_offs * 33 + 32).to(tl.float32)
            Kni = tl.load(K_im_ptr + k_base + fh_offs * 33 + 32).to(tl.float32)
            dXnr = Gnr * Knr + Gni * Kni
            dXni = Gni * Knr - Gnr * Kni

            IWh_r = tl.load(IWh_dx_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
            IWh_i = tl.load(IWh_dx_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
            col_r = tl.dot(IWh_r, dXr, input_precision=PREC) - tl.dot(IWh_i, dXi, input_precision=PREC)
            col_i = tl.dot(IWh_r, dXi, input_precision=PREC) + tl.dot(IWh_i, dXr, input_precision=PREC)
            nyq_col_r = tl.sum(IWh_r * dXnr[None, :] - IWh_i * dXni[None, :], axis=1)

            IWr_r = tl.load(IWr_dx_re_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
            IWr_i = tl.load(IWr_dx_im_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
            wn = tl.load(w_nyq_dx_ptr + w_offs)
            dx_c = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]
            s_c = tl.load(shortcut_ptr + c).to(tl.float32)
            dy_l1 = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(dx_ptr + f_off, dx_c + s_c * dy_l1, mask=xm)

        pid_s64 = tl.full((), 1, tl.int64) * pid_s
        dk_base = (pid_s64 * BkCk64 + pid_bkck) * (64 * 33)
        tl.store(dK_re_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], dKr_acc)
        tl.store(dK_im_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], dKi_acc)
        tl.store(dK_re_part_ptr + dk_base + fh_offs * 33 + 32, dKnr_acc)
        tl.store(dK_im_part_ptr + dk_base + fh_offs * 33 + 32, dKni_acc)

    @triton.jit
    def _fused_fftconv2d_small_fwd_kernel(
        x_ptr,                          # [B * C * T, H, W]
        K_re_ptr, K_im_ptr,             # [Bk * C_k, FH, FW_half] FP32
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr,           # [W_PAD, FWH_PAD]
        Wh_re_ptr, Wh_im_ptr,           # [FH_PAD, H_PAD]
        IWh_re_ptr, IWh_im_ptr,         # [H_PAD, FH_PAD] (at crop_h)
        IWr_re_ptr, IWr_im_ptr,         # [FWH_PAD, W_PAD] (at crop_w)
        out_ptr,                        # [B * C * T, H, W]
        C, C_k, T,
        H: tl.constexpr, W: tl.constexpr,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_PAD: tl.constexpr, W_PAD: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_PAD)
        w_offs = tl.arange(0, W_PAD)
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)

        xm = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
        x_off = pid * (H * W) + h_offs[:, None] * W + w_offs[None, :]
        x = tl.load(x_ptr + x_off, mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)

        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
        Xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        Xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)

        k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
        Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        Yr = Xr * Kr - Xi * Ki
        Yi = Xr * Ki + Xi * Kr

        IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
        col_r = tl.dot(IWh_r, Yr, input_precision=PREC) - tl.dot(IWh_i, Yi, input_precision=PREC)
        col_i = tl.dot(IWh_r, Yi, input_precision=PREC) + tl.dot(IWh_i, Yr, input_precision=PREC)

        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        tl.store(out_ptr + x_off, y + s_c * x, mask=xm)

    @triton.jit
    def _fused_fftconv2d_small_bwd_kernel(
        x_ptr, dy_ptr,                  # [B * C * T, H, W]
        K_re_ptr, K_im_ptr,             # [Bk * C_k, FH, FW_half] FP32
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr,
        Wh_re_ptr, Wh_im_ptr,
        Wrg_re_ptr, Wrg_im_ptr,
        Whg_re_ptr, Whg_im_ptr,
        IWh_dx_re_ptr, IWh_dx_im_ptr,
        IWr_dx_re_ptr, IWr_dx_im_ptr,
        dx_ptr,                         # [B * C * T, H, W]
        dK_re_part_ptr, dK_im_part_ptr, # [N_SPLITS, Bk * C_k, FH, FW_half] FP32
        ds_part_ptr,                    # [B * C * T] FP32
        B, C, C_k, T, BkCk,
        N_SPLITS,
        H: tl.constexpr, W: tl.constexpr,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_PAD: tl.constexpr, W_PAD: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_bkck = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)

        if FILM_BATCHED:
            bk = pid_bkck // Ck64
            ck = pid_bkck % Ck64
            total_items = GROUP_SIZE * T
        else:
            bk = tl.full((), 0, tl.int64)
            ck = pid_bkck
            total_items = B * GROUP_SIZE * T

        per_split = (total_items + N_SPLITS - 1) // N_SPLITS
        start = pid_s * per_split
        end = tl.minimum(start + per_split, total_items)

        h_offs = tl.arange(0, H_PAD)
        w_offs = tl.arange(0, W_PAD)
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)
        xm = (h_offs[:, None] < H) & (w_offs[None, :] < W)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)

        dKr_acc = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)
        dKi_acc = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)
        k_base = pid_bkck * (FH * FW_HALF)
        Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)

        for item in range(start, end):
            t = item % T
            rem = item // T
            g = rem % GROUP_SIZE
            b_loc = rem // GROUP_SIZE
            b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
            c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
            frame_id = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
            f_off = frame_id * (H * W) + h_offs[:, None] * W + w_offs[None, :]

            dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
            Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
            Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
            Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)

            x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            tl.store(ds_part_ptr + frame_id, tl.sum(dy * x))
            Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            xrow_r = tl.dot(x, Wr_r, input_precision=PREC)
            Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
            xrow_i = tl.dot(x, Wr_i, input_precision=PREC)
            Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_PAD + h_offs[None, :])
            Xr = tl.dot(Wh_r, xrow_r, input_precision=PREC) - tl.dot(Wh_i, xrow_i, input_precision=PREC)
            Xi = tl.dot(Wh_r, xrow_i, input_precision=PREC) + tl.dot(Wh_i, xrow_r, input_precision=PREC)

            dKr_acc += Gr * Xr + Gi * Xi
            dKi_acc += Gi * Xr - Gr * Xi

            dXr = Gr * Kr + Gi * Ki
            dXi = Gi * Kr - Gr * Ki
            IWh_r = tl.load(IWh_dx_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
            IWh_i = tl.load(IWh_dx_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
            col_r = tl.dot(IWh_r, dXr, input_precision=PREC) - tl.dot(IWh_i, dXi, input_precision=PREC)
            col_i = tl.dot(IWh_r, dXi, input_precision=PREC) + tl.dot(IWh_i, dXr, input_precision=PREC)
            IWr_r = tl.load(IWr_dx_re_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
            IWr_i = tl.load(IWr_dx_im_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :])
            dx_c = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
            s_c = tl.load(shortcut_ptr + c).to(tl.float32)
            tl.store(dx_ptr + f_off, dx_c + s_c * dy, mask=xm)

        pid_s64 = tl.full((), 1, tl.int64) * pid_s
        dk_base = (pid_s64 * BkCk64 + pid_bkck) * (FH * FW_HALF)
        tl.store(dK_re_part_ptr + dk_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], dKr_acc, mask=km)
        tl.store(dK_im_part_ptr + dk_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], dKi_acc, mask=km)

    # -------------------------------------------------------------------------
    # Kernel G2: Zero-Spill Split-32 2-Stage Cached 2D FFT-Conv (FH, FW <= 64)
    # Separates RFFT2+CMul (72 regs, 0 spills, 128B 32-aligned!) from IRFFT2+Shortcut
    # (num_warps=2, 0 spills, 0.37 ms!) + pure-bandwidth dK_hat (0.13 ms!).
    # 2.3x faster than single-CTA combined bwd at 32x32 & 3x faster at 16x16!
    # -------------------------------------------------------------------------
    @triton.jit
    def _rfft2_64_s32_kernel(
        x_ptr,                          # [N_frames, H_in, W_in]
        Wr_re_ptr, Wr_im_ptr, w_sign_ptr,
        Wh_re_ptr, Wh_im_ptr,
        out_re_ptr, out_im_ptr,         # [N_frames, 64, 32] (32-aligned!)
        nyq_re_ptr, nyq_im_ptr,         # [N_frames, 64] (64-aligned!)
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        x = tl.load(x_ptr + pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)
        nyq_row = tl.sum(x * tl.load(w_sign_ptr + w_offs)[None, :], axis=1)

        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        out_r = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        out_i = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
        nyq_r = tl.sum(Wh_r * nyq_row[None, :], axis=1)
        nyq_i = tl.sum(Wh_i * nyq_row[None, :], axis=1)

        b32 = pid * (64 * 32)
        bn = pid * 64
        tl.store(out_re_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], out_r)
        tl.store(out_im_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], out_i)
        tl.store(nyq_re_ptr + bn + fh_offs, nyq_r)
        tl.store(nyq_im_ptr + bn + fh_offs, nyq_i)

    @triton.jit
    def _rfft2_cmul_64_s32_kernel(
        x_ptr,                          # [N_frames, H_in, W_in]
        K_re_ptr, K_im_ptr,             # [Bk*C_k, 64, 32]
        Kn_re_ptr, Kn_im_ptr,           # [Bk*C_k, 64]
        Wr_re_ptr, Wr_im_ptr, w_sign_ptr,
        Wh_re_ptr, Wh_im_ptr,
        Y_re_ptr, Y_im_ptr,             # [N_frames, 64, 32]
        Yn_re_ptr, Yn_im_ptr,           # [N_frames, 64]
        X_re_ptr, X_im_ptr,             # [N_frames, 64, 32] (saved if SAVE_RAW)
        Xn_re_ptr, Xn_im_ptr,           # [N_frames, 64]
        C, C_k, T,
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        GROUP_SIZE: tl.constexpr, FILM_BATCHED: tl.constexpr,
        CONJ_K: tl.constexpr, SAVE_RAW: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        x = tl.load(x_ptr + pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)
        nyq_row = tl.sum(x * tl.load(w_sign_ptr + w_offs)[None, :], axis=1)

        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
        xnr = tl.sum(Wh_r * nyq_row[None, :], axis=1)
        xni = tl.sum(Wh_i * nyq_row[None, :], axis=1)

        b32 = pid * (64 * 32)
        bn = pid * 64
        if SAVE_RAW:
            tl.store(X_re_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], xr)
            tl.store(X_im_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], xi)
            tl.store(Xn_re_ptr + bn + fh_offs, xnr)
            tl.store(Xn_im_ptr + bn + fh_offs, xni)

        k_base = (bk * Ck64 + ck) * (64 * 32)
        kn_base = (bk * Ck64 + ck) * 64
        kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        knr = tl.load(Kn_re_ptr + kn_base + fh_offs).to(tl.float32)
        kni = tl.load(Kn_im_ptr + kn_base + fh_offs).to(tl.float32)
        if CONJ_K:
            yr = xr * kr + xi * ki
            yi = xi * kr - xr * ki
            ynr = xnr * knr + xni * kni
            yni = xni * knr - xnr * kni
        else:
            yr = xr * kr - xi * ki
            yi = xr * ki + xi * kr
            ynr = xnr * knr - xni * kni
            yni = xnr * kni + xni * knr
        tl.store(Y_re_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], yr)
        tl.store(Y_im_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :], yi)
        tl.store(Yn_re_ptr + bn + fh_offs, ynr)
        tl.store(Yn_im_ptr + bn + fh_offs, yni)

    @triton.jit
    def _irfft2_64_s32_shortcut_kernel(
        in_re_ptr, in_im_ptr,           # [N_frames, 64, 32]
        nyq_re_ptr, nyq_im_ptr,         # [N_frames, 64]
        add_ptr, shortcut_ptr,          # x in fwd, dy in bwd_x
        IWh_re_ptr, IWh_im_ptr,
        IWr_re_ptr, IWr_im_ptr, w_nyq_ptr,
        out_ptr, ds_part_ptr, x_for_ds_ptr,
        C, T,
        H_out: tl.constexpr, W_out: tl.constexpr,
        H_out_pad: tl.constexpr, W_out_pad: tl.constexpr,
        COMPUTE_DS: tl.constexpr, PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        c = (pid // T64) % C64
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        ho_offs = tl.arange(0, H_out_pad)
        wo_offs = tl.arange(0, W_out_pad)
        b32 = pid * (64 * 32)
        bn = pid * 64

        xr = tl.load(in_re_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        IWh_r = tl.load(IWh_re_ptr + ho_offs[:, None] * 64 + fh_offs[None, :])
        col_r = tl.dot(IWh_r, xr, input_precision=PREC)
        IWh_i = tl.load(IWh_im_ptr + ho_offs[:, None] * 64 + fh_offs[None, :])
        col_i = tl.dot(IWh_i, xr, input_precision=PREC)
        xi = tl.load(in_im_ptr + b32 + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        col_r = col_r - tl.dot(IWh_i, xi, input_precision=PREC)
        col_i = col_i + tl.dot(IWh_r, xi, input_precision=PREC)

        nr = tl.load(nyq_re_ptr + bn + fh_offs).to(tl.float32)
        ni = tl.load(nyq_im_ptr + bn + fh_offs).to(tl.float32)
        nyq_col_r = tl.sum(IWh_r * nr[None, :] - IWh_i * ni[None, :], axis=1)

        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        y = tl.dot(col_r, IWr_r, input_precision=PREC)
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        wn = tl.load(w_nyq_ptr + wo_offs)
        y = y - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]

        om = (ho_offs[:, None] < H_out) & (wo_offs[None, :] < W_out)
        f_off = pid * (H_out * W_out) + ho_offs[:, None] * W_out + wo_offs[None, :]
        add_v = tl.load(add_ptr + f_off, mask=om, other=0.0).to(tl.float32)
        if COMPUTE_DS:
            xo = tl.load(x_for_ds_ptr + f_off, mask=om, other=0.0).to(tl.float32)
            tl.store(ds_part_ptr + pid, tl.sum(add_v * xo))
        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        tl.store(out_ptr + f_off, y + s_c * add_v, mask=om)

    @triton.jit
    def _dk_hat_2d_s32_kernel(
        Xr_ptr, Xi_ptr, Xnr_ptr, Xni_ptr,
        Gr_ptr, Gi_ptr, Gnr_ptr, Gni_ptr,
        dKr_ptr, dKi_ptr,               # [Bk*C_k, 64, 33] FP32
        B, C, C_k, T,
        GROUP_SIZE: tl.constexpr, FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_cnt = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_cnt = B

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        fh = m_offs // 32
        fw = m_offs % 32
        acc_r = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for bi in range(0, b_cnt):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * 2048
                for t in range(0, T):
                    off = bc_base + tl.full((), 1, tl.int64) * t * 2048 + m_offs
                    xr = tl.load(Xr_ptr + off).to(tl.float32)
                    xi = tl.load(Xi_ptr + off).to(tl.float32)
                    gr = tl.load(Gr_ptr + off).to(tl.float32)
                    gi = tl.load(Gi_ptr + off).to(tl.float32)
                    acc_r += gr * xr + gi * xi
                    acc_i += gi * xr - gr * xi
        k_base = (b0 * Ck64 + ck) * (64 * 33)
        tl.store(dKr_ptr + k_base + fh * 33 + fw, acc_r)
        tl.store(dKi_ptr + k_base + fh * 33 + fw, acc_i)

        if pid_m == 0:
            n_offs = tl.arange(0, 64).to(tl.int64)
            nr_acc = tl.zeros((64,), dtype=tl.float32)
            ni_acc = tl.zeros((64,), dtype=tl.float32)
            for bi in range(0, b_cnt):
                b = b0 + tl.full((), 1, tl.int64) * bi
                for g in range(0, GROUP_SIZE):
                    c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                    bc_n = (b * C64 + c) * T64 * 64
                    for t in range(0, T):
                        noff = bc_n + tl.full((), 1, tl.int64) * t * 64 + n_offs
                        xnr = tl.load(Xnr_ptr + noff).to(tl.float32)
                        xni = tl.load(Xni_ptr + noff).to(tl.float32)
                        gnr = tl.load(Gnr_ptr + noff).to(tl.float32)
                        gni = tl.load(Gni_ptr + noff).to(tl.float32)
                        nr_acc += gnr * xnr + gni * xni
                        ni_acc += gni * xnr - gnr * xni
            tl.store(dKr_ptr + k_base + n_offs * 33 + 32, nr_acc)
            tl.store(dKi_ptr + k_base + n_offs * 33 + 32, ni_acc)

    @triton.jit
    def _rfft2_cmul_small_kernel(
        x_ptr,                          # [N_frames, H_in, W_in]
        K_re_ptr, K_im_ptr,             # [Bk*C_k, FH, FW_HALF]
        Wr_re_ptr, Wr_im_ptr,
        Wh_re_ptr, Wh_im_ptr,
        Y_re_ptr, Y_im_ptr,             # [N_frames, FH, FW_HALF]
        X_re_ptr, X_im_ptr,             # [N_frames, FH, FW_HALF] (if SAVE_RAW)
        C, C_k, T,
        H_in: tl.constexpr, W_in: tl.constexpr,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr, FILM_BATCHED: tl.constexpr,
        CONJ_K: tl.constexpr, SAVE_RAW: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
        x = tl.load(x_ptr + pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)
        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)

        b_off = pid * (FH * FW_HALF)
        if SAVE_RAW:
            tl.store(X_re_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], xr, mask=km)
            tl.store(X_im_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], xi, mask=km)

        k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
        kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        if CONJ_K:
            yr = xr * kr + xi * ki
            yi = xi * kr - xr * ki
        else:
            yr = xr * kr - xi * ki
            yi = xr * ki + xi * kr
        tl.store(Y_re_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], yr, mask=km)
        tl.store(Y_im_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], yi, mask=km)

    @triton.jit
    def _irfft2_small_shortcut_kernel(
        in_re_ptr, in_im_ptr,           # [N_frames, FH, FW_HALF]
        add_ptr, shortcut_ptr,
        IWh_re_ptr, IWh_im_ptr,
        IWr_re_ptr, IWr_im_ptr,
        out_ptr, ds_part_ptr, x_for_ds_ptr,
        C, T,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_out: tl.constexpr, W_out: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        H_out_pad: tl.constexpr, W_out_pad: tl.constexpr,
        COMPUTE_DS: tl.constexpr, PREC: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        c = (pid // T64) % C64
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)
        ho_offs = tl.arange(0, H_out_pad)
        wo_offs = tl.arange(0, W_out_pad)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
        b_off = pid * (FH * FW_HALF)
        xr = tl.load(in_re_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        xi = tl.load(in_im_ptr + b_off + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        IWh_r = tl.load(IWh_re_ptr + ho_offs[:, None] * FH_PAD + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + ho_offs[:, None] * FH_PAD + fh_offs[None, :])
        col_r = tl.dot(IWh_r, xr, input_precision=PREC) - tl.dot(IWh_i, xi, input_precision=PREC)
        col_i = tl.dot(IWh_r, xi, input_precision=PREC) + tl.dot(IWh_i, xr, input_precision=PREC)
        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_out_pad + wo_offs[None, :])
        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
        om = (ho_offs[:, None] < H_out) & (wo_offs[None, :] < W_out)
        f_off = pid * (H_out * W_out) + ho_offs[:, None] * W_out + wo_offs[None, :]
        add_v = tl.load(add_ptr + f_off, mask=om, other=0.0).to(tl.float32)
        if COMPUTE_DS:
            xo = tl.load(x_for_ds_ptr + f_off, mask=om, other=0.0).to(tl.float32)
            tl.store(ds_part_ptr + pid, tl.sum(add_v * xo))
        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        tl.store(out_ptr + f_off, y + s_c * add_v, mask=om)

    @triton.jit
    def _dk_hat_2d_small_kernel(
        Xr_ptr, Xi_ptr, Gr_ptr, Gi_ptr,
        dKr_ptr, dKi_ptr,               # [Bk*C_k, M] FP32
        B, C, C_k, T, M,
        GROUP_SIZE: tl.constexpr, FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        M64 = tl.full((), M, tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_cnt = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_cnt = B
        acc_r = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for bi in range(0, b_cnt):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * M64
                for t in range(0, T):
                    off = bc_base + tl.full((), 1, tl.int64) * t * M64 + m_offs
                    xr = tl.load(Xr_ptr + off, mask=m_mask, other=0.0).to(tl.float32)
                    xi = tl.load(Xi_ptr + off, mask=m_mask, other=0.0).to(tl.float32)
                    gr = tl.load(Gr_ptr + off, mask=m_mask, other=0.0).to(tl.float32)
                    gi = tl.load(Gi_ptr + off, mask=m_mask, other=0.0).to(tl.float32)
                    acc_r += gr * xr + gi * xi
                    acc_i += gi * xr - gr * xi
        k_off = (b0 * Ck64 + ck) * M64 + m_offs
        tl.store(dKr_ptr + k_off, acc_r, mask=m_mask)
        tl.store(dKi_ptr + k_off, acc_i, mask=m_mask)

    @triton.jit
    def _cufft_cmul_2d_fwd_kernel(
        xs_ri_ptr,                      # [B, C, T, M, 2] FP32
        ks_ri_ptr,                      # [Bk, C_k, M, 2] FP32
        ys_ri_ptr,                      # [B, C, T, M, 2] FP32
        B, C, C_k, T, M,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        M64 = tl.full((), M, tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_count = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_count = B

        k_off = ((b0 * Ck64 + ck) * M64 + m_offs) * 2
        kr = tl.load(ks_ri_ptr + k_off, mask=m_mask, other=0.0).to(tl.float32)
        ki = tl.load(ks_ri_ptr + k_off + 1, mask=m_mask, other=0.0).to(tl.float32)

        for bi in range(0, b_count):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * M64
                for t in range(0, T):
                    t64 = tl.full((), 1, tl.int64) * t
                    x_off = (bc_base + t64 * M64 + m_offs) * 2
                    xr = tl.load(xs_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    xi = tl.load(xs_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    tl.store(ys_ri_ptr + x_off, xr * kr - xi * ki, mask=m_mask)
                    tl.store(ys_ri_ptr + x_off + 1, xr * ki + xi * kr, mask=m_mask)

    @triton.jit
    def _cufft_cmul_2d_bwd_kernel(
        xs_ri_ptr,                      # [B, C, T, M, 2] FP32
        ks_ri_ptr,                      # [Bk, C_k, M, 2] FP32
        dys_ri_ptr,                     # [B, C, T, M, 2] FP32 (unshifted)
        Ps_re_ptr, Ps_im_ptr,           # [M] FP32
        dxs_ri_ptr,                     # [B, C, T, M, 2] FP32
        dks_ri_ptr,                     # [Bk, C_k, M, 2] FP32
        B, C, C_k, T, M,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        M64 = tl.full((), M, tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_count = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_count = B

        Psr = tl.load(Ps_re_ptr + m_offs, mask=m_mask, other=1.0).to(tl.float32)
        Psi = tl.load(Ps_im_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        k_off = ((b0 * Ck64 + ck) * M64 + m_offs) * 2
        kr = tl.load(ks_ri_ptr + k_off, mask=m_mask, other=0.0).to(tl.float32)
        ki = tl.load(ks_ri_ptr + k_off + 1, mask=m_mask, other=0.0).to(tl.float32)

        dkr_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dki_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for bi in range(0, b_count):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * M64
                for t in range(0, T):
                    t64 = tl.full((), 1, tl.int64) * t
                    x_off = (bc_base + t64 * M64 + m_offs) * 2
                    xr = tl.load(xs_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    xi = tl.load(xs_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    dyr_raw = tl.load(dys_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    dyi_raw = tl.load(dys_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    gr = dyr_raw * Psr - dyi_raw * Psi
                    gi = dyr_raw * Psi + dyi_raw * Psr
                    tl.store(dxs_ri_ptr + x_off, gr * kr + gi * ki, mask=m_mask)
                    tl.store(dxs_ri_ptr + x_off + 1, gi * kr - gr * ki, mask=m_mask)
                    dkr_acc += gr * xr + gi * xi
                    dki_acc += gi * xr - gr * xi

        tl.store(dks_ri_ptr + k_off, dkr_acc, mask=m_mask)
        tl.store(dks_ri_ptr + k_off + 1, dki_acc, mask=m_mask)

    @triton.jit
    def _crop_cast_add_shortcut_2d_frames_kernel(
        src_ptr,                        # [B * C * T, FH, FW] FP32
        add_ptr,                        # [B * C * T, H, W]
        shortcut_ptr,                   # [C]
        dst_ptr,                        # [B * C * T, H, W]
        C, T, FH, FW, crop_h, crop_w, H_out, W_out,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        # Put N_frames on gridDim.x (limit 2^31-1) instead of gridDim.z (limit 65,535).
        pid_f = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1)
        pid_w = tl.program_id(2)
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        m = (h_offs[:, None] < H_out) & (w_offs[None, :] < W_out)
        FH64 = tl.full((), FH, tl.int64)
        FW64 = tl.full((), FW, tl.int64)
        HO64 = tl.full((), H_out, tl.int64)
        WO64 = tl.full((), W_out, tl.int64)
        C64 = tl.full((), C, tl.int64)
        T64 = tl.full((), T, tl.int64)
        c = (pid_f // T64) % C64
        s_c = tl.load(shortcut_ptr + c).to(tl.float32)

        src_base = pid_f * FH64 * FW64
        dst_base = pid_f * HO64 * WO64
        val = tl.load(
            src_ptr + src_base + (h_offs[:, None].to(tl.int64) + crop_h) * FW64 + (w_offs[None, :].to(tl.int64) + crop_w),
            mask=m,
            other=0.0,
        ).to(tl.float32)
        add_v = tl.load(
            add_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            mask=m,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            val + s_c * add_v,
            mask=m,
        )

    # -------------------------------------------------------------------------
    # Kernel H: Exact Zero-Transpose 1D-T Temporal Conv in BHL Layout (T <= 32)
    # y[b,c,ot,s] = sum_{it} k_t[bk,ck, crop_t + ot - it] * x[b,c,it,s] + s_t[c]*x[b,c,ot,s]
    # Runs via tiny [T_PAD, T_PAD] Toeplitz x [T_PAD, BLOCK_S] Tensor Core dot!
    # -------------------------------------------------------------------------
    @triton.jit
    def _conv1d_t_bhl_fwd_kernel(
        x_ptr,                          # [B, C, T, S]
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        y_ptr,                          # [B, C, T, S]
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bc = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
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
        base = pid_bc * T * S64
        x_tile = tl.load(x_ptr + base + it[:, None].to(tl.int64) * S64 + s_offs[None, :], mask=sm, other=0.0).to(tl.float32)
        y_tile = tl.dot(M, x_tile, input_precision=PREC)
        tl.store(y_ptr + base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)

    @triton.jit
    def _conv1d_t_bhl_bwd_kernel(
        x_ptr, dy_ptr,                  # [B, C, T, S]
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        dx_ptr,                         # [B, C, T, S]
        dM_part_ptr,                    # [N_SPLITS, B * C, T, T] FP32
        BC, C, C_k, S, N_SPLITS,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
    ):
        pid_sp = tl.program_id(0)
        pid_bc = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        BC64 = tl.full((), BC, tl.int64)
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

        n_tiles = (S + BLOCK_S - 1) // BLOCK_S
        per_sp = (n_tiles + N_SPLITS - 1) // N_SPLITS
        t_start = pid_sp * per_sp
        t_end = tl.minimum(t_start + per_sp, n_tiles)

        base = pid_bc * T * S64
        dM_acc = tl.zeros((T_PAD, T_PAD), dtype=tl.float32)
        for tile_i in range(t_start, t_end):
            s_offs = tl.full((), 1, tl.int64) * (tile_i * BLOCK_S) + tl.arange(0, BLOCK_S).to(tl.int64)
            sm = (ot[:, None] < T) & (s_offs[None, :] < S64)
            off = base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :]
            x_tile = tl.load(x_ptr + off, mask=sm, other=0.0).to(tl.float32)
            dy_tile = tl.load(dy_ptr + off, mask=sm, other=0.0).to(tl.float32)
            dx_tile = tl.dot(M_T, dy_tile, input_precision=PREC)
            tl.store(dx_ptr + off, dx_tile, mask=sm)
            dM_acc += tl.dot(dy_tile, tl.trans(x_tile), input_precision=PREC)

        pid_sp64 = tl.full((), 1, tl.int64) * pid_sp
        dm_base = (pid_sp64 * BC64 + pid_bc) * (T * T)
        dm_mask = (ot[:, None] < T) & (it[None, :] < T)
        tl.store(dM_part_ptr + dm_base + ot[:, None] * T + it[None, :], dM_acc, mask=dm_mask)

    # =========================================================================
    # torch.library.custom_op Registrations (torch.compile & CUDA-Graph Safe)
    # =========================================================================

    def _dot_prec_for_dtype(dtype: torch.dtype) -> str:
        # B300 TF32 Tensor Cores (~1,100 TFLOP/s) for BF16/FP16 (<2.6e-3 vs 7.8e-3 BF16 ULP),
        # and TF32x3 Tensor Cores (~1e-6–3e-5) for FP32 inputs!
        return "tf32" if dtype in (torch.bfloat16, torch.float16) else "tf32x3"

    def _run_triton_rfft2(
        x: torch.Tensor,
        FH: int,
        FW: int,
        prec: str,
        *,
        spec_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Single-CTA Triton 2D RFFT for H_in, W_in <= 64, FH, FW <= 64 (32+1 Nyquist split at 64x64)."""
        lead = x.shape[:-2]
        H_in, W_in = x.shape[-2], x.shape[-1]
        FW_half = FW // 2 + 1
        x_3d = x.contiguous().view(-1, H_in, W_in)
        N_frames = x_3d.shape[0]
        tab = _get_spatial_2d_dft_tables(H_in, W_in, FH, FW, 0, 0, H_in, W_in, x.device)
        out_dt = spec_dtype if spec_dtype is not None else (
            torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        )
        out_re = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=out_dt)
        out_im = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=out_dt)
        if FH == 64 and FW == 64:
            h_pad = _next_pow2_min16(H_in)
            w_pad = _next_pow2_min16(W_in)
            _triton_rfft2_64_nyq_kernel[(N_frames,)](
                x_3d,
                tab["Wr_re32"], tab["Wr_im32"],
                tab["Wh_re"], tab["Wh_im"],
                tab["w_sign"],
                out_re, out_im,
                H_in=H_in, W_in=W_in,
                H_in_pad=h_pad, W_in_pad=w_pad,
                PREC=prec,
                num_warps=2 if (h_pad <= 32 and w_pad <= 32) else 4,
            )
            return out_re.view(*lead, FH, FW_half), out_im.view(*lead, FH, FW_half)
        fh_pad = _next_pow2_min16(FH)
        _triton_rfft2_2d_kernel[(N_frames,)](
            x_3d,
            tab["Wr_re"], tab["Wr_im"],
            tab["Wh_re"], tab["Wh_im"],
            out_re, out_im,
            H_in=H_in, W_in=W_in, FH=FH, FW_half=FW_half,
            H_in_pad=_next_pow2_min16(H_in), W_in_pad=_next_pow2_min16(W_in),
            FH_pad=fh_pad, FWh_pad=_next_pow2_min16(FW_half),
            PREC=prec,
            num_warps=2 if fh_pad <= 32 else 4,
        )
        return out_re.view(*lead, FH, FW_half), out_im.view(*lead, FH, FW_half)

    def _run_triton_irfft2_crop(
        in_re: torch.Tensor,
        in_im: torch.Tensor,
        FH: int,
        FW: int,
        crop_h: int,
        crop_w: int,
        H_out: int,
        W_out: int,
        out_dtype: torch.dtype,
        prec: str,
    ) -> torch.Tensor:
        """Single-CTA Triton 2D IRFFT + crop for FH, FW <= 64 (32+1 Nyquist split at 64x64)."""
        lead = in_re.shape[:-2]
        FW_half = FW // 2 + 1
        re_3d = in_re.contiguous().view(-1, FH, FW_half)
        im_3d = in_im.contiguous().view(-1, FH, FW_half)
        N_frames = re_3d.shape[0]
        tab = _get_spatial_2d_dft_tables(H_out, W_out, FH, FW, crop_h, crop_w, H_out, W_out, in_re.device)
        out = torch.empty((N_frames, H_out, W_out), device=in_re.device, dtype=out_dtype)
        if FH == 64 and FW == 64:
            ho_pad = _next_pow2_min16(H_out)
            wo_pad = _next_pow2_min16(W_out)
            _triton_irfft2_64_nyq_crop_kernel[(N_frames,)](
                re_3d, im_3d,
                tab["IWh_re"], tab["IWh_im"],
                tab["IWr_re32"], tab["IWr_im32"],
                tab["w_nyq"],
                out,
                H_out=H_out, W_out=W_out,
                H_out_pad=ho_pad, W_out_pad=wo_pad,
                PREC=prec,
                num_warps=2 if (ho_pad <= 32 and wo_pad <= 32) else 4,
            )
            return out.view(*lead, H_out, W_out)
        fh_pad = _next_pow2_min16(FH)
        _triton_irfft2_2d_crop_kernel[(N_frames,)](
            re_3d, im_3d,
            tab["IWh_re"], tab["IWh_im"],
            tab["IWr_re"], tab["IWr_im"],
            out,
            FH=FH, FW_half=FW_half, H_out=H_out, W_out=W_out,
            FH_pad=fh_pad, FWh_pad=_next_pow2_min16(FW_half),
            H_out_pad=_next_pow2_min16(H_out), W_out_pad=_next_pow2_min16(W_out),
            PREC=prec,
            num_warps=2 if fh_pad <= 32 else 4,
        )
        return out.view(*lead, H_out, W_out)

    def _run_crop_cast_frames(
        src: torch.Tensor,
        crop_h: int,
        crop_w: int,
        H_out: int,
        W_out: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Fused Triton spatial crop + dtype cast for cuFFT irfft2 output."""
        lead = src.shape[:-2]
        FH, FW = src.shape[-2], src.shape[-1]
        src_3d = src.contiguous().view(-1, FH, FW)
        N_frames = src_3d.shape[0]
        dst = torch.empty((N_frames, H_out, W_out), device=src.device, dtype=out_dtype)
        BLOCK_H, BLOCK_W = 16, 64
        grid = (N_frames, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _crop_cast_2d_frames_kernel[grid](
            src_3d, dst, FH, FW, crop_h, crop_w, H_out, W_out,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        return dst.view(*lead, H_out, W_out)

    def _run_crop_cast_add_shortcut_frames(
        src: torch.Tensor,
        add_src: torch.Tensor,
        shortcut: torch.Tensor,
        crop_h: int,
        crop_w: int,
        H_out: int,
        W_out: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        B, C, T, FH, FW = src.shape
        N_frames = B * C * T
        dst = torch.empty((N_frames, H_out, W_out), device=src.device, dtype=out_dtype)
        BLOCK_H, BLOCK_W = 16, 64
        grid = (N_frames, triton.cdiv(H_out, BLOCK_H), triton.cdiv(W_out, BLOCK_W))
        _crop_cast_add_shortcut_2d_frames_kernel[grid](
            src.contiguous().view(N_frames, FH, FW),
            add_src.contiguous().view(N_frames, H_out, W_out),
            shortcut.contiguous(),
            dst,
            C, T, FH, FW, crop_h, crop_w, H_out, W_out,
            BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, num_warps=4,
        )
        return dst.view(B, C, T, H_out, W_out)

    def _can_use_nyq64(H: int, W: int, KH: int, KW: int, crop_h: int, crop_w: int) -> bool:
        """True when 2D linear conv (H,W)*(KH,KW) at (crop_h,crop_w) is 100% alias-free in 64x64 Nyquist FFT.

        Routes 384^2 (H=W=24, FH=48), 320^2 (H=W=20, FH=40), 448^2 (H=W=28, FH=56), and 512^2 (H=W=32, FH=64)
        directly into the fused 64x64 32+1 Nyquist-split Triton kernels, avoiding slow non-pow2 cuFFT(48,48)!
        """
        FH, FW = 2 * H, 2 * W
        return (
            FH <= 64
            and FW <= 64
            and (FH > 32 or FW > 32)
            and KH <= 64
            and KW <= 64
            and (H + KH - 1 - 64) < crop_h
            and (W + KW - 1 - 64) < crop_w
            and (crop_h + H - 1) < 64
            and (crop_w + W - 1) < 64
        )

    def _fftconv3d_triton_chunk_fwd(
        x: torch.Tensor,
        k: torch.Tensor,
        crop_t: int,
        crop_h: int,
        crop_w: int,
        *,
        return_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward 3-Stage Axis-Decomposed 3D FFT-Conv (BF16 spectral storage + grouped kernels)."""
        B, C, T, H, W = x.shape
        Bk, C_k, KT, KH, KW = k.shape
        group_size = C // C_k
        FT = 2 * T
        if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
            FH, FW = 64, 64
        else:
            FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        M = FH * FW_half
        use_triton_2d = (FH <= 64 and FW <= 64)
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)
        empty = x.new_empty(0)

        tab_t = _get_temporal_dft_tables(T, KT, FT, crop_t, FH, FW, crop_h, crop_w, x.device)
        T_pad = _next_pow2_min16(T)
        KT_pad = _next_pow2_min16(KT)
        FT_pad = _next_pow2_min16(FT)
        BLOCK_M = 128
        grid_t = (triton.cdiv(M, BLOCK_M), B * C_k if film_batched else C_k)

        if use_triton_2d:
            spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
            xr, xi = _run_triton_rfft2(x, FH, FW, prec, spec_dtype=spec_dt)
            kr, ki = _run_triton_rfft2(k, FH, FW, prec, spec_dtype=spec_dt)
            yr = torch.empty_like(xr)
            yi = torch.empty_like(xi)
            _temporal_fftconv_fwd_kernel[grid_t](
                xr, xi, kr, ki, yr, yi,
                tab_t["Wx_re"], tab_t["Wx_im"],
                tab_t["Wk_re"], tab_t["Wk_im"],
                tab_t["Wi_re"], tab_t["Wi_im"],
                B, C, C_k, M,
                T=T, KT=KT, FT=FT, T_PAD=T_pad, KT_PAD=KT_pad, FT_PAD=FT_pad,
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched, INTERLEAVED=False,
                BLOCK_M=BLOCK_M, PREC=prec, num_warps=4,
            )
            y = _run_triton_irfft2_crop(yr, yi, FH, FW, crop_h, crop_w, H, W, x.dtype, prec)
            if return_cache:
                return y, xr, xi, kr, ki
            return y, x.new_empty(0), x.new_empty(0), x.new_empty(0), x.new_empty(0)

        # Large spatial grid (H > 32 or W > 32, e.g. 64x64 / 128x128): cuFFT 2D on T frames + Triton Stage 2
        xs_c = torch.fft.rfft2(x.float(), s=(FH, FW), dim=(3, 4))
        ks_c = torch.fft.rfft2(k.float(), s=(FH, FW), dim=(3, 4))
        xs_ri = torch.view_as_real(xs_c).contiguous()
        ks_ri = torch.view_as_real(ks_c).contiguous()
        ys_ri = torch.empty_like(xs_ri)
        _temporal_fftconv_fwd_kernel[grid_t](
            xs_ri, xs_ri, ks_ri, ks_ri, ys_ri, ys_ri,
            tab_t["Wx_re"], tab_t["Wx_im"],
            tab_t["Wk_re"], tab_t["Wk_im"],
            tab_t["Wi_re"], tab_t["Wi_im"],
            B, C, C_k, M,
            T=T, KT=KT, FT=FT, T_PAD=T_pad, KT_PAD=KT_pad, FT_PAD=FT_pad,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, INTERLEAVED=True,
            BLOCK_M=BLOCK_M, PREC=prec, num_warps=4,
        )
        y_full = torch.fft.irfft2(torch.view_as_complex(ys_ri), s=(FH, FW), dim=(3, 4))
        y = _run_crop_cast_frames(y_full, crop_h, crop_w, H, W, x.dtype)
        return y, x.new_empty(0), x.new_empty(0), x.new_empty(0), x.new_empty(0)

    def _fftconv3d_triton_chunk_bwd(
        x: torch.Tensor,
        k: torch.Tensor,
        dy: torch.Tensor,
        crop_t: int,
        crop_h: int,
        crop_w: int,
        cached_xr: torch.Tensor | None = None,
        cached_xi: torch.Tensor | None = None,
        cached_kr: torch.Tensor | None = None,
        cached_ki: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Backward 3-Stage Axis-Decomposed 3D FFT-Conv (reuses cached BF16 spectra when provided)."""
        B, C, T, H, W = x.shape
        Bk, C_k, KT, KH, KW = k.shape
        group_size = C // C_k
        FT = 2 * T
        if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
            FH, FW = 64, 64
        else:
            FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        M = FH * FW_half
        use_triton_2d = (FH <= 64 and FW <= 64)
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)

        tab_t = _get_temporal_dft_tables(T, KT, FT, crop_t, FH, FW, crop_h, crop_w, x.device)
        T_pad = _next_pow2_min16(T)
        KT_pad = _next_pow2_min16(KT)
        FT_pad = _next_pow2_min16(FT)
        BLOCK_M = 128
        grid_t = (triton.cdiv(M, BLOCK_M), B * C_k if film_batched else C_k)

        if use_triton_2d:
            spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
            if cached_xr is not None and cached_xr.numel() > 0:
                xr, xi, kr, ki = cached_xr, cached_xi, cached_kr, cached_ki
                assert xi is not None and kr is not None and ki is not None
            else:
                xr, xi = _run_triton_rfft2(x, FH, FW, prec, spec_dtype=spec_dt)
                kr, ki = _run_triton_rfft2(k, FH, FW, prec, spec_dtype=spec_dt)
            dyr, dyi = _run_triton_rfft2(dy, FH, FW, prec, spec_dtype=spec_dt)
            dxr = torch.empty_like(xr)
            dxi = torch.empty_like(xi)
            dkr = torch.empty_like(kr)
            dki = torch.empty_like(ki)
            _temporal_fftconv_bwd_kernel[grid_t](
                xr, xi, kr, ki, dyr, dyi, dxr, dxi, dkr, dki,
                tab_t["Wx_re"], tab_t["Wx_im"],
                tab_t["Wk_re"], tab_t["Wk_im"],
                tab_t["Wg_re"], tab_t["Wg_im"],
                tab_t["Wdx_re"], tab_t["Wdx_im"],
                tab_t["Wdk_re"], tab_t["Wdk_im"],
                tab_t["Ps_re"], tab_t["Ps_im"],
                B, C, C_k, M,
                T=T, KT=KT, FT=FT, T_PAD=T_pad, KT_PAD=KT_pad, FT_PAD=FT_pad,
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched, INTERLEAVED=False,
                BLOCK_M=BLOCK_M, PREC=prec, num_warps=4,
            )
            dx = _run_triton_irfft2_crop(dxr, dxi, FH, FW, 0, 0, H, W, x.dtype, prec)
            dk = _run_triton_irfft2_crop(dkr, dki, FH, FW, 0, 0, KH, KW, k.dtype, prec)
            return dx, dk

        xs_ri = torch.view_as_real(torch.fft.rfft2(x.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        ks_ri = torch.view_as_real(torch.fft.rfft2(k.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        dys_ri = torch.view_as_real(torch.fft.rfft2(dy.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        dxs_ri = torch.empty_like(xs_ri)
        dks_ri = torch.empty_like(ks_ri)
        _temporal_fftconv_bwd_kernel[grid_t](
            xs_ri, xs_ri, ks_ri, ks_ri, dys_ri, dys_ri, dxs_ri, dxs_ri, dks_ri, dks_ri,
            tab_t["Wx_re"], tab_t["Wx_im"],
            tab_t["Wk_re"], tab_t["Wk_im"],
            tab_t["Wg_re"], tab_t["Wg_im"],
            tab_t["Wdx_re"], tab_t["Wdx_im"],
            tab_t["Wdk_re"], tab_t["Wdk_im"],
            tab_t["Ps_re"], tab_t["Ps_im"],
            B, C, C_k, M,
            T=T, KT=KT, FT=FT, T_PAD=T_pad, KT_PAD=KT_pad, FT_PAD=FT_pad,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, INTERLEAVED=True,
            BLOCK_M=BLOCK_M, PREC=prec, num_warps=4,
        )
        dx_full = torch.fft.irfft2(torch.view_as_complex(dxs_ri), s=(FH, FW), dim=(3, 4))
        dk_full = torch.fft.irfft2(torch.view_as_complex(dks_ri), s=(FH, FW), dim=(3, 4))
        dx = _run_crop_cast_frames(dx_full, 0, 0, H, W, x.dtype)
        dk = _run_crop_cast_frames(dk_full, 0, 0, KH, KW, k.dtype)
        return dx, dk

    @torch.library.custom_op("second_opt::hyena_fftconv3d_v3_fwd", mutates_args=())
    def _hyena_fftconv3d_v3_fwd_op(
        x: torch.Tensor,
        k: torch.Tensor,
        crop_t: int,
        crop_h: int,
        crop_w: int,
        chunk_size: int,
        save_cache: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T, H, W = x.shape
        Bk, C_k, KT, _KH, _KW = k.shape
        group_size = C // C_k
        xc = x.contiguous()
        kc = k.contiguous()
        if chunk_size == -1 and Bk == B and B > 1:
            out = torch.empty_like(xc)
            for b in range(B):
                yb, _, _, _, _ = _fftconv3d_triton_chunk_fwd(
                    xc[b : b + 1], kc[b : b + 1], crop_t, crop_h, crop_w, return_cache=False
                )
                out[b : b + 1] = yb
            return out, xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0)
        if chunk_size <= 0 or C <= chunk_size or group_size > 1:
            FH, FW = 2 * H, 2 * W
            can_cache = (
                save_cache
                and FH <= 64
                and FW <= 64
                and (B * C * T * FH * (FW // 2 + 1)) <= 120_000_000
            )
            return _fftconv3d_triton_chunk_fwd(
                xc, kc, crop_t, crop_h, crop_w, return_cache=can_cache
            )
        out = torch.empty_like(xc)
        for c0 in range(0, C, chunk_size):
            c1 = min(c0 + chunk_size, C)
            yc, _, _, _, _ = _fftconv3d_triton_chunk_fwd(
                xc[:, c0:c1].contiguous(), kc[:, c0:c1].contiguous(), crop_t, crop_h, crop_w,
                return_cache=False,
            )
            out[:, c0:c1] = yc
        return out, xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0)

    @_hyena_fftconv3d_v3_fwd_op.register_fake
    def _(x, k, crop_t, crop_h, crop_w, chunk_size, save_cache):
        B, C, T, H, W = x.shape
        Bk, C_k, KT, _KH, _KW = k.shape
        group_size = C // C_k
        FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        use_batch_chunk = (chunk_size == -1 and Bk == B and B > 1)
        use_chan_chunk = (not use_batch_chunk) and (chunk_size > 0 and C > chunk_size and group_size == 1)
        can_cache = (
            save_cache
            and (not use_batch_chunk)
            and (not use_chan_chunk)
            and FH <= 64
            and FW <= 64
            and (B * C * T * FH * FW_half) <= 120_000_000
        )
        if can_cache:
            spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
            xr = torch.empty((B, C, T, FH, FW_half), device=x.device, dtype=spec_dt)
            kr = torch.empty((Bk, C_k, KT, FH, FW_half), device=k.device, dtype=spec_dt)
            return torch.empty_like(x), xr, torch.empty_like(xr), kr, torch.empty_like(kr)
        return torch.empty_like(x), x.new_empty(0), x.new_empty(0), x.new_empty(0), x.new_empty(0)

    @torch.library.custom_op("second_opt::hyena_fftconv3d_v3_bwd", mutates_args=())
    def _hyena_fftconv3d_v3_bwd_op(
        x: torch.Tensor,
        k: torch.Tensor,
        dy: torch.Tensor,
        cached_xr: torch.Tensor,
        cached_xi: torch.Tensor,
        cached_kr: torch.Tensor,
        cached_ki: torch.Tensor,
        crop_t: int,
        crop_h: int,
        crop_w: int,
        chunk_size: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, T, H, W = x.shape
        Bk, C_k = k.shape[0], k.shape[1]
        group_size = C // C_k
        xc = x.contiguous()
        kc = k.contiguous()
        dyc = dy.contiguous()
        if chunk_size == -1 and Bk == B and B > 1:
            dx = torch.empty_like(xc)
            dk = torch.empty_like(kc)
            for b in range(B):
                dxb, dkb = _fftconv3d_triton_chunk_bwd(
                    xc[b : b + 1], kc[b : b + 1], dyc[b : b + 1], crop_t, crop_h, crop_w
                )
                dx[b : b + 1] = dxb
                dk[b : b + 1] = dkb
            return dx, dk
        if chunk_size <= 0 or C <= chunk_size or group_size > 1:
            return _fftconv3d_triton_chunk_bwd(
                xc, kc, dyc, crop_t, crop_h, crop_w,
                cached_xr=cached_xr, cached_xi=cached_xi, cached_kr=cached_kr, cached_ki=cached_ki,
            )
        dx = torch.empty_like(xc)
        dk = torch.empty_like(kc)
        for c0 in range(0, C, chunk_size):
            c1 = min(c0 + chunk_size, C)
            dxc, dkc = _fftconv3d_triton_chunk_bwd(
                xc[:, c0:c1].contiguous(),
                kc[:, c0:c1].contiguous(),
                dyc[:, c0:c1].contiguous(),
                crop_t, crop_h, crop_w,
            )
            dx[:, c0:c1] = dxc
            dk[:, c0:c1] = dkc
        return dx, dk

    @_hyena_fftconv3d_v3_bwd_op.register_fake
    def _(x, k, dy, cached_xr, cached_xi, cached_kr, cached_ki, crop_t, crop_h, crop_w, chunk_size):
        return torch.empty_like(x), torch.empty_like(k)

    def _fftconv3d_v3_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, k, crop_t, crop_h, crop_w, chunk_size, _save_cache = inputs
        _y, xr, xi, kr, ki = output
        ctx.save_for_backward(x, k, xr, xi, kr, ki)
        ctx.meta = (crop_t, crop_h, crop_w, chunk_size)

    def _fftconv3d_v3_bwd(ctx: Any, dy: torch.Tensor, _dxr: Any, _dxi: Any, _dkr: Any, _dki: Any):
        x, k, xr, xi, kr, ki = ctx.saved_tensors
        crop_t, crop_h, crop_w, chunk_size = ctx.meta
        dx, dk = _hyena_fftconv3d_v3_bwd_op(
            x, k, dy, xr, xi, kr, ki, crop_t, crop_h, crop_w, chunk_size
        )
        return dx, dk, None, None, None, None, None

    _hyena_fftconv3d_v3_fwd_op.register_autograd(_fftconv3d_v3_bwd, setup_context=_fftconv3d_v3_setup_ctx)

    def _hyena_fftconv3d_fwd_op(
        x: torch.Tensor,
        k: torch.Tensor,
        crop_t: int,
        crop_h: int,
        crop_w: int,
        chunk_size: int,
        save_cache: bool = True,
    ) -> torch.Tensor:
        """Backward-compatible wrapper returning y from second_opt::hyena_fftconv3d_v3_fwd."""
        y, _, _, _, _ = _hyena_fftconv3d_v3_fwd_op(
            x, k, crop_t, crop_h, crop_w, chunk_size, save_cache
        )
        return y

    # ---- Gen 7 Stateless Hyena Wave-3 Kernels: Zero-HBM-Spectra 2D FFT-Conv (v3) ----

    @triton.jit
    def _fftconv2d_64_s32_fused_fwd_kernel(
        x_ptr,                          # [B * C * T, H_in, W_in] contiguous
        K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 32] FP32
        Kn_re_ptr, Kn_im_ptr,           # [Bk * C_k, 64] FP32
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr, w_sign_ptr,
        Wh_re_ptr, Wh_im_ptr,
        IWh_re_ptr, IWh_im_ptr,
        IWr_re_ptr, IWr_im_ptr, w_nyq_ptr,
        out_ptr,                        # [B * C * T, H_in, W_in]
        Xr_out_ptr, Xi_out_ptr,         # [B * C * T, 64, 32] (written iff SAVE_X_SPEC)
        Xnr_out_ptr, Xni_out_ptr,       # [B * C * T, 64] (written iff SAVE_X_SPEC)
        C, C_k, T,
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        SAVE_X_SPEC: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-launch zero-HBM-spectra `rfft2 -> cmul -> irfft2 + shortcut` (`nw=2`), optional `Xr` cache."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        f_off = pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

        x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_r = tl.dot(x, Wr_r, input_precision=PREC)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        row_i = tl.dot(x, Wr_i, input_precision=PREC)
        w_sign = tl.load(w_sign_ptr + w_offs)
        nyq_row = tl.sum(x * w_sign[None, :], axis=1)

        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
        xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
        xnr = tl.sum(Wh_r * nyq_row[None, :], axis=1)
        xni = tl.sum(Wh_i * nyq_row[None, :], axis=1)

        if SAVE_X_SPEC:
            xs_base = pid * (64 * 32)
            xsn_base = pid * 64
            tl.store(Xr_out_ptr + xs_base + fh_offs[:, None] * 32 + fw_offs[None, :], xr)
            tl.store(Xi_out_ptr + xs_base + fh_offs[:, None] * 32 + fw_offs[None, :], xi)
            tl.store(Xnr_out_ptr + xsn_base + fh_offs, xnr)
            tl.store(Xni_out_ptr + xsn_base + fh_offs, xni)

        k_base = (bk * Ck64 + ck) * (64 * 32)
        kn_base = (bk * Ck64 + ck) * 64
        kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        knr = tl.load(Kn_re_ptr + kn_base + fh_offs).to(tl.float32)
        kni = tl.load(Kn_im_ptr + kn_base + fh_offs).to(tl.float32)

        yr = xr * kr - xi * ki
        yi = xr * ki + xi * kr
        ynr = xnr * knr - xni * kni
        yni = xnr * kni + xni * knr

        IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        col_r = tl.dot(IWh_r, yr, input_precision=PREC) - tl.dot(IWh_i, yi, input_precision=PREC)
        col_i = tl.dot(IWh_r, yi, input_precision=PREC) + tl.dot(IWh_i, yr, input_precision=PREC)
        nyq_col_r = tl.sum(IWh_r * ynr[None, :] - IWh_i * yni[None, :], axis=1)

        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        w_nyq = tl.load(w_nyq_ptr + w_offs)
        y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * w_nyq[None, :]

        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        x_l1 = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        tl.store(out_ptr + f_off, y + s_c * x_l1, mask=xm)

    @triton.jit
    def _fftconv2d_64_s32_dx_ds_kernel(
        x_ptr, dy_ptr,                  # [B * C * T, H_in, W_in] contiguous
        K_re_ptr, K_im_ptr,             # [Bk * C_k, 64, 32] FP32
        Kn_re_ptr, Kn_im_ptr,           # [Bk * C_k, 64] FP32
        shortcut_ptr,                   # [C]
        Wrg_re_ptr, Wrg_im_ptr, w_sign_g_ptr,
        Whg_re_ptr, Whg_im_ptr,
        IWh_re_ptr, IWh_im_ptr,
        IWr_re_ptr, IWr_im_ptr, w_nyq_ptr,
        dx_ptr,                         # [B * C * T, H_in, W_in]
        ds_part_ptr,                    # [B * C * T] FP32
        Gr_out_ptr, Gi_out_ptr,         # [B * C * T, 64, 32] (written iff SAVE_G_SPEC)
        Gnr_out_ptr, Gni_out_ptr,       # [B * C * T, 64] (written iff SAVE_G_SPEC)
        C, C_k, T,
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        SAVE_G_SPEC: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-HBM-spectra `dx + ds_part` backward (`nw=2`, zero register spilling), optional `Gr` emit."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        bc = pid // T64
        b = bc // C64
        c = bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, 64)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        f_off = pid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

        dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        tl.store(ds_part_ptr + pid, tl.sum(dy * x))

        Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
        Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
        grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
        wsg = tl.load(w_sign_g_ptr + w_offs)
        gnyq = tl.sum(dy * wsg[None, :], axis=1)

        Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
        Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)
        Gnr = tl.sum(Whg_r * gnyq[None, :], axis=1)
        Gni = tl.sum(Whg_i * gnyq[None, :], axis=1)

        if SAVE_G_SPEC:
            gs_base = pid * (64 * 32)
            gsn_base = pid * 64
            tl.store(
                Gr_out_ptr + gs_base + fh_offs[:, None] * 32 + fw_offs[None, :],
                Gr,
                eviction_policy="evict_first",
            )
            tl.store(
                Gi_out_ptr + gs_base + fh_offs[:, None] * 32 + fw_offs[None, :],
                Gi,
                eviction_policy="evict_first",
            )
            tl.store(Gnr_out_ptr + gsn_base + fh_offs, Gnr, eviction_policy="evict_first")
            tl.store(Gni_out_ptr + gsn_base + fh_offs, Gni, eviction_policy="evict_first")

        k_base = (bk * Ck64 + ck) * (64 * 32)
        kn_base = (bk * Ck64 + ck) * 64
        Kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        Ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * 32 + fw_offs[None, :]).to(tl.float32)
        Knr = tl.load(Kn_re_ptr + kn_base + fh_offs).to(tl.float32)
        Kni = tl.load(Kn_im_ptr + kn_base + fh_offs).to(tl.float32)

        dXr = Gr * Kr + Gi * Ki
        dXi = Gi * Kr - Gr * Ki
        dXnr = Gnr * Knr + Gni * Kni
        dXni = Gni * Knr - Gnr * Kni

        IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * 64 + fh_offs[None, :])
        col_r = tl.dot(IWh_r, dXr, input_precision=PREC) - tl.dot(IWh_i, dXi, input_precision=PREC)
        col_i = tl.dot(IWh_r, dXi, input_precision=PREC) + tl.dot(IWh_i, dXr, input_precision=PREC)
        nyq_col_r = tl.sum(IWh_r * dXnr[None, :] - IWh_i * dXni[None, :], axis=1)

        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        wn = tl.load(w_nyq_ptr + w_offs)
        dx_v = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC) + nyq_col_r[:, None] * wn[None, :]

        s_c = tl.load(shortcut_ptr + c).to(tl.float32)
        dy_l1 = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
        tl.store(dx_ptr + f_off, dx_v + s_c * dy_l1, mask=xm)

    @triton.jit
    def _dk_hat_2d_s32_split_kernel(
        Xr_ptr, Xi_ptr, Xnr_ptr, Xni_ptr,
        Gr_ptr, Gi_ptr, Gnr_ptr, Gni_ptr,
        dKr_part_ptr, dKi_part_ptr,     # [N_SPLITS, Bk*C_k, 64, 33] FP32
        B, C, C_k, T, BkCk, N_SPLITS,
        GROUP_SIZE: tl.constexpr, FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Zero-straggler, split-K, L2-bypass (`evict_first`) `dK_hat` reduction (`0` spills, `2 KiB` SMEM).

        Moves the Nyquist column onto its own dedicated `pid_m == N_M` CTA (eliminating the `pid_m == 0`
        `2x` tail straggler of `_dk_hat_2d_s32_kernel`), partitions `B*GROUP_SIZE*T` deterministically across
        `N_SPLITS` CTAs (`0` atomics, `0.0` bitwise determinism), and streams `Xr/Xi/Gr/Gi` with
        `eviction_policy="evict_first"` (`~6.0 TB/s` sustained HBM3e on B300 at `BLOCK_M=512, nw=2`).
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_s = tl.program_id(1).to(tl.int64)
        pid_bck = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)
        N_M: tl.constexpr = 2048 // BLOCK_M

        if FILM_BATCHED:
            bk = pid_bck // Ck64
            ck = pid_bck % Ck64
            total_items = GROUP_SIZE * T
        else:
            bk = tl.full((), 0, tl.int64)
            ck = pid_bck
            total_items = B * GROUP_SIZE * T

        per_split = (total_items + N_SPLITS - 1) // N_SPLITS
        start = tl.minimum(pid_s * per_split, total_items)
        end = tl.minimum(start + per_split, total_items)
        k_base = (pid_s * BkCk64 + pid_bck) * (64 * 33)

        if pid_m < N_M:
            m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
            fh = m_offs // 32
            fw = m_offs % 32
            acc_r = tl.zeros((BLOCK_M,), dtype=tl.float32)
            acc_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
            for item in range(start, end):
                t = item % T
                rem = item // T
                g = rem % GROUP_SIZE
                b_loc = rem // GROUP_SIZE
                b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                fid = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
                off = fid * 2048 + m_offs
                xr = tl.load(Xr_ptr + off, eviction_policy="evict_first").to(tl.float32)
                xi = tl.load(Xi_ptr + off, eviction_policy="evict_first").to(tl.float32)
                gr = tl.load(Gr_ptr + off, eviction_policy="evict_first").to(tl.float32)
                gi = tl.load(Gi_ptr + off, eviction_policy="evict_first").to(tl.float32)
                acc_r += gr * xr + gi * xi
                acc_i += gi * xr - gr * xi
            tl.store(dKr_part_ptr + k_base + fh * 33 + fw, acc_r)
            tl.store(dKi_part_ptr + k_base + fh * 33 + fw, acc_i)
        else:
            n_offs = tl.arange(0, 64).to(tl.int64)
            nr_acc = tl.zeros((64,), dtype=tl.float32)
            ni_acc = tl.zeros((64,), dtype=tl.float32)
            for item in range(start, end):
                t = item % T
                rem = item // T
                g = rem % GROUP_SIZE
                b_loc = rem // GROUP_SIZE
                b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                fid = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
                noff = fid * 64 + n_offs
                xnr = tl.load(Xnr_ptr + noff, eviction_policy="evict_first").to(tl.float32)
                xni = tl.load(Xni_ptr + noff, eviction_policy="evict_first").to(tl.float32)
                gnr = tl.load(Gnr_ptr + noff, eviction_policy="evict_first").to(tl.float32)
                gni = tl.load(Gni_ptr + noff, eviction_policy="evict_first").to(tl.float32)
                nr_acc += gnr * xnr + gni * xni
                ni_acc += gni * xnr - gnr * xni
            tl.store(dKr_part_ptr + k_base + n_offs * 33 + 32, nr_acc)
            tl.store(dKi_part_ptr + k_base + n_offs * 33 + 32, ni_acc)

    @triton.jit
    def _fftconv2d_64_s32_dk_zero_hbm_kernel(
        x_ptr, dy_ptr,                  # [B * C * T, H_in, W_in] contiguous
        Wr_re_ptr, Wr_im_ptr, w_sign_ptr, Wh_re_ptr, Wh_im_ptr,
        Wrg_re_ptr, Wrg_im_ptr, w_sign_g_ptr, Whg_re_ptr, Whg_im_ptr,
        dKr_part_ptr, dKi_part_ptr,     # [N_SPLITS, Bk * C_k, 64, 33] FP32
        B, C, C_k, T, BkCk, N_SPLITS,
        H_in: tl.constexpr, W_in: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        FH_TILE: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Zero-HBM-spectra, zero-atomic `FH_TILE=32` `dK_hat` backward (`x` and `dy` never simultaneously live)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_fh = tl.program_id(1).to(tl.int64)
        pid_bkck = tl.program_id(2).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        BkCk64 = tl.full((), BkCk, tl.int64)

        if FILM_BATCHED:
            bk = pid_bkck // Ck64
            ck = pid_bkck % Ck64
            total_items = GROUP_SIZE * T
        else:
            bk = tl.full((), 0, tl.int64)
            ck = pid_bkck
            total_items = B * GROUP_SIZE * T

        per_split = (total_items + N_SPLITS - 1) // N_SPLITS
        start = tl.minimum(pid_s * per_split, total_items)
        end = tl.minimum(start + per_split, total_items)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = pid_fh * FH_TILE + tl.arange(0, FH_TILE)
        fw_offs = tl.arange(0, 32)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)

        acc_r = tl.zeros((FH_TILE, 32), dtype=tl.float32)
        acc_i = tl.zeros((FH_TILE, 32), dtype=tl.float32)
        acc_nr = tl.zeros((FH_TILE,), dtype=tl.float32)
        acc_ni = tl.zeros((FH_TILE,), dtype=tl.float32)

        for item in range(start, end):
            t = item % T
            rem = item // T
            g = rem % GROUP_SIZE
            b_loc = rem // GROUP_SIZE
            b = bk if FILM_BATCHED else tl.full((), 1, tl.int64) * b_loc
            c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
            fid = (b * C64 + c) * T64 + tl.full((), 1, tl.int64) * t
            f_off = fid * (H_in * W_in) + h_offs[:, None] * W_in + w_offs[None, :]

            x = tl.load(x_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            ws = tl.load(w_sign_ptr + w_offs)
            xrow_r = tl.dot(x, Wr_r, input_precision=PREC)
            xrow_i = tl.dot(x, Wr_i, input_precision=PREC)
            xnyq = tl.sum(x * ws[None, :], axis=1)
            Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Xr = tl.dot(Wh_r, xrow_r, input_precision=PREC) - tl.dot(Wh_i, xrow_i, input_precision=PREC)
            Xi = tl.dot(Wh_r, xrow_i, input_precision=PREC) + tl.dot(Wh_i, xrow_r, input_precision=PREC)
            Xnr = tl.sum(Wh_r * xnyq[None, :], axis=1)
            Xni = tl.sum(Wh_i * xnyq[None, :], axis=1)

            dy = tl.load(dy_ptr + f_off, mask=xm, other=0.0).to(tl.float32)
            Wrg_r = tl.load(Wrg_re_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            Wrg_i = tl.load(Wrg_im_ptr + w_offs[:, None] * 32 + fw_offs[None, :])
            wsg = tl.load(w_sign_g_ptr + w_offs)
            grow_r = tl.dot(dy, Wrg_r, input_precision=PREC)
            grow_i = tl.dot(dy, Wrg_i, input_precision=PREC)
            gnyq = tl.sum(dy * wsg[None, :], axis=1)
            Whg_r = tl.load(Whg_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Whg_i = tl.load(Whg_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
            Gr = tl.dot(Whg_r, grow_r, input_precision=PREC) - tl.dot(Whg_i, grow_i, input_precision=PREC)
            Gi = tl.dot(Whg_r, grow_i, input_precision=PREC) + tl.dot(Whg_i, grow_r, input_precision=PREC)
            Gnr = tl.sum(Whg_r * gnyq[None, :], axis=1)
            Gni = tl.sum(Whg_i * gnyq[None, :], axis=1)

            acc_r += Gr * Xr + Gi * Xi
            acc_i += Gi * Xr - Gr * Xi
            acc_nr += Gnr * Xnr + Gni * Xni
            acc_ni += Gni * Xnr - Gnr * Xni

        dk_base = (pid_s * BkCk64 + pid_bkck) * (64 * 33)
        tl.store(dKr_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], acc_r)
        tl.store(dKi_part_ptr + dk_base + fh_offs[:, None] * 33 + fw_offs[None, :], acc_i)
        tl.store(dKr_part_ptr + dk_base + fh_offs * 33 + 32, acc_nr)
        tl.store(dKi_part_ptr + dk_base + fh_offs * 33 + 32, acc_ni)

    @triton.jit
    def _fftconv2d_small_fused_fwd_kernel(
        x_ptr,                          # [B, C, T, H_in, W_in]
        K_re_ptr, K_im_ptr,             # [Bk*C_k, FH, FW_HALF] FP32
        shortcut_ptr,                   # [C]
        Wr_re_ptr, Wr_im_ptr, Wh_re_ptr, Wh_im_ptr,
        IWh_re_ptr, IWh_im_ptr, IWr_re_ptr, IWr_im_ptr,
        out_ptr,
        B, C, C_k, T, n_g_chunks,
        H_in: tl.constexpr, W_in: tl.constexpr,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr, G_CHUNK: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-launch fused 2D FFT-conv for small grids (`FH, FW <= 32`), 0 B spectra HBM."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        ngc = tl.full((), n_g_chunks, tl.int64)

        gc = pid % ngc
        rem = pid // ngc
        t = rem % T64
        rem = rem // T64
        ck = rem % Ck64
        b = rem // Ck64
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
        hw_off = h_offs[:, None] * W_in + w_offs[None, :]
        HW64 = tl.full((), H_in * W_in, tl.int64)
        k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
        g0 = gc * G_CHUNK

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
        Wh_r = tl.load(Wh_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        Wh_i = tl.load(Wh_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
        IWh_r = tl.load(IWh_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
        IWh_i = tl.load(IWh_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
        IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
        kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)

        for gi in range(0, G_CHUNK):
            g = g0 + tl.full((), 1, tl.int64) * gi
            if g < GROUP_SIZE:
                c = ck * GROUP_SIZE + g
                f_base = ((b * C64 + c) * T64 + t) * HW64
                x = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
                row_r = tl.dot(x, Wr_r, input_precision=PREC)
                row_i = tl.dot(x, Wr_i, input_precision=PREC)
                xr = tl.dot(Wh_r, row_r, input_precision=PREC) - tl.dot(Wh_i, row_i, input_precision=PREC)
                xi = tl.dot(Wh_r, row_i, input_precision=PREC) + tl.dot(Wh_i, row_r, input_precision=PREC)
                yr = tl.where(km, xr * kr - xi * ki, 0.0)
                yi = tl.where(km, xr * ki + xi * kr, 0.0)
                col_r = tl.dot(IWh_r, yr, input_precision=PREC) - tl.dot(IWh_i, yi, input_precision=PREC)
                col_i = tl.dot(IWh_i, yr, input_precision=PREC) + tl.dot(IWh_r, yi, input_precision=PREC)
                y = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
                s_c = tl.load(shortcut_ptr + c).to(tl.float32)
                x_l1 = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
                tl.store(out_ptr + f_base + hw_off, y + s_c * x_l1, mask=xm)

    @triton.jit
    def _fftconv2d_small_fused_bwd_kernel(
        x_ptr, dy_ptr,
        K_re_ptr, K_im_ptr,
        shortcut_ptr,
        Wr_g_re_ptr, Wr_g_im_ptr, Wh_g_re_ptr, Wh_g_im_ptr,
        Wr_x_re_ptr, Wr_x_im_ptr, Wh_x_re_ptr, Wh_x_im_ptr,
        IWh_dx_re_ptr, IWh_dx_im_ptr, IWr_dx_re_ptr, IWr_dx_im_ptr,
        dx_ptr, ds_part_ptr, dKr_ptr, dKi_ptr,
        B, C, C_k, T, n_g_chunks,
        H_in: tl.constexpr, W_in: tl.constexpr,
        FH: tl.constexpr, FW_HALF: tl.constexpr,
        H_in_pad: tl.constexpr, W_in_pad: tl.constexpr,
        FH_PAD: tl.constexpr, FWH_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr, G_CHUNK: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        PREC: tl.constexpr,
    ):
        """Single-launch fused 2D FFT-conv backward for small grids (`FH, FW <= 32`)."""
        pid = tl.program_id(0).to(tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        ngc = tl.full((), n_g_chunks, tl.int64)

        gc = pid % ngc
        rem = pid // ngc
        t = rem % T64
        rem = rem // T64
        ck = rem % Ck64
        b = rem // Ck64
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)

        h_offs = tl.arange(0, H_in_pad)
        w_offs = tl.arange(0, W_in_pad)
        fh_offs = tl.arange(0, FH_PAD)
        fw_offs = tl.arange(0, FWH_PAD)
        xm = (h_offs[:, None] < H_in) & (w_offs[None, :] < W_in)
        km = (fh_offs[:, None] < FH) & (fw_offs[None, :] < FW_HALF)
        hw_off = h_offs[:, None] * W_in + w_offs[None, :]
        HW64 = tl.full((), H_in * W_in, tl.int64)
        k_base = (bk * Ck64 + ck) * (FH * FW_HALF)
        g0 = gc * G_CHUNK

        kr = tl.load(K_re_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)
        ki = tl.load(K_im_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], mask=km, other=0.0).to(tl.float32)

        acc_dkr = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)
        acc_dki = tl.zeros((FH_PAD, FWH_PAD), dtype=tl.float32)

        for gi in range(0, G_CHUNK):
            g = g0 + tl.full((), 1, tl.int64) * gi
            if g < GROUP_SIZE:
                c = ck * GROUP_SIZE + g
                f_idx = (b * C64 + c) * T64 + t
                f_base = f_idx * HW64
                dy = tl.load(dy_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
                x = tl.load(x_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
                tl.store(ds_part_ptr + f_idx, tl.sum(dy * x))

                Wrg_r = tl.load(Wr_g_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
                Wrg_i = tl.load(Wr_g_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
                Whg_r = tl.load(Wh_g_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
                Whg_i = tl.load(Wh_g_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
                gr_r = tl.dot(dy, Wrg_r, input_precision=PREC)
                gi_r = tl.dot(dy, Wrg_i, input_precision=PREC)
                gr = tl.dot(Whg_r, gr_r, input_precision=PREC) - tl.dot(Whg_i, gi_r, input_precision=PREC)
                gi_m = tl.dot(Whg_r, gi_r, input_precision=PREC) + tl.dot(Whg_i, gr_r, input_precision=PREC)

                Wrx_r = tl.load(Wr_x_re_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
                Wrx_i = tl.load(Wr_x_im_ptr + w_offs[:, None] * FWH_PAD + fw_offs[None, :])
                Whx_r = tl.load(Wh_x_re_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
                Whx_i = tl.load(Wh_x_im_ptr + fh_offs[:, None] * H_in_pad + h_offs[None, :])
                xr_r = tl.dot(x, Wrx_r, input_precision=PREC)
                xi_r = tl.dot(x, Wrx_i, input_precision=PREC)
                xr = tl.dot(Whx_r, xr_r, input_precision=PREC) - tl.dot(Whx_i, xi_r, input_precision=PREC)
                xi = tl.dot(Whx_r, xi_r, input_precision=PREC) + tl.dot(Whx_i, xr_r, input_precision=PREC)

                acc_dkr += gr * xr + gi_m * xi
                acc_dki += gi_m * xr - gr * xi

                dxr = tl.where(km, gr * kr + gi_m * ki, 0.0)
                dxi = tl.where(km, gi_m * kr - gr * ki, 0.0)
                IWh_r = tl.load(IWh_dx_re_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
                IWh_i = tl.load(IWh_dx_im_ptr + h_offs[:, None] * FH_PAD + fh_offs[None, :])
                IWr_r = tl.load(IWr_dx_re_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
                IWr_i = tl.load(IWr_dx_im_ptr + fw_offs[:, None] * W_in_pad + w_offs[None, :])
                col_r = tl.dot(IWh_r, dxr, input_precision=PREC) - tl.dot(IWh_i, dxi, input_precision=PREC)
                col_i = tl.dot(IWh_i, dxr, input_precision=PREC) + tl.dot(IWh_r, dxi, input_precision=PREC)
                dx_v = tl.dot(col_r, IWr_r, input_precision=PREC) - tl.dot(col_i, IWr_i, input_precision=PREC)
                s_c = tl.load(shortcut_ptr + c).to(tl.float32)
                dy_l1 = tl.load(dy_ptr + f_base + hw_off, mask=xm, other=0.0).to(tl.float32)
                tl.store(dx_ptr + f_base + hw_off, dx_v + s_c * dy_l1, mask=xm)

        tl.atomic_add(dKr_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], acc_dkr, mask=km)
        tl.atomic_add(dKi_ptr + k_base + fh_offs[:, None] * FW_HALF + fw_offs[None, :], acc_dki, mask=km)

    # ---- Custom Op: Zero-Spill Split-32 2-Stage / Wave-3 Zero-HBM-Spectra 2D FFT-Conv (+ Fused Shortcut) ----

    @torch.library.custom_op("second_opt::hyena_fftconv2d_v3_fwd", mutates_args=())
    def _hyena_fftconv2d_v2_fwd_op(
        x: torch.Tensor,                # [B, C, T, H, W]
        k: torch.Tensor,                # [Bk, C_k, KH, KW]
        shortcut: torch.Tensor,         # [C]
        crop_h: int,
        crop_w: int,
        save_cache: bool,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    ]:
        B, C, T, H, W = x.shape
        Bk, C_k, KH, KW = k.shape
        group_size = C // C_k
        FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)
        spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        xc = x.contiguous()
        kc = k.contiguous()
        sc = shortcut.contiguous()

        if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
            N_frames = B * C * T
            BkCk = Bk * C_k
            tabk = _get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, x.device)
            Kr = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
            Ki = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
            Knr = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
            Kni = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
            _rfft2_64_s32_kernel[(BkCk,)](
                kc.view(BkCk, KH, KW),
                tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"],
                tabk["Wh_re"], tabk["Wh_im"],
                Kr, Ki, Knr, Kni,
                H_in=KH, W_in=KW,
                H_in_pad=_next_pow2_min16(KH), W_in_pad=_next_pow2_min16(KW),
                PREC=prec, num_warps=4,
            )

            tab = _get_spatial_2d_dft_tables(H, W, 64, 64, crop_h, crop_w, H, W, x.device)
            if _HYENA_WAVE3_ENABLED:
                out = torch.empty_like(xc)
                do_cache_w3 = bool(save_cache and (N_frames * 64 * 32) <= _hyena_w3_cache_max_elems())
                if do_cache_w3:
                    Xr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                    Xi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                    Xnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
                    Xni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
                else:
                    Xr = xc.new_empty(0)
                    Xi = xc.new_empty(0)
                    Xnr = xc.new_empty(0)
                    Xni = xc.new_empty(0)
                _fftconv2d_64_s32_fused_fwd_kernel[(N_frames,)](
                    xc.view(N_frames, H, W), Kr, Ki, Knr, Kni, sc,
                    tab["Wr_re32"], tab["Wr_im32"], tab["w_sign"],
                    tab["Wh_re"], tab["Wh_im"],
                    tab["IWh_re"], tab["IWh_im"],
                    tab["IWr_re32"], tab["IWr_im32"], tab["w_nyq"],
                    out.view(N_frames, H, W),
                    Xr if do_cache_w3 else out, Xi if do_cache_w3 else out,
                    Xnr if do_cache_w3 else out, Xni if do_cache_w3 else out,
                    C, C_k, T,
                    H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                    GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                    SAVE_X_SPEC=do_cache_w3, PREC=prec, num_warps=2,
                )
                return out, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni

            Yr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            Yi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            Ynr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            Yni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            do_cache = save_cache and (N_frames * 64 * 32) <= 120_000_000
            if do_cache:
                Xr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                Xi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                Xnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
                Xni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            else:
                Xr = xc.new_empty(0)
                Xi = xc.new_empty(0)
                Xnr = xc.new_empty(0)
                Xni = xc.new_empty(0)

            _rfft2_cmul_64_s32_kernel[(N_frames,)](
                xc.view(N_frames, H, W),
                Kr, Ki, Knr, Kni,
                tab["Wr_re32"], tab["Wr_im32"], tab["w_sign"],
                tab["Wh_re"], tab["Wh_im"],
                Yr, Yi, Ynr, Yni,
                Xr if do_cache else Yr, Xi if do_cache else Yi,
                Xnr if do_cache else Ynr, Xni if do_cache else Yni,
                C, C_k, T,
                H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                CONJ_K=False, SAVE_RAW=do_cache, PREC=prec, num_warps=4,
            )

            out = torch.empty((N_frames, H, W), device=x.device, dtype=x.dtype)
            _irfft2_64_s32_shortcut_kernel[(N_frames,)](
                Yr, Yi, Ynr, Yni,
                xc.view(N_frames, H, W), sc,
                tab["IWh_re"], tab["IWh_im"],
                tab["IWr_re32"], tab["IWr_im32"], tab["w_nyq"],
                out, sc, xc.view(N_frames, H, W),
                C, T,
                H_out=H, W_out=W, H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
                COMPUTE_DS=False, PREC=prec, num_warps=2,
            )
            if do_cache:
                return out.view(B, C, T, H, W), Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni
            return (
                out.view(B, C, T, H, W),
                xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
                Kr, Ki, Knr, Kni,
            )

        if FH <= 32 and FW <= 32:
            N_frames = B * C * T
            BkCk = Bk * C_k
            Kr, Ki = _run_triton_rfft2(kc, FH, FW, prec, spec_dtype=torch.float32)
            Kr_3d = Kr.view(BkCk, FH, FW_half).contiguous()
            Ki_3d = Ki.view(BkCk, FH, FW_half).contiguous()
            tab = _get_spatial_2d_dft_tables(H, W, FH, FW, crop_h, crop_w, H, W, x.device)
            if _HYENA_WAVE3_ENABLED:
                g_chunk = min(group_size, 8)
                n_g_chunks = triton.cdiv(group_size, g_chunk)
                out = torch.empty_like(xc)
                _fftconv2d_small_fused_fwd_kernel[(B * C_k * T * n_g_chunks,)](
                    xc, Kr_3d, Ki_3d, sc,
                    tab["Wr_re"], tab["Wr_im"], tab["Wh_re"], tab["Wh_im"],
                    tab["IWh_re"], tab["IWh_im"], tab["IWr_re"], tab["IWr_im"],
                    out,
                    B, C, C_k, T, n_g_chunks,
                    H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
                    H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                    FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                    GROUP_SIZE=group_size, G_CHUNK=g_chunk,
                    FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
                )
                return (
                    out,
                    xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
                    Kr_3d, Ki_3d, xc.new_empty(0), xc.new_empty(0),
                )

            Yr = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            Yi = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            do_cache = save_cache and (N_frames * FH * FW_half) <= 120_000_000
            Xr = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt) if do_cache else xc.new_empty(0)
            Xi = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt) if do_cache else xc.new_empty(0)
            _rfft2_cmul_small_kernel[(N_frames,)](
                xc.view(N_frames, H, W),
                Kr_3d, Ki_3d,
                tab["Wr_re"], tab["Wr_im"], tab["Wh_re"], tab["Wh_im"],
                Yr, Yi,
                Xr if do_cache else Yr, Xi if do_cache else Yi,
                C, C_k, T,
                H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
                H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                CONJ_K=False, SAVE_RAW=do_cache, PREC=prec, num_warps=2,
            )
            out = torch.empty((N_frames, H, W), device=x.device, dtype=x.dtype)
            _irfft2_small_shortcut_kernel[(N_frames,)](
                Yr, Yi, xc.view(N_frames, H, W), sc,
                tab["IWh_re"], tab["IWh_im"], tab["IWr_re"], tab["IWr_im"],
                out, sc, xc.view(N_frames, H, W),
                C, T,
                FH=FH, FW_HALF=FW_half, H_out=H, W_out=W,
                FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
                COMPUTE_DS=False, PREC=prec, num_warps=2,
            )
            return (
                out.view(B, C, T, H, W),
                Xr, Xi, xc.new_empty(0), xc.new_empty(0),
                Kr_3d, Ki_3d, xc.new_empty(0), xc.new_empty(0),
            )

        # Large spatial grid (e.g. 640^2 40x40 / 64x64) or non-pow2: cuFFT 2D + fused Triton CMul + fused crop+shortcut
        M = FH * FW_half
        N_frames = B * C * T
        xs_ri = torch.view_as_real(torch.fft.rfft2(xc.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        ks_ri = torch.view_as_real(torch.fft.rfft2(kc.float(), s=(FH, FW), dim=(2, 3))).contiguous()
        ys_ri = torch.empty_like(xs_ri)
        BLOCK_M = 256
        grid = (triton.cdiv(M, BLOCK_M), B * C_k if film_batched else C_k)
        _cufft_cmul_2d_fwd_kernel[grid](
            xs_ri, ks_ri, ys_ri,
            B, C, C_k, T, M,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, BLOCK_M=BLOCK_M, num_warps=4,
        )
        y_full = torch.fft.irfft2(torch.view_as_complex(ys_ri), s=(FH, FW), dim=(3, 4))
        out = _run_crop_cast_add_shortcut_frames(y_full, xc, sc, crop_h, crop_w, H, W, x.dtype)
        do_cache_cufft = bool(save_cache and (N_frames * M) <= 260_000_000)
        if do_cache_cufft:
            xs_cached = xs_ri.to(dtype=spec_dt) if spec_dt != torch.float32 else xs_ri
            return (
                out,
                xs_cached, xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
                ks_ri, xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
            )
        return (
            out,
            xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
            xc.new_empty(0), xc.new_empty(0), xc.new_empty(0), xc.new_empty(0),
        )

    @_hyena_fftconv2d_v2_fwd_op.register_fake
    def _(x, k, shortcut, crop_h, crop_w, save_cache):
        B, C, T, H, W = x.shape
        Bk, C_k, KH, KW = k.shape
        FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        N_frames = B * C * T
        BkCk = Bk * C_k
        spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
            max_el = _hyena_w3_cache_max_elems() if _HYENA_WAVE3_ENABLED else 120_000_000
            do_cache = bool(save_cache and (N_frames * 64 * 32) <= max_el)
            Xr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Xi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Xnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Xni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Kr = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
            Ki = torch.empty((BkCk, 64, 32), device=x.device, dtype=torch.float32)
            Knr = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
            Kni = torch.empty((BkCk, 64), device=x.device, dtype=torch.float32)
            return torch.empty_like(x), Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni
        if FH <= 32 and FW <= 32:
            do_cache = (not _HYENA_WAVE3_ENABLED) and save_cache and (N_frames * FH * FW_half) <= 120_000_000
            Xr = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Xi = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt) if do_cache else x.new_empty(0)
            Kr = torch.empty((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
            Ki = torch.empty((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
            return (
                torch.empty_like(x), Xr, Xi, x.new_empty(0), x.new_empty(0),
                Kr, Ki, x.new_empty(0), x.new_empty(0),
            )
        M = FH * FW_half
        do_cache_cufft = bool(save_cache and (N_frames * M) <= 260_000_000)
        if do_cache_cufft:
            xs_c = torch.empty((B, C, T, FH, FW_half, 2), device=x.device, dtype=spec_dt)
            ks_c = torch.empty((Bk, C_k, FH, FW_half, 2), device=x.device, dtype=torch.float32)
            return (
                torch.empty_like(x),
                xs_c, x.new_empty(0), x.new_empty(0), x.new_empty(0),
                ks_c, x.new_empty(0), x.new_empty(0), x.new_empty(0),
            )
        return (
            torch.empty_like(x),
            x.new_empty(0), x.new_empty(0), x.new_empty(0), x.new_empty(0),
            x.new_empty(0), x.new_empty(0), x.new_empty(0), x.new_empty(0),
        )

    @torch.library.custom_op("second_opt::hyena_fftconv2d_v3_bwd", mutates_args=())
    def _hyena_fftconv2d_v2_bwd_op(
        x: torch.Tensor,
        k: torch.Tensor,
        shortcut: torch.Tensor,
        dy: torch.Tensor,
        cached_Xr: torch.Tensor,
        cached_Xi: torch.Tensor,
        cached_Xnr: torch.Tensor,
        cached_Xni: torch.Tensor,
        cached_Kr: torch.Tensor,
        cached_Ki: torch.Tensor,
        cached_Knr: torch.Tensor,
        cached_Kni: torch.Tensor,
        crop_h: int,
        crop_w: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T, H, W = x.shape
        Bk, C_k, KH, KW = k.shape
        group_size = C // C_k
        FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)
        spec_dt = torch.bfloat16 if x.dtype == torch.bfloat16 else torch.float32
        xc = x.contiguous()
        kc = k.contiguous()
        sc = shortcut.contiguous()
        dyc = dy.contiguous()

        if _can_use_nyq64(H, W, KH, KW, crop_h, crop_w):
            N_frames = B * C * T
            BkCk = Bk * C_k
            tab_g = _get_spatial_2d_dft_tables(H, W, 64, 64, crop_h, crop_w, H, W, x.device)
            tab_dx = _get_spatial_2d_dft_tables(H, W, 64, 64, 0, 0, H, W, x.device)
            Kr, Ki, Knr, Kni = cached_Kr, cached_Ki, cached_Knr, cached_Kni
            if _HYENA_WAVE3_ENABLED:
                dx = torch.empty_like(xc)
                ds_part = torch.empty((N_frames,), device=x.device, dtype=torch.float32)
                h_pad = _next_pow2_min16(H)
                w_pad = _next_pow2_min16(W)
                use_cached_x = cached_Xr.numel() > 0
                if use_cached_x:
                    # -50% bwd 2D FFTs + packed single-alloc G_buf/Gn_buf + evict_first + zero-straggler split-K dK_hat!
                    G_buf = torch.empty((2, N_frames, 64, 32), device=x.device, dtype=spec_dt)
                    Gn_buf = torch.empty((2, N_frames, 64), device=x.device, dtype=spec_dt)
                    Gr, Gi = G_buf[0], G_buf[1]
                    Gnr, Gni = Gn_buf[0], Gn_buf[1]
                    _fftconv2d_64_s32_dx_ds_kernel[(N_frames,)](
                        xc.view(N_frames, H, W), dyc.view(N_frames, H, W),
                        Kr, Ki, Knr, Kni, sc,
                        tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
                        tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                        tab_dx["IWh_re"], tab_dx["IWh_im"],
                        tab_dx["IWr_re32"], tab_dx["IWr_im32"], tab_dx["w_nyq"],
                        dx.view(N_frames, H, W), ds_part,
                        Gr, Gi, Gnr, Gni,
                        C, C_k, T,
                        H_in=H, W_in=W, H_in_pad=h_pad, W_in_pad=w_pad,
                        GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                        SAVE_G_SPEC=True, PREC=prec, num_warps=2,
                    )
                    total_items = (group_size * T) if film_batched else (B * group_size * T)
                    n_splits = max(1, min(4, total_items))
                    BLOCK_M = 512
                    dKr_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
                    dKi_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
                    _dk_hat_2d_s32_split_kernel[(2048 // BLOCK_M + 1, n_splits, BkCk)](
                        cached_Xr.contiguous(), cached_Xi.contiguous(),
                        cached_Xnr.contiguous(), cached_Xni.contiguous(),
                        Gr, Gi, Gnr, Gni, dKr_part, dKi_part,
                        B, C, C_k, T, BkCk, n_splits,
                        GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                        BLOCK_M=BLOCK_M, num_warps=2,
                    )
                    del G_buf, Gn_buf, Gr, Gi, Gnr, Gni
                    dKr = dKr_part.sum(dim=0) if n_splits > 1 else dKr_part[0]
                    dKi = dKi_part.sum(dim=0) if n_splits > 1 else dKi_part[0]
                else:
                    _fftconv2d_64_s32_dx_ds_kernel[(N_frames,)](
                        xc.view(N_frames, H, W), dyc.view(N_frames, H, W),
                        Kr, Ki, Knr, Kni, sc,
                        tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
                        tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                        tab_dx["IWh_re"], tab_dx["IWh_im"],
                        tab_dx["IWr_re32"], tab_dx["IWr_im32"], tab_dx["w_nyq"],
                        dx.view(N_frames, H, W), ds_part,
                        dx, dx, dx, dx,
                        C, C_k, T,
                        H_in=H, W_in=W, H_in_pad=h_pad, W_in_pad=w_pad,
                        GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                        SAVE_G_SPEC=False, PREC=prec, num_warps=2,
                    )
                    total_items = (group_size * T) if film_batched else (B * group_size * T)
                    n_splits = max(1, min(8, total_items))
                    dKr_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
                    dKi_part = torch.empty((n_splits, BkCk, 64, 33), device=x.device, dtype=torch.float32)
                    _fftconv2d_64_s32_dk_zero_hbm_kernel[(n_splits, 2, BkCk)](
                        xc.view(N_frames, H, W), dyc.view(N_frames, H, W),
                        tab_dx["Wr_re32"], tab_dx["Wr_im32"], tab_dx["w_sign"],
                        tab_dx["Wh_re"], tab_dx["Wh_im"],
                        tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
                        tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                        dKr_part, dKi_part,
                        B, C, C_k, T, BkCk, n_splits,
                        H_in=H, W_in=W, H_in_pad=h_pad, W_in_pad=w_pad,
                        FH_TILE=32, GROUP_SIZE=group_size, FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
                    )
                    dKr = dKr_part.sum(dim=0) if n_splits > 1 else dKr_part[0]
                    dKi = dKi_part.sum(dim=0) if n_splits > 1 else dKi_part[0]
                dk = _run_triton_irfft2_crop(
                    dKr.view(Bk, C_k, 64, 33), dKi.view(Bk, C_k, 64, 33),
                    64, 64, 0, 0, KH, KW, k.dtype, prec,
                )
                ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
                return dx, dk, ds

            if cached_Xr.numel() > 0:
                Xr, Xi, Xnr, Xni = cached_Xr, cached_Xi, cached_Xnr, cached_Xni
            else:
                Xr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                Xi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
                Xnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
                Xni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
                _rfft2_64_s32_kernel[(N_frames,)](
                    xc.view(N_frames, H, W),
                    tab_dx["Wr_re32"], tab_dx["Wr_im32"], tab_dx["w_sign"],
                    tab_dx["Wh_re"], tab_dx["Wh_im"],
                    Xr, Xi, Xnr, Xni,
                    H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                    PREC=prec, num_warps=2,
                )

            dXr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            dXi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            dXnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            dXni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            Gr = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            Gi = torch.empty((N_frames, 64, 32), device=x.device, dtype=spec_dt)
            Gnr = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            Gni = torch.empty((N_frames, 64), device=x.device, dtype=spec_dt)
            _rfft2_cmul_64_s32_kernel[(N_frames,)](
                dyc.view(N_frames, H, W),
                Kr, Ki, Knr, Kni,
                tab_g["Wr_g_re32"], tab_g["Wr_g_im32"], tab_g["w_sign_g"],
                tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                dXr, dXi, dXnr, dXni,
                Gr, Gi, Gnr, Gni,
                C, C_k, T,
                H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                CONJ_K=True, SAVE_RAW=True, PREC=prec, num_warps=4,
            )

            dx = torch.empty((N_frames, H, W), device=x.device, dtype=x.dtype)
            ds_part = torch.empty((N_frames,), device=x.device, dtype=torch.float32)
            _irfft2_64_s32_shortcut_kernel[(N_frames,)](
                dXr, dXi, dXnr, dXni,
                dyc.view(N_frames, H, W), sc,
                tab_dx["IWh_re"], tab_dx["IWh_im"],
                tab_dx["IWr_re32"], tab_dx["IWr_im32"], tab_dx["w_nyq"],
                dx, ds_part, xc.view(N_frames, H, W),
                C, T,
                H_out=H, W_out=W, H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
                COMPUTE_DS=True, PREC=prec, num_warps=2,
            )

            dKr = torch.empty((BkCk, 64, 33), device=x.device, dtype=torch.float32)
            dKi = torch.empty((BkCk, 64, 33), device=x.device, dtype=torch.float32)
            BLOCK_M = 256
            _dk_hat_2d_s32_kernel[(2048 // BLOCK_M, BkCk)](
                Xr, Xi, Xnr, Xni, Gr, Gi, Gnr, Gni, dKr, dKi,
                B, C, C_k, T,
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                BLOCK_M=BLOCK_M, num_warps=4,
            )
            dk = _run_triton_irfft2_crop(
                dKr.view(Bk, C_k, 64, 33), dKi.view(Bk, C_k, 64, 33),
                64, 64, 0, 0, KH, KW, k.dtype, prec,
            )
            ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
            return dx.view(B, C, T, H, W), dk, ds

        if FH <= 32 and FW <= 32:
            N_frames = B * C * T
            BkCk = Bk * C_k
            tab_g = _get_spatial_2d_dft_tables(H, W, FH, FW, crop_h, crop_w, H, W, x.device)
            tab_dx = _get_spatial_2d_dft_tables(H, W, FH, FW, 0, 0, H, W, x.device)
            Kr_3d, Ki_3d = cached_Kr, cached_Ki
            if _HYENA_WAVE3_ENABLED:
                g_chunk = min(group_size, 8)
                n_g_chunks = triton.cdiv(group_size, g_chunk)
                dx = torch.empty_like(xc)
                ds_part = torch.empty((N_frames,), device=x.device, dtype=torch.float32)
                dKr = torch.zeros((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
                dKi = torch.zeros((BkCk, FH, FW_half), device=x.device, dtype=torch.float32)
                _fftconv2d_small_fused_bwd_kernel[(B * C_k * T * n_g_chunks,)](
                    xc, dyc, Kr_3d, Ki_3d, sc,
                    tab_g["Wr_g_re"], tab_g["Wr_g_im"], tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                    tab_dx["Wr_re"], tab_dx["Wr_im"], tab_dx["Wh_re"], tab_dx["Wh_im"],
                    tab_dx["IWh_re"], tab_dx["IWh_im"], tab_dx["IWr_re"], tab_dx["IWr_im"],
                    dx, ds_part, dKr, dKi,
                    B, C, C_k, T, n_g_chunks,
                    H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
                    H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                    FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                    GROUP_SIZE=group_size, G_CHUNK=g_chunk,
                    FILM_BATCHED=film_batched, PREC=prec, num_warps=2,
                )
                dk = _run_triton_irfft2_crop(
                    dKr.view(Bk, C_k, FH, FW_half), dKi.view(Bk, C_k, FH, FW_half),
                    FH, FW, 0, 0, KH, KW, k.dtype, prec,
                )
                ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
                return dx, dk, ds

            if cached_Xr.numel() > 0:
                Xr, Xi = cached_Xr, cached_Xi
            else:
                Xr_f, Xi_f = _run_triton_rfft2(xc, FH, FW, prec, spec_dtype=spec_dt)
                Xr = Xr_f.view(N_frames, FH, FW_half)
                Xi = Xi_f.view(N_frames, FH, FW_half)

            dXr = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            dXi = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            Gr = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            Gi = torch.empty((N_frames, FH, FW_half), device=x.device, dtype=spec_dt)
            _rfft2_cmul_small_kernel[(N_frames,)](
                dyc.view(N_frames, H, W),
                Kr_3d, Ki_3d,
                tab_g["Wr_g_re"], tab_g["Wr_g_im"], tab_g["Wh_g_re"], tab_g["Wh_g_im"],
                dXr, dXi, Gr, Gi,
                C, C_k, T,
                H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
                H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                CONJ_K=True, SAVE_RAW=True, PREC=prec, num_warps=2,
            )

            dx = torch.empty((N_frames, H, W), device=x.device, dtype=x.dtype)
            ds_part = torch.empty((N_frames,), device=x.device, dtype=torch.float32)
            _irfft2_small_shortcut_kernel[(N_frames,)](
                dXr, dXi, dyc.view(N_frames, H, W), sc,
                tab_dx["IWh_re"], tab_dx["IWh_im"], tab_dx["IWr_re"], tab_dx["IWr_im"],
                dx, ds_part, xc.view(N_frames, H, W),
                C, T,
                FH=FH, FW_HALF=FW_half, H_out=H, W_out=W,
                FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
                COMPUTE_DS=True, PREC=prec, num_warps=2,
            )

            M = FH * FW_half
            dKr = torch.empty((BkCk, M), device=x.device, dtype=torch.float32)
            dKi = torch.empty((BkCk, M), device=x.device, dtype=torch.float32)
            BLOCK_M = 128
            _dk_hat_2d_small_kernel[(triton.cdiv(M, BLOCK_M), BkCk)](
                Xr.view(N_frames, M), Xi.view(N_frames, M),
                Gr.view(N_frames, M), Gi.view(N_frames, M),
                dKr, dKi, B, C, C_k, T, M,
                GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
                BLOCK_M=BLOCK_M, num_warps=4,
            )
            dk = _run_triton_irfft2_crop(
                dKr.view(Bk, C_k, FH, FW_half), dKi.view(Bk, C_k, FH, FW_half),
                FH, FW, 0, 0, KH, KW, k.dtype, prec,
            )
            ds = ds_part.view(B, C, T).sum(dim=(0, 2)).to(shortcut.dtype)
            return dx.view(B, C, T, H, W), dk, ds

        # cuFFT 2D backward path (reuses cached xs_ri / ks_ri when available -> skips 2/3 cuFFT rfft2 calls!)
        M = FH * FW_half
        tab_p = _get_temporal_dft_tables(1, 1, 2, 0, FH, FW, crop_h, crop_w, x.device)
        xs_ri = (
            cached_Xr.contiguous()
            if cached_Xr.numel() > 0
            else torch.view_as_real(torch.fft.rfft2(xc.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        )
        ks_ri = (
            cached_Kr.contiguous()
            if cached_Kr.numel() > 0
            else torch.view_as_real(torch.fft.rfft2(kc.float(), s=(FH, FW), dim=(2, 3))).contiguous()
        )
        dys_ri = torch.view_as_real(torch.fft.rfft2(dyc.float(), s=(FH, FW), dim=(3, 4))).contiguous()
        dxs_ri = torch.empty((B, C, T, FH, FW_half, 2), device=x.device, dtype=torch.float32)
        dks_ri = torch.empty((Bk, C_k, FH, FW_half, 2), device=x.device, dtype=torch.float32)
        BLOCK_M = 256
        grid = (triton.cdiv(M, BLOCK_M), B * C_k if film_batched else C_k)
        _cufft_cmul_2d_bwd_kernel[grid](
            xs_ri, ks_ri, dys_ri, tab_p["Ps_re"], tab_p["Ps_im"], dxs_ri, dks_ri,
            B, C, C_k, T, M,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched, BLOCK_M=BLOCK_M, num_warps=4,
        )
        dx_full = torch.fft.irfft2(torch.view_as_complex(dxs_ri), s=(FH, FW), dim=(3, 4))
        dk_full = torch.fft.irfft2(torch.view_as_complex(dks_ri), s=(FH, FW), dim=(2, 3))
        dx = _run_crop_cast_add_shortcut_frames(dx_full, dyc, sc, 0, 0, H, W, x.dtype)
        dk = _run_crop_cast_frames(dk_full, 0, 0, KH, KW, k.dtype)
        ds = (dyc.float() * xc.float()).sum(dim=(0, 2, 3, 4)).to(shortcut.dtype)
        return dx, dk, ds

    @_hyena_fftconv2d_v2_bwd_op.register_fake
    def _(x, k, shortcut, dy, cXr, cXi, cXnr, cXni, cKr, cKi, cKnr, cKni, crop_h, crop_w):
        return torch.empty_like(x), torch.empty_like(k), torch.empty_like(shortcut)

    def _fftconv2d_v2_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, k, shortcut, crop_h, crop_w, _save_cache = inputs
        _y, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = output
        ctx.save_for_backward(x, k, shortcut, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni)
        ctx.meta = (crop_h, crop_w)

    def _fftconv2d_v2_bwd(
        ctx: Any, dy: torch.Tensor,
        _a: Any, _b: Any, _c: Any, _d: Any, _e: Any, _f: Any, _g: Any, _h: Any,
    ):
        x, k, shortcut, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni = ctx.saved_tensors
        crop_h, crop_w = ctx.meta
        dx, dk, ds = _hyena_fftconv2d_v2_bwd_op(
            x, k, shortcut, dy, Xr, Xi, Xnr, Xni, Kr, Ki, Knr, Kni, crop_h, crop_w
        )
        return dx, dk, ds, None, None, None

    _hyena_fftconv2d_v2_fwd_op.register_autograd(_fftconv2d_v2_bwd, setup_context=_fftconv2d_v2_setup_ctx)

    def _hyena_fftconv2d_v1_fwd_op(
        x: torch.Tensor,
        k: torch.Tensor,
        shortcut: torch.Tensor,
        crop_h: int,
        crop_w: int,
        save_cache: bool = True,
    ) -> torch.Tensor:
        """Wrapper returning y from zero-spill 2-stage second_opt::hyena_fftconv2d_v2_fwd."""
        return _hyena_fftconv2d_v2_fwd_op(x, k, shortcut, crop_h, crop_w, save_cache)[0]

    # ---- Custom Op: Exact Zero-Transpose 1D-T Temporal Conv in BHL (T <= 32) ----

    @torch.library.custom_op("second_opt::hyena_conv1d_t_v1_fwd", mutates_args=())
    def _hyena_conv1d_t_v1_fwd_op(
        x: torch.Tensor,                # [B, C, T, H, W]
        k_t: torch.Tensor,              # [Bk, C_k, KT]
        shortcut_t: torch.Tensor,       # [C]
        causal: bool,
    ) -> torch.Tensor:
        B, C, T, H, W = x.shape
        Bk, C_k, KT = k_t.shape
        group_size = C // C_k
        S = H * W
        crop_t = 0 if causal else (T - 1)
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)
        T_pad = _next_pow2_min16(T)
        BLOCK_S = 128
        xc = x.contiguous()
        y = torch.empty_like(xc)
        grid = (triton.cdiv(S, BLOCK_S), B * C)
        _conv1d_t_bhl_fwd_kernel[grid](
            xc.view(B * C, T, S),
            k_t.contiguous(),
            shortcut_t.contiguous(),
            y.view(B * C, T, S),
            C, C_k, S,
            T=T, KT=KT, CROP_T=crop_t, T_PAD=T_pad,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
            BLOCK_S=BLOCK_S, PREC=prec, num_warps=4,
        )
        return y

    @_hyena_conv1d_t_v1_fwd_op.register_fake
    def _(x, k_t, shortcut_t, causal):
        return torch.empty_like(x)

    @torch.library.custom_op("second_opt::hyena_conv1d_t_v1_bwd", mutates_args=())
    def _hyena_conv1d_t_v1_bwd_op(
        x: torch.Tensor,
        k_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        dy: torch.Tensor,
        causal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T, H, W = x.shape
        Bk, C_k, KT = k_t.shape
        group_size = C // C_k
        S = H * W
        BC = B * C
        crop_t = 0 if causal else (T - 1)
        film_batched = (Bk > 1)
        prec = _dot_prec_for_dtype(x.dtype)
        T_pad = _next_pow2_min16(T)
        BLOCK_S = 128
        n_tiles = triton.cdiv(S, BLOCK_S)
        n_splits = 1 if BC >= 1024 else min(n_tiles, triton.cdiv(1024, max(BC, 1)))
        xc = x.contiguous()
        dyc = dy.contiguous()
        dx = torch.empty_like(xc)
        dM_part = torch.empty((n_splits, BC, T, T), device=x.device, dtype=torch.float32)
        _conv1d_t_bhl_bwd_kernel[(n_splits, BC)](
            xc.view(BC, T, S), dyc.view(BC, T, S),
            k_t.contiguous(), shortcut_t.contiguous(),
            dx.view(BC, T, S), dM_part,
            BC, C, C_k, S, n_splits,
            T=T, KT=KT, CROP_T=crop_t, T_PAD=T_pad,
            GROUP_SIZE=group_size, FILM_BATCHED=film_batched,
            BLOCK_S=BLOCK_S, PREC=prec, num_warps=4,
        )
        dM = (dM_part[0] if n_splits == 1 else dM_part.sum(dim=0)).view(B, C, T, T)
        ds_t = dM.diagonal(dim1=-2, dim2=-1).sum(dim=(0, 2)).to(shortcut_t.dtype)
        if group_size > 1:
            dM_k = dM.view(B, C_k, group_size, T, T).sum(dim=2)
        else:
            dM_k = dM
        if not film_batched:
            dM_k = dM_k.sum(dim=0, keepdim=True)
        proj = _get_conv1d_t_diag_proj(T, causal, x.device)  # [T*T, KT]
        dk_t = (dM_k.reshape(Bk * C_k, T * T) @ proj).view(Bk, C_k, KT).to(k_t.dtype)
        return dx, dk_t, ds_t

    @_hyena_conv1d_t_v1_bwd_op.register_fake
    def _(x, k_t, shortcut_t, dy, causal):
        return torch.empty_like(x), torch.empty_like(k_t), torch.empty_like(shortcut_t)

    def _conv1d_t_v1_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        x, k_t, shortcut_t, causal = inputs
        ctx.save_for_backward(x, k_t, shortcut_t)
        ctx.causal = causal

    def _conv1d_t_v1_bwd(ctx: Any, dy: torch.Tensor):
        x, k_t, shortcut_t = ctx.saved_tensors
        dx, dk_t, ds_t = _hyena_conv1d_t_v1_bwd_op(x, k_t, shortcut_t, dy, ctx.causal)
        return dx, dk_t, ds_t, None

    _hyena_conv1d_t_v1_fwd_op.register_autograd(_conv1d_t_v1_bwd, setup_context=_conv1d_t_v1_setup_ctx)

    # ---- Custom Op: Fused SIREN Positional Embedding (+ optional FiLM) ----

    @torch.library.custom_op("second_opt::hyena_siren_pos_fwd", mutates_args=())
    def _hyena_siren_pos_fwd_op(
        ct: torch.Tensor,
        ch: torch.Tensor,
        cw: torch.Tensor,
        w0: torch.Tensor,
        b0: torch.Tensor,
        omega_scale: torch.Tensor,
        gamma: torch.Tensor,
        beta: torch.Tensor,
        omega_const: float,
        has_film: bool,
    ) -> torch.Tensor:
        KT, KH, KW = ct.shape[0], ch.shape[0], cw.shape[0]
        G = KT * KH * KW
        Hk = w0.shape[0]
        B_out = gamma.shape[0] if has_film else 1
        out = torch.empty((B_out, G, Hk), device=w0.device, dtype=w0.dtype)
        BLOCK_G = 128
        BLOCK_H = triton.next_power_of_2(Hk)
        grid = (triton.cdiv(G, BLOCK_G), B_out)
        _siren_pos_embed_fwd_kernel[grid](
            ct.contiguous(), ch.contiguous(), cw.contiguous(),
            w0.contiguous(), b0.contiguous(), omega_scale.contiguous(),
            gamma.contiguous(), beta.contiguous(),
            out,
            float(omega_const),
            KT, KH, KW, G,
            Hk=Hk, BLOCK_G=BLOCK_G, BLOCK_H=BLOCK_H, HAS_FILM=has_film,
            num_warps=4,
        )
        return out

    @_hyena_siren_pos_fwd_op.register_fake
    def _(ct, ch, cw, w0, b0, omega_scale, gamma, beta, omega_const, has_film):
        G = ct.shape[0] * ch.shape[0] * cw.shape[0]
        B_out = gamma.shape[0] if has_film else 1
        return torch.empty((B_out, G, w0.shape[0]), device=w0.device, dtype=w0.dtype)

    @torch.library.custom_op("second_opt::hyena_siren_pos_bwd", mutates_args=())
    def _hyena_siren_pos_bwd_op(
        ct: torch.Tensor,
        ch: torch.Tensor,
        cw: torch.Tensor,
        w0: torch.Tensor,
        b0: torch.Tensor,
        omega_scale: torch.Tensor,
        gamma: torch.Tensor,
        dout: torch.Tensor,
        omega_const: float,
        has_film: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        KT, KH, KW = ct.shape[0], ch.shape[0], cw.shape[0]
        G = KT * KH * KW
        Hk = w0.shape[0]
        B_out = dout.shape[0]
        BLOCK_G = 256
        BLOCK_H = triton.next_power_of_2(Hk)
        n_g_progs = triton.cdiv(G, BLOCK_G)
        dw0_part = torch.empty((n_g_progs, Hk, 3), device=w0.device, dtype=torch.float32)
        db0_part = torch.empty((n_g_progs, Hk), device=w0.device, dtype=torch.float32)
        dsc_part = torch.empty((n_g_progs, Hk), device=w0.device, dtype=torch.float32)
        if has_film:
            dgam_part = torch.empty((B_out, n_g_progs, Hk), device=w0.device, dtype=torch.float32)
            dbet_part = torch.empty((B_out, n_g_progs, Hk), device=w0.device, dtype=torch.float32)
        else:
            dgam_part = torch.empty((1, 1, Hk), device=w0.device, dtype=torch.float32)
            dbet_part = torch.empty((1, 1, Hk), device=w0.device, dtype=torch.float32)

        _siren_pos_embed_bwd_kernel[(n_g_progs,)](
            ct.contiguous(), ch.contiguous(), cw.contiguous(),
            w0.contiguous(), b0.contiguous(), omega_scale.contiguous(),
            gamma.contiguous(), dout.contiguous(),
            dw0_part, db0_part, dsc_part, dgam_part, dbet_part,
            float(omega_const),
            B_out, KT, KH, KW, G, n_g_progs,
            Hk=Hk, BLOCK_G=BLOCK_G, BLOCK_H=BLOCK_H, HAS_FILM=has_film,
            num_warps=4,
        )
        dw0 = dw0_part.sum(dim=0).to(w0.dtype)
        db0 = db0_part.sum(dim=0).to(b0.dtype)
        dsc = dsc_part.sum(dim=0).to(omega_scale.dtype)
        if has_film:
            dgam = dgam_part.sum(dim=1).to(gamma.dtype)
            dbet = dbet_part.sum(dim=1).to(gamma.dtype)
        else:
            dgam = torch.zeros_like(gamma)
            dbet = torch.zeros_like(gamma)
        return dw0, db0, dsc, dgam, dbet

    @_hyena_siren_pos_bwd_op.register_fake
    def _(ct, ch, cw, w0, b0, omega_scale, gamma, dout, omega_const, has_film):
        return (
            torch.empty_like(w0),
            torch.empty_like(b0),
            torch.empty_like(omega_scale),
            torch.empty_like(gamma),
            torch.empty_like(gamma),
        )

    def _siren_pos_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        ct, ch, cw, w0, b0, omega_scale, gamma, _beta, omega_const, has_film = inputs
        ctx.save_for_backward(ct, ch, cw, w0, b0, omega_scale, gamma)
        ctx.meta = (omega_const, has_film)

    def _siren_pos_bwd(ctx: Any, dout: torch.Tensor):
        ct, ch, cw, w0, b0, omega_scale, gamma = ctx.saved_tensors
        omega_const, has_film = ctx.meta
        dw0, db0, dsc, dgam, dbet = _hyena_siren_pos_bwd_op(
            ct, ch, cw, w0, b0, omega_scale, gamma, dout, omega_const, has_film
        )
        return (
            None, None, None,
            dw0, db0, dsc,
            dgam if has_film else None,
            dbet if has_film else None,
            None, None,
        )

    _hyena_siren_pos_fwd_op.register_autograd(_siren_pos_bwd, setup_context=_siren_pos_setup_ctx)

    # ---- Custom Op: Fused Factorized Gaussian Mask + BLH->BHL Transpose ----

    @torch.library.custom_op("second_opt::hyena_gauss_mask_bhl_fwd", mutates_args=())
    def _hyena_gauss_mask_bhl_fwd_op(
        kern_blh: torch.Tensor,
        wt: torch.Tensor,
        wh: torch.Tensor,
        ww: torch.Tensor,
    ) -> torch.Tensor:
        Bk, KT, KH, KW, C = kern_blh.shape
        out_bhl = torch.empty((Bk, C, KT, KH, KW), device=kern_blh.device, dtype=kern_blh.dtype)
        BLOCK_W, BLOCK_C = (64, 32) if KW > 32 else (32, 64)
        grid = (triton.cdiv(KW, BLOCK_W), triton.cdiv(C, BLOCK_C), Bk * KT * KH)
        _gauss_mask_blh_to_bhl_fwd_kernel[grid](
            kern_blh.contiguous(), wt.contiguous(), wh.contiguous(), ww.contiguous(),
            out_bhl,
            Bk, KT, KH, KW, C,
            BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return out_bhl

    @_hyena_gauss_mask_bhl_fwd_op.register_fake
    def _(kern_blh, wt, wh, ww):
        Bk, KT, KH, KW, C = kern_blh.shape
        return torch.empty((Bk, C, KT, KH, KW), device=kern_blh.device, dtype=kern_blh.dtype)

    @torch.library.custom_op("second_opt::hyena_gauss_mask_bhl_bwd", mutates_args=())
    def _hyena_gauss_mask_bhl_bwd_op(
        kern_blh: torch.Tensor,
        wt: torch.Tensor,
        wh: torch.Tensor,
        ww: torch.Tensor,
        dout_bhl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        Bk, KT, KH, KW, C = kern_blh.shape
        dkern_blh = torch.empty_like(kern_blh)
        BLOCK_W, BLOCK_C = (64, 32) if KW > 32 else (32, 64)
        n_w = triton.cdiv(KW, BLOCK_W)
        dwt_part = torch.empty((Bk * KT * n_w, C), device=wt.device, dtype=torch.float32)
        dwh_part = torch.empty((Bk * KT * n_w, KH, C), device=wh.device, dtype=torch.float32)
        dww_part = torch.empty((Bk * KT, KW, C), device=ww.device, dtype=torch.float32)
        grid = (n_w, triton.cdiv(C, BLOCK_C), Bk * KT)
        _gauss_mask_blh_to_bhl_bwd_kernel[grid](
            kern_blh.contiguous(), wt.contiguous(), wh.contiguous(), ww.contiguous(),
            dout_bhl.contiguous(),
            dkern_blh, dwt_part, dwh_part, dww_part,
            Bk, KT, KH, KW, C, n_w,
            BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dwt = dwt_part.view(Bk, KT, n_w, C).sum(dim=(0, 2)).to(wt.dtype)
        dwh = dwh_part.sum(dim=0).to(wh.dtype)
        dww = dww_part.sum(dim=0).to(ww.dtype)
        return dkern_blh, dwt, dwh, dww

    @_hyena_gauss_mask_bhl_bwd_op.register_fake
    def _(kern_blh, wt, wh, ww, dout_bhl):
        return torch.empty_like(kern_blh), torch.empty_like(wt), torch.empty_like(wh), torch.empty_like(ww)

    def _gauss_mask_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        kern_blh, wt, wh, ww = inputs
        ctx.save_for_backward(kern_blh, wt, wh, ww)

    def _gauss_mask_bwd(ctx: Any, dout_bhl: torch.Tensor):
        kern_blh, wt, wh, ww = ctx.saved_tensors
        return _hyena_gauss_mask_bhl_bwd_op(kern_blh, wt, wh, ww, dout_bhl)

    _hyena_gauss_mask_bhl_fwd_op.register_autograd(_gauss_mask_bwd, setup_context=_gauss_mask_setup_ctx)

    # ---- Custom Op: Fused Depthwise 3D Conv3x3x3 on (q, k, v) BLH -> (q, k, v) BLH ----

    @torch.library.custom_op("second_opt::hyena_dwconv3d_qkv_blh_fwd", mutates_args=())
    def _hyena_dwconv3d_qkv_fwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        t_shift = 2 if causal_temporal else 1
        w_3_27_c = weight.contiguous().view(3, C, 27).transpose(1, 2).contiguous()
        BLOCK_W, BLOCK_C = 32, 64
        grid = (triton.cdiv(W, BLOCK_W), triton.cdiv(C, BLOCK_C), B * T * H)
        outs = []
        for idx, x_in in enumerate((q_blh, k_blh, v_blh)):
            y_blh = torch.empty_like(x_in)
            _dwconv3d_single_blh_conv_kernel[grid](
                x_in.contiguous(), w_3_27_c[idx], y_blh,
                T, H, W, C, T_SHIFT=t_shift, SIGN=1, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            outs.append(y_blh)
        return outs[0], outs[1], outs[2]

    @_hyena_dwconv3d_qkv_fwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight, causal_temporal):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(v_blh)

    @torch.library.custom_op("second_opt::hyena_dwconv3d_qkv_blh_bwd", mutates_args=())
    def _hyena_dwconv3d_qkv_bwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
        dq_blh: torch.Tensor,
        dk_blh: torch.Tensor,
        dv_blh: torch.Tensor,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        t_shift = 2 if causal_temporal else 1
        w_3_27_c = weight.contiguous().view(3, C, 27).transpose(1, 2).contiguous()
        BLOCK_W, BLOCK_C = 32, 64
        grid_x = (triton.cdiv(W, BLOCK_W), triton.cdiv(C, BLOCK_C), B * T * H)
        grid_w = (triton.cdiv(C, BLOCK_C), B * T, 9)
        dxs = []
        dws = []
        for idx, (x_in, dy_in) in enumerate(((q_blh, dq_blh), (k_blh, dk_blh), (v_blh, dv_blh))):
            xc = x_in.contiguous()
            dyc = dy_in.contiguous()
            dx_blh = torch.empty_like(xc)
            _dwconv3d_single_blh_conv_kernel[grid_x](
                dyc, w_3_27_c[idx], dx_blh,
                T, H, W, C, T_SHIFT=t_shift, SIGN=-1, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dw_part = torch.empty((B * T, C, 27), device=weight.device, dtype=torch.float32)
            _dwconv3d_single_blh_bwd_w_kernel[grid_w](
                xc, dyc, dw_part,
                T, H, W, C, T_SHIFT=t_shift, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dxs.append(dx_blh)
            dws.append(dw_part.sum(dim=0))
        dw = torch.cat(dws, dim=0).view_as(weight).to(weight.dtype)
        return dxs[0], dxs[1], dxs[2], dw

    @_hyena_dwconv3d_qkv_bwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal):
        return (
            torch.empty_like(q_blh),
            torch.empty_like(k_blh),
            torch.empty_like(v_blh),
            torch.empty_like(weight),
        )

    def _dwconv3d_qkv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        q_blh, k_blh, v_blh, weight, causal_temporal = inputs
        ctx.save_for_backward(q_blh, k_blh, v_blh, weight)
        ctx.causal_temporal = causal_temporal

    def _dwconv3d_qkv_bwd(ctx: Any, dq_blh: torch.Tensor, dk_blh: torch.Tensor, dv_blh: torch.Tensor):
        q_blh, k_blh, v_blh, weight = ctx.saved_tensors
        dq, dk, dv, dw = _hyena_dwconv3d_qkv_bwd_op(
            q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, ctx.causal_temporal
        )
        return dq, dk, dv, dw, None

    _hyena_dwconv3d_qkv_fwd_op.register_autograd(_dwconv3d_qkv_bwd, setup_context=_dwconv3d_qkv_setup_ctx)

    # ---- Gen 7 Stateless Hyena Wave-3 Kernels: 3-Stream Sliding DWConv2D (v3) ----

    @triton.jit
    def _dw2d_qkv_3stream_conv_kernel(
        q_ptr, k_ptr, v_ptr,            # [B * T, H, W, C] contiguous
        w_ptr,                          # [3, 9, C] contiguous
        oq_ptr, ok_ptr, ov_ptr,         # [B * T, H, W, C]
        BT, H, W, C, n_w,
        SIGN: tl.constexpr,             # +1 for fwd, -1 for adjoint dx
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch 3-stream (Q/K/V) sliding-window `3x3` dwconv2d (`SIGN=+1` fwd / `SIGN=-1` dx)."""
        pid_cw = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64)
        pid_sbt = tl.program_id(2).to(tl.int64)
        nw64 = tl.full((), n_w, tl.int64)
        pid_w = pid_cw % nw64
        pid_c = pid_cw // nw64
        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64

        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        y_ptr = tl.where(s == 0, oq_ptr, tl.where(s == 1, ok_ptr, ov_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        wb = s * (9 * C64)
        if SIGN == 1:
            w00 = tl.load(w_ptr + wb + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 6 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 7 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 8 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        else:
            w00 = tl.load(w_ptr + wb + 8 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 7 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 6 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 5 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 3 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W).to(tl.int64)
        wm = w_offs < W64
        iw_m1 = w_offs - 1
        iw_p1 = w_offs + 1
        m_m1 = ((iw_m1 >= 0) & (iw_m1 < W64))[:, None] & cm[None, :]
        m_0 = wm[:, None] & cm[None, :]
        m_p1 = ((iw_p1 >= 0) & (iw_p1 < W64))[:, None] & cm[None, :]
        off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
        off_0 = w_offs[:, None] * C64 + c_offs[None, :]
        off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

        h0 = pid_h * BLOCK_H
        h_end = tl.minimum(h0 + BLOCK_H, H64)
        bt_base = bt * H64 * WC64

        if h0 > 0:
            rb = bt_base + (h0 - 1) * WC64
            xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
            acc_cur = xm1 * w00[None, :] + x0 * w01[None, :] + xp1 * w02[None, :]
        else:
            acc_cur = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        for dr in range(0, BLOCK_H):
            r = h0 + dr
            if r < h_end:
                rb = bt_base + r * WC64
                xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
                x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
                xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
                if dr > 0:
                    y_prev = acc_prev + xm1 * w20[None, :] + x0 * w21[None, :] + xp1 * w22[None, :]
                    tl.store(y_ptr + bt_base + (r - 1) * WC64 + off_0, y_prev, mask=m_0)
                acc_prev = acc_cur + xm1 * w10[None, :] + x0 * w11[None, :] + xp1 * w12[None, :]
                acc_cur = xm1 * w00[None, :] + x0 * w01[None, :] + xp1 * w02[None, :]

        if h_end > h0:
            if h_end < H64:
                rb = bt_base + h_end * WC64
                xm1 = tl.load(x_ptr + rb + off_m1, mask=m_m1, other=0.0).to(tl.float32)
                x0 = tl.load(x_ptr + rb + off_0, mask=m_0, other=0.0).to(tl.float32)
                xp1 = tl.load(x_ptr + rb + off_p1, mask=m_p1, other=0.0).to(tl.float32)
                acc_prev = acc_prev + xm1 * w20[None, :] + x0 * w21[None, :] + xp1 * w22[None, :]
            tl.store(y_ptr + bt_base + (h_end - 1) * WC64 + off_0, acc_prev, mask=m_0)

    @triton.jit
    def _dw2d_qkv_3stream_dw_nobarrier_kernel(
        q_ptr, k_ptr, v_ptr,            # [B * T, H, W, C] contiguous
        dq_ptr, dk_ptr, dv_ptr,         # [B * T, H, W, C] contiguous
        dw_part_ptr,                    # [3, B * T, 9, C] FP32
        BT, H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-launch 3-stream zero-barrier `dw` kernel (zero `tl.sum` inside H/W loops)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_kh = tl.program_id(1).to(tl.int64)
        pid_sbt = tl.program_id(2).to(tl.int64)
        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        dy_ptr = tl.where(s == 0, dq_ptr, tl.where(s == 1, dk_ptr, dv_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        bt_base = bt * H64 * WC64

        acc0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        dh = pid_kh - 1
        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        for w0 in range(0, W, BLOCK_W):
            w_offs = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
            wm = w_offs < W64
            iw_m1 = w_offs - 1
            iw_p1 = w_offs + 1
            m_m1 = ((iw_m1 >= 0) & (iw_m1 < W64))[:, None] & cm[None, :]
            m_0 = wm[:, None] & cm[None, :]
            m_p1 = ((iw_p1 >= 0) & (iw_p1 < W64))[:, None] & cm[None, :]
            off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
            off_0 = w_offs[:, None] * C64 + c_offs[None, :]
            off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

            for r in range(r_start, r_end):
                rb_dy = bt_base + r * WC64
                rb_x = bt_base + (r + dh) * WC64
                dy0 = tl.load(dy_ptr + rb_dy + off_0, mask=m_0, other=0.0).to(tl.float32)
                xm1 = tl.load(x_ptr + rb_x + off_m1, mask=m_m1, other=0.0).to(tl.float32)
                x0 = tl.load(x_ptr + rb_x + off_0, mask=m_0, other=0.0).to(tl.float32)
                xp1 = tl.load(x_ptr + rb_x + off_p1, mask=m_p1, other=0.0).to(tl.float32)
                acc0 += xm1 * dy0
                acc1 += x0 * dy0
                acc2 += xp1 * dy0

        dw_base = (s * BT64 + bt) * (9 * C64) + (pid_kh * 3) * C64
        tl.store(dw_part_ptr + dw_base + 0 * C64 + c_offs, tl.sum(acc0, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 1 * C64 + c_offs, tl.sum(acc1, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 2 * C64 + c_offs, tl.sum(acc2, axis=0), mask=cm)

    # ---- Custom Ops: Fast Spatial 1x3x3 & Temporal 3x1x1 DWConv on (q, k, v) BLH ----

    @torch.library.custom_op("second_opt::hyena_dwconv2d_qkv_blh_fwd", mutates_args=())
    def _hyena_dwconv2d_qkv_fwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        w_3_9_c = weight.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
        if _HYENA_WAVE3_ENABLED:
            BT = B * T
            qc, kc, vc = q_blh.contiguous(), k_blh.contiguous(), v_blh.contiguous()
            oq = torch.empty_like(qc)
            ok = torch.empty_like(kc)
            ov = torch.empty_like(vc)
            BLOCK_H = 16
            BLOCK_W = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
            BLOCK_C = 64
            n_w = triton.cdiv(W, BLOCK_W)
            grid = (triton.cdiv(C, BLOCK_C) * n_w, triton.cdiv(H, BLOCK_H), 3 * BT)
            _dw2d_qkv_3stream_conv_kernel[grid](
                qc, kc, vc, w_3_9_c, oq, ok, ov,
                BT, H, W, C, n_w, SIGN=1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=2,
            )
            return oq, ok, ov

        BLOCK_W, BLOCK_C = 32, 64
        grid = (triton.cdiv(W, BLOCK_W), triton.cdiv(C, BLOCK_C), B * T * H)
        outs = []
        for idx, x_in in enumerate((q_blh, k_blh, v_blh)):
            y_blh = torch.empty_like(x_in)
            _dwconv2d_single_blh_conv_kernel[grid](
                x_in.contiguous(), w_3_9_c[idx], y_blh,
                T, H, W, C, SIGN=1, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            outs.append(y_blh)
        return outs[0], outs[1], outs[2]

    @_hyena_dwconv2d_qkv_fwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(v_blh)

    @torch.library.custom_op("second_opt::hyena_dwconv2d_qkv_blh_bwd", mutates_args=())
    def _hyena_dwconv2d_qkv_bwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
        dq_blh: torch.Tensor,
        dk_blh: torch.Tensor,
        dv_blh: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        w_3_9_c = weight.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
        if _HYENA_WAVE3_ENABLED:
            BT = B * T
            qc, kc, vc = q_blh.contiguous(), k_blh.contiguous(), v_blh.contiguous()
            dqc, dkc, dvc = dq_blh.contiguous(), dk_blh.contiguous(), dv_blh.contiguous()
            dxq = torch.empty_like(qc)
            dxk = torch.empty_like(kc)
            dxv = torch.empty_like(vc)
            BLOCK_H = 16
            BLOCK_W = 32 if W >= 16 else max(16, triton.next_power_of_2(max(W, 1)))
            BLOCK_C_DX = 64
            n_w = triton.cdiv(W, BLOCK_W)
            grid_dx = (triton.cdiv(C, BLOCK_C_DX) * n_w, triton.cdiv(H, BLOCK_H), 3 * BT)
            _dw2d_qkv_3stream_conv_kernel[grid_dx](
                dqc, dkc, dvc, w_3_9_c, dxq, dxk, dxv,
                BT, H, W, C, n_w, SIGN=-1, BLOCK_H=BLOCK_H, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C_DX, num_warps=2,
            )
            BLOCK_C_DW = 128 if C >= 128 else 64
            nw_dw = 4 if BLOCK_C_DW >= 128 else 2
            dw_part = torch.empty((3, BT, 9, C), device=weight.device, dtype=torch.float32)
            _dw2d_qkv_3stream_dw_nobarrier_kernel[(triton.cdiv(C, BLOCK_C_DW), 3, 3 * BT)](
                qc, kc, vc, dqc, dkc, dvc, dw_part,
                BT, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C_DW, num_warps=nw_dw,
            )
            dw = dw_part.sum(dim=1).transpose(1, 2).contiguous().view_as(weight).to(dtype=weight.dtype)
            return dxq, dxk, dxv, dw

        BLOCK_W, BLOCK_C = 32, 64
        grid_x = (triton.cdiv(W, BLOCK_W), triton.cdiv(C, BLOCK_C), B * T * H)
        grid_w = (triton.cdiv(C, BLOCK_C), B * T, 3)
        dxs = []
        dws = []
        for idx, (x_in, dy_in) in enumerate(((q_blh, dq_blh), (k_blh, dk_blh), (v_blh, dv_blh))):
            xc = x_in.contiguous()
            dyc = dy_in.contiguous()
            dx_blh = torch.empty_like(xc)
            _dwconv2d_single_blh_conv_kernel[grid_x](
                dyc, w_3_9_c[idx], dx_blh,
                T, H, W, C, SIGN=-1, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dw_part = torch.empty((B * T, C, 9), device=weight.device, dtype=torch.float32)
            _dwconv2d_single_blh_bwd_w_kernel[grid_w](
                xc, dyc, dw_part,
                T, H, W, C, BLOCK_W=BLOCK_W, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dxs.append(dx_blh)
            dws.append(dw_part.sum(dim=0))
        dw = torch.cat(dws, dim=0).view_as(weight).to(weight.dtype)
        return dxs[0], dxs[1], dxs[2], dw

    @_hyena_dwconv2d_qkv_bwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(v_blh), torch.empty_like(weight)

    def _dwconv2d_qkv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        q_blh, k_blh, v_blh, weight = inputs
        ctx.save_for_backward(q_blh, k_blh, v_blh, weight)

    def _dwconv2d_qkv_bwd(ctx: Any, dq_blh: torch.Tensor, dk_blh: torch.Tensor, dv_blh: torch.Tensor):
        q_blh, k_blh, v_blh, weight = ctx.saved_tensors
        return _hyena_dwconv2d_qkv_bwd_op(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh)

    _hyena_dwconv2d_qkv_fwd_op.register_autograd(_dwconv2d_qkv_bwd, setup_context=_dwconv2d_qkv_setup_ctx)

    @torch.library.custom_op("second_opt::hyena_dwconv1d_t_qkv_blh_fwd", mutates_args=())
    def _hyena_dwconv1d_t_qkv_fwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        S = H * W
        t_shift = 2 if causal_temporal else 1
        w_3_3_c = weight.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
        BLOCK_S, BLOCK_C = 64, 64
        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B * T)
        outs = []
        for idx, x_in in enumerate((q_blh, k_blh, v_blh)):
            y_blh = torch.empty_like(x_in)
            _dwconv1d_t_single_blh_conv_kernel[grid](
                x_in.contiguous().view(B, T, S, C), w_3_3_c[idx], y_blh.view(B, T, S, C),
                T, S, C, T_SHIFT=t_shift, SIGN=1, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
            )
            outs.append(y_blh)
        return outs[0], outs[1], outs[2]

    @_hyena_dwconv1d_t_qkv_fwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight, causal_temporal):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(v_blh)

    @torch.library.custom_op("second_opt::hyena_dwconv1d_t_qkv_blh_bwd", mutates_args=())
    def _hyena_dwconv1d_t_qkv_bwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        v_blh: torch.Tensor,
        weight: torch.Tensor,
        dq_blh: torch.Tensor,
        dk_blh: torch.Tensor,
        dv_blh: torch.Tensor,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        S = H * W
        t_shift = 2 if causal_temporal else 1
        w_3_3_c = weight.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
        BLOCK_S, BLOCK_C = 64, 64
        grid_x = (triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B * T)
        grid_w = (triton.cdiv(C, BLOCK_C), B * T, 3)
        dxs = []
        dws = []
        for idx, (x_in, dy_in) in enumerate(((q_blh, dq_blh), (k_blh, dk_blh), (v_blh, dv_blh))):
            xc = x_in.contiguous()
            dyc = dy_in.contiguous()
            dx_blh = torch.empty_like(xc)
            _dwconv1d_t_single_blh_conv_kernel[grid_x](
                dyc.view(B, T, S, C), w_3_3_c[idx], dx_blh.view(B, T, S, C),
                T, S, C, T_SHIFT=t_shift, SIGN=-1, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dw_part = torch.empty((B * T, C, 3), device=weight.device, dtype=torch.float32)
            _dwconv1d_t_single_blh_bwd_w_kernel[grid_w](
                xc.view(B, T, S, C), dyc.view(B, T, S, C), dw_part,
                T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
            )
            dxs.append(dx_blh)
            dws.append(dw_part.sum(dim=0))
        dw = torch.cat(dws, dim=0).view_as(weight).to(weight.dtype)
        return dxs[0], dxs[1], dxs[2], dw

    @_hyena_dwconv1d_t_qkv_bwd_op.register_fake
    def _(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(v_blh), torch.empty_like(weight)

    def _dwconv1d_t_qkv_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
        q_blh, k_blh, v_blh, weight, causal_temporal = inputs
        ctx.save_for_backward(q_blh, k_blh, v_blh, weight)
        ctx.causal_temporal = causal_temporal

    def _dwconv1d_t_qkv_bwd(ctx: Any, dq_blh: torch.Tensor, dk_blh: torch.Tensor, dv_blh: torch.Tensor):
        q_blh, k_blh, v_blh, weight = ctx.saved_tensors
        dq, dk, dv, dw = _hyena_dwconv1d_t_qkv_bwd_op(
            q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, ctx.causal_temporal
        )
        return dq, dk, dv, dw, None

    _hyena_dwconv1d_t_qkv_fwd_op.register_autograd(_dwconv1d_t_qkv_bwd, setup_context=_dwconv1d_t_qkv_setup_ctx)

    # ---- Custom Op: Fused BLH -> BHL Inner Gate + L2Norm + RMSNorm (Exact 2-Pass Bwd) ----

    @torch.library.custom_op("second_opt::hyena_inner_gate_blh_v2_fwd", mutates_args=())
    def _hyena_inner_gate_fwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        N = T * H * W
        q_3d = q_blh.contiguous().view(B, N, C)
        k_3d = k_blh.contiguous().view(B, N, C)
        z = torch.empty((B, C, N), device=q_blh.device, dtype=q_blh.dtype)
        inv_ql2 = torch.empty((B, N), device=q_blh.device, dtype=torch.float32)
        rstd = torch.empty((B, N), device=q_blh.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_N), B)
        _blh_to_bhl_inner_gate_norm_fwd_kernel[grid](
            q_3d, k_3d, w.contiguous(), z, inv_ql2, rstd,
            C, N, eps=eps, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return z.view(B, C, T, H, W), inv_ql2, rstd

    @_hyena_inner_gate_fwd_op.register_fake
    def _(q_blh, k_blh, w, eps):
        B, T, H, W, C = q_blh.shape
        N = T * H * W
        return (
            torch.empty((B, C, T, H, W), device=q_blh.device, dtype=q_blh.dtype),
            torch.empty((B, N), device=q_blh.device, dtype=torch.float32),
            torch.empty((B, N), device=q_blh.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::hyena_inner_gate_blh_v2_bwd", mutates_args=())
    def _hyena_inner_gate_bwd_op(
        q_blh: torch.Tensor,
        k_blh: torch.Tensor,
        w: torch.Tensor,
        dz_bhl: torch.Tensor,
        inv_ql2: torch.Tensor,
        rstd: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = q_blh.shape
        N = T * H * W
        q_3d = q_blh.contiguous().view(B, N, C)
        k_3d = k_blh.contiguous().view(B, N, C)
        dz_3d = dz_bhl.contiguous().view(B, C, N)
        dq = torch.empty_like(q_3d)
        dk = torch.empty_like(k_3d)
        BLOCK_N = 64
        BLOCK_C = 64
        n_n_progs = triton.cdiv(N, BLOCK_N)
        dw_part = torch.empty((B * n_n_progs, C), device=q_blh.device, dtype=torch.float32)
        _blh_to_bhl_inner_gate_norm_bwd_kernel[(n_n_progs, B)](
            q_3d, k_3d, w.contiguous(), dz_3d, inv_ql2, rstd,
            dq, dk, dw_part,
            B, C, N, n_n_progs, eps=eps, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        dw = dw_part.sum(dim=0).to(w.dtype)
        return dq.view(B, T, H, W, C), dk.view(B, T, H, W, C), dw

    @_hyena_inner_gate_bwd_op.register_fake
    def _(q_blh, k_blh, w, dz_bhl, inv_ql2, rstd, eps):
        return torch.empty_like(q_blh), torch.empty_like(k_blh), torch.empty_like(w)

    def _inner_gate_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        q_blh, k_blh, w, eps = inputs
        _z, inv_ql2, rstd = output
        ctx.save_for_backward(q_blh, k_blh, w, inv_ql2, rstd)
        ctx.eps = float(eps)

    def _inner_gate_bwd(ctx: Any, dz_bhl: torch.Tensor, _dinv: Any, _drstd: Any):
        q_blh, k_blh, w, inv_ql2, rstd = ctx.saved_tensors
        dq, dk, dw = _hyena_inner_gate_bwd_op(q_blh, k_blh, w, dz_bhl, inv_ql2, rstd, ctx.eps)
        return dq, dk, dw, None

    _hyena_inner_gate_fwd_op.register_autograd(_inner_gate_bwd, setup_context=_inner_gate_setup_ctx)

    # ---- Custom Op: Fused BHL(h, optional z) + BLH(v) -> BLH Outer Gate + RMSNorm ----

    @torch.library.custom_op("second_opt::hyena_outer_gate_vblh_v2_fwd", mutates_args=())
    def _hyena_outer_gate_fwd_op(
        h: torch.Tensor,
        z: torch.Tensor,
        v_blh: torch.Tensor,
        shortcut: torch.Tensor,
        out_w: torch.Tensor,
        eps: float,
        use_shortcut: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, T, H, W = h.shape
        N = T * H * W
        y_blh = torch.empty((B, N, C), device=h.device, dtype=h.dtype)
        rstd = torch.empty((B, N), device=h.device, dtype=torch.float32)
        BLOCK_N = 64
        BLOCK_C = 64
        grid = (triton.cdiv(N, BLOCK_N), B)
        _bhl_outer_gate_norm_to_blh_fwd_kernel[grid](
            h.contiguous().view(B, C, N),
            z.contiguous().view(B, C, N) if use_shortcut else h.contiguous().view(B, C, N),
            v_blh.contiguous().view(B, N, C),
            shortcut.contiguous(),
            out_w.contiguous(),
            y_blh, rstd,
            C, N, eps=eps, USE_SHORTCUT=use_shortcut, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return y_blh.view(B, T, H, W, C), rstd

    @_hyena_outer_gate_fwd_op.register_fake
    def _(h, z, v_blh, shortcut, out_w, eps, use_shortcut):
        B, C, T, H, W = h.shape
        return (
            torch.empty((B, T, H, W, C), device=h.device, dtype=h.dtype),
            torch.empty((B, T * H * W), device=h.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::hyena_outer_gate_vblh_v2_bwd", mutates_args=())
    def _hyena_outer_gate_bwd_op(
        h: torch.Tensor,
        z: torch.Tensor,
        v_blh: torch.Tensor,
        shortcut: torch.Tensor,
        out_w: torch.Tensor,
        dy_blh: torch.Tensor,
        rstd: torch.Tensor,
        use_shortcut: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, C, T, H, W = h.shape
        N = T * H * W
        dh = torch.empty((B, C, N), device=h.device, dtype=h.dtype)
        dz_sc = torch.empty((B, C, N), device=h.device, dtype=z.dtype) if use_shortcut else h.new_empty(0)
        dv_blh = torch.empty((B, N, C), device=v_blh.device, dtype=v_blh.dtype)
        BLOCK_N = 64
        BLOCK_C = 64
        n_n_progs = triton.cdiv(N, BLOCK_N)
        ds_part = torch.empty((B * n_n_progs, C), device=h.device, dtype=torch.float32) if use_shortcut else h.new_empty(0)
        dow_part = torch.empty((B * n_n_progs, C), device=h.device, dtype=torch.float32)
        _bhl_outer_gate_norm_to_blh_bwd_kernel[(n_n_progs, B)](
            h.contiguous().view(B, C, N),
            z.contiguous().view(B, C, N) if use_shortcut else h.contiguous().view(B, C, N),
            v_blh.contiguous().view(B, N, C),
            shortcut.contiguous(),
            out_w.contiguous(),
            dy_blh.contiguous().view(B, N, C),
            rstd,
            dh, dz_sc if use_shortcut else dh, dv_blh, ds_part if use_shortcut else dow_part, dow_part,
            C, N, n_n_progs, USE_SHORTCUT=use_shortcut, BLOCK_N=BLOCK_N, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return (
            dh.view(B, C, T, H, W),
            dz_sc.view(B, C, T, H, W) if use_shortcut else dz_sc,
            dv_blh.view(B, T, H, W, C),
            ds_part.sum(dim=0).to(shortcut.dtype) if use_shortcut else torch.zeros_like(shortcut),
            dow_part.sum(dim=0).to(out_w.dtype),
        )

    @_hyena_outer_gate_bwd_op.register_fake
    def _(h, z, v_blh, shortcut, out_w, dy_blh, rstd, use_shortcut):
        return (
            torch.empty_like(h),
            torch.empty_like(z) if use_shortcut else h.new_empty(0),
            torch.empty_like(v_blh),
            torch.empty_like(shortcut),
            torch.empty_like(out_w),
        )

    def _outer_gate_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        h, z, v_blh, shortcut, out_w, _eps, use_shortcut = inputs
        _y, rstd = output
        ctx.save_for_backward(h, z if use_shortcut else h.new_empty(0), v_blh, shortcut, out_w, rstd)
        ctx.use_shortcut = bool(use_shortcut)

    def _outer_gate_bwd(ctx: Any, dy_blh: torch.Tensor, _drstd: Any):
        h, z, v_blh, shortcut, out_w, rstd = ctx.saved_tensors
        dh, dz_sc, dv_blh, ds, dow = _hyena_outer_gate_bwd_op(
            h, z, v_blh, shortcut, out_w, dy_blh, rstd, ctx.use_shortcut
        )
        return (
            dh,
            dz_sc if ctx.use_shortcut else None,
            dv_blh,
            ds if ctx.use_shortcut else None,
            dow,
            None,
            None,
        )

    _hyena_outer_gate_fwd_op.register_autograd(_outer_gate_bwd, setup_context=_outer_gate_setup_ctx)

    # =========================================================================
    # S7: Fused 3-Tap `dwconv1d_t(Q, K) + inner_gate` (`short_conv_mode="separable"`)
    # =========================================================================

    @triton.jit
    def _hyena_fused_dw1d_qk_gate_fwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C] contiguous
        w_t_ptr,                        # [3, 3, C] contiguous (0..2=wq, 3..5=wk)
        in_norm_w_ptr,                  # [C]
        z_bhl_ptr,                      # [B, C, T*S] contiguous
        inv_ql2_ptr, rstd_ptr,          # [B, T, S] FP32
        T, S, C,
        T_SHIFT: tl.constexpr,          # 1 for bidir, 2 for causal
        eps: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic 1-launch fused `dwconv1d_t(Q, K) + inner_gate + BLH->BHL` (zero q/k HBM!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = T64 * S64
        SC64 = S64 * C64
        C_f32 = tl.full((), C, tl.float32)

        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        s_mask = s_offs < S64
        s_c_off = s_offs[:, None] * C64
        bhl_base = b * (C64 * N64)
        ts_offs = t * S64 + s_offs

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        ok0 = (t0 >= 0) & (t0 < T64)
        ok1 = (t1 >= 0) & (t1 < T64)
        ok2 = (t2 >= 0) & (t2 < T64)
        r0 = (b * T64 + tl.maximum(tl.minimum(t0, T64 - 1), 0)) * SC64
        r1 = (b * T64 + tl.maximum(tl.minimum(t1, T64 - 1), 0)) * SC64
        r2 = (b * T64 + tl.maximum(tl.minimum(t2, T64 - 1), 0)) * SC64

        # Pass 1: accumulate q_sq & qk_sq in registers AND stage u_raw into L2-hot z_bhl
        q_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
        qk_sq = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m = s_mask[:, None] & c_mask[None, :]
            sc = s_c_off + c_offs[None, :]

            q = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            k = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            if ok0:
                wq0 = tl.load(w_t_ptr + 0 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk0 = tl.load(w_t_ptr + 3 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wq0[None, :]
                k += tl.load(ks_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wk0[None, :]
            if ok1:
                wq1 = tl.load(w_t_ptr + 1 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk1 = tl.load(w_t_ptr + 4 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wq1[None, :]
                k += tl.load(ks_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wk1[None, :]
            if ok2:
                wq2 = tl.load(w_t_ptr + 2 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk2 = tl.load(w_t_ptr + 5 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wq2[None, :]
                k += tl.load(ks_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wk2[None, :]

            u = q * (k * tl.sigmoid(k))
            q_sq += tl.sum(tl.where(m, q * q, 0.0), axis=1)
            qk_sq += tl.sum(tl.where(m, u * u, 0.0), axis=1)
            tl.store(
                z_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :],
                tl.trans(u),
                mask=c_mask[:, None] & s_mask[None, :],
            )

        inv_ql2 = 1.0 / tl.maximum(tl.sqrt(q_sq), 1e-12)
        rstd = tl.math.rsqrt((qk_sq * inv_ql2 * inv_ql2) / C_f32 + eps)
        combined = inv_ql2 * rstd
        bt_s = pid_bt * S64 + s_offs
        tl.store(inv_ql2_ptr + bt_s, inv_ql2, mask=s_mask)
        tl.store(rstd_ptr + bt_s, rstd, mask=s_mask)

        # Pass 2: pure in-place L2-hot scale on z_bhl (zero qs/ks reload, zero SiLU, zero transpose)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m_cn = c_mask[:, None] & s_mask[None, :]
            z_off = bhl_base + c_offs[:, None] * N64 + ts_offs[None, :]
            u_cn = tl.load(z_bhl_ptr + z_off, mask=m_cn, other=0.0).to(tl.float32)
            wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            z_cn = u_cn * (wn[:, None] * combined[None, :])
            tl.store(z_bhl_ptr + z_off, z_cn, mask=m_cn)

    @triton.jit
    def _hyena_dw1d_v_fwd_kernel(
        vs_ptr,                         # [B, T, S, C]
        wv_ptr,                         # [3, C]
        v_out_ptr,                      # [B, T, S, C]
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass coalesced `dwconv1d_t` for V only."""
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
        m = sm[:, None] & cm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        for kt in tl.static_range(3):
            in_t = t + (kt - T_SHIFT)
            if (in_t >= 0) & (in_t < T64):
                wk = tl.load(wv_ptr + kt * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
                xv = tl.load(vs_ptr + (b * T64 + in_t) * SC64 + sc, mask=m, other=0.0).to(tl.float32)
                acc += xv * wk[None, :]
        tl.store(v_out_ptr + pid_bt * SC64 + sc, acc, mask=m)

    @triton.jit
    def _hyena_fused_dw1d_qk_gate_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C] contiguous
        w_t_ptr,                        # [3, 3, C] contiguous
        in_norm_w_ptr,                  # [C]
        dz_bhl_ptr,                     # [B, C, T*S] contiguous
        inv_ql2_ptr, rstd_ptr,          # [B, T, S] FP32
        dq_out_ptr, dk_out_ptr,         # [B, T, S, C] contiguous (Pass 1 stages q,k; Pass 2 overwrites dq,dk)
        dw_norm_part_ptr,               # [n_progs, C] FP32
        T, S, C, n_s_progs,
        T_SHIFT: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic 1x-qs/ks-read fused inner-gate bwd (in-place L2-hot `q,k -> dq,dk` staging)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)
        prog_id = pid_bt * tl.full((), n_s_progs, tl.int64) + pid_s

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = T64 * S64
        SC64 = S64 * C64
        C_f32 = tl.full((), C, tl.float32)

        b = pid_bt // T64
        t = pid_bt % T64

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        s_mask = s_offs < S64
        s_c_off = s_offs[:, None] * C64
        bhl_base = b * (C64 * N64)
        ts_offs = t * S64 + s_offs
        bt_s = pid_bt * S64 + s_offs
        out_row = pid_bt * SC64

        inv_ql2 = tl.load(inv_ql2_ptr + bt_s, mask=s_mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + bt_s, mask=s_mask, other=0.0).to(tl.float32)
        combined = inv_ql2 * rstd

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        ok0 = (t0 >= 0) & (t0 < T64)
        ok1 = (t1 >= 0) & (t1 < T64)
        ok2 = (t2 >= 0) & (t2 < T64)
        r0 = (b * T64 + tl.maximum(tl.minimum(t0, T64 - 1), 0)) * SC64
        r1 = (b * T64 + tl.maximum(tl.minimum(t1, T64 - 1), 0)) * SC64
        r2 = (b * T64 + tl.maximum(tl.minimum(t2, T64 - 1), 0)) * SC64

        # Pass 1: compute q,k once -> stage in dq_out_ptr/dk_out_ptr (L2-hot) + c_rms + dw_norm_part
        c_rms = tl.zeros((BLOCK_S,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m = s_mask[:, None] & c_mask[None, :]
            sc = s_c_off + c_offs[None, :]

            q = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            k = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
            if ok0:
                wq0 = tl.load(w_t_ptr + 0 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk0 = tl.load(w_t_ptr + 3 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wq0[None, :]
                k += tl.load(ks_ptr + r0 + sc, mask=m, other=0.0).to(tl.float32) * wk0[None, :]
            if ok1:
                wq1 = tl.load(w_t_ptr + 1 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk1 = tl.load(w_t_ptr + 4 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wq1[None, :]
                k += tl.load(ks_ptr + r1 + sc, mask=m, other=0.0).to(tl.float32) * wk1[None, :]
            if ok2:
                wq2 = tl.load(w_t_ptr + 2 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                wk2 = tl.load(w_t_ptr + 5 * C64 + c_offs, mask=c_mask, other=0.0).to(tl.float32)
                q += tl.load(qs_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wq2[None, :]
                k += tl.load(ks_ptr + r2 + sc, mask=m, other=0.0).to(tl.float32) * wk2[None, :]

            tl.store(dq_out_ptr + out_row + sc, q, mask=m)
            tl.store(dk_out_ptr + out_row + sc, k, mask=m)

            dz = tl.trans(
                tl.load(
                    dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :],
                    mask=c_mask[:, None] & s_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            )
            wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            u_hat = (q * (k * tl.sigmoid(k))) * combined[:, None]
            dw_c = tl.sum(tl.where(m, dz * u_hat, 0.0), axis=0)
            tl.store(dw_norm_part_ptr + prog_id * C64 + c_offs, dw_c, mask=c_mask)
            c_rms += tl.sum(tl.where(m, (dz * wn[None, :]) * u_hat, 0.0), axis=1)

        c_rms = c_rms / C_f32
        dot_q = c_rms * (C_f32 * eps) * (rstd * rstd)

        # Pass 2: read staged L2-hot q,k -> overwrite dq,dk in place (zero qs/ks reloads)
        for c0 in range(0, C, BLOCK_C):
            c_offs = tl.full((), 1, tl.int64) * c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            c_mask = c_offs < C64
            m = s_mask[:, None] & c_mask[None, :]
            sc = s_c_off + c_offs[None, :]

            q = tl.load(dq_out_ptr + out_row + sc, mask=m, other=0.0).to(tl.float32)
            k = tl.load(dk_out_ptr + out_row + sc, mask=m, other=0.0).to(tl.float32)
            dz = tl.trans(
                tl.load(
                    dz_bhl_ptr + bhl_base + c_offs[:, None] * N64 + ts_offs[None, :],
                    mask=c_mask[:, None] & s_mask[None, :],
                    other=0.0,
                ).to(tl.float32)
            )
            wn = tl.load(in_norm_w_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            sig = tl.sigmoid(k)
            sk = k * sig
            q_hat = q * inv_ql2[:, None]
            u_hat = q_hat * sk * rstd[:, None]
            du = (dz * wn[None, :] - u_hat * c_rms[:, None]) * rstd[:, None]
            dq = (du * sk - q_hat * dot_q[:, None]) * inv_ql2[:, None]
            dk = du * q_hat * (sig * (1.0 + k * (1.0 - sig)))

            tl.store(dq_out_ptr + out_row + sc, dq, mask=m)
            tl.store(dk_out_ptr + out_row + sc, dk, mask=m)

    @triton.jit
    def _hyena_dw1d_v_bwd_fused_kernel(
        vs_ptr, dv_ptr,                 # [B, T, S, C]
        wv_ptr,                         # [3, C]
        dvs_ptr,                        # [B, T, S, C]
        dwv_part_ptr,                   # [B*T, 3, C] FP32
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Fused 1-launch zero-atomic `dx + dw` backward for a single Q/K/V stream (reuses `dy[t]` in regs)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        wv0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        in0 = t - T_SHIFT
        in1 = t + 1 - T_SHIFT
        in2 = t + 2 - T_SHIFT
        ok_in0 = (in0 >= 0) & (in0 < T64)
        ok_in1 = (in1 >= 0) & (in1 < T64)
        ok_in2 = (in2 >= 0) & (in2 < T64)
        rin0 = (b * T64 + tl.maximum(tl.minimum(in0, T64 - 1), 0)) * SC64
        rin1 = (b * T64 + tl.maximum(tl.minimum(in1, T64 - 1), 0)) * SC64
        rin2 = (b * T64 + tl.maximum(tl.minimum(in2, T64 - 1), 0)) * SC64

        r_cur = pid_bt * SC64
        ok_tp1 = (t + 1) < T64
        r_tp1 = (b * T64 + tl.minimum(t + 1, T64 - 1)) * SC64
        ok_tm1 = (t - 1) >= 0
        r_tm1 = (b * T64 + tl.maximum(t - 1, 0)) * SC64
        ok_tp2 = (t + 2) < T64
        r_tp2 = (b * T64 + tl.minimum(t + 2, T64 - 1)) * SC64

        for s0 in range(0, S, BLOCK_S):
            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
            m = (s_offs < S64)[:, None] & cm[None, :]
            sc = s_offs[:, None] * C64 + c_offs[None, :]

            dv_cur = tl.load(dv_ptr + r_cur + sc, mask=m, other=0.0).to(tl.float32)
            if ok_in0:
                dw0 += tl.sum(tl.where(m, tl.load(vs_ptr + rin0 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in1:
                dw1 += tl.sum(tl.where(m, tl.load(vs_ptr + rin1 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in2:
                dw2 += tl.sum(tl.where(m, tl.load(vs_ptr + rin2 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)

            if T_SHIFT == 1:
                acc = dv_cur * wv1[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
                if ok_tm1:
                    acc += tl.load(dv_ptr + r_tm1 + sc, mask=m, other=0.0).to(tl.float32) * wv2[None, :]
            else:
                acc = dv_cur * wv2[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv1[None, :]
                if ok_tp2:
                    acc += tl.load(dv_ptr + r_tp2 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
            tl.store(dvs_ptr + r_cur + sc, acc, mask=m)

        dw_base = pid_bt * (3 * C64)
        tl.store(dwv_part_ptr + dw_base + 0 * C64 + c_offs, dw0, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 1 * C64 + c_offs, dw1, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 2 * C64 + c_offs, dw2, mask=cm)

    def _hyena_fused_dw1d_gate_fwd_impl(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = qs.shape
        S = H * W
        t_shift = 2 if causal_temporal else 1
        out_dtype = qs.dtype
        qsc = qs.contiguous()
        ksc = ks.contiguous()
        vsc = vs.contiguous()
        w_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
        inwc = in_norm_w.contiguous()

        z = torch.empty((B, C, T, H, W), device=qsc.device, dtype=out_dtype)
        v = torch.empty((B, T, H, W, C), device=qsc.device, dtype=out_dtype)
        inv_ql2 = torch.empty((B, T, S), device=qsc.device, dtype=torch.float32)
        rstd = torch.empty((B, T, S), device=qsc.device, dtype=torch.float32)

        BLOCK_S, BLOCK_C = 64, 64
        _hyena_fused_dw1d_qk_gate_fwd_kernel[(triton.cdiv(S, BLOCK_S), B * T)](
            qsc.view(B, T, S, C), ksc.view(B, T, S, C), w_3_3_c, inwc,
            z.view(B, C, T * S), inv_ql2, rstd,
            T, S, C, T_SHIFT=t_shift, eps=eps, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        _hyena_dw1d_v_fwd_kernel[(triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B * T)](
            vsc.view(B, T, S, C), w_3_3_c[2], v.view(B, T, S, C),
            T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return z, v, inv_ql2, rstd

    def _hyena_fused_dw1d_gate_bwd_impl(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        dz_bhl: torch.Tensor,
        dv_blh: torch.Tensor,
        inv_ql2: torch.Tensor,
        rstd: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B, T, H, W, C = qs.shape
        S = H * W
        t_shift = 2 if causal_temporal else 1
        qsc = qs.contiguous()
        ksc = ks.contiguous()
        vsc = vs.contiguous()
        w_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
        inwc = in_norm_w.contiguous()
        dzc = dz_bhl.contiguous()
        dvc = dv_blh.contiguous()

        BLOCK_S, BLOCK_C = 64, 64
        n_s_progs = triton.cdiv(S, BLOCK_S)
        n_progs = B * T * n_s_progs

        dq_tmp = torch.empty_like(qsc)
        dk_tmp = torch.empty_like(ksc)
        dw_norm_part = torch.empty((n_progs, C), device=qsc.device, dtype=torch.float32)
        _hyena_fused_dw1d_qk_gate_bwd_kernel[(n_s_progs, B * T)](
            qsc.view(B, T, S, C), ksc.view(B, T, S, C), w_3_3_c, inwc,
            dzc.view(B, C, T * S), inv_ql2, rstd,
            dq_tmp.view(B, T, S, C), dk_tmp.view(B, T, S, C), dw_norm_part,
            T, S, C, n_s_progs, T_SHIFT=t_shift, eps=eps, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )

        grid_dw = (triton.cdiv(C, BLOCK_C), B * T)
        dw_part = torch.empty((3, B * T, 3, C), device=qsc.device, dtype=torch.float32)
        dqs = torch.empty_like(qsc)
        _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
            qsc.view(B, T, S, C), dq_tmp.view(B, T, S, C), w_3_3_c[0],
            dqs.view(B, T, S, C), dw_part[0],
            T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        del dq_tmp

        dks = torch.empty_like(ksc)
        _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
            ksc.view(B, T, S, C), dk_tmp.view(B, T, S, C), w_3_3_c[1],
            dks.view(B, T, S, C), dw_part[1],
            T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        del dk_tmp

        dvs = torch.empty_like(vsc)
        _hyena_dw1d_v_bwd_fused_kernel[grid_dw](
            vsc.view(B, T, S, C), dvc.view(B, T, S, C), w_3_3_c[2],
            dvs.view(B, T, S, C), dw_part[2],
            T, S, C, T_SHIFT=t_shift, BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )

        dw_norm = dw_norm_part.sum(dim=0).to(dtype=in_norm_w.dtype)
        dw_3_3_c = dw_part.sum(dim=1)
        dw_t = dw_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
        return dqs, dks, dvs, dw_t, dw_norm

    class _HyenaFusedDW1DGateFn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx: Any,
            qs: torch.Tensor,
            ks: torch.Tensor,
            vs: torch.Tensor,
            w_t: torch.Tensor,
            in_norm_w: torch.Tensor,
            eps: float,
            causal_temporal: bool,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            z, v, inv_ql2, rstd = _hyena_fused_dw1d_gate_fwd_impl(
                qs, ks, vs, w_t, in_norm_w, eps, causal_temporal
            )
            ctx.save_for_backward(qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd)
            ctx.meta = (float(eps), bool(causal_temporal))
            return z, v

        @staticmethod
        def backward(ctx: Any, dz_bhl: torch.Tensor | None, dv_blh: torch.Tensor | None):
            qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd = ctx.saved_tensors
            eps, causal_temporal = ctx.meta
            dz_arg = (
                dz_bhl
                if dz_bhl is not None
                else torch.zeros(
                    (qs.shape[0], qs.shape[4], qs.shape[1], qs.shape[2], qs.shape[3]),
                    device=qs.device,
                    dtype=qs.dtype,
                )
            )
            dv_arg = dv_blh if dv_blh is not None else torch.zeros_like(vs)
            dqs, dks, dvs, dw_t, d_inw = _hyena_fused_dw1d_gate_bwd_impl(
                qs, ks, vs, w_t, in_norm_w, dz_arg, dv_arg, inv_ql2, rstd, eps, causal_temporal
            )
            return dqs, dks, dvs, dw_t, d_inw, None, None

    @torch.library.custom_op("second_opt::hyena_fused_dw1d_gate_fwd", mutates_args=())
    def _hyena_fused_dw1d_gate_fwd_op(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hyena_fused_dw1d_gate_fwd_impl(qs, ks, vs, w_t, in_norm_w, eps, causal_temporal)

    @_hyena_fused_dw1d_gate_fwd_op.register_fake
    def _hyena_fused_dw1d_gate_fwd_fake(qs, ks, vs, w_t, in_norm_w, eps, causal_temporal):
        B, T, H, W, C = qs.shape
        return (
            torch.empty((B, C, T, H, W), device=qs.device, dtype=qs.dtype),
            torch.empty((B, T, H, W, C), device=qs.device, dtype=qs.dtype),
            torch.empty((B, T, H * W), device=qs.device, dtype=torch.float32),
            torch.empty((B, T, H * W), device=qs.device, dtype=torch.float32),
        )

    @torch.library.custom_op("second_opt::hyena_fused_dw1d_gate_bwd", mutates_args=())
    def _hyena_fused_dw1d_gate_bwd_op(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        dz_bhl: torch.Tensor,
        dv_blh: torch.Tensor,
        inv_ql2: torch.Tensor,
        rstd: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _hyena_fused_dw1d_gate_bwd_impl(
            qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal
        )

    @_hyena_fused_dw1d_gate_bwd_op.register_fake
    def _hyena_fused_dw1d_gate_bwd_fake(qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal):
        return (
            torch.empty_like(qs),
            torch.empty_like(ks),
            torch.empty_like(vs),
            torch.empty_like(w_t),
            torch.empty_like(in_norm_w),
        )

    def _hyena_fused_dw1d_gate_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        qs, ks, vs, w_t, in_norm_w, eps, causal_temporal = inputs
        _z, _v, inv_ql2, rstd = output
        ctx.save_for_backward(qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd)
        ctx.meta = (float(eps), bool(causal_temporal))

    def _hyena_fused_dw1d_gate_bwd(ctx: Any, dz_bhl, dv_blh, _dinv, _drstd):
        qs, ks, vs, w_t, in_norm_w, inv_ql2, rstd = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dz_arg = (
            dz_bhl
            if dz_bhl is not None
            else torch.zeros(
                (qs.shape[0], qs.shape[4], qs.shape[1], qs.shape[2], qs.shape[3]),
                device=qs.device,
                dtype=qs.dtype,
            )
        )
        dv_arg = dv_blh if dv_blh is not None else torch.zeros_like(vs)
        dqs, dks, dvs, dw_t, d_inw = _hyena_fused_dw1d_gate_bwd_op(
            qs, ks, vs, w_t, in_norm_w, dz_arg, dv_arg, inv_ql2, rstd, eps, causal_temporal
        )
        return dqs, dks, dvs, dw_t, d_inw, None, None

    _hyena_fused_dw1d_gate_fwd_op.register_autograd(
        _hyena_fused_dw1d_gate_bwd, setup_context=_hyena_fused_dw1d_gate_setup_ctx
    )

    def _hyena_fused_dw1d_gate_fwd_autocast(
        qs: torch.Tensor,
        ks: torch.Tensor,
        vs: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ac_dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fused_dw1d_gate_fwd_op(
                qs.to(dtype=ac_dt) if qs.is_floating_point() else qs,
                ks.to(dtype=ac_dt) if ks.is_floating_point() else ks,
                vs.to(dtype=ac_dt) if vs.is_floating_point() else vs,
                w_t,
                in_norm_w,
                eps,
                causal_temporal,
            )

    _HYENA_AUTOCAST_LIB.impl(
        "hyena_fused_dw1d_gate_fwd", _hyena_fused_dw1d_gate_fwd_autocast, "AutocastCUDA"
    )

    def _hyena_ac_cast_t(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t

    def _hyena_fused_dw1d_gate_bwd_autocast(qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fused_dw1d_gate_bwd_op(
                qs, ks, vs, w_t, in_norm_w, dz_bhl, dv_blh, inv_ql2, rstd, eps, causal_temporal
            )

    def _hyena_fftconv3d_v3_fwd_ac(x, k, crop_t, crop_h, crop_w, chunk_size, save_cache):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fftconv3d_v3_fwd_op(x, k, crop_t, crop_h, crop_w, chunk_size, save_cache)

    def _hyena_fftconv3d_v3_bwd_ac(x, k, dy, cxr, cxi, ckr, cki, crop_t, crop_h, crop_w, chunk_size):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fftconv3d_v3_bwd_op(x, k, dy, cxr, cxi, ckr, cki, crop_t, crop_h, crop_w, chunk_size)

    def _hyena_fftconv2d_v3_fwd_ac(x, k, shortcut, crop_h, crop_w, save_cache):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fftconv2d_v2_fwd_op(x, k, shortcut, crop_h, crop_w, save_cache)

    def _hyena_fftconv2d_v3_bwd_ac(x, k, shortcut, dy, cxr, cxi, cxnr, cxni, ckr, cki, cknr, ckni, crop_h, crop_w):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_fftconv2d_v2_bwd_op(
                x, k, shortcut, dy, cxr, cxi, cxnr, cxni, ckr, cki, cknr, ckni, crop_h, crop_w
            )

    def _hyena_conv1d_t_v1_fwd_ac(x, k_t, shortcut_t, causal):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_conv1d_t_v1_fwd_op(x, k_t, shortcut_t, causal)

    def _hyena_conv1d_t_v1_bwd_ac(x, k_t, shortcut_t, dy, causal):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_conv1d_t_v1_bwd_op(x, k_t, shortcut_t, dy, causal)

    # nvSubquadratic #155: preserve strict FP32 in SIREN pos-embed & Gaussian mask under CUDA autocast
    def _hyena_siren_pos_fwd_ac(ct, ch, cw, w0, b0, omega_scale, gamma, beta, omega_const, has_film):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_siren_pos_fwd_op(ct, ch, cw, w0, b0, omega_scale, gamma, beta, omega_const, has_film)

    def _hyena_siren_pos_bwd_ac(ct, ch, cw, w0, b0, omega_scale, gamma, dout, omega_const, has_film):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_siren_pos_bwd_op(ct, ch, cw, w0, b0, omega_scale, gamma, dout, omega_const, has_film)

    def _hyena_gauss_mask_bhl_fwd_ac(kern_blh, wt, wh, ww):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_gauss_mask_bhl_fwd_op(kern_blh, wt, wh, ww)

    def _hyena_gauss_mask_bhl_bwd_ac(kern_blh, wt, wh, ww, dout_bhl):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_gauss_mask_bhl_bwd_op(kern_blh, wt, wh, ww, dout_bhl)

    def _hyena_dwconv3d_qkv_fwd_ac(q_blh, k_blh, v_blh, weight, causal_temporal):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv3d_qkv_fwd_op(
                _hyena_ac_cast_t(q_blh, dt), _hyena_ac_cast_t(k_blh, dt), _hyena_ac_cast_t(v_blh, dt), weight, causal_temporal
            )

    def _hyena_dwconv3d_qkv_bwd_ac(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv3d_qkv_bwd_op(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal)

    def _hyena_dwconv2d_qkv_fwd_ac(q_blh, k_blh, v_blh, weight):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv2d_qkv_fwd_op(
                _hyena_ac_cast_t(q_blh, dt), _hyena_ac_cast_t(k_blh, dt), _hyena_ac_cast_t(v_blh, dt), weight
            )

    def _hyena_dwconv2d_qkv_bwd_ac(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv2d_qkv_bwd_op(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh)

    def _hyena_dwconv1d_t_qkv_fwd_ac(q_blh, k_blh, v_blh, weight, causal_temporal):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv1d_t_qkv_fwd_op(
                _hyena_ac_cast_t(q_blh, dt), _hyena_ac_cast_t(k_blh, dt), _hyena_ac_cast_t(v_blh, dt), weight, causal_temporal
            )

    def _hyena_dwconv1d_t_qkv_bwd_ac(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_dwconv1d_t_qkv_bwd_op(q_blh, k_blh, v_blh, weight, dq_blh, dk_blh, dv_blh, causal_temporal)

    def _hyena_inner_gate_fwd_ac(q_blh, k_blh, w, eps):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_inner_gate_fwd_op(_hyena_ac_cast_t(q_blh, dt), _hyena_ac_cast_t(k_blh, dt), w, eps)

    def _hyena_inner_gate_bwd_ac(q_blh, k_blh, w, dz_bhl, inv_ql2, rstd, eps):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_inner_gate_bwd_op(q_blh, k_blh, w, dz_bhl, inv_ql2, rstd, eps)

    def _hyena_outer_gate_fwd_ac(h, z, v_blh, shortcut, out_w, eps, use_shortcut):
        dt = torch.get_autocast_dtype("cuda")
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_outer_gate_fwd_op(
                _hyena_ac_cast_t(h, dt), _hyena_ac_cast_t(z, dt), _hyena_ac_cast_t(v_blh, dt),
                shortcut, out_w, eps, use_shortcut,
            )

    def _hyena_outer_gate_bwd_ac(h, z, v_blh, shortcut, out_w, dy_blh, rstd, use_shortcut):
        with torch.amp.autocast("cuda", enabled=False):
            return _hyena_outer_gate_bwd_op(h, z, v_blh, shortcut, out_w, dy_blh, rstd, use_shortcut)

    _HYENA_AUTOCAST_LIB.impl("hyena_fused_dw1d_gate_bwd", _hyena_fused_dw1d_gate_bwd_autocast, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_fftconv3d_v3_fwd", _hyena_fftconv3d_v3_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_fftconv3d_v3_bwd", _hyena_fftconv3d_v3_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_fftconv2d_v3_fwd", _hyena_fftconv2d_v3_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_fftconv2d_v3_bwd", _hyena_fftconv2d_v3_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_conv1d_t_v1_fwd", _hyena_conv1d_t_v1_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_conv1d_t_v1_bwd", _hyena_conv1d_t_v1_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_siren_pos_fwd", _hyena_siren_pos_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_siren_pos_bwd", _hyena_siren_pos_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_gauss_mask_bhl_fwd", _hyena_gauss_mask_bhl_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_gauss_mask_bhl_bwd", _hyena_gauss_mask_bhl_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv3d_qkv_blh_fwd", _hyena_dwconv3d_qkv_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv3d_qkv_blh_bwd", _hyena_dwconv3d_qkv_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv2d_qkv_blh_fwd", _hyena_dwconv2d_qkv_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv2d_qkv_blh_bwd", _hyena_dwconv2d_qkv_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv1d_t_qkv_blh_fwd", _hyena_dwconv1d_t_qkv_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_dwconv1d_t_qkv_blh_bwd", _hyena_dwconv1d_t_qkv_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_inner_gate_blh_v2_fwd", _hyena_inner_gate_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_inner_gate_blh_v2_bwd", _hyena_inner_gate_bwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_outer_gate_vblh_v2_fwd", _hyena_outer_gate_fwd_ac, "AutocastCUDA")
    _HYENA_AUTOCAST_LIB.impl("hyena_outer_gate_vblh_v2_bwd", _hyena_outer_gate_bwd_ac, "AutocastCUDA")

    # =========================================================================
    # Gen 8B S12: HyenaND3D Q3 Pre-FFT (Seam 1) & Post-FFT (Seam 2) Kernels
    # All fixed-tile SMEM <= 20 KiB, 0 spills, 0 atomics, 0.0 determinism.
    # =========================================================================

    # -------------------------------------------------------------------------
    # Seam 1 Kernels (`dwconv2d_3x3 + dwconv1d_t_3 + inner_gate`, 0 saved qs/ks/vs)
    # -------------------------------------------------------------------------

    @triton.jit
    def _q3_dw2d_qkv_3stream_conv_kernel(
        q_ptr, k_ptr, v_ptr,            # [BT, H, W, C] contiguous
        w_ptr,                          # [3, 9, C] contiguous
        oq_ptr, ok_ptr, ov_ptr,         # [BT, H, W, C] contiguous
        BT, H, W, C, n_w,
        SIGN: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = 3,
    ):
        """Zero-spill `int32`-offset 3-stream 3x3 depthwise spatial conv (SIGN=1 fwd, -1 bwd), pipelined rows."""
        pid_cw = tl.program_id(0)
        pid_h = tl.program_id(1)
        pid_sbt = tl.program_id(2).to(tl.int64)

        pid_w = pid_cw % n_w
        pid_c = pid_cw // n_w
        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64
        C64 = tl.full((), C, tl.int64)
        WC = W * C
        bt_base = bt * (tl.full((), H, tl.int64) * WC)

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        y_ptr = tl.where(s == 0, oq_ptr, tl.where(s == 1, ok_ptr, ov_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cm = c_offs < C
        wb = s * (9 * C64)
        if SIGN == 1:
            w00 = tl.load(w_ptr + wb + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
        else:
            w00 = tl.load(w_ptr + wb + 8 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w01 = tl.load(w_ptr + wb + 7 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w02 = tl.load(w_ptr + wb + 6 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w10 = tl.load(w_ptr + wb + 5 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w11 = tl.load(w_ptr + wb + 4 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w12 = tl.load(w_ptr + wb + 3 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w20 = tl.load(w_ptr + wb + 2 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w21 = tl.load(w_ptr + wb + 1 * C + c_offs, mask=cm, other=0.0).to(tl.float32)
            w22 = tl.load(w_ptr + wb + 0 * C + c_offs, mask=cm, other=0.0).to(tl.float32)

        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wm_0 = w_offs < W
        wm_m1 = wm_0 & (w_offs > 0)
        wm_p1 = (w_offs + 1) < W
        m_m1 = wm_m1[:, None] & cm[None, :]
        m_0 = wm_0[:, None] & cm[None, :]
        m_p1 = wm_p1[:, None] & cm[None, :]
        off_0 = w_offs[:, None] * C + c_offs[None, :]

        h0 = pid_h * BLOCK_H

        # Branch-free rolling stencil over rows `h0-1 .. h0+BLOCK_H` (out-of-range rows load as 0), software-pipelined
        # via `tl.range(num_stages=NS)`. Per-output FMA order is exactly w00,w01,w02,w10,w11,w12,w20,w21,w22 (bitwise
        # identical to the previous branchy loop), but row loads are now issued ahead of the dependent FMA chain.
        acc_cur = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc_prev = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        for i in tl.range(0, BLOCK_H + 2, num_stages=NS):
            r = h0 - 1 + i
            rv = (r >= 0) & (r < H)
            rb = bt_base + r * WC
            xm1 = tl.load(x_ptr + rb + (off_0 - C), mask=m_m1 & rv, other=0.0).to(tl.float32)
            x0 = tl.load(x_ptr + rb + off_0, mask=m_0 & rv, other=0.0).to(tl.float32)
            xp1 = tl.load(x_ptr + rb + (off_0 + C), mask=m_p1 & rv, other=0.0).to(tl.float32)
            y_prev = acc_prev + xm1 * w20[None, :]
            y_prev += x0 * w21[None, :]
            y_prev += xp1 * w22[None, :]
            next_prev = acc_cur + xm1 * w10[None, :]
            next_prev += x0 * w11[None, :]
            next_prev += xp1 * w12[None, :]
            next_cur = xm1 * w00[None, :]
            next_cur += x0 * w01[None, :]
            next_cur += xp1 * w02[None, :]
            ro = r - 1
            tl.store(y_ptr + bt_base + ro * WC + off_0, y_prev, mask=m_0 & (i >= 2) & (ro < H))
            acc_prev = next_prev
            acc_cur = next_cur

    @triton.jit
    def _q3_dw2d_qkv_dw_nobarrier_kernel(
        q_ptr, k_ptr, v_ptr,            # [BT, H, W, C] contiguous
        dq_ptr, dk_ptr, dv_ptr,         # [BT, H, W, C] contiguous
        dw_part_ptr,                    # [3, BT, 9, C] FP32
        BT, H, W, C,
        BLOCK_W: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = 1,
    ):
        """1-launch 3-stream zero-barrier `dw_2d` kernel (zero `tl.sum` inside H/W loops)."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_kh = tl.program_id(1).to(tl.int64)
        pid_sbt = tl.program_id(2).to(tl.int64)

        BT64 = tl.full((), BT, tl.int64)
        s = pid_sbt // BT64
        bt = pid_sbt % BT64
        H64 = tl.full((), H, tl.int64)
        W64 = tl.full((), W, tl.int64)
        C64 = tl.full((), C, tl.int64)
        WC64 = W64 * C64
        bt_base = bt * H64 * WC64

        x_ptr = tl.where(s == 0, q_ptr, tl.where(s == 1, k_ptr, v_ptr))
        dy_ptr = tl.where(s == 0, dq_ptr, tl.where(s == 1, dk_ptr, dv_ptr))

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        acc0 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc1 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)
        acc2 = tl.zeros((BLOCK_W, BLOCK_C), dtype=tl.float32)

        dh = pid_kh - 1
        r_end = tl.maximum(tl.full((), 0, tl.int64), tl.minimum(H64, H64 - dh))
        r_start = tl.minimum(tl.maximum(tl.full((), 0, tl.int64), -dh), r_end)

        for w0 in range(0, W, BLOCK_W):
            w_offs = tl.full((), 1, tl.int64) * w0 + tl.arange(0, BLOCK_W).to(tl.int64)
            wm = w_offs < W64
            iw_m1 = w_offs - 1
            iw_p1 = w_offs + 1
            m_m1 = (wm & (iw_m1 >= 0))[:, None] & cm[None, :]
            m_0 = wm[:, None] & cm[None, :]
            m_p1 = (wm & (iw_p1 < W64))[:, None] & cm[None, :]
            off_m1 = iw_m1[:, None] * C64 + c_offs[None, :]
            off_0 = w_offs[:, None] * C64 + c_offs[None, :]
            off_p1 = iw_p1[:, None] * C64 + c_offs[None, :]

            for r in tl.range(r_start, r_end, num_stages=NS):
                rb_dy = bt_base + r * WC64
                rb_x = bt_base + (r + dh) * WC64
                dy0 = tl.load(dy_ptr + rb_dy + off_0, mask=m_0, other=0.0).to(tl.float32)
                xm1 = tl.load(x_ptr + rb_x + off_m1, mask=m_m1, other=0.0).to(tl.float32)
                x0 = tl.load(x_ptr + rb_x + off_0, mask=m_0, other=0.0).to(tl.float32)
                xp1 = tl.load(x_ptr + rb_x + off_p1, mask=m_p1, other=0.0).to(tl.float32)
                acc0 += xm1 * dy0
                acc1 += x0 * dy0
                acc2 += xp1 * dy0

        dw_base = (s * BT64 + bt) * (9 * C64) + (pid_kh * 3) * C64
        tl.store(dw_part_ptr + dw_base + 0 * C64 + c_offs, tl.sum(acc0, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 1 * C64 + c_offs, tl.sum(acc1, axis=0), mask=cm)
        tl.store(dw_part_ptr + dw_base + 2 * C64 + c_offs, tl.sum(acc2, axis=0), mask=cm)

    @triton.jit
    def _q3_dw1d_qk_unnorm_fwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        z_ptr,                          # [B, C, T, S] (unnorm output)
        ql2_part_ptr,                   # [B, T, S, n_c] FP32
        u2_part_ptr,                    # [B, T, S, n_c] FP32
        T, S, C, n_c,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused dwconv1d_t(Q, K) + q*silu(k) + BLH->BHL + contiguous partial norms."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_bt = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        TS64 = T64 * S64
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
        z_off = (b * C64 + c_offs[:, None]) * TS64 + t * S64 + s_offs[None, :]
        tl.store(z_ptr + z_off, tl.trans(uv), mask=m_cs)
        p_off = (pid_bt * S64 + s_offs) * n_c + pid_c
        tl.store(ql2_part_ptr + p_off, tl.sum(tl.where(m_sc, qv * qv, 0.0), axis=1), mask=sm)
        tl.store(u2_part_ptr + p_off, tl.sum(tl.where(m_sc, uv * uv, 0.0), axis=1), mask=sm)

    @triton.jit
    def _q3_dw1d_v_fwd_kernel(
        vs_ptr,                         # [B, T, S, C]
        wv_ptr,                         # [3, C]
        v_out_ptr,                      # [B, T, S, C]
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """3-tap temporal depthwise conv for V in BLH layout."""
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
        cm = c_offs < C64
        m = (s_offs < S64)[:, None] & cm[None, :]
        sc = s_offs[:, None] * C64 + c_offs[None, :]

        w0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        w2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        t0 = t - T_SHIFT
        t1 = t + 1 - T_SHIFT
        t2 = t + 2 - T_SHIFT
        acc = tl.zeros((BLOCK_S, BLOCK_C), dtype=tl.float32)
        if (t0 >= 0) & (t0 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t0) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w0[None, :]
        if (t1 >= 0) & (t1 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t1) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w1[None, :]
        if (t2 >= 0) & (t2 < T64):
            acc += tl.load(vs_ptr + (b * T64 + t2) * SC64 + sc, mask=m, other=0.0).to(tl.float32) * w2[None, :]
        tl.store(v_out_ptr + pid_bt * SC64 + sc, acc, mask=m)

    @triton.jit
    def _q3_in_norm_bhl_inplace_kernel(
        z_ptr,                          # [B, C, N] in-place
        ql2_part_ptr,                   # [B, N, n_c] FP32 contiguous
        u2_part_ptr,                    # [B, N, n_c] FP32 contiguous
        inw_ptr,                        # [C]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        C, N, n_c,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = 1,
    ):
        """Contiguous partial-norm reduction + in-place L2Norm*RMSNorm scaling of `z_bhl`."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_nk = nm[:, None] & (k_offs < n_c)[None, :]
        p_off = (pid_b * N64 + n_offs[:, None]) * n_c + k_offs[None, :]
        q_sq = tl.sum(tl.load(ql2_part_ptr + p_off, mask=m_nk, other=0.0), axis=1)
        u_sq = tl.sum(tl.load(u2_part_ptr + p_off, mask=m_nk, other=0.0), axis=1)

        inv_ql2 = 1.0 / tl.maximum(tl.sqrt(q_sq), 1e-12)
        rstd = tl.math.rsqrt((u_sq * inv_ql2 * inv_ql2) / C + eps)
        bn_off = pid_b * N64 + n_offs
        tl.store(inv_ql2_ptr + bn_off, inv_ql2, mask=nm)
        tl.store(rstd_ptr + bn_off, rstd, mask=nm)

        comb = inv_ql2 * rstd
        z_b_base = pid_b * C64 * N64
        for c0 in tl.range(0, C, BLOCK_C, num_stages=NS):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_cn = cm[:, None] & nm[None, :]
            off = z_b_base + c_offs[:, None] * N64 + n_offs[None, :]
            z = tl.load(z_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            w = tl.load(inw_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            tl.store(z_ptr + off, z * (w[:, None] * comb[None, :]), mask=m_cn)

    @triton.jit
    def _q3_crms_bhl_kernel(
        z_ptr,                          # [B, C, N] ALREADY saved by FFTConv2D!
        dz_ptr,                         # [B, C, N]
        inv_ql2_ptr,                    # [B, N] FP32
        rstd_ptr,                       # [B, N] FP32
        crms_ptr,                       # [B, N] FP32
        dotq_ptr,                       # [B, N] FP32
        C, N,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = 1,
    ):
        """Exact `c_rms = mean(z_bhl * dz_bhl)` & gated `dot_q` (zero division by `in_norm_w`!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_b = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        b_base = pid_b * C64 * N64
        for c0 in tl.range(0, C, BLOCK_C, num_stages=NS):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            m_cn = (c_offs < C64)[:, None] & nm[None, :]
            off = b_base + c_offs[:, None] * N64 + n_offs[None, :]
            z = tl.load(z_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            dz = tl.load(dz_ptr + off, mask=m_cn, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where(m_cn, z * dz, 0.0), axis=0)

        c_rms = acc / C
        bn_off = pid_b * N64 + n_offs
        inv_ql2 = tl.load(inv_ql2_ptr + bn_off, mask=nm, other=0.0)
        rstd = tl.load(rstd_ptr + bn_off, mask=nm, other=0.0)
        dot_q = tl.where(inv_ql2 < 0.999999e12, c_rms * (C * eps) * (rstd * rstd), 0.0)
        tl.store(crms_ptr + bn_off, c_rms, mask=nm)
        tl.store(dotq_ptr + bn_off, dot_q, mask=nm)

    @triton.jit
    def _q3_dw1d_qk_gate_1pass_bwd_kernel(
        qs_ptr, ks_ptr,                 # [B, T, S, C]
        wt_ptr,                         # [3, 3, C]
        inw_ptr,                        # [C]
        dz_ptr,                         # [B, C, T*S]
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
        """1-pass zero-spill QK inner_gate + dw1d_t bwd emitting (dqs, dks) directly (0 dq_tmp/dk_tmp!)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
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

        dz_b_base = (pid_b * C64 + c_offs[:, None]) * TS64 + s_offs[None, :]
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

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * S64, mask=m_cs, other=0.0).to(tl.float32))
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

                dz_sc = tl.trans(tl.load(dz_ptr + dz_b_base + t64 * S64, mask=m_cs, other=0.0).to(tl.float32))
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
    def _q3_dw1d_v_bwd_fused_kernel(
        vs_ptr, dv_ptr,                 # [B, T, S, C]
        wv_ptr,                         # [3, C]
        dvs_ptr,                        # [B, T, S, C]
        dwv_part_ptr,                   # [B * T, 3, C] FP32
        T, S, C,
        T_SHIFT: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_C: tl.constexpr,
        NS: tl.constexpr = 1,
    ):
        """1-launch zero-atomic fused dx + dw backward for 3-tap temporal depthwise conv on V."""
        pid_c = tl.program_id(0).to(tl.int64)
        pid_bt = tl.program_id(1).to(tl.int64)

        T64 = tl.full((), T, tl.int64)
        S64 = tl.full((), S, tl.int64)
        C64 = tl.full((), C, tl.int64)
        SC64 = S64 * C64
        b = pid_bt // T64
        t = pid_bt % T64

        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        wv0 = tl.load(wv_ptr + 0 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv1 = tl.load(wv_ptr + 1 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)
        wv2 = tl.load(wv_ptr + 2 * C64 + c_offs, mask=cm, other=0.0).to(tl.float32)

        dw0 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw1 = tl.zeros((BLOCK_C,), dtype=tl.float32)
        dw2 = tl.zeros((BLOCK_C,), dtype=tl.float32)

        in0 = t - T_SHIFT
        in1 = t + 1 - T_SHIFT
        in2 = t + 2 - T_SHIFT
        ok_in0 = (in0 >= 0) & (in0 < T64)
        ok_in1 = (in1 >= 0) & (in1 < T64)
        ok_in2 = (in2 >= 0) & (in2 < T64)
        rin0 = (b * T64 + tl.maximum(tl.minimum(in0, T64 - 1), 0)) * SC64
        rin1 = (b * T64 + tl.maximum(tl.minimum(in1, T64 - 1), 0)) * SC64
        rin2 = (b * T64 + tl.maximum(tl.minimum(in2, T64 - 1), 0)) * SC64

        r_cur = pid_bt * SC64
        ok_tp1 = (t + 1) < T64
        r_tp1 = (b * T64 + tl.minimum(t + 1, T64 - 1)) * SC64
        ok_tm1 = (t - 1) >= 0
        r_tm1 = (b * T64 + tl.maximum(t - 1, 0)) * SC64
        ok_tp2 = (t + 2) < T64
        r_tp2 = (b * T64 + tl.minimum(t + 2, T64 - 1)) * SC64

        for s0 in tl.range(0, S, BLOCK_S, num_stages=NS):
            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
            m = (s_offs < S64)[:, None] & cm[None, :]
            sc = s_offs[:, None] * C64 + c_offs[None, :]
            dv_cur = tl.load(dv_ptr + r_cur + sc, mask=m, other=0.0).to(tl.float32)
            if ok_in0:
                dw0 += tl.sum(tl.where(m, tl.load(vs_ptr + rin0 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in1:
                dw1 += tl.sum(tl.where(m, tl.load(vs_ptr + rin1 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if ok_in2:
                dw2 += tl.sum(tl.where(m, tl.load(vs_ptr + rin2 + sc, mask=m, other=0.0).to(tl.float32) * dv_cur, 0.0), axis=0)
            if T_SHIFT == 1:
                acc = dv_cur * wv1[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
                if ok_tm1:
                    acc += tl.load(dv_ptr + r_tm1 + sc, mask=m, other=0.0).to(tl.float32) * wv2[None, :]
            else:
                acc = dv_cur * wv2[None, :]
                if ok_tp1:
                    acc += tl.load(dv_ptr + r_tp1 + sc, mask=m, other=0.0).to(tl.float32) * wv1[None, :]
                if ok_tp2:
                    acc += tl.load(dv_ptr + r_tp2 + sc, mask=m, other=0.0).to(tl.float32) * wv0[None, :]
            tl.store(dvs_ptr + r_cur + sc, acc, mask=m)

        dw_base = pid_bt * (3 * C64)
        tl.store(dwv_part_ptr + dw_base + 0 * C64 + c_offs, dw0, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 1 * C64 + c_offs, dw1, mask=cm)
        tl.store(dwv_part_ptr + dw_base + 2 * C64 + c_offs, dw2, mask=cm)

    # -------------------------------------------------------------------------
    # Seam 2 Kernels (`conv1d_t + outer_gate_norm`, 0 saved `h_tot`)
    # -------------------------------------------------------------------------

    @triton.jit
    def _q3_conv1d_t_bhl_fwd_kernel(
        x_ptr,                          # [B, C, T, S]
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        y_ptr,                          # [B, C, T, S]
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
        IS_BTCS: tl.constexpr = False,
    ):
        """Zero-transpose 1D-T temporal conv in BHL via `[T_PAD, T_PAD] x [T_PAD, BLOCK_S]` `tl.dot` (strict causal loop when `CROP_T==0`)."""
        pid_s = tl.program_id(0).to(tl.int64)
        pid_bc = tl.program_id(1).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)
        k_base = (bk * Ck64 + ck) * KT
        s_c = tl.load(st_ptr + c).to(tl.float32)

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)

        s_offs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S).to(tl.int64)
        sm = (it[:, None] < T) & (s_offs[None, :] < S64)
        base = pid_bc * T * S64
        x_base = (b * T * C64 + c) * S64 if IS_BTCS else base
        x_t_stride = (C64 * S64) if IS_BTCS else S64
        x_tile = tl.load(x_ptr + x_base + it[:, None].to(tl.int64) * x_t_stride + s_offs[None, :], mask=sm, other=0.0).to(tl.float32)
        if CROP_T == 0:
            # Strict causal non-finite isolation + bit-exact Tensor Core parity:
            # Zero any non-finite inputs before `tl.dot` so future `NaN`/`Inf` can NEVER contaminate
            # earlier frames (`0 * NaN = NaN`), then strictly causally recompute ONLY entries `(ot, s)`
            # whose causal past `it <= ot` actually contains a non-finite value.
            x_bad = ~(tl.abs(x_tile) <= 3.4028234663852886e38)
            x_safe = tl.where(x_bad, 0.0, x_tile)
            y_tile = tl.dot(M, x_safe, input_precision=PREC)
            tl.store(y_ptr + base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)
            nonfinite_cnt = tl.sum(x_bad.to(tl.int32))
            if nonfinite_cnt > 0:
                sm_s = s_offs < S64
                bad_past = tl.zeros((BLOCK_S,), dtype=tl.int32)
                for ot_i in range(0, T):
                    x_cur = tl.load(x_ptr + x_base + ot_i * x_t_stride + s_offs, mask=sm_s, other=0.0).to(tl.float32)
                    bad_past = bad_past | (~(tl.abs(x_cur) <= 3.4028234663852886e38)).to(tl.int32)
                    upd_m = sm_s & (bad_past != 0)
                    acc = tl.zeros((BLOCK_S,), dtype=tl.float32)
                    for it_i in range(0, ot_i + 1):
                        lag_i = ot_i - it_i
                        if lag_i < KT:
                            k_val = tl.load(kt_ptr + k_base + lag_i).to(tl.float32)
                            if ot_i == it_i:
                                k_val = k_val + s_c
                            x_row = tl.load(x_ptr + x_base + it_i * x_t_stride + s_offs, mask=upd_m, other=0.0).to(tl.float32)
                            acc += k_val * x_row
                    tl.store(y_ptr + base + ot_i * S64 + s_offs, acc, mask=upd_m)
            return
        y_tile = tl.dot(M, x_tile, input_precision=PREC)
        tl.store(y_ptr + base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :], y_tile, mask=sm)

    @triton.jit
    def _q3_conv1d_t_bhl_bwd_nosp_kernel(
        x_ptr, dy_ptr,                  # [B, C, T, S] (or x/dx [B, T, C, S] when IS_BTCS=True)
        kt_ptr,                         # [Bk, C_k, KT]
        st_ptr,                         # [C]
        dx_ptr,                         # [B, C, T, S] (or [B, T, C, S] when IS_BTCS=True)
        dM_out_ptr,                     # [B * C, T, T] FP32 (N_SPLITS=1 -> zero split sum!)
        C, C_k, S,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        T_PAD: tl.constexpr,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_S: tl.constexpr,
        PREC: tl.constexpr,
        IS_BTCS: tl.constexpr = False,
    ):
        """Single-split (`num_warps=2`) `conv1d_t` bwd emitting `dx` + exact `dM [B*C, T, T]`."""
        pid_bc = tl.program_id(0).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        S64 = tl.full((), S, tl.int64)
        b = pid_bc // C64
        c = pid_bc % C64
        ck = c // GROUP_SIZE
        bk = b if FILM_BATCHED else tl.full((), 0, tl.int64)
        k_base = (bk * Ck64 + ck) * KT
        s_c = tl.load(st_ptr + c).to(tl.float32)
        base = pid_bc * T * S64
        x_base = (b * T * C64 + c) * S64 if IS_BTCS else base
        x_t_stride = (C64 * S64) if IS_BTCS else S64

        if CROP_T == 0:
            # Strict causal backward: zero future-frame leaks and zero 0*NaN when dy[ot] == 0!
            for s0 in range(0, S, BLOCK_S):
                s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
                sm_s = s_offs < S64
                for it_i in range(0, T):
                    acc_dx = tl.zeros((BLOCK_S,), dtype=tl.float32)
                    for ot_i in range(it_i, T):
                        lag_i = ot_i - it_i
                        if lag_i < KT:
                            k_val = tl.load(kt_ptr + k_base + lag_i).to(tl.float32)
                            if ot_i == it_i:
                                k_val = k_val + s_c
                            dy_row = tl.load(dy_ptr + base + ot_i * S64 + s_offs, mask=sm_s, other=0.0).to(tl.float32)
                            acc_dx += tl.where(dy_row != 0.0, k_val * dy_row, 0.0)
                    tl.store(dx_ptr + x_base + it_i * x_t_stride + s_offs, acc_dx, mask=sm_s)
            dm_base = pid_bc * (T * T)
            for ot_i in range(0, T):
                for it_i in range(0, T):
                    lag_i = ot_i - it_i
                    if (it_i <= ot_i) & (lag_i < KT):
                        acc_dm = tl.zeros((BLOCK_S,), dtype=tl.float32)
                        for s0 in range(0, S, BLOCK_S):
                            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
                            sm_s = s_offs < S64
                            dy_row = tl.load(dy_ptr + base + ot_i * S64 + s_offs, mask=sm_s, other=0.0).to(tl.float32)
                            x_row = tl.load(x_ptr + x_base + it_i * x_t_stride + s_offs, mask=sm_s, other=0.0).to(tl.float32)
                            acc_dm += tl.where(sm_s & (dy_row != 0.0), dy_row * x_row, 0.0)
                        tl.store(dM_out_ptr + dm_base + ot_i * T + it_i, tl.sum(acc_dm, axis=0))
                    else:
                        tl.store(dM_out_ptr + dm_base + ot_i * T + it_i, 0.0)
            return

        ot = tl.arange(0, T_PAD)
        it = tl.arange(0, T_PAD)
        lag = CROP_T + ot[:, None] - it[None, :]
        valid = (ot[:, None] < T) & (it[None, :] < T) & (lag >= 0) & (lag < KT)
        M = tl.load(kt_ptr + k_base + lag.to(tl.int64), mask=valid, other=0.0).to(tl.float32)
        diag = (ot[:, None] == it[None, :]) & (ot[:, None] < T)
        M = tl.where(diag, M + s_c, M)
        M_T = tl.trans(M)

        dM_acc = tl.zeros((T_PAD, T_PAD), dtype=tl.float32)
        for s0 in range(0, S, BLOCK_S):
            s_offs = tl.full((), 1, tl.int64) * s0 + tl.arange(0, BLOCK_S).to(tl.int64)
            sm = (ot[:, None] < T) & (s_offs[None, :] < S64)
            off = base + ot[:, None].to(tl.int64) * S64 + s_offs[None, :]
            x_off = x_base + ot[:, None].to(tl.int64) * x_t_stride + s_offs[None, :]
            x_tile = tl.load(x_ptr + x_off, mask=sm, other=0.0).to(tl.float32)
            dy_tile = tl.load(dy_ptr + off, mask=sm, other=0.0).to(tl.float32)
            dx_tile = tl.dot(M_T, dy_tile, input_precision=PREC)
            tl.store(dx_ptr + x_off, dx_tile, mask=sm)
            dM_acc += tl.dot(dy_tile, tl.trans(x_tile), input_precision=PREC)

        dm_base = pid_bc * (T * T)
        dm_mask = (ot[:, None] < T) & (it[None, :] < T)
        tl.store(dM_out_ptr + dm_base + ot[:, None] * T + it[None, :], dM_acc, mask=dm_mask)

    @triton.jit
    def _q3_dM_to_dst_kernel(
        dM_ptr,                         # [B, C, T, T] FP32
        dst_ptr,                        # [C]
        B, C,
        T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-atomic exact trace reduction `dst[c] = sum_{b, t} dM[b, c, t, t]`."""
        pid_c = tl.program_id(0).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        cm = c_offs < C64
        acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
        TT = T * T
        for b in range(0, B):
            bc_base = (b * C64 + c_offs) * TT
            for t in range(0, T):
                acc += tl.load(dM_ptr + bc_base + t * (T + 1), mask=cm, other=0.0)
        tl.store(dst_ptr + c_offs, acc, mask=cm)

    @triton.jit
    def _q3_dM_to_dkt_kernel(
        dM_ptr,                         # [B, C, T, T] FP32
        dkt_ptr,                        # [Bk, C_k, KT]
        B, C, C_k,
        T: tl.constexpr, KT: tl.constexpr, CROP_T: tl.constexpr,
        GROUP_SIZE: tl.constexpr, G_PAD: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
    ):
        """Zero-scratch zero-atomic diagonal projection `dM [B, C, T, T] -> dkt [Bk, C_k, KT]`."""
        lag = tl.program_id(0)
        ck = tl.program_id(1).to(tl.int64)
        bk = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        TT = T * T

        g_offs = tl.arange(0, G_PAD).to(tl.int64)
        gm = g_offs < GROUP_SIZE
        c_offs = ck * GROUP_SIZE + g_offs

        b_start = bk if FILM_BATCHED else tl.full((), 0, tl.int64)
        b_end = (bk + 1) if FILM_BATCHED else tl.full((), B, tl.int64)

        acc = tl.zeros((G_PAD,), dtype=tl.float32)
        for ot in range(0, T):
            it = CROP_T + ot - lag
            if (it >= 0) & (it < T):
                ot_it = ot * T + it
                for b in range(b_start, b_end):
                    acc += tl.load(dM_ptr + (b * C64 + c_offs) * TT + ot_it, mask=gm, other=0.0)
        val = tl.sum(acc, axis=0)
        tl.store(dkt_ptr + (bk * Ck64 + ck) * KT + lag, val)

    @triton.jit
    def _q3_outer_gate_1pass_fwd_kernel(
        h_tot_ptr,                      # [B, C, N]
        v_ptr,                          # [B, N, C]
        y_ptr,                          # [B, N, C] (unnorm)
        ms_part_ptr,                    # [B * N, n_c] FP32
        C, N, n_c,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass fused `sigmoid(v) * h_tot` + BHL->BLH + contiguous partial mean-square."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        nm = n_offs < N64
        cm = c_offs < C64
        m_cn = cm[:, None] & nm[None, :]
        m_nc = nm[:, None] & cm[None, :]

        h = tl.trans(
            tl.load(h_tot_ptr + (pid_b * C64 + c_offs[:, None]) * N64 + n_offs[None, :], mask=m_cn, other=0.0).to(tl.float32)
        )
        vy_off = (pid_b * N64 + n_offs[:, None]) * C64 + c_offs[None, :]
        v = tl.load(v_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        yp = tl.sigmoid(v) * h
        tl.store(y_ptr + vy_off, yp, mask=m_nc)
        tl.store(ms_part_ptr + (pid_b * N64 + n_offs) * n_c + pid_c, tl.sum(tl.where(m_nc, yp * yp, 0.0), axis=1), mask=nm)

    @triton.jit
    def _q3_rms_scale_blh_inplace_kernel(
        y_ptr,                          # [N_tot, C] in-place
        ms_part_ptr,                    # [N_tot, n_c] FP32 contiguous
        ow_ptr,                         # [C]
        rstd_ptr,                       # [N_tot] FP32
        N_tot, C, n_c,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Contiguous partial-ms reduction + in-place RMSNorm scaling of `y_blh`."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64

        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_nk = nm[:, None] & (k_offs < n_c)[None, :]
        ms = tl.sum(tl.load(ms_part_ptr + n_offs[:, None] * n_c + k_offs[None, :], mask=m_nk, other=0.0), axis=1)
        rstd = tl.math.rsqrt(ms / C + eps)
        tl.store(rstd_ptr + n_offs, rstd, mask=nm)

        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < C64
            m_nc = nm[:, None] & cm[None, :]
            off = n_offs[:, None] * C64 + c_offs[None, :]
            y = tl.load(y_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            tl.store(y_ptr + off, y * rstd[:, None] * ow[None, :], mask=m_nc)

    @triton.jit
    def _q3_crms_blh_kernel(
        y_ptr,                          # [N_tot, C] ALREADY saved by `self.wo`!
        dy_ptr,                         # [N_tot, C]
        crms_ptr,                       # [N_tot] FP32
        N_tot, C,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Exact `c_rms = mean(y_blh * dy_blh)` (zero division by `out_norm_w`!)."""
        pid_n = tl.program_id(0).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        C64 = tl.full((), C, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        nm = n_offs < N64
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for c0 in range(0, C, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            m_nc = nm[:, None] & (c_offs < C64)[None, :]
            off = n_offs[:, None] * C64 + c_offs[None, :]
            y = tl.load(y_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + off, mask=m_nc, other=0.0).to(tl.float32)
            acc += tl.sum(tl.where(m_nc & (dy != 0.0), y * dy, 0.0), axis=1)
        tl.store(crms_ptr + n_offs, acc / C, mask=nm)

    @triton.jit
    def _q3_outer_gate_1pass_bwd_kernel(
        h_tot_ptr,                      # [B, C, N]
        v_ptr,                          # [B, N, C]
        ow_ptr,                         # [C]
        dy_ptr,                         # [B, N, C]
        rstd_ptr,                       # [B, N] FP32
        crms_ptr,                       # [B, N] FP32
        dh_tot_ptr,                     # [B, C, N]
        dv_ptr,                         # [B, N, C]
        dow_part_ptr,                   # [B * n_n, C] FP32
        C, N, n_n,
        BLOCK_N: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """1-pass `outer_gate` backward (reads `h_tot, v, dy` ONCE -> emits `dh_tot, dv, dow_part`)."""
        pid_n = tl.program_id(0).to(tl.int64)
        pid_c = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        C64 = tl.full((), C, tl.int64)
        N64 = tl.full((), N, tl.int64)
        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N).to(tl.int64)
        c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        nm = n_offs < N64
        cm = c_offs < C64
        m_cn = cm[:, None] & nm[None, :]
        m_nc = nm[:, None] & cm[None, :]

        h_off = (pid_b * C64 + c_offs[:, None]) * N64 + n_offs[None, :]
        vy_off = (pid_b * N64 + n_offs[:, None]) * C64 + c_offs[None, :]
        bn_off = pid_b * N64 + n_offs

        h = tl.trans(tl.load(h_tot_ptr + h_off, mask=m_cn, other=0.0).to(tl.float32))
        v = tl.load(v_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + vy_off, mask=m_nc, other=0.0).to(tl.float32)
        ow = tl.load(ow_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
        rs = tl.load(rstd_ptr + bn_off, mask=nm, other=0.0)
        cr = tl.load(crms_ptr + bn_off, mask=nm, other=0.0)

        sig_v = tl.sigmoid(v)
        y_hat = (sig_v * h) * rs[:, None]
        dy_nz = dy != 0.0
        dow = tl.sum(tl.where(m_nc & dy_nz, dy * y_hat, 0.0), axis=0)
        term_dy = tl.where(dy_nz, dy * ow[None, :], 0.0)
        term_cr = tl.where(cr[:, None] != 0.0, y_hat * cr[:, None], 0.0)
        dy_pre = tl.where((term_dy != 0.0) | (term_cr != 0.0), (term_dy - term_cr) * rs[:, None], 0.0)
        dv_out = tl.where(dy_pre != 0.0, dy_pre * h * sig_v * (1.0 - sig_v), 0.0)
        dh_out = tl.where(dy_pre != 0.0, dy_pre * sig_v, 0.0)
        tl.store(dv_ptr + vy_off, dv_out, mask=m_nc)
        tl.store(dh_tot_ptr + h_off, tl.trans(dh_out), mask=m_cn)
        prog_id = pid_b * tl.full((), n_n, tl.int64) + pid_n
        tl.store(dow_part_ptr + prog_id * C64 + c_offs, dow, mask=cm)


def hyena_fused_dw1d_t_inner_gate(
    qs: torch.Tensor,
    ks: torch.Tensor,
    vs: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused 3-tap `dwconv1d_t(Q, K) + inner_gate + BLH->BHL` (zero intermediate `q, k` HBM)."""
    if not (_HAS_TRITON and qs.is_cuda):
        raise RuntimeError("hyena_fused_dw1d_t_inner_gate requires CUDA + Triton")
    out_dtype = torch.get_autocast_dtype("cuda") if (qs.is_cuda and torch.is_autocast_enabled("cuda")) else qs.dtype
    qs_in = qs.to(dtype=out_dtype)
    ks_in = ks.to(dtype=out_dtype)
    vs_in = vs.to(dtype=out_dtype)
    if torch.compiler.is_compiling():
        z, v, _, _ = _hyena_fused_dw1d_gate_fwd_op(
            qs_in, ks_in, vs_in, w_t, in_norm_w, float(eps), bool(causal_temporal)
        )
        return z, v
    return _HyenaFusedDW1DGateFn.apply(
        qs_in, ks_in, vs_in, w_t, in_norm_w, float(eps), bool(causal_temporal)
    )


# =============================================================================
# Gen 8B S12: HyenaND3D Q3 Pre-FFT & Post-FFT Launchers, Custom Ops & Wrappers
# =============================================================================


def _q3_pre_fft_ref_fwd(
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
    out_dtype = q_proj.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).to(dtype=work_dtype).movedim(-1, 1).contiguous()
    w2 = w_2d.to(dtype=work_dtype)
    wt = w_t.to(dtype=work_dtype)
    qkv = F.conv3d(qkv, w2, bias=None, stride=1, padding=(0, 1, 1), groups=3 * C)
    if causal_temporal:
        qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
        qkv = F.conv3d(qkv, wt, bias=None, stride=1, padding=(0, 0, 0), groups=3 * C)
    else:
        qkv = F.conv3d(qkv, wt, bias=None, stride=1, padding=(1, 0, 0), groups=3 * C)
    q, k, v = qkv.chunk(3, dim=1)  # [B, C, T, H, W]

    q_norm = torch.linalg.vector_norm(q, ord=2, dim=1, keepdim=True).clamp_min(1e-12)
    inv_ql2 = (1.0 / q_norm).squeeze(1).reshape(B, T, H * W).to(torch.float32).contiguous()
    q_hat = q / q_norm
    u = q_hat * F.silu(k)
    rstd_5d = torch.rsqrt(u.pow(2).mean(dim=1, keepdim=True) + eps)
    rstd = rstd_5d.squeeze(1).reshape(B, T, H * W).to(torch.float32).contiguous()
    z_bhl = (u * rstd_5d * in_norm_w.to(dtype=work_dtype).view(1, C, 1, 1, 1)).to(dtype=out_dtype).contiguous()
    v_blh = v.movedim(1, -1).contiguous().to(dtype=out_dtype)
    return z_bhl, v_blh, inv_ql2, rstd


def _q3_pre_fft_ref_bwd(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    work_dtype = torch.float64 if q_proj.dtype == torch.float64 else torch.float32
    with torch.enable_grad():
        q = q_proj.detach().to(work_dtype).requires_grad_(True)
        k = k_proj.detach().to(work_dtype).requires_grad_(True)
        v = v_proj.detach().to(work_dtype).requires_grad_(True)
        w2 = w_2d.detach().to(work_dtype).requires_grad_(True)
        wt = w_t.detach().to(work_dtype).requires_grad_(True)
        inw = in_norm_w.detach().to(work_dtype).requires_grad_(True)
        z_f, v_f, _, _ = _q3_pre_fft_ref_fwd(q, k, v, w2, wt, inw, eps, causal_temporal)
        grads = torch.autograd.grad(
            (z_f, v_f),
            (q, k, v, w2, wt, inw),
            (dz_bhl.to(work_dtype), dv_blh.to(work_dtype)),
        )
    return (
        grads[0].to(q_proj.dtype).contiguous(),
        grads[1].to(k_proj.dtype).contiguous(),
        grads[2].to(v_proj.dtype).contiguous(),
        grads[3].to(w_2d.dtype).contiguous(),
        grads[4].to(w_t.dtype).contiguous(),
        grads[5].to(in_norm_w.dtype).contiguous(),
    )


def _validate_q3_kern_t(kern_t: torch.Tensor, B: int, C: int) -> tuple[int, int, int, int]:
    """Validate `kern_t` shape `[Bk, C_k, KT]` with `Bk in (1, B)` and `C % C_k == 0`."""
    if kern_t.ndim != 3:
        raise ValueError(f"Expected 3D kern_t [Bk, C_k, KT], got shape {tuple(kern_t.shape)}")
    Bk, C_k, KT = int(kern_t.shape[0]), int(kern_t.shape[1]), int(kern_t.shape[2])
    if Bk not in (1, B):
        raise ValueError(
            f"kern_t batch dim Bk={Bk} incompatible with B={B}; expected (1 or {B}, C_k, KT), got {tuple(kern_t.shape)}"
        )
    if C_k <= 0 or (C % C_k != 0):
        raise ValueError(
            f"kern_t channel dim C_k={C_k} must divide C={C}; got kern_t shape {tuple(kern_t.shape)}"
        )
    if KT <= 0:
        raise ValueError(f"kern_t temporal length KT={KT} must be > 0; got shape {tuple(kern_t.shape)}")
    return Bk, C_k, KT, C // C_k


def _q3_conv1d_t_strict_fwd(
    hf: torch.Tensor,   # [B, C, T, S]
    ktf: torch.Tensor,  # [Bk, C_k, KT]
    stf: torch.Tensor,  # [C]
    causal_temporal: bool,
) -> torch.Tensor:
    B, C, T, _S = hf.shape
    Bk, C_k, KT, G = _validate_q3_kern_t(ktf, B, C)
    crop_t = 0 if causal_temporal else (T - 1)
    k_bc = ktf if Bk == B else ktf.expand(B, C_k, KT)
    if G > 1:
        k_bc = k_bc.repeat_interleave(G, dim=1)
    h_tot = hf * stf.view(1, C, 1, 1)
    for lag in range(KT):
        ot_lo = max(0, lag - crop_t)
        ot_hi = min(T, T + lag - crop_t)
        if ot_lo >= ot_hi:
            continue
        it_lo = ot_lo + crop_t - lag
        it_hi = ot_hi + crop_t - lag
        h_tot[:, :, ot_lo:ot_hi, :] = h_tot[:, :, ot_lo:ot_hi, :] + (
            k_bc[:, :, lag].view(B, C, 1, 1) * hf[:, :, it_lo:it_hi, :]
        )
    return h_tot


def _q3_conv1d_t_strict_bwd(
    hf: torch.Tensor,      # [B, C, T, S]
    dh_tot: torch.Tensor,  # [B, C, T, S]
    ktf: torch.Tensor,     # [Bk, C_k, KT]
    stf: torch.Tensor,     # [C]
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, _S = hf.shape
    Bk, C_k, KT, G = _validate_q3_kern_t(ktf, B, C)
    crop_t = 0 if causal_temporal else (T - 1)
    k_bc = ktf if Bk == B else ktf.expand(B, C_k, KT)
    if G > 1:
        k_bc = k_bc.repeat_interleave(G, dim=1)
    dh = dh_tot * stf.view(1, C, 1, 1)
    dst = torch.where(dh_tot != 0.0, dh_tot * hf, torch.zeros_like(dh_tot)).sum(dim=(0, 2, 3))
    dkt = torch.zeros((Bk, C_k, KT), device=hf.device, dtype=hf.dtype)
    for lag in range(KT):
        ot_lo = max(0, lag - crop_t)
        ot_hi = min(T, T + lag - crop_t)
        if ot_lo >= ot_hi:
            continue
        it_lo = ot_lo + crop_t - lag
        it_hi = ot_hi + crop_t - lag
        dh_o = dh_tot[:, :, ot_lo:ot_hi, :]
        dh[:, :, it_lo:it_hi, :] = dh[:, :, it_lo:it_hi, :] + (
            k_bc[:, :, lag].view(B, C, 1, 1) * dh_o
        )
        dk_l = torch.where(dh_o != 0.0, dh_o * hf[:, :, it_lo:it_hi, :], torch.zeros_like(dh_o)).sum(dim=(2, 3))
        dk_g = dk_l.reshape(B, C_k, G).sum(dim=2)
        if Bk == 1:
            dk_g = dk_g.sum(dim=0, keepdim=True)
        dkt[:, :, lag] = dk_g
    return dh, dkt, dst


def _q3_post_fft_ref_fwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    _validate_q3_kern_t(kern_t, B, C)
    S = H * W
    out_dtype = h_hw.dtype
    work_dtype = torch.float64 if out_dtype == torch.float64 else torch.float32

    hf = h_hw.to(work_dtype)
    ktf = kern_t.to(work_dtype)
    stf = shortcut_t.to(work_dtype)
    vf = v_blh.to(work_dtype).reshape(B, T, H, W, C).movedim(-1, 1)  # [B, C, T, H, W]
    owf = out_norm_w.to(work_dtype)

    h_tot = _q3_conv1d_t_strict_fwd(hf.reshape(B, C, T, S), ktf, stf, causal_temporal).reshape(B, C, T, H, W)
    y_pre = torch.sigmoid(vf) * h_tot
    rstd_5d = torch.rsqrt(y_pre.pow(2).mean(dim=1, keepdim=True) + eps)
    y_cf = y_pre * rstd_5d * owf.view(1, C, 1, 1, 1)
    y_blh = y_cf.movedim(1, -1).contiguous().to(dtype=out_dtype)
    rstd_out = rstd_5d.squeeze(1).reshape(B, T, S).to(torch.float32).contiguous()
    return y_blh, rstd_out


def _q3_post_fft_ref_bwd(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    dy_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    _validate_q3_kern_t(kern_t, B, C)
    S = H * W
    work_dtype = torch.float64 if h_hw.dtype == torch.float64 else torch.float32
    hf = h_hw.to(work_dtype).reshape(B, C, T, S)
    ktf = kern_t.to(work_dtype)
    stf = shortcut_t.to(work_dtype)
    owf = out_norm_w.to(work_dtype)
    v_shape = v_blh.shape
    vf = v_blh.to(work_dtype).reshape(B, T, S, C).movedim(-1, 1)    # [B, C, T, S]
    dyf = dy_blh.to(work_dtype).reshape(B, T, S, C).movedim(-1, 1)  # [B, C, T, S]

    h_tot = _q3_conv1d_t_strict_fwd(hf, ktf, stf, causal_temporal)
    sig_v = torch.sigmoid(vf)
    yp = sig_v * h_tot
    rstd = torch.rsqrt(yp.pow(2).mean(dim=1, keepdim=True) + float(eps))
    y_norm = yp * rstd

    dow = torch.where(dyf != 0.0, dyf * y_norm, torch.zeros_like(dyf)).sum(dim=(0, 2, 3)).to(out_norm_w.dtype).contiguous()
    dy_norm = dyf * owf.view(1, C, 1, 1)
    tok_has_dy = (dy_norm != 0.0).any(dim=1, keepdim=True)
    c_rms = torch.where(dy_norm != 0.0, dy_norm * y_norm, torch.zeros_like(dy_norm)).mean(dim=1, keepdim=True)
    dy_pre = torch.where(tok_has_dy, rstd * (dy_norm - y_norm * c_rms), torch.zeros_like(dy_norm))

    dv_cf = torch.where(dy_pre != 0.0, dy_pre * h_tot * sig_v * (1.0 - sig_v), torch.zeros_like(dy_pre))
    dv = dv_cf.movedim(1, -1).contiguous().reshape(v_shape).to(v_blh.dtype)

    dh_tot = torch.where(dy_pre != 0.0, dy_pre * sig_v, torch.zeros_like(dy_pre))
    dh_bcts, dkt_f, dst_f = _q3_conv1d_t_strict_bwd(hf, dh_tot, ktf, stf, causal_temporal)
    return (
        dh_bcts.reshape(B, C, T, H, W).to(h_hw.dtype).contiguous(),
        dkt_f.to(kern_t.dtype).contiguous(),
        dst_f.to(shortcut_t.dtype).contiguous(),
        dv,
        dow,
    )


def _q3_pre_fft_fwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return _q3_pre_fft_ref_fwd(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    out_dtype = q_proj.dtype
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()

    # Transient (qs, ks, vs) — freed immediately before return (ZERO saved VRAM!)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)

    BH_2D = 32 if H >= 32 else 16  # Gen 10B #979: pipelined rolling rows (NS=4) -> 0.16 ms vs 0.28 ms @ 512^2
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)  # FP32: 0 spills
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    c_2d = _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )
    _q3_record_kernel("s1_dw2d_fwd", c_2d)

    z_bhl = torch.empty((B, C, T, H, W), device=qc.device, dtype=out_dtype)
    v_blh = torch.empty((B, T, H, W, C), device=qc.device, dtype=out_dtype)
    inv_ql2 = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)
    rstd = torch.empty((B, T, S), device=qc.device, dtype=torch.float32)

    BS_QK, BC_QK = 32, 64
    n_c_qk = triton.cdiv(C, BC_QK)
    nc_pad = max(16, triton.next_power_of_2(n_c_qk))
    ql2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)
    u2_part = torch.empty((B, T, S, n_c_qk), device=qc.device, dtype=torch.float32)

    c_qk = _q3_dw1d_qk_unnorm_fwd_kernel[(triton.cdiv(S, BS_QK), n_c_qk, BT)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c,
        z_bhl.view(B, C, T, S), ql2_part, u2_part,
        T, S, C, n_c_qk, T_SHIFT=t_shift, BLOCK_S=BS_QK, BLOCK_C=BC_QK, num_warps=2,
    )
    _q3_record_kernel("s1_dw1d_qk_fwd", c_qk)
    del qs, ks

    BS_V, BC_V = 32, 128 if C >= 128 else 64
    c_v = _q3_dw1d_v_fwd_kernel[(triton.cdiv(S, BS_V), triton.cdiv(C, BC_V), BT)](
        vs.view(B, T, S, C), wt_3_3_c[2], v_blh.view(B, T, S, C),
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_V, BLOCK_C=BC_V, num_warps=2,
    )
    _q3_record_kernel("s1_dw1d_v_fwd", c_v)
    del vs

    c_in = _q3_in_norm_bhl_inplace_kernel[(triton.cdiv(N_per_b, 32), B)](
        z_bhl.view(B, C, N_per_b), ql2_part.view(B, N_per_b, n_c_qk), u2_part.view(B, N_per_b, n_c_qk),
        inwc, inv_ql2.view(B, N_per_b), rstd.view(B, N_per_b),
        C, N_per_b, n_c_qk, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    _q3_record_kernel("s1_in_norm_bhl", c_in)
    return z_bhl, v_blh, inv_ql2, rstd


def _q3_pre_fft_bwd_impl(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if not (_HAS_TRITON and q_proj.is_cuda and q_proj.dtype in (torch.float32, torch.bfloat16, torch.float16)):
        return _q3_pre_fft_ref_bwd(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, dz_bhl, dv_blh, eps, causal_temporal)

    B, T, H, W, C = q_proj.shape
    S = H * W
    BT = B * T
    N_per_b = T * S
    t_shift = 2 if causal_temporal else 1

    qc = q_proj.contiguous()
    kc = k_proj.contiguous()
    vc = v_proj.contiguous()
    zc = z_bhl.contiguous()
    dzc = dz_bhl.contiguous()
    dvc = dv_blh.contiguous()
    w2d_3_9_c = w_2d.contiguous().view(3, C, 9).transpose(1, 2).contiguous()
    wt_3_3_c = w_t.contiguous().view(3, C, 3).transpose(1, 2).contiguous()
    inwc = in_norm_w.contiguous()
    iqc = inv_ql2.contiguous()
    rsc = rstd.contiguous()

    # Step 1: exact c_rms & gated dot_q directly from already-saved z_bhl!
    crms = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    dotq = torch.empty((B, N_per_b), device=qc.device, dtype=torch.float32)
    c_cr = _q3_crms_bhl_kernel[(triton.cdiv(N_per_b, 32), B)](
        zc.view(B, C, N_per_b), dzc.view(B, C, N_per_b),
        iqc.view(B, N_per_b), rsc.view(B, N_per_b),
        crms, dotq, C, N_per_b, eps=float(eps), BLOCK_N=32, BLOCK_C=64, num_warps=2,
    )
    _q3_record_kernel("s1_crms_bhl", c_cr)

    # Step 2: transient recompute of (qs, ks, vs)
    qs = torch.empty_like(qc)
    ks = torch.empty_like(kc)
    vs = torch.empty_like(vc)
    BH_2D = 32 if H >= 32 else 16
    BW_2D, BC_2D = 16, (128 if qc.dtype in (torch.bfloat16, torch.float16) else 64)  # FP32: 0 spills
    nw_2d = triton.cdiv(W, BW_2D)
    nh_2d = triton.cdiv(H, BH_2D)
    _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        qc, kc, vc, w2d_3_9_c, qs, ks, vs,
        BT, H, W, C, nw_2d, SIGN=1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )

    # Step 3: 1-pass QK inner_gate + dw1d_t bwd -> (dqs, dks, dwt_qk, dinw) (ZERO dq_tmp/dk_tmp!)
    dqs = torch.empty_like(qc)
    dks = torch.empty_like(kc)
    dvs = torch.empty_like(vc)

    BS_QK_B, BC_QK_B = 16, 32
    n_s_b = triton.cdiv(S, BS_QK_B)
    n_c_b = triton.cdiv(C, BC_QK_B)
    dwt_qk_part = torch.empty((B * n_s_b, 2, 3, C), device=qc.device, dtype=torch.float32)
    dinw_part = torch.empty((B * n_s_b, C), device=qc.device, dtype=torch.float32)
    nw_qkb = 2 if qc.dtype in (torch.bfloat16, torch.float16) else 4
    c_qkb = _q3_dw1d_qk_gate_1pass_bwd_kernel[(n_s_b, n_c_b, B)](
        qs.view(B, T, S, C), ks.view(B, T, S, C), wt_3_3_c, inwc,
        dzc.view(B, C, N_per_b), iqc.view(B, N_per_b), rsc.view(B, N_per_b), crms, dotq,
        dqs.view(B, T, S, C), dks.view(B, T, S, C), dwt_qk_part, dinw_part,
        T, S, C, n_s_b, T_SHIFT=t_shift, BLOCK_S=BS_QK_B, BLOCK_C=BC_QK_B, num_warps=nw_qkb,
    )
    _q3_record_kernel("s1_dw1d_qk_gate_bwd", c_qkb)
    del qs, ks, crms, dotq

    # Step 4: V dw1d_t fused bwd -> (dvs, dwt_v)
    BS_VB, BC_VB = 32, 64
    dwt_v_part = torch.empty((BT, 3, C), device=qc.device, dtype=torch.float32)
    c_vb = _q3_dw1d_v_bwd_fused_kernel[(triton.cdiv(C, BC_VB), BT)](
        vs.view(B, T, S, C), dvc.view(B, T, S, C), wt_3_3_c[2],
        dvs.view(B, T, S, C), dwt_v_part,
        T, S, C, T_SHIFT=t_shift, BLOCK_S=BS_VB, BLOCK_C=BC_VB, num_warps=2,
    )
    _q3_record_kernel("s1_dw1d_v_bwd", c_vb)
    del vs

    # Step 5: 3-stream dw2d dx + dw_2d
    dq_proj = torch.empty_like(qc)
    dk_proj = torch.empty_like(kc)
    dv_proj = torch.empty_like(vc)
    c_2db = _q3_dw2d_qkv_3stream_conv_kernel[(triton.cdiv(C, BC_2D) * nw_2d, nh_2d, 3 * BT)](
        dqs, dks, dvs, w2d_3_9_c, dq_proj, dk_proj, dv_proj,
        BT, H, W, C, nw_2d, SIGN=-1, BLOCK_H=BH_2D, BLOCK_W=BW_2D, BLOCK_C=BC_2D, NS=4, num_warps=4,
    )
    _q3_record_kernel("s1_dw2d_bwd_dx", c_2db)

    BW_DW = 16  # Gen 10B #979: pipelined rows (NS=3) -> 0.29 ms vs 0.47 ms @ 512^2
    BC_DW = 64
    nw_dw = 2
    dw2_part = torch.empty((3, BT, 9, C), device=qc.device, dtype=torch.float32)
    c_2dw = _q3_dw2d_qkv_dw_nobarrier_kernel[(triton.cdiv(C, BC_DW), 3, 3 * BT)](
        qc, kc, vc, dqs, dks, dvs, dw2_part,
        BT, H, W, C, BLOCK_W=BW_DW, BLOCK_C=BC_DW, NS=3, num_warps=nw_dw,
    )
    _q3_record_kernel("s1_dw2d_bwd_dw", c_2dw)
    del dqs, dks, dvs

    dw_2d = dw2_part.sum(dim=1).transpose(1, 2).contiguous().view_as(w_2d).to(dtype=w_2d.dtype)
    dw_t_3_3_c = torch.cat((dwt_qk_part.sum(dim=0), dwt_v_part.sum(dim=0, keepdim=True)), dim=0)
    dw_t = dw_t_3_3_c.transpose(1, 2).contiguous().view_as(w_t).to(dtype=w_t.dtype)
    d_inw = dinw_part.sum(dim=0).to(dtype=in_norm_w.dtype)
    return dq_proj, dk_proj, dv_proj, dw_2d, dw_t, d_inw


def _q3_post_fft_fwd_impl(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    Bk, C_k, KT, G = _validate_q3_kern_t(kern_t, B, C)
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and h_hw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _q3_post_fft_ref_fwd(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = (Bk == B) and (B > 1)
    prec = _q3_dot_prec_for_dtype(out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    # Transient h_tot — freed immediately before return (ZERO saved h_tot VRAM!)
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
    c_c1d = _q3_conv1d_t_bhl_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, C, T, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )
    _q3_record_kernel("s2_conv1d_t_fwd", c_c1d)

    y_blh = torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype)
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)

    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    c_og = _q3_outer_gate_1pass_fwd_kernel[(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_blh.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    _q3_record_kernel("s2_outer_gate_fwd", c_og)
    del h_tot

    BC_SC = 128 if C >= 128 else 64
    c_sc = _q3_rms_scale_blh_inplace_kernel[(triton.cdiv(N_tot, 16),)](
        y_blh.view(N_tot, C), ms_part, owc, rstd_out.view(N_tot),
        N_tot, C, n_c, NC_PAD=nc_pad, eps=float(eps), BLOCK_N=16, BLOCK_C=BC_SC, num_warps=2,
    )
    _q3_record_kernel("s2_rms_scale_blh", c_sc)
    return y_blh, rstd_out


def _q3_post_fft_bwd_impl(
    h_hw: torch.Tensor,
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
    B, C, T, H, W = h_hw.shape
    Bk, C_k, KT, G = _validate_q3_kern_t(kern_t, B, C)
    if not (
        _HAS_TRITON
        and h_hw.is_cuda
        and T <= 32
        and h_hw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _q3_post_fft_ref_bwd(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, dy_blh, eps, causal_temporal)

    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    out_dtype = h_hw.dtype
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = (Bk == B) and (B > 1)
    prec = _q3_dot_prec_for_dtype(out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()
    yc = y_blh.contiguous()
    rsc = rstd_out.contiguous()
    dyc = dy_blh.contiguous()

    # Step 1: exact c_rms directly from already-saved y_blh!
    crms = torch.empty((N_tot,), device=hc.device, dtype=torch.float32)
    is_lowp = out_dtype in (torch.bfloat16, torch.float16)
    BC_CR = (128 if C >= 128 else 64) if is_lowp else 64
    c_cr = _q3_crms_blh_kernel[(triton.cdiv(N_tot, 16),)](
        yc.view(N_tot, C), dyc.view(N_tot, C), crms,
        N_tot, C, BLOCK_N=16, BLOCK_C=BC_CR, num_warps=2,
    )
    _q3_record_kernel("s2_crms_blh", c_cr)

    # Step 2: recompute transient h_tot via Tensor Core conv1d_t_fwd
    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
    _q3_conv1d_t_bhl_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, C, T, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )

    # Step 3: 1-pass outer_gate bwd -> (dh_tot, dv_blh, dow_part)
    dh_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    dv_blh = torch.empty_like(vc)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    dow_part = torch.empty((B * n_n, C), device=hc.device, dtype=torch.float32)
    c_ogb = _q3_outer_gate_1pass_bwd_kernel[(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C), owc,
        dyc.view(B, N_per_b, C), rsc.view(B, N_per_b), crms.view(B, N_per_b),
        dh_tot.view(B, C, N_per_b), dv_blh.view(B, N_per_b, C), dow_part,
        C, N_per_b, n_n, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=4,
    )
    _q3_record_kernel("s2_outer_gate_bwd", c_ogb)
    del h_tot, crms

    # Step 4: single-split conv1d_t bwd -> (dh_hw, dM) (nw=2 in BF16/FP16; BLOCK_S<=64, nw=4 in FP32 ieee -> 0 spills!)
    dh_hw = torch.empty_like(hc)
    dM = torch.empty((B * C, T, T), device=hc.device, dtype=torch.float32)
    BS_CT_BWD = BS_CT if is_lowp else min(BS_CT, 64)
    nw_c1db = 2 if is_lowp else 4
    c_c1db = _q3_conv1d_t_bhl_bwd_nosp_kernel[(B * C,)](
        hc.view(B, C, T, S), dh_tot, ktc, stc, dh_hw.view(B, C, T, S), dM,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT_BWD, PREC=prec, num_warps=nw_c1db,
    )
    _q3_record_kernel("s2_conv1d_t_bwd", c_c1db)
    del dh_tot

    # Step 5: zero-scratch zero-atomic dM -> (dkt, dst) projection
    dst = torch.empty_like(stc)
    c_dst = _q3_dM_to_dst_kernel[(triton.cdiv(C, 64),)](
        dM, dst, B, C, T=T, BLOCK_C=64, num_warps=2,
    )
    _q3_record_kernel("s2_dM_to_dst", c_dst)

    dkt = torch.empty_like(ktc)
    g_pad = max(16, triton.next_power_of_2(G))
    c_dkt = _q3_dM_to_dkt_kernel[(KT, C_k, Bk)](
        dM, dkt, B, C, C_k, T=T, KT=KT, CROP_T=crop_t,
        GROUP_SIZE=G, G_PAD=g_pad, FILM_BATCHED=film_batched, num_warps=2,
    )
    _q3_record_kernel("s2_dM_to_dkt", c_dkt)
    del dM

    dow = dow_part.sum(dim=0).to(dtype=out_norm_w.dtype)
    return dh_hw, dkt, dst, dv_blh, dow


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_fwd_v1", mutates_args=())
def _hyena_q3_pre_fft_fwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_fwd_impl(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal)


@_hyena_q3_pre_fft_fwd_op.register_fake
def _hyena_q3_pre_fft_fwd_fake(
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
        torch.empty((B, C, T, H, W), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H, W, C), device=q_proj.device, dtype=q_proj.dtype),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
        torch.empty((B, T, H * W), device=q_proj.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_pre_fft_bwd_v1", mutates_args=())
def _hyena_q3_pre_fft_bwd_op(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _q3_pre_fft_bwd_impl(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_bhl, dv_blh, eps, causal_temporal
    )


@_hyena_q3_pre_fft_bwd_op.register_fake
def _hyena_q3_pre_fft_bwd_fake(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(q_proj.shape, device=q_proj.device, dtype=q_proj.dtype),
        torch.empty(k_proj.shape, device=k_proj.device, dtype=k_proj.dtype),
        torch.empty(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype),
        torch.empty(w_2d.shape, device=w_2d.device, dtype=w_2d.dtype),
        torch.empty(w_t.shape, device=w_t.device, dtype=w_t.dtype),
        torch.empty(in_norm_w.shape, device=in_norm_w.device, dtype=in_norm_w.dtype),
    )


def _q3_pre_fft_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal = inputs
    z_bhl, _v_blh, inv_ql2, rstd = output
    ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_pre_fft_bwd_dispatch(
    ctx: Any,
    dz_bhl: torch.Tensor | None,
    dv_blh: torch.Tensor | None,
    _dinv: torch.Tensor | None,
    _drstd: torch.Tensor | None,
):
    q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dz_arg = dz_bhl if dz_bhl is not None else torch.zeros_like(z_bhl)
    dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
    dq, dk, dv, dw2, dwt, dinw = _hyena_q3_pre_fft_bwd_op(
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
    )
    return dq, dk, dv, dw2, dwt, dinw, None, None


_hyena_q3_pre_fft_fwd_op.register_autograd(_q3_pre_fft_bwd_dispatch, setup_context=_q3_pre_fft_setup_ctx)


@torch.library.custom_op("second_opt::hyena_q3_post_fft_fwd_v1", mutates_args=())
def _hyena_q3_post_fft_fwd_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _q3_post_fft_fwd_impl(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal)


@_hyena_q3_post_fft_fwd_op.register_fake
def _hyena_q3_post_fft_fwd_fake(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    B, C, T, H, W = h_hw.shape
    return (
        torch.empty((B, T, H, W, C), device=h_hw.device, dtype=h_hw.dtype),
        torch.empty((B, T, H * W), device=h_hw.device, dtype=torch.float32),
    )


@torch.library.custom_op("second_opt::hyena_q3_post_fft_bwd_v1", mutates_args=())
def _hyena_q3_post_fft_bwd_op(
    h_hw: torch.Tensor,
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
    return _q3_post_fft_bwd_impl(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
    )


@_hyena_q3_post_fft_bwd_op.register_fake
def _hyena_q3_post_fft_bwd_fake(
    h_hw: torch.Tensor,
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
    return (
        torch.empty(h_hw.shape, device=h_hw.device, dtype=h_hw.dtype),
        torch.empty(kern_t.shape, device=kern_t.device, dtype=kern_t.dtype),
        torch.empty(shortcut_t.shape, device=shortcut_t.device, dtype=shortcut_t.dtype),
        torch.empty(v_blh.shape, device=v_blh.device, dtype=v_blh.dtype),
        torch.empty(out_norm_w.shape, device=out_norm_w.device, dtype=out_norm_w.dtype),
    )


def _q3_post_fft_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal = inputs
    y_blh, rstd_out = output
    ctx.save_for_backward(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
    ctx.meta = (float(eps), bool(causal_temporal))


def _q3_post_fft_bwd_dispatch(
    ctx: Any,
    dy_blh: torch.Tensor | None,
    _drstd: torch.Tensor | None,
):
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
    eps, causal_temporal = ctx.meta
    dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
    dh, dkt, dst, dv, dow = _hyena_q3_post_fft_bwd_op(
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
    )
    return dh, dkt, dst, dv, dow, None, None


_hyena_q3_post_fft_fwd_op.register_autograd(_q3_post_fft_bwd_dispatch, setup_context=_q3_post_fft_setup_ctx)


def _q3_cast_cuda_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _hyena_q3_pre_fft_fwd_autocast(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_fwd_op(
            _q3_cast_cuda_ac(q_proj, dt),
            _q3_cast_cuda_ac(k_proj, dt),
            _q3_cast_cuda_ac(v_proj, dt),
            w_2d,
            w_t,
            in_norm_w,
            eps,
            causal_temporal,
        )


def _hyena_q3_pre_fft_bwd_autocast(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    z_bhl: torch.Tensor,
    inv_ql2: torch.Tensor,
    rstd: torch.Tensor,
    dz_bhl: torch.Tensor,
    dv_blh: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_pre_fft_bwd_op(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w,
            z_bhl, inv_ql2, rstd, dz_bhl, dv_blh, eps, causal_temporal,
        )


def _hyena_q3_post_fft_fwd_autocast(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_fwd_op(
            _q3_cast_cuda_ac(h_hw, dt),
            _q3_cast_cuda_ac(kern_t, dt),
            shortcut_t,
            _q3_cast_cuda_ac(v_blh, dt),
            out_norm_w,
            eps,
            causal_temporal,
        )


def _hyena_q3_post_fft_bwd_autocast(
    h_hw: torch.Tensor,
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
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_bwd_op(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w,
            y_blh, rstd_out, dy_blh, eps, causal_temporal,
        )


_HYENA_AUTOCAST_LIB.impl("hyena_q3_pre_fft_fwd_v1", _hyena_q3_pre_fft_fwd_autocast, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena_q3_pre_fft_bwd_v1", _hyena_q3_pre_fft_bwd_autocast, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena_q3_post_fft_fwd_v1", _hyena_q3_post_fft_fwd_autocast, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena_q3_post_fft_bwd_v1", _hyena_q3_post_fft_bwd_autocast, "AutocastCUDA")


class _HyenaQ3PreFFTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        w_2d: torch.Tensor,
        w_t: torch.Tensor,
        in_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z_bhl, v_blh, inv_ql2, rstd = _q3_pre_fft_fwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, eps, causal_temporal
        )
        ctx.save_for_backward(q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd)
        ctx.meta = (float(eps), bool(causal_temporal))
        return z_bhl, v_blh

    @staticmethod
    def backward(ctx: Any, dz_bhl: torch.Tensor | None, dv_blh: torch.Tensor | None):
        q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dz_arg = dz_bhl if dz_bhl is not None else torch.zeros_like(z_bhl)
        dv_arg = dv_blh if dv_blh is not None else torch.zeros(v_proj.shape, device=v_proj.device, dtype=v_proj.dtype)
        dq, dk, dv, dw2, dwt, dinw = _q3_pre_fft_bwd_impl(
            q_proj, k_proj, v_proj, w_2d, w_t, in_norm_w, z_bhl, inv_ql2, rstd, dz_arg, dv_arg, eps, causal_temporal
        )
        return dq, dk, dv, dw2, dwt, dinw, None, None


class _HyenaQ3PostFFTFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_hw: torch.Tensor,
        kern_t: torch.Tensor,
        shortcut_t: torch.Tensor,
        v_blh: torch.Tensor,
        out_norm_w: torch.Tensor,
        eps: float,
        causal_temporal: bool,
    ) -> torch.Tensor:
        y_blh, rstd_out = _q3_post_fft_fwd_impl(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal
        )
        ctx.save_for_backward(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out)
        ctx.meta = (float(eps), bool(causal_temporal))
        return y_blh

    @staticmethod
    def backward(ctx: Any, dy_blh: torch.Tensor | None):
        h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out = ctx.saved_tensors
        eps, causal_temporal = ctx.meta
        dy_arg = dy_blh if dy_blh is not None else torch.zeros_like(y_blh)
        dh, dkt, dst, dv, dow = _q3_post_fft_bwd_impl(
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_arg, eps, causal_temporal
        )
        return dh, dkt, dst, dv, dow, None, None


def hyena_q3_pre_fft(
    q_proj: torch.Tensor,
    k_proj: torch.Tensor,
    v_proj: torch.Tensor,
    w_2d: torch.Tensor,
    w_t: torch.Tensor,
    in_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Seam 1: `dwconv2d_3x3 + dwconv1d_t_3 + inner_gate` with zero saved `(qs, ks, vs)`."""
    if q_proj.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        q_in = _q3_cast_cuda_ac(q_proj, dt)
        k_in = _q3_cast_cuda_ac(k_proj, dt)
        v_in = _q3_cast_cuda_ac(v_proj, dt)
    else:
        q_in, k_in, v_in = q_proj, k_proj, v_proj
    if torch.compiler.is_compiling():
        z_bhl, v_blh, _, _ = _hyena_q3_pre_fft_fwd_op(
            q_in, k_in, v_in, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
        )
        return z_bhl, v_blh
    return _HyenaQ3PreFFTFn.apply(
        q_in, k_in, v_in, w_2d, w_t, in_norm_w, float(eps), bool(causal_temporal)
    )


def hyena_q3_post_fft(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Fused Seam 2: `conv1d_t + outer_gate_norm` with zero saved `h_tot` activation."""
    if h_hw.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        h_in = _q3_cast_cuda_ac(h_hw, dt)
        kt_in = _q3_cast_cuda_ac(kern_t, dt)
        v_in = _q3_cast_cuda_ac(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw, kern_t, v_blh
    if torch.compiler.is_compiling():
        y_blh, _ = _hyena_q3_post_fft_fwd_op(
            h_in, kt_in, shortcut_t, v_in, out_norm_w, float(eps), bool(causal_temporal)
        )
        return y_blh
    return _HyenaQ3PostFFTFn.apply(
        h_in, kt_in, shortcut_t, v_in, out_norm_w, float(eps), bool(causal_temporal)
    )


# =============================================================================
# Gen 9 A4.1: Fused `hyena_q3_post_fft -> wo` MXFP8 (`_scaled_mm_v2`)
# Gen 9 A4.3: Fused SM-Resident 3-Layer SIREN + Gaussian Mask -> BHL
# =============================================================================

if _HAS_TRITON:

    @triton.jit
    def _q3_rms_scale_mxfp8_quant_128x128_kernel(
        y_pre_ptr,              # [N_tot, C] bf16/fp16/fp32 contiguous (read-only!)
        ms_part_ptr,            # [N_tot, n_c] fp32 contiguous
        ow_ptr,                 # [C]
        y_out_ptr,              # [N_tot, C] (written iff SAVE_Y_BF16)
        rstd_ptr,               # [N_tot] fp32 (written by tile_c == 0)
        q_row_ptr,              # [N_pad, C] float8_e4m3fn
        s_row_u8_ptr,           # flat uint8 SWIZZLE_32_4_4
        q_col_t_ptr,            # [C, N_pad] float8_e4m3fn (unused if not DUAL_AXIS)
        s_col_u8_ptr,           # flat uint8 SWIZZLE_32_4_4 (unused if not DUAL_AXIS)
        N_tot, N_pad, C, n_c,
        num_r_tiles, num_c_tiles,
        NC_PAD: tl.constexpr,
        eps: tl.constexpr,
        FP8_MAX: tl.constexpr,
        SAVE_Y_BF16: tl.constexpr,
        DUAL_AXIS: tl.constexpr,
    ):
        """Fused RMSNorm scaling + dual-axis MXFP8 SWIZZLE_32_4_4 quant (zero extra HBM pass!)."""
        tile_r = tl.program_id(0).to(tl.int64)
        tile_c = tl.program_id(1).to(tl.int64)
        N64 = tl.full((), N_tot, tl.int64)
        N_pad64 = tl.full((), N_pad, tl.int64)
        C64 = tl.full((), C, tl.int64)
        nr64 = tl.full((), num_r_tiles, tl.int64)
        nc64 = tl.full((), num_c_tiles, tl.int64)

        r_offs = tile_r * 128 + tl.arange(0, 128).to(tl.int64)
        c_offs = tile_c * 128 + tl.arange(0, 128).to(tl.int64)
        r_mask = r_offs < N64
        r_out_mask = r_offs < N_pad64
        c_mask = c_offs < C64

        k_offs = tl.arange(0, NC_PAD).to(tl.int64)
        m_rk = r_mask[:, None] & (k_offs < n_c)[None, :]
        ms = tl.sum(tl.load(ms_part_ptr + r_offs[:, None] * n_c + k_offs[None, :], mask=m_rk, other=0.0), axis=1)
        rstd = tl.math.rsqrt(ms / C + eps)
        if tile_c == 0:
            tl.store(rstd_ptr + r_offs, rstd, mask=r_mask)

        outer = tl.arange(0, 128).to(tl.int64)
        swiz_base = (outer % 32) * 16 + (outer // 32) * 4
        row_tile_base = (tile_r * nc64 + tile_c) * 512

        for s_idx in tl.static_range(4):
            cs = tile_c * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
            cm = cs < C64
            m_in = r_mask[:, None] & cm[None, :]
            m_out = r_out_mask[:, None] & cm[None, :]
            yp = tl.load(y_pre_ptr + r_offs[:, None] * C64 + cs[None, :], mask=m_in, other=0.0).to(tl.float32)
            ow = tl.load(ow_ptr + cs, mask=cm, other=0.0).to(tl.float32)
            y_s = yp * rstd[:, None] * ow[None, :]
            if SAVE_Y_BF16:
                tl.store(y_out_ptr + r_offs[:, None] * C64 + cs[None, :], y_s, mask=m_in)
            row_amax = tl.max(tl.abs(y_s), axis=1)
            r_i32 = tl.cast(row_amax / FP8_MAX, tl.int32, bitcast=True)
            r_exp = (r_i32 >> 23) & 0xFF
            r_frac = (r_i32 & 0x7FFFFF) != 0
            s_u8 = tl.minimum(r_exp + tl.where(r_frac, 1, 0), 254).to(tl.uint8)
            s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
            q_s = tl.clamp(y_s / s_f32[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
            tl.store(q_row_ptr + r_offs[:, None] * C64 + cs[None, :], q_s, mask=m_out)
            tl.store(s_row_u8_ptr + row_tile_base + swiz_base + s_idx, s_u8)

        if DUAL_AXIS:
            col_tile_base = (tile_c * nr64 + tile_r) * 512
            ow_full = tl.load(ow_ptr + c_offs, mask=c_mask, other=0.0).to(tl.float32)
            for s_idx in tl.static_range(4):
                rs = tile_r * 128 + s_idx * 32 + tl.arange(0, 32).to(tl.int64)
                rm_in = rs < N64
                rm_out = rs < N_pad64
                m_rk_s = rm_in[:, None] & (k_offs < n_c)[None, :]
                ms_s = tl.sum(tl.load(ms_part_ptr + rs[:, None] * n_c + k_offs[None, :], mask=m_rk_s, other=0.0), axis=1)
                rstd_s = tl.math.rsqrt(ms_s / C + eps)
                m_in = rm_in[:, None] & c_mask[None, :]
                yp = tl.load(y_pre_ptr + rs[:, None] * C64 + c_offs[None, :], mask=m_in, other=0.0).to(tl.float32)
                y_s = yp * rstd_s[:, None] * ow_full[None, :]
                col_amax = tl.max(tl.abs(y_s), axis=0)
                c_i32 = tl.cast(col_amax / FP8_MAX, tl.int32, bitcast=True)
                c_exp = (c_i32 >> 23) & 0xFF
                c_frac = (c_i32 & 0x7FFFFF) != 0
                s_u8 = tl.minimum(c_exp + tl.where(c_frac, 1, 0), 254).to(tl.uint8)
                s_f32 = tl.cast(tl.maximum(s_u8.to(tl.int32), 1) << 23, tl.float32, bitcast=True)
                q_s = tl.clamp(y_s / s_f32[None, :], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)
                qt_s = tl.trans(q_s)
                tl.store(
                    q_col_t_ptr + c_offs[:, None] * N_pad64 + rs[None, :],
                    qt_s,
                    mask=c_mask[:, None] & rm_out[None, :],
                )
                tl.store(s_col_u8_ptr + col_tile_base + swiz_base + s_idx, s_u8)

    @triton.jit
    def _siren_sin_f32(x):
        """Zero-spill exact Cody-Waite FP32 sin using native SFU `sin.approx.f32` (~3e-7 max err, 0 `.local` stack)."""
        k = tl.inline_asm_elementwise(
            asm="cvt.rni.f32.f32 $0, $1;",
            constraints="=f,f",
            args=[x * 0.15915494309189535],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        r = (x - k * 6.28318500518798828125) - k * 3.019915981956477e-7
        return tl.inline_asm_elementwise(
            asm="sin.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[r],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _siren_cos_f32(x):
        """Zero-spill exact Cody-Waite FP32 cos using native SFU `cos.approx.f32` (~4e-7 max err, 0 `.local` stack)."""
        k = tl.inline_asm_elementwise(
            asm="cvt.rni.f32.f32 $0, $1;",
            constraints="=f,f",
            args=[x * 0.15915494309189535],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )
        r = (x - k * 6.28318500518798828125) - k * 3.019915981956477e-7
        return tl.inline_asm_elementwise(
            asm="cos.approx.f32 $0, $1;",
            constraints="=f,f",
            args=[r],
            dtype=tl.float32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _fused_siren3_gauss_mask_bhl_fwd_kernel(
        ct_ptr, ch_ptr, cw_ptr,         # [KT], [KH], [KW] fp32
        w0_ptr, b0_ptr, omega_sc_ptr,   # [64, 3], [64], [64]
        w1_ptr, b1_ptr,                 # [64, 64], [64]
        w2_ptr, b2_ptr,                 # [64, 64], [64]
        w3_ptr, b3_ptr,                 # [C_k, 64], [C_k]
        std_ptr,                        # [3, C_k] fp32 clamped
        out_bhl_ptr,                    # [1, C_k, G]
        omega_const,
        KT, KH, KW, G, C_k,
        BLOCK_G: tl.constexpr,          # 64
        BLOCK_C: tl.constexpr,          # 64
        HK: tl.constexpr,               # 64
    ):
        """1-launch SM-resident 3-layer SIREN + Factorized Gaussian Mask + BLH->BHL (`0` spills)."""
        pid_g = tl.program_id(0).to(tl.int64)
        g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        g_mask = g_offs < G
        h_offs = tl.arange(0, HK).to(tl.int64)
        G64 = tl.full((), G, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        hw = tl.full((), KH, tl.int64) * tl.full((), KW, tl.int64)
        t_idx = g_offs // hw
        rem = g_offs % hw
        h_idx = rem // KW
        w_idx = rem % KW

        ct = tl.load(ct_ptr + t_idx, mask=g_mask, other=0.0).to(tl.float32)
        ch = tl.load(ch_ptr + h_idx, mask=g_mask, other=0.0).to(tl.float32)
        cw = tl.load(cw_ptr + w_idx, mask=g_mask, other=0.0).to(tl.float32)

        w0t = tl.load(w0_ptr + h_offs * 3 + 0).to(tl.float32)
        w0h = tl.load(w0_ptr + h_offs * 3 + 1).to(tl.float32)
        w0w = tl.load(w0_ptr + h_offs * 3 + 2).to(tl.float32)
        b0 = tl.load(b0_ptr + h_offs).to(tl.float32)
        om = tl.load(omega_sc_ptr + h_offs).to(tl.float32) * omega_const

        pre0 = ct[:, None] * w0t[None, :] + ch[:, None] * w0h[None, :] + cw[:, None] * w0w[None, :] + b0[None, :]
        h0 = _siren_sin_f32(pre0 * om[None, :])

        w1 = tl.load(w1_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b1 = tl.load(b1_ptr + h_offs).to(tl.float32)
        h1 = _siren_sin_f32(tl.dot(h0, tl.trans(w1), input_precision="tf32x3") + b1[None, :])

        w2 = tl.load(w2_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b2 = tl.load(b2_ptr + h_offs).to(tl.float32)
        h2 = _siren_sin_f32(tl.dot(h1, tl.trans(w2), input_precision="tf32x3") + b2[None, :])

        ct2 = ct * ct
        ch2 = ch * ch
        cw2 = cw * cw

        for c0 in range(0, C_k, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < Ck64
            w3 = tl.load(w3_ptr + c_offs[:, None] * HK + h_offs[None, :], mask=cm[:, None], other=0.0).to(tl.float32)
            b3 = tl.load(b3_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            k_raw = tl.dot(h2, tl.trans(w3), input_precision="tf32x3") + b3[None, :]

            st = tl.load(std_ptr + 0 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            sh = tl.load(std_ptr + 1 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            sw = tl.load(std_ptr + 2 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            ivt = 1.0 / (st * st)
            ivh = 1.0 / (sh * sh)
            ivw = 1.0 / (sw * sw)
            expo = -0.5 * (ct2[:, None] * ivt[None, :] + ch2[:, None] * ivh[None, :] + cw2[:, None] * ivw[None, :])
            k_masked = k_raw * tl.math.exp(expo)
            tl.store(
                out_bhl_ptr + c_offs[:, None] * G64 + g_offs[None, :],
                tl.trans(k_masked),
                mask=cm[:, None] & g_mask[None, :],
            )

    @triton.jit
    def _fused_siren3_gauss_mask_bhl_bwd_kernel(
        ct_ptr, ch_ptr, cw_ptr,
        w0_ptr, b0_ptr, omega_sc_ptr,
        w1_ptr, b1_ptr,
        w2_ptr, b2_ptr,
        w3_ptr, b3_ptr,
        std_ptr,
        dout_bhl_ptr,                   # [1, C_k, G]
        dw0_part_ptr,                   # [n_g, 64, 3] fp32
        db0_part_ptr,                   # [n_g, 64] fp32
        dom_part_ptr,                   # [n_g, 64] fp32
        dw1_part_ptr,                   # [n_g, 64, 64] fp32
        db1_part_ptr,                   # [n_g, 64] fp32
        dw2_part_ptr,                   # [n_g, 64, 64] fp32
        db2_part_ptr,                   # [n_g, 64] fp32
        dw3_part_ptr,                   # [n_g, C_k, 64] fp32
        db3_part_ptr,                   # [n_g, C_k] fp32
        dstd_part_ptr,                  # [n_g, 3, C_k] fp32
        omega_const,
        KT, KH, KW, G, C_k,
        BLOCK_G: tl.constexpr,          # 32
        BLOCK_C: tl.constexpr,          # 32
        HK: tl.constexpr,               # 64
    ):
        """Zero-atomic bitwise-deterministic 2-pass backward for fused 3-layer SIREN + Gaussian Mask (`0` spills)."""
        pid_g = tl.program_id(0).to(tl.int64)
        g_offs = pid_g * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        g_mask = g_offs < G
        h_offs = tl.arange(0, HK).to(tl.int64)
        G64 = tl.full((), G, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        hw = tl.full((), KH, tl.int64) * tl.full((), KW, tl.int64)
        t_idx = g_offs // hw
        rem = g_offs % hw
        h_idx = rem // KW
        w_idx = rem % KW

        ct = tl.load(ct_ptr + t_idx, mask=g_mask, other=0.0).to(tl.float32)
        ch = tl.load(ch_ptr + h_idx, mask=g_mask, other=0.0).to(tl.float32)
        cw = tl.load(cw_ptr + w_idx, mask=g_mask, other=0.0).to(tl.float32)

        # Pass 1: Forward L0 -> L1 -> L2 keeping ONLY h2 [BLOCK_G, HK] live across the C_k loop!
        w0t = tl.load(w0_ptr + h_offs * 3 + 0).to(tl.float32)
        w0h = tl.load(w0_ptr + h_offs * 3 + 1).to(tl.float32)
        w0w = tl.load(w0_ptr + h_offs * 3 + 2).to(tl.float32)
        b0 = tl.load(b0_ptr + h_offs).to(tl.float32)
        om = tl.load(omega_sc_ptr + h_offs).to(tl.float32) * omega_const

        h_cur = _siren_sin_f32(
            (ct[:, None] * w0t[None, :] + ch[:, None] * w0h[None, :] + cw[:, None] * w0w[None, :] + b0[None, :])
            * om[None, :]
        )
        w1 = tl.load(w1_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b1 = tl.load(b1_ptr + h_offs).to(tl.float32)
        h_cur = _siren_sin_f32(tl.dot(h_cur, tl.trans(w1), input_precision="tf32") + b1[None, :])

        w2 = tl.load(w2_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b2 = tl.load(b2_ptr + h_offs).to(tl.float32)
        h2 = _siren_sin_f32(tl.dot(h_cur, tl.trans(w2), input_precision="tf32") + b2[None, :])

        ct2 = ct * ct
        ch2 = ch * ch
        cw2 = cw * cw

        dh2 = tl.zeros((BLOCK_G, HK), dtype=tl.float32)
        for c0 in range(0, C_k, BLOCK_C):
            c_offs = c0 + tl.arange(0, BLOCK_C).to(tl.int64)
            cm = c_offs < Ck64
            m_gc = g_mask[:, None] & cm[None, :]

            dout_cg = tl.load(
                dout_bhl_ptr + c_offs[:, None] * G64 + g_offs[None, :],
                mask=cm[:, None] & g_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            dout = tl.trans(dout_cg)

            w3 = tl.load(w3_ptr + c_offs[:, None] * HK + h_offs[None, :], mask=cm[:, None], other=0.0).to(tl.float32)
            b3 = tl.load(b3_ptr + c_offs, mask=cm, other=0.0).to(tl.float32)
            k_raw = tl.dot(h2, tl.trans(w3), input_precision="tf32") + b3[None, :]

            st = tl.load(std_ptr + 0 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            sh = tl.load(std_ptr + 1 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            sw = tl.load(std_ptr + 2 * Ck64 + c_offs, mask=cm, other=1.0).to(tl.float32)
            ivt = 1.0 / (st * st)
            ivh = 1.0 / (sh * sh)
            ivw = 1.0 / (sw * sw)
            mask_v = tl.math.exp(
                -0.5 * (ct2[:, None] * ivt[None, :] + ch2[:, None] * ivh[None, :] + cw2[:, None] * ivw[None, :])
            )

            dk_raw = tl.where(m_gc, dout * mask_v, 0.0)
            dh2 += tl.dot(dk_raw, w3, input_precision="tf32")

            dw3_tile = tl.dot(tl.trans(dk_raw), h2, input_precision="tf32")
            db3_tile = tl.sum(dk_raw, axis=0)
            tl.store(
                dw3_part_ptr + (pid_g * Ck64 + c_offs[:, None]) * HK + h_offs[None, :],
                dw3_tile,
                mask=cm[:, None],
            )
            tl.store(db3_part_ptr + pid_g * Ck64 + c_offs, db3_tile, mask=cm)

            dm = dk_raw * k_raw
            dst_t = tl.sum(dm * ct2[:, None], axis=0) * (ivt / st)
            dst_h = tl.sum(dm * ch2[:, None], axis=0) * (ivh / sh)
            dst_w = tl.sum(dm * cw2[:, None], axis=0) * (ivw / sw)
            dstd_base = pid_g * 3 * Ck64
            tl.store(dstd_part_ptr + dstd_base + 0 * Ck64 + c_offs, dst_t, mask=cm)
            tl.store(dstd_part_ptr + dstd_base + 1 * Ck64 + c_offs, dst_h, mask=cm)
            tl.store(dstd_part_ptr + dstd_base + 2 * Ck64 + c_offs, dst_w, mask=cm)

        # Pass 2a: Recompute h1 -> pre2 and finish Layer 2 backward (h2 and all L3 buffers are dead!)
        w0t_2 = tl.load(w0_ptr + h_offs * 3 + 0).to(tl.float32)
        w0h_2 = tl.load(w0_ptr + h_offs * 3 + 1).to(tl.float32)
        w0w_2 = tl.load(w0_ptr + h_offs * 3 + 2).to(tl.float32)
        b0_2 = tl.load(b0_ptr + h_offs).to(tl.float32)
        om_2 = tl.load(omega_sc_ptr + h_offs).to(tl.float32) * omega_const
        h0_tmp = _siren_sin_f32(
            (ct[:, None] * w0t_2[None, :] + ch[:, None] * w0h_2[None, :] + cw[:, None] * w0w_2[None, :] + b0_2[None, :])
            * om_2[None, :]
        )
        w1_2 = tl.load(w1_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b1_2 = tl.load(b1_ptr + h_offs).to(tl.float32)
        h1_2 = _siren_sin_f32(tl.dot(h0_tmp, tl.trans(w1_2), input_precision="tf32") + b1_2[None, :])

        w2_2 = tl.load(w2_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b2_2 = tl.load(b2_ptr + h_offs).to(tl.float32)
        pre2_2 = tl.dot(h1_2, tl.trans(w2_2), input_precision="tf32") + b2_2[None, :]
        dpre2 = tl.where(g_mask[:, None], dh2 * _siren_cos_f32(pre2_2), 0.0)
        dw2 = tl.dot(tl.trans(dpre2), h1_2, input_precision="tf32")
        db2 = tl.sum(dpre2, axis=0)
        tl.store(dw2_part_ptr + pid_g * (HK * HK) + h_offs[:, None] * HK + h_offs[None, :], dw2)
        tl.store(db2_part_ptr + pid_g * HK + h_offs, db2)
        dh1 = tl.dot(dpre2, w2_2, input_precision="tf32")

        # Pass 2b: Recompute pre0 -> h0 -> pre1 and finish Layer 1 backward (dh2, h1_2, pre2_2, w2_2 are dead!)
        w0t_3 = tl.load(w0_ptr + h_offs * 3 + 0).to(tl.float32)
        w0h_3 = tl.load(w0_ptr + h_offs * 3 + 1).to(tl.float32)
        w0w_3 = tl.load(w0_ptr + h_offs * 3 + 2).to(tl.float32)
        b0_3 = tl.load(b0_ptr + h_offs).to(tl.float32)
        om_3 = tl.load(omega_sc_ptr + h_offs).to(tl.float32) * omega_const
        pre0_3 = ct[:, None] * w0t_3[None, :] + ch[:, None] * w0h_3[None, :] + cw[:, None] * w0w_3[None, :] + b0_3[None, :]
        h0_3 = _siren_sin_f32(pre0_3 * om_3[None, :])

        w1_3 = tl.load(w1_ptr + h_offs[:, None] * HK + h_offs[None, :]).to(tl.float32)
        b1_3 = tl.load(b1_ptr + h_offs).to(tl.float32)
        pre1_3 = tl.dot(h0_3, tl.trans(w1_3), input_precision="tf32") + b1_3[None, :]
        dpre1 = tl.where(g_mask[:, None], dh1 * _siren_cos_f32(pre1_3), 0.0)
        dw1 = tl.dot(tl.trans(dpre1), h0_3, input_precision="tf32")
        db1 = tl.sum(dpre1, axis=0)
        tl.store(dw1_part_ptr + pid_g * (HK * HK) + h_offs[:, None] * HK + h_offs[None, :], dw1)
        tl.store(db1_part_ptr + pid_g * HK + h_offs, db1)
        dh0 = tl.dot(dpre1, w1_3, input_precision="tf32")

        # Pass 2c: Layer 0 backward (exact FP32 positional embedding; only dh0, pre0_3, om_3 live!)
        dphase0 = tl.where(g_mask[:, None], dh0 * _siren_cos_f32(pre0_3 * om_3[None, :]), 0.0)
        dom = tl.sum(dphase0 * pre0_3, axis=0) * omega_const
        dpre0 = dphase0 * om_3[None, :]
        dw0_t = tl.sum(dpre0 * ct[:, None], axis=0)
        dw0_h = tl.sum(dpre0 * ch[:, None], axis=0)
        dw0_w = tl.sum(dpre0 * cw[:, None], axis=0)
        db0 = tl.sum(dpre0, axis=0)
        w0_base = pid_g * (HK * 3)
        tl.store(dw0_part_ptr + w0_base + h_offs * 3 + 0, dw0_t)
        tl.store(dw0_part_ptr + w0_base + h_offs * 3 + 1, dw0_h)
        tl.store(dw0_part_ptr + w0_base + h_offs * 3 + 2, dw0_w)
        tl.store(db0_part_ptr + pid_g * HK + h_offs, db0)
        tl.store(dom_part_ptr + pid_g * HK + h_offs, dom)

    @triton.jit
    def _fused_siren3_reduce_10_grads_kernel(
        p0_ptr, p1_ptr, p2_ptr, p3_ptr, p4_ptr, p5_ptr, p6_ptr, p7_ptr, p8_ptr, p9_ptr,
        o0_ptr, o1_ptr, o2_ptr, o3_ptr, o4_ptr, o5_ptr, o6_ptr, o7_ptr, o8_ptr, o9_ptr,
        n_g,
        e0, e1, e2, e3, e4, e5, e6, e7, e8, e9,
        BLOCK_E: tl.constexpr,
    ):
        """1-launch deterministic reduction of all 10 SIREN+Mask partial grad buffers `[n_g, E_i] -> [E_i]`."""
        pid_e = tl.program_id(0).to(tl.int64)
        which = tl.program_id(1)
        offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E).to(tl.int64)

        if which == 0:
            E = tl.full((), e0, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p0_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o0_ptr + offs, acc, mask=m)
        elif which == 1:
            E = tl.full((), e1, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p1_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o1_ptr + offs, acc, mask=m)
        elif which == 2:
            E = tl.full((), e2, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p2_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o2_ptr + offs, acc, mask=m)
        elif which == 3:
            E = tl.full((), e3, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p3_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o3_ptr + offs, acc, mask=m)
        elif which == 4:
            E = tl.full((), e4, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p4_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o4_ptr + offs, acc, mask=m)
        elif which == 5:
            E = tl.full((), e5, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p5_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o5_ptr + offs, acc, mask=m)
        elif which == 6:
            E = tl.full((), e6, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p6_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o6_ptr + offs, acc, mask=m)
        elif which == 7:
            E = tl.full((), e7, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p7_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o7_ptr + offs, acc, mask=m)
        elif which == 8:
            E = tl.full((), e8, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p8_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o8_ptr + offs, acc, mask=m)
        else:
            E = tl.full((), e9, tl.int64)
            m = offs < E
            if pid_e * BLOCK_E < E:
                acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
                for g in range(0, n_g):
                    acc += tl.load(p9_ptr + g * E + offs, mask=m, other=0.0)
                tl.store(o9_ptr + offs, acc, mask=m)


@torch.library.custom_op("second_opt::hyena_q3_post_fft_mxfp8_quant_v1", mutates_args=())
def _hyena_q3_post_fft_mxfp8_quant_op(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    eps: float,
    causal_temporal: bool,
    save_y_bf16: bool,
    dual_axis: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> MXFP8 SWIZZLE_32_4_4` (0 extra HBM quant read!)."""
    B, C, T, H, W = h_hw.shape
    Bk, C_k, KT, G = _validate_q3_kern_t(kern_t, B, C)
    S = H * W
    N_per_b = T * S
    N_tot = B * N_per_b
    N_pad = _pad_up(N_tot, 32)
    out_dtype = h_hw.dtype
    crop_t = 0 if causal_temporal else (T - 1)
    T_PAD = 16 if T <= 16 else 32
    film_batched = (Bk == B) and (B > 1)
    prec = _q3_dot_prec_for_dtype(out_dtype)

    hc = h_hw.contiguous()
    ktc = kern_t.contiguous()
    stc = shortcut_t.contiguous()
    vc = v_blh.contiguous()
    owc = out_norm_w.contiguous()

    h_tot = torch.empty((B, C, T, S), device=hc.device, dtype=out_dtype)
    BS_CT = 128 if S >= 128 else max(16, triton.next_power_of_2(max(S, 1)))
    _q3_conv1d_t_bhl_fwd_kernel[(triton.cdiv(S, BS_CT), B * C)](
        hc.view(B, C, T, S), ktc, stc, h_tot,
        C, C_k, S, T=T, KT=KT, CROP_T=crop_t, T_PAD=T_PAD,
        GROUP_SIZE=G, FILM_BATCHED=film_batched, BLOCK_S=BS_CT, PREC=prec, num_warps=2,
    )

    y_pre = torch.empty((N_tot, C), device=hc.device, dtype=out_dtype)
    BN_O, BC_O = 32, 64
    n_n = triton.cdiv(N_per_b, BN_O)
    n_c = triton.cdiv(C, BC_O)
    nc_pad = max(16, triton.next_power_of_2(n_c))
    ms_part = torch.empty((N_tot, n_c), device=hc.device, dtype=torch.float32)

    _q3_outer_gate_1pass_fwd_kernel[(n_n, n_c, B)](
        h_tot.view(B, C, N_per_b), vc.view(B, N_per_b, C),
        y_pre.view(B, N_per_b, C), ms_part,
        C, N_per_b, n_c, BLOCK_N=BN_O, BLOCK_C=BC_O, num_warps=2,
    )
    del h_tot

    num_r_tiles = _ceil_div(N_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    y_out = torch.empty((B, T, H, W, C), device=hc.device, dtype=out_dtype) if save_y_bf16 else torch.empty((0,), device=hc.device, dtype=out_dtype)
    rstd_out = torch.empty((B, T, S), device=hc.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=hc.device, dtype=torch.float8_e4m3fn)
    s_row_u8 = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=hc.device, dtype=torch.uint8)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=hc.device, dtype=torch.uint8)
    else:
        q_col_t = torch.empty((0,), device=hc.device, dtype=torch.float8_e4m3fn)
        s_col_u8 = torch.empty((0,), device=hc.device, dtype=torch.uint8)

    _q3_rms_scale_mxfp8_quant_128x128_kernel[(num_r_tiles, num_c_tiles)](
        y_pre, ms_part, owc,
        y_out.view(N_tot, C) if save_y_bf16 else y_pre,
        rstd_out.view(N_tot),
        q_row, s_row_u8.view(-1),
        q_col_t if dual_axis else q_row,
        s_col_u8.view(-1) if dual_axis else s_row_u8.view(-1),
        N_tot, N_pad, C, n_c, num_r_tiles, num_c_tiles,
        NC_PAD=nc_pad, eps=float(eps), FP8_MAX=FP8_E4M3_MAX,
        SAVE_Y_BF16=bool(save_y_bf16), DUAL_AXIS=bool(dual_axis),
        num_warps=4,
    )
    del y_pre, ms_part
    return y_out, rstd_out, q_row, s_row_u8.view(torch.float8_e8m0fnu), q_col_t, s_col_u8.view(torch.float8_e8m0fnu)


@_hyena_q3_post_fft_mxfp8_quant_op.register_fake
def _(h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis):
    B, C, T, H, W = h_hw.shape
    N_tot = B * T * H * W
    N_pad = _pad_up(N_tot, 32)
    num_r_tiles = _ceil_div(N_pad, 128)
    num_c_tiles = _ceil_div(C, 128)
    y_out = torch.empty((B, T, H, W, C), device=h_hw.device, dtype=h_hw.dtype) if save_y_bf16 else torch.empty((0,), device=h_hw.device, dtype=h_hw.dtype)
    rstd_out = torch.empty((B, T, H * W), device=h_hw.device, dtype=torch.float32)
    q_row = torch.empty((N_pad, C), device=h_hw.device, dtype=torch.float8_e4m3fn)
    s_row = torch.empty((num_r_tiles * 128, num_c_tiles * 4), device=h_hw.device, dtype=torch.float8_e8m0fnu)
    if dual_axis:
        q_col_t = torch.empty((C, N_pad), device=h_hw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((num_c_tiles * 128, num_r_tiles * 4), device=h_hw.device, dtype=torch.float8_e8m0fnu)
    else:
        q_col_t = torch.empty((0,), device=h_hw.device, dtype=torch.float8_e4m3fn)
        s_col = torch.empty((0,), device=h_hw.device, dtype=torch.float8_e8m0fnu)
    return y_out, rstd_out, q_row, s_row, q_col_t, s_col


def _hyena_q3_post_fft_mxfp8_quant_autocast(
    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, eps, causal_temporal, save_y_bf16, dual_axis
):
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_q3_post_fft_mxfp8_quant_op(
            _q3_cast_cuda_ac(h_hw, dt),
            _q3_cast_cuda_ac(kern_t, dt),
            shortcut_t,
            _q3_cast_cuda_ac(v_blh, dt),
            out_norm_w,
            eps,
            causal_temporal,
            save_y_bf16,
            dual_axis,
        )


_HYENA_AUTOCAST_LIB.impl(
    "hyena_q3_post_fft_mxfp8_quant_v1", _hyena_q3_post_fft_mxfp8_quant_autocast, "AutocastCUDA"
)


class _HyenaQ3PostFFTMXFP8WoFn(torch.autograd.Function):
    """Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> MXFP8 wo` (`_scaled_mm_v2`)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_hw: torch.Tensor,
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
        B, C, T, H, W = h_hw.shape
        N_tot = B * T * H * W
        need_bwd = bool(need_in_grads or need_dw)
        with torch.amp.autocast("cuda", enabled=False):
            y_blh, rstd_out, a_row, sa_row, a_col_t, sa_col = _hyena_q3_post_fft_mxfp8_quant_op(
                h_hw, kern_t, shortcut_t, v_blh, out_norm_w,
                float(eps), bool(causal_temporal), bool(need_in_grads), bool(need_dw),
            )
            w_row, sw_row, w_col_t, sw_col = quantize_mxfp8_swizzled(wo, False, bool(need_in_grads))
            out_2d = _hyena_mxfp8_mm_v2(a_row, w_row.t(), sa_row, sw_row, torch.bfloat16)
            if out_2d.shape[0] != N_tot:
                out_2d = out_2d.narrow(0, 0, N_tot)
            out_5d = out_2d.view(B, T, H, W, wo.shape[0])

        if need_bwd:
            empty = h_hw.new_empty((0,))
            ctx.save_for_backward(
                h_hw if need_in_grads else empty,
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
            ctx.meta = (B, T, H, W, C, float(eps), bool(causal_temporal), h_hw.dtype, wo.dtype)
        return out_5d

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 10
        need_in_grads = any(ctx.needs_input_grad[i] for i in range(5))
        need_dw = bool(ctx.needs_input_grad[5])
        if not (need_in_grads or need_dw):
            return (None,) * 10

        (
            h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out,
            a_col_t, sa_col, w_col_t, sw_col,
        ) = ctx.saved_tensors
        B, T, H, W, C, eps, causal_temporal, x_dtype, w_dtype = ctx.meta
        N_tot = B * T * H * W
        dy_out_2d = grad_out.reshape(N_tot, grad_out.shape[-1]).contiguous()

        dh = dkt = dst = dv = dow = dwo = None
        with torch.amp.autocast("cuda", enabled=False):
            dy_row, sdy_row, dy_col_t, sdy_col = quantize_mxfp8_swizzled(dy_out_2d, False, need_dw)
            if need_dw:
                out_dt = torch.float32 if w_dtype == torch.float32 else torch.bfloat16
                dwo = _hyena_mxfp8_mm_v2(dy_col_t, a_col_t.t(), sdy_col, sa_col, out_dt)
                if dwo.dtype != w_dtype:
                    dwo = dwo.to(dtype=w_dtype)
            if need_in_grads:
                dy_blh_2d = _hyena_mxfp8_mm_v2(dy_row, w_col_t.t(), sdy_row, sw_col, torch.bfloat16)
                if dy_blh_2d.shape[0] != N_tot:
                    dy_blh_2d = dy_blh_2d.narrow(0, 0, N_tot)
                if dy_blh_2d.dtype != x_dtype:
                    dy_blh_2d = dy_blh_2d.to(dtype=x_dtype)
                dy_blh = dy_blh_2d.view(B, T, H, W, C)
                dh, dkt, dst, dv, dow = _hyena_q3_post_fft_bwd_op(
                    h_hw, kern_t, shortcut_t, v_blh, out_norm_w, y_blh, rstd_out, dy_blh, eps, causal_temporal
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


def hyena_q3_post_fft_mxfp8_wo(
    h_hw: torch.Tensor,
    kern_t: torch.Tensor,
    shortcut_t: torch.Tensor,
    v_blh: torch.Tensor,
    out_norm_w: torch.Tensor,
    wo: torch.Tensor,
    eps: float,
    causal_temporal: bool,
) -> torch.Tensor:
    """Fused Seam-2 `conv1d_t + outer_gate + RMSNorm -> MXFP8 wo` (`_scaled_mm_v2`, zero extra quant pass)."""
    if h_hw.is_cuda and torch.is_autocast_enabled("cuda"):
        dt = torch.get_autocast_dtype("cuda")
        h_in = _q3_cast_cuda_ac(h_hw, dt)
        kt_in = _q3_cast_cuda_ac(kern_t, dt)
        v_in = _q3_cast_cuda_ac(v_blh, dt)
    else:
        h_in, kt_in, v_in = h_hw, kern_t, v_blh
    woc = wo if wo.is_contiguous() else wo.contiguous()
    grad_en = torch.is_grad_enabled()
    need_in = bool(grad_en and any(t.requires_grad for t in (h_in, kt_in, shortcut_t, v_in, out_norm_w)))
    need_dw = bool(grad_en and woc.requires_grad)
    return _HyenaQ3PostFFTMXFP8WoFn.apply(
        h_in, kt_in, shortcut_t, v_in, out_norm_w, woc,
        float(eps), bool(causal_temporal), need_in, need_dw,
    )


@torch.library.custom_op("second_opt::hyena_siren3_gauss_mask_bhl_fwd_v1", mutates_args=())
def _hyena_siren3_gauss_mask_bhl_fwd_op(
    ct: torch.Tensor,
    ch: torch.Tensor,
    cw: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    omega_sc: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    std_clamped: torch.Tensor,
    omega_const: float,
    out_is_bf16: bool,
) -> torch.Tensor:
    """1-launch SM-resident 3-layer SIREN (`Hk=64`) + Factorized Gaussian Mask + BLH->BHL."""
    KT, KH, KW = int(ct.shape[0]), int(ch.shape[0]), int(cw.shape[0])
    G = KT * KH * KW
    C_k = int(w3.shape[0])
    HK = int(w0.shape[0])
    out_dt = torch.bfloat16 if out_is_bf16 else torch.float32
    if _HAS_TRITON and w0.is_cuda and HK == 64:
        out_bhl = torch.empty((1, C_k, KT, KH, KW), device=w0.device, dtype=out_dt)
        BLOCK_G = 32
        BLOCK_C = 32
        _fused_siren3_gauss_mask_bhl_fwd_kernel[(_ceil_div(G, BLOCK_G),)](
            ct.float().contiguous(), ch.float().contiguous(), cw.float().contiguous(),
            w0.contiguous(), b0.contiguous(), omega_sc.float().contiguous(),
            w1.contiguous(), b1.contiguous(),
            w2.contiguous(), b2.contiguous(),
            w3.contiguous(), b3.contiguous(),
            std_clamped.float().contiguous(),
            out_bhl.view(1, C_k, G),
            float(omega_const), KT, KH, KW, G, C_k,
            BLOCK_G=BLOCK_G, BLOCK_C=BLOCK_C, HK=64, num_warps=4, num_stages=1,
        )
        return out_bhl

    # Exact PyTorch FP32 reference fallback
    wf = w0.float()
    pre0 = (
        ct.float()[:, None, None, None] * wf[:, 0]
        + ch.float()[None, :, None, None] * wf[:, 1]
        + cw.float()[None, None, :, None] * wf[:, 2]
        + b0.float()
    ).reshape(G, HK)
    h0 = torch.sin(pre0 * (float(omega_const) * omega_sc.float()))
    h1 = torch.sin(F.linear(h0, w1.float(), b1.float()))
    h2 = torch.sin(F.linear(h1, w2.float(), b2.float()))
    k_raw = F.linear(h2, w3.float(), b3.float()).view(KT, KH, KW, C_k)
    inv_var = std_clamped.float().square().reciprocal()
    wt = torch.exp(-0.5 * ct.float().square()[:, None] * inv_var[0:1, :])
    wh = torch.exp(-0.5 * ch.float().square()[:, None] * inv_var[1:2, :])
    ww = torch.exp(-0.5 * cw.float().square()[:, None] * inv_var[2:3, :])
    mask = wt[:, None, None, :] * wh[None, :, None, :] * ww[None, None, :, :]
    return (k_raw * mask).movedim(-1, 0).unsqueeze(0).to(dtype=out_dt).contiguous()


@_hyena_siren3_gauss_mask_bhl_fwd_op.register_fake
def _(ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, omega_const, out_is_bf16):
    out_dt = torch.bfloat16 if out_is_bf16 else torch.float32
    return torch.empty((1, w3.shape[0], ct.shape[0], ch.shape[0], cw.shape[0]), device=w0.device, dtype=out_dt)


@torch.library.custom_op("second_opt::hyena_siren3_gauss_mask_bhl_bwd_v1", mutates_args=())
def _hyena_siren3_gauss_mask_bhl_bwd_op(
    ct: torch.Tensor,
    ch: torch.Tensor,
    cw: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    omega_sc: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    std_clamped: torch.Tensor,
    dout_bhl: torch.Tensor,
    omega_const: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
    torch.Tensor,
]:
    """2-launch zero-atomic deterministic backward for fused 3-layer SIREN + Gaussian Mask."""
    KT, KH, KW = int(ct.shape[0]), int(ch.shape[0]), int(cw.shape[0])
    G = KT * KH * KW
    C_k = int(w3.shape[0])
    HK = int(w0.shape[0])
    dev = w0.device

    if _HAS_TRITON and w0.is_cuda and HK == 64:
        BLOCK_G = 32
        BLOCK_C = 32
        n_g = _ceil_div(G, BLOCK_G)
        dw0_p = torch.empty((n_g, HK, 3), device=dev, dtype=torch.float32)
        db0_p = torch.empty((n_g, HK), device=dev, dtype=torch.float32)
        dom_p = torch.empty((n_g, HK), device=dev, dtype=torch.float32)
        dw1_p = torch.empty((n_g, HK, HK), device=dev, dtype=torch.float32)
        db1_p = torch.empty((n_g, HK), device=dev, dtype=torch.float32)
        dw2_p = torch.empty((n_g, HK, HK), device=dev, dtype=torch.float32)
        db2_p = torch.empty((n_g, HK), device=dev, dtype=torch.float32)
        dw3_p = torch.empty((n_g, C_k, HK), device=dev, dtype=torch.float32)
        db3_p = torch.empty((n_g, C_k), device=dev, dtype=torch.float32)
        dstd_p = torch.empty((n_g, 3, C_k), device=dev, dtype=torch.float32)

        _fused_siren3_gauss_mask_bhl_bwd_kernel[(n_g,)](
            ct.float().contiguous(), ch.float().contiguous(), cw.float().contiguous(),
            w0.contiguous(), b0.contiguous(), omega_sc.float().contiguous(),
            w1.contiguous(), b1.contiguous(),
            w2.contiguous(), b2.contiguous(),
            w3.contiguous(), b3.contiguous(),
            std_clamped.float().contiguous(),
            dout_bhl.contiguous().view(1, C_k, G),
            dw0_p, db0_p, dom_p, dw1_p, db1_p, dw2_p, db2_p, dw3_p, db3_p, dstd_p,
            float(omega_const), KT, KH, KW, G, C_k,
            BLOCK_G=BLOCK_G, BLOCK_C=BLOCK_C, HK=64, num_warps=8, num_stages=1,
        )

        dw0 = torch.empty((HK, 3), device=dev, dtype=w0.dtype)
        db0 = torch.empty((HK,), device=dev, dtype=b0.dtype)
        dom = torch.empty((HK,), device=dev, dtype=omega_sc.dtype)
        dw1 = torch.empty((HK, HK), device=dev, dtype=w1.dtype)
        db1 = torch.empty((HK,), device=dev, dtype=b1.dtype)
        dw2 = torch.empty((HK, HK), device=dev, dtype=w2.dtype)
        db2 = torch.empty((HK,), device=dev, dtype=b2.dtype)
        dw3 = torch.empty((C_k, HK), device=dev, dtype=w3.dtype)
        db3 = torch.empty((C_k,), device=dev, dtype=b3.dtype)
        dstd = torch.empty((3, C_k), device=dev, dtype=std_clamped.dtype)

        e0, e1, e2 = HK * 3, HK, HK
        e3, e4 = HK * HK, HK
        e5, e6 = HK * HK, HK
        e7, e8, e9 = C_k * HK, C_k, 3 * C_k
        max_e = max(e0, e3, e7, e9)
        BLOCK_E = 256
        _fused_siren3_reduce_10_grads_kernel[(_ceil_div(max_e, BLOCK_E), 10)](
            dw0_p, db0_p, dom_p, dw1_p, db1_p, dw2_p, db2_p, dw3_p, db3_p, dstd_p,
            dw0, db0, dom, dw1, db1, dw2, db2, dw3, db3, dstd,
            n_g, e0, e1, e2, e3, e4, e5, e6, e7, e8, e9,
            BLOCK_E=BLOCK_E, num_warps=4,
        )
        return dw0, db0, dom, dw1, db1, dw2, db2, dw3, db3, dstd

    # Analytical PyTorch fallback (zero nested autograd)
    wf = w0.float()
    ctf, chf, cwf = ct.float(), ch.float(), cw.float()
    ct_g = ctf[:, None, None].expand(KT, KH, KW).reshape(G)
    ch_g = chf[None, :, None].expand(KT, KH, KW).reshape(G)
    cw_g = cwf[None, None, :].expand(KT, KH, KW).reshape(G)
    pre0 = ct_g[:, None] * wf[:, 0] + ch_g[:, None] * wf[:, 1] + cw_g[:, None] * wf[:, 2] + b0.float()
    om = omega_sc.float() * float(omega_const)
    phase0 = pre0 * om[None, :]
    h0 = torch.sin(phase0)
    pre1 = F.linear(h0, w1.float(), b1.float())
    h1 = torch.sin(pre1)
    pre2 = F.linear(h1, w2.float(), b2.float())
    h2 = torch.sin(pre2)
    k_raw = F.linear(h2, w3.float(), b3.float())
    st, sh, sw = std_clamped[0].float(), std_clamped[1].float(), std_clamped[2].float()
    ivt, ivh, ivw = st.square().reciprocal(), sh.square().reciprocal(), sw.square().reciprocal()
    ct2, ch2, cw2 = ct_g.square(), ch_g.square(), cw_g.square()
    mask_v = torch.exp(-0.5 * (ct2[:, None] * ivt[None, :] + ch2[:, None] * ivh[None, :] + cw2[:, None] * ivw[None, :]))
    dout = dout_bhl.squeeze(0).reshape(C_k, G).t().float()
    dk_raw = dout * mask_v
    dm = dk_raw * k_raw
    dstd = torch.stack((
        (dm * ct2[:, None]).sum(dim=0) * (ivt / st),
        (dm * ch2[:, None]).sum(dim=0) * (ivh / sh),
        (dm * cw2[:, None]).sum(dim=0) * (ivw / sw),
    ), dim=0).to(dtype=std_clamped.dtype)
    dw3 = (dk_raw.t() @ h2).to(dtype=w3.dtype).contiguous()
    db3 = dk_raw.sum(dim=0).to(dtype=b3.dtype).contiguous()
    dh2 = dk_raw @ w3.float()
    dpre2 = dh2 * torch.cos(pre2)
    dw2 = (dpre2.t() @ h1).to(dtype=w2.dtype).contiguous()
    db2 = dpre2.sum(dim=0).to(dtype=b2.dtype).contiguous()
    dh1 = dpre2 @ w2.float()
    dpre1 = dh1 * torch.cos(pre1)
    dw1 = (dpre1.t() @ h0).to(dtype=w1.dtype).contiguous()
    db1 = dpre1.sum(dim=0).to(dtype=b1.dtype).contiguous()
    dh0 = dpre1 @ w1.float()
    dphase0 = dh0 * torch.cos(phase0)
    dom = ((dphase0 * pre0).sum(dim=0) * float(omega_const)).to(dtype=omega_sc.dtype).contiguous()
    dpre0 = dphase0 * om[None, :]
    dw0 = torch.stack((
        (dpre0 * ct_g[:, None]).sum(dim=0),
        (dpre0 * ch_g[:, None]).sum(dim=0),
        (dpre0 * cw_g[:, None]).sum(dim=0),
    ), dim=-1).to(dtype=w0.dtype).contiguous()
    db0 = dpre0.sum(dim=0).to(dtype=b0.dtype).contiguous()
    return dw0, db0, dom, dw1, db1, dw2, db2, dw3, db3, dstd


@_hyena_siren3_gauss_mask_bhl_bwd_op.register_fake
def _(ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, dout_bhl, omega_const):
    return (
        torch.empty_like(w0), torch.empty_like(b0), torch.empty_like(omega_sc),
        torch.empty_like(w1), torch.empty_like(b1),
        torch.empty_like(w2), torch.empty_like(b2),
        torch.empty_like(w3), torch.empty_like(b3),
        torch.empty_like(std_clamped),
    )


def _siren3_gauss_mask_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: torch.Tensor) -> None:
    _ = output
    ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, omega_const, _out_is_bf16 = inputs
    ctx.save_for_backward(ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped)
    ctx.omega_const = float(omega_const)


def _siren3_gauss_mask_bwd_dispatch(ctx: Any, dout_bhl: torch.Tensor | None):
    if dout_bhl is None:
        return (None,) * 15
    ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped = ctx.saved_tensors
    dw0, db0, dom, dw1, db1, dw2, db2, dw3, db3, dstd = _hyena_siren3_gauss_mask_bhl_bwd_op(
        ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, dout_bhl, ctx.omega_const
    )
    return None, None, None, dw0, db0, dom, dw1, db1, dw2, db2, dw3, db3, dstd, None, None


_hyena_siren3_gauss_mask_bhl_fwd_op.register_autograd(
    _siren3_gauss_mask_bwd_dispatch, setup_context=_siren3_gauss_mask_setup_ctx
)


def _siren3_gauss_mask_fwd_autocast(
    ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, omega_const, out_is_bf16
):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_siren3_gauss_mask_bhl_fwd_op(
            ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, omega_const, out_is_bf16
        )


def _siren3_gauss_mask_bwd_autocast(
    ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, dout_bhl, omega_const
):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena_siren3_gauss_mask_bhl_bwd_op(
            ct, ch, cw, w0, b0, omega_sc, w1, b1, w2, b2, w3, b3, std_clamped, dout_bhl, omega_const
        )


_HYENA_AUTOCAST_LIB.impl("hyena_siren3_gauss_mask_bhl_fwd_v1", _siren3_gauss_mask_fwd_autocast, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena_siren3_gauss_mask_bhl_bwd_v1", _siren3_gauss_mask_bwd_autocast, "AutocastCUDA")


# =============================================================================
# Wave-10 Stage-4 640^2 / 768^2 / >32 HyenaFFTConv2D (1D-RFFT(W) x Toeplitz(H))
# =============================================================================

_HYENA_WAVE10_ENABLED: bool = os.environ.get("SECOND_HYENA_WAVE10", "1") != "0"

_W10_TRITON_CK_CACHE: dict[tuple[Any, ...], Any] = {}
_W10_COMPILED_KERNELS: dict[str, Any] = {}
_W10_DFT1D_TABLE_CACHE: dict[tuple[Any, ...], dict[str, torch.Tensor]] = {}
_W10_PHASE_TABLE_CACHE: dict[tuple[Any, ...], tuple[torch.Tensor, torch.Tensor]] = {}


def _w10_has_triton_hooks() -> bool:
    """Return True if any live Triton launch enter/exit hook is registered."""
    if not _HAS_TRITON:
        return False
    knobs = getattr(triton, "knobs", None)
    rt = getattr(knobs, "runtime", None) if knobs is not None else None
    if rt is None:
        return False
    for attr in ("launch_enter_hook", "launch_exit_hook"):
        h = getattr(rt, attr, None)
        if h is None:
            continue
        calls = getattr(h, "calls", None)
        if calls is not None:
            if len(calls) > 0:
                return True
        elif callable(h):
            return True
    return False


def _w10_fast_triton_launch(
    kernel: Any,
    spec_tag: str,
    cache_key: tuple[Any, ...],
    grid: tuple[int, ...],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    device: torch.device,
    *,
    allow_fast: bool,
) -> Any:
    """Launch Wave-10 Triton kernel via `_W10_TRITON_CK_CACHE` while honoring hooks, compile, and audits."""
    use_fast = allow_fast and (not _w10_has_triton_hooks()) and (not torch.compiler.is_compiling())
    if use_fast:
        entry = _W10_TRITON_CK_CACHE.get(cache_key)
        if entry is not None:
            run_fn, fn_handle, packed_meta = entry
            gx = int(grid[0])
            gy = int(grid[1]) if len(grid) > 1 else 1
            gz = int(grid[2]) if len(grid) > 2 else 1
            stream = torch.cuda.current_stream(device).cuda_stream
            run_fn(gx, gy, gz, stream, fn_handle, packed_meta, None, None, None, *args)
            return None

    ck = kernel[grid](*args, **kwargs)
    if ck is not None:
        _W10_COMPILED_KERNELS[f"{spec_tag}:{cache_key}"] = ck
        if (
            use_fast
            and cache_key not in _W10_TRITON_CK_CACHE
            and hasattr(ck, "run")
            and hasattr(ck, "function")
            and hasattr(ck, "packed_metadata")
        ):
            _W10_TRITON_CK_CACHE[cache_key] = (ck.run, ck.function, ck.packed_metadata)
    return ck


def get_hyena640_compiled_kernels() -> dict[str, Any]:
    """Return all compiled Wave-10 Triton `CompiledKernel` specs observed in this process."""
    return dict(_W10_COMPILED_KERNELS)


def _w10_next_pow2_min16(n: int) -> int:
    p = 16
    while p < n:
        p *= 2
    return p


def _w10_dtype_to_code(dt: torch.dtype) -> int:
    if dt == torch.float32:
        return 0
    if dt == torch.bfloat16:
        return 1
    if dt == torch.float16:
        return 2
    if dt == torch.float64:
        return 3
    return 0


def _w10_code_to_dtype(code: int, fallback: torch.dtype) -> torch.dtype:
    return {0: torch.float32, 1: torch.bfloat16, 2: torch.float16, 3: torch.float64}.get(int(code), fallback)


def _w10_dot_prec_for_dtype(dtype: torch.dtype) -> str:
    return "tf32" if dtype in (torch.bfloat16, torch.float16) else "tf32x3"


def _w10_min_alias_free_fft_len(L: int, K: int, crop: int) -> int:
    """Smallest even FFT length guaranteeing zero circular aliasing on fwd + bwd."""
    need = max(2 * L, K, crop + L, L + K - 1 - crop)
    if need < 2:
        need = 2
    if need % 2 == 1:
        need += 1
    return need


def _w10_select_toeplitz_fw(H: int, W: int, KH: int, KW: int, crop_h: int, crop_w: int) -> int:
    """Return alias-free 1D-W FFT length `FW` for Toeplitz-GEMM path, or `0` for `gridZ`-safe cuFFT fallback."""
    if H <= 0 or W <= 0 or KH <= 0 or KW <= 0:
        return 0
    if crop_h < 0 or crop_w < 0:
        return 0
    if H > 64 or W > 64 or KH > 256 or KW > 128:
        return 0
    FW = _w10_min_alias_free_fft_len(W, KW, crop_w)
    FW_half = FW // 2 + 1
    if FW_half > 128:
        return 0
    return FW


def _w10_get_1d_dft_tables(
    W: int,
    KW: int,
    FW: int,
    crop_w: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Build and cache FP32 1D row-RFFT / IRFFT tables along `W` (exact for any even `FW`)."""
    key = (W, KW, FW, crop_w, device.type, device.index)
    cached = _W10_DFT1D_TABLE_CACHE.get(key)
    if cached is not None:
        return cached

    FW_half = FW // 2 + 1
    W_pad = _w10_next_pow2_min16(W)
    FW_chunk_pad = 64 if FW_half <= 64 else 128
    KW_blk = min(64, _w10_next_pow2_min16(KW))
    KW_chunks = 1 if KW <= 64 else 2
    KW_pad = KW_chunks * KW_blk

    with torch.inference_mode(False), torch.no_grad():
        fw_idx = torch.arange(FW_half, dtype=torch.float64)[None, :]
        fw_col = torch.arange(FW_half, dtype=torch.float64)[:, None]
        alpha = torch.full((FW_half, 1), 2.0, dtype=torch.float64)
        alpha[0, 0] = 1.0
        if FW % 2 == 0:
            alpha[FW // 2, 0] = 1.0

        # x forward 1D RFFT: [W_pad, FW_chunk_pad]
        w_idx = torch.arange(W, dtype=torch.float64)[:, None]
        ang_w = -2.0 * math.pi * w_idx * fw_idx / FW
        Wr_re = torch.zeros((W_pad, FW_chunk_pad), dtype=torch.float32)
        Wr_im = torch.zeros((W_pad, FW_chunk_pad), dtype=torch.float32)
        Wr_re[:W, :FW_half] = torch.cos(ang_w).float()
        Wr_im[:W, :FW_half] = torch.sin(ang_w).float()

        # dy shifted forward 1D RFFT (placed at crop_w): [W_pad, FW_chunk_pad]
        wg_idx = (crop_w + torch.arange(W, dtype=torch.float64))[:, None]
        ang_wg = -2.0 * math.pi * wg_idx * fw_idx / FW
        Wrg_re = torch.zeros((W_pad, FW_chunk_pad), dtype=torch.float32)
        Wrg_im = torch.zeros((W_pad, FW_chunk_pad), dtype=torch.float32)
        Wrg_re[:W, :FW_half] = torch.cos(ang_wg).float()
        Wrg_im[:W, :FW_half] = torch.sin(ang_wg).float()

        # y cropped inverse 1D IRFFT [crop_w : crop_w + W]: [FW_chunk_pad, W_pad]
        wout = torch.arange(crop_w, crop_w + W, dtype=torch.float64)[None, :]
        ang_iw = 2.0 * math.pi * fw_col * wout / FW
        IWr_re = torch.zeros((FW_chunk_pad, W_pad), dtype=torch.float32)
        IWr_im = torch.zeros((FW_chunk_pad, W_pad), dtype=torch.float32)
        IWr_re[:FW_half, :W] = (alpha * torch.cos(ang_iw) / FW).float()
        IWr_im[:FW_half, :W] = (alpha * torch.sin(ang_iw) / FW).float()

        # dx unshifted inverse 1D IRFFT [0 : W]: [FW_chunk_pad, W_pad]
        wout0 = torch.arange(0, W, dtype=torch.float64)[None, :]
        ang_iw0 = 2.0 * math.pi * fw_col * wout0 / FW
        IWr0_re = torch.zeros((FW_chunk_pad, W_pad), dtype=torch.float32)
        IWr0_im = torch.zeros((FW_chunk_pad, W_pad), dtype=torch.float32)
        IWr0_re[:FW_half, :W] = (alpha * torch.cos(ang_iw0) / FW).float()
        IWr0_im[:FW_half, :W] = (alpha * torch.sin(ang_iw0) / FW).float()

        # k forward 1D RFFT: [KW_pad, FW_chunk_pad]
        kw_idx = torch.arange(KW, dtype=torch.float64)[:, None]
        ang_kw = -2.0 * math.pi * kw_idx * fw_idx / FW
        KWr_re = torch.zeros((KW_pad, FW_chunk_pad), dtype=torch.float32)
        KWr_im = torch.zeros((KW_pad, FW_chunk_pad), dtype=torch.float32)
        KWr_re[:KW, :FW_half] = torch.cos(ang_kw).float()
        KWr_im[:KW, :FW_half] = torch.sin(ang_kw).float()

        # dk unshifted inverse 1D IRFFT [0 : KW]: [FW_chunk_pad, KW_pad]
        kw_out = torch.arange(0, KW, dtype=torch.float64)[None, :]
        ang_kiw = 2.0 * math.pi * fw_col * kw_out / FW
        KIWr_re = torch.zeros((FW_chunk_pad, KW_pad), dtype=torch.float32)
        KIWr_im = torch.zeros((FW_chunk_pad, KW_pad), dtype=torch.float32)
        KIWr_re[:FW_half, :KW] = (alpha * torch.cos(ang_kiw) / FW).float()
        KIWr_im[:FW_half, :KW] = (alpha * torch.sin(ang_kiw) / FW).float()

        tables = {
            name: t.contiguous().to(device)
            for name, t in dict(
                Wr_re=Wr_re, Wr_im=Wr_im,
                Wrg_re=Wrg_re, Wrg_im=Wrg_im,
                IWr_re=IWr_re, IWr_im=IWr_im,
                IWr0_re=IWr0_re, IWr0_im=IWr0_im,
                KWr_re=KWr_re, KWr_im=KWr_im,
                KIWr_re=KIWr_re, KIWr_im=KIWr_im,
            ).items()
        }

    if len(_W10_DFT1D_TABLE_CACHE) >= 32:
        _W10_DFT1D_TABLE_CACHE.pop(next(iter(_W10_DFT1D_TABLE_CACHE)))
    _W10_DFT1D_TABLE_CACHE[key] = tables
    return tables


def _w10_get_cufft_bwd_phase(
    FH: int, FW: int, crop_h: int, crop_w: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Phase shift exp(-i 2pi (fh*crop_h/FH + fw*crop_w/FW)) for gridZ-safe cuFFT bwd fallback."""
    key = (FH, FW, crop_h, crop_w, device.type, device.index)
    cached = _W10_PHASE_TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    FW_half = FW // 2 + 1
    with torch.inference_mode(False), torch.no_grad():
        fh = torch.arange(FH, dtype=torch.float64)[:, None]
        fw = torch.arange(FW_half, dtype=torch.float64)[None, :]
        ang = -2.0 * math.pi * (fh * crop_h / FH + fw * crop_w / FW)
        ps_re = torch.cos(ang).float().reshape(-1).contiguous().to(device)
        ps_im = torch.sin(ang).float().reshape(-1).contiguous().to(device)
    if len(_W10_PHASE_TABLE_CACHE) >= 32:
        _W10_PHASE_TABLE_CACHE.pop(next(iter(_W10_PHASE_TABLE_CACHE)))
    _W10_PHASE_TABLE_CACHE[key] = (ps_re, ps_im)
    return ps_re, ps_im


def fftconv2d_640_pytorch(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    """Exact linear 2D spatial FFT-conv + shortcut reference (FP64-preserving for gradcheck!)."""
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    if B == 0 or C == 0 or T == 0 or H == 0 or W == 0:
        return torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    group_size = C // C_k
    k_exp = k if group_size == 1 else k.repeat_interleave(group_size, dim=1)
    FH = _w10_min_alias_free_fft_len(H, KH, crop_h)
    FW = _w10_min_alias_free_fft_len(W, KW, crop_w)
    xf = x.to(dtype=acc_dt)
    kf = k_exp.to(dtype=acc_dt)
    sf = shortcut.to(dtype=acc_dt).view(1, C, 1, 1, 1)
    fx = torch.fft.rfft2(xf, s=(FH, FW), dim=(3, 4))
    fk = torch.fft.rfft2(kf, s=(FH, FW), dim=(2, 3)).unsqueeze(2)
    h_full = torch.fft.irfft2(fx * fk, s=(FH, FW), dim=(3, 4))
    y = h_full[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W] + sf * xf
    return y.to(dtype=x.dtype).contiguous()


def _fftconv2d_640_bwd_pytorch(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact analytical backward for 2D spatial FFT-conv + shortcut (FP64 gradcheck & CPU safe!)."""
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    if B == 0 or C == 0 or T == 0 or H == 0 or W == 0:
        return (
            torch.zeros((B, C, T, H, W), device=x.device, dtype=x.dtype),
            torch.zeros((Bk, C_k, KH, KW), device=k.device, dtype=k.dtype),
            torch.zeros((C,), device=shortcut.device, dtype=shortcut.dtype),
        )
    acc_dt = torch.float64 if x.dtype == torch.float64 else torch.float32
    group_size = C // C_k
    FH = _w10_min_alias_free_fft_len(H, KH, crop_h)
    FW = _w10_min_alias_free_fft_len(W, KW, crop_w)
    xf = x.to(dtype=acc_dt)
    dyf = dy.to(dtype=acc_dt)
    kf = k.to(dtype=acc_dt)
    sf = shortcut.to(dtype=acc_dt).view(1, C, 1, 1, 1)

    dy_pad = dyf.new_zeros((B, C, T, FH, FW))
    dy_pad[:, :, :, crop_h : crop_h + H, crop_w : crop_w + W] = dyf
    G = torch.fft.rfft2(dy_pad, s=(FH, FW), dim=(3, 4))
    X = torch.fft.rfft2(xf, s=(FH, FW), dim=(3, 4))
    k_exp = kf if group_size == 1 else kf.repeat_interleave(group_size, dim=1)
    K = torch.fft.rfft2(k_exp, s=(FH, FW), dim=(2, 3)).unsqueeze(2)

    dx_full = torch.fft.irfft2(G * torch.conj(K), s=(FH, FW), dim=(3, 4))
    dx = dx_full[:, :, :, :H, :W] + sf * dyf

    dK_full = G * torch.conj(X)
    if Bk == 1:
        dK_red = dK_full.view(B, C_k, group_size, T, FH, FW // 2 + 1).sum(dim=(0, 2, 3), keepdim=False).unsqueeze(0)
    else:
        dK_red = dK_full.view(B, C_k, group_size, T, FH, FW // 2 + 1).sum(dim=(2, 3), keepdim=False)
    dk_full = torch.fft.irfft2(dK_red, s=(FH, FW), dim=(2, 3))
    dk = dk_full[:, :, :KH, :KW]

    ds = (dyf * xf).sum(dim=(0, 2, 3, 4))
    return (
        dx.to(dtype=x.dtype).contiguous(),
        dk.to(dtype=k.dtype).contiguous(),
        ds.to(dtype=shortcut.dtype).contiguous(),
    )


if _HAS_TRITON:

    @triton.jit
    def _w10_crop_cast_safe_kernel(
        src_ptr,                        # [N_frames, FH, FW]
        dst_ptr,                        # [N_frames, H_out, W_out]
        FH, FW, crop_h, crop_w, H_out, W_out, n_w_tiles,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """gridZ-safe 2D crop+cast: `grid = (N_frames, n_h * n_w)` -> supports up to 2^31-1 frames!"""
        pid_f = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1)
        pid_h = pid_hw // n_w_tiles
        pid_w = pid_hw % n_w_tiles
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        m = (h_offs[:, None] < H_out) & (w_offs[None, :] < W_out)
        FH64 = tl.full((), FH, tl.int64)
        FW64 = tl.full((), FW, tl.int64)
        HO64 = tl.full((), H_out, tl.int64)
        WO64 = tl.full((), W_out, tl.int64)
        ch64 = tl.full((), crop_h, tl.int64)
        cw64 = tl.full((), crop_w, tl.int64)
        src_base = pid_f * FH64 * FW64
        dst_base = pid_f * HO64 * WO64
        val = tl.load(
            src_ptr + src_base + (h_offs[:, None].to(tl.int64) + ch64) * FW64 + (w_offs[None, :].to(tl.int64) + cw64),
            mask=m,
            other=0.0,
        )
        tl.store(
            dst_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            val,
            mask=m,
        )

    @triton.jit
    def _w10_crop_cast_add_shortcut_safe_kernel(
        src_ptr,                        # [N_frames, FH, FW] FP32
        add_ptr,                        # [N_frames, H_out, W_out]
        sc_ptr,                         # [C]
        dst_ptr,                        # [N_frames, H_out, W_out]
        C, T, FH, FW, crop_h, crop_w, H_out, W_out, n_w_tiles,
        BLOCK_H: tl.constexpr,
        BLOCK_W: tl.constexpr,
    ):
        """gridZ-safe 2D crop+cast+`s_c * add`: `grid = (N_frames, n_h * n_w)` -> supports up to 2^31-1 frames!"""
        pid_f = tl.program_id(0).to(tl.int64)
        pid_hw = tl.program_id(1)
        pid_h = pid_hw // n_w_tiles
        pid_w = pid_hw % n_w_tiles
        h_offs = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
        w_offs = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        m = (h_offs[:, None] < H_out) & (w_offs[None, :] < W_out)
        FH64 = tl.full((), FH, tl.int64)
        FW64 = tl.full((), FW, tl.int64)
        HO64 = tl.full((), H_out, tl.int64)
        WO64 = tl.full((), W_out, tl.int64)
        C64 = tl.full((), C, tl.int64)
        T64 = tl.full((), T, tl.int64)
        ch64 = tl.full((), crop_h, tl.int64)
        cw64 = tl.full((), crop_w, tl.int64)
        c = (pid_f // T64) % C64
        s_c = tl.load(sc_ptr + c).to(tl.float32)

        src_base = pid_f * FH64 * FW64
        dst_base = pid_f * HO64 * WO64
        val = tl.load(
            src_ptr + src_base + (h_offs[:, None].to(tl.int64) + ch64) * FW64 + (w_offs[None, :].to(tl.int64) + cw64),
            mask=m,
            other=0.0,
        ).to(tl.float32)
        add_v = tl.load(
            add_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            mask=m,
            other=0.0,
        ).to(tl.float32)
        tl.store(
            dst_ptr + dst_base + h_offs[:, None].to(tl.int64) * WO64 + w_offs[None, :].to(tl.int64),
            val + s_c * add_v,
            mask=m,
        )

    @triton.jit
    def _w10_cufft_cmul_2d_fwd_safe_kernel(
        xs_ri_ptr, ks_ri_ptr, ys_ri_ptr,
        B, C, C_k, T, M,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        M64 = tl.full((), M, tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_count = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_count = B

        k_off = ((b0 * Ck64 + ck) * M64 + m_offs) * 2
        kr = tl.load(ks_ri_ptr + k_off, mask=m_mask, other=0.0).to(tl.float32)
        ki = tl.load(ks_ri_ptr + k_off + 1, mask=m_mask, other=0.0).to(tl.float32)

        for bi in range(0, b_count):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * M64
                for t in range(0, T):
                    t64 = tl.full((), 1, tl.int64) * t
                    x_off = (bc_base + t64 * M64 + m_offs) * 2
                    xr = tl.load(xs_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    xi = tl.load(xs_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    tl.store(ys_ri_ptr + x_off, xr * kr - xi * ki, mask=m_mask)
                    tl.store(ys_ri_ptr + x_off + 1, xr * ki + xi * kr, mask=m_mask)

    @triton.jit
    def _w10_cufft_cmul_2d_bwd_safe_kernel(
        xs_ri_ptr, ks_ri_ptr, dys_ri_ptr,
        Ps_re_ptr, Ps_im_ptr,
        dxs_ri_ptr, dks_ri_ptr,
        B, C, C_k, T, M,
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_bck = tl.program_id(1).to(tl.int64)
        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M).to(tl.int64)
        m_mask = m_offs < M
        M64 = tl.full((), M, tl.int64)
        T64 = tl.full((), T, tl.int64)
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)

        if FILM_BATCHED:
            b0 = pid_bck // Ck64
            ck = pid_bck % Ck64
            b_count = 1
        else:
            b0 = tl.full((), 0, tl.int64)
            ck = pid_bck
            b_count = B

        Psr = tl.load(Ps_re_ptr + m_offs, mask=m_mask, other=1.0).to(tl.float32)
        Psi = tl.load(Ps_im_ptr + m_offs, mask=m_mask, other=0.0).to(tl.float32)
        k_off = ((b0 * Ck64 + ck) * M64 + m_offs) * 2
        kr = tl.load(ks_ri_ptr + k_off, mask=m_mask, other=0.0).to(tl.float32)
        ki = tl.load(ks_ri_ptr + k_off + 1, mask=m_mask, other=0.0).to(tl.float32)

        dkr_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        dki_acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

        for bi in range(0, b_count):
            b = b0 + tl.full((), 1, tl.int64) * bi
            for g in range(0, GROUP_SIZE):
                c = ck * GROUP_SIZE + tl.full((), 1, tl.int64) * g
                bc_base = (b * C64 + c) * T64 * M64
                for t in range(0, T):
                    t64 = tl.full((), 1, tl.int64) * t
                    x_off = (bc_base + t64 * M64 + m_offs) * 2
                    xr = tl.load(xs_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    xi = tl.load(xs_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    dyr_raw = tl.load(dys_ri_ptr + x_off, mask=m_mask, other=0.0).to(tl.float32)
                    dyi_raw = tl.load(dys_ri_ptr + x_off + 1, mask=m_mask, other=0.0).to(tl.float32)
                    gr = dyr_raw * Psr - dyi_raw * Psi
                    gi = dyr_raw * Psi + dyi_raw * Psr
                    tl.store(dxs_ri_ptr + x_off, gr * kr + gi * ki, mask=m_mask)
                    tl.store(dxs_ri_ptr + x_off + 1, gi * kr - gr * ki, mask=m_mask)
                    dkr_acc += gr * xr + gi * xi
                    dki_acc += gi * xr - gr * xi

        tl.store(dks_ri_ptr + k_off, dkr_acc, mask=m_mask)
        tl.store(dks_ri_ptr + k_off + 1, dki_acc, mask=m_mask)

    @triton.jit
    def _w10_rfft1d_k_kernel(
        k_ptr,                          # [N_k, KH, KW]
        KWr_re_ptr, KWr_im_ptr,         # [KW_PAD, FW_CHUNK_PAD] FP32
        Kr_ptr, Ki_ptr,                 # [N_k, FW_HALF, KH] FP32
        KH: tl.constexpr, KW: tl.constexpr,
        KW_BLK: tl.constexpr, KW_CHUNKS: tl.constexpr,
        FW_HALF: tl.constexpr, FW_CHUNK_PAD: tl.constexpr,
        BLOCK_KH: tl.constexpr,         # 16 or 32
        BLOCK_FW: tl.constexpr,         # 32
        PREC: tl.constexpr,
    ):
        """Pure-Triton 1D row-RFFT of spatial kernel `k [N_k, KH, KW]` -> `[N_k, FW_HALF, KH]`."""
        pid_kh = tl.program_id(0).to(tl.int64)
        pid_fw = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)

        kh_offs = pid_kh * BLOCK_KH + tl.arange(0, BLOCK_KH)
        fw_offs = pid_fw * BLOCK_FW + tl.arange(0, BLOCK_FW)
        km_h = kh_offs < KH
        fm = fw_offs < FW_HALF
        w_local = tl.arange(0, KW_BLK)

        k_base = pid_k * (KH * KW)
        acc_r = tl.zeros((BLOCK_KH, BLOCK_FW), dtype=tl.float32)
        acc_i = tl.zeros((BLOCK_KH, BLOCK_FW), dtype=tl.float32)
        for wc in range(0, KW_CHUNKS):
            w_idx = wc * KW_BLK + w_local
            km = km_h[:, None] & (w_idx[None, :] < KW)
            kt = tl.load(k_ptr + k_base + kh_offs[:, None] * KW + w_idx[None, :], mask=km, other=0.0).to(tl.float32)
            Wr_r = tl.load(KWr_re_ptr + w_idx[:, None] * FW_CHUNK_PAD + fw_offs[None, :], mask=fm[None, :], other=0.0)
            Wr_i = tl.load(KWr_im_ptr + w_idx[:, None] * FW_CHUNK_PAD + fw_offs[None, :], mask=fm[None, :], other=0.0)
            acc_r += tl.dot(kt, Wr_r, input_precision=PREC)
            acc_i += tl.dot(kt, Wr_i, input_precision=PREC)

        out_base = pid_k * (FW_HALF * KH)
        out_off = out_base + fw_offs[:, None].to(tl.int64) * KH + kh_offs[None, :]
        om = fm[:, None] & km_h[None, :]
        tl.store(Kr_ptr + out_off, tl.trans(acc_r), mask=om)
        tl.store(Ki_ptr + out_off, tl.trans(acc_i), mask=om)

    @triton.jit
    def _w10_rfft1d_pack_kernel(
        x_ptr,                          # [B, C, T, H, W] contiguous
        Wr_re_ptr, Wr_im_ptr,           # [W_PAD, FW_CHUNK_PAD] FP32
        Xr_ptr, Xi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        B, C, C_k, T, k_start, P,
        H: tl.constexpr, W: tl.constexpr, W_PAD: tl.constexpr,
        FW_HALF: tl.constexpr, FW_CHUNK_PAD: tl.constexpr,
        BLOCK_FW: tl.constexpr,         # 16
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_P: tl.constexpr,          # 32
        PREC: tl.constexpr,
    ):
        """High-occupancy 1D-RFFT along `W` + coalesced pack along `P` (`gridZ = cdiv(FW_HALF, 16) <= 8`)."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_kh = tl.program_id(1).to(tl.int64)
        pid_fw = tl.program_id(2).to(tl.int64)
        k_local = pid_kh // H
        h = pid_kh % H
        k_idx = k_start + k_local

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        pm = p_offs < P
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        T64 = tl.full((), T, tl.int64)
        HW64 = tl.full((), H * W, tl.int64)
        P64 = tl.full((), P, tl.int64)

        if FILM_BATCHED:
            b = tl.full((BLOCK_P,), 0, tl.int64) + (k_idx // Ck64)
            ck = k_idx % Ck64
            g = p_offs // T64
            t = p_offs % T64
        else:
            ck = k_idx
            GT = GROUP_SIZE * T64
            b = p_offs // GT
            rem = p_offs % GT
            g = rem // T64
            t = rem % T64
        c = ck * GROUP_SIZE + g

        w_offs = tl.arange(0, W_PAD)
        fw_offs = pid_fw * BLOCK_FW + tl.arange(0, BLOCK_FW)
        fm = fw_offs < FW_HALF

        base_p = ((b * C64 + c) * T64 + t) * HW64 + h * W
        xm = pm[:, None] & (w_offs[None, :] < W)
        x_tile = tl.load(x_ptr + base_p[:, None] + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Wr_r = tl.load(Wr_re_ptr + w_offs[:, None] * FW_CHUNK_PAD + fw_offs[None, :], mask=fm[None, :], other=0.0)
        Wr_i = tl.load(Wr_im_ptr + w_offs[:, None] * FW_CHUNK_PAD + fw_offs[None, :], mask=fm[None, :], other=0.0)
        xr = tl.trans(tl.dot(x_tile, Wr_r, input_precision=PREC))
        xi = tl.trans(tl.dot(x_tile, Wr_i, input_precision=PREC))

        out_base = (k_local * FW_HALF * H + h) * P64
        out_off = out_base + fw_offs[:, None].to(tl.int64) * (H * P64) + p_offs[None, :]
        om = fm[:, None] & pm[None, :]
        tl.store(Xr_ptr + out_off, xr, mask=om)
        tl.store(Xi_ptr + out_off, xi, mask=om)

    @triton.jit
    def _w10_toeplitz_bmm_complex_kernel(
        Kr_ptr, Ki_ptr,                 # [N_k, FW_HALF, KH] FP32
        Xr_ptr, Xi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        Yr_ptr, Yi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        P, k_start,
        H: tl.constexpr, KH: tl.constexpr, CROP_H: tl.constexpr,
        H_PAD: tl.constexpr,
        FW_HALF: tl.constexpr,
        BLOCK_P: tl.constexpr,          # 16, 32, or 64
        CONJ_T: tl.constexpr,           # False -> T @ X (fwd), True -> T^H @ G (bwd dx)
        PREC: tl.constexpr,
    ):
        """Exact height-axis Toeplitz complex GEMM `[H, H] @ [H, BLOCK_P]` (zero height aliasing!)."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_kfw = tl.program_id(1).to(tl.int64)
        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        pm = p_offs < P
        P64 = tl.full((), P, tl.int64)

        h_offs = tl.arange(0, H_PAD)
        u_offs = tl.arange(0, H_PAD)
        if CONJ_T:
            lag = CROP_H + u_offs[None, :] - h_offs[:, None]
        else:
            lag = CROP_H + h_offs[:, None] - u_offs[None, :]
        tm = (h_offs[:, None] < H) & (u_offs[None, :] < H) & (lag >= 0) & (lag < KH)
        k_base = (tl.full((), k_start, tl.int64) * FW_HALF + pid_kfw) * KH
        Tr = tl.load(Kr_ptr + k_base + lag.to(tl.int64), mask=tm, other=0.0).to(tl.float32)
        Ti = tl.load(Ki_ptr + k_base + lag.to(tl.int64), mask=tm, other=0.0).to(tl.float32)
        if CONJ_T:
            Ti = -Ti

        x_base = pid_kfw * (H * P64)
        xm = (u_offs[:, None] < H) & pm[None, :]
        Xr = tl.load(Xr_ptr + x_base + u_offs[:, None].to(tl.int64) * P64 + p_offs[None, :], mask=xm, other=0.0).to(tl.float32)
        Xi = tl.load(Xi_ptr + x_base + u_offs[:, None].to(tl.int64) * P64 + p_offs[None, :], mask=xm, other=0.0).to(tl.float32)

        Yr = tl.dot(Tr, Xr, input_precision=PREC) - tl.dot(Ti, Xi, input_precision=PREC)
        Yi = tl.dot(Tr, Xi, input_precision=PREC) + tl.dot(Ti, Xr, input_precision=PREC)
        ym = (h_offs[:, None] < H) & pm[None, :]
        tl.store(Yr_ptr + x_base + h_offs[:, None].to(tl.int64) * P64 + p_offs[None, :], Yr, mask=ym)
        tl.store(Yi_ptr + x_base + h_offs[:, None].to(tl.int64) * P64 + p_offs[None, :], Yi, mask=ym)

    @triton.jit
    def _w10_irfft1d_unpack_shortcut_kernel(
        Yr_ptr, Yi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        add_ptr,                        # [B, C, T, H, W] (x in fwd, dy in bwd)
        sc_ptr,                         # [C]
        IWr_re_ptr, IWr_im_ptr,         # [FW_CHUNK_PAD, W_PAD] FP32
        out_ptr,                        # [B, C, T, H, W]
        B, C, C_k, T, k_start, P,
        H: tl.constexpr, W: tl.constexpr, W_PAD: tl.constexpr,
        FW_HALF: tl.constexpr,
        N_FW_CHUNKS: tl.constexpr,      # cdiv(FW_HALF, 64)
        GROUP_SIZE: tl.constexpr,
        FILM_BATCHED: tl.constexpr,
        BLOCK_P: tl.constexpr,          # 16 or 32
        PREC: tl.constexpr,
    ):
        """1D IRFFT along `W` + unpack to `[B, C, T, H, W]` + fused `+ s_c * add`."""
        pid_p = tl.program_id(0).to(tl.int64)
        pid_kh = tl.program_id(1).to(tl.int64)
        k_local = pid_kh // H
        h = pid_kh % H
        k_idx = k_start + k_local

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        pm = p_offs < P
        C64 = tl.full((), C, tl.int64)
        Ck64 = tl.full((), C_k, tl.int64)
        T64 = tl.full((), T, tl.int64)
        HW64 = tl.full((), H * W, tl.int64)
        P64 = tl.full((), P, tl.int64)

        if FILM_BATCHED:
            b = tl.full((BLOCK_P,), 0, tl.int64) + (k_idx // Ck64)
            ck = k_idx % Ck64
            g = p_offs // T64
            t = p_offs % T64
        else:
            ck = k_idx
            GT = GROUP_SIZE * T64
            b = p_offs // GT
            rem = p_offs % GT
            g = rem // T64
            t = rem % T64
        c = ck * GROUP_SIZE + g

        w_offs = tl.arange(0, W_PAD)
        fw64 = tl.arange(0, 64)
        in_base = (k_local * FW_HALF * H + h) * P64
        y_acc = tl.zeros((BLOCK_P, W_PAD), dtype=tl.float32)

        for fc in range(0, N_FW_CHUNKS):
            fw_offs = fc * 64 + fw64
            fm = fw_offs < FW_HALF
            in_off = in_base + fw_offs[:, None].to(tl.int64) * (H * P64) + p_offs[None, :]
            im = fm[:, None] & pm[None, :]
            yr = tl.trans(tl.load(Yr_ptr + in_off, mask=im, other=0.0).to(tl.float32))
            yi = tl.trans(tl.load(Yi_ptr + in_off, mask=im, other=0.0).to(tl.float32))
            IWr_r = tl.load(IWr_re_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :], mask=fm[:, None], other=0.0)
            IWr_i = tl.load(IWr_im_ptr + fw_offs[:, None] * W_PAD + w_offs[None, :], mask=fm[:, None], other=0.0)
            y_acc += tl.dot(yr, IWr_r, input_precision=PREC) - tl.dot(yi, IWr_i, input_precision=PREC)

        base_p = ((b * C64 + c) * T64 + t) * HW64 + h * W
        xm = pm[:, None] & (w_offs[None, :] < W)
        add_tile = tl.load(add_ptr + base_p[:, None] + w_offs[None, :], mask=xm, other=0.0).to(tl.float32)
        s_c = tl.load(sc_ptr + c, mask=pm, other=0.0).to(tl.float32)
        tl.store(out_ptr + base_p[:, None] + w_offs[None, :], y_acc + s_c[:, None] * add_tile, mask=xm)

    @triton.jit
    def _w10_toeplitz_dk_gemm_kernel(
        Gr_ptr, Gi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        Xr_ptr, Xi_ptr,                 # [K_CHUNK, FW_HALF, H, P]
        dTr_ptr, dTi_ptr,               # [K_CHUNK, FW_HALF, H, H] FP32
        P,
        H: tl.constexpr,
        H_PAD: tl.constexpr,
        BLOCK_P: tl.constexpr,          # 32 or 64
        PREC: tl.constexpr,
    ):
        """Zero-atomic `dT = G @ X^H` (`[H, P] @ [P, H] -> [H, H]`) with `0` spills!"""
        pid_kfw = tl.program_id(0).to(tl.int64)
        P64 = tl.full((), P, tl.int64)
        h_offs = tl.arange(0, H_PAD)
        hm = h_offs < H
        base = pid_kfw * (H * P64)

        dTr = tl.zeros((H_PAD, H_PAD), dtype=tl.float32)
        dTi = tl.zeros((H_PAD, H_PAD), dtype=tl.float32)
        for p0 in range(0, P, BLOCK_P):
            p_offs = p0 + tl.arange(0, BLOCK_P).to(tl.int64)
            m = hm[:, None] & (p_offs[None, :] < P64)
            off = base + h_offs[:, None].to(tl.int64) * P64 + p_offs[None, :]
            Gr = tl.load(Gr_ptr + off, mask=m, other=0.0).to(tl.float32)
            Gi = tl.load(Gi_ptr + off, mask=m, other=0.0).to(tl.float32)
            Xr = tl.load(Xr_ptr + off, mask=m, other=0.0).to(tl.float32)
            Xi = tl.load(Xi_ptr + off, mask=m, other=0.0).to(tl.float32)
            Xr_t = tl.trans(Xr)
            Xi_t = tl.trans(Xi)
            dTr += tl.dot(Gr, Xr_t, input_precision=PREC) + tl.dot(Gi, Xi_t, input_precision=PREC)
            dTi += tl.dot(Gi, Xr_t, input_precision=PREC) - tl.dot(Gr, Xi_t, input_precision=PREC)

        om = hm[:, None] & hm[None, :]
        o_base = pid_kfw * (H * H)
        tl.store(dTr_ptr + o_base + h_offs[:, None] * H + h_offs[None, :], dTr, mask=om)
        tl.store(dTi_ptr + o_base + h_offs[:, None] * H + h_offs[None, :], dTi, mask=om)

    @triton.jit
    def _w10_toeplitz_diag_reduce_kernel(
        dTr_ptr, dTi_ptr,               # [K_CHUNK, FW_HALF, H, H] FP32
        dKr_ptr, dKi_ptr,               # [N_k, KH, FW_HALF] FP32
        k_start,
        H: tl.constexpr, KH: tl.constexpr, CROP_H: tl.constexpr,
        H_PAD: tl.constexpr,
        FW_HALF: tl.constexpr,
        BLOCK_M: tl.constexpr,          # 32
    ):
        """Exact Toeplitz diagonal sum `dK_tilde[k, m, fw] = sum_{h} dT[k, fw, h, crop_h + h - m]` (0 spills!)."""
        pid_m = tl.program_id(0).to(tl.int64)
        pid_kfw = tl.program_id(1).to(tl.int64)
        k_local = pid_kfw // FW_HALF
        fw = pid_kfw % FW_HALF
        k_idx = tl.full((), k_start, tl.int64) + k_local

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        mm = m_offs < KH
        h_offs = tl.arange(0, H_PAD)
        hm = h_offs < H
        u_idx = CROP_H + h_offs[None, :] - m_offs[:, None]
        valid = mm[:, None] & hm[None, :] & (u_idx >= 0) & (u_idx < H)
        u_safe = tl.where(valid, u_idx, 0)
        t_base = pid_kfw * (H * H)
        t_off = t_base + h_offs[None, :].to(tl.int64) * H + u_safe.to(tl.int64)
        vr = tl.sum(tl.load(dTr_ptr + t_off, mask=valid, other=0.0), axis=1)
        vi = tl.sum(tl.load(dTi_ptr + t_off, mask=valid, other=0.0), axis=1)

        out_off = k_idx * (KH * FW_HALF) + m_offs.to(tl.int64) * FW_HALF + fw
        tl.store(dKr_ptr + out_off, vr, mask=mm)
        tl.store(dKi_ptr + out_off, vi, mask=mm)

    @triton.jit
    def _w10_irfft1d_dk_kernel(
        dKr_ptr, dKi_ptr,               # [N_k, KH, FW_HALF] FP32
        KIWr_re_ptr, KIWr_im_ptr,       # [FW_CHUNK_PAD, KW_PAD] FP32
        dk_ptr,                         # [N_k, KH, KW]
        KH: tl.constexpr, KW: tl.constexpr,
        KW_BLK: tl.constexpr, KW_CHUNKS: tl.constexpr,
        FW_HALF: tl.constexpr,
        N_FW_CHUNKS: tl.constexpr,      # cdiv(FW_HALF, 64)
        BLOCK_KH: tl.constexpr,         # 16 or 32
        PREC: tl.constexpr,
    ):
        """Pure-Triton 1D IRFFT along `W` -> `dk [N_k, KH, KW]` (zero cuFFT, zero complex tensors!)."""
        pid_kh = tl.program_id(0).to(tl.int64)
        pid_wc = tl.program_id(1).to(tl.int64)
        pid_k = tl.program_id(2).to(tl.int64)

        kh_offs = pid_kh * BLOCK_KH + tl.arange(0, BLOCK_KH)
        w_idx = pid_wc * KW_BLK + tl.arange(0, KW_BLK)
        km_h = kh_offs < KH
        wm = w_idx < KW
        KW_PAD: tl.constexpr = KW_CHUNKS * KW_BLK
        fw64 = tl.arange(0, 64)

        in_base = pid_k * (KH * FW_HALF)
        acc = tl.zeros((BLOCK_KH, KW_BLK), dtype=tl.float32)
        for fc in range(0, N_FW_CHUNKS):
            fw_offs = fc * 64 + fw64
            fm = fw_offs < FW_HALF
            in_m = km_h[:, None] & fm[None, :]
            in_off = in_base + kh_offs[:, None].to(tl.int64) * FW_HALF + fw_offs[None, :]
            dkr = tl.load(dKr_ptr + in_off, mask=in_m, other=0.0)
            dki = tl.load(dKi_ptr + in_off, mask=in_m, other=0.0)
            IWr_r = tl.load(KIWr_re_ptr + fw_offs[:, None] * KW_PAD + w_idx[None, :], mask=fm[:, None], other=0.0)
            IWr_i = tl.load(KIWr_im_ptr + fw_offs[:, None] * KW_PAD + w_idx[None, :], mask=fm[:, None], other=0.0)
            acc += tl.dot(dkr, IWr_r, input_precision=PREC) - tl.dot(dki, IWr_i, input_precision=PREC)

        out_base = pid_k * (KH * KW)
        tl.store(dk_ptr + out_base + kh_offs[:, None] * KW + w_idx[None, :], acc, mask=km_h[:, None] & wm[None, :])

    @triton.jit
    def _w10_ds_reduce_kernel(
        x_ptr, dy_ptr,                  # [B, C, T, H, W] contiguous
        ds_part_ptr,                    # [C, N_SPLITS] FP32
        B, C, THW, n_splits,
        BLOCK_E: tl.constexpr,          # 1024
    ):
        """Zero-atomic deterministic `ds[c] = sum_{b,t,h,w} dy * x` (`grid = (C, n_splits)`)."""
        c = tl.program_id(0).to(tl.int64)
        sp = tl.program_id(1).to(tl.int64)
        C64 = tl.full((), C, tl.int64)
        THW64 = tl.full((), THW, tl.int64)
        total = tl.full((), B, tl.int64) * THW64
        per_s = (total + n_splits - 1) // n_splits
        e_start = sp * per_s
        e_end = tl.minimum(e_start + per_s, total)

        acc = tl.zeros((BLOCK_E,), dtype=tl.float32)
        offs = tl.arange(0, BLOCK_E).to(tl.int64)
        for e0 in range(e_start, e_end, BLOCK_E):
            e = e0 + offs
            em = e < e_end
            b = e // THW64
            rem = e % THW64
            idx = (b * C64 + c) * THW64 + rem
            xv = tl.load(x_ptr + idx, mask=em, other=0.0).to(tl.float32)
            dv = tl.load(dy_ptr + idx, mask=em, other=0.0).to(tl.float32)
            acc += xv * dv
        tl.store(ds_part_ptr + c * tl.full((), n_splits, tl.int64) + sp, tl.sum(acc))


def _w10_choose_k_chunk(N_k: int, FW_half: int, H: int, P: int, elem_bytes: int) -> int:
    """Choose `K_CHUNK` targeting <= ~256 MiB per 2-buffer complex workspace while saturating B300 SMs."""
    per_k_bytes = max(1, FW_half * H * P * elem_bytes * 4)
    target_bytes = 260 * 1024 * 1024
    max_chunk = max(1, target_bytes // per_k_bytes)
    chunk = 1
    while chunk * 2 <= min(N_k, max_chunk, 32):
        chunk *= 2
    return min(N_k, max(1, chunk))


def _w10_launch_rfft1d_k(
    kc: torch.Tensor,
    FW: int,
    tab: dict[str, torch.Tensor],
    prec: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    Bk, C_k, KH, KW = kc.shape
    N_k = Bk * C_k
    dev = kc.device
    FW_half = FW // 2 + 1
    FW_chunk_pad = 64 if FW_half <= 64 else 128
    KW_blk = min(64, _w10_next_pow2_min16(KW))
    KW_chunks = 1 if KW <= 64 else 2

    Kr = torch.empty((N_k, FW_half, KH), device=dev, dtype=torch.float32)
    Ki = torch.empty((N_k, FW_half, KH), device=dev, dtype=torch.float32)
    t_args = (kc.view(N_k, KH, KW), tab["KWr_re"], tab["KWr_im"], Kr, Ki)
    allow = all(t.data_ptr() % 16 == 0 for t in t_args)
    nw = 8 if prec == "tf32x3" else 4
    bkh = 16 if prec == "tf32x3" else 32
    key = ("rfft1d_k", dev.index, kc.dtype, KH, KW, FW, prec, bkh, nw)
    _w10_fast_triton_launch(
        _w10_rfft1d_k_kernel,
        "rfft1d_k",
        key,
        ((KH + bkh - 1) // bkh, (FW_half + 31) // 32, N_k),
        t_args,
        {
            "KH": KH, "KW": KW, "KW_BLK": KW_blk, "KW_CHUNKS": KW_chunks,
            "FW_HALF": FW_half, "FW_CHUNK_PAD": FW_chunk_pad,
            "BLOCK_KH": bkh, "BLOCK_FW": 32,
            "PREC": prec, "num_warps": nw, "num_stages": 1,
        },
        dev,
        allow_fast=allow,
    )
    return Kr, Ki


def _w10_launch_toeplitz_fwd_from_khat(
    xc: torch.Tensor,
    Kr_all: torch.Tensor,
    Ki_all: torch.Tensor,
    sc: torch.Tensor,
    crop_h: int,
    crop_w: int,
    FW: int,
    C_k: int,
    film_batched: bool,
    tab: dict[str, torch.Tensor],
    prec: str,
) -> torch.Tensor:
    B, C, T, H, W = xc.shape
    N_k = int(Kr_all.shape[0])
    KH = int(Kr_all.shape[2])
    dev = xc.device
    dt = xc.dtype
    group_size = C // C_k
    P = (group_size * T) if film_batched else (B * group_size * T)
    FW_half = FW // 2 + 1
    FW_chunk_pad = 64 if FW_half <= 64 else 128
    N_FW_TILES = (FW_half + 15) // 16
    N_FW_CHUNKS = (FW_half + 63) // 64
    H_PAD = _w10_next_pow2_min16(H)
    W_PAD = _w10_next_pow2_min16(W)

    spec_dt = torch.bfloat16 if dt == torch.bfloat16 else torch.float32
    k_chunk = _w10_choose_k_chunk(N_k, FW_half, H, P, 2 if spec_dt == torch.bfloat16 else 4)

    out = torch.empty_like(xc)
    Xr = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
    Xi = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
    Yr = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
    Yi = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)

    nw = 8 if prec == "tf32x3" else 4
    bp_pack = 32
    bp_bmm = 16 if prec == "tf32x3" else (32 if H_PAD <= 32 else 64)
    bp_unp = 16 if prec == "tf32x3" else 32

    for k0 in range(0, N_k, k_chunk):
        kc_len = min(k_chunk, N_k - k0)

        p1_ptrs = (xc, tab["Wr_re"], tab["Wr_im"], Xr, Xi)
        p1_ints = (B, C, C_k, T, k0, P)
        allow1 = all(t.data_ptr() % 16 == 0 for t in p1_ptrs) and all(v != 1 for v in p1_ints)
        key1 = (
            "rfft1d_pack", dev.index, dt, spec_dt, H, W, FW, group_size, film_batched, prec, bp_pack, nw,
            B % 16 == 0, C % 16 == 0, C_k % 16 == 0, T % 16 == 0, k0 % 16 == 0, P % 16 == 0,
        )
        _w10_fast_triton_launch(
            _w10_rfft1d_pack_kernel,
            "rfft1d_pack",
            key1,
            ((P + bp_pack - 1) // bp_pack, kc_len * H, N_FW_TILES),
            (*p1_ptrs, *p1_ints),
            {
                "H": H, "W": W, "W_PAD": W_PAD,
                "FW_HALF": FW_half, "FW_CHUNK_PAD": FW_chunk_pad, "BLOCK_FW": 16,
                "GROUP_SIZE": group_size, "FILM_BATCHED": film_batched,
                "BLOCK_P": bp_pack, "PREC": prec, "num_warps": nw, "num_stages": 1,
            },
            dev,
            allow_fast=allow1,
        )

        p2_ptrs = (Kr_all, Ki_all, Xr, Xi, Yr, Yi)
        allow2 = all(t.data_ptr() % 16 == 0 for t in p2_ptrs) and (P != 1) and (k0 != 1)
        key2 = ("toeplitz_bmm", dev.index, spec_dt, H, KH, crop_h, FW_half, False, prec, bp_bmm, nw, P % 16 == 0, k0 % 16 == 0)
        _w10_fast_triton_launch(
            _w10_toeplitz_bmm_complex_kernel,
            "toeplitz_bmm",
            key2,
            ((P + bp_bmm - 1) // bp_bmm, kc_len * FW_half),
            (*p2_ptrs, P, k0),
            {
                "H": H, "KH": KH, "CROP_H": crop_h, "H_PAD": H_PAD, "FW_HALF": FW_half,
                "BLOCK_P": bp_bmm, "CONJ_T": False, "PREC": prec, "num_warps": nw, "num_stages": 1,
            },
            dev,
            allow_fast=allow2,
        )

        p3_ptrs = (Yr, Yi, xc, sc, tab["IWr_re"], tab["IWr_im"], out)
        p3_ints = (B, C, C_k, T, k0, P)
        allow3 = all(t.data_ptr() % 16 == 0 for t in p3_ptrs) and all(v != 1 for v in p3_ints)
        key3 = (
            "irfft1d_unpack", dev.index, dt, spec_dt, sc.dtype, H, W, FW, group_size, film_batched, prec, bp_unp, nw,
            B % 16 == 0, C % 16 == 0, C_k % 16 == 0, T % 16 == 0, k0 % 16 == 0, P % 16 == 0,
        )
        _w10_fast_triton_launch(
            _w10_irfft1d_unpack_shortcut_kernel,
            "irfft1d_unpack",
            key3,
            ((P + bp_unp - 1) // bp_unp, kc_len * H),
            (*p3_ptrs, *p3_ints),
            {
                "H": H, "W": W, "W_PAD": W_PAD,
                "FW_HALF": FW_half, "N_FW_CHUNKS": N_FW_CHUNKS,
                "GROUP_SIZE": group_size, "FILM_BATCHED": film_batched,
                "BLOCK_P": bp_unp, "PREC": prec, "num_warps": nw, "num_stages": 1,
            },
            dev,
            allow_fast=allow3,
        )

    return out


@torch.library.custom_op("second_opt::hyena640_crop_cast_safe", mutates_args=())
def _hyena640_crop_cast_safe_op(
    src: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    lead = src.shape[:-2]
    FH, FW = int(src.shape[-2]), int(src.shape[-1])
    out_dt = _w10_code_to_dtype(out_dtype_code, src.dtype)
    N_frames = 1
    for d in lead:
        N_frames *= int(d)
    if N_frames == 0 or h_out == 0 or w_out == 0:
        return torch.empty((*lead, h_out, w_out), device=src.device, dtype=out_dt)
    if not _HAS_TRITON or not src.is_cuda:
        return src[..., crop_h : crop_h + h_out, crop_w : crop_w + w_out].to(dtype=out_dt).contiguous()

    src_3d = src.contiguous().view(N_frames, FH, FW)
    dst = torch.empty((N_frames, h_out, w_out), device=src.device, dtype=out_dt)
    BLOCK_H, BLOCK_W = 16, 64
    n_w = (w_out + BLOCK_W - 1) // BLOCK_W
    n_h = (h_out + BLOCK_H - 1) // BLOCK_H
    allow = (
        src_3d.data_ptr() % 16 == 0
        and dst.data_ptr() % 16 == 0
        and all(v != 1 for v in (FH, FW, crop_h, crop_w, h_out, w_out, n_w))
    )
    key = (
        "crop_cast_safe", src.device.index, src.dtype, out_dt,
        FH % 16 == 0, FW % 16 == 0, crop_h % 16 == 0, crop_w % 16 == 0,
        h_out % 16 == 0, w_out % 16 == 0, n_w % 16 == 0,
    )
    _w10_fast_triton_launch(
        _w10_crop_cast_safe_kernel,
        "crop_cast_safe",
        key,
        (N_frames, n_h * n_w),
        (src_3d, dst, FH, FW, crop_h, crop_w, h_out, w_out, n_w),
        {"BLOCK_H": BLOCK_H, "BLOCK_W": BLOCK_W, "num_warps": 4},
        src.device,
        allow_fast=allow,
    )
    return dst.view(*lead, h_out, w_out)


@_hyena640_crop_cast_safe_op.register_fake
def _hyena640_crop_cast_safe_fake(
    src: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    out_dt = _w10_code_to_dtype(out_dtype_code, src.dtype)
    return torch.empty((*src.shape[:-2], h_out, w_out), device=src.device, dtype=out_dt)


@torch.library.custom_op("second_opt::hyena640_crop_cast_add_shortcut_safe", mutates_args=())
def _hyena640_crop_cast_add_shortcut_safe_op(
    src: torch.Tensor,
    add_src: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    B, C, T, FH, FW = src.shape
    out_dt = _w10_code_to_dtype(out_dtype_code, add_src.dtype)
    N_frames = B * C * T
    if N_frames == 0 or h_out == 0 or w_out == 0:
        return torch.empty((B, C, T, h_out, w_out), device=src.device, dtype=out_dt)
    if not _HAS_TRITON or not src.is_cuda:
        val = src[:, :, :, crop_h : crop_h + h_out, crop_w : crop_w + w_out].float()
        return (val + shortcut.float().view(1, C, 1, 1, 1) * add_src.float()).to(dtype=out_dt).contiguous()

    src_3d = src.contiguous().view(N_frames, FH, FW)
    add_3d = add_src.contiguous().view(N_frames, h_out, w_out)
    sc = shortcut.contiguous()
    dst = torch.empty((N_frames, h_out, w_out), device=src.device, dtype=out_dt)
    BLOCK_H, BLOCK_W = 16, 64
    n_w = (w_out + BLOCK_W - 1) // BLOCK_W
    n_h = (h_out + BLOCK_H - 1) // BLOCK_H
    allow = (
        all(t.data_ptr() % 16 == 0 for t in (src_3d, add_3d, sc, dst))
        and all(v != 1 for v in (C, T, FH, FW, crop_h, crop_w, h_out, w_out, n_w))
    )
    key = (
        "crop_cast_add_safe", src.device.index, src.dtype, add_src.dtype, sc.dtype, out_dt,
        C % 16 == 0, T % 16 == 0, FH % 16 == 0, FW % 16 == 0,
        crop_h % 16 == 0, crop_w % 16 == 0, h_out % 16 == 0, w_out % 16 == 0, n_w % 16 == 0,
    )
    _w10_fast_triton_launch(
        _w10_crop_cast_add_shortcut_safe_kernel,
        "crop_cast_add_safe",
        key,
        (N_frames, n_h * n_w),
        (src_3d, add_3d, sc, dst, C, T, FH, FW, crop_h, crop_w, h_out, w_out, n_w),
        {"BLOCK_H": BLOCK_H, "BLOCK_W": BLOCK_W, "num_warps": 4},
        src.device,
        allow_fast=allow,
    )
    return dst.view(B, C, T, h_out, w_out)


@_hyena640_crop_cast_add_shortcut_safe_op.register_fake
def _hyena640_crop_cast_add_shortcut_safe_fake(
    src: torch.Tensor,
    add_src: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype_code: int,
) -> torch.Tensor:
    B, C, T, _FH, _FW = src.shape
    out_dt = _w10_code_to_dtype(out_dtype_code, add_src.dtype)
    return torch.empty((B, C, T, h_out, w_out), device=src.device, dtype=out_dt)


@torch.library.custom_op("second_opt::hyena640_fftconv2d_fwd", mutates_args=())
def _hyena640_fftconv2d_fwd_op(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    dev = x.device
    dt = x.dtype
    if B == 0 or C == 0 or T == 0 or H == 0 or W == 0:
        return torch.empty((B, C, T, H, W), device=dev, dtype=dt)

    if not _HAS_TRITON or not x.is_cuda or dt not in (torch.bfloat16, torch.float16, torch.float32):
        return fftconv2d_640_pytorch(x, k, shortcut, crop_h, crop_w)

    xc = x.contiguous()
    kc = k.contiguous()
    sc = shortcut.contiguous()
    group_size = C // C_k
    film_batched = Bk > 1
    prec = _w10_dot_prec_for_dtype(dt)

    FW = _w10_select_toeplitz_fw(H, W, KH, KW, crop_h, crop_w)
    if FW > 0:
        tab = _w10_get_1d_dft_tables(W, KW, FW, crop_w, dev)
        Kr_all, Ki_all = _w10_launch_rfft1d_k(kc, FW, tab, prec)
        return _w10_launch_toeplitz_fwd_from_khat(
            xc, Kr_all, Ki_all, sc, crop_h, crop_w, FW, C_k, film_batched, tab, prec
        )

    # Arbitrary spatial size (H > 64 or W > 64 or exotic K/crop): gridZ-safe cuFFT fallback!
    FH = _w10_min_alias_free_fft_len(H, KH, crop_h)
    FW_fb = _w10_min_alias_free_fft_len(W, KW, crop_w)
    FW_half = FW_fb // 2 + 1
    M = FH * FW_half
    xs_ri = torch.view_as_real(torch.fft.rfft2(xc.float(), s=(FH, FW_fb), dim=(3, 4))).contiguous()
    ks_ri = torch.view_as_real(torch.fft.rfft2(kc.float(), s=(FH, FW_fb), dim=(2, 3))).contiguous()
    ys_ri = torch.empty_like(xs_ri)
    BLOCK_M = 256
    n_bck = B * C_k if film_batched else C_k
    allow_cm = all(t.data_ptr() % 16 == 0 for t in (xs_ri, ks_ri, ys_ri)) and all(v != 1 for v in (B, C, C_k, T, M))
    key_cm = (
        "cufft_cmul_fwd", dev.index, group_size, film_batched,
        B % 16 == 0, C % 16 == 0, C_k % 16 == 0, T % 16 == 0, M % 16 == 0,
    )
    _w10_fast_triton_launch(
        _w10_cufft_cmul_2d_fwd_safe_kernel,
        "cufft_cmul_fwd",
        key_cm,
        ((M + BLOCK_M - 1) // BLOCK_M, n_bck),
        (xs_ri, ks_ri, ys_ri, B, C, C_k, T, M),
        {"GROUP_SIZE": group_size, "FILM_BATCHED": film_batched, "BLOCK_M": BLOCK_M, "num_warps": 4},
        dev,
        allow_fast=allow_cm,
    )
    y_full = torch.fft.irfft2(torch.view_as_complex(ys_ri), s=(FH, FW_fb), dim=(3, 4))
    return _hyena640_crop_cast_add_shortcut_safe_op(y_full, xc, sc, crop_h, crop_w, H, W, _w10_dtype_to_code(dt))


@_hyena640_fftconv2d_fwd_op.register_fake
def _hyena640_fftconv2d_fwd_fake(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    return torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)


@torch.library.custom_op("second_opt::hyena640_fftconv2d_bwd", mutates_args=())
def _hyena640_fftconv2d_bwd_op(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, C, T, H, W = x.shape
    Bk, C_k, KH, KW = k.shape
    dev = x.device
    dt = x.dtype
    if B == 0 or C == 0 or T == 0 or H == 0 or W == 0:
        return (
            torch.zeros((B, C, T, H, W), device=dev, dtype=dt),
            torch.zeros((Bk, C_k, KH, KW), device=dev, dtype=k.dtype),
            torch.zeros((C,), device=dev, dtype=shortcut.dtype),
        )

    if not _HAS_TRITON or not x.is_cuda or dt not in (torch.bfloat16, torch.float16, torch.float32):
        return _fftconv2d_640_bwd_pytorch(x, k, shortcut, dy, crop_h, crop_w)

    xc = x.contiguous()
    dyc = (dy if dy.dtype == dt else dy.to(dtype=dt)).contiguous()
    kc = k.contiguous()
    sc = shortcut.contiguous()
    group_size = C // C_k
    film_batched = Bk > 1
    N_k = Bk * C_k
    prec = _w10_dot_prec_for_dtype(dt)

    FW = _w10_select_toeplitz_fw(H, W, KH, KW, crop_h, crop_w)
    if FW > 0:
        tab = _w10_get_1d_dft_tables(W, KW, FW, crop_w, dev)
        Kr_all, Ki_all = _w10_launch_rfft1d_k(kc, FW, tab, prec)

        P = (group_size * T) if film_batched else (B * group_size * T)
        FW_half = FW // 2 + 1
        FW_chunk_pad = 64 if FW_half <= 64 else 128
        N_FW_TILES = (FW_half + 15) // 16
        N_FW_CHUNKS = (FW_half + 63) // 64
        H_PAD = _w10_next_pow2_min16(H)
        W_PAD = _w10_next_pow2_min16(W)

        spec_dt = torch.bfloat16 if dt == torch.bfloat16 else torch.float32
        k_chunk = _w10_choose_k_chunk(N_k, FW_half, H, P, 2 if spec_dt == torch.bfloat16 else 4)

        dx = torch.empty_like(xc)
        dKr_all = torch.empty((N_k, KH, FW_half), device=dev, dtype=torch.float32)
        dKi_all = torch.empty((N_k, KH, FW_half), device=dev, dtype=torch.float32)

        Gr = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
        Gi = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
        Xr = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
        Xi = torch.empty((k_chunk, FW_half, H, P), device=dev, dtype=spec_dt)
        dTr = torch.empty((k_chunk, FW_half, H, H), device=dev, dtype=torch.float32)
        dTi = torch.empty((k_chunk, FW_half, H, H), device=dev, dtype=torch.float32)

        nw = 8 if prec == "tf32x3" else 4
        bp_pack = 32
        bp_bmm = 16 if prec == "tf32x3" else (32 if H_PAD <= 32 else 64)
        bp_dk = 32 if (H_PAD <= 32 or prec == "tf32x3") else 64
        bp_unp = 16 if prec == "tf32x3" else 32
        bkh_ir = 16 if prec == "tf32x3" else 32

        for k0 in range(0, N_k, k_chunk):
            kc_len = min(k_chunk, N_k - k0)
            p_ints = (B, C, C_k, T, k0, P)
            ints_ok = all(v != 1 for v in p_ints)
            div_sig = (B % 16 == 0, C % 16 == 0, C_k % 16 == 0, T % 16 == 0, k0 % 16 == 0, P % 16 == 0)

            g_ptrs = (dyc, tab["Wrg_re"], tab["Wrg_im"], Gr, Gi)
            _w10_fast_triton_launch(
                _w10_rfft1d_pack_kernel,
                "rfft1d_pack",
                ("rfft1d_pack", dev.index, dt, spec_dt, H, W, FW, group_size, film_batched, prec, bp_pack, nw, *div_sig),
                ((P + bp_pack - 1) // bp_pack, kc_len * H, N_FW_TILES),
                (*g_ptrs, *p_ints),
                {
                    "H": H, "W": W, "W_PAD": W_PAD,
                    "FW_HALF": FW_half, "FW_CHUNK_PAD": FW_chunk_pad, "BLOCK_FW": 16,
                    "GROUP_SIZE": group_size, "FILM_BATCHED": film_batched,
                    "BLOCK_P": bp_pack, "PREC": prec, "num_warps": nw, "num_stages": 1,
                },
                dev,
                allow_fast=all(t.data_ptr() % 16 == 0 for t in g_ptrs) and ints_ok,
            )

            x_ptrs = (xc, tab["Wr_re"], tab["Wr_im"], Xr, Xi)
            _w10_fast_triton_launch(
                _w10_rfft1d_pack_kernel,
                "rfft1d_pack",
                ("rfft1d_pack", dev.index, dt, spec_dt, H, W, FW, group_size, film_batched, prec, bp_pack, nw, *div_sig),
                ((P + bp_pack - 1) // bp_pack, kc_len * H, N_FW_TILES),
                (*x_ptrs, *p_ints),
                {
                    "H": H, "W": W, "W_PAD": W_PAD,
                    "FW_HALF": FW_half, "FW_CHUNK_PAD": FW_chunk_pad, "BLOCK_FW": 16,
                    "GROUP_SIZE": group_size, "FILM_BATCHED": film_batched,
                    "BLOCK_P": bp_pack, "PREC": prec, "num_warps": nw, "num_stages": 1,
                },
                dev,
                allow_fast=all(t.data_ptr() % 16 == 0 for t in x_ptrs) and ints_ok,
            )

            dk_ptrs = (Gr, Gi, Xr, Xi, dTr, dTi)
            allow_dk = all(t.data_ptr() % 16 == 0 for t in dk_ptrs) and (P != 1)
            key_dk = ("toeplitz_dk", dev.index, spec_dt, H, prec, bp_dk, nw, P % 16 == 0)
            _w10_fast_triton_launch(
                _w10_toeplitz_dk_gemm_kernel,
                "toeplitz_dk",
                key_dk,
                (kc_len * FW_half,),
                (*dk_ptrs, P),
                {
                    "H": H, "H_PAD": H_PAD,
                    "BLOCK_P": bp_dk, "PREC": prec, "num_warps": nw, "num_stages": 1,
                },
                dev,
                allow_fast=allow_dk,
            )

            dr_ptrs = (dTr, dTi, dKr_all, dKi_all)
            allow_dr = all(t.data_ptr() % 16 == 0 for t in dr_ptrs) and (k0 != 1)
            key_dr = ("toeplitz_diag_reduce", dev.index, H, KH, crop_h, FW_half, k0 % 16 == 0)
            _w10_fast_triton_launch(
                _w10_toeplitz_diag_reduce_kernel,
                "toeplitz_diag_reduce",
                key_dr,
                ((KH + 31) // 32, kc_len * FW_half),
                (*dr_ptrs, k0),
                {
                    "H": H, "KH": KH, "CROP_H": crop_h, "H_PAD": H_PAD,
                    "FW_HALF": FW_half, "BLOCK_M": 32, "num_warps": 4,
                },
                dev,
                allow_fast=allow_dr,
            )

            dx_bmm_ptrs = (Kr_all, Ki_all, Gr, Gi, Xr, Xi)
            allow_bmm = all(t.data_ptr() % 16 == 0 for t in dx_bmm_ptrs) and (P != 1) and (k0 != 1)
            key_bmm = ("toeplitz_bmm", dev.index, spec_dt, H, KH, crop_h, FW_half, True, prec, bp_bmm, nw, P % 16 == 0, k0 % 16 == 0)
            _w10_fast_triton_launch(
                _w10_toeplitz_bmm_complex_kernel,
                "toeplitz_bmm",
                key_bmm,
                ((P + bp_bmm - 1) // bp_bmm, kc_len * FW_half),
                (*dx_bmm_ptrs, P, k0),
                {
                    "H": H, "KH": KH, "CROP_H": crop_h, "H_PAD": H_PAD, "FW_HALF": FW_half,
                    "BLOCK_P": bp_bmm, "CONJ_T": True, "PREC": prec, "num_warps": nw, "num_stages": 1,
                },
                dev,
                allow_fast=allow_bmm,
            )

            u_ptrs = (Xr, Xi, dyc, sc, tab["IWr0_re"], tab["IWr0_im"], dx)
            _w10_fast_triton_launch(
                _w10_irfft1d_unpack_shortcut_kernel,
                "irfft1d_unpack",
                ("irfft1d_unpack", dev.index, dt, spec_dt, sc.dtype, H, W, FW, group_size, film_batched, prec, bp_unp, nw, *div_sig),
                ((P + bp_unp - 1) // bp_unp, kc_len * H),
                (*u_ptrs, *p_ints),
                {
                    "H": H, "W": W, "W_PAD": W_PAD,
                    "FW_HALF": FW_half, "N_FW_CHUNKS": N_FW_CHUNKS,
                    "GROUP_SIZE": group_size, "FILM_BATCHED": film_batched,
                    "BLOCK_P": bp_unp, "PREC": prec, "num_warps": nw, "num_stages": 1,
                },
                dev,
                allow_fast=all(t.data_ptr() % 16 == 0 for t in u_ptrs) and ints_ok,
            )

        KW_blk = min(64, _w10_next_pow2_min16(KW))
        KW_chunks = 1 if KW <= 64 else 2
        dk = torch.empty((N_k, KH, KW), device=dev, dtype=k.dtype)
        ir_ptrs = (dKr_all, dKi_all, tab["KIWr_re"], tab["KIWr_im"], dk)
        key_ir = ("irfft1d_dk", dev.index, k.dtype, KH, KW, FW, prec, bkh_ir, nw)
        _w10_fast_triton_launch(
            _w10_irfft1d_dk_kernel,
            "irfft1d_dk",
            key_ir,
            ((KH + bkh_ir - 1) // bkh_ir, KW_chunks, N_k),
            ir_ptrs,
            {
                "KH": KH, "KW": KW, "KW_BLK": KW_blk, "KW_CHUNKS": KW_chunks,
                "FW_HALF": FW_half, "N_FW_CHUNKS": N_FW_CHUNKS,
                "BLOCK_KH": bkh_ir, "PREC": prec, "num_warps": nw, "num_stages": 1,
            },
            dev,
            allow_fast=all(t.data_ptr() % 16 == 0 for t in ir_ptrs),
        )

        THW = T * H * W
        n_splits = 4 if (B * THW) >= 4096 else 1
        ds_part = torch.empty((C, n_splits), device=dev, dtype=torch.float32)
        ds_ptrs = (xc, dyc, ds_part)
        ds_ints = (B, C, THW, n_splits)
        allow_ds = all(t.data_ptr() % 16 == 0 for t in ds_ptrs) and all(v != 1 for v in ds_ints)
        key_ds = (
            "ds_reduce", dev.index, dt,
            B % 16 == 0, C % 16 == 0, THW % 16 == 0, n_splits % 16 == 0,
        )
        _w10_fast_triton_launch(
            _w10_ds_reduce_kernel,
            "ds_reduce",
            key_ds,
            (C, n_splits),
            (*ds_ptrs, *ds_ints),
            {"BLOCK_E": 1024, "num_warps": 4},
            dev,
            allow_fast=allow_ds,
        )
        ds = (ds_part.sum(dim=1) if n_splits > 1 else ds_part[:, 0]).to(dtype=shortcut.dtype).contiguous()
        return dx, dk.view(Bk, C_k, KH, KW), ds

    # Arbitrary spatial size (H > 64 or W > 64): gridZ-safe cuFFT backward fallback!
    FH = _w10_min_alias_free_fft_len(H, KH, crop_h)
    FW_fb = _w10_min_alias_free_fft_len(W, KW, crop_w)
    FW_half = FW_fb // 2 + 1
    M = FH * FW_half
    ps_re, ps_im = _w10_get_cufft_bwd_phase(FH, FW_fb, crop_h, crop_w, dev)
    xs_ri = torch.view_as_real(torch.fft.rfft2(xc.float(), s=(FH, FW_fb), dim=(3, 4))).contiguous()
    ks_ri = torch.view_as_real(torch.fft.rfft2(kc.float(), s=(FH, FW_fb), dim=(2, 3))).contiguous()
    dys_ri = torch.view_as_real(torch.fft.rfft2(dyc.float(), s=(FH, FW_fb), dim=(3, 4))).contiguous()
    dxs_ri = torch.empty_like(xs_ri)
    dks_ri = torch.empty_like(ks_ri)
    BLOCK_M = 256
    n_bck = B * C_k if film_batched else C_k
    allow_cm = all(t.data_ptr() % 16 == 0 for t in (xs_ri, ks_ri, dys_ri, ps_re, ps_im, dxs_ri, dks_ri)) and all(
        v != 1 for v in (B, C, C_k, T, M)
    )
    key_cm = (
        "cufft_cmul_bwd", dev.index, group_size, film_batched,
        B % 16 == 0, C % 16 == 0, C_k % 16 == 0, T % 16 == 0, M % 16 == 0,
    )
    _w10_fast_triton_launch(
        _w10_cufft_cmul_2d_bwd_safe_kernel,
        "cufft_cmul_bwd",
        key_cm,
        ((M + BLOCK_M - 1) // BLOCK_M, n_bck),
        (xs_ri, ks_ri, dys_ri, ps_re, ps_im, dxs_ri, dks_ri, B, C, C_k, T, M),
        {"GROUP_SIZE": group_size, "FILM_BATCHED": film_batched, "BLOCK_M": BLOCK_M, "num_warps": 4},
        dev,
        allow_fast=allow_cm,
    )
    dx_full = torch.fft.irfft2(torch.view_as_complex(dxs_ri), s=(FH, FW_fb), dim=(3, 4))
    dk_full = torch.fft.irfft2(torch.view_as_complex(dks_ri), s=(FH, FW_fb), dim=(2, 3))
    dx = _hyena640_crop_cast_add_shortcut_safe_op(dx_full, dyc, sc, 0, 0, H, W, _w10_dtype_to_code(dt))
    dk = _hyena640_crop_cast_safe_op(dk_full, 0, 0, KH, KW, _w10_dtype_to_code(k.dtype))
    THW = T * H * W
    n_splits = 4 if (B * THW) >= 4096 else 1
    ds_part = torch.empty((C, n_splits), device=dev, dtype=torch.float32)
    ds_ptrs = (xc, dyc, ds_part)
    ds_ints = (B, C, THW, n_splits)
    _w10_fast_triton_launch(
        _w10_ds_reduce_kernel,
        "ds_reduce",
        ("ds_reduce", dev.index, dt, B % 16 == 0, C % 16 == 0, THW % 16 == 0, n_splits % 16 == 0),
        (C, n_splits),
        (*ds_ptrs, *ds_ints),
        {"BLOCK_E": 1024, "num_warps": 4},
        dev,
        allow_fast=all(t.data_ptr() % 16 == 0 for t in ds_ptrs) and all(v != 1 for v in ds_ints),
    )
    ds = (ds_part.sum(dim=1) if n_splits > 1 else ds_part[:, 0]).to(dtype=shortcut.dtype).contiguous()
    return dx, dk, ds


@_hyena640_fftconv2d_bwd_op.register_fake
def _hyena640_fftconv2d_bwd_fake(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    dy: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format),
        torch.empty(k.shape, device=k.device, dtype=k.dtype, memory_format=torch.contiguous_format),
        torch.empty(shortcut.shape, device=shortcut.device, dtype=shortcut.dtype, memory_format=torch.contiguous_format),
    )


def _hyena640_fftconv2d_setup_ctx(ctx: Any, inputs: tuple[Any, ...], output: Any) -> None:
    x, k, shortcut, crop_h, crop_w = inputs
    ctx.crop_h = int(crop_h)
    ctx.crop_w = int(crop_w)
    ctx.save_for_backward(x, k, shortcut)


def _hyena640_fftconv2d_autograd_bwd(ctx: Any, dy: torch.Tensor | None):
    if dy is None:
        return None, None, None, None, None
    x, k, shortcut = ctx.saved_tensors
    dx, dk, ds = _hyena640_fftconv2d_bwd_op(x, k, shortcut, dy, ctx.crop_h, ctx.crop_w)
    return (
        dx if ctx.needs_input_grad[0] else None,
        dk if ctx.needs_input_grad[1] else None,
        ds if ctx.needs_input_grad[2] else None,
        None,
        None,
    )


_hyena640_fftconv2d_fwd_op.register_autograd(_hyena640_fftconv2d_autograd_bwd, setup_context=_hyena640_fftconv2d_setup_ctx)


@torch.library.custom_op("second_opt::hyena640_fftconv2d_eval_cached", mutates_args=())
def _hyena640_fftconv2d_eval_cached_op(
    x: torch.Tensor,
    Kr: torch.Tensor,
    Ki: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fw: int,
) -> torch.Tensor:
    B, C, T, H, W = x.shape
    C_k, FW_half, KH = int(Kr.shape[0]), int(Kr.shape[1]), int(Kr.shape[2])
    if B == 0 or C == 0 or T == 0 or H == 0 or W == 0:
        return torch.empty((B, C, T, H, W), device=x.device, dtype=x.dtype)
    if not _HAS_TRITON or not x.is_cuda or x.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        K_c = torch.complex(Kr.float(), Ki.float())
        h_idx = torch.arange(H, device=x.device)[:, None]
        u_idx = torch.arange(H, device=x.device)[None, :]
        lag = crop_h + h_idx - u_idx
        valid = (lag >= 0) & (lag < KH)
        lag_safe = lag.clamp(0, KH - 1)
        T_mat = torch.where(valid.view(1, 1, H, H), K_c[:, :, lag_safe], torch.zeros(1, dtype=K_c.dtype, device=x.device))
        group_size = C // C_k
        X_c = torch.fft.rfft(x.float(), n=fw, dim=-1)
        X_p = X_c.view(B, C_k, group_size, T, H, FW_half).permute(1, 5, 4, 0, 2, 3).reshape(C_k, FW_half, H, B * group_size * T)
        Y_p = torch.matmul(T_mat, X_p).view(C_k, FW_half, H, B, group_size, T).permute(3, 0, 4, 5, 2, 1).reshape(B, C, T, H, FW_half)
        y_full = torch.fft.irfft(Y_p, n=fw, dim=-1)
        y = y_full[..., crop_w : crop_w + W] + shortcut.float().view(1, C, 1, 1, 1) * x.float()
        return y.to(dtype=x.dtype).contiguous()

    xc = x.contiguous()
    sc = shortcut.contiguous()
    prec = _w10_dot_prec_for_dtype(x.dtype)
    tab = _w10_get_1d_dft_tables(W, 1, int(fw), int(crop_w), x.device)
    return _w10_launch_toeplitz_fwd_from_khat(
        xc, Kr.contiguous(), Ki.contiguous(), sc, int(crop_h), int(crop_w), int(fw), C_k, False, tab, prec
    )


@_hyena640_fftconv2d_eval_cached_op.register_fake
def _hyena640_fftconv2d_eval_cached_fake(
    x: torch.Tensor,
    Kr: torch.Tensor,
    Ki: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    fw: int,
) -> torch.Tensor:
    return torch.empty(x.shape, device=x.device, dtype=x.dtype, memory_format=torch.contiguous_format)


def _w10_cast_ac(t: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
    return t.to(dtype=dt) if (t.is_cuda and t.is_floating_point() and t.dtype != dt) else t


def _w10_fftconv2d_640_fwd_ac(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, crop_h: int, crop_w: int
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena640_fftconv2d_fwd_op(_w10_cast_ac(x, dt), k, shortcut, crop_h, crop_w)


def _w10_fftconv2d_640_bwd_ac(
    x: torch.Tensor, k: torch.Tensor, shortcut: torch.Tensor, dy: torch.Tensor, crop_h: int, crop_w: int
):
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena640_fftconv2d_bwd_op(x, k, shortcut, dy, crop_h, crop_w)


def _w10_fftconv2d_640_eval_cached_ac(
    x: torch.Tensor, Kr: torch.Tensor, Ki: torch.Tensor,
    shortcut: torch.Tensor, crop_h: int, crop_w: int, fw: int,
) -> torch.Tensor:
    dt = torch.get_autocast_dtype("cuda")
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena640_fftconv2d_eval_cached_op(_w10_cast_ac(x, dt), Kr, Ki, shortcut, crop_h, crop_w, fw)


def _w10_crop_cast_safe_ac(
    src: torch.Tensor, crop_h: int, crop_w: int, h_out: int, w_out: int, out_dtype_code: int
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena640_crop_cast_safe_op(src, crop_h, crop_w, h_out, w_out, out_dtype_code)


def _w10_crop_cast_add_safe_ac(
    src: torch.Tensor, add_src: torch.Tensor, shortcut: torch.Tensor,
    crop_h: int, crop_w: int, h_out: int, w_out: int, out_dtype_code: int,
) -> torch.Tensor:
    with torch.amp.autocast("cuda", enabled=False):
        return _hyena640_crop_cast_add_shortcut_safe_op(src, add_src, shortcut, crop_h, crop_w, h_out, w_out, out_dtype_code)


_HYENA_AUTOCAST_LIB.impl("hyena640_fftconv2d_fwd", _w10_fftconv2d_640_fwd_ac, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena640_fftconv2d_bwd", _w10_fftconv2d_640_bwd_ac, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena640_fftconv2d_eval_cached", _w10_fftconv2d_640_eval_cached_ac, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena640_crop_cast_safe", _w10_crop_cast_safe_ac, "AutocastCUDA")
_HYENA_AUTOCAST_LIB.impl("hyena640_crop_cast_add_shortcut_safe", _w10_crop_cast_add_safe_ac, "AutocastCUDA")


def triton_hyena_fftconv2d_640(
    x: torch.Tensor,
    k: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
) -> torch.Tensor:
    """Exact 1D-RFFT(W) x Column-Toeplitz-GEMM(H) (`H, W <= 64`) + `gridZ`-safe (`>64`) 2D Hyena FFT-conv."""
    return _hyena640_fftconv2d_fwd_op(x, k, shortcut, int(crop_h), int(crop_w))


def triton_crop_cast_safe(
    src: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """`gridZ`-safe 2D crop + cast supporting up to `2^31 - 1` frames."""
    return _hyena640_crop_cast_safe_op(src, int(crop_h), int(crop_w), int(h_out), int(w_out), _w10_dtype_to_code(out_dtype))


def triton_crop_cast_add_shortcut_safe(
    src: torch.Tensor,
    add_src: torch.Tensor,
    shortcut: torch.Tensor,
    crop_h: int,
    crop_w: int,
    h_out: int,
    w_out: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """`gridZ`-safe 2D crop + cast + shortcut supporting up to `2^31 - 1` frames."""
    return _hyena640_crop_cast_add_shortcut_safe_op(
        src, add_src, shortcut, int(crop_h), int(crop_w), int(h_out), int(w_out), _w10_dtype_to_code(out_dtype)
    )


# =============================================================================
# Core HyenaND3D Modules (Reference + B300 Triton Backends)
# =============================================================================


def _first_layer_fp32_linear_pytorch(
    ct: torch.Tensor, ch: torch.Tensor, cw: torch.Tensor, linear: nn.Linear
) -> torch.Tensor:
    """Factorized FP32 first-layer projection W0*c + b0 (immune to autocast & TF32)."""
    dtype = torch.promote_types(linear.weight.dtype, torch.float32)
    w = linear.weight.to(dtype)  # [Hk, 3]
    out = (
        ct.to(dtype)[:, None, None, None] * w[:, 0]
        + ch.to(dtype)[None, :, None, None] * w[:, 1]
        + cw.to(dtype)[None, None, :, None] * w[:, 2]
    )
    if linear.bias is not None:
        out = out + linear.bias.to(dtype)
    return out.reshape(1, -1, w.shape[0])


class BlockDiagonalLearnableOmegaSIREN3D(nn.Module):
    """Joint 3D SIREN kernel MLP with block-diagonal init, learnable per-row omega_0,
    Wang 1/sqrt(T*H*W) output scaling, and identity-initialized FiLM conditioning."""

    def __init__(
        self,
        out_dim: int,
        l_cache: tuple[int, int, int],
        *,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_blocks: int = 8,
        omega_0_min: float = 2.7,
        omega_0_max: float = 32.0,
        off_block_scale: float = 0.1,
        omega_scale_min: float = 1e-2,
        omega_scale_max: float = 2.0,
        film_cond_dim: int | None = None,
        film_hidden_dim: int = 64,
        film_after_pos_embed: bool = True,
        film_weight_decay: float = 5e-3,
        apply_lr_scale: bool = True,
        out_linear_lr_scale: float = 1.0,
        paper_init_fix: bool = False,
    ) -> None:
        super().__init__()
        if len(l_cache) != 3 or any(L < 1 for L in l_cache) or max(l_cache) < 2:
            raise ValueError(f"l_cache must be 3 ints >= 1 with max >= 2, got {l_cache}")
        if hidden_dim % num_blocks != 0 or out_dim % num_blocks != 0:
            raise ValueError(
                f"hidden_dim={hidden_dim} and out_dim={out_dim} must be divisible by num_blocks={num_blocks}"
            )
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.num_blocks = int(num_blocks)
        self.l_cache = (int(l_cache[0]), int(l_cache[1]), int(l_cache[2]))
        self.omega_0_min = float(omega_0_min)
        self.omega_0_max = float(omega_0_max)
        self.omega_scale_min = float(omega_scale_min)
        self.omega_scale_max = float(omega_scale_max)
        self.film_after_pos_embed = bool(film_after_pos_embed)
        self.apply_lr_scale = bool(apply_lr_scale)
        self.film_weight_decay = float(film_weight_decay)
        self.out_linear_lr_scale = float(out_linear_lr_scale)

        # Store ONLY 3 tiny 1D FP32 coordinate axes instead of a giant 3D meshgrid!
        for ax, L in zip(("coord_t", "coord_h", "coord_w"), self.l_cache):
            coords_1d = (
                torch.zeros(1, dtype=torch.float32)
                if L == 1
                else torch.linspace(-1.0, 1.0, 2 * L - 1, dtype=torch.float32)
            )
            self.register_buffer(ax, coords_1d, persistent=False)
        self.coord_step_t: float = 1.0 / max(self.l_cache[0] - 1, 1)
        self.coord_step_h: float = 1.0 / max(self.l_cache[1] - 1, 1)
        self.coord_step_w: float = 1.0 / max(self.l_cache[2] - 1, 1)

        # Layer 0: positional embedding (W0 ~ U(-1/d, +1/d), 2*pi*omega_0_max applied at runtime in FP32)
        self.pos_linear = nn.Linear(3, self.hidden_dim, bias=True)
        with torch.no_grad():
            if paper_init_fix and self.l_cache[0] == 1:
                # 2D spatial SIREN (singleton coord_t=0): match upstream nvSubquadratic U(-1/2, +1/2)
                self.pos_linear.weight.uniform_(-0.5, 0.5)
                self.pos_linear.weight[:, 0].zero_()
            else:
                self.pos_linear.weight.uniform_(-1.0 / 3.0, 1.0 / 3.0)
            nn.init.zeros_(self.pos_linear.bias)
        self.pos_linear.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.pos_linear.bias._no_weight_decay = True  # type: ignore[attr-defined]
        if self.apply_lr_scale:
            lr_s = 1.0 / (2.0 * math.pi * self.omega_0_max)
            self.pos_linear.weight._lr_scale = lr_s  # type: ignore[attr-defined]
            self.pos_linear.bias._lr_scale = lr_s  # type: ignore[attr-defined]

        self.omega_const_val = 2.0 * math.pi * self.omega_0_max
        self.register_buffer(
            "omega_0_const", torch.tensor(self.omega_const_val, dtype=torch.float32), persistent=False
        )
        omega_blk = torch.linspace(self.omega_0_min, self.omega_0_max, self.num_blocks, dtype=torch.float32)
        scale_init = (omega_blk / self.omega_0_max).repeat_interleave(self.hidden_dim // self.num_blocks)
        self.omega_0_scale = nn.Parameter(scale_init.clamp(self.omega_scale_min, self.omega_scale_max))
        self.omega_0_scale._no_weight_decay = True  # type: ignore[attr-defined]
        if paper_init_fix:
            self.omega_0_scale._lr_scale = 0.08  # type: ignore[attr-defined]

        # Hidden SIREN layers + output readout linear
        self.hidden_linears = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=True) for _ in range(self.num_layers - 1)]
        )
        self.out_linear = nn.Linear(self.hidden_dim, self.out_dim, bias=True)

        with torch.no_grad():
            bound_h = math.sqrt(6.0 / self.hidden_dim)
            for lin in self.hidden_linears:
                lin.weight.uniform_(-bound_h, bound_h)
                lin.weight.mul_(self._block_mask(self.hidden_dim, self.hidden_dim, self.num_blocks, off_block_scale))
                nn.init.zeros_(lin.bias)
                lin.weight._no_weight_decay = True  # type: ignore[attr-defined]
                lin.bias._no_weight_decay = True  # type: ignore[attr-defined]

            self.out_linear.weight.uniform_(-bound_h, bound_h)
            self.out_linear.weight.mul_(self._block_mask(self.out_dim, self.hidden_dim, self.num_blocks, off_block_scale))
            # Wang resolution-invariant output scaling: 1 / sqrt(L_T * L_H * L_W)
            self.out_linear.weight.mul_(1.0 / math.sqrt(float(math.prod(self.l_cache))))
            nn.init.zeros_(self.out_linear.bias)
            self.out_linear.bias._no_weight_decay = True  # type: ignore[attr-defined]
            if self.out_linear_lr_scale != 1.0:
                self.out_linear.weight._lr_scale = self.out_linear_lr_scale  # type: ignore[attr-defined]

        # Optional FiLM conditioning generator (zero-start identity: gamma=1, beta=0; mild WD=5e-3)
        self.num_film_layers = (self.num_layers - 1) + int(self.film_after_pos_embed)
        if film_cond_dim is not None:
            out_f = self.num_film_layers * 2 * self.hidden_dim
            self.film_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(int(film_cond_dim), int(film_hidden_dim), bias=True),
                nn.GELU(),
                nn.Linear(int(film_hidden_dim), out_f, bias=True),
            )
            with torch.no_grad():
                nn.init.zeros_(self.film_mlp[2].weight)
                b2 = self.film_mlp[2].bias
                for i in range(self.num_film_layers):
                    off = i * 2 * self.hidden_dim
                    b2[off : off + self.hidden_dim].fill_(1.0)
                    b2[off + self.hidden_dim : off + 2 * self.hidden_dim].fill_(0.0)
            for m in self.film_mlp:
                if isinstance(m, nn.Linear):
                    m.weight._weight_decay = self.film_weight_decay  # type: ignore[attr-defined]
                    m.bias._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.film_mlp = None

    @staticmethod
    def _block_mask(out_d: int, in_d: int, num_blocks: int, off_scale: float) -> torch.Tensor:
        mask = torch.full((out_d, in_d), float(off_scale), dtype=torch.float32)
        rb, cb = out_d // num_blocks, in_d // num_blocks
        for k in range(num_blocks):
            mask[k * rb : (k + 1) * rb, k * cb : (k + 1) * cb] = 1.0
        return mask

    def _clamped_omega_scale(self) -> torch.Tensor:
        # Pure functional inward-recovery clamp (torch.compile / DDP / CUDA-graph safe; zero dead boundary trap)
        return clamp_with_inward_grad(self.omega_0_scale, self.omega_scale_min, self.omega_scale_max)

    def slice_coords(self, grid_thw: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T, H, W = grid_thw
        LT, LH, LW = self.l_cache
        # nvSubquadratic #152: compute extrapolated coordinates in float64 before narrowing to float32
        if T <= LT:
            ct = self.coord_t[LT - T : LT + T - 1]
        else:
            ct = (torch.arange(-(T - 1), T, device=self.coord_t.device, dtype=torch.float64) * self.coord_step_t).to(torch.float32)
        if H <= LH:
            ch = self.coord_h[LH - H : LH + H - 1]
        else:
            ch = (torch.arange(-(H - 1), H, device=self.coord_h.device, dtype=torch.float64) * self.coord_step_h).to(torch.float32)
        if W <= LW:
            cw = self.coord_w[LW - W : LW + W - 1]
        else:
            cw = (torch.arange(-(W - 1), W, device=self.coord_w.device, dtype=torch.float64) * self.coord_step_w).to(torch.float32)
        return ct, ch, cw

    def forward(
        self,
        grid_thw: tuple[int, int, int],
        conditioning: torch.Tensor | None = None,
        *,
        use_triton: bool = True,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        T, H, W = grid_thw
        KT, KH, KW = 2 * T - 1, 2 * H - 1, 2 * W - 1
        ct, ch, cw = self.slice_coords(grid_thw)
        omega_sc = self._clamped_omega_scale()

        film_pairs = None
        if conditioning is not None and self.film_mlp is not None:
            raw = self.film_mlp(conditioning)  # [B, num_film_layers * 2 * Hk]
            film_pairs = [c.chunk(2, dim=-1) for c in raw.chunk(self.num_film_layers, dim=-1)]

        can_triton = (
            use_triton
            and _HAS_TRITON
            and self.pos_linear.weight.is_cuda
            and self.hidden_dim <= 256
        )

        f_idx = 0
        if can_triton:
            has_pos_film = bool(film_pairs is not None and self.film_after_pos_embed)
            if has_pos_film:
                assert film_pairs is not None
                gam0, bet0 = film_pairs[0]
                f_idx = 1
            else:
                gam0 = self.omega_0_scale.new_empty((1, self.hidden_dim))
                bet0 = gam0
            h = _hyena_siren_pos_fwd_op(
                ct, ch, cw,
                self.pos_linear.weight, self.pos_linear.bias,
                omega_sc, gam0, bet0,
                self.omega_const_val, has_pos_film,
            )  # [1|B, G, Hk]
        else:
            pre = _first_layer_fp32_linear_pytorch(ct, ch, cw, self.pos_linear)
            h = torch.sin(pre * (self.omega_0_const * omega_sc.float())).to(self.pos_linear.weight.dtype)
            if film_pairs is not None and self.film_after_pos_embed:
                gam0, bet0 = film_pairs[0]
                h = gam0.unsqueeze(1) * h + bet0.unsqueeze(1)
                f_idx = 1

        for lin in self.hidden_linears:
            h_lin = lin(h)
            h = torch.sin(h_lin).to(h_lin.dtype)
            if film_pairs is not None:
                gam, bet = film_pairs[f_idx]
                h = gam.unsqueeze(1) * h + bet.unsqueeze(1)
                f_idx += 1

        kern = self.out_linear(h).view(h.shape[0], KT, KH, KW, self.out_dim)
        return kern, (ct, ch, cw)


class TemporalKernel1D(nn.Module):
    """Implicit 1D-T SIREN + Gaussian window + residual shortcut for Factorized 2D-HW + 1D-T Hyena.

    Supports both bidirectional (`KT = 2T - 1`) and strict causal (`KT = T`, zero future leakage)
    temporal convolution, optional FiLM conditioning, grouped channels (`out_dim = C_k`), and
    zero-shot temporal length generalization (`T > l_cache_t`) at exact frame-step spacing!
    """

    def __init__(
        self,
        d_model: int,
        out_dim: int,
        l_cache_t: int,
        *,
        hidden_dim: int = 32,
        num_layers: int = 2,
        num_blocks: int = 8,
        omega_0_min: float = 0.5,
        omega_0_max: float = 6.0,
        shared_omega_0_max: float | None = None,
        off_block_scale: float = 0.1,
        omega_scale_min: float = 1e-2,
        omega_scale_max: float = 2.0,
        init_extent_t: float = 2.0,
        film_cond_dim: int | None = None,
        film_hidden_dim: int = 64,
        film_weight_decay: float = 5e-3,
        apply_lr_scale: bool = True,
        out_linear_lr_scale: float = 1.0,
        paper_init_fix: bool = False,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.out_dim = int(out_dim)
        self.l_cache_t = max(int(l_cache_t), 1)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = max(int(num_layers), 1)
        self.num_blocks = math.gcd(int(num_blocks), math.gcd(self.hidden_dim, self.out_dim))
        self.omega_0_max = float(shared_omega_0_max if shared_omega_0_max is not None else omega_0_max)
        self.omega_scale_min = float(omega_scale_min)
        self.omega_scale_max = float(omega_scale_max)
        self.film_weight_decay = float(film_weight_decay)
        self.apply_lr_scale = bool(apply_lr_scale)
        self.out_linear_lr_scale = float(out_linear_lr_scale)

        coords_1d = (
            torch.zeros(1, dtype=torch.float32)
            if self.l_cache_t == 1
            else torch.linspace(-1.0, 1.0, 2 * self.l_cache_t - 1, dtype=torch.float32)
        )
        self.register_buffer("coord_t", coords_1d, persistent=False)
        self.coord_step = 1.0 / max(self.l_cache_t - 1, 1)

        # Layer 0: FP32 1D positional embedding (aligned omega_0_const with spatial SIREN!)
        self.pos_linear = nn.Linear(1, self.hidden_dim, bias=True)
        with torch.no_grad():
            self.pos_linear.weight.uniform_(-1.0, 1.0)
            nn.init.zeros_(self.pos_linear.bias)
        self.pos_linear.weight._no_weight_decay = True  # type: ignore[attr-defined]
        self.pos_linear.bias._no_weight_decay = True  # type: ignore[attr-defined]
        if self.apply_lr_scale:
            lr_s = 1.0 / (2.0 * math.pi * self.omega_0_max)
            self.pos_linear.weight._lr_scale = lr_s  # type: ignore[attr-defined]
            self.pos_linear.bias._lr_scale = lr_s  # type: ignore[attr-defined]

        self.omega_const_val = 2.0 * math.pi * self.omega_0_max
        self.register_buffer(
            "omega_0_const", torch.tensor(self.omega_const_val, dtype=torch.float32), persistent=False
        )
        omega_blk = torch.linspace(float(omega_0_min), float(omega_0_max), self.num_blocks, dtype=torch.float32)
        scale_init = (omega_blk / self.omega_0_max).repeat_interleave(self.hidden_dim // self.num_blocks)
        self.omega_0_scale = nn.Parameter(scale_init.clamp(self.omega_scale_min, self.omega_scale_max))
        self.omega_0_scale._no_weight_decay = True  # type: ignore[attr-defined]
        if paper_init_fix:
            self.omega_0_scale._lr_scale = 0.08  # type: ignore[attr-defined]

        self.hidden_linears = nn.ModuleList(
            [nn.Linear(self.hidden_dim, self.hidden_dim, bias=True) for _ in range(self.num_layers - 1)]
        )
        self.out_linear = nn.Linear(self.hidden_dim, self.out_dim, bias=True)

        with torch.no_grad():
            bound_h = math.sqrt(6.0 / self.hidden_dim)
            for lin in self.hidden_linears:
                lin.weight.uniform_(-bound_h, bound_h)
                lin.weight.mul_(
                    BlockDiagonalLearnableOmegaSIREN3D._block_mask(
                        self.hidden_dim, self.hidden_dim, self.num_blocks, off_block_scale
                    )
                )
                nn.init.zeros_(lin.bias)
                lin.weight._no_weight_decay = True  # type: ignore[attr-defined]
                lin.bias._no_weight_decay = True  # type: ignore[attr-defined]

            self.out_linear.weight.uniform_(-bound_h, bound_h)
            self.out_linear.weight.mul_(
                BlockDiagonalLearnableOmegaSIREN3D._block_mask(
                    self.out_dim, self.hidden_dim, self.num_blocks, off_block_scale
                )
            )
            # Wang 1/sqrt(L_T) temporal output scaling
            self.out_linear.weight.mul_(1.0 / math.sqrt(float(max(self.l_cache_t, 1))))
            nn.init.zeros_(self.out_linear.bias)
            self.out_linear.bias._no_weight_decay = True  # type: ignore[attr-defined]
            if self.out_linear_lr_scale != 1.0:
                self.out_linear.weight._lr_scale = self.out_linear_lr_scale  # type: ignore[attr-defined]

        # Optional identity-initialized FiLM conditioning
        self.num_film_layers = self.num_layers  # pos_embed + (num_layers - 1) hidden layers
        if film_cond_dim is not None:
            out_f = self.num_film_layers * 2 * self.hidden_dim
            self.film_mlp: nn.Sequential | None = nn.Sequential(
                nn.Linear(int(film_cond_dim), int(film_hidden_dim), bias=True),
                nn.GELU(),
                nn.Linear(int(film_hidden_dim), out_f, bias=True),
            )
            with torch.no_grad():
                nn.init.zeros_(self.film_mlp[2].weight)
                b2 = self.film_mlp[2].bias
                for i in range(self.num_film_layers):
                    off = i * 2 * self.hidden_dim
                    b2[off : off + self.hidden_dim].fill_(1.0)
                    b2[off + self.hidden_dim : off + 2 * self.hidden_dim].fill_(0.0)
            for m in self.film_mlp:
                if isinstance(m, nn.Linear):
                    m.weight._weight_decay = self.film_weight_decay  # type: ignore[attr-defined]
                    m.bias._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.film_mlp = None

        # 1D Gaussian temporal receptive-field envelope
        max_kt = max(2 * self.l_cache_t - 1, 3)
        min_step = 2.0 / (max_kt - 1)
        self.min_std = min_step * math.sqrt(-1.0 / (2.0 * math.log(0.1)))
        self.max_std = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(0.95)))
        high_unit = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(0.1)))
        lo = min(max(self.min_std * float(init_extent_t), self.min_std), self.max_std)
        hi = min(max(high_unit * float(init_extent_t), self.min_std), self.max_std)
        self.std_t = nn.Parameter(torch.logspace(math.log10(lo), math.log10(hi), self.out_dim).flip(0))
        self.std_t._no_weight_decay = True  # type: ignore[attr-defined]

        # Identity-initialized temporal residual shortcut s_t in R^C
        self.shortcut_t = nn.Parameter(torch.ones(self.d_model))
        self.shortcut_t._no_weight_decay = True  # type: ignore[attr-defined]

    def coords_for_T(self, T: int) -> torch.Tensor:
        LT = self.l_cache_t
        if T <= LT:
            return self.coord_t[LT - T : LT + T - 1]
        # Zero-shot temporal length generalization (nvSubquadratic #152: float64 step arithmetic -> float32)
        return (
            torch.arange(-(T - 1), T, device=self.coord_t.device, dtype=torch.float64)
            * self.coord_step
        ).to(torch.float32)

    def forward(
        self,
        T: int,
        conditioning: torch.Tensor | None = None,
        *,
        causal: bool = False,
        out_dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Synthesize 1D temporal kernel `[Bk, C_k, KT]` (`KT=T` if causal else `2T-1`)."""
        ct = self.coords_for_T(T)  # [2T - 1] FP32
        omega_sc = clamp_with_inward_grad(self.omega_0_scale, self.omega_scale_min, self.omega_scale_max)

        film_pairs = None
        if conditioning is not None and self.film_mlp is not None:
            raw = self.film_mlp(conditioning)
            film_pairs = [c.chunk(2, dim=-1) for c in raw.chunk(self.num_film_layers, dim=-1)]

        # Strict FP32 Layer 0 (use reshape(1, -1) instead of .t() so [Hk, 1] grad keeps exact (1, 1) stride for DDP!)
        w0 = self.pos_linear.weight.float()  # [Hk, 1]
        pre = ct[:, None] * w0.reshape(1, -1)  # [2T-1, Hk]
        if self.pos_linear.bias is not None:
            pre = pre + self.pos_linear.bias.float()
        h = torch.sin(pre * (self.omega_0_const * omega_sc.float())).unsqueeze(0).to(self.pos_linear.weight.dtype)

        f_idx = 0
        if film_pairs is not None:
            gam0, bet0 = film_pairs[0]
            h = gam0.unsqueeze(1) * h + bet0.unsqueeze(1)
            f_idx = 1

        for lin in self.hidden_linears:
            h_lin = lin(h)
            h = torch.sin(h_lin).to(h_lin.dtype)
            if film_pairs is not None:
                gam, bet = film_pairs[f_idx]
                h = gam.unsqueeze(1) * h + bet.unsqueeze(1)
                f_idx += 1

        kern = self.out_linear(h)  # [Bk, 2T-1, C_k]
        std_c = clamp_with_inward_grad(self.std_t, self.min_std, self.max_std).float()
        wt = torch.exp(-0.5 * ct.square()[:, None] / std_c.square()[None, :])  # [2T-1, C_k]
        kern = (kern.float() * wt.unsqueeze(0)).movedim(-1, 1)  # [Bk, C_k, 2T-1]
        if causal:
            kern = kern[:, :, T - 1 :]
        target_dt = out_dtype if out_dtype is not None else self.out_linear.weight.dtype
        return kern.to(target_dt).contiguous()


class BlockAlignedGaussianMask3D(nn.Module):
    """Factorized per-axis, per-channel Gaussian receptive-field mask aligned with omega_0 blocks."""

    def __init__(
        self,
        num_channels: int,
        max_kernel_size: int,
        *,
        min_atten_step: float = 0.1,
        max_atten_limit: float = 0.95,
        init_extent: tuple[float, float, float] = (2.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        min_step = 2.0 / (max_kernel_size - 1)
        self.min_std = min_step * math.sqrt(-1.0 / (2.0 * math.log(min_atten_step)))
        self.max_std = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(max_atten_limit)))
        high_unit = 1.0 * math.sqrt(-1.0 / (2.0 * math.log(0.1)))

        ramps = []
        for ext in init_extent:
            lo = min(max(self.min_std * float(ext), self.min_std), self.max_std)
            hi = min(max(high_unit * float(ext), self.min_std), self.max_std)
            # Flip so ch 0 (lowest omega_0) receives widest sigma and ch C-1 receives narrowest
            ramps.append(torch.logspace(math.log10(lo), math.log10(hi), num_channels).flip(0))
        self.std_param = nn.Parameter(torch.stack(ramps, dim=0))  # [3, C]
        self.std_param._no_weight_decay = True  # type: ignore[attr-defined]

    def _clamped_std(self) -> torch.Tensor:
        # Pure functional inward-recovery clamp (torch.compile / DDP / CUDA-graph safe; zero dead boundary trap)
        return clamp_with_inward_grad(self.std_param, self.min_std, self.max_std)

    def axis_windows(
        self, coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute 3 tiny 1D Gaussian windows [KT, C], [KH, C], [KW, C] strictly in FP32."""
        ct, ch, cw = coords
        inv_var = self._clamped_std().float().square().reciprocal()  # [3, C]
        wt = torch.exp(-0.5 * ct.float().square()[:, None] * inv_var[0:1, :])
        wh = torch.exp(-0.5 * ch.float().square()[:, None] * inv_var[1:2, :])
        ww = torch.exp(-0.5 * cw.float().square()[:, None] * inv_var[2:3, :])
        return wt, wh, ww

    def apply_and_to_bhl(
        self,
        kern_blh: torch.Tensor,
        coords: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        *,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """Apply 3D Gaussian mask and convert [Bk, KT, KH, KW, C] -> [Bk, C, KT, KH, KW]."""
        wt, wh, ww = self.axis_windows(coords)
        if use_triton and _HAS_TRITON and kern_blh.is_cuda:
            return _hyena_gauss_mask_bhl_fwd_op(kern_blh, wt, wh, ww)
        # Exact PyTorch reference (nvSubquadratic #155: FP32 product before rounding to kern_blh.dtype!)
        mask = wt[:, None, None, :] * wh[None, :, None, :] * ww[None, None, :, :]
        return (kern_blh.float() * mask.unsqueeze(0)).to(kern_blh.dtype).movedim(-1, 1).contiguous()


class HyenaND3D(nn.Module):
    """B300-optimized 3D HyenaND multi-dimensional subquadratic sequence mixer.

    Accepts channels-last 5D video features `[B, T, H, W, C]` (or flattened `[B, L, C]`
    with explicit `grid_thw=(T, H, W)`) and returns the exact same shape.

    FiLM Conditioning Modes:
      - `"none"`: shared input-independent kernel (`Bk = 1`, fastest).
      - `"patch_mean"`: sample-level global mean over `(T, H, W)`.
      - `"prompt_fg"`: blends 0.5 * `patch_mean` + 0.5 * `z_fg` (where `z_fg` is the
        mean over `t=0` foreground prompt mask tokens passed via `prompt_mask` or
        precomputed `z_fg` kwarg; cleanly falls back to `patch_mean` if empty/None).
      - `"external"`: uses caller-provided `conditioning: [B, C]`.
    """

    def __init__(
        self,
        d_model: int,
        l_cache: tuple[int, int, int] = (16, 32, 32),
        *,
        d_in: int | None = None,
        use_out_proj: bool = True,
        kernel_hidden_dim: int = 64,
        kernel_num_layers: int = 3,
        num_blocks: int = 8,
        omega_0_min: float | None = None,
        omega_0_max: float | None = None,
        off_block_scale: float = 0.1,
        init_extent: tuple[float, float, float] = (2.0, 1.0, 1.0),
        film_mode: Literal["none", "patch_mean", "prompt_fg", "external"] = "prompt_fg",
        film_hidden_dim: int = 64,
        film_weight_decay: float = 5e-3,
        causal_temporal: bool = False,
        rms_norm_eps: float = 1e-6,
        backend: Literal["auto", "triton", "pytorch"] = "auto",
        fft_chunk_size: int = 0,
        spatial_temporal_mode: Literal["3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"] = "3d",
        kernel_groups: int = 0,
        short_conv_mode: Literal["3d", "separable", "spatial_2d", "none"] = "3d",
        save_fft_cache: bool = True,
        temporal_kernel_hidden_dim: int = 32,
        temporal_kernel_num_layers: int = 2,
        out_linear_lr_scale: float = 1.0,
        allow_reduced_precision: bool = True,
        hyena_paper_init_fix: bool = False,
    ) -> None:
        super().__init__()
        if backend not in ("auto", "triton", "pytorch"):
            raise ValueError(f"Unsupported backend={backend!r}; choose 'auto', 'triton', or 'pytorch'")
        if spatial_temporal_mode not in ("3d", "2d_plus_1d_bidir", "2d_plus_1d_causal"):
            raise ValueError(
                f"Unsupported spatial_temporal_mode={spatial_temporal_mode!r}; "
                "choose '3d', '2d_plus_1d_bidir', or '2d_plus_1d_causal'"
            )
        if short_conv_mode not in ("3d", "separable", "spatial_2d", "none"):
            raise ValueError(
                f"Unsupported short_conv_mode={short_conv_mode!r}; "
                "choose '3d', 'separable', 'spatial_2d', or 'none'"
            )
        self.d_model = int(d_model)
        self.d_in = self.d_model if d_in is None else int(d_in)
        self.use_out_proj = bool(use_out_proj)
        self.l_cache = (int(l_cache[0]), int(l_cache[1]), int(l_cache[2]))
        self.film_mode = film_mode
        self.spatial_temporal_mode = spatial_temporal_mode
        self.causal_temporal = bool(causal_temporal or spatial_temporal_mode == "2d_plus_1d_causal")
        self.short_conv_mode = short_conv_mode
        self.rms_norm_eps = float(rms_norm_eps)
        self.backend = backend
        self.fft_chunk_size = int(fft_chunk_size)
        self.save_fft_cache = bool(save_fft_cache)
        self.out_linear_lr_scale = float(out_linear_lr_scale)
        self.allow_reduced_precision = bool(allow_reduced_precision)

        # Grouped-channel long kernels (GQA analogue: kernel_groups=0 -> full depthwise C_k=d_model)
        if kernel_groups < 0:
            raise ValueError(f"kernel_groups must be >= 0, got {kernel_groups}")
        self.kernel_channels = self.d_model if kernel_groups == 0 else int(kernel_groups)
        if self.d_model % self.kernel_channels != 0:
            raise ValueError(
                f"d_model={self.d_model} must be divisible by kernel_groups={self.kernel_channels}"
            )
        self.kernel_group_size = self.d_model // self.kernel_channels
        eff_blocks = num_blocks if (self.kernel_channels % num_blocks == 0 and kernel_hidden_dim % num_blocks == 0) else math.gcd(num_blocks, math.gcd(self.kernel_channels, kernel_hidden_dim))

        # Auto-scale [omega_0_min, omega_0_max]:
        # - 3D mode: NVIDIA 2D base (N=2, K=29, [1, 12]) scaled via (K/29)*sqrt(3/2)
        # - 2D+1D mode: spatial kernel is 2D (N=2) -> exact (K/29) without sqrt(3/2)
        if omega_0_min is None or omega_0_max is None:
            max_k = 2 * max(self.l_cache[1], self.l_cache[2]) - 1
            dim_factor = 1.0 if spatial_temporal_mode != "3d" else math.sqrt(3.0 / 2.0)
            m_scale = (max_k / 29.0) * dim_factor
            omega_0_min = 1.0 * m_scale if omega_0_min is None else omega_0_min
            omega_0_max = 12.0 * m_scale if omega_0_max is None else omega_0_max

        # Separate 2D nn.Linear projections (identical MatrixParamSpec & K-FAC hook layout as FA!)
        self.wq = nn.Linear(self.d_in, self.d_model, bias=False)
        self.wk = nn.Linear(self.d_in, self.d_model, bias=False)
        self.wv = nn.Linear(self.d_in, self.d_model, bias=False)
        self.wo: nn.Linear | None
        if self.use_out_proj:
            self.wo = nn.Linear(self.d_model, self.d_model, bias=False)
        else:
            self.register_module("wo", None)

        # Short depthwise conv on concatenated [q, k, v]
        self.short_conv: nn.Conv3d | None
        self.short_conv_t: nn.Conv3d | None
        if self.short_conv_mode == "3d":
            pad = (0, 1, 1) if self.causal_temporal else 1
            self.short_conv = nn.Conv3d(
                3 * self.d_model,
                3 * self.d_model,
                kernel_size=3,
                padding=pad,
                groups=3 * self.d_model,
                bias=False,
            )
            self.short_conv.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.register_module("short_conv_t", None)
        elif self.short_conv_mode == "spatial_2d":
            self.short_conv = nn.Conv3d(
                3 * self.d_model,
                3 * self.d_model,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
                groups=3 * self.d_model,
                bias=False,
            )
            self.short_conv.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.register_module("short_conv_t", None)
        elif self.short_conv_mode == "separable":
            self.short_conv = nn.Conv3d(
                3 * self.d_model,
                3 * self.d_model,
                kernel_size=(1, 3, 3),
                padding=(0, 1, 1),
                groups=3 * self.d_model,
                bias=False,
            )
            self.short_conv.weight._no_weight_decay = True  # type: ignore[attr-defined]
            self.short_conv_t = nn.Conv3d(
                3 * self.d_model,
                3 * self.d_model,
                kernel_size=(3, 1, 1),
                padding=(0, 0, 0) if self.causal_temporal else (1, 0, 0),
                groups=3 * self.d_model,
                bias=False,
            )
            self.short_conv_t.weight._no_weight_decay = True  # type: ignore[attr-defined]
        else:
            self.register_module("short_conv", None)
            self.register_module("short_conv_t", None)

        # Inner (PixelHyena) and Output channel-first RMSNorm weights
        self.in_norm_w = nn.Parameter(torch.ones(self.d_model))
        self.out_norm_w = nn.Parameter(torch.ones(self.d_model))
        self.in_norm_w._no_weight_decay = True  # type: ignore[attr-defined]
        self.out_norm_w._no_weight_decay = True  # type: ignore[attr-defined]

        # Implicit SIREN kernel generator + factorized block-aligned Gaussian mask
        is_factorized = self.spatial_temporal_mode != "3d"
        spatial_l_cache = (1, self.l_cache[1], self.l_cache[2]) if is_factorized else self.l_cache
        self.kernel_gen = BlockDiagonalLearnableOmegaSIREN3D(
            out_dim=self.kernel_channels,
            l_cache=spatial_l_cache,
            hidden_dim=kernel_hidden_dim,
            num_layers=kernel_num_layers,
            num_blocks=eff_blocks,
            omega_0_min=omega_0_min,
            omega_0_max=omega_0_max,
            off_block_scale=off_block_scale,
            film_cond_dim=self.d_in if film_mode != "none" else None,
            film_hidden_dim=film_hidden_dim,
            film_weight_decay=film_weight_decay,
            out_linear_lr_scale=self.out_linear_lr_scale,
            paper_init_fix=bool(hyena_paper_init_fix),
        )
        max_kernel_size = 2 * max(spatial_l_cache) - 1
        self.mask = BlockAlignedGaussianMask3D(
            num_channels=self.kernel_channels,
            max_kernel_size=max_kernel_size,
            init_extent=init_extent,
        )

        # Optional 1D-T temporal kernel for Factorized 2D-HW + 1D-T Hyena
        self.temporal_kernel: TemporalKernel1D | None
        if is_factorized:
            t_max_k = max(2 * self.l_cache[0] - 1, 3)
            t_scale = t_max_k / 29.0
            self.temporal_kernel = TemporalKernel1D(
                d_model=self.d_model,
                out_dim=self.kernel_channels,
                l_cache_t=self.l_cache[0],
                hidden_dim=temporal_kernel_hidden_dim,
                num_layers=temporal_kernel_num_layers,
                num_blocks=num_blocks,
                omega_0_min=max(0.5, 1.0 * t_scale),
                omega_0_max=max(3.0, 12.0 * t_scale),
                shared_omega_0_max=(None if hyena_paper_init_fix else self.kernel_gen.omega_0_max),
                off_block_scale=off_block_scale,
                init_extent_t=init_extent[0],
                film_cond_dim=self.d_in if film_mode != "none" else None,
                film_hidden_dim=film_hidden_dim,
                film_weight_decay=film_weight_decay,
                out_linear_lr_scale=self.out_linear_lr_scale,
                paper_init_fix=bool(hyena_paper_init_fix),
            )
        else:
            self.register_module("temporal_kernel", None)

        # Algebraic shortcut s in R^C (spatial shortcut in 2d_plus_1d_*; global shortcut in 3d)
        self.shortcut = nn.Parameter(torch.empty(self.d_model))
        with torch.no_grad():
            self.shortcut.uniform_(-1.0 / math.sqrt(self.d_model), 1.0 / math.sqrt(self.d_model))
        self.shortcut._no_weight_decay = True  # type: ignore[attr-defined]

        # Eval-mode static SIREN + GaussianMask (+ RFFT2 spectrum) filter cache (auto-cleared on train(True) / EMA swap)
        self._eval_filter_cache: dict[tuple[Any, ...], Any] = {}
        self._eval_filter_cache_enabled: bool = True

    def clear_eval_filter_cache(self) -> None:
        """Clear cached eval-mode SIREN/mask/FFT filters (call after weight/EMA swaps)."""
        self._eval_filter_cache.clear()

    def train(self, mode: bool = True) -> HyenaND3D:
        if mode and self._eval_filter_cache:
            self._eval_filter_cache.clear()
        return super().train(mode)

    def _use_triton(self, x: torch.Tensor) -> bool:
        if self.backend == "pytorch":
            return False
        if self.backend == "triton":
            return _HAS_TRITON and x.is_cuda
        return _HAS_TRITON and x.is_cuda

    def _resolve_conditioning(
        self,
        x_5d: torch.Tensor,
        conditioning: torch.Tensor | None,
        prompt_mask: torch.Tensor | None,
        z_fg: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.film_mode == "none":
            return None
        if self.film_mode == "external":
            return conditioning
        if self.causal_temporal:
            # Causal-safe conditioning: frame t=0 summary only (zero future leakage!)
            base = x_5d[:, 0].mean(dim=(1, 2))
        else:
            base = x_5d.mean(dim=(1, 2, 3))
        if self.film_mode == "patch_mean":
            return base
        # prompt_fg mode: combine global mean + t=0 foreground prompt summary
        if z_fg is not None:
            return 0.5 * base + 0.5 * z_fg.to(base.dtype)
        if prompt_mask is not None:
            # prompt_mask: [B, 1, H_img, W_img] or [B, H, W] -> downsample to (H, W)
            B, _T, H, W, _C = x_5d.shape
            m = prompt_mask.float()
            if m.ndim == 3:
                m = m.unsqueeze(1)
            if m.shape[-2:] != (H, W):
                m = F.interpolate(m, size=(H, W), mode="area")
            m = m.squeeze(1).clamp(0.0, 1.0)  # [B, H, W]
            denom = m.sum(dim=(1, 2), keepdim=False).unsqueeze(-1)  # [B, 1]
            fg_sum = (x_5d[:, 0].float() * m.unsqueeze(-1)).sum(dim=(1, 2))  # [B, C]
            has_fg = (denom > 1e-4).to(fg_sum.dtype)
            fg_mean = fg_sum / denom.clamp_min(1e-4)
            blended = torch.where(has_fg > 0.5, 0.5 * base.float() + 0.5 * fg_mean, base.float())
            return blended.to(base.dtype)
        return base

    @staticmethod
    def _rmsnorm_cf_pytorch(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        rstd = torch.rsqrt(xf.square().mean(dim=1, keepdim=True) + eps)
        return (xf * rstd * w.float().view(1, -1, 1, 1, 1)).to(orig_dtype)

    @staticmethod
    def _conv1d_t_pytorch(
        x: torch.Tensor,                # [B, C, T, H, W]
        k_t: torch.Tensor,              # [Bk, C_k, KT]
        shortcut_t: torch.Tensor,       # [C]
        causal: bool,
        group_size: int,
    ) -> torch.Tensor:
        """Exact FP32 reference 1D-T temporal conv + shortcut (also fallback for T > 32)."""
        B, C, T, H, W = x.shape
        Bk, _Ck, KT = k_t.shape
        k_exp = k_t if group_size == 1 else k_t.repeat_interleave(group_size, dim=1)
        xf = x.float()
        if Bk == 1:
            x_1d = xf.permute(0, 3, 4, 1, 2).reshape(B * H * W, C, T)
            w_1d = k_exp[0].float().flip(-1).unsqueeze(1)  # [C, 1, KT]
            if causal:
                y_1d = F.conv1d(F.pad(x_1d, (T - 1, 0)), w_1d, groups=C)
            else:
                y_1d = F.conv1d(x_1d, w_1d, padding=T - 1, groups=C)
            y = y_1d.view(B, H, W, C, T).permute(0, 3, 4, 1, 2)
        else:
            x_1d = xf.permute(3, 4, 0, 1, 2).reshape(H * W, B * C, T)
            w_1d = k_exp.float().flip(-1).reshape(B * C, 1, KT)
            if causal:
                y_1d = F.conv1d(F.pad(x_1d, (T - 1, 0)), w_1d, groups=B * C)
            else:
                y_1d = F.conv1d(x_1d, w_1d, padding=T - 1, groups=B * C)
            y = y_1d.view(H, W, B, C, T).permute(2, 3, 4, 0, 1)
        return (y + shortcut_t.float().view(1, C, 1, 1, 1) * xf).to(x.dtype)

    def _run_fftconv2d_eval_cached(
        self,
        z: torch.Tensor,
        k_spec: tuple[Any, ...],
        crop_h: int,
        crop_w: int,
    ) -> torch.Tensor:
        """Execute Triton 2D FFT-conv + shortcut directly from cached eval-mode kernel spectra."""
        mode = k_spec[0]
        if mode == "toep_w10":
            _, fw_w10, Kr_w10, Ki_w10 = k_spec
            return _hyena640_fftconv2d_eval_cached_op(
                z, Kr_w10, Ki_w10, self.shortcut, int(crop_h), int(crop_w), int(fw_w10)
            )
        B, C, T, H, W = z.shape
        N_frames = B * C * T
        C_k = self.kernel_channels
        group_size = C // C_k
        prec = _dot_prec_for_dtype(z.dtype)
        spec_dt = torch.bfloat16 if z.dtype == torch.bfloat16 else torch.float32
        xc = z.contiguous()
        sc = self.shortcut.contiguous()

        if mode == "nyq64":
            _, Kr, Ki, Knr, Kni = k_spec
            tab = _get_spatial_2d_dft_tables(H, W, 64, 64, crop_h, crop_w, H, W, z.device)
            if _HYENA_WAVE3_ENABLED:
                out = torch.empty_like(xc)
                _fftconv2d_64_s32_fused_fwd_kernel[(N_frames,)](
                    xc.view(N_frames, H, W), Kr, Ki, Knr, Kni, sc,
                    tab["Wr_re32"], tab["Wr_im32"], tab["w_sign"],
                    tab["Wh_re"], tab["Wh_im"],
                    tab["IWh_re"], tab["IWh_im"],
                    tab["IWr_re32"], tab["IWr_im32"], tab["w_nyq"],
                    out.view(N_frames, H, W),
                    out, out, out, out,
                    C, C_k, T,
                    H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                    GROUP_SIZE=group_size, FILM_BATCHED=False,
                    SAVE_X_SPEC=False, PREC=prec, num_warps=2,
                )
                return out
            Yr = torch.empty((N_frames, 64, 32), device=z.device, dtype=spec_dt)
            Yi = torch.empty((N_frames, 64, 32), device=z.device, dtype=spec_dt)
            Ynr = torch.empty((N_frames, 64), device=z.device, dtype=spec_dt)
            Yni = torch.empty((N_frames, 64), device=z.device, dtype=spec_dt)
            _rfft2_cmul_64_s32_kernel[(N_frames,)](
                xc.view(N_frames, H, W),
                Kr, Ki, Knr, Kni,
                tab["Wr_re32"], tab["Wr_im32"], tab["w_sign"],
                tab["Wh_re"], tab["Wh_im"],
                Yr, Yi, Ynr, Yni,
                Yr, Yi, Ynr, Yni,
                C, C_k, T,
                H_in=H, W_in=W, H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                GROUP_SIZE=group_size, FILM_BATCHED=False,
                CONJ_K=False, SAVE_RAW=False, PREC=prec, num_warps=4,
            )
            out = torch.empty((N_frames, H, W), device=z.device, dtype=z.dtype)
            _irfft2_64_s32_shortcut_kernel[(N_frames,)](
                Yr, Yi, Ynr, Yni,
                xc.view(N_frames, H, W), sc,
                tab["IWh_re"], tab["IWh_im"],
                tab["IWr_re32"], tab["IWr_im32"], tab["w_nyq"],
                out, sc, xc.view(N_frames, H, W),
                C, T,
                H_out=H, W_out=W, H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
                COMPUTE_DS=False, PREC=prec, num_warps=2,
            )
            return out.view(B, C, T, H, W)

        _, Kr_3d, Ki_3d = k_spec
        FH, FW = 2 * H, 2 * W
        FW_half = FW // 2 + 1
        tab = _get_spatial_2d_dft_tables(H, W, FH, FW, crop_h, crop_w, H, W, z.device)
        if _HYENA_WAVE3_ENABLED:
            g_chunk = min(group_size, 8)
            n_g_chunks = triton.cdiv(group_size, g_chunk)
            out = torch.empty_like(xc)
            _fftconv2d_small_fused_fwd_kernel[(B * C_k * T * n_g_chunks,)](
                xc, Kr_3d.contiguous(), Ki_3d.contiguous(), sc,
                tab["Wr_re"], tab["Wr_im"], tab["Wh_re"], tab["Wh_im"],
                tab["IWh_re"], tab["IWh_im"], tab["IWr_re"], tab["IWr_im"],
                out,
                B, C, C_k, T, n_g_chunks,
                H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
                H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
                FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
                GROUP_SIZE=group_size, G_CHUNK=g_chunk,
                FILM_BATCHED=False, PREC=prec, num_warps=2,
            )
            return out
        Yr = torch.empty((N_frames, FH, FW_half), device=z.device, dtype=spec_dt)
        Yi = torch.empty((N_frames, FH, FW_half), device=z.device, dtype=spec_dt)
        _rfft2_cmul_small_kernel[(N_frames,)](
            xc.view(N_frames, H, W),
            Kr_3d, Ki_3d,
            tab["Wr_re"], tab["Wr_im"], tab["Wh_re"], tab["Wh_im"],
            Yr, Yi, Yr, Yi,
            C, C_k, T,
            H_in=H, W_in=W, FH=FH, FW_HALF=FW_half,
            H_in_pad=_next_pow2_min16(H), W_in_pad=_next_pow2_min16(W),
            FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
            GROUP_SIZE=group_size, FILM_BATCHED=False,
            CONJ_K=False, SAVE_RAW=False, PREC=prec, num_warps=2,
        )
        out = torch.empty((N_frames, H, W), device=z.device, dtype=z.dtype)
        _irfft2_small_shortcut_kernel[(N_frames,)](
            Yr, Yi, xc.view(N_frames, H, W), sc,
            tab["IWh_re"], tab["IWh_im"], tab["IWr_re"], tab["IWr_im"],
            out, sc, xc.view(N_frames, H, W),
            C, T,
            FH=FH, FW_HALF=FW_half, H_out=H, W_out=W,
            FH_PAD=_next_pow2_min16(FH), FWH_PAD=_next_pow2_min16(FW_half),
            H_out_pad=_next_pow2_min16(H), W_out_pad=_next_pow2_min16(W),
            COMPUTE_DS=False, PREC=prec, num_warps=2,
        )
        return out.view(B, C, T, H, W)

    def _can_use_fused_siren3_mask(
        self,
        cond: torch.Tensor | None,
        use_triton: bool,
        *,
        z_dtype: torch.dtype | None = None,
    ) -> bool:
        if not (use_triton and _HAS_TRITON and cond is None and self.kernel_gen.pos_linear.weight.is_cuda):
            return False
        if not self.allow_reduced_precision:
            return False
        # In pure FP32 training (non-autocast), route to exact FP32 SIREN+Mask so omega_0_scale
        # backward preserves <1e-4 FP32 parity (while BF16/FP16 training and all eval use fast 0-spill A4.3).
        if z_dtype == torch.float32 and torch.is_grad_enabled():
            return False
        kg = self.kernel_gen
        if kg.num_layers != 3 or kg.hidden_dim != 64 or len(kg.hidden_linears) != 2:
            return False
        if (
            kg.pos_linear.bias is None
            or kg.hidden_linears[0].bias is None
            or kg.hidden_linears[1].bias is None
            or kg.out_linear.bias is None
        ):
            return False
        if any(
            _hyena_has_module_hooks(m)
            for m in (kg, kg.pos_linear, kg.hidden_linears[0], kg.hidden_linears[1], kg.out_linear, self.mask)
        ):
            return False
        return True

    def _run_fused_siren3_mask_bhl(
        self,
        grid_thw: tuple[int, int, int],
        *,
        out_is_bf16: bool,
    ) -> torch.Tensor:
        kg = self.kernel_gen
        ct, ch, cw = kg.slice_coords(grid_thw)
        return _hyena_siren3_gauss_mask_bhl_fwd_op(
            ct, ch, cw,
            kg.pos_linear.weight, kg.pos_linear.bias, kg._clamped_omega_scale(),
            kg.hidden_linears[0].weight, kg.hidden_linears[0].bias,
            kg.hidden_linears[1].weight, kg.hidden_linears[1].bias,
            kg.out_linear.weight, kg.out_linear.bias,
            self.mask._clamped_std(),
            float(kg.omega_const_val),
            bool(out_is_bf16),
        )

    def _can_use_fused_post_fft_wo_mxfp8(self, h_hw: torch.Tensor, M: int) -> bool:
        wo = self.wo
        if not isinstance(wo, FP8Linear) or wo.bias is not None or wo.fp8_cfg.recipe != "mxfp8":
            return False
        if _hyena_has_module_hooks(wo):
            return False
        if (self.d_model % 32 != 0) or (wo.weight.shape[0] % 32 != 0):
            return False
        return wo._can_use_fp8(h_hw, M)

    def _forward_from_qkv(
        self,
        x_5d: torch.Tensor | None,
        q_proj: torch.Tensor,
        k_proj: torch.Tensor,
        v_proj: torch.Tensor,
        *,
        is_flat: bool = False,
        conditioning: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        z_fg: torch.Tensor | None = None,
        wo_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Execute post-QKV HyenaND3D pipeline from pre-projected `[B, T, H, W, d_model]` Q, K, V tensors.

        Shared directly by `forward()` and fused `(RMSNorm + 1x MXFP8 QKV)` dispatch in `VOSHybridBlock`.
        When `self.film_mode == "none"`, `x_5d` may be `None` (avoiding BF16 `h` materialization!).
        When `wo_fn` is provided and `self.wo is not None`, `wo_fn(y_blh)` is called instead of `self.wo(y_blh)`.
        """
        B, T, H, W, C = q_proj.shape
        use_triton = self._use_triton(q_proj)
        if self.film_mode == "none":
            cond = None
        elif self.film_mode == "external":
            cond = conditioning
        else:
            if x_5d is None:
                raise ValueError(f"x_5d is required for HyenaND3D._forward_from_qkv when film_mode={self.film_mode!r}")
            cond = self._resolve_conditioning(x_5d, conditioning, prompt_mask, z_fg)

        use_eval_cache = (
            (not self.training)
            and (not torch.is_grad_enabled())
            and self._eval_filter_cache_enabled
            and (cond is None)
            and (not torch.compiler.is_compiling())
        )
        z_dtype_ac = (
            torch.get_autocast_dtype("cuda")
            if (q_proj.is_cuda and torch.is_autocast_enabled("cuda"))
            else q_proj.dtype
        )
        can_btchw_seam1 = (
            use_triton
            and self.spatial_temporal_mode != "3d"
            and self.short_conv_mode == "separable"
            and self.short_conv is not None
            and self.short_conv_t is not None
            and self.short_conv.weight.shape[-2:] == (3, 3)
            and self.short_conv_t.weight.shape[2] == 3
        )
        nvsubq_tile: int | None = None
        if can_btchw_seam1:
            nvsubq_tile = nvsubq_fft2d_eligible(
                H, W, 2 * H - 1, 2 * W - 1, H - 1, W - 1,
                B, T, z_dtype_ac, q_proj.device,
                channels=C,
                bk=(1 if cond is None else B),
                allow_reduced_precision=self.allow_reduced_precision,
                is_eval_cached=use_eval_cache,
            )
        z_is_btchw = nvsubq_tile is not None

        if use_triton:
            if self.short_conv_mode == "3d":
                assert self.short_conv is not None
                q, k, v = _hyena_dwconv3d_qkv_fwd_op(
                    q_proj, k_proj, v_proj, self.short_conv.weight, self.causal_temporal
                )
                z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
            elif self.short_conv_mode == "spatial_2d":
                assert self.short_conv is not None
                q, k, v = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
                z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
            elif self.short_conv_mode == "separable":
                assert self.short_conv is not None and self.short_conv_t is not None
                if self.short_conv.weight.shape[-2:] == (3, 3) and self.short_conv_t.weight.shape[2] == 3:
                    if z_is_btchw:
                        z, v = hyena_q3_pre_fft_btchw(
                            q_proj,
                            k_proj,
                            v_proj,
                            self.short_conv.weight,
                            self.short_conv_t.weight,
                            self.in_norm_w,
                            self.rms_norm_eps,
                            self.causal_temporal,
                        )
                    else:
                        z, v = hyena_q3_pre_fft(
                            q_proj,
                            k_proj,
                            v_proj,
                            self.short_conv.weight,
                            self.short_conv_t.weight,
                            self.in_norm_w,
                            self.rms_norm_eps,
                            self.causal_temporal,
                        )
                else:
                    qs, ks, vs = _hyena_dwconv2d_qkv_fwd_op(q_proj, k_proj, v_proj, self.short_conv.weight)
                    if self.short_conv_t.weight.shape[2] == 3:
                        z, v = hyena_fused_dw1d_t_inner_gate(
                            qs,
                            ks,
                            vs,
                            self.short_conv_t.weight,
                            self.in_norm_w,
                            self.rms_norm_eps,
                            self.causal_temporal,
                        )
                    else:
                        q, k, v = _hyena_dwconv1d_t_qkv_fwd_op(
                            qs, ks, vs, self.short_conv_t.weight, self.causal_temporal
                        )
                        z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
            else:
                q, k, v = q_proj, k_proj, v_proj
                z, _, _ = _hyena_inner_gate_fwd_op(q, k, self.in_norm_w, self.rms_norm_eps)
        else:
            if self.short_conv_mode == "none":
                q = q_proj.movedim(-1, 1).contiguous()
                k = k_proj.movedim(-1, 1).contiguous()
                v = v_proj.movedim(-1, 1).contiguous()
                qkv_dtype = q.dtype
            else:
                assert self.short_conv is not None
                qkv = torch.cat((q_proj, k_proj, v_proj), dim=-1).movedim(-1, 1).contiguous()
                if self.short_conv_mode == "3d":
                    if self.causal_temporal:
                        qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                    qkv = self.short_conv(qkv)
                elif self.short_conv_mode == "spatial_2d":
                    qkv = self.short_conv(qkv)
                else:  # separable
                    assert self.short_conv_t is not None
                    qkv = self.short_conv(qkv)
                    if self.causal_temporal:
                        qkv = F.pad(qkv, (0, 0, 0, 0, 2, 0))
                    qkv = self.short_conv_t(qkv)
                q, k, v = qkv.chunk(3, dim=1)
                qkv_dtype = qkv.dtype
            q_hat = F.normalize(q.float(), p=2.0, dim=1, eps=1e-12)
            z = self._rmsnorm_cf_pytorch(q_hat * F.silu(k.float()), self.in_norm_w, self.rms_norm_eps).to(qkv_dtype)

        # 3 & 4. Long Convolution: Factorized 2D-HW + Exact 1D-T OR Joint 3D FFT-Conv
        if self.spatial_temporal_mode != "3d":
            assert self.temporal_kernel is not None
            k_spec: tuple[Any, ...] | None = None
            if use_eval_cache:
                cache_key = (
                    "2d1d", T, H, W, self.causal_temporal, use_triton,
                    self.allow_reduced_precision, nvsubq_tile,
                    z.device.type, z.device.index, z.dtype,
                )
                cached = self._eval_filter_cache.get(cache_key)
                if cached is not None:
                    kern_hw, kern_t, k_spec = cached
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        if self._can_use_fused_siren3_mask(None, use_triton):
                            kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2).contiguous()
                        else:
                            kern_blh, coords = self.kernel_gen((1, H, W), conditioning=None, use_triton=use_triton)
                            kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2).contiguous()
                        kern_t = self.temporal_kernel(
                            T, conditioning=None, causal=self.causal_temporal, out_dtype=z.dtype
                        ).contiguous()
                        if z_is_btchw and nvsubq_tile is not None:
                            kf_nvsubq = nvsubq_build_eval_kf(
                                kern_hw, self.shortcut, H - 1, W - 1, nvsubq_tile, z.dtype
                            )
                            k_spec = ("nvsubq_kf", nvsubq_tile, kf_nvsubq)
                        elif use_triton and self.allow_reduced_precision:
                            KH, KW = kern_hw.shape[-2], kern_hw.shape[-1]
                            prec = _dot_prec_for_dtype(z.dtype)
                            if _can_use_nyq64(H, W, KH, KW, H - 1, W - 1):
                                C_k = self.kernel_channels
                                tabk = _get_spatial_2d_dft_tables(KH, KW, 64, 64, 0, 0, KH, KW, z.device)
                                Kr = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                                Ki = torch.empty((C_k, 64, 32), device=z.device, dtype=torch.float32)
                                Knr = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                                Kni = torch.empty((C_k, 64), device=z.device, dtype=torch.float32)
                                _rfft2_64_s32_kernel[(C_k,)](
                                    kern_hw.view(C_k, KH, KW),
                                    tabk["Wr_re32"], tabk["Wr_im32"], tabk["w_sign"],
                                    tabk["Wh_re"], tabk["Wh_im"],
                                    Kr, Ki, Knr, Kni,
                                    H_in=KH, W_in=KW,
                                    H_in_pad=_next_pow2_min16(KH), W_in_pad=_next_pow2_min16(KW),
                                    PREC=prec, num_warps=4,
                                )
                                k_spec = ("nyq64", Kr, Ki, Knr, Kni)
                            elif (2 * H) <= 32 and (2 * W) <= 32:
                                FH, FW = 2 * H, 2 * W
                                FW_half = FW // 2 + 1
                                C_k = self.kernel_channels
                                Kr, Ki = _run_triton_rfft2(kern_hw, FH, FW, prec, spec_dtype=torch.float32)
                                k_spec = ("small", Kr.view(C_k, FH, FW_half), Ki.view(C_k, FH, FW_half))
                            elif _HYENA_WAVE10_ENABLED and z.is_cuda:
                                fw_w10 = _w10_select_toeplitz_fw(H, W, KH, KW, H - 1, W - 1)
                                if fw_w10 > 0:
                                    tab_w10 = _w10_get_1d_dft_tables(W, KW, fw_w10, W - 1, z.device)
                                    Kr_w10, Ki_w10 = _w10_launch_rfft1d_k(kern_hw.contiguous(), fw_w10, tab_w10, prec)
                                    k_spec = ("toep_w10", fw_w10, Kr_w10, Ki_w10)
                    if len(self._eval_filter_cache) >= 8:
                        self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
                    self._eval_filter_cache[cache_key] = (kern_hw, kern_t, k_spec)
            else:
                if self._can_use_fused_siren3_mask(cond, use_triton, z_dtype=z.dtype):
                    kern_hw = self._run_fused_siren3_mask_bhl((1, H, W), out_is_bf16=False).squeeze(2)
                else:
                    kern_blh, coords = self.kernel_gen((1, H, W), conditioning=cond, use_triton=use_triton)
                    kern_hw = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton).squeeze(2)
                kern_t = self.temporal_kernel(
                    T, conditioning=cond, causal=self.causal_temporal, out_dtype=z.dtype
                )

            # 4a. Spatial 2D-HW FFT-Conv + spatial shortcut: h_hw = (K_2D *_{HW} z) + s_hw * z
            if z_is_btchw and nvsubq_tile is not None:
                if k_spec is not None and k_spec[0] == "nvsubq_kf":
                    h_hw = nvsubq_eval_fftconv2d_btchw(z, k_spec[2])
                else:
                    h_hw = nvsubq_fused_fftconv2d_btchw(z, kern_hw, self.shortcut, H - 1, W - 1, nvsubq_tile)
            elif use_triton and (self.allow_reduced_precision or z.dtype == torch.float32):
                if k_spec is not None:
                    h_hw = self._run_fftconv2d_eval_cached(z, k_spec, H - 1, W - 1)
                else:
                    KH_cur, KW_cur = int(kern_hw.shape[-2]), int(kern_hw.shape[-1])
                    if (
                        (not _HYENA_WAVE10_ENABLED)
                        or _can_use_nyq64(H, W, KH_cur, KW_cur, H - 1, W - 1)
                        or ((2 * H) <= 32 and (2 * W) <= 32)
                    ):
                        save_fft = bool(self.save_fft_cache and torch.is_grad_enabled())
                        h_hw = _hyena_fftconv2d_v1_fwd_op(
                            z,
                            kern_hw,
                            self.shortcut,
                            H - 1,
                            W - 1,
                            save_fft,
                        )
                    else:
                        h_hw = _hyena640_fftconv2d_fwd_op(
                            z,
                            kern_hw,
                            self.shortcut,
                            H - 1,
                            W - 1,
                        )
            else:
                k_exp = (
                    kern_hw
                    if self.kernel_group_size == 1
                    else kern_hw.repeat_interleave(self.kernel_group_size, dim=1)
                )
                fft_hw = (2 * H, 2 * W)
                fx = torch.fft.rfft2(z.float(), s=fft_hw, dim=(3, 4))
                fk = torch.fft.rfft2(k_exp.float(), s=fft_hw, dim=(2, 3)).unsqueeze(2)
                h_full = torch.fft.irfft2(fx * fk, s=fft_hw, dim=(3, 4))
                h_hw = (
                    h_full[:, :, :, H - 1 : 2 * H - 1, W - 1 : 2 * W - 1]
                    + self.shortcut.float().view(1, C, 1, 1, 1) * z.float()
                ).to(z.dtype)
            # 4b & 5. Seam 2 fused 1D-T temporal conv + outer gate + RMSNorm (+ fused MXFP8 wo when eligible!)
            use_seam2_triton = use_triton and T <= 32 and (self.allow_reduced_precision or h_hw.dtype == torch.float32)
            if (
                use_seam2_triton
                and wo_fn is None
                and self.wo is not None
                and self._can_use_fused_post_fft_wo_mxfp8(h_hw, B * T * H * W)
            ):
                if z_is_btchw:
                    out = hyena_q3_post_fft_mxfp8_wo_btchw(
                        h_hw,
                        kern_t,
                        self.temporal_kernel.shortcut_t,
                        v,
                        self.out_norm_w,
                        self.wo.weight,
                        self.rms_norm_eps,
                        self.causal_temporal,
                    )
                else:
                    out = hyena_q3_post_fft_mxfp8_wo(
                        h_hw,
                        kern_t,
                        self.temporal_kernel.shortcut_t,
                        v,
                        self.out_norm_w,
                        self.wo.weight,
                        self.rms_norm_eps,
                        self.causal_temporal,
                    )
                return out.view(B, T * H * W, C) if is_flat else out
            if use_seam2_triton:
                if z_is_btchw:
                    y_blh = hyena_q3_post_fft_btchw(
                        h_hw,
                        kern_t,
                        self.temporal_kernel.shortcut_t,
                        v,
                        self.out_norm_w,
                        self.rms_norm_eps,
                        self.causal_temporal,
                    )
                else:
                    y_blh = hyena_q3_post_fft(
                        h_hw,
                        kern_t,
                        self.temporal_kernel.shortcut_t,
                        v,
                        self.out_norm_w,
                        self.rms_norm_eps,
                        self.causal_temporal,
                    )
            else:
                if use_triton and T > 32 and nvsubq_conv1d_t_eligible(
                    T, int(kern_t.shape[-1]), int(kern_t.shape[0]), h_hw.dtype, h_hw.device,
                    causal=self.causal_temporal,
                ):
                    h_tot = nvsubq_conv1d_t_long(
                        h_hw,
                        kern_t,
                        self.temporal_kernel.shortcut_t,
                        causal=self.causal_temporal,
                        allow_reduced_precision=self.allow_reduced_precision,
                        is_btchw=z_is_btchw,
                    )
                else:
                    h_hw_bhl = h_hw.transpose(1, 2).contiguous() if z_is_btchw else h_hw
                    h_tot = self._conv1d_t_pytorch(
                        h_hw_bhl, kern_t, self.temporal_kernel.shortcut_t, self.causal_temporal, self.kernel_group_size
                    )
                if use_triton:
                    y_blh, _ = _hyena_outer_gate_fwd_op(
                        h_tot, h_tot, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, False
                    )
                else:
                    y_cf = self._rmsnorm_cf_pytorch(
                        torch.sigmoid(v.float()) * h_tot.float(), self.out_norm_w, self.rms_norm_eps
                    ).to(z.dtype)
                    y_blh = y_cf.movedim(1, -1).contiguous()
        else:
            # Joint 3D mode (100% backward-compatible default + eval filter cache)
            if use_eval_cache:
                cache_key = (
                    "3d", T, H, W, self.causal_temporal, use_triton,
                    self.allow_reduced_precision, z.device.type, z.device.index, z.dtype,
                )
                cached = self._eval_filter_cache.get(cache_key)
                if cached is not None:
                    kern_bhl, crop_t, crop_h, crop_w = cached
                else:
                    with torch.inference_mode(False), torch.no_grad():
                        if self._can_use_fused_siren3_mask(None, use_triton):
                            kern_bhl = self._run_fused_siren3_mask_bhl((T, H, W), out_is_bf16=False)
                        else:
                            kern_blh, coords = self.kernel_gen((T, H, W), conditioning=None, use_triton=use_triton)
                            kern_bhl = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
                        if self.causal_temporal:
                            kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
                            crop_t, crop_h, crop_w = 0, H - 1, W - 1
                        else:
                            kern_bhl = kern_bhl.contiguous()
                            crop_t, crop_h, crop_w = T - 1, H - 1, W - 1
                    if len(self._eval_filter_cache) >= 8:
                        self._eval_filter_cache.pop(next(iter(self._eval_filter_cache)))
                    self._eval_filter_cache[cache_key] = (kern_bhl, crop_t, crop_h, crop_w)
            else:
                if self._can_use_fused_siren3_mask(cond, use_triton, z_dtype=z.dtype):
                    kern_bhl = self._run_fused_siren3_mask_bhl((T, H, W), out_is_bf16=False)
                else:
                    kern_blh, coords = self.kernel_gen((T, H, W), conditioning=cond, use_triton=use_triton)
                    kern_bhl = self.mask.apply_and_to_bhl(kern_blh, coords, use_triton=use_triton)
                if self.causal_temporal:
                    kern_bhl = kern_bhl[:, :, T - 1 :, :, :].contiguous()
                    crop_t, crop_h, crop_w = 0, H - 1, W - 1
                else:
                    crop_t, crop_h, crop_w = T - 1, H - 1, W - 1

            gs = int(self.kernel_group_size)
            max_c = (65535 // max(B * T, 1) // gs) * gs
            use_3d_triton = use_triton and (2 * T) <= 64 and max_c >= gs and (self.allow_reduced_precision or z.dtype == torch.float32)
            if use_3d_triton:
                if (B * C * T) > 65535:
                    chunk_3d = self.fft_chunk_size
                    if chunk_3d <= 0 or (B * chunk_3d * T) > 65535 or (chunk_3d % gs != 0):
                        chunk_3d = min(C, max_c)
                    parts = []
                    for c0 in range(0, C, chunk_3d):
                        c1 = min(C, c0 + chunk_3d)
                        parts.append(
                            _hyena_fftconv3d_fwd_op(
                                z[:, c0:c1].contiguous(),
                                kern_bhl[:, c0 // gs : c1 // gs].contiguous(),
                                crop_t,
                                crop_h,
                                crop_w,
                                0,
                                False,
                            )
                        )
                    h_conv = torch.cat(parts, dim=1)
                else:
                    chunk = self.fft_chunk_size
                    if chunk == 0:
                        if kern_bhl.shape[0] == B and B > 1 and (B * C * T * H * W) >= 8_000_000:
                            chunk = -1
                        elif (H >= 128 or W >= 128) and C > 128 and self.kernel_group_size == 1:
                            chunk = 128
                    h_conv = _hyena_fftconv3d_fwd_op(
                        z,
                        kern_bhl,
                        crop_t,
                        crop_h,
                        crop_w,
                        chunk,
                        self.save_fft_cache and torch.is_grad_enabled(),
                    )
                y_blh, _ = _hyena_outer_gate_fwd_op(
                    h_conv, z, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, True
                )
            else:
                k_exp = (
                    kern_bhl
                    if self.kernel_group_size == 1
                    else kern_bhl.repeat_interleave(self.kernel_group_size, dim=1)
                )
                fft_shape = (2 * T, 2 * H, 2 * W)
                fx = torch.fft.rfftn(z.float(), s=fft_shape, dim=(2, 3, 4))
                fk = torch.fft.rfftn(k_exp.float(), s=fft_shape, dim=(2, 3, 4))
                h_full = torch.fft.irfftn(fx * fk, s=fft_shape, dim=(2, 3, 4))
                # nvSubquadratic #155: accumulate conv + shortcut in FP32 and round once to z.dtype
                h_tot = (
                    h_full[:, :, crop_t : crop_t + T, crop_h : crop_h + H, crop_w : crop_w + W]
                    + self.shortcut.float().view(1, C, 1, 1, 1) * z.float()
                ).to(z.dtype)
                if use_triton:
                    y_blh, _ = _hyena_outer_gate_fwd_op(
                        h_tot, h_tot, v, self.shortcut, self.out_norm_w, self.rms_norm_eps, False
                    )
                else:
                    y_cf = self._rmsnorm_cf_pytorch(
                        torch.sigmoid(v.float()) * h_tot.float(), self.out_norm_w, self.rms_norm_eps
                    ).to(z.dtype)
                    y_blh = y_cf.movedim(1, -1).contiguous()

        if self.wo is not None:
            out = wo_fn(y_blh) if wo_fn is not None else self.wo(y_blh)
        else:
            out = y_blh
        return out.view(B, T * H * W, C) if is_flat else out

    def forward(
        self,
        x: torch.Tensor,
        *,
        grid_thw: tuple[int, int, int] | None = None,
        conditioning: torch.Tensor | None = None,
        prompt_mask: torch.Tensor | None = None,
        z_fg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Forward pass on `[B, T, H, W, C_in]` (or `[B, L, C_in]` with `grid_thw`)."""
        is_flat = x.ndim == 3
        if is_flat:
            if grid_thw is None:
                raise ValueError("grid_thw=(T, H, W) is required when passing flattened [B, L, C] input")
            B, L, C_in = x.shape
            T, H, W = grid_thw
            if L != T * H * W:
                raise ValueError(f"Expected L={T*H*W} for grid_thw={grid_thw}, got {L}")
            x_5d = x.view(B, T, H, W, C_in)
        elif x.ndim == 5:
            B, T, H, W, C_in = x.shape
            x_5d = x
        else:
            raise ValueError(f"Expected 5D [B, T, H, W, C] or 3D [B, L, C], got shape {tuple(x.shape)}")
        if C_in != self.d_in:
            raise ValueError(f"Expected input channels C_in={self.d_in}, got {C_in}")

        q_proj = self.wq(x_5d)
        k_proj = self.wk(x_5d)
        v_proj = self.wv(x_5d)
        return self._forward_from_qkv(
            x_5d,
            q_proj,
            k_proj,
            v_proj,
            is_flat=is_flat,
            conditioning=conditioning,
            prompt_mask=prompt_mask,
            z_fg=z_fg,
        )

    def hyena_param_group_tags(self, prefix: str = "") -> dict[str, Any]:
        """Partition 100% of this HyenaND3D module's parameters into matrix vs 4 aux AdamW groups.

        Returns a dict with:
          - ``matrix_params``: list of ``(full_name, param, nn.Linear)`` for present ``wq, wk, wv, wo``
          - ``aux_siren_pos``: spatial (+ optional temporal) ``pos_linear.{weight,bias}``
          - ``aux_no_wd``: short convs, norms, shortcuts, ``omega_0_scale``, SIREN hidden weights/biases,
            readout biases, Gaussian ``std`` params, FiLM biases (wd=0)
          - ``aux_film_wd``: spatial (+ optional temporal) ``film_mlp.{0,2}.weight`` (mild wd=5e-3)
          - ``aux_decay``: spatial (+ optional temporal) SIREN ``out_linear.weight`` (Wang readout)
          - ``siren_pos_lr_scale``: float multiplier for ``aux_siren_pos``
          - ``film_weight_decay``: float WD for ``aux_film_wd``
          - ``out_linear_lr_scale``: optional LR scale for ``out_linear.weight`` (default 1.0)
        """
        p = f"{prefix}." if prefix else ""
        matrix_params: list[tuple[str, nn.Parameter, nn.Linear]] = []
        aux_siren_pos: list[tuple[str, nn.Parameter]] = []
        aux_no_wd: list[tuple[str, nn.Parameter]] = []
        aux_film_wd: list[tuple[str, nn.Parameter]] = []
        aux_decay: list[tuple[str, nn.Parameter]] = []
        seen: set[int] = set()

        def _claim(param: nn.Parameter) -> bool:
            pid = id(param)
            if pid in seen:
                return False
            seen.add(pid)
            return True

        for role in ("wq", "wk", "wv", "wo"):
            lin = getattr(self, role)
            if lin is not None and _claim(lin.weight):
                matrix_params.append((f"{p}{role}.weight", lin.weight, lin))

        if self.short_conv is not None and _claim(self.short_conv.weight):
            aux_no_wd.append((f"{p}short_conv.weight", self.short_conv.weight))
        if self.short_conv_t is not None and _claim(self.short_conv_t.weight):
            aux_no_wd.append((f"{p}short_conv_t.weight", self.short_conv_t.weight))

        for nm in ("in_norm_w", "out_norm_w", "shortcut"):
            param = getattr(self, nm)
            if _claim(param):
                aux_no_wd.append((f"{p}{nm}", param))

        def _tag_siren_like(sub: Any, sub_name: str) -> None:
            if _claim(sub.pos_linear.weight):
                aux_siren_pos.append((f"{p}{sub_name}.pos_linear.weight", sub.pos_linear.weight))
            if sub.pos_linear.bias is not None and _claim(sub.pos_linear.bias):
                aux_siren_pos.append((f"{p}{sub_name}.pos_linear.bias", sub.pos_linear.bias))
            if _claim(sub.omega_0_scale):
                aux_no_wd.append((f"{p}{sub_name}.omega_0_scale", sub.omega_0_scale))
            for i, lin in enumerate(sub.hidden_linears):
                if _claim(lin.weight):
                    aux_no_wd.append((f"{p}{sub_name}.hidden_linears.{i}.weight", lin.weight))
                if lin.bias is not None and _claim(lin.bias):
                    aux_no_wd.append((f"{p}{sub_name}.hidden_linears.{i}.bias", lin.bias))
            if _claim(sub.out_linear.weight):
                aux_decay.append((f"{p}{sub_name}.out_linear.weight", sub.out_linear.weight))
            if sub.out_linear.bias is not None and _claim(sub.out_linear.bias):
                aux_no_wd.append((f"{p}{sub_name}.out_linear.bias", sub.out_linear.bias))
            if sub.film_mlp is not None:
                for idx, m in enumerate(sub.film_mlp):
                    if isinstance(m, nn.Linear):
                        if _claim(m.weight):
                            aux_film_wd.append((f"{p}{sub_name}.film_mlp.{idx}.weight", m.weight))
                        if m.bias is not None and _claim(m.bias):
                            aux_no_wd.append((f"{p}{sub_name}.film_mlp.{idx}.bias", m.bias))

        _tag_siren_like(self.kernel_gen, "kernel_gen")
        if _claim(self.mask.std_param):
            aux_no_wd.append((f"{p}mask.std_param", self.mask.std_param))

        if self.temporal_kernel is not None:
            tk = self.temporal_kernel
            _tag_siren_like(tk, "temporal_kernel")
            if _claim(tk.std_t):
                aux_no_wd.append((f"{p}temporal_kernel.std_t", tk.std_t))
            if _claim(tk.shortcut_t):
                aux_no_wd.append((f"{p}temporal_kernel.shortcut_t", tk.shortcut_t))

        all_ids = {id(param) for param in self.parameters()}
        if seen != all_ids:
            raise AssertionError(
                f"HyenaND3D parameter partition mismatch: missing={len(all_ids - seen)}, extra={len(seen - all_ids)}"
            )

        siren_lr_scale = 1.0 / (2.0 * math.pi * self.kernel_gen.omega_0_max) if self.kernel_gen.apply_lr_scale else 1.0
        return {
            "matrix_params": matrix_params,
            "aux_siren_pos": aux_siren_pos,
            "aux_no_wd": aux_no_wd,
            "aux_film_wd": aux_film_wd,
            "aux_decay": aux_decay,
            "siren_pos_lr_scale": siren_lr_scale,
            "film_weight_decay": self.kernel_gen.film_weight_decay,
            "out_linear_lr_scale": self.out_linear_lr_scale,
        }


def invalidate_eval_filter_cache(model: nn.Module) -> int:
    """Clear eval-mode static SIREN+mask+FFT filter caches across all `HyenaND3D` modules in `model`.

    Must be called on `EMA.swap_in()` enter/exit and any manual in-place weight reload in eval mode.
    Returns the number of `HyenaND3D` modules invalidated.
    """
    count = 0
    seen: set[int] = set()
    for mod in model.modules():
        orig = getattr(mod, "_orig_mod", mod)
        if id(orig) in seen:
            continue
        seen.add(id(orig))
        if isinstance(orig, HyenaND3D):
            orig.clear_eval_filter_cache()
            count += 1
    return count


__all__ = [
    "BlockAlignedGaussianMask3D",
    "BlockDiagonalLearnableOmegaSIREN3D",
    "HyenaND3D",
    "TemporalKernel1D",
    "fftconv2d_640_pytorch",
    "get_hyena640_compiled_kernels",
    "hyena_fused_dw1d_t_inner_gate",
    "hyena_q3_post_fft",
    "hyena_q3_post_fft_mxfp8_wo",
    "hyena_q3_pre_fft",
    "invalidate_eval_filter_cache",
    "triton_crop_cast_add_shortcut_safe",
    "triton_crop_cast_safe",
    "triton_hyena_fftconv2d_640",
]
