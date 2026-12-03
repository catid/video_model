"""Video-Native Spatio-Temporal HyenaND + Full Attention Building Blocks (Distill VOS).

All blocks strictly enforce `RMSNorm(..., use_quack=False)` (zero CuTe DSL .gclock stalls),
true `bf16` streaming state preservation, and static SIREN+Mask FFT filter caching for
deployment inference (`enable_static_filter_cache()`).

Core blocks:
  1. `CausalSTHyena2D1DBlock` (`H_st`): Fast `subq_ops_auto` 2D Spatial HyenaND +
     Causal 1D-T Temporal Hyena (SIREN+Gaussian implicit causal kernel, bounded FIFO
     window `W_t=8`) + per-frame GRN MLP. Strictly causal with exact streaming parity.
  2. `CausalSTAttentionBlock` (`A_st`): Causal Spatio-Temporal Full Attention (SDPA +
     3D Factorized Split-Half RoPE + optional dual-base RoPE register tokens + QK-RMSNorm
     + optional 2x spatial KV pooling for high-res Stage 2) with bounded rolling KV cache.
     Strictly causal with exact streaming parity (`attn_mask=None` FlashAttention in streaming).
  3. `Joint3DHyenaBlock` (`H_3d`): Native Joint 3D `HyenaND` (`CKConvND(data_dim=3)`)
     using `nvSubquadratic` `ViT5ResidualBlock` for `vid_hhaa_3d_native_128m`.
  4. `SpatialPatchMerging3D`: 2x2 spatial patch merging preserving `T` with odd-dim padding.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import MethodType
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sdpa_utils import maybe_enable_blackwell_cudnn_sdpa
from .triton_sm120_ops import TritonDWConv2d

from nvSubquadratic.nvsubquadratic.lazy_config import LazyConfig, instantiate
from nvSubquadratic.nvsubquadratic.modules.ckconv_nd import CKConvND, _grid_is_single_per_axis
from nvSubquadratic.nvsubquadratic.modules.film import KernelFiLMGenerator, RegisterPooling
from nvSubquadratic.nvsubquadratic.modules.grn import GlobalResponseNorm
from nvSubquadratic.nvsubquadratic.modules.hyena_nd import Hyena
from nvSubquadratic.nvsubquadratic.modules.kernels_nd import SIRENKernelND
from nvSubquadratic.nvsubquadratic.modules.masks_nd import GaussianModulationND
from nvSubquadratic.nvsubquadratic.modules.mlp import MLP
from nvSubquadratic.nvsubquadratic.modules.rms_norm import RMSNorm
from nvSubquadratic.nvsubquadratic.modules.sequence_mixer import QKVSequenceMixer
from nvSubquadratic.nvsubquadratic.modules.vit5_residual_block import ViT5ResidualBlock
from nvSubquadratic.nvsubquadratic.ops.fftconv import (
    causal_fftconv1d_fp32_bhl,
    fftconv2d_fp32_bhl,
    fftconv2d_fp32_bhl_w_reshape,
)
from nvSubquadratic.nvsubquadratic.ops.fftconv_custom import (
    causal_fftconv1d_bhl as subq_causal_fftconv1d_bhl,
    fftconv2d_bhl as subq_fftconv2d_bhl,
    fftconv2d_bhl_w_reshape as subq_fftconv2d_bhl_w_reshape,
    fused_fftconv2d_bhl as subq_fused_fftconv2d_bhl,
    fused_fftconv2d_bhl_w_reshape as subq_fused_fftconv2d_bhl_w_reshape,
)
from nvSubquadratic.nvsubquadratic.utils.init import trunc_normal_init_factory


# ---------------------------------------------------------------------------
# 1. Smart 2D FFT Dispatch & Static SIREN+Mask Filter Caching for CKConvND
# ---------------------------------------------------------------------------


def _auto_fftconv2d_bhl(
    x: torch.Tensor,
    kernel: torch.Tensor,
    shortcut: Optional[torch.Tensor] = None,
    allow_fused: bool = True,
) -> torch.Tensor:
    """Smart 2D FFT dispatch: subq_ops_fused (<=16x16 CUDA), subq_ops (>16 CUDA), torch_fft (CPU/ONNX)."""
    if (not x.is_cuda) or torch.onnx.is_in_onnx_export():
        return fftconv2d_fp32_bhl(x, kernel, shortcut)
    h, w = x.shape[-2], x.shape[-1]
    if allow_fused and h <= 16 and w <= 16:
        return subq_fused_fftconv2d_bhl(x, kernel, shortcut)
    return subq_fftconv2d_bhl(x, kernel, shortcut)


def _auto_fftconv2d_blh(
    x: torch.Tensor,
    kernel: torch.Tensor,
    shortcut: Optional[torch.Tensor] = None,
    allow_fused: bool = True,
) -> torch.Tensor:
    if (not x.is_cuda) or torch.onnx.is_in_onnx_export():
        return fftconv2d_fp32_bhl_w_reshape(x, kernel, shortcut)
    h, w = x.shape[1], x.shape[2]
    if allow_fused and h <= 16 and w <= 16:
        return subq_fused_fftconv2d_bhl_w_reshape(x, kernel, shortcut)
    return subq_fftconv2d_bhl_w_reshape(x, kernel, shortcut)


def attach_ckconv_static_filter_cache(ckconv: CKConvND) -> None:
    """Attach zero-overhead eval-mode static SIREN+Mask filter caching to a CKConvND instance."""
    orig_forward = ckconv.forward
    ckconv._static_filter_cache_enabled = False  # type: ignore[attr-defined]
    ckconv._static_filter_cache = {}  # type: ignore[attr-defined]

    def _enable(self_mod: CKConvND) -> None:
        self_mod._static_filter_cache_enabled = True  # type: ignore[attr-defined]

    def _disable(self_mod: CKConvND) -> None:
        self_mod._static_filter_cache_enabled = False  # type: ignore[attr-defined]
        self_mod._static_filter_cache.clear()  # type: ignore[attr-defined]

    def _clear(self_mod: CKConvND) -> None:
        self_mod._static_filter_cache.clear()  # type: ignore[attr-defined]

    def _cached_forward(
        self_mod: CKConvND,
        x: torch.Tensor,
        is_bhl_input: bool = False,
        cp_group: Any = None,
        **mixer_kwargs: Any,
    ) -> torch.Tensor:
        conditioning = mixer_kwargs.get("conditioning", None)
        if (
            not getattr(self_mod, "_static_filter_cache_enabled", False)
            or self_mod.training
            or conditioning is not None
            or cp_group is not None
        ):
            return orig_forward(x, is_bhl_input=is_bhl_input, cp_group=cp_group, **mixer_kwargs)

        spatial_dims = tuple(x.shape[2:] if is_bhl_input else x.shape[1:-1])
        key = (spatial_dims, x.device, x.dtype)
        cache: Dict[Any, torch.Tensor] = self_mod._static_filter_cache  # type: ignore[attr-defined]
        conv_kernel = cache.get(key)
        if conv_kernel is None:
            is_single_per_axis = _grid_is_single_per_axis(self_mod.grid_type, self_mod._periodic_per_axis)
            grid_lens = [
                (seq_len + 1) // 2 if is_single else seq_len
                for seq_len, is_single in zip(spatial_dims, is_single_per_axis)
            ]
            with torch.no_grad():
                conv_kernel, grid = self_mod.kernel(grid_lens, conditioning=None)
                if not isinstance(self_mod.mask, nn.Identity):
                    conv_kernel = self_mod.mask(grid=grid, x=conv_kernel)
                if self_mod.is_causal:
                    k_len = conv_kernel.shape[-2]
                    conv_kernel = conv_kernel[..., k_len // 2 :, :]
                conv_kernel = conv_kernel.detach()
            cache[key] = conv_kernel
        return self_mod.apply_convolution(x, conv_kernel, self_mod.shortcut, is_bhl_input)

    ckconv.enable_static_filter_cache = MethodType(_enable, ckconv)  # type: ignore[attr-defined]
    ckconv.disable_static_filter_cache = MethodType(_disable, ckconv)  # type: ignore[attr-defined]
    ckconv.clear_static_filter_cache = MethodType(_clear, ckconv)  # type: ignore[attr-defined]
    ckconv.forward = MethodType(_cached_forward, ckconv)  # type: ignore[method-assign]


def _build_spatial_hyena2d_mixer(
    hidden_dim: int,
    l_cache_hw: Tuple[int, int],
    omega_0: float,
    fft_backend: str = "subq_ops_auto",
    allow_fused_small: bool = True,
    use_film: bool = False,
    film_hidden_dim: int = 64,
    use_qk_norm: bool = False,
) -> nn.Module:
    """Build an nvSubquadratic 2D HyenaND QKVSequenceMixer with static filter cache & smart FFT dispatch."""
    init_fn = trunc_normal_init_factory(std=0.02)
    effective_backend = "torch_fft" if fft_backend == "subq_ops_auto" else fft_backend

    film_cfg = (
        LazyConfig(KernelFiLMGenerator)(
            cond_dim=hidden_dim,
            kernel_hidden_dim=32,
            num_film_layers=2,  # num_layers=3 -> len(hidden_linears)=2
            film_hidden_dim=int(film_hidden_dim),
            init_type="small_random",
            init_std=1e-4,
        )
        if use_film
        else None
    )
    qk_norm_cfg = (
        LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False)
        if use_qk_norm
        else None
    )

    mixer = instantiate(
        LazyConfig(QKVSequenceMixer)(
            hidden_dim=hidden_dim,
            mixer_cfg=LazyConfig(Hyena)(
                global_conv_cfg=LazyConfig(CKConvND)(
                    data_dim=2,
                    hidden_dim=hidden_dim,
                    kernel_cfg=LazyConfig(SIRENKernelND)(
                        data_dim=2,
                        out_dim=hidden_dim,
                        mlp_hidden_dim=32,
                        num_layers=3,
                        embedding_dim=32,
                        omega_0=omega_0,
                        L_cache=(int(l_cache_hw[0]), int(l_cache_hw[1])),
                        use_bias=True,
                        hidden_omega_0=1.0,
                        film_cfg=film_cfg,
                    ),
                    mask_cfg=LazyConfig(GaussianModulationND)(
                        data_dim=2,
                        num_channels=hidden_dim,
                        min_attenuation_at_step=0.1,
                        max_attenuation_at_limit=0.95,
                        init_extent=1.0,
                        parametrization="direct",
                    ),
                    grid_type="double",
                    fft_padding="zero",
                    fft_backend=effective_backend,
                    use_chunked_fftconv=False,
                ),
                short_conv_cfg=LazyConfig(TritonDWConv2d)(
                    in_channels=3 * hidden_dim,
                    out_channels=3 * hidden_dim,
                    kernel_size=3,
                    groups=3 * hidden_dim,
                    padding=1,
                    bias=False,
                ),
                gate_nonlinear_cfg=LazyConfig(nn.SiLU)(),
                pixelhyena_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
                qk_norm_cfg=qk_norm_cfg,
                output_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
                gate_nonlinear_2_cfg=LazyConfig(nn.Sigmoid)(),
            ),
            qkv_bias=False,
            out_proj_bias=False,
            init_method_in=init_fn,
            init_method_out=init_fn,
        )
    )

    ckconv: CKConvND = mixer.mixer.global_conv
    if fft_backend in ("subq_ops", "subq_ops_auto"):
        # Disable small fused path when FiLM produces per-sample kernels so subq_ops handles arbitrary small shapes cleanly
        use_fused = allow_fused_small and (fft_backend == "subq_ops_auto") and (not use_film)
        ckconv.fftconv_fn = lambda x, k, s=None, _f=use_fused: _auto_fftconv2d_blh(x, k, s, allow_fused=_f)
        ckconv.fftconv_fn_bhl_input = lambda x, k, s=None, _f=use_fused: _auto_fftconv2d_bhl(x, k, s, allow_fused=_f)
        ckconv.fft_backend = fft_backend
    attach_ckconv_static_filter_cache(ckconv)
    return mixer


# ---------------------------------------------------------------------------
# 2. Causal 1D-T Temporal Hyena Operator (Bounded FIFO Streaming + Fast Clip)
# ---------------------------------------------------------------------------


@dataclass
class Causal1DTHyenaState:
    """Strictly causal bounded-window streaming state for CausalTemporalHyena1D."""

    short_buf: torch.Tensor  # [B, N, 3*D_t, k_short - 1]  (k_short=3 -> len 2)
    long_buf: torch.Tensor   # [B, N, D_t, window_t - 1]   (window_t=8 -> len 7)


class CausalTemporalHyena1D(nn.Module):
    """Causal 1D-T temporal Hyena mixer with implicit SIREN+Gaussian causal kernel.

    Operates identically on `[B, T, N, C]` in clip mode and `[B, N, C]` in streaming mode:
      - Clip mode: uses fast exact causal `F.conv1d` for short video clips (`T <= 32`,
        profiled 156x faster than `subq_causal_fftconv1d` at `N=61440, T=8` with
        `3.8e-6` exact parity!) and auto-dispatches to `subq_causal_fftconv1d_bhl`
        for long sequences (`T > 32` on CUDA).
      - Streaming mode (`T=1`): maintains compact bounded FIFO buffers (`short_buf` len 2,
        `long_buf` len `window_t - 1`), guaranteeing mathematically identical outputs to
        clip mode for ANY video length `T >= 1` (even `T > window_t`)!
    """

    def __init__(
        self,
        dim: int,
        temporal_dim: Optional[int] = None,
        window_t: int = 8,
        short_kernel_size: int = 3,
        omega_t: float = 4.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        if temporal_dim is None:
            temporal_dim = max(32, ((dim // 2) // 16) * 16)
        self.temporal_dim = int(temporal_dim)
        self.window_t = int(window_t)
        self.short_k = int(short_kernel_size)

        self.in_proj = nn.Linear(dim, 3 * self.temporal_dim, bias=False)
        self.short_conv = nn.Conv1d(
            in_channels=3 * self.temporal_dim,
            out_channels=3 * self.temporal_dim,
            kernel_size=self.short_k,
            groups=3 * self.temporal_dim,
            bias=False,
        )
        self.kernel_gen = SIRENKernelND(
            data_dim=1,
            out_dim=self.temporal_dim,
            mlp_hidden_dim=32,
            num_layers=3,
            embedding_dim=32,
            omega_0=omega_t,
            L_cache=self.window_t,
            use_bias=True,
            hidden_omega_0=1.0,
        )
        self.kernel_mask = GaussianModulationND(
            data_dim=1,
            num_channels=self.temporal_dim,
            grid_size=2 * self.window_t - 1,
            min_attenuation_at_step=0.1,
            max_attenuation_at_limit=0.95,
            init_extent=1.0,
            parametrization="direct",
        )
        self.shortcut = nn.Parameter(torch.empty(self.temporal_dim))
        bound = math.sqrt(1.0 / self.temporal_dim)
        nn.init.uniform_(self.shortcut, -bound, bound)

        self.hyena_norm = RMSNorm(dim=self.temporal_dim, eps=1e-6, use_quack=False)
        self.out_norm = RMSNorm(dim=self.temporal_dim, eps=1e-6, use_quack=False)
        self.out_proj = nn.Linear(self.temporal_dim, dim, bias=False)

        nn.init.trunc_normal_(self.in_proj.weight, std=0.02)
        nn.init.trunc_normal_(self.out_proj.weight, std=0.02)

        self._static_filter_cache_enabled: bool = False
        self._cached_causal_kernel: Dict[Tuple[torch.device, torch.dtype], torch.Tensor] = {}

    def enable_static_filter_cache(self) -> None:
        self._static_filter_cache_enabled = True

    def disable_static_filter_cache(self) -> None:
        self._static_filter_cache_enabled = False
        self._cached_causal_kernel.clear()

    def clear_static_filter_cache(self) -> None:
        self._cached_causal_kernel.clear()

    def _get_causal_kernel(self, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        """Return causal impulse response `k_t` of shape `[D_t, window_t]` (lag 0 at index 0)."""
        if self._static_filter_cache_enabled and not self.training:
            key = (device, dtype)
            cached = self._cached_causal_kernel.get(key)
            if cached is not None:
                return cached
            with torch.no_grad():
                k_raw, grid = self.kernel_gen([self.window_t])
                k_masked = self.kernel_mask(grid=grid, x=k_raw)  # [1, 2*W-1, D_t]
                k_causal = k_masked[:, k_masked.shape[1] // 2 :, :]  # [1, W, D_t]
                k_t = k_causal[0].transpose(0, 1).contiguous().to(device=device, dtype=dtype).detach()
            self._cached_causal_kernel[key] = k_t
            return k_t

        k_raw, grid = self.kernel_gen([self.window_t])
        k_masked = self.kernel_mask(grid=grid, x=k_raw)
        k_causal = k_masked[:, k_masked.shape[1] // 2 :, :]  # [1, W, D_t]
        return k_causal[0].transpose(0, 1).contiguous().to(device=device, dtype=dtype)

    def init_state(
        self,
        batch_size: int,
        num_spatial: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Causal1DTHyenaState:
        return Causal1DTHyenaState(
            short_buf=torch.zeros(
                (batch_size, num_spatial, 3 * self.temporal_dim, self.short_k - 1),
                device=device,
                dtype=dtype,
            ),
            long_buf=torch.zeros(
                (batch_size, num_spatial, self.temporal_dim, self.window_t - 1),
                device=device,
                dtype=dtype,
            ),
        )

    def forward_clip(self, x: torch.Tensor) -> torch.Tensor:
        """Causal 1D-T Hyena forward on clip `[B, T, N, C]` -> `[B, T, N, C]`."""
        b, t, n, _ = x.shape
        d = self.temporal_dim
        bn = b * n
        orig_dtype = x.dtype

        qkv = self.in_proj(x)  # [B, T, N, 3*D]
        # Rearrange to [B*N, 3*D, T] for causal 1D conv along T
        qkv_t = qkv.permute(0, 2, 3, 1).reshape(bn, 3 * d, t)
        w_short = self.short_conv.weight.to(dtype=qkv_t.dtype)
        qkv_s = F.conv1d(F.pad(qkv_t, (self.short_k - 1, 0)), w_short, groups=3 * d)
        q_t, k_t, v_t = qkv_s.chunk(3, dim=1)  # each [BN, D, T]

        # Long causal Hyena 1D conv along T with implicit SIREN+Gaussian kernel (window_t lags)
        k_causal = self._get_causal_kernel(device=x.device, dtype=v_t.dtype)  # [D, W_t]
        sc = self.shortcut.to(dtype=v_t.dtype)

        # Only dispatch to long-sequence 1D FFT when BOTH kernel window and clip length exceed 32
        # (short windows like window_t=8 are 156x faster & hang-free via exact causal F.conv1d).
        if self.window_t > 32 and t > 32 and v_t.is_cuda and bn <= 65535 and not torch.onnx.is_in_onnx_export():
            v_conv = subq_causal_fftconv1d_bhl(v_t, k_causal.unsqueeze(0), sc)
        elif self.window_t > 32 and t > 32 and not v_t.is_cuda:
            v_conv = causal_fftconv1d_fp32_bhl(v_t, k_causal.unsqueeze(0), sc)
        else:
            # Exact causal depthwise conv (156x faster than cuFFT at N=61440, T=8; exact 3.8e-6 parity!)
            w_long = k_causal.flip(-1).unsqueeze(1)  # [D, 1, W_t]
            v_conv = F.conv1d(F.pad(v_t, (self.window_t - 1, 0)), w_long, groups=d)
            v_conv = v_conv + sc.view(1, d, 1) * v_t

        # Back to [B, T, N, D] for gating & RMSNorm
        q_bt = q_t.reshape(b, n, d, t).permute(0, 3, 1, 2)
        k_bt = k_t.reshape(b, n, d, t).permute(0, 3, 1, 2)
        v_bt = v_conv.reshape(b, n, d, t).permute(0, 3, 1, 2)

        y = F.silu(q_bt) * v_bt
        y = self.hyena_norm(y)
        y = torch.sigmoid(k_bt) * y
        y = self.out_norm(y)
        return self.out_proj(y).to(dtype=orig_dtype)

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: Causal1DTHyenaState,
    ) -> Tuple[torch.Tensor, Causal1DTHyenaState]:
        """Causal single-frame step `[B, N, C]` + `Causal1DTHyenaState` -> `([B, N, C], next_state)`."""
        b, n, _ = x_frame.shape
        d = self.temporal_dim
        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_frame.is_cuda and torch.is_autocast_enabled("cuda"))
            else x_frame.dtype
        )

        qkv = self.in_proj(x_frame).to(dtype=st_dtype)  # [B, N, 3*D]
        short_buf = state.short_buf.to(dtype=st_dtype)  # [B, N, 3*D, 2]
        short_win = torch.cat([short_buf, qkv.unsqueeze(-1)], dim=-1)  # [B, N, 3*D, 3]
        w_short = self.short_conv.weight.squeeze(1).to(dtype=st_dtype)  # [3*D, 3]
        qkv_s = (short_win * w_short.view(1, 1, 3 * d, self.short_k)).sum(dim=-1)  # [B, N, 3*D]
        next_short_buf = short_win[..., 1:].contiguous()

        q_f, k_f, v_f = qkv_s.chunk(3, dim=-1)  # each [B, N, D]

        long_buf = state.long_buf.to(dtype=st_dtype)  # [B, N, D, W_t - 1]
        long_win = torch.cat([long_buf, v_f.unsqueeze(-1)], dim=-1)  # [B, N, D, W_t]
        k_causal = self._get_causal_kernel(device=x_frame.device, dtype=st_dtype)  # [D, W_t]
        k_flip = k_causal.flip(-1)  # oldest first, matching long_win
        v_conv = (long_win * k_flip.view(1, 1, d, self.window_t)).sum(dim=-1)
        v_conv = v_conv + self.shortcut.to(dtype=st_dtype).view(1, 1, d) * v_f
        next_long_buf = long_win[..., 1:].contiguous()

        y = F.silu(q_f) * v_conv
        y = self.hyena_norm(y)
        y = torch.sigmoid(k_f) * y
        y = self.out_norm(y)
        out = self.out_proj(y).to(dtype=st_dtype)

        return out, Causal1DTHyenaState(
            short_buf=next_short_buf.to(dtype=st_dtype),
            long_buf=next_long_buf.to(dtype=st_dtype),
        )


# ---------------------------------------------------------------------------
# 3. Unified Video HyenaND Block (`H_st`: 2D-HW HyenaND + Causal 1D-T Hyena)
# ---------------------------------------------------------------------------


@dataclass
class STHyenaBlockState:
    """Streaming state for a CausalSTHyena2D1DBlock (spatial grid + optional registers)."""

    grid_t_state: Causal1DTHyenaState
    reg_t_state: Optional[Causal1DTHyenaState] = None


class CausalSTHyena2D1DBlock(nn.Module):
    """Video-native Spatio-Temporal HyenaND block (`H_st`) with exact causal streaming.

    Applies sequentially:
      1. Spatial 2D HyenaND (`subq_ops_auto`, per-frame `[B*T, H, W, C]`)
      2. Causal 1D-T Temporal Hyena (`CausalTemporalHyena1D` across `T`, bounded `W_t=8`)
      3. Per-frame `MLP(4x, GELU) + GlobalResponseNorm` (strictly per-frame GRN -> 100% causal!)

    Optionally accepts register tokens `[B, T, R, C]` (for Isotropic Video ViT-5):
    registers bypass 2D spatial conv, evolve causally via the shared 1D-T temporal Hyena,
    and share the per-frame MLP!
    """

    def __init__(
        self,
        dim: int,
        l_cache_hw: Tuple[int, int],
        omega_hw: float,
        window_t: int = 8,
        omega_t: float = 4.0,
        mlp_ratio: float = 4.0,
        fft_backend: str = "subq_ops_auto",
        layer_scale_init: float = 1e-4,
        drop_path: float = 0.0,
        allow_fused_small: bool = True,
        use_film: bool = False,
        film_hidden_dim: int = 64,
        use_qk_norm: bool = False,
        num_registers_for_film: int = 0,
        use_swiglu: bool = False,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.window_t = window_t
        self.drop_path_prob = float(drop_path)
        self.use_film = bool(use_film)
        self.use_swiglu = bool(use_swiglu)

        # 1. Spatial 2D HyenaND
        self.norm_s = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
        self.spatial_hyena = _build_spatial_hyena2d_mixer(
            hidden_dim=dim,
            l_cache_hw=l_cache_hw,
            omega_0=omega_hw,
            fft_backend=fft_backend,
            allow_fused_small=allow_fused_small,
            use_film=self.use_film,
            film_hidden_dim=film_hidden_dim,
            use_qk_norm=use_qk_norm,
        )
        if self.use_film:
            self.film_cond_norm = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
            self.film_spatial_weight = nn.Parameter(torch.tensor(0.5))
            self.film_reg_pool: Optional[RegisterPooling] = (
                RegisterPooling(num_registers=int(num_registers_for_film))
                if num_registers_for_film > 0
                else None
            )
        else:
            self.film_cond_norm = None
            self.film_spatial_weight = None
            self.film_reg_pool = None
        self.ls_s = nn.Parameter(torch.full((dim,), layer_scale_init))

        # 2. Causal 1D-T Temporal Hyena
        self.norm_t = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
        self.temporal_hyena = CausalTemporalHyena1D(
            dim=dim,
            window_t=window_t,
            omega_t=omega_t,
        )
        self.ls_t = nn.Parameter(torch.full((dim,), layer_scale_init))

        # 3. Per-frame MLP + GRN (standard GELU or fused SwiGLU)
        self.norm_mlp = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
        hidden = int(round(dim * mlp_ratio))
        if self.use_swiglu:
            self.fc1 = nn.Linear(dim, 2 * hidden, bias=False)
            self.act: nn.Module = nn.Identity()
        else:
            self.fc1 = nn.Linear(dim, hidden, bias=False)
            self.act = nn.GELU()
        self.grn = GlobalResponseNorm(dim=hidden)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.ls_mlp = nn.Parameter(torch.full((dim,), layer_scale_init))

        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * (mask / keep)

    def init_state(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
        num_registers: int = 0,
    ) -> STHyenaBlockState:
        grid_st = self.temporal_hyena.init_state(batch_size, h * w, device, dtype)
        reg_st = (
            self.temporal_hyena.init_state(batch_size, num_registers, device, dtype)
            if num_registers > 0
            else None
        )
        return STHyenaBlockState(grid_t_state=grid_st, reg_t_state=reg_st)

    def _mlp_frame_2d(self, x_bt_hw_c: torch.Tensor) -> torch.Tensor:
        x_in = self.norm_mlp(x_bt_hw_c).contiguous()
        if self.use_swiglu:
            g, v = self.fc1(x_in).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(x_in))
        h = self.grn(h)  # strictly per-frame [B*T, H, W, 4C] -> 100% causal!
        return self.fc2(h)

    def _mlp_regs(self, r_bt_r_c: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            g, v = self.fc1(self.norm_mlp(r_bt_r_c)).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(self.norm_mlp(r_bt_r_c)))
        h = self.grn(h)  # strictly per-frame [B*T, R, 4C]
        return self.fc2(h)

    def _compute_film_cond(
        self,
        x_2d: torch.Tensor,
        regs_2d: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """Strictly per-frame `[N_f, D]` conditioning vector for FiLM SIREN kernel modulation."""
        if not self.use_film:
            return None
        assert self.film_cond_norm is not None and self.film_spatial_weight is not None
        sp_mean = x_2d.float().mean(dim=(1, 2)) * self.film_spatial_weight.float()
        if self.film_reg_pool is not None and regs_2d is not None:
            # Keep RegisterPooling einsum in FP32 under bf16 autocast (W25-AMP-6)
            with torch.amp.autocast(device_type=regs_2d.device.type, enabled=False):
                reg_dt = self.film_reg_pool.logits.dtype
                reg_vec = self.film_reg_pool(regs_2d.to(dtype=reg_dt)).float()
            cond = sp_mean + reg_vec
        else:
            cond = sp_mean
        return self.film_cond_norm(cond.to(dtype=x_2d.dtype))

    def forward_clip(
        self,
        x: torch.Tensor,
        regs: Optional[torch.Tensor] = None,
        return_delta: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward on video clip `x: [B, T, H, W, C]` (and optional `regs: [B, T, R, C]`)."""
        b, t, h, w, c = x.shape

        # 1. Spatial 2D HyenaND (per frame)
        x_2d = x.reshape(b * t, h, w, c)
        if self.use_film:
            r_2d = regs.reshape(b * t, regs.shape[2], c) if regs is not None else None
            cond = self._compute_film_cond(x_2d, r_2d)
            s_out = self.spatial_hyena(self.norm_s(x_2d), conditioning=cond).reshape(b, t, h, w, c)
        else:
            s_out = self.spatial_hyena(self.norm_s(x_2d)).reshape(b, t, h, w, c)
        d_s = self._drop_path(s_out * self.ls_s)
        x = x + d_s

        # 2. Causal 1D-T Temporal Hyena (single fused call for spatial + register tokens:
        # 100% token-independent along N, halves SIREN/mask evals, and prevents AOTAutograd
        # version conflicts from GaussianModulationND's in-place clamp pre-hook under DDP!)
        t_in = self.norm_t(x).reshape(b, t, h * w, c)
        if regs is not None:
            tr_in = torch.cat([t_in, self.norm_t(regs)], dim=2)
            tr_out = self.temporal_hyena.forward_clip(tr_in)
            t_out = tr_out[:, :, : h * w].reshape(b, t, h, w, c)
            rt_out = tr_out[:, :, h * w :]
            d_t = self._drop_path(t_out * self.ls_t)
            x = x + d_t
            regs = regs + self._drop_path(rt_out * self.ls_t)
        else:
            t_out = self.temporal_hyena.forward_clip(t_in).reshape(b, t, h, w, c)
            d_t = self._drop_path(t_out * self.ls_t)
            x = x + d_t

        # 3. Per-frame MLP + GRN
        m_out = self._mlp_frame_2d(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)
        d_m = self._drop_path(m_out * self.ls_mlp)
        out_x = (d_s + d_t + d_m) if return_delta else (x + d_m)

        if regs is not None:
            r_cnt = regs.shape[2]
            rm_out = self._mlp_regs(regs.reshape(b * t, r_cnt, c)).reshape(b, t, r_cnt, c)
            regs = regs + self._drop_path(rm_out * self.ls_mlp)

        return out_x, regs

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: STHyenaBlockState,
        regs_frame: Optional[torch.Tensor] = None,
        return_delta: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], STHyenaBlockState]:
        """Causal single-frame step on `x_frame: [B, H, W, C]` (and optional `regs_frame: [B, R, C]`)."""
        b, h, w, c = x_frame.shape

        # 1. Spatial 2D HyenaND
        if self.use_film:
            cond = self._compute_film_cond(x_frame, regs_frame)
            s_out = self.spatial_hyena(self.norm_s(x_frame), conditioning=cond)
        else:
            s_out = self.spatial_hyena(self.norm_s(x_frame))
        d_s = s_out * self.ls_s
        x = x_frame + d_s

        # 2. Causal 1D-T Temporal Hyena
        t_out, next_grid_st = self.temporal_hyena.forward_step(
            self.norm_t(x).reshape(b, h * w, c), state.grid_t_state
        )
        d_t = t_out.reshape(b, h, w, c) * self.ls_t
        x = x + d_t

        next_reg_st = state.reg_t_state
        regs = regs_frame
        if regs is not None:
            assert next_reg_st is not None
            rt_out, next_reg_st = self.temporal_hyena.forward_step(self.norm_t(regs), next_reg_st)
            regs = regs + rt_out * self.ls_t

        # 3. Per-frame MLP + GRN
        d_m = self._mlp_frame_2d(x) * self.ls_mlp
        out_x = (d_s + d_t + d_m) if return_delta else (x + d_m)
        if regs is not None:
            regs = regs + self._mlp_regs(regs) * self.ls_mlp

        return out_x, regs, STHyenaBlockState(grid_t_state=next_grid_st, reg_t_state=next_reg_st)


# ---------------------------------------------------------------------------
# 4. 3D Factorized Split-Half RoPE + Causal Spatio-Temporal Full Attention (`A_st`)
# ---------------------------------------------------------------------------


def _split_3d_rope_dims(head_dim: int) -> Tuple[int, int, int]:
    """Partition `head_dim` (multiple of 8) into `(d_t, d_y, d_x)` each divisible by 4."""
    if head_dim % 8 != 0 or head_dim < 16:
        raise ValueError(f"3D RoPE head_dim must be a multiple of 8 >= 16, got {head_dim}")
    # e.g. 64 -> (16, 24, 24); 48 -> (16, 16, 16); 32 -> (8, 12, 12); 96 -> (32, 32, 32)
    d_t = max(4, ((head_dim // 4) // 4) * 4)
    rem = head_dim - d_t
    d_y = (rem // 2 // 4) * 4
    d_x = rem - d_y
    assert d_t % 4 == 0 and d_y % 4 == 0 and d_x % 4 == 0 and (d_t + d_y + d_x == head_dim)
    return d_t, d_y, d_x


def _rotate_half_3axis(x: torch.Tensor, d_t: int, d_y: int, d_x: int) -> torch.Tensor:
    """Split-half rotation independently per (T, Y, X) channel slice (nvSubquadratic ViT-5 convention)."""
    xt = x[..., :d_t]
    xy = x[..., d_t : d_t + d_y]
    xx = x[..., d_t + d_y :]
    ht, hy, hx = d_t // 2, d_y // 2, d_x // 2
    return torch.cat(
        [
            -xt[..., ht:], xt[..., :ht],
            -xy[..., hy:], xy[..., :hy],
            -xx[..., hx:], xx[..., :hx],
        ],
        dim=-1,
    )


def _axis_angles(pos: torch.Tensor, dim: int, base: float, orthogonal: bool = False) -> torch.Tensor:
    """Compute `[L, dim]` RoPE angles.

    - `orthogonal=False` (legacy default): `repeat_interleave(2)` — preserves 0.00e+00 bitwise
      compatibility with all Wave 1–24 trained checkpoints.
    - `orthogonal=True` (`128M-P1-01` fix): `cat([angles, angles], dim=-1)` matching split-half
      `_rotate_half_{3,2}axis` so every rotation matrix is strictly orthogonal (`||R(p)x|| == ||x||`)
      and satisfies exact relative-position invariance `R(p1)^T R(p2) == R(p2 - p1)`.
    """
    theta = 1.0 / (base ** (torch.arange(0, dim, 2, device=pos.device, dtype=torch.float32) / float(dim)))
    angles = pos[:, None] * theta[None, :]  # [L, dim // 2]
    if orthogonal:
        return torch.cat([angles, angles], dim=-1)  # [L, dim]
    return angles.repeat_interleave(2, dim=-1)  # [L, dim]


_BLOCK_CAUSAL_MASK_CACHE: Dict[Tuple[Any, ...], torch.Tensor] = {}
_MAX_MASK_CACHE_ENTRIES = 64


def get_shared_block_causal_window_mask(
    t_len: int,
    n_q_frame: int,
    n_k_frame: int,
    window_t: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return a shared `[1, 1, T*N_q, T*N_k]` block-causal mask cached lazily across all layers.

    When `dtype` is a floating-point dtype (`bf16`/`fp16`/`fp32`), caches a pre-converted contiguous
    additive bias (`0.0 / -inf`) shared across all attention blocks so PyTorch SDPA skips per-block
    `convert_boolean_attn_mask` allocations and autograd saved-tensor duplication.
    """
    if device.type == "cuda" and not torch.compiler.is_compiling():
        maybe_enable_blackwell_cudnn_sdpa(device)
    use_add = dtype is not None and dtype != torch.bool
    key = (
        ("add", int(t_len), int(n_q_frame), int(n_k_frame), int(window_t), device, dtype)
        if use_add
        else (int(t_len), int(n_q_frame), int(n_k_frame), int(window_t), device)
    )
    mask = _BLOCK_CAUSAL_MASK_CACHE.get(key)
    if mask is None:
        if len(_BLOCK_CAUSAL_MASK_CACHE) >= _MAX_MASK_CACHE_ENTRIES:
            _BLOCK_CAUSAL_MASK_CACHE.clear()
        mask = build_block_causal_window_mask(t_len, n_q_frame, n_k_frame, window_t, device, dtype=dtype)
        _BLOCK_CAUSAL_MASK_CACHE[key] = mask
    return mask


_SPATIAL_ROPE_ANGLES_CACHE: Dict[Tuple[Any, ...], torch.Tensor] = {}
_MAX_ROPE_CACHE_ENTRIES = 32


def _get_shared_spatial_rope_angles(
    h: int,
    w: int,
    d_y: int,
    d_x: int,
    device: torch.device,
    spatial_stride: float = 1.0,
    spatial_offset: float = 0.0,
    rope_base: float = 10000.0,
    num_registers: int = 0,
    reg_rope_base: float = 100.0,
    rope_orthogonal: bool = False,
) -> torch.Tensor:
    """Cached `[H*W + R, d_y + d_x]` spatial RoPE angle table shared across all layers."""
    orth = bool(rope_orthogonal)
    key = (h, w, d_y, d_x, device, spatial_stride, spatial_offset, rope_base, num_registers, reg_rope_base, orth)
    ang_yx = _SPATIAL_ROPE_ANGLES_CACHE.get(key)
    if ang_yx is not None:
        return ang_yx

    pos_y = torch.arange(h, device=device, dtype=torch.float32) * spatial_stride + spatial_offset
    pos_x = torch.arange(w, device=device, dtype=torch.float32) * spatial_stride + spatial_offset
    ang_y = _axis_angles(pos_y, d_y, rope_base, orthogonal=orth)
    ang_x = _axis_angles(pos_x, d_x, rope_base, orthogonal=orth)
    ang_yx_patch = torch.cat(
        [
            ang_y[:, None, :].expand(h, w, d_y),
            ang_x[None, :, :].expand(h, w, d_x),
        ],
        dim=-1,
    ).reshape(h * w, d_y + d_x)

    if num_registers > 0:
        reg_side = int(round(num_registers**0.5))
        if reg_side * reg_side != num_registers:
            raise ValueError(f"num_registers must be a perfect square (e.g. 4), got {num_registers}")
        r_pos = torch.arange(reg_side, device=device, dtype=torch.float32)
        r_ang_y = _axis_angles(r_pos, d_y, reg_rope_base, orthogonal=orth)
        r_ang_x = _axis_angles(r_pos, d_x, reg_rope_base, orthogonal=orth)
        ang_yx_reg = torch.cat(
            [
                r_ang_y[:, None, :].expand(reg_side, reg_side, d_y),
                r_ang_x[None, :, :].expand(reg_side, reg_side, d_x),
            ],
            dim=-1,
        ).reshape(num_registers, d_y + d_x)
        ang_yx = torch.cat([ang_yx_patch, ang_yx_reg], dim=0)
    else:
        ang_yx = ang_yx_patch

    if len(_SPATIAL_ROPE_ANGLES_CACHE) >= _MAX_ROPE_CACHE_ENTRIES:
        _SPATIAL_ROPE_ANGLES_CACHE.clear()
    _SPATIAL_ROPE_ANGLES_CACHE[key] = ang_yx
    return ang_yx


def build_3d_rope_cos_sin(
    t_positions: torch.Tensor,
    h: int,
    w: int,
    head_dim: int,
    device: torch.device,
    dtype: torch.dtype,
    spatial_stride: float = 1.0,
    spatial_offset: float = 0.0,
    rope_base: float = 10000.0,
    num_registers: int = 0,
    reg_rope_base: float = 100.0,
    rope_orthogonal: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Build `[T * (H*W + R), head_dim]` cos/sin tables for 3D Factorized Split-Half RoPE."""
    d_t, d_y, d_x = _split_3d_rope_dims(head_dim)
    t_pos = t_positions.to(device=device, dtype=torch.float32)
    t_len = t_pos.shape[0]
    orth = bool(rope_orthogonal)

    ang_t = _axis_angles(t_pos, d_t, rope_base, orthogonal=orth)  # [T, d_t]
    ang_yx = _get_shared_spatial_rope_angles(
        h=h, w=w, d_y=d_y, d_x=d_x, device=device,
        spatial_stride=spatial_stride, spatial_offset=spatial_offset,
        rope_base=rope_base, num_registers=num_registers, reg_rope_base=reg_rope_base,
        rope_orthogonal=orth,
    )
    n_f = ang_yx.shape[0]
    ang_full = torch.cat(
        [
            ang_t[:, None, :].expand(t_len, n_f, d_t),
            ang_yx[None, :, :].expand(t_len, n_f, d_y + d_x),
        ],
        dim=-1,
    ).reshape(t_len * n_f, head_dim)

    return ang_full.cos().to(dtype=dtype), ang_full.sin().to(dtype=dtype)


def build_block_causal_window_mask(
    t_len: int,
    n_q_frame: int,
    n_k_frame: int,
    window_t: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Build `[1, 1, T*N_q, T*N_k]` bool (or additive `0.0/-inf` float) mask where `max(0, tq-W+1) <= tk <= tq`."""
    tq = torch.arange(t_len, device=device)
    tk = torch.arange(t_len, device=device)
    diff = tq[:, None] - tk[None, :]  # [T, T]
    frame_ok = (diff >= 0) & (diff < window_t)  # [T, T] bool
    if dtype is not None and dtype != torch.bool:
        frame_bias = torch.zeros((t_len, t_len), dtype=dtype, device=device).masked_fill(~frame_ok, float("-inf"))
        mask = frame_bias[:, None, :, None].expand(t_len, n_q_frame, t_len, n_k_frame)
        return mask.reshape(1, 1, t_len * n_q_frame, t_len * n_k_frame).contiguous()
    mask = frame_ok[:, None, :, None].expand(t_len, n_q_frame, t_len, n_k_frame)
    return mask.reshape(1, 1, t_len * n_q_frame, t_len * n_k_frame)


@dataclass
class CausalSTAttnKVState:
    """Bounded rolling post-RoPE KV cache for CausalSTAttentionBlock streaming."""

    k_buf: torch.Tensor   # [B, H, window_t - 1, N_k, head_dim]
    v_buf: torch.Tensor   # [B, H, window_t - 1, N_k, head_dim]
    valid_frames: int     # number of populated past frames in [0, window_t - 1]
    step_idx: int         # absolute frame index t for translation-invariant temporal RoPE


class CausalSTAttentionBlock(nn.Module):
    """Causal Spatio-Temporal Full Attention block (`A_st`) with 3D RoPE & rolling KV cache.

    Supports:
      - Unpooled Full Causal ST Attention (`kv_stride=1`, used in Stages 3, 4, and Isotropic ViT-5)
      - 2x Spatial KV-Pooled Global Causal ST Attention (`kv_stride=2`, used in high-res Stage 2
        so every `1/8` query attends globally across all spatial locations and causal frames at
        4x lower cost and 1080p safety)
      - Optional register tokens (`num_registers=4` with `reg_rope_base=100.0` for ViT-5 Isotropic)
      - Pre-registered fixed-shape training buffers (CUDA-graph / `torch.compile` safe!) + dynamic
        resolution fallback for variable-aspect validation (`480x854`, `130x214`, `1080x1920`).
      - Exact causal streaming equivalence (`streaming_step == forward_clip` for ANY `T >= 1`).
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ref_thw: Tuple[int, int, int] = (8, 24, 40),
        window_t: int = 8,
        kv_stride: int = 1,
        num_registers: int = 0,
        rope_base: float = 10000.0,
        reg_rope_base: float = 100.0,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-4,
        drop_path: float = 0.0,
        use_value_residual: bool = False,
        use_swiglu: bool = False,
        rope_orthogonal: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.d_t, self.d_y, self.d_x = _split_3d_rope_dims(self.head_dim)
        self.window_t = int(window_t)
        self.kv_stride = int(kv_stride)
        self.num_registers = int(num_registers)
        self.rope_base = float(rope_base)
        self.reg_rope_base = float(reg_rope_base)
        self.rope_orthogonal = bool(rope_orthogonal)
        self.drop_path_prob = float(drop_path)
        self.ref_thw = (int(ref_thw[0]), int(ref_thw[1]), int(ref_thw[2]))
        self.use_value_residual = bool(use_value_residual)
        self.use_swiglu = bool(use_swiglu)
        if self.use_value_residual:
            # Per-head ResFormer value-residual gate: alpha = sigmoid(-1.0) ~= 0.27 at init
            self.v_res_logit = nn.Parameter(torch.full((self.num_heads,), -1.0))
        else:
            self.v_res_logit = None

        self.norm1 = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
        if self.kv_stride == 1:
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.q_proj = None
            self.kv_proj = None
            self.kv_pool = None
            self.kv_norm = None
            nn.init.trunc_normal_(self.qkv.weight, std=0.02)
        else:
            self.qkv = None
            self.q_proj = nn.Linear(dim, dim, bias=False)
            self.kv_pool = nn.Conv2d(
                dim, dim, kernel_size=self.kv_stride, stride=self.kv_stride, groups=dim, bias=False
            )
            self.kv_norm = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
            self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
            nn.init.trunc_normal_(self.q_proj.weight, std=0.02)
            nn.init.trunc_normal_(self.kv_proj.weight, std=0.02)

        self.q_norm = RMSNorm(dim=self.head_dim, eps=1e-6, use_quack=False)
        self.k_norm = RMSNorm(dim=self.head_dim, eps=1e-6, use_quack=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.ls1 = nn.Parameter(torch.full((dim,), layer_scale_init))

        self.norm2 = RMSNorm(dim=dim, eps=1e-6, use_quack=False)
        hidden = int(round(dim * mlp_ratio))
        if self.use_swiglu:
            self.fc1 = nn.Linear(dim, 2 * hidden, bias=False)
            self.act: nn.Module = nn.Identity()
        else:
            self.fc1 = nn.Linear(dim, hidden, bias=False)
            self.act = nn.GELU()
        self.grn = GlobalResponseNorm(dim=hidden)
        self.fc2 = nn.Linear(hidden, dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((dim,), layer_scale_init))

        nn.init.trunc_normal_(self.proj.weight, std=0.02)
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)

        # Precompute CUDA-graph-safe lightweight RoPE buffers for training reference shape.
        # Note: block-causal attention masks are shared lazily across all layers via
        # `get_shared_block_causal_window_mask` (never duplicated per block -> saves 1.1–76 GB VRAM!).
        rt, rh, rw = self.ref_thw
        t_pos = torch.arange(rt, dtype=torch.float32)
        q_cos, q_sin = build_3d_rope_cos_sin(
            t_pos, rh, rw, self.head_dim, torch.device("cpu"), torch.float32,
            rope_base=self.rope_base, num_registers=self.num_registers, reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        self.register_buffer("_ref_q_cos", q_cos, persistent=False)
        self.register_buffer("_ref_q_sin", q_sin, persistent=False)

        if self.kv_stride > 1:
            kh = math.ceil(rh / self.kv_stride)
            kw = math.ceil(rw / self.kv_stride)
            k_cos, k_sin = build_3d_rope_cos_sin(
                t_pos, kh, kw, self.head_dim, torch.device("cpu"), torch.float32,
                spatial_stride=float(self.kv_stride),
                spatial_offset=0.5 * (self.kv_stride - 1),
                rope_base=self.rope_base,
                num_registers=self.num_registers,
                reg_rope_base=self.reg_rope_base,
                rope_orthogonal=self.rope_orthogonal,
            )
            self.register_buffer("_ref_k_cos", k_cos, persistent=False)
            self.register_buffer("_ref_k_sin", k_sin, persistent=False)
        else:
            self.register_buffer("_ref_k_cos", q_cos, persistent=False)
            self.register_buffer("_ref_k_sin", q_sin, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self.proj.weight.is_cuda:
            maybe_enable_blackwell_cudnn_sdpa(self.proj.weight.device)
        return res

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * (mask / keep)

    def _pool_kv_spatial(self, x_bt_hw_c: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        """Pool `[N, H, W, C]` spatially by `kv_stride` with odd-dim padding -> `[N, Hk*Wk, C]`."""
        assert self.kv_pool is not None and self.kv_norm is not None
        n, h, w, c = x_bt_hw_c.shape
        x_cf = x_bt_hw_c.permute(0, 3, 1, 2)  # [N, C, H, W]
        pad_h = (self.kv_stride - (h % self.kv_stride)) % self.kv_stride
        pad_w = (self.kv_stride - (w % self.kv_stride)) % self.kv_stride
        if pad_h or pad_w:
            x_cf = F.pad(x_cf, (0, pad_w, 0, pad_h))
        pooled = self.kv_pool(x_cf)  # [N, C, Hk, Wk]
        hk, wk = pooled.shape[-2], pooled.shape[-1]
        out = self.kv_norm(pooled.permute(0, 2, 3, 1).reshape(n, hk * wk, c))
        return out, hk, wk

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [B, L, H, D], cos/sin: [L, D]
        c = cos[None, :, None, :].to(dtype=x.dtype)
        s = sin[None, :, None, :].to(dtype=x.dtype)
        return x * c + _rotate_half_3axis(x, self.d_t, self.d_y, self.d_x) * s

    def _get_clip_rope_and_mask(
        self,
        t: int,
        h: int,
        w: int,
        hk: int,
        wk: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        n_q_f = h * w + self.num_registers
        n_k_f = hk * wk + self.num_registers
        mask = (
            None
            if t <= 1
            else get_shared_block_causal_window_mask(t, n_q_f, n_k_f, self.window_t, device, dtype=dtype)
        )

        if (t, h, w) == self.ref_thw:
            return self._ref_q_cos, self._ref_q_sin, self._ref_k_cos, self._ref_k_sin, mask

        t_pos = torch.arange(t, device=device, dtype=torch.float32)
        q_cos, q_sin = build_3d_rope_cos_sin(
            t_pos, h, w, self.head_dim, device, dtype,
            rope_base=self.rope_base, num_registers=self.num_registers, reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        if self.kv_stride > 1:
            k_cos, k_sin = build_3d_rope_cos_sin(
                t_pos, hk, wk, self.head_dim, device, dtype,
                spatial_stride=float(self.kv_stride),
                spatial_offset=0.5 * (self.kv_stride - 1),
                rope_base=self.rope_base,
                num_registers=self.num_registers,
                reg_rope_base=self.reg_rope_base,
                rope_orthogonal=self.rope_orthogonal,
            )
        else:
            k_cos, k_sin = q_cos, q_sin
        return q_cos, q_sin, k_cos, k_sin, mask

    def init_state(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CausalSTAttnKVState:
        hk = math.ceil(h / self.kv_stride)
        wk = math.ceil(w / self.kv_stride)
        n_k = hk * wk + self.num_registers
        cap = max(self.window_t - 1, 1)
        return CausalSTAttnKVState(
            k_buf=torch.zeros((batch_size, self.num_heads, cap, n_k, self.head_dim), device=device, dtype=dtype),
            v_buf=torch.zeros((batch_size, self.num_heads, cap, n_k, self.head_dim), device=device, dtype=dtype),
            valid_frames=0,
            step_idx=0,
        )

    def _mlp_per_frame(self, x_bt_hw_c: torch.Tensor) -> torch.Tensor:
        if self.use_swiglu:
            g, v = self.fc1(self.norm2(x_bt_hw_c)).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(self.norm2(x_bt_hw_c)))
        h = self.grn(h)  # strictly per-frame -> 100% causal!
        return self.fc2(h)

    def forward_clip(
        self,
        x: torch.Tensor,
        regs: Optional[torch.Tensor] = None,
        v_res: Optional[torch.Tensor] = None,
        return_v: bool = False,
        return_delta: bool = False,
    ) -> Tuple[Any, ...]:
        """Forward on video clip `x: [B, T, H, W, C]` (and optional `regs: [B, T, R, C]`)."""
        b, t, h, w, c = x.shape
        n_hw = h * w
        r_cnt = regs.shape[2] if regs is not None else 0
        n_f = n_hw + r_cnt

        x_norm = self.norm1(x)
        r_norm = self.norm1(regs) if regs is not None else None

        if self.kv_stride == 1:
            assert self.qkv is not None
            if r_norm is not None:
                tok = torch.cat([x_norm.reshape(b, t, n_hw, c), r_norm], dim=2).reshape(b, t * n_f, c)
            else:
                tok = x_norm.reshape(b, t * n_hw, c)
            qkv = self.qkv(tok).reshape(b, t * n_f, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            hk, wk = h, w
        else:
            assert self.q_proj is not None and self.kv_proj is not None
            if r_norm is not None:
                q_in = torch.cat([x_norm.reshape(b, t, n_hw, c), r_norm], dim=2).reshape(b, t * n_f, c)
            else:
                q_in = x_norm.reshape(b, t * n_hw, c)
            q = self.q_proj(q_in).reshape(b, t * n_f, self.num_heads, self.head_dim)

            kv_sp, hk, wk = self._pool_kv_spatial(x_norm.reshape(b * t, h, w, c))
            kv_sp = kv_sp.reshape(b, t, hk * wk, c)
            if r_norm is not None:
                kv_in = torch.cat([kv_sp, r_norm], dim=2).reshape(b, t * (hk * wk + r_cnt), c)
            else:
                kv_in = kv_sp.reshape(b, t * hk * wk, c)
            kv = self.kv_proj(kv_in).reshape(b, kv_in.shape[1], 2, self.num_heads, self.head_dim)
            k, v = kv.unbind(dim=2)

        q = self.q_norm(q)
        k = self.k_norm(k)
        q_cos, q_sin, k_cos, k_sin, mask = self._get_clip_rope_and_mask(t, h, w, hk, wk, x.device, q.dtype)
        q = self._apply_rope(q, q_cos, q_sin).transpose(1, 2)  # [B, H, L_q, D]
        k = self._apply_rope(k, k_cos, k_sin).transpose(1, 2)  # [B, H, L_k, D]
        v = v.transpose(1, 2)
        if self.use_value_residual and v_res is not None:
            assert self.v_res_logit is not None
            alpha = torch.sigmoid(self.v_res_logit).to(dtype=v.dtype).view(1, self.num_heads, 1, 1)
            v = (1.0 - alpha) * v + alpha * v_res.to(dtype=v.dtype)

        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn_out = self.proj(attn_out.transpose(1, 2).reshape(b, t, n_f, c))

        if regs is not None:
            attn_x = attn_out[:, :, :n_hw].reshape(b, t, h, w, c)
            attn_r = attn_out[:, :, n_hw:]
            d_a = self._drop_path(attn_x * self.ls1)
            x = x + d_a
            regs = regs + self._drop_path(attn_r * self.ls1)
        else:
            d_a = self._drop_path(attn_out.reshape(b, t, h, w, c) * self.ls1)
            x = x + d_a

        m_out = self._mlp_per_frame(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)
        d_m = self._drop_path(m_out * self.ls2)
        out_x = (d_a + d_m) if return_delta else (x + d_m)

        if regs is not None:
            rm_out = self._mlp_per_frame(regs.reshape(b * t, r_cnt, c)).reshape(b, t, r_cnt, c)
            regs = regs + self._drop_path(rm_out * self.ls2)

        if return_v:
            return out_x, regs, v
        return out_x, regs

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: CausalSTAttnKVState,
        regs_frame: Optional[torch.Tensor] = None,
        v_res: Optional[torch.Tensor] = None,
        return_v: bool = False,
        return_delta: bool = False,
    ) -> Tuple[Any, ...]:
        """Causal single-frame step `[B, H, W, C]` with rolling post-RoPE KV cache (attn_mask=None!)."""
        b, h, w, c = x_frame.shape
        n_hw = h * w
        r_cnt = regs_frame.shape[1] if regs_frame is not None else 0
        n_f = n_hw + r_cnt
        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_frame.is_cuda and torch.is_autocast_enabled("cuda"))
            else x_frame.dtype
        )

        x_norm = self.norm1(x_frame)
        r_norm = self.norm1(regs_frame) if regs_frame is not None else None

        if self.kv_stride == 1:
            assert self.qkv is not None
            tok = torch.cat([x_norm.reshape(b, n_hw, c), r_norm], dim=1) if r_norm is not None else x_norm.reshape(b, n_hw, c)
            qkv = self.qkv(tok).reshape(b, n_f, 3, self.num_heads, self.head_dim)
            q, k, v = qkv.unbind(dim=2)
            hk, wk = h, w
        else:
            assert self.q_proj is not None and self.kv_proj is not None
            q_in = torch.cat([x_norm.reshape(b, n_hw, c), r_norm], dim=1) if r_norm is not None else x_norm.reshape(b, n_hw, c)
            q = self.q_proj(q_in).reshape(b, n_f, self.num_heads, self.head_dim)
            kv_sp, hk, wk = self._pool_kv_spatial(x_norm)
            kv_in = torch.cat([kv_sp, r_norm], dim=1) if r_norm is not None else kv_sp
            kv = self.kv_proj(kv_in).reshape(b, kv_in.shape[1], 2, self.num_heads, self.head_dim)
            k, v = kv.unbind(dim=2)

        q = self.q_norm(q)
        k = self.k_norm(k)

        t_pos = torch.tensor([float(state.step_idx)], device=x_frame.device, dtype=torch.float32)
        q_cos, q_sin = build_3d_rope_cos_sin(
            t_pos, h, w, self.head_dim, x_frame.device, q.dtype,
            rope_base=self.rope_base, num_registers=self.num_registers, reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        if self.kv_stride > 1:
            k_cos, k_sin = build_3d_rope_cos_sin(
                t_pos, hk, wk, self.head_dim, x_frame.device, k.dtype,
                spatial_stride=float(self.kv_stride),
                spatial_offset=0.5 * (self.kv_stride - 1),
                rope_base=self.rope_base,
                num_registers=self.num_registers,
                reg_rope_base=self.reg_rope_base,
                rope_orthogonal=self.rope_orthogonal,
            )
        else:
            k_cos, k_sin = q_cos, q_sin

        q = self._apply_rope(q, q_cos, q_sin).transpose(1, 2).to(dtype=st_dtype)  # [B, H, N_q, D]
        k_cur = self._apply_rope(k, k_cos, k_sin).transpose(1, 2).to(dtype=st_dtype)  # [B, H, N_k, D]
        v_cur = v.transpose(1, 2).to(dtype=st_dtype)  # [B, H, N_k, D]
        if self.use_value_residual and v_res is not None:
            assert self.v_res_logit is not None
            alpha = torch.sigmoid(self.v_res_logit).to(dtype=st_dtype).view(1, self.num_heads, 1, 1)
            v_cur = (1.0 - alpha) * v_cur + alpha * v_res.to(dtype=st_dtype)

        n_k = k_cur.shape[2]
        cap = state.k_buf.shape[2]
        if state.valid_frames > 0:
            k_hist = state.k_buf[:, :, : state.valid_frames].to(dtype=st_dtype).reshape(
                b, self.num_heads, state.valid_frames * n_k, self.head_dim
            )
            v_hist = state.v_buf[:, :, : state.valid_frames].to(dtype=st_dtype).reshape(
                b, self.num_heads, state.valid_frames * n_k, self.head_dim
            )
            k_all = torch.cat([k_hist, k_cur], dim=2)
            v_all = torch.cat([v_hist, v_cur], dim=2)
        else:
            k_all = k_cur
            v_all = v_cur

        # Pure Flash/Efficient SDPA with attn_mask=None (all cached frames are strictly causal!)
        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=None)
        attn_out = self.proj(attn_out.transpose(1, 2).reshape(b, n_f, c))

        if regs_frame is not None:
            d_a = attn_out[:, :n_hw].reshape(b, h, w, c) * self.ls1
            x = x_frame + d_a
            regs = regs_frame + attn_out[:, n_hw:] * self.ls1
        else:
            d_a = attn_out.reshape(b, h, w, c) * self.ls1
            x = x_frame + d_a
            regs = None

        d_m = self._mlp_per_frame(x) * self.ls2
        x = (d_a + d_m) if return_delta else (x + d_m)
        if regs is not None:
            regs = regs + self._mlp_per_frame(regs) * self.ls2

        # Update rolling KV cache (preserving fixed buffer shape [B, H, cap, N_k, D] in st_dtype)
        k_buf = state.k_buf.to(dtype=st_dtype)
        v_buf = state.v_buf.to(dtype=st_dtype)
        if self.window_t <= 1:
            next_k_buf, next_v_buf, next_valid = k_buf, v_buf, 0
        elif state.valid_frames < cap:
            next_k_buf = k_buf.clone()
            next_v_buf = v_buf.clone()
            next_k_buf[:, :, state.valid_frames] = k_cur
            next_v_buf[:, :, state.valid_frames] = v_cur
            next_valid = state.valid_frames + 1
        else:
            next_k_buf = torch.cat([k_buf[:, :, 1:], k_cur.unsqueeze(2)], dim=2)
            next_v_buf = torch.cat([v_buf[:, :, 1:], v_cur.unsqueeze(2)], dim=2)
            next_valid = cap

        next_state = CausalSTAttnKVState(
            k_buf=next_k_buf,
            v_buf=next_v_buf,
            valid_frames=next_valid,
            step_idx=state.step_idx + 1,
        )
        if return_v:
            return x, regs, next_state, v_cur
        return x, regs, next_state


# ---------------------------------------------------------------------------
# 5. Native Joint 3D HyenaND Block (`H_3d`, for `vid_hhaa_3d_native_128m`)
# ---------------------------------------------------------------------------


def build_joint_3d_hyena_block(
    hidden_dim: int,
    l_cache_thw: Tuple[int, int, int],
    omega_0: float,
    use_chunked_fftconv: bool = True,
    drop_path: float = 0.0,
) -> nn.Module:
    """Build an nvSubquadratic ViT5ResidualBlock with Native Joint 3D HyenaND (`CKConvND(data_dim=3)`)."""
    init_fn = trunc_normal_init_factory(std=0.02)
    mixer_cfg = LazyConfig(QKVSequenceMixer)(
        hidden_dim=hidden_dim,
        mixer_cfg=LazyConfig(Hyena)(
            global_conv_cfg=LazyConfig(CKConvND)(
                data_dim=3,
                hidden_dim=hidden_dim,
                kernel_cfg=LazyConfig(SIRENKernelND)(
                    data_dim=3,
                    out_dim=hidden_dim,
                    mlp_hidden_dim=32,
                    num_layers=3,
                    embedding_dim=32,
                    omega_0=omega_0,
                    L_cache=tuple(int(v) for v in l_cache_thw),
                    use_bias=True,
                    hidden_omega_0=1.0,
                ),
                mask_cfg=LazyConfig(GaussianModulationND)(
                    data_dim=3,
                    num_channels=hidden_dim,
                    min_attenuation_at_step=0.1,
                    max_attenuation_at_limit=0.95,
                    init_extent=1.0,
                    parametrization="direct",
                ),
                grid_type="double",
                fft_padding="zero",
                fft_backend="torch_fft",
                use_chunked_fftconv=use_chunked_fftconv,
            ),
            short_conv_cfg=LazyConfig(nn.Conv3d)(
                in_channels=3 * hidden_dim,
                out_channels=3 * hidden_dim,
                kernel_size=3,
                groups=3 * hidden_dim,
                padding=1,
                bias=False,
            ),
            gate_nonlinear_cfg=LazyConfig(nn.SiLU)(),
            pixelhyena_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
            qk_norm_cfg=None,
            output_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
            gate_nonlinear_2_cfg=LazyConfig(nn.Sigmoid)(),
        ),
        qkv_bias=False,
        out_proj_bias=False,
        init_method_in=init_fn,
        init_method_out=init_fn,
    )

    block = instantiate(
        LazyConfig(ViT5ResidualBlock)(
            sequence_mixer_cfg=mixer_cfg,
            sequence_mixer_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
            mlp_cfg=LazyConfig(MLP)(
                dim=hidden_dim,
                activation="gelu",
                expansion_factor=4.0,
                bias=False,
                dropout_cfg=LazyConfig(nn.Dropout)(p=0.0),
                init_method_in=init_fn,
                init_method_out=init_fn,
            ),
            mlp_norm_cfg=LazyConfig(RMSNorm)(dim=hidden_dim, eps=1e-6, use_quack=False),
            hidden_dim=hidden_dim,
            layer_scale_init=1e-4,
            drop_path_rate=drop_path,
            grn_cfg=LazyConfig(GlobalResponseNorm)(dim=hidden_dim),
        )
    )
    attach_ckconv_static_filter_cache(block.sequence_mixer.mixer.global_conv)
    return block


# ---------------------------------------------------------------------------
# 6. Lightweight Causal Spatio-Temporal Conv Block (High-Res 1/4 Early Stem)
# ---------------------------------------------------------------------------


@dataclass
class CausalSTConvState:
    """Bounded causal streaming state for CausalSTConvBlock (`k=3` -> len 2 FIFO)."""

    short_buf: torch.Tensor  # [B, H*W, 2*D_t, k_t - 1]


class CausalSTConvBlock(nn.Module):
    """Fast high-resolution causal spatio-temporal Conv block for early 1/4 video stem.

    Applies:
      1. Per-frame depthwise 7x7 spatial conv + SiLU-gated pointwise projection
      2. Causal 1D-T depthwise temporal conv (`k_t=3`) + SiLU-gated channel projection
      3. Per-frame MLP + GlobalResponseNorm (strictly per-frame -> 100% causal!)
    Exposes `.forward_clip` (without overriding `.forward`) so regional compile wraps it natively.
    """

    def __init__(
        self,
        dim: int,
        temporal_dim: Optional[int] = None,
        spatial_kernel_size: int = 7,
        temporal_kernel_size: int = 3,
        mlp_ratio: float = 3.0,
        layer_scale_init: float = 1e-4,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        if temporal_dim is None:
            temporal_dim = max(32, ((dim // 2) // 16) * 16)
        self.temporal_dim = int(temporal_dim)
        self.short_k = int(temporal_kernel_size)
        self.drop_path_prob = float(drop_path)

        # 1. Per-frame spatial depthwise conv + gated pointwise mix
        self.norm_s = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        self.dwconv = TritonDWConv2d(
            self.dim,
            self.dim,
            kernel_size=spatial_kernel_size,
            padding=spatial_kernel_size // 2,
            groups=self.dim,
            bias=False,
        )
        self.sp_in = nn.Linear(self.dim, 2 * self.dim, bias=False)
        self.sp_out = nn.Linear(self.dim, self.dim, bias=False)
        self.ls_s = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        # 2. Causal 1D-T depthwise temporal mixing
        self.norm_t = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        self.t_in = nn.Linear(self.dim, 2 * self.temporal_dim, bias=False)
        self.t_conv = nn.Conv1d(
            in_channels=2 * self.temporal_dim,
            out_channels=2 * self.temporal_dim,
            kernel_size=self.short_k,
            groups=2 * self.temporal_dim,
            bias=False,
        )
        self.t_norm = RMSNorm(dim=self.temporal_dim, eps=1e-6, use_quack=False)
        self.t_out = nn.Linear(self.temporal_dim, self.dim, bias=False)
        self.ls_t = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        # 3. Per-frame MLP + GRN
        self.norm_mlp = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        hidden = int(round(self.dim * mlp_ratio))
        self.fc1 = nn.Linear(self.dim, hidden, bias=False)
        self.act = nn.GELU()
        self.grn = GlobalResponseNorm(dim=hidden)
        self.fc2 = nn.Linear(hidden, self.dim, bias=False)
        self.ls_mlp = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        for lin in (self.sp_in, self.sp_out, self.t_in, self.t_out, self.fc1, self.fc2):
            nn.init.trunc_normal_(lin.weight, std=0.02)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * (mask / keep)

    def _spatial_mix(self, x_n_hw_c: torch.Tensor) -> torch.Tensor:
        h = self.norm_s(x_n_hw_c)
        h = self.dwconv(h.permute(0, 3, 1, 2)).permute(0, 2, 3, 1).contiguous()
        g, v = self.sp_in(h).chunk(2, dim=-1)
        return self.sp_out(F.silu(g) * v)

    def _mlp_frame_2d(self, x_n_hw_c: torch.Tensor) -> torch.Tensor:
        h = self.act(self.fc1(self.norm_mlp(x_n_hw_c)))
        h = self.grn(h)  # strictly per-frame [N, H, W, hidden] -> 100% causal!
        return self.fc2(h)

    def init_state(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CausalSTConvState:
        return CausalSTConvState(
            short_buf=torch.zeros(
                (batch_size, h * w, 2 * self.temporal_dim, self.short_k - 1),
                device=device,
                dtype=dtype,
            )
        )

    def forward_clip(
        self,
        x: torch.Tensor,
        regs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Forward on video clip `x: [B, T, H, W, C]` (strictly causal along T)."""
        b, t, h, w, c = x.shape
        n = h * w
        dt = self.temporal_dim
        orig_dtype = x.dtype

        s_out = self._spatial_mix(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)
        x = x + self._drop_path(s_out * self.ls_s)

        gv = self.t_in(self.norm_t(x)).reshape(b, t, n, 2 * dt)
        gv_t = gv.permute(0, 2, 3, 1).reshape(b * n, 2 * dt, t)
        w_short = self.t_conv.weight.to(dtype=gv_t.dtype)
        gv_s = F.conv1d(F.pad(gv_t, (self.short_k - 1, 0)), w_short, groups=2 * dt)
        gv_bt = gv_s.reshape(b, n, 2 * dt, t).permute(0, 3, 1, 2)  # [B, T, N, 2*dt]
        g_t, v_t = gv_bt.chunk(2, dim=-1)
        t_out = self.t_out(self.t_norm(F.silu(g_t) * v_t)).reshape(b, t, h, w, c).to(dtype=orig_dtype)
        x = x + self._drop_path(t_out * self.ls_t)

        m_out = self._mlp_frame_2d(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c)
        x = x + self._drop_path(m_out * self.ls_mlp)
        return x, regs

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: CausalSTConvState,
        regs_frame: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], CausalSTConvState]:
        """Causal single-frame step `[B, H, W, C]` with exact `k=3` FIFO buffer."""
        b, h, w, c = x_frame.shape
        n = h * w
        dt = self.temporal_dim
        st_dtype = (
            torch.get_autocast_dtype("cuda")
            if (x_frame.is_cuda and torch.is_autocast_enabled("cuda"))
            else x_frame.dtype
        )

        x = x_frame + self._spatial_mix(x_frame) * self.ls_s

        gv = self.t_in(self.norm_t(x)).reshape(b, n, 2 * dt).to(dtype=st_dtype)
        short_buf = state.short_buf.to(dtype=st_dtype)
        short_win = torch.cat([short_buf, gv.unsqueeze(-1)], dim=-1)  # [B, N, 2*dt, k]
        w_short = self.t_conv.weight.squeeze(1).to(dtype=st_dtype)  # [2*dt, k]
        gv_s = (short_win * w_short.view(1, 1, 2 * dt, self.short_k)).sum(dim=-1)
        next_short_buf = short_win[..., 1:].contiguous()

        g_f, v_f = gv_s.chunk(2, dim=-1)
        t_out = self.t_out(self.t_norm(F.silu(g_f) * v_f)).reshape(b, h, w, c).to(dtype=st_dtype)
        x = x + t_out * self.ls_t

        x = x + self._mlp_frame_2d(x) * self.ls_mlp
        return x, regs_frame, CausalSTConvState(short_buf=next_short_buf.to(dtype=st_dtype))


# ---------------------------------------------------------------------------
# 6b. Strictly Causal Frame-Chunk Gated DeltaNet-2 Video Block (G_st)
# ---------------------------------------------------------------------------


@dataclass
class CausalGDN2State:
    """Compact `O(1)`-memory infinite-horizon matrix state for CausalSTGatedDeltaNetBlock."""

    S: torch.Tensor  # [B, H, head_dim, head_dim] ALWAYS FP32 (stability D3: no per-frame bf16 write loss)


def _rotate_half_2axis(x: torch.Tensor, d_y: int, d_x: int) -> torch.Tensor:
    """Orthogonal 2D split-half rotation preserving exact L2 norm `||x||_2`."""
    xy = x[..., :d_y]
    xx = x[..., d_y:]
    hy, hx = d_y // 2, d_x // 2
    return torch.cat(
        [-xy[..., hy:], xy[..., :hy], -xx[..., hx:], xx[..., :hx]],
        dim=-1,
    )


class CausalSTGatedDeltaNetBlock(nn.Module):
    """Strictly causal Frame-Chunk Gated DeltaNet-2 spatio-temporal mixer block (`G_st`).

    Drop-in peer to `CausalSTHyena2D1DBlock` (`H_st`) and `CausalSTAttentionBlock` (`A_st`) inside
    `VideoHybridPyramidBackbone` (`H-G-H-A` Tri-Hybrid). Pure PyTorch / `torch.compile`-friendly
    (0 custom CUDA build blockers on Blackwell sm_120), 0 graph breaks, `<0.1 MB/block` infinite-horizon
    matrix state `S_t`, and `<1e-5` exact FP32 clip==streaming parity.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ref_hw: Tuple[int, int] = (24, 40),
        gate_rank: int = 8,
        rope_base: float = 10000.0,
        mlp_ratio: float = 4.0,
        layer_scale_init: float = 1e-4,
        drop_path: float = 0.0,
        use_swiglu: bool = False,
        rope_orthogonal: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        if self.head_dim % 4 != 0 or self.head_dim < 8:
            raise ValueError(f"G_st head_dim must be divisible by 4 >= 8, got {self.head_dim}")
        self.d_y = (self.head_dim // 2 // 2) * 2
        self.d_x = self.head_dim - self.d_y
        self.ref_hw = (int(ref_hw[0]), int(ref_hw[1]))
        self.gate_rank = max(4, min(int(gate_rank), self.dim))
        self.rope_base = float(rope_base)
        self.rope_orthogonal = bool(rope_orthogonal)
        self.drop_path_prob = float(drop_path)
        self.use_swiglu = bool(use_swiglu)

        # Precompute CUDA-graph / torch.compile-safe 2D spatial RoPE tables for ref_hw
        ref_ang = _get_shared_spatial_rope_angles(
            h=self.ref_hw[0],
            w=self.ref_hw[1],
            d_y=self.d_y,
            d_x=self.d_x,
            device=torch.device("cpu"),
            rope_base=self.rope_base,
            num_registers=0,
            rope_orthogonal=self.rope_orthogonal,
        )
        self.register_buffer("_ref_cos", ref_ang.cos(), persistent=False)
        self.register_buffer("_ref_sin", ref_ang.sin(), persistent=False)

        # 1. Pre-norm + exact 4 x D^2 bias-free Linear projections (100% Muon-eligible)
        self.norm1 = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        self.wq = nn.Linear(self.dim, self.dim, bias=False)
        self.wk = nn.Linear(self.dim, self.dim, bias=False)
        self.wv = nn.Linear(self.dim, self.dim, bias=False)
        self.wo = nn.Linear(self.dim, self.dim, bias=False)
        for lin in (self.wq, self.wk, self.wv, self.wo):
            nn.init.trunc_normal_(lin.weight, std=0.02)

        # 2. Decoupled retention (a), Householder erase (b), write (w) gates (Aux-AdamW)
        self.gate_down = nn.Linear(self.dim, self.gate_rank, bias=False)
        self.gate_up = nn.Linear(self.gate_rank, 3 * self.dim, bias=True)
        nn.init.normal_(self.gate_down.weight, std=0.02)
        nn.init.zeros_(self.gate_up.weight)
        with torch.no_grad():
            b_view = self.gate_up.bias.view(self.num_heads, 3, self.head_dim)
            b_view[:, 0, :].fill_(2.2)    # retention a_t ~ 0.90
            b_view[:, 1, :].fill_(-0.85)  # erase b_t ~ 0.60 in (0, 2)
            b_view[:, 2, :].fill_(0.0)    # write w_t ~ 0.50 in (0, 1)
        self.gate_down.weight._no_muon = True  # type: ignore[attr-defined]
        self.gate_up.weight._no_muon = True  # type: ignore[attr-defined]
        self.gate_up.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 3. Tiny-object-aware normalized write salience (tr(G_t) == 1.0 -> strictly contractive)
        self.salience_proj = nn.Linear(self.dim, self.num_heads, bias=False)
        nn.init.zeros_(self.salience_proj.weight)
        self.salience_proj.weight._no_muon = True  # type: ignore[attr-defined]

        # 4. Self-predicted occlusion-freezing frame visibility v_t (strictly per-frame, Aux-AdamW)
        self.vis_proj = nn.Linear(self.dim, 1, bias=True)
        nn.init.zeros_(self.vis_proj.weight)
        nn.init.constant_(self.vis_proj.bias, 2.2)  # v_t ~ 0.90 open at init
        self.vis_proj.weight._no_muon = True  # type: ignore[attr-defined]
        self.vis_proj.bias._no_weight_decay = True  # type: ignore[attr-defined]

        # 5. Per-head RMSNorm(use_quack=False) + intra-token value skip + LayerScale
        self.head_norm = RMSNorm(dim=self.head_dim, eps=1e-6, use_quack=False)
        self.d_skip = nn.Parameter(torch.full((self.num_heads,), 0.5))
        self.d_skip._no_weight_decay = True  # type: ignore[attr-defined]
        self.d_skip._no_muon = True  # type: ignore[attr-defined]
        self.ls1 = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        # 6. Per-frame MLP + GRN (GELU or fused SwiGLU)
        self.norm2 = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        hidden = int(round(self.dim * mlp_ratio))
        if self.use_swiglu:
            self.fc1 = nn.Linear(self.dim, 2 * hidden, bias=False)
            self.act: nn.Module = nn.Identity()
        else:
            self.fc1 = nn.Linear(self.dim, hidden, bias=False)
            self.act = nn.GELU()
        self.grn = GlobalResponseNorm(dim=hidden)
        self.fc2 = nn.Linear(hidden, self.dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((self.dim,), layer_scale_init))
        nn.init.trunc_normal_(self.fc1.weight, std=0.02)
        nn.init.trunc_normal_(self.fc2.weight, std=0.02)

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * (mask / keep)

    def _apply_2d_rope(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """Apply orthogonal 2D split-half spatial RoPE to `x: [..., N, H, head_dim]`."""
        if (h, w) == self.ref_hw:
            cos_2d = self._ref_cos.to(dtype=x.dtype)
            sin_2d = self._ref_sin.to(dtype=x.dtype)
        else:
            ang_yx = _get_shared_spatial_rope_angles(
                h=h,
                w=w,
                d_y=self.d_y,
                d_x=self.d_x,
                device=x.device,
                rope_base=self.rope_base,
                num_registers=0,
                rope_orthogonal=self.rope_orthogonal,
            )  # [N, head_dim] FP32
            cos_2d = ang_yx.cos().to(dtype=x.dtype)
            sin_2d = ang_yx.sin().to(dtype=x.dtype)
        cos = cos_2d.view(1, h * w, 1, self.head_dim)
        sin = sin_2d.view(1, h * w, 1, self.head_dim)
        if x.ndim == 5:  # [B, T, N, H, D]
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        return x * cos + _rotate_half_2axis(x, self.d_y, self.d_x) * sin

    def _mlp_per_frame(self, x_n_hw_c: torch.Tensor) -> torch.Tensor:
        x_in = self.norm2(x_n_hw_c).contiguous()
        if self.use_swiglu:
            g, v = self.fc1(x_in).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(x_in))
        h = self.grn(h)
        return self.fc2(h)

    def _mlp_regs(self, r_n_r_c: torch.Tensor) -> torch.Tensor:
        r_in = self.norm2(r_n_r_c).contiguous()
        if self.use_swiglu:
            g, v = self.fc1(r_in).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(r_in))
        h = self.grn(h)
        return self.fc2(h)

    def init_state(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CausalGDN2State:
        del h, w  # O(1) state independent of spatial resolution
        del dtype  # Stability (D3): the recurrent matrix state is ALWAYS FP32 (+0.2 MB/block @ 12 heads)
        return CausalGDN2State(
            S=torch.zeros(
                (batch_size, self.num_heads, self.head_dim, self.head_dim),
                device=device,
                dtype=torch.float32,
            )
        )

    def forward_clip(
        self,
        x: torch.Tensor,
        regs: Optional[torch.Tensor] = None,
        return_delta: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Strictly causal video clip forward `x: [B, T, H, W, C]`, optional `regs: [B, T, R, C]`."""
        b, t, h, w, c = x.shape
        n = h * w
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = x.dtype

        x_norm = self.norm1(x).reshape(b, t, n, c).contiguous()  # [B, T, N, C]
        q_raw = self.wq(x_norm).reshape(b, t, n, nh, hd)
        k_raw = self.wk(x_norm).reshape(b, t, n, nh, hd)
        v_raw = self.wv(x_norm).reshape(b, t, n, nh, hd)

        # Frame-level decoupled gates + occlusion-freezing visibility (strictly per-frame)
        x_pool = x_norm.float().mean(dim=2).to(dtype=x_norm.dtype).contiguous()  # [B, T, C]
        raw_g = self.gate_up(F.silu(self.gate_down(x_pool))).reshape(b, t, nh, 3, hd).float()
        a_t = torch.sigmoid(raw_g[:, :, :, 0, :])
        sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, :, 1, :]))
        w_base = torch.sigmoid(raw_g[:, :, :, 2, :])
        vis = torch.sigmoid(self.vis_proj(x_pool).float()).reshape(b, t, 1, 1)
        sb_t = vis * sb_base
        w_t = vis * w_base

        # Normalized token write salience (tr(G_t) == 1.0 -> strictly contractive)
        sal_logits = self.salience_proj(x_norm).float()  # [B, T, N, H]
        sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=2).clamp_min(1e-12))

        # Unit-L2 Q/K + orthogonal 2D spatial RoPE (explicit .contiguous() prevents Blackwell cuBLAS strided-BMM faults)
        q = F.normalize(F.silu(q_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_raw.dtype)
        k = F.normalize(F.silu(k_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=v_raw.dtype)
        q = self._apply_2d_rope(q, h, w).permute(0, 1, 3, 2, 4).contiguous()  # [B, T, H, N, D]
        k = self._apply_2d_rope(k, h, w).permute(0, 1, 3, 2, 4).contiguous()  # [B, T, H, N, D]
        v = v_raw.permute(0, 1, 3, 2, 4).contiguous()                         # [B, T, H, N, D]

        spi = sqrt_pi.permute(0, 1, 3, 2).unsqueeze(-1).to(dtype=k.dtype).contiguous()
        k_w = (k * spi).contiguous()
        v_w = (v * spi).contiguous()

        # Batched frame summaries G_t = K_w^T K_w, U_t = K_w^T V_w
        k_w_t = k_w.transpose(-1, -2).contiguous()  # [B, T, H, D, N]
        # Stability (D2 + W22-STAB-1): FP32-accumulated AND FP32-output summaries AND strictly FP32 WY recurrence
        # (`G_ti @ X` must stay FP32 under autocast to preserve exact Householder WY contractivity over long videos)
        with torch.amp.autocast(device_type=k_w.device.type, enabled=False):
            G = torch.matmul(k_w_t.float(), k_w.float())  # [B, T, H, D, D] FP32
            U = torch.matmul(k_w_t.float(), v_w.float())  # [B, T, H, D, D] FP32

            # Strictly causal FP32 WY matrix recurrence (pure PyTorch, torch.compile-friendly)
            S = torch.zeros((b, nh, hd, hd), device=x.device, dtype=torch.float32)
            states = []
            for ti in range(t):
                S_dec = a_t[:, ti, :, :, None] * S
                sb_col = sb_t[:, ti, :, :, None]
                X = (sb_col * S_dec).contiguous()
                G_ti = G[:, ti].contiguous()
                S = S_dec - sb_col * torch.matmul(G_ti, X) + U[:, ti] * w_t[:, ti, :, None, :]
                states.append(S.to(dtype=v.dtype))
            S_all = torch.stack(states, dim=1).contiguous()  # [B, T, H, D, D]

        # Readout + intra-token skip + per-head RMSNorm(use_quack=False) + output proj
        o_mem = torch.matmul(q, S_all)  # [B, T, H, N, D]
        skip_s = self.d_skip.to(dtype=o_mem.dtype).view(1, 1, nh, 1, 1)
        o_sp = self.head_norm(o_mem + skip_s * v)
        o_flat = o_sp.permute(0, 1, 3, 2, 4).reshape(b, t, h, w, c).contiguous()
        g_out = self.wo(o_flat).to(dtype=orig_dtype)
        d_g = self._drop_path(g_out * self.ls1)
        x = x + d_g

        m_out = self._mlp_per_frame(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c).to(dtype=orig_dtype)
        d_m = self._drop_path(m_out * self.ls2)
        out_x = (d_g + d_m) if return_delta else (x + d_m)

        # Optional register query-only readout from infinite-horizon S_all (0 extra params/state!)
        if regs is not None:
            r_cnt = regs.shape[2]
            r_orig_dtype = regs.dtype
            r_norm = self.norm1(regs).contiguous()  # [B, T, R, C]
            rq_raw = self.wq(r_norm).reshape(b, t, r_cnt, nh, hd)
            rv_raw = self.wv(r_norm).reshape(b, t, r_cnt, nh, hd)
            rq = (
                F.normalize(F.silu(rq_raw.float()), p=2.0, dim=-1, eps=1e-6)
                .to(dtype=rv_raw.dtype)
                .permute(0, 1, 3, 2, 4)
                .contiguous()
            )  # [B, T, H, R, D]
            rv = rv_raw.permute(0, 1, 3, 2, 4).contiguous()
            S_all_r = S_all.to(dtype=rq.dtype).contiguous()
            ro_mem = torch.matmul(rq, S_all_r)
            ro_sp = self.head_norm(ro_mem + skip_s.to(dtype=ro_mem.dtype) * rv)
            ro_flat = ro_sp.permute(0, 1, 3, 2, 4).reshape(b, t, r_cnt, c).contiguous()
            rg_out = self.wo(ro_flat).to(dtype=r_orig_dtype)
            regs = regs + self._drop_path(rg_out * self.ls1)
            rm_out = self._mlp_regs(regs.reshape(b * t, r_cnt, c)).reshape(b, t, r_cnt, c).to(dtype=r_orig_dtype)
            regs = regs + self._drop_path(rm_out * self.ls2)

        return out_x, regs

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: CausalGDN2State,
        regs_frame: Optional[torch.Tensor] = None,
        return_delta: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], CausalGDN2State]:
        """Causal single-frame step `[B, H, W, C]` + optional `regs_frame: [B, R, C]` with `O(1)` state `S`."""
        b, h, w, c = x_frame.shape
        n = h * w
        nh, hd = self.num_heads, self.head_dim
        orig_dtype = x_frame.dtype
        if x_frame.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not x_frame.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = x_frame.dtype

        x_norm = self.norm1(x_frame).reshape(b, n, c).contiguous()
        q_raw = self.wq(x_norm).reshape(b, n, nh, hd)
        k_raw = self.wk(x_norm).reshape(b, n, nh, hd)
        v_raw = self.wv(x_norm).reshape(b, n, nh, hd)

        x_pool = x_norm.float().mean(dim=1).to(dtype=x_norm.dtype).contiguous()  # [B, C]
        raw_g = self.gate_up(F.silu(self.gate_down(x_pool))).reshape(b, nh, 3, hd).float()
        a_t = torch.sigmoid(raw_g[:, :, 0, :])
        sb_base = torch.sqrt(2.0 * torch.sigmoid(raw_g[:, :, 1, :]))
        w_base = torch.sigmoid(raw_g[:, :, 2, :])
        vis = torch.sigmoid(self.vis_proj(x_pool).float()).reshape(b, 1, 1)
        sb_t = vis * sb_base
        w_t = vis * w_base

        sal_logits = self.salience_proj(x_norm).float()  # [B, N, H]
        sqrt_pi = torch.sqrt(torch.softmax(sal_logits, dim=1).clamp_min(1e-12))

        q = F.normalize(F.silu(q_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=st_dtype)
        k = F.normalize(F.silu(k_raw.float()), p=2.0, dim=-1, eps=1e-6).to(dtype=st_dtype)
        v = v_raw.to(dtype=st_dtype)
        q = self._apply_2d_rope(q, h, w).permute(0, 2, 1, 3).contiguous()  # [B, H, N, D]
        k = self._apply_2d_rope(k, h, w).permute(0, 2, 1, 3).contiguous()  # [B, H, N, D]
        v = v.permute(0, 2, 1, 3).contiguous()                              # [B, H, N, D]

        spi = sqrt_pi.permute(0, 2, 1).unsqueeze(-1).to(dtype=st_dtype).contiguous()
        k_w = (k * spi).contiguous()
        v_w = (v * spi).contiguous()

        k_w_t = k_w.transpose(-1, -2).contiguous()          # [B, H, D, N]
        # Stability (D2 + W22-STAB-1): FP32 summaries AND strictly FP32 WY recurrence (`G_t @ X` matches clip mode)
        with torch.amp.autocast(device_type=k_w.device.type, enabled=False):
            G_t = torch.matmul(k_w_t.float(), k_w.float()).contiguous()  # [B, H, D, D] FP32
            U_t = torch.matmul(k_w_t.float(), v_w.float())               # [B, H, D, D] FP32

            S_prev = state.S.float()
            S_dec = a_t[:, :, :, None] * S_prev
            sb_col = sb_t[:, :, :, None]
            X = (sb_col * S_dec).contiguous()
            S_cur = S_dec - sb_col * torch.matmul(G_t, X) + U_t * w_t[:, :, None, :]
        S_st = S_cur.to(dtype=st_dtype).contiguous()

        o_mem = torch.matmul(q, S_st)
        skip_s = self.d_skip.to(dtype=st_dtype).view(1, nh, 1, 1)
        o_sp = self.head_norm(o_mem + skip_s * v)
        o_flat = o_sp.permute(0, 2, 1, 3).reshape(b, h, w, c).contiguous()
        d_g = self.wo(o_flat).to(dtype=orig_dtype) * self.ls1
        x = x_frame + d_g
        d_m = self._mlp_per_frame(x).to(dtype=orig_dtype) * self.ls2
        x = (d_g + d_m) if return_delta else (x + d_m)

        if regs_frame is not None:
            r_cnt = regs_frame.shape[1]
            r_orig_dtype = regs_frame.dtype
            r_norm = self.norm1(regs_frame).contiguous()  # [B, R, C]
            rq_raw = self.wq(r_norm).reshape(b, r_cnt, nh, hd)
            rv_raw = self.wv(r_norm).reshape(b, r_cnt, nh, hd)
            rq = (
                F.normalize(F.silu(rq_raw.float()), p=2.0, dim=-1, eps=1e-6)
                .to(dtype=st_dtype)
                .permute(0, 2, 1, 3)
                .contiguous()
            )  # [B, H, R, D]
            rv = rv_raw.to(dtype=st_dtype).permute(0, 2, 1, 3).contiguous()
            ro_mem = torch.matmul(rq, S_st)
            ro_sp = self.head_norm(ro_mem + skip_s * rv)
            ro_flat = ro_sp.permute(0, 2, 1, 3).reshape(b, r_cnt, c).contiguous()
            regs_frame = regs_frame + self.wo(ro_flat).to(dtype=r_orig_dtype) * self.ls1
            regs_frame = regs_frame + self._mlp_regs(regs_frame).to(dtype=r_orig_dtype) * self.ls2

        # Stability (D3): carry the recurrent state in FP32 (as clip mode does); only the readout uses `S_st`
        return x, regs_frame, CausalGDN2State(S=S_cur.float().contiguous())


# ---------------------------------------------------------------------------
# 6c. Prompt-Pinned Asymmetric-KV 3D-RoPE Causal ST Attention Block (A_asym)
# ---------------------------------------------------------------------------


def get_shared_asym_kv_causal_mask(
    t: int,
    n_q_f: int,
    n_k_0: int,
    n_k_pool: int,
    window_t: int,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Return shared causal mask `[1, 1, T*n_q_f, n_k_0 + (T-1)*n_k_pool]` for Prompt-Pinned AsymKV.

    When `dtype` is a floating-point dtype (`bf16`/`fp16`/`fp32`), caches a pre-converted contiguous
    additive bias (`0.0 / -inf`) shared across all `A_asym` blocks so SDPA avoids 8x per-step
    `convert_boolean_attn_mask` allocations and duplicate autograd saved tensors (`-288 to -564 MB` VRAM).
    Stored inside `_BLOCK_CAUSAL_MASK_CACHE` so `_prewarm_stage2_caches` & `_preserve_training_caches`
    automatically manage it with zero extra hooks.
    """
    if device.type == "cuda" and not torch.compiler.is_compiling():
        maybe_enable_blackwell_cudnn_sdpa(device)
    use_add = dtype is not None and dtype != torch.bool
    key = (
        ("asym_add", int(t), int(n_q_f), int(n_k_0), int(n_k_pool), int(window_t), device, dtype)
        if use_add
        else ("asym", int(t), int(n_q_f), int(n_k_0), int(n_k_pool), int(window_t), device)
    )
    cached = _BLOCK_CAUSAL_MASK_CACHE.get(key)
    if cached is not None:
        return cached

    l_q = t * n_q_f
    l_kv = n_k_0 + max(t - 1, 0) * n_k_pool
    if use_add:
        mask = torch.full((l_q, l_kv), float("-inf"), dtype=dtype, device=device)
        mask[:, :n_k_0] = 0.0  # Permanent Frame-0 anchor always visible
        for qt in range(1, t):
            q0 = qt * n_q_f
            q1 = q0 + n_q_f
            ks_start = max(1, qt - window_t + 2)
            k0 = n_k_0 + (ks_start - 1) * n_k_pool
            k1 = n_k_0 + qt * n_k_pool
            mask[q0:q1, k0:k1] = 0.0
    else:
        mask = torch.zeros((l_q, l_kv), dtype=torch.bool, device=device)
        mask[:, :n_k_0] = True  # Permanent Frame-0 anchor always visible
        for qt in range(1, t):
            q0 = qt * n_q_f
            q1 = q0 + n_q_f
            ks_start = max(1, qt - window_t + 2)
            k0 = n_k_0 + (ks_start - 1) * n_k_pool
            k1 = n_k_0 + qt * n_k_pool
            mask[q0:q1, k0:k1] = True

    mask = mask.view(1, 1, l_q, l_kv).contiguous()
    if len(_BLOCK_CAUSAL_MASK_CACHE) >= _MAX_MASK_CACHE_ENTRIES:
        _BLOCK_CAUSAL_MASK_CACHE.clear()
    _BLOCK_CAUSAL_MASK_CACHE[key] = mask
    return mask


@dataclass
class CausalAsymKVState:
    """Permanent full-res Frame-0 anchor + compact 2x2-pooled rolling KV cache."""

    k_anchor: torch.Tensor  # [B, H, N_f, D]
    v_anchor: torch.Tensor  # [B, H, N_f, D]
    k_buf: torch.Tensor     # [B, H, cap, N_k, D]  (cap = max(window_t - 2, 0))
    v_buf: torch.Tensor     # [B, H, cap, N_k, D]
    valid_pool: int = 0
    step_idx: int = 0
    slot_step: Optional[torch.Tensor] = None  # [B, cap] int32 (opt-in Wave-28 asym_kv_pinned_slots > 0 only)
    slot_qual: Optional[torch.Tensor] = None  # [B, cap] float32 (opt-in Wave-28 asym_kv_pinned_slots > 0 only)


def _compute_asym_kv_frame_quality(x_norm: torch.Tensor) -> torch.Tensor:
    """Deterministic causal spatial contrast/sharpness score in FP32 (`[B,H,W,C]->[B]` or `[B,T,H,W,C]->[B,T]`).

    Uses population variance (`unbiased=False`) so `1x1` spatial inputs return finite `0.0` (never `NaN`),
    detached from autograd so retention slot selection introduces zero gradient noise.
    """
    if x_norm.ndim == 4:
        return x_norm.detach().float().var(dim=(1, 2), unbiased=False).mean(dim=-1)
    if x_norm.ndim == 5:
        return x_norm.detach().float().var(dim=(2, 3), unbiased=False).mean(dim=-1)
    raise ValueError(f"Expected 4D or 5D x_norm tensor, got shape {tuple(x_norm.shape)}")


def _two_timescale_asym_kv_promote_decision(
    pin_steps: torch.Tensor,   # [B, P] int32
    pin_quals: torch.Tensor,   # [B, P] float32
    cand_step: torch.Tensor,   # [B] int32
    cand_qual: torch.Tensor,   # [B] float32
    min_gap: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Branchless per-batch promotion decision for Wave-28 P2 Anchor-Pinned 2-Timescale AsymKV.

    Returns `(do_promote: [B] bool, target_idx: [B] long in [0, P-1])` shared identically by
    `forward_clip` and `forward_step` for exact train/streaming causal parity.
    """
    eff_gap = max(int(min_gap), 1)
    gaps = (cand_step.unsqueeze(1) - pin_steps).clamp_min(0)  # [B, P] int32
    min_gap_found, close_idx = gaps.min(dim=1)                # [B], [B]
    is_crowded = min_gap_found < eff_gap
    close_qual = pin_quals.gather(1, close_idx.unsqueeze(1)).squeeze(1)
    prom_crowded = cand_qual > close_qual + 1e-6

    age_f = gaps.to(dtype=torch.float32)
    q_scale = pin_quals.abs().amax(dim=1, keepdim=True).clamp_min(1e-3)
    eff_pin_qual = pin_quals - (0.05 * q_scale) * (1.0 - torch.exp(-age_f / 32.0))
    tie = (
        torch.arange(pin_steps.shape[1], device=pin_steps.device, dtype=torch.float32).unsqueeze(0)
        * (1e-6 * q_scale)
    )
    worst_idx = (eff_pin_qual + tie).argmin(dim=1)
    worst_eff_qual = eff_pin_qual.gather(1, worst_idx.unsqueeze(1)).squeeze(1)
    prom_spaced = cand_qual > worst_eff_qual + 1e-6

    target_idx = torch.where(is_crowded, close_idx, worst_idx)
    do_promote = torch.where(is_crowded, prom_crowded, prom_spaced)
    return do_promote, target_idx


def build_two_timescale_asym_kv_causal_mask(
    q_scores: torch.Tensor,   # [B, T] float32
    n_q_f: int,
    n_k_0: int,
    n_k_pool: int,
    window_t: int,
    pinned_slots: int,
    pin_min_gap: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Build exact `[B, 1, T*n_q_f, n_k_0 + (T-1)*n_k_pool]` additive bias matching `forward_step` 2-timescale KV."""
    b, t = q_scores.shape
    dev = q_scores.device
    cap = max(int(window_t) - 2, 0)
    p_slots = min(max(int(pinned_slots), 0), max(cap - 1, 0))
    t_idx = torch.arange(t, device=dev, dtype=torch.int32).unsqueeze(0).expand(b, t)  # [B, T]
    slot_step = torch.zeros((b, cap), device=dev, dtype=torch.int32)
    slot_qual = torch.zeros((b, cap), device=dev, dtype=torch.float32)
    vp = 0

    rows: List[torch.Tensor] = [t_idx == 0]
    for qt in range(1, t):
        row = (t_idx == 0) | (t_idx == qt)
        if vp > 0:
            row = row.scatter(1, slot_step[:, :vp].clamp(0, t - 1).to(dtype=torch.long), True)
        rows.append(row)

        if cap > 0:
            qt_step = torch.full((b,), qt, device=dev, dtype=torch.int32)
            qt_qual = q_scores[:, qt].float()
            if vp < cap:
                slot_step = slot_step.scatter(1, torch.full((b, 1), vp, device=dev, dtype=torch.long), qt_step.unsqueeze(1))
                slot_qual = slot_qual.scatter(1, torch.full((b, 1), vp, device=dev, dtype=torch.long), qt_qual.unsqueeze(1))
                vp += 1
            elif p_slots > 0:
                pin_steps = slot_step[:, :p_slots]
                pin_quals = slot_qual[:, :p_slots]
                cand_step = slot_step[:, p_slots]
                cand_qual = slot_qual[:, p_slots]
                do_promote, target_idx = _two_timescale_asym_kv_promote_decision(
                    pin_steps, pin_quals, cand_step, cand_qual, pin_min_gap
                )
                p_grid = torch.arange(p_slots, device=dev, dtype=torch.long).unsqueeze(0)
                slot_mask = (p_grid == target_idx.unsqueeze(1)) & do_promote.unsqueeze(1)
                next_pin_step = torch.where(slot_mask, cand_step.unsqueeze(1), pin_steps)
                next_pin_qual = torch.where(slot_mask, cand_qual.unsqueeze(1), pin_quals)
                if cap - p_slots > 1:
                    next_slide_step = torch.cat([slot_step[:, p_slots + 1 :], qt_step.unsqueeze(1)], dim=1)
                    next_slide_qual = torch.cat([slot_qual[:, p_slots + 1 :], qt_qual.unsqueeze(1)], dim=1)
                else:
                    next_slide_step = qt_step.unsqueeze(1)
                    next_slide_qual = qt_qual.unsqueeze(1)
                slot_step = torch.cat([next_pin_step, next_slide_step], dim=1)
                slot_qual = torch.cat([next_pin_qual, next_slide_qual], dim=1)
            else:
                if cap == 1:
                    slot_step = qt_step.unsqueeze(1)
                    slot_qual = qt_qual.unsqueeze(1)
                else:
                    slot_step = torch.cat([slot_step[:, 1:], qt_step.unsqueeze(1)], dim=1)
                    slot_qual = torch.cat([slot_qual[:, 1:], qt_qual.unsqueeze(1)], dim=1)

    frame_vis = torch.stack(rows, dim=1)  # [B, T, T] bool
    vis_q = frame_vis[:, :, None, :].expand(b, t, n_q_f, t).reshape(b, t * n_q_f, t)
    vis_k0 = vis_q[:, :, 0:1].expand(b, t * n_q_f, n_k_0)
    vis_kt = vis_q[:, :, 1:, None].expand(b, t * n_q_f, t - 1, n_k_pool).reshape(b, t * n_q_f, (t - 1) * n_k_pool)
    vis_full = torch.cat([vis_k0, vis_kt], dim=-1).unsqueeze(1)  # [B, 1, L_q, L_kv] bool
    mask = torch.zeros((b, 1, t * n_q_f, vis_full.shape[-1]), dtype=dtype, device=dev)
    return mask.masked_fill(~vis_full, float("-inf")).contiguous()


class CausalSTAsymKVAttentionBlock(nn.Module):
    """Strictly causal Prompt-Pinned AsymKV 3D-RoPE Full Attention block (`A_asym`).

    Frame `t = 0` keeps full `1x` spatial resolution and stays permanently pinned in K/V;
    frames `t >= 1` pool K/V spatially by `2x2` average pooling (`ceil_mode=True, count_include_pad=False`,
    0 extra params) with aligned 3D RoPE, cutting SDPA FLOPs ~2.89x and KV state ~2.78x.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ref_thw: Tuple[int, int, int] = (8, 24, 40),
        window_t: int = 8,
        kv_stride: int = 2,
        num_registers: int = 4,
        rope_base: float = 10000.0,
        reg_rope_base: float = 100.0,
        mlp_ratio: float = 3.5,
        layer_scale_init: float = 1e-4,
        drop_path: float = 0.0,
        use_swiglu: bool = False,
        rope_orthogonal: bool = False,
        asym_kv_pinned_slots: int = 0,
        asym_kv_pin_min_gap: int = 4,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        if kv_stride < 2:
            raise ValueError(f"CausalSTAsymKVAttentionBlock requires kv_stride >= 2, got {kv_stride}")
        if window_t < 2:
            raise ValueError(f"window_t must be >= 2, got {window_t}")
        if int(asym_kv_pinned_slots) < 0:
            raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {asym_kv_pinned_slots}")
        if int(asym_kv_pin_min_gap) < 1:
            raise ValueError(f"asym_kv_pin_min_gap must be >= 1, got {asym_kv_pin_min_gap}")

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.d_t, self.d_y, self.d_x = _split_3d_rope_dims(self.head_dim)

        self.ref_thw = (int(ref_thw[0]), int(ref_thw[1]), int(ref_thw[2]))
        self.window_t = int(window_t)
        self.kv_stride = int(kv_stride)
        self.num_registers = int(num_registers)
        self.rope_base = float(rope_base)
        self.reg_rope_base = float(reg_rope_base)
        self.rope_orthogonal = bool(rope_orthogonal)
        self.asym_kv_pinned_slots = int(asym_kv_pinned_slots)
        self.asym_kv_pin_min_gap = int(asym_kv_pin_min_gap)
        self.drop_path_prob = float(drop_path)
        self.use_swiglu = bool(use_swiglu)

        self.norm1 = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        self.wq = nn.Linear(self.dim, self.dim, bias=False)
        self.wk = nn.Linear(self.dim, self.dim, bias=False)
        self.wv = nn.Linear(self.dim, self.dim, bias=False)
        self.proj = nn.Linear(self.dim, self.dim, bias=False)
        self.q_norm = RMSNorm(dim=self.head_dim, eps=1e-6, use_quack=False)
        self.k_norm = RMSNorm(dim=self.head_dim, eps=1e-6, use_quack=False)
        self.ls1 = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        self.norm2 = RMSNorm(dim=self.dim, eps=1e-6, use_quack=False)
        hidden = int(round(self.dim * mlp_ratio))
        if self.use_swiglu:
            self.fc1 = nn.Linear(self.dim, 2 * hidden, bias=False)
            self.act: nn.Module = nn.Identity()
        else:
            self.fc1 = nn.Linear(self.dim, hidden, bias=False)
            self.act = nn.GELU()
        self.grn = GlobalResponseNorm(dim=hidden)
        self.fc2 = nn.Linear(hidden, self.dim, bias=False)
        self.ls2 = nn.Parameter(torch.full((self.dim,), layer_scale_init))

        for lin in (self.wq, self.wk, self.wv, self.proj, self.fc1, self.fc2):
            nn.init.trunc_normal_(lin.weight, std=0.02)

        rt, rh, rw = self.ref_thw
        q_cos, q_sin, k_cos, k_sin = self._build_clip_rope(
            rt, rh, rw, torch.device("cpu"), torch.float32, num_registers=self.num_registers
        )
        self.register_buffer("_ref_q_cos", q_cos, persistent=False)
        self.register_buffer("_ref_q_sin", q_sin, persistent=False)
        self.register_buffer("_ref_k_cos", k_cos, persistent=False)
        self.register_buffer("_ref_k_sin", k_sin, persistent=False)

    def _apply(self, fn: Any, recurse: bool = True):
        res = super()._apply(fn, recurse=recurse)
        if self.proj.weight.is_cuda:
            maybe_enable_blackwell_cudnn_sdpa(self.proj.weight.device)
        return res

    def _drop_path(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_path_prob == 0.0 or not self.training:
            return x
        keep = 1.0 - self.drop_path_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep)
        return x * (mask / keep)

    def _apply_rope(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        c = cos[None, :, None, :].to(dtype=x.dtype)
        s = sin[None, :, None, :].to(dtype=x.dtype)
        return x * c + _rotate_half_3axis(x, self.d_t, self.d_y, self.d_x) * s

    def _build_clip_rope(
        self,
        t: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
        num_registers: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r_cnt = self.num_registers if num_registers is None else int(num_registers)
        t_all = torch.arange(t, device=device, dtype=torch.float32)
        q_cos, q_sin = build_3d_rope_cos_sin(
            t_all, h, w, self.head_dim, device, dtype,
            rope_base=self.rope_base, num_registers=r_cnt, reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        n_q_f = h * w + r_cnt
        k0_cos = q_cos[:n_q_f]
        k0_sin = q_sin[:n_q_f]
        if t <= 1:
            return q_cos, q_sin, k0_cos, k0_sin

        hk = math.ceil(h / self.kv_stride)
        wk = math.ceil(w / self.kv_stride)
        t_tail = torch.arange(1, t, device=device, dtype=torch.float32)
        kt_cos, kt_sin = build_3d_rope_cos_sin(
            t_tail, hk, wk, self.head_dim, device, dtype,
            spatial_stride=float(self.kv_stride),
            spatial_offset=0.5 * (self.kv_stride - 1),
            rope_base=self.rope_base,
            num_registers=r_cnt,
            reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        k_cos = torch.cat([k0_cos, kt_cos], dim=0).contiguous()
        k_sin = torch.cat([k0_sin, kt_sin], dim=0).contiguous()
        return q_cos, q_sin, k_cos, k_sin

    def _pool_spatial_kv(self, x_n_h_w_c: torch.Tensor) -> Tuple[torch.Tensor, int, int]:
        n_bt, h, w, c = x_n_h_w_c.shape
        x_cf = x_n_h_w_c.permute(0, 3, 1, 2).contiguous()
        pooled = F.avg_pool2d(
            x_cf,
            kernel_size=self.kv_stride,
            stride=self.kv_stride,
            ceil_mode=True,
            count_include_pad=False,
        )
        hk, wk = pooled.shape[-2], pooled.shape[-1]
        out = pooled.permute(0, 2, 3, 1).reshape(n_bt, hk * wk, c).contiguous()
        return out, hk, wk

    def _mlp_per_frame(self, x_n_sp_c: torch.Tensor) -> torch.Tensor:
        x_in = self.norm2(x_n_sp_c).contiguous()
        if self.use_swiglu:
            g, v = self.fc1(x_in).chunk(2, dim=-1)
            h = self.grn(F.silu(g) * v)
            return self.fc2(h)
        h = self.act(self.fc1(x_in))
        h = self.grn(h)
        return self.fc2(h)

    def set_asym_kv_pinned_slots(self, num_pinned: int = 0, min_gap: int = 4) -> None:
        """Configure Wave-28 P2 Anchor-Pinned 2-Timescale AsymKV retention (`0` = exact legacy FIFO)."""
        np_int = int(num_pinned)
        mg_int = int(min_gap)
        if np_int < 0:
            raise ValueError(f"asym_kv_pinned_slots must be >= 0, got {num_pinned!r}")
        if mg_int < 1:
            raise ValueError(f"asym_kv_pin_min_gap must be >= 1, got {min_gap!r}")
        self.asym_kv_pinned_slots = np_int
        self.asym_kv_pin_min_gap = mg_int

    def _effective_pinned_slots(self, cap: int) -> int:
        if self.asym_kv_pinned_slots <= 0 or cap <= 1:
            return 0
        return min(int(self.asym_kv_pinned_slots), max(int(cap) - 1, 0))

    def init_state(
        self,
        batch_size: int,
        h: int,
        w: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> CausalAsymKVState:
        n_f = h * w + self.num_registers
        hk = math.ceil(h / self.kv_stride)
        wk = math.ceil(w / self.kv_stride)
        n_k = hk * wk + self.num_registers
        cap = max(self.window_t - 2, 0)
        p_slots = self._effective_pinned_slots(cap)
        slot_step = (
            torch.full((batch_size, cap), -1, device=device, dtype=torch.int32)
            if p_slots > 0
            else None
        )
        slot_qual = (
            torch.zeros((batch_size, cap), device=device, dtype=torch.float32)
            if p_slots > 0
            else None
        )
        return CausalAsymKVState(
            k_anchor=torch.zeros((batch_size, self.num_heads, n_f, self.head_dim), device=device, dtype=dtype),
            v_anchor=torch.zeros((batch_size, self.num_heads, n_f, self.head_dim), device=device, dtype=dtype),
            k_buf=torch.zeros((batch_size, self.num_heads, cap, n_k, self.head_dim), device=device, dtype=dtype),
            v_buf=torch.zeros((batch_size, self.num_heads, cap, n_k, self.head_dim), device=device, dtype=dtype),
            valid_pool=0,
            step_idx=0,
            slot_step=slot_step,
            slot_qual=slot_qual,
        )

    def forward_clip(
        self,
        x: torch.Tensor,
        regs: Optional[torch.Tensor] = None,
        return_delta: bool = False,
        frame_quality: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        b, t, h, w, c = x.shape
        n_hw = h * w
        r_cnt = regs.shape[2] if regs is not None else 0
        n_f = n_hw + r_cnt
        orig_dtype = x.dtype

        x_norm = self.norm1(x)
        r_norm = self.norm1(regs) if regs is not None else None

        if r_norm is not None:
            q_in = torch.cat([x_norm.reshape(b, t, n_hw, c), r_norm], dim=2).reshape(b, t * n_f, c).contiguous()
            kv_0 = torch.cat([x_norm[:, 0].reshape(b, n_hw, c), r_norm[:, 0]], dim=1)
        else:
            q_in = x_norm.reshape(b, t * n_hw, c).contiguous()
            kv_0 = x_norm[:, 0].reshape(b, n_hw, c)

        if t > 1:
            kv_tail_sp, hk, wk = self._pool_spatial_kv(x_norm[:, 1:].reshape(b * (t - 1), h, w, c))
            kv_tail_sp = kv_tail_sp.reshape(b, t - 1, hk * wk, c)
            if r_norm is not None:
                kv_tail = torch.cat([kv_tail_sp, r_norm[:, 1:]], dim=2).reshape(b, (t - 1) * (hk * wk + r_cnt), c)
            else:
                kv_tail = kv_tail_sp.reshape(b, (t - 1) * hk * wk, c)
            kv_in = torch.cat([kv_0, kv_tail], dim=1).contiguous()
            n_k_pool = hk * wk + r_cnt
        else:
            kv_in = kv_0.contiguous()
            n_k_pool = 0

        q = self.q_norm(self.wq(q_in).reshape(b, t * n_f, self.num_heads, self.head_dim))
        k = self.k_norm(self.wk(kv_in).reshape(b, kv_in.shape[1], self.num_heads, self.head_dim))
        v = self.wv(kv_in).reshape(b, kv_in.shape[1], self.num_heads, self.head_dim)

        if (t, h, w) == self.ref_thw and r_cnt == self.num_registers:
            q_cos, q_sin, k_cos, k_sin = self._ref_q_cos, self._ref_q_sin, self._ref_k_cos, self._ref_k_sin
        else:
            q_cos, q_sin, k_cos, k_sin = self._build_clip_rope(t, h, w, x.device, q.dtype, num_registers=r_cnt)

        q = self._apply_rope(q, q_cos, q_sin).transpose(1, 2).contiguous()
        k = self._apply_rope(k, k_cos, k_sin).transpose(1, 2).contiguous()
        v = v.transpose(1, 2).contiguous()

        cap = max(self.window_t - 2, 0)
        p_slots = self._effective_pinned_slots(cap)
        if t <= 1:
            mask = None
        elif p_slots > 0 and t > self.window_t:
            q_scores = (
                frame_quality.detach().float()
                if frame_quality is not None
                else _compute_asym_kv_frame_quality(x_norm)
            )
            mask = build_two_timescale_asym_kv_causal_mask(
                q_scores=q_scores,
                n_q_f=n_f,
                n_k_0=n_f,
                n_k_pool=n_k_pool,
                window_t=self.window_t,
                pinned_slots=p_slots,
                pin_min_gap=self.asym_kv_pin_min_gap,
                dtype=q.dtype,
            )
        else:
            mask = get_shared_asym_kv_causal_mask(
                t, n_f, n_f, n_k_pool, self.window_t, x.device, dtype=q.dtype
            )
        attn_out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        attn_out = attn_out.transpose(1, 2).reshape(b, t, n_f, c).contiguous()
        attn_out = self.proj(attn_out).to(dtype=orig_dtype)

        if regs is not None:
            r_orig_dtype = regs.dtype
            attn_x = attn_out[:, :, :n_hw].reshape(b, t, h, w, c)
            attn_r = attn_out[:, :, n_hw:].to(dtype=r_orig_dtype)
            d_a = self._drop_path(attn_x * self.ls1)
            x = x + d_a
            regs = regs + self._drop_path(attn_r * self.ls1)
        else:
            d_a = self._drop_path(attn_out.reshape(b, t, h, w, c) * self.ls1)
            x = x + d_a

        m_out = self._mlp_per_frame(x.reshape(b * t, h, w, c)).reshape(b, t, h, w, c).to(dtype=orig_dtype)
        d_m = self._drop_path(m_out * self.ls2)
        out_x = (d_a + d_m) if return_delta else (x + d_m)

        if regs is not None:
            rm_out = self._mlp_per_frame(regs.reshape(b * t, r_cnt, c)).reshape(b, t, r_cnt, c).to(dtype=regs.dtype)
            regs = regs + self._drop_path(rm_out * self.ls2)

        return out_x, regs

    def forward_step(
        self,
        x_frame: torch.Tensor,
        state: CausalAsymKVState,
        regs_frame: Optional[torch.Tensor] = None,
        return_delta: bool = False,
        frame_quality: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], CausalAsymKVState]:
        b, h, w, c = x_frame.shape
        n_hw = h * w
        r_cnt = regs_frame.shape[1] if regs_frame is not None else 0
        n_f = n_hw + r_cnt
        orig_dtype = x_frame.dtype
        if x_frame.is_cuda and torch.is_autocast_enabled("cuda"):
            st_dtype = torch.get_autocast_dtype("cuda")
        elif (not x_frame.is_cuda) and torch.is_autocast_enabled("cpu"):
            st_dtype = torch.get_autocast_dtype("cpu")
        else:
            st_dtype = x_frame.dtype

        x_norm = self.norm1(x_frame)
        r_norm = self.norm1(regs_frame) if regs_frame is not None else None
        q_in = (
            torch.cat([x_norm.reshape(b, n_hw, c), r_norm], dim=1).contiguous()
            if r_norm is not None
            else x_norm.reshape(b, n_hw, c).contiguous()
        )

        q = self.q_norm(self.wq(q_in).reshape(b, n_f, self.num_heads, self.head_dim))
        t_pos = torch.tensor([state.step_idx], device=x_frame.device, dtype=torch.float32)
        q_cos, q_sin = build_3d_rope_cos_sin(
            t_pos, h, w, self.head_dim, x_frame.device, q.dtype,
            rope_base=self.rope_base, num_registers=r_cnt, reg_rope_base=self.reg_rope_base,
            rope_orthogonal=self.rope_orthogonal,
        )
        q = self._apply_rope(q, q_cos, q_sin).transpose(1, 2).to(dtype=st_dtype).contiguous()

        if state.step_idx == 0:
            k0 = self.k_norm(self.wk(q_in).reshape(b, n_f, self.num_heads, self.head_dim))
            v0 = self.wv(q_in).reshape(b, n_f, self.num_heads, self.head_dim)
            k_anc = self._apply_rope(k0, q_cos, q_sin).transpose(1, 2).to(dtype=st_dtype).contiguous()
            v_anc = v0.transpose(1, 2).to(dtype=st_dtype).contiguous()
            k_all, v_all = k_anc, v_anc
            cap0 = state.k_buf.shape[2]
            p_slots0 = self._effective_pinned_slots(cap0)
            next_slot_step = (
                state.slot_step
                if state.slot_step is not None
                else (torch.full((b, cap0), -1, device=x_frame.device, dtype=torch.int32) if p_slots0 > 0 else None)
            )
            next_slot_qual = (
                state.slot_qual
                if state.slot_qual is not None
                else (torch.zeros((b, cap0), device=x_frame.device, dtype=torch.float32) if p_slots0 > 0 else None)
            )
            next_state = CausalAsymKVState(
                k_anchor=k_anc,
                v_anchor=v_anc,
                k_buf=state.k_buf.to(dtype=st_dtype),
                v_buf=state.v_buf.to(dtype=st_dtype),
                valid_pool=0,
                step_idx=1,
                slot_step=next_slot_step,
                slot_qual=next_slot_qual,
            )
        else:
            kv_sp, hk, wk = self._pool_spatial_kv(x_norm)
            n_k = hk * wk + r_cnt
            kv_in = torch.cat([kv_sp, r_norm], dim=1).contiguous() if r_norm is not None else kv_sp.contiguous()
            kt = self.k_norm(self.wk(kv_in).reshape(b, n_k, self.num_heads, self.head_dim))
            vt = self.wv(kv_in).reshape(b, n_k, self.num_heads, self.head_dim)
            k_cos, k_sin = build_3d_rope_cos_sin(
                t_pos, hk, wk, self.head_dim, x_frame.device, kt.dtype,
                spatial_stride=float(self.kv_stride),
                spatial_offset=0.5 * (self.kv_stride - 1),
                rope_base=self.rope_base,
                num_registers=r_cnt,
                reg_rope_base=self.reg_rope_base,
                rope_orthogonal=self.rope_orthogonal,
            )
            k_cur = self._apply_rope(kt, k_cos, k_sin).transpose(1, 2).to(dtype=st_dtype).contiguous()
            v_cur = vt.transpose(1, 2).to(dtype=st_dtype).contiguous()

            k_anc = state.k_anchor.to(dtype=st_dtype)
            v_anc = state.v_anchor.to(dtype=st_dtype)
            cap = state.k_buf.shape[2]
            vp = min(state.valid_pool, cap)
            p_slots = self._effective_pinned_slots(cap)

            if vp > 0:
                k_hist = state.k_buf[:, :, :vp].to(dtype=st_dtype).reshape(b, self.num_heads, vp * n_k, self.head_dim)
                v_hist = state.v_buf[:, :, :vp].to(dtype=st_dtype).reshape(b, self.num_heads, vp * n_k, self.head_dim)
                k_all = torch.cat([k_anc, k_hist, k_cur], dim=2).contiguous()
                v_all = torch.cat([v_anc, v_hist, v_cur], dim=2).contiguous()
            else:
                k_all = torch.cat([k_anc, k_cur], dim=2).contiguous()
                v_all = torch.cat([v_anc, v_cur], dim=2).contiguous()

            next_slot_step: Optional[torch.Tensor] = None
            next_slot_qual: Optional[torch.Tensor] = None
            if cap > 0 and p_slots > 0:
                cur_step_b = torch.full((b,), int(state.step_idx), device=x_frame.device, dtype=torch.int32)
                cur_qual_b = (
                    frame_quality.detach().float()
                    if frame_quality is not None
                    else _compute_asym_kv_frame_quality(x_norm)
                )
                if state.slot_step is not None and state.slot_qual is not None:
                    slot_step_cur = state.slot_step.to(device=x_frame.device, dtype=torch.int32)
                    slot_qual_cur = state.slot_qual.to(device=x_frame.device, dtype=torch.float32)
                else:
                    base_st = (
                        torch.arange(1, cap + 1, device=x_frame.device, dtype=torch.int32)
                        .clamp_max(max(int(state.step_idx) - 1, 1))
                        .unsqueeze(0)
                        .expand(b, cap)
                    )
                    slot_step_cur = base_st.clone()
                    slot_qual_cur = torch.zeros((b, cap), device=x_frame.device, dtype=torch.float32)

                if vp < cap:
                    next_k_buf = state.k_buf.to(dtype=st_dtype).clone()
                    next_v_buf = state.v_buf.to(dtype=st_dtype).clone()
                    next_k_buf[:, :, vp] = k_cur
                    next_v_buf[:, :, vp] = v_cur
                    next_slot_step = slot_step_cur.clone()
                    next_slot_qual = slot_qual_cur.clone()
                    next_slot_step[:, vp] = cur_step_b
                    next_slot_qual[:, vp] = cur_qual_b
                    next_vp = vp + 1
                else:
                    pin_k = state.k_buf[:, :, :p_slots].to(dtype=st_dtype)
                    pin_v = state.v_buf[:, :, :p_slots].to(dtype=st_dtype)
                    slide_k = state.k_buf[:, :, p_slots:].to(dtype=st_dtype)
                    slide_v = state.v_buf[:, :, p_slots:].to(dtype=st_dtype)
                    cand_k = slide_k[:, :, 0]
                    cand_v = slide_v[:, :, 0]
                    pin_steps = slot_step_cur[:, :p_slots]
                    pin_quals = slot_qual_cur[:, :p_slots]
                    cand_step = slot_step_cur[:, p_slots]
                    cand_qual = slot_qual_cur[:, p_slots]

                    do_promote, target_idx = _two_timescale_asym_kv_promote_decision(
                        pin_steps, pin_quals, cand_step, cand_qual, self.asym_kv_pin_min_gap
                    )
                    p_grid = torch.arange(p_slots, device=x_frame.device, dtype=torch.long).unsqueeze(0)
                    slot_mask = (p_grid == target_idx.unsqueeze(1)) & do_promote.unsqueeze(1)
                    slot_mask_kv = slot_mask[:, None, :, None, None]
                    next_pin_k = torch.where(slot_mask_kv, cand_k.unsqueeze(2), pin_k)
                    next_pin_v = torch.where(slot_mask_kv, cand_v.unsqueeze(2), pin_v)
                    next_pin_step = torch.where(slot_mask, cand_step.unsqueeze(1), pin_steps)
                    next_pin_qual = torch.where(slot_mask, cand_qual.unsqueeze(1), pin_quals)

                    if cap - p_slots > 1:
                        next_slide_k = torch.cat([slide_k[:, :, 1:], k_cur.unsqueeze(2)], dim=2)
                        next_slide_v = torch.cat([slide_v[:, :, 1:], v_cur.unsqueeze(2)], dim=2)
                        next_slide_step = torch.cat([slot_step_cur[:, p_slots + 1 :], cur_step_b.unsqueeze(1)], dim=1)
                        next_slide_qual = torch.cat([slot_qual_cur[:, p_slots + 1 :], cur_qual_b.unsqueeze(1)], dim=1)
                    else:
                        next_slide_k = k_cur.unsqueeze(2)
                        next_slide_v = v_cur.unsqueeze(2)
                        next_slide_step = cur_step_b.unsqueeze(1)
                        next_slide_qual = cur_qual_b.unsqueeze(1)
                    next_k_buf = torch.cat([next_pin_k, next_slide_k], dim=2)
                    next_v_buf = torch.cat([next_pin_v, next_slide_v], dim=2)
                    next_slot_step = torch.cat([next_pin_step, next_slide_step], dim=1)
                    next_slot_qual = torch.cat([next_pin_qual, next_slide_qual], dim=1)
                    next_vp = cap
            elif cap > 0:
                if vp < cap:
                    next_k_buf = state.k_buf.to(dtype=st_dtype).clone()
                    next_v_buf = state.v_buf.to(dtype=st_dtype).clone()
                    next_k_buf[:, :, vp] = k_cur
                    next_v_buf[:, :, vp] = v_cur
                    next_vp = vp + 1
                elif cap == 1:
                    next_k_buf = k_cur.unsqueeze(2)
                    next_v_buf = v_cur.unsqueeze(2)
                    next_vp = 1
                else:
                    next_k_buf = torch.cat([state.k_buf[:, :, 1:].to(dtype=st_dtype), k_cur.unsqueeze(2)], dim=2)
                    next_v_buf = torch.cat([state.v_buf[:, :, 1:].to(dtype=st_dtype), v_cur.unsqueeze(2)], dim=2)
                    next_vp = cap
            else:
                next_k_buf = state.k_buf.to(dtype=st_dtype)
                next_v_buf = state.v_buf.to(dtype=st_dtype)
                next_vp = 0

            next_state = CausalAsymKVState(
                k_anchor=k_anc,
                v_anchor=v_anc,
                k_buf=next_k_buf,
                v_buf=next_v_buf,
                valid_pool=next_vp,
                step_idx=state.step_idx + 1,
                slot_step=next_slot_step,
                slot_qual=next_slot_qual,
            )

        attn_out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=None)
        attn_out = attn_out.transpose(1, 2).reshape(b, n_f, c).contiguous()
        attn_out = self.proj(attn_out).to(dtype=orig_dtype)

        if regs_frame is not None:
            r_orig_dtype = regs_frame.dtype
            d_a = attn_out[:, :n_hw].reshape(b, h, w, c) * self.ls1
            x = x_frame + d_a
            regs_out = regs_frame + attn_out[:, n_hw:].to(dtype=r_orig_dtype) * self.ls1
        else:
            d_a = attn_out.reshape(b, h, w, c) * self.ls1
            x = x_frame + d_a
            regs_out = None

        d_m = self._mlp_per_frame(x).to(dtype=orig_dtype) * self.ls2
        x = (d_a + d_m) if return_delta else (x + d_m)
        if regs_out is not None:
            regs_out = regs_out + self._mlp_per_frame(regs_out).to(dtype=regs_out.dtype) * self.ls2

        return x, regs_out, next_state


# ---------------------------------------------------------------------------
# 7. Spatial Patch Merging (Preserving Time Axis T)
# ---------------------------------------------------------------------------


class PatchMerging2D(nn.Module):
    """2x2 spatial patch merging `[N, H, W, C] -> [N, ceil(H/2), ceil(W/2), out_dim]`."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.norm = RMSNorm(dim=4 * in_dim, eps=1e-6, use_quack=False)
        self.reduction = nn.Linear(4 * in_dim, out_dim, bias=False)
        nn.init.trunc_normal_(self.reduction.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, h, w, _ = x.shape
        pad_h = h % 2
        pad_w = w % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        x_cat = torch.cat(
            [x[:, 0::2, 0::2, :], x[:, 1::2, 0::2, :], x[:, 0::2, 1::2, :], x[:, 1::2, 1::2, :]],
            dim=-1,
        )
        return self.reduction(self.norm(x_cat))


class SpatialPatchMerging3D(nn.Module):
    """2x2 spatial-only patch merging preserving temporal axis `[B, T, H, W, C]` (or 4D `[B, H, W, C]`)."""

    def __init__(self, in_dim: int, out_dim: int) -> None:
        super().__init__()
        self.merge2d = PatchMerging2D(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return self.merge2d(x)
        b, t, h, w, c = x.shape
        y = self.merge2d(x.reshape(b * t, h, w, c))
        return y.reshape(b, t, y.shape[1], y.shape[2], y.shape[3])
